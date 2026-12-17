"""Phase 4 (requirement C): fine-tune a contract NLI / contradiction model on ContractNLI,
and compare it with two baselines.

  python nlu/train_nli.py                 # full run (~10-20 min on an RTX 5050)
  python nlu/train_nli.py --limit 200     # quick smoke test (a few hundred pairs)

Task: given a hypothesis (e.g. "Receiving Party shall not disclose the fact that Agreement was
agreed or negotiated.") and contract text, predict Entailment / Contradiction / NotMentioned.

Premise construction (why: contracts are far longer than the model's 512-token window):
  * train/dev: gold evidence spans for Entailment/Contradiction; for NotMentioned, the 3 spans
    most similar to the hypothesis (TF-IDF) - "hard negatives" that look relevant but are not.
  * test is reported in TWO settings:
      gold      - same construction as training (upper bound, comparable to the paper's oracle setting)
      retrieved - top-3 TF-IDF spans for EVERY pair (no gold evidence) = how the system really runs

Models compared (results/nli/results.json):
  1. finetuned  - microsoft/deberta-v3-small fine-tuned here (class-weighted loss, fp32 by default; --precision bf16 optional)
  2. zeroshot   - cross-encoder/nli-deberta-v3-small, trained on general NLI (SNLI/MNLI), no contract data
  3. tfidf_lr   - TF-IDF (1-2 grams) + logistic regression, class-balanced
Metrics: accuracy, macro-F1 (main metric: Contradiction is only ~11% of pairs), per-class F1,
confusion matrix, training time, inference latency.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["Entailment", "Contradiction", "NotMentioned"]
L2I = {l: i for i, l in enumerate(LABELS)}


# ---------------------------------------------------------------- data
def load_split(name: str) -> dict:
    files = [p for p in (ROOT / "data/raw/contractnli").rglob(f"{name}.json")]
    if not files:
        raise SystemExit(f"ContractNLI {name}.json not found - run ingest/download_data.py")
    return json.loads(files[0].read_text(encoding="utf-8"))


def top_spans(span_texts: list[str], hypothesis: str, k: int = 3) -> list[int]:
    if not span_texts:
        return []
    vec = TfidfVectorizer(stop_words="english").fit(span_texts + [hypothesis])
    sims = (vec.transform(span_texts) @ vec.transform([hypothesis]).T).toarray().ravel()
    return sorted(np.argsort(-sims)[:k].tolist())


def make_pairs(split: dict, mode: str) -> list[dict]:
    """mode: 'gold' (evidence spans, hard negatives for NotMentioned) or 'retrieved' (top-3 for all)."""
    hyps = {k: v["hypothesis"] for k, v in split["labels"].items()}
    pairs = []
    for doc in split["documents"]:
        text = doc["text"]
        spans = [text[s:e] for s, e in doc["spans"]]
        for hid, ann in doc["annotation_sets"][0]["annotations"].items():
            hyp = hyps[hid]
            if mode == "gold" and ann["choice"] != "NotMentioned" and ann["spans"]:
                idx = sorted(ann["spans"])
            else:
                idx = top_spans(spans, hyp)
            premise = " ".join(" ".join(spans[i].split()) for i in idx)
            pairs.append({"doc_id": doc["id"], "hyp_id": hid, "hypothesis": hyp,
                          "premise": premise, "label": L2I[ann["choice"]]})
            if mode == "mixed" and ann["choice"] != "NotMentioned" and ann["spans"]:
                # second copy with retrieved evidence, so 'retrieved-looking' premises are not
                # a shortcut for NotMentioned. Label kept if the top-3 contains a gold span,
                # otherwise the premise lacks the evidence -> NotMentioned.
                r = top_spans(spans, hyp)
                lab = ann["choice"] if set(r) & set(ann["spans"]) else "NotMentioned"
                pairs.append({"doc_id": doc["id"], "hyp_id": hid, "hypothesis": hyp,
                              "premise": " ".join(" ".join(spans[i].split()) for i in r),
                              "label": L2I[lab]})
    return pairs


# ---------------------------------------------------------------- metrics
def metrics(y_true, y_pred, seconds: float | None = None) -> dict:
    out = {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
        "per_class": {k: {m: round(v[m], 4) for m in ("precision", "recall", "f1-score")}
                      for k, v in classification_report(y_true, y_pred, labels=[0, 1, 2],
                                                        target_names=LABELS, output_dict=True,
                                                        zero_division=0).items() if k in LABELS},
        "confusion_matrix(rows=true E,C,N)": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
        "n": len(y_true),
    }
    if seconds is not None:
        out["ms_per_pair"] = round(1000 * seconds / max(len(y_true), 1), 2)
    return out


# ---------------------------------------------------------------- transformer helpers
def batches(pairs, tok, max_len, bs, shuffle=False):
    def collate(b):
        enc = tok([p["premise"] for p in b], [p["hypothesis"] for p in b], truncation="only_first",
                  max_length=max_len, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([p["label"] for p in b])
        return enc
    return DataLoader(pairs, batch_size=bs, shuffle=shuffle, collate_fn=collate)


USE_BF16 = False  # set from --precision; DeBERTa-v3 gave NaN loss under bf16 autocast


@torch.no_grad()
def predict(model, pairs, tok, max_len, bs, device, label_map=None):
    model.eval()
    preds, t0 = [], time.time()
    for b in batches(pairs, tok, max_len, bs):
        b = {k: v.to(device) for k, v in b.items() if k != "labels"}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_BF16 and device == "cuda"):
            logits = model(**b).logits.float()
        p = logits.argmax(-1).tolist()
        preds += [label_map[x] for x in p] if label_map else p
    if device == "cuda":
        torch.cuda.synchronize()
    return preds, time.time() - t0


def train(train_pairs, dev_pairs, cfg, args, device) -> tuple[Path, dict]:
    name = args.base_model or cfg["nli"]["base_model"]
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=3, id2label=dict(enumerate(LABELS)), label2id=L2I).to(device)

    counts = np.bincount([p["label"] for p in train_pairs], minlength=3)
    weights = torch.tensor(counts.sum() / (3 * np.maximum(counts, 1)), dtype=torch.float, device=device)
    print("class counts (E,C,N):", counts.tolist(), "-> loss weights:", weights.round(decimals=2).tolist())
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    loader = batches(train_pairs, tok, args.max_length, args.batch, shuffle=True)
    steps = args.epochs * len(loader)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warm = int(0.1 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm else max(0.0, (steps - s) / max(steps - warm, 1)))

    out_dir = ROOT / "models" / (args.out or "nli-contract")
    best, history, t0 = -1.0, [], time.time()
    skipped = 0
    for ep in range(args.epochs):
        model.train()
        total, used = 0.0, 0
        for i, b in enumerate(loader):
            b = {k: v.to(device) for k, v in b.items()}
            labels = b.pop("labels")
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_BF16 and device == "cuda"):
                logits = model(**b).logits
            loss = loss_fn(logits.float(), labels)
            if not torch.isfinite(loss):
                skipped += 1
                opt.zero_grad(set_to_none=True); sched.step()
                if skipped > 20:
                    raise SystemExit(f"loss not finite in {skipped} batches - stopping. "
                                     "Try --precision fp32 and/or a lower --lr.")
                continue
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gnorm):
                skipped += 1
                opt.zero_grad(set_to_none=True); sched.step()
                continue
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            total += loss.item(); used += 1
            if i % 50 == 0:
                print(f"  epoch {ep+1} step {i}/{len(loader)} loss {loss.item():.4f}")
        preds, _ = predict(model, dev_pairs, tok, args.max_length, args.batch * 2, device)
        m = metrics([p["label"] for p in dev_pairs], preds)
        history.append({"epoch": ep + 1, "train_loss": round(total / max(used, 1), 4), "dev": m})
        print(f"epoch {ep+1}: train loss {total/max(used,1):.4f} (skipped batches so far: {skipped}) | dev acc {m['accuracy']} macro-F1 {m['macro_f1']}")
        if m["macro_f1"] > best:
            best = m["macro_f1"]
            model.save_pretrained(out_dir); tok.save_pretrained(out_dir)
            print(f"  saved best model -> {out_dir}")
    info = {"base_model": name, "epochs": args.epochs, "batch": args.batch, "lr": args.lr,
            "max_length": args.max_length, "train_pairs": len(train_pairs),
            "train_minutes": round((time.time() - t0) / 60, 2), "precision": args.precision,
            "train_premises": args.train_premises,
            "skipped_batches": skipped, "best_dev_macro_f1": best,
            "history": history,
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == "cuda" else None}
    return out_dir, info


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-length", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0, help="use only N pairs per split (smoke test)")
    ap.add_argument("--skip-baselines", action="store_true")
    ap.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    ap.add_argument("--train-premises", choices=["gold", "mixed"], default="gold",
                    help="mixed = also train on retrieved-evidence copies of E/C pairs")
    ap.add_argument("--out", default=None, help="model dir name under models/ (default nli-contract)")
    ap.add_argument("--base-model", default=None, help="override config nli.base_model, e.g. roberta-base")
    args = ap.parse_args()
    global USE_BF16
    USE_BF16 = args.precision == "bf16"
    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    args.max_length = args.max_length or cfg["nli"]["max_length"]
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    print("building pairs ...")
    tr, dv, te = load_split("train"), load_split("dev"), load_split("test")
    sets = {"train": make_pairs(tr, args.train_premises), "dev": make_pairs(dv, "gold"),
            "test_gold": make_pairs(te, "gold"), "test_retrieved": make_pairs(te, "retrieved")}
    if args.limit:
        rng = random.Random(0)
        sets = {k: rng.sample(v, min(args.limit, len(v))) for k, v in sets.items()}
    for k, v in sets.items():
        print(f"  {k}: {len(v)} pairs, labels E/C/N = {np.bincount([p['label'] for p in v], minlength=3).tolist()}")

    results = {"labels": LABELS, "data": {k: len(v) for k, v in sets.items()}}
    gold = lambda s: [p["label"] for p in sets[s]]  # noqa: E731

    # 1) fine-tuned DeBERTa
    model_dir, info = train(sets["train"], sets["dev"], cfg, args, device)
    results["finetuned"] = {"training": info}
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    for s in ("test_gold", "test_retrieved"):
        preds, sec = predict(model, sets[s], tok, args.max_length, args.batch * 2, device)
        results["finetuned"][s] = metrics(gold(s), preds, sec)
    del model
    torch.cuda.empty_cache() if device == "cuda" else None

    if not args.skip_baselines:
        # 2) zero-shot general NLI model (no contract training)
        zs = "cross-encoder/nli-deberta-v3-small"
        ztok = AutoTokenizer.from_pretrained(zs)
        zmodel = AutoModelForSequenceClassification.from_pretrained(zs).to(device)
        id2l = {int(i): l.lower() for i, l in zmodel.config.id2label.items()}
        to_ours = {i: L2I["Entailment"] if "entail" in l else L2I["Contradiction"] if "contra" in l
                   else L2I["NotMentioned"] for i, l in id2l.items()}
        results["zeroshot"] = {"model": zs, "label_mapping": {id2l[i]: LABELS[j] for i, j in to_ours.items()}}
        for s in ("test_gold", "test_retrieved"):
            preds, sec = predict(zmodel, sets[s], ztok, args.max_length, args.batch * 2, device, to_ours)
            results["zeroshot"][s] = metrics(gold(s), preds, sec)
        del zmodel

        # 3) TF-IDF + logistic regression
        txt = lambda s: [p["hypothesis"] + " ||| " + p["premise"] for p in sets[s]]  # noqa: E731
        t0 = time.time()
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200_000)
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        clf.fit(vec.fit_transform(txt("train")), gold("train"))
        results["tfidf_lr"] = {"train_seconds": round(time.time() - t0, 1)}
        for s in ("test_gold", "test_retrieved"):
            t1 = time.time()
            preds = clf.predict(vec.transform(txt(s))).tolist()
            results["tfidf_lr"][s] = metrics(gold(s), preds, time.time() - t1)

    out = ROOT / "results/nli"
    out.mkdir(parents=True, exist_ok=True)
    fname = f"results_{args.out}.json" if args.out else "results.json"
    (out / fname).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== Test results (macro-F1 / accuracy) ===")
    for m in ("finetuned", "zeroshot", "tfidf_lr"):
        if m in results:
            r = results[m]
            print(f"{m:10s}  gold: {r['test_gold']['macro_f1']:.3f} / {r['test_gold']['accuracy']:.3f}   "
                  f"retrieved: {r['test_retrieved']['macro_f1']:.3f} / {r['test_retrieved']['accuracy']:.3f}")
    print(f"\nWrote {out / fname}")


if __name__ == "__main__":
    main()

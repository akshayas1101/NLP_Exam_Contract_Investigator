"""Independent evaluation of the verification mechanism (requirement F).

  python eval/eval_verifier.py                 # 900 claims from the ContractNLI test split (about 1 minute)
  python eval/eval_verifier.py --n 0           # all 2,091 test pairs

Independent of the 60 evaluation queries and of the dev set: the claims are the ContractNLI test hypotheses
(e.g. "Receiving Party may retain some Confidential Information"), the evidence is the retrieved passage of
the NDA (top-3 spans by TF-IDF - the realistic setting, the system never sees gold spans), and the label
says whether the NDA entails, contradicts or does not mention the claim.

A verifier should ACCEPT entailed claims and REJECT contradicted / not-mentioned ones. Reported for:
  combined     the rule used in the system (NLI entailment >= 0.5 OR word overlap >= 0.7)
  nli_only     NLI entailment >= 0.5
  overlap_only word overlap >= 0.7
Metrics: precision / recall / F1 of 'accepted' for the entailed class, false-acceptance rate of contradicted
and of not-mentioned claims, and of contradicted claims flagged as 'contradicted'.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from docproc.common import ROOT, utf8_stdout  # noqa: E402
from nlu.train_nli import LABELS, load_split, make_pairs  # noqa: E402
from reasoning.nli import NLI  # noqa: E402
from reasoning.verify import check  # noqa: E402


def main() -> None:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=900, help="claims per run (0 = all); stratified by label")
    ap.add_argument("--nli", help="NLI model directory (default: models/nli-contract-mixed)")
    a = ap.parse_args()

    pairs = make_pairs(load_split("test"), "retrieved")
    random.seed(42)
    if a.n:
        by = {i: [p for p in pairs if p["label"] == i] for i in range(3)}
        per = a.n // 3
        pairs = [p for i in range(3) for p in random.sample(by[i], min(per, len(by[i])))]
    nli = NLI(a.nli)
    print(f"{len(pairs)} claims (ContractNLI test, retrieved evidence) | verifier NLI model: {nli.path.name}")

    t0 = time.time()
    rows = []
    for p in pairs:
        v = check(p["hypothesis"], [{"text": p["premise"]}], nli, best_score=0.0, skip_score=True)
        c = v["claims"][0] if v["claims"] else {"entail": 0.0, "overlap": 0.0, "status": "unsupported"}
        rows.append({"label": LABELS[p["label"]], "status": c["status"], "entail": c["entail"], "overlap": c["overlap"]})
    sec = time.time() - t0

    rules = {"combined": lambda r: r["status"] == "supported",
             "nli_only": lambda r: r["entail"] >= 0.5,
             "overlap_only": lambda r: r["overlap"] >= 0.7}
    out = {"n": len(rows), "evidence": "retrieved (top-3 TF-IDF spans)", "nli_model": nli.path.name,
           "ms_per_claim": round(1000 * sec / len(rows), 1), "rules": {}}
    for name, acc in rules.items():
        tp = sum(acc(r) and r["label"] == "Entailment" for r in rows)
        fp = sum(acc(r) and r["label"] != "Entailment" for r in rows)
        fn = sum(not acc(r) and r["label"] == "Entailment" for r in rows)
        prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        far = {lab: round(sum(acc(r) for r in rows if r["label"] == lab) /
                          max(sum(r["label"] == lab for r in rows), 1), 3) for lab in ("Contradiction", "NotMentioned")}
        out["rules"][name] = {"precision": round(prec, 3), "recall": round(rec, 3),
                              "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 3),
                              "false_acceptance": far}
    nc = [r for r in rows if r["label"] == "Contradiction"]
    out["contradiction_flagged"] = round(sum(r["status"] == "contradicted" for r in nc) / max(len(nc), 1), 3)

    res = ROOT / "results/verification"
    res.mkdir(parents=True, exist_ok=True)
    (res / "verifier_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n{'rule':13s} {'prec':>6s} {'recall':>6s} {'F1':>6s}   false acceptance: contradicted / not mentioned")
    for name, m in out["rules"].items():
        print(f"{name:13s} {m['precision']:6.3f} {m['recall']:6.3f} {m['f1']:6.3f}   "
              f"{m['false_acceptance']['Contradiction']:.3f} / {m['false_acceptance']['NotMentioned']:.3f}")
    print(f"contradicted claims flagged as 'contradicted' by the combined rule: {out['contradiction_flagged']}")
    print(f"{out['ms_per_claim']} ms per claim -> {res / 'verifier_eval.json'}")


if __name__ == "__main__":
    main()

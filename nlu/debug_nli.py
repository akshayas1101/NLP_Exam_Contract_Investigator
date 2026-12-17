"""Find where the NaN in NLI training comes from (about 30 s on the GPU).

python nlu\\debug_nli.py                      # microsoft/deberta-v3-small (config)
python nlu\\debug_nli.py --model roberta-base  # compare with another base model
"""
import argparse, sys
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_nli import LABELS, L2I, ROOT, batches, load_split, make_pairs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=None)
ap.add_argument("--steps", type=int, default=15)
a = ap.parse_args()
cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
name = a.model or cfg["nli"]["base_model"]
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("torch", torch.__version__, "| transformers", __import__("transformers").__version__, "| model", name)

pairs = make_pairs(load_split("train"), "gold")[:16 * a.steps]
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(
    name, num_labels=3, id2label=dict(enumerate(LABELS)), label2id=L2I).to(dev)
print("tokenizer vocab", len(tok), "| embedding rows", model.get_input_embeddings().weight.shape[0],
      "| model_max_length", tok.model_max_length)


def bad_params(tag):
    bad = [(n, p.abs().max().item()) for n, p in model.named_parameters() if not torch.isfinite(p).all()]
    big = sorted(((p.abs().max().item(), n) for n, p in model.named_parameters()), reverse=True)[:3]
    print(f"[{tag}] non-finite params: {len(bad)} {bad[:5]} | largest |w|: "
          + ", ".join(f"{n}={v:.2f}" for v, n in big))
    return bool(bad)


bad_params("after load")
for n, p in model.named_parameters():
    if any(k in n for k in ("classifier", "pooler")):
        print(f"   {n}: mean {p.float().mean().item():+.4f} std {p.float().std().item():.4f}")

opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
loss_fn = torch.nn.CrossEntropyLoss()
model.train()
for i, b in enumerate(batches(pairs, tok, cfg["nli"]["max_length"], 16)):
    b = {k: v.to(dev) for k, v in b.items()}
    y = b.pop("labels")
    ids = b["input_ids"]
    logits = model(**b).logits.float()
    loss = loss_fn(logits, y)
    print(f"step {i}: shape {tuple(ids.shape)} max id {ids.max().item()} | logits finite "
          f"{torch.isfinite(logits).all().item()} | loss {loss.item():.4f}", end="")
    if not torch.isfinite(loss):
        print("  <-- forward already non-finite"); bad_params("at failure"); break
    loss.backward()
    badg = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    print(f" | grad norm {gn.item():.3f} | non-finite grads {len(badg)} {badg[:3]}")
    if badg:
        print("  <-- backward produced non-finite gradients"); break
    opt.step(); opt.zero_grad(set_to_none=True)
    if bad_params(f"after step {i}"):
        print("  <-- optimizer step produced non-finite weights"); break
else:
    print("OK: no NaN in", a.steps, "steps with this model")

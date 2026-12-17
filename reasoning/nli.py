"""The fine-tuned contract NLI model (Phase 4) as a component: premise/hypothesis -> E / C / N probabilities.

Used for contradiction detection between clauses (requirement E) and for checking that the generated
answer is supported by the cited evidence (requirement F). Default: models/nli-contract-mixed
(trained with retrieved-style premises, which is what it sees here).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from docproc.common import ROOT

SENT_SPLIT = re.compile(r"(?<=[.;:])\s+(?=[A-Z(\"“0-9])")


def sentences(text: str, max_len: int = 400) -> list[str]:
    out = []
    for s in SENT_SPLIT.split(text):
        s = s.strip()
        while len(s) > max_len:                      # long legal sentences: cut at a comma near max_len
            cut = s.rfind(",", 0, max_len)
            cut = cut if cut > max_len // 2 else max_len
            out.append(s[:cut].strip()); s = s[cut:].lstrip(", ")
        if len(s.split()) >= 4:
            out.append(s)
    return out


class NLI:
    def __init__(self, path: str | Path | None = None, max_length: int = 384):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        path = Path(path) if path else ROOT / "models/nli-contract-mixed"
        if not path.exists():
            alt = ROOT / "models/nli-contract"
            if not alt.exists():
                raise SystemExit(f"NLI model not found at {path} - run nlu/train_nli.py first")
            path = alt
        self.path = path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model, info = AutoModelForSequenceClassification.from_pretrained(path, output_loading_info=True)
        if any("classifier" in k for k in info.get("missing_keys", [])):
            raise SystemExit(f"{path}: classifier weights missing - the fine-tuned model did not load correctly")
        self.model.to(self.device).eval()
        id2 = self.model.config.id2label
        self.idx = {v: int(k) for k, v in id2.items()}       # 'Entailment' -> 0, ...
        self.max_length = max_length
        self._torch = torch

    def predict(self, pairs: list[tuple[str, str]], bs: int = 32) -> np.ndarray:
        """Returns an (n, 3) array of probabilities in the order [Entailment, Contradiction, NotMentioned]."""
        if not pairs:
            return np.zeros((0, 3), np.float32)
        out = []
        with self._torch.no_grad():
            for i in range(0, len(pairs), bs):
                b = pairs[i:i + bs]
                enc = self.tok([p for p, _ in b], [h for _, h in b], truncation="only_first",
                               max_length=self.max_length, padding=True, return_tensors="pt").to(self.device)
                p = self._torch.softmax(self.model(**enc).logits.float(), -1).cpu().numpy()
                out.append(p[:, [self.idx["Entailment"], self.idx["Contradiction"], self.idx["NotMentioned"]]])
        return np.vstack(out)

"""Contract-type classification (requirement A).

Model:    TF-IDF (word 1-2 grams, first 15k characters) + logistic regression, class-balanced.
Training: CUAD contracts that are NOT in the indexed subset (text from CUAD_v1.json, type = CUAD folder)
          + ContractNLI train NDAs (type 'NDA'). The indexed documents are never trained on.
Test:     the indexed documents (CUAD subset + ContractNLI test NDAs), with their gold type.
Baselines: majority class; title-keyword rule (type name found near the start of the document).
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

from .common import ROOT

MODEL = ROOT / "models" / "doctype.joblib"
HEAD = 15000


def norm_key(s: str) -> str:
    """File name or CUAD title -> match key. Only .pdf/.txt are stripped: CUAD titles contain dots
    ('...-EX-10.26-PROMOTION AND DISTRIBUTION AGREEMENT'), so Path.stem would cut them short."""
    s = re.sub(r"\.(pdf|txt)$", "", Path(str(s)).name, flags=re.I)
    return re.sub(r"[^a-z0-9]", "", s.lower())


def canon_type(t: str | None) -> str | None:
    """CUAD folder names differ between parts ('Affiliate_Agreements' vs 'Affiliate Agreement',
    'Joint Venture _ Filing'); map them to one label per type."""
    if t is None or str(t) == "nan":
        return None
    k = re.sub(r"(?i)\bagreements?\b|\bfiling\b", " ", str(t).replace("_", " "))
    w = k.replace("-", " ").split()
    return " ".join(x.upper() if x.lower() in {"ip", "nda"} else x.capitalize() for x in w) or str(t)


def type_keyword(t: str) -> str:
    k = re.sub(r"(?i)agreements?|_|-", " ", t).strip().lower()
    return " ".join(k.split())


def cuad_type_lookup() -> dict[str, str]:
    cuad = ROOT / "data/raw/cuad"
    pdfs = list(cuad.rglob("*.pdf")) + list(cuad.rglob("*.PDF"))
    return {norm_key(p): canon_type(p.parent.name) for p in pdfs if "readme" not in p.name.lower()}


def training_data(exclude_keys: set[str], exclude_types: list[str], max_nda: int = 100) -> tuple[list[str], list[str]]:
    X, y = [], []
    js = [p for p in (ROOT / "data/raw/cuad").rglob("CUAD_v1.json")]
    if not js:
        raise SystemExit("CUAD_v1.json not found under data/raw/cuad")
    types = cuad_type_lookup()
    for d in json.loads(js[0].read_text(encoding="utf-8"))["data"]:
        key = norm_key(d["title"])
        t = types.get(key)
        if not t or key in exclude_keys or any(x.lower() in t.lower() for x in exclude_types):
            continue
        X.append(d["paragraphs"][0]["context"][:HEAD]); y.append(t)
    nli = [p for p in (ROOT / "data/raw/contractnli").rglob("train.json")]
    if nli:
        for d in json.loads(nli[0].read_text(encoding="utf-8"))["documents"][:max_nda]:
            X.append(d["text"][:HEAD]); y.append("NDA")   # capped: 423 NDAs would swamp ~15 per CUAD type
    return X, y


def keyword_rule(text: str, labels: list[str], fallback: str) -> str:
    head = text[:600].lower().replace("_", " ")
    best, pos = fallback, 10**9
    for t in labels:
        kws = ["non-disclosure", "nondisclosure", "confidentiality agreement"] if t == "NDA" else [t.lower()]
        hits = [head.find(k) for k in kws if k and head.find(k) >= 0]
        if hits and min(hits) < pos:
            best, pos = t, min(hits)
    return best


def train_and_eval(test_docs: list[dict], exclude_keys: set[str], exclude_types: list[str]) -> dict:
    X, y = training_data(exclude_keys, exclude_types)
    clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=80000),
                        LogisticRegression(C=10, max_iter=3000, class_weight="balanced"))
    clf.fit(X, y)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, MODEL)

    gold = [canon_type(d["contract_type"]) for d in test_docs]
    pred = clf.predict([d["text"][:HEAD] for d in test_docs]).tolist()
    labels = sorted(set(y))
    majority = Counter(y).most_common(1)[0][0]
    rule = [keyword_rule(d["text"], labels, majority) for d in test_docs]

    def m(p):
        return {"accuracy": round(accuracy_score(gold, p), 4),
                "macro_f1": round(f1_score(gold, p, average="macro", labels=sorted(set(gold)), zero_division=0), 4)}

    seen = set(y)
    return {
        "train_docs": len(X), "test_docs": len(test_docs), "classes": len(labels),
        "test_types_unseen_in_training": sorted(set(gold) - seen),
        "train_label_counts": dict(Counter(y).most_common()),
        "tfidf_lr": m(pred), "keyword_rule": m(rule), "majority": m([majority] * len(gold)),
        "errors": [{"doc_id": d["doc_id"], "gold": g, "pred": p}
                   for d, g, p in zip(test_docs, gold, pred) if g != p][:40],
        "_pred": pred,
    }


def predict(texts: list[str]) -> list[tuple[str, float]]:
    clf = joblib.load(MODEL)
    probs = clf.predict_proba([t[:HEAD] for t in texts])
    return [(clf.classes_[i], round(float(p[i]), 4)) for p, i in zip(probs, probs.argmax(1))]

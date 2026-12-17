"""Self-verification and abstention (requirement F).

Every sentence (claim) of the generated answer is checked against the sources it cites:
  supported     NLI entailment >= 0.5 with a cited source, or >= 70 % of its content words are in it
  contradicted  NLI contradiction >= 0.6 with every cited source and no support
  unsupported   otherwise
The system abstains ("not found in the collection") when
  - retrieval found nothing relevant (best cross-encoder score below min_evidence_score), or
  - the model itself answered NOT FOUND, or
  - fewer than a third of the answer's claims are supported (the answer is then withheld; the evidence is
    shown); between a third and all, unsupported sentences are flagged in the answer.
Sentences that only talk about the sources ('S3 is not relevant') are not counted as claims.
"""
from __future__ import annotations

import re

from retrieval.text import tokenize

from .nli import sentences

CITE = re.compile(r"\[S(\d+)\]")
NOT_FOUND = re.compile(r"^\s*(not found|not mentioned|the (?:sources|documents|contracts?) (?:do not|don't)|"
                       r"no (?:information|mention))", re.I)


# sentences about the sources themselves ('S3 is not relevant', 'S2 does not mention X') are not factual
# claims about the contracts and cannot be checked by entailment, so they are not counted
META = re.compile(r"^\W*(?:\[?S\d+\]?|sources?|documents?\s*(?:ids?)?)\b.*\b(?:not relevant|do(?:es)? not "
                  r"(?:mention|specify|contain|address|provide|apply)|is about a different|are about different)", re.I)


def claims_of(answer: str) -> list[str]:
    out = []
    for s in sentences(answer, max_len=600):
        if len(tokenize(CITE.sub("", s))) >= 2 and not META.search(s):
            out.append(s)
    return out or ([answer] if answer.strip() else [])


def check(answer: str, sources: list[dict], nli, best_score: float | None, min_evidence_score: float = -2.0,
          skip_score: bool = False) -> dict:
    if not sources or (not skip_score and (best_score is None or best_score < min_evidence_score)):
        return {"abstain": True, "reason": f"no relevant evidence (best reranker score {best_score})",
                "claims": [], "support_rate": 0.0, "confidence": 0.0}
    if NOT_FOUND.search(answer):
        return {"abstain": True, "reason": "the model found no answer in the evidence", "claims": [],
                "support_rate": None, "confidence": 0.5}
    results, pairs, idx = [], [], []
    for ci, c in enumerate(claims_of(answer)):
        cited = [int(x) - 1 for x in CITE.findall(c) if 0 < int(x) <= len(sources)] or list(range(min(3, len(sources))))
        clean = CITE.sub("", c).strip()
        results.append({"claim": clean, "cited": [f"S{i + 1}" for i in cited], "entail": 0.0, "contra": 0.0,
                        "overlap": 0.0})
        ctoks = set(tokenize(clean))
        for si in cited:
            pairs.append((sources[si]["text"][:1500], clean)); idx.append(ci)
            stoks = set(tokenize(sources[si]["text"]))
            if ctoks:
                results[ci]["overlap"] = max(results[ci]["overlap"], len(ctoks & stoks) / len(ctoks))
    probs = nli.predict(pairs) if pairs else []
    contra_all: dict[int, list[float]] = {}
    for (ci, p) in zip(idx, probs):
        results[ci]["entail"] = max(results[ci]["entail"], float(p[0]))
        contra_all.setdefault(ci, []).append(float(p[1]))
    for ci, r in enumerate(results):
        if r["entail"] >= 0.5 or r["overlap"] >= 0.7:
            r["status"] = "supported"
        elif contra_all.get(ci) and min(contra_all[ci]) >= 0.6:
            r["status"] = "contradicted"
        else:
            r["status"] = "unsupported"
        r["entail"], r["overlap"] = round(r["entail"], 3), round(r["overlap"], 3)
    n_sup = sum(r["status"] == "supported" for r in results)
    rate = n_sup / len(results) if results else 0.0
    import math
    conf = round(0.6 * rate + 0.4 / (1 + math.exp(-(best_score if best_score is not None else 0.0))), 3)
    # withhold only when most of the answer is unsupported; otherwise unsupported sentences are flagged
    if rate < 0.34:
        return {"abstain": True, "reason": f"only {n_sup}/{len(results)} claims are supported by the cited evidence",
                "claims": results, "support_rate": round(rate, 3), "confidence": conf}
    return {"abstain": False, "reason": "", "claims": results, "support_rate": round(rate, 3), "confidence": conf}

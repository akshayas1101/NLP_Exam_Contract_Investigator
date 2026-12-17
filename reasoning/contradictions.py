"""Contradiction intelligence (requirement E).

1. From the retrieved evidence, take the sentences most relevant to the question (cross-encoder score).
2. Pair sentences from different chunks; run the fine-tuned NLI model in both directions.
   A pair is a candidate conflict if P(Contradiction) >= threshold in either direction, or if both
   sentences state a governing law / duration / amount for the same thing with different values.
3. Classify every candidate - most 'contradictions' between contracts are not real conflicts:
   period       the statements come from different points in time (amendment, different effective dates)
   party        they bind different parties, so both can be true
   scope        same parties, but different instruments or parts (exhibit vs main agreement, territory...)
   terminology  the clauses use different defined terms for the concept ("Proprietary" vs "Confidential")
   genuine      same parties, same time, same scope -> a real conflict a lawyer must look at
4. Look for an order-of-precedence clause ("shall prevail", "supersedes") that resolves it.
"""
from __future__ import annotations

import itertools
import json
import re

from .nli import sentences
from docproc.extract import MONTHS

# the extractor's date forms, but also "October 1,1996" (no space after the comma) and 10/1/96
DATE_ANY = re.compile(
    rf"{MONTHS}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s*\d{{4}}"
    rf"|\d{{1,2}}(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?{MONTHS},?\s*\d{{4}}"
    r"|\b\d{1,2}/\d{1,2}/(?:\d{4}|\d{2})\b")
EFFECTIVE_CUE = re.compile(r"\b(?:effective|dated|as of|commenc\w*|entered into|made on)\b", re.I)


def _parse_date(s: str) -> str | None:
    import pandas as pd
    raw = re.sub(r"(\d)(st|nd|rd|th)", r"\1", s).replace("day of", "")
    raw = re.sub(r",(\d{4})", r", \1", raw)
    d = pd.to_datetime(" ".join(raw.split()), errors="coerce")
    return None if pd.isna(d) else d.date().isoformat()


def doc_date(m: dict) -> str | None:
    """Effective date of a document: the one stored at indexing time, otherwise the first date written within
    150 characters after an effectiveness cue ('effective', 'dated', 'as of', 'commencing' ...) anywhere in
    its text. The extractor only looks at the opening of a document; amendments often state their date later."""
    if m.get("effective_date"):
        return m["effective_date"]
    text = m.get("text") or ""
    for cue in EFFECTIVE_CUE.finditer(text):
        hit = DATE_ANY.search(text, cue.start(), cue.start() + 150)
        if hit:
            d = _parse_date(hit.group(0))
            if d:
                return d
    return None


def cue_dates(m: dict) -> list[str]:
    """Every date written right after an effectiveness cue in a document, in time order, without repeats."""
    text, out = m.get("text") or "", set()
    for cue in EFFECTIVE_CUE.finditer(text):
        hit = DATE_ANY.search(text, cue.start(), cue.start() + 150)
        d = _parse_date(hit.group(0)) if hit else None
        if d:
            out.add(d)
    if m.get("effective_date"):
        out.add(m["effective_date"])
    return sorted(out)


def amendment_explanation(am: str, base: str, am_dates: list[str], d_base: str | None) -> str:
    """Plain statement of which version applies from when. am_dates: the amendment's effective dates (an amendment
    file can contain several amendments); dates not later than the original's are the original's own date."""
    orig = f"the original ({base}) took effect on {d_base}" if d_base else f"the original's ({base}) date was not found"
    dates = [d for d in am_dates if not d_base or d > d_base]
    if len(dates) == 1:
        return (f"{am} amends {base}: {orig}; the amendment ({am}) takes effect on {dates[0]}. From {dates[0]} the "
                f"amendment's terms apply where the two differ; before that date the original terms applied.")
    if dates:
        return (f"{am} amends {base}: {orig}; {am} contains amendments taking effect on {', '.join(dates[:-1])} and "
                f"{dates[-1]}. Each applies from its own date where it changes the earlier terms; the latest "
                f"({dates[-1]}) gives the current version.")
    return (f"{am} amends {base}: {orig}; the amendment's own date was not found. Where they differ, the "
            f"amendment's terms apply from its effective date.")


LAW = re.compile(r"laws?\s+of\s+(?:the\s+)?(?:State\s+of\s+|Commonwealth\s+of\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)")
# numbers with a unit, also in the legal styles "thirty (30) days" and "30 (thirty) days"
NUM = re.compile(r"\b(\d+(?:\.\d+)?)\)?\s*(\([A-Za-z\- ]+\)\s*)?(days?|months?|years?|%|percent)\b", re.I)
DEFINED = re.compile(r"[\"“]([A-Z][A-Za-z ]{2,40})[\"”]")
PRECEDENCE = re.compile(r"[^.]*\b(?:shall\s+(?:prevail|control|govern)|supersede[sd]?|take\s+precedence|"
                        r"in\s+(?:the\s+)?(?:event|case)\s+of\s+(?:any\s+)?(?:conflict|inconsistenc))[^.]*\.", re.I)
SCOPE_WORDS = re.compile(r"\b(exhibit|schedule|appendix|annex|software|hardware|territory|warranty|product|"
                         r"services?|license|order)\b", re.I)


def _meta(con, doc_ids: set[str]) -> dict:
    q = f"SELECT doc_id, title, parties, effective_date, is_amendment, predicted_type, text FROM documents " \
        f"WHERE doc_id IN ({','.join('?' * len(doc_ids))})"
    out = {}
    for r in con.execute(q, list(doc_ids)):
        d = dict(r)
        d["party_norms"] = {p["norm"] for p in json.loads(r["parties"] or "[]")}
        out[r["doc_id"]] = d
    return out


def _linked(graph, a: str, b: str) -> str | None:
    g = graph.g
    for u, v in ((a, b), (b, a)):
        if g.has_edge(f"doc:{u}", f"doc:{v}"):
            for _, data in g.get_edge_data(f"doc:{u}", f"doc:{v}").items():
                return f"{u} {data['rel']} {v}"
    return None


def classify(sa: dict, sb: dict, meta: dict, graph, p_contra: float) -> tuple[str, str]:
    a, b = sa["doc_id"], sb["doc_id"]
    da, db = DEFINED.findall(sa["text"]), DEFINED.findall(sb["text"])
    if da and db and not set(da) & set(db) and p_contra < 0.8:
        return "terminology", f"different defined terms ({', '.join(da[:2])} vs {', '.join(db[:2])})"
    if a == b:
        if PRECEDENCE.search(sa["text"]) or PRECEDENCE.search(sb["text"]) or \
                re.search(r"\b(notwithstanding|except as|unless)\b", sa["text"] + " " + sb["text"], re.I):
            return "scope", "same contract; one clause is an exception to the other"
        return "genuine", "same contract states both"
    ma, mb = meta.get(a, {}), meta.get(b, {})
    link = _linked(graph, a, b)
    ea, eb = doc_date(ma), doc_date(mb)
    if link and "AMENDS" in link or (ma.get("is_amendment") or mb.get("is_amendment")) and \
            ma.get("party_norms", set()) & mb.get("party_norms", set()):
        return "period", f"different points in time ({link or 'amendment'}; effective {ea or '?'} vs {eb or '?'})"
    if ea and eb and ea != eb and ma.get("party_norms", set()) & mb.get("party_norms", set()):
        return "period", f"same parties, different dates (effective {ea} vs {eb})"
    if not (ma.get("party_norms", set()) & mb.get("party_norms", set())):
        return "party", "the clauses bind different parties, so both can hold"
    if link or SCOPE_WORDS.search(sa["text"]) or SCOPE_WORDS.search(sb["text"]) or \
            ma.get("predicted_type") != mb.get("predicted_type"):
        return "scope", f"same parties, different instruments or subject matter ({link or 'different documents'})"
    return "genuine", "same parties, same period, same subject matter"


def precedence(meta: dict, docs: list[str]) -> str | None:
    for d in docs:
        m = PRECEDENCE.search(meta.get(d, {}).get("text", "") or "")
        if m:
            return f"{d}: " + " ".join(m.group(0).split())[:300]
    return None


def find_conflicts(query: str, hits: list[dict], nli, retriever, threshold: float = 0.6, max_sents: int = 10) -> list[dict]:
    cands = []
    for h in hits[:12]:
        for s in sentences(h["text"]):
            cands.append({"doc_id": h["doc_id"], "chunk_id": h["chunk_id"], "page": h["page"], "text": s})
    if len(cands) < 2:
        return []
    rel = retriever.reranker.predict([(query, c["text"]) for c in cands], batch_size=64, show_progress_bar=False)
    for c, r in zip(cands, rel):
        c["rel"] = float(r)
    cands.sort(key=lambda c: -c["rel"])
    picked, per_chunk = [], {}
    for c in cands:
        if per_chunk.get(c["chunk_id"], 0) < 2 and c["rel"] > -6:
            picked.append(c); per_chunk[c["chunk_id"]] = per_chunk.get(c["chunk_id"], 0) + 1
        if len(picked) >= max_sents:
            break
    pairs = [(a, b) for a, b in itertools.combinations(picked, 2) if a["chunk_id"] != b["chunk_id"]]
    if not pairs:
        return []
    probs = nli.predict([(a["text"], b["text"]) for a, b in pairs] + [(b["text"], a["text"]) for a, b in pairs])
    n = len(pairs)
    meta = _meta(retriever.con, {c["doc_id"] for c in picked})
    out = []
    for i, (a, b) in enumerate(pairs):
        pc = float(max(probs[i, 1], probs[n + i, 1]))
        why = "NLI"
        la, lb = LAW.findall(a["text"]), LAW.findall(b["text"])
        if la and lb and not set(la) & set(lb):
            pc, why = max(pc, 0.7), f"different governing law ({la[0]} vs {lb[0]})"
        na, nb = NUM.findall(a["text"]), NUM.findall(b["text"])
        if na and nb and {x[2].lower().rstrip("s") for x in na} & {x[2].lower().rstrip("s") for x in nb} \
                and not {(x[0], x[2].lower().rstrip("s")) for x in na} & {(x[0], x[2].lower().rstrip("s")) for x in nb} \
                and pc < 0.6 and min(a["rel"], b["rel"]) > 0:
            pc, why = 0.6, "different durations / amounts for the same question"
        if pc < threshold:
            continue
        kind, expl = classify(a, b, meta, retriever.graph, pc)
        out.append({"kind": kind, "explanation": expl, "signal": why, "p_contradiction": round(pc, 3),
                    "a": {k: a[k] for k in ("doc_id", "chunk_id", "page", "text")},
                    "b": {k: b[k] for k in ("doc_id", "chunk_id", "page", "text")},
                    "precedence": precedence(meta, [a["doc_id"], b["doc_id"]]) if kind in ("period", "scope") else None})
    out.sort(key=lambda c: (c["kind"] != "genuine", -c["p_contradiction"]))
    # one finding per document pair and kind is enough
    seen, uniq = set(), []
    for c in out:
        key = (c["kind"], *sorted((c["a"]["doc_id"], c["b"]["doc_id"])))
        if key not in seen:
            seen.add(key); uniq.append(c)
    return uniq[:6]


def structural_differences(sources: list[dict], retriever) -> list[dict]:
    """Differences visible from the document graph alone, without any sentence-level NLI:
    an amendment and the agreement it amends (period), or the same parties under different laws (scope)."""
    docs = list(dict.fromkeys(h["doc_id"] for h in sources))
    if len(docs) < 2:
        return []
    meta = _meta(retriever.con, set(docs))
    law = {r["doc_id"]: r["governing_law"] for r in retriever.con.execute(
        f"SELECT doc_id, governing_law FROM documents WHERE doc_id IN ({','.join('?' * len(docs))})", docs)}
    first = {}
    for h in sources:
        first.setdefault(h["doc_id"], h)

    def side(d):
        h = first[d]
        return {"doc_id": d, "chunk_id": h["chunk_id"], "page": h["page"], "text": h["text"][:300]}

    def is_amend(d):
        m = meta.get(d, {})
        return bool(m.get("is_amendment")) or "amendment" in ((m.get("title") or "") + " " + (m.get("text") or "")[:2000]).lower()

    out = []
    for a, b in itertools.combinations(docs, 2):
        ma, mb = meta.get(a, {}), meta.get(b, {})
        link = _linked(retriever.graph, a, b)
        shared = ma.get("party_norms", set()) & mb.get("party_norms", set())
        if link and ("AMENDS" in link or is_amend(a) != is_amend(b)):
            am, base = (a, b) if is_amend(a) else (b, a)
            out.append({"kind": "period", "signal": f"graph: {link}", "p_contradiction": None,
                        "explanation": amendment_explanation(am, base, cue_dates(meta.get(am, {})),
                                                             doc_date(meta.get(base, {}))),
                        "a": side(base), "b": side(am), "precedence": precedence(meta, [am, base])})
        elif shared and law.get(a) and law.get(b) and law[a] != law[b]:
            out.append({"kind": "scope", "signal": "metadata: governing law", "p_contradiction": None,
                        "explanation": f"same parties ({', '.join(sorted(shared))}), different governing law: "
                                       f"{law[a]} ({a}) vs {law[b]} ({b}) - each law covers its own instrument",
                        # a precedence clause can decide between the two when one is an exhibit of the other
                        # (e.g. cuad-113 is Exhibit C of cuad-097), so it is attached as a hint for the reader
                        "a": side(a), "b": side(b), "precedence": precedence(meta, [a, b])})
    return out

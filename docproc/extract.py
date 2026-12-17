"""Named entities and relations (requirement A).

Entities
  spaCy en_core_web_sm on every chunk: ORG, GPE, DATE, MONEY, PERCENT, LAW (chunk-level, used for
  entity-based / graph retrieval in Phase 3). PERSON mentions are counted but NOT stored
  (data minimisation: names of signatories are not needed to answer contract questions).
  Rules on the document: parties + their defined role ('NETGEAR, Inc. ("NETGEAR")'), governing law,
  effective date, amendment flag.
Relations (head -REL-> tail, with evidence text)
  doc PARTY org | org DEFINED_AS role | doc GOVERNED_BY jurisdiction | doc EFFECTIVE_ON date
  org GRANTS/APPOINTS/PAYS/... org   (verb patterns between two parties in one sentence)
  doc AMENDS doc | doc CONTAINS doc  (cross-document, added in build_corpus after all docs are in)
"""
from __future__ import annotations

import re
from collections import Counter

from .common import norm_org

KEEP = {"ORG", "GPE", "DATE", "MONEY", "PERCENT", "LAW"}
GENERIC_ORG = {"agreement", "company", "party", "parties", "licensor", "licensee", "distributor",
               "board", "board of directors", "the agreement", "this agreement", "commission", "sec",
               "securities and exchange commission", "exhibit", "schedule", "territory", "product",
               "products", "services", "confidential information", "[email]", "[phone]", "affiliate"}
MONTHS = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
DATE_RE = re.compile(
    rf"{MONTHS}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}"
    rf"|\d{{1,2}}(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?{MONTHS},?\s+\d{{4}}"
    r"|\b\d{1,2}/\d{1,2}/\d{4}\b")
LAW_RE = re.compile(
    r"laws?\s+(?:in\s+force\s+in\s+|of\s+)(?:the\s+)?(?:(?:State|Commonwealth|Province|Republic|Federal Republic|"
    r"Kingdom|People's Republic)\s+of\s+)?([A-Z][A-Za-z]+(?:\s+(?:and\s+)?[A-Z][A-Za-z]+){0,3})")
LAW_NORM = {"england and wales": "England", "england": "England", "united kingdom": "England",
            "united states of america": "United States", "united states": "United States", "usa": "United States",
            "germany": "Germany", "hong kong": "Hong Kong", "people's republic of china": "China",
            "prc": "China", "china": "China", "the netherlands": "Netherlands"}
ROLE_RE = re.compile(r"\(\s*(?:each\s+|individually\s+)?(?:hereinafter\s+(?:referred\s+to\s+as\s+|called\s+)?|"
                     r"the\s+|as\s+)?[\"“']([A-Z][A-Za-z0-9 .&-]{1,40})[\"”']")
VERBS = {"grant": "GRANTS", "licens": "LICENSES", "appoint": "APPOINTS", "pay": "PAYS", "indemnif": "INDEMNIFIES",
         "suppl": "SUPPLIES", "sell": "SELLS_TO", "purchas": "PURCHASES_FROM", "distribut": "DISTRIBUTES_FOR",
         "assign": "ASSIGNS_TO", "provid": "PROVIDES_TO"}

ADDRESS = re.compile(r"^\d|\b(?:place|court|street|st|avenue|ave|road|rd|drive|dr|suite|boulevard|blvd|floor|way|"
                     r"lane|parkway|pkwy|plaza|square|highway|p\.?o\.? box|building|tower|centre|center)\b\.?$", re.I)


def org_ok(text: str) -> bool:
    t = " ".join(text.split())
    n = norm_org(t)
    return bool(n) and n not in GENERIC_ORG and not ADDRESS.search(t) and len(n) > 1


_nlp = None


def nlp():
    global _nlp
    if _nlp is None:
        import spacy
        try:
            _nlp = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer", "tagger", "attribute_ruler"])
        except OSError:
            raise SystemExit("spaCy model missing: python -m spacy download en_core_web_sm")
        _nlp.max_length = 2_000_000
    return _nlp


def chunk_entities(chunks: list[dict]) -> tuple[list[dict], int]:
    """spaCy NER over chunk texts -> entity rows; returns (rows, number of PERSON mentions dropped)."""
    rows, persons = [], 0
    for c, doc in zip(chunks, nlp().pipe([c["text"][:6000] for c in chunks], batch_size=64)):
        seen = set()
        for e in doc.ents:
            if e.label_ == "PERSON":
                persons += 1
                continue
            if e.label_ not in KEEP:
                continue
            t = " ".join(e.text.split())
            n = norm_org(t) if e.label_ == "ORG" else t.lower()
            if not n or len(t) > 80 or (e.label_ == "ORG" and (n in GENERIC_ORG or len(n) < 2)):
                continue
            if (e.label_, n) in seen:
                continue
            seen.add((e.label_, n))
            rows.append({"doc_id": c["doc_id"], "chunk_id": c["chunk_id"], "text": t, "norm": n,
                         "label": e.label_, "method": "spacy"})
    return rows, persons


def parties(text: str) -> list[dict]:
    """Parties from the preamble: an ORG entity right before a defined role, else ORGs after 'between'."""
    pre = text[:4000]
    ents = [e for e in nlp()(pre).ents if e.label_ == "ORG" and org_ok(e.text)]
    out, used = [], set()
    for m in ROLE_RE.finditer(pre):
        role = m.group(1).strip()
        before = [e for e in ents if e.end_char <= m.start() and m.start() - e.end_char < 250]
        if not before:
            continue
        e = before[-1]
        n = norm_org(e.text)
        if n and n not in used and norm_org(role) not in GENERIC_ORG | {n}:
            out.append({"name": " ".join(e.text.split()), "norm": n, "role": role})
            used.add(n)
        elif n and n not in used:
            out.append({"name": " ".join(e.text.split()), "norm": n, "role": ""})
            used.add(n)
    if len(out) < 2:
        m = re.search(r"\b(?:by and between|between|by and among|among)\b", pre, re.I)
        if m:
            for e in ents:
                n = norm_org(e.text)
                if e.start_char > m.end() and n not in used and len(out) < 4:
                    out.append({"name": " ".join(e.text.split()), "norm": n, "role": ""})
                    used.add(n)
    return out[:6]


def governing_law(text: str) -> tuple[str | None, str | None]:
    votes, evidence = Counter(), {}
    for m in re.finditer(r"govern|constru|interpret", text, re.I):
        win = text[max(0, m.start() - 300): m.end() + 300]
        for lm in LAW_RE.finditer(win):
            j = re.sub(r"\s+(?:and|without|excluding|applicable|as|in|to|which|that)$", "", lm.group(1).strip())
            j = LAW_NORM.get(j.lower(), j)
            if j.lower() in {"the", "any", "such", "this", "each", "all"}:
                continue
            votes[j] += 1
            evidence.setdefault(j, " ".join(win.split())[:400])
    if not votes:
        return None, None
    j = votes.most_common(1)[0][0]
    return j, evidence[j]


def effective_date(text: str) -> str | None:
    m = DATE_RE.search(text[:3000])
    if not m:
        return None
    import pandas as pd
    raw = re.sub(r"(\d)(st|nd|rd|th)", r"\1", m.group(0)).replace("day of", "")
    d = pd.to_datetime(" ".join(raw.split()), errors="coerce")
    return None if pd.isna(d) else d.date().isoformat()


def is_amendment(text: str, title: str) -> bool:
    return bool(re.search(r"\bamendment\b", title, re.I) or
                re.search(r"\bamendment\s+(?:no\.?|number)?\s*\d*\s*(?:to|of)\b", text[:1500], re.I))


def party_relations(doc_id: str, chunks: list[dict], plist: list[dict]) -> list[dict]:
    """Verb relations between two parties inside one sentence, e.g. 'NETGEAR appoints Distributor ...'."""
    names = {}
    for p in plist:
        for alias in {p["role"], p["name"].split(",")[0]} - {""}:
            if len(alias) >= 3:
                names[alias] = p["norm"]
    if len(set(names.values())) < 2:
        return []
    alias_re = "|".join(sorted(map(re.escape, names), key=len, reverse=True))
    pat = re.compile(rf"\b({alias_re})\b\s+(?:hereby\s+|shall\s+|will\s+|agrees\s+to\s+|may\s+)*"
                     rf"(\w+)\b[^.;]{{0,120}}?\b({alias_re})\b")
    out, seen = [], set()
    for c in chunks:
        for m in pat.finditer(c["text"]):
            h, v, t = names[m.group(1)], m.group(2).lower(), names[m.group(3)]
            rel = next((r for k, r in VERBS.items() if v.startswith(k)), None)
            if not rel or h == t or (h, rel, t) in seen:
                continue
            seen.add((h, rel, t))
            out.append({"head": h, "head_type": "ORG", "rel": rel, "tail": t, "tail_type": "ORG",
                        "doc_id": doc_id, "chunk_id": c["chunk_id"], "evidence": m.group(0)[:300], "method": "rule"})
    return out


def doc_level(doc_id: str, text: str, title: str, chunks: list[dict]) -> dict:
    plist = parties(text)
    law, law_ev = governing_law(text)
    date = effective_date(text)
    amend = is_amendment(text, title)
    first = chunks[0]["chunk_id"] if chunks else None
    rels = []
    for p in plist:
        rels.append({"head": doc_id, "head_type": "DOC", "rel": "PARTY", "tail": p["norm"], "tail_type": "ORG",
                     "doc_id": doc_id, "chunk_id": first, "evidence": p["name"], "method": "rule"})
        if p["role"]:
            rels.append({"head": p["norm"], "head_type": "ORG", "rel": "DEFINED_AS", "tail": p["role"],
                         "tail_type": "ROLE", "doc_id": doc_id, "chunk_id": first, "evidence": p["name"],
                         "method": "rule"})
    if law:
        rels.append({"head": doc_id, "head_type": "DOC", "rel": "GOVERNED_BY", "tail": law, "tail_type": "JURISDICTION",
                     "doc_id": doc_id, "chunk_id": None, "evidence": law_ev, "method": "rule"})
    if date:
        rels.append({"head": doc_id, "head_type": "DOC", "rel": "EFFECTIVE_ON", "tail": date, "tail_type": "DATE",
                     "doc_id": doc_id, "chunk_id": first, "evidence": "", "method": "rule"})
    rels += party_relations(doc_id, chunks, plist)
    ents = [{"doc_id": doc_id, "chunk_id": first, "text": p["name"], "norm": p["norm"], "label": "PARTY",
             "method": "rule"} for p in plist]
    return {"parties": plist, "governing_law": law, "effective_date": date, "is_amendment": amend,
            "relations": rels, "entities": ents}

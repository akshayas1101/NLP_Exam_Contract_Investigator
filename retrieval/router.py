"""Adaptive routing: decide per question which retrievers to trust and how much (requirement B).

The router looks at the question and at the entities the graph recognises in it, picks a route and
returns fusion weights for BM25 / dense / graph, whether to restrict retrieval to the graph's candidate
documents, and how many chunks per document to keep. Every decision carries a human-readable reason
(shown in the app and logged for the failure analysis).

Routes
  entity_filter  named party / jurisdiction / document + 'which/among/all contracts' -> filter to
                 graph candidates, then rank inside them; one chunk per document (list-type answers)
  entity         named party or document -> graph boosted, BM25 + dense still searched globally
  exact          quoted phrases, section numbers, defined terms -> BM25 boosted
  temporal       dates, terms, expiry, renewal -> BM25 + dense, dates matter as exact tokens
  semantic       paraphrased question without names -> dense boosted
"""
from __future__ import annotations

import re

# questions about a SET of documents (one chunk per document is then enough)
LIST_CUES = re.compile(r"\b(among|compare|list|all (?:the )?(?:contracts|agreements|ndas)|which (?:contracts|agreements|ndas|documents)|"
                       r"any (?:of the )?contracts|contracts (?:that|which|involving|with|in))\b", re.I)
# quoted phrases, section/clause references, numbered clauses (not ALL-CAPS: company names are often upper-case)
EXACT_CUES = re.compile(r"[\"“”]|\b(?:section|clause|article|exhibit|schedule)\s+\d|\b\d+\.\d+\b")
TEMPORAL_CUES = re.compile(r"\b(when|date|dated|expire|expiry|expiration|term|renew|renewal|until|effective|"
                           r"signed|anniversary|years?|months?|days?|19\d\d|20\d\d)\b", re.I)


def route(query: str, m: dict) -> dict:
    has_ent = bool(m["orgs"] or m["laws"] or m["doc_ids"])
    is_list = bool(LIST_CUES.search(query))
    if has_ent and (is_list or m["laws"] or m["doc_ids"]):
        return {"route": "entity_filter", "weights": {"bm25": 1.0, "dense": 1.0, "graph": 2.0}, "filter": True,
                "per_doc": 1 if is_list else 4,
                "reason": (f"names {_ents(m)} and asks about a set of contracts" if is_list else f"names {_ents(m)}")
                          + " -> search only inside the documents linked to them in the entity graph"}
    if has_ent:
        return {"route": "entity", "weights": {"bm25": 1.0, "dense": 1.0, "graph": 2.0}, "filter": False,
                "per_doc": 3, "reason": f"names {_ents(m)} -> boost documents linked to them in the graph"}
    if EXACT_CUES.search(query):
        return {"route": "exact", "weights": {"bm25": 1.5, "dense": 1.0, "graph": 0.0}, "filter": False,
                "per_doc": 3, "reason": "quoted text, section numbers or defined terms -> keyword search (BM25) boosted"}
    if TEMPORAL_CUES.search(query):
        return {"route": "temporal", "weights": {"bm25": 1.2, "dense": 1.0, "graph": 0.0}, "filter": False,
                "per_doc": 3, "reason": "asks about dates or durations -> BM25 (exact dates/numbers) and dense together"}
    return {"route": "semantic", "weights": {"bm25": 0.7, "dense": 1.5, "graph": 0.0}, "filter": False,
            "per_doc": 3, "reason": "paraphrased question without names -> semantic (dense) search boosted"}


def _ents(m: dict) -> str:
    parts = [*m["orgs"], *(f"{j} law" for j in m["laws"]), *m["doc_ids"]]
    return ", ".join(parts[:5])

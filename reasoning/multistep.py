"""Multi-step retrieval (requirement D).

Step 1  retrieve with the adaptive router (Phase 3).
Step 2  decompose: list questions ('Among contracts governed by Texas law, which contain X?') and
        comparisons ('Compare the governing law and expiration of ...') are split into aspects; every
        candidate document is searched separately for every aspect, so no document is lost because
        the top-k is full. The best chunk's reranker score says whether the aspect is present.
Step 3  follow links: documents connected to the top results in the entity graph (AMENDS,
        OVERLAPS_WITH, CONTAINS) are searched with the same question (an amendment brings its agreement).
Step 4  order by time when the question asks about change, or when amended documents are involved.
Every step is written to a trace (shown in the app, used in the report).
"""
from __future__ import annotations

import re

LIST_Q = re.compile(r"\b(?:which|that)\s+(?:contain|include|have|has|grant|give|require|provide)s?\s+"
                    r"(?:an?\s+|the\s+|any\s+)?(.+?)(?:\s+clauses?|\s+provisions?)?\s*\??$", re.I)
COMPARE_Q = re.compile(r"\bcompare\s+(?:the\s+)?(.+?)\s+(?:of|in|across|between)\b", re.I)
CHANGE_Q = re.compile(r"\b(change|changed|over time|amend|amended|amendment|before|after|later|earlier|still|"
                      r"which .* apply|supersede)\b", re.I)


# topic words -> the clause to look for in every document of a multi-document question
TOPICS = [(r"\b(law|governed|governing|jurisdiction|courts?)\b", "governing law"),
          (r"\b(expire|expiry|expiration|term|duration|renew\w*)\b", "term and expiration"),
          (r"\b(exclusiv\w*|only distributor|sole)\b", "exclusivity"),
          (r"\b(territor\w*)\b", "territory"),
          (r"\b(pay\w*|invoic\w*|fees?|price)\b", "payment terms"),
          (r"\b(terminat\w*)\b", "termination"),
          (r"\b(assign\w*)\b", "assignment"),
          (r"\b(liabilit\w*|indemn\w*)\b", "limitation of liability"),
          (r"\b(confidential\w*)\b", "confidentiality")]


# how each topic is usually worded in a contract (better keyword + embedding match than the bare label)
TOPIC_QUERY = {
    "governing law": "governing law: this agreement shall be governed by and construed under the laws of the state of",
    "term and expiration": "term of agreement: this agreement shall remain in effect for an initial term and expire",
    "expiration": "term of agreement: this agreement shall remain in effect for an initial term and expire",
    "exclusivity": "exclusive appointment: the only and exclusive distributor in the territory",
    "territory": "territory means the following countries or region",
    "payment terms": "payment terms: invoices shall be paid within days",
    "termination": "termination: either party may terminate this agreement upon notice",
    "assignment": "assignment: may not assign this agreement without prior written consent",
    "limitation of liability": "limitation of liability: in no event shall liability exceed",
    "confidentiality": "confidential information shall not be disclosed",
}


def topic_aspects(query: str) -> list[str]:
    return [a for pat, a in TOPICS if re.search(pat, query, re.I)][:3]


def aspects_of(query: str) -> list[str]:
    m = COMPARE_Q.search(query)
    if m:
        parts = re.split(r",\s*|\s+and\s+", m.group(1))
        return [p.strip() for p in parts if len(p.strip()) > 2]
    m = LIST_Q.search(query)
    if m:
        return [m.group(1).strip()]
    return []


def search_in_docs(retriever, query: str, docs: set[str], k: int = 2, rerank: bool = True,
                   rerank_query: str | None = None) -> list[dict]:
    """BM25 + dense restricted to `docs`, fused with RRF, optionally reranked (with rerank_query if given)."""
    runs = {"bm25": retriever.bm25.search(query, 30, allowed=retriever._mask("bm25", docs)),
            "dense": retriever.dense.search(query, 30, allowed=retriever._mask("dense", docs))}
    fused: dict[str, float] = {}
    src: dict[str, dict] = {}
    for name, hits in runs.items():
        for rank, (cid, _) in enumerate(hits, 1):
            if cid in retriever.chunks:
                fused[cid] = fused.get(cid, 0) + 1 / (60 + rank)
                src.setdefault(cid, {})[name] = rank
    order = sorted(fused, key=lambda c: -fused[c])[:10]
    scores = {c: fused[c] for c in order}
    if rerank and order:
        s = retriever.reranker.predict([(rerank_query or query, retriever.chunks[c]["text"][:2000]) for c in order],
                                       show_progress_bar=False)
        scores = {c: float(v) for c, v in zip(order, s)}
        order = sorted(order, key=lambda c: -scores[c])
    return [retriever._hit(c, scores[c], src.get(c, {})) for c in order[:k]]


def is_list_question(query: str) -> bool:
    return bool(LIST_Q.search(query)) and bool(re.search(r"\b(among|which contracts|which agreements|which ndas)\b",
                                                         query, re.I))


CLAUSE_Q = re.compile(r"\b(?:contain|include|have|has|give|gives|require|requires|provide)s?\s+(?:an?\s+|the\s+|any\s+)?"
                      r"(.+?)(?:\s+clauses?|\s+provisions?)?\s*\??$", re.I)


def clause_topic(query: str) -> str:
    m = CLAUSE_Q.search(query)
    return m.group(1) if m else query


def investigate(retriever, query: str, k: int = 8, max_docs: int = 12, hyde=None) -> dict:
    """hyde: optional function topic -> one typical contract sentence about it (written by the LLM).
    Searching with what such a clause usually SAYS finds clauses whose wording differs from the
    question ('covenant not to sue' vs 'shall not challenge the validity of the marks')."""
    trace, hits = [], []
    r1 = retriever.search(query, k=k, mode="auto", rerank=True)
    hits += r1["hits"]
    cov_hits: list[dict] = []
    zoom_hits: list[dict] = []
    top_docs = list(dict.fromkeys(h["doc_id"] for h in r1["hits"]))
    trace.append({"step": 1, "action": "retrieve", "route": r1["plan"]["route"], "reason": r1["plan"]["reason"],
                  "entities": r1["entities"], "docs": top_docs})
    if is_list_question(query):
        max_docs = 30                        # set questions: check every candidate contract

    # step 1b: zoom in - when the question is about one or two specific contracts, search INSIDE them with
    # the full question (the global search finds the right contract, but often its cover page, not the clause)
    targets = list(r1["entities"].get("doc_ids") or [])
    cand0 = r1["candidate_docs"]
    if not targets and cand0 and len(cand0) <= 2:
        targets = list(cand0)
    if not targets and r1["plan"]["route"] in ("entity", "entity_filter") and top_docs:
        targets = top_docs[:1]
    if targets and not is_list_question(query):
        for d in targets[:2]:
            zoom_hits += search_in_docs(retriever, query, {d}, k=3)
        hyde_text = hyde(clause_topic(query)) if hyde else None
        if hyde_text:
            for d in targets[:2]:
                zoom_hits += search_in_docs(retriever, hyde_text, {d}, k=2, rerank_query=hyde_text)
            trace.append({"step": "1c", "action": "search with a typical clause written by the LLM (HyDE)",
                          "text": hyde_text[:200]})
        trace.append({"step": "1b", "action": "search inside the target contract(s)", "docs": targets[:2],
                      "chunks": [f"{h['doc_id']} p.{h['page']} {h['section'][:40]} ({h['score']:.2f})" for h in zoom_hits]})

    # step 2: decomposition into aspects x documents
    aspects = aspects_of(query)
    coverage = []
    cand = r1["candidate_docs"]
    multi_doc = (cand and len(cand) > 1) or len(top_docs) > 1
    if not aspects:
        aspects = topic_aspects(query)       # e.g. 'Which law applies ...' -> look for 'governing law' in each document
    aspect_text: dict[str, str] = {}
    if aspects and (cand or top_docs):
        docs = (cand or top_docs)[:max_docs]
        for d in docs:
            for a in aspects:
                # rerank with the clause description itself: the full question ('Among contracts governed by
                # Texas law ...') scores every single clause as irrelevant
                desc = aspect_text.setdefault(a, TOPIC_QUERY.get(a) or (hyde(a) if hyde else None) or a)
                best = search_in_docs(retriever, desc, {d}, k=2, rerank_query=desc)
                if best:
                    cov_hits += best          # two chunks: e.g. a main-agreement clause AND an exhibit clause
                    coverage.append({"doc_id": d, "aspect": a, "chunk_id": best[0]["chunk_id"],
                                     "page": best[0]["page"], "score": best[0]["score"],
                                     "present": best[0]["score"] > -2})
        trace.append({"step": 2, "action": "decompose", "aspects": aspects, "docs_searched": docs,
                      "present": [f"{c['doc_id']}: {c['aspect']}" for c in coverage if c["present"]]})

    # step 3: follow document links in the entity graph. AMENDS / CONTAINS are always followed;
    # OVERLAPS_WITH only between documents of the same parties (otherwise it is just a shared template,
    # e.g. two unrelated NDAs). Not when the question names its documents explicitly.
    linked = []
    named = set(r1["entities"].get("doc_ids") or [])
    parties = {d: set(retriever.graph.docs.get(d, {}).get("party_norms") or []) for d in top_docs[:3]}
    for d in ([] if named else top_docs[:3]):
        for n in sorted(retriever.graph.neighbours(d)):
            rels = {x.split()[1] for x in _links(retriever, d) if n in x.split()}
            shared = parties.get(d, set()) & set(retriever.graph.docs.get(n, {}).get("party_norms") or [])
            if rels <= {"OVERLAPS_WITH"} and not shared:
                continue
            if n not in top_docs and n not in linked:
                linked.append(n)
    if linked:
        for n in linked[:4]:
            hits += search_in_docs(retriever, query, {n}, k=2)
        trace.append({"step": 3, "action": "follow graph links", "from": top_docs[:3], "to": linked[:4],
                      "relations": [r for d in top_docs[:3] for r in _links(retriever, d)]})

    # step 4: temporal ordering
    all_docs = list(dict.fromkeys(h["doc_id"] for h in hits))
    dates = {r["doc_id"]: r["effective_date"] for r in retriever.con.execute(
        f"SELECT doc_id, effective_date FROM documents WHERE doc_id IN ({','.join('?' * len(all_docs))})", all_docs)}
    if CHANGE_Q.search(query) or linked:
        timeline = sorted(((dates.get(d) or "unknown"), d) for d in all_docs)
        trace.append({"step": 4, "action": "order by effective date", "timeline": [f"{t}: {d}" for t, d in timeline]})

    # merge: unique chunks, at most 3 per document, keep order of discovery
    # order: best first-step hits, then the clause found in each document, then the rest
    ordered = zoom_hits + r1["hits"][:4] + cov_hits + hits[4:]
    seen, per_doc, merged = set(), {}, []
    for h in ordered:
        if h["chunk_id"] in seen or per_doc.get(h["doc_id"], 0) >= 4:
            continue
        seen.add(h["chunk_id"]); per_doc[h["doc_id"]] = per_doc.get(h["doc_id"], 0) + 1
        merged.append(h)
    scores = [h["score"] for h in r1["hits"]] + [c["score"] for c in coverage] + [h["score"] for h in zoom_hits]
    return {"hits": merged[:40 if is_list_question(query) else 16], "trace": trace, "coverage": coverage, "dates": dates, "named_docs": sorted(named),
            "candidate_docs": r1["candidate_docs"], "first": r1, "best_score": max(scores, default=None),
            "is_list": is_list_question(query), "targets": targets}


def _links(retriever, d: str) -> list[str]:
    out = []
    n = f"doc:{d}"
    g = retriever.graph.g
    if n in g:
        for _, v, a in g.out_edges(n, data=True):
            if v.startswith("doc:"):
                out.append(f"{d} {a['rel']} {v[4:]}")
        for u, _, a in g.in_edges(n, data=True):
            if u.startswith("doc:"):
                out.append(f"{u[4:]} {a['rel']} {d}")
    return out

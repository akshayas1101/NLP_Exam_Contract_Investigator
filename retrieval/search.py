"""One entry point for all retrieval: Retriever.search(query, mode=...).

modes: bm25 | dense | graph | hybrid (equal-weight RRF of the three, no routing) | auto (router decides)
rerank=True re-scores the fused top candidates with a cross-encoder (transformer task, requirement C).
Every hit: chunk_id, doc_id, text, page, section, score, sources (which retrievers found it and at what rank).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from docproc.common import ROOT, connect, load_cfg  # noqa: E402
from retrieval.bm25 import BM25  # noqa: E402
from retrieval.dense import Dense  # noqa: E402
from retrieval.graph import EntityGraph  # noqa: E402
from retrieval.router import route  # noqa: E402

RRF_K = 60


class Retriever:
    def __init__(self, db: str | None = None, index_dir: str | None = None, model: str | None = None,
                 index_type: str | None = None, reranker: str | None = None):
        cfg = load_cfg()
        rc = cfg["retrieval"]
        self.cfg = cfg
        self.con = connect(db)
        self.index_dir = Path(index_dir) if index_dir else ROOT / "data/processed/index"
        self.bm25 = BM25.load(self.index_dir / "bm25.pkl")
        self.dense = Dense(model or rc["embedding_model"], self.index_dir, index_type or rc["index"])
        if not self.dense.ids:
            raise SystemExit(f"no embeddings for {self.dense.model_name} - run retrieval/build_index.py "
                             f"--model {self.dense.model_name}")
        self.graph = EntityGraph(self.con)
        self.reranker_name = reranker or rc["reranker"]
        self._reranker = None
        self.chunks = {r["chunk_id"]: dict(r) for r in self.con.execute(
            "SELECT chunk_id, doc_id, seq, text, page, section FROM chunks WHERE indexed_at IS NOT NULL")}
        self._doc_of_bm25 = np.array([self.chunks.get(c, {}).get("doc_id", "") for c in self.bm25.ids])
        self._doc_of_dense = np.array([self.chunks.get(c, {}).get("doc_id", "") for c in self.dense.ids])

    # ------------------------------------------------------------ helpers
    @property
    def reranker(self):
        if self._reranker is None:
            import torch
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(self.reranker_name, device="cuda" if torch.cuda.is_available() else "cpu")
        return self._reranker

    def _mask(self, which: str, docs: set[str] | None):
        if docs is None:
            return None
        arr = self._doc_of_bm25 if which == "bm25" else self._doc_of_dense
        return np.isin(arr, list(docs))

    def _graph_hits(self, query: str, cand: set[str] | None, k: int) -> list[tuple[str, float]]:
        """Chunks of candidate documents, ranked by BM25 inside them; best chunk of every document first."""
        if not cand:
            return []
        ranked = self.bm25.search(query, k=max(k * 5, 200), allowed=self._mask("bm25", cand))
        best, rest, seen = [], [], set()
        for cid, s in ranked:
            d = self.chunks[cid]["doc_id"]
            (rest if d in seen else best).append((cid, s))
            seen.add(d)
        # candidate documents without any keyword hit still appear (their first chunk)
        for d in sorted(cand - seen):
            first = next((c for c, v in self.chunks.items() if v["doc_id"] == d and v["seq"] == 0), None)
            if first:
                best.append((first, 0.0))
        return (best + rest)[:k]

    def _hit(self, cid: str, score: float, sources: dict) -> dict:
        c = self.chunks[cid]
        return {"chunk_id": cid, "doc_id": c["doc_id"], "page": c["page"], "section": c["section"],
                "text": c["text"], "score": round(float(score), 5), "sources": sources}

    # ------------------------------------------------------------ main
    def search(self, query: str, k: int | None = None, mode: str = "auto", rerank: bool = True,
               depth: int = 50) -> dict:
        k = k or self.cfg["retrieval"]["top_k"]
        t0 = time.time()
        m = self.graph.match(query)
        cand = self.graph.candidates(m)
        if mode == "bm25":
            plan = {"route": "bm25 only", "weights": {"bm25": 1}, "filter": False, "per_doc": 99, "reason": "fixed mode"}
        elif mode == "dense":
            plan = {"route": "dense only", "weights": {"dense": 1}, "filter": False, "per_doc": 99, "reason": "fixed mode"}
        elif mode == "graph":
            plan = {"route": "graph only", "weights": {"graph": 1}, "filter": False, "per_doc": 99, "reason": "fixed mode"}
        elif mode == "hybrid":
            plan = {"route": "hybrid (equal RRF)", "weights": {"bm25": 1, "dense": 1, "graph": 1}, "filter": False,
                    "per_doc": 99, "reason": "fixed mode"}
        else:
            plan = route(query, m)
        restrict = cand if plan.get("filter") and cand else None

        runs: dict[str, list[tuple[str, float]]] = {}
        w = plan["weights"]
        if w.get("bm25"):
            runs["bm25"] = self.bm25.search(query, depth, allowed=self._mask("bm25", restrict))
        if w.get("dense"):
            runs["dense"] = self.dense.search(query, depth, allowed=self._mask("dense", restrict))
        if w.get("graph"):
            runs["graph"] = self._graph_hits(query, cand, depth)

        fused: dict[str, float] = {}
        sources: dict[str, dict] = {}
        for name, hits in runs.items():
            for rank, (cid, s) in enumerate(hits, 1):
                if cid not in self.chunks:
                    continue
                fused[cid] = fused.get(cid, 0.0) + w[name] / (RRF_K + rank)
                sources.setdefault(cid, {})[name] = rank
        order = sorted(fused, key=lambda c: -fused[c])

        if rerank and order:
            pool = order[:max(30, k * 3)]
            scores = self.reranker.predict([(query, self.chunks[c]["text"][:2000]) for c in pool], batch_size=32,
                                           show_progress_bar=False)
            rr = sorted(zip(pool, scores), key=lambda x: -x[1])
            order = [c for c, _ in rr] + order[len(pool):]
            final_score = {c: float(s) for c, s in rr}
        else:
            final_score = fused

        out, per_doc = [], {}
        cap = plan.get("per_doc", 99)
        for cid in order:
            d = self.chunks[cid]["doc_id"]
            if per_doc.get(d, 0) >= cap:
                continue
            per_doc[d] = per_doc.get(d, 0) + 1
            out.append(self._hit(cid, final_score.get(cid, fused.get(cid, 0.0)), sources.get(cid, {})))
            if len(out) >= k:
                break
        return {"query": query, "mode": mode, "plan": plan, "entities": m,
                "candidate_docs": sorted(cand) if cand is not None else None,
                "hits": out, "latency_ms": round(1000 * (time.time() - t0), 1)}


def ranked_docs(result: dict) -> list[str]:
    seen, out = set(), []
    for h in result["hits"]:
        if h["doc_id"] not in seen:
            seen.add(h["doc_id"]); out.append(h["doc_id"])
    return out


if __name__ == "__main__":
    import argparse
    import json
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="try a query: python retrieval/search.py \"Which contracts involve NETGEAR?\"")
    ap.add_argument("query")
    ap.add_argument("--mode", default="auto")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--no-rerank", action="store_true")
    a = ap.parse_args()
    r = Retriever().search(a.query, k=a.k, mode=a.mode, rerank=not a.no_rerank)
    print(json.dumps({k: r[k] for k in ("plan", "entities", "candidate_docs", "latency_ms")}, indent=1))
    for i, h in enumerate(r["hits"], 1):
        print(f"\n[{i}] {h['doc_id']} p.{h['page']} | {h['section'][:60]} | score {h['score']} | {h['sources']}")
        print("    " + h["text"][:300])

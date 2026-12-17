"""Retrieval evaluation on the frozen queries (eval/queries.jsonl).

  python eval/eval_retrieval.py                          # all modes, default settings
  python eval/eval_retrieval.py --modes auto --tag hnsw --index-type hnsw     # experiments (Phase 7)
  python eval/eval_retrieval.py --model sentence-transformers/all-MiniLM-L6-v2 --tag minilm

Document-level metrics (a query is about contracts; chunks are mapped to their document, first hit counts):
  Recall@k (share of relevant documents in the top k), Hit@k, MRR, nDCG@10, mean latency.
Modes: bm25, dense, graph, hybrid (equal-weight RRF), auto (router), auto+rerank (router + cross-encoder).
Writes results/retrieval/<tag>.json and results/retrieval/<tag>_per_query.jsonl (routing decisions, misses).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from docproc.common import ROOT, utf8_stdout  # noqa: E402
from retrieval.search import Retriever, ranked_docs  # noqa: E402

KS = (1, 3, 5, 10)


def metrics(ranked: list[str], rel: set[str]) -> dict:
    out = {}
    for k in KS:
        top = ranked[:k]
        out[f"recall@{k}"] = len(rel & set(top)) / len(rel)
        out[f"hit@{k}"] = float(bool(rel & set(top)))
    rr = next((1 / (i + 1) for i, d in enumerate(ranked) if d in rel), 0.0)
    out["mrr"] = rr
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(ranked[:10]) if d in rel)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(rel), 10)))
    out["ndcg@10"] = dcg / idcg
    return out


def main() -> None:
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="bm25,dense,graph,hybrid,auto,auto+rerank")
    ap.add_argument("--queries", default="eval/queries.jsonl", help="eval/dev_queries.jsonl for tuning")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--model")
    ap.add_argument("--index-type")
    ap.add_argument("--db")
    ap.add_argument("--index-dir")
    ap.add_argument("--depth", type=int, default=20, help="hits retrieved per query")
    a = ap.parse_args()

    qs = [json.loads(l) for l in open(ROOT / a.queries, encoding="utf-8") if l.strip()]
    r = Retriever(db=a.db, index_dir=a.index_dir, model=a.model, index_type=a.index_type)
    canon = {x["doc_id"]: (x["canonical_id"] or x["doc_id"]) for x in r.con.execute("SELECT doc_id, canonical_id FROM documents")}
    qs = [q for q in qs if q["relevant_docs"]]
    print(f"{len(qs)} queries with relevant documents | model {r.dense.model_name} | index {r.dense.index_type}")

    results, per_query = {}, []
    for mode in a.modes.split(","):
        base, rerank = (mode.split("+")[0], mode.endswith("+rerank"))
        agg, by_type, lat = defaultdict(float), defaultdict(lambda: defaultdict(float)), []
        n_type = defaultdict(int)
        for q in qs:
            rel = {canon.get(d, d) for d in q["relevant_docs"]}
            res = r.search(q["query"], k=a.depth, mode=base, rerank=rerank)
            ranked = ranked_docs(res)
            m = metrics(ranked, rel)
            lat.append(res["latency_ms"])
            for k_, v in m.items():
                agg[k_] += v
                by_type[q["type"]][k_] += v
            n_type[q["type"]] += 1
            per_query.append({"mode": mode, "id": q["id"], "type": q["type"], "query": q["query"],
                              "relevant": sorted(rel), "top5": ranked[:5], "recall@5": m["recall@5"], "mrr": m["mrr"],
                              "route": res["plan"]["route"], "reason": res["plan"]["reason"],
                              "entities": res["entities"]})
        n = len(qs)
        results[mode] = {k_: round(v / n, 4) for k_, v in agg.items()}
        results[mode]["latency_ms"] = round(sum(lat) / n, 1)
        results[mode]["by_type"] = {t: {k_: round(v / n_type[t], 3) for k_, v in d.items() if k_ in ("recall@5", "mrr")}
                                    for t, d in by_type.items()}
        print(f"  {mode:12s} R@1 {results[mode]['recall@1']:.3f}  R@5 {results[mode]['recall@5']:.3f}  "
              f"R@10 {results[mode]['recall@10']:.3f}  MRR {results[mode]['mrr']:.3f}  "
              f"nDCG@10 {results[mode]['ndcg@10']:.3f}  {results[mode]['latency_ms']:.0f} ms")

    out = ROOT / "results/retrieval"
    out.mkdir(parents=True, exist_ok=True)
    meta = {"tag": a.tag, "model": r.dense.model_name, "index": r.dense.index_type, "db": a.db or "default",
            "n_queries": len(qs)}
    (out / f"{a.tag}.json").write_text(json.dumps({"meta": meta, "results": results}, indent=2), encoding="utf-8")
    with open(out / f"{a.tag}_per_query.jsonl", "w", encoding="utf-8") as f:
        for p in per_query:
            f.write(json.dumps(p) + "\n")

    best = max(results, key=lambda m: results[m]["mrr"])
    print(f"\nrecall@5 by query type ({best}):")
    for t, d in sorted(results[best]["by_type"].items()):
        print(f"  {t:14s} R@5 {d['recall@5']:.3f}  MRR {d['mrr']:.3f}")
    print(f"\nwrote {out / (a.tag + '.json')}")


if __name__ == "__main__":
    main()

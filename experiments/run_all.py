"""All experiments for requirement G, unattended and resumable (finished runs are skipped).

  python experiments/run_all.py            # everything (about 2 hours, mostly the LLM runs)
  python experiments/run_all.py --only retrieval   # the fast part (about 15-20 minutes)
  python experiments/run_all.py --summary  # only rebuild results/experiments/summary.md

Retrieval experiments (59 test queries, Recall@k / MRR / nDCG / latency):
  R1 embedding model   bge-small (default) vs all-MiniLM-L6-v2 vs bge-base
  R2 index             exact (flat) vs approximate (HNSW)
  R3 chunk size        256 / 512 / 1024 tokens, and 512 fixed windows (no clause boundaries)
  R4 retrieval depth   Recall@1/3/5/10 curve (already in every run)
Answer experiments (60 test queries, accuracy / abstention / citations / latency):
  A1 LLM size          qwen2.5:1.5b / 3b / 7b
  A2 context length    2048 vs 4096 tokens
  A3 ablations         without verification / without multi-step / without conflict detection
The test queries are only evaluated here, never tuned on (tuning used eval/dev_queries.jsonl).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RET, ANS, OUT = ROOT / "results/retrieval", ROOT / "results/answers", ROOT / "results/experiments"
PY = sys.executable
LOG = OUT / "log.txt"

RETRIEVAL = [
    # (tag, commands to run before, eval_retrieval arguments)
    ("emb_minilm", [["retrieval/build_index.py", "--model", "sentence-transformers/all-MiniLM-L6-v2"]],
     ["--model", "sentence-transformers/all-MiniLM-L6-v2", "--modes", "dense,auto+rerank"]),
    ("emb_bge_base", [["retrieval/build_index.py", "--model", "BAAI/bge-base-en-v1.5"]],
     ["--model", "BAAI/bge-base-en-v1.5", "--modes", "dense,auto+rerank"]),
    ("index_hnsw", [], ["--index-type", "hnsw", "--modes", "dense,auto+rerank"]),
    ("index_flat", [], ["--index-type", "flat", "--modes", "dense,auto+rerank"]),
]
for size, extra in (("256", []), ("1024", []), ("512_fixed", ["--no-clauses"]), ("512", [])):
    db, idx = f"data/processed/chunks_{size}.sqlite", f"data/processed/index_{size}"
    n = size.split("_")[0]
    RETRIEVAL.append((f"chunk_{size}",
                      [["docproc/build_corpus.py", "--db", db, "--chunk-size", n, "--skip-nlp", *extra],
                       ["retrieval/build_index.py", "--db", db, "--index-dir", idx]],
                      ["--db", db, "--index-dir", idx, "--modes", "bm25,dense,hybrid"]))

ANSWERS = [
    ("llm_1.5b", ["--llm", "qwen2.5:1.5b"]),
    ("llm_3b", ["--llm", "qwen2.5:3b"]),
    ("ctx_2048", ["--llm", "qwen2.5:7b", "--ctx", "2048"]),
    ("abl_no_verify", ["--llm", "qwen2.5:7b", "--no-verify"]),
    ("abl_no_multistep", ["--llm", "qwen2.5:7b", "--no-multistep"]),
    ("abl_no_conflicts", ["--llm", "qwen2.5:7b", "--no-conflicts"]),
]


def log(msg: str) -> None:
    line = f"[{dt.datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(args: list[str]) -> bool:
    log("  $ python " + " ".join(args))
    r = subprocess.run([PY, *args], cwd=ROOT)
    if r.returncode != 0:
        log(f"  !! failed (exit {r.returncode}) - continuing with the next experiment")
    return r.returncode == 0


def summary() -> None:
    def ret(tag):
        p = RET / f"{tag}.json"
        return json.loads(p.read_text(encoding="utf-8"))["results"] if p.exists() else None

    def ans(tag):
        p = ANS / f"{tag}.json"
        if not p.exists():
            return None
        d = json.loads(p.read_text(encoding="utf-8"))
        rs = ANS / f"{tag}_rescored.json"
        if rs.exists():
            d["accuracy"] = json.loads(rs.read_text(encoding="utf-8"))["accuracy_rescored"]
        return d

    L = ["# Experiment results (test set)", "",
         f"Generated {dt.datetime.now():%Y-%m-%d %H:%M}. Retrieval: 59 test queries with relevant documents; "
         "answers: 60 test queries. Answer accuracy is the automatic score (see the human review for the final system).", ""]
    L += ["## R1/R2 Embedding model and index (dense alone / full system auto+rerank)", "",
          "| Setting | Dense R@5 | Dense MRR | Dense ms | Auto+rerank R@5 | Auto+rerank MRR | Auto+rerank ms |", "|---|---|---|---|---|---|---|"]
    for tag, name in (("index_flat", "bge-small, flat (default)"), ("emb_minilm", "all-MiniLM-L6-v2, flat"),
                      ("emb_bge_base", "bge-base, flat"), ("index_hnsw", "bge-small, HNSW (approx.)")):
        r = ret(tag)
        if r:
            d, a = r.get("dense", {}), r.get("auto+rerank", {})
            L.append(f"| {name} | {d.get('recall@5', '')} | {d.get('mrr', '')} | {d.get('latency_ms', '')} | "
                     f"{a.get('recall@5', '')} | {a.get('mrr', '')} | {a.get('latency_ms', '')} |")
    L += ["", "## R3 Chunking (BM25 / dense / hybrid R@5 and MRR)", "",
          "| Chunks | BM25 R@5 | BM25 MRR | Dense R@5 | Dense MRR | Hybrid R@5 | Hybrid MRR |", "|---|---|---|---|---|---|---|"]
    for tag, name in (("chunk_256", "256 tokens, clause-aware"), ("chunk_512", "512, clause-aware (default)"),
                      ("chunk_1024", "1024, clause-aware"), ("chunk_512_fixed", "512, fixed windows")):
        r = ret(tag)
        if r:
            L.append(f"| {name} | " + " | ".join(f"{r.get(m, {}).get(k, '')}" for m in ("bm25", "dense", "hybrid")
                                                  for k in ("recall@5", "mrr")) + " |")
    m = ret("main")
    if m:
        L += ["", "## R4 Retrieval depth and retrievers (main run)", "",
              "| Mode | R@1 | R@3 | R@5 | R@10 | MRR | nDCG@10 | ms |", "|---|---|---|---|---|---|---|---|"]
        for mode, v in m.items():
            L.append(f"| {mode} | {v['recall@1']} | {v['recall@3']} | {v['recall@5']} | {v['recall@10']} | "
                     f"{v['mrr']} | {v['ndcg@10']} | {v['latency_ms']} |")
    L += ["", "## A1-A3 Answers: model size, context length, ablations", "",
          "| Run | Accuracy | Abstention P / R | False abst. | Citation prec. | Support | Total s/query |", "|---|---|---|---|---|---|---|"]
    for tag, name in (("final_test", "full system, qwen2.5:7b, 4096 ctx"), ("llm_3b", "qwen2.5:3b"), ("llm_1.5b", "qwen2.5:1.5b"),
                      ("ctx_2048", "7b, 2048 ctx"), ("abl_no_verify", "without verification"),
                      ("abl_no_multistep", "without multi-step"), ("abl_no_conflicts", "without conflict detection")):
        a = ans(tag)
        if a:
            ab = a["abstention"]
            L.append(f"| {name} | {a['accuracy']} | {ab['precision']} / {ab['recall']} | {ab['false_abstentions']} | "
                     f"{a['citation_precision']} | {a['mean_support_rate']} | {a['mean_latency_s']['total_s']} |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nwrote {OUT / 'summary.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["retrieval", "answers"])
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.summary:
        if a.only != "answers":
            for tag, pre, args in RETRIEVAL:
                if (RET / f"{tag}.json").exists():
                    log(f"skip {tag} (done)"); continue
                log(f"== retrieval experiment {tag}")
                if all(run(c) for c in pre):
                    run(["eval/eval_retrieval.py", "--tag", tag, *args])
        if a.only != "retrieval":
            for tag, args in ANSWERS:
                if (ANS / f"{tag}.json").exists():
                    log(f"skip {tag} (done)"); continue
                log(f"== answer experiment {tag}")
                if run(["eval/eval_answers.py", "--tag", tag, *args]):
                    run(["eval/rescore.py", tag])
    summary()


if __name__ == "__main__":
    main()

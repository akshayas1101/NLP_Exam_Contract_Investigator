"""Build / update the retrieval indexes from the Phase 2 database (incremental).

  python retrieval/build_index.py                       # index chunks not indexed yet (BM25 + dense)
  python retrieval/build_index.py --rebuild             # from scratch
  python retrieval/build_index.py --model sentence-transformers/all-MiniLM-L6-v2   # extra embedding model
  python retrieval/build_index.py --check               # compare our BM25 with the rank_bm25 library
  python retrieval/build_index.py --db data/processed/chunks_256.sqlite --index-dir data/processed/index_256
                                                        # experiment: other chunking
Only chunks of canonical documents are indexed (duplicates are skipped).
"""
from __future__ import annotations

import argparse
import datetime as dt
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from docproc.common import ROOT, connect, load_cfg, utf8_stdout  # noqa: E402
from retrieval.bm25 import BM25  # noqa: E402
from retrieval.dense import Dense, slug  # noqa: E402


def main() -> None:
    utf8_stdout()
    cfg = load_cfg()
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--model", default=cfg["retrieval"]["embedding_model"])
    ap.add_argument("--db")
    ap.add_argument("--index-dir")
    ap.add_argument("--check", action="store_true", help="sanity-check BM25 against rank_bm25")
    a = ap.parse_args()

    con = connect(a.db)
    idx_dir = Path(a.index_dir) if a.index_dir else ROOT / "data/processed/index"
    if a.rebuild and idx_dir.exists():
        shutil.rmtree(idx_dir)
        con.execute("UPDATE chunks SET indexed_at = NULL"); con.commit()
    idx_dir.mkdir(parents=True, exist_ok=True)

    sel = """SELECT c.chunk_id, c.text FROM chunks c JOIN documents d ON d.doc_id = c.doc_id
             WHERE (d.canonical_id IS NULL OR d.canonical_id = d.doc_id) {extra} ORDER BY c.doc_id, c.seq"""
    new = [dict(r) for r in con.execute(sel.format(extra="AND c.indexed_at IS NULL"))]

    bm_path = idx_dir / "bm25.pkl"
    bm = BM25.load(bm_path) if bm_path.exists() else BM25(cfg["retrieval"]["bm25_k1"], cfg["retrieval"]["bm25_b"])
    have = set(bm.ids)
    add = [r for r in new if r["chunk_id"] not in have]
    t0 = time.time()
    bm.add([r["chunk_id"] for r in add], [r["text"] for r in add])
    bm.save(bm_path)
    print(f"BM25: +{len(add)} chunks -> {len(bm.ids)} total ({time.time() - t0:.1f}s)")

    # dense: every indexed chunk must have an embedding for this model (new model -> embed everything)
    dense = Dense(a.model, idx_dir, cfg["retrieval"]["index"])
    all_ids = [r["chunk_id"] for r in con.execute(sel.format(extra=""))]
    text = {r["chunk_id"]: r["text"] for r in con.execute(sel.format(extra=""))}
    have_d = set(dense.ids)
    in_bm = set(bm.ids)
    todo = [c for c in all_ids if c not in have_d and c in in_bm]
    if todo:
        sec = dense.add(todo, [text[c] for c in todo])
        print(f"dense ({slug(a.model)}): +{len(todo)} chunks -> {len(dense.ids)} total ({sec:.1f}s, "
              f"{1000 * sec / len(todo):.1f} ms/chunk)")
    else:
        print(f"dense ({slug(a.model)}): up to date ({len(dense.ids)} chunks)")

    now = dt.datetime.now().isoformat(timespec="seconds")
    con.executemany("UPDATE chunks SET indexed_at=? WHERE chunk_id=?", [(now, r["chunk_id"]) for r in add])
    con.commit()

    if a.check:
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            raise SystemExit("pip install rank-bm25 for --check")
        from retrieval.text import tokenize
        texts = [text[c] for c in bm.ids]
        ref = BM25Okapi([tokenize(t) for t in texts], k1=bm.k1, b=bm.b)
        qs = ["termination for convenience", "governing law New York", "exclusive distributor territory",
              "minimum purchase commitment", "confidential information return or destroy", "source code escrow",
              "limitation of liability cap", "non-compete", "insurance coverage", "assignment without consent"]
        import numpy as np
        ov = []
        for q in qs:
            ours = set(np.argsort(-bm.scores(q))[:10])
            theirs = set(np.argsort(-ref.get_scores(tokenize(q)))[:10])
            ov.append(len(ours & theirs) / 10)
        print(f"BM25 check vs rank_bm25: mean top-10 overlap {np.mean(ov):.2f} over {len(qs)} queries "
              f"(differences come only from the idf variant: rank_bm25 uses ln((N-df+.5)/(df+.5)) with a floor)")


if __name__ == "__main__":
    main()

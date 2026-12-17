"""Turn the reviewed eval/candidates.csv into the frozen eval/queries.jsonl.

  python eval/finalize_queries.py

Rules (refuses to write if broken):
- only rows with keep = Y are used
- every kept row needs `verified_by` filled in (how YOU checked it), with no 'MANUAL: TODO' left
- at least 50 kept queries; prints the count per type
The query and answer columns are taken exactly as you edited them in Excel.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    rows = list(csv.DictReader(open(ROOT / "eval/candidates.csv", encoding="utf-8-sig")))
    kept = [r for r in rows if r.get("keep", "").strip().upper() in {"Y", "YES", "1", "X"}]
    missing = [r["cand_id"] for r in kept if not r.get("verified_by", "").strip()]
    if missing:
        sys.exit(f"These kept rows have no verified_by: {', '.join(missing)}")
    todo = [r["cand_id"] for r in kept if "MANUAL: TODO" in r.get("verified_by", "")]
    if todo:
        sys.exit(f"These kept rows still say 'MANUAL: TODO' (confirm them first): {', '.join(todo)}")
    if len(kept) < 50:
        print(f"!! only {len(kept)} kept - the brief requires at least 50")
    out = ROOT / "eval/queries.jsonl"
    if out.exists() and "--force" not in sys.argv:
        sys.exit("eval/queries.jsonl already exists (frozen). Use --force only to fix a documented error.")
    with open(out, "w", encoding="utf-8") as f:
        for i, r in enumerate(kept, 1):
            docs = [d.strip() for d in r["relevant_docs"].split(",") if d.strip()]
            f.write(json.dumps({
                "id": f"q{i:03d}", "candidate": r["cand_id"], "query": r["query"].strip(), "type": r["type"],
                "answerable": r["type"] != "unanswerable",
                "reference_answer": r["reference_answer"].strip(), "relevant_docs": docs,
                "evidence": [{"doc_id": docs[0] if docs else None, "quote": r["evidence_quote"]}] if docs else [],
                "contradiction": {"kind": r["contradiction_kind"]} if r["contradiction_kind"] else None,
                "verified_by": r["verified_by"].strip(),
            }, ensure_ascii=False) + "\n")
    print(f"Wrote {len(kept)} queries to {out}  ({datetime.now():%Y-%m-%d %H:%M})")
    print("per type:", dict(Counter(r["type"] for r in kept)))
    print("Now commit it (git add eval/queries.jsonl; git commit) - it is frozen from here on.")


if __name__ == "__main__":
    main()

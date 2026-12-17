"""Development set for tuning, kept apart from the frozen test set (eval/queries.jsonl).

  python eval/make_dev_set.py

Takes the candidates that were NOT selected for the test set (keep != Y in eval/candidates.csv).
Their answers come straight from the CUAD / ContractNLI labels and were not checked by hand, so they are
only used to tune and debug (thresholds, prompts); every number in the report comes from the test set.
Writes eval/dev_queries.jsonl in the same format as queries.jsonl.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

rows = list(csv.DictReader(open(ROOT / "eval/candidates.csv", encoding="utf-8-sig")))
test = [json.loads(l) for l in open(ROOT / "eval/queries.jsonl", encoding="utf-8") if l.strip()]
test_q = {q["query"].strip().lower() for q in test}
out = []
for r in rows:
    if r["keep"].strip().upper() == "Y" or r["query"].strip().lower() in test_q:
        continue
    docs = [d.strip() for d in r["relevant_docs"].split(",") if d.strip()]
    out.append({"id": "d" + r["cand_id"][1:], "candidate": r["cand_id"], "query": r["query"], "type": r["type"],
                "answerable": r["type"] != "unanswerable", "reference_answer": r["reference_answer"].strip(),
                "relevant_docs": docs,
                "evidence": [{"doc_id": docs[0], "quote": r["evidence_quote"]}] if docs else [],
                "contradiction": {"kind": r["contradiction_kind"]} if r["contradiction_kind"] else None,
                "verified_by": "AUTO (dev set: dataset label, not checked by hand)"})
with open(ROOT / "eval/dev_queries.jsonl", "w", encoding="utf-8") as f:
    for q in out:
        f.write(json.dumps(q, ensure_ascii=False) + "\n")
by = {}
for q in out:
    by[q["type"]] = by.get(q["type"], 0) + 1
print(f"wrote {len(out)} development queries to eval/dev_queries.jsonl: {by}")
print("Use them for tuning: python eval/eval_answers.py --queries eval/dev_queries.jsonl --tag dev_...")

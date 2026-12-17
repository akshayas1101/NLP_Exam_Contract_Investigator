"""Human judgement of the final answers (automatic scoring of free text is only approximate).

  python eval/review_sheet.py make  final_test     # -> eval/review_final_test.csv  (open in Excel, fill 'human')
  python eval/review_sheet.py score final_test     # -> results/answers/final_test_human.json

In the CSV, column 'human': 1 = correct, 0.5 = partly correct (right but incomplete), 0 = wrong.
For unanswerable questions, 'Not found' is correct. Write a short reason in 'note' for every 0 / 0.5:
those notes become the failure analysis. Do not open the CSV in Excel again after saving it as CSV UTF-8.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANS = ROOT / "results/answers"

mode, tag = sys.argv[1], sys.argv[2]
sheet = ROOT / f"eval/review_{tag}.csv"
if mode == "make":
    rows = [json.loads(l) for l in open(ANS / f"{tag}_per_query.jsonl", encoding="utf-8") if l.strip()]
    resc = ANS / f"{tag}_rescored.json"
    with open(sheet, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "type", "query", "reference", "answer", "abstained", "auto", "human", "note"])
        for r in rows:
            auto = r.get("correct_rescored", r["correct"])
            w.writerow([r["id"], r["type"], r["query"], r["reference"], r["answer"], int(r["abstained"]), int(auto), "", ""])
    print(f"wrote {sheet} ({len(rows)} rows) - fill the 'human' column (1 / 0.5 / 0) and 'note'")
else:
    rows = list(csv.DictReader(open(sheet, encoding="utf-8-sig")))
    todo = [r["id"] for r in rows if r["human"].strip() == ""]
    if todo:
        raise SystemExit(f"{len(todo)} rows without a 'human' value: {', '.join(todo[:10])} ...")
    by = defaultdict(list)
    for r in rows:
        by[r["type"]].append(float(r["human"]))
    h = [float(r["human"]) for r in rows]
    a = [int(r["auto"]) for r in rows]
    agree = sum((x >= 0.5) == bool(y) for x, y in zip(h, a)) / len(rows)
    out = {"tag": tag, "n": len(rows), "human_accuracy": round(sum(h) / len(h), 3),
           "human_accuracy_strict": round(sum(x == 1 for x in h) / len(h), 3),
           "auto_accuracy": round(sum(a) / len(a), 3), "auto_vs_human_agreement": round(agree, 3),
           "by_type": {t: round(sum(v) / len(v), 3) for t, v in by.items()},
           "failures": [{"id": r["id"], "type": r["type"], "score": r["human"], "note": r["note"]}
                        for r in rows if float(r["human"]) < 1]}
    (ANS / f"{tag}_human.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "failures"}, indent=1))

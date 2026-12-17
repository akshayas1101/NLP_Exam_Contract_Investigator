"""Re-score saved answers with the current scoring rules - no re-running of the system.

  python eval/rescore.py                       # every results/answers/*_per_query.jsonl
  python eval/rescore.py final_test full_v2    # only these runs

Used after a scoring bug fix (ordinal dates: '23rd day of December, 2003'). The fix is applied to ALL runs
alike, so the runs stay comparable; the old and new accuracy are both printed and saved.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.eval_answers import correct  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results/answers"
tags = sys.argv[1:] or sorted(p.name[:-len("_per_query.jsonl")] for p in OUT.glob("*_per_query.jsonl"))
print(f"{'run':22s} {'old acc':>8s} {'new acc':>8s}  changed")
for tag in tags:
    p = OUT / f"{tag}_per_query.jsonl"
    if not p.exists():
        print(f"{tag}: not found"); continue
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    old = sum(r["correct"] for r in rows) / len(rows)
    by_type = defaultdict(lambda: [0, 0])
    changed = []
    for r in rows:
        q = {"reference_answer": r["reference"], "answerable": r["answerable"], "type": r["type"]}
        new = correct(q, r["raw_answer"] if not r["abstained"] else r["answer"], r["abstained"])
        if new != r["correct"]:
            changed.append(f"{r['id']}:{'+' if new else '-'}")
        r["correct_rescored"] = new
        by_type[r["type"]][0] += new; by_type[r["type"]][1] += 1
    new_acc = sum(r["correct_rescored"] for r in rows) / len(rows)
    summary = {"tag": tag, "accuracy_old": round(old, 3), "accuracy_rescored": round(new_acc, 3),
               "by_type_rescored": {t: round(c / n, 3) for t, (c, n) in by_type.items()}, "changed": changed}
    (OUT / f"{tag}_rescored.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"{tag:22s} {old:8.3f} {new_acc:8.3f}  {', '.join(changed) or '-'}")

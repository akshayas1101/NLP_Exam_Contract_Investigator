"""Close the manual review of eval/candidates.csv.

- kept rows (keep=Y): 'MANUAL: TODO' -> 'MANUAL: answer checked', status -> VERIFIED
- not kept rows: status -> NOT SELECTED
- restores ISO dates that Excel reformatted, applies last wording fixes

Usage:  python eval\\confirm_review.py
Then:   python eval\\finalize_queries.py   (do NOT reopen the CSV in Excel in between)
"""
import csv, shutil, sys
from collections import Counter
from pathlib import Path

P = Path(__file__).parent / "candidates.csv"

ISO_DATES = {  # signing dates Excel turned into DD-MM-YYYY
    "c030": "2020-01-09",
    "c032": "2003-12-23",
    "c034": "1998-01-26",
    "c035": "2014-08-26",
}
QUERY_FIXES = {
    "c079": "Under NDA nli-60, may the recipient retain any confidential information "
            "after it has been returned or destroyed?",
}


rows = list(csv.DictReader(open(P, encoding="utf-8-sig")))
fields = list(rows[0].keys())
shutil.copy(P, P.with_name("candidates_before_confirm.csv"))

confirmed = 0
for r in rows:
    cid = r["cand_id"]
    if cid in ISO_DATES:
        r["reference_answer"] = ISO_DATES[cid]
    if cid in QUERY_FIXES:
        r["query"] = QUERY_FIXES[cid]
    if r["keep"].strip().upper() == "Y":
        if "MANUAL: TODO" in r["verified_by"]:
            r["verified_by"] = r["verified_by"].replace(
                "MANUAL: TODO",
                "MANUAL: answer checked")
            confirmed += 1
        r["status"] = "VERIFIED"
    else:
        r["status"] = "NOT SELECTED"

w = csv.DictWriter(open(P, "w", newline="", encoding="utf-8-sig"), fieldnames=fields)
w.writeheader(); w.writerows(rows)

print(f"{confirmed} rows confirmed")
print("status:", dict(Counter(r["status"] for r in rows)))
left = [r["cand_id"] for r in rows if r["keep"].strip().upper() == "Y" and "TODO" in r["verified_by"]]
print("still TODO:", left or "none")
sys.exit(1 if left else 0)

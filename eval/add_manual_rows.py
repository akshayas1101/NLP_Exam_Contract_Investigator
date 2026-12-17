"""Write the results of the manual checks (done with show_doc.py) into eval/candidates.csv:
answers + verified_by notes for the rows checked by hand, and the new rows m005 and m006.
Close Excel first.   python eval/add_manual_rows.py
"""
import csv
from pathlib import Path

CSV = Path(__file__).resolve().parents[1] / "eval/candidates.csv"

UPDATES = {
    "c059": {"verified_by": "AUTO: English law found in 3/4 contracts | MANUAL: cuad-114 confirmed (clause 34.8 "
                            "'construed in accordance with English law'); auto-check missed it (no word 'govern')"},
    "c064": {"reference_answer": "Both are governed by New York law. cuad-014 is Amendment No. 1 (signed 6 Jan 2016) to the "
                                 "Azul-ATR Global Maintenance Agreement of 9 Mar 2015 (cuad-039) and stays in force for the "
                                 "GMA's term. The GMA has no fixed calendar end date: it ends on the 'End Date', the end of "
                                 "the Initial Term (clause 3.1) or of an annual renewal period (clause 3.2), unless a party "
                                 "gives notice of non-renewal; notice period and renewal details are redacted. The 'Expiry "
                                 "Date' in Exhibit 15 refers only to the Advanced Pool Stock.",
             "verified_by": "MANUAL: read governing law of both, amendment clauses 2, 3, 6.2, GMA definition of 'End Date' "
                            "and clauses 3.1-3.3; expiry is term-based, not a fixed date"},
    "c065": {"reference_answer": "cuad-097 (Cisco-ScanSource distributor agreement): New York law (section 27.1); 2-year "
                                 "term from the Effective Date (Jan 2007, so about 2009-01-22), extendable by Cisco for up to "
                                 "1 year (section 18.1). cuad-113 (Cisco software licence, apparently the agreement's Exhibit "
                                 "C): California law; effective until terminated. Software use is governed by Exhibit C "
                                 "(section 9.1), and exhibits prevail over the agreement on conflicts.",
             "verified_by": "MANUAL: read sections 9.1, 18.1, 27.1 and Exhibit A of cuad-097 and the term/governing-law "
                            "clauses of cuad-113; answer expanded"},
    "c083": {"verified_by": "MANUAL: confirmed - no liability cap; mentions are insurance + survival of liability for breaches"},
    "c086": {"verified_by": "MANUAL: confirmed - clause 27 warranties have no stated period"},
    "c087": {"verified_by": "MANUAL: confirmed - indemnity + implied-warranty disclaimer only, no monetary cap"},
    "c092": {"verified_by": "MANUAL: confirmed - hits are 'limited liability company' and mutual indemnities, no cap"},
}
NEW = [
    {"cand_id": "m005", "keep": "Y", "type": "contradiction", "contradiction_kind": "scope",
     "query": "Which law applies to the Cisco-ScanSource relationship: New York or California?",
     "reference_answer": "Both, for different scopes: New York law governs the distributor agreement (section 27.1 of "
                         "cuad-097); California law governs the software licence and warranty (Exhibit C, cuad-113). "
                         "Not a genuine conflict: the exhibit prevails where the two conflict.",
     "relevant_docs": "cuad-097, cuad-113",
     "evidence_quote": "The Warranty and the Software License shall be governed by and construed in accordance with the laws of the State of California",
     "source_label": "own query",
     "verified_by": "MANUAL: read section 9.1, 27.1 and the order-of-precedence clause of cuad-097 and the governing-law clause of cuad-113",
     "status": "VERIFIED"},
    {"cand_id": "m006", "keep": "Y", "type": "contradiction", "contradiction_kind": "period",
     "query": "Which invoicing and payment terms apply between Azul and ATR: those in the 2015 maintenance agreement or the 2016 amendment?",
     "reference_answer": "The 2016 amendment: it cancels and replaces Clause 12.1(ii) of the GMA and prevails over "
                         "inconsistent GMA terms (clause 6.2). The new terms themselves are redacted in the filing, so "
                         "their content cannot be stated.",
     "relevant_docs": "cuad-014, cuad-039",
     "evidence_quote": "In case of any inconsistency between the terms of the GMA and this Amendment regarding the subject-matter, the latter shall prevail",
     "source_label": "own query",
     "verified_by": "MANUAL: read amendment clauses 2.1 and 6.2 of cuad-014",
     "status": "VERIFIED"},
]

rows = list(csv.DictReader(open(CSV, encoding="utf-8-sig")))
fields = list(rows[0].keys())
by_id = {r["cand_id"]: r for r in rows}
for cid, upd in UPDATES.items():
    if cid in by_id:
        by_id[cid].update(upd)
        by_id[cid]["status"] = "VERIFIED"
        print(f"updated {cid}")
    else:
        print(f"!! {cid} not found")
for n in NEW:
    if n["cand_id"] in by_id:
        by_id[n["cand_id"]].update(n)
        print(f"replaced {n['cand_id']}")
    else:
        rows.append({f: "" for f in fields} | n)
        print(f"added {n['cand_id']}")
with open(CSV, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
todo = [r["cand_id"] for r in rows if r.get("keep") == "Y" and "MANUAL: TODO" in r.get("verified_by", "")]
print(f"\nkept rows: {sum(r.get('keep') == 'Y' for r in rows)}; still 'MANUAL: TODO': {len(todo)}")

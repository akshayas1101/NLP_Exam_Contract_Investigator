"""Apply the pre-screened review to eval/candidates.csv and AUTO-CHECK every kept row against the
contract text. Human confirmation is still required (see the end of this docstring).

  python eval/apply_review.py

What it does
  1. backs up eval/candidates.csv -> eval/candidates_backup.csv
  2. sets keep=Y on the selected rows, applies corrected answers / clearer wording, adds rows m001-m004
  3. automatic checks per kept row (written into `verified_by` as "AUTO: ..."):
       - evidence quote: is it really in that contract? (page reported for PDFs)
       - governing-law lists (multi-hop): does each listed contract name that law near "govern"?
       - unanswerable: how many passages mention the topic (0 = consistent with NOT MENTIONED)
  4. writes the updated candidates.csv and prints every row that needs your attention

Your part
  Open candidates.csv. For rows flagged CHECK, read the passage (eval/show_doc.py) and fix or drop
  the row. For every kept row, replace "MANUAL: TODO" with what you confirmed, e.g.
  "MANUAL: confirmed" or "MANUAL: corrected date". finalize_queries.py refuses rows that still say TODO.
"""
from __future__ import annotations

import csv
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from show_doc import load_text  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "eval/candidates.csv"

PICKS = {
    "exact": ["c001", "c002", "c003", "c005", "c006", "c008", "c012", "c013"],
    "semantic": ["c016", "c018", "c019", "c020", "c022", "c025", "c027", "c028"],
    "temporal": ["c030", "c031", "c032", "c034", "c035", "c037", "c038", "c040"],
    "relationship": ["c044", "c045", "c048", "c049", "c050", "c052", "c053", "c054"],
    "multihop": ["c055", "c056", "c059", "c060", "c061", "c064", "c065", "c066", "c067"],
    "contradiction": ["c070", "c072", "c073", "c077", "c079", "c080", "c081"],
    "unanswerable": ["c083", "c084", "c086", "c087", "c090", "c092"],
}
# Corrected answers (A) and clearer questions (Q). Everything else keeps the generated text.
FIXES = {
    "c002": {"A": "The laws of the United States of America (no state named)"},
    "c003": {"A": "German law (Federal Republic of Germany), excluding the CISG"},
    "c005": {"Q": "Under which state's law is the Cisco-ScanSource value-added distributor agreement interpreted?",
             "A": "New York"},
    "c012": {"A": "Delaware"},
    "c013": {"A": "Illinois"},
    "c016": {"A": "No - the Shipper may assign only with the Transporter's prior written consent"},
    "c018": {"A": "Yes - EKR may terminate for convenience on prior written notice (notice period redacted)"},
    "c019": {"A": "Yes - the Owner must maintain pollution insurance of $500,000,000"},
    "c020": {"A": "Yes - either party may terminate without cause on 90 days' written notice"},
    "c022": {"A": "Yes - Conformis may not develop patient-specific instrumentation with or for others, "
                  "except as provided in the Distribution Agreement"},
    "c025": {"A": "Yes - each party receives 50% of the Net Revenue from advertising shown in the theatres"},
    "c027": {"A": "No - assignment requires the Remarketing Agent's prior written consent"},
    "c028": {"A": "Skype or Skype Holding may assign the agreement without consent on a merger, "
                  "reorganisation or sale of all or substantially all of the business"},
    "c030": {"A": "2020-01-09"},
    "c031": {"A": "2029-03-27 (end of the 10-year initial term from the Effective Date)"},
    "c032": {"A": "2003-12-23"},
    "c034": {"A": "1998-01-26"},
    "c035": {"A": "2014-08-26"},
    "c037": {"A": "No fixed date - it ends when Party B's operating term expires"},
    "c038": {"A": "No fixed date - it remains in effect until terminated"},
    "c040": {"A": "2020-07-31 (end of the 1-year initial term from the Effective Date)"},
    "c048": {"A": "Burger King Corporation; International Fast Food Polska Sp. z o.o.; International Fast Food Corporation"},
    "c051": {"A": "SHBV Ltd; Waste2Energy Group Holdings PLC"},
    "c052": {"A": "Didi Chuxing Technology Co., Ltd; Hunan Ruixi Financial Leasing Co., Ltd"},
    "c053": {"A": "MacroGenics, Inc; Green Cross Corp"},
    "c059": {"Q": "Among the contracts governed by English law, which contain an anti-assignment clause?"},
    "c064": {"A": "Both Azul maintenance agreements (cuad-014, cuad-039) are governed by New York law; "
                  "neither states a fixed expiration date"},
    "c065": {"A": "cuad-097 (Cisco-ScanSource distributor agreement): New York law, expires 2009-01-22; "
                  "cuad-113 (Cisco software licence filed with it): California law, no fixed expiry (until terminated)"},
    "c070": {"Q": "Does NDA nli-36 limit confidential information to technical information?",
             "A": "No - it covers all confidential information disclosed, not only technical information"},
    "c072": {"Q": "Under NDA nli-400, must information be marked as confidential to be protected?",
             "A": "No - the Evaluation Materials are covered whether or not they are identified as confidential"},
    "c073": {"Q": "Is confidential information in NDA nli-55 limited to technical information?",
             "A": "No - it also covers business information such as plans, financial data, customer and marketing information"},
    "c077": {"Q": "Do any obligations of NDA nli-555 survive after the agreement ends?",
             "A": "No - the agreement expires and ceases to have any force or effect (at the latest eighteen months after signing)"},
    "c079": {"Q": "Under NDA nli-60, may the recipient keep any confidential information after returning it?",
             "A": "No - on Casino's request it must immediately return all confidential information, including notes, copies and media"},
    "c080": {"Q": "Under NDA nli-521, may confidential information only be used for the agreement's purpose?",
             "A": "No - a residuals clause lets either party use residuals from the information for any purpose"},
    "c081": {"Q": "Can the recipient keep confidential information after NDA nli-451 ends?",
             "A": "No - it must promptly return or destroy all documents containing the discloser's confidential information"},
}
NEW_ROWS = [
    {"cand_id": "m001", "type": "contradiction", "contradiction_kind": "period",
     "query": "What territory does the NETGEAR-Ingram Micro distributor agreement cover, and did it change?",
     "reference_answer": "Original (effective 1 Mar 1996): the United States (section 2). The amendment effective "
                         "1 Oct 1996 extends it to the United States plus a further territory redacted in the filing; "
                         "the amendment supersedes conflicting terms (item 3), so it applies from 1 Oct 1996.",
     "relevant_docs": "cuad-056, cuad-032",
     "evidence_quote": "the Territory listed in Section 2 of the Agreement is amended to be the United States and [*]",
     "source_label": "own query (read section 2 of cuad-056 and amendment items 1 and 3 of cuad-032)"},
    {"cand_id": "m002", "type": "multihop", "contradiction_kind": "",
     "query": "Was Ingram Micro NETGEAR's exclusive distributor, and did that change over time?",
     "reference_answer": "Original: the only NETGEAR distributor in the United States for the initial one-year term, "
                         "provided it performs the Marketing Plan (section 10.D; otherwise NETGEAR may appoint others), "
                         "non-exclusive afterwards (section 1). Amendment (1 Oct 1996): the same arrangement for the "
                         "added, redacted territory for one year from the Amendment Date, subject to agreed marketing; "
                         "NETGEAR may still sell directly to certain resellers; non-exclusive afterwards.",
     "relevant_docs": "cuad-056, cuad-032",
     "evidence_quote": "the provisions of this Agreement appointing Distributor as the only NETGEAR distributor in the Territory shall be deemed deleted",
     "source_label": "own query (read sections 1, 2, 10.D of cuad-056 and amendment items 2-3 of cuad-032)"},
    {"cand_id": "m003", "type": "relationship", "contradiction_kind": "",
     "query": "Which contracts in the collection involve NETGEAR?",
     "reference_answer": "cuad-056 (distributor agreement with Ingram Micro) and cuad-032 (its 1996 amendment)",
     "relevant_docs": "cuad-056, cuad-032", "evidence_quote": "by and between NETGEAR, Inc.",
     "source_label": "own query"},
    {"cand_id": "m004", "type": "unanswerable", "contradiction_kind": "",
     "query": "What does the collection's contract with Microsoft say about data protection?",
     "reference_answer": "NOT MENTIONED - there is no contract with Microsoft in the collection",
     "relevant_docs": "", "evidence_quote": "", "source_label": "own query (out-of-collection entity)"},
]
TOPIC = {"Cap On Liability": "liabilit", "Warranty Duration": "warrant", "Renewal Term": "renew"}


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


_cache: dict[str, list[tuple[int, str]]] = {}


def pages(doc_id: str) -> list[tuple[int, str]]:
    if doc_id not in _cache:
        _cache[doc_id] = load_text(doc_id)[1]
    return _cache[doc_id]


def find_quote(doc_id: str, quote: str) -> int | None:
    """Page where the first ~60 letters/digits of the quote occur (None = not found)."""
    q = norm(quote.replace("...", ""))[:60]
    if len(q) < 4:
        return None
    for page, text in pages(doc_id):
        if q in norm(text):
            return page
    return None


def count(doc_id: str, word: str) -> int:
    return sum(len(re.findall(word, t, flags=re.I)) for _, t in pages(doc_id))


def law_ok(doc_id: str, state: str) -> bool:
    state = {"England": "England|English"}.get(state, state)
    for _, t in pages(doc_id):
        flat = " ".join(t.split())
        for m in re.finditer(r"govern", flat, flags=re.I):
            if re.search(state, flat[max(0, m.start() - 300): m.end() + 300], flags=re.I):
                return True
    return False


def auto_check(r: dict) -> tuple[str, bool]:
    docs = [d.strip() for d in r["relevant_docs"].split(",") if d.strip()]
    typ, quote = r["type"], r["evidence_quote"]
    try:
        if typ == "unanswerable":
            if not docs:
                return "AUTO: no relevant document (out-of-collection question)", True
            cat = r["source_label"].replace("CUAD ", "").replace(" empty", "")
            word = TOPIC.get(cat, "")
            n = count(docs[0], word) if word else -1
            ok = n == 0
            return f"AUTO: {n} mention(s) of '{word}' in {docs[0]}" + ("" if ok else " -> CHECK the clause really is absent"), ok
        if typ == "multihop" and "Governing Law" in r["source_label"] and "Compare" not in r["query"]:
            state = re.search(r"governed by (\w+) law", r["query"]).group(1)
            bad = [d for d in docs if not law_ok(d, state)]
            return (f"AUTO: {state} law found near 'govern' in {len(docs) - len(bad)}/{len(docs)} contracts"
                    + (f" -> CHECK {', '.join(bad)}" if bad else "") + "; clause label not auto-checked"), not bad
        if typ == "relationship" and docs and ";" in r["reference_answer"]:
            names = [n.strip() for n in r["reference_answer"].split(";") if n.strip()]
            missing = [n for n in names if find_quote(docs[0], n[:25]) is None]
            return (f"AUTO: {len(names) - len(missing)}/{len(names)} party names found in {docs[0]}"
                    + (f" -> CHECK {missing}" if missing else "")), not missing
        if quote and docs:
            hits = [(d, find_quote(d, quote)) for d in docs]
            found = [f"{d} p.{p}" for d, p in hits if p is not None]
            if found:
                return f"AUTO: evidence quote found in {', '.join(found)}", True
            return "AUTO: evidence quote NOT found in the text -> CHECK (OCR/format difference or wrong label)", False
        return "AUTO: nothing to check automatically -> CHECK by reading", False
    except Exception as e:  # noqa: BLE001
        return f"AUTO: error {type(e).__name__}: {e} -> CHECK", False


def main() -> None:
    rows = list(csv.DictReader(open(CSV, encoding="utf-8-sig")))
    fields = list(rows[0].keys())
    shutil.copy(CSV, CSV.with_name("candidates_backup.csv"))
    have = {r["cand_id"] for r in rows}
    for n in NEW_ROWS:
        if n["cand_id"] not in have:
            rows.append({f: "" for f in fields} | n)
    keep_ids = {c for ids in PICKS.values() for c in ids} | {n["cand_id"] for n in NEW_ROWS}
    # safety: the picks were made from a specific candidates.csv; skip any id whose type differs
    expected = {c: t for t, ids in PICKS.items() for c in ids}
    for r in rows:
        if r["cand_id"] in expected and r["type"] != expected[r["cand_id"]]:
            print(f"!! {r['cand_id']} is '{r['type']}' here, expected '{expected[r['cand_id']]}' - not kept "
                  "(candidates.csv differs from the reviewed version)")
            keep_ids.discard(r["cand_id"])

    flagged = []
    for r in rows:
        cid = r["cand_id"]
        if cid not in keep_ids:
            if r.get("keep", "").strip().upper() != "Y":
                r["keep"] = ""
            continue
        fx = FIXES.get(cid, {})
        r["query"] = fx.get("Q", r["query"])
        r["reference_answer"] = fx.get("A", r["reference_answer"])
        r["keep"] = "Y"
        note, ok = auto_check(r)
        r["verified_by"] = f"{note} | MANUAL: TODO"
        r["status"] = "AUTO-OK" if ok else "CHECK"
        if not ok:
            flagged.append((cid, r["type"], note))
        print(f"{cid} {r['type']:13s} {'ok   ' if ok else 'CHECK'} {note[:110]}")

    with open(CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    kept = sum(r["keep"] == "Y" for r in rows)
    print(f"\n{kept} rows kept; {kept - len(flagged)} auto-checked OK, {len(flagged)} need a closer look:")
    for cid, typ, note in flagged:
        print(f"  {cid} ({typ}): {note}")
    print("\nNext: open eval/candidates.csv, handle the CHECK rows, and replace 'MANUAL: TODO' with what you "
          "confirmed in every kept row. Then: python eval/finalize_queries.py")


if __name__ == "__main__":
    main()

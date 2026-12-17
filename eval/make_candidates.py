"""Generate CANDIDATE evaluation queries from the expert labels (CUAD) and ContractNLI test labels.

  python eval/make_candidates.py

Writes:
  eval/candidates.csv    -> open in Excel, review every row (see eval/README.md, "Review workflow")
  eval/candidates.jsonl  -> same content as JSON lines

Every candidate is marked status=TO VERIFY. The labels are a starting point, NOT ground truth:
you must open the contract, find the clause, check/correct the answer, and reword the question.
Then run eval/finalize_queries.py to build the frozen eval/queries.jsonl.
"""
from __future__ import annotations

import ast
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
rng = random.Random(42)

QUOTAS = {"exact": 14, "semantic": 14, "temporal": 14, "relationship": 12,
          "multihop": 14, "contradiction": 14, "unanswerable": 10}

# CUAD category -> question in PLAIN words (semantic type: avoids the label's own terms)
SEMANTIC = {
    "Termination For Convenience": "Can a party end the {name} without having to give a reason?",
    "Anti-Assignment": "Can a party hand over its rights under the {name} to another company without consent?",
    "Non-Compete": "Does the {name} stop a party from working with or becoming a competitor?",
    "Exclusivity": "Is either party restricted to dealing only with the other under the {name}?",
    "Change Of Control": "What happens under the {name} if one of the companies is taken over?",
    "Audit Rights": "Is a party allowed to inspect the other's books or records under the {name}?",
    "Insurance": "Does the {name} require a party to carry insurance cover?",
    "Post-Termination Services": "Must anything still be provided after the {name} ends?",
    "Ip Ownership Assignment": "Who ends up owning intellectual property created under the {name}?",
    "Revenue/Profit Sharing": "Do the parties split income or profits under the {name}?",
    "Minimum Commitment": "Is there a minimum amount a party must buy or sell under the {name}?",
}
EXACT_CLAUSE = {
    "Most Favored Nation": "Does the {name} contain a most favored nation clause?",
    "Liquidated Damages": "Does the {name} provide for liquidated damages?",
    "Source Code Escrow": "Does the {name} include a source code escrow arrangement?",
    "Rofr/Rofo/Rofn": "Does the {name} give a right of first refusal, offer or negotiation?",
    "Covenant Not To Sue": "Does the {name} contain a covenant not to sue?",
    "Third Party Beneficiary": "Does the {name} name any third-party beneficiaries?",
}
UNANSWERABLE = {
    "Cap On Liability": "What is the maximum amount of liability under the {name}?",
    "Warranty Duration": "How long is the warranty period in the {name}?",
    "Renewal Term": "For how long does the {name} renew automatically?",
    "Liquidated Damages": "What liquidated damages amount is set in the {name}?",
    "Minimum Commitment": "What is the minimum purchase commitment under the {name}?",
}


def first_quote(cell) -> str:
    try:
        v = ast.literal_eval(str(cell))
        s = v[0] if isinstance(v, list) and v else ""
    except (ValueError, SyntaxError):
        s = str(cell)
    s = " ".join(str(s).split())
    return (s[:220] + "...") if len(s) > 220 else s


def parties(ans: str) -> list[str]:
    out = []
    for p in str(ans).split(";"):
        p = " ".join(re.sub(r"\(.*?\)", "", p).split()).strip(" .,\"'")
        if p and p.lower() != "nan" and len(p) > 2:
            out.append(p)
    return out


def is_yes(v) -> bool:
    return str(v).strip().lower() == "yes"


def is_no(v) -> bool:
    return str(v).strip().lower() in {"no", "nan", "", "[]"}


def year(v) -> int | None:
    m = re.search(r"/(\d{2,4})\s*$", str(v).strip())
    if not m:
        m = re.search(r"\b(19|20)(\d{2})\b", str(v))
        return int(m.group(0)) if m else None
    y = int(m.group(1))
    return y + (2000 if y < 50 else 1900) if y < 100 else y


def company_key(filename: str) -> str:
    """Company prefix of a CUAD file name, e.g. 'NETGEAR,INC_04_21_2003-EX-...' -> 'netgear'."""
    base = re.split(r"[_\-]|\s-\s|,", Path(filename).stem)[0]
    base = re.sub(r"(inc|corp|ltd|llc|plc|sa|lp|co)$", "", base.lower())
    return re.sub(r"[^a-z0-9]", "", base)


def main() -> None:
    lab = pd.read_csv(PROC / "cuad_labels_subset.csv")
    clean = lambda v: " ".join(str(v).split())  # noqa: E731
    lab["name"] = lab["Document Name-Answer"].fillna("agreement").map(clean).str.title()
    lab["parties"] = lab["Parties-Answer"].map(parties)

    def label(r) -> str:
        p = r["parties"]
        return f"{r['name']} between {p[0]} and {p[1]}" if len(p) >= 2 else r["name"]

    lab["label"] = lab.apply(label, axis=1)
    rows = lab.sample(frac=1, random_state=42).to_dict("records")
    cands: list[dict] = []

    def add(typ, query, answer, docs, quote, source, extra=None):
        cands.append({"type": typ, "query": query, "reference_answer": answer,
                      "relevant_docs": docs, "evidence_quote": quote, "source_label": source,
                      "contradiction_kind": (extra or {}).get("kind", ""), "status": "TO VERIFY"})

    # ---- exact: governing law, parties, named clause types
    for r in rows:
        if not is_no(r["Governing Law-Answer"]):
            add("exact", f"Which law governs the {r['label']}?", r["Governing Law-Answer"], [r["doc_id"]],
                first_quote(r["Governing Law"]), "CUAD Governing Law")
    for r in rows:
        for cat, q in EXACT_CLAUSE.items():
            if is_yes(r.get(f"{cat}-Answer")):
                add("exact", q.format(name=r["label"]), "Yes", [r["doc_id"]], first_quote(r[cat]), f"CUAD {cat}")
    # ---- semantic
    for r in rows:
        for cat, q in SEMANTIC.items():
            v = r.get(f"{cat}-Answer")
            if is_yes(v):
                add("semantic", q.format(name=r["label"]), "Yes - " + first_quote(r[cat])[:120],
                    [r["doc_id"]], first_quote(r[cat]), f"CUAD {cat}")
    # ---- temporal: per contract + collection-level
    for r in rows:
        if not is_no(r["Expiration Date-Answer"]):
            add("temporal", f"When does the {r['label']} expire?", r["Expiration Date-Answer"], [r["doc_id"]],
                first_quote(r["Expiration Date"]), "CUAD Expiration Date")
        if not is_no(r["Agreement Date-Answer"]):
            add("temporal", f"When was the {r['label']} signed?", r["Agreement Date-Answer"], [r["doc_id"]],
                first_quote(r["Agreement Date"]), "CUAD Agreement Date")
    lab["year"] = lab["Agreement Date-Answer"].map(year)
    for y in (2010, 2015, 2019):
        docs = sorted(lab.loc[lab["year"] >= y, "doc_id"])
        if 2 <= len(docs) <= 25:
            add("temporal", f"Which contracts in the collection were signed in {y} or later?",
                ", ".join(docs), docs, "", "CUAD Agreement Date (computed)")
    # ---- relationship: parties per contract, companies with several contracts
    for r in rows:
        if len(r["parties"]) >= 2:
            filer = re.split(r"[_]|-EX", Path(r["Filename"]).stem)[0]
            add("relationship", f"Who are the parties to the {r['name']} filed by {filer}?",
                "; ".join(r["parties"]), [r["doc_id"]], first_quote(r["Parties"]), "CUAD Parties")
    groups = defaultdict(list)
    for r in rows:
        groups[company_key(r["Filename"])].append(r)
    for key, rs in groups.items():
        if len(rs) >= 2 and len(key) > 2:
            docs = sorted(x["doc_id"] for x in rs)
            add("relationship", f"Which contracts in the collection involve {rs[0]['parties'][0] if rs[0]['parties'] else key}?",
                ", ".join(docs), docs, "", "File names + CUAD Parties (computed)")
            add("multihop", f"Compare the governing law and expiration of the contracts involving "
                f"{rs[0]['parties'][0] if rs[0]['parties'] else key}.",
                " | ".join(f"{x['doc_id']}: law={x['Governing Law-Answer']}, expires={x['Expiration Date-Answer']}" for x in rs),
                docs, "", "CUAD Governing Law + Expiration Date (computed)")
            names = " ".join(x["Filename"].lower() for x in rs)
            if "amend" in names:
                add("contradiction", f"Does the amendment change any terms of the original agreement involving "
                    f"{rs[0]['parties'][0] if rs[0]['parties'] else key}? Which version applies?",
                    "READ BOTH: describe what the amendment changes; later amendment prevails for the changed terms",
                    docs, "", "Original vs. amendment (to verify by reading)", {"kind": "period"})
    # ---- multihop: combinations of labels
    law = lab["Governing Law-Answer"].fillna("").str.extract(r"(New York|Delaware|California|Texas|England|Illinois|Florida)")[0]
    for state in law.dropna().unique():
        for cat in ("Exclusivity", "Anti-Assignment", "Termination For Convenience", "Cap On Liability"):
            docs = sorted(lab.loc[(law == state) & lab[f"{cat}-Answer"].map(is_yes), "doc_id"])
            if 1 <= len(docs) <= 12:
                art = "an" if cat[0].lower() in "aeiou" else "a"
                add("multihop", f"Among the contracts governed by {state} law, which contain {art} {cat.lower()} clause?",
                    ", ".join(docs), docs, "", f"CUAD Governing Law + {cat} (computed)")
    # ---- unanswerable: clause absent according to the labels
    for r in rows:
        for cat, q in UNANSWERABLE.items():
            if is_no(r.get(f"{cat}-Answer")) and is_no(r.get(cat)):
                add("unanswerable", q.format(name=r["label"]), "NOT MENTIONED", [r["doc_id"]], "",
                    f"CUAD {cat} empty")
                break
    add("unanswerable", "What does the collection's contract with Microsoft say about data protection?",
        "NOT MENTIONED - no such contract in the collection (check)", [], "", "Out-of-collection entity")
    # ---- contradiction: ContractNLI test labels for indexed NDAs
    sub = pd.read_csv(PROC / "subset.csv")
    nli_ids = {int(d.split("-")[1]) for d in sub.loc[sub["source"] == "contractnli", "doc_id"]}
    test = [p for p in (ROOT / "data/raw/contractnli").rglob("test.json")]
    if test:
        data = json.loads(test[0].read_text(encoding="utf-8"))
        hyps = {k: v["hypothesis"] for k, v in data["labels"].items()}
        for d in data["documents"]:
            if d["id"] not in nli_ids:
                continue
            for hid, a in d["annotation_sets"][0]["annotations"].items():
                if a["choice"] in ("Contradiction", "Entailment") and a["spans"]:
                    quote = " ".join(" ".join(d["text"][s:e].split()) for s, e in (d["spans"][i] for i in a["spans"][:2]))
                    ans = ("No - the NDA contradicts this" if a["choice"] == "Contradiction"
                           else "Yes - the NDA supports this")
                    add("contradiction", f"In the NDA {d['file_name']} (nli-{d['id']}), is this true: \"{hyps[hid]}\"",
                        ans, [f"nli-{d['id']}"], quote[:300], f"ContractNLI {hid} = {a['choice']}",
                        {"kind": "genuine" if a["choice"] == "Contradiction" else ""})
    else:
        print("!! ContractNLI test.json not found - no contradiction candidates from NLI")

    # ---- sample per quota (contradictions: prefer real Contradiction labels)
    out = []
    by_type = defaultdict(list)
    for c in cands:
        by_type[c["type"]].append(c)
    for typ, n in QUOTAS.items():
        pool = by_type[typ]
        if typ == "contradiction":
            pool = sorted(pool, key=lambda c: (c["contradiction_kind"] == "", rng.random()))
            pool = pool[:n]
        else:
            rng.shuffle(pool)
            # spread over contracts: at most one candidate per (type, first doc)
            seen, keep = set(), []
            for c in pool:
                k = tuple(c["relevant_docs"][:1])
                if k in seen and k:
                    continue
                seen.add(k); keep.append(c)
            pool = keep[:n]
        out += pool
        print(f"{typ:13s}: {len(pool):3d} candidates (from {len(by_type[typ])} possible)")
    for i, c in enumerate(out, 1):
        c["cand_id"] = f"c{i:03d}"

    fields = ["cand_id", "keep", "type", "query", "reference_answer", "relevant_docs", "evidence_quote",
              "contradiction_kind", "source_label", "verified_by", "status"]
    with open(ROOT / "eval/candidates.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for c in out:
            w.writerow({**c, "keep": "", "verified_by": "", "relevant_docs": ", ".join(c["relevant_docs"])})
    with open(ROOT / "eval/candidates.jsonl", "w", encoding="utf-8") as f:
        for c in out:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"\n{len(out)} candidates -> eval/candidates.csv (review in Excel) and eval/candidates.jsonl")


if __name__ == "__main__":
    main()

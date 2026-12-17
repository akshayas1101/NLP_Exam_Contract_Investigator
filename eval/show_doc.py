"""Helper for reviewing candidates: show a contract's text, or only the passages matching a word.

  python eval/show_doc.py cuad-057                     # path + first 3000 characters
  python eval/show_doc.py cuad-057 --find "governed by"  # every passage containing the phrase
  python eval/show_doc.py nli-24 --find "third part"     # works for ContractNLI NDAs too

PDF contracts are read with PyMuPDF (page numbers shown); TXT and ContractNLI as plain text.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_text(doc_id: str) -> tuple[str, list[tuple[int, str]]]:
    sub = pd.read_csv(ROOT / "data/processed/subset.csv")
    row = sub[sub["doc_id"] == doc_id]
    if row.empty:
        raise SystemExit(f"{doc_id} is not in data/processed/subset.csv")
    r = row.iloc[0]
    path = ROOT / r["path"]
    if r["source"] == "contractnli":
        data = json.loads(path.read_text(encoding="utf-8"))
        num = int(doc_id.split("-")[1])
        d = next(x for x in data["documents"] if x["id"] == num)
        return f"{path} (document id {num}, file {d['file_name']})", [(1, d["text"])]
    if path.suffix.lower() == ".pdf":
        import pymupdf
        with pymupdf.open(path) as pdf:
            return str(path), [(i + 1, p.get_text()) for i, p in enumerate(pdf)]
    return str(path), [(1, path.read_text(encoding="utf-8", errors="replace"))]


def main() -> None:
    # Windows writes redirected output in cp1252; force UTF-8 so special characters never crash it
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("doc_id")
    ap.add_argument("--find", help="case-insensitive phrase to search for")
    ap.add_argument("--context", type=int, default=300, help="characters shown around each hit")
    a = ap.parse_args()
    where, pages = load_text(a.doc_id)
    print(f"== {a.doc_id}: {where}\n")
    if not a.find:
        text = " ".join(" ".join(t.split()) for _, t in pages)
        print(text[:3000] + ("\n[...]" if len(text) > 3000 else ""))
        return
    hits = 0
    for page, t in pages:
        flat = " ".join(t.split())
        for m in re.finditer(re.escape(a.find), flat, flags=re.I):
            s, e = max(0, m.start() - a.context), min(len(flat), m.end() + a.context)
            hits += 1
            print(f"--- hit {hits} (page {page}) ---\n...{flat[s:e]}...\n")
    print(f"{hits} hit(s) for '{a.find}'")


if __name__ == "__main__":
    main()

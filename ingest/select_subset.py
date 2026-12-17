"""Phase 1: choose the contracts the system will index (a fixed, reproducible subset).

  python ingest/select_subset.py            # uses config.yaml -> subset
  python ingest/select_subset.py --n 150

Writes data/processed/subset.csv with one row per selected document:
  doc_id, source (cuad|contractnli), contract_type, format (txt|pdf), path, split
and data/processed/cuad_labels_subset.csv (the CUAD expert answers for those contracts,
used as metadata and ground truth).

Choices (documented for the report):
- CUAD: stratified by contract type (PDF folder), fixed seed, so every agreement type appears.
- Contract types centred on one individual (e.g. endorsement deals) are excluded
  (data minimisation, see data/PROVENANCE.md).
- For `pdf_share` of the CUAD contracts the PDF is indexed instead of the TXT, so the
  corpus really contains both formats; for 10 contracts BOTH are indexed, as a built-in
  near-duplicate test (requirement A).
- ContractNLI: the official *test* split is indexed for contradiction questions; train/dev
  are used only for fine-tuning and tuning, never indexed.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", Path(str(s)).stem.lower())


def main() -> None:
    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))["subset"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=cfg["cuad_contracts"])
    args = ap.parse_args()
    rng = random.Random(cfg["seed"])
    OUT.mkdir(parents=True, exist_ok=True)

    cuad = RAW / "cuad"
    pdfs = {norm(p): p for p in cuad.rglob("*.pdf")} | {norm(p): p for p in cuad.rglob("*.PDF")}
    txts = {norm(p): p for p in cuad.rglob("*.txt")
            if not (p.stem.lower() in {"license", "readme"} or "readme" in p.stem.lower())}
    excluded = [x.lower() for x in cfg["exclude_types"]]

    by_type: dict[str, list[str]] = {}
    for key, pdf in pdfs.items():
        ctype = pdf.parent.name
        if any(x in ctype.lower() for x in excluded) or key not in txts:
            continue
        by_type.setdefault(ctype, []).append(key)
    for v in by_type.values():
        v.sort()
        rng.shuffle(v)

    # round-robin over types until n contracts are picked (stratified sample)
    picked, types = [], sorted(by_type)
    while len(picked) < args.n and any(by_type[t] for t in types):
        for t in types:
            if by_type[t] and len(picked) < args.n:
                picked.append((t, by_type[t].pop()))

    rows = []
    n_pdf = int(len(picked) * cfg["pdf_share"])
    for i, (ctype, key) in enumerate(picked):
        fmt = "pdf" if i < n_pdf else "txt"
        path = pdfs[key] if fmt == "pdf" else txts[key]
        rows.append({"doc_id": f"cuad-{i:03d}", "source": "cuad", "contract_type": ctype, "format": fmt,
                     "path": path.relative_to(ROOT).as_posix(), "split": "corpus", "match_key": key})
    # near-duplicate test: add the other format for the first 10 contracts
    for i, (ctype, key) in enumerate(picked[:10]):
        other = txts[key] if i < n_pdf else pdfs[key]
        rows.append({"doc_id": f"cuad-{i:03d}-dup", "source": "cuad", "contract_type": ctype,
                     "format": other.suffix.lower().lstrip("."), "path": other.relative_to(ROOT).as_posix(),
                     "split": "corpus-duplicate-test", "match_key": key})

    # ContractNLI test split
    nli_files = [p for p in (RAW / "contractnli").rglob("*.json") if p.stem.lower() == "test"]
    if nli_files:
        data = json.loads(nli_files[0].read_text(encoding="utf-8"))
        for d in data["documents"]:
            rows.append({"doc_id": f"nli-{d['id']}", "source": "contractnli",
                         "contract_type": d.get("document_type", "nda"), "format": "json",
                         "path": nli_files[0].relative_to(ROOT).as_posix(), "split": "test",
                         "match_key": d.get("file_name", "")})
    else:
        print("!! ContractNLI test.json not found - run ingest/download_data.py first")

    sub = pd.DataFrame(rows)
    sub.drop(columns=["match_key"]).to_csv(OUT / "subset.csv", index=False)

    # CUAD expert labels for the selected contracts
    csvs = [p for p in cuad.rglob("*.csv") if "master" in p.name.lower()]
    if csvs:
        labels = pd.read_csv(csvs[0])
        fname_col = labels.columns[0]  # first column holds the contract file name
        labels["match_key"] = labels[fname_col].map(norm)
        keep = labels[labels["match_key"].isin({k for _, k in picked})]
        keep = keep.merge(sub[sub["split"] == "corpus"][["doc_id", "match_key"]], on="match_key")
        keep.drop(columns=["match_key"]).to_csv(OUT / "cuad_labels_subset.csv", index=False)
        print(f"CUAD labels for {len(keep)} of {len(picked)} selected contracts -> cuad_labels_subset.csv")
    else:
        print("!! CUAD master clauses CSV not found")

    print(f"Selected {len(picked)} CUAD contracts over {len(types)} types "
          f"({n_pdf} as PDF, {len(picked) - n_pdf} as TXT, +10 duplicate-test copies), "
          f"{(sub['source'] == 'contractnli').sum()} ContractNLI test documents.")
    print(f"Wrote {OUT / 'subset.csv'}")


if __name__ == "__main__":
    main()

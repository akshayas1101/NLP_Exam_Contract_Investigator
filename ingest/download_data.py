"""Phase 1: download and unpack the two public contract datasets, then write an inventory.

  python ingest/download_data.py

Datasets (both CC BY 4.0):
  CUAD v1      - 510 commercial contracts as PDF + TXT, expert clause labels as CSV + JSON
                 https://zenodo.org/records/4595826
  ContractNLI  - 607 contracts (mostly NDAs), 17 hypotheses labelled
                 Entailment / Contradiction / NotMentioned with evidence spans
                 https://stanfordnlp.github.io/contract-nli

If a download fails (network, firewall), download the zip in your browser from the URL
below and put it in data/raw/ under the file name shown; the script then just unpacks it.
"""
from __future__ import annotations

import json
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

SOURCES = {
    "cuad": {
        "url": "https://zenodo.org/records/4595826/files/CUAD_v1.zip?download=1",
        "zip": "CUAD_v1.zip",
        "dir": "cuad",
        "licence": "CC BY 4.0",
        "citation": "Hendrycks et al. (2021), CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review",
    },
    "contractnli": {
        "url": "https://stanfordnlp.github.io/contract-nli/resources/contract-nli.zip",
        "zip": "contract-nli.zip",
        "dir": "contractnli",
        "licence": "CC BY 4.0",
        "citation": "Koreeda & Manning (2021), ContractNLI, Findings of EMNLP 2021",
    },
}


def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  already have {dest.name} ({dest.stat().st_size/1e6:.1f} MB)")
        return
    print(f"  downloading {url}")
    with requests.get(url, stream=True, timeout=120,
                      headers={"User-Agent": "contract-investigator (academic project)"}) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        tmp = dest.with_suffix(".part")
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
        tmp.rename(dest)


def unpack(zpath: Path, out: Path) -> None:
    if out.exists() and any(out.rglob("*")):
        print(f"  already unpacked into {out.relative_to(ROOT)}")
        return
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        for m in z.infolist():
            # skip macOS metadata and refuse paths that escape the target folder
            if m.filename.startswith("__MACOSX") or ".." in Path(m.filename).parts:
                continue
            z.extract(m, out)
    print(f"  unpacked into {out.relative_to(ROOT)}")


def is_meta(p: Path) -> bool:
    """README / LICENSE files shipped with the data (not contracts - note many contracts are
    'License Agreements', so match the whole file name, not a substring)."""
    stem = p.stem.lower()
    return stem in {"license", "readme"} or "readme" in stem


def inventory_cuad(d: Path) -> dict:
    pdfs = list(d.rglob("*.pdf")) + list(d.rglob("*.PDF"))
    txts = list(d.rglob("*.txt"))
    txts = [t for t in txts if not is_meta(t)]
    csvs = [p for p in d.rglob("*.csv") if "master" in p.name.lower()]
    jsons = [p for p in d.rglob("*.json") if "cuad" in p.name.lower()]
    # Contract type = the folder the PDF sits in (CUAD groups PDFs by agreement type)
    types = Counter(p.parent.name for p in pdfs)
    return {
        "pdf_files": len(pdfs),
        "txt_files": len(txts),
        "master_clauses_csv": [str(p.relative_to(ROOT)) for p in csvs],
        "squad_json": [str(p.relative_to(ROOT)) for p in jsons],
        "pdf_folders_by_type": dict(types.most_common()),
    }


def inventory_contractnli(d: Path) -> dict:
    info = {"splits": {}}
    for p in sorted(d.rglob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError):
            continue
        if not isinstance(data, dict) or "documents" not in data:
            continue
        docs = data["documents"]
        choices = Counter(
            a["choice"]
            for doc in docs
            for a in doc.get("annotation_sets", [{}])[0].get("annotations", {}).values()
        )
        info["splits"][p.stem] = {"file": str(p.relative_to(ROOT)), "documents": len(docs),
                                  "labels": dict(choices)}
        info["hypotheses"] = {k: v.get("hypothesis", v.get("short_description", ""))
                              for k, v in data.get("labels", {}).items()}
    return info


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    inv = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "sources": {}}
    for name, s in SOURCES.items():
        print(f"\n[{name}]")
        zpath = RAW / s["zip"]
        try:
            download(s["url"], zpath)
        except Exception as e:  # noqa: BLE001
            print(f"  !! download failed: {e}\n  -> download {s['url']} in your browser, save it as "
                  f"data/raw/{s['zip']}, and run this script again.")
            continue
        unpack(zpath, RAW / s["dir"])
        entry = {k: s[k] for k in ("url", "licence", "citation")}
        entry["inventory"] = (inventory_cuad if name == "cuad" else inventory_contractnli)(RAW / s["dir"])
        inv["sources"][name] = entry

    (RAW / "INVENTORY.json").write_text(json.dumps(inv, indent=2), encoding="utf-8")
    print("\n=== Inventory ===")
    c = inv["sources"].get("cuad", {}).get("inventory")
    if c:
        print(f"CUAD: {c['pdf_files']} PDFs, {c['txt_files']} TXTs, master CSV: {c['master_clauses_csv']}")
        print("      contract types (top 8):", list(c["pdf_folders_by_type"].items())[:8])
    n = inv["sources"].get("contractnli", {}).get("inventory")
    if n:
        for split, v in n["splits"].items():
            print(f"ContractNLI {split}: {v['documents']} docs, labels {v['labels']}")
        print(f"ContractNLI hypotheses: {len(n.get('hypotheses', {}))}")
    print(f"\nWrote {RAW / 'INVENTORY.json'}")
    if len(inv["sources"]) < 2:
        sys.exit(1)


if __name__ == "__main__":
    main()

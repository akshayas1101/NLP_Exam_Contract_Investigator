"""Build or check the data manifests with SHA-256 checksums.

  python ingest/verify_data.py --build   # you, once the data is downloaded: records names + checksums
  python ingest/verify_data.py           # examiner: checks every listed file is present and identical

Manifest written/read: data/raw/MANIFEST.csv (file_name, sha256, bytes) for the dataset zips
and the evaluation files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = {
    "raw": (ROOT / "data/raw", {".zip"}),
    "eval": (ROOT / "eval", {".jsonl"}),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build() -> None:
    for name, (folder, exts) in FOLDERS.items():
        files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in exts
                       and "template" not in p.name)
        with open(folder / "MANIFEST.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file_name", "sha256", "bytes"])
            for p in files:
                w.writerow([p.relative_to(folder).as_posix(), sha256(p), p.stat().st_size])
        print(f"{name}: {len(files)} files recorded in {folder / 'MANIFEST.csv'}")


def check() -> None:
    bad = 0
    for name, (folder, _) in FOLDERS.items():
        man = folder / "MANIFEST.csv"
        if not man.exists():
            print(f"[{name}] no MANIFEST.csv - skipped")
            continue
        for row in csv.DictReader(open(man, encoding="utf-8")):
            p = folder / row["file_name"]
            if not p.exists():
                status = "MISSING"
            elif sha256(p) != row["sha256"]:
                status = "CHANGED"
            else:
                status = "OK"
            bad += status != "OK"
            print(f"[{name}] {status:8} {row['file_name']}")
    print("\nAll files match." if bad == 0 else f"\n{bad} file(s) missing or different.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    build() if ap.parse_args().build else check()

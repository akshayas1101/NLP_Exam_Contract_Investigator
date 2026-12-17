"""Parsing: one function per input format -> (text, page_starts, title).

Formats (requirement A: at least three):
  .pdf   PyMuPDF, page by page (page offsets kept so answers can cite a page)
  .txt   plain text (UTF-8, falls back to cp1252)
  .json  ContractNLI document (one NDA inside the split file)
  .html / .htm   BeautifulSoup text (for documents added later)
  .docx  python-docx if installed (for documents added later)
Also: e-mail addresses and phone numbers are redacted before anything is stored (data protection).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
PHONE = re.compile(r"(?<![\w/.-])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?![\w/-])")


def redact(text: str) -> tuple[str, int]:
    text, n1 = EMAIL.subn("[EMAIL]", text)
    text, n2 = PHONE.subn("[PHONE]", text)
    return text, n1 + n2


def clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ").replace("​", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # de-hyphenate line breaks (PDF)
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def read_txt(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def parse_pdf(path: Path) -> tuple[str, list[int]]:
    import pymupdf
    parts, starts, pos = [], [], 0
    with pymupdf.open(path) as pdf:
        for page in pdf:
            t = clean(page.get_text())
            starts.append(pos)
            parts.append(t)
            pos += len(t) + 2
    return "\n\n".join(parts), starts


@lru_cache(maxsize=4)
def _nli_split(path: str) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {d["id"]: d for d in data["documents"]}


def parse_file(path: Path, nli_id: int | None = None) -> dict:
    """Return {'text', 'page_starts', 'title'} for one document (text already cleaned + redacted)."""
    suf = path.suffix.lower()
    starts = [0]
    if suf == ".json":
        d = _nli_split(str(path))[nli_id]
        text, title = clean(d["text"]), d.get("file_name", f"NDA {nli_id}")
    elif suf == ".pdf":
        text, starts = parse_pdf(path)
        title = path.stem
    elif suf in (".html", ".htm"):
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(read_txt(path), "lxml")
        for s in soup(["script", "style"]):
            s.decompose()
        text, title = clean(soup.get_text("\n")), (soup.title.string if soup.title else path.stem)
    elif suf == ".docx":
        import docx  # pip install python-docx
        text, title = clean("\n".join(p.text for p in docx.Document(path).paragraphs)), path.stem
    else:
        text, title = clean(read_txt(path)), path.stem
    # redaction only changes characters after the page starts within a page, so offsets stay close;
    # recompute page starts exactly by redacting page by page
    if len(starts) > 1:
        pages = [text[s:(starts[i + 1] - 2 if i + 1 < len(starts) else len(text))] for i, s in enumerate(starts)]
        red, n, new_starts, pos = [], 0, [], 0
        for p in pages:
            r, k = redact(p)
            red.append(r); n += k; new_starts.append(pos); pos += len(r) + 2
        text, starts = "\n\n".join(red), new_starts
    else:
        text, n = redact(text)
    return {"text": text, "page_starts": starts, "title": str(title)[:200], "n_redactions": n}

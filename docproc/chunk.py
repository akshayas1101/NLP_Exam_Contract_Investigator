"""Clause-aware chunking.

1. Split the document at clause headings (numbered sections, 'Section 4.2', 'ARTICLE III', 'EXHIBIT A',
   all-caps headings) -> clause units.
2. Pack consecutive units into chunks of at most `size_tokens`; a unit longer than that is cut into
   overlapping windows (`overlap_tokens`).
With split_on_clauses: false it falls back to plain fixed windows with overlap (baseline for the
chunk-size / chunking-strategy experiment in Phase 7).
Each chunk keeps char offsets into the document text, its page and the heading of its first clause.
"""
from __future__ import annotations

import bisect
import re

KEYWORD_HEAD = re.compile(
    r"^(?:section|article|clause|schedule|exhibit|appendix|annex|attachment)\s+[\dIVXLC]+[A-Z]?(?:\.\d+)*\b",
    re.IGNORECASE | re.MULTILINE)
OTHER_HEAD = re.compile(
    r"^(?:\d{1,2}(?:\.\d{1,2}){0,3}\.?\s+[A-Z(\"“]"   # 1.  / 2.3 / 10.1.2 followed by a capital
    r"|[IVX]{1,5}\.\s+[A-Z]"                                 # IV. TERM
    r"|[A-Z][A-Z0-9 ,&'/-]{3,60}$)",                          # ALL-CAPS HEADING LINE
    re.MULTILINE)


def _heading_starts(text: str) -> list[int]:
    found = sorted({m.start() for m in KEYWORD_HEAD.finditer(text)} | {m.start() for m in OTHER_HEAD.finditer(text)})
    return [0] + [p for p in found if p > 0]


def _windows(text: str, start: int, end: int, size_w: int, overlap_w: int):
    """Yield (s, e) char spans of word windows inside text[start:end]."""
    spans = [(m.start() + start, m.end() + start) for m in re.finditer(r"\S+", text[start:end])]
    if not spans:
        return
    step = max(1, size_w - overlap_w)
    for i in range(0, len(spans), step):
        j = min(i + size_w, len(spans))
        yield spans[i][0], spans[j - 1][1]
        if j == len(spans):
            break


def chunk_document(doc_id: str, text: str, page_starts: list[int], size_tokens: int = 512,
                   overlap_tokens: int = 64, split_on_clauses: bool = True) -> list[dict]:
    size_w = max(20, int(size_tokens / 1.3))
    overlap_w = int(overlap_tokens / 1.3)
    spans: list[tuple[int, int, str]] = []          # (start, end, section heading)
    if not split_on_clauses:
        spans = [(s, e, "") for s, e in _windows(text, 0, len(text), size_w, overlap_w)]
    else:
        hs = _heading_starts(text) + [len(text)]
        units = [(hs[i], hs[i + 1]) for i in range(len(hs) - 1) if text[hs[i]:hs[i + 1]].strip()]
        cur_s, cur_e, cur_w, cur_head = None, None, 0, ""
        for s, e in units:
            n = len(text[s:e].split())
            head = text[s:e].strip().split("\n", 1)[0][:100]
            if n > size_w:                               # long clause: flush, then window it
                if cur_s is not None:
                    spans.append((cur_s, cur_e, cur_head)); cur_s = None
                spans += [(a, b, head) for a, b in _windows(text, s, e, size_w, overlap_w)]
                continue
            if cur_s is not None and cur_w + n > size_w:
                spans.append((cur_s, cur_e, cur_head)); cur_s = None
            if cur_s is None:
                cur_s, cur_w, cur_head = s, 0, head
            cur_e, cur_w = e, cur_w + n
        if cur_s is not None:
            spans.append((cur_s, cur_e, cur_head))
    out = []
    for i, (s, e, head) in enumerate(spans):
        body = " ".join(text[s:e].split())
        if not body:
            continue
        out.append({"chunk_id": f"{doc_id}#{i:04d}", "doc_id": doc_id, "seq": i, "text": body,
                    "char_start": s, "char_end": e, "page": bisect.bisect_right(page_starts, s),
                    "section": " ".join(head.split()), "n_tokens": int(len(body.split()) * 1.3) + 1})
    return out

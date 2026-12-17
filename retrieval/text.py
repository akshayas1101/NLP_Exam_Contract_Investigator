"""Tokenisation shared by BM25 and the router (no external NLP library, so BM25 is fully 'from scratch')."""
from __future__ import annotations

import re
import unicodedata

STOP = set("""a an and are as at be been being but by can could did do does for from had has have he her his i if in
into is it its may me might must my no nor not of on or our shall she should so such than that the their them then
there these they this those to under upon us was we were what when where which while who whom why will with would
you your any all each other hereby herein hereof hereto hereunder thereof therein""".split())


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def stem(w: str) -> str:
    """Very light suffix stripping (plural / -ing / -ed) so 'terminates' ~ 'termination' partly match."""
    for suf, rep in (("ations", "ate"), ("ation", "ate"), ("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)] + rep
    return w


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", strip_accents(text).lower())
    return [stem(t) for t in toks if t not in STOP and len(t) > 1]


def norm_text(text: str) -> str:
    """Lower-case, accents removed, only letters/digits/single spaces (for entity matching)."""
    return " ".join(re.findall(r"[a-z0-9]+", strip_accents(text).lower()))

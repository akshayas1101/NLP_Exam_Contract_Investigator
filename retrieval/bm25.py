"""Okapi BM25 implemented from scratch (requirement B: at least one retriever built without a library).

score(q, d) = sum_t idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
idf(t)      = ln( (N - df(t) + 0.5) / (df(t) + 0.5) + 1 )      (the non-negative Lucene variant)

Inverted index: term -> (array of chunk positions, array of term frequencies). Documents can be added
at any time (incremental indexing): df, N and avgdl are updated, scores are computed at query time.
"""
from __future__ import annotations

import math
import pickle
from collections import Counter
from pathlib import Path

import numpy as np

from .text import tokenize


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.ids: list[str] = []            # chunk ids, position = internal index
        self.doc_len: list[int] = []
        self.postings: dict[str, tuple[list[int], list[int]]] = {}

    # ------------------------------------------------------------ indexing
    def add(self, chunk_ids: list[str], texts: list[str]) -> None:
        for cid, text in zip(chunk_ids, texts):
            pos = len(self.ids)
            toks = tokenize(text)
            self.ids.append(cid)
            self.doc_len.append(len(toks))
            for t, tf in Counter(toks).items():
                p = self.postings.setdefault(t, ([], []))
                p[0].append(pos); p[1].append(tf)
        self._arrays = None

    def _prepare(self):
        if getattr(self, "_arrays", None) is None:
            self._arrays = {t: (np.asarray(p[0]), np.asarray(p[1], dtype=np.float32)) for t, p in self.postings.items()}
            self._dl = np.asarray(self.doc_len, dtype=np.float32)
            self._avgdl = float(self._dl.mean()) if len(self._dl) else 1.0

    def idf(self, term: str) -> float:
        n, df = len(self.ids), len(self.postings.get(term, ((), ()))[0])
        return math.log((n - df + 0.5) / (df + 0.5) + 1.0)

    # ------------------------------------------------------------ search
    def scores(self, query: str) -> np.ndarray:
        self._prepare()
        s = np.zeros(len(self.ids), dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self._dl / self._avgdl)
        for t in set(tokenize(query)):
            if t not in self._arrays:
                continue
            pos, tf = self._arrays[t]
            s[pos] += self.idf(t) * tf * (self.k1 + 1) / (tf + norm[pos])
        return s

    def search(self, query: str, k: int = 10, allowed: np.ndarray | None = None) -> list[tuple[str, float]]:
        """allowed: optional boolean mask over chunk positions (restrict to some documents)."""
        s = self.scores(query)
        if allowed is not None:
            s = np.where(allowed, s, -1.0)
        top = np.argsort(-s)[:k]
        return [(self.ids[i], float(s[i])) for i in top if s[i] > 0]

    # ------------------------------------------------------------ persistence
    def save(self, path: Path) -> None:
        self._arrays = None
        with open(path, "wb") as f:
            pickle.dump(self.__dict__, f)

    @classmethod
    def load(cls, path: Path) -> "BM25":
        obj = cls()
        with open(path, "rb") as f:
            obj.__dict__.update(pickle.load(f))
        obj._arrays = None
        return obj

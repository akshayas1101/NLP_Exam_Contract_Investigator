"""Exact and near-duplicate detection.

- exact: SHA-256 of the normalised text (lower-case words only)
- near_duplicate: MinHash estimate of Jaccard similarity over word shingles >= near_threshold
  (catches the same contract indexed once as PDF and once as TXT)
- overlaps: a large share of one document is inside the other (containment >= containment_threshold,
  default 0.5) but they are not near-duplicates, e.g. an amendment that repeats clauses of the
  agreement it amends. build_corpus turns this into AMENDS (if the smaller one is an amendment),
  CONTAINS (containment >= 0.8) or OVERLAPS_WITH.
Containment is estimated from MinHash Jaccard and the shingle-set sizes:
  |A n B| = J (|A| + |B|) / (1 + J),  containment(A in B) = |A n B| / |A|.
Exact and near duplicates get a canonical document (the original doc_id, then TXT over PDF); retrieval
indexes only canonical documents, so the same contract is never retrieved twice.
"""
from __future__ import annotations

import hashlib

import numpy as np
from datasketch import MinHash

from .common import words


def sha256_norm(text: str) -> str:
    return hashlib.sha256(" ".join(words(text)).encode()).hexdigest()


def shingles(text: str, k: int) -> set[bytes]:
    w = words(text)
    if len(w) < k:
        return {" ".join(w).encode()} if w else set()
    return {" ".join(w[i:i + k]).encode() for i in range(len(w) - k + 1)}


def minhash(text: str, k: int, num_perm: int) -> tuple[np.ndarray, int]:
    sh = shingles(text, k)
    m = MinHash(num_perm=num_perm, seed=1)
    if sh:
        m.update_batch(list(sh))
    return m.hashvalues.astype(np.uint64), len(sh)


def compare(sig_a, n_a, sig_b, n_b) -> tuple[float, float, float]:
    j = float(np.mean(sig_a == sig_b))
    inter = j * (n_a + n_b) / (1 + j) if (n_a + n_b) else 0.0
    return j, min(1.0, inter / max(n_a, 1)), min(1.0, inter / max(n_b, 1))


def classify_pair(j, c_ab, c_ba, same_sha, near_t, cont_t) -> str | None:
    if same_sha:
        return "exact"
    if j >= near_t:
        return "near_duplicate"
    if max(c_ab, c_ba) >= cont_t:
        return "overlaps"
    return None


def find_pairs(docs: list[dict], cfg: dict, only_new: set[str] | None = None) -> list[dict]:
    """docs: dicts with doc_id, sha256, sig (np.ndarray), n_shingles. only_new: compare these against all."""
    near_t, cont_t = cfg["dedup"]["near_threshold"], cfg["dedup"]["containment_threshold"]
    out = []
    for i in range(len(docs)):
        for k in range(i + 1, len(docs)):
            a, b = docs[i], docs[k]
            if only_new and a["doc_id"] not in only_new and b["doc_id"] not in only_new:
                continue
            j, c_ab, c_ba = compare(a["sig"], a["n_shingles"], b["sig"], b["n_shingles"])
            kind = classify_pair(j, c_ab, c_ba, a["sha256"] == b["sha256"], near_t, cont_t)
            # small documents (a few shingles) give unreliable containment; require 200+ shingles
            if kind == "overlaps" and min(a["n_shingles"], b["n_shingles"]) < 200:
                kind = None
            if kind:
                out.append({"a": a["doc_id"], "b": b["doc_id"], "jaccard": round(j, 4),
                            "containment_a_in_b": round(c_ab, 4), "containment_b_in_a": round(c_ba, 4),
                            "kind": kind})
    return out


def canonical_map(doc_ids: list[str], formats: dict[str, str], pairs: list[dict]) -> dict[str, tuple[str, str]]:
    """Union-find over exact/near pairs -> {doc_id: (canonical_id, dup_kind)}."""
    parent = {d: d for d in doc_ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    kind_of = {}
    for p in pairs:
        if p["kind"] in ("exact", "near_duplicate"):
            parent[find(p["a"])] = find(p["b"])
            kind_of[p["a"]] = kind_of[p["b"]] = p["kind"]
    groups: dict[str, list[str]] = {}
    for d in doc_ids:
        groups.setdefault(find(d), []).append(d)
    res = {}
    for members in groups.values():
        # keep the original id (evaluation labels use it), then prefer TXT over PDF
        canon = sorted(members, key=lambda d: ("-dup" in d, formats.get(d) != "txt", len(d), d))[0]
        for d in members:
            if len(members) == 1:
                res[d] = (d, "unique")
            else:
                res[d] = (canon, "canonical" if d == canon else kind_of.get(d, "near_duplicate"))
    return res

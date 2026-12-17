"""Dense retrieval: sentence-transformer embeddings + FAISS.

index 'flat' = exact inner-product search (IndexFlatIP); 'hnsw' = approximate (IndexHNSWFlat, M=32).
Embeddings are L2-normalised, so inner product = cosine similarity. BGE models get their query prefix.
Embeddings are stored per model under data/processed/index/<model>/ so models can be compared
(experiment) and new chunks are appended without re-embedding old ones (incremental).
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np

BGE_PREFIX = "Represent this sentence for searching relevant passages: "


def slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", model.split("/")[-1])


class Dense:
    def __init__(self, model_name: str, index_dir: Path, index_type: str = "flat"):
        self.model_name, self.index_type = model_name, index_type
        self.dir = Path(index_dir) / slug(model_name)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._model, self._index = None, None
        self.ids: list[str] = json.loads((self.dir / "ids.json").read_text()) if (self.dir / "ids.json").exists() else []
        self.emb = np.load(self.dir / "emb.npy") if (self.dir / "emb.npy").exists() else np.zeros((0, 0), np.float32)

    @property
    def model(self):
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name, device="cuda" if torch.cuda.is_available() else "cpu")
        return self._model

    def encode(self, texts: list[str], query: bool = False, bs: int = 64) -> np.ndarray:
        if query and "bge" in self.model_name.lower():
            texts = [BGE_PREFIX + t for t in texts]
        return self.model.encode(texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=len(texts) > 200,
                                 convert_to_numpy=True).astype(np.float32)

    def add(self, chunk_ids: list[str], texts: list[str]) -> float:
        t0 = time.time()
        e = self.encode(texts)
        self.emb = e if self.emb.size == 0 else np.vstack([self.emb, e])
        self.ids += chunk_ids
        np.save(self.dir / "emb.npy", self.emb)
        (self.dir / "ids.json").write_text(json.dumps(self.ids))
        self._index = None
        return time.time() - t0

    def index(self):
        if self._index is None:
            import faiss
            d = self.emb.shape[1]
            if self.index_type == "hnsw":
                idx = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
                idx.hnsw.efConstruction = 200
                idx.hnsw.efSearch = 64
            else:
                idx = faiss.IndexFlatIP(d)
            idx.add(self.emb)
            self._index = idx
        return self._index

    def search(self, query: str, k: int = 10, allowed: np.ndarray | None = None) -> list[tuple[str, float]]:
        q = self.encode([query], query=True)
        if allowed is not None:                      # restricted search: exact scoring on the subset
            pos = np.flatnonzero(allowed)
            if len(pos) == 0:
                return []
            s = self.emb[pos] @ q[0]
            top = np.argsort(-s)[:k]
            return [(self.ids[pos[i]], float(s[i])) for i in top]
        D, I = self.index().search(q, k)
        return [(self.ids[i], float(d)) for d, i in zip(D[0], I[0]) if i >= 0]

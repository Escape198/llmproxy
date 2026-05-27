from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    dim: int

    def embed(self, text: str) -> np.ndarray: ...


class DeterministicHashEmbedder:
    def __init__(self, dim: int = 256) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        text = text.lower()
        # word unigrams
        for tok in text.split():
            self._accumulate(vec, f"w:{tok}")
        # char 3-grams
        padded = f"  {text}  "
        for i in range(len(padded) - 2):
            self._accumulate(vec, f"c:{padded[i : i + 3]}")
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def _accumulate(self, vec: np.ndarray, feature: str) -> None:
        h = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "little") % self.dim
        sign = 1.0 if (h[4] & 1) == 0 else -1.0
        vec[idx] += sign


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, text: str) -> np.ndarray:
        v = self._model.encode(text, normalize_embeddings=True)
        return np.asarray(v, dtype=np.float32)


def build_embedder(kind: str, *, dim: int = 256, model_name: str = "") -> Embedder:
    if kind == "hashing":
        return DeterministicHashEmbedder(dim=dim)
    if kind == "sentence_transformers":
        return SentenceTransformerEmbedder(model_name=model_name)
    raise ValueError(f"unknown embedder kind: {kind}")


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def cosine_matrix(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    q_norm = float(np.linalg.norm(query))
    if q_norm == 0.0 or matrix.size == 0:
        return np.zeros(matrix.shape[0], dtype=np.float32)
    m_norms = np.linalg.norm(matrix, axis=1)
    m_norms = np.where(m_norms == 0, 1.0, m_norms)
    sims = matrix @ query / (m_norms * q_norm)
    return np.asarray(sims, dtype=np.float32)

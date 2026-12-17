"""Dense (embedding) retrieval. Vectors are L2-normalised and searched with a brute-force
dot product, which is fast enough for a catalogue of a few thousand chunks on a phone and
needs no vector database."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from .bm25 import ScoredDoc

EmbedFn = Callable[[Sequence[str]], np.ndarray]


class DenseIndex:
    def __init__(self, documents: list[str], embed: EmbedFn):
        self.embed = embed
        self.matrix = _normalise(np.asarray(embed(documents), dtype=np.float32))

    def search(self, query: str, k: int = 5) -> list[ScoredDoc]:
        q = _normalise(np.asarray(self.embed([query]), dtype=np.float32))[0]
        scores = self.matrix @ q
        top = np.argsort(-scores)[:k]
        return [ScoredDoc(int(i), float(scores[i])) for i in top]

    def save(self, path: str) -> None:
        np.save(path, self.matrix)


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.clip(norms, 1e-12, None)


class LiteRTEmbedder:
    """On-device embeddings through LiteRT-LM's EmbeddingEngine (for example an
    EmbeddingGemma .litertlm/.tflite model). Imported lazily so the rest of the package
    works without litert-lm-api installed."""

    def __init__(self, model_path: str, query_prefix: str = "", doc_prefix: str = ""):
        import litert_lm

        self._litert = litert_lm
        self.engine = litert_lm.EmbeddingEngine(model_path)
        self.options = litert_lm.EmbeddingOptions(normalize=True)
        self.query_prefix, self.doc_prefix = query_prefix, doc_prefix

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        vectors = [self.engine.compute_embedding(t, self.options).embedding for t in texts]
        return np.asarray(vectors, dtype=np.float32)

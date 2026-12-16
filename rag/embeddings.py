"""Local sentence-embedding model (free, no API key)."""

from __future__ import annotations

from sentence_transformers import SentenceTransformer

_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    """Wraps a SentenceTransformer; returns L2-normalised vectors for cosine search."""

    def __init__(self, model_name: str) -> None:
        self._model = SentenceTransformer(model_name)
        self._query_prefix = _BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        vectors = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 64,
        )
        return vectors.tolist()

    def embed_query(self, query: str) -> list[float]:
        vector = self._model.encode(self._query_prefix + query, normalize_embeddings=True)
        return vector.tolist()

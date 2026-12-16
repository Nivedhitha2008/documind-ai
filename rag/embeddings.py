"""Gemini-based text embeddings."""

from __future__ import annotations

from google import genai
from google.genai import types


class Embedder:
    """Generate document and query embeddings using Gemini."""

    def __init__(self, model_name: str, api_key: str) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for embeddings.")

        self._client = genai.Client(api_key=api_key)
        self._model = model_name

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        vectors = []

        for text in texts:
            response = self._client.models.embed_content(
                model=self._model,
                contents=text,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=768,
                ),
            )
            vectors.append(response.embeddings[0].values)

        return vectors

    def embed_documents(
        self, texts: list[str], batch_size: int = 32
    ) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, query: str) -> list[float]:
        return self._embed([query], "RETRIEVAL_QUERY")[0]
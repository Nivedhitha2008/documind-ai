"""Thin wrapper around a persistent Chroma collection."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import chromadb

from rag.chunker import Chunk

logger = logging.getLogger(__name__)

_BATCH_SIZE = 256


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    source: str
    page: int | None
    score: float  # cosine similarity, higher is better

    @property
    def citation(self) -> str:
        return f"{self.source}, p.{self.page}" if self.page else self.source


class VectorStore:
    def __init__(self, persist_dir: Path, collection_name: str) -> None:
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._name = collection_name
        self._collection = self._open()

    def _open(self):
        return self._client.get_or_create_collection(
            name=self._name, metadata={"hnsw:space": "cosine"}
        )

    def reset(self) -> None:
        """Drop and recreate the collection so re-ingesting never leaves stale chunks."""
        try:
            self._client.delete_collection(self._name)
        except Exception:  # collection did not exist yet
            logger.debug("Collection %s did not exist", self._name)
        self._collection = self._open()

    def count(self) -> int:
        return self._collection.count()

    def delete_source(self, source: str) -> None:
        """Remove older chunks for a filename before replacing its uploaded file."""
        self._collection.delete(where={"source": source})

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        for start in range(0, len(chunks), _BATCH_SIZE):
            batch = slice(start, start + _BATCH_SIZE)
            self._collection.upsert(
                ids=[c.id for c in chunks[batch]],
                documents=[c.text for c in chunks[batch]],
                embeddings=embeddings[batch],
                metadatas=[
                    {
                        "source": c.source,
                        "page": c.page if c.page is not None else -1,
                        "chunk_index": c.chunk_index,
                        "n_tokens": c.n_tokens,
                    }
                    for c in chunks[batch]
                ],
            )

    def query(self, embedding: list[float], k: int) -> list[RetrievedChunk]:
        total = self.count()
        if total == 0:
            raise RuntimeError("The vector store is empty. Run `python -m rag ingest` first.")
        result = self._collection.query(
            query_embeddings=[embedding],
            n_results=min(k, total),
            include=["documents", "metadatas", "distances"],
        )
        return [
            RetrievedChunk(
                text=doc,
                source=meta["source"],
                page=meta["page"] if meta["page"] >= 0 else None,
                score=1.0 - dist,
            )
            for doc, meta, dist in zip(
                result["documents"][0], result["metadatas"][0], result["distances"][0]
            )
        ]

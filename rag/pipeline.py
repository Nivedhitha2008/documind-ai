"""High-level orchestration: ingest -> retrieve -> generate."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from functools import cached_property

from rag.chunker import Chunk, chunk_documents
from rag.config import Settings
from rag.embeddings import Embedder
from rag.generator import GeminiGenerator
from rag.loader import load_documents
from rag.store import RetrievedChunk, VectorStore
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RAGAnswer:
    text: str
    sources: list[RetrievedChunk]

_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")


def _is_citation_heavy(text: str) -> bool:
    """Reference-list chunks have many years and arXiv IDs but little prose."""
    return len(_YEAR_RE.findall(text)) >= 8 or text.count("arXiv") >= 3


class RAGPipeline:
    """Heavy components are created lazily, so `inspect` needs no model or API key."""
    
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @cached_property
    def embedder(self) -> Embedder:
        return Embedder(
            self.settings.embedding_model,
            self.settings.gemini_api_key,
        )

    @cached_property
    def store(self) -> VectorStore:
        return VectorStore(self.settings.chroma_dir, self.settings.collection_name)

    @cached_property
    def generator(self) -> GeminiGenerator:
        return GeminiGenerator(self.settings.gemini_api_key, self.settings.llm_model)

    # --- ingestion -------------------------------------------------------
    def build_chunks(self) -> list[Chunk]:
        documents = load_documents(self.settings.data_dir)
        chunks = chunk_documents(
            documents, self.settings.chunk_size, self.settings.chunk_overlap
        )
        kept = [c for c in chunks if not _is_citation_heavy(c.text)]
        logger.info("Dropped %d citation-heavy chunks", len(chunks) - len(kept))
        return kept

    def ingest(self) -> int:
        chunks = self.build_chunks()
        logger.info("Embedding %d chunks with %s", len(chunks), self.settings.embedding_model)
        embeddings = self.embedder.embed_documents([c.text for c in chunks])
        self.store.reset()
        self.store.add(chunks, embeddings)
        return len(chunks)

    # --- retrieval -------------------------------------------------------
    def retrieve(self, question: str, k: int | None = None) -> list[RetrievedChunk]:
        embedding = self.embedder.embed_query(question)
        return self.store.query(embedding, k or self.settings.top_k)

    # --- generation ------------------------------------------------------
    def ask(self, question: str) -> RAGAnswer:
        chunks = self.retrieve(question)
        return RAGAnswer(self.generator.answer_with_context(question, chunks), chunks)

    def ask_without_retrieval(self, question: str) -> str:
        return self.generator.answer_without_context(question)

"""Sentence-aware, token-budgeted chunking with overlap.

Chunks never exceed ``chunk_size`` tokens and are built from whole sentences, so
they are not cut off mid-thought. The last ``chunk_overlap`` tokens' worth of
sentences are repeated at the start of the next chunk to preserve context across
boundaries.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from functools import lru_cache

import tiktoken

from rag.loader import Document

_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    source: str
    page: int | None
    chunk_index: int
    n_tokens: int


@lru_cache(maxsize=1)
def _encoder() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_encoder().encode(text))


def _split_units(text: str, max_tokens: int) -> list[tuple[str, int]]:
    """Split text into sentence-like units; hard-split any unit that is too long."""
    units: list[tuple[str, int]] = []
    for piece in _SPLIT_RE.split(text):
        piece = piece.strip()
        if not piece:
            continue
        n = count_tokens(piece)
        if n <= max_tokens:
            units.append((piece, n))
            continue
        tokens = _encoder().encode(piece)
        for start in range(0, len(tokens), max_tokens):
            window = tokens[start : start + max_tokens]
            units.append((_encoder().decode(window), len(window)))
    return units


def _overlap_tail(
    units: list[tuple[str, int]], overlap: int
) -> tuple[list[tuple[str, int]], int]:
    tail: list[tuple[str, int]] = []
    total = 0
    for unit in reversed(units):
        if total + unit[1] > overlap:
            break
        tail.insert(0, unit)
        total += unit[1]
    return tail, total


def chunk_text(text: str, chunk_size: int = 350, chunk_overlap: int = 50) -> list[str]:
    """Split ``text`` into overlapping chunks of at most ``chunk_size`` tokens."""
    if chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= chunk_overlap < chunk_size")

    chunks: list[str] = []
    current: list[tuple[str, int]] = []
    current_tokens = 0

    for unit in _split_units(text, chunk_size):
        if current and current_tokens + unit[1] > chunk_size:
            chunks.append(" ".join(u[0] for u in current))
            current, current_tokens = _overlap_tail(current, chunk_overlap)
            while current and current_tokens + unit[1] > chunk_size:
                current_tokens -= current.pop(0)[1]
        current.append(unit)
        current_tokens += unit[1]

    if current:
        chunks.append(" ".join(u[0] for u in current))
    return chunks


def _make_id(source: str, page: int | None, index: int, text: str) -> str:
    digest = hashlib.sha1(f"{source}|{page}|{index}|{text}".encode()).hexdigest()
    return digest[:16]


def chunk_documents(
    documents: list[Document], chunk_size: int = 350, chunk_overlap: int = 50
) -> list[Chunk]:
    """Chunk every document, keeping source/page metadata for citations."""
    counters: dict[str, int] = {}
    chunks: list[Chunk] = []
    for doc in documents:
        for text in chunk_text(doc.text, chunk_size, chunk_overlap):
            index = counters.get(doc.source, 0)
            counters[doc.source] = index + 1
            chunks.append(
                Chunk(
                    id=_make_id(doc.source, doc.page, index, text),
                    text=text,
                    source=doc.source,
                    page=doc.page,
                    chunk_index=index,
                    n_tokens=count_tokens(text),
                )
            )
    return chunks

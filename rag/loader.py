"""Load PDF, Markdown and plain-text files into :class:`Document` objects."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".pdf", ".md", ".txt"}


@dataclass(frozen=True)
class Document:
    """A unit of raw text plus where it came from."""

    text: str
    source: str
    page: int | None = None


def _clean(text: str, *, join_lines: bool = False) -> str:
    text = text.replace("\x00", "")
    if join_lines:  # PDFs hard-wrap lines mid-sentence
        text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_REFERENCES_RE = re.compile(r"(?im)^\s*(?:\d+\.?\s*)?(?:references|bibliography)\s*$")
_RUNNING_HEADER_RE = re.compile(r"[A-Z][A-Za-z]+ \d{4}, \d+, \d+ \d+ of \d+")
_LICENSE_BLOCK_RE = re.compile(r"Received:.*?\(CC BY[^)]*\) license\.", re.S)


def _load_pdf(path: Path, source: str) -> Iterator[Document]:
    reader = PdfReader(str(path))
    for number, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        match = _REFERENCES_RE.search(raw)
        if match:
            raw = raw[: match.start()]  # keep only the text before the heading
        text = _clean(raw, join_lines=True)
        text = _RUNNING_HEADER_RE.sub("", text)
        text = _LICENSE_BLOCK_RE.sub("", text).strip()
        if text:
            yield Document(text=text, source=source, page=number)
        if match:
            logger.info("Stopped %s at references (page %d)", source, number)
            return  # skip everything after the references heading


def _load_text(path: Path, source: str) -> Iterator[Document]:
    text = _clean(path.read_text(encoding="utf-8", errors="ignore"))
    if text:
        yield Document(text=text, source=source)


def load_documents(data_dir: Path) -> list[Document]:
    """Recursively load every supported file under ``data_dir``."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    documents: list[Document] = []
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        if path.name.lower() == "readme.md" and path.parent == data_dir:
            continue  # instructions for humans, not corpus content
        source = path.relative_to(data_dir).as_posix()
        loader = _load_pdf if path.suffix.lower() == ".pdf" else _load_text
        documents.extend(loader(path, source))
        logger.info("Loaded %s", source)

    if not documents:
        raise ValueError(
            f"No supported documents ({sorted(SUPPORTED_SUFFIXES)}) found in {data_dir}"
        )
    return documents

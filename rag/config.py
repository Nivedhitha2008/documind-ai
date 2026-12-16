"""Central configuration, read from environment variables with sane defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    chroma_dir: Path
    collection_name: str
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    llm_model: str
    gemini_api_key: str | None


def load_settings() -> Settings:
    """Build :class:`Settings` from ``.env`` / the process environment."""
    load_dotenv(PROJECT_ROOT / ".env")
    return Settings(
        data_dir=PROJECT_ROOT / os.getenv("DATA_DIR", "data"),
        chroma_dir=PROJECT_ROOT / os.getenv("CHROMA_DIR", "chroma_db"),
        collection_name=os.getenv("COLLECTION_NAME", "documents"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        chunk_size=int(os.getenv("CHUNK_SIZE", "350")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "50")),
        top_k=int(os.getenv("TOP_K", "4")),
        llm_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        gemini_api_key=os.getenv("GEMINI_API_KEY"),
    )

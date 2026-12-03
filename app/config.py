"""Central configuration.

Values that a user may reasonably change live in ``Settings`` and can be
overridden through environment variables or the ``.env`` file. Facts about the
knowledge base (which documents, where to fetch them) are constants below.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class SourceDocument:
    """A document in the knowledge base."""

    doc_id: str
    doc_name: str
    url: str
    filename: str
    expected_pages: int


DOCUMENTS: tuple[SourceDocument, ...] = (
    SourceDocument(
        doc_id="ai_100_1",
        doc_name="NIST AI RMF 1.0 (NIST AI 100-1)",
        url="https://nvlpubs.nist.gov/nistpubs/ai/nist.ai.100-1.pdf",
        filename="NIST.AI.100-1.pdf",
        expected_pages=48,
    ),
    SourceDocument(
        doc_id="ai_600_1",
        doc_name="NIST AI RMF Generative AI Profile (NIST AI 600-1)",
        url="https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf",
        filename="NIST.AI.600-1.pdf",
        expected_pages=64,
    ),
)


class Settings(BaseSettings):
    """Runtime settings, overridable via environment variables / ``.env``."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  # .env also holds settings used by later phases
    )

    # --- Embedding model (decision D9) ---
    embedding_model_id: str = "BAAI/bge-small-en-v1.5"
    embedding_dimension: int = 384
    # BGE v1.5 recommends this instruction for short queries (not for passages).
    embedding_query_instruction: str = (
        "Represent this sentence for searching relevant passages: "
    )

    # --- Reranker (decision D12) ---
    reranker_model_id: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # --- Vector store (decision D10) ---
    chroma_collection: str = "nist_ai_rmf"

    # --- Locations ---
    models_dir: Path = PROJECT_ROOT / "models"
    data_dir: Path = PROJECT_ROOT / "data"

    @property
    def embedding_model_dir(self) -> Path:
        return self.models_dir / self.embedding_model_id.split("/")[-1]

    @property
    def reranker_model_dir(self) -> Path:
        return self.models_dir / self.reranker_model_id.split("/")[-1]

    @property
    def raw_docs_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

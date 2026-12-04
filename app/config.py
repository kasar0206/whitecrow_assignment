"""Central configuration.

Values that a user may reasonably change live in ``Settings`` and can be
overridden through environment variables or the ``.env`` file. Facts about the
knowledge base (which documents, where to fetch them) are constants below.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class SourceDocument:
    """A document in the knowledge base.

    ``table_layout`` selects how the document's tables are parsed (decision D2):
    * ``"rmf_core"``  : AI RMF Core tables (Category | Subcategory), read from
      text blocks, because ``find_tables()`` misses 13 of the 72 subcategories.
    * ``"gai_actions"``: GenAI Profile action tables (Action ID | Suggested
      Action | GAI Risks), read with ``find_tables()`` (finds all 211 actions).
    """

    doc_id: str
    doc_name: str
    short_name: str  # used in chunk headers and citations
    url: str
    filename: str
    expected_pages: int
    table_layout: str
    skip_sections: tuple[str, ...] = ()  # bookmark titles whose content is not indexed


DOCUMENTS: tuple[SourceDocument, ...] = (
    SourceDocument(
        doc_id="ai_100_1",
        doc_name="NIST AI RMF 1.0 (NIST AI 100-1)",
        short_name="NIST AI RMF 1.0",
        url="https://nvlpubs.nist.gov/nistpubs/ai/nist.ai.100-1.pdf",
        filename="NIST.AI.100-1.pdf",
        expected_pages=48,
        table_layout="rmf_core",
    ),
    SourceDocument(
        doc_id="ai_600_1",
        doc_name="NIST AI RMF Generative AI Profile (NIST AI 600-1)",
        short_name="NIST AI 600-1 GenAI Profile",
        url="https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf",
        filename="NIST.AI.600-1.pdf",
        expected_pages=64,
        table_layout="gai_actions",
        # A bibliography matches queries by keyword but cannot answer them.
        skip_sections=("Appendix B. References",),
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

    # --- Chunking (decision D4); token counts use the embedding model's tokenizer ---
    chunk_max_tokens: int = 400  # prose chunks, header included
    chunk_overlap_tokens: int = 60  # prose only; whole sentences are carried over
    # Table items are self-contained, so a slightly larger budget keeps a whole
    # category / subcategory together more often. Still below BGE's 512 limit.
    table_chunk_max_tokens: int = 500

    # --- Vector store (decision D10) ---
    chroma_collection: str = "nist_ai_rmf"

    # --- Retrieval (decisions D11–D13, D15) ---
    retrieval_candidates_per_retriever: int = 20  # BM25 top-N and dense top-N
    # Fused candidates passed to the reranker. Measured: 10 gives the same hit@5
    # as 20 at half the CPU latency (~1.7 s vs ~3.5 s per query).
    retrieval_rerank_candidates: int = 10
    retrieval_top_k: int = 5  # chunks returned to the graph
    rrf_k: int = 60  # standard RRF constant (Cormack et al., 2009)
    # Minimum reranker score for a chunk to count as relevant. Measured on the
    # eval set: out-of-scope questions score <= 0.0001, every relevant chunk
    # >= 0.37. 0.1 sits well inside that gap. See eval/retrieval_results.md.
    relevance_threshold: float = 0.1

    # --- LLM (decisions D19–D21) ---
    llm_provider: str = "groq"  # tested: groq. Config-only (not exercised): azure_openai, bedrock_converse
    groq_api_key: SecretStr | None = None
    llm_router_model: str = "openai/gpt-oss-20b"  # contextualize + route, query rewrite
    llm_generator_model: str = "openai/gpt-oss-120b"  # answer generation
    llm_fallback_model: str = "qwen/qwen3.8-27b"  # separate Groq quota; strict JSON schema supported
    llm_reasoning_effort: str = "low"  # gpt-oss only: hidden reasoning tokens count against TPM
    llm_temperature: float = 0.0
    llm_requests_per_minute: int = 30  # Groq free tier, per model
    llm_max_retries: int = 3  # the Groq SDK honours `retry-after` (<= 60 s), else exponential backoff
    llm_timeout_seconds: float = 60.0
    llm_vision_enabled: bool = False  # D6: attach cited figure images (needs a multimodal model)
    llm_max_images: int = 2

    # --- Conversation and failure handling (decisions D16, D18) ---
    max_query_rewrites: int = 2
    history_turns: int = 6  # previous turns (user + assistant) given to the contextualizer
    history_message_max_chars: int = 600  # each older message is truncated to bound tokens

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

    @property
    def figures_dir(self) -> Path:
        return self.data_dir / "figures"

    @property
    def chunks_path(self) -> Path:
        return self.data_dir / "chunks.jsonl"

    @property
    def checkpoint_path(self) -> Path:
        return self.data_dir / "checkpoints.sqlite"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

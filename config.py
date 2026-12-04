"""All settings in one place.

Values a user may want to change live in ``Settings`` and can be overridden in
the ``.env`` file. Facts about the two documents are constants below.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class SourceDocument:
    """A document in the knowledge base.

    ``table_layout`` says how its tables are read:
    * "rmf_core":    AI RMF Core tables (Category | Subcategory), read from text blocks,
                     because PyMuPDF's find_tables() misses 13 of the 72 subcategories.
    * "gai_actions": GenAI Profile tables (Action ID | Suggested Action | GAI Risks),
                     read with find_tables() (finds all 211 actions).
    """

    doc_id: str
    doc_name: str
    short_name: str  # used in chunk headers
    url: str
    filename: str
    expected_pages: int
    table_layout: str
    skip_sections: tuple[str, ...] = ()  # sections that are not indexed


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
        skip_sections=("Appendix B. References",),  # a reference list matches keywords but answers nothing
    ),
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    # --- Embedding model ---
    embedding_model_id: str = "BAAI/bge-small-en-v1.5"
    embedding_dimension: int = 384
    embedding_query_instruction: str = "Represent this sentence for searching relevant passages: "  # BGE: queries only

    # --- Reranker ---
    reranker_model_id: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # --- Chunking (tokens counted with the embedding model's tokenizer) ---
    chunk_max_tokens: int = 400
    chunk_overlap_tokens: int = 60
    table_chunk_max_tokens: int = 500  # still below BGE's 512 limit

    # --- Vector store ---
    chroma_collection: str = "nist_ai_rmf"

    # --- Retrieval (values tuned by measurement on these documents) ---
    retrieval_candidates_per_retriever: int = 20  # BM25 top-N and vector top-N
    retrieval_rerank_candidates: int = 10  # same hit@5 as 20, half the CPU time
    retrieval_top_k: int = 5  # chunks given to the LLM
    rrf_k: int = 60
    relevance_threshold: float = 0.1  # out-of-scope questions score <= 0.0001, relevant chunks >= 0.34

    # --- LLM ---
    llm_provider: str = "groq"  # tested: groq. Config-only (not exercised): azure_openai, bedrock_converse
    groq_api_key: SecretStr | None = None
    llm_router_model: str = "openai/gpt-oss-20b"  # route + rewrite
    llm_generator_model: str = "openai/gpt-oss-120b"  # answer
    llm_fallback_model: str = "qwen/qwen3.8-27b"  # separate Groq quota
    llm_reasoning_effort: str = "low"  # gpt-oss only: hidden reasoning tokens count against the limit
    llm_temperature: float = 0.0
    llm_requests_per_minute: int = 30  # Groq free tier, per model
    llm_max_retries: int = 3  # the Groq SDK waits for `retry-after` (<= 60 s), else backs off
    llm_timeout_seconds: float = 60.0
    llm_vision_enabled: bool = False  # attach cited figure images (needs a multimodal model)
    llm_max_images: int = 2

    # --- Conversation and failure handling ---
    max_query_rewrites: int = 2
    history_turns: int = 6
    history_message_max_chars: int = 600

    # --- Folders ---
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

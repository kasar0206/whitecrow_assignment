"""Local BGE embedding model (decision D9).

Loads ``BAAI/bge-small-en-v1.5`` from the project's ``models/`` directory with
sentence-transformers. Never touches the network at load time.

BGE is asymmetric: *queries* get an instruction prefix, *passages* do not.
Getting this wrong silently degrades retrieval, so it is encapsulated here.
"""

from __future__ import annotations

from pathlib import Path

from sentence_transformers import SentenceTransformer

from app.config import Settings, get_settings


class EmbeddingModelNotFoundError(FileNotFoundError):
    """Raised when the model has not been downloaded yet."""


class Embedder:
    def __init__(
        self,
        model_dir: Path | None = None,
        query_instruction: str | None = None,
        device: str = "cpu",
        settings: Settings | None = None,
    ) -> None:
        settings = settings or get_settings()
        self.model_dir = Path(model_dir or settings.embedding_model_dir)
        self.query_instruction = (
            settings.embedding_query_instruction
            if query_instruction is None
            else query_instruction
        )

        if not (self.model_dir / "modules.json").is_file():
            raise EmbeddingModelNotFoundError(
                f"Embedding model not found in '{self.model_dir}'. "
                "Run: python -m scripts.download_embedding_model"
            )

        self._model = SentenceTransformer(
            str(self.model_dir), device=device, local_files_only=True
        )

    @property
    def dimension(self) -> int:
        return int(self._model.get_sentence_embedding_dimension())

    @property
    def max_seq_length(self) -> int:
        return int(self._model.max_seq_length)

    def count_tokens(self, text: str) -> int:
        """Token count as the embedding model sees it (incl. [CLS]/[SEP]).

        ``verbose=False``: counting a text longer than 512 tokens is expected
        (the chunker measures candidates before rejecting them), not an error.
        """
        encoded = self._model.tokenizer(text, add_special_tokens=True, verbose=False)
        return len(encoded["input_ids"])

    def embed_documents(
        self, texts: list[str], batch_size: int = 32
    ) -> list[list[float]]:
        """Embed passages/chunks. L2-normalised, so dot product == cosine."""
        if not texts:
            return []
        vectors = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query, with the BGE query instruction prepended."""
        vector = self._model.encode(
            [text],
            prompt=self.query_instruction,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vector[0].tolist()

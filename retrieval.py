"""Finding the right chunks for a question.

    question ─┬─ IDs in it? (e.g. GV-1.3-004) ── exact-ID lookup ─────────────────┐
              └─ keyword search (BM25) top-20 ─┐                                  │
                 vector search (Chroma) top-20 ┴─ merge (RRF) → top-10 → rerank ──┴→ top-5

Exact-ID matches come first; the remaining places are filled by hybrid search.
Every result carries a reranker score in [0, 1], used by the relevance check.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

import chromadb
import torch
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import NotFoundError
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from config import Settings
from data_preparation import Chunk, chunk_metadata, load_chunks


# =========================================================================== download the two local models

_SKIP_FILES = ["onnx/*", "openvino/*", "*.onnx", "*.h5", "*.msgpack", "*.ot",
               "tf_model*", "flax_model*", "rust_model*", "coreml/*"]  # only the PyTorch weights are needed


def download_models(settings: Settings, force: bool = False) -> None:
    """Download the embedding model and the reranker into models/ (a plain, visible folder).

    download_manifest.json records the exact commit, so results can be reproduced.
    """
    from huggingface_hub import HfApi, snapshot_download

    for repo_id, target in [(settings.embedding_model_id, settings.embedding_model_dir),
                            (settings.reranker_model_id, settings.reranker_model_dir)]:
        manifest = target / "download_manifest.json"
        has_weights = (target / "model.safetensors").is_file() or (target / "pytorch_model.bin").is_file()
        if has_weights and manifest.is_file() and not force:
            print(f"[skip] {repo_id} already in {target}")
            continue
        info = HfApi().model_info(repo_id)
        files = {s.rfilename for s in info.siblings or []}
        skip = _SKIP_FILES + (["*.bin"] if "model.safetensors" in files else [])
        print(f"[download] {repo_id} @ {info.sha[:10]} -> {target}")
        snapshot_download(repo_id=repo_id, revision=info.sha, local_dir=target,
                          ignore_patterns=skip, force_download=force)
        manifest.write_text(json.dumps({"repo_id": repo_id, "commit": info.sha,
                                        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds")},
                                       indent=2), encoding="utf-8")
        print(f"[done] {repo_id}")


# =========================================================================== embedding model


def load_embedding_model(settings: Settings) -> SentenceTransformer:
    """BGE-small, loaded from models/ (never from the network)."""
    model_dir = settings.embedding_model_dir
    if not (model_dir / "modules.json").is_file():
        raise FileNotFoundError(f"Embedding model not found in '{model_dir}'. Run: python main.py download")
    return SentenceTransformer(str(model_dir), device="cpu", local_files_only=True)


def count_tokens(model: SentenceTransformer, text: str) -> int:
    """Tokens as the model sees them (incl. [CLS]/[SEP]). verbose=False: long texts are expected here."""
    return len(model.tokenizer(text, add_special_tokens=True, verbose=False)["input_ids"])


def embed_documents(model: SentenceTransformer, texts: list[str]) -> list[list[float]]:
    """Normalised vectors, so cosine similarity = dot product."""
    if not texts:
        return []
    return model.encode(texts, batch_size=32, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False).tolist()


def embed_query(model: SentenceTransformer, text: str, settings: Settings) -> list[float]:
    """BGE is asymmetric: queries get an instruction prefix, passages do not."""
    return model.encode([text], prompt=settings.embedding_query_instruction, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False)[0].tolist()


# =========================================================================== reranker


def load_reranker(settings: Settings) -> CrossEncoder:
    """A cross-encoder reads (question, passage) together: a much better relevance judge than
    comparing two embeddings, but too slow for the whole corpus, so it only re-scores the top 10."""
    model_dir = settings.reranker_model_dir
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"Reranker model not found in '{model_dir}'. Run: python main.py download")
    return CrossEncoder(str(model_dir), device="cpu", local_files_only=True)


def rerank_scores(model: CrossEncoder, query: str, passages: Sequence[str]) -> list[float]:
    """Relevance of each passage to the query. A sigmoid puts scores in [0, 1], easy to threshold."""
    if not passages:
        return []
    scores = model.predict([(query, p) for p in passages], activation_fn=torch.nn.Sigmoid(),
                           convert_to_numpy=True, show_progress_bar=False)
    return [float(s) for s in scores]


# =========================================================================== vector store


def open_collection(settings: Settings, reset: bool = False):
    """The Chroma collection on disk (data/chroma), created if missing.

    * embedding_function=None: we always give our own BGE vectors (Chroma must never embed by itself).
    * cosine distance, because BGE vectors are compared by cosine.
    * the embedding model's name is stored on the collection, so a mismatch is caught at once.
    """
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(settings.chroma_dir),
                                       settings=ChromaSettings(anonymized_telemetry=False))
    name = settings.chroma_collection
    expected = {"embedding_model": settings.embedding_model_id, "embedding_dimension": settings.embedding_dimension}
    if reset:
        try:
            client.delete_collection(name)
        except NotFoundError:
            pass
    try:
        collection = client.get_collection(name, embedding_function=None)
    except NotFoundError:
        return client.create_collection(name, configuration={"hnsw": {"space": "cosine"}},
                                        metadata=expected, embedding_function=None)
    found = {key: (collection.metadata or {}).get(key) for key in expected}
    if found != expected:
        raise RuntimeError(f"Collection '{name}' was built with {found}, but the app uses "
                                          f"{expected}. Run: python main.py prepare")
    return collection


def build_index(chunks: list[Chunk], embedding_model: SentenceTransformer, settings: Settings) -> int:
    """Rebuild the Chroma collection from the chunks; return the number of records."""
    collection = open_collection(settings, reset=True)
    for start in range(0, len(chunks), 64):
        batch = chunks[start:start + 64]
        texts = [chunk.text for chunk in batch]
        collection.add(ids=[c.chunk_id for c in batch], embeddings=embed_documents(embedding_model, texts),
                       documents=texts, metadatas=[chunk_metadata(c) for c in batch])
    return collection.count()


# =========================================================================== small helpers: BM25 words, IDs, RRF

# GenAI action IDs first, then words/numbers with dotted parts ("1.2.1"): IDs stay whole for keyword search.
_TOKEN = re.compile(r"[a-z]{2}-\d+\.\d+-\d{3}|[a-z0-9]+(?:\.\d+)*")
_STOPWORDS = frozenset("a an and are as at be by can do does for from has have how in is it its of on or "
                       "should that the their this to was what when which who why will with".split())

_ACTION_ID = re.compile(r"\b(GV|MP|MS|MG)-(\d+\.\d+-\d{3})\b", re.IGNORECASE)  # GV-1.3-004
_RMF_ID = re.compile(r"\b(GOVERN|MAP|MEASURE|MANAGE)\s+(\d+(?:\.\d+)?)\b", re.IGNORECASE)  # MAP 1.5


def tokenize(text: str) -> list[str]:
    """Words for BM25: lower-case, NIST IDs kept whole, a few stopwords removed."""
    return [t for t in _TOKEN.findall(unicodedata.normalize("NFKC", text).lower()) if t not in _STOPWORDS]


def extract_ids(query: str) -> list[str]:
    """IDs named in the question, written as in the documents, in order."""
    found = [(m.start(), f"{m.group(1).upper()}-{m.group(2)}") for m in _ACTION_ID.finditer(query)]
    found += [(m.start(), f"{m.group(1).upper()} {m.group(2)}") for m in _RMF_ID.finditer(query)]
    return list(dict.fromkeys(item_id for _, item_id in sorted(found)))


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """score(d) = sum of 1 / (k + rank). Uses ranks only, so BM25 and cosine scores never need
    to be compared. Ties are broken by ID so the order is always the same."""
    if k <= 0:
        raise ValueError("k must be positive")
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


# =========================================================================== hybrid search


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float  # reranker relevance in [0, 1]
    via: str  # "id_lookup" | "hybrid"


def passes_relevance(via: str, score: float, threshold: float) -> bool:
    """The relevance rule: exact-ID matches always count; others need score >= threshold."""
    return via == "id_lookup" or score >= threshold


def load_search_index(settings: Settings) -> dict:
    """Everything a search needs, in one dict: the chunks, both models, Chroma and the BM25 index.

    Also checks that Chroma holds exactly the chunks in chunks.jsonl.
    """
    chunks = load_chunks(settings.chunks_path)
    if not chunks:
        raise ValueError("No chunks to search. Run: python main.py prepare")
    embedding_model = load_embedding_model(settings)
    collection = open_collection(settings)
    stored = set(collection.get(include=[])["ids"])
    if stored != {chunk.chunk_id for chunk in chunks}:
        raise RuntimeError(f"Chroma has {len(stored)} chunks but chunks.jsonl has {len(chunks)} "
                           "(or their IDs differ). Run: python main.py prepare")
    by_id: dict[str, list[Chunk]] = {}  # "GOVERN 1.1" -> chunks listing it
    for chunk in chunks:
        for item_id in filter(None, (i.strip() for i in chunk.ids.split(","))):
            by_id.setdefault(item_id, []).append(chunk)
    return {
        "chunks": {chunk.chunk_id: chunk for chunk in chunks},
        "order": [chunk.chunk_id for chunk in chunks],  # BM25 scores come back in this order
        "bm25": BM25Okapi([tokenize(chunk.text) for chunk in chunks]),  # built in memory (ms)
        "by_id": by_id,
        "embedding_model": embedding_model,
        "reranker": load_reranker(settings),
        "collection": collection,
        "settings": settings,
    }


def bm25_search(index: dict, query: str, k: int) -> list[tuple[str, float]]:
    """Keyword search: top-k (chunk_id, score); chunks sharing no word are left out."""
    tokens = tokenize(query)
    if not tokens:
        return []
    scores = index["bm25"].get_scores(tokens)
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [(index["order"][i], float(scores[i])) for i in ranked[:k] if scores[i] > 0]


def vector_search(index: dict, query: str, k: int) -> list[tuple[str, float]]:
    """Meaning search: top-k (chunk_id, cosine similarity)."""
    collection = index["collection"]
    count = collection.count()
    if count == 0:
        return []
    vector = embed_query(index["embedding_model"], query, index["settings"])
    result = collection.query(query_embeddings=[vector], n_results=min(k, count), include=["distances"])
    return [(cid, 1.0 - dist) for cid, dist in zip(result["ids"][0], result["distances"][0])]


def id_lookup(index: dict, query: str) -> list[Chunk]:
    """Chunks that contain an ID named in the question (each once, in question order)."""
    seen: dict[str, Chunk] = {}
    for item_id in extract_ids(query):
        for chunk in index["by_id"].get(item_id, []):
            seen.setdefault(chunk.chunk_id, chunk)
    return list(seen.values())


def rerank(index: dict, query: str, results: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Give every result its reranker score, best first."""
    scores = rerank_scores(index["reranker"], query, [r.chunk.text for r in results])
    return sorted((RetrievedChunk(r.chunk, s, r.via) for r, s in zip(results, scores)),
                  key=lambda r: r.score, reverse=True)


def retrieve(index: dict, query: str) -> list[RetrievedChunk]:
    """The best chunks for the question: exact-ID matches first, then hybrid search, both reranked."""
    settings = index["settings"]
    id_hits = [RetrievedChunk(c, 0.0, "id_lookup") for c in id_lookup(index, query)]

    n = settings.retrieval_candidates_per_retriever
    fused = reciprocal_rank_fusion([[cid for cid, _ in bm25_search(index, query, n)],
                                    [cid for cid, _ in vector_search(index, query, n)]], k=settings.rrf_k)
    taken = {r.chunk.chunk_id for r in id_hits}
    hybrid = [RetrievedChunk(index["chunks"][cid], 0.0, "hybrid") for cid, _ in fused if cid not in taken]
    hybrid = hybrid[:settings.retrieval_rerank_candidates]

    id_hits = rerank(index, query, id_hits) if id_hits else []
    hybrid = rerank(index, query, hybrid) if hybrid else []
    return (id_hits + hybrid)[:settings.retrieval_top_k]

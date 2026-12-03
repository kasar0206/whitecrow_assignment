# Proposed Flow: Agentic RAG over NIST AI RMF (LangGraph)

> The working plan for this project. It records every architecture decision, the build phases, and progress.
> **Rule:** any change to the architecture is first written in the [Decision Log](#2-decision-log) and the [Change Log](#9-change-log), then implemented.

**Status:** Phases 0–1 done · Phase 2 next · Last updated: 2026-12-04

---

## 1. Goal and guiding principles

Build a question-answering system using **LangGraph** that answers questions about:
1. **NIST AI 100-1**: AI Risk Management Framework 1.0 (48 pages)
2. **NIST AI 600-1**: AI RMF Generative AI Profile (64 pages)

Answers must be **grounded** in the documents, **cite their sources**, **support follow-up questions**, and **handle insufficient or irrelevant context** gracefully.

**Guiding principles** (from the brief's "What We Evaluate" section):
- *"A simple solution with clear reasoning and appropriate trade-offs is preferred over an unnecessarily complex implementation."*
- Every component must map to an evaluation criterion (§8). If it doesn't, cut it.
- Every decision is written down as **options → choice → why → trade-off** and goes into `DESIGN.md`.
- Nothing is claimed that hasn't been run. Untested paths are labelled as untested.

---

## 2. Decision Log

| # | Area | Decision | Why (short) | Trade-off accepted |
|---|------|----------|-------------|--------------------|
| D1 | PDF parsing | **PyMuPDF** | Gives fonts (to detect headings), page labels, `find_tables()`, and image positions. The author already knows it | More custom parsing code than `PyPDFLoader` |
| D2 | Parsing approach | **Layout-aware**: tables via `find_tables()`, body text taken only from *outside* table areas | Plain text extraction mixes up the columns of the GenAI Profile action tables (verified) | Table detection is heuristic; needs a check by hand |
| D3 | Section metadata | **PDF bookmarks, corrected by font-based heading detection** | The AI RMF bookmarks point all four appendices to page 38 (they're really on PDF pages 40/43/45/47); the GenAI bookmarks contain junk entries | Font thresholds are tuned per document |
| D4 | Chunking | **By element type**: text (split by section, then recursively, ~400 tokens / 60 overlap, with a `[doc › section]` header added) · core tables (one chunk per category) · GenAI action tables (actions grouped under their parent subcategory, stitched across pages) · figures (caption chunk) | Keeps each table row's meaning intact and makes section metadata always correct | More ingestion logic than fixed-size splitting |
| D5 | Figures | **Linked figure store** (multi-vector pattern): the caption is indexed as a chunk; the image is saved to `data/figures/`; they're linked by `figure_id` / `image_path` metadata | Source attribution: the user can open the exact figure. Ready for vision models | Groq is text-only, so the LLM sees only the caption (documented) |
| D6 | Vision | **Switchable vision path** (`LLM_VISION_ENABLED`): when on, cited figure images (≤2) are attached to the generation prompt | The architecture is ready for multimodal LLMs (Bedrock / Azure OpenAI) | Not run on a real model (no paid access); covered by a unit test with a fake LLM |
| D7 | Text cleanup | Unicode NFKC (removes ligatures like `ﬁ`), rejoin words split by hyphens across lines, strip running headers | BM25 needs clean words to match | — |
| D8 | Page numbers | Store both the **printed page** (`page_label`) and the **PDF page** (`page_pdf`) | Citations can be checked in any PDF viewer | GenAI has no page labels, so the printed number is parsed from the page |
| D9 | Embeddings | **BAAI/bge-small-en-v1.5** via **sentence-transformers**, downloaded to `models/` | Strong for its size (384 dimensions, 512-token input), free, works offline, gives the same output every run | Needs PyTorch (CPU, ~200 MB). The 512-token limit caps chunk size |
| D10 | Vector store | **ChromaDB** `PersistentClient` (embedded, saved to disk at `data/chroma/`), **we supply the vectors** | No server, metadata filtering, data survives restarts, about 500 chunks | Not built for multi-user production (upgrade path noted in the README) |
| D11 | Retrieval | **BM25 + dense search → Reciprocal Rank Fusion** (top-20 from each) | BM25 catches exact IDs (`GV-1.3-004`, `MAP 1.5`, `CBRN`); dense search catches meaning | Two indexes to keep in step (same chunk IDs) |
| D12 | Reranking | **Cross-encoder `ms-marco-MiniLM-L-6-v2`** on the merged top-20 → top-5 | Gives a **real relevance score** to threshold on (RRF scores only reflect rank) | About 0.3 s on CPU per question |
| D13 | Exact-ID lookup | If the question contains an ID (e.g. `GV-1.3-004`, `GOVERN 1.2`), **look it up by metadata** instead of searching | These documents are full of IDs, so this is cheap, exact and explainable | Regex-based detection |
| D14 | Orchestration | **Explicit LangGraph state machine** (corrective-RAG style) | Every decision is a visible conditional edge that can be tested | Less flexible than a ReAct agent |
| D15 | Relevance check | **Threshold on the reranker score** (tuned with the eval set) | Free and repeatable; no LLM call per chunk | Threshold is specific to these documents |
| D16 | Failure handling | Route before searching · relevance check · **rewrite and retry (at most 2)** · honest "insufficient context" answer | Answers the brief's questions about *when to retrieve*, *retry* and *insufficient context* | More nodes |
| D17 | Citations | The LLM returns `{answer, cited_ids}` (strict JSON schema) → **`validate_citations` checks them in code** | Made-up citations are dropped; sources are formatted from metadata, not from LLM text | Depends on the model supporting structured output |
| D18 | Memory | **LangGraph checkpointer (`SqliteSaver`) + `thread_id`**; follow-ups rewritten into standalone questions; last 6 turns kept | Uses LangGraph's own memory; retrieval always runs on a full, self-contained question | One extra (small) LLM call per question |
| D19 | LLMs (Groq) | Rewrite/route: `openai/gpt-oss-20b` · Generate: `openai/gpt-oss-120b` · Fallback: `qwen/qwen3.8-27b` · `reasoning_effort=low` | The gpt-oss models support **strict** JSON schema on Groq. Qwen also supports a strict schema and has its **own quota**. (Llama models aren't available to this key; checked through the models API) | Hidden reasoning tokens count against rate limits; Qwen is a *preview* model (acceptable as a fallback only) |
| D20 | Rate limits | A client-side limiter + a token budget per prompt + honour `retry-after` on HTTP 429 with backoff + `.with_fallbacks()` + a clear error message | The brief makes us *responsible for rate limits* | Slower under load |
| D21 | Provider portability | `llm_factory.py` based on `init_chat_model` (`groq` tested; `azure_openai` / `bedrock_converse` switched by config only, **not exercised**) | Shows a production path without shipping untested complexity | — |
| D22 | Interface | **CLI only** (`rich`), with a `--debug` trace of the graph path, scores and retries | Focus on how the system works, not UI | No image preview (image paths are printed) |
| D23 | Quality | Retrieval eval (hit@5, MRR: BM25 vs dense vs RRF vs RRF+rerank, **no LLM calls**) + pytest tests | Evidence behind the retrieval decisions | About 20 hand-labelled questions |
| D24 | README extra | A clearly labelled **"Author's note: production path on AWS / Azure"** section (personal view) | Shows cloud GenAI experience honestly | Must stay short and come last |

---

## 3. Architecture

### 3.1 Ingestion pipeline (offline, run once)

```
data/raw/*.pdf  (downloaded + file-type checked by scripts/download_documents.py)
        │
        ▼
┌─────────────────── app/ingest/parse.py (PyMuPDF) ───────────────────┐
│  per page:  find_tables() → table cells            (D2)             │
│             text blocks OUTSIDE table areas → body text              │
│             get_images() + rects → figure images → data/figures/*.png│
│             "Fig. N." caption blocks → matched to image on same page │
│             fonts → heading candidates;  page_label / page_pdf       │
└──────────────────────────────────────────────────────────────────────┘
        ▼
  clean.py      NFKC, de-hyphenate, strip running headers            (D7)
        ▼
  sections.py   bookmarks + font-based heading correction             (D3)
        ▼
  chunk.py      text | core_table | action_table | figure             (D4, D5)
        ▼
  index.py      bge embeddings → Chroma  │  BM25 index (pickle)  │  data/chunks.jsonl
```

**Chunk metadata:**

| Field | Example |
|---|---|
| `chunk_id` | `ai_100_1-p25-c03` |
| `doc_id` / `doc_name` | `ai_100_1` / `NIST AI RMF 1.0` |
| `page_pdf` / `page_label` (+ `page_end` for content spanning pages) | `25` / `20` |
| `section_id` / `section_title` | `5` / `AI RMF Core` |
| `chunk_type` | `text` · `core_table` · `action_table` · `figure` |
| `ids` (subcategory or action IDs, comma-joined) | `GOVERN 1.3,GV-1.3-004,…` |
| `gai_risks` (action tables) | `CBRN Information or Capabilities;…` |
| `figure_id` / `figure_no` / `image_path` (figures) | `ai_100_1-fig5` / `5` / `data/figures/ai_100_1-fig5.png` |

### 3.2 Query-time LangGraph workflow

```mermaid
flowchart TD
    S([START]) --> CR[contextualize_and_route<br/>gpt-oss-20b · strict JSON<br/>standalone_question + route]
    CR -->|smalltalk / meta| RD[respond_direct]
    CR -->|out_of_scope| DC[decline]
    CR -->|rag| RT[retrieve<br/>ID lookup OR BM25+dense → RRF → rerank top-5]
    RT --> GC{grade_context<br/>rerank score ≥ threshold?}
    GC -->|relevant| GN[generate<br/>gpt-oss-120b · strict answer + cited_ids<br/>+ figure images if vision enabled]
    GC -->|weak & retries < 2| RW[rewrite_query]
    RW --> RT
    GC -->|weak & retries exhausted| IC[insufficient_context<br/>honest answer + closest sections]
    GN --> VC[validate_citations<br/>drop made-up IDs · format sources · figure paths]
    RD --> E([END])
    DC --> E
    IC --> E
    VC --> E
```

**Graph state (`TypedDict`):**

| Field | Purpose |
|---|---|
| `messages` (`add_messages` reducer) | Conversation history (saved by the checkpointer) |
| `question` / `standalone_question` | The raw user question / the self-contained rewrite |
| `route` | `rag` · `smalltalk` · `out_of_scope` |
| `query_attempts: list[str]` | Every query tried (shown in `--debug`) |
| `retrieved` / `relevant: list[Chunk]` | Reranked candidates / those that pass the threshold |
| `retry_count` | Caps the rewrite loop at 2 |
| `answer`, `citations`, `sources` | Final output |
| `trace` | Nodes visited, scores, timings (for `--debug`) |

**LLM calls per question:** 2 on the normal path (route + generate); +1 for each rewrite (at most 2 more).

### 3.3 Rate-limit strategy (D20)
1. **Proactive:** `InMemoryRateLimiter` tuned to the account's requests per minute; token budget per prompt (≤5 chunks × ~400 tokens + last 6 turns, about 3–4K tokens).
2. **Reactive:** on HTTP 429, wait for `retry-after` (capped), with exponential backoff and a limited number of retries.
3. **Degrade:** `.with_fallbacks([qwen/qwen3.8-27b])`, then a clear "rate limited, retry in N s" message.
4. **Observe:** `x-ratelimit-remaining-*` headers shown in `--debug`.

### 3.4 Project structure (planned)

```
whotecrow_assignment/
├── proposed_flow.md            ← this file
├── README.md                   install · config · download/process · run · examples · decisions · limitations · AWS/Azure note
├── DESIGN.md                   the "Design Explanation" deliverable
├── requirements.txt
├── .env.example                GROQ_API_KEY, model names, thresholds, LLM_VISION_ENABLED
├── .gitignore                  .env, .venv, data/, models/
├── scripts/
│   ├── download_documents.py
│   ├── download_embedding_model.py     → models/bge-small-en-v1.5/
│   ├── download_reranker.py            → models/ms-marco-MiniLM-L-6-v2/
│   └── setup_chroma.py                 → data/chroma/
├── app/
│   ├── config.py               pydantic-settings
│   ├── llm_factory.py          provider-agnostic chat model + limiter + fallbacks
│   ├── ingest/                 parse.py · clean.py · sections.py · chunk.py · index.py · __main__.py
│   ├── retrieval/              embedder.py · bm25.py · dense.py · fusion.py · rerank.py · id_lookup.py · retriever.py
│   ├── graph/                  state.py · prompts.py · nodes.py · edges.py · build.py
│   ├── citations.py            validate + format sources (incl. figure paths)
│   └── cli.py                  chat loop · --thread · --debug
├── eval/
│   ├── questions.yaml          ~20 labelled questions (both docs, tables, figures, IDs, off-topic, follow-ups)
│   └── run_retrieval_eval.py   hit@5 / MRR comparison table
├── tests/
│   ├── test_embedding_model.py · test_reranker.py · test_chroma.py
│   ├── test_parse.py · test_chunk.py · test_figures.py
│   ├── test_fusion.py · test_citations.py
│   └── test_graph_routing.py   (fake LLM: routes, retry loop, insufficient path, vision blocks)
├── data/                       (gitignored) raw/ · figures/ · chroma/ · bm25.pkl · chunks.jsonl · checkpoints.sqlite
└── models/                     (gitignored) downloaded model weights
```

---

## 4. Phases and progress

Legend: `[ ]` to do · `[~]` in progress · `[x]` done. Each phase ends with a **checkpoint** we review together before moving on.

### Phase 0: Environment and repository ✅
- [x] Create the venv (`.whitecrow`, Python 3.12) and `requirements.txt` (top-level packages pinned; full lock in `requirements.lock.txt`)
- [x] `git init`, `.gitignore`, first commit
- [x] `.env.example` + local `.env` with `GROQ_API_KEY`
- [x] Record the account's Groq limits (console → Settings → Limits) in §6
- **Checkpoint:** ✅ install works; the Groq key answered the test call (`OK`).

### Phase 1: Models, store and documents (separate scripts + tests) ✅
Run every script from the project root as a module, e.g. `python -m scripts.download_embedding_model`.
- [x] `download_embedding_model.py` + `test_embedding_model.py` (384 dimensions, max 512 tokens, normalised vectors, same output every run, relevant > related > unrelated, query prefix used, token counting)
- [x] `download_reranker.py` + `test_reranker.py` (scores in [0, 1], answering passage ranks first, wide gap between relevant and irrelevant, top-k, **header effect for D4**)
- [x] `setup_chroma.py` + `test_chroma.py` (cosine distance, add/query, metadata filter, get-by-metadata for D13, text without vectors rejected, wrong vector size rejected, **data survives across processes**, mismatched embedding model refused, reset, end to end with real bge vectors)
- [x] `download_documents.py` + `test_documents.py` (atomic write, `%PDF-` check, page count check, sha256)
- Shared code created early so the tests check the real classes: `app/config.py`, `app/retrieval/{embedder,rerank,vector_store}.py`
- **Checkpoint:** ✅ 30/30 tests pass, including with `HF_HUB_OFFLINE=1`.

**Phase 1 finding (evidence for D4, goes into DESIGN.md):** for *"Which AI RMF function is cross-cutting?"*, the reranker scored the answering passage **0.734** (bare text, which never says "AI RMF") — *below* a merely related passage (0.925). With the `[doc > section]` header added, the answering passage scores **0.999** and ranks first. Recorded in `test_contextual_header_improves_relevance`.

### Phase 2: Parsing and ingestion
- [ ] `parse.py`: tables, text outside tables, images + caption matching, page labels
- [ ] `clean.py`, `sections.py` (bookmark correction), `chunk.py` (four chunk types)
- [ ] `index.py` → Chroma + BM25 + `chunks.jsonl`; `python -m app.ingest`
- [ ] Tests: parse / chunk / figures (5 AI RMF figures, each with exactly one image and one caption)
- **Checkpoint:** we **inspect sample chunks together**: one of each type, appendix sections correct, page numbers verified by hand.

### Phase 3: Retrieval and evaluation
- [ ] BM25, dense, RRF, reranker, ID lookup, `retriever.py`
- [ ] `eval/questions.yaml` (~20 questions) + `run_retrieval_eval.py`
- [ ] Tune chunk size / top-k / **relevance threshold** from the score spread on relevant vs off-topic questions
- **Checkpoint:** comparison table (BM25 / dense / RRF / RRF+rerank); the decisions it supports are recorded.

### Phase 4: LangGraph workflow
- [ ] `config.py`, `llm_factory.py` (limiter, retries, fallbacks, provider switch)
- [ ] `state.py`, `prompts.py`, `nodes.py`, `edges.py`, `build.py` + `SqliteSaver`
- [ ] Vision path behind `LLM_VISION_ENABLED` (D6)
- [ ] `test_graph_routing.py` with a fake LLM
- **Checkpoint:** the graph diagram is generated from the code (`draw_mermaid`) and matches §3.2.

### Phase 5: Citations and failure paths
- [ ] `citations.py`: validate IDs, format `Doc — §Section, p. X (PDF p. Y)`, figure paths
- [ ] Insufficient-context path, out-of-scope decline, 429 handling verified
- [ ] `test_citations.py`
- **Checkpoint:** a made-up citation ID is dropped; an off-topic question never triggers retrieval; an unanswerable NIST question returns the honest "insufficient" answer.

### Phase 6: CLI and end-to-end run
- [ ] `cli.py` (`--thread`, `--debug`)
- [ ] Run the brief's conversation (4 functions → "Which one is cross-cutting?" → a 2nd follow-up), plus ID, table, figure and off-topic demos
- [ ] Save transcripts for the README
- **Checkpoint:** every requirement in §7 is shown by a transcript.

### Phase 7: Documentation and final review
- [ ] `README.md` (every item the brief lists + known limitations + vision/paid-LLM note + AWS/Azure author's note)
- [ ] `DESIGN.md` (the 6 required explanations, taken from the Decision Log)
- [ ] Final pass against §7 and §8; a fresh clone → install → ingest → run works
- **Checkpoint:** ready to submit.

---

## 5. Known limitations (to carry into the README)
- Groq models are text-only: figure **pixels** aren't used for answers; only captions are (the vision path exists but hasn't been run on a real model).
- Table detection is heuristic; complex merged cells may be split imperfectly.
- The relevance threshold is tuned on a small hand-labelled set.
- Free-tier rate limits slow down rapid questioning.
- No query decomposition for comparison questions across both documents (future work).
- Chroma embedded mode and SQLite memory are for a single user, not production.

## 6. Environment facts
| Item | Value |
|---|---|
| Python | 3.12.10 (Windows 11) |
| Virtual environment | `.whitecrow/` (gitignored) |
| Groq limits (free tier, 2026-12-03) | `gpt-oss-120b` and `gpt-oss-20b`: 30 RPM · 1K RPD · 8K TPM · 200K TPD (separate quota per model) |
| Groq text models available to this key | `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b` (preview), `allam-2-7b`. **No Llama models** |
| Model downloads (pinned commits in `download_manifest.json`) | `BAAI/bge-small-en-v1.5` @ `5c38ec7c40` (134.5 MB) · `cross-encoder/ms-marco-MiniLM-L-6-v2` @ `233902d25c` (91.8 MB) |
| Docs source URLs | `https://nvlpubs.nist.gov/nistpubs/ai/nist.ai.100-1.pdf` · `https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf` |

## 7. Requirement coverage (from the brief)
| Brief requirement | Where it's met |
|---|---|
| Load both docs, chunk, embed, store; metadata (doc, page, section) | Phase 2 · D2–D10 |
| Answers grounded in retrieved content | `generate` prompt + D17 |
| RAG workflow in LangGraph; nodes, state, when to retrieve, insufficient context, retry | Phase 4–5 · D14–D16 |
| Source attribution | D17 · `citations.py` |
| ≥ 2 follow-up questions | D18 · Phase 6 transcript |
| Rate limits handled | D20 |
| Deliverables: code, README, design explanation | Phases 1–7 · README.md · DESIGN.md |

## 8. Evaluation-criteria map ("What We Evaluate")
| Criterion | Evidence |
|---|---|
| 1. Understanding of RAG | Chunking by element type, hybrid retrieval, grounded generation, retrieval eval |
| 2. LangGraph implementation | Typed state, conditional edges, capped loop, checkpointer, generated diagram |
| 3. Retrieval strategy | BM25 + dense + RRF + rerank + ID lookup, with a measured comparison |
| 4. Insufficient or irrelevant context | Routing · relevance check · rewrite and retry · honest fallback |
| 5. Source attribution | Validated citations, two page numbers, linked figures |
| 6. Conversation handling | Standalone rewrite + checkpointer threads + trimming |
| 7. Code quality | Modules with one job each, typed config, tests, one command per step |
| 8. Reasoning and trade-offs | Decision Log → DESIGN.md; limitations stated honestly |

## 9. Change Log
| Date | Change |
|---|---|
| 2026-12-03 | Architecture finalised: decisions D1–D24 recorded; phases 0–7 defined |
| 2026-12-03 | Phase 0 done. Venv named `.whitecrow` |
| 2026-12-04 | Phase 1 done (30 tests). **D19 changed:** fallback `llama-3.3-70b-versatile` → `qwen/qwen3.8-27b` (no Llama access on this key). Scripts run as modules (`python -m scripts.<name>`). `app/config.py` and the retrieval wrappers were created in Phase 1 so the tests exercise the real code. Added `test_documents.py` |

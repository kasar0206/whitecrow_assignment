# Proposed Flow: Agentic RAG over NIST AI RMF (LangGraph)

> The working plan for this project. It records every architecture decision, the build phases, and progress.
> **Rule:** any change to the architecture is first written in the [Decision Log](#2-decision-log) and the [Change Log](#9-change-log), then implemented.

**Status:** Phases 0–1 and 3–6 done · Phase 2 built, awaiting your chunk-inspection checkpoint · Phase 7 next · Last updated: 2026-12-04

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
| D2 | Parsing approach | **Layout-aware, per document** (refined in Phase 2 by measurement): GenAI action tables via `find_tables()` (**211/211** actions found); AI RMF Core tables via **text blocks** (`find_tables()` found only **59/72** subcategories; the text blocks have all 72, each starting with its ID). Body text is taken only from blocks whose **centre** is outside a table box | Plain text extraction mixes up the GenAI table columns; some GenAI table lines only overlap the table edge | Column x-thresholds measured on these PDFs |
| D3 | Section metadata | **Bookmark titles, located in the text**: each title is matched exactly to a fully bold *visual row* (lines at the same height), searching forward from the previous heading | Bookmark pages are wrong for all 4 AI RMF appendices (38 → really 40/43/45/47); headings are split into two lines ("5.2" + "Map"); exact whole-row matching ignores the contents page and bold words inside sentences | Depends on headings being bold (true for both documents) |
| D4 | Chunking | **By element type**: text (split by section, then by whole sentences, ≤400 tokens / ~60 overlap, with a `[doc > section]` header added) · core tables (one chunk per category; ≤500 tokens) · GenAI action tables (actions grouped under their parent subcategory, stitched across pages; ≤500 tokens) · figures (caption chunk). Front matter (cover, contents) and the GenAI reference list are not indexed | Keeps each table row's meaning intact and makes section metadata always correct. Token counts use bge's own tokenizer, so nothing is cut off at 512 | More ingestion logic than fixed-size splitting |
| D5 | Figures | **Linked figure store** (multi-vector pattern): the caption is indexed as a chunk; the image is saved to `data/figures/`; they're linked by `figure_id` / `image_path` metadata | Source attribution: the user can open the exact figure. Ready for vision models | Groq is text-only, so the LLM sees only the caption (documented) |
| D6 | Vision | **Switchable vision path** (`LLM_VISION_ENABLED`): when on, cited figure images (≤2) are attached to the generation prompt | The architecture is ready for multimodal LLMs (Bedrock / Azure OpenAI) | Not run on a real model (no paid access); covered by a unit test with a fake LLM |
| D7 | Text cleanup | Unicode NFKC (removes ligatures like `ﬁ`), rejoin words split by hyphens across lines, strip running headers | BM25 needs clean words to match | — |
| D8 | Page numbers | Store both the **printed page** (`page_label`) and the **PDF page** (`page_pdf`) | Citations can be checked in any PDF viewer | GenAI has no page labels, so the printed number is parsed from the page |
| D9 | Embeddings | **BAAI/bge-small-en-v1.5** via **sentence-transformers**, downloaded to `models/` | Strong for its size (384 dimensions, 512-token input), free, works offline, gives the same output every run | Needs PyTorch (CPU, ~200 MB). The 512-token limit caps chunk size |
| D10 | Vector store | **ChromaDB** `PersistentClient` (embedded, saved to disk at `data/chroma/`), **we supply the vectors** | No server, metadata filtering, data survives restarts, about 500 chunks | Not built for multi-user production (upgrade path noted in the README) |
| D11 | Retrieval | **BM25 + dense search → Reciprocal Rank Fusion** (top-20 from each) | BM25 catches exact IDs (`GV-1.3-004`, `MAP 1.5`, `CBRN`); dense search catches meaning | Two indexes to keep in step (same chunk IDs) |
| D12 | Reranking | **Cross-encoder `ms-marco-MiniLM-L-6-v2`** on the fused top-**10** → top-5 | Gives a **real relevance score** to threshold on (RRF scores only reflect rank). Measured: it separates in-scope from out-of-scope questions by +0.68; dense cosine manages only +0.05 | **~1.7 s per question on CPU** (measured; the planned 0.3 s was wrong). 10 candidates instead of 20: same hit@5, half the latency |
| D13 | Exact-ID lookup | If the question contains an ID (e.g. `GV-1.3-004`, `GOVERN 1.2`), **fetch those chunks directly** and put them first; **fill the remaining slots with hybrid search** (falls back to plain hybrid search if the ID doesn't exist) | These documents are full of IDs, so this is cheap, exact and explainable. Filling up keeps context for questions that name an ID *and* ask something broader | Regex-based detection |
| D14 | Orchestration | **Explicit LangGraph state machine** (corrective-RAG style) | Every decision is a visible conditional edge that can be tested | Less flexible than a ReAct agent |
| D15 | Relevance check | **Reranker score ≥ 0.1** (exact-ID matches always pass) | Measured: out-of-scope questions score ≤ 0.0001; every relevant chunk ≥ 0.34. 0.1 keeps 43/43 relevant chunks and rejects 5/5 out-of-scope questions. Free and repeatable; no LLM call per chunk | Tuned on 29 questions; specific to these documents |
| D16 | Failure handling | Route before searching · relevance check · **rewrite and retry (at most 2)** · honest "insufficient context" answer · **grounding rule:** an answer left with no valid citation after `validate_citations` is not returned; the turn goes to `insufficient_context` | Answers the brief's questions about *when to retrieve*, *retry* and *insufficient context* | More nodes |
| D17 | Citations | The LLM returns `{answer, cited_ids}` (strict JSON schema) → **`validate_citations` checks them in code**. Passages are labelled `[C1]…[Cn]` in the prompt; full-width brackets (`【C1】`, written by gpt-oss in a live run) are normalised first | Made-up citations are dropped from the answer text and the list; sources are formatted from metadata, not from LLM text | Depends on the model supporting structured output; the model sometimes lists `cited_ids` without inline markers (sources are still shown) |
| D18 | Memory | **LangGraph checkpointer (`SqliteSaver`) + `thread_id`**; follow-ups rewritten into standalone questions; last 6 turns kept | Uses LangGraph's own memory; retrieval always runs on a full, self-contained question | One extra (small) LLM call per question |
| D19 | LLMs (Groq) | Rewrite/route: `openai/gpt-oss-20b` · Generate: `openai/gpt-oss-120b` · Fallback: `qwen/qwen3.8-27b` · `reasoning_effort=low` | The gpt-oss models support **strict** JSON schema on Groq. Qwen also supports a strict schema and has its **own quota**. (Llama models aren't available to this key; checked through the models API) | Hidden reasoning tokens count against rate limits; Qwen is a *preview* model (acceptable as a fallback only) |
| D20 | Rate limits | A client-side limiter **per model** + a token budget per prompt + honour `retry-after` on HTTP 429 with backoff + `.with_fallbacks()` + a clear error message. The `retry-after` wait is done by the **Groq SDK itself** (`max_retries`; it waits for `retry-after` ≤ 60 s, else exponential backoff; checked in the SDK source), so no custom retry code | The brief makes us *responsible for rate limits* | Slower under load |
| D21 | Provider portability | `llm_factory.py` based on `init_chat_model` (`groq` tested; `azure_openai` / `bedrock_converse` switched by config only, **not exercised**) | Shows a production path without shipping untested complexity | — |
| D22 | Interface | **CLI only** (`rich`), with a `--debug` trace of the graph path, scores and retries | Focus on how the system works, not UI | No image preview (image paths are printed) |
| D23 | Quality | Retrieval eval (hit@5, MRR: BM25 vs dense vs RRF vs RRF+rerank, **no LLM calls**) + pytest tests | Evidence behind the retrieval decisions | About 20 hand-labelled questions |
| D24 | README extra | A clearly labelled **"Author's note: production path on AWS / Azure"** section (personal view) | Shows cloud GenAI experience honestly | Must stay short and come last |
| D25 | LLM interface | Nodes call a 3-method `LLMService` (`route`, `rewrite`, `generate`), implemented by `ChatLLMService` (Groq); tests pass a scripted fake | Every graph path is tested with no network calls or API cost | One small extra module (`graph/llm.py`) |
| D26 | State content | The graph state holds **plain data only** (chunk IDs, scores, strings); chunk text is looked up from the retriever when needed. The generator gets the **standalone question** + context, not the chat history | The checkpointer saves state after every node, so it stays small and safe to reload; history is used once, where follow-ups are resolved | Chunk text is looked up twice (generate, validate); cheap, in memory |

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
  clean.py      NFKC, de-hyphenate (running headers removed in parse.py)   (D7)
        ▼
  sections.py   bookmark titles located as exact bold visual rows        (D3)
        ▼
  chunk.py      text | core_table | action_table | figure                (D4, D5)
        ▼
  index.py      data/chunks.jsonl (source of truth)  │  bge embeddings → Chroma
                (the BM25 index is built in memory from chunks.jsonl at query time)
```

**Result (Phase 2):** 188 chunks. AI RMF: 56 text, 19 core_table, 5 figure. GenAI: 47 text, 61 action_table. 47–498 tokens each.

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
    VC -->|at least 1 valid citation| E
    VC -->|no valid citation: not grounded| IC
```

**Graph state (`TypedDict`):**

| Field | Purpose |
|---|---|
| `messages` (`add_messages` reducer) | Conversation history (saved by the checkpointer) |
| `question` / `standalone_question` | The raw user question / the self-contained rewrite |
| `route` | `rag` · `smalltalk` · `out_of_scope` |
| `query_attempts: list[str]` | Every query tried (shown in `--debug`) |
| `retrieved` / `relevant: list[RetrievedRef]` | Reranked candidates / those that pass the threshold (`chunk_id`, `score`, `via`; D26) |
| `retry_count` | Caps the rewrite loop at 2 |
| `draft_answer`, `cited_labels` | Raw LLM output, before citation validation |
| `answer`, `sources` | Final output (verified) |
| `trace` | Nodes visited, queries, scores (for `--debug`) |

Every field except `messages` is reset by `contextualize_and_route` at the start of each turn. The diagram generated from the code is in `docs/graph.mmd` (`python -m app.graph.build`).

**LLM calls per question:** 2 on the normal path (route + generate); +1 for each rewrite (at most 2 more).

### 3.3 Rate-limit strategy (D20)
1. **Proactive:** `InMemoryRateLimiter` tuned to the account's requests per minute; token budget per prompt (≤5 chunks × ~400 tokens + last 6 turns, about 3–4K tokens).
2. **Reactive:** on HTTP 429, the Groq SDK waits for `retry-after` (if ≤ 60 s, else exponential backoff), up to `LLM_MAX_RETRIES`.
3. **Degrade:** `.with_fallbacks([qwen/qwen3.8-27b])`, then a clear "rate limited, retry in N s" message.
4. **Observe:** the `x-ratelimit-*` headers of every Groq response are recorded per model (an httpx response hook; langchain-groq does not expose headers) and shown in `--debug`.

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
├── docs/
│   ├── graph.mmd               graph diagram generated from the code
│   └── transcripts/            conversation.md · demos.md (live runs, saved by the CLI)
├── app/
│   ├── config.py               pydantic-settings
│   ├── llm_factory.py          provider-agnostic chat model + limiter + fallbacks
│   ├── ingest/                 models.py · parse.py · clean.py · sections.py · chunk.py · index.py · pipeline.py · __main__.py
│   ├── retrieval/              embedder.py · bm25.py · dense.py · fusion.py · rerank.py · id_lookup.py · vector_store.py · retriever.py
│   ├── graph/                  state.py · prompts.py · llm.py · nodes.py · edges.py · build.py
│   ├── citations.py            validate + format sources (incl. figure paths)
│   └── cli.py                  chat loop or one-shot questions · --thread · --debug · --save
├── eval/
│   ├── questions.yaml          29 labelled questions (24 in scope across both docs, incl. IDs and a figure; 5 out of scope)
│   ├── run_retrieval_eval.py   hit@1 / hit@5 / MRR@10 comparison + threshold evidence (python -m eval.run_retrieval_eval)
│   └── retrieval_results.md    generated results (committed, cited by README/DESIGN)
├── tests/
│   ├── test_embedding_model.py · test_reranker.py · test_chroma.py
│   ├── test_parse.py · test_chunk.py · test_figures.py
│   ├── test_documents.py · test_fusion.py · test_retrieval.py · test_citations.py
│   ├── test_graph_routing.py   (fake LLM: routes, retry loop, insufficient path, grounding rule, vision blocks)
│   ├── test_llm_errors.py      (mock Groq server: 429 + retry-after, fallback, error messages)
│   ├── test_cli.py             (output, transcripts, debug trace, errors, interactive commands)
│   └── fakes.py                scripted LLM + in-memory retriever shared by the graph and CLI tests
├── data/                       (gitignored) raw/ · figures/ · chroma/ · chunks.jsonl · checkpoints.sqlite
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
- [x] `parse.py`: GenAI tables, text outside tables (centre test), figures + images, page labels, furniture removal, bold visual rows
- [x] `clean.py`, `sections.py` (bookmark titles located in text), `chunk.py` (four chunk types, page-aware packing)
- [x] `index.py` → `chunks.jsonl` + Chroma; `pipeline.py`; `python -m app.ingest`
- [x] Tests: `test_parse.py` (cleanup, furniture, printed pages, all sections incl. corrected appendix pages), `test_chunk.py` (packing logic, both table parsers, **19/72 RMF and 49/211 GenAI IDs all chunked**, token limits, metadata, front matter/references excluded), `test_figures.py` (5 figures ↔ 5 PNGs, Fig. 5 caption, page, section). **63/63 tests pass** (also offline)
- [ ] **Checkpoint:** we **inspect sample chunks together**: one of each type, appendix sections correct, page numbers verified by hand.

**Phase 2 findings (for DESIGN.md):**
- `find_tables()` missed 13/72 AI RMF subcategories (the whole Map table on PDF p31), so AI RMF tables are read from text blocks, where all 72 exist. Measured; GenAI tables are fine with `find_tables()` (211/211).
- Bookmark pages are unreliable, but their titles are not: all 30 + 26 headings were found in the text.
- RMF subcategories are attached to categories **by ID**, not by reading order (the two columns start on the same row).
- Smoke test (dense search only): "What are the four core functions of the NIST AI RMF?" → top hit §5 AI RMF Core, p. 20.

### Phase 3: Retrieval and evaluation ✅
- [x] `bm25.py` (ID-preserving tokenizer), `dense.py`, `fusion.py` (RRF), `id_lookup.py`, `retriever.py` (`HybridRetriever`, `relevant_chunks`, `load_retriever` with a Chroma ↔ chunks.jsonl sync check)
- [x] `eval/questions.yaml` (29 questions; relevance labelled as rules checked against the chunks) + `run_retrieval_eval.py` → `eval/retrieval_results.md`
- [x] Tuned from measurements: **rerank candidates 20 → 10** (same hit@5, half the latency), **relevance threshold 0.1**. Chunk size and top-k unchanged (hit@5 = 1.00 already)
- [x] Tests: `test_fusion.py` (6), `test_retrieval.py` (19). **88/88 tests pass**
- **Checkpoint:** ✅ comparison table below; the decisions it supports (D11–D13, D15) are updated in the Decision Log.

| Strategy (24 in-scope questions) | hit@1 | hit@5 | MRR@10 | ms/query (CPU) |
|---|---:|---:|---:|---:|
| BM25 | 0.67 | 0.92 | 0.78 | 1 |
| Dense | 0.83 | 0.96 | 0.89 | 50 |
| RRF | 0.71 | 0.96 | 0.82 | 52 |
| RRF + rerank | 0.79 | **1.00** | 0.86 | 1688 |
| **Full (+ ID lookup)** | **0.83** | **1.00** | **0.89** | 1700 |

**Phase 3 findings (for DESIGN.md, stated honestly):**
- **Dense alone is strong** on this small corpus (hit@1 0.83). **RRF alone is worse at hit@1 (0.71)**: BM25 noise pulls good dense results down. BM25 still wins individual questions (cross-cutting: dense rank 6 → BM25 rank 1), and the **reranker** turns the fused list into the best hit@5 (1.00).
- **ID lookup** fixes exact-ID questions (GV-1.3-004: rank 3–4 by every search method → rank 1).
- The reranker's real value is the **relevance gate**: reranker score gap in-scope vs out-of-scope **+0.68**, dense cosine gap **+0.05** (EU AI Act question 0.628 vs weakest in-scope 0.678). A cosine threshold would be fragile.
- Cost: ~1.7 s/question on CPU, the price of the reranker.

### Phase 4: LangGraph workflow ✅
- [x] `config.py`, `llm_factory.py` (limiter, retries, fallbacks, provider switch)
- [x] `state.py`, `prompts.py`, `llm.py`, `nodes.py`, `edges.py`, `build.py` + `SqliteSaver`
- [x] Vision path behind `LLM_VISION_ENABLED` (D6): tested with a fake LLM (≤ 2 images; text-only when off)
- [x] `test_graph_routing.py` with a fake LLM: 21 tests (every route, rewrite loop, cap at 2, ID-lookup gate, follow-ups, thread isolation, per-turn reset, history trimming, SQLite memory across restart, vision, fallback, missing key)
- [x] Live smoke run on Groq: "What are the four functions of the AI RMF?" → "Which one is cross-cutting?" resolved to *"Which of the four functions … is cross-cutting?"* → GOVERN, cited to §5 AI RMF Core and §5.1 Govern (~7 s then ~2.5 s). Off-topic question declined in 0.5 s, no retrieval
- **Checkpoint:** ✅ `python -m app.graph.build` writes `docs/graph.mmd`; its nodes and edges match §3.2.

### Phase 5: Citations and failure paths ✅
- [x] `citations.py`: validate IDs, format `Doc — §Section, p. X (PDF p. Y)`, figure paths (built in Phase 4, since `validate_citations` needs it)
- [x] Insufficient-context path, out-of-scope decline, 429 handling verified
  - 429: `test_llm_errors.py` runs the **real Groq SDK against a mock HTTP server**: retries wait for `retry-after`; after `LLM_MAX_RETRIES` a `RateLimitError` is raised; a rate-limited primary falls back to the second model; a failed turn raises to the caller and the thread stays usable; user-facing messages for 429 / 401 / 5xx / no connection / missing key
  - Live on Groq: see the table below
- [x] `test_citations.py` (labels, made-up and full-width citations, page ranges, figures, table IDs, every real chunk formats completely)
- [x] **Found and fixed:** the rate limiter started with an empty bucket, so the first call to each model waited 2 s; it now starts full (tested)
- [x] **Found and fixed (D16):** an answer with no valid citation was still returned. Now the grounding rule sends it to `insufficient_context` (new conditional edge `validate_citations → insufficient_context`)
- [x] Small-talk reply no longer starts with "Hello!" (it was also used for "thanks")
- **Checkpoint:** ✅ a made-up citation ID is dropped (tests); an off-topic question never triggers retrieval (tests + live); an unanswerable NIST question returns the honest "insufficient" answer (tests + live). 137 tests pass.

Live results (Groq, 2026-12-04):

| Question | Path | Result |
|---|---|---|
| "Write me a Python function that sorts a list." | decline | Declined in 0.7 s, no retrieval |
| "Thanks, that was helpful!" | respond_direct | Canned reply, no retrieval |
| "What is confabulation in generative AI?" | generate → validated | Answer cited to 600-1 §2.2 Confabulation, p. 6 |
| "What does GV-1.3-004 recommend?" | ID lookup → generate | Answer cited to 600-1 §3 > GOVERN 1.3, pp. 14–15 |
| "What learning rate does NIST AI 600-1 recommend for fine-tuning LLMs?" | passed threshold → no valid citation → insufficient | Honest answer + 3 closest sections |
| "How many organizations had adopted the AI RMF by 2025?" | same | Honest answer + 3 closest sections |
| "What fines does the AI RMF impose on companies that do not comply?" | same | Honest answer + 3 closest sections |

The three unanswerable questions show why the threshold alone is not enough: their passages are on-topic (reranker 0.37–0.91) but do not contain the answer. The model declines to cite, and the grounding rule turns that into the honest answer.

### Phase 6: CLI and end-to-end run ✅
- [x] `cli.py`: interactive chat (`/new`, `/debug`, `/exit`) or one-shot questions; `--thread`, `--debug` (graph path, queries, scores, per-model rate-limit headers, time), `--save` (Markdown transcript). LLM errors become a message (the CLI keeps going); setup errors (no key, no models, index out of sync) become one clear line with the fix
- [x] Rate-limit headers recorded per model (D20 point 4); `create_app` builds the LLM first, so a missing key fails before models load
- [x] `test_cli.py` (10 tests); fakes moved to `tests/fakes.py`
- [x] Brief's conversation run live: 4 functions → "Which one is cross-cutting?" → "What categories does it include?" → "Give me a suggested action … for the first of those categories" (3 follow-ups) → `docs/transcripts/conversation.md`
- [x] Demos run live: small talk, text answer + figure, exact ID, action tables, figure, unanswerable, off-topic → `docs/transcripts/demos.md`
- [x] Thread resumed in a new process (`--thread brief-conversation`): the follow-up used the stored history (SQLite memory survives restart)
- **Checkpoint:** ✅ every requirement in §7 is shown by a transcript:

| Requirement (§7) | Shown in |
|---|---|
| Both docs loaded, metadata (doc, page, section) | Sources in both transcripts cite AI 100-1 and AI 600-1 with section, printed page and PDF page |
| Answers grounded in retrieved content | Every answer cites validated `[Cn]` passages; `demos.md` #6 refuses without support |
| LangGraph workflow: when to retrieve | `demos.md` #1 (small talk) and #7 (off-topic): no `retrieve` in the trace |
| Insufficient context | `demos.md` #6 (no valid citation → `insufficient_context`); `conversation.md` #3 (honest partial answer) |
| Source attribution | Sources lists, incl. figure image paths (`conversation.md` #1, `demos.md` #2, #5) |
| ≥ 2 follow-up questions | `conversation.md` #2–#4 (standalone rewrites visible in the trace) |
| Rate limits handled | Rate-limit lines in the terminal `--debug` output; 429 path tested in `test_llm_errors.py` |
| Exact IDs / tables | `demos.md` #3 (GV-1.3-004 via ID lookup), #4 (MANAGE 2.2 / 3.2 action tables) |

**Finding (kept honest in the transcript):** `conversation.md` #3 "What categories does it include?" (GOVERN) got a cited partial answer ("the passages do not list them"). The six GOVERN categories are in six separate table chunks; for a "list them all" question, general GOVERN text outranks them (the first table chunk ranks 9th, outside the top 5). This is recorded as a limitation, not hidden.

### Phase 7: Documentation and final review
- [ ] `README.md` (every item the brief lists + known limitations + vision/paid-LLM note + AWS/Azure author's note)
- [ ] `DESIGN.md` (the 6 required explanations, taken from the Decision Log)
- [ ] Final pass against §7 and §8; a fresh clone → install → ingest → run works
- **Checkpoint:** ready to submit.

---

## 5. Known limitations (to carry into the README)
- Groq models are text-only: figure **pixels** aren't used for answers; only captions are (the vision path exists but hasn't been run on a real model).
- Table detection is heuristic; complex merged cells may be split imperfectly. Column positions are measured on these two PDFs, so a new layout would need re-tuning (the tests would catch it).
- Undoing line-break hyphens also joins a few genuinely hyphenated words split across lines (e.g. "context-specific" → "contextspecific").
- Footnote reference numbers stay glued to words (e.g. "AI Actor14").
- The relevance threshold is tuned on a small hand-labelled set (24 in-scope + 5 out-of-scope questions).
- Reranking on CPU adds ~1.7 s per question (a GPU or a hosted reranker would remove most of this).
- The out-of-scope questions in the eval set are clearly off-topic; "near-miss" questions (NIST-sounding but unanswerable) are handled by the LLM's grounding instructions, not by the threshold alone.
- Free-tier rate limits slow down rapid questioning.
- The LLM sometimes returns `cited_ids` without inline `[C1]` markers in the text; the sources list is still shown and validated.
- The grounding rule is conservative: a question whose real answer is "the documents say otherwise" (e.g. fines: the AI RMF is voluntary) gets the "insufficient" answer, not a correction.
- A turn that fails on an LLM error (e.g. rate limit after all retries) leaves the user's question in the thread history without an answer.
- No query decomposition for comparison questions across both documents (future work).
- "List all …" questions over a table split into several chunks (e.g. all GOVERN categories) can get a partial answer: only the top 5 chunks reach the LLM. Future work: expand a function name to its category IDs (an extension of D13), or a larger top-k for list questions.
- The free-tier bottleneck is tokens per minute on the generator (~4–5 answers per minute).
- Chroma embedded mode and SQLite memory are for a single user, not production.

## 6. Environment facts
| Item | Value |
|---|---|
| Python | 3.12.10 (Windows 11) |
| Virtual environment | `.whitecrow/` (gitignored) |
| Groq limits (free tier, 2026-12-03) | `gpt-oss-120b` and `gpt-oss-20b`: 30 RPM · 1K RPD · 8K TPM · 200K TPD (separate quota per model) |
| Measured bottleneck (Phase 6 `--debug` headers) | **Tokens per minute on `gpt-oss-120b`**: ~1.5–2K tokens per answer, so ~4–5 answers per minute (8,000 → 155 left after 5 answers in a minute). Requests per day are not a constraint (~2 per question) |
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
| 2026-12-04 | Table-of-contents-driven chunking discussed and **rejected**; staying with the original plan |
| 2026-12-04 | Phase 2 built. **D2 refined** (AI RMF tables from text blocks, by measurement). **D3 refined** (titles located as exact bold visual rows). **D4:** table chunks may use ≤500 tokens; front matter and the GenAI reference list are not indexed. **BM25:** built in memory from `chunks.jsonl` instead of a `bm25.pkl` file (simpler, nothing to keep in sync). Added `models.py` and `pipeline.py`. `Embedder.count_tokens` no longer warns on long inputs |
| 2026-12-04 | Phase 3 done. **D12:** rerank candidates 20 → 10; latency corrected to the measured ~1.7 s. **D13 refined:** ID matches first, remaining slots filled by hybrid search. **D15:** threshold set to 0.1 from measurements. Eval set: 29 questions; results in `eval/retrieval_results.md`. Added `test_retrieval.py`. New settings: `retrieval_rerank_candidates`, `rrf_k` (also in `.env.example`) |
| 2026-12-04 | Phase 4 done (109 tests). **D17 refined:** full-width citation brackets normalised (found in the live run). **D20 refined:** `retry-after` handled by the Groq SDK; unused `LLM_MAX_RETRY_WAIT_SECONDS` removed from `.env.example`. **New D25** (`LLMService` interface + fake in tests) and **D26** (plain-data state; generator gets the standalone question). `citations.py` moved forward from Phase 5. Added `graph/llm.py` and `docs/graph.mmd` |
| 2026-12-04 | Phase 5 done (137 tests). **D16 refined:** grounding rule, a new conditional edge `validate_citations → insufficient_context` when no valid citation remains (found in the live run). Rate limiter starts with a full bucket (the first call to each model no longer waits 2 s). Added `test_citations.py` and `test_llm_errors.py` (mock Groq server). Small-talk reply reworded |
| 2026-12-04 | Phase 6 done (147 tests). `app/cli.py` with `--thread`, `--debug`, `--save` and interactive `/new` `/debug` `/exit`. Rate-limit headers recorded per model through an httpx response hook (D20 point 4). `create_app` builds the LLM first. Transcripts in `docs/transcripts/`. Test fakes moved to `tests/fakes.py`; added `test_cli.py`. Limitation recorded: "list all" questions over split tables |

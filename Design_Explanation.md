# Design Explanation

The goal: answer questions about NIST AI 100-1 (AI RMF 1.0) and NIST AI 600-1 (GenAI Profile) **only from the documents**, with sources, and be honest when the answer is not there. I chose simple, explainable parts and measured where it mattered.

---

## 1. How I split the documents, and why

The two PDFs contain three kinds of content: normal text, **tables** (the AI RMF Core and the GenAI suggested actions), and **figures**. Cutting everything into fixed-size pieces would break table rows apart, so each kind of content is split in its own way:

| Content | How it is split |
|---|---|
| Text | By section, then into whole sentences, about 400 tokens per chunk, with a small overlap |
| AI RMF Core tables | One chunk per category, with its subcategories (e.g. `GOVERN 1` with `GOVERN 1.1`–`1.7`) |
| GenAI action tables | One chunk per subcategory, with its suggested actions (e.g. `GV-1.3-004`), joined across page breaks |
| Figures | The caption becomes a chunk, linked to the figure image saved to disk |

Every chunk stores its **document, section and page** (both the printed page and the PDF page), so each answer can cite an exact location. Every chunk also starts with a short header such as `[NIST AI RMF 1.0 > 5. AI RMF Core > 5.1 Govern]`. This matters: a passage that never repeats the words "AI RMF" was scored far higher by the reranker once the header was added (0.73 → 0.999).

I used **PyMuPDF** because it gives font information (to find bold headings), page labels and image positions. Two findings shaped the parser:
- The PDF bookmarks have the right **titles** but some wrong **pages**, so each title is located in the text instead.
- PyMuPDF's table detection missed 13 of the 72 AI RMF subcategories, so those tables are read from text blocks instead.

## 2. Embedding model and vector store

**Embedding model: `BAAI/bge-small-en-v1.5`**
- Strong retrieval quality for its small size, and it runs on a normal CPU.
- Free, local and repeatable: no API calls or costs, and the same result every run.
- Its limit is 512 tokens, so chunks are kept below that (counted with its own tokenizer, so nothing is cut off).

**Vector store: ChromaDB (embedded, saved to disk)**
- No server to run, and the data is kept between runs.
- It stores metadata next to each vector, which the citations need.
- About 190 chunks is a small dataset, so a heavier database would add complexity without benefit.

## 3. How retrieval works

```
question ─┬─ contains an ID (e.g. GV-1.3-004)? → fetch those chunks directly ───────┐
          └─ keyword search (BM25) ─┐                                               │
             vector search (Chroma) ┴─ merge (RRF) → rerank the best 10 ────────────┴→ top 5
```

- **Keyword search (BM25)** finds exact words and IDs such as `CBRN` or `MAP 1.5`.
- **Vector search** finds passages with the same meaning in different words.
- **Reciprocal Rank Fusion** merges the two lists using ranks only, so their different score types never need to be compared.
- A **cross-encoder reranker** (`ms-marco-MiniLM-L-6-v2`) reads the question and each passage together and gives a relevance score from 0 to 1.
- **Exact-ID lookup:** the documents are full of IDs, so if a question names one, those chunks come first.

I measured the choices on hand-labelled questions (24 answerable, 5 off-topic). Keyword search alone put a correct passage in the top 5 for 92% of the answerable ones; the full pipeline did for 100%.

## 4. How the LangGraph workflow is structured

An **explicit state machine** in which each decision is a visible edge, rather than a free-form agent. It is predictable and easy to explain.

```mermaid
flowchart TD
    Q([Question]) --> R{Understand + route}
    R -->|greeting| H[Short reply]
    R -->|off-topic| D[Polite decline]
    R -->|about the documents| S[Retrieve]
    S --> G{Relevant?}
    G -->|yes| A[Generate answer]
    G -->|no, up to 2 times| W[Rewrite query] --> S
    G -->|no, tries used up| I[Honest: not found]
    A --> V{Citations valid?}
    V -->|yes| OK([Answer + sources])
    V -->|no| I
```

- **Understand + route:** one small LLM call turns a follow-up into a full question and decides whether a search is needed at all.
- **Generate:** a larger LLM answers using only the retrieved passages and marks each statement with `[C1]`, `[C2]`, ….
- **Normal path:** 2 LLM calls per question. Greetings and off-topic questions use 1, with no search.

## 5. Handling insufficient or irrelevant context

There are four safety nets, in order:

1. **Route first:** off-topic questions are declined without searching.
2. **Relevance check:** a chunk is kept only if its reranker score is at least 0.1. In my measurements, off-topic questions scored at most 0.0001 and relevant chunks at least 0.34, so 0.1 separates them clearly. Plain vector similarity could not: an off-topic EU AI Act question scored almost as high as the weakest real answer.
3. **Retry:** if nothing is relevant, the LLM rewrites the search query in NIST terms and searches again, at most twice.
4. **Grounding check in code:** citations the LLM made up are removed. If no valid citation is left, the answer is not shown. The user instead gets an honest *"I could not find this in the documents"*, plus the closest sections.

The LLM is never asked to answer from weak context, and an unsupported answer never reaches the user.

## 6. Maintaining conversational context

- Each conversation has a **thread ID**. LangGraph's **checkpointer** saves the conversation in SQLite, so it survives a restart (`--thread <id>`).
- Before searching, the router rewrites each follow-up into a **self-contained question** using the last 6 turns. For example, "Which one is cross-cutting?" becomes "Which of the four functions of the AI RMF is cross-cutting?".
- Retrieval and answering then use that full question, so the search is never confused by words like "it" or "that one".

## Rate limits (Groq free tier)

Handled in layers:
1. A client-side limiter per model.
2. Automatic retries that wait for Groq's `retry-after`.
3. A fallback model with its own quota.
4. A clear message if everything is busy.

`--debug` shows the remaining quota after each answer.

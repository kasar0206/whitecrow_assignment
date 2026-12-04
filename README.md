# Agentic RAG over the NIST AI RMF (LangGraph)

A command-line chatbot that answers questions about two NIST documents:

- **NIST AI 100-1**: AI Risk Management Framework (AI RMF) 1.0
- **NIST AI 600-1**: AI RMF Generative AI Profile

It answers **only from these documents**, shows **where each answer comes from** (document, section, page), handles follow-up questions, and says so honestly when the documents do not contain the answer.

Built with LangGraph, Groq (free tier), a local embedding model, ChromaDB, and BM25.

---

## 1. Installation

You need **Python 3.12**.

```bash
git clone <this-repo-url>
cd <repo-folder>

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

`requirements.txt` pins the main packages. `requirements.lock.txt` pins every package, if you need an exact copy of the tested environment.

## 2. Configuration

1. Get a free API key from <https://console.groq.com/keys>.
2. Copy the example settings file and add your key:

```bash
copy .env.example .env          # Windows
# cp .env.example .env          # macOS / Linux
```

```
GROQ_API_KEY=your_key_here
```

That is the only required setting. `.env.example` lists the optional ones (models, rate limits, retrieval settings), each with a short comment.

## 3. Download and process the documents

```bash
python main.py download     # the 2 PDFs from nist.gov + the 2 local models (embedding model, reranker)
python main.py prepare      # read the PDFs, split them into chunks, store them in ChromaDB
```

Both commands only need to run once. `prepare` prints a summary of the chunks it created (188 chunks in total).

## 4. Run the application

```bash
python main.py chat                      # interactive chat
python main.py chat --debug              # also shows each graph step, scores and Groq rate limits
python main.py chat "What is confabulation in generative AI?"   # ask questions directly
```

Useful options:

| Option | What it does |
|---|---|
| `--debug` | Shows the path through the graph, the search queries, the scores and the remaining Groq quota |
| `--thread <id>` | Continues an earlier conversation (the memory survives a restart) |
| `--save <file.md>` | Saves the conversation as a Markdown file |

Commands inside the chat: `/new` starts a new conversation, `/debug` turns debug output on or off, and `/exit` quits.

`python main.py graph` writes the LangGraph diagram to `docs/graph.mmd`.

## 5. Example questions

```
What are the four functions of the AI RMF?
Which one is cross-cutting?                          ← follow-up question
What does GV-1.3-004 recommend?                      ← exact ID lookup
What does Figure 3 of the AI RMF show?               ← figure
Which suggested actions help manage harmful bias in generative AI systems?
What learning rate does NIST AI 600-1 recommend for fine-tuning large language models?   ← not in the documents
What is the capital of France?                       ← off-topic: politely declined
```

- [`tested.md`](tested.md) lists 20 questions the system was tested with.
- [`docs/transcripts/`](docs/transcripts/) holds real saved conversations, including the debug trace of each step.

## 6. Important design decisions

| Decision | Why |
|---|---|
| Split by **content type**: text by sentences (about 400 tokens), tables by row group, figures as caption + saved image | Table rows and figures keep their meaning, and every chunk knows its section and page |
| **Hybrid search**: keyword (BM25) + meaning (vectors), merged, then **reranked** | Keywords catch exact terms and IDs, vectors catch meaning, and the reranker gives a reliable relevance score |
| **Exact-ID lookup** (e.g. `GV-1.3-004`, `MAP 1.5`) | The documents are full of IDs; looking them up directly is exact and cheap |
| An explicit **LangGraph state machine** | Every decision (search or not, retry, give up) is a visible, explainable step |
| A **relevance check + up to 2 query rewrites + an honest fallback** | The LLM is never asked to answer from weak context |
| **Citations checked in code** | Made-up citations are removed; an answer with no valid source is not shown |
| **LangGraph checkpointer (SQLite)** for memory | Follow-ups work, even after a restart |
| **Rate limits handled in layers**: a per-model limiter, retries that respect `retry-after`, a fallback model, and a clear message | The Groq free tier has tight limits |

More detail and reasoning: [Design_Explanation.md](Design_Explanation.md).

## 7. Known limitations

- **Figures:** the Groq models are text-only, so the chatbot reads the figure **captions**, not the images. A switch for vision models exists (`LLM_VISION_ENABLED`) but has not been run on a real vision model.
- **"List all …" questions** about a long table (e.g. all GOVERN categories) can get a partial answer, because only the top 5 chunks reach the LLM.
- **Strict grounding:** if the honest answer is "the documents say something different" (e.g. "What fines does the AI RMF impose?"; it is voluntary), the bot says it could not find the answer instead of correcting the question.
- **Speed:** the reranker adds about 1.7 s per question on a CPU. The Groq free tier allows roughly 4–5 answers per minute.
- **PDF-specific parsing:** table and header rules were tuned on these two PDFs; a new document layout would need adjusting.
- **Single user:** embedded ChromaDB and SQLite memory are meant for one local user, not production.
- **Other LLM providers:** only Groq was tested. The code is ready for Azure OpenAI or AWS Bedrock (`LLM_PROVIDER`), but they would need their LangChain package and credentials, and were not run.

## 8. Project structure

```
main.py               the one entry point: download · prepare · chat · graph
config.py             all settings (read from .env)
data_preparation.py   PDFs → clean text → sections → chunks
retrieval.py          local models, ChromaDB, hybrid search + reranking
llm.py                Groq models, rate limits, prompts
rag_graph.py          the LangGraph workflow, citations and memory
tested.md             questions the system was tested with
docs/                 graph diagram and saved conversations
```

---

## Author's note: a production path on AWS / Azure

*My personal view, by Ketaki Kasar.*

This project runs locally on the Groq free tier. On a cloud platform I would keep the same LangGraph workflow and swap the parts around it:

- **LLM:** Amazon Bedrock or Azure OpenAI. The code already creates models through one function (`init_chat_model`), so the switch is mostly configuration. A vision model would also let the bot read the figures.
- **Vector search:** Amazon OpenSearch Serverless or Azure AI Search, both of which support hybrid (keyword + vector) search in one service.
- **Conversation memory:** a managed database (e.g. PostgreSQL on RDS / Azure Database) instead of a local SQLite file.
- **Ingestion:** run the `prepare` step automatically when a new PDF is uploaded to S3 / Blob Storage.
- **Hosting and security:** a container on ECS / Azure Container Apps behind an API, with keys in Secrets Manager / Key Vault and monitoring in CloudWatch / Application Insights.

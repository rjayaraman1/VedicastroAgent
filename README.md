# Vedic Astrology AI Agent 

A full-stack RAG (Retrieval-Augmented Generation) application that generates personalised Vedic astrology charts, answers natural-language questions using a knowledge base of 27 Nakshatras and 12 Raashi signs, and includes a LangSmith-powered evaluation pipeline.

**Stack:** FastAPI · LangChain · LangGraph · ChromaDB · OpenAI · Next.js 14 

-----

## Folder Structure

```
final_vedicastroagent/
│
├── README.md
│
├── backend/                          Python / FastAPI
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                   FastAPI app, lifespan startup, all API routes
│   │   ├── schemas.py                Pydantic request/response models
│   │   ├── astrology_engine.py       PyEphem chart engine (Lahiri ayanamsha)
│   │   ├── ingest.py                 Document loading, splitting, embedding, ChromaDB
│   │   ├── graph.py                  LangGraph RAG state machine (classify → retrieve → answer)
│   │   ├── llm.py                    LCEL chain for structured horoscope reading
│   │   └── evaluate.py               CSV chat logger + LangSmith evaluation runner
│   │
│   ├── knowledge_base/
│   │   ├── Vedic_Astro_Corpus_pdf.pdf    27 Nakshatras — astronomical reference (PDF)
│   │   ├── Nakshatra_Corpus.md           27 Nakshatras — detailed characteristics (Markdown)
│   │   ├── Raashi_Corpus.md              12 Raashi signs — traits, compatibility (Markdown)
│   │   └── vedic_astrology_notes.md      Houses, chart basics, general notes (Markdown)
│   │
│   ├── chat_log.csv                  Auto-generated: every chat turn logged here
│   ├── .chroma/                      Auto-generated: persisted ChromaDB vector store
│   ├── .venv/                        Python virtual environment
│   ├── requirements.txt
│   ├── .env                          Your secrets (not committed)
│   └── .env.example                  Template for environment variables
│
└── frontend/                         Next.js 14 / TypeScript
    ├── app/
    │   ├── components/
    │   │   ├── BirthForm.tsx         Birth details input form
    │   │   ├── HoroscopeWheel.tsx    SVG South-Indian Rasi chart
    │   │   ├── ReadingPanel.tsx      Structured horoscope reading display
    │   │   ├── ChatPanel.tsx         Multi-turn RAG chat with bubble UI
    │   │   └── EvalPanel.tsx         LangSmith evaluation + PDF report download
    │   ├── globals.css               Design system (CSS variables, components)
    │   ├── layout.tsx
    │   └── page.tsx                  Root page — 2×2 grid + evaluation panel
    ├── lib/
    │   ├── api.ts                    Typed fetch wrappers for all backend endpoints
    │   └── types.ts                  Shared TypeScript interfaces
    ├── package.json
    ├── next.config.js
    └── tsconfig.json
```

---

## How to Run

### Prerequisites

- Python 3.11+
- Node.js 18+
- An [OpenAI API key](https://platform.openai.com/api-keys)
- A [LangSmith API key](https://smith.langchain.com) *(required only for evaluation)*

---

### Backend — Port 8000

```bash
# 1. Enter the backend directory
cd final_vedicastroagent/backend

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
# Open .env and set:
#   OPENAI_API_KEY=sk-...
#   LANGCHAIN_API_KEY=ls__...      (for evaluation only)
#   LANGCHAIN_TRACING_V2=true
#   LANGCHAIN_PROJECT=vedic-astro-agent

# 5. Start the server
uvicorn app.main:app --reload --port 8000
```

On first startup, `ingest()` runs automatically:
- Loads all four knowledge-base documents
- Splits them into chunks
- Embeds them with `text-embedding-3-small`
- Persists the ChromaDB vector store to `.chroma/`
- This takes ~15–30 seconds on first run; subsequent restarts are instant (cache hit)

**Available endpoints:**

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Health check + graph readiness |
| `POST` | `/api/chart` | Generate a Vedic birth chart |
| `POST` | `/api/reading` | Generate a structured horoscope reading |
| `POST` | `/api/analyze` | Chart + reading in one call |
| `POST` | `/api/chat` | Multi-turn RAG chat (LangGraph) |
| `POST` | `/api/evaluate` | Run LangSmith evaluation on logged chats |

---

### Frontend — Port 3000

```bash
# 1. Enter the frontend directory
cd final_vedicastroagent/frontend

# 2. Install dependencies
npm install

# 3. Start the development server
npm run dev
# → http://localhost:3000
```

The frontend proxies API calls to `http://127.0.0.1:8000` by default
(configured via `NEXT_PUBLIC_API_BASE_URL` in `.env.local` if you need to override).

---

## Implementation Details

### 1. Document Loaders

Implemented in `app/ingest.py` using `langchain_community.document_loaders`:

| Loader | File | Purpose |
|---|---|---|
| `PyPDFLoader` | `Vedic_Astro_Corpus_pdf.pdf` | Extracts text page-by-page from the 11-page Nakshatra PDF using the `pypdf` library under the hood |
| `TextLoader` | All `.md` files | Reads Markdown files as plain UTF-8 text — no special Markdown parsing; the raw text is sufficient for semantic search |

Each loaded document is tagged with a `source` metadata field (`nakshatra`, `raashi`, or `general`) so the retriever can apply source filters at query time.

### 2. Text Splitters

`RecursiveCharacterTextSplitter` from `langchain_text_splitters` is used with two different configurations:

| Splitter config | Applied to | Chunk size | Overlap | Primary separators |
|---|---|---|---|---|
| PDF splitter | `Vedic_Astro_Corpus_pdf.pdf` | 600 chars | 100 chars | Default (paragraph → sentence → word) |
| Markdown splitter | All `.md` files | 800 chars | 120 chars | `\n---\n`, `\n## `, `\n### `, `\n\n` |

The Markdown splitter uses `---` section dividers and `##` headings as primary split points so each Nakshatra or Raashi entry stays in one chunk rather than being split mid-description.

**Result:** 97 total chunks — 27 from the PDF, 31 from Nakshatra_Corpus.md, 38 from Raashi_Corpus.md, 1 from vedic_astrology_notes.md.

### 3. Embeddings

`OpenAIEmbeddings(model="text-embedding-3-small")` from `langchain_openai`.

- Model: `text-embedding-3-small` — 1536-dimensional dense vectors
- Called once at ingest time (offline); never called at query time after the store is built
- Tradeoff: chose `text-embedding-3-small` over `text-embedding-3-large` for lower cost and faster embedding with negligible quality difference for a domain-specific corpus of this size

### 4. Vector Store

`Chroma` from `langchain_chroma`, persisted locally to `backend/.chroma/`.

- Collection name: `vedic_astrology`
- Similarity metric: cosine (Chroma default)
- The store is loaded once at server startup and held in memory as `_vectorstore`
- Forced re-ingestion: `python -m app.ingest --force` (deletes and rebuilds the store)

**Tradeoff:** ChromaDB was chosen over Pinecone or Weaviate because it runs fully locally with no external service, zero cost, and zero network latency — ideal for a learning/development project. The downside is that it doesn't scale horizontally; for production you would migrate to a managed vector DB.

### 5. Retriever

Configured in `app/graph.py` via `vs.as_retriever(search_type="similarity", search_kwargs={...})`:

- Returns top-4 most similar chunks by default (`k=4`)
- Applies a **source metadata filter** when the query type is classified as `nakshatra` or `raashi`, narrowing retrieval to the relevant corpus section
- **Fallback:** if fewer than 2 results are returned with the filter, automatically retries without the filter to avoid empty context

### 6. LCEL Chain (Structured Reading)

Implemented in `app/llm.py` using LangChain Expression Language:

```python
chain = ChatPromptTemplate | ChatOpenAI(model="gpt-4o-mini") | JsonOutputParser()
```

- **`ChatPromptTemplate`** formats the chart summary and retrieved passages into a structured prompt
- **`ChatOpenAI`** (temperature=0.4) generates a JSON object with `headline`, `summary`, and three `sections`
- **`JsonOutputParser`** parses the raw LLM string into a Python dict — no manual `json.loads()` needed
- A deterministic fallback reading is returned if the LLM call fails or the API key is absent

This chain is used by `POST /api/analyze` and `POST /api/reading` to produce the structured horoscope reading panel.

### 7. LangGraph State Machine

Implemented in `app/graph.py`. The RAG chat pipeline is a three-node directed graph:

```
START → classify → retrieve → answer → END
```

**State schema** (`AstrologyState`):

| Field | Type | Purpose |
|---|---|---|
| `messages` | `List[BaseMessage]` | Full conversation history (reduced to last 3 turns for context) |
| `query` | `str` | Current user question |
| `chart_context` | `str` | User's chart summary if a chart has been generated |
| `query_type` | `str` | `nakshatra` / `raashi` / `chart_specific` / `general` |
| `retrieved_docs` | `List[Document]` | Chunks returned by the retriever |
| `sources` | `List[str]` | File names of retrieved chunks (shown in UI) |
| `answer` | `str` | Final LLM-generated answer |
| `turn` | `int` | Conversation turn counter |

**Node behaviour:**

- **`classify`** — Calls `gpt-4o-mini` with a vocabulary-based prompt to classify the query type. Recognises all 27 Nakshatra names and all 12 Raashi names in both Tamil/Sanskrit and English transliterations.
- **`retrieve`** — Runs vector similarity search with optional source filter. Enriches chart-specific queries with the user's chart summary, and short follow-up queries with the last AI message for better context.
- **`answer`** — Calls `gpt-4o-mini` with the retrieved context and conversation history. Explicitly instructed to answer only from context and say so honestly if it cannot.

**Memory:** `MemorySaver` checkpointer keyed by `session_id` (generated per browser session) persists the full conversation across turns.

### 8. LangSmith — Tracing and Evaluation

**Tracing** is enabled automatically when `LANGCHAIN_TRACING_V2=true` and `LANGCHAIN_API_KEY` are set in `.env`. All LangGraph runs and LLM calls are traced to the `vedic-astro-agent` project in LangSmith with full input/output visibility.

**Evaluation pipeline** (`app/evaluate.py`):

1. Every `POST /api/chat` response is appended to `backend/chat_log.csv` (columns: `timestamp`, `session_id`, `question`, `answer`, `sources`)
2. `POST /api/evaluate` reads the CSV, re-creates a LangSmith dataset named `vedic-astro-chat-evals`, and runs two LLM-graded criteria evaluations per row:
   - **Relevance** — Is the response on-topic for the Vedic astrology question?
   - **Quality** — Is the response accurate, informative, and helpful?
3. Scores (Pass=1 / Fail=0) are aggregated into a percentage summary
4. Results are returned to the UI as a table; a PDF report can be downloaded from the browser

---

## OpenAI — Where and How It Is Used

All OpenAI calls go through `langchain_openai` wrappers. The API key is read from `OPENAI_API_KEY` in `.env`.

| Where | Model | Purpose |
|---|---|---|
| `app/ingest.py` | `text-embedding-3-small` | Embeds knowledge-base chunks into vectors at startup |
| `app/graph.py` — classify node | `gpt-4o-mini` (temp=0) | Classifies query as nakshatra / raashi / chart_specific / general |
| `app/graph.py` — answer node | `gpt-4o-mini` (temp=0) | Generates grounded RAG answer from retrieved context |
| `app/llm.py` | `gpt-4o-mini` (temp=0.4) | Generates the structured JSON horoscope reading |
| `app/evaluate.py` | `gpt-4o-mini` (temp=0) | Scores each Q&A pair for Relevance and Quality |

`gpt-4o-mini` was chosen throughout because it offers a strong balance of reasoning quality, speed, and cost for this domain. The structured reading uses temperature=0.4 to allow slightly more creative prose; all other calls use temperature=0 for deterministic, reproducible outputs.

---

## LangChain Libraries — How They Are Used

| Library | Version | Used for |
|---|---|---|
| `langchain` | ≥0.3.0 | Core abstractions: `Document`, `BaseMessage`, `HumanMessage`, `AIMessage` |
| `langchain-core` | (transitive) | `ChatPromptTemplate`, `JsonOutputParser` — the LCEL primitives |
| `langchain-openai` | ≥0.2.0 | `ChatOpenAI` and `OpenAIEmbeddings` — OpenAI-specific wrappers |
| `langchain-community` | ≥0.3.0 | `PyPDFLoader`, `TextLoader` — document loading utilities |
| `langchain-chroma` | ≥0.1.0 | `Chroma` — vector store integration |
| `langchain-text-splitters` | ≥0.3.0 | `RecursiveCharacterTextSplitter` |
| `langgraph` | ≥0.2.0 | `StateGraph`, `MemorySaver` — stateful multi-turn RAG graph |
| `langsmith` | ≥0.2.0 (installed: 0.8.14) | `Client` for dataset management; `evaluate` for experiment runs |

---

## Library and Framework Tradeoffs

### FastAPI vs Flask / Django
- **Chosen:** FastAPI
- **Why:** Native async support, automatic OpenAPI docs, Pydantic validation, and Uvicorn ASGI server — all essential for a streaming-ready LLM backend
- **Tradeoff:** Smaller ecosystem than Django; no built-in admin or ORM

### LangGraph vs plain LangChain LCEL
- **Chosen:** LangGraph for the chat pipeline; LCEL for the one-shot reading
- **Why:** LangGraph's `StateGraph` manages multi-turn memory, branching logic (query classification → conditional retrieval), and checkpointing cleanly. LCEL's `|` pipe operator is ideal for the simpler single-pass reading chain
- **Tradeoff:** LangGraph adds overhead for simple tasks; LCEL is not designed for stateful multi-turn flows

### ChromaDB vs Pinecone / Weaviate / pgvector
- **Chosen:** ChromaDB
- **Why:** Zero setup, runs in-process, no external service or cost, persists to a local directory
- **Tradeoff:** Single-node only, no horizontal scaling, no cloud replication. For production with many users, migrate to Pinecone (managed) or pgvector (if already using PostgreSQL)

### `text-embedding-3-small` vs `text-embedding-3-large`
- **Chosen:** `text-embedding-3-small`
- **Why:** 5× cheaper per token, embeds faster, and for a 97-chunk domain-specific corpus the quality difference is negligible
- **Tradeoff:** Marginally lower semantic precision on ambiguous or cross-domain queries

### `gpt-4o-mini` vs `gpt-4o`
- **Chosen:** `gpt-4o-mini` for all LLM calls
- **Why:** ~15× cheaper than `gpt-4o`, sufficient reasoning quality for Vedic astrology Q&A
- **Tradeoff:** Weaker at complex multi-step reasoning; for highly nuanced chart interpretations, `gpt-4o` would produce richer prose

### Next.js 14 vs React + Vite
- **Chosen:** Next.js 14 (App Router)
- **Why:** SSR-ready, built-in API proxying, dynamic imports for code splitting (used for HoroscopeWheel and jsPDF), Vercel deployment with zero config
- **Tradeoff:** Larger framework footprint than Vite for a pure client-side app; App Router has a steeper learning curve than Pages Router

### PyPDF (`PyPDFLoader`) vs `pdfplumber` / `pymupdf`
- **Chosen:** PyPDFLoader / pypdf
- **Why:** First-class LangChain integration; sufficient for a well-structured Word-exported PDF
- **Tradeoff:** Struggles with scanned PDFs, complex tables, or multi-column layouts. `pdfplumber` or `pymupdf` would extract more faithfully from complex PDFs

---

## Knowledge Base — Source Documents

All files live in `backend/knowledge_base/`. They are loaded at server startup and embedded into ChromaDB.

### `Vedic_Astro_Corpus_pdf.pdf` — Nakshatra Reference (PDF)

- **Content:** Astronomical reference table for all 27 Nakshatras — star names, lord (ruling planet), deity, symbol, sidereal zodiac position (Indian and Western), and name-syllable (pada) tables
- **Source:** Author-compiled from standard Vedic astrology references
- **Loader:** `PyPDFLoader` → tagged `source: nakshatra`
- **Used for:** Answering questions about a Nakshatra's astronomical facts, ruling planet, deity, or zodiac position

### `Nakshatra_Corpus.md` — Nakshatra Characteristics (Markdown)

- **Content:** Detailed personality traits, career aptitudes, strengths, weaknesses, and friendly Nakshatras for all 27 birth stars, including a focused section on Dhanishtha
- **Loader:** `TextLoader` → tagged `source: nakshatra`
- **Used for:** Answering "What are the characteristics of [Nakshatra]?" type questions

### `Raashi_Corpus.md` — Raashi Signs (Markdown)

- **Content:** For each of the 12 Raashi (moon signs): element, ruling planet, friendly Raashis, personality traits, career aptitudes, and a full compatibility table
- **Loader:** `TextLoader` → tagged `source: raashi`
- **Used for:** Answering "Who are the friendly Raashis for [sign]?" and "What are the characteristics of [sign]?" questions

### `vedic_astrology_notes.md` — General Notes (Markdown)

- **Content:** House meanings, chart interpretation basics
- **Loader:** `TextLoader` → tagged `source: general`
- **Used for:** General Vedic astrology questions not specific to a Nakshatra or Raashi

### How to add new documents

1. Add the file to `backend/knowledge_base/`
2. Register it in `app/ingest.py` with the appropriate `source` tag
3. Re-ingest: `python -m app.ingest --force`
4. Restart the backend server

---

## Evaluation — Step by Step

### Prerequisites
`LANGCHAIN_API_KEY=ls__...` must be set in `backend/.env`. Get one free at [smith.langchain.com](https://smith.langchain.com).

### Steps

1. **Generate a chart** — enter birth details and click "Generate Chart"
2. **Ask the agent questions** — use the Ask Astro chat panel; each Q&A pair is automatically written to `backend/chat_log.csv`
3. **Click "▶ Evaluate"** in the Agent Response Evaluator panel (below the chart grid)
4. The backend:
   - Reads `chat_log.csv`
   - Creates/recreates a LangSmith dataset named `vedic-astro-chat-evals`
   - Scores every Q&A pair with `gpt-4o-mini` on two criteria: **Relevance** and **Quality**
   - Returns per-row Pass/Fail scores and aggregate percentages
5. **Results** appear as a table in the UI with colour-coded Pass/Fail badges and summary chips
6. **Click "⬇ Download Report"** to export a PDF report (landscape A4) containing the summary and full results table — saved as `vedic-astro-eval-<timestamp>.pdf`
7. **Click "View Dataset in LangSmith ↗"** to open the dataset in the LangSmith UI for deeper analysis

### CSV log location
`backend/chat_log.csv` — auto-created on the first chat message. Each row: `timestamp, session_id, question, answer, sources`.

---

## Future Enhancements

### Expand the Knowledge Base

| Enhancement | Detail |
|---|---|
| Add more Raashi content | Each sign currently has ~1 page. Expand with sections on career, health, relationships, annual predictions |
| Add planetary transit data | A `transits_corpus.md` covering how each planet's transit affects each Raashi / Nakshatra |
| Add Dasha system content | Vimshottari Dasha periods (planetary ruling periods) — a core Vedic prediction tool not yet covered |
| Add compatibility (Kundali Milan) | A compatibility corpus for the 12×12 Raashi pairs used in matchmaking |
| Add Yogas | Common auspicious and inauspicious planetary combinations (Raja Yoga, Kemadruma Yoga, etc.) |
| Scrape trusted websites | Astrosage, Astroved, Vedic astrology Wikipedia pages — use `WebBaseLoader` from LangChain Community with a scheduled re-ingest |

### Technical Enhancements

| Enhancement | Detail |
|---|---|
| **Deploy to Vercel + Railway** | Frontend deploys to Vercel with zero config (Next.js first-class support). Backend deploys to Railway or Render — set `OPENAI_API_KEY` as an environment secret. Switch ChromaDB to Pinecone for cloud-native vector storage |
| **Switch to a managed vector DB** | Replace local ChromaDB with Pinecone (serverless) or Supabase pgvector for multi-user production deployments |
| **Streaming chat responses** | Replace `POST /api/chat` with a Server-Sent Events (SSE) endpoint using FastAPI `StreamingResponse` and LangChain's `.astream()` — eliminates the "Thinking…" wait and shows tokens as they are generated |
| **Web scraping corpus** | Use `WebBaseLoader` + `BeautifulSoup4` to crawl and ingest Vedic astrology articles from trusted sites on a cron schedule |
| **Re-ranker** | Add a cross-encoder re-ranker (e.g. `FlashRankRerank` or Cohere Rerank) between retrieval and generation to improve answer quality for ambiguous queries |
| **Hybrid search** | Combine dense vector search (current) with BM25 keyword search using `EnsembleRetriever` for better recall on proper nouns (Nakshatra names, planet names) |
| **User accounts and chart history** | Persist charts per user with a lightweight database (SQLite → PostgreSQL) so users can return to their chart without re-entering birth details |
| **PDF birth chart export** | Generate a printable South-Indian or North-Indian style birth chart PDF using `reportlab` |
| **Multi-language support** | Add Tamil and Sanskrit transliterations to the UI and knowledge base for users who prefer native script |
| **Automated eval on every deploy** | Wire `POST /api/evaluate` into a CI/CD step (GitHub Actions) to catch regressions in answer quality before deploying |
| **LangSmith annotation queues** | Use LangSmith's human annotation feature to let domain experts label answer quality — feed labelled data back as few-shot examples |
| **Upgrade embedding model** | Switch to `text-embedding-3-large` or a fine-tuned embedding model trained on Vedic astrology text for improved retrieval precision |

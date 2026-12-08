# Fake_News_Verification
# TruthLens AI — Intelligent Fake News Detection & Verification System

TruthLens AI is a full-stack, production-style AI web application that verifies news articles, headlines, social media posts, and factual claims using **Large Language Models (LLMs)** and **Retrieval-Augmented Generation (RAG)**.

Instead of classifying claims using brittle keyword matching, TruthLens AI extracts atomic factual claims, searches credible news and fact-checking outlets, scrapes and cleans full articles, indexes chunks in **FAISS** using **SentenceTransformers**, and synthesizes a transparent, citation-backed verification report.

---

## Key Features

- **Multi-Format Input Workspace**: Verify headlines, full articles, social media posts, factual claims, or article URLs.
- **Automated Web Research**: Prioritizes trusted outlets including Reuters, Associated Press, BBC, The Hindu, PIB India, FactCheck.org, Snopes, Alt News, and BOOM Live.
- **Full RAG Pipeline**: LangChain orchestration + `RecursiveCharacterTextSplitter` + `all-MiniLM-L6-v2` embeddings + FAISS (or ChromaDB) semantic search.
- **Evidence-Grounded Verdicts**: Classifies claims as `TRUE`, `FALSE`, `MISLEADING`, `PARTIALLY TRUE`, or `UNVERIFIED` with clickable citations and publication dates.
- **Model Confidence vs. Evidence Strength**: Separates model reasoning certainty from objective retrieved evidence reliability.
- **Side-by-Side Evidence Comparison**: Compares supporting evidence, contradicting evidence, cross-source similarities/differences, and temporal context.
- **Verification History & Analytics Dashboard**: Persists reports in SQLite (or PostgreSQL) with interactive Recharts visualizations.
- **Security Controls**: SSRF protection blocking private/local IPs, Pydantic validation, `.env` secret isolation, and sliding-window rate limiting.

---

## Project Structure

```text
truthlens-ai/
├── backend/
│   ├── main.py                  # FastAPI entrypoint
│   ├── api/routes.py            # REST endpoints & rate limiting
│   ├── config/settings.py       # Pydantic environment config
│   ├── database/db.py           # SQLAlchemy models & analytics queries
│   ├── embeddings/embedder.py   # SentenceTransformer & text chunking
│   ├── models/schemas.py        # Pydantic v2 schemas
│   ├── rag/pipeline.py          # LangChain claim extraction & synthesis
│   ├── scraping/extractor.py    # SSRF-hardened BeautifulSoup scraper
│   ├── services/                # Search & verification orchestration
│   ├── vectorstore/faiss_store.py # FAISS & ChromaDB integration
│   ├── tests/test_api.py        # Backend unit & integration tests
│   └── requirements.txt
├── frontend/                    # React + TypeScript + Vite + Tailwind
├── docs/                        # Architecture, API, RAG & SQL Schema docs
├── .env.example
└── README.md
```

---

## Local Setup & Running Instructions

### 1. Configure Environment Variables

From `truthlens-ai/`:

```bash
cp .env.example .env
```

Edit `.env` and set your LLM provider and API key (e.g., `LLM_PROVIDER=openai` and `OPENAI_API_KEY=...`, or `gemini` / `groq` / `openrouter` / `ollama`).
Web search defaults to `SEARCH_PROVIDER=duckduckgo` (no key required), or you can configure `TAVILY_API_KEY`, `SERPAPI_API_KEY`, or `NEWS_API_KEY`.

### 2. Backend Setup (FastAPI)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

### 3. Frontend Setup (React + Vite)

Open a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

---

## Documentation

- [System Architecture](docs/ARCHITECTURE.md)
- [RAG Pipeline Details](docs/RAG_PIPELINE.md)
- [REST API Reference](docs/API.md)
- [Database Schema](docs/SCHEMA.sql)

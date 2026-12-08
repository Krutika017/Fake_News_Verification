# TruthLens AI — System Architecture

```mermaid
flowchart LR
    User["User (React + TypeScript + Vite)"] -->|"POST /api/verify"| API["FastAPI REST Layer + Rate Limiter"]
    API -->|"1. Optional URL"| Scraper["SSRF-Safe BeautifulSoup Scraper"]
    API -->|"2. Extract Claims"| LLM1["LangChain LLM (Claim Parser)"]
    LLM1 -->|"3. Query Claims"| Search["Search Service (DDG / Tavily / SerpAPI / NewsAPI)"]
    Search -->|"4. Top Credible URLs"| Scraper
    Scraper -->|"5. Clean Text Chunks"| Embed["SentenceTransformers + LangChain Splitter"]
    Embed -->|"6. Dense Vectors"| VectorDB["FAISS / ChromaDB Vector Index"]
    VectorDB -->|"7. Top-K Evidence"| LLM2["LangChain LLM (Grounded Verdict Synthesizer)"]
    LLM2 -->|"8. Structured JSON Report"| DB[("SQLite / PostgreSQL")]
    DB -->|"History & Analytics"| API
```

## Component Breakdown

- **Frontend (`frontend/src/`)**: React 18, TypeScript, Tailwind CSS, Framer Motion, Lucide React, Recharts.
- **API Layer (`backend/api/routes.py`)**: FastAPI router with Pydantic validation, rate limiting, and explicit `MISSING_API_KEY` / `UNSAFE_URL` error contracts.
- **Verification Service (`backend/services/verification_service.py`)**: Coordinates async search, concurrent scraping, vector indexing, and persistence.
- **RAG & Embeddings (`backend/rag/`, `backend/embeddings/`, `backend/vectorstore/`)**: LangChain + SentenceTransformers + FAISS cosine similarity search.
- **Persistence (`backend/database/db.py`)**: SQLAlchemy ORM supporting SQLite in development and PostgreSQL in production.

# TruthLens AI — RAG Pipeline Documentation

## Pipeline Overview

TruthLens AI replaces brittle keyword classifiers with a 6-stage Retrieval-Augmented Generation (RAG) verification workflow:

1. **Input Ingestion & Optional URL Extraction**
   - Accepts headlines, full articles, social media posts, factual claims, or article URLs.
   - If a URL is supplied, `scraping/extractor.py` performs SSRF validation (blocking private/loopback/link-local IPs and non-HTTP schemes) before fetching HTML with `httpx` and extracting clean prose via `BeautifulSoup4`.

2. **Atomic Claim Extraction**
   - `rag/pipeline.py` uses the configured LangChain chat model to decompose long articles or noisy social posts into 1–5 concise, verifiable factual claims.

3. **Credible Web Research**
   - `services/search_service.py` queries DuckDuckGo (default keyless provider), Tavily, SerpAPI, or NewsAPI, running both broad claim queries and targeted searches across trusted news wires and fact-checkers (`Reuters`, `AP`, `BBC`, `The Hindu`, `PIB India`, `FactCheck.org`, `Snopes`, `Alt News`, `BOOM Live`).

4. **Full-Page Scraping & HTML Sanitization**
   - Top search hits are scraped concurrently, stripping `<script>`, `<style>`, `<nav>`, `<footer>`, `<aside>`, and advertisement blocks while preserving publication metadata (`article:published_time`, `datePublished`).

5. **Chunking, SentenceTransformer Embeddings & FAISS Retrieval**
   - Cleaned text is split into overlapping chunks via LangChain `RecursiveCharacterTextSplitter`.
   - `embeddings/embedder.py` computes normalized `all-MiniLM-L6-v2` embeddings.
   - `vectorstore/faiss_store.py` indexes chunks in a per-request FAISS `IndexFlatIP` index (or optional ChromaDB) and retrieves top-k semantically relevant passages.

6. **Grounded LLM Synthesis & Anti-Hallucination Guardrails**
   - Retrieved passages (with source name, domain, credibility score, publication date, and URL) are passed to the LLM.
   - Post-processing validates every cited URL against the retrieved chunk map so fabricated URLs are rejected.
   - If zero relevant chunks are retrieved, the system enforces an `UNVERIFIED` verdict with `evidence_strength = 0`.

# TruthLens AI — REST API Documentation

Base URL: `http://localhost:8000/api` (proxied via Vite at `/api` during frontend development).

## Endpoints

### 1. `GET /api/health`
Returns backend health, active LLM provider/model, search provider, vector store type, database type, and missing configuration keys if any.

### 2. `POST /api/verify`
Runs the full RAG verification pipeline and stores the resulting report.

**Request Body:**
```json
{
  "text": "India's Chandrayaan-3 spacecraft landed near the lunar south pole in August 2023.",
  "url": "https://example.com/optional-article",
  "input_type": "claim"
}
```
`input_type` values: `"headline" | "article" | "social_post" | "claim" | "url"`.

**Response (`200 OK`):**
Returns `VerificationReport` containing `id`, `original_claim`, `extracted_claims`, `verdict` (`TRUE | FALSE | MISLEADING | PARTIALLY TRUE | UNVERIFIED`), `model_confidence`, `evidence_strength`, `evidence_strength_label`, `ai_explanation`, `verdict_reasoning`, `uncertainty_notes`, `supporting_evidence`, `contradicting_evidence`, `neutral_evidence`, `comparison`, `sources_consulted`, `verified_at`, `processing_time_ms`, and `chunks_indexed`.

**Error Codes:**
- `503 MISSING_API_KEY`: LLM API key not configured in `.env`.
- `400 UNSAFE_URL`: Submitted URL failed SSRF validation.
- `429 RATE_LIMITED`: Per-IP sliding window limit exceeded.

### 3. `POST /api/extract-claims`
Extracts 1–5 atomic factual claims from submitted text and/or URL without running full web verification.

### 4. `POST /api/search-evidence`
Searches credible online news and fact-checking sources for a query and returns ranked `SourceReference` objects.

### 5. `GET /api/history`
Lists persisted verification summaries.
Query parameters: `search` (substring filter), `verdict` (`TRUE | FALSE | MISLEADING | PARTIALLY TRUE | UNVERIFIED`), `limit` (1–200).

### 6. `GET /api/history/{id}`
Returns the complete `VerificationReport` for a previously verified claim.

### 7. `GET /api/analytics`
Returns aggregated KPI counts (`total_verified`, `verdict_counts`), average confidence vs. evidence strength, daily verification trends, and top consulted domains.

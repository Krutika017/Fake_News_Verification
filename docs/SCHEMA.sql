-- =============================================================================
-- TruthLens AI Database Schema (SQLite / PostgreSQL compatible)
-- =============================================================================

CREATE TABLE IF NOT EXISTS verifications (
    id VARCHAR(64) PRIMARY KEY,
    original_claim TEXT NOT NULL,
    input_type VARCHAR(32) NOT NULL DEFAULT 'claim',
    submitted_url TEXT NULL,
    extracted_claims_json TEXT NOT NULL DEFAULT '[]',
    verdict VARCHAR(32) NOT NULL,
    model_confidence INTEGER NOT NULL DEFAULT 0,
    evidence_strength INTEGER NOT NULL DEFAULT 0,
    evidence_strength_label VARCHAR(32) NOT NULL DEFAULT 'Insufficient',
    ai_explanation TEXT NOT NULL,
    verdict_reasoning TEXT NOT NULL,
    uncertainty_notes TEXT NULL,
    supporting_evidence_json TEXT NOT NULL DEFAULT '[]',
    contradicting_evidence_json TEXT NOT NULL DEFAULT '[]',
    neutral_evidence_json TEXT NOT NULL DEFAULT '[]',
    comparison_json TEXT NOT NULL DEFAULT '{}',
    sources_consulted_json TEXT NOT NULL DEFAULT '[]',
    verified_at TIMESTAMP WITH TIME ZONE NOT NULL,
    processing_time_ms INTEGER NOT NULL DEFAULT 0,
    chunks_indexed INTEGER NOT NULL DEFAULT 0,
    llm_model VARCHAR(128) NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_verifications_verdict ON verifications (verdict);
CREATE INDEX IF NOT EXISTS idx_verifications_verified_at ON verifications (verified_at DESC);

"""Pydantic request and response schemas for TruthLens AI."""

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator

VerdictType = Literal["TRUE", "FALSE", "MISLEADING", "PARTIALLY TRUE", "UNVERIFIED"]
InputType = Literal["headline", "article", "social_post", "claim", "url"]
StanceType = Literal["supporting", "contradicting", "neutral"]
EvidenceStrengthLabel = Literal["Strong", "Moderate", "Weak", "Insufficient"]


class VerifyRequest(BaseModel):
    text: str = Field(default="", max_length=12000)
    url: Optional[str] = Field(default=None, max_length=2048)
    input_type: InputType = Field(default="claim")

    @field_validator("text")
    @classmethod
    def strip_text(cls, v: str) -> str:
        return v.strip()

    @field_validator("url")
    @classmethod
    def clean_url(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        cleaned = v.strip()
        return cleaned if cleaned else None


class ExtractClaimsRequest(BaseModel):
    text: str = Field(default="", max_length=12000)
    url: Optional[str] = Field(default=None, max_length=2048)


class ExtractClaimsResponse(BaseModel):
    claims: List[str]
    source_title: Optional[str] = None
    extracted_text_preview: Optional[str] = None


class SearchEvidenceRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=500)
    max_results: int = Field(default=8, ge=1, le=20)


class SourceReference(BaseModel):
    title: str
    source_name: str
    domain: str
    url: str
    publication_date: Optional[str] = None
    credibility_score: int = Field(ge=0, le=100)
    credibility_tier: str
    relevance_score: float = Field(ge=0.0, le=1.0)
    snippet: Optional[str] = None


class SearchEvidenceResponse(BaseModel):
    query: str
    sources: List[SourceReference]
    total_found: int


class EvidenceItem(BaseModel):
    id: str
    claim_addressed: Optional[str] = None
    excerpt: str
    stance: StanceType
    source_name: str
    source_domain: str
    source_url: str
    publication_date: Optional[str] = None
    credibility_score: int = Field(ge=0, le=100)
    credibility_tier: str
    relevance_score: float = Field(ge=0.0, le=1.0)
    is_outdated: bool = False


class SourceComparison(BaseModel):
    similarities: List[str] = Field(default_factory=list)
    differences: List[str] = Field(default_factory=list)
    consensus_summary: str
    temporal_notes: Optional[str] = None


class VerificationReport(BaseModel):
    id: str
    original_claim: str
    input_type: InputType
    submitted_url: Optional[str] = None
    extracted_claims: List[str]
    verdict: VerdictType
    model_confidence: int = Field(ge=0, le=100)
    evidence_strength: int = Field(ge=0, le=100)
    evidence_strength_label: EvidenceStrengthLabel
    ai_explanation: str
    verdict_reasoning: str
    uncertainty_notes: Optional[str] = None
    supporting_evidence: List[EvidenceItem] = Field(default_factory=list)
    contradicting_evidence: List[EvidenceItem] = Field(default_factory=list)
    neutral_evidence: List[EvidenceItem] = Field(default_factory=list)
    comparison: SourceComparison
    sources_consulted: List[SourceReference] = Field(default_factory=list)
    verified_at: str
    processing_time_ms: int
    chunks_indexed: int
    llm_model: str


class HistorySummary(BaseModel):
    id: str
    original_claim: str
    input_type: InputType
    verdict: VerdictType
    model_confidence: int
    evidence_strength: int
    evidence_summary: str
    source_count: int
    source_names: List[str]
    verified_at: str


class HistoryListResponse(BaseModel):
    items: List[HistorySummary]
    total: int


class TrendPoint(BaseModel):
    date: str
    total: int
    true_count: int
    false_count: int
    misleading_count: int
    partially_true_count: int
    unverified_count: int


class TopSourceMetric(BaseModel):
    domain: str
    name: str
    count: int
    avg_credibility: float


class AnalyticsData(BaseModel):
    total_verified: int
    verdict_counts: Dict[str, int]
    avg_model_confidence: float
    avg_evidence_strength: float
    trends: List[TrendPoint]
    top_sources: List[TopSourceMetric]


class HealthStatus(BaseModel):
    status: str
    llm_configured: bool
    llm_provider: str
    llm_model: str
    search_provider: str
    vector_store: str
    embedding_model: str
    database_type: str
    missing_config: List[str]
    setup_instructions: Optional[str] = None

"""LangChain RAG pipeline for claim extraction and evidence-grounded verification."""

import json
import re
from datetime import datetime, timezone
from typing import Dict, List, Optional
import uuid

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from config.settings import get_settings
from models.schemas import (
    EvidenceItem,
    EvidenceStrengthLabel,
    SourceComparison,
    VerdictType,
)
from vectorstore.faiss_store import EvidenceChunk


class MissingLLMConfigError(RuntimeError):
    """Raised when the configured LLM provider is missing an API key."""


class ExtractedClaimsLLM(BaseModel):
    claims: List[str] = Field(description="1 to 5 concise, atomic, verifiable factual claims.")


class LLMEvidenceEntry(BaseModel):
    claim_addressed: Optional[str] = None
    excerpt: str
    stance: str  # supporting | contradicting | neutral
    source_name: str
    source_url: str
    publication_date: Optional[str] = None
    is_outdated: bool = False


class LLMVerificationOutput(BaseModel):
    verdict: VerdictType
    model_confidence: int = Field(ge=0, le=100)
    evidence_strength: int = Field(ge=0, le=100)
    evidence_strength_label: EvidenceStrengthLabel
    ai_explanation: str
    verdict_reasoning: str
    uncertainty_notes: Optional[str] = None
    supporting_evidence: List[LLMEvidenceEntry] = Field(default_factory=list)
    contradicting_evidence: List[LLMEvidenceEntry] = Field(default_factory=list)
    neutral_evidence: List[LLMEvidenceEntry] = Field(default_factory=list)
    similarities: List[str] = Field(default_factory=list)
    differences: List[str] = Field(default_factory=list)
    consensus_summary: str
    temporal_notes: Optional[str] = None


def build_llm():
    """Instantiate the configured LangChain chat model."""
    settings = get_settings()
    missing = settings.get_missing_llm_keys()
    if missing:
        raise MissingLLMConfigError(
            f"Missing configuration for {settings.llm_provider}: {', '.join(missing)}"
        )

    provider = settings.llm_provider.strip().lower()
    temperature = settings.llm_temperature

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        kwargs = {
            "model": settings.llm_model,
            "api_key": settings.openai_api_key.strip(),
            "temperature": temperature,
        }
        if settings.llm_base_url.strip():
            kwargs["base_url"] = settings.llm_base_url.strip()
        return ChatOpenAI(**kwargs)

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.llm_model or "gemini-2.0-flash",
            google_api_key=settings.gemini_api_key.strip(),
            temperature=temperature,
        )

    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=settings.llm_model or "llama-3.3-70b-versatile",
            api_key=settings.groq_api_key.strip(),
            temperature=temperature,
        )

    if provider == "openrouter":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.llm_model,
            api_key=settings.openrouter_api_key.strip(),
            base_url=settings.llm_base_url.strip() or "https://openrouter.ai/api/v1",
            temperature=temperature,
        )

    if provider == "ollama":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.llm_model or "llama3.1",
            api_key="ollama",
            base_url=settings.llm_base_url.strip() or "http://localhost:11434/v1",
            temperature=temperature,
        )

    raise MissingLLMConfigError(f"Unsupported LLM_PROVIDER: {provider}")


def _extract_json_block(raw: str) -> dict:
    """Parse JSON from raw LLM text, handling markdown code fences gracefully."""
    text = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence_match:
        text = fence_match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]
    return json.loads(text)


async def extract_factual_claims(text: str) -> List[str]:
    """Use the LLM to extract 1-5 verifiable factual claims from input text."""
    llm = build_llm()
    system = SystemMessage(
        content=(
            "You are an expert fact-checking analyst. Extract 1 to 5 concise, atomic, "
            "verifiable factual claims from the submitted text. Ignore pure opinion or rhetoric. "
            "Return ONLY valid JSON: {\"claims\": [\"...\"]}."
        )
    )
    human = HumanMessage(content=f"Submitted text:\n{text[:6000]}")

    response = await llm.ainvoke([system, human])
    content = response.content if isinstance(response.content, str) else str(response.content)
    try:
        data = _extract_json_block(content)
        parsed = ExtractedClaimsLLM(**data)
        claims = [c.strip() for c in parsed.claims if c.strip()][:5]
        if claims:
            return claims
    except Exception:
        pass

    # Fallback: clean sentence split if LLM returned plain text
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if len(s.strip()) > 15]
    return sentences[:3] if sentences else [text.strip()[:300]]


async def synthesize_verification_report(
    original_claim: str,
    extracted_claims: List[str],
    retrieved_chunks: List[EvidenceChunk],
) -> tuple[LLMVerificationOutput, List[EvidenceItem], List[EvidenceItem], List[EvidenceItem], SourceComparison]:
    """Run grounded LLM reasoning over FAISS-retrieved chunks with strict anti-hallucination rules."""
    settings = get_settings()
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    # Guardrail: If no external chunks were retrieved, do not ask LLM to guess
    if not retrieved_chunks:
        fallback = LLMVerificationOutput(
            verdict="UNVERIFIED",
            model_confidence=25,
            evidence_strength=0,
            evidence_strength_label="Insufficient",
            ai_explanation=(
                "No reliable external web evidence could be retrieved for this claim at the time of checking. "
                "Per TruthLens verification policy, lack of retrieved evidence never results in a FALSE classification."
            ),
            verdict_reasoning=(
                "Assigned UNVERIFIED because the automated web research step returned zero accessible "
                "evidence passages to corroborate or refute the claim."
            ),
            uncertainty_notes="Search providers or target websites did not return extractable evidence.",
            similarities=[],
            differences=[],
            consensus_summary="Insufficient retrieved evidence to establish source consensus.",
            temporal_notes=f"Verification attempted on {today_str}.",
        )
        comp = SourceComparison(
            similarities=[],
            differences=[],
            consensus_summary=fallback.consensus_summary,
            temporal_notes=fallback.temporal_notes,
        )
        return fallback, [], [], [], comp

    llm = build_llm()

    # Build indexed evidence context & lookup table for strict URL verification
    url_lookup: Dict[str, EvidenceChunk] = {}
    context_blocks: List[str] = []
    for idx, chunk in enumerate(retrieved_chunks, start=1):
        url_lookup[chunk.source_url] = chunk
        context_blocks.append(
            f"[EVIDENCE {idx}]\n"
            f"Source Name: {chunk.source_name}\n"
            f"Domain: {chunk.source_domain}\n"
            f"Credibility: {chunk.credibility_score}/100 ({chunk.credibility_tier})\n"
            f"Publication Date: {chunk.publication_date or 'Unknown'}\n"
            f"Semantic Relevance: {chunk.relevance_score}\n"
            f"URL: {chunk.source_url}\n"
            f"Excerpt: {chunk.text}\n"
        )

    evidence_context = "\n---\n".join(context_blocks)

    system_prompt = f"""You are TruthLens AI, an impartial senior investigative fact-checker.
Current UTC Date: {today_str}

MANDATORY VERIFICATION RULES:
1. Base your analysis STRICTLY on the provided [EVIDENCE] passages below.
2. NEVER fabricate URLs, source names, quotes, statistics, or dates. Every source_url MUST match one of the exact URLs provided in [EVIDENCE].
3. NEVER classify a claim as FALSE simply because evidence is missing. If retrieved evidence is insufficient, ambiguous, or off-topic, return "UNVERIFIED".
4. Evaluate source credibility, publication date, outdated context, and cross-source corroboration. Do not assume any single source is infallible.
5. Clearly distinguish:
   - model_confidence (0-100): How confident you are in your verdict assignment given the context.
   - evidence_strength (0-100): Objective strength, corroboration breadth, and credibility of the retrieved evidence itself.
6. Allowed verdict values ONLY:
   - "TRUE": Supported by reliable, corroborating evidence.
   - "FALSE": Directly contradicted by reliable evidence.
   - "MISLEADING": Contains factually true elements presented in a deceptive, distorted, or out-of-context way.
   - "PARTIALLY TRUE": Some key aspects are supported while others are inaccurate or unsubstantiated.
   - "UNVERIFIED": Insufficient reliable evidence to reach a conclusion.
7. Allowed evidence_strength_label values ONLY: "Strong", "Moderate", "Weak", "Insufficient".

Return ONLY a valid JSON object matching this exact schema:
{{
  "verdict": "TRUE | FALSE | MISLEADING | PARTIALLY TRUE | UNVERIFIED",
  "model_confidence": 0-100,
  "evidence_strength": 0-100,
  "evidence_strength_label": "Strong | Moderate | Weak | Insufficient",
  "ai_explanation": "Clear, objective summary comparing the claim against retrieved evidence.",
  "verdict_reasoning": "Explicit explanation of why this exact verdict was assigned.",
  "uncertainty_notes": "Any gaps, missing dates, or ambiguities (or null).",
  "supporting_evidence": [
    {{
      "claim_addressed": "Specific claim text",
      "excerpt": "Verbatim or tightly faithful quote/summary from the evidence",
      "stance": "supporting",
      "source_name": "Exact Source Name",
      "source_url": "Exact URL from [EVIDENCE]",
      "publication_date": "Date or null",
      "is_outdated": false
    }}
  ],
  "contradicting_evidence": [...],
  "neutral_evidence": [...],
  "similarities": ["Point agreed across sources"],
  "differences": ["Discrepancy or nuance between sources"],
  "consensus_summary": "1-3 sentence synthesis of how sources align or diverge.",
  "temporal_notes": "Notes about publication dates or whether old news is recirculated (or null)."
}}"""

    human_prompt = (
        f"ORIGINAL CLAIM:\n{original_claim}\n\n"
        f"EXTRACTED ATOMIC CLAIMS:\n"
        + "\n".join(f"- {c}" for c in extracted_claims)
        + f"\n\nRETRIEVED EVIDENCE PASSAGES:\n{evidence_context}"
    )

    response = await llm.ainvoke([SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)])
    raw_content = response.content if isinstance(response.content, str) else str(response.content)
    parsed_dict = _extract_json_block(raw_content)
    llm_out = LLMVerificationOutput(**parsed_dict)

    # Post-processing guardrail: ensure every cited URL exists in retrieved chunks
    def _validate_entries(entries: List[LLMEvidenceEntry], forced_stance: str) -> List[EvidenceItem]:
        validated: List[EvidenceItem] = []
        for entry in entries:
            matched_chunk = url_lookup.get(entry.source_url.strip())
            if not matched_chunk:
                # Try domain fallback match if LLM slightly altered query params
                for u, ch in url_lookup.items():
                    if entry.source_url.strip() in u or u in entry.source_url.strip():
                        matched_chunk = ch
                        break
            if not matched_chunk:
                # Reject ungrounded/hallucinated URLs strictly
                continue

            validated.append(
                EvidenceItem(
                    id=f"ev_{uuid.uuid4().hex[:10]}",
                    claim_addressed=entry.claim_addressed,
                    excerpt=entry.excerpt,
                    stance=forced_stance,  # type: ignore[arg-type]
                    source_name=matched_chunk.source_name,
                    source_domain=matched_chunk.source_domain,
                    source_url=matched_chunk.source_url,
                    publication_date=entry.publication_date or matched_chunk.publication_date,
                    credibility_score=matched_chunk.credibility_score,
                    credibility_tier=matched_chunk.credibility_tier,
                    relevance_score=matched_chunk.relevance_score,
                    is_outdated=entry.is_outdated,
                )
            )
        return validated

    supporting = _validate_entries(llm_out.supporting_evidence, "supporting")
    contradicting = _validate_entries(llm_out.contradicting_evidence, "contradicting")
    neutral = _validate_entries(llm_out.neutral_evidence, "neutral")

    comparison = SourceComparison(
        similarities=llm_out.similarities,
        differences=llm_out.differences,
        consensus_summary=llm_out.consensus_summary,
        temporal_notes=llm_out.temporal_notes,
    )

    return llm_out, supporting, contradicting, neutral, comparison

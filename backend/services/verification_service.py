"""Verification orchestration service combining extraction, search, RAG, and persistence."""

import asyncio
from datetime import datetime, timezone
import time
from typing import Dict, List, Optional
import uuid

from config.settings import get_settings
from database.db import save_verification
from embeddings.embedder import chunk_text
from models.schemas import (
    ExtractClaimsResponse,
    SearchEvidenceResponse,
    SourceReference,
    VerificationReport,
    VerifyRequest,
)
from rag.pipeline import extract_factual_claims, synthesize_verification_report
from scraping.extractor import ExtractedArticle, UnsafeURLError, fetch_and_extract_article
from services.search_service import evaluate_source_credibility, search_credible_sources
from vectorstore.faiss_store import EvidenceChunk, create_evidence_store


async def extract_claims_workflow(text: str, url: Optional[str]) -> ExtractClaimsResponse:
    """Extract verifiable claims from submitted text and/or an article URL."""
    combined_text = text.strip()
    source_title: Optional[str] = None
    preview: Optional[str] = None

    if url:
        article = await fetch_and_extract_article(url)
        if article:
            source_title = article.title
            preview = article.text[:500]
            if combined_text:
                combined_text = f"{combined_text}\n\nArticle Title: {article.title}\n{article.text[:4000]}"
            else:
                combined_text = f"Article Title: {article.title}\n{article.text[:4500]}"

    if not combined_text:
        raise ValueError("Unable to extract text from the provided input or URL.")

    claims = await extract_factual_claims(combined_text)
    return ExtractClaimsResponse(
        claims=claims,
        source_title=source_title,
        extracted_text_preview=preview,
    )


async def search_evidence_workflow(query: str, max_results: int = 8) -> SearchEvidenceResponse:
    """Search credible sources for a query without LLM synthesis."""
    hits = await search_credible_sources(query, max_results=max_results)
    sources = [
        SourceReference(
            title=h.title,
            source_name=h.source_name,
            domain=h.domain,
            url=h.url,
            publication_date=h.publication_date,
            credibility_score=h.credibility_score,
            credibility_tier=h.credibility_tier,
            relevance_score=round(min(1.0, h.credibility_score / 100.0), 3),
            snippet=h.snippet[:280] if h.snippet else None,
        )
        for h in hits
    ]
    return SearchEvidenceResponse(query=query, sources=sources, total_found=len(sources))


async def verify_news_workflow(payload: VerifyRequest) -> VerificationReport:
    """Execute the full end-to-end RAG verification pipeline and persist the report."""
    started = time.perf_counter()
    settings = get_settings()

    # 1. Gather initial claim text (and extract supplied URL if any)
    submitted_text = payload.text.strip()
    submitted_article: Optional[ExtractedArticle] = None
    if payload.url:
        try:
            submitted_article = await fetch_and_extract_article(payload.url)
        except UnsafeURLError:
            raise
        except Exception:
            submitted_article = None

    analysis_input = submitted_text
    if submitted_article:
        article_summary = f"Article Title: {submitted_article.title}\n{submitted_article.text[:4000]}"
        analysis_input = f"{submitted_text}\n\n{article_summary}" if submitted_text else article_summary

    if not analysis_input:
        raise ValueError(
            "No text could be extracted from the submitted input or URL. "
            "Please paste the claim or article text directly."
        )

    original_display_claim = submitted_text or (submitted_article.title if submitted_article else payload.url or "")

    # 2. Extract atomic factual claims using LLM
    extracted_claims = await extract_factual_claims(analysis_input)

    # 3. Search web across credible news & fact-checking sources
    search_queries = extracted_claims[:2] if extracted_claims else [original_display_claim[:200]]
    search_tasks = [search_credible_sources(q, max_results=settings.max_search_results) for q in search_queries]
    search_batches = await asyncio.gather(*search_tasks, return_exceptions=True)

    hits_by_url: Dict[str, dict] = {}
    for batch in search_batches:
        if isinstance(batch, Exception):
            continue
        for hit in batch:
            # Skip scraping the exact URL the user submitted as the suspect article if we want independent verification,
            # though we still keep search hits from other sources
            if hit.url not in hits_by_url:
                hits_by_url[hit.url] = {
                    "title": hit.title,
                    "url": hit.url,
                    "snippet": hit.snippet,
                    "domain": hit.domain,
                    "source_name": hit.source_name,
                    "credibility_score": hit.credibility_score,
                    "credibility_tier": hit.credibility_tier,
                    "publication_date": hit.publication_date,
                }

    # Sort top hits by credibility score and scrape concurrently (up to 8 pages)
    top_hits = sorted(hits_by_url.values(), key=lambda x: x["credibility_score"], reverse=True)[:8]

    async def _safe_scrape(hit_meta: dict) -> tuple[dict, Optional[ExtractedArticle]]:
        try:
            art = await fetch_and_extract_article(hit_meta["url"])
            return hit_meta, art
        except Exception:
            return hit_meta, None

    scraped_results = await asyncio.gather(*[_safe_scrape(h) for h in top_hits])

    # 4. Chunk articles, embed with SentenceTransformers, and index in FAISS / ChromaDB
    vector_store = create_evidence_store()
    all_chunks: List[EvidenceChunk] = []
    consulted_sources: List[SourceReference] = []

    for hit_meta, article in scraped_results:
        body_text = article.text if article and len(article.text) > 100 else hit_meta.get("snippet", "")
        if not body_text or len(body_text.strip()) < 40:
            continue

        pub_date = (article.publication_date if article else None) or hit_meta.get("publication_date")
        title = (article.title if article else None) or hit_meta["title"]
        domain, source_name, cred_score, cred_tier = evaluate_source_credibility(hit_meta["url"])

        text_chunks = chunk_text(body_text)
        if not text_chunks:
            text_chunks = [body_text[: settings.chunk_size]]

        for ch in text_chunks[:10]:  # cap chunks per source to maintain diversity
            all_chunks.append(
                EvidenceChunk(
                    text=ch,
                    title=title,
                    source_name=source_name,
                    source_domain=domain,
                    source_url=hit_meta["url"],
                    publication_date=pub_date,
                    credibility_score=cred_score,
                    credibility_tier=cred_tier,
                )
            )

        consulted_sources.append(
            SourceReference(
                title=title,
                source_name=source_name,
                domain=domain,
                url=hit_meta["url"],
                publication_date=pub_date,
                credibility_score=cred_score,
                credibility_tier=cred_tier,
                relevance_score=0.0,
                snippet=(body_text[:240] + "...") if len(body_text) > 240 else body_text,
            )
        )

    chunks_indexed = vector_store.add_chunks(all_chunks)

    # 5. Retrieve top-k semantically relevant chunks per claim
    retrieved_map: Dict[str, EvidenceChunk] = {}
    retrieval_queries = [original_display_claim[:400]] + extracted_claims[:3]
    for rq in retrieval_queries:
        top_chunks = vector_store.similarity_search(rq, top_k=settings.top_k_chunks)
        for ch in top_chunks:
            key = f"{ch.source_url}::{ch.text[:80]}"
            if key not in retrieved_map or ch.relevance_score > retrieved_map[key].relevance_score:
                retrieved_map[key] = ch

    # Rank combined chunks by semantic relevance + slight credibility boost
    ranked_chunks = sorted(
        retrieved_map.values(),
        key=lambda c: (c.relevance_score * 0.78) + ((c.credibility_score / 100.0) * 0.22),
        reverse=True,
    )[: settings.top_k_chunks + 2]

    # Update source relevance scores based on highest matching chunk
    url_max_rel: Dict[str, float] = {}
    for ch in ranked_chunks:
        url_max_rel[ch.source_url] = max(url_max_rel.get(ch.source_url, 0.0), ch.relevance_score)
    for src in consulted_sources:
        src.relevance_score = round(url_max_rel.get(src.url, 0.35), 3)
    consulted_sources.sort(key=lambda s: (s.relevance_score * 0.6 + (s.credibility_score / 100.0) * 0.4), reverse=True)

    # 6. LLM grounded synthesis
    llm_out, supporting, contradicting, neutral, comparison = await synthesize_verification_report(
        original_claim=original_display_claim,
        extracted_claims=extracted_claims,
        retrieved_chunks=ranked_chunks,
    )

    elapsed_ms = int((time.perf_counter() - started) * 1000)
    report = VerificationReport(
        id=uuid.uuid4().hex[:16],
        original_claim=original_display_claim,
        input_type=payload.input_type,
        submitted_url=payload.url,
        extracted_claims=extracted_claims,
        verdict=llm_out.verdict,
        model_confidence=llm_out.model_confidence,
        evidence_strength=llm_out.evidence_strength,
        evidence_strength_label=llm_out.evidence_strength_label,
        ai_explanation=llm_out.ai_explanation,
        verdict_reasoning=llm_out.verdict_reasoning,
        uncertainty_notes=llm_out.uncertainty_notes,
        supporting_evidence=supporting,
        contradicting_evidence=contradicting,
        neutral_evidence=neutral,
        comparison=comparison,
        sources_consulted=consulted_sources,
        verified_at=datetime.now(timezone.utc).isoformat(),
        processing_time_ms=elapsed_ms,
        chunks_indexed=chunks_indexed,
        llm_model=f"{settings.llm_provider}:{settings.llm_model}",
    )

    save_verification(report)
    return report

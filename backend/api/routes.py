"""FastAPI REST endpoints with rate limiting and structured error handling."""

from collections import defaultdict, deque
import time
from typing import Deque, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from config.settings import get_settings
from database.db import compute_analytics, get_verification_by_id, list_verifications
from models.schemas import (
    AnalyticsData,
    ExtractClaimsRequest,
    ExtractClaimsResponse,
    HealthStatus,
    HistoryListResponse,
    SearchEvidenceRequest,
    SearchEvidenceResponse,
    VerificationReport,
    VerifyRequest,
)
from rag.pipeline import MissingLLMConfigError
from scraping.extractor import UnsafeURLError
from services.verification_service import (
    extract_claims_workflow,
    search_evidence_workflow,
    verify_news_workflow,
)

router = APIRouter(prefix="/api", tags=["TruthLens Verification API"])

# Simple in-memory sliding window rate limiter per client IP
_rate_buckets: Dict[str, Deque[float]] = defaultdict(deque)


def check_rate_limit(request: Request) -> None:
    settings = get_settings()
    limit = settings.rate_limit_per_minute
    if limit <= 0:
        return

    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    bucket = _rate_buckets[client_ip]
    while bucket and now - bucket[0] > 60.0:
        bucket.popleft()

    if len(bucket) >= limit:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={
                "code": "RATE_LIMITED",
                "message": f"Rate limit exceeded ({limit} requests/minute). Please retry shortly.",
            },
        )
    bucket.append(now)


def _raise_missing_key(exc: MissingLLMConfigError) -> None:
    settings = get_settings()
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail={
            "code": "MISSING_API_KEY",
            "message": str(exc),
            "missing_keys": settings.get_missing_llm_keys(),
            "setup_instructions": settings.get_setup_instructions(),
        },
    )


@router.get("/health", response_model=HealthStatus)
async def health_check() -> HealthStatus:
    settings = get_settings()
    missing = settings.get_missing_llm_keys()
    configured = len(missing) == 0
    db_type = "PostgreSQL" if "postgres" in settings.database_url.lower() else "SQLite"

    return HealthStatus(
        status="ok" if configured else "degraded",
        llm_configured=configured,
        llm_provider=settings.llm_provider,
        llm_model=settings.llm_model,
        search_provider=settings.search_provider,
        vector_store=settings.vector_store,
        embedding_model=settings.embedding_model,
        database_type=db_type,
        missing_config=missing,
        setup_instructions=None if configured else settings.get_setup_instructions(),
    )


@router.post("/verify", response_model=VerificationReport, dependencies=[Depends(check_rate_limit)])
async def verify_news(payload: VerifyRequest) -> VerificationReport:
    if not payload.text and not payload.url:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"code": "EMPTY_INPUT", "message": "Provide news text or an article URL to verify."},
        )

    try:
        return await verify_news_workflow(payload)
    except MissingLLMConfigError as exc:
        _raise_missing_key(exc)
    except UnsafeURLError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "UNSAFE_URL", "message": str(exc)},
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "INVALID_INPUT", "message": str(exc)},
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"code": "VERIFICATION_FAILED", "message": f"Verification pipeline error: {exc}"},
        )


@router.post("/extract-claims", response_model=ExtractClaimsResponse, dependencies=[Depends(check_rate_limit)])
async def extract_claims(payload: ExtractClaimsRequest) -> ExtractClaimsResponse:
    if not payload.text.strip() and not (payload.url and payload.url.strip()):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"code": "EMPTY_INPUT", "message": "Provide text or a URL to extract claims."},
        )

    try:
        return await extract_claims_workflow(payload.text, payload.url)
    except MissingLLMConfigError as exc:
        _raise_missing_key(exc)
    except UnsafeURLError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "UNSAFE_URL", "message": str(exc)},
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "INVALID_INPUT", "message": str(exc)},
        )


@router.post("/search-evidence", response_model=SearchEvidenceResponse, dependencies=[Depends(check_rate_limit)])
async def search_evidence(payload: SearchEvidenceRequest) -> SearchEvidenceResponse:
    try:
        return await search_evidence_workflow(payload.query, payload.max_results)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={"code": "SEARCH_ERROR", "message": f"Evidence search failed: {exc}"},
        )


@router.get("/history", response_model=HistoryListResponse)
async def get_history(
    search: Optional[str] = Query(default=None, max_length=200),
    verdict: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
) -> HistoryListResponse:
    return list_verifications(search=search, verdict=verdict, limit=limit)


@router.get("/history/{report_id}", response_model=VerificationReport)
async def get_history_detail(report_id: str) -> VerificationReport:
    report = get_verification_by_id(report_id)
    if not report:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "NOT_FOUND", "message": f"Verification report '{report_id}' not found."},
        )
    return report


@router.get("/analytics", response_model=AnalyticsData)
async def get_analytics() -> AnalyticsData:
    return compute_analytics()

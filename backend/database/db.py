"""SQLAlchemy database connection, ORM model, and verification repository."""

import json
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import Column, DateTime, Integer, String, Text, create_engine, desc
from sqlalchemy.orm import declarative_base, sessionmaker

from config.settings import get_settings
from models.schemas import (
    AnalyticsData,
    EvidenceItem,
    HistoryListResponse,
    HistorySummary,
    SourceComparison,
    SourceReference,
    TopSourceMetric,
    TrendPoint,
    VerificationReport,
)

Base = declarative_base()


class VerificationRecord(Base):
    """Persisted verification report record."""

    __tablename__ = "verifications"

    id = Column(String(64), primary_key=True, index=True)
    original_claim = Column(Text, nullable=False)
    input_type = Column(String(32), nullable=False, default="claim")
    submitted_url = Column(Text, nullable=True)
    extracted_claims_json = Column(Text, nullable=False, default="[]")
    verdict = Column(String(32), nullable=False, index=True)
    model_confidence = Column(Integer, nullable=False, default=0)
    evidence_strength = Column(Integer, nullable=False, default=0)
    evidence_strength_label = Column(String(32), nullable=False, default="Insufficient")
    ai_explanation = Column(Text, nullable=False)
    verdict_reasoning = Column(Text, nullable=False)
    uncertainty_notes = Column(Text, nullable=True)
    supporting_evidence_json = Column(Text, nullable=False, default="[]")
    contradicting_evidence_json = Column(Text, nullable=False, default="[]")
    neutral_evidence_json = Column(Text, nullable=False, default="[]")
    comparison_json = Column(Text, nullable=False, default="{}")
    sources_consulted_json = Column(Text, nullable=False, default="[]")
    verified_at = Column(DateTime(timezone=True), nullable=False, index=True)
    processing_time_ms = Column(Integer, nullable=False, default=0)
    chunks_indexed = Column(Integer, nullable=False, default=0)
    llm_model = Column(String(128), nullable=False, default="")


_engine = None
_SessionLocal = None


def get_engine():
    global _engine
    if _engine is None:
        settings = get_settings()
        connect_args = {}
        if settings.database_url.startswith("sqlite"):
            connect_args = {"check_same_thread": False}
        _engine = create_engine(settings.database_url, connect_args=connect_args, future=True)
    return _engine


def get_session_factory():
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=get_engine())
    return _SessionLocal


def init_db() -> None:
    """Create database tables if they do not exist."""
    Base.metadata.create_all(bind=get_engine())


def _to_report(row: VerificationRecord) -> VerificationReport:
    verified_dt = row.verified_at
    if verified_dt.tzinfo is None:
        verified_dt = verified_dt.replace(tzinfo=timezone.utc)

    return VerificationReport(
        id=row.id,
        original_claim=row.original_claim,
        input_type=row.input_type,  # type: ignore[arg-type]
        submitted_url=row.submitted_url,
        extracted_claims=json.loads(row.extracted_claims_json or "[]"),
        verdict=row.verdict,  # type: ignore[arg-type]
        model_confidence=row.model_confidence,
        evidence_strength=row.evidence_strength,
        evidence_strength_label=row.evidence_strength_label,  # type: ignore[arg-type]
        ai_explanation=row.ai_explanation,
        verdict_reasoning=row.verdict_reasoning,
        uncertainty_notes=row.uncertainty_notes,
        supporting_evidence=[
            EvidenceItem(**e) for e in json.loads(row.supporting_evidence_json or "[]")
        ],
        contradicting_evidence=[
            EvidenceItem(**e) for e in json.loads(row.contradicting_evidence_json or "[]")
        ],
        neutral_evidence=[
            EvidenceItem(**e) for e in json.loads(row.neutral_evidence_json or "[]")
        ],
        comparison=SourceComparison(**json.loads(row.comparison_json or "{}")),
        sources_consulted=[
            SourceReference(**s) for s in json.loads(row.sources_consulted_json or "[]")
        ],
        verified_at=verified_dt.isoformat(),
        processing_time_ms=row.processing_time_ms,
        chunks_indexed=row.chunks_indexed,
        llm_model=row.llm_model,
    )


def save_verification(report: VerificationReport) -> None:
    """Persist a completed VerificationReport."""
    Session = get_session_factory()
    verified_dt = datetime.fromisoformat(report.verified_at.replace("Z", "+00:00"))
    with Session() as db:
        record = VerificationRecord(
            id=report.id,
            original_claim=report.original_claim,
            input_type=report.input_type,
            submitted_url=report.submitted_url,
            extracted_claims_json=json.dumps(report.extracted_claims),
            verdict=report.verdict,
            model_confidence=report.model_confidence,
            evidence_strength=report.evidence_strength,
            evidence_strength_label=report.evidence_strength_label,
            ai_explanation=report.ai_explanation,
            verdict_reasoning=report.verdict_reasoning,
            uncertainty_notes=report.uncertainty_notes,
            supporting_evidence_json=json.dumps([e.model_dump() for e in report.supporting_evidence]),
            contradicting_evidence_json=json.dumps([e.model_dump() for e in report.contradicting_evidence]),
            neutral_evidence_json=json.dumps([e.model_dump() for e in report.neutral_evidence]),
            comparison_json=json.dumps(report.comparison.model_dump()),
            sources_consulted_json=json.dumps([s.model_dump() for s in report.sources_consulted]),
            verified_at=verified_dt,
            processing_time_ms=report.processing_time_ms,
            chunks_indexed=report.chunks_indexed,
            llm_model=report.llm_model,
        )
        db.add(record)
        db.commit()


def get_verification_by_id(report_id: str) -> Optional[VerificationReport]:
    """Retrieve a single verification report by ID."""
    Session = get_session_factory()
    with Session() as db:
        row = db.query(VerificationRecord).filter(VerificationRecord.id == report_id).first()
        if not row:
            return None
        return _to_report(row)


def list_verifications(
    search: Optional[str] = None,
    verdict: Optional[str] = None,
    limit: int = 50,
) -> HistoryListResponse:
    """List verification summaries with optional search and verdict filtering."""
    Session = get_session_factory()
    with Session() as db:
        query = db.query(VerificationRecord).order_by(desc(VerificationRecord.verified_at))
        if verdict and verdict != "ALL":
            query = query.filter(VerificationRecord.verdict == verdict)
        rows = query.all()

        if search:
            term = search.lower()
            rows = [
                r
                for r in rows
                if term in r.original_claim.lower()
                or term in r.ai_explanation.lower()
                or term in r.sources_consulted_json.lower()
            ]

        total = len(rows)
        sliced = rows[:limit]
        items: List[HistorySummary] = []
        for r in sliced:
            sources = json.loads(r.sources_consulted_json or "[]")
            verified_dt = r.verified_at
            if verified_dt.tzinfo is None:
                verified_dt = verified_dt.replace(tzinfo=timezone.utc)
            items.append(
                HistorySummary(
                    id=r.id,
                    original_claim=r.original_claim,
                    input_type=r.input_type,  # type: ignore[arg-type]
                    verdict=r.verdict,  # type: ignore[arg-type]
                    model_confidence=r.model_confidence,
                    evidence_strength=r.evidence_strength,
                    evidence_summary=r.ai_explanation[:220] + ("..." if len(r.ai_explanation) > 220 else ""),
                    source_count=len(sources),
                    source_names=list(dict.fromkeys(s.get("source_name", s.get("domain", "")) for s in sources)),
                    verified_at=verified_dt.isoformat(),
                )
            )
        return HistoryListResponse(items=items, total=total)


def compute_analytics() -> AnalyticsData:
    """Compute dashboard analytics from stored verifications."""
    Session = get_session_factory()
    verdict_counts: Dict[str, int] = {
        "TRUE": 0,
        "FALSE": 0,
        "MISLEADING": 0,
        "PARTIALLY TRUE": 0,
        "UNVERIFIED": 0,
    }

    with Session() as db:
        rows = db.query(VerificationRecord).order_by(VerificationRecord.verified_at).all()

    total = len(rows)
    if total == 0:
        return AnalyticsData(
            total_verified=0,
            verdict_counts=verdict_counts,
            avg_model_confidence=0.0,
            avg_evidence_strength=0.0,
            trends=[],
            top_sources=[],
        )

    conf_sum = 0
    strength_sum = 0
    by_day: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {
            "total": 0,
            "true_count": 0,
            "false_count": 0,
            "misleading_count": 0,
            "partially_true_count": 0,
            "unverified_count": 0,
        }
    )
    source_stats: Dict[str, Dict[str, Any]] = {}

    for r in rows:
        v = r.verdict
        if v in verdict_counts:
            verdict_counts[v] += 1
        conf_sum += r.model_confidence
        strength_sum += r.evidence_strength

        day = r.verified_at.strftime("%Y-%m-%d")
        by_day[day]["total"] += 1
        if v == "TRUE":
            by_day[day]["true_count"] += 1
        elif v == "FALSE":
            by_day[day]["false_count"] += 1
        elif v == "MISLEADING":
            by_day[day]["misleading_count"] += 1
        elif v == "PARTIALLY TRUE":
            by_day[day]["partially_true_count"] += 1
        else:
            by_day[day]["unverified_count"] += 1

        for s in json.loads(r.sources_consulted_json or "[]"):
            domain = s.get("domain", "unknown")
            if domain not in source_stats:
                source_stats[domain] = {
                    "domain": domain,
                    "name": s.get("source_name", domain),
                    "count": 0,
                    "cred_sum": 0,
                }
            source_stats[domain]["count"] += 1
            source_stats[domain]["cred_sum"] += s.get("credibility_score", 50)

    trends = [TrendPoint(date=day, **counts) for day, counts in sorted(by_day.items())]
    top_sources = sorted(
        [
            TopSourceMetric(
                domain=info["domain"],
                name=info["name"],
                count=info["count"],
                avg_credibility=round(info["cred_sum"] / info["count"], 1),
            )
            for info in source_stats.values()
        ],
        key=lambda x: x.count,
        reverse=True,
    )[:8]

    return AnalyticsData(
        total_verified=total,
        verdict_counts=verdict_counts,
        avg_model_confidence=round(conf_sum / total, 1),
        avg_evidence_strength=round(strength_sum / total, 1),
        trends=trends,
        top_sources=top_sources,
    )

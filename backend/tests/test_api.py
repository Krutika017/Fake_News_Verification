"""Automated test suite for TruthLens AI backend APIs, SSRF guardrails, FAISS retrieval, and DB persistence."""

import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from main import app  # noqa: E402
from scraping.extractor import UnsafeURLError, _clean_article_html, validate_safe_url  # noqa: E402
from services.search_service import SearchHit  # noqa: E402
from vectorstore.faiss_store import EvidenceChunk, FAISSEvidenceStore  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    import database.db as db_mod
    from config.settings import get_settings

    test_db_url = f"sqlite:///{(tmp_path / 'test_truthlens.db').as_posix()}"
    get_settings.cache_clear()
    monkeypatch.setenv("DATABASE_URL", test_db_url)
    get_settings.cache_clear()
    db_mod._engine = None
    db_mod._SessionLocal = None

    with TestClient(app) as c:
        yield c

    if db_mod._engine is not None:
        db_mod._engine.dispose()
    db_mod._engine = None
    db_mod._SessionLocal = None
    get_settings.cache_clear()


def test_health_endpoint(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert "llm_configured" in data
    assert "llm_provider" in data
    assert "vector_store" in data


def test_ssrf_blocks_private_and_local_urls():
    unsafe_urls = [
        "http://localhost:8000/secret",
        "http://127.0.0.1/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/internal",
        "http://192.168.1.1/router",
        "ftp://reuters.com/file",
        "file:///etc/passwd",
    ]
    for u in unsafe_urls:
        with pytest.raises(UnsafeURLError):
            validate_safe_url(u)


def test_clean_article_html_strips_scripts_and_extracts_date():
    html = """
    <html>
      <head>
        <title>Sample Report | Reuters</title>
        <meta property="article:published_time" content="2025-11-12T08:00:00Z" />
        <script>alert('bad');</script>
      </head>
      <body>
        <nav>Home | World | Politics</nav>
        <article>
          <h1>Spacecraft Completes Historic Lunar Landing</h1>
          <p>The space agency confirmed today that the lander touched down safely near the south pole.</p>
          <p>Independent telemetry verified the landing coordinates and solar array deployment.</p>
        </article>
        <div class="advertisement">Buy now!</div>
      </body>
    </html>
    """
    article = _clean_article_html(html, "https://www.reuters.com/world/lunar-landing")
    assert article.domain == "reuters.com"
    assert article.publication_date == "2025-11-12T08:00:00Z"
    assert "alert('bad')" not in article.text
    assert "Home | World" not in article.text
    assert "Historic Lunar Landing" in article.text


def test_faiss_evidence_store_ranks_relevant_chunks():
    def fake_embed(texts):
        vecs = []
        for t in texts:
            low = t.lower()
            if "lunar" in low or "moon" in low:
                vecs.append([0.98, 0.15, 0.05, 0.0])
            else:
                vecs.append([0.05, 0.1, 0.95, 0.2])
        arr = np.asarray(vecs, dtype="float32")
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / norms

    with patch("vectorstore.faiss_store.embed_texts", side_effect=fake_embed):
        store = FAISSEvidenceStore()
        store.add_chunks(
            [
                EvidenceChunk(
                    text="Local weather forecast expects light rain tomorrow afternoon.",
                    title="Weather",
                    source_name="Local News",
                    source_domain="local.example",
                    source_url="https://local.example/weather",
                    publication_date="2026-01-01",
                    credibility_score=60,
                    credibility_tier="Tier 3 - General Web",
                ),
                EvidenceChunk(
                    text="Chandrayaan-3 achieved a soft landing near the lunar south pole in August 2023.",
                    title="ISRO Lunar Mission",
                    source_name="Reuters",
                    source_domain="reuters.com",
                    source_url="https://www.reuters.com/science/lunar",
                    publication_date="2023-08-23",
                    credibility_score=96,
                    credibility_tier="Tier 1 - Primary / Wire / Fact-Checker",
                ),
            ]
        )
        results = store.similarity_search("Did a spacecraft land on the moon?", top_k=2)
        assert len(results) == 2
        assert results[0].source_name == "Reuters"
        assert results[0].relevance_score > results[1].relevance_score


def test_verify_returns_503_when_api_key_missing(client, monkeypatch):
    from config.settings import get_settings

    get_settings.cache_clear()
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    get_settings.cache_clear()

    resp = client.post(
        "/api/verify",
        json={"text": "Test claim requiring LLM configuration.", "input_type": "claim"},
    )
    assert resp.status_code == 503
    detail = resp.json()["detail"]
    assert detail["code"] == "MISSING_API_KEY"
    assert "OPENAI_API_KEY" in detail["missing_keys"]
    get_settings.cache_clear()


def test_end_to_end_verify_history_and_analytics(client, monkeypatch):
    from config.settings import get_settings

    get_settings.cache_clear()
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-for-mocked-llm")
    get_settings.cache_clear()

    class DummyMsg:
        def __init__(self, content: str):
            self.content = content

    async def fake_ainvoke(messages):
        sys_txt = messages[0].content
        if "Extract 1 to 5" in sys_txt:
            return DummyMsg('{"claims": ["Chandrayaan-3 landed near the lunar south pole in August 2023."]}')
        return DummyMsg(
            """{
              "verdict": "TRUE",
              "model_confidence": 95,
              "evidence_strength": 92,
              "evidence_strength_label": "Strong",
              "ai_explanation": "Multiple primary sources confirm Chandrayaan-3 landed near the lunar south pole on August 23, 2023.",
              "verdict_reasoning": "Tier 1 reporting from Reuters corroborates the claim with exact mission dates.",
              "uncertainty_notes": null,
              "supporting_evidence": [
                {
                  "claim_addressed": "Chandrayaan-3 landed near the lunar south pole in August 2023.",
                  "excerpt": "India's Chandrayaan-3 spacecraft landed near the lunar south pole on August 23, 2023.",
                  "stance": "supporting",
                  "source_name": "Reuters",
                  "source_url": "https://www.reuters.com/science/chandrayaan-3",
                  "publication_date": "2023-08-23",
                  "is_outdated": false
                }
              ],
              "contradicting_evidence": [],
              "neutral_evidence": [],
              "similarities": ["Mission date August 23, 2023 and lunar south pole target match."],
              "differences": [],
              "consensus_summary": "All consulted primary sources confirm the claim.",
              "temporal_notes": "Historical event from August 2023 accurately stated."
            }"""
        )

    fake_llm = AsyncMock()
    fake_llm.ainvoke.side_effect = fake_ainvoke

    fake_hits = [
        SearchHit(
            title="Chandrayaan-3 Lands Near Lunar South Pole",
            url="https://www.reuters.com/science/chandrayaan-3",
            snippet="India's Chandrayaan-3 spacecraft landed near the lunar south pole on August 23, 2023.",
            domain="reuters.com",
            source_name="Reuters",
            credibility_score=96,
            credibility_tier="Tier 1 - Primary / Wire / Fact-Checker",
            publication_date="2023-08-23",
        )
    ]

    def fake_embed(texts):
        arr = np.ones((len(texts), 16), dtype="float32")
        return arr / np.linalg.norm(arr, axis=1, keepdims=True)

    with (
        patch("rag.pipeline.build_llm", return_value=fake_llm),
        patch("services.verification_service.search_credible_sources", return_value=fake_hits),
        patch("services.verification_service.fetch_and_extract_article", return_value=None),
        patch("vectorstore.faiss_store.embed_texts", side_effect=fake_embed),
    ):
        resp = client.post(
            "/api/verify",
            json={
                "text": "Chandrayaan-3 landed near the lunar south pole in August 2023.",
                "input_type": "claim",
            },
        )
        assert resp.status_code == 200
        report = resp.json()
        assert report["verdict"] == "TRUE"
        assert len(report["supporting_evidence"]) == 1
        report_id = report["id"]

        hist = client.get("/api/history")
        assert hist.status_code == 200
        assert any(item["id"] == report_id for item in hist.json()["items"])

        detail = client.get(f"/api/history/{report_id}")
        assert detail.status_code == 200
        assert detail.json()["verdict"] == "TRUE"

        analytics = client.get("/api/analytics")
        assert analytics.status_code == 200
        assert analytics.json()["total_verified"] >= 1

    get_settings.cache_clear()

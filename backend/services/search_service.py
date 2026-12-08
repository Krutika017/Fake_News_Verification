"""Web search and credible source prioritization service."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx

from config.settings import get_settings

# Credible news and fact-checking domain registry:
# domain -> (display_name, credibility_score, tier_label)
CREDIBLE_SOURCES: Dict[str, Tuple[str, int, str]] = {
    "reuters.com": ("Reuters", 96, "Tier 1 - Primary / Wire / Fact-Checker"),
    "apnews.com": ("Associated Press", 96, "Tier 1 - Primary / Wire / Fact-Checker"),
    "bbc.com": ("BBC News", 92, "Tier 1 - Primary / Wire / Fact-Checker"),
    "bbc.co.uk": ("BBC News", 92, "Tier 1 - Primary / Wire / Fact-Checker"),
    "thehindu.com": ("The Hindu", 90, "Tier 1 - Primary / Wire / Fact-Checker"),
    "pib.gov.in": ("PIB India", 94, "Tier 1 - Primary / Wire / Fact-Checker"),
    "factcheck.org": ("FactCheck.org", 95, "Tier 1 - Primary / Wire / Fact-Checker"),
    "snopes.com": ("Snopes", 93, "Tier 1 - Primary / Wire / Fact-Checker"),
    "altnews.in": ("Alt News", 91, "Tier 1 - Primary / Wire / Fact-Checker"),
    "boomlive.in": ("BOOM Live", 91, "Tier 1 - Primary / Wire / Fact-Checker"),
    "politifact.com": ("PolitiFact", 92, "Tier 1 - Primary / Wire / Fact-Checker"),
    "fullfact.org": ("Full Fact", 93, "Tier 1 - Primary / Wire / Fact-Checker"),
    "factcheck.afp.com": ("AFP Fact Check", 94, "Tier 1 - Primary / Wire / Fact-Checker"),
    "afp.com": ("AFP", 94, "Tier 1 - Primary / Wire / Fact-Checker"),
    "who.int": ("World Health Organization", 95, "Tier 1 - Primary / Wire / Fact-Checker"),
    "nasa.gov": ("NASA", 96, "Tier 1 - Primary / Wire / Fact-Checker"),
    "isro.gov.in": ("ISRO", 95, "Tier 1 - Primary / Wire / Fact-Checker"),
    "nytimes.com": ("The New York Times", 86, "Tier 2 - Established News"),
    "theguardian.com": ("The Guardian", 86, "Tier 2 - Established News"),
    "washingtonpost.com": ("The Washington Post", 85, "Tier 2 - Established News"),
    "indianexpress.com": ("The Indian Express", 84, "Tier 2 - Established News"),
    "ndtv.com": ("NDTV", 80, "Tier 2 - Established News"),
    "aljazeera.com": ("Al Jazeera", 81, "Tier 2 - Established News"),
    "npr.org": ("NPR", 88, "Tier 2 - Established News"),
    "dw.com": ("Deutsche Welle", 87, "Tier 2 - Established News"),
    "bloomberg.com": ("Bloomberg", 87, "Tier 2 - Established News"),
    "cnbc.com": ("CNBC", 82, "Tier 2 - Established News"),
    "nature.com": ("Nature", 94, "Tier 1 - Primary / Wire / Fact-Checker"),
    "science.org": ("Science", 94, "Tier 1 - Primary / Wire / Fact-Checker"),
    "wikipedia.org": ("Wikipedia", 74, "Tier 2 - Established Reference"),
}

PRIORITY_SITE_FILTER = (
    "site:reuters.com OR site:apnews.com OR site:bbc.com OR site:thehindu.com "
    "OR site:pib.gov.in OR site:factcheck.org OR site:snopes.com OR site:altnews.in OR site:boomlive.in"
)


@dataclass
class SearchHit:
    title: str
    url: str
    snippet: str
    domain: str
    source_name: str
    credibility_score: int
    credibility_tier: str
    publication_date: Optional[str] = None


def evaluate_source_credibility(url: str) -> Tuple[str, str, int, str]:
    """Return (domain, source_name, credibility_score, tier_label) for a URL."""
    domain = urlparse(url).netloc.lower().removeprefix("www.")
    for known_domain, (name, score, tier) in CREDIBLE_SOURCES.items():
        if domain == known_domain or domain.endswith(f".{known_domain}"):
            return domain, name, score, tier
    if domain.endswith((".gov", ".gov.in", ".edu", ".ac.uk", ".org")):
        return domain, domain, 76, "Tier 2 - Institutional / Org"
    return domain, domain, 55, "Tier 3 - General Web"


def _search_duckduckgo(query: str, max_results: int) -> List[SearchHit]:
    try:
        from ddgs import DDGS
    except ImportError:
        from duckduckgo_search import DDGS  # type: ignore

    hits: List[SearchHit] = []
    seen_urls = set()

    queries = [
        f"{query} ({PRIORITY_SITE_FILTER})",
        query,
    ]

    with DDGS() as ddgs:
        for q in queries:
            try:
                results = list(ddgs.text(q, max_results=max_results))
            except Exception:
                results = []
            for r in results:
                url = r.get("href") or r.get("url") or ""
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)
                domain, name, score, tier = evaluate_source_credibility(url)
                hits.append(
                    SearchHit(
                        title=r.get("title") or domain,
                        url=url,
                        snippet=r.get("body") or r.get("snippet") or "",
                        domain=domain,
                        source_name=name,
                        credibility_score=score,
                        credibility_tier=tier,
                    )
                )
            if len(hits) >= max_results * 2:
                break

    hits.sort(key=lambda h: h.credibility_score, reverse=True)
    return hits[:max_results]


async def _search_tavily(query: str, max_results: int, api_key: str) -> List[SearchHit]:
    async with httpx.AsyncClient(timeout=12.0) as client:
        resp = await client.post(
            "https://api.tavily.com/search",
            json={
                "api_key": api_key,
                "query": query,
                "search_depth": "advanced",
                "max_results": max_results,
            },
        )
        resp.raise_for_status()
        data = resp.json()

    hits: List[SearchHit] = []
    for r in data.get("results", []):
        url = r.get("url", "")
        if not url:
            continue
        domain, name, score, tier = evaluate_source_credibility(url)
        hits.append(
            SearchHit(
                title=r.get("title", domain),
                url=url,
                snippet=r.get("content", ""),
                domain=domain,
                source_name=name,
                credibility_score=score,
                credibility_tier=tier,
            )
        )
    hits.sort(key=lambda h: h.credibility_score, reverse=True)
    return hits


async def _search_serpapi(query: str, max_results: int, api_key: str) -> List[SearchHit]:
    async with httpx.AsyncClient(timeout=12.0) as client:
        resp = await client.get(
            "https://serpapi.com/search.json",
            params={"q": query, "api_key": api_key, "num": max_results},
        )
        resp.raise_for_status()
        data = resp.json()

    hits: List[SearchHit] = []
    for r in data.get("organic_results", []):
        url = r.get("link", "")
        if not url:
            continue
        domain, name, score, tier = evaluate_source_credibility(url)
        hits.append(
            SearchHit(
                title=r.get("title", domain),
                url=url,
                snippet=r.get("snippet", ""),
                domain=domain,
                source_name=name,
                credibility_score=score,
                credibility_tier=tier,
                publication_date=r.get("date"),
            )
        )
    hits.sort(key=lambda h: h.credibility_score, reverse=True)
    return hits


async def _search_newsapi(query: str, max_results: int, api_key: str) -> List[SearchHit]:
    async with httpx.AsyncClient(timeout=12.0) as client:
        resp = await client.get(
            "https://newsapi.org/v2/everything",
            params={"q": query, "apiKey": api_key, "pageSize": max_results, "sortBy": "relevancy"},
        )
        resp.raise_for_status()
        data = resp.json()

    hits: List[SearchHit] = []
    for r in data.get("articles", []):
        url = r.get("url", "")
        if not url:
            continue
        domain, name, score, tier = evaluate_source_credibility(url)
        hits.append(
            SearchHit(
                title=r.get("title", domain),
                url=url,
                snippet=r.get("description") or r.get("content") or "",
                domain=domain,
                source_name=r.get("source", {}).get("name") or name,
                credibility_score=score,
                credibility_tier=tier,
                publication_date=(r.get("publishedAt") or "")[:10] or None,
            )
        )
    hits.sort(key=lambda h: h.credibility_score, reverse=True)
    return hits


async def search_credible_sources(query: str, max_results: Optional[int] = None) -> List[SearchHit]:
    """Search online sources prioritizing reliable news and fact-checking outlets."""
    settings = get_settings()
    limit = max_results or settings.max_search_results
    provider = settings.search_provider.strip().lower()

    if provider == "tavily" and settings.tavily_api_key.strip():
        return await _search_tavily(query, limit, settings.tavily_api_key.strip())
    if provider == "serpapi" and settings.serpapi_api_key.strip():
        return await _search_serpapi(query, limit, settings.serpapi_api_key.strip())
    if provider == "newsapi" and settings.news_api_key.strip():
        return await _search_newsapi(query, limit, settings.news_api_key.strip())

    # Default keyless provider: DuckDuckGo search
    return _search_duckduckgo(query, limit)

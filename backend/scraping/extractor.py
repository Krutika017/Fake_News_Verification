"""SSRF-safe webpage fetching and clean article extraction using BeautifulSoup."""

import ipaddress
import json
import re
import socket
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

MAX_RESPONSE_BYTES = 2_000_000  # 2 MB cap per article
REQUEST_TIMEOUT_SECONDS = 10.0

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


class UnsafeURLError(ValueError):
    """Raised when a URL fails SSRF validation."""


@dataclass
class ExtractedArticle:
    url: str
    domain: str
    title: str
    text: str
    publication_date: Optional[str] = None


def _is_forbidden_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_safe_url(url: str) -> str:
    """Validate URL scheme and resolved IPs to prevent SSRF attacks."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise UnsafeURLError("Only http and https URLs are allowed.")
    if not parsed.hostname:
        raise UnsafeURLError("URL must contain a valid hostname.")

    hostname = parsed.hostname.lower()
    if hostname in {"localhost", "0.0.0.0"} or hostname.endswith((".local", ".internal")):
        raise UnsafeURLError("Access to local or internal hostnames is forbidden.")

    # If hostname is already an IP literal, validate immediately
    try:
        ipaddress.ip_address(hostname)
        if _is_forbidden_ip(hostname):
            raise UnsafeURLError("Access to private or reserved IP ranges is forbidden.")
    except ValueError:
        # Resolve DNS and verify every returned IP is public
        try:
            addr_info = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
        except socket.gaierror as exc:
            raise UnsafeURLError(f"Unable to resolve hostname '{hostname}'.") from exc

        for item in addr_info:
            resolved_ip = item[4][0]
            if _is_forbidden_ip(resolved_ip):
                raise UnsafeURLError("URL resolves to a private, loopback, or reserved network address.")

    return url.strip()


def _extract_publication_date(soup: BeautifulSoup) -> Optional[str]:
    """Attempt to extract an ISO or readable publication date from common meta tags."""
    meta_selectors = [
        ("meta", {"property": "article:published_time"}),
        ("meta", {"name": "article:published_time"}),
        ("meta", {"name": "pubdate"}),
        ("meta", {"name": "publishdate"}),
        ("meta", {"name": "date"}),
        ("meta", {"property": "og:published_time"}),
        ("meta", {"itemprop": "datePublished"}),
    ]
    for tag_name, attrs in meta_selectors:
        tag = soup.find(tag_name, attrs=attrs)
        if tag and tag.get("content"):
            raw = str(tag.get("content")).strip()
            if raw:
                return raw[:25]

    time_tag = soup.find("time")
    if time_tag:
        dt = time_tag.get("datetime") or time_tag.get_text(strip=True)
        if dt:
            return str(dt).strip()[:25]

    for script in soup.find_all("script", type="application/ld+json"):
        try:
            payload = json.loads(script.string or "")
            items = payload if isinstance(payload, list) else [payload]
            for obj in items:
                if isinstance(obj, dict) and obj.get("datePublished"):
                    return str(obj["datePublished"])[:25]
        except Exception:
            continue

    return None


def _clean_article_html(html: str, url: str) -> ExtractedArticle:
    """Strip navigation, ads, scripts, and extract clean article prose."""
    soup = BeautifulSoup(html, "html.parser")

    title = ""
    og_title = soup.find("meta", property="og:title")
    if og_title and og_title.get("content"):
        title = str(og_title["content"]).strip()
    elif soup.title and soup.title.string:
        title = soup.title.string.strip()

    pub_date = _extract_publication_date(soup)

    # Remove non-content elements
    for tag in soup(["script", "style", "noscript", "svg", "iframe", "header", "footer", "nav", "aside", "form"]):
        tag.decompose()

    # Remove likely advertisement / cookie / promo containers
    noise_pattern = re.compile(r"(cookie|advert|promo|newsletter|subscribe|sidebar|social|comment|related)", re.I)
    for div in soup.find_all(["div", "section"]):
        attrs = " ".join(filter(None, [div.get("id", ""), " ".join(div.get("class", []) or [])]))
        if noise_pattern.search(attrs):
            # Only decompose smaller boilerplate blocks so main article wrappers aren't lost
            if len(div.get_text(strip=True)) < 500:
                div.decompose()

    container = soup.find("article") or soup.find("main") or soup.body or soup
    paragraphs = [
        re.sub(r"\s+", " ", p.get_text(" ", strip=True))
        for p in container.find_all(["p", "h1", "h2", "h3", "li"])
    ]
    filtered = [p for p in paragraphs if len(p) >= 35]
    text = "\n".join(filtered)
    if len(text) < 120:
        text = re.sub(r"\s+", " ", container.get_text(" ", strip=True))

    domain = urlparse(url).netloc.lower().removeprefix("www.")
    return ExtractedArticle(
        url=url,
        domain=domain,
        title=title or domain,
        text=text[:15000],
        publication_date=pub_date,
    )


async def fetch_and_extract_article(url: str) -> Optional[ExtractedArticle]:
    """Safely fetch a webpage (validating redirects against SSRF) and extract clean text."""
    try:
        current_url = validate_safe_url(url)
    except UnsafeURLError:
        raise

    headers = {"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"}
    try:
        async with httpx.AsyncClient(
            timeout=REQUEST_TIMEOUT_SECONDS,
            follow_redirects=False,
            headers=headers,
        ) as client:
            for _ in range(4):
                response = await client.get(current_url)
                if response.is_redirect and response.headers.get("location"):
                    next_url = urljoin(current_url, response.headers["location"])
                    current_url = validate_safe_url(next_url)
                    continue
                break
            else:
                return None

            if response.status_code >= 400:
                return None

            content_type = response.headers.get("content-type", "").lower()
            if "html" not in content_type and "text" not in content_type:
                return None

            html = response.content[:MAX_RESPONSE_BYTES].decode(response.encoding or "utf-8", errors="replace")
            article = _clean_article_html(html, current_url)
            if len(article.text.strip()) < 80:
                return None
            return article
    except UnsafeURLError:
        raise
    except Exception:
        return None

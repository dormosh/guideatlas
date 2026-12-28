"""Extract publication metadata from raw Oxford Academic HTML.

Used by both the live scraper (``EurHeartScraper``) and the backfill tool
(``guideatlas/tools/backfill_meta.py``) so that ``meta.json`` fields are derived
identically in both paths.

Fields extracted:
    doi             -- ``citation_doi`` meta tag
    published_online -- article ``datePublished`` from the JSON-LD
                        structured data (online-first date)
    published_print  -- ``citation_publication_date`` meta tag
                        (journal issue date; absent on advance-article pages)
    year             -- derived from the online-first date, falling back
                        to the print date
"""

from __future__ import annotations

import json
import re
from typing import Any

_CITATION_DOI_RE = re.compile(r'<meta name="citation_doi" content="([^"]+)"')
_CITATION_PUB_DATE_RE = re.compile(
    r'<meta name="citation_publication_date" content="([^"]+)"'
)
_JSONLD_RE = re.compile(
    r'<script type="application/ld\+json">(.*?)</script>', re.S
)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_ARTICLE_TYPES = ("Article", "ScholarlyArticle")


def doi_from_html(html: str) -> str | None:
    """Return the article DOI from the citation_doi meta tag, if present."""
    match = _CITATION_DOI_RE.search(html)
    return match.group(1) if match else None


def _jsonld_article_date(html: str) -> str | None:
    """Return the article's online-first ``datePublished`` from JSON-LD."""
    for match in _JSONLD_RE.finditer(html):
        try:
            data = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        items = data if isinstance(data, list) else [data]
        for item in items:
            if not isinstance(item, dict):
                continue
            if item.get("@type") not in _ARTICLE_TYPES:
                continue
            date = item.get("datePublished")
            if isinstance(date, str) and _ISO_DATE_RE.match(date):
                return date
    return None


def extract_article_meta(html: str) -> dict[str, Any]:
    """Extract doi, publication dates, and derived year from article HTML.

    Returns only the fields that were found.
    """
    meta: dict[str, Any] = {}
    doi = doi_from_html(html)
    if doi:
        meta["doi"] = doi
    print_match = _CITATION_PUB_DATE_RE.search(html)
    if print_match:
        meta["published_print"] = print_match.group(1)
    online = _jsonld_article_date(html)
    if online:
        meta["published_online"] = online
    source = online or meta.get("published_print")
    if source:
        meta["year"] = int(source[:4])
    return meta

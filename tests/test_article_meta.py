"""Tests for scraper.article_meta."""

import json

from guideatlas.scraper.article_meta import doi_from_html, extract_article_meta


def _article_html(
    doi: str = "10.1093/eurheartj/ehab368",
    print_date: str | None = "2021/09/21",
    online_date: str | None = "2021-08-27",
    jsonld_list: bool = False,
    extra_jsonld: str | None = None,
) -> str:
    article_ld = {
        "@type": "ScholarlyArticle",
        "headline": "2021 ESC Guidelines for heart failure",
    }
    if online_date:
        article_ld["datePublished"] = online_date
    extra_scripts = []
    if extra_jsonld is not None:
        extra_scripts.append(
            f'<script type="application/ld+json">{extra_jsonld}</script>'
        )
    if jsonld_list:
        script = (
            f'<script type="application/ld+json">'
            f"{json.dumps([article_ld])}</script>"
        )
    else:
        script = (
            f'<script type="application/ld+json">{json.dumps(article_ld)}</script>'
        )
    parts = ["<html><head>"] + extra_scripts
    if doi:
        parts.append(f'<meta name="citation_doi" content="{doi}">')
    if print_date:
        parts.append(
            f'<meta name="citation_publication_date" content="{print_date}">'
        )
    parts.append(script)
    parts.append("</head><body></body></html>")
    return "".join(parts)


class TestDoiFromHtml:
    def test_extracts_doi(self) -> None:
        html = _article_html()
        assert doi_from_html(html) == "10.1093/eurheartj/ehab368"

    def test_returns_none_when_absent(self) -> None:
        html = "<html><head></head><body></body></html>"
        assert doi_from_html(html) is None


class TestExtractArticleMeta:
    def test_article_page_full(self) -> None:
        meta = extract_article_meta(_article_html())
        assert meta == {
            "doi": "10.1093/eurheartj/ehab368",
            "published_print": "2021/09/21",
            "published_online": "2021-08-27",
            "year": 2021,
        }

    def test_advance_article_no_print_date(self) -> None:
        meta = extract_article_meta(_article_html(print_date=None))
        assert meta["published_online"] == "2021-08-27"
        assert "published_print" not in meta
        assert meta["year"] == 2021

    def test_year_falls_back_to_print(self) -> None:
        meta = extract_article_meta(_article_html(online_date=None))
        assert "published_online" not in meta
        assert meta["year"] == 2021

    def test_no_dates_omits_year(self) -> None:
        meta = extract_article_meta(
            _article_html(print_date=None, online_date=None)
        )
        assert meta == {"doi": "10.1093/eurheartj/ehab368"}

    def test_jsonld_list_form(self) -> None:
        meta = extract_article_meta(_article_html(jsonld_list=True))
        assert meta["published_online"] == "2021-08-27"

    def test_ignores_non_article_jsonld(self) -> None:
        org_ld = json.dumps(
            {"@type": "Organization", "datePublished": "1999-01-01"}
        )
        meta = extract_article_meta(_article_html(extra_jsonld=org_ld))
        assert meta["published_online"] == "2021-08-27"

    def test_malformed_jsonld_block_skipped(self) -> None:
        meta = extract_article_meta(_article_html(extra_jsonld="{not json"))
        assert meta["published_online"] == "2021-08-27"

    def test_non_iso_date_ignored(self) -> None:
        meta = extract_article_meta(_article_html(online_date="August 2021"))
        assert "published_online" not in meta
        assert meta["year"] == 2021

    def test_missing_doi(self) -> None:
        meta = extract_article_meta(_article_html(doi=""))
        assert "doi" not in meta

    def test_year_is_int(self) -> None:
        meta = extract_article_meta(_article_html())
        assert isinstance(meta["year"], int)

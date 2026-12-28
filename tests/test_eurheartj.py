"""Tests for guideatlas.scraper.eurheartj module."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from guideatlas.scraper.browser import BrowserFetcher
from guideatlas.scraper.eurheartj import EurHeartScraper


class TestHtmlFetchRetry:
    def _valid_html(self) -> str:
        return (
            '<html><head><meta property="og:url" content="https://example.com/eha123"></head>'
            '<body><div class="title-wrap"><h1>Test Title</h1></div></body></html>'
        )

    def _invalid_html(self) -> str:
        return "<html><head></head></html>"

    @patch.object(BrowserFetcher, "fetch_page")
    def test_retries_when_og_url_missing(self, mock_fetch: MagicMock) -> None:
        mock_fetch.side_effect = [self._invalid_html(), self._valid_html()]

        scraper = EurHeartScraper(
            "https://example.com/article/1",
            "/tmp/test-output",
            browser=BrowserFetcher(),
        )
        scraper.scrape()

        assert mock_fetch.call_count == 2

    @patch.object(BrowserFetcher, "fetch_page")
    def test_raises_after_max_retries(self, mock_fetch: MagicMock) -> None:
        mock_fetch.return_value = self._invalid_html()

        scraper = EurHeartScraper(
            "https://example.com/article/1",
            "/tmp/test-output",
            browser=BrowserFetcher(),
        )
        with pytest.raises(ValueError, match="Could not find og:url"):
            scraper.scrape()

        from guideatlas.pipeline.config import config

        assert mock_fetch.call_count == config.scraper.retries.html_fetch_retries

    @patch.object(BrowserFetcher, "fetch_page")
    def test_succeeds_on_first_fetch(self, mock_fetch: MagicMock) -> None:
        mock_fetch.return_value = self._valid_html()

        scraper = EurHeartScraper(
            "https://example.com/article/1",
            "/tmp/test-output",
            browser=BrowserFetcher(),
        )
        scraper.scrape()

        assert mock_fetch.call_count == 1


class TestMetaJson:
    def _article_html(self, title: str = "2021 ESC HF Guidelines") -> str:
        return (
            '<html><head>'
            '<meta property="og:url" content="https://example.com/eha123">'
            '<meta name="citation_doi" content="10.1093/eurheartj/eha123">'
            '<meta name="citation_publication_date" content="2021/09/21">'
            '<script type="application/ld+json">'
            '{"@type": "ScholarlyArticle", "datePublished": "2021-08-27"}'
            "</script></head>"
            '<body><div class="title-wrap"><h1>' + title + "</h1></div></body></html>"
        )

    @patch.object(BrowserFetcher, "fetch_page")
    def test_writes_meta_json(self, mock_fetch: MagicMock, tmp_path: Path) -> None:
        mock_fetch.return_value = self._article_html()

        scraper = EurHeartScraper(
            "https://example.com/article/1",
            str(tmp_path),
            browser=BrowserFetcher(),
        )
        scraper.scrape()

        meta_path = tmp_path / "eha123" / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta == {
            "title": "2021 ESC HF Guidelines",
            "doi": "10.1093/eurheartj/eha123",
            "published_online": "2021-08-27",
            "published_print": "2021/09/21",
            "year": 2021,
        }

    @patch.object(BrowserFetcher, "fetch_page")
    def test_meta_written_without_body_extract(
        self, mock_fetch: MagicMock, tmp_path: Path
    ) -> None:
        mock_fetch.return_value = self._article_html()

        scraper = EurHeartScraper(
            "https://example.com/article/1",
            str(tmp_path),
            extract={"tables"},
            browser=BrowserFetcher(),
        )
        article = scraper.scrape()

        meta = json.loads(
            (tmp_path / "eha123" / "meta.json").read_text(encoding="utf-8")
        )
        assert meta["title"] == "2021 ESC HF Guidelines"
        assert meta["year"] == 2021
        assert (tmp_path / "eha123" / "body.txt").exists() is False
        assert article.title == "2021 ESC HF Guidelines"

    @patch.object(BrowserFetcher, "fetch_page")
    def test_meta_omits_missing_fields(
        self, mock_fetch: MagicMock, tmp_path: Path
    ) -> None:
        html = (
            '<html><head><meta property="og:url" content="https://example.com/eha123">'
            '</head><body><div class="title-wrap"><h1>Title</h1></div></body></html>'
        )
        mock_fetch.return_value = html

        scraper = EurHeartScraper(
            "https://example.com/article/1",
            str(tmp_path),
            browser=BrowserFetcher(),
        )
        scraper.scrape()

        meta = json.loads(
            (tmp_path / "eha123" / "meta.json").read_text(encoding="utf-8")
        )
        assert meta == {"title": "Title"}

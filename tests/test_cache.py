import os
import tempfile

from guideatlas.scraper.cache import HtmlCache


class TestHtmlCache:
    def test_save_and_get(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = HtmlCache(tmpdir)
            url = "https://example.com/article/123"
            content = "<html><body>Hello</body></html>"

            cache.save(url, content)
            result = cache.get(url)

            assert result == content

    def test_get_missing_returns_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = HtmlCache(tmpdir)
            result = cache.get("https://example.com/nonexistent")
            assert result is None

    def test_save_creates_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            nested = os.path.join(tmpdir, "sub", "dir")
            cache = HtmlCache(nested)
            cache.save("https://example.com/test", "<html/>")
            assert os.path.isdir(nested)

    def test_safe_filename_for_url(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = HtmlCache(tmpdir)
            url = "https://academic.oup.com/eurheartj/article/123"
            cache.save(url, "<html/>")
            expected = os.path.join(
                tmpdir, "https___academic.oup.com_eurheartj_article_123.html"
            )
            assert os.path.exists(expected)

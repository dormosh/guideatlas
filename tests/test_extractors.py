import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

from lxml import etree

from guideatlas.scraper.extractors import (
    FigureExtractor,
    ReferenceExtractor,
    TableExtractor,
    _get_figure_image_url,
    _get_table_image_url,
    _should_skip,
)


class TestGetFigureImageUrl:
    def test_returns_href_from_fig_view_orig_anchor(self) -> None:
        html = """
        <html><body>
            <a class="fig-view-orig" href="https://example.com/fig1.tif">View original</a>
        </body></html>
        """
        result = _get_figure_image_url(html)
        assert result == "https://example.com/fig1.tif"

    def test_returns_none_when_no_anchor(self) -> None:
        html = "<html><body><p>No figure here</p></body></html>"
        assert _get_figure_image_url(html) is None


class TestGetTableImageUrl:
    def test_returns_src_from_content_figures_img(self) -> None:
        html = """
        <html><body>
            <img class="contentFigures" src="https://example.com/table1.tif" alt="Table 1"/>
        </body></html>
        """
        result = _get_table_image_url(html)
        assert result == "https://example.com/table1.tif"

    def test_returns_none_when_no_img(self) -> None:
        html = "<html><body><p>No table image</p></body></html>"
        assert _get_table_image_url(html) is None


class TestReferenceExtractor:
    def test_parses_single_reference(self) -> None:
        html = """
        <div class="ref-list">
            <div content-id="ref-001">
                <div class="ref-content">
                    Smith J, et al. Heart disease review. J Cardiol. 2024.
                    <div class="crossref-doi"><a href="https://doi.org/10.1234">10.1234</a></div>
                    <div class="pub-id"><a href="https://pubmed/123">123</a></div>
                </div>
            </div>
        </div>
        """
        dom = etree.HTML(html)
        extractor = ReferenceExtractor(dom, "/dev/null")
        refs = extractor.extract()

        assert len(refs) == 1
        assert refs[0].content_id == "ref-001"
        assert "Smith J" in refs[0].text

    def test_skips_empty_divs(self) -> None:
        html = """
        <div class="ref-list">
            <div content-id="ref-empty"></div>
        </div>
        """
        dom = etree.HTML(html)
        extractor = ReferenceExtractor(dom, "/dev/null")
        refs = extractor.extract()

        assert len(refs) == 0

    def test_multiple_references(self) -> None:
        html = """
        <div class="ref-list">
            <div content-id="ref-001">
                <div class="ref-content">First author. Title 1.</div>
            </div>
            <div content-id="ref-002">
                <div class="ref-content">Second author. Title 2.</div>
            </div>
        </div>
        """
        dom = etree.HTML(html)
        extractor = ReferenceExtractor(dom, "/dev/null")
        refs = extractor.extract()

        assert len(refs) == 2
        assert refs[0].content_id == "ref-001"
        assert refs[1].content_id == "ref-002"


class TestShouldSkip:
    def test_skips_when_file_exists_and_not_overwrite(self) -> None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".tif") as f:
            f.write(b"existing content")
            path = f.name
        try:
            assert _should_skip(path, overwrite=False) is True
        finally:
            Path(path).unlink()

    def test_does_not_skip_when_overwrite(self) -> None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".tif") as f:
            f.write(b"existing content")
            path = f.name
        try:
            assert _should_skip(path, overwrite=True) is False
        finally:
            Path(path).unlink()

    def test_does_not_skip_when_file_missing(self) -> None:
        assert _should_skip("/tmp/does-not-exist-12345.tif", overwrite=False) is False

    def test_does_not_skip_when_file_is_empty(self) -> None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".tif") as f:
            path = f.name
        try:
            assert _should_skip(path, overwrite=False) is False
        finally:
            Path(path).unlink()


class TestFigureExtractor:
    def _figure_html(self, figure_id: str) -> str:
        return f"""
        <html><body>
            <div data-id="{figure_id}">
                <span data-path-from-xml="/path/to/fig">
                    <a data-path-from-xml="/path/to/fig" href="/figure/1"></a>
                </span>
            </div>
        </body></html>
        """

    def _figure_subpage_html(self, caption: str) -> str:
        return f"""
        <html><body>
            <div class="caption"><p>{caption}</p></div>
            <a class="fig-view-orig" href="https://example.com/fig.tif">original</a>
        </body></html>
        """

    def test_skips_when_both_tif_and_txt_exist(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dom = etree.HTML(self._figure_html("eha123-f1"))
            browser = MagicMock()
            extractor = FigureExtractor(dom, tmpdir, browser, overwrite=False)

            tif_path = Path(tmpdir) / "eha123-f1.tif"
            txt_path = Path(tmpdir) / "eha123-f1.txt"
            tif_path.write_bytes(b"image data")
            txt_path.write_text("caption text")

            figures = extractor.extract()
            assert len(figures) == 1
            assert figures[0].image_path == str(tif_path)
            browser.fetch_page.assert_not_called()

    def test_fetches_when_tif_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dom = etree.HTML(self._figure_html("eha123-f1"))
            browser = MagicMock()
            browser.fetch_page.return_value = self._figure_subpage_html("Test caption")
            browser.download_binary.return_value = b"image data"
            extractor = FigureExtractor(dom, tmpdir, browser, overwrite=False)

            txt_path = Path(tmpdir) / "eha123-f1.txt"
            txt_path.write_text("caption text")

            extractor.extract()
            browser.fetch_page.assert_called_once()

    def test_fetches_when_txt_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dom = etree.HTML(self._figure_html("eha123-f1"))
            browser = MagicMock()
            browser.fetch_page.return_value = self._figure_subpage_html("Test caption")
            browser.download_binary.return_value = b"image data"
            extractor = FigureExtractor(dom, tmpdir, browser, overwrite=False)

            tif_path = Path(tmpdir) / "eha123-f1.tif"
            tif_path.write_bytes(b"image data")

            extractor.extract()
            browser.fetch_page.assert_called_once()

    def test_fetches_when_both_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dom = etree.HTML(self._figure_html("eha123-f1"))
            browser = MagicMock()
            browser.fetch_page.return_value = self._figure_subpage_html("Test caption")
            browser.download_binary.return_value = b"image data"
            extractor = FigureExtractor(dom, tmpdir, browser, overwrite=False)

            extractor.extract()
            browser.fetch_page.assert_called_once()

    def test_overwrite_ignores_existing_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dom = etree.HTML(self._figure_html("eha123-f1"))
            browser = MagicMock()
            browser.fetch_page.return_value = self._figure_subpage_html("Test caption")
            browser.download_binary.return_value = b"image data"
            extractor = FigureExtractor(dom, tmpdir, browser, overwrite=True)

            tif_path = Path(tmpdir) / "eha123-f1.tif"
            txt_path = Path(tmpdir) / "eha123-f1.txt"
            tif_path.write_bytes(b"image data")
            txt_path.write_text("caption text")

            extractor.extract()
            browser.fetch_page.assert_called_once()


class TestTableExtractor:
    def _html_table(self, table_id: str) -> str:
        return f"""
        <html><body>
            <div data-content-id="{table_id}">
                <div class="table-wrap-title"><p class="chapter-para">Table Title</p></div>
                <div class="table-wrap-foot"><p class="chapter-para">Table Footer</p></div>
                <div class="table-modal">
                    <table><tr><td>Data</td></tr></table>
                </div>
            </div>
        </body></html>
        """

    def _graphic_table_html(self, table_id: str) -> str:
        return f"""
        <html><body>
            <div data-content-id="{table_id}">
                <div class="table-wrap-title"><p class="chapter-para">Table Title</p></div>
                <div class="table-wrap-foot"><p class="chapter-para">Table Footer</p></div>
                <div class="table-modal">
                    <img class="contentFigures" src="https://example.com/img.tif"/>
                </div>
                <a class="fig-view-orig" href="/table/1"></a>
            </div>
        </body></html>
        """

    def _graphic_subpage_html(self) -> str:
        return """
        <html><body>
            <img class="contentFigures" src="https://example.com/table.tif"/>
        </body></html>
        """

    def test_html_table_skips_when_both_json_and_extra_exist(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dom = etree.HTML(self._html_table("eha123-T1"))
            browser = MagicMock()
            extractor = TableExtractor(dom, tmpdir, browser, overwrite=False)

            json_path = Path(tmpdir) / "eha123-T1.json"
            extra_path = Path(tmpdir) / "eha123-T1_extra.json"
            json_path.write_text('{"0":{"0":"Data"}}')
            extra_path.write_text(json.dumps({"title_content": "T", "footer_content": "F"}))

            tables = extractor.extract()
            assert len(tables) == 1
            assert tables[0].data_path == str(json_path)

    def test_html_table_fetches_when_extra_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dom = etree.HTML(self._html_table("eha123-T1"))
            browser = MagicMock()
            extractor = TableExtractor(dom, tmpdir, browser, overwrite=False)

            json_path = Path(tmpdir) / "eha123-T1.json"
            json_path.write_text('{"0":{"0":"Data"}}')

            tables = extractor.extract()
            assert len(tables) == 1
            extra_path = Path(tmpdir) / "eha123-T1_extra.json"
            assert extra_path.exists()

    def test_graphic_table_skips_when_both_tif_and_extra_exist(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dom = etree.HTML(self._graphic_table_html("eha123-T1"))
            browser = MagicMock()
            extractor = TableExtractor(dom, tmpdir, browser, overwrite=False)

            tif_path = Path(tmpdir) / "eha123-T1.tif"
            extra_path = Path(tmpdir) / "eha123-T1_extra.json"
            tif_path.write_bytes(b"image data")
            extra_path.write_text(json.dumps({"title_content": "T", "footer_content": "F"}))

            tables = extractor.extract()
            assert len(tables) == 1
            assert tables[0].image_path == str(tif_path)
            browser.fetch_page.assert_not_called()

    def test_graphic_table_fetches_when_extra_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dom = etree.HTML(self._graphic_table_html("eha123-T1"))
            browser = MagicMock()
            browser.fetch_page.return_value = self._graphic_subpage_html()
            browser.download_binary.return_value = b"image data"
            extractor = TableExtractor(dom, tmpdir, browser, overwrite=False)

            tif_path = Path(tmpdir) / "eha123-T1.tif"
            tif_path.write_bytes(b"image data")

            extractor.extract()
            browser.fetch_page.assert_called_once()

    def test_overwrite_ignores_existing_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dom = etree.HTML(self._html_table("eha123-T1"))
            browser = MagicMock()
            extractor = TableExtractor(dom, tmpdir, browser, overwrite=True)

            json_path = Path(tmpdir) / "eha123-T1.json"
            extra_path = Path(tmpdir) / "eha123-T1_extra.json"
            json_path.write_text('{"0":{"0":"Data"}}')
            extra_path.write_text(json.dumps({"title_content": "T", "footer_content": "F"}))

            extractor.extract()

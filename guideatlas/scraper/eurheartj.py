import copy
import json
import logging
import os
from typing import Any

from bs4 import BeautifulSoup
from lxml import etree

from guideatlas.pipeline.config import config
from guideatlas.scraper.article_meta import extract_article_meta
from guideatlas.scraper.browser import BrowserFetcher
from guideatlas.scraper.cache import HtmlCache
from guideatlas.scraper.extractors import (
    FigureExtractor,
    ReferenceExtractor,
    TableExtractor,
)
from guideatlas.scraper.models import Article

logger = logging.getLogger(__name__)


class EurHeartScraper:
    """Scraper for European Heart Journal articles on Oxford Academic."""

    def __init__(
        self,
        url: str,
        output_folder: str,
        extract: set[str] | None = None,
        browser: BrowserFetcher | None = None,
        cache: HtmlCache | None = None,
        overwrite: bool = False,
    ) -> None:
        self._url = url
        self._output_path = output_folder
        self._extract = extract or {"body", "tables", "figures", "references"}
        self._browser = browser
        self._cache = cache or HtmlCache(output_folder)
        self._overwrite = overwrite

        self._html_content: str = ""
        self._dom: etree._Element = etree.Element("root")
        self._article: Article | None = None

    @property
    def browser(self) -> BrowserFetcher:
        if self._browser is None:
            self._browser = BrowserFetcher()
        return self._browser

    @property
    def cache(self) -> HtmlCache:
        return self._cache

    def scrape(self) -> Article:
        logger.info("Scraping started for European Heart Journal")

        try:
            os.makedirs(self._output_path, exist_ok=True)

            unique_code = ""
            for attempt in range(config.scraper.retries.html_fetch_retries):
                self._load_html()
                self._parse_html()
                try:
                    unique_code = self._extract_unique_code()
                    break
                except ValueError:
                    if attempt == config.scraper.retries.html_fetch_retries - 1:
                        raise
                    logger.warning(
                        "og:url not found in HTML, retrying fetch (%d/%d)",
                        attempt + 1,
                        config.scraper.retries.html_fetch_retries,
                    )

            output = self._initialize_output_folders(unique_code)

            title = self._extract_title()
            if "body" in self._extract:
                self._extract_text(output, title)
            if "tables" in self._extract:
                self._extract_tables(output)
            if "figures" in self._extract:
                self._extract_figures(output)
            if "references" in self._extract:
                self._extract_references(output)

            self._write_meta(output, title)

            self._article = Article(
                url=self._url,
                unique_code=unique_code,
                title=title,
            )

            logger.info("Scraping completed for European Heart Journal. Results saved.")
            return self._article

        except Exception as e:
            logger.exception("An error occurred during scraping: %s", str(e))
            raise

    # ---- Pipeline ----

    def _load_html(self) -> None:
        logger.info("Requesting HTML content: %s", self._url)
        html = self.browser.fetch_page(self._url)
        self.cache.save(self._url, html)
        self._html_content = html

    def _parse_html(self) -> None:
        logger.info("Converting HTML to XML")
        self._dom = etree.HTML(
            str(BeautifulSoup(self._html_content, "html.parser"))
        )

    def _initialize_output_folders(self, unique_code: str) -> str:
        subfolder = os.path.join(self._output_path, unique_code)
        figures_path = os.path.join(subfolder, "figures")
        tables_path = os.path.join(subfolder, "tables")

        os.makedirs(subfolder, exist_ok=True)
        os.makedirs(figures_path, exist_ok=True)
        os.makedirs(tables_path, exist_ok=True)

        return subfolder

    # ---- Unique Code ----

    def _extract_unique_code(self) -> str:
        res = self._dom.xpath('//*[@property="og:url"]')
        if not res:
            raise ValueError("Could not find og:url meta tag in page")
        content = res[0].get("content")
        if not content:
            raise ValueError("og:url meta tag has no content attribute")
        return content.split("/")[-1]

    # ---- Title ----

    def _extract_title(self) -> str:
        logger.info("Extracting title...")
        res = self._dom.xpath('.//div[contains(@class, "title-wrap")]//h1')
        if not res:
            raise ValueError("Could not find title in title-wrap div")
        title_element = res[0]
        for i_tag in list(title_element.iter("i")):
            parent = i_tag.getparent()
            if parent is not None:
                parent.remove(i_tag)
        title = "".join(title_element.itertext()).strip()
        logger.info("Title: %s", title)
        return title

    # ---- Meta ----

    def _write_meta(self, subfolder: str, title: str) -> None:
        """Write episode metadata (title, doi, publication dates) to meta.json."""
        meta: dict[str, Any] = {}
        if title:
            meta["title"] = title
        fields = extract_article_meta(self._html_content)
        for key in ("doi", "published_online", "published_print", "year"):
            if key in fields:
                meta[key] = fields[key]
        meta_path = os.path.join(subfolder, "meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
            f.write("\n")
        logger.info("Meta written: %s", meta_path)

    # ---- Body Text ----

    def _extract_text(self, subfolder: str, title: str) -> None:
        logger.info("Extracting text...")
        dom_copy = copy.deepcopy(self._dom)
        elements = self._select_body_elements(dom_copy)
        self._transform_body_elements(elements)

        text_path = os.path.join(subfolder, "body.txt")
        with open(text_path, "w", encoding="utf-8") as f:
            f.write(f"<h1>{title}</h1>\n")
            for element in elements:
                for text in element.itertext():
                    f.write(text)

        if self._article:
            self._article.body_path = text_path

    def _select_body_elements(self, dom: etree._Element) -> list[etree._Element]:
        return dom.xpath(
            """
            .//*[self::h2 or self::h3 or self::h4
            or self::div[contains(@data-content-id, '-T') or contains(@data-content-id, '-ILT')]
            or self::div[contains(@data-id, '-f')]
            or self::p[@class="chapter-para"
            and not(parent::span) and not(parent::td) and
            not(ancestor::table) and
            not(parent::div[contains(@class, "caption")])]]
            """
        )

    def _transform_body_elements(self, elements: list[etree._Element]) -> None:
        for element in elements:
            self._wrap_heading_tags(element)
            self._replace_table_placeholder(element)
            self._replace_figure_placeholder(element)
            self._resolve_inline_references(element)

    def _wrap_heading_tags(self, element: etree._Element) -> None:
        if element.tag in ("h2", "h3", "h4", "strong") and element.text is not None:
            element.text = f"\n<{element.tag}>{element.text}</{element.tag}>\n"
        if element.tag in ("h2", "h3", "h4", "strong") and element.tail is not None:
            element.tail = element.tail + f"</{element.tag}>"

    def _replace_table_placeholder(self, element: etree._Element) -> None:
        if element.tag == "div" and "data-content-id" in element.attrib:
            table_code = "\n[" + element.attrib["data-content-id"].split(" ")[0] + "]\n"
            element.clear()
            element.text = table_code

    def _replace_figure_placeholder(self, element: etree._Element) -> None:
        if element.tag == "div" and "data-id" in element.attrib:
            figure_code = "\n[" + element.attrib["data-id"].split(" ")[0] + "]\n"
            element.clear()
            element.text = figure_code

    def _resolve_inline_references(self, element: etree._Element) -> None:
        for ref in element.iterdescendants():
            if "class" not in ref.attrib:
                continue
            classes = ref.attrib["class"]
            if "link-ref" in classes and "data-open" in ref.attrib:
                ref.text = str(ref.attrib["data-open"].split(" "))
                for sep in ref.iterfind("sup"):
                    sep.text = ""
            if "xref-fig" in classes and "data-modal-source-id" in ref.attrib:
                ref.text = str(ref.attrib["data-modal-source-id"].split(" "))
            if "link-table" in classes and "data-open" in ref.attrib:
                ref.text = str(ref.attrib["data-open"].split(" "))

    # ---- Delegated Extraction ----

    def _extract_tables(self, subfolder: str) -> None:
        tables_path = os.path.join(subfolder, "tables")
        extractor = TableExtractor(self._dom, tables_path, self.browser, self._overwrite)
        extractor.extract()

    def _extract_figures(self, subfolder: str) -> None:
        figures_path = os.path.join(subfolder, "figures")
        extractor = FigureExtractor(self._dom, figures_path, self.browser, self._overwrite)
        extractor.extract()

    def _extract_references(self, subfolder: str) -> None:
        refs_path = os.path.join(subfolder, "references.json")
        extractor = ReferenceExtractor(self._dom, refs_path)
        refs = extractor.extract()
        extractor.save(refs)

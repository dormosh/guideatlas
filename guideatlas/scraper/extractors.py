import json
import logging
import os
from io import StringIO

import pandas as pd
import requests
from bs4 import BeautifulSoup
from lxml import etree

from guideatlas.scraper.browser import BrowserFetcher
from guideatlas.scraper.models import Figure, Reference, Table

logger = logging.getLogger(__name__)

BASE_URL = "https://academic.oup.com"
REQUEST_TIMEOUT = 30


def _get_figure_image_url(html_content: str) -> str | None:
    soup_figure = BeautifulSoup(html_content, "html.parser")
    dom_figure = etree.HTML(str(soup_figure))
    res_image_anchors = dom_figure.xpath(
        """.//*[self::a[contains(@class, "fig-view-orig")]]"""
    )
    if not res_image_anchors:
        return None
    return res_image_anchors[0].attrib["href"]


def _get_table_image_url(html_content: str) -> str | None:
    soup_figure = BeautifulSoup(html_content, "html.parser")
    dom_figure = etree.HTML(str(soup_figure))
    res_image_anchors = dom_figure.xpath(
        """.//*[self::img[contains(@class, "contentFigures")]]"""
    )
    if not res_image_anchors:
        return None
    return res_image_anchors[0].attrib["src"]


def _download_image(
    url: str,
    dest_path: str,
    browser: BrowserFetcher | None = None,
    referer: str | None = None,
) -> bool:
    if url.startswith("/"):
        url = BASE_URL + url

    try:
        if browser is not None:
            content = browser.download_binary(
                url,
                timeout=REQUEST_TIMEOUT,
                referer=referer,
            )
            if content is None:
                return False
        else:
            request_headers = {"Referer": referer} if referer else None
            resp = requests.get(
                url,
                headers=request_headers,
                timeout=REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
            content = resp.content

        with open(dest_path, "wb") as f:
            f.write(content)
        return True
    except requests.RequestException as e:
        logger.error("Failed to download image from %s: %s", url, e)
        return False


def _should_skip(dest_path: str, overwrite: bool) -> bool:
    """Return True if the file exists, is non-empty, and overwrite is False."""
    if overwrite:
        return False
    if not os.path.exists(dest_path):
        return False
    return os.path.getsize(dest_path) != 0


class TableExtractor:
    """Extract tables from an lxml DOM and save to disk."""

    def __init__(
        self,
        dom: etree._Element,
        output_path: str,
        browser: BrowserFetcher,
        overwrite: bool = False,
    ) -> None:
        self._dom = dom
        self._output_path = output_path
        self._browser = browser
        self._overwrite = overwrite

    def extract(self) -> list[Table]:
        logger.info("Extracting tables...")
        containers = self._dom.xpath(
            """.//*[self::div[contains(@data-content-id, '-T') or contains(@data-content-id, '-ILT')]]"""
        )
        tables: list[Table] = []
        for element in containers:
            if "data-content-id" not in element.attrib:
                continue
            table = self._process_container(element)
            if table is not None:
                tables.append(table)
        return tables

    def _process_container(self, container: etree._Element) -> Table | None:
        table_id = container.attrib["data-content-id"]
        logger.info("Extracting table %s", table_id)

        table = Table(table_id=table_id)
        table.title = self._extract_table_title(container)
        table.footer = self._extract_table_footer(container)

        table_element = container.xpath('.//div[contains(@class, "table-modal")]')

        if not table_element:
            graphic_imgs = container.xpath(
                './/*[self::img[contains(@class, "contentFigures")]]'
            )
            if graphic_imgs:
                logger.info("Table %s is graphic (no table-modal)", table_id)
                self._handle_graphic_table(container, table)
                self._save_metadata(table)
                return table
            logger.warning("No table-modal or graphic image found for %s", table_id)
            return None

        figure_table_element = (
            table_element[0].xpath('.//*[self::img[contains(@class, "contentFigures")]]')
            or table_element[0].xpath(".//inline-graphic")
        )

        if figure_table_element:
            self._handle_graphic_table(container, table)
        else:
            self._handle_html_table(table_element[0], table)

        self._save_metadata(table)
        return table

    def _handle_graphic_table(
        self, container: etree._Element, table: Table
    ) -> None:
        logger.info("Table %s is graphic", table.table_id)
        tif_path = os.path.join(self._output_path, table.table_id + ".tif")
        extra_path = os.path.join(self._output_path, table.table_id + "_extra.json")
        if not self._overwrite and _should_skip(tif_path, False) and _should_skip(extra_path, False):
            logger.info("Skipping existing graphic table %s", table.table_id)
            table.image_path = tif_path
            return

        hrefs = container.xpath(
            './/a[contains(@class, "fig-view-orig")]/@href'
        )
        if not hrefs:
            logger.warning("No graphic href found for table %s", table.table_id)
            return

        figure_url = BASE_URL + hrefs[0].strip()
        page_html = self._browser.fetch_page(figure_url)
        image_url = _get_table_image_url(page_html)
        if not image_url:
            logger.warning("No image anchor found for table %s", table.table_id)
            return

        if _download_image(
            image_url,
            tif_path,
            browser=self._browser,
            referer=figure_url,
        ):
            table.image_path = tif_path

    def _handle_html_table(
        self, table_element: etree._Element, table: Table
    ) -> None:
        json_path = os.path.join(self._output_path, table.table_id + ".json")
        extra_path = os.path.join(self._output_path, table.table_id + "_extra.json")
        if not self._overwrite and _should_skip(json_path, False) and _should_skip(extra_path, False):
            logger.info("Skipping existing HTML table %s", table.table_id)
            table.data_path = json_path
            return

        raw_html = etree.tostring(
            table_element, encoding="unicode", pretty_print=True
        )
        try:
            dfs = pd.read_html(StringIO(raw_html))
        except (ValueError, FileNotFoundError):
            logger.warning(
                "Could not parse HTML table for %s", table.table_id
            )
            return

        if not dfs:
            logger.warning(
                "No tables found in parsed content for %s", table.table_id
            )
            return

        dfs[0].to_json(json_path, indent=2)
        table.data_path = json_path

    def _extract_table_title(self, container: etree._Element) -> str:
        el = container.xpath('.//div[contains(@class, "table-wrap-title")]')
        if not el:
            return ""
        p = el[0].xpath('.//p[@class="chapter-para"]')
        if not p:
            return ""
        return "".join(p[0].itertext())

    def _extract_table_footer(self, container: etree._Element) -> str:
        el = container.xpath('.//div[contains(@class, "table-wrap-foot")]')
        if not el:
            return ""
        p = el[0].xpath('.//p[@class="chapter-para"]')
        if not p:
            return ""
        return "".join(p[0].itertext())

    def _save_metadata(self, table: Table) -> None:
        data = {
            "title_content": table.title,
            "footer_content": table.footer,
        }
        path = os.path.join(self._output_path, table.table_id + "_extra.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)


class FigureExtractor:
    """Extract figures from an lxml DOM and save to disk."""

    def __init__(
        self,
        dom: etree._Element,
        output_path: str,
        browser: BrowserFetcher,
        overwrite: bool = False,
    ) -> None:
        self._dom = dom
        self._output_path = output_path
        self._browser = browser
        self._overwrite = overwrite

    def extract(self) -> list[Figure]:
        logger.info("Extracting figures...")
        containers = self._dom.xpath(
            """.//*[self::div[contains(@data-id, '-f')]]"""
        )
        figures: list[Figure] = []
        for element in containers:
            if "data-id" not in element.attrib:
                continue
            if "video" in element.attrib.get("class", ""):
                continue
            figure = self._process_container(element)
            if figure is not None:
                figures.append(figure)
        return figures

    def _process_container(self, element: etree._Element) -> Figure | None:
        figure_id = element.attrib["data-id"].lower()
        logger.info("Extracting figure %s", figure_id)

        tif_path = os.path.join(self._output_path, figure_id + ".tif")
        txt_path = os.path.join(self._output_path, figure_id + ".txt")

        if not self._overwrite and _should_skip(tif_path, False) and _should_skip(txt_path, False):
            logger.info("Skipping existing figure %s (both .tif and .txt present)", figure_id)
            figure = Figure(figure_id=figure_id)
            figure.image_path = tif_path
            return figure

        path_from_xml = element.xpath(".//*[@data-path-from-xml]/@data-path-from-xml")
        if not path_from_xml:
            logger.warning("No data-path-from-xml found for figure %s", figure_id)
            return None

        escaped_path = path_from_xml[0].replace("'", "\\'")
        xpath_query = f".//*[self::a[@data-path-from-xml='{escaped_path}']]"
        res_figures = element.xpath(xpath_query)
        if not res_figures:
            logger.warning("Figure not found for %s", figure_id)
            return None

        figure_url = BASE_URL + res_figures[0].attrib["href"]
        page_html = self._browser.fetch_page(figure_url)

        figure = Figure(figure_id=figure_id)
        figure.caption = self._extract_caption(page_html, figure_id)
        self._download_figure_image(page_html, figure, figure_url)
        return figure

    def _extract_caption(self, html_content: str, figure_id: str) -> str:
        soup = BeautifulSoup(html_content, "html.parser")
        dom = etree.HTML(str(soup))
        captions = dom.xpath(
            ".//*[self::div[contains(@class, 'caption')]]"
        )
        if captions:
            path = os.path.join(self._output_path, figure_id + ".txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write("".join(captions[0].itertext()))
            return "".join(captions[0].itertext())
        return ""

    def _download_figure_image(
        self, html_content: str, figure: Figure, referer: str
    ) -> None:
        image_url = _get_figure_image_url(html_content)
        if not image_url:
            logger.warning("No image anchor found for figure %s", figure.figure_id)
            return

        dest_path = os.path.join(self._output_path, figure.figure_id + ".tif")
        if _download_image(
            image_url,
            dest_path,
            browser=self._browser,
            referer=referer,
        ):
            figure.image_path = dest_path


class ReferenceExtractor:
    """Extract references from an lxml DOM."""

    def __init__(
        self,
        dom: etree._Element,
        output_path: str,
    ) -> None:
        self._dom = dom
        self._output_path = output_path

    def extract(self) -> list[Reference]:
        logger.info("Extracting references...")
        ref_divs = self._dom.xpath(
            """.//div[contains(@class, "ref-list")]/child::div"""
        )
        references: list[Reference] = []
        for div in ref_divs:
            ref = self._parse_entry(div)
            if ref is not None:
                references.append(ref)
        return references

    def _parse_entry(self, div: etree._Element) -> Reference | None:
        nested = div.xpath('.//div[contains(@class, "ref-content")]')
        if not nested:
            return None

        content_id = div.get("content-id")
        text_parts: list[str] = []
        doi_parts: list[list[str]] = []
        pub_parts: list[list[str]] = []

        for nd in nested:
            text_parts.append(
                "".join(
                    nd.xpath(
                        './/text()[not(ancestor::div[contains(@class, "citation-links")])]'
                    )
                )
            )
            doi_parts.append(
                nd.xpath('.//div[contains(@class, "crossref-doi")]//a/@href')
            )
            pub_parts.append(
                nd.xpath('.//div[contains(@class, "pub-id")]//a/@href')
            )

        return Reference(
            content_id=content_id,
            text="".join(text_parts),
            doi=[h for sublist in doi_parts for h in sublist],
            pub=[h for sublist in pub_parts for h in sublist],
        )

    def save(self, references: list[Reference]) -> None:
        path = self._output_path
        with open(path, "w", encoding="utf-8") as f:
            entries = [
                {
                    "content_id": r.content_id,
                    "text": r.text,
                    "doi": r.doi,
                    "pub": r.pub,
                }
                for r in references
            ]
            json.dump(entries, f, indent=2)

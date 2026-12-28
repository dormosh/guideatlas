import argparse
import logging
import os
import sys
import time

from guideatlas.pipeline.config import PROJECT_ROOT, config
from guideatlas.scraper.browser import BrowserFetcher, CloudflareBypassError
from guideatlas.scraper.eurheartj import EurHeartScraper

logging.basicConfig(
    filename=str(PROJECT_ROOT / "app.log"),
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s]: %(message)s",
)
logger = logging.getLogger(__name__)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Process URLs and save output.")
    parser.add_argument(
        "--urls", required=True, type=str, help="txt file with urls to process"
    )
    parser.add_argument(
        "--output", required=True, type=str, help="Output file path"
    )
    parser.add_argument(
        "--extract",
        type=str,
        default="body,tables,figures,references",
        help="Comma-separated list of what to extract: body,tables,figures,references (default: all)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download existing tables and figures instead of skipping",
    )
    return parser.parse_args(argv)


def _validate_args(args: argparse.Namespace) -> None:
    if not os.path.isfile(args.urls):
        logger.error("URLs file not found: %s", args.urls)
        sys.exit(1)

    valid_options = {"body", "tables", "figures", "references"}
    extract_set = set(args.extract.split(","))
    invalid = extract_set - valid_options
    if invalid:
        logger.error("Invalid extract options: %s. Valid: %s", invalid, valid_options)
        sys.exit(1)


def _load_urls(path: str) -> list[str]:
    with open(path, encoding="utf-8") as file:
        return file.read().splitlines()


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    _validate_args(args)

    logger.info("Application started.")

    urls = _load_urls(args.urls)
    output_folder = args.output
    extract = set(args.extract.split(","))

    browser = BrowserFetcher()

    try:
        total = len(urls)
        success = 0
        failed = 0

        for i, url in enumerate(urls, 1):
            logger.info("Processing URL %d/%d: %s", i, total, url)
            print(f"\r{i}/{total}  ", end="", flush=True)
            scraped = False
            for retry in range(config.scraper.retries.url_max_retries):
                try:
                    scraper = EurHeartScraper(
                        url, output_folder, extract, browser=browser, overwrite=args.overwrite
                    )
                    article = scraper.scrape()
                    logger.info(
                        "Scraping completed for URL %d/%d: %s", i, total, article.title
                    )
                    success += 1
                    scraped = True
                    break
                except CloudflareBypassError as e:
                    logger.error(
                        "Cloudflare bypass failed for URL %d/%d: %s (retry %d/%d) — %s",
                        i,
                        total,
                        url,
                        retry + 1,
                        config.scraper.retries.url_max_retries,
                        str(e),
                    )
                except Exception as e:
                    logger.exception(
                        "Failed to scrape URL %d/%d: %s — %s", i, total, url, str(e)
                    )
                    failed += 1
                    break

            if not scraped and retry == config.scraper.retries.url_max_retries - 1:
                failed += 1
            if i < total:
                time.sleep(3)

        print()
        logger.info(
            "All URLs processed. Total: %d, Success: %d, Failed: %d",
            total,
            success,
            failed,
        )

    finally:
        browser.close()


if __name__ == "__main__":
    main()

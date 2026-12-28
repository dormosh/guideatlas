"""Backfill meta.json for existing episodes from cached article HTML.

For each episode folder in the data dir, finds the cached raw HTML file
whose ``citation_doi`` matches the episode code (latest mtime wins), and
writes ``<episode>/meta.json`` with:

    title            -- from the body.txt <h1> tag
    doi              -- citation_doi meta tag
    published_online -- article datePublished from JSON-LD (online-first)
    published_print  -- citation_publication_date meta tag
    year             -- online-first year, falling back to print year

Usage:
    python -m guideatlas.tools.backfill_meta [data_dir] [--force]

Defaults to the repo's ``output/`` data dir. Episodes that already have a
meta.json are skipped unless --force is given.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from guideatlas.pipeline import DATA_DIR
from guideatlas.pipeline.graph_builder import extract_title
from guideatlas.scraper.article_meta import doi_from_html, extract_article_meta

_META_KEY_ORDER = ("doi", "published_online", "published_print", "year")


def find_cached_html_map(data_dir: Path) -> dict[str, Path]:
    """Map DOI suffix -> cached HTML path (latest mtime wins)."""
    candidates: dict[str, tuple[float, Path]] = {}
    for path in sorted(data_dir.glob("*.html")):
        try:
            html = path.read_text(encoding="utf-8")
        except OSError:
            continue
        doi = doi_from_html(html)
        if not doi:
            continue
        suffix = doi.rstrip("/").split("/")[-1]
        mtime = path.stat().st_mtime
        current = candidates.get(suffix)
        if current is None or mtime > current[0]:
            candidates[suffix] = (mtime, path)
    return {suffix: path for suffix, (_, path) in candidates.items()}


def backfill_episode(episode_dir: Path, html_path: Path) -> dict[str, Any]:
    """Write meta.json for one episode from its cached HTML file."""
    html = html_path.read_text(encoding="utf-8")
    meta = extract_article_meta(html)

    body_path = episode_dir / "body.txt"
    title = None
    if body_path.exists():
        title = extract_title(body_path.read_text(encoding="utf-8"))

    ordered: dict[str, Any] = {}
    if title:
        ordered["title"] = title
    for key in _META_KEY_ORDER:
        if key in meta:
            ordered[key] = meta[key]

    meta_path = episode_dir / "meta.json"
    meta_path.write_text(
        json.dumps(ordered, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return ordered


def main() -> int:
    args = sys.argv[1:]
    force = "--force" in args
    args = [a for a in args if a != "--force"]
    data_dir = Path(args[0]) if args else DATA_DIR

    if not data_dir.is_dir():
        print(f"Data directory not found: {data_dir}", file=sys.stderr)
        return 1

    html_map = find_cached_html_map(data_dir)
    episodes = sorted(
        d for d in data_dir.iterdir() if d.is_dir() and (d / "body.txt").exists()
    )
    if not episodes:
        print(f"No episode folders found in {data_dir}", file=sys.stderr)
        return 1

    written = skipped = missing = 0
    for episode_dir in episodes:
        if (episode_dir / "meta.json").exists() and not force:
            skipped += 1
            print(f"{episode_dir.name}: skipped (meta.json exists)")
            continue
        html_path = html_map.get(episode_dir.name)
        if html_path is None:
            missing += 1
            print(
                f"{episode_dir.name}: no cached HTML with matching doi",
                file=sys.stderr,
            )
            continue
        meta = backfill_episode(episode_dir, html_path)
        written += 1
        print(
            f"{episode_dir.name}: meta.json (year {meta.get('year', '?')}, "
            f"from {html_path.name})"
        )

    print(
        f"\n{written} written, {skipped} skipped, {missing} missing "
        f"({len(episodes)} episodes total)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

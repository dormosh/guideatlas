"""Pipeline runner — orchestrates scrape, convert, and graph stages."""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

from guideatlas.pipeline.config import DATA_DIR
from guideatlas.pipeline.converter import run_convert
from guideatlas.pipeline.graph_builder import run_graph

logger = logging.getLogger(__name__)


def _run_scrape(
    urls: str,
    output: str,
    extract: str,
    overwrite: bool,
) -> None:
    """Run the scraper via subprocess."""
    logger.info("=== Stage: Scrape ===")
    cmd = [
        sys.executable,
        "-m",
        "guideatlas.scraper",
        "--urls",
        urls,
        "--output",
        output,
        "--extract",
        extract,
    ]
    if overwrite:
        cmd.append("--overwrite")

    result = subprocess.run(cmd)
    if result.returncode != 0:
        logger.error("Scrape stage failed with exit code %d", result.returncode)
        sys.exit(result.returncode)


def _run_convert(
    data_dir: Path,
    overwrite: bool,
    episodes: list[str] | None = None,
) -> None:
    """Run the conversion stage."""
    run_convert(data_dir=data_dir, overwrite=overwrite, episodes=episodes)


def _parse_episodes(value: str | None) -> list[str] | None:
    """Parse a comma-separated episode list (None/empty = all episodes)."""
    if not value:
        return None
    episodes = [e.strip() for e in value.split(",") if e.strip()]
    return episodes or None


def _run_graph(
    data_dir: Path,
    output_dir: Path | None,
    episode: str | None,
    embed: bool = False,
    overwrite: bool = False,
) -> None:
    """Run the graph building stage."""
    run_graph(
        data_dir=data_dir,
        output_dir=output_dir,
        episode=episode,
        embed=embed,
        overwrite=overwrite,
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ESC Guidelines pipeline: scrape -> convert -> graph"
    )

    sub = parser.add_subparsers(dest="stage", help="Pipeline stage to run")

    # scrape
    p_scrape = sub.add_parser("scrape", help="Scrape articles from Oxford Academic")
    p_scrape.add_argument("--urls", required=True, help="Path to URLs file")
    p_scrape.add_argument(
        "--output",
        default=str(DATA_DIR),
        help=f"Output directory (default: {DATA_DIR})",
    )
    p_scrape.add_argument(
        "--extract",
        default="body,tables,figures,references",
        help="Comma-separated list: body,tables,figures,references",
    )
    p_scrape.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download existing articles",
    )

    # convert
    p_convert = sub.add_parser("convert", help="Convert TIF/JPG/JSON to markdown")
    p_convert.add_argument(
        "--data-dir",
        default=str(DATA_DIR),
        help=f"Data directory (default: {DATA_DIR})",
    )
    p_convert.add_argument(
        "--episode",
        default=None,
        help="Comma-separated list of episode IDs to convert (default: all)",
    )
    p_convert.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate existing markdown files",
    )

    # graph
    p_graph = sub.add_parser("graph", help="Build node graphs from parsed data")
    p_graph.add_argument(
        "--data-dir",
        default=str(DATA_DIR),
        help=f"Data directory (default: {DATA_DIR})",
    )
    p_graph.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for JSON files",
    )
    p_graph.add_argument(
        "--episode",
        default=None,
        help="Process a single episode folder by name",
    )
    p_graph.add_argument(
        "--embed",
        action="store_true",
        help="Compute embeddings for semantic search",
    )
    p_graph.add_argument(
        "--overwrite",
        action="store_true",
        help="Force rebuild and re-embed existing graphs",
    )

    # all
    p_all = sub.add_parser("all", help="Run all stages sequentially")
    p_all.add_argument("--urls", required=True, help="Path to URLs file")
    p_all.add_argument(
        "--output",
        default=str(DATA_DIR),
        help=f"Output directory (default: {DATA_DIR})",
    )
    p_all.add_argument(
        "--extract",
        default="body,tables,figures,references",
        help="Comma-separated list: body,tables,figures,references",
    )
    p_all.add_argument(
        "--overwrite",
        action="store_true",
        help="Force re-download and re-convert",
    )
    p_all.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for graph JSON files",
    )
    p_all.add_argument(
        "--episode",
        default=None,
        help="Comma-separated list of episode IDs to convert and build graphs for (default: all)",
    )
    p_all.add_argument(
        "--embed",
        action="store_true",
        help="Compute embeddings for semantic search",
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    args = _parse_args(argv)

    if not args.stage:
        print("Specify a stage: scrape, convert, graph, or all")
        sys.exit(1)

    if args.stage == "scrape":
        _run_scrape(
            urls=args.urls,
            output=args.output,
            extract=args.extract,
            overwrite=args.overwrite,
        )

    elif args.stage == "convert":
        _run_convert(
            data_dir=Path(args.data_dir),
            overwrite=args.overwrite,
            episodes=_parse_episodes(args.episode),
        )

    elif args.stage == "graph":
        _run_graph(
            data_dir=Path(args.data_dir),
            output_dir=Path(args.output_dir) if args.output_dir else None,
            episode=args.episode,
            embed=args.embed,
            overwrite=args.overwrite,
        )

    elif args.stage == "all":
        data_dir = Path(args.output)

        _run_scrape(
            urls=args.urls,
            output=args.output,
            extract=args.extract,
            overwrite=args.overwrite,
        )

        _run_convert(
            data_dir=data_dir,
            overwrite=args.overwrite,
            episodes=_parse_episodes(args.episode),
        )

        for name in _parse_episodes(args.episode) or [""]:
            _run_graph(
                data_dir=data_dir,
                output_dir=Path(args.output_dir) if args.output_dir else None,
                episode=name or None,
                embed=args.embed,
                overwrite=args.overwrite,
            )


if __name__ == "__main__":
    main()

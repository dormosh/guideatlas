"""MCP server for querying ESC guidelines node graphs.

Available tools:
    - list_guidelines: discover loaded guidelines and episode IDs
    - get_toc:         nested table of contents for a guideline (or all)
    - get_node:        full node dict by ID
    - get_children:    lightweight direct children of a node
    - search:          hybrid BM25 + semantic search across nodes
    - get_context:     node with N levels of children embedded
    - get_subtree:     entire recursive branch from a node
    - list_tables:     flat list of all tables (JSON or CSV)
    - list_figures:    flat list of all figures (JSON or CSV)

The server also exposes GET /images/<episode>/… — plain-HTTP endpoints
that serve figure/table image files, so the 'image' field in node and
list responses is a directly fetchable URL for any downstream client.
"""

from __future__ import annotations

import copy
import csv
import io
import json
import logging
import os
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Annotated, Any

import anyio
from fastmcp import Context, FastMCP
from fastmcp.server.dependencies import get_http_request
from fastmcp.server.lifespan import lifespan
from mcp.types import ToolAnnotations
from openai import OpenAI
from pydantic import Field
from starlette.requests import Request
from starlette.responses import FileResponse, Response

from guideatlas.pipeline.config import DATA_DIR, GUIDE_DIR, config
from guideatlas.pipeline.embedding import create_embedder
from guideatlas.pipeline.guideline_store import GuidelineStore

logger = logging.getLogger(__name__)

READ_ONLY = ToolAnnotations(
    read_only_hint=True,
    idempotent_hint=True,
    open_world_hint=False,
)

# ------------------------------------------------------------------
# Parameter type aliases with descriptions
# ------------------------------------------------------------------

Episode = Annotated[
    str | None,
    Field(
        default=None,
        description=(
            "Guideline episode ID (e.g. 'ehab368'). Omit to search/list "
            "across all loaded guidelines."
        ),
    ),
]

NodeId = Annotated[
    str,
    Field(
        description=(
            "Node ID within the guideline graph (e.g. 'sec_008_1_preamble', "
            "'chk_045_01', 'tbl_ehab368-T2', 'fig_ehab368-f1')."
        )
    ),
]

SearchDepth = Annotated[
    int | None,
    Field(
        default=None,
        description="Match only nodes at this tree depth (0 = root).",
    ),
]

SearchLevel = Annotated[
    int | None,
    Field(
        default=None,
        description="Match only nodes at this heading level (1 = top section).",
    ),
]

SearchLimit = Annotated[
    int,
    Field(
        default=10,
        ge=1,
        description="Maximum number of results to return (default: 10).",
    ),
]

SearchNodeType = Annotated[
    str | None,
    Field(
        default=None,
        description=(
            "Filter by node type: 'section', 'chunk', 'table', or 'figure'."
        ),
    ),
]

ContextDepth = Annotated[
    int,
    Field(
        default=1,
        ge=0,
        le=5,
        description=(
            "How many levels of children to embed (0 = node only, "
            "1 = direct children, up to 5)."
        ),
    ),
]

ResponseType = Annotated[
    str,
    Field(
        default="json",
        description=(
            "Output format: 'json' for structured JSON, 'csv' for "
            "compact CSV (saves ~50% tokens on tabular data)."
        ),
    ),
]


@lifespan
async def graph_lifespan(
    server: FastMCP[Any],
) -> AsyncGenerator[dict[str, Any], None]:
    """Load all node graphs and the embedder once at server startup."""
    graph_dir = Path(os.environ.get("NODE_GRAPH_DIR", str(GUIDE_DIR)))
    embedder: OpenAI | None = None
    try:
        embedder = create_embedder()
    except Exception:
        logger.warning("Embedding endpoint unavailable; search will use naive fallback")
    store = GuidelineStore.from_dir(graph_dir, embedder=embedder)
    try:
        yield {"store": store}
    finally:
        if embedder:
            await anyio.to_thread.run_sync(embedder.close)


mcp = FastMCP(
    "GuideAtlas",
    instructions=(
        "Navigate ESC clinical guidelines as hierarchical node graphs. "
        "Use list_guidelines() to see available guidelines. "
        "Use get_toc() to explore structure, list_tables() / list_figures() "
        "to enumerate tables and figures, search() to find topics, "
        "then get_node() or get_context() to retrieve content. "
        "Most tools accept an optional 'episode' parameter to target a "
        "specific guideline. Omit it to search across all guidelines. "
        "Figure and graphic-table nodes expose an 'image' field: a "
        "directly fetchable HTTP URL for the rendered image, served by "
        "this server. All tools are read-only."
    ),
    lifespan=graph_lifespan,
)


@mcp.custom_route("/images/{rel:path}", methods=["GET"])
async def serve_image(request: Request) -> Response:
    """Serve figure/table image files over plain HTTP.

    The URL path is relative to the data directory
    (``<episode>/figures/<id>.jpg``); see ``_resolve_image_path`` for the
    security checks (no traversal, ``.jpg`` only, must exist).
    """
    candidate = _resolve_image_path(request.path_params["rel"])
    if candidate is None:
        return Response(status_code=404)
    return FileResponse(candidate, media_type="image/jpeg")


# ------------------------------------------------------------------
# Tools
# ------------------------------------------------------------------


@mcp.tool(annotations=READ_ONLY)
def list_guidelines(ctx: Context) -> list[dict[str, Any]]:
    """List all available ESC clinical guidelines with metadata.

    Use this first to discover which guidelines are loaded and their
    episode IDs. Pass the episode ID to other tools to scope queries.

    Returns:
        A list of guideline dicts. Each contains:
        - 'episode': str — the episode ID (e.g. 'ehab368')
        - 'title': str — human-readable guideline title
        - 'graph_path': str — path to the node graph JSON file
        - 'total_nodes': int — total node count (if available)
        - 'sections': int — section count (if available)
        - 'tables': int — table count (if available)
        - 'figures': int — figure count (if available)

    Example:
        [{"episode": "ehab368", "title": "2023 ACS Guidelines",
          "total_nodes": 120, "sections": 45, "tables": 18, "figures": 12}]
    """
    store: GuidelineStore = ctx.lifespan_context["store"]
    return store.summaries()


@mcp.tool(annotations=READ_ONLY)
def get_toc(
    episode: Episode = None,
    ctx: Context | None = None,
) -> list[dict[str, Any]]:
    """Return the table of contents as a nested tree.

    If *episode* is provided, return the TOC for that guideline only.
    If omitted, return a combined TOC with all guidelines as root entries.

    Returns:
        A nested list of dicts. Each dict contains:
        - 'id': str — node ID
        - 'type': str — node type ('section', 'table', 'figure')
        - 'title': str — section title
        - 'children': list — nested subsections (if any)

    Example:
        [{"id": "guideline_ehab368", "type": "guideline",
          "title": "2023 ACS Guidelines",
          "children": [{"id": "ehab368-S1", "type": "section",
                        "title": "Executive Summary", "children": [...]}]}]
    """
    assert ctx is not None
    store: GuidelineStore = ctx.lifespan_context["store"]
    return store.get_toc(episode=episode)


@mcp.tool(annotations=READ_ONLY)
def get_node(
    node_id: NodeId,
    episode: Episode = None,
    ctx: Context | None = None,
) -> dict[str, Any] | None:
    """Return the full node dict by ID.

    Retrieves the complete node including all content fields.
    If *episode* is provided, look up in that guideline only.
    If omitted, search across all guidelines.

    Returns:
        The full node dict with 'id', 'type', 'title', 'content',
        'children', 'parent_id', etc. Returns None if not found.
        Table and figure content include the document 'number'
        (when present on the graph) and, when an image exists, an
        'image' field holding a directly fetchable HTTP URL served by
        this server.

    Example:
        {"id": "ehab368-S1", "type": "section", "title": "Executive Summary",
         "content": {"text": "The burden of coronary..."},
         "children": ["ehab368-S1.1", "ehab368-S1.2"]}

        {"id": "tbl_ehab368-T6", "type": "table", "title": "Recommendations",
         "content": {"table_id": "ehab368-T6", "number": 6,
                     "markdown": "...", "footer_content": ""}}
    """
    assert ctx is not None
    store: GuidelineStore = ctx.lifespan_context["store"]
    result = store.get_node(node_id, episode=episode)
    if result:
        result = copy.deepcopy(result)
        _apply_image_urls(result, _image_base_url())
    return result


@mcp.tool(annotations=READ_ONLY)
def get_children(
    node_id: NodeId,
    episode: Episode = None,
    ctx: Context | None = None,
) -> list[dict[str, Any]]:
    """Return summary dicts for the direct children of a node.

    Useful for drilling down into a section without loading full content.
    Requires *episode* when node IDs may overlap across guidelines.

    Returns:
        A list of lightweight child dicts with 'id', 'type', 'title'.
        Empty list if node has no children or is not found.

    Example:
        [{"id": "ehab368-S1.1", "type": "section", "title": "Epidemiology"},
         {"id": "ehab368-S1.2", "type": "section", "title": "Pathophysiology"}]
    """
    assert ctx is not None
    store: GuidelineStore = ctx.lifespan_context["store"]
    return store.get_children(node_id, episode=episode)


@mcp.tool(annotations=READ_ONLY, timeout=60.0)
async def search(
    query: Annotated[
        str,
        Field(description="Free-text search query (e.g. 'percutaneous coronary intervention')."),
    ],
    episode: Episode = None,
    node_type: SearchNodeType = None,
    depth: SearchDepth = None,
    level: SearchLevel = None,
    limit: SearchLimit = 10,
    ctx: Context | None = None,
) -> list[dict[str, Any]]:
    """Search nodes by title and content text.

    Hybrid retrieval: candidates are ranked with BM25 (lexical) and,
    when embeddings are available, with cosine similarity (semantic);
    the two rankings are fused with Reciprocal Rank Fusion. Without
    embeddings, BM25 alone is used. Every hit is scored. If *episode* is
    provided, search within that guideline only. If omitted, one global
    ranking over every node of every guideline is produced and ranked
    globally by fused score.

    Returns:
        A list of result dicts sorted by score (descending). Each contains:
        - 'id': str — matching node ID
        - 'type': str — node type
        - 'title': str — node title
        - 'path': str — breadcrumb path to the node
        - 'depth': int — tree depth
        - 'level': int — heading level
        - 'score': float — relative confidence within the returned result
          set (1.0 = top hit; min-max normalized fused RRF score)
        - 'semantic_score': float — raw cosine similarity (only for hits
          backed by a node embedding)
        - 'text': str — full raw chunk text (chunk hits only)
        - 'number': int — document table/figure number (table and figure
          hits only, when present)
        - 'section_id' / 'section_title': str — parent section of chunk hits
        - 'section': dict {id, title, children, total_children} — parent
          section menu on the top few chunk hits (default 10)
        - 'children': list — child menu (id/type/title) on the top few
          section hits (default 10), plus 'total_children'
        - 'episode': str — guideline ID (only in cross-guideline search)

    Example:
        [{"id": "ehab368-S3.2", "type": "section",
          "title": "Percutaneous Coronary Intervention",
          "path": "ehab368-S3 > ehab368-S3.2",
          "depth": 2, "level": 2, "score": 1.0,
          "semantic_score": 0.87, "children": [...]}]
    """
    assert ctx is not None
    store: GuidelineStore = ctx.lifespan_context["store"]
    return store.search(
        query,
        episode=episode,
        node_type=node_type,
        depth=depth,
        level=level,
        limit=limit,
    )


@mcp.tool(annotations=READ_ONLY)
def get_context(
    node_id: NodeId,
    episode: Episode = None,
    depth: ContextDepth = 1,
    ctx: Context | None = None,
) -> dict[str, Any] | None:
    """Return a node with its children embedded up to N levels.

    Use this to get a node plus nearby context without loading the
    entire subtree. Set *depth* to 0 for the node only, 1 for direct
    children, up to 5 for deeper context.

    If *episode* is provided, look up in that guideline only.
    If omitted, search across all guidelines.

    Returns:
        A nested dict with 'id', 'type', 'title', 'content', and
        'children' (if depth > 0). Returns None if not found.
        Table and figure content include the document 'number'
        (when present on the graph) and, when an image exists, an
        'image' field holding a directly fetchable HTTP URL served by
        this server.

    Example:
        {"id": "ehab368-S3", "type": "section",
         "title": "Management of ACS",
         "content": {"text": "ACS encompasses..."},
         "children": [{"id": "ehab368-S3.1", "type": "section",
                       "title": "Initial Assessment",
                       "content": {"text": "All patients..."}}]}
    """
    assert ctx is not None
    store: GuidelineStore = ctx.lifespan_context["store"]
    result = store.get_context(node_id, episode=episode, depth=depth)

    if result:
        result = copy.deepcopy(result)
        _apply_image_urls(result, _image_base_url())
        _add_large_response_warning(result, "get_context")
    return result


@mcp.tool(annotations=READ_ONLY)
def get_subtree(
    node_id: NodeId,
    episode: Episode = None,
    ctx: Context | None = None,
) -> dict[str, Any] | None:
    """Return the entire branch rooted at a node.

    Loads ALL descendants recursively. For large sections, prefer
    get_context() with a limited depth instead.

    If *episode* is provided, look up in that guideline only.
    If omitted, search across all guidelines.

    Returns:
        A deeply nested dict representing the full subtree. Each node
        contains 'id', 'type', 'title', 'parent_id', 'children', 'content'.
        Returns None if not found. Table and figure content include the
        document 'number' (when present on the graph) and, when an
        image exists, an 'image' field holding a directly fetchable
        HTTP URL served by this server.

    Example:
        {"id": "ehab368-S1", "type": "section",
         "title": "Executive Summary",
         "children": [{"id": "ehab368-S1.1", "type": "section",
                       "title": "Epidemiology", "children": [...]}]}
    """
    assert ctx is not None
    store: GuidelineStore = ctx.lifespan_context["store"]
    result = store.get_subtree(node_id, episode=episode)

    if result:
        result = copy.deepcopy(result)
        _apply_image_urls(result, _image_base_url())
        _add_large_response_warning(result, "get_subtree")
    return result


@mcp.tool(annotations=READ_ONLY)
def list_tables(
    episode: Episode = None,
    response_type: ResponseType = "json",
    ctx: Context | None = None,
) -> list[dict[str, Any]] | dict[str, str]:
    """Return a flat list of all tables with title and footer.

    If *episode* is provided, list tables in that guideline only.
    If omitted, list across all guidelines and include 'episode' in each.
    Set *response_type* to 'csv' for compact output (saves ~50% tokens).

    Returns (JSON):
        A list of dicts. Each contains:
        - 'id': str — table node ID
        - 'type': str — always 'table'
        - 'title': str — table title
        - 'footer_content': str — footer text
        - 'number': int — document table number (omitted on legacy graphs)
        - 'summary': str — one or two sentence summary (image-OCR tables only)
        - 'image': str — HTTP URL of the rendered image (graphic tables
          only, when available) — directly fetchable from this server
        - 'episode': str — guideline ID (cross-guideline only)

    Returns (CSV):
        A dict with a single 'csv' key containing the CSV string.

    Example (JSON):
        [{"id": "tbl_ehab368-T1", "type": "table",
          "title": "Classes of recommendations",
          "footer_content": "", "number": 1, "summary": "..."}]
    """
    assert ctx is not None
    store: GuidelineStore = ctx.lifespan_context["store"]
    tables = store.get_tables(episode=episode)
    _attach_image_urls(tables, store, episode, _image_base_url())

    if response_type == "csv":
        return {"csv": _to_csv(tables)}
    return tables


@mcp.tool(annotations=READ_ONLY)
def list_figures(
    episode: Episode = None,
    response_type: ResponseType = "json",
    ctx: Context | None = None,
) -> list[dict[str, Any]] | dict[str, str]:
    """Return a flat list of all figures with title and caption.

    If *episode* is provided, list figures in that guideline only.
    If omitted, list across all guidelines and include 'episode' in each.
    Set *response_type* to 'csv' for compact output (saves ~50% tokens).

    Returns (JSON):
        A list of dicts. Each contains:
        - 'id': str — figure node ID
        - 'type': str — always 'figure'
        - 'figure_type': str — 'algorithm', 'table', 'chart', 'diagram',
          'photo', 'composite', or 'unknown'
        - 'title': str — short figure title (first caption sentence)
        - 'caption': str — full figure caption
        - 'number': int — document figure number (omitted on legacy graphs)
        - 'summary': str — one or two sentence summary (when available)
        - 'image': str — HTTP URL of the rendered figure image (when
          available) — directly fetchable from this server
        - 'episode': str — guideline ID (cross-guideline only)

    Returns (CSV):
        A dict with a single 'csv' key containing the CSV string.

    Example (JSON):
        [{"id": "fig_ehab368-f1", "type": "figure",
          "figure_type": "algorithm",
          "title": "The diagnostic algorithm for heart failure",
          "caption": "...", "number": 1, "summary": "..."}]
    """
    assert ctx is not None
    store: GuidelineStore = ctx.lifespan_context["store"]
    figures = store.get_figures(episode=episode)
    _attach_image_urls(figures, store, episode, _image_base_url())

    if response_type == "csv":
        return {"csv": _to_csv(figures)}
    return figures


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _resolve_image_path(rel: str) -> Path | None:
    """Resolve *rel* (relative to the data directory) to an on-disk jpg.

    Returns None when the path escapes the data directory, has the wrong
    extension, or the file does not exist.
    """
    base = DATA_DIR.resolve()
    candidate = (base / rel).resolve()
    if not candidate.is_relative_to(base):
        return None
    if candidate.suffix.lower() != ".jpg" or not candidate.is_file():
        return None
    return candidate


def _url_path_for(stored_path: str) -> str:
    """Map a stored graph image path (``output/<episode>/…``) to the
    /images/ URL path (``<episode>/…``)."""
    parts = stored_path.replace("\\", "/").split("/", 1)
    return parts[1] if len(parts) == 2 and parts[1] else ""


def _image_base_url() -> str:
    """Base URL (``http://<host>/images/``) for image links.

    Derived from the current HTTP request so the URL is reachable by the
    calling client; falls back to the configured host/port when no
    request is active (tests, local use).
    """
    try:
        request = get_http_request()
    except Exception:
        return f"http://{config.mcp.host}:{config.mcp.port}/images/"
    return str(request.base_url).rstrip("/") + "/images/"


def _image_url(stored_path: str, base: str) -> str | None:
    """Full fetch URL for a stored image path, or None if the file is gone."""
    url_path = _url_path_for(stored_path)
    if not url_path or _resolve_image_path(url_path) is None:
        return None
    return base + url_path


def _apply_image_urls(node: dict[str, Any], base: str) -> None:
    """Rewrite ``content.image`` paths to full URLs in a node tree.

    Paths whose file no longer exists on disk are dropped entirely.
    """
    content = node.get("content")
    if isinstance(content, dict) and isinstance(content.get("image"), str):
        url = _image_url(content["image"], base)
        if url:
            content["image"] = url
        else:
            del content["image"]
    for child in node.get("children") or []:
        if isinstance(child, dict):
            _apply_image_urls(child, base)


def _attach_image_urls(
    rows: list[dict[str, Any]],
    store: Any,
    episode: str | None,
    base: str,
) -> None:
    """Add an ``image`` URL field to list rows that have one on the graph."""
    for row in rows:
        node = store.get_node(row["id"], episode=row.get("episode", episode))
        stored = (node or {}).get("content", {}).get("image")
        if isinstance(stored, str):
            url = _image_url(stored, base)
            if url:
                row["image"] = url


def _add_large_response_warning(data: dict[str, Any], tool_name: str) -> None:
    """Add an inline warning to large responses so the LLM client can see it."""
    size = len(json.dumps(data))
    if size > 50_000:
        logger.warning(
            "%s returned %d bytes — consider get_context(depth=0) or get_children()",
            tool_name,
            size,
        )
        data["_warning"] = (
            f"Response is {size} bytes. "
            "Consider using get_context(depth=0) or get_children() for smaller output."
        )


def _to_csv(rows: list[dict[str, Any]]) -> str:
    """Convert a list of dicts to a CSV string, using union of all row keys."""
    if not rows:
        return ""
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buf.getvalue()


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run(transport="http", host=config.mcp.host, port=config.mcp.port, stateless_http=True)

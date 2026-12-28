"""Build hierarchical node graphs from body.txt and table markdown."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from guideatlas.pipeline import render
from guideatlas.pipeline.config import DATA_DIR, config
from guideatlas.pipeline.embedding import (
    async_embed_with_retry,
    build_node_embedding_text,
    create_async_embedder,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------

_TITLE_RE = re.compile(r"^<h1>(.+?)</h1>\s*$")
_HEADING_RE = re.compile(r"^<h([2-4])>(.+?)</h\1>\s*$")
_STANDALONE_PLACEHOLDER_RE = re.compile(r"^\s*\[([^\]]+)\]\s*$")
_TABLE_PLACEHOLDER_RE = re.compile(r"^([A-Za-z0-9]+)-(T|ILT)(\d+)$")
_FIGURE_PLACEHOLDER_RE = re.compile(r"^([A-Za-z0-9]+)-[Ff](\d+)$")


_FIGURE_LEAD_RE = re.compile(r"^\s*Figure\s+\d+\.?\s*")
_CONTEXT_MAX_LEN = 300
# Chunk display titles and paragraph splitting.
_CHUNK_TITLE_MAX = 100
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
# A hard split cuts at word boundaries; a trailing fragment shorter than
# min(this, cap // 2) is merged into the previous part (the cap is soft by
# that margin).
_HARD_SPLIT_TAIL_MIN = 40
_TOKEN_RE = re.compile(r"\S+")

# Publisher boilerplate paragraphs: kept in the section's verbatim text but
# never turned into chunk nodes (they are search noise).
_BOILERPLATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"No part of this publication may be reproduced"),
    re.compile(r"All experts involved in the development of these guidelines"),
    re.compile(r"The level of evidence and the strength of the recommendation"),
    re.compile(r"^\s*\d+\s+partners?\s+can use\b.*\b(purpose|feature)\s*$", re.I | re.M),
    re.compile(r"^\s*<h[2-4]>\s*</h[2-4]>", re.M),
)
# A table-of-contents block carries 10+ "section number, title, page" pairs.
_TOC_PAIR_RE = re.compile(
    r"\b\d{1,3}\.?\d*\s+[A-Z][A-Za-z0-9 ,\-/&'’()]{1,90}?\s+\d{3,5}\b"
)

# ---------------------------------------------------------------------------
# Title extraction
# ---------------------------------------------------------------------------


def extract_title(body_text: str) -> str | None:
    """Extract the document title from the <h1> tag in body text."""
    first_line = body_text.split("\n")[0]
    match = _TITLE_RE.match(first_line)
    return match.group(1).strip() if match else None


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_body(episode_dir: Path) -> str:
    body_path = episode_dir / "body.txt"
    if not body_path.exists():
        raise FileNotFoundError(f"Missing body.txt in {episode_dir}")
    return body_path.read_text(encoding="utf-8")


def load_episode_meta(episode_dir: Path) -> dict[str, Any] | None:
    """Load the episode ``meta.json`` (title, doi, publication dates)."""
    path = episode_dir / "meta.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        logger.warning("Failed to parse %s", path)
        return None


def load_table_md(episode_dir: Path, table_id: str) -> str:
    md_path = episode_dir / "tables" / f"{table_id}.md"
    if not md_path.exists():
        logger.warning("Missing table markdown: %s", md_path)
        return ""
    return md_path.read_text(encoding="utf-8")


def load_table_extra(episode_dir: Path, table_id: str) -> dict[str, Any]:
    extra_path = episode_dir / "tables" / f"{table_id}_extra.json"
    if not extra_path.exists():
        logger.warning("Missing table metadata: %s", extra_path)
        return {}
    return json.loads(extra_path.read_text(encoding="utf-8"))


def load_figure_md(episode_dir: Path, figure_id: str) -> str:
    md_path = episode_dir / "figures" / f"{figure_id}.md"
    if not md_path.exists():
        logger.warning("Missing figure markdown: %s", md_path)
        return ""
    return md_path.read_text(encoding="utf-8")


def load_figure_structured(episode_dir: Path, figure_id: str) -> dict[str, Any] | None:
    """Load the persisted structured figure envelope, if present."""
    path = episode_dir / "figures" / f"{figure_id}_structured.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        logger.warning("Failed to parse %s", path)
        return None


def load_table_structured(episode_dir: Path, table_id: str) -> dict[str, Any] | None:
    """Load the persisted structured graphic-table envelope, if present."""
    path = episode_dir / "tables" / f"{table_id}_structured.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        logger.warning("Failed to parse %s", path)
        return None


def load_figure_caption(episode_dir: Path, figure_id: str) -> str:
    txt_path = episode_dir / "figures" / f"{figure_id}.txt"
    if not txt_path.exists():
        logger.warning("Missing figure caption: %s", txt_path)
        return ""
    return txt_path.read_text(encoding="utf-8").strip()


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


class Element:
    __slots__ = ("type", "level", "title", "placeholder_id", "line_index")

    def __init__(
        self,
        elem_type: str,
        line_index: int,
        level: int = 0,
        title: str = "",
        placeholder_id: str = "",
    ):
        self.type = elem_type
        self.line_index = line_index
        self.level = level
        self.title = title
        self.placeholder_id = placeholder_id


def parse_all_elements(body_text: str) -> list[Element]:
    elements: list[Element] = []
    lines = body_text.split("\n")

    for i, raw_line in enumerate(lines):
        heading_match = _HEADING_RE.match(raw_line.strip())
        if heading_match:
            level = int(heading_match.group(1))
            title = heading_match.group(2).strip()
            elements.append(
                Element(
                    elem_type="heading",
                    line_index=i,
                    level=level,
                    title=title,
                )
            )
            continue

        ph_match = _STANDALONE_PLACEHOLDER_RE.match(raw_line)
        if ph_match:
            ph_id = ph_match.group(1)
            if _TABLE_PLACEHOLDER_RE.match(ph_id):
                elements.append(
                    Element(
                        elem_type="table",
                        line_index=i,
                        placeholder_id=ph_id,
                    )
                )
            elif _FIGURE_PLACEHOLDER_RE.match(ph_id):
                elements.append(
                    Element(
                        elem_type="figure",
                        line_index=i,
                        placeholder_id=ph_id,
                    )
                )

    return elements


# ---------------------------------------------------------------------------
# Reference context (stored raw; sanitized only in the embedding path)
# ---------------------------------------------------------------------------


def _sentence_containing(text: str, ph_id: str) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text)
    for part in parts:
        if re.search(re.escape(ph_id), part, re.IGNORECASE):
            return part.strip()
    return text.strip()


def _find_reference_context(lines: list[str], ph_id: str) -> str:
    """The raw body sentence that references *ph_id*, if any.

    Stored verbatim on the node; sanitization happens only in the
    embedding path.
    """
    pattern = re.compile(re.escape(ph_id), re.IGNORECASE)
    for line in lines:
        stripped = line.strip()
        if not stripped or _HEADING_RE.match(stripped):
            continue
        if _STANDALONE_PLACEHOLDER_RE.match(line):
            continue
        if pattern.search(stripped):
            sentence = _sentence_containing(stripped, ph_id)
            return sentence[:_CONTEXT_MAX_LEN]
    return ""


def _preceding_context(lines: list[str], line_index: int) -> str:
    """Last sentence of the nearest preceding text line (standalone placeholders)."""
    for i in range(line_index - 1, -1, -1):
        raw = lines[i]
        stripped = raw.strip()
        if not stripped or _HEADING_RE.match(stripped):
            continue
        if _STANDALONE_PLACEHOLDER_RE.match(raw):
            continue
        parts = re.split(r"(?<=[.!?])\s+", stripped)
        return parts[-1][:_CONTEXT_MAX_LEN]
    return ""


# ---------------------------------------------------------------------------
# Caption title
# ---------------------------------------------------------------------------


def _caption_title(caption: str, figure_id: str) -> str:
    """Derive a short title from a figure caption.

    Uses the first sentence (ESC captions start with a title sentence,
    followed by abbreviations and notes), uncapped. Falls back to the full
    caption or the figure ID.
    """
    cap = _FIGURE_LEAD_RE.sub("", caption.strip())
    if not cap:
        return figure_id
    sentence = re.split(r"(?<=\.)\s+", cap, maxsplit=1)[0]
    if len(sentence) < 8:
        sentence = cap
    return sentence.strip().rstrip(".")


# ---------------------------------------------------------------------------
# ID generation
# ---------------------------------------------------------------------------


def _slugify(title: str) -> str:
    slug = re.sub(r"[<>/\]]", "", title)
    slug = re.sub(r"[^A-Za-z0-9\s-]", "", slug)
    slug = re.sub(r"\s+", "_", slug.strip())
    return re.sub(r"_+", "_", slug).lower()


# ---------------------------------------------------------------------------
# Hierarchy builder
# ---------------------------------------------------------------------------


def _chunk_title(text: str) -> str:
    """Display title for a chunk: first sentence, capped at _CHUNK_TITLE_MAX chars.

    Display-only — the chunk's embedding text is built from the full text.
    """
    t = text.strip()
    if not t:
        return ""
    sentence = _SENTENCE_SPLIT_RE.split(t, maxsplit=1)[0]
    if len(sentence) > _CHUNK_TITLE_MAX:
        sentence = sentence[:_CHUNK_TITLE_MAX].rsplit(" ", 1)[0] + "…"
    return sentence


def _is_boilerplate(text: str) -> bool:
    """True for publisher boilerplate paragraphs (TOC, cookie consent, ...)."""
    if any(pattern.search(text) for pattern in _BOILERPLATE_PATTERNS):
        return True
    return len(_TOC_PAIR_RE.findall(text)) >= 10


def _hard_split(text: str, cap: int) -> list[str]:
    """Split *text* into parts of at most *cap* chars.

    Cuts happen at word boundaries, never mid-word. A trailing fragment
    shorter than min(_HARD_SPLIT_TAIL_MIN, cap // 2) chars is merged back
    into the previous part (the cap is soft by that margin). A single token
    longer than the cap falls back to a character split.
    """
    if len(text) <= cap:
        return [text]
    spans: list[tuple[int, int]] = []
    start = 0
    for m in _TOKEN_RE.finditer(text):
        if m.end() - start > cap:
            if m.start() > start:
                spans.append((start, m.start()))
            start = m.start()
        if m.end() - start > cap:
            token_start = start
            while m.end() - token_start > cap:
                spans.append((token_start, token_start + cap))
                token_start += cap
            spans.append((token_start, m.end()))
            start = m.end()
    if start < len(text):
        spans.append((start, len(text)))
    tail_limit = min(_HARD_SPLIT_TAIL_MIN, cap // 2)
    if len(spans) > 1 and spans[-1][1] - spans[-1][0] < tail_limit:
        spans[-1] = (spans[-2][0], spans[-1][1])
        del spans[-2]
    return [text[s:e] for s, e in spans]


def _split_paragraph(text: str, cap: int) -> list[str]:
    """Split a paragraph into chunks of at most *cap* chars.

    Splits at sentence boundaries; a hard character split is used when the
    paragraph has no sentence boundaries or a single sentence exceeds the
    cap.
    """
    if len(text) <= cap:
        return [text]
    sentences = [s for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) <= 1:
        return _hard_split(text, cap)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + 1 + len(sentence) > cap:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}" if current else sentence
    if current:
        chunks.append(current)
    result: list[str] = []
    for chunk in chunks:
        result.extend(_hard_split(chunk, cap))
    return result


def _add_chunk(nodes: dict[str, Any], section: dict[str, Any], text: str) -> None:
    """Create a chunk node under *section* (document order).

    The id carries a short content hash so unchanged chunks keep their id
    (and thus their carried-over embeddings) even when sibling chunks are
    added or removed; a hash change means the text changed.
    """
    seq = sum(1 for cid in section["children"] if nodes[cid]["type"] == "chunk") + 1
    sec_num = section["id"].split("_")[1]
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
    node_id = f"chk_{sec_num}_{seq:02d}_{digest}"
    node = {
        "id": node_id,
        "type": "chunk",
        "title": _chunk_title(text),
        "parent_id": section["id"],
        "children": [],
        "content": {"text": text},
    }
    nodes[node_id] = node
    section["children"].append(node_id)


def _add_table_node(
    nodes: dict[str, Any],
    lines: list[str],
    episode_dir: Path,
    table_id: str,
    parent_id: str | None,
    line_index: int,
) -> None:
    node_id = f"tbl_{table_id}"
    if node_id in nodes:
        return

    md_content = load_table_md(episode_dir, table_id)
    extra = load_table_extra(episode_dir, table_id)
    structured = load_table_structured(episode_dir, table_id)

    content: dict[str, Any] = {
        "table_id": table_id,
    }
    kind_match = _TABLE_PLACEHOLDER_RE.match(table_id)
    if kind_match:
        content["number"] = int(kind_match.group(3))
    if structured:
        if structured.get("summary"):
            content["summary"] = structured["summary"]
        if structured.get("structure"):
            content["structure"] = structured["structure"]
    content["markdown"] = md_content
    content["footer_content"] = extra.get("footer_content", "")
    jpg_path = episode_dir / "tables" / f"{table_id}.jpg"
    if jpg_path.exists():
        content["image"] = (
            f"{episode_dir.parent.name}/{episode_dir.name}"
            f"/tables/{table_id}.jpg"
        )
    content["context"] = (
        _find_reference_context(lines, table_id)
        or _preceding_context(lines, line_index)
    )

    node: dict[str, Any] = {
        "id": node_id,
        "type": "table",
        "title": extra.get("title_content") or table_id,
        "parent_id": parent_id,
        "children": [],
        "content": content,
    }
    nodes[node_id] = node
    if parent_id and parent_id in nodes:
        nodes[parent_id]["children"].append(node_id)


def _add_figure_node(
    nodes: dict[str, Any],
    lines: list[str],
    episode_dir: Path,
    figure_id: str,
    parent_id: str | None,
    line_index: int,
) -> None:
    node_id = f"fig_{figure_id}"
    if node_id in nodes:
        return

    structured = load_figure_structured(episode_dir, figure_id)
    caption = load_figure_caption(episode_dir, figure_id)

    content: dict[str, Any] = {
        "figure_id": figure_id,
        "type": structured.get("type", "unknown") if structured else "unknown",
        "caption": caption,
    }
    figure_match = _FIGURE_PLACEHOLDER_RE.match(figure_id)
    if figure_match:
        content["number"] = int(figure_match.group(2))
    if structured:
        if structured.get("summary"):
            content["summary"] = structured["summary"]
        if structured.get("confidence"):
            content["confidence"] = structured["confidence"]
        if structured.get("markdown"):
            content["markdown"] = render.render_figure(structured)
        else:
            # Legacy envelope (no stored markdown): use the on-disk .md
            content["markdown"] = load_figure_md(episode_dir, figure_id)
        if structured.get("structure"):
            content["structure"] = structured["structure"]
        if structured.get("panels"):
            content["panels"] = structured["panels"]
    else:
        content["markdown"] = load_figure_md(episode_dir, figure_id)
    jpg_path = episode_dir / "figures" / f"{figure_id}.jpg"
    if jpg_path.exists():
        content["image"] = (
            f"{episode_dir.parent.name}/{episode_dir.name}"
            f"/figures/{figure_id}.jpg"
        )
    content["context"] = (
        _find_reference_context(lines, figure_id)
        or _preceding_context(lines, line_index)
    )

    node: dict[str, Any] = {
        "id": node_id,
        "type": "figure",
        "title": _caption_title(caption, figure_id),
        "parent_id": parent_id,
        "children": [],
        "content": content,
    }
    nodes[node_id] = node
    if parent_id and parent_id in nodes:
        nodes[parent_id]["children"].append(node_id)


def build_hierarchy(body_text: str, episode_dir: Path) -> dict[str, Any]:
    """Build the node map from *body_text*.

    Section text is stored verbatim (placeholder lines and citation lists
    kept); sanitization happens only in the embedding path. Paragraphs of
    section text become chunk nodes; placeholder-only paragraphs are
    skipped (they exist as table/figure nodes) and boilerplate paragraphs
    (TOC, cookie consent, copyright) produce no chunk nodes.
    """
    nodes: dict[str, Any] = {}
    heading_stack: list[tuple[int, str]] = []
    section_counter = 0
    paragraph: list[str] = []
    lines = body_text.split("\n")

    def flush_paragraph() -> None:
        nonlocal paragraph
        para_lines = [line for line in paragraph if line.strip()]
        paragraph = []
        if not para_lines or not heading_stack:
            return
        section = nodes[heading_stack[-1][1]]
        block = "\n".join(para_lines)
        existing = section["content"].get("text", "")
        section["content"]["text"] = f"{existing}\n\n{block}" if existing else block
        if all(_STANDALONE_PLACEHOLDER_RE.match(line) for line in para_lines):
            return
        if _is_boilerplate(block):
            return
        for piece in _split_paragraph(block, config.graph.chunk_max_chars):
            _add_chunk(nodes, section, piece)

    for line_index, raw_line in enumerate(lines):
        heading = _HEADING_RE.match(raw_line.strip())
        if heading:
            flush_paragraph()
            level = int(heading.group(1))
            title = heading.group(2).strip()

            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()

            parent_id = heading_stack[-1][1] if heading_stack else None

            section_counter += 1
            node_id = f"sec_{section_counter:03d}_{_slugify(title)}"

            base_id = node_id
            counter = 1
            while node_id in nodes:
                node_id = f"{base_id}_{counter}"
                counter += 1

            section: dict[str, Any] = {
                "id": node_id,
                "type": "section",
                "title": title,
                "level": level,
                "parent_id": parent_id,
                "children": [],
                "content": {
                    "text": "",
                },
            }
            nodes[node_id] = section
            if parent_id and parent_id in nodes:
                nodes[parent_id]["children"].append(node_id)
            heading_stack.append((level, node_id))
            continue

        ph_match = _STANDALONE_PLACEHOLDER_RE.match(raw_line)
        if ph_match:
            flush_paragraph()
            if heading_stack:
                ph_id = ph_match.group(1)
                parent_id = heading_stack[-1][1]
                if _TABLE_PLACEHOLDER_RE.match(ph_id):
                    _add_table_node(
                        nodes, lines, episode_dir, ph_id, parent_id, line_index
                    )
                elif _FIGURE_PLACEHOLDER_RE.match(ph_id):
                    _add_figure_node(
                        nodes, lines, episode_dir, ph_id, parent_id, line_index
                    )
            # the placeholder line stays in the section's verbatim text
            paragraph.append(raw_line)
            continue

        if not raw_line.strip():
            if paragraph:
                flush_paragraph()
            continue

        paragraph.append(raw_line)

    flush_paragraph()
    return nodes


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------


def compute_paths(nodes: dict[str, Any]) -> None:
    roots = [nid for nid, n in nodes.items() if n["parent_id"] is None]
    for root_id in roots:
        _walk_paths(nodes, root_id, [], 0)


def _walk_paths(nodes: dict[str, Any], node_id: str, path: list[str], depth: int) -> None:
    node = nodes[node_id]
    parent = nodes.get(node["parent_id"])

    node["depth"] = depth
    node["path"] = list(path)
    node["path_string"] = " > ".join(path) if path else ""

    if node["type"] in ("table", "figure", "chunk"):
        node["level"] = parent["level"] if parent else 0

    for child_id in node.get("children", []):
        if child_id in nodes:
            _walk_paths(nodes, child_id, path + [node["title"]], depth + 1)

    node["is_leaf"] = len(node.get("children", [])) == 0


def compute_siblings(nodes: dict[str, Any]) -> None:
    roots = sorted((nid for nid, n in nodes.items() if n["parent_id"] is None))
    for i, rid in enumerate(roots):
        nodes[rid]["sibling_index"] = i
        nodes[rid]["prev_sibling"] = roots[i - 1] if i > 0 else None
        nodes[rid]["next_sibling"] = (
            roots[i + 1] if i < len(roots) - 1 else None
        )

    for _parent_id, parent in nodes.items():
        children = parent.get("children", [])
        for i, cid in enumerate(children):
            if cid not in nodes:
                continue
            nodes[cid]["sibling_index"] = i
            nodes[cid]["prev_sibling"] = children[i - 1] if i > 0 else None
            nodes[cid]["next_sibling"] = (
                children[i + 1] if i < len(children) - 1 else None
            )


def build_toc_tree(nodes: dict[str, Any]) -> list[dict[str, Any]]:
    """Build the TOC tree; chunk nodes are excluded (retrieval units, not navigation)."""
    roots = [nid for nid, n in nodes.items() if n["parent_id"] is None]
    return [_build_toc_node(nodes, rid) for rid in roots]


def _build_toc_node(nodes: dict[str, Any], node_id: str) -> dict[str, Any]:
    node = nodes[node_id]
    entry: dict[str, Any] = {
        "id": node["id"],
        "type": node["type"],
        "title": node["title"],
    }
    children: list[dict[str, Any]] = []
    for child_id in node.get("children", []):
        if child_id in nodes and nodes[child_id]["type"] != "chunk":
            children.append(_build_toc_node(nodes, child_id))
    if children:
        entry["children"] = children
    return entry


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


async def _embed_nodes(
    nodes: dict[str, Any],
    client: AsyncOpenAI,
    semaphore_limit: int | None = None,
    skip: set[str] | None = None,
) -> dict[str, list[float]]:
    """Embed nodes concurrently and return the computed ``{node_id: vector}``.

    Node ids in ``skip`` (e.g. vectors carried over from a previous build)
    are left alone. Nodes whose embedding call failed are absent from the
    result.
    """
    if semaphore_limit is None:
        semaphore_limit = config.embedding.concurrency
    semaphore = asyncio.Semaphore(semaphore_limit)
    skip = skip or set()

    async def _embed_one(node: dict[str, Any]) -> tuple[str, list[float] | None]:
        async with semaphore:
            text = build_node_embedding_text(node)
            result = await async_embed_with_retry(client, text)
            return node["id"], result

    targets = [node for node in nodes.values() if node["id"] not in skip]
    results = await asyncio.gather(*[_embed_one(node) for node in targets])
    vectors = {nid: v for nid, v in results if v is not None}
    if vectors:
        logger.info("  Embedded %d/%d nodes", len(vectors), len(nodes))
    return vectors


def embedding_sidecar_path(graph_path: Path) -> Path:
    """Return the embedding sidecar path for a node graph file.

    Vectors live in a sibling ``<episode>_node_graph_embeddings.json``
    file (a flat ``{node_id: vector}`` map) so the graph file stays
    small and readable.
    """
    return graph_path.with_name(graph_path.stem + "_embeddings.json")


def load_embedding_sidecar(path: Path) -> dict[str, list[float]]:
    """Load a ``{node_id: vector}`` sidecar. Empty dict if missing/bad."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, FileNotFoundError, OSError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        node_id: vector
        for node_id, vector in data.items()
        if isinstance(vector, list)
    }


def write_output(
    episode_name: str,
    nodes: dict[str, Any],
    output_dir: Path,
    title: str | None = None,
    meta: dict[str, Any] | None = None,
    embed: bool = False,
    existing_embeddings: dict[str, list[float]] | None = None,
) -> Path:
    toc = build_toc_tree(nodes)

    # Vectors from a previous build, kept only for nodes that survive.
    vectors: dict[str, list[float]] = {
        node_id: vector
        for node_id, vector in (existing_embeddings or {}).items()
        if node_id in nodes
    }
    if embed:
        missing = len(nodes) - len(vectors)
        if missing == 0:
            logger.info("  All nodes already embedded, skipping embed.")
        else:
            logger.info("  Embedding %d node(s)...", missing)

            async def _run_embed() -> dict[str, list[float]]:
                c = create_async_embedder()
                try:
                    return await _embed_nodes(nodes, c, skip=set(vectors))
                finally:
                    await c.close()

            vectors.update(asyncio.run(_run_embed()))

    section_count = sum(1 for n in nodes.values() if n["type"] == "section")
    chunk_count = sum(1 for n in nodes.values() if n["type"] == "chunk")
    table_count = sum(1 for n in nodes.values() if n["type"] == "table")
    figure_count = sum(1 for n in nodes.values() if n["type"] == "figure")

    metadata: dict[str, Any] = {
        "source": episode_name,
        "version": 3,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_nodes": len(nodes),
        "sections": section_count,
        "chunks": chunk_count,
        "tables": table_count,
        "figures": figure_count,
    }
    if title:
        metadata["title"] = title
    if meta:
        for key in ("doi", "published_online", "published_print", "year"):
            if meta.get(key):
                metadata[key] = meta[key]

    output: dict[str, Any] = {
        "metadata": metadata,
        "nodes": nodes,
        "toc": toc,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{episode_name}_node_graph.json"
    out_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    sidecar = embedding_sidecar_path(out_path)
    if vectors:
        sidecar.write_text(
            json.dumps(vectors, ensure_ascii=False), encoding="utf-8"
        )
    elif sidecar.exists():
        sidecar.unlink()  # no vectors this build — never leave a stale sidecar
    return out_path


# ---------------------------------------------------------------------------
# Public: process single episode
# ---------------------------------------------------------------------------


def process_episode(
    episode_dir: Path,
    output_dir: Path,
    embed: bool = False,
    overwrite: bool = False,
) -> Path:
    ep_name = episode_dir.name
    logger.info("Processing episode: %s", ep_name)

    body_text = load_body(episode_dir)
    logger.info("  Body length: %d chars", len(body_text))

    meta = load_episode_meta(episode_dir)
    title = None
    if meta:
        candidate = meta.get("title")
        if isinstance(candidate, str) and candidate.strip():
            title = candidate.strip()
    if title is None:
        title = extract_title(body_text)
    if title:
        logger.info("  Title: %s", title)

    nodes = build_hierarchy(body_text, episode_dir)
    compute_paths(nodes)
    compute_siblings(nodes)

    out_path = output_dir / f"{ep_name}_node_graph.json"
    existing: dict[str, list[float]] = {}
    if not overwrite:
        sidecar = embedding_sidecar_path(out_path)
        if sidecar.exists():
            existing = load_embedding_sidecar(sidecar)
            carried = sum(1 for node_id in existing if node_id in nodes)
            if carried:
                logger.info(
                    "  Carried over %d existing embedding(s).", carried
                )

    out_path = write_output(
        ep_name,
        nodes,
        output_dir,
        title=title,
        meta=meta,
        embed=embed,
        existing_embeddings=existing,
    )

    section_count = sum(1 for n in nodes.values() if n["type"] == "section")
    chunk_count = sum(1 for n in nodes.values() if n["type"] == "chunk")
    table_count = sum(1 for n in nodes.values() if n["type"] == "table")
    figure_count = sum(1 for n in nodes.values() if n["type"] == "figure")
    logger.info(
        "  Built %d nodes (%d sections, %d chunks, %d tables, %d figures) -> %s",
        len(nodes),
        section_count,
        chunk_count,
        table_count,
        figure_count,
        out_path,
    )
    return out_path


def run_graph(
    data_dir: Path = DATA_DIR,
    output_dir: Path | None = None,
    episode: str | None = None,
    embed: bool = False,
    overwrite: bool = False,
) -> None:
    """Build node graphs for articles in data_dir."""
    logger.info("=== Stage: Graph ===")
    if output_dir is None:
        output_dir = data_dir.parent / "node_graphs"

    if not data_dir.is_dir():
        logger.error("Data directory not found: %s", data_dir)
        return

    if episode:
        ep_dir = data_dir / episode
        if not ep_dir.is_dir():
            logger.error("Episode directory not found: %s", ep_dir)
            return
        process_episode(ep_dir, output_dir, embed=embed, overwrite=overwrite)
    else:
        episode_dirs = sorted(
            d
            for d in data_dir.iterdir()
            if d.is_dir() and (d / "body.txt").exists()
        )
        if not episode_dirs:
            logger.warning("No episode folders found in %s", data_dir)
            return

        logger.info("Found %d episode(s) to process.", len(episode_dirs))
        for ep_dir in episode_dirs:
            process_episode(ep_dir, output_dir, embed=embed, overwrite=overwrite)

        logger.info("All episodes processed.")

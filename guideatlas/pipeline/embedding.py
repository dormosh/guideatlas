"""Embedding utilities for semantic search."""

from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np
from openai import AsyncOpenAI, OpenAI

from guideatlas.pipeline import render
from guideatlas.pipeline.config import config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Body-text sanitization (embedding/search projection only)
# ---------------------------------------------------------------------------

# Inline body references, e.g. `(Figure ['ehab368-F1'])` or `[ehab368-T6]`.
# An optional leading "Figure(s) "/"Table(s) " word is consumed so the
# replacement does not duplicate it. Multi-reference lists are consumed
# whole; every reference is kept in the replacement (see _BRACKET_REF_RE).
_BRACKET_ID_RE = re.compile(
    r"(?:\bFigures?\s+|\bTables?\s+)?\[\s*['\"]?[A-Za-z0-9]+-(?:ILT|T|F|f)\d+['\"]?"
    r"(?:\s*,\s*['\"]?[A-Za-z0-9]+-(?:ILT|T|F|f)\d+['\"]?\s*)*\]"
)
# Bare citation lists, e.g. `['ehab368-B63', 'ehab368-B64']` — dropped from
# the embedded/search text (they are reference markers, not content).
_CITATION_LIST_RE = re.compile(
    r"\[\s*['\"]?[A-Za-z0-9]+-B\d+['\"]?\s*(?:,\s*['\"]?[A-Za-z0-9]+-B\d+['\"]?\s*)*\]"
)
# Every table/figure reference inside a matched bracket (multi-ref lists).
_BRACKET_REF_RE = re.compile(r"['\"]?[A-Za-z0-9]+-(ILT|T|F|f)(\d+)['\"]?")


def _replace_bracket_refs(match: re.Match[str]) -> str:
    """Render a bracketed reference list, keeping every reference."""
    refs = _BRACKET_REF_RE.findall(match.group(0))  # [(kind, number), ...]
    if len(refs) == 1:
        kind, number = refs[0]
        return f"{'Figure' if kind.lower() == 'f' else 'Table'} {number}"
    if len({k.lower() for k, _ in refs}) == 1:
        head = "Figures" if refs[0][0].lower() == "f" else "Tables"
        return f"{head} " + ", ".join(num for _, num in refs)
    # Mixed kinds (unusual): keep each reference's own kind word.
    return ", ".join(
        f"{'Figure' if k.lower() == 'f' else 'Table'} {num}" for k, num in refs
    )


def sanitize_body_text(text: str) -> str:
    """Rewrite raw body text into a clean semantic projection.

    `(Figure ['ehab368-F1'])` → `(Figure 1)`, `[ehab368-T6]` → `Table 6`,
    multi-reference lists keep every ref (`[ehab368-T6, ehab368-T9]` →
    `Tables 6, 9`), and bare citation lists (`['ehab368-B63', ...]`) are
    removed.

    Applied only to the embedding/search text — node content keeps the
    raw article text as the single source of truth.
    """
    text = _CITATION_LIST_RE.sub(" ", text)
    text = _BRACKET_ID_RE.sub(_replace_bracket_refs, text)
    return re.sub(r"\s+", " ", text).strip()


def create_embedder() -> OpenAI:
    """Create a sync OpenAI client configured for embedding calls."""
    return OpenAI(
        base_url=config.embedding.base_url,
        api_key=config.embedding.api_key,
        timeout=60,
    )


def embed_text(client: OpenAI, text: str) -> list[float]:
    """Return the embedding vector for *text*."""
    resp = client.embeddings.create(
        model=config.embedding.model,
        input=text,
    )
    return resp.data[0].embedding


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    norm_a = np.linalg.norm(va)
    norm_b = np.linalg.norm(vb)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(va, vb) / (norm_a * norm_b))


def _table_text(content: dict[str, Any]) -> str:
    """Table cell text, deduplicated against the node title/footer.

    Prefers the validated structure (image-OCR tables); falls back to a
    plain-text projection of the markdown (HTML tables, legacy graphs).
    """
    structure = content.get("structure")
    if structure and (structure.get("headers") or structure.get("rows")):
        parts = []
        headers = structure.get("headers", [])
        if headers:
            parts.append(" ".join(headers))
        for row in structure.get("rows", []):
            parts.append(" ".join(c for c in row if c))
        parts.extend(structure.get("footnotes", []))
        return " ".join(parts)
    return render.markdown_to_text(content.get("markdown", ""))


def _figure_text(content: dict[str, Any]) -> str:
    """Figure text: flattened free structure + plain-text markdown."""
    return render.figure_search_text(
        {
            "structure": content.get("structure"),
            "markdown": content.get("markdown", ""),
        }
    )


def build_node_embedding_text(node: dict[str, Any]) -> str:
    """Build the full text for a node that will be embedded.

    Uses full content without truncation. Also serves as the match target
    for naive substring search, so both search paths cover identical text.

    The text is a clean semantic projection: no markdown/mermaid syntax,
    and no title/footer duplication.
    """
    node_type = node["type"]
    title = node.get("title", "")
    content = node.get("content", {})

    if node_type == "section":
        text = content.get("text", "")
        if not text:
            return title
        return f"{title} {sanitize_body_text(text)}"

    if node_type == "chunk":
        text = sanitize_body_text(content.get("text", ""))
        path = node.get("path_string", "")
        return f"{path} {text}".strip() if path else text

    if node_type == "table":
        # A fallback title (the raw table id) is not matchable by number
        # ("ehab368-T6" tokenizes away from "6"), so use the display form.
        number = content.get("number")
        if number is not None and title == content.get("table_id"):
            title = f"Table {number}"
        parts = [title]
        if content.get("summary"):
            parts.append(content["summary"])
        if content.get("footer_content"):
            parts.append(content["footer_content"])
        table_text = _table_text(content)
        if table_text:
            parts.append(table_text)
        if content.get("context"):
            parts.append(sanitize_body_text(content["context"]))
        return " ".join(parts)

    if node_type == "figure":
        parts = []
        # The caption contains the (derived) title sentence, so the title
        # is not repeated separately.
        if content.get("caption"):
            parts.append(content["caption"])
        elif title:
            parts.append(title)
        if content.get("summary"):
            parts.append(content["summary"])
        figure_text = _figure_text(content)
        if figure_text:
            parts.append(figure_text)
        if content.get("context"):
            parts.append(sanitize_body_text(content["context"]))
        return " ".join(parts)

    return title


def create_async_embedder() -> AsyncOpenAI:
    """Create an async OpenAI client configured for embedding calls."""
    return AsyncOpenAI(
        base_url=config.embedding.base_url,
        api_key=config.embedding.api_key,
        timeout=60,
    )


async def async_embed_text(client: AsyncOpenAI, text: str) -> list[float]:
    """Return the embedding vector for *text* (async)."""
    resp = await client.embeddings.create(
        model=config.embedding.model,
        input=text,
    )
    return resp.data[0].embedding


async def async_embed_with_retry(
    client: AsyncOpenAI,
    text: str,
    max_retries: int | None = None,
) -> list[float] | None:
    """Embed *text* with retry on failure. Returns None if all retries fail."""
    if max_retries is None:
        max_retries = config.embedding.max_retries
    for attempt in range(1, max_retries + 1):
        try:
            return await async_embed_text(client, text)
        except Exception as exc:
            logger.warning(
                "Embedding attempt %d/%d failed: %s",
                attempt,
                max_retries,
                exc,
            )
    return None

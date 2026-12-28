"""Pure validation and rendering for structured figure/table payloads.

Figure extraction is free-form: the VLM organizes the ``structure`` itself
and also emits the ``markdown`` rendering. This module validates the
payloads, exposes the representation markdown (a pure lookup from the
envelope), and builds the plain-text projections used as embedding /
search targets.

No I/O and no LLM calls — every function is pure and unit-testable.
"""

from __future__ import annotations

import re
from typing import Any

#: Figure types the stage-1 classifier may name for extraction targets.
EXTRACTABLE_TYPES: tuple[str, ...] = (
    "algorithm",
    "table",
    "chart",
    "diagram",
    "photo",
)

CONFIDENCE_LEVELS: tuple[str, ...] = ("high", "medium", "low")

#: Types the stage-1 classifier may return (composites add panel handling).
CLASSIFIABLE_TYPES: tuple[str, ...] = EXTRACTABLE_TYPES + ("composite",)


class PayloadError(ValueError):
    """Raised when a structured payload fails validation."""


def _clean_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for item in value:
        cleaned = _clean_str(item)
        if cleaned:
            out.append(cleaned)
    return out


def _confidence(value: Any) -> str:
    cleaned = _clean_str(value).lower()
    return cleaned if cleaned in CONFIDENCE_LEVELS else "low"


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_classify(data: Any) -> dict[str, Any]:
    """Validate the stage-1 classification payload.

    Returns ``{"type": ..., "summary": ...}`` and, for composites, a
    normalized ``panels`` list of ``{"label": ..., "type": ...}``.
    """
    if not isinstance(data, dict):
        raise PayloadError("classification must be a JSON object")
    ftype = _clean_str(data.get("type")).lower()
    if ftype not in CLASSIFIABLE_TYPES:
        raise PayloadError(f"unrecognized figure type: {ftype!r}")
    out: dict[str, Any] = {"type": ftype, "summary": _clean_str(data.get("summary"))}
    if ftype == "composite":
        raw_panels = data.get("panels")
        if not isinstance(raw_panels, list) or not raw_panels:
            raise PayloadError("composite figure requires a non-empty 'panels' list")
        panels: list[dict[str, str]] = []
        for i, p in enumerate(raw_panels):
            if not isinstance(p, dict):
                raise PayloadError(f"panel {i} must be an object")
            label = _clean_str(p.get("label")) or str(i + 1)
            ptype = _clean_str(p.get("type")).lower()
            if ptype not in EXTRACTABLE_TYPES:
                ptype = "unknown"
            panels.append({"label": label, "type": ptype})
        out["panels"] = panels
    return out


def validate_table(data: Any) -> dict[str, Any]:
    """Validate a table payload; returns ``{headers, rows, footnotes}``."""
    headers = _str_list(data.get("headers"))
    raw_rows = data.get("rows")
    if not isinstance(raw_rows, list):
        raise PayloadError("'rows' must be a list")
    width = len(headers)
    rows: list[list[str]] = []
    for r in raw_rows:
        if isinstance(r, str):
            r = [r]
        if not isinstance(r, list):
            raise PayloadError("each row must be a list of cells")
        cells = [_clean_str(c) for c in r]
        if width:
            cells = cells[:width] if len(cells) > width else cells + [""] * (width - len(cells))
        if any(cells):
            rows.append(cells)
    footnotes = _str_list(data.get("footnotes"))
    return {"headers": headers, "rows": rows, "footnotes": footnotes}


def validate_figure_payload(data: Any) -> dict[str, Any]:
    """Validate a free-JSON figure extraction payload.

    Returns ``{"summary", "confidence", "structure", "markdown"}``.
    ``structure`` is a free-form JSON object organized by the model;
    ``markdown`` is the model's complete rendering and must be present.
    """
    if not isinstance(data, dict):
        raise PayloadError("payload must be a JSON object")
    markdown = _clean_str(data.get("markdown"))
    if not markdown:
        raise PayloadError("figure payload requires a non-empty 'markdown'")
    structure = data.get("structure")
    if not isinstance(structure, dict):
        raise PayloadError("'structure' must be a JSON object")
    return {
        "summary": _clean_str(data.get("summary")),
        "confidence": _confidence(data.get("confidence")),
        "structure": structure,
        "markdown": markdown,
    }


def validate_table_payload(data: Any) -> dict[str, Any]:
    """Validate a graphic-table OCR payload (same schema as figure tables)."""
    if not isinstance(data, dict):
        raise PayloadError("payload must be a JSON object")
    return validate_table(data)


# ---------------------------------------------------------------------------
# Rendering (envelope -> representation markdown)
# ---------------------------------------------------------------------------


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def render_table_markdown(
    headers: list[str],
    rows: list[list[str]],
    footnotes: list[str] | None = None,
) -> str:
    """Render a validated table structure as a markdown table."""
    lines: list[str] = []
    if headers:
        lines.append("| " + " | ".join(_md_cell(h) for h in headers) + " |")
        lines.append("| " + " | ".join(":---" for _ in headers) + " |")
    for row in rows:
        lines.append("| " + " | ".join(_md_cell(c) for c in row) + " |")
    out = "\n".join(lines)
    for footnote in footnotes or []:
        if out:
            out += "\n"
        out += footnote
    return out


def render_figure(envelope: dict[str, Any]) -> str:
    """Representation markdown for a structured figure envelope.

    The markdown is VLM-authored and stored on the envelope, so rendering
    is a pure lookup — the ``.md`` file can be re-derived without the VLM.
    """
    markdown = _clean_str(envelope.get("markdown"))
    if not markdown:
        raise PayloadError("envelope is missing 'markdown'")
    return markdown


# ---------------------------------------------------------------------------
# Search / embedding text projections
# ---------------------------------------------------------------------------


def _flatten_values(value: Any) -> list[str]:
    """Collect scalar leaf values from a free-form structure (recursively)."""
    if isinstance(value, dict):
        parts: list[str] = []
        for v in value.values():
            parts.extend(_flatten_values(v))
        return parts
    if isinstance(value, list):
        parts = []
        for v in value:
            parts.extend(_flatten_values(v))
        return parts
    s = _clean_str(value)
    return [s] if s else []


def figure_search_text(envelope: dict[str, Any]) -> str:
    """Plain-text projection of a figure envelope.

    Flattens the free-form ``structure`` and projects the markdown to
    plain text, so no markdown syntax enters the embedding.
    """
    parts: list[str] = []
    structure = envelope.get("structure")
    if isinstance(structure, dict):
        parts.extend(_flatten_values(structure))
    parts.append(markdown_to_text(envelope.get("markdown", "")))
    return " ".join(p for p in parts if p)


def markdown_to_text(markdown: str) -> str:
    """Plain-text projection of representation markdown.

    Strips markdown headings, mermaid fences, table pipes, alignment
    rows, and emphasis markers. Used for nodes whose structure is not
    available (legacy graphs).
    """
    out: list[str] = []
    for line in markdown.splitlines():
        s = line.strip()
        if not s or s.startswith("```"):
            continue
        s = re.sub(r"^#{1,6}\s*", "", s)
        s = s.replace("|", " ").replace("<br/>", " ")
        if re.fullmatch(r"[\s:|-]+", s):
            continue  # table alignment row
        s = s.replace("**", "")
        s = re.sub(r"^\s*-\s+", "", s)
        cleaned = s.strip()
        if cleaned:
            out.append(cleaned)
    return re.sub(r"\s+", " ", " ".join(out)).strip()

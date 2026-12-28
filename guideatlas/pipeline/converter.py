"""Convert raw scraper output to structured markdown.

Figures use a two-stage VLM flow:
  1. classify  — figure type (+ panel labels for composites), metadata only
  2. extract   — free-JSON structure + markdown rendering (one call per figure)

Each figure/table persists an intermediate structured envelope
(``<id>_structured.json``) plus the rendered representation (``<id>.md``).
The markdown is stored on the envelope, so it can be re-derived without
re-running the VLM.

Failed VLM responses (malformed JSON) are persisted verbatim under a
``.debug/`` directory next to the artifact for inspection, and
``json_repair`` is attempted as a salvage before the retry/fallback chain
kicks in.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
from pathlib import Path
from typing import Any

import json_repair
from openai import AsyncOpenAI
from PIL import Image as PILImage

from guideatlas.pipeline import render
from guideatlas.pipeline.config import DATA_DIR, config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# TIF -> JPG
# ---------------------------------------------------------------------------


def convert_tif_to_jpg(tif_path: Path) -> bool:
    """Convert a single TIF to JPG."""
    try:
        with PILImage.open(tif_path) as img_raw:
            img = img_raw.convert("RGB") if img_raw.mode not in ("RGB",) else img_raw.copy()
            jpg_path = tif_path.with_suffix(".jpg")
            img.save(jpg_path, "JPEG", quality=config.conversion.jpeg_quality)
        return True
    except Exception as e:
        logger.error("  ERROR: %s -> %s", tif_path.name, e)
        return False


def _filter_by_episodes(
    files: list[Path],
    data_dir: Path,
    episodes: list[str] | None,
) -> list[Path]:
    """Keep files belonging to *episodes* (None/empty = all).

    Files live at ``<data_dir>/<episode>/figures|tables/...``; any path
    component matching an episode name qualifies.
    """
    if not episodes:
        return files
    wanted = set(episodes)
    missing = [e for e in episodes if not (data_dir / e).is_dir()]
    if missing:
        logger.warning(
            "Episode folder(s) not found under %s: %s",
            data_dir,
            ", ".join(missing),
        )
    return [f for f in files if any(part in wanted for part in f.parts)]


def convert_all_tifs(
    data_dir: Path = DATA_DIR,
    episodes: list[str] | None = None,
) -> None:
    """Convert all .tif files under data_dir to .jpg."""
    tif_files = sorted(data_dir.rglob("*.tif"))
    tif_files = _filter_by_episodes(tif_files, data_dir, episodes)
    if not tif_files:
        logger.info("No .tif files found under %s", data_dir)
        return

    logger.info("Found %d .tif file(s), converting to JPG...", len(tif_files))
    converted = 0
    failed = 0
    for tif_path in tif_files:
        if convert_tif_to_jpg(tif_path):
            converted += 1
        else:
            failed += 1
    logger.info(
        "TIF->JPG done: %d converted, %d failed, %d total.",
        converted,
        failed,
        len(tif_files),
    )


# ---------------------------------------------------------------------------
# Context builders
# ---------------------------------------------------------------------------


def _build_table_context(file_path: Path) -> str:
    """Build context from companion _extra.json file."""
    stem = file_path.stem
    parent = file_path.parent
    parts: list[str] = []

    extra_path = parent / f"{stem}_extra.json"
    if extra_path.exists():
        try:
            extra = json.loads(extra_path.read_text(encoding="utf-8"))
            title = extra.get("title_content", "")
            footer = extra.get("footer_content", "")
            if title:
                parts.append(f"Title: {title}")
            if footer:
                parts.append(f"Footer: {footer}")
        except Exception:
            logger.warning("  Failed to parse %s", extra_path.name)

    return "\n".join(parts)


def _read_figure_caption(jpg_path: Path) -> str:
    """Read the companion .txt caption file for a figure."""
    txt_path = jpg_path.with_suffix(".txt")
    if txt_path.exists():
        return txt_path.read_text(encoding="utf-8").strip()
    return ""


# ---------------------------------------------------------------------------
# VLM call helpers
# ---------------------------------------------------------------------------


def _save_debug_response(debug_path: Path, raw: str) -> None:
    """Persist a raw VLM response under ``.debug/`` for inspection."""
    debug_path.parent.mkdir(parents=True, exist_ok=True)
    debug_path.write_text(raw, encoding="utf-8")
    logger.warning("  Saved failed VLM response to %s", debug_path)


def _debug_path(artifact_path: Path, stage: str, attempt: int) -> Path:
    """Debug path for one failed parse attempt:
    ``.debug/<stem>_<stage>_attempt<N>.txt`` next to the artifact."""
    return (
        artifact_path.parent / ".debug"
        / f"{artifact_path.stem}_{stage}_attempt{attempt}.txt"
    )


def _parse_json(text: str, debug_path: Path | None = None) -> Any:
    """Parse a VLM response as JSON.

    Native ``json.loads`` first (tolerating code fences). On failure the
    raw response is persisted to *debug_path* (when given) and
    ``json_repair`` is attempted as a salvage. Raises
    ``json.JSONDecodeError`` when nothing recoverable is found.
    """
    t = text.strip()
    t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    try:
        return json.loads(t)
    except json.JSONDecodeError as e:
        if debug_path is not None:
            _save_debug_response(debug_path, text)
        logger.warning(
            "  Native JSON parse failed: %s | response: %s",
            e, " ".join(text.split())[:200],
        )
        try:
            repaired = json_repair.loads(t)
        except Exception as e2:
            logger.warning("  json_repair failed: %s", e2)
            raise json.JSONDecodeError(f"json_repair failed: {e2}", text, 0) from e2
        if not isinstance(repaired, dict):
            raise json.JSONDecodeError(
                "json_repair did not produce a JSON object", text, 0
            ) from e
        logger.info("  json_repair recovered a JSON object")
        return repaired


def _confidence(value: Any) -> str:
    cleaned = str(value or "").strip().lower()
    return cleaned if cleaned in render.CONFIDENCE_LEVELS else "low"


def _message(prompt_text: str, image_path: Path) -> list[Any]:
    """Build the user message with the image first so the shared image
    prefix can be reused across calls (KV-cache hit) when the same image
    is prompted more than once (e.g. classify then extract)."""
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    message: Any = {
        "role": "user",
        "content": [
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            },
            {"type": "text", "text": prompt_text},
        ],
    }
    return [message]


def _prompt_text(
    prompt: str,
    caption: str = "",
    nudge: bool = False,
    context: str = "",
) -> str:
    parts: list[str] = []
    if nudge:
        parts.append(
            "Your previous response was not valid JSON. "
            "Respond again with ONLY a single valid JSON object."
        )
    if caption:
        parts.append(f"Figure caption: {caption}")
    if context:
        parts.append(context)
    parts.append(prompt)
    return "\n\n".join(parts)


async def _call_json(
    client: AsyncOpenAI,
    prompt: str,
    image_path: Path,
    caption: str = "",
    nudge: bool = False,
    context: str = "",
    debug_path: Path | None = None,
) -> Any:
    """One VLM call that must return a JSON object."""
    text = _prompt_text(prompt, caption, nudge, context)
    response = await client.chat.completions.create(
        model=config.conversion.llm.model,
        messages=_message(text, image_path),
    )
    content = response.choices[0].message.content
    if content is None:
        raise ValueError("empty response from model")
    return _parse_json(content, debug_path=debug_path)


async def _call_text(
    client: AsyncOpenAI,
    prompt: str,
    image_path: Path,
    caption: str = "",
    context: str = "",
) -> str:
    """One VLM call returning free text (prose fallback)."""
    text = _prompt_text(prompt, caption, context=context)
    response = await client.chat.completions.create(
        model=config.conversion.llm.model,
        messages=_message(text, image_path),
    )
    content = response.choices[0].message.content
    return (content or "").strip()


# ---------------------------------------------------------------------------
# Figure: stage 1 — classify
# ---------------------------------------------------------------------------


async def classify_figure(
    client: AsyncOpenAI,
    jpg_path: Path,
    caption: str = "",
) -> dict[str, Any]:
    """Classify a figure; falls back to ``unknown`` on failure."""
    prompts = config.conversion.prompts
    for attempt in (1, 2):
        try:
            data = await _call_json(
                client, prompts.figure_classify, jpg_path,
                caption=caption, nudge=attempt == 2,
                debug_path=_debug_path(jpg_path, "figure_classify", attempt),
            )
            return render.validate_classify(data)
        except Exception as e:
            logger.warning(
                "  Classification attempt %d failed for %s: %s",
                attempt, jpg_path.name, e,
            )
    return {"type": "unknown", "summary": ""}


# ---------------------------------------------------------------------------
# Figure: stage 2 — structured extraction
# ---------------------------------------------------------------------------

async def extract_figure(
    client: AsyncOpenAI,
    jpg_path: Path,
    caption: str = "",
) -> dict[str, Any]:
    """Extract a figure as free JSON (``structure`` + ``markdown``).

    Returns ``{"summary", "confidence", "structure", "markdown"}``.
    Falls back to a prose description so a figure is never lost.
    """
    prompts = config.conversion.prompts
    for attempt in (1, 2):
        try:
            data = await _call_json(
                client, prompts.figure_extract, jpg_path,
                caption=caption, nudge=attempt == 2,
                debug_path=_debug_path(jpg_path, "figure_extract", attempt),
            )
            return render.validate_figure_payload(data)
        except Exception as e:
            logger.warning(
                "  Extraction attempt %d failed for %s: %s",
                attempt, jpg_path.name, e,
            )

    # Final fallback: prose description so the figure is never lost.
    logger.error("  Falling back to prose description for %s", jpg_path.name)
    description = await _call_text(
        client, prompts.figure_extract_unknown, jpg_path, caption=caption,
    )
    return {
        "summary": "",
        "confidence": "low",
        "structure": {"description": description},
        "markdown": description,
    }


# ---------------------------------------------------------------------------
# Figure: per-figure conversion
# ---------------------------------------------------------------------------


def _structured_path(jpg_path: Path) -> Path:
    return jpg_path.with_name(f"{jpg_path.stem}_structured.json")


def _load_figure_envelope(jpg_path: Path) -> dict[str, Any] | None:
    """Load the persisted figure envelope, if present and readable."""
    structured = _structured_path(jpg_path)
    if not structured.exists():
        return None
    try:
        envelope = json.loads(structured.read_text(encoding="utf-8"))
    except Exception:
        return None
    return envelope if isinstance(envelope, dict) else None


def _envelope_reusable(envelope: dict[str, Any] | None) -> bool:
    """True when the envelope carries a markdown rendering (new format).

    Legacy envelopes (per-type structure, no markdown) are not reusable —
    they fall through to a fresh conversion.
    """
    return envelope is not None and str(envelope.get("markdown") or "").strip() != ""


def _write_figure_outputs(jpg_path: Path, envelope: dict[str, Any]) -> None:
    structured_path = _structured_path(jpg_path)
    structured_path.write_text(
        json.dumps(envelope, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    md_path = jpg_path.with_suffix(".md")
    md_path.write_text(render.render_figure(envelope), encoding="utf-8")


async def _convert_figure(client: AsyncOpenAI, jpg_path: Path) -> bool:
    """Run the two-stage VLM flow for one figure and persist outputs."""
    try:
        return await _convert_figure_inner(client, jpg_path)
    except Exception as e:
        logger.error("  Conversion failed for %s: %s", jpg_path.name, e)
        return False


async def _convert_figure_inner(client: AsyncOpenAI, jpg_path: Path) -> bool:
    caption = _read_figure_caption(jpg_path)
    cls = await classify_figure(client, jpg_path, caption)
    payload = await extract_figure(client, jpg_path, caption=caption)

    envelope: dict[str, Any] = {
        "figure_id": jpg_path.stem,
        "type": cls.get("type", "unknown"),
        "summary": payload["summary"] or cls.get("summary", ""),
        "confidence": payload["confidence"],
        "structure": payload["structure"],
        "markdown": payload["markdown"],
    }
    panels = cls.get("panels")
    if panels:
        envelope["panels"] = panels

    try:
        _write_figure_outputs(jpg_path, envelope)
    except Exception as e:
        logger.error("  Failed to write outputs for %s: %s", jpg_path.name, e)
        return False
    return True


async def ocr_figures(
    data_dir: Path = DATA_DIR,
    overwrite: bool = False,
    episodes: list[str] | None = None,
) -> None:
    """Run the two-stage figure conversion for all figure images."""
    jpg_files = sorted(
        f for f in data_dir.rglob("*.jpg") if f.parent.name == "figures"
    )
    jpg_files = _filter_by_episodes(jpg_files, data_dir, episodes)

    if not jpg_files:
        logger.warning("No .jpg files found for figures under %s", data_dir)
        return

    skip_count = sum(
        1
        for f in jpg_files
        if _envelope_reusable(_load_figure_envelope(f))
        and f.with_suffix(".md").exists()
        and not overwrite
    )
    if skip_count:
        logger.info(
            "Found %d figure image(s), %d will be skipped "
            "(use --overwrite to regenerate)",
            len(jpg_files),
            skip_count,
        )
    else:
        logger.info("Found %d figure image(s)", len(jpg_files))

    logger.info(
        "Figure OCR concurrency: %d, model: %s",
        config.conversion.concurrency.figure_ocr, config.conversion.llm.model,
    )

    client = AsyncOpenAI(
        api_key=config.conversion.llm.api_key,
        base_url=config.conversion.llm.base_url,
        timeout=1800,
    )
    semaphore = asyncio.Semaphore(config.conversion.concurrency.figure_ocr)

    success_count = 0
    fail_count = 0
    skipped_count = 0
    rerendered_count = 0

    async def limited_convert(path: Path) -> None:
        nonlocal success_count, fail_count, skipped_count, rerendered_count  # noqa: E828
        envelope = _load_figure_envelope(path)
        md_path = path.with_suffix(".md")
        if (
            not overwrite
            and envelope is not None
            and _envelope_reusable(envelope)
        ):
            if md_path.exists():
                skipped_count += 1
                logger.info("  SKIP: %s", path.relative_to(data_dir))
                return
            # Markdown missing but the envelope is intact:
            # re-render deterministically without touching the VLM.
            md_path.write_text(render.render_figure(envelope), encoding="utf-8")
            rerendered_count += 1
            logger.info("  RE-RENDERED: %s", path.relative_to(data_dir))
            return
        # New figures, --overwrite, or legacy envelopes without markdown.
        async with semaphore:
            ok = await _convert_figure(client, path)
            if ok:
                success_count += 1
                logger.info("  OK: %s", path.relative_to(data_dir))
            else:
                fail_count += 1

    tasks = [limited_convert(p) for p in jpg_files]
    await asyncio.gather(*tasks)
    await client.close()

    logger.info(
        "Figure conversion done: %d converted, %d re-rendered, "
        "%d failed, %d skipped, %d total.",
        success_count,
        rerendered_count,
        fail_count,
        skipped_count,
        len(jpg_files),
    )


# ---------------------------------------------------------------------------
# Tables: graphic (image) tables -> structured JSON
# ---------------------------------------------------------------------------


def _table_structured_path(jpg_path: Path) -> Path:
    return jpg_path.with_name(f"{jpg_path.stem}_structured.json")


async def _convert_graphic_table(client: AsyncOpenAI, jpg_path: Path) -> bool:
    """OCR one graphic table into a structured envelope + markdown."""
    context = _build_table_context(jpg_path)
    prompt = config.conversion.prompts.table_ocr
    last_error: Exception | None = None
    for attempt in (1, 2):
        try:
            data = await _call_json(
                client, prompt, jpg_path,
                context=context, nudge=attempt == 2,
                debug_path=_debug_path(jpg_path, "table_ocr", attempt),
            )
            structure = render.validate_table_payload(data)
            envelope = {
                "table_id": jpg_path.stem,
                "summary": str(data.get("summary") or "").strip(),
                "confidence": _confidence(data.get("confidence")),
                "structure": structure,
            }
            _table_structured_path(jpg_path).write_text(
                json.dumps(envelope, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            jpg_path.with_suffix(".md").write_text(
                render.render_table_markdown(
                    structure["headers"],
                    structure["rows"],
                    structure["footnotes"],
                ),
                encoding="utf-8",
            )
            return True
        except Exception as e:
            last_error = e
            logger.warning(
                "  OCR attempt %d failed for %s: %s", attempt, jpg_path.name, e
            )
    logger.error("  Graphic table conversion failed for %s: %s", jpg_path.name, last_error)
    return False


async def ocr_tables(
    data_dir: Path = DATA_DIR,
    overwrite: bool = False,
    episodes: list[str] | None = None,
) -> None:
    """OCR all graphic table images into structured JSON + markdown."""
    jpg_files = sorted(
        f for f in data_dir.rglob("*.jpg") if f.parent.name == "tables"
    )
    jpg_files = _filter_by_episodes(jpg_files, data_dir, episodes)

    if not jpg_files:
        logger.warning("No .jpg files found for tables under %s", data_dir)
        return

    skip_count = sum(
        1
        for f in jpg_files
        if _table_structured_path(f).exists()
        and f.with_suffix(".md").exists()
        and not overwrite
    )
    if skip_count:
        logger.info(
            "Found %d table image(s), %d will be skipped "
            "(use --overwrite to regenerate)",
            len(jpg_files),
            skip_count,
        )
    else:
        logger.info("Found %d table image(s)", len(jpg_files))

    logger.info(
        "Table OCR concurrency: %d, model: %s",
        config.conversion.concurrency.table_ocr, config.conversion.llm.model,
    )

    client = AsyncOpenAI(
        api_key=config.conversion.llm.api_key,
        base_url=config.conversion.llm.base_url,
        timeout=1800,
    )
    semaphore = asyncio.Semaphore(config.conversion.concurrency.table_ocr)

    success_count = 0
    fail_count = 0
    skipped_count = 0

    async def limited_ocr(path: Path) -> None:
        nonlocal success_count, fail_count, skipped_count
        structured = _table_structured_path(path)
        md_path = path.with_suffix(".md")
        if structured.exists() and md_path.exists() and not overwrite:
            skipped_count += 1
            logger.info("  SKIP: %s", path.relative_to(data_dir))
            return
        if structured.exists() and not overwrite:
            envelope = json.loads(structured.read_text(encoding="utf-8"))
            s = envelope.get("structure", {})
            md_path.write_text(
                render.render_table_markdown(
                    s.get("headers", []),
                    s.get("rows", []),
                    s.get("footnotes", []),
                ),
                encoding="utf-8",
            )
            logger.info("  RE-RENDERED: %s", path.relative_to(data_dir))
            return
        async with semaphore:
            ok = await _convert_graphic_table(client, path)
            if ok:
                success_count += 1
                logger.info("  OK: %s", path.relative_to(data_dir))
            else:
                fail_count += 1

    tasks = [limited_ocr(p) for p in jpg_files]
    await asyncio.gather(*tasks)
    await client.close()

    logger.info(
        "Table OCR done: %d succeeded, %d failed, %d skipped, %d total.",
        success_count,
        fail_count,
        skipped_count,
        len(jpg_files),
    )


# ---------------------------------------------------------------------------
# Tables: JSON -> Markdown (LLM)
# ---------------------------------------------------------------------------


async def _convert_table(client: AsyncOpenAI, json_path: Path, data_dir: Path) -> bool:
    """Convert a single JSON table to markdown via LLM."""
    rel = json_path.relative_to(data_dir)
    context = _build_table_context(json_path)

    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        table_data = json.dumps(data)
    except Exception:
        logger.warning("  Failed to parse %s", json_path.name)
        return False

    if context:
        prompt = f"{context}\n\nTable data: {table_data}\n\n{config.conversion.prompts.table_json}"
    else:
        prompt = f"Table data: {table_data}\n\n{config.conversion.prompts.table_json}"

    debug_path = _debug_path(json_path, "table_json", 1)
    try:
        response = await client.chat.completions.create(
            model=config.conversion.table_json_llm.model,
            messages=[{"role": "user", "content": prompt}],
        )
        content = response.choices[0].message.content
        if content is None:
            logger.warning("  Empty response for %s", json_path.name)
            return False
        markdown = content.strip()
        if not markdown:
            _save_debug_response(debug_path, content)
            logger.warning("  Empty VLM response for %s", rel)
            return False
        md_path = json_path.with_suffix(".md")
        md_path.write_text(markdown, encoding="utf-8")
        return True
    except Exception as e:
        logger.error("  Conversion failed for %s: %s", rel, e)
        return False


async def convert_json_to_markdown(
    data_dir: Path = DATA_DIR,
    overwrite: bool = False,
    episodes: list[str] | None = None,
) -> None:
    """Convert all table JSON files to markdown."""
    json_files = sorted(data_dir.rglob("*/tables/*.json"))
    json_files = [
        f
        for f in json_files
        if not f.name.endswith("_extra.json")
        and not f.name.endswith("_structured.json")
    ]
    json_files = _filter_by_episodes(json_files, data_dir, episodes)

    if not json_files:
        logger.warning("No table JSON files found under %s", data_dir)
        return

    skip_count = sum(
        1 for f in json_files if f.with_suffix(".md").exists() and not overwrite
    )
    if skip_count:
        logger.info(
            "Found %d table JSON file(s), %d will be skipped "
            "(use --overwrite to regenerate)",
            len(json_files),
            skip_count,
        )
    else:
        logger.info("Found %d table JSON file(s)", len(json_files))

    logger.info(
        "JSON->MD concurrency: %d, model: %s",
        config.conversion.concurrency.table_json,
        config.conversion.table_json_llm.model,
    )

    client = AsyncOpenAI(
        api_key=config.conversion.table_json_llm.api_key,
        base_url=config.conversion.table_json_llm.base_url,
        timeout=1800,
    )
    semaphore = asyncio.Semaphore(config.conversion.concurrency.table_json)

    success_count = 0
    fail_count = 0
    skipped_count = 0

    async def limited_convert(path: Path) -> None:
        nonlocal success_count, fail_count, skipped_count
        md_path = path.with_suffix(".md")
        if md_path.exists() and not overwrite:
            skipped_count += 1
            logger.info("  SKIP: %s", path.relative_to(data_dir))
            return
        async with semaphore:
            ok = await _convert_table(client, path, data_dir)
            if ok:
                success_count += 1
                logger.info("  OK: %s", path.relative_to(data_dir))
            else:
                fail_count += 1

    tasks = [limited_convert(p) for p in json_files]
    await asyncio.gather(*tasks)
    await client.close()

    logger.info(
        "JSON->MD done: %d succeeded, %d failed, %d skipped, %d total.",
        success_count,
        fail_count,
        skipped_count,
        len(json_files),
    )


# ---------------------------------------------------------------------------
# Public: run all convert steps sequentially
# ---------------------------------------------------------------------------


def run_convert(
    data_dir: Path = DATA_DIR,
    overwrite: bool = False,
    episodes: list[str] | None = None,
) -> None:
    """Run all conversion steps sequentially.

    *episodes* limits the stage to the given episode folders
    (``None`` = all episodes under *data_dir*).
    """
    logger.info("=== Stage: Convert ===")
    if episodes:
        logger.info("Episode scope: %s", ", ".join(episodes))
    convert_all_tifs(data_dir, episodes=episodes)
    asyncio.run(ocr_tables(data_dir, overwrite=overwrite, episodes=episodes))
    asyncio.run(ocr_figures(data_dir, overwrite=overwrite, episodes=episodes))
    asyncio.run(
        convert_json_to_markdown(data_dir, overwrite=overwrite, episodes=episodes)
    )

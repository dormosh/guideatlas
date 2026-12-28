"""Generate a self-contained HTML report on figure/table conversion status.

Scans the scrape output directory for episode folders and classifies every
asset as converted or pending using the on-disk markers:

* figures        -> ``<id>_structured.json`` next to the image
* graphic tables -> ``<id>_structured.json`` next to the image
* HTML tables    -> ``<id>.md`` (the JSON->MD step never writes a
  ``_structured.json``; the raw ``<id>.json`` is the structured source)

The report is a single self-contained HTML file (Plotly inlined) themed
after the byteshape.com blog. Re-run it any time to refresh the report.

Usage::

    python -m guideatlas.tools.generate_conversion_report
    python -m guideatlas.tools.generate_conversion_report --data-dir output --out reports/conversion_report.html
"""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "output"
TEMPLATE_PATH = PROJECT_ROOT / "assets" / "report-template.html"
PLOTLY_JS = PROJECT_ROOT / "assets" / "plotly.min.js"
DEFAULT_OUT = PROJECT_ROOT / "reports" / "conversion_report.html"

_EPISODE_RE = re.compile(r"eh[a-z]+\d+")
_IMAGE_EXTS = (".tif", ".jpg")
_SKIP_SUFFIXES = ("_extra.json", "_structured.json")


class EpisodeRow(TypedDict):
    id: str
    status: str
    fig_total: int
    fig_done: int
    gtab_total: int
    gtab_done: int
    htab_total: int
    htab_done: int
    rem_fig: list[str]
    rem_gtab: list[str]
    rem_htab: list[str]
    orphans: list[str]


class ReportPayload(TypedDict):
    generated_at: str
    data_dir: str
    totals: dict[str, int]
    episodes: list[EpisodeRow]
    notes: list[str]
    command: str


def _natural_key(stem: str) -> tuple[int, str]:
    m = re.search(r"(\d+)$", stem)
    return (int(m.group(1)), stem) if m else (-1, stem)


def _figure_assets(folder: Path) -> set[str]:
    if not folder.is_dir():
        return set()
    return {
        name[: -len(ext)]
        for name in os.listdir(folder)
        if (ext := os.path.splitext(name)[1]) in _IMAGE_EXTS and (folder / name).is_file()
    }


def _table_assets(folder: Path) -> dict[str, str]:
    """Map table id stem -> ``graphic`` (tif/jpg) or ``html`` (json dump)."""
    assets: dict[str, str] = {}
    if not folder.is_dir():
        return assets
    for name in os.listdir(folder):
        path = folder / name
        if not path.is_file() or name.endswith(_SKIP_SUFFIXES):
            continue
        stem, ext = os.path.splitext(name)
        if ext in _IMAGE_EXTS:
            assets.setdefault(stem, "graphic")
        elif ext == ".json":
            assets[stem] = "html"
    return assets


def _orphan_extras(folder: Path) -> list[str]:
    """Table ids that have ``_extra.json`` but no source file and no output."""
    if not folder.is_dir():
        return []
    orphans: list[str] = []
    for name in os.listdir(folder):
        if not name.endswith("_extra.json") or not (folder / name).is_file():
            continue
        stem = name[: -len("_extra.json")]
        has_source = any((folder / f"{stem}{ext}").is_file() for ext in (".json", ".tif", ".jpg"))
        if not has_source and not (folder / f"{stem}.md").is_file():
            orphans.append(stem)
    return sorted(orphans, key=_natural_key)


def collect(data_dir: Path) -> list[EpisodeRow]:
    episodes = sorted(
        d for d in os.listdir(data_dir) if (data_dir / d).is_dir() and _EPISODE_RE.fullmatch(d)
    )
    rows: list[EpisodeRow] = []
    for ep in episodes:
        fig_dir = data_dir / ep / "figures"
        tab_dir = data_dir / ep / "tables"

        figs = _figure_assets(fig_dir)
        fig_done = {s for s in figs if (fig_dir / f"{s}_structured.json").is_file()}

        tabs = _table_assets(tab_dir)
        gtab = {s for s, k in tabs.items() if k == "graphic"}
        htab = {s for s, k in tabs.items() if k == "html"}
        gtab_done = {s for s in gtab if (tab_dir / f"{s}_structured.json").is_file()}
        htab_done = {s for s in htab if (tab_dir / f"{s}.md").is_file()}

        total = len(figs) + len(gtab) + len(htab)
        done = len(fig_done) + len(gtab_done) + len(htab_done)
        if total == 0:
            status = "no_assets"
        elif done == 0:
            status = "pending"
        elif done < total:
            status = "partial"
        else:
            status = "done"

        rows.append(
            {
                "id": ep,
                "status": status,
                "fig_total": len(figs),
                "fig_done": len(fig_done),
                "gtab_total": len(gtab),
                "gtab_done": len(gtab_done),
                "htab_total": len(htab),
                "htab_done": len(htab_done),
                "rem_fig": sorted(figs - fig_done, key=_natural_key),
                "rem_gtab": sorted(gtab - gtab_done, key=_natural_key),
                "rem_htab": sorted(htab - htab_done, key=_natural_key),
                "orphans": _orphan_extras(tab_dir),
            }
        )
    return rows


def build_notes(rows: list[EpisodeRow], data_dir: Path) -> list[str]:
    notes: list[str] = []
    for r in rows:
        ep = r["id"]
        # HTML-only episodes have no _structured.json files at all but are complete.
        if r["status"] == "done" and r["fig_total"] == 0 and r["gtab_total"] == 0 and r["htab_total"] > 0:
            notes.append(
                f"<b>{ep}</b> has no <code>_structured.json</code> files anywhere, but is fully "
                f"converted: all {r['htab_total']} of its tables are HTML tables (the JSON->MD step "
                f"never writes a structured envelope — the raw <code>&lt;id&gt;.json</code> is the "
                f"structured source, and every <code>&lt;id&gt;.md</code> exists)."
            )
        if r["orphans"]:
            ids = ", ".join(f"{o.removeprefix(ep + '-')}" for o in r["orphans"])
            notes.append(
                f"<b>{ep}</b>: {len(r['orphans'])} tables have only <code>_extra.json</code> "
                f"({ids}) — the source was never scraped, so they cannot be converted."
            )
    no_assets = [r["id"] for r in rows if r["status"] == "no_assets"]
    if no_assets:
        notes.append(
            "<b>" + ", ".join(f"<code>{ep}</code>" for ep in no_assets)
            + "</b>: <code>figures/</code> and <code>tables/</code> are empty — nothing to convert."
        )
    legacy_eps = []
    for r in rows:
        if r["status"] not in ("pending", "partial"):
            continue
        ep = r["id"]
        fig_md = any((data_dir / ep / "figures" / f"{s}.md").is_file() for s in r["rem_fig"])
        gtab_md = any((data_dir / ep / "tables" / f"{s}.md").is_file() for s in r["rem_gtab"])
        if fig_md or gtab_md:
            legacy_eps.append(ep)
    if legacy_eps:
        names = ", ".join(f"<code>{ep}</code>" for ep in legacy_eps)
        notes.append(
            f"Pending episodes ({names}) contain <b>legacy <code>.md</code> files</b> from an older "
            "converter run. Those do not block re-conversion: without a reusable "
            "<code>&lt;id&gt;_structured.json</code> envelope, a plain <code>convert</code> run re-runs "
            "the VLM for the figures/graphic tables and overwrites the legacy markdown. HTML tables "
            "that already have an <code>.md</code> are skipped."
        )
    return notes


def build_payload(data_dir: Path) -> ReportPayload:
    rows = collect(data_dir)
    pending = [r for r in rows if r["status"] in ("pending", "partial")]
    totals = {
        "episodes": len(rows),
        "done": sum(r["status"] == "done" for r in rows),
        "pending": sum(r["status"] in ("pending", "partial") for r in rows),
        "no_assets": sum(r["status"] == "no_assets" for r in rows),
        "assets_total": sum(r["fig_total"] + r["gtab_total"] + r["htab_total"] for r in rows),
        "assets_done": sum(r["fig_done"] + r["gtab_done"] + r["htab_done"] for r in rows),
        "rem_fig": sum(len(r["rem_fig"]) for r in rows),
        "rem_gtab": sum(len(r["rem_gtab"]) for r in rows),
        "rem_htab": sum(len(r["rem_htab"]) for r in rows),
    }
    totals["assets_remaining"] = totals["rem_fig"] + totals["rem_gtab"] + totals["rem_htab"]
    command = (
        "python pipeline/runner.py convert --data-dir "
        + data_dir.name
        + " --episode "
        + ",".join(r["id"] for r in sorted(pending, key=lambda r: r["id"]))
    )
    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "data_dir": data_dir.name,
        "totals": totals,
        "episodes": rows,
        "notes": build_notes(rows, data_dir),
        "command": command,
    }


def render_html(payload: ReportPayload) -> str:
    if not TEMPLATE_PATH.is_file():
        raise SystemExit(f"Template not found at {TEMPLATE_PATH}")
    if not PLOTLY_JS.is_file():
        raise SystemExit(f"Plotly JS not found at {PLOTLY_JS}")
    template = TEMPLATE_PATH.read_text(encoding="utf-8")
    data_json = json.dumps(payload)
    return template.replace("__PLOTLY_JS__", PLOTLY_JS.read_text(encoding="utf-8")).replace(
        "__DATA__", data_json
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the HTML conversion-status report.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    payload = build_payload(args.data_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_html(payload), encoding="utf-8")
    t = payload["totals"]
    print(
        f"Wrote {args.out} ({t['episodes']} episodes: {t['done']} done, {t['pending']} pending, "
        f"{t['no_assets']} no-assets; {t['assets_remaining']} assets remaining)"
    )


if __name__ == "__main__":
    main()

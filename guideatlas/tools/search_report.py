"""Run a hybrid node-graph search and generate a self-contained HTML report.

Performs a hybrid search (BM25 lexical + cosine semantic, fused per
guideline with Reciprocal Rank Fusion) across all loaded node graphs via
``GuidelineStore.search()`` and renders the hits as a single self-contained
HTML file.

Hybrid is mandatory: the query is embedded first as a health check, and the
script aborts with a clear error when the embedding endpoint is
unavailable — there is no silent BM25-only fallback.

Usage:
    python -m guideatlas.tools.search_report "query" [--limit 20] [--episode ehab368]
                                  [--output path.html]

Defaults to writing ``reports/search_report_<query-slug>.html``.
"""

from __future__ import annotations

import argparse
import html
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from guideatlas.pipeline import GUIDE_DIR, PROJECT_ROOT
from guideatlas.pipeline.config import config
from guideatlas.pipeline.embedding import create_embedder, embed_text
from guideatlas.pipeline.guideline_store import GuidelineStore


def slugify(query: str) -> str:
    """Reduce *query* to a filesystem-safe filename slug."""
    slug = re.sub(r"[^a-z0-9]+", "-", query.lower()).strip("-")
    return slug[:48].strip("-") or "query"


def enrich_hits(store: GuidelineStore, results: list[dict[str, Any]]) -> None:
    """Attach the node's full markdown content + body context to table/figure hits.

    Chunk hits already carry their raw text inline and section hits carry
    an expanded children menu, so only table/figure hits are enriched
    (the node's complete ``content.markdown`` plus ``content.context`` —
    nothing is truncated).
    """
    for hit in results:
        if hit["type"] not in ("table", "figure"):
            continue
        node = store.get_node(hit["id"], hit["episode"])
        content = node.get("content", {}) if node else {}
        hit["_content"] = content.get("markdown", "") or ""
        hit["_context"] = content.get("context", "") or ""


def _render_hit_card(rank: int, hit: dict[str, Any]) -> str:
    """Render one search hit as an HTML card."""
    pct = hit["score"] * 100
    sem = hit.get("semantic_score")
    sem_html = (
        f'<span class="sem">{sem:+.3f}</span>'
        if sem is not None
        else '<span class="sem dim">n/a</span>'
    )
    ept = ""
    if hit.get("episode_title"):
        year = f" ({hit['episode_year']})" if hit.get("episode_year") else ""
        ept = (
            f'<span class="ept">{html.escape(hit["episode_title"])}'
            f"{html.escape(year)}</span>"
        )
    blocks = [
        f'<div class="rank">{rank}</div>',
        f'<div class="barwrap"><div class="bar" style="width:{pct:.0f}%"></div>'
        f'<span class="barlabel">{hit["score"]:.3f}</span></div>',
        f'<div class="row"><span class="badge type-{hit["type"]}">{html.escape(hit["type"])}</span>'
        f'<span class="ep">{html.escape(hit["episode"])}</span>{ept}'
        f'<code class="nid">{html.escape(hit["id"])}</code>{sem_html}</div>',
        f'<h3>{html.escape(hit["title"])}</h3>',
        # hit["path"] is already a joined breadcrumb string
        f'<div class="crumb">{html.escape(hit["path"])}</div>',
    ]
    if hit["type"] == "chunk":
        blocks.append(f'<div class="text">{html.escape(hit.get("text", ""))}</div>')
    elif hit["type"] in ("table", "figure"):
        if hit.get("_context"):
            blocks.append(
                f'<div class="context"><b>Context in body:</b> '
                f'{html.escape(hit["_context"])}</div>'
            )
        if hit.get("_content"):
            blocks.append(f'<div class="preview"><pre>{html.escape(hit["_content"])}</pre></div>')
    elif hit["type"] == "section" and hit.get("children"):
        items = "".join(
            f'<li><span class="ct-type">{html.escape(c.get("type", ""))}</span> '
            f'{html.escape(c.get("title", ""))}</li>'
            for c in hit["children"]
        )
        total = hit.get("total_children", len(hit["children"]))
        extra = (
            f' <span class="more">(+{total - len(hit["children"])} more)</span>'
            if total > len(hit["children"])
            else ""
        )
        blocks.append(f'<div class="kids">Children:{extra}<ul>{items}</ul></div>')
    return '<div class="card"><div class="body">' + "".join(blocks) + "</div></div>"


def render_report(data: dict[str, Any]) -> str:
    """Render the full self-contained HTML report for *data*."""
    cards = "".join(_render_hit_card(i, hit) for i, hit in enumerate(data["results"], 1))
    if not data["results"]:
        cards = '<div class="empty">No hits for this query.</div>'
    summaries_rows = "".join(
        f'<tr><td>{html.escape(s["episode"])}</td>'
        f'<td class="t">{html.escape(s.get("title", ""))}</td>'
        f'<td>{html.escape(s.get("doi", ""))}</td>'
        f'<td>{html.escape(str(s.get("year", "")))}</td>'
        f'<td>{s.get("total_nodes", "")}</td><td>{s.get("sections", "")}</td>'
        f'<td>{s.get("tables", "")}</td><td>{s.get("figures", "")}</td></tr>'
        for s in data["summaries"]
    )
    generated = datetime.now().strftime("%Y-%m-%d %H:%M %Z")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Node Graph Search Report — {html.escape(data["query"])}</title>
<style>
  :root {{ --ink:#1a2230; --muted:#5b6b7f; --line:#e2e8f0; --bg:#f6f8fb; --accent:#2563eb; }}
  * {{ box-sizing:border-box; }}
  body {{ font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
         margin:0; background:var(--bg); color:var(--ink); line-height:1.55; }}
  .wrap {{ max-width:960px; margin:0 auto; padding:28px 20px 60px; }}
  header h1 {{ font-size:1.45rem; margin:0 0 4px; }}
  header .q {{ font-size:1.05rem; color:var(--accent); font-weight:600; margin:6px 0 14px; }}
  .meta {{ display:flex; flex-wrap:wrap; gap:8px 18px; font-size:.85rem; color:var(--muted);
           border-top:1px solid var(--line); border-bottom:1px solid var(--line); padding:10px 0; margin-bottom:18px; }}
  .meta b {{ color:var(--ink); font-weight:600; }}
  .card {{ background:#fff; border:1px solid var(--line); border-radius:10px; padding:14px 16px 16px;
           margin-bottom:14px; display:flex; gap:14px; }}
  .rank {{ flex:0 0 30px; height:30px; border-radius:50%; background:var(--ink); color:#fff;
           font-weight:700; font-size:.9rem; display:flex; align-items:center; justify-content:center; margin-top:3px; }}
  .card > .body {{ flex:1; min-width:0; }}
  .barwrap {{ position:relative; height:10px; background:#edf1f7; border-radius:5px; margin:2px 0 8px; }}
  .bar {{ height:100%; background:linear-gradient(90deg,#60a5fa,var(--accent)); border-radius:5px; }}
  .barlabel {{ position:absolute; right:0; top:-18px; font-size:.75rem; font-weight:700; color:var(--accent); }}
  .row {{ display:flex; align-items:center; gap:10px; flex-wrap:wrap; font-size:.85rem; }}
  .badge {{ padding:2px 9px; border-radius:999px; font-size:.72rem; font-weight:700; letter-spacing:.03em; color:#fff; }}
  .type-section {{ background:#0e7490; }} .type-chunk {{ background:#4b5563; }}
  .type-table {{ background:#b45309; }} .type-figure {{ background:#7c3aed; }}
  .ep {{ font-weight:700; }}
  .ept {{ color:var(--muted); font-size:.8rem; }}
  .nid {{ font-size:.78rem; background:#f1f5f9; padding:2px 6px; border-radius:4px; color:var(--muted); }}
  .sem {{ font-size:.78rem; color:#047857; font-weight:600; }} .sem.dim {{ color:var(--muted); }}
  h3 {{ font-size:1.02rem; margin:8px 0 2px; }}
  .crumb {{ font-size:.78rem; color:var(--muted); margin-bottom:8px; }}
  .text {{ background:#f8fafc; border:1px solid var(--line); border-radius:8px; padding:10px 12px;
           font-size:.88rem; white-space:pre-wrap; }}
  .context {{ font-size:.85rem; color:var(--muted); font-style:italic; margin:4px 0; }}
  .preview pre {{ background:#f8fafc; border:1px solid var(--line); border-radius:8px; padding:10px 12px;
           font-size:.8rem; white-space:pre-wrap; margin:4px 0; }}
  .kids {{ font-size:.85rem; }} .kids ul {{ margin:4px 0 0; padding-left:18px; }}
  .ct-type {{ font-size:.7rem; color:var(--muted); text-transform:uppercase; margin-right:4px; }}
  .more {{ color:var(--muted); }}
  .empty {{ background:#fff; border:1px solid var(--line); border-radius:10px; padding:18px;
            color:var(--muted); }}
  h2 {{ font-size:1.1rem; margin:30px 0 10px; }}
  table.sum {{ width:100%; border-collapse:collapse; font-size:.82rem; background:#fff;
               border:1px solid var(--line); border-radius:8px; overflow:hidden; }}
  .sum th,.sum td {{ border-bottom:1px solid var(--line); padding:6px 10px; text-align:left; }}
  .sum th {{ background:#eef2f7; }} .sum td.t {{ max-width:340px; }}
  details {{ background:#fff; border:1px solid var(--line); border-radius:10px; padding:10px 14px; }}
  details summary {{ cursor:pointer; font-weight:600; font-size:.9rem; }}
  .foot {{ margin-top:26px; font-size:.78rem; color:var(--muted); }}
</style>
</head>
<body><div class="wrap">
<header>
  <h1>Node Graph Search Report</h1>
  <div class="q">Query: “{html.escape(data["query"])}”</div>
  <div class="meta">
    <span><b>Mode:</b> {html.escape(data["mode"])}</span>
    <span><b>Embeddings:</b> {html.escape(data["embedding_model"])} @ {html.escape(data["embedding_endpoint"])}</span>
    <span><b>Guidelines:</b> {data["guidelines_loaded"]}</span>
    <span><b>Search time:</b> {data["elapsed_s"]}s</span>
    <span><b>Generated:</b> {generated}</span>
  </div>
</header>

<h2>Results (top {len(data["results"])} across all guidelines)</h2>
{cards}

<details open>
  <summary>How to read the scores</summary>
  <p style="font-size:.85rem">
  <b>score</b> — hybrid score (BM25 + cosine similarity fused per guideline with Reciprocal Rank Fusion),
  min-max normalized within this returned set: <b>1.0 = top hit</b>, a relative confidence, not an absolute
  similarity.<br>
  <b>sem</b> — raw cosine similarity between the query embedding and the node embedding (embedded nodes only).
  </p>
</details>

<h2>Loaded guidelines ({data["guidelines_loaded"]})</h2>
<table class="sum">
  <thead><tr><th>Episode</th><th>Title</th><th>DOI</th><th>Year</th><th>Nodes</th><th>Sections</th><th>Tables</th><th>Figures</th></tr></thead>
  <tbody>{summaries_rows}</tbody>
</table>

<div class="foot">Generated by <code>guideatlas/tools/search_report.py</code> using
<code>guideatlas.pipeline.guideline_store.GuidelineStore.search()</code> over graphs in
<code>{html.escape(data["graph_dir"])}</code>. Chunk hits show the raw chunk text inline; section
hits show an expanded children menu; table/figure hits show the full node content pulled from the node.
Every hit shows its guideline's title and year when the graph metadata carries them.</div>
</div></body></html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hybrid-search the node graphs and generate an HTML report."
    )
    parser.add_argument("query", help="search query")
    parser.add_argument("--limit", type=int, default=20, help="max hits (default: 20)")
    parser.add_argument("--episode", default=None, help="scope to one guideline (episode)")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="output HTML path (default: reports/search_report_<query-slug>.html)",
    )
    args = parser.parse_args()

    graph_dir = Path(os.environ.get("NODE_GRAPH_DIR", GUIDE_DIR))
    if not graph_dir.is_dir():
        sys.exit(f"error: graph directory not found: {graph_dir}")

    embedder = create_embedder()
    try:
        # Health check: hybrid search is mandatory — abort clearly if the
        # embedding endpoint cannot embed the query.
        try:
            embed_text(embedder, args.query)
        except Exception as exc:
            sys.exit(
                f"error: embedding endpoint {config.embedding.base_url} is unavailable "
                f"({exc}); hybrid search requires a working embedding server"
            )

        store = GuidelineStore.from_dir(graph_dir, embedder=embedder)
        if not store.summaries():
            sys.exit(f"error: no node graphs found in {graph_dir}")

        t0 = time.time()
        results = store.search(args.query, args.episode, limit=args.limit)
        elapsed = round(time.time() - t0, 2)
        if args.episode:
            # Cross-guideline search tags hits with their episode; the
            # scoped path does not, so tag them here for uniform rendering.
            for hit in results:
                hit["episode"] = args.episode
        enrich_hits(store, results)
    finally:
        embedder.close()

    data: dict[str, Any] = {
        "query": args.query,
        "mode": "hybrid (BM25 + semantic cosine, RRF fusion)",
        "embedding_model": config.embedding.model,
        "embedding_endpoint": config.embedding.base_url,
        "elapsed_s": elapsed,
        "graph_dir": str(graph_dir),
        "guidelines_loaded": len(store.summaries()),
        "summaries": store.summaries(),
        "results": results,
    }

    out_path = args.output or PROJECT_ROOT / "reports" / f"search_report_{slugify(args.query)}.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_report(data), encoding="utf-8")

    scope = args.episode or "all guidelines"
    print(f"Hybrid search: {len(results)} hits for {args.query!r} in {scope} ({elapsed}s)")
    for i, hit in enumerate(results, 1):
        sem = hit.get("semantic_score")
        sem_s = f"{sem:+.3f}" if sem is not None else "  —  "
        title = " ".join(hit["title"].split())[:60]
        print(f"{i:2d}. {hit['score']:.3f}  sem={sem_s}  {hit['episode']:9s} {hit['type']:8s} {title}")
    print(f"Report: {out_path}")


if __name__ == "__main__":
    main()

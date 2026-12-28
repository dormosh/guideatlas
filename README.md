<p align="center">
  <img src="assets/logo.svg" alt="GuideAtlas" width="344" />
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-3776ab" />
  <img alt="Selenium" src="https://img.shields.io/badge/selenium-4.x-43853d" />
  <img alt="BeautifulSoup" src="https://img.shields.io/badge/beautifulsoup-4.x-ff7b00" />
  <img alt="FastMCP" src="https://img.shields.io/badge/FastMCP-HTTP-8b5cf6" />
  <img alt="Ruff" src="https://img.shields.io/badge/ruff-lint-f57c00" />
</p>

<p align="center">
  <strong>ESC guidelines for AI agents.</strong>
</p>

**GuideAtlas** turns <a href="https://www.escardio.org/Guidelines/Clinical-Practice-Guidelines">ESC clinical
guidelines</a> — published as <a href="https://academic.oup.com/eurheartj">European Heart Journal</a> articles — into
structured, searchable knowledge trees: articles are scraped from Oxford Academic (Cloudflare-resilient), tables and
figures are converted to Markdown by local LLMs, everything is organised into hierarchical node graphs with optional
embeddings, and the result is served to MCP clients over HTTP.

> [!NOTE]
> GuideAtlas scrapes a publisher-hosted site (Oxford Academic / Oxford University Press). It may stop working when the
> site's structure changes, and aggressive use can trip anti-bot protection. Run it responsibly, at a conservative
> rate, for research purposes, in line with the publisher's terms of service and applicable law.

## See it in action

A real agent session — Qwen4-35B-Strata driving the live MCP server against the loaded corpus. The agent
identifies the 2026 ESC heart failure guideline on its own, searches it (hybrid BM25 + semantic), pulls the
definition sections and tables, and answers with cited node ids. Ten tool calls, 45 s of real time, replayed
here at ~2× speed.

<p align="center">
  <img src="assets/demo.gif" alt="Agent session: the question 'How do the 2026 ESC heart failure guidelines define HFrEF vs HFpEF?' answered live via the GuideAtlas MCP server — list_guidelines, scoped hybrid search, section and table pulls, grounded answer" width="100%" />
</p>

## Quickstart

**Requirements** — Python 3.10+ · Chrome + matching chromedriver (`CHROME_PATH` for a custom binary) ·
OpenAI-compatible endpoints, defaults targeting local [llama.cpp] at `http://127.0.0.1:8080/v1`: a vision model for
figure/graphic-table OCR (`conversion.llm`), a text model for JSON→Markdown tables (`conversion.table_json_llm`), and
an embedding model (`embedding`). Xvfb auto-starts on headless Linux.

```bash
python -m pip install -e ".[pipeline]"   # or ".[dev]" for ruff/mypy/pytest

guideatlas all --urls hf_url.txt --embed   # scrape → convert → graphs
python -m guideatlas.pipeline.mcp_server   # serves http://127.0.0.1:8081/mcp
```

`hf_url.txt` (any `--urls` file) holds one article URL per line.

## Pipeline

<p align="center">
  <img src="assets/pipeline.svg" alt="GuideAtlas pipeline diagram" width="100%" />
</p>

| Stage   | Command                             | Result                                                                  |
| ------- | ----------------------------------- | ----------------------------------------------------------------------- |
| Scrape  | `guideatlas scrape`                 | article → `output/<episode>/`: body, tables, figures, `meta.json`       |
| Convert | `guideatlas convert`                | TIF→JPG; tables & figures → Markdown via local LLMs                     |
| Graph   | `guideatlas graph [--embed]`        | hierarchical node graph → `node_graphs/` (+ embeddings sidecar)         |
| Serve   | `python -m guideatlas.pipeline.mcp_server` | read-only MCP tools over every loaded graph                   |

`guideatlas all` runs the three stages in sequence. Existing non-empty artifacts are skipped unless `--overwrite`.

## CLI

| Command | Key flags                                                                   |
| ------- | --------------------------------------------------------------------------- |
| `scrape`  | `--urls FILE`*, `--output DIR`*, `--extract body,tables,figures,references`, `--overwrite` |
| `convert` | `--data-dir DIR`, `--episode ID[,ID…]`, `--overwrite`                       |
| `graph`   | `--data-dir DIR`, `--output-dir DIR`, `--episode ID`, `--embed`, `--overwrite` |
| `all`     | every flag above, applied to the three stages in sequence                   |

\* required.

```bash
guideatlas scrape --urls hf_url.txt --output output
guideatlas convert --episode ehab368,ehac237 --overwrite
guideatlas graph --episode ehab368 --embed --overwrite
```

## MCP server

Requires the pipeline extras and graphs already built (`guideatlas graph --embed` enables semantic search). Start with
`python -m guideatlas.pipeline.mcp_server`: streamable-HTTP endpoint at `http://127.0.0.1:8081/mcp` (`mcp.host` /
`mcp.port` in [config.yaml](config.yaml); graph dir overridable via `NODE_GRAPH_DIR`, default `node_graphs/`). All
tools are read-only and accept an optional `episode` to scope a query — omit it to search every loaded guideline. If
the embedding endpoint is unreachable, `search` degrades to BM25-only and the server still starts. Figure and
graphic-table images are also fetchable at `GET /images/<episode>/figures|tables/<id>.jpg`.

| Tool                  | Purpose                                                                                     |
| --------------------- | ------------------------------------------------------------------------------------------- |
| `list_guidelines`     | loaded guidelines: episode, title, DOI, year, node counts                                   |
| `get_toc`             | section hierarchy / table of contents                                                       |
| `get_node`            | one node by id                                                                              |
| `get_children`        | direct children of a node                                                                   |
| `get_context`         | a node plus its surrounding subtree (depth 0–5)                                             |
| `get_subtree`         | the full subtree rooted at a node                                                           |
| `search`              | hybrid BM25 + semantic search (RRF); filters `node_type`, `depth`, `level`, `limit`; hits carry normalised scores and inline chunk text |
| `list_tables`         | all table nodes; `response_type="csv"` for compact output                                   |
| `list_figures`        | all figure nodes; `response_type="csv"` for compact output                                  |

> [!TIP]
> Responses over 50 KB carry a `_warning` suggesting smaller alternatives — prefer CSV listings and scoped searches
> when driving an LLM agent.

## Output

```
output/<episode>/
├── body.txt                 # full article text; tables/figures appear as placeholders ([ehab368-T1], [ehab368-f1])
├── references.json          # cited publications
├── meta.json                # title, DOI, publication dates
├── tables/
│   ├── <id>.json            # HTML tables (raw dump)
│   ├── <id>.tif / .jpg      # graphic tables (image, converted)
│   ├── <id>_extra.json      # title / footer metadata
│   ├── <id>_structured.json # graphic tables: OCR envelope (summary + structure)
│   └── <id>.md              # converted Markdown
└── figures/
    ├── <id>.tif / .jpg      # original + converted
    ├── <id>.txt             # caption
    ├── <id>_structured.json # VLM envelope: type, structure, model-authored markdown
    └── <id>.md              # rendered figure Markdown
```

The graph stage writes `node_graphs/<episode>_node_graph.json`: `metadata` (title, DOI, year, node counts,
`version: 3`), a `toc` tree, and `nodes` of type `section` / `chunk` / `table` / `figure` with parent links, depth,
breadcrumb paths and sibling pointers. Node ids: `sec_<NNN>_<slug>`, `chk_<NNN>_<NN>_<hash>`, `tbl_<table_id>`,
`fig_<figure_id>`. Embeddings live in a sibling sidecar `<episode>_node_graph_embeddings.json` — the graph file never
contains vectors. Legacy graphs with an inline `search_index` migrate in place with
`python -m guideatlas.tools.migrate_graphs`.

## Configuration

[`config.yaml`](config.yaml) and [`prompts.yaml`](prompts.yaml) are required and validated at import — a missing or
mistyped key raises `ConfigError` with the dotted YAML path. For per-machine overrides, create a partial
`config.local.yaml` (gitignored); it is deep-merged over the base.

| Group         | Contents                                                                      |
| ------------- | ----------------------------------------------------------------------------- |
| `scraper`     | retry counts, Cloudflare timing                                               |
| `conversion`  | vision + text LLM endpoints, per-task concurrency, `jpeg_quality`             |
| `graph`       | `chunk_max_chars`                                                             |
| `embedding`   | endpoint, model, concurrency, retries (an embedding model, not an LLM)        |
| `search`      | topic-mode expansion gates (`expand_top_n`, `expand_child_cap`)               |
| `mcp`         | `host`, `port`                                                                |

Prompt keys: `table_json`, `table_ocr`, `figure_classify`, `figure_extract`, `figure_extract_unknown`. Code reads the
shared frozen-dataclass instance at call time: `from guideatlas.pipeline.config import config`.

## Layout

```
guideatlas/
├── config.yaml  prompts.yaml        # required configuration
├── assets/                          # logo, pipeline diagram, report template + vendored Plotly JS
├── guideatlas/
│   ├── __main__.py                  # python -m guideatlas → runner CLI
│   ├── scraper/                     # cli.py, eurheartj.py, browser.py, extractors.py, cache.py, models.py, article_meta.py
│   ├── pipeline/                    # runner, config, converter, render, graph_builder, node_graph, guideline_store, bm25_index, embedding, mcp_server
│   └── tools/                       # backfill_meta, migrate_graphs, search_report, generate_conversion_report
├── demo/                            # offline graph viewers + jq cheatsheet
└── tests/                           # 437 tests (synthetic HTML, mocked LLM clients)
```

## Development

```bash
ruff check
mypy guideatlas/
python -m pytest tests/ -v
```

Extractor tests run against synthetic HTML (no network), browser tests check Cloudflare heuristics without real
Selenium, and pipeline tests mock LLM clients.

[llama.cpp]: https://github.com/ggml-org/llama.cpp

"""Shared configuration, loaded from config.yaml + prompts.yaml into dataclasses.

Dataclass fields mirror the YAML leaves 1:1. The single shared instance is
exposed as `config`; consumers import it via `from guideatlas.pipeline.config import config`.
"""

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "output"
GUIDE_DIR = PROJECT_ROOT / "node_graphs"


class ConfigError(RuntimeError):
    """Raised when the YAML config is missing or invalid."""


# ---------------------------------------------------------------------------
# Config dataclasses (frozen; fields mirror the YAML leaves)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LLMClientConfig:
    """OpenAI-compatible LLM client for the conversion stage."""

    base_url: str
    model: str
    api_key: str


@dataclass(frozen=True)
class RetriesConfig:
    url_max_retries: int
    html_fetch_retries: int


@dataclass(frozen=True)
class CloudflareConfig:
    initial_wait: int
    challenge_timeout: int
    clearance_check_interval: int
    reload_wait: int


@dataclass(frozen=True)
class ScraperConfig:
    retries: RetriesConfig
    cloudflare: CloudflareConfig


@dataclass(frozen=True)
class ConversionPromptsConfig:
    table_json: str
    table_ocr: str
    figure_classify: str
    figure_extract: str
    figure_extract_unknown: str


@dataclass(frozen=True)
class ConversionConcurrencyConfig:
    table_json: int
    table_ocr: int
    figure_ocr: int


@dataclass(frozen=True)
class ConversionConfig:
    jpeg_quality: int
    llm: LLMClientConfig
    table_json_llm: LLMClientConfig
    concurrency: ConversionConcurrencyConfig
    prompts: ConversionPromptsConfig


@dataclass(frozen=True)
class GraphConfig:
    """Graph stage options (pipeline/graph_builder.py)."""

    chunk_max_chars: int


@dataclass(frozen=True)
class EmbeddingConfig:
    """OpenAI-compatible embedding endpoint (not an LLM)."""

    base_url: str
    model: str
    api_key: str
    concurrency: int
    max_retries: int


@dataclass(frozen=True)
class SearchConfig:
    """Search result expansion (pipeline/guideline_store.py)."""

    expand_top_n: int
    expand_child_cap: int


@dataclass(frozen=True)
class McpConfig:
    host: str
    port: int


@dataclass(frozen=True)
class AppConfig:
    scraper: ScraperConfig
    conversion: ConversionConfig
    graph: GraphConfig
    embedding: EmbeddingConfig
    search: SearchConfig
    mcp: McpConfig


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

# Dotted YAML path in config.yaml -> expected type (presence + type check)
_REQUIRED: list[tuple[str, type]] = [
    ("scraper.retries.url_max_retries", int),
    ("scraper.retries.html_fetch_retries", int),
    ("scraper.cloudflare.initial_wait", int),
    ("scraper.cloudflare.challenge_timeout", int),
    ("scraper.cloudflare.clearance_check_interval", int),
    ("scraper.cloudflare.reload_wait", int),
    ("conversion.jpeg_quality", int),
    ("conversion.llm.base_url", str),
    ("conversion.llm.model", str),
    ("conversion.llm.api_key", str),
    ("conversion.table_json_llm.base_url", str),
    ("conversion.table_json_llm.model", str),
    ("conversion.table_json_llm.api_key", str),
    ("conversion.concurrency.table_json", int),
    ("conversion.concurrency.table_ocr", int),
    ("conversion.concurrency.figure_ocr", int),
    ("graph.chunk_max_chars", int),
    ("embedding.base_url", str),
    ("embedding.model", str),
    ("embedding.api_key", str),
    ("embedding.concurrency", int),
    ("embedding.max_retries", int),
    ("search.expand_top_n", int),
    ("search.expand_child_cap", int),
    ("mcp.host", str),
    ("mcp.port", int),
]

# Required string keys in prompts.yaml
_PROMPT_KEYS: tuple[str, ...] = (
    "table_json",
    "table_ocr",
    "figure_classify",
    "figure_extract",
    "figure_extract_unknown",
)


def _load_mapping(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"config root must be a mapping: {path}")
    return data


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _lookup(data: Any, path: str) -> Any:
    node = data
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            raise ConfigError(f"missing required key: {path}")
        node = node[part]
    return node


def _has_path(data: Any, path: str) -> bool:
    node = data
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return False
        node = node[part]
    return True


def _validate(data: dict[str, Any], config_path: Path) -> None:
    missing = [path for path, _ in _REQUIRED if not _has_path(data, path)]
    if missing:
        raise ConfigError(
            f"missing required key(s) in {config_path}: {', '.join(missing)}"
        )
    for path, expected in _REQUIRED:
        value = _lookup(data, path)
        if isinstance(value, bool) or not isinstance(value, expected):
            raise ConfigError(
                f"key {path!r} must be {expected.__name__}, "
                f"got {type(value).__name__}"
            )


def _build(cls: type, data: dict[str, Any]) -> Any:
    """Instantiate a flat dataclass from a mapping, ignoring extra keys."""
    fields = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in fields})


def load_config(root: Path | None = None) -> AppConfig:
    """Load and validate config.yaml + prompts.yaml into an AppConfig.

    config.local.yaml (optional) is deep-merged over config.yaml. Raises
    ConfigError if a file is missing, a root is not a mapping, required keys
    are absent, or key types are wrong.
    """
    base = root if root is not None else PROJECT_ROOT
    config_path = base / "config.yaml"
    prompts_path = base / "prompts.yaml"
    local_path = base / "config.local.yaml"

    if not config_path.is_file():
        raise ConfigError(f"config file not found: {config_path}")
    if not prompts_path.is_file():
        raise ConfigError(f"config file not found: {prompts_path}")

    data = _load_mapping(config_path)
    if local_path.is_file():
        data = _deep_merge(data, _load_mapping(local_path))

    _validate(data, config_path)

    prompts = _load_mapping(prompts_path)
    for key in _PROMPT_KEYS:
        value = prompts.get(key)
        if not isinstance(value, str):
            raise ConfigError(
                f"key {key!r} in {prompts_path} must be str, "
                f"got {type(value).__name__}"
            )

    scraper = data["scraper"]
    conversion = data["conversion"]
    return AppConfig(
        scraper=ScraperConfig(
            retries=_build(RetriesConfig, scraper["retries"]),
            cloudflare=_build(CloudflareConfig, scraper["cloudflare"]),
        ),
        conversion=ConversionConfig(
            jpeg_quality=conversion["jpeg_quality"],
            llm=_build(LLMClientConfig, conversion["llm"]),
            table_json_llm=_build(LLMClientConfig, conversion["table_json_llm"]),
            concurrency=_build(
                ConversionConcurrencyConfig, conversion["concurrency"]
            ),
            prompts=_build(ConversionPromptsConfig, prompts),
        ),
        graph=_build(GraphConfig, data["graph"]),
        embedding=_build(EmbeddingConfig, data["embedding"]),
        search=_build(SearchConfig, data["search"]),
        mcp=_build(McpConfig, data["mcp"]),
    )


config: AppConfig = load_config()

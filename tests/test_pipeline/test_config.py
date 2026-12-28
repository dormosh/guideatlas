"""Tests for the YAML config loader (config.yaml + prompts.yaml -> dataclasses)."""

from pathlib import Path
from typing import Any

import pytest
import yaml

from guideatlas.pipeline.config import AppConfig, ConfigError, load_config

_PROMPT_KEYS = (
    "table_json",
    "table_ocr",
    "figure_classify",
    "figure_extract",
    "figure_extract_unknown",
)


def _full_config() -> dict[str, Any]:
    """Load the committed config.yaml as a dict."""
    from guideatlas.pipeline import config as config_module

    path = config_module.PROJECT_ROOT / "config.yaml"
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    assert isinstance(data, dict)
    return data


def _full_prompts() -> dict[str, Any]:
    """Load the committed prompts.yaml as a dict."""
    from guideatlas.pipeline import config as config_module

    path = config_module.PROJECT_ROOT / "prompts.yaml"
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    assert isinstance(data, dict)
    return data


def _write(tmp_path: Path, name: str, data: Any) -> None:
    (tmp_path / name).write_text(yaml.safe_dump(data), encoding="utf-8")


def _write_all(tmp_path: Path, cfg: dict[str, Any], prompts: dict[str, Any]) -> None:
    _write(tmp_path, "config.yaml", cfg)
    _write(tmp_path, "prompts.yaml", prompts)


def test_project_root_is_repo_root_not_package() -> None:
    """The package lives one level below the repo root; anchors must skip it."""
    from guideatlas.pipeline import config as config_module

    root = config_module.PROJECT_ROOT
    assert root == Path(__file__).resolve().parents[2]
    assert (root / "config.yaml").is_file()
    assert (root / "guideatlas" / "pipeline" / "config.py").is_file()
    assert (root / "prompts.yaml").is_file()
    assert root / "output" == config_module.DATA_DIR
    assert root / "node_graphs" == config_module.GUIDE_DIR


class TestLoadConfig:
    def test_valid(self, tmp_path: Path) -> None:
        _write_all(tmp_path, _full_config(), _full_prompts())
        cfg = load_config(tmp_path)
        assert isinstance(cfg, AppConfig)
        assert cfg.mcp.port == 8081
        assert isinstance(cfg.conversion.llm.model, str)
        assert isinstance(cfg.conversion.table_json_llm.model, str)
        assert cfg.conversion.jpeg_quality == 95
        assert cfg.graph.chunk_max_chars == 1200
        assert cfg.search.expand_top_n == 5
        assert cfg.search.expand_child_cap == 5

    def test_prompts_populated_from_prompts_yaml(self, tmp_path: Path) -> None:
        _write_all(tmp_path, _full_config(), _full_prompts())
        cfg = load_config(tmp_path)
        for key in _PROMPT_KEYS:
            assert isinstance(getattr(cfg.conversion.prompts, key), str)
            assert getattr(cfg.conversion.prompts, key).strip()

    def test_repo_config_is_complete(self) -> None:
        cfg = load_config(None)
        assert cfg.embedding.api_key == "llama"
        assert cfg.scraper.retries.url_max_retries == 3

    def test_missing_base_file(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="config.yaml"):
            load_config(tmp_path)

    def test_missing_prompts_file(self, tmp_path: Path) -> None:
        _write(tmp_path, "config.yaml", _full_config())
        with pytest.raises(ConfigError, match="prompts.yaml"):
            load_config(tmp_path)

    def test_root_not_mapping(self, tmp_path: Path) -> None:
        _write_all(tmp_path, ["not", "a", "mapping"], _full_prompts())
        with pytest.raises(ConfigError, match="mapping"):
            load_config(tmp_path)

    def test_missing_key(self, tmp_path: Path) -> None:
        cfg = _full_config()
        del cfg["conversion"]["llm"]["model"]
        _write_all(tmp_path, cfg, _full_prompts())
        with pytest.raises(ConfigError, match="conversion.llm.model"):
            load_config(tmp_path)

    def test_missing_table_json_llm_key(self, tmp_path: Path) -> None:
        cfg = _full_config()
        del cfg["conversion"]["table_json_llm"]["model"]
        _write_all(tmp_path, cfg, _full_prompts())
        with pytest.raises(ConfigError, match="conversion.table_json_llm.model"):
            load_config(tmp_path)

    def test_missing_nested_group(self, tmp_path: Path) -> None:
        cfg = _full_config()
        del cfg["scraper"]["cloudflare"]
        _write_all(tmp_path, cfg, _full_prompts())
        with pytest.raises(ConfigError, match="scraper.cloudflare.initial_wait"):
            load_config(tmp_path)

    def test_missing_search_key(self, tmp_path: Path) -> None:
        cfg = _full_config()
        del cfg["search"]["expand_child_cap"]
        _write_all(tmp_path, cfg, _full_prompts())
        with pytest.raises(ConfigError, match="search.expand_child_cap"):
            load_config(tmp_path)

    def test_multiple_missing_keys(self, tmp_path: Path) -> None:
        cfg = _full_config()
        del cfg["conversion"]["llm"]["model"]
        del cfg["mcp"]["port"]
        _write_all(tmp_path, cfg, _full_prompts())
        with pytest.raises(ConfigError, match="conversion.llm.model, mcp.port"):
            load_config(tmp_path)

    def test_local_override_merge(self, tmp_path: Path) -> None:
        cfg = _full_config()
        _write_all(tmp_path, cfg, _full_prompts())
        local = _full_config()
        del local["conversion"]["llm"]["model"]
        local["conversion"]["jpeg_quality"] = 50
        _write(tmp_path, "config.local.yaml", local)
        result = load_config(tmp_path)
        assert result.conversion.jpeg_quality == 50
        assert result.conversion.llm.model == cfg["conversion"]["llm"]["model"]

    def test_local_deep_merge_preserves_siblings(self, tmp_path: Path) -> None:
        _write_all(tmp_path, _full_config(), _full_prompts())
        _write(
            tmp_path,
            "config.local.yaml",
            {"scraper": {"cloudflare": {"initial_wait": 9}}},
        )
        result = load_config(tmp_path)
        assert result.scraper.cloudflare.initial_wait == 9
        assert result.scraper.cloudflare.challenge_timeout == 30
        assert result.scraper.retries.url_max_retries == 3

    def test_local_partial_override(self, tmp_path: Path) -> None:
        _write_all(tmp_path, _full_config(), _full_prompts())
        _write(
            tmp_path, "config.local.yaml", {"conversion": {"jpeg_quality": 70}}
        )
        result = load_config(tmp_path)
        assert result.conversion.jpeg_quality == 70
        # llm.model untouched by the partial override -> base config value
        assert result.conversion.llm.model == _full_config()["conversion"]["llm"]["model"]

    def test_local_missing_is_fine(self, tmp_path: Path) -> None:
        _write_all(tmp_path, _full_config(), _full_prompts())
        result = load_config(tmp_path)
        assert result.conversion.jpeg_quality == 95

    def test_int_type_error(self, tmp_path: Path) -> None:
        cfg = _full_config()
        cfg["mcp"]["port"] = "8081"
        _write_all(tmp_path, cfg, _full_prompts())
        with pytest.raises(ConfigError, match="mcp.port"):
            load_config(tmp_path)

    def test_str_type_error(self, tmp_path: Path) -> None:
        cfg = _full_config()
        cfg["conversion"]["llm"]["model"] = 42
        _write_all(tmp_path, cfg, _full_prompts())
        with pytest.raises(ConfigError, match="conversion.llm.model"):
            load_config(tmp_path)

    def test_bool_not_accepted_as_int(self, tmp_path: Path) -> None:
        cfg = _full_config()
        cfg["scraper"]["retries"]["html_fetch_retries"] = True
        _write_all(tmp_path, cfg, _full_prompts())
        with pytest.raises(ConfigError, match="scraper.retries.html_fetch_retries"):
            load_config(tmp_path)

    def test_prompt_key_missing(self, tmp_path: Path) -> None:
        prompts = _full_prompts()
        del prompts["table_ocr"]
        _write_all(tmp_path, _full_config(), prompts)
        with pytest.raises(ConfigError, match="table_ocr"):
            load_config(tmp_path)

    def test_prompt_key_wrong_type(self, tmp_path: Path) -> None:
        prompts = _full_prompts()
        prompts["figure_classify"] = 42
        _write_all(tmp_path, _full_config(), prompts)
        with pytest.raises(ConfigError, match="figure_classify"):
            load_config(tmp_path)

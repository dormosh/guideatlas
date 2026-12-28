"""Wiring tests for the MCP server: tools are thin adapters over GuidelineStore.

Query logic (episode scoping, merging, limit budgeting, embedding
fallback) is covered in tests/test_pipeline/test_guideline_store.py.
"""

import asyncio
import json
from pathlib import Path
from typing import Any

from guideatlas.pipeline.config import config
from guideatlas.pipeline.mcp_server import (
    _add_large_response_warning,
    _image_base_url,
    _image_url,
    _resolve_image_path,
    _to_csv,
    _url_path_for,
    get_children,
    get_context,
    get_node,
    get_subtree,
    get_toc,
    graph_lifespan,
    list_figures,
    list_guidelines,
    list_tables,
    mcp,
    search,
    serve_image,
)

FIGURE_NODE_ID = "fig_ehab368-f1"
FIGURE_IMAGE_PATH = "output/ehab368/figures/ehab368-f1.jpg"
EXPECTED_IMAGE_URL = (
    f"http://{config.mcp.host}:{config.mcp.port}/images/ehab368/figures/"
    "ehab368-f1.jpg"
)


def _ctx(store: Any) -> Any:
    """Build a fake FastMCP context holding a (mock) store."""
    from unittest.mock import Mock

    ctx = Mock()
    ctx.lifespan_context = {"store": store}
    return ctx


class TestToolWiring:
    """Each tool passes its arguments through to the store unchanged."""

    def test_list_guidelines_returns_summaries(self) -> None:
        store = _mock_store(summaries=[{"episode": "ehab368"}])
        assert list_guidelines(ctx=_ctx(store)) == [{"episode": "ehab368"}]
        store.summaries.assert_called_once_with()

    def test_get_toc_passes_episode(self) -> None:
        store = _mock_store(get_toc=[{"id": "S1"}])
        assert get_toc(episode="ehab368", ctx=_ctx(store)) == [{"id": "S1"}]
        store.get_toc.assert_called_once_with(episode="ehab368")

        assert get_toc(ctx=_ctx(store)) == [{"id": "S1"}]
        store.get_toc.assert_called_with(episode=None)

    def test_get_node_passes_args(self) -> None:
        store = _mock_store(get_node={"id": "S1"})
        node = get_node("S1", episode="ehab368", ctx=_ctx(store))
        assert node == {"id": "S1"}
        store.get_node.assert_called_once_with("S1", episode="ehab368")

    def test_get_children_passes_args(self) -> None:
        store = _mock_store(get_children=[{"id": "S1.1"}])
        assert get_children("S1", episode="ehab368", ctx=_ctx(store)) == [
            {"id": "S1.1"}
        ]
        store.get_children.assert_called_once_with("S1", episode="ehab368")

    def test_search_passes_all_filters(self) -> None:
        store = _mock_store(search=[{"id": "S3"}])
        results = asyncio.run(
            search(
                "stent",
                episode="ehab368",
                node_type="section",
                depth=2,
                level=1,
                limit=5,
                ctx=_ctx(store),
            )
        )
        assert results == [{"id": "S3"}]
        store.search.assert_called_once_with(
            "stent",
            episode="ehab368",
            node_type="section",
            depth=2,
            level=1,
            limit=5,
        )

    def test_search_default_limit_is_10(self) -> None:
        store = _mock_store(search=[{"id": "S3"}])
        asyncio.run(search("stent", ctx=_ctx(store)))
        store.search.assert_called_once_with(
            "stent",
            episode=None,
            node_type=None,
            depth=None,
            level=None,
            limit=10,
        )

    def test_get_context_passes_depth(self) -> None:
        store = _mock_store(get_context={"id": "S1", "children": []})
        result = get_context("S1", episode="ehab368", depth=2, ctx=_ctx(store))
        assert result == {"id": "S1", "children": []}
        store.get_context.assert_called_once_with(
            "S1", episode="ehab368", depth=2
        )

    def test_get_subtree_passes_args(self) -> None:
        store = _mock_store(get_subtree={"id": "S1"})
        assert get_subtree("S1", episode="ehab368", ctx=_ctx(store)) == {
            "id": "S1"
        }
        store.get_subtree.assert_called_once_with("S1", episode="ehab368")

    def test_list_tables_json(self) -> None:
        store = _mock_store(get_tables=[{"id": "T1"}])
        assert list_tables(episode="ehab368", ctx=_ctx(store)) == [{"id": "T1"}]
        store.get_tables.assert_called_once_with(episode="ehab368")

    def test_list_figures_json(self) -> None:
        store = _mock_store(get_figures=[{"id": "F1"}])
        assert list_figures(episode="ehab368", ctx=_ctx(store)) == [{"id": "F1"}]
        store.get_figures.assert_called_once_with(episode="ehab368")


def _mock_store(**returns: Any) -> Any:
    """Build a Mock store with the given return values."""
    from unittest.mock import Mock

    store = Mock()
    for method, value in returns.items():
        getattr(store, method).return_value = value
    return store


class TestCsvRendering:
    def test_list_tables_csv(self) -> None:
        store = _mock_store(get_tables=[{"id": "T1", "title": "A"}])
        result = list_tables(response_type="csv", ctx=_ctx(store))
        assert "csv" in result
        assert "T1" in result["csv"]

    def test_list_figures_csv_empty_store(self) -> None:
        store = _mock_store(get_figures=[])
        result = list_figures(response_type="csv", ctx=_ctx(store))
        assert result == {"csv": ""}

    def test_to_csv_union_of_keys(self) -> None:
        csv_text = _to_csv([{"a": "1"}, {"a": "2", "b": "3"}])
        lines = csv_text.strip().splitlines()
        assert lines[0] == "a,b"
        assert "2,3" in lines[2]

    def test_to_csv_empty(self) -> None:
        assert _to_csv([]) == ""


def _write_graph(dir_path: Path, episode: str, title: str | None = None) -> None:
    """Write a minimal node graph JSON file."""
    meta: dict[str, Any] = {"source": episode, "total_nodes": 1, "sections": 1}
    if title:
        meta["title"] = title
    data = {
        "metadata": meta,
        "nodes": {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Intro",
                "content": {"text": ""},
                "children": [],
            }
        },
        "toc": [{"id": "sec_001", "type": "section", "title": "Intro"}],
    }
    (dir_path / f"{episode}_node_graph.json").write_text(
        json.dumps(data), encoding="utf-8"
    )


class _FakeEmbedder:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class TestLifespan:
    def test_builds_store_from_dir(self, tmp_path: Path, monkeypatch: Any) -> None:
        _write_graph(tmp_path, "ehab368", title="HF Guidelines")
        monkeypatch.setattr(
            "guideatlas.pipeline.mcp_server.create_embedder", lambda: _FakeEmbedder()
        )
        monkeypatch.setenv("NODE_GRAPH_DIR", str(tmp_path))

        async def enter() -> list[str]:
            async with graph_lifespan(None) as state:  # type: ignore[arg-type]
                store = state["store"]
                return [s["episode"] for s in store.summaries()]

        assert asyncio.run(enter()) == ["ehab368"]

    def test_closes_embedder_on_shutdown(self, tmp_path: Path, monkeypatch: Any) -> None:
        _write_graph(tmp_path, "ehab368")
        embedder = _FakeEmbedder()
        monkeypatch.setattr(
            "guideatlas.pipeline.mcp_server.create_embedder", lambda: embedder
        )
        monkeypatch.setenv("NODE_GRAPH_DIR", str(tmp_path))

        async def cycle() -> None:
            async with graph_lifespan(None):  # type: ignore[arg-type]
                pass

        asyncio.run(cycle())
        assert embedder.closed is True

    def test_no_embedder_yields_bm25_store(self,
                                           tmp_path: Path,
                                           monkeypatch: Any) -> None:
        _write_graph(tmp_path, "ehab368")

        def boom() -> _FakeEmbedder:
            raise RuntimeError("endpoint down")

        monkeypatch.setattr("guideatlas.pipeline.mcp_server.create_embedder", boom)
        monkeypatch.setenv("NODE_GRAPH_DIR", str(tmp_path))

        async def enter() -> Any:
            async with graph_lifespan(None) as state:  # type: ignore[arg-type]
                return state["store"]

        store = asyncio.run(enter())
        # Store still usable; search falls back to BM25 lexical match
        assert len(store.search("Intro")) == 1


def _figure_node(
    image: str | None = FIGURE_IMAGE_PATH,
) -> dict[str, Any]:
    content: dict[str, Any] = {
        "figure_id": "ehab368-f1",
        "markdown": "",
    }
    if image is not None:
        content["image"] = image
    return {
        "id": FIGURE_NODE_ID,
        "type": "figure",
        "title": "F1",
        "content": content,
        "children": [],
    }


class TestImagePathResolution:
    def test_valid_path_resolves(self, tmp_path: Path, monkeypatch: Any) -> None:
        monkeypatch.setattr("guideatlas.pipeline.mcp_server.DATA_DIR", tmp_path)
        img_dir = tmp_path / "ehab368" / "figures"
        img_dir.mkdir(parents=True)
        (img_dir / "ehab368-f1.jpg").write_bytes(b"jpeg")
        assert _resolve_image_path("ehab368/figures/ehab368-f1.jpg") == (
            img_dir / "ehab368-f1.jpg"
        )

    def test_traversal_rejected(self, tmp_path: Path, monkeypatch: Any) -> None:
        monkeypatch.setattr("guideatlas.pipeline.mcp_server.DATA_DIR", tmp_path)
        assert _resolve_image_path("../secret.jpg") is None

    def test_wrong_extension_rejected(self, tmp_path: Path, monkeypatch: Any) -> None:
        monkeypatch.setattr("guideatlas.pipeline.mcp_server.DATA_DIR", tmp_path)
        tmp_path.mkdir(exist_ok=True)
        (tmp_path / "notes.txt").write_text("hi")
        assert _resolve_image_path("notes.txt") is None

    def test_missing_file_rejected(self, tmp_path: Path, monkeypatch: Any) -> None:
        monkeypatch.setattr("guideatlas.pipeline.mcp_server.DATA_DIR", tmp_path)
        assert _resolve_image_path("ehab368/figures/nope.jpg") is None


class TestImageUrlBuilding:
    def test_url_path_strips_data_dir_component(self) -> None:
        assert _url_path_for("output/ehab368/figures/ehab368-f1.jpg") == (
            "ehab368/figures/ehab368-f1.jpg"
        )
        assert _url_path_for("mydata/ehac237/tables/ehac237-T2.jpg") == (
            "ehac237/tables/ehac237-T2.jpg"
        )

    def test_base_url_fallback_uses_config(self) -> None:
        # No active HTTP request in the test process → config fallback
        assert _image_base_url() == (
            f"http://{config.mcp.host}:{config.mcp.port}/images/"
        )

    def test_base_url_uses_request_host(self) -> None:
        from starlette.requests import Request

        scope = {
            "type": "http",
            "method": "GET",
            "path": "/",
            "headers": [(b"host", b"example.com:9000")],
        }
        request = Request(scope)
        # Patch get_http_request to return our fake request
        from unittest.mock import patch

        with patch(
            "guideatlas.pipeline.mcp_server.get_http_request", return_value=request
        ):
            assert _image_base_url() == "http://example.com:9000/images/"

    def test_image_url_full(self, tmp_path: Path, monkeypatch: Any) -> None:
        monkeypatch.setattr("guideatlas.pipeline.mcp_server.DATA_DIR", tmp_path)
        img_dir = tmp_path / "ehab368" / "figures"
        img_dir.mkdir(parents=True)
        (img_dir / "ehab368-f1.jpg").write_bytes(b"jpeg")
        assert _image_url(FIGURE_IMAGE_PATH, "http://x/images/") == (
            "http://x/images/ehab368/figures/ehab368-f1.jpg"
        )

    def test_image_url_none_when_file_missing(self, tmp_path: Path, monkeypatch: Any) -> None:
        monkeypatch.setattr("guideatlas.pipeline.mcp_server.DATA_DIR", tmp_path)
        assert _image_url(FIGURE_IMAGE_PATH, "http://x/images/") is None


class TestImageUrlsInTools:
    """Node-content and list responses carry fetchable HTTP image URLs."""

    def test_get_node_rewrites_image_to_url(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        monkeypatch.setattr("guideatlas.pipeline.mcp_server.DATA_DIR", tmp_path)
        img_dir = tmp_path / "ehab368" / "figures"
        img_dir.mkdir(parents=True)
        (img_dir / "ehab368-f1.jpg").write_bytes(b"jpeg")

        stored = _figure_node()
        store = _mock_store(get_node=stored)
        result = get_node(FIGURE_NODE_ID, ctx=_ctx(store))
        assert result is not None
        assert result["content"]["image"] == EXPECTED_IMAGE_URL
        # The stored node must not be mutated (deep-copy before rewrite)
        assert stored["content"]["image"] == FIGURE_IMAGE_PATH

    def test_get_node_drops_image_when_file_missing(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        monkeypatch.setattr("guideatlas.pipeline.mcp_server.DATA_DIR", tmp_path)
        stored = _figure_node()
        store = _mock_store(get_node=stored)
        result = get_node(FIGURE_NODE_ID, ctx=_ctx(store))
        assert result is not None
        assert "image" not in result["content"]

    def test_get_context_rewrites_nested_figure(self, tmp_path: Path, monkeypatch: Any) -> None:
        monkeypatch.setattr("guideatlas.pipeline.mcp_server.DATA_DIR", tmp_path)
        img_dir = tmp_path / "ehab368" / "figures"
        img_dir.mkdir(parents=True)
        (img_dir / "ehab368-f1.jpg").write_bytes(b"jpeg")

        tree = {
            "id": "sec_001",
            "type": "section",
            "title": "Intro",
            "content": {"text": ""},
            "children": [_figure_node()],
        }
        store = _mock_store(get_context=tree)
        result = get_context("sec_001", ctx=_ctx(store))
        assert result is not None
        assert result["children"][0]["content"]["image"] == EXPECTED_IMAGE_URL
        assert tree["children"][0]["content"]["image"] == FIGURE_IMAGE_PATH

    def test_get_subtree_rewrites_nested_figure(self, tmp_path: Path, monkeypatch: Any) -> None:
        monkeypatch.setattr("guideatlas.pipeline.mcp_server.DATA_DIR", tmp_path)
        img_dir = tmp_path / "ehab368" / "figures"
        img_dir.mkdir(parents=True)
        (img_dir / "ehab368-f1.jpg").write_bytes(b"jpeg")

        tree = {
            "id": "sec_001",
            "type": "section",
            "title": "Intro",
            "parent_id": None,
            "content": {"text": ""},
            "children": [_figure_node()],
        }
        store = _mock_store(get_subtree=tree)
        result = get_subtree("sec_001", ctx=_ctx(store))
        assert result is not None
        assert result["children"][0]["content"]["image"] == EXPECTED_IMAGE_URL

    def test_list_figures_rows_gain_image_url(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        monkeypatch.setattr("guideatlas.pipeline.mcp_server.DATA_DIR", tmp_path)
        img_dir = tmp_path / "ehab368" / "figures"
        img_dir.mkdir(parents=True)
        (img_dir / "ehab368-f1.jpg").write_bytes(b"jpeg")

        store = _mock_store(
            get_figures=[
                {
                    "id": FIGURE_NODE_ID,
                    "type": "figure",
                    "episode": "ehab368",
                }
            ],
            get_node=_figure_node(),
        )
        rows = list_figures(ctx=_ctx(store))
        assert isinstance(rows, list)
        assert rows[0]["image"] == EXPECTED_IMAGE_URL

    def test_list_tables_rows_gain_image_url(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        monkeypatch.setattr("guideatlas.pipeline.mcp_server.DATA_DIR", tmp_path)
        img_dir = tmp_path / "ehab368" / "tables"
        img_dir.mkdir(parents=True)
        (img_dir / "ehab368-T2.jpg").write_bytes(b"jpeg")

        table_node = {
            "id": "tbl_ehab368-T2",
            "type": "table",
            "title": "T2",
            "content": {"table_id": "ehab368-T2", "image": "output/ehab368/tables/ehab368-T2.jpg"},
        }
        store = _mock_store(
            get_tables=[{"id": "tbl_ehab368-T2", "type": "table"}],
            get_node=table_node,
        )
        rows = list_tables(ctx=_ctx(store))
        assert isinstance(rows, list)
        assert rows[0]["image"] == (
            f"http://{config.mcp.host}:{config.mcp.port}/images/ehab368/tables/"
            "ehab368-T2.jpg"
        )

    def test_list_figures_row_unchanged_without_image(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        monkeypatch.setattr("guideatlas.pipeline.mcp_server.DATA_DIR", tmp_path)
        store = _mock_store(
            get_figures=[
                {"id": FIGURE_NODE_ID, "type": "figure", "episode": "ehab368"}
            ],
            get_node=_figure_node(image=None),
        )
        rows = list_figures(ctx=_ctx(store))
        assert isinstance(rows, list)
        assert "image" not in rows[0]

    def test_list_figures_csv_includes_image_column(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        monkeypatch.setattr("guideatlas.pipeline.mcp_server.DATA_DIR", tmp_path)
        img_dir = tmp_path / "ehab368" / "figures"
        img_dir.mkdir(parents=True)
        (img_dir / "ehab368-f1.jpg").write_bytes(b"jpeg")

        store = _mock_store(
            get_figures=[
                {"id": FIGURE_NODE_ID, "type": "figure", "episode": "ehab368"}
            ],
            get_node=_figure_node(),
        )
        result = list_figures(response_type="csv", ctx=_ctx(store))
        assert isinstance(result, dict)
        assert "image" in result["csv"]
        assert EXPECTED_IMAGE_URL in result["csv"]


class TestImageRoute:
    """The /images/ custom route serves jpg files and rejects bad paths."""

    def _request(self, rel: str) -> Any:
        from starlette.requests import Request

        return Request(
            scope={
                "type": "http",
                "method": "GET",
                "path": f"/images/{rel}",
                "path_params": {"rel": rel},
            }
        )

    def test_serves_image_file(self, tmp_path: Path, monkeypatch: Any) -> None:
        monkeypatch.setattr("guideatlas.pipeline.mcp_server.DATA_DIR", tmp_path)
        img_dir = tmp_path / "ehab368" / "figures"
        img_dir.mkdir(parents=True)
        (img_dir / "ehab368-f1.jpg").write_bytes(b"jpeg")

        response = asyncio.run(
            serve_image(self._request("ehab368/figures/ehab368-f1.jpg"))
        )
        assert response.status_code == 200
        assert response.media_type == "image/jpeg"

    def test_404_for_missing_file(self, tmp_path: Path, monkeypatch: Any) -> None:
        monkeypatch.setattr("guideatlas.pipeline.mcp_server.DATA_DIR", tmp_path)
        response = asyncio.run(serve_image(self._request("nope.jpg")))
        assert response.status_code == 404

    def test_404_for_traversal(self, tmp_path: Path, monkeypatch: Any) -> None:
        monkeypatch.setattr("guideatlas.pipeline.mcp_server.DATA_DIR", tmp_path)
        tmp_path.mkdir(exist_ok=True)
        (tmp_path.parent / "secret.jpg").write_bytes(b"x")
        response = asyncio.run(serve_image(self._request("../secret.jpg")))
        assert response.status_code == 404

    def test_route_registered_on_app(self) -> None:
        app = mcp.http_app()
        paths = [getattr(route, "path", None) for route in app.routes]
        assert "/images/{rel:path}" in paths


class TestLargeResponseWarning:
    def test_warning_added_over_50kb(self) -> None:
        data: dict[str, Any] = {"content": {"text": "x" * 60_000}}
        _add_large_response_warning(data, "get_context")
        assert "_warning" in data

    def test_no_warning_under_50kb(self) -> None:
        data: dict[str, Any] = {"content": {"text": "small"}}
        _add_large_response_warning(data, "get_subtree")
        assert "_warning" not in data

    def test_tools_attach_warning_to_large_results(self) -> None:
        big = {"id": "S1", "content": {"text": "x" * 60_000}}
        store = _mock_store(get_subtree=big)
        result = get_subtree("S1", ctx=_ctx(store))
        assert result is not None and "_warning" in result

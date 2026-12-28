"""Tests for pipeline.node_graph."""

import json
import logging
from pathlib import Path

import pytest

from guideatlas.pipeline.node_graph import NodeGraph


def _make_graph(
    nodes: dict,
    tmp_path: Path,
    filename: str = "test_graph.json",
    title: str | None = None,
) -> Path:
    """Create a minimal node graph JSON file for testing."""
    meta: dict = {
        "source": "test",
        "total_nodes": len(nodes),
    }
    if title:
        meta["title"] = title
    data = {
        "metadata": meta,
        "nodes": nodes,
        "toc": [],
    }
    path = tmp_path / filename
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class TestNodeGraph:
    def test_get_node(self, tmp_path: Path) -> None:
        nodes = {
            "sec_001_intro": {
                "id": "sec_001_intro",
                "type": "section",
                "title": "Introduction",
                "content": {"text": "Welcome."},
                "children": [],
            }
        }
        path = _make_graph(nodes, tmp_path)
        graph = NodeGraph(path)

        node = graph.get_node("sec_001_intro")
        assert node is not None
        assert node["title"] == "Introduction"

    def test_get_node_missing(self, tmp_path: Path) -> None:
        nodes = {
            "sec_001_intro": {
                "id": "sec_001_intro",
                "type": "section",
                "title": "Introduction",
                "content": {"text": "Welcome."},
                "children": [],
            }
        }
        path = _make_graph(nodes, tmp_path)
        graph = NodeGraph(path)

        assert graph.get_node("nonexistent") is None

    def test_get_children(self, tmp_path: Path) -> None:
        nodes = {
            "sec_001_parent": {
                "id": "sec_001_parent",
                "type": "section",
                "title": "Parent",
                "content": {"text": ""},
                "children": ["sec_002_child"],
            },
            "sec_002_child": {
                "id": "sec_002_child",
                "type": "section",
                "title": "Child",
                "content": {"text": ""},
                "children": [],
            },
        }
        path = _make_graph(nodes, tmp_path)
        graph = NodeGraph(path)

        children = graph.get_children("sec_001_parent")
        assert len(children) == 1
        assert children[0]["id"] == "sec_002_child"
        assert children[0]["title"] == "Child"

    def test_search_by_title(self, tmp_path: Path) -> None:
        nodes = {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Heart Failure",
                "content": {"text": "About heart failure."},
                "children": [],
            },
            "sec_002": {
                "id": "sec_002",
                "type": "section",
                "title": "Treatment",
                "content": {"text": "Treatment options."},
                "children": [],
            },
        }
        path = _make_graph(nodes, tmp_path)
        graph = NodeGraph(path)

        results = graph.search("Heart")
        assert len(results) == 1
        assert results[0]["id"] == "sec_001"

    def test_search_filter_by_type(self, tmp_path: Path) -> None:
        nodes = {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Section with data",
                "content": {"text": "Some data here."},
                "children": [],
            },
            "tbl_test-T1": {
                "id": "tbl_test-T1",
                "type": "table",
                "title": "Table with data",
                "content": {"markdown": "| A | B |"},
                "children": [],
            },
        }
        path = _make_graph(nodes, tmp_path)
        graph = NodeGraph(path)

        results = graph.search("data", node_type="table")
        assert len(results) == 1
        assert results[0]["id"] == "tbl_test-T1"

    def test_search_chunk_hits_include_text(self, tmp_path: Path) -> None:
        nodes = {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Intro",
                "content": {"text": "About heart failure."},
                "children": ["chk_001_01"],
            },
            "chk_001_01": {
                "id": "chk_001_01",
                "type": "chunk",
                "title": "About heart failure.",
                "content": {"text": "About heart failure management."},
                "children": [],
            },
        }
        path = _make_graph(nodes, tmp_path)
        graph = NodeGraph(path)

        results = graph.search("management")
        assert len(results) == 1
        assert results[0]["id"] == "chk_001_01"
        assert results[0]["text"] == "About heart failure management."

        # non-chunk hits do not carry a text field
        results = graph.search("About")
        section_hit = next(r for r in results if r["type"] == "section")
        assert "text" not in section_hit

    def test_get_subtree(self, tmp_path: Path) -> None:
        nodes = {
            "sec_001_parent": {
                "id": "sec_001_parent",
                "type": "section",
                "title": "Parent",
                "parent_id": None,
                "content": {"text": ""},
                "children": ["sec_002_child"],
            },
            "sec_002_child": {
                "id": "sec_002_child",
                "type": "section",
                "title": "Child",
                "parent_id": "sec_001_parent",
                "content": {"text": "Child content"},
                "children": [],
            },
        }
        path = _make_graph(nodes, tmp_path)
        graph = NodeGraph(path)

        subtree = graph.get_subtree("sec_001_parent")
        assert subtree is not None
        assert len(subtree["children"]) == 1
        assert subtree["children"][0]["id"] == "sec_002_child"


    def test_search_result_carries_table_figure_number(self) -> None:
        table = {
            "id": "tbl_test-T6",
            "type": "table",
            "title": "Table 6",
            "content": {"table_id": "test-T6", "number": 6},
            "path_string": "Intro",
            "depth": 1,
            "level": 2,
        }
        figure = {
            "id": "fig_test-F2",
            "type": "figure",
            "title": "Figure 2",
            "content": {"figure_id": "test-F2", "number": 2},
            "path_string": "Intro",
            "depth": 1,
            "level": 2,
        }
        assert NodeGraph.search_result(table, score=1.0)["number"] == 6
        assert NodeGraph.search_result(figure, score=1.0)["number"] == 2
        # legacy node without the field: key omitted
        legacy = {
            "id": "tbl_test-T7",
            "type": "table",
            "title": "Table 7",
            "content": {"table_id": "test-T7"},
            "path_string": "",
            "depth": 1,
            "level": 2,
        }
        assert "number" not in NodeGraph.search_result(legacy, score=1.0)


class TestEpisodeName:
    def test_episode_name_from_filename(self, tmp_path: Path) -> None:
        nodes = {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Intro",
                "content": {"text": ""},
                "children": [],
            }
        }
        path = _make_graph(nodes, tmp_path, "ehab368_node_graph.json")
        graph = NodeGraph(path)
        assert graph.episode_name == "ehab368"

    def test_episode_name_strips_suffix(self, tmp_path: Path) -> None:
        nodes = {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Intro",
                "content": {"text": ""},
                "children": [],
            }
        }
        path = _make_graph(nodes, tmp_path, "eha2456_node_graph.json")
        graph = NodeGraph(path)
        assert graph.episode_name == "eha2456"


def _make_graph_with_embeddings(
    nodes: dict,
    embeddings: dict[str, list[float]],
    tmp_path: Path,
    filename: str = "test_graph.json",
) -> Path:
    """Create a node graph file plus an embedding sidecar for testing."""
    data = {
        "metadata": {
            "source": "test",
            "total_nodes": len(nodes),
        },
        "nodes": nodes,
        "toc": [],
    }
    path = tmp_path / filename
    path.write_text(json.dumps(data), encoding="utf-8")
    if embeddings:
        sidecar = path.with_name(path.stem + "_embeddings.json")
        sidecar.write_text(json.dumps(embeddings), encoding="utf-8")
    return path


class TestHybridSearch:
    """Hybrid BM25 (lexical) + semantic search, fused with RRF.

    NodeGraph.search returns raw (unnormalized) RRF scores; the
    multi-guideline store normalizes the final result set.
    """

    _HYBRID_NODES = {
        "sec_001": {
            "id": "sec_001",
            "type": "section",
            "title": "Heart Failure Treatment",
            "content": {"text": "Beta blockers and ACE inhibitors."},
            "children": [],
        },
        "sec_002": {
            "id": "sec_002",
            "type": "section",
            "title": "Atrial Fibrillation",
            "content": {"text": "Common arrhythmia management."},
            "children": [],
        },
        "sec_003": {
            "id": "sec_003",
            "type": "section",
            "title": "Cardiac Surgery",
            "content": {"text": "Open heart procedures."},
            "children": [],
        },
    }
    _HYBRID_EMBEDDINGS = {
        "sec_001": [0.9, 0.1, 0.0],
        "sec_002": [0.3, 0.7, 0.0],
        "sec_003": [0.1, 0.0, 0.9],
    }

    def test_semantic_only_order_when_no_lexical_overlap(
        self, tmp_path: Path
    ) -> None:
        """Query with no token overlap: pure cosine ranking stands."""
        path = _make_graph_with_embeddings(
            dict(self._HYBRID_NODES), dict(self._HYBRID_EMBEDDINGS), tmp_path
        )
        graph = NodeGraph(path)

        results = graph.search("quantum flux", query_embedding=[1.0, 0.0, 0.0])
        assert [r["id"] for r in results] == ["sec_001", "sec_002", "sec_003"]
        assert all("semantic_score" in r for r in results)
        assert (
            results[0]["semantic_score"]
            > results[1]["semantic_score"]
            > results[2]["semantic_score"]
        )

    def test_bm25_only_when_no_query_embedding(self, tmp_path: Path) -> None:
        """No query embedding: pure BM25 ranking, no semantic scores."""
        graph = NodeGraph(_make_graph(dict(self._HYBRID_NODES), tmp_path))

        results = graph.search("heart failure")
        # sec_001 matches both query terms, sec_003 matches one, sec_002 none
        assert [r["id"] for r in results] == ["sec_001", "sec_003"]
        assert all("score" in r for r in results)
        assert all("semantic_score" not in r for r in results)

    def test_hybrid_rrf_fuses_both_engines(self, tmp_path: Path) -> None:
        """RRF: a node ranked #2 by one engine and #3 by the other
        (sec_003) outranks a node ranked only #2 by one engine (sec_002)."""
        path = _make_graph_with_embeddings(
            dict(self._HYBRID_NODES), dict(self._HYBRID_EMBEDDINGS), tmp_path
        )
        graph = NodeGraph(path)

        results = graph.search("heart failure", query_embedding=[1.0, 0.0, 0.0])
        assert [r["id"] for r in results] == ["sec_001", "sec_003", "sec_002"]
        assert results[0]["score"] > results[1]["score"] > results[2]["score"]
        assert all("semantic_score" in r for r in results)

    def test_bm25_finds_nodes_without_embeddings(self, tmp_path: Path) -> None:
        """Nodes that failed embedding are still found by the lexical engine."""
        nodes = {
            "a": {
                "id": "a",
                "type": "section",
                "title": "Alpha",
                "content": {"text": "apple study"},
                "children": [],
            },
            "b": {
                "id": "b",
                "type": "section",
                "title": "Beta",
                "content": {"text": "zebra study"},
                "children": [],
            },
        }
        graph = NodeGraph(
            _make_graph_with_embeddings(nodes, {"a": [1.0, 0.0]}, tmp_path)
        )

        results = graph.search("zebra", query_embedding=[1.0, 0.0])
        assert {r["id"] for r in results} == {"a", "b"}
        b = next(r for r in results if r["id"] == "b")
        assert "semantic_score" not in b
        a = next(r for r in results if r["id"] == "a")
        assert "semantic_score" in a

    def test_chunk_hits_include_text(self, tmp_path: Path) -> None:
        nodes = {
            "chk_001_01": {
                "id": "chk_001_01",
                "type": "chunk",
                "title": "Diuretic therapy.",
                "content": {"text": "Diuretics reduce fluid overload."},
                "children": [],
            },
            "sec_002": {
                "id": "sec_002",
                "type": "section",
                "title": "Other",
                "content": {"text": "Unrelated content."},
                "children": [],
            },
        }
        embeddings = {
            "chk_001_01": [0.9, 0.1],
            "sec_002": [0.1, 0.9],
        }

        path = _make_graph_with_embeddings(nodes, embeddings, tmp_path)
        graph = NodeGraph(path)

        results = graph.search("diuretics", query_embedding=[1.0, 0.0])
        assert results[0]["id"] == "chk_001_01"
        assert results[0]["text"] == "Diuretics reduce fluid overload."
        assert "text" not in results[1]

    def test_zero_norm_query_scores_via_rrf(self, tmp_path: Path) -> None:
        """Degenerate query embedding: ranked by RRF position, sim 0.0."""
        nodes = {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Heart Failure Treatment",
                "content": {"text": "Beta blockers."},
                "children": [],
            },
        }
        embeddings = {"sec_001": [1.0, 0.0]}
        path = _make_graph_with_embeddings(nodes, embeddings, tmp_path)
        graph = NodeGraph(path)

        results = graph.search("query", query_embedding=[0.0, 0.0])
        assert len(results) == 1
        assert results[0]["score"] == pytest.approx(1.0 / 61)
        assert results[0]["semantic_score"] == 0.0

    def test_respects_limit(self, tmp_path: Path) -> None:
        nodes = {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Section A",
                "content": {"text": ""},
                "children": [],
            },
            "sec_002": {
                "id": "sec_002",
                "type": "section",
                "title": "Section B",
                "content": {"text": ""},
                "children": [],
            },
            "sec_003": {
                "id": "sec_003",
                "type": "section",
                "title": "Section C",
                "content": {"text": ""},
                "children": [],
            },
        }
        embeddings = {
            "sec_001": [0.9, 0.1],
            "sec_002": [0.5, 0.5],
            "sec_003": [0.2, 0.8],
        }

        path = _make_graph_with_embeddings(nodes, embeddings, tmp_path)
        graph = NodeGraph(path)

        results = graph.search("query", query_embedding=[1.0, 0.0], limit=2)
        assert len(results) == 2
        assert results[0]["id"] == "sec_001"
        assert results[1]["id"] == "sec_002"

    def test_filters_by_type(self, tmp_path: Path) -> None:
        nodes = {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Section",
                "content": {"text": ""},
                "children": [],
            },
            "tbl_test-T1": {
                "id": "tbl_test-T1",
                "type": "table",
                "title": "Table 1",
                "content": {"markdown": "| A | B |"},
                "children": [],
            },
        }
        embeddings = {
            "sec_001": [0.9, 0.1],
            "tbl_test-T1": [0.8, 0.2],
        }

        path = _make_graph_with_embeddings(nodes, embeddings, tmp_path)
        graph = NodeGraph(path)

        results = graph.search("query", query_embedding=[1.0, 0.0], node_type="table")
        assert len(results) == 1
        assert results[0]["id"] == "tbl_test-T1"

    def test_bm25_when_no_embeddings_on_nodes(self, tmp_path: Path) -> None:
        nodes = {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Heart Failure",
                "content": {"text": "About heart failure."},
                "children": [],
            },
            "sec_002": {
                "id": "sec_002",
                "type": "section",
                "title": "Treatment",
                "content": {"text": "Treatment options."},
                "children": [],
            },
        }
        graph = NodeGraph(_make_graph(nodes, tmp_path))

        results = graph.search("Heart", query_embedding=[1.0, 0.0])
        assert len(results) == 1
        assert results[0]["id"] == "sec_001"
        assert "semantic_score" not in results[0]

    def test_bm25_stemming_through_search(self, tmp_path: Path) -> None:
        nodes = {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Percutaneous",
                "content": {"text": "percutaneous intervention outcomes"},
                "children": [],
            },
        }
        graph = NodeGraph(_make_graph(nodes, tmp_path))

        results = graph.search("interventions")
        assert len(results) == 1
        assert results[0]["id"] == "sec_001"

    def test_no_match_returns_empty(self, tmp_path: Path) -> None:
        nodes = {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Heart Failure",
                "content": {"text": "About heart failure."},
                "children": [],
            },
        }
        graph = NodeGraph(_make_graph(nodes, tmp_path))

        assert graph.search("xyzzy") == []
        assert graph.search("xyzzy", query_embedding=[1.0, 0.0]) == []

    def test_empty_candidates_return_empty(self, tmp_path: Path) -> None:
        nodes = {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Intro",
                "content": {"text": "hello"},
                "children": [],
            },
        }
        graph = NodeGraph(_make_graph(nodes, tmp_path))

        assert graph.search("anything", node_type="figure") == []


class TestEmbeddingSidecar:
    _NODES = {
        "sec_001": {
            "id": "sec_001",
            "type": "section",
            "title": "Intro",
            "content": {"text": "Hello."},
            "children": [],
        }
    }

    def test_loads_sidecar(self, tmp_path: Path) -> None:
        path = _make_graph_with_embeddings(
            dict(self._NODES), {"sec_001": [1.0, 2.0, 3.0]}, tmp_path
        )
        graph = NodeGraph(path)
        assert graph.embedding_count == 1
        assert graph._embeddings["sec_001"] == [1.0, 2.0, 3.0]
        assert "embedding" not in graph.nodes["sec_001"]

    def test_missing_sidecar_means_no_embeddings(self, tmp_path: Path) -> None:
        path = _make_graph(dict(self._NODES), tmp_path)
        graph = NodeGraph(path)
        assert graph.embedding_count == 0

    def test_get_node_never_carries_embedding(self, tmp_path: Path) -> None:
        path = _make_graph_with_embeddings(
            dict(self._NODES), {"sec_001": [1.0, 2.0]}, tmp_path
        )
        graph = NodeGraph(path)
        node = graph.get_node("sec_001")
        assert node is not None
        assert "embedding" not in node
        assert node["title"] == "Intro"

    def test_invalid_sidecar_ignored(self, tmp_path: Path) -> None:
        path = _make_graph(dict(self._NODES), tmp_path)
        sidecar = path.with_name(path.stem + "_embeddings.json")
        sidecar.write_text("{not json", encoding="utf-8")
        graph = NodeGraph(path)
        assert graph.embedding_count == 0

    def test_non_list_sidecar_values_filtered(self, tmp_path: Path) -> None:
        path = _make_graph(dict(self._NODES), tmp_path)
        sidecar = path.with_name(path.stem + "_embeddings.json")
        sidecar.write_text(
            json.dumps({"sec_001": [1.0, 2.0], "bad": "oops"}),
            encoding="utf-8",
        )
        graph = NodeGraph(path)
        assert graph._embeddings == {"sec_001": [1.0, 2.0]}

    def test_legacy_search_index_warns(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        nodes = {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Intro",
                "content": {"text": "Hello."},
                "children": [],
            }
        }
        path = _make_graph(nodes, tmp_path)
        data = json.loads(path.read_text(encoding="utf-8"))
        data["search_index"] = [{"id": "sec_001", "embedding": [1.0]}]
        path.write_text(json.dumps(data), encoding="utf-8")

        with caplog.at_level(logging.WARNING, logger="guideatlas.pipeline.node_graph"):
            NodeGraph(path)

        assert any("search_index" in r.message for r in caplog.records)

    def test_bm25_search_matches_content_past_old_500_cutoff(
        self, tmp_path: Path
    ) -> None:
        # Marker word sits around char 800 of the section text — beyond the
        # 500-char search_text window of the legacy format. BM25 indexes
        # the full node text, so it must still be found.
        long_text = ("filler text. " * 60) + "zebrafishmarker"
        nodes = {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Intro",
                "content": {"text": long_text},
                "children": [],
            }
        }
        path = _make_graph(nodes, tmp_path)
        graph = NodeGraph(path)

        results = graph.search("zebrafishmarker")
        assert len(results) == 1
        assert results[0]["id"] == "sec_001"


class TestGetTables:
    def test_returns_all_tables(self, tmp_path: Path) -> None:
        nodes = {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Introduction",
                "content": {"text": ""},
                "children": [],
            },
            "tbl_test-T1": {
                "id": "tbl_test-T1",
                "type": "table",
                "title": "Patient Demographics",
                "content": {
                    "table_id": "test-T1",
                    "number": 1,
                    "markdown": "| Column | Value |",
                    "footer_content": "Source: Registry data",
                },
                "children": [],
            },
            "tbl_test-T2": {
                "id": "tbl_test-T2",
                "type": "table",
                "title": "Outcome Data",
                "content": {
                    "table_id": "test-T2",
                    "markdown": "| Group | N |",
                    "footer_content": "Adjusted for age and sex",
                },
                "children": [],
            },
        }
        path = _make_graph(nodes, tmp_path)
        graph = NodeGraph(path)

        tables = graph.get_tables()
        assert len(tables) == 2
        assert tables[0]["id"] == "tbl_test-T1"
        assert tables[0]["type"] == "table"
        assert tables[0]["title"] == "Patient Demographics"
        assert tables[0]["number"] == 1
        assert tables[0]["footer_content"] == "Source: Registry data"
        assert tables[1]["id"] == "tbl_test-T2"
        assert "number" not in tables[1]  # legacy node without the field
        assert tables[1]["footer_content"] == "Adjusted for age and sex"

    def test_returns_empty_when_no_tables(self, tmp_path: Path) -> None:
        nodes = {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Introduction",
                "content": {"text": ""},
                "children": [],
            },
        }
        path = _make_graph(nodes, tmp_path)
        graph = NodeGraph(path)

        tables = graph.get_tables()
        assert tables == []

    def test_excludes_figures_and_sections(self, tmp_path: Path) -> None:
        nodes = {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Intro",
                "content": {"text": ""},
                "children": [],
            },
            "tbl_test-T1": {
                "id": "tbl_test-T1",
                "type": "table",
                "title": "Table 1",
                "content": {
                    "table_id": "test-T1",
                    "footer_content": "footer",
                },
                "children": [],
            },
            "fig_test-F1": {
                "id": "fig_test-F1",
                "type": "figure",
                "title": "Figure 1",
                "content": {"caption": "caption text"},
                "children": [],
            },
        }
        path = _make_graph(nodes, tmp_path)
        graph = NodeGraph(path)

        tables = graph.get_tables()
        assert len(tables) == 1
        assert tables[0]["id"] == "tbl_test-T1"
        assert "figure" not in tables[0]

    def test_empty_footer_content(self, tmp_path: Path) -> None:
        nodes = {
            "tbl_test-T1": {
                "id": "tbl_test-T1",
                "type": "table",
                "title": "Empty Footer",
                "content": {
                    "table_id": "test-T1",
                    "footer_content": "",
                },
                "children": [],
            },
        }
        path = _make_graph(nodes, tmp_path)
        graph = NodeGraph(path)

        tables = graph.get_tables()
        assert len(tables) == 1
        assert tables[0]["footer_content"] == ""

    def test_missing_footer_content(self, tmp_path: Path) -> None:
        nodes = {
            "tbl_test-T1": {
                "id": "tbl_test-T1",
                "type": "table",
                "title": "No Footer",
                "content": {
                    "table_id": "test-T1",
                    "markdown": "| A | B |",
                },
                "children": [],
            },
        }
        path = _make_graph(nodes, tmp_path)
        graph = NodeGraph(path)

        tables = graph.get_tables()
        assert len(tables) == 1
        assert tables[0]["footer_content"] == ""


class TestGetFigures:
    def test_returns_all_figures(self, tmp_path: Path) -> None:
        nodes = {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Introduction",
                "content": {"text": ""},
                "children": [],
            },
            "fig_test-F1": {
                "id": "fig_test-F1",
                "type": "figure",
                "title": "Study Flow Diagram",
                "content": {
                    "figure_id": "test-F1",
                    "number": 1,
                    "caption": "Flow of participants through the study phases.",
                },
                "children": [],
            },
            "fig_test-F2": {
                "id": "fig_test-F2",
                "type": "figure",
                "title": "Survival Curve",
                "content": {
                    "figure_id": "test-F2",
                    "caption": "Kaplan-Meier estimate of survival.",
                },
                "children": [],
            },
        }
        path = _make_graph(nodes, tmp_path)
        graph = NodeGraph(path)

        figures = graph.get_figures()
        assert len(figures) == 2
        assert figures[0]["id"] == "fig_test-F1"
        assert figures[0]["type"] == "figure"
        assert figures[0]["title"] == "Study Flow Diagram"
        assert figures[0]["caption"] == "Flow of participants through the study phases."
        assert figures[0]["number"] == 1
        assert figures[1]["id"] == "fig_test-F2"
        assert "number" not in figures[1]  # legacy node without the field
        assert figures[1]["caption"] == "Kaplan-Meier estimate of survival."

    def test_returns_empty_when_no_figures(self, tmp_path: Path) -> None:
        nodes = {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Introduction",
                "content": {"text": ""},
                "children": [],
            },
        }
        path = _make_graph(nodes, tmp_path)
        graph = NodeGraph(path)

        figures = graph.get_figures()
        assert figures == []

    def test_excludes_tables_and_sections(self, tmp_path: Path) -> None:
        nodes = {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Intro",
                "content": {"text": ""},
                "children": [],
            },
            "tbl_test-T1": {
                "id": "tbl_test-T1",
                "type": "table",
                "title": "Table 1",
                "content": {"footer_content": "footer"},
                "children": [],
            },
            "fig_test-F1": {
                "id": "fig_test-F1",
                "type": "figure",
                "title": "Figure 1",
                "content": {"caption": "caption text"},
                "children": [],
            },
        }
        path = _make_graph(nodes, tmp_path)
        graph = NodeGraph(path)

        figures = graph.get_figures()
        assert len(figures) == 1
        assert figures[0]["id"] == "fig_test-F1"
        assert "table" not in figures[0]

    def test_empty_caption(self, tmp_path: Path) -> None:
        nodes = {
            "fig_test-F1": {
                "id": "fig_test-F1",
                "type": "figure",
                "title": "No Caption",
                "content": {
                    "figure_id": "test-F1",
                    "caption": "",
                },
                "children": [],
            },
        }
        path = _make_graph(nodes, tmp_path)
        graph = NodeGraph(path)

        figures = graph.get_figures()
        assert len(figures) == 1
        assert figures[0]["caption"] == ""

    def test_missing_caption(self, tmp_path: Path) -> None:
        nodes = {
            "fig_test-F1": {
                "id": "fig_test-F1",
                "type": "figure",
                "title": "No Caption Field",
                "content": {
                    "figure_id": "test-F1",
                    "markdown": "mermaid diagram",
                },
                "children": [],
            },
        }
        path = _make_graph(nodes, tmp_path)
        graph = NodeGraph(path)

        figures = graph.get_figures()
        assert len(figures) == 1
        assert figures[0]["caption"] == ""

    def test_semantic_search_with_depth_filter(self, tmp_path: Path) -> None:
        nodes = {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Root",
                "depth": 0,
                "content": {"text": ""},
                "children": [],
            },
            "sec_002": {
                "id": "sec_002",
                "type": "section",
                "title": "Child",
                "depth": 1,
                "content": {"text": ""},
                "children": [],
            },
        }

        query_vec = [1.0, 0.0]
        embeddings = {
            "sec_001": [0.9, 0.1],
            "sec_002": [0.8, 0.2],
        }

        path = _make_graph_with_embeddings(nodes, embeddings, tmp_path)
        graph = NodeGraph(path)

        results = graph.search("query", query_embedding=query_vec, depth=1)
        assert len(results) == 1
        assert results[0]["id"] == "sec_002"

    def test_partial_embeddings_fallback(self, tmp_path: Path) -> None:
        nodes = {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Heart Failure",
                "content": {"text": "About heart failure."},
                "children": [],
            },
            "sec_002": {
                "id": "sec_002",
                "type": "section",
                "title": "Treatment",
                "content": {"text": "Treatment options."},
                "children": [],
            },
        }

        embeddings = {
            "sec_001": [1.0, 0.0],
        }

        path = _make_graph_with_embeddings(nodes, embeddings, tmp_path)
        graph = NodeGraph(path)

        results = graph.search("Heart", query_embedding=[1.0, 0.0])
        assert len(results) == 1
        assert results[0]["id"] == "sec_001"

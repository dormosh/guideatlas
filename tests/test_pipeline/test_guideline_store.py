"""Tests for the multi-guideline GuidelineStore module."""

import json
from pathlib import Path
from typing import Any

from guideatlas.pipeline.guideline_store import GuidelineStore
from guideatlas.pipeline.node_graph import NodeGraph


def _write_graph(
    dir_path: Path,
    episode: str,
    nodes: dict[str, Any],
    title: str | None = None,
    doi: str | None = None,
    year: int | None = None,
) -> Path:
    """Write a node graph JSON file for testing.

    Any ``embedding`` keys on the input nodes are moved to the embedding
    sidecar file, matching the on-disk format (graph files carry no vectors).
    """
    meta: dict[str, Any] = {
        "source": episode,
        "total_nodes": len(nodes),
        "sections": sum(1 for n in nodes.values() if n["type"] == "section"),
        "tables": sum(1 for n in nodes.values() if n["type"] == "table"),
        "figures": sum(1 for n in nodes.values() if n["type"] == "figure"),
    }
    if title:
        meta["title"] = title
    if doi:
        meta["doi"] = doi
    if year:
        meta["year"] = year
    toc = [
        {"id": n["id"], "type": n["type"], "title": n.get("title", "")}
        for n in nodes.values()
    ]
    clean: dict[str, Any] = {}
    embeddings: dict[str, Any] = {}
    for node_id, node in nodes.items():
        if "embedding" in node:
            embeddings[node_id] = node["embedding"]
            clean[node_id] = {k: v for k, v in node.items() if k != "embedding"}
        else:
            clean[node_id] = node
    data = {
        "metadata": meta,
        "nodes": clean,
        "toc": toc,
    }
    path = dir_path / f"{episode}_node_graph.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    if embeddings:
        sidecar = path.with_name(path.stem + "_embeddings.json")
        sidecar.write_text(json.dumps(embeddings), encoding="utf-8")
    return path


def _section(node_id: str, title: str, text: str = "") -> dict[str, Any]:
    return {
        "id": node_id,
        "type": "section",
        "title": title,
        "content": {"text": text},
        "children": [],
    }


def _two_graphs(tmp_path: Path) -> dict[str, NodeGraph]:
    """Write two guidelines with overlapping and unique content."""
    _write_graph(
        tmp_path,
        "hf2021",
        {
            "sec_001": _section("sec_001", "Heart Failure Definition",
                                "Clinical syndrome of HF."),
            "sec_002": _section("sec_002", "Treatment Options",
                                "Beta blockers and ACE inhibitors."),
            "tbl_hf2021-T1": {
                "id": "tbl_hf2021-T1",
                "type": "table",
                "title": "HF Demographics",
                "content": {"table_id": "hf2021-T1", "footer_content": "Source A"},
                "children": [],
            },
        },
        title="2021 HF Guidelines",
    )
    _write_graph(
        tmp_path,
        "af2023",
        {
            "sec_001": _section("sec_001", "Atrial Fibrillation Overview",
                                "Common arrhythmia."),
            "sec_002": _section("sec_002", "Treatment Options",
                                "Anticoagulation and rate control."),
            "fig_af2023-F1": {
                "id": "fig_af2023-F1",
                "type": "figure",
                "title": "AF Algorithm",
                "content": {"figure_id": "af2023-F1", "caption": "Stepwise approach."},
                "children": [],
            },
        },
        title="2023 AF Guidelines",
    )
    return {
        "hf2021": NodeGraph(tmp_path / "hf2021_node_graph.json"),
        "af2023": NodeGraph(tmp_path / "af2023_node_graph.json"),
    }


class TestFromDir:
    def test_loads_multiple_graphs(self, tmp_path: Path) -> None:
        _two_graphs(tmp_path)
        store = GuidelineStore.from_dir(tmp_path)
        summaries = store.summaries()
        assert [s["episode"] for s in summaries] == ["af2023", "hf2021"]

    def test_empty_directory(self, tmp_path: Path) -> None:
        store = GuidelineStore.from_dir(tmp_path)
        assert store.summaries() == []

    def test_nonexistent_directory(self, tmp_path: Path) -> None:
        store = GuidelineStore.from_dir(tmp_path / "does_not_exist")
        assert store.summaries() == []

    def test_skips_non_graph_files(self, tmp_path: Path) -> None:
        _write_graph(tmp_path, "ep1", {"sec_001": _section("sec_001", "Intro")})
        (tmp_path / "other_file.txt").write_text("not a graph", encoding="utf-8")
        (tmp_path / "random.json").write_text('{"not": "a graph"}', encoding="utf-8")
        store = GuidelineStore.from_dir(tmp_path)
        assert [s["episode"] for s in store.summaries()] == ["ep1"]

    def test_skips_invalid_json_graph(self, tmp_path: Path) -> None:
        _write_graph(tmp_path, "good", {"sec_001": _section("sec_001", "Intro")})
        (tmp_path / "bad_node_graph.json").write_text("{not json", encoding="utf-8")
        store = GuidelineStore.from_dir(tmp_path)
        assert [s["episode"] for s in store.summaries()] == ["good"]

    def test_graphs_sorted_alphabetically(self, tmp_path: Path) -> None:
        for ep in ["zebra", "alpha", "middle"]:
            _write_graph(tmp_path, ep, {"sec_001": _section("sec_001", "Intro")})
        store = GuidelineStore.from_dir(tmp_path)
        assert [s["episode"] for s in store.summaries()] == [
            "alpha", "middle", "zebra"
        ]


class TestSummaries:
    def test_rows_contain_metadata(self, tmp_path: Path) -> None:
        _two_graphs(tmp_path)
        store = GuidelineStore.from_dir(tmp_path)
        row = next(s for s in store.summaries() if s["episode"] == "hf2021")
        assert row["title"] == "2021 HF Guidelines"
        assert row["total_nodes"] == 3
        assert row["sections"] == 2
        assert row["tables"] == 1
        assert row["figures"] == 0
        assert str(row["graph_path"]).endswith("hf2021_node_graph.json")

    def test_rows_surface_doi_and_year(self, tmp_path: Path) -> None:
        _write_graph(
            tmp_path,
            "hf2021",
            {"sec_001": _section("sec_001", "Intro")},
            title="2021 HF Guidelines",
            doi="10.1093/eurheartj/ehab368",
            year=2021,
        )
        store = GuidelineStore.from_dir(tmp_path)
        row = store.summaries()[0]
        assert row["doi"] == "10.1093/eurheartj/ehab368"
        assert row["year"] == 2021

    def test_doi_and_year_omitted_when_absent(self, tmp_path: Path) -> None:
        _write_graph(
            tmp_path, "ep1", {"sec_001": _section("sec_001", "Intro")}
        )
        row = GuidelineStore.from_dir(tmp_path).summaries()[0]
        assert "doi" not in row
        assert "year" not in row

    def test_missing_metadata_keys_omitted(self, tmp_path: Path) -> None:
        _write_graph(
            tmp_path, "ep1", {"sec_001": _section("sec_001", "Intro")},
            title="To Be Removed",
        )
        # Rewrite without the title key
        path = tmp_path / "ep1_node_graph.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        del data["metadata"]["title"]
        path.write_text(json.dumps(data), encoding="utf-8")
        store = GuidelineStore.from_dir(tmp_path)
        row = store.summaries()[0]
        assert "title" not in row
        assert row["episode"] == "ep1"


class TestScoping:
    """Single-episode vs cross-guideline behaviour, one method at a time."""

    def test_get_toc_single_episode(self, tmp_path: Path) -> None:
        graphs = _two_graphs(tmp_path)
        store = GuidelineStore(graphs)
        toc = store.get_toc(episode="hf2021")
        assert [e["title"] for e in toc] == [
            "Heart Failure Definition", "Treatment Options", "HF Demographics"
        ]

    def test_get_toc_cross_wraps_guidelines(self, tmp_path: Path) -> None:
        _two_graphs(tmp_path)
        store = GuidelineStore.from_dir(tmp_path)
        toc = store.get_toc()
        assert [e["id"] for e in toc] == ["guideline_af2023", "guideline_hf2021"]
        assert all(e["type"] == "guideline" for e in toc)
        titles = {e["id"]: e["title"] for e in toc}
        assert titles["guideline_hf2021"] == "2021 HF Guidelines"
        children = {e["id"]: e["children"] for e in toc}
        assert [c["title"] for c in children["guideline_hf2021"]] == [
            "Heart Failure Definition", "Treatment Options", "HF Demographics"
        ]

    def test_get_toc_unknown_episode(self, tmp_path: Path) -> None:
        _two_graphs(tmp_path)
        store = GuidelineStore.from_dir(tmp_path)
        assert store.get_toc(episode="nope") == []

    def test_get_node_scoped(self, tmp_path: Path) -> None:
        graphs = _two_graphs(tmp_path)
        store = GuidelineStore(graphs)
        node = store.get_node("sec_001", episode="af2023")
        assert node is not None
        assert node["title"] == "Atrial Fibrillation Overview"

    def test_get_node_cross_first_found_wins(self, tmp_path: Path) -> None:
        # Both graphs have id "sec_001"; first graph in insertion order wins.
        graphs = _two_graphs(tmp_path)
        assert list(graphs) == ["hf2021", "af2023"]
        store = GuidelineStore(graphs)
        node = store.get_node("sec_001")
        assert node is not None
        assert node["title"] == "Heart Failure Definition"

    def test_get_node_missing_everywhere(self, tmp_path: Path) -> None:
        _two_graphs(tmp_path)
        store = GuidelineStore.from_dir(tmp_path)
        assert store.get_node("does-not-exist") is None
        assert store.get_node("sec_001", episode="nope") is None

    def test_get_children_scoped(self, tmp_path: Path) -> None:
        _two_graphs(tmp_path)
        store = GuidelineStore.from_dir(tmp_path)
        assert store.get_children("sec_001", episode="hf2021") == []
        assert store.get_children("sec_001", episode="nope") == []

    def test_get_context_scoped(self, tmp_path: Path) -> None:
        graphs = _two_graphs(tmp_path)
        store = GuidelineStore(graphs)
        ctx = store.get_context("sec_001", episode="hf2021", depth=0)
        assert ctx is not None
        assert ctx["title"] == "Heart Failure Definition"
        assert store.get_context("sec_001", episode="nope") is None

    def test_get_context_cross_first_found_wins(self, tmp_path: Path) -> None:
        graphs = _two_graphs(tmp_path)
        store = GuidelineStore(graphs)
        ctx = store.get_context("sec_001")
        assert ctx is not None
        assert ctx["title"] == "Heart Failure Definition"
        assert store.get_context("nope") is None

    def test_get_subtree_scoped(self, tmp_path: Path) -> None:
        graphs = _two_graphs(tmp_path)
        store = GuidelineStore(graphs)
        sub = store.get_subtree("sec_001", episode="hf2021")
        assert sub is not None
        assert sub["title"] == "Heart Failure Definition"
        assert store.get_subtree("sec_001", episode="nope") is None
        assert store.get_subtree("nope") is None

    def test_get_tables_scoped_no_episode_tag(self, tmp_path: Path) -> None:
        _two_graphs(tmp_path)
        store = GuidelineStore.from_dir(tmp_path)
        tables = store.get_tables(episode="hf2021")
        assert len(tables) == 1
        assert tables[0]["id"] == "tbl_hf2021-T1"
        assert "episode" not in tables[0]
        assert store.get_tables(episode="nope") == []

    def test_get_tables_cross_tagged(self, tmp_path: Path) -> None:
        _two_graphs(tmp_path)
        store = GuidelineStore.from_dir(tmp_path)
        tables = store.get_tables()
        assert [t["id"] for t in tables] == ["tbl_hf2021-T1"]
        assert tables[0]["episode"] == "hf2021"
        assert tables[0]["footer_content"] == "Source A"

    def test_get_figures_scoped_and_cross(self, tmp_path: Path) -> None:
        _two_graphs(tmp_path)
        store = GuidelineStore.from_dir(tmp_path)
        scoped = store.get_figures(episode="af2023")
        assert len(scoped) == 1
        assert scoped[0]["caption"] == "Stepwise approach."
        assert "episode" not in scoped[0]

        cross = store.get_figures()
        assert len(cross) == 1
        assert cross[0]["episode"] == "af2023"
        assert store.get_figures(episode="nope") == []


class TestSearch:
    def test_lexical_cross_search_tags_episodes(self, tmp_path: Path) -> None:
        """Replaces the old hand-rolled fan-out test: exercises the real logic."""
        _two_graphs(tmp_path)
        store = GuidelineStore.from_dir(tmp_path)
        results = store.search("Treatment")
        assert len(results) == 2
        assert {r["episode"] for r in results} == {"hf2021", "af2023"}
        assert all(r["title"] == "Treatment Options" for r in results)
        assert all("score" in r for r in results)

    def test_lexical_single_episode_search(self, tmp_path: Path) -> None:
        _two_graphs(tmp_path)
        store = GuidelineStore.from_dir(tmp_path)
        results = store.search("Heart Failure", episode="hf2021")
        assert len(results) == 1
        assert results[0]["title"] == "Heart Failure Definition"
        assert "episode" not in results[0]

    def test_search_unknown_episode(self, tmp_path: Path) -> None:
        _two_graphs(tmp_path)
        store = GuidelineStore.from_dir(tmp_path)
        assert store.search("Treatment", episode="nope") == []

    def test_search_passes_filters_through(self, tmp_path: Path) -> None:
        _two_graphs(tmp_path)
        store = GuidelineStore.from_dir(tmp_path)
        tables = store.search("HF", node_type="table")
        assert len(tables) == 1
        assert tables[0]["type"] == "table"

    def test_limit_truncates_merged_results(self, tmp_path: Path) -> None:
        """Merged hits are ranked globally by fused score, then truncated."""
        for ep, count in (("g1", 3), ("g2", 2)):
            _write_graph(
                tmp_path,
                ep,
                {
                    f"s{i}": _section(f"s{i}", f"Marker topic {i}")
                    for i in range(count)
                },
            )
        store = GuidelineStore.from_dir(tmp_path)
        results = store.search("Marker", limit=4)
        assert len(results) == 4
        assert {r["episode"] for r in results} <= {"g1", "g2"}
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True)
        assert results[0]["score"] == 1.0

        results = store.search("Marker", limit=3)
        assert len(results) == 3
        assert {r["episode"] for r in results} <= {"g1", "g2"}

    def test_semantic_cross_search_ranks_globally(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        """limit=1: the higher-scoring hit wins, even from a later-loaded graph."""
        monkeypatch.setattr(
            "guideatlas.pipeline.guideline_store.embed_text",
            lambda client, text: [1.0, 0.0],
        )
        _write_graph(
            tmp_path,
            "g1",
            {
                "n_a": {
                    "id": "n_a",
                    "type": "section",
                    "title": "Low match",
                    "content": {"text": "weakly related"},
                    "children": [],
                    "embedding": [0.0, 1.0],
                },
            },
        )
        _write_graph(
            tmp_path,
            "g2",
            {
                "n_b": {
                    "id": "n_b",
                    "type": "section",
                    "title": "Strong match",
                    "content": {"text": "strongly related"},
                    "children": [],
                    "embedding": [1.0, 0.0],
                },
            },
        )
        store = GuidelineStore.from_dir(tmp_path, embedder=object())
        results = store.search("query", limit=1)
        assert [r["id"] for r in results] == ["n_b"]
        assert results[0]["episode"] == "g2"
        assert results[0]["score"] == 1.0

    def test_semantic_cross_search_ties_keep_load_order(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        monkeypatch.setattr(
            "guideatlas.pipeline.guideline_store.embed_text",
            lambda client, text: [1.0, 0.0],
        )
        for ep in ("g1", "g2"):
            _write_graph(
                tmp_path,
                ep,
                {
                    "n": {
                        "id": "n",
                        "type": "section",
                        "title": "Tie",
                        "content": {"text": "same"},
                        "children": [],
                        "embedding": [1.0, 0.0],
                    },
                },
            )
        store = GuidelineStore.from_dir(tmp_path, embedder=object())
        results = store.search("query")
        assert [r["episode"] for r in results] == ["g1", "g2"]

    def test_double_engine_hits_precede_lexical_only(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        """A hit ranked by both engines outranks a lexical-only hit; every
        hit is scored (the unscored tier no longer exists)."""
        monkeypatch.setattr(
            "guideatlas.pipeline.guideline_store.embed_text",
            lambda client, text: [1.0, 0.0],
        )
        _write_graph(
            tmp_path,
            "emb",
            {
                "n": {
                    "id": "n",
                    "type": "section",
                    "title": "Treatment Options",
                    "content": {"text": "embedded text"},
                    "children": [],
                    "embedding": [1.0, 0.0],
                },
            },
        )
        _write_graph(
            tmp_path,
            "plain",
            {"m": _section("m", "Treatment Options", "plain text")},
        )
        store = GuidelineStore.from_dir(tmp_path, embedder=object())
        results = store.search("Treatment")
        assert [r["id"] for r in results] == ["n", "m"]
        assert results[0]["score"] == 1.0
        assert results[1]["score"] == 0.0
        assert results[0]["semantic_score"] == 1.0
        assert "semantic_score" not in results[1]

    def test_query_embed_retries_once(self, tmp_path: Path, monkeypatch: Any) -> None:
        """First embed call fails, second succeeds: semantic results, no naive."""
        calls = 0

        def flaky(client: Any, text: str) -> list[float]:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("transient")
            return [1.0, 0.0]

        monkeypatch.setattr("guideatlas.pipeline.guideline_store.embed_text", flaky)
        _write_graph(
            tmp_path,
            "ep1",
            {
                "n": {
                    "id": "n",
                    "type": "section",
                    "title": "Alpha",
                    "content": {"text": "alpha text"},
                    "children": [],
                    "embedding": [1.0, 0.0],
                },
            },
        )
        store = GuidelineStore.from_dir(tmp_path, embedder=object())
        results = store.search("query")
        assert calls == 2
        assert results[0]["score"] == 1.0

    def test_global_search_allows_multiple_hits_from_one_guideline(
        self, tmp_path: Path
    ) -> None:
        """Global RRF ranks across all episodes: a guideline with several
        strong matches occupies several top slots (the old per-guideline
        merge would interleave the weaker guideline's top-1 between them).
        """
        _write_graph(
            tmp_path,
            "g1",
            {f"s{i}": _section(f"s{i}", f"Marker alpha topic {i}") for i in range(3)},
        )
        _write_graph(
            tmp_path,
            "g2",
            {"s0": _section("s0", "Marker gamma topic")},
        )
        store = GuidelineStore.from_dir(tmp_path)
        results = store.search("marker alpha", limit=4)
        assert [r["episode"] for r in results] == ["g1", "g1", "g1", "g2"]

    def test_global_semantic_ranking_interleaves_episodes(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        """The cosine ranking is global: nodes from different episodes are
        ordered purely by similarity."""
        monkeypatch.setattr(
            "guideatlas.pipeline.guideline_store.embed_text",
            lambda client, text: [1.0, 0.0],
        )
        _write_graph(
            tmp_path,
            "g1",
            {
                "n_a": {
                    "id": "n_a",
                    "type": "section",
                    "title": "First",
                    "content": {"text": "beta text"},
                    "children": [],
                    "embedding": [0.8, 0.6],
                },
            },
        )
        _write_graph(
            tmp_path,
            "g2",
            {
                "n_b": {
                    "id": "n_b",
                    "type": "section",
                    "title": "Second",
                    "content": {"text": "gamma text"},
                    "children": [],
                    "embedding": [1.0, 0.0],
                },
                "n_c": {
                    "id": "n_c",
                    "type": "section",
                    "title": "Third",
                    "content": {"text": "delta text"},
                    "children": [],
                    "embedding": [0.0, 1.0],
                },
            },
        )
        store = GuidelineStore.from_dir(tmp_path, embedder=object())
        results = store.search("unrelated query")
        assert [r["id"] for r in results] == ["n_b", "n_a", "n_c"]
        assert {r["episode"] for r in results} == {"g1", "g2"}

    def test_hits_carry_guideline_title_and_year(
        self, tmp_path: Path
    ) -> None:
        """Hits surface the owning guideline's title/year when present in
        its metadata (scoped and cross paths alike); absent metadata keys
        stay omitted."""
        _write_graph(
            tmp_path,
            "g1",
            {"s0": _section("s0", "Treatment alpha")},
            title="2021 HF Guidelines",
            year=2021,
        )
        _write_graph(
            tmp_path,
            "g2",
            {"s1": _section("s1", "Treatment beta")},
        )
        store = GuidelineStore.from_dir(tmp_path)

        results = store.search("Treatment")
        by_ep = {r["episode"]: r for r in results}
        assert by_ep["g1"]["episode_title"] == "2021 HF Guidelines"
        assert by_ep["g1"]["episode_year"] == 2021
        assert "episode_title" not in by_ep["g2"]
        assert "episode_year" not in by_ep["g2"]

        scoped = store.search("Treatment", episode="g1")
        assert scoped[0]["episode_title"] == "2021 HF Guidelines"
        assert scoped[0]["episode_year"] == 2021

    def test_global_structures_built_lazily(self, tmp_path: Path) -> None:
        """The combined index/matrix are built on first global search,
        not at from_dir time."""
        _two_graphs(tmp_path)
        store = GuidelineStore.from_dir(tmp_path)
        assert store._global_bm25 is None
        assert store._global_nodes == {}
        store.search("Treatment")
        assert store._global_bm25 is not None
        assert len(store._global_nodes) == 6  # 2 graphs x 3 nodes

    def test_limit_none_returns_all(self, tmp_path: Path) -> None:
        _two_graphs(tmp_path)
        store = GuidelineStore.from_dir(tmp_path)
        assert len(store.search("Treatment", limit=None)) == 2

    def test_no_embedder_does_not_call_embed(self,
                                             tmp_path: Path,
                                             monkeypatch: Any) -> None:
        called = False

        def fake_embed(client: Any, text: str) -> list[float]:
            nonlocal called
            called = True
            return [0.0]

        monkeypatch.setattr("guideatlas.pipeline.guideline_store.embed_text", fake_embed)
        _two_graphs(tmp_path)
        store = GuidelineStore.from_dir(tmp_path)  # embedder=None
        store.search("Treatment")
        assert called is False

    def test_semantic_search_uses_embedder(self,
                                           tmp_path: Path,
                                           monkeypatch: Any) -> None:
        monkeypatch.setattr(
            "guideatlas.pipeline.guideline_store.embed_text",
            lambda client, text: [1.0, 0.0],
        )
        _write_graph(
            tmp_path,
            "ep1",
            {
                "n_a": {
                    "id": "n_a",
                    "type": "section",
                    "title": "Alpha",
                    "content": {"text": "unrelated text"},
                    "children": [],
                    "embedding": [1.0, 0.0],
                },
                "n_b": {
                    "id": "n_b",
                    "type": "section",
                    "title": "Beta",
                    "content": {"text": "also unrelated"},
                    "children": [],
                    "embedding": [0.0, 1.0],
                },
            },
        )
        store = GuidelineStore.from_dir(tmp_path, embedder=object())
        results = store.search("whatever", limit=2)
        assert [r["id"] for r in results] == ["n_a", "n_b"]
        assert results[0]["score"] == 1.0
        assert results[1]["score"] == 0.0

    def test_query_embed_retry_exhausted_falls_back_to_bm25(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        calls = 0

        def boom(client: Any, text: str) -> list[float]:
            nonlocal calls
            calls += 1
            raise RuntimeError("endpoint down")

        monkeypatch.setattr("guideatlas.pipeline.guideline_store.embed_text", boom)
        _two_graphs(tmp_path)
        store = GuidelineStore.from_dir(tmp_path, embedder=object())
        results = store.search("Treatment")
        assert calls == 2
        assert len(results) == 2
        assert all("score" in r for r in results)
        assert all("semantic_score" not in r for r in results)


def _expansion_graph(tmp_path: Path, episode: str = "hf") -> None:
    """One section with two chunk children and a table child."""
    _write_graph(
        tmp_path,
        episode,
        {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Heart Failure",
                "content": {"text": "HFrEF management overview."},
                "children": ["chk_001_01", "chk_001_02", "tbl_hf-T1"],
            },
            "chk_001_01": {
                "id": "chk_001_01",
                "type": "chunk",
                "title": "Diuretics.",
                "parent_id": "sec_001",
                "content": {"text": "Diuretics reduce congestion."},
                "children": [],
            },
            "chk_001_02": {
                "id": "chk_001_02",
                "type": "chunk",
                "title": "Beta blockers.",
                "parent_id": "sec_001",
                "content": {"text": "Beta blockers lower mortality."},
                "children": [],
            },
            "tbl_hf-T1": {
                "id": "tbl_hf-T1",
                "type": "table",
                "title": "Classes of recommendations",
                "parent_id": "sec_001",
                "content": {"table_id": "hf-T1", "footer_content": ""},
                "children": [],
            },
        },
    )


def _four_chunk_graph(tmp_path: Path) -> None:
    """One parent section with four chunk children, each holding one unique token."""
    children = {
        f"chk_001_{i}": {
            "id": f"chk_001_{i}",
            "type": "chunk",
            "title": f"Token {i}.",
            "parent_id": "sec_001",
            "content": {"text": f"{token} shared filler"},
            "children": [],
        }
        for i, token in enumerate(["alpha", "beta", "gamma", "delta"])
    }
    _write_graph(
        tmp_path,
        "hf",
        {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Parent",
                "content": {"text": "parent text"},
                "children": list(children),
            },
            **children,
        },
    )


class TestTopicExpansion:
    """Topic-mode expansion: navigation menus on section/chunk hits."""

    def test_section_hits_get_children_menu(self, tmp_path: Path) -> None:
        _expansion_graph(tmp_path)
        store = GuidelineStore.from_dir(tmp_path)

        results = store.search("HFrEF management", episode="hf")
        assert len(results) == 1
        hit = results[0]
        assert hit["type"] == "section"
        assert [c["id"] for c in hit["children"]] == [
            "chk_001_01",
            "chk_001_02",
            "tbl_hf-T1",
        ]
        assert hit["total_children"] == 3

    def test_chunk_hits_get_section_fields_and_menu(self, tmp_path: Path) -> None:
        _expansion_graph(tmp_path)
        store = GuidelineStore.from_dir(tmp_path)

        results = store.search("Diuretics", episode="hf")
        assert len(results) == 1
        hit = results[0]
        assert hit["type"] == "chunk"
        assert hit["section_id"] == "sec_001"
        assert hit["section_title"] == "Heart Failure"
        # Top chunk hits also get the parent section menu.
        assert hit["section"]["id"] == "sec_001"
        assert hit["section"]["title"] == "Heart Failure"
        assert [c["id"] for c in hit["section"]["children"]] == [
            "chk_001_01",
            "chk_001_02",
            "tbl_hf-T1",
        ]
        assert hit["section"]["total_children"] == 3

    def test_children_menu_capped(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        import dataclasses

        from guideatlas.pipeline.config import config

        # Pin the expansion settings: the test targets top_n=10 / cap=10
        # regardless of the config.yaml defaults.
        pinned_search = dataclasses.replace(
            config.search, expand_top_n=10, expand_child_cap=10
        )
        monkeypatch.setattr(
            "guideatlas.pipeline.guideline_store.config",
            dataclasses.replace(config, search=pinned_search),
        )
        children = {
            f"chk_001_{i:02d}": {
                "id": f"chk_001_{i:02d}",
                "type": "chunk",
                "title": f"Filler {i}.",
                "parent_id": "sec_001",
                "content": {"text": "filler paragraph"},
                "children": [],
            }
            for i in range(1, 13)
        }
        _write_graph(
            tmp_path,
            "hf",
            {
                "sec_001": {
                    "id": "sec_001",
                    "type": "section",
                    "title": "Zonk",
                    "content": {"text": "zonk unique text"},
                    "children": list(children),
                },
                **children,
            },
        )
        store = GuidelineStore.from_dir(tmp_path)

        results = store.search("zonk", episode="hf")
        assert len(results) == 1
        assert len(results[0]["children"]) == 10
        assert results[0]["total_children"] == 12

    def test_only_top_chunk_hits_get_section_menu(self, tmp_path: Path) -> None:
        _four_chunk_graph(tmp_path)
        store = GuidelineStore.from_dir(tmp_path)

        results = store.search("alpha beta gamma delta", episode="hf")
        assert len(results) == 4
        # Every chunk hit carries the section fields...
        assert all(r["section_id"] == "sec_001" for r in results)
        # ...but only the top N (config.search.expand_top_n) get the menu.
        menus = [r for r in results if "section" in r]
        assert len(menus) == 4  # 4 hits, within the expand_top_n cap
        assert all(m["section"]["id"] == "sec_001" for m in menus)

    def test_expansion_top_n_from_config(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        """config.search.expand_top_n gates the number of menu'd chunk hits."""
        import dataclasses

        from guideatlas.pipeline.config import config

        custom = dataclasses.replace(
            config,
            search=dataclasses.replace(config.search, expand_top_n=1),
        )
        monkeypatch.setattr("guideatlas.pipeline.guideline_store.config", custom)
        _four_chunk_graph(tmp_path)
        store = GuidelineStore.from_dir(tmp_path)

        results = store.search("alpha beta gamma delta", episode="hf")
        assert len(results) == 4
        assert all(r["section_id"] == "sec_001" for r in results)
        menus = [r for r in results if "section" in r]
        assert len(menus) == 1
        assert menus[0] is results[0]

    def test_expansion_resolves_graph_via_episode_tag(self, tmp_path: Path) -> None:
        for ep, label in (("ga", "Section Alpha"), ("gb", "Section Beta")):
            _write_graph(
                tmp_path,
                ep,
                {
                    "sec_001": {
                        "id": "sec_001",
                        "type": "section",
                        "title": label,
                        "content": {"text": ""},
                        "children": ["chk_001_01"],
                    },
                    "chk_001_01": {
                        "id": "chk_001_01",
                        "type": "chunk",
                        "title": "Cherry.",
                        "parent_id": "sec_001",
                        "content": {"text": "cherry blossom text"},
                        "children": [],
                    },
                },
            )
        store = GuidelineStore.from_dir(tmp_path)

        results = store.search("cherry blossom")
        assert len(results) == 2
        by_episode = {r["episode"]: r for r in results}
        assert by_episode["ga"]["section_title"] == "Section Alpha"
        assert by_episode["ga"]["section"]["title"] == "Section Alpha"
        assert by_episode["gb"]["section_title"] == "Section Beta"
        assert by_episode["gb"]["section"]["title"] == "Section Beta"

    def test_chunk_without_parent_section_gets_no_fields(
        self, tmp_path: Path
    ) -> None:
        _write_graph(
            tmp_path,
            "hf",
            {
                "chk_001_01": {
                    "id": "chk_001_01",
                    "type": "chunk",
                    "title": "Orphan.",
                    "content": {"text": "orphan marker text"},
                    "children": [],
                },
            },
        )
        store = GuidelineStore.from_dir(tmp_path)

        results = store.search("orphan marker", episode="hf")
        assert len(results) == 1
        assert "section_id" not in results[0]
        assert "section" not in results[0]

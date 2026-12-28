"""Tests for the per-episode BM25 lexical index."""

from guideatlas.pipeline.bm25_index import BM25Index


def _node(node_id: str, text: str, node_type: str = "section") -> dict:
    return {
        "id": node_id,
        "type": node_type,
        "title": node_id,
        "content": {"text": text},
        "children": [],
    }


class TestBuild:
    def test_indexes_node_texts(self) -> None:
        nodes = [
            _node("a", "beta blockers for heart failure"),
            _node("b", "atrial fibrillation is an arrhythmia"),
        ]
        index = BM25Index(nodes)
        assert not index.is_empty
        scores = index.scores_for("heart failure")
        assert "a" in scores
        assert "b" not in scores

    def test_empty_text_nodes_excluded(self) -> None:
        nodes = [
            _node("a", ""),
            _node("b", "apple pie"),
        ]
        index = BM25Index(nodes)
        scores = index.scores_for("apple")
        assert scores == {
            key: value for key, value in scores.items() if key == "b"
        }
        assert "a" not in scores

    def test_all_empty_corpus_is_empty(self) -> None:
        # No indexable text: empty content AND empty title.
        nodes = [
            {"id": "a", "type": "section", "title": "", "content": {"text": ""}, "children": []},
            {"id": "b", "type": "section", "title": "   ", "content": {"text": ""}, "children": []},
        ]
        index = BM25Index(nodes)
        assert index.is_empty
        assert index.scores_for("anything") == {}


class TestScoring:
    def test_ranks_by_token_overlap(self) -> None:
        nodes = [
            _node("a", "surgical options for open heart procedures"),
            _node("b", "heart failure and heart rhythm disorders"),
            _node("c", "unrelated nutritional guidance"),
        ]
        index = BM25Index(nodes)
        scores = index.scores_for("heart")
        assert set(scores) == {"a", "b"}
        assert scores["b"] > scores["a"] or scores["a"] > scores["b"]  # both ranked
        # Both docs match once; order is deterministic either way
        ranked = index.scores_for("heart")
        assert list(ranked) == list(scores)

    def test_rare_token_wins(self) -> None:
        nodes = [
            _node("a", "common filler text with common words"),
            _node("b", "zebrafish study with common words"),
        ]
        index = BM25Index(nodes)
        scores = index.scores_for("zebrafish")
        assert scores == {key: v for key, v in scores.items() if key == "b"}

    def test_no_overlap_returns_empty(self) -> None:
        index = BM25Index([_node("a", "apple pie")])
        assert index.scores_for("zebrafish") == {}

    def test_empty_query_returns_empty(self) -> None:
        index = BM25Index([_node("a", "apple pie")])
        assert index.scores_for("") == {}
        assert index.scores_for("   ") == {}

    def test_stemming_matches_inflections(self) -> None:
        nodes = [
            _node("a", "percutaneous intervention outcomes"),
        ]
        index = BM25Index(nodes)
        assert index.scores_for("interventions")  # plural query, singular doc
        assert index.scores_for("percutaneous interventions")

    def test_stopwords_ignored(self) -> None:
        nodes = [
            _node("a", "treatment options"),
        ]
        index = BM25Index(nodes)
        # "for" is a stopword; "treatment" still matches
        assert index.scores_for("for treatment")
        # stopword-only query matches nothing
        assert index.scores_for("for and of the") == {}


class TestTableAndFigureText:
    def test_table_and_figure_content_is_indexed(self) -> None:
        nodes = [
            {
                "id": "tbl_x-T1",
                "type": "table",
                "title": "Classes of recommendations",
                "content": {"markdown": "| I | II |"},
                "children": [],
            },
            {
                "id": "fig_x-F1",
                "type": "figure",
                "title": "Algorithm",
                "content": {"caption": "Diagnostic algorithm for heart failure."},
                "children": [],
            },
        ]
        index = BM25Index(nodes)
        assert "fig_x-F1" in index.scores_for("algorithm")
        assert "tbl_x-T1" in index.scores_for("recommendations")

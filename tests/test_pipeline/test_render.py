"""Tests for pipeline.render (validation, rendering, search-text projection)."""

import pytest

from guideatlas.pipeline import render

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestValidateClassify:
    def test_simple_type(self) -> None:
        result = render.validate_classify({"type": "Chart", "summary": " s "})
        assert result == {"type": "chart", "summary": "s"}

    def test_composite_panels(self) -> None:
        result = render.validate_classify(
            {
                "type": "composite",
                "summary": "s",
                "panels": [
                    {"label": "A", "type": "chart"},
                    {"type": "diagram"},
                ],
            }
        )
        assert result["panels"][0]["label"] == "A"
        assert result["panels"][1]["label"] == "2"  # missing label numbered

    def test_composite_requires_panels(self) -> None:
        with pytest.raises(render.PayloadError):
            render.validate_classify({"type": "composite"})

    def test_unknown_type_rejected(self) -> None:
        with pytest.raises(render.PayloadError):
            render.validate_classify({"type": "puzzle"})

    def test_non_dict_rejected(self) -> None:
        with pytest.raises(render.PayloadError):
            render.validate_classify(["chart"])  # type: ignore[arg-type]


class TestValidateTable:
    def test_ragged_rows_padded_and_clipped(self) -> None:
        structure = render.validate_table(
            {
                "headers": ["A", "B", "C"],
                "rows": [["1"], ["2", "3", "4", "extra"]],
            }
        )
        assert structure["rows"][0] == ["1", "", ""]
        assert structure["rows"][1] == ["2", "3", "4"]

    def test_string_row_wrapped(self) -> None:
        structure = render.validate_table({"rows": ["just text"]})
        assert structure["rows"] == [["just text"]]

    def test_empty_rows_dropped(self) -> None:
        structure = render.validate_table(
            {"headers": ["A"], "rows": [["x"], ["", ""]]}
        )
        assert structure["rows"] == [["x"]]

    def test_rows_must_be_list(self) -> None:
        with pytest.raises(render.PayloadError):
            render.validate_table({"rows": "nope"})


class TestValidateFigurePayload:
    def test_valid_free_payload(self) -> None:
        result = render.validate_figure_payload(
            {
                "summary": "  Steps for X. ",
                "confidence": "HIGH",
                "structure": {"steps": ["Start", "End"]},
                "markdown": "1. Start\n2. End",
            }
        )
        assert result == {
            "summary": "Steps for X.",
            "confidence": "high",
            "structure": {"steps": ["Start", "End"]},
            "markdown": "1. Start\n2. End",
        }

    def test_missing_markdown_rejected(self) -> None:
        with pytest.raises(render.PayloadError, match="markdown"):
            render.validate_figure_payload({"structure": {"a": 1}})

    def test_empty_markdown_rejected(self) -> None:
        with pytest.raises(render.PayloadError):
            render.validate_figure_payload({"structure": {}, "markdown": "  "})

    def test_structure_must_be_object(self) -> None:
        with pytest.raises(render.PayloadError, match="structure"):
            render.validate_figure_payload(
                {"structure": ["nope"], "markdown": "m"}
            )

    def test_non_dict_rejected(self) -> None:
        with pytest.raises(render.PayloadError):
            render.validate_figure_payload(["markdown"])  # type: ignore[arg-type]

    def test_confidence_defaults_low(self) -> None:
        result = render.validate_figure_payload(
            {"structure": {}, "markdown": "m", "confidence": "certain"}
        )
        assert result["confidence"] == "low"


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


class TestRenderTableMarkdown:
    def test_cells_escaped(self) -> None:
        md = render.render_table_markdown(
            ["A", "B"], [["1|2", "x\ny"]], ["footnote"]
        )
        assert md == (
            "| A | B |\n| :--- | :--- |\n| 1\\|2 | x y |\nfootnote"
        )

    def test_no_headers(self) -> None:
        md = render.render_table_markdown([], [["1", "2"]])
        assert md == "| 1 | 2 |"


class TestRenderFigure:
    def test_returns_markdown_verbatim(self) -> None:
        envelope = {
            "type": "chart",
            "markdown": "| A | B |\n| :--- | :--- |\n| 1 | 2 |",
        }
        assert (
            render.render_figure(envelope)
            == "| A | B |\n| :--- | :--- |\n| 1 | 2 |"
        )

    def test_missing_markdown_raises(self) -> None:
        with pytest.raises(render.PayloadError, match="markdown"):
            render.render_figure(
                {"type": "algorithm", "structure": {"nodes": []}}
            )


# ---------------------------------------------------------------------------
# Search / embedding text projections
# ---------------------------------------------------------------------------


class TestFigureSearchText:
    def test_flattens_free_structure_and_markdown(self) -> None:
        envelope = {
            "type": "chart",
            "structure": {
                "axes": [{"name": "Risk", "unit": "pt-yrs"}],
                "values": [{"label": "High", "value": "10.4"}],
            },
            "markdown": "## Chart\n| High | 10.4 |",
        }
        text = render.figure_search_text(envelope)
        assert "Risk pt-yrs" in text
        assert "High 10.4" in text
        assert "|" not in text
        assert "##" not in text

    def test_markdown_only(self) -> None:
        envelope = {"type": "photo", "markdown": "A photo of an ECG."}
        assert render.figure_search_text(envelope) == "A photo of an ECG."

    def test_nested_structure_values(self) -> None:
        envelope = {
            "structure": {
                "groups": [
                    {"name": "Team", "items": ["nurse", "doctor"]}
                ]
            }
        }
        text = render.figure_search_text(envelope)
        assert "Team" in text
        assert "nurse doctor" in text

    def test_empty_envelope(self) -> None:
        assert render.figure_search_text({}) == ""


class TestMarkdownToText:
    def test_strips_syntax(self) -> None:
        md = (
            "## Title\n"
            "```mermaid\n"
            "graph TD\n"
            '  A["x"] --> B["y"]\n'
            "```\n"
            "| h1 | h2 |\n"
            "| :--- | :--- |\n"
            "| **c1** | c2 |\n"
            "- bullet\n"
        )
        text = render.markdown_to_text(md)
        assert "Title" in text
        assert "```" not in text
        assert "|" not in text
        assert "**" not in text
        assert "c1" in text
        assert "bullet" in text

    def test_br_tags_replaced(self) -> None:
        assert "a b" in render.markdown_to_text('A["a<br/>b"]')

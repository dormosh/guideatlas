"""Tests for pipeline.embedding."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

from guideatlas.pipeline.embedding import (
    async_embed_text,
    async_embed_with_retry,
    build_node_embedding_text,
    cosine_similarity,
    create_async_embedder,
    sanitize_body_text,
)


class TestCosineSimilarity:
    def test_identical_vectors(self) -> None:
        v = [1.0, 2.0, 3.0]
        assert abs(cosine_similarity(v, v) - 1.0) < 1e-7

    def test_orthogonal_vectors(self) -> None:
        a = [1.0, 0.0]
        b = [0.0, 1.0]
        assert abs(cosine_similarity(a, b)) < 1e-7

    def test_opposite_vectors(self) -> None:
        a = [1.0, 0.0]
        b = [-1.0, 0.0]
        assert abs(cosine_similarity(a, b) - (-1.0)) < 1e-7

    def test_zero_vector(self) -> None:
        a = [0.0, 0.0]
        b = [1.0, 2.0]
        assert cosine_similarity(a, b) == 0.0

    def test_partial_overlap(self) -> None:
        a = [1.0, 1.0, 0.0]
        b = [1.0, 0.0, 0.0]
        sim = cosine_similarity(a, b)
        assert 0.0 < sim < 1.0


class TestSanitizeBodyText:
    def test_table_and_figure_placeholders(self) -> None:
        assert sanitize_body_text("See (Figure ['ehab368-F1']) now") == (
            "See (Figure 1) now"
        )
        assert sanitize_body_text("[ehab368-T6]") == "Table 6"

    def test_citation_lists_dropped(self) -> None:
        assert (
            sanitize_body_text("The result is clear. ['ehab368-B8', 'ehab368-B9']")
            == "The result is clear."
        )

    def test_multi_ref_list_keeps_every_ref(self) -> None:
        assert sanitize_body_text("See [ehab368-T6, ehab368-T9].") == "See Tables 6, 9."
        assert sanitize_body_text("See (Figure ['ehab368-F1', 'ehab368-F2']).") == (
            "See (Figures 1, 2)."
        )

    def test_leading_word_consumed_singular_and_plural(self) -> None:
        assert sanitize_body_text("Shown in Table ['ehab368-T6', 'ehab368-T9'].") == (
            "Shown in Tables 6, 9."
        )
        assert sanitize_body_text(
            "Shown in Tables ['ehab368-T18', 'ehab368-T19']."
        ) == "Shown in Tables 18, 19."

    def test_separate_brackets_joined_by_and(self) -> None:
        assert sanitize_body_text(
            "reported in Tables ['ehab368-T18'] and ['ehab368-T19']"
        ) == "reported in Table 18 and Table 19"

    def test_mixed_kind_list(self) -> None:
        assert sanitize_body_text("See [ehab368-T6, ehab368-F1].") == (
            "See Table 6, Figure 1."
        )

    def test_whitespace_normalized(self) -> None:
        assert sanitize_body_text("  a   b  ") == "a b"


class TestBuildNodeEmbeddingText:
    def test_section_full_text(self) -> None:
        node = {
            "type": "section",
            "title": "Heart Failure",
            "content": {"text": "Clinical syndrome characterized by symptoms."},
        }
        text = build_node_embedding_text(node)
        assert "Heart Failure" in text
        assert "Clinical syndrome" in text

    def test_section_title_only(self) -> None:
        node = {
            "type": "section",
            "title": "Cite",
            "content": {"text": ""},
        }
        text = build_node_embedding_text(node)
        assert text == "Cite"

    def test_section_text_sanitized(self) -> None:
        node = {
            "type": "section",
            "title": "Results",
            "content": {
                "text": (
                    "Diagnosis needs evidence (Figure ['ehad195-F1']). "
                    "Typical symptoms (Table ['ehad195-T6']) are common"
                    "['ehad195-B63', 'ehad195-B64']."
                )
            },
        }
        text = build_node_embedding_text(node)
        assert "(Figure 1)" in text
        assert "(Table 6)" in text
        assert "ehad195" not in text

    def test_chunk_text_path_plus_sanitized(self) -> None:
        node = {
            "type": "chunk",
            "title": "Evidence for Table 6.",
            "path_string": "5 Heart failure > 5.2 Pharmacological treatments",
            "content": {"text": "Evidence for [ehab368-T6]."},
        }
        text = build_node_embedding_text(node)
        assert text == (
            "5 Heart failure > 5.2 Pharmacological treatments "
            "Evidence for Table 6."
        )

    def test_chunk_text_without_path(self) -> None:
        node = {
            "type": "chunk",
            "title": "t",
            "content": {"text": "Plain text here."},
        }
        assert build_node_embedding_text(node) == "Plain text here."

    def test_table_with_footer_and_markdown(self) -> None:
        node = {
            "type": "table",
            "title": "Table 1",
            "content": {
                "footer_content": "Notes: data from trial.",
                "markdown": "| A | B |\n|---|---|\n| 1 | 2 |",
            },
        }
        text = build_node_embedding_text(node)
        assert "Table 1" in text
        assert "Notes: data from trial" in text
        # markdown is projected to plain text (no pipes)
        assert "A B 1 2" in text
        assert "|" not in text

    def test_table_prefers_structure_over_markdown(self) -> None:
        node = {
            "type": "table",
            "title": "Table 1",
            "content": {
                "footer_content": "",
                "summary": "Shows factors.",
                "markdown": "| A | B |\n|---|---|\n| 1 | 2 |",
                "structure": {
                    "headers": ["A", "B"],
                    "rows": [["1", "2"]],
                    "footnotes": ["A = alpha"],
                },
            },
        }
        text = build_node_embedding_text(node)
        assert "Shows factors." in text
        assert "A B 1 2 A = alpha" in text

    def test_table_context_sanitized(self) -> None:
        node = {
            "type": "table",
            "title": "Table 6",
            "content": {
                "footer_content": "",
                "markdown": "| A | B |\n|---|---|\n| 1 | 2 |",
                "context": "Symptoms are listed in (Table ['ehab368-T6']).",
            },
        }
        text = build_node_embedding_text(node)
        assert "(Table 6)." in text
        assert "ehab368" not in text

    def test_table_no_footer(self) -> None:
        node = {
            "type": "table",
            "title": "Table 2",
            "content": {
                "footer_content": "",
                "markdown": "| X | Y |",
            },
        }
        text = build_node_embedding_text(node)
        assert "Table 2" in text
        assert "X Y" in text

    def test_table_fallback_title_uses_display_number(self) -> None:
        node = {
            "type": "table",
            "title": "ehab368-T6",
            "content": {
                "table_id": "ehab368-T6",
                "number": 6,
                "footer_content": "",
                "markdown": "| A | B |",
            },
        }
        text = build_node_embedding_text(node)
        assert "Table 6" in text
        assert "ehab368-T6" not in text

    def test_table_real_title_kept_with_number(self) -> None:
        node = {
            "type": "table",
            "title": "Table 6: Levels of evidence",
            "content": {
                "table_id": "ehab368-T6",
                "number": 6,
                "footer_content": "",
                "markdown": "| A | B |",
            },
        }
        text = build_node_embedding_text(node)
        assert "Table 6: Levels of evidence" in text

    def test_table_legacy_without_number_unchanged(self) -> None:
        node = {
            "type": "table",
            "title": "ehab368-T6",
            "content": {
                "table_id": "ehab368-T6",
                "footer_content": "",
                "markdown": "| A | B |",
            },
        }
        text = build_node_embedding_text(node)
        assert "ehab368-T6" in text

    def test_figure_with_caption_and_markdown(self) -> None:
        node = {
            "type": "figure",
            "title": "fig_id",
            "content": {
                "caption": "Patient management flowchart.",
                "markdown": "```mermaid\ngraph TD\nA --> B\n```",
            },
        }
        text = build_node_embedding_text(node)
        assert "Patient management flowchart" in text
        # legacy markdown is projected without fences
        assert "graph TD" in text
        assert "```" not in text

    def test_figure_with_structure(self) -> None:
        node = {
            "type": "figure",
            "title": "fig_id",
            "content": {
                "caption": "Patient management flowchart. HF = heart failure.",
                "type": "algorithm",
                "summary": "Key steps for HF management.",
                "markdown": "```mermaid\nflowchart TD\n```",
                "structure": {
                    "nodes": [{"id": "n1", "label": "Suspected HF"}],
                    "edges": [],
                },
                "context": "The diagnosis requires evidence (Figure 1).",
            },
        }
        text = build_node_embedding_text(node)
        assert "Patient management flowchart. HF = heart failure." in text
        assert "Key steps for HF management." in text
        assert "Suspected HF" in text
        assert "The diagnosis requires evidence (Figure 1)." in text
        assert "```" not in text  # no mermaid syntax in search text

    def test_figure_free_structure_and_markdown(self) -> None:
        node = {
            "type": "figure",
            "title": "fig_id",
            "content": {
                "caption": "Risk chart.",
                "type": "chart",
                "summary": "Higher risk, bigger effect.",
                "markdown": "## Chart\n| High | 10.4 |",
                "structure": {
                    "axes": [{"name": "Risk", "unit": "pt-yrs"}],
                    "values": [{"label": "High", "value": "10.4"}],
                },
                "context": "Shown in Figure 2.",
            },
        }
        text = build_node_embedding_text(node)
        assert "Risk pt-yrs" in text
        assert "High 10.4" in text
        assert "Higher risk, bigger effect." in text
        assert "Shown in Figure 2." in text
        assert "|" not in text  # no markdown syntax in search text

    def test_figure_composite_uses_markdown_and_structure(self) -> None:
        node = {
            "type": "figure",
            "title": "fig_id",
            "content": {
                "caption": "Multi-panel figure.",
                "type": "composite",
                "markdown": "### Panel A\nBar chart. Trend A",
                "structure": {"panel_a": ["Trend A"]},
            },
        }
        text = build_node_embedding_text(node)
        assert "Panel A" in text
        assert "Trend A" in text

    def test_figure_context_sanitized(self) -> None:
        node = {
            "type": "figure",
            "title": "fig",
            "content": {
                "caption": "Algorithm caption.",
                "markdown": "",
                "context": "The flow is shown in [ehad195-f1].",
            },
        }
        text = build_node_embedding_text(node)
        assert "The flow is shown in Figure 1." in text
        assert "ehad195" not in text

    def test_figure_caption_only(self) -> None:
        node = {
            "type": "figure",
            "title": "fig_id",
            "content": {
                "caption": "A graph showing results.",
                "markdown": "",
            },
        }
        text = build_node_embedding_text(node)
        assert "A graph showing results" in text

    def test_figure_fallback_to_title(self) -> None:
        node = {
            "type": "figure",
            "title": "ehad195-f1",
            "content": {
                "caption": "",
                "markdown": "",
            },
        }
        text = build_node_embedding_text(node)
        assert text == "ehad195-f1"

    def test_unknown_type(self) -> None:
        node = {
            "type": "unknown",
            "title": "Fallback title",
            "content": {},
        }
        text = build_node_embedding_text(node)
        assert text == "Fallback title"


class TestCreateAsyncEmbedder:
    def test_returns_async_client(self) -> None:
        client = create_async_embedder()
        assert hasattr(client, "embeddings")
        asyncio.run(client.close())


class TestAsyncEmbedText:
    def test_returns_embedding(self) -> None:
        async def _run() -> None:
            mock_client = AsyncMock()
            mock_client.embeddings.create = AsyncMock(
                return_value=MagicMock(data=[MagicMock(embedding=[0.1, 0.2, 0.3])])
            )
            result = await async_embed_text(mock_client, "test")
            assert result == [0.1, 0.2, 0.3]

        asyncio.run(_run())


class TestAsyncEmbedWithRetry:
    def test_success_on_first_try(self) -> None:
        async def _run() -> None:
            mock_client = AsyncMock()
            mock_client.embeddings.create = AsyncMock(
                return_value=MagicMock(data=[MagicMock(embedding=[0.5])])
            )
            result = await async_embed_with_retry(mock_client, "test", max_retries=3)
            assert result == [0.5]
            assert mock_client.embeddings.create.call_count == 1

        asyncio.run(_run())

    def test_success_on_second_try(self) -> None:
        async def _run() -> None:
            mock_client = AsyncMock()
            mock_client.embeddings.create = AsyncMock(
                side_effect=[Exception("fail"), MagicMock(data=[MagicMock(embedding=[0.7])])]
            )
            result = await async_embed_with_retry(mock_client, "test", max_retries=3)
            assert result == [0.7]
            assert mock_client.embeddings.create.call_count == 2

        asyncio.run(_run())

    def test_returns_none_after_all_retries(self) -> None:
        async def _run() -> None:
            mock_client = AsyncMock()
            mock_client.embeddings.create = AsyncMock(side_effect=Exception("fail"))
            result = await async_embed_with_retry(mock_client, "test", max_retries=2)
            assert result is None
            assert mock_client.embeddings.create.call_count == 2

        asyncio.run(_run())

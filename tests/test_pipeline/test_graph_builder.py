"""Tests for pipeline.graph_builder."""

import json
import re
from pathlib import Path
from typing import Any

import pytest

from guideatlas.pipeline.embedding import build_node_embedding_text
from guideatlas.pipeline.graph_builder import (
    _embed_nodes,
    build_hierarchy,
    build_toc_tree,
    compute_paths,
    compute_siblings,
    embedding_sidecar_path,
    extract_title,
    load_embedding_sidecar,
    load_episode_meta,
    parse_all_elements,
    process_episode,
    write_output,
)


class TestExtractTitle:
    def test_extracts_h1_title(self) -> None:
        text = "<h1>2021 ESC Heart Failure Guidelines</h1>\n<h2>Intro</h2>"
        assert extract_title(text) == "2021 ESC Heart Failure Guidelines"

    def test_returns_none_without_h1(self) -> None:
        text = "<h2>Introduction</h2>\nSome text"
        assert extract_title(text) is None

    def test_returns_none_on_empty(self) -> None:
        assert extract_title("") is None

    def test_strips_whitespace(self) -> None:
        text = "<h1>  Guidelines  </h1>\nrest"
        assert extract_title(text) == "Guidelines"

    def test_ignores_h1_not_on_first_line(self) -> None:
        text = "Some preamble\n<h1>Title</h1>"
        assert extract_title(text) is None


class TestParseAllElements:
    def test_parses_headings(self) -> None:
        text = "<h2>Introduction</h2>\nSome text\n<h3>Background</h3>"
        elements = parse_all_elements(text)
        assert len(elements) == 2
        assert elements[0].type == "heading"
        assert elements[0].level == 2
        assert elements[0].title == "Introduction"
        assert elements[1].level == 3

    def test_parses_table_placeholder(self) -> None:
        text = "[ehab368-T1]"
        elements = parse_all_elements(text)
        assert len(elements) == 1
        assert elements[0].type == "table"
        assert elements[0].placeholder_id == "ehab368-T1"

    def test_parses_figure_placeholder(self) -> None:
        text = "[ehab368-F1]"
        elements = parse_all_elements(text)
        assert len(elements) == 1
        assert elements[0].type == "figure"
        assert elements[0].placeholder_id == "ehab368-F1"

    def test_ignores_non_placeholder_lines(self) -> None:
        text = "Regular paragraph text\nMore text here"
        elements = parse_all_elements(text)
        assert len(elements) == 0


class TestBuildHierarchy:
    def test_builds_simple_hierarchy(self, tmp_path: Path) -> None:
        body = "<h2>Section One</h2>\nSome text here."
        nodes = build_hierarchy(body, tmp_path)
        # section + one paragraph chunk
        assert len(nodes) == 2
        section = [n for n in nodes.values() if n["type"] == "section"][0]
        chunk = [n for n in nodes.values() if n["type"] == "chunk"][0]
        assert section["title"] == "Section One"
        assert section["content"]["text"] == "Some text here."
        assert re.fullmatch(r"chk_001_01_[0-9a-f]{8}", chunk["id"])
        assert chunk["content"]["text"] == "Some text here."
        assert chunk["parent_id"] == section["id"]
        assert chunk["id"] in section["children"]

    def test_nests_child_sections(self, tmp_path: Path) -> None:
        body = "<h2>Parent</h2>\nParent text.\n<h3>Child</h3>\nChild text."
        nodes = build_hierarchy(body, tmp_path)
        # 2 sections + 2 paragraph chunks
        assert len(nodes) == 4
        parent = [n for n in nodes.values() if n["title"] == "Parent"][0]
        child = [n for n in nodes.values() if n["title"] == "Child"][0]
        assert child["parent_id"] == parent["id"]
        assert child["id"] in parent["children"]

    def test_embeds_table_in_section(self, tmp_path: Path) -> None:
        tables_dir = tmp_path / "tables"
        tables_dir.mkdir()
        (tables_dir / "ehab368-T1.md").write_text("## Table 1\n| A | B |\n|---|---|\n| 1 | 2 |")
        (tables_dir / "ehab368-T1_extra.json").write_text(
            json.dumps({"title_content": "Table 1: Results"})
        )

        body = "<h2>Results</h2>\n[ehab368-T1]"
        nodes = build_hierarchy(body, tmp_path)
        assert len(nodes) == 2
        table_node = [n for n in nodes.values() if n["type"] == "table"][0]
        assert table_node["title"] == "Table 1: Results"
        assert table_node["content"]["number"] == 1
        assert "Table 1" in table_node["content"]["markdown"]

    def test_ilt_table_number(self, tmp_path: Path) -> None:
        tables_dir = tmp_path / "tables"
        tables_dir.mkdir()
        (tables_dir / "ehab368-ILT3.md").write_text("| A |\n|---|\n| 1 |")

        body = "<h2>Results</h2>\n[ehab368-ILT3]"
        nodes = build_hierarchy(body, tmp_path)
        table_node = [n for n in nodes.values() if n["type"] == "table"][0]
        assert table_node["content"]["number"] == 3


class TestComputePaths:
    def test_assigns_depth_and_path(self, tmp_path: Path) -> None:
        body = "<h2>Intro</h2>\nText.\n<h3>Details</h3>\nMore text."
        nodes = build_hierarchy(body, tmp_path)
        compute_paths(nodes)

        intro = [n for n in nodes.values() if n["title"] == "Intro"][0]
        details = [n for n in nodes.values() if n["title"] == "Details"][0]
        assert intro["depth"] == 0
        assert details["depth"] == 1
        assert details["path"] == ["Intro"]


class TestComputeSiblings:
    def test_computes_sibling_links(self, tmp_path: Path) -> None:
        body = "<h2>First</h2>\n<h2>Second</h2>\n<h2>Third</h2>"
        nodes = build_hierarchy(body, tmp_path)
        compute_paths(nodes)
        compute_siblings(nodes)

        first = [n for n in nodes.values() if n["title"] == "First"][0]
        second = [n for n in nodes.values() if n["title"] == "Second"][0]
        third = [n for n in nodes.values() if n["title"] == "Third"][0]

        assert first["prev_sibling"] is None
        assert first["next_sibling"] == second["id"]
        assert second["prev_sibling"] == first["id"]
        assert second["next_sibling"] == third["id"]
        assert third["prev_sibling"] == second["id"]
        assert third["next_sibling"] is None


class TestBuildHierarchyFigures:
    def test_embeds_figure_in_section(self, tmp_path: Path) -> None:
        figures_dir = tmp_path / "figures"
        figures_dir.mkdir()
        (figures_dir / "ehad195-f1.md").write_text(
            "## Figure 1\n```mermaid\ngraph TD\nA --> B\n```"
        )
        (figures_dir / "ehad195-f1.txt").write_text(
            "Management of patients with heart failure."
        )

        body = "<h2>Results</h2>\n[ehad195-f1]"
        nodes = build_hierarchy(body, tmp_path)
        assert len(nodes) == 2
        fig_node = [n for n in nodes.values() if n["type"] == "figure"][0]
        # title = first caption sentence, no trailing period
        assert fig_node["title"] == "Management of patients with heart failure"
        assert "mermaid" in fig_node["content"]["markdown"]
        assert fig_node["content"]["caption"] == "Management of patients with heart failure."
        assert fig_node["content"]["type"] == "unknown"  # no structured file
        assert fig_node["content"]["number"] == 1
        assert "context" in fig_node["content"]


class TestFigureStructuredContent:
    def test_structured_envelope_on_node(self, tmp_path: Path) -> None:
        import json

        figures_dir = tmp_path / "figures"
        figures_dir.mkdir()
        (figures_dir / "ehad195-f1.jpg").write_text("", encoding="utf-8")
        (figures_dir / "ehad195-f1.txt").write_text(
            "Diagnostic algorithm for heart failure. BNP = natriuretic peptide.",
            encoding="utf-8",
        )
        (figures_dir / "ehad195-f1_structured.json").write_text(
            json.dumps(
                {
                    "figure_id": "ehad195-f1",
                    "type": "algorithm",
                    "summary": "Steps to diagnose HF.",
                    "confidence": "high",
                    "structure": {
                        "steps": ["Suspected HF", "Echo"],
                    },
                    "markdown": "1. Suspected HF\n2. Echo",
                }
            ),
            encoding="utf-8",
        )

        body = "<h2>Results</h2>\n[ehad195-f1]"
        nodes = build_hierarchy(body, tmp_path)
        fig_node = [n for n in nodes.values() if n["type"] == "figure"][0]
        content = fig_node["content"]

        assert fig_node["title"] == "Diagnostic algorithm for heart failure"
        assert content["type"] == "algorithm"
        assert content["summary"] == "Steps to diagnose HF."
        assert content["confidence"] == "high"
        assert content["structure"]["steps"] == ["Suspected HF", "Echo"]
        assert content["markdown"] == "1. Suspected HF\n2. Echo"
        assert content["image"].endswith("figures/ehad195-f1.jpg")

    def test_legacy_envelope_falls_back_to_md_file(self, tmp_path: Path) -> None:
        import json

        figures_dir = tmp_path / "figures"
        figures_dir.mkdir()
        (figures_dir / "ehad195-f1_structured.json").write_text(
            json.dumps(
                {
                    "figure_id": "ehad195-f1",
                    "type": "algorithm",
                    "summary": "s",
                    "confidence": "high",
                    "structure": {
                        "nodes": [{"id": "n1", "label": "Start"}],
                        "edges": [],
                    },
                }
            ),
            encoding="utf-8",
        )
        (figures_dir / "ehad195-f1.md").write_text(
            "Legacy rendered markdown.", encoding="utf-8"
        )
        (figures_dir / "ehad195-f1.txt").write_text(
            "Legacy caption.", encoding="utf-8"
        )

        body = "<h2>Results</h2>\n[ehad195-f1]"
        nodes = build_hierarchy(body, tmp_path)
        fig_node = [n for n in nodes.values() if n["type"] == "figure"][0]
        content = fig_node["content"]

        # no markdown on the legacy envelope -> use the on-disk .md file
        assert content["markdown"] == "Legacy rendered markdown."
        assert content["structure"]["nodes"][0]["label"] == "Start"

    def test_composite_panels_on_node(self, tmp_path: Path) -> None:
        import json

        figures_dir = tmp_path / "figures"
        figures_dir.mkdir()
        (figures_dir / "ehad195-f2_structured.json").write_text(
            json.dumps(
                {
                    "figure_id": "ehad195-f2",
                    "type": "composite",
                    "summary": "A and B.",
                    "confidence": "medium",
                    "panels": [
                        {"label": "A", "type": "chart"},
                        {"label": "B", "type": "photo"},
                    ],
                    "structure": {"panel_a": ["bar values"]},
                    "markdown": "### Panel A\nChart content.",
                }
            ),
            encoding="utf-8",
        )

        body = "<h2>Results</h2>\n[ehad195-f2]"
        nodes = build_hierarchy(body, tmp_path)
        fig_node = [n for n in nodes.values() if n["type"] == "figure"][0]
        content = fig_node["content"]
        assert content["type"] == "composite"
        assert content["panels"] == [
            {"label": "A", "type": "chart"},
            {"label": "B", "type": "photo"},
        ]
        assert content["markdown"] == "### Panel A\nChart content."


class TestTableStructuredContent:
    def test_structured_envelope_on_table_node(self, tmp_path: Path) -> None:
        import json

        tables_dir = tmp_path / "tables"
        tables_dir.mkdir()
        (tables_dir / "ehad195-T1.jpg").write_text("", encoding="utf-8")
        (tables_dir / "ehad195-T1.md").write_text("| A | B |", encoding="utf-8")
        (tables_dir / "ehad195-T1_extra.json").write_text(
            json.dumps({"title_content": "My table", "footer_content": "f"}),
            encoding="utf-8",
        )
        (tables_dir / "ehad195-T1_structured.json").write_text(
            json.dumps(
                {
                    "table_id": "ehad195-T1",
                    "summary": "Shows factors.",
                    "confidence": "high",
                    "structure": {
                        "headers": ["A", "B"],
                        "rows": [["1", "2"]],
                        "footnotes": [],
                    },
                }
            ),
            encoding="utf-8",
        )

        body = "<h2>Results</h2>\n[ehad195-T1]"
        nodes = build_hierarchy(body, tmp_path)
        tbl_node = [n for n in nodes.values() if n["type"] == "table"][0]
        content = tbl_node["content"]
        assert content["summary"] == "Shows factors."
        assert content["structure"]["headers"] == ["A", "B"]
        assert content["image"].endswith("tables/ehad195-T1.jpg")
        assert tbl_node["title"] == "My table"


class TestReferenceContext:
    def test_inline_reference_sentence(self, tmp_path: Path) -> None:
        body = (
            "<h2>Results</h2>\n"
            "The diagnosis requires objective evidence (Figure [ehad195-f1]). "
            "Symptoms include breathlessness.\n"
            "[ehad195-f1]"
        )
        nodes = build_hierarchy(body, tmp_path)
        fig_node = [n for n in nodes.values() if n["type"] == "figure"][0]
        # context is stored raw; sanitization happens only at embed time
        assert fig_node["content"]["context"] == (
            "The diagnosis requires objective evidence (Figure [ehad195-f1])."
        )

    def test_standalone_uses_preceding_sentence(self, tmp_path: Path) -> None:
        body = (
            "<h2>Results</h2>\n"
            "Risk factors are summarized below. See the full list.\n"
            "[ehad195-T2]"
        )
        nodes = build_hierarchy(body, tmp_path)
        tbl_node = [n for n in nodes.values() if n["type"] == "table"][0]
        assert tbl_node["content"]["context"] == "See the full list."

    def test_section_text_kept_raw(self, tmp_path: Path) -> None:
        body = (
            "<h2>Results</h2>\n"
            "Diagnosis needs evidence (Figure ['ehad195-F1']). "
            "Typical symptoms (Table ['ehad195-T6']) are common"
            "['ehad195-B63', 'ehad195-B64']."
        )
        nodes = build_hierarchy(body, tmp_path)
        section = [n for n in nodes.values() if n["type"] == "section"][0]
        text = section["content"]["text"]
        # verbatim single source of truth: placeholders and citation
        # lists are kept in the node content
        assert "(Figure ['ehad195-F1'])" in text
        assert "(Table ['ehad195-T6'])" in text
        assert "['ehad195-B63', 'ehad195-B64']." in text

    def test_table_reference_bare_bracket(self, tmp_path: Path) -> None:
        body = "<h2>Results</h2>\nSymptoms include swelling (see [ehad195-T6])."
        nodes = build_hierarchy(body, tmp_path)
        section = [n for n in nodes.values() if n["type"] == "section"][0]
        assert "(see [ehad195-T6])" in section["content"]["text"]


class TestSplitParagraph:
    def test_short_paragraph_single_chunk(self) -> None:
        from guideatlas.pipeline.graph_builder import _split_paragraph

        assert _split_paragraph("One short sentence.", 1200) == [
            "One short sentence."
        ]

    def test_splits_at_sentence_boundaries(self) -> None:
        from guideatlas.pipeline.graph_builder import _split_paragraph

        text = "First sentence here. Second sentence here. Third sentence here."
        chunks = _split_paragraph(text, 25)
        assert chunks == [
            "First sentence here.",
            "Second sentence here.",
            "Third sentence here.",
        ]

    def test_hard_split_without_sentence_boundaries(self) -> None:
        from guideatlas.pipeline.graph_builder import _split_paragraph

        text = "abcdef" * 10
        chunks = _split_paragraph(text, 20)
        assert len(chunks) == 3
        assert all(len(c) <= 20 for c in chunks)
        assert "".join(chunks) == text

    def test_overlong_sentence_hard_split(self) -> None:
        from guideatlas.pipeline.graph_builder import _split_paragraph

        text = "x" * 30 + ". Short."
        chunks = _split_paragraph(text, 20)
        # the 31-char sentence is a single token: char split at the cap
        assert chunks == ["x" * 20, "x" * 10 + ".", "Short."]
        assert all(len(c) <= 20 for c in chunks)
        # no non-whitespace content lost (split consumes the separator)
        assert re.sub(r"\s", "", "".join(chunks)) == re.sub(r"\s", "", text)

    def test_hard_split_cuts_at_word_boundaries(self) -> None:
        from guideatlas.pipeline.graph_builder import _hard_split

        text = " ".join(f"word{i:02d}" for i in range(40))  # no sentence marks
        chunks = _hard_split(text, 100)
        assert len(chunks) > 1
        assert all(len(c) <= 100 for c in chunks)
        assert " ".join(" ".join(part.split()) for part in chunks) == text

    def test_hard_split_tiny_tail_merged_into_previous(self) -> None:
        from guideatlas.pipeline.graph_builder import _hard_split

        text = "word " * 40 + "tail"  # 204 chars
        chunks = _hard_split(text, 100)
        # the 4-char tail merges into the previous part (soft cap)
        assert chunks == ["word " * 20, "word " * 20 + "tail"]
        assert len(chunks[1]) <= 100 + 40

    def test_hard_split_char_splits_overlong_token(self) -> None:
        from guideatlas.pipeline.graph_builder import _hard_split

        chunks = _hard_split("a" * 250, 100)
        assert chunks == ["a" * 100, "a" * 100, "a" * 50]


class TestChunks:
    def test_chunk_title_first_sentence_capped(self) -> None:
        from guideatlas.pipeline.graph_builder import _chunk_title

        assert _chunk_title("Hello world. Second sentence.") == "Hello world."
        long = ("word " * 30).strip()  # no punctuation, >100 chars
        title = _chunk_title(long)
        assert len(title) <= 101
        assert title.endswith("\u2026")

    def test_paragraphs_become_chunks_in_doc_order(
        self, tmp_path: Path
    ) -> None:
        tables_dir = tmp_path / "tables"
        tables_dir.mkdir()
        (tables_dir / "ehab368-T1.md").write_text("| A | B |\n|---|---|\n| 1 | 2 |")

        body = (
            "<h2>Results</h2>\n"
            "First paragraph sentence one. First paragraph sentence two.\n"
            "\n"
            "[ehab368-T1]\n"
            "\n"
            "Second paragraph after the table.\n"
        )
        nodes = build_hierarchy(body, tmp_path)
        section = [n for n in nodes.values() if n["type"] == "section"][0]
        # children interleaved in document order: chunk, table, chunk
        first, table, second = section["children"]
        assert table == "tbl_ehab368-T1"
        assert first.startswith("chk_001_01_")
        assert second.startswith("chk_001_02_")
        assert nodes[first]["content"]["text"] == (
            "First paragraph sentence one. First paragraph sentence two."
        )
        assert nodes[second]["content"]["text"] == (
            "Second paragraph after the table."
        )

    def test_placeholder_only_paragraph_gets_no_chunk(self, tmp_path: Path) -> None:
        tables_dir = tmp_path / "tables"
        tables_dir.mkdir()
        (tables_dir / "ehab368-T1.md").write_text("| A |\n|---|\n| 1 |")

        body = "<h2>Results</h2>\nText before.\n\n[ehab368-T1]\n\nText after."
        nodes = build_hierarchy(body, tmp_path)
        chunks = [n for n in nodes.values() if n["type"] == "chunk"]
        assert len(chunks) == 2
        assert chunks[0]["id"].startswith("chk_001_01_")
        assert chunks[1]["id"].startswith("chk_001_02_")
        # the placeholder line stays in the section's verbatim text
        section = [n for n in nodes.values() if n["type"] == "section"][0]
        assert "[ehab368-T1]" in section["content"]["text"]

    def test_section_text_verbatim_includes_placeholders(
        self, tmp_path: Path
    ) -> None:
        tables_dir = tmp_path / "tables"
        tables_dir.mkdir()
        (tables_dir / "ehab368-T1.md").write_text("| A |\n|---|\n| 1 |")

        body = "<h2>R</h2>\nSee [ehab368-T1] below.\n\n[ehab368-T1]"
        nodes = build_hierarchy(body, tmp_path)
        section = [n for n in nodes.values() if n["type"] == "section"][0]
        assert section["content"]["text"] == "See [ehab368-T1] below.\n\n[ehab368-T1]"

    def test_chunk_ids_stable_and_content_addressed(
        self, tmp_path: Path
    ) -> None:
        body = "<h2>R</h2>\nFirst paragraph text.\n\nSecond paragraph text."
        ids1 = sorted(
            n["id"] for n in build_hierarchy(body, tmp_path).values()
            if n["type"] == "chunk"
        )
        ids2 = sorted(
            n["id"] for n in build_hierarchy(body, tmp_path).values()
            if n["type"] == "chunk"
        )
        assert ids1 == ids2
        assert all(re.fullmatch(r"chk_001_\d{2}_[0-9a-f]{8}", i) for i in ids1)

    def test_toc_paragraph_gets_no_chunk(self, tmp_path: Path) -> None:
        toc = " ".join(
            f"{i} Section name number {i} 36{i:02d}" for i in range(1, 13)
        )
        body = f"<h2>Preamble</h2>\n{toc}\n\nClinical text here."
        nodes = build_hierarchy(body, tmp_path)
        chunks = [n for n in nodes.values() if n["type"] == "chunk"]
        assert len(chunks) == 1
        assert chunks[0]["content"]["text"] == "Clinical text here."
        # the TOC stays in the section's verbatim text
        section = [n for n in nodes.values() if n["type"] == "section"][0]
        assert section["content"]["text"] == f"{toc}\n\nClinical text here."

    def test_cookie_consent_paragraph_gets_no_chunk(self, tmp_path: Path) -> None:
        body = (
            "<h2>Manage cookies</h2>\n"
            "2 partners can use this purpose\n"
            "\n"
            "Real clinical text."
        )
        nodes = build_hierarchy(body, tmp_path)
        chunks = [n for n in nodes.values() if n["type"] == "chunk"]
        assert len(chunks) == 1
        assert chunks[0]["content"]["text"] == "Real clinical text."

    def test_nav_menu_paragraph_gets_no_chunk(self, tmp_path: Path) -> None:
        body = (
            "<h2>R</h2>\n"
            "<h3>\n</h3>\nMost Read\n"
            "\n"
            "Real clinical text."
        )
        nodes = build_hierarchy(body, tmp_path)
        chunks = [n for n in nodes.values() if n["type"] == "chunk"]
        assert len(chunks) == 1
        assert chunks[0]["content"]["text"] == "Real clinical text."

    def test_copyright_paragraph_gets_no_chunk(self, tmp_path: Path) -> None:
        body = (
            "<h2>Copyright</h2>\n"
            "No part of this publication may be reproduced, stored in a "
            "retrieval system, or transmitted.\n"
            "\n"
            "Real clinical text."
        )
        nodes = build_hierarchy(body, tmp_path)
        chunks = [n for n in nodes.values() if n["type"] == "chunk"]
        assert len(chunks) == 1
        assert chunks[0]["content"]["text"] == "Real clinical text."

    def test_chunk_level_inherits_section_level(self, tmp_path: Path) -> None:
        body = "<h2>R</h2>\n<h3>Sub</h3>\nText here."
        nodes = build_hierarchy(body, tmp_path)
        compute_paths(nodes)
        chunk = [n for n in nodes.values() if n["type"] == "chunk"][0]
        assert chunk["level"] == 3

    def test_toc_excludes_chunks(self, tmp_path: Path) -> None:
        body = "<h2>R</h2>\nText one.\n\nMore text.\n<h3>Sub</h3>\nSub text."
        nodes = build_hierarchy(body, tmp_path)
        toc = build_toc_tree(nodes)

        def ids(entry: dict[str, Any]) -> list[str]:
            out = [entry["id"]]
            for child in entry.get("children", []):
                out.extend(ids(child))
            return out

        all_ids = ids(toc[0])
        assert "sec_001_r" in all_ids
        assert "sec_002_sub" in all_ids
        assert not any(i.startswith("chk_") for i in all_ids)

    def test_metadata_version_and_chunk_count(self, tmp_path: Path) -> None:
        body = "<h2>R</h2>\nOne chunk text."
        nodes = build_hierarchy(body, tmp_path)
        out = write_output("ep1", nodes, tmp_path)
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["metadata"]["version"] == 3
        assert data["metadata"]["chunks"] == 1
        assert data["metadata"]["sections"] == 1


class TestCaptionTitle:
    def test_first_sentence(self, tmp_path: Path) -> None:
        from guideatlas.pipeline.graph_builder import _caption_title

        caption = (
            "The diagnostic algorithm for heart failure. "
            "BNP = B-type natriuretic peptide; ECG = electrocardiogram."
        )
        assert _caption_title(caption, "f1") == "The diagnostic algorithm for heart failure"

    def test_figure_lead_stripped(self, tmp_path: Path) -> None:
        from guideatlas.pipeline.graph_builder import _caption_title

        assert _caption_title("Figure 5. Management of HF.", "f5") == "Management of HF"

    def test_single_sentence_kept(self, tmp_path: Path) -> None:
        from guideatlas.pipeline.graph_builder import _caption_title

        assert _caption_title("Only one sentence here", "f1") == "Only one sentence here"

    def test_empty_falls_back_to_id(self, tmp_path: Path) -> None:
        from guideatlas.pipeline.graph_builder import _caption_title

        assert _caption_title("", "f9") == "f9"

    def test_long_sentence_uncapped(self, tmp_path: Path) -> None:
        from guideatlas.pipeline.graph_builder import _caption_title

        long_caption = "word " * 80  # no periods
        result = _caption_title(long_caption, "f1")
        assert result == long_caption.strip()

    def test_figure_title_falls_back_to_id(self, tmp_path: Path) -> None:
        figures_dir = tmp_path / "figures"
        figures_dir.mkdir()
        (figures_dir / "ehad195-f1.md").write_text("Figure description.")

        body = "<h2>Results</h2>\n[ehad195-f1]"
        nodes = build_hierarchy(body, tmp_path)
        fig_node = [n for n in nodes.values() if n["type"] == "figure"][0]
        assert fig_node["title"] == "ehad195-f1"

    def test_figure_nested_in_section(self, tmp_path: Path) -> None:
        figures_dir = tmp_path / "figures"
        figures_dir.mkdir()
        (figures_dir / "ehad195-f1.md").write_text("Figure content.")

        body = "<h2>Results</h2>\n[ehad195-f1]"
        nodes = build_hierarchy(body, tmp_path)
        section = [n for n in nodes.values() if n["type"] == "section"][0]
        fig = [n for n in nodes.values() if n["type"] == "figure"][0]
        assert fig["parent_id"] == section["id"]
        assert fig["id"] in section["children"]

    def test_figure_no_markdown(self, tmp_path: Path) -> None:
        figures_dir = tmp_path / "figures"
        figures_dir.mkdir()
        (figures_dir / "ehad195-f1.txt").write_text("Caption only.")

        body = "<h2>Results</h2>\n[ehad195-f1]"
        nodes = build_hierarchy(body, tmp_path)
        fig_node = [n for n in nodes.values() if n["type"] == "figure"][0]
        assert fig_node["content"]["markdown"] == ""
        assert fig_node["content"]["caption"] == "Caption only."


class TestNodeEmbeddingText:
    def test_figure_embedding_text_includes_content(self, tmp_path: Path) -> None:
        figures_dir = tmp_path / "figures"
        figures_dir.mkdir()
        (figures_dir / "ehad195-f1.md").write_text("Mermaid graph description.")
        (figures_dir / "ehad195-f1.txt").write_text("Patient management caption.")

        body = "<h2>Results</h2>\n[ehad195-f1]"
        nodes = build_hierarchy(body, tmp_path)
        compute_paths(nodes)

        fig_node = [n for n in nodes.values() if n["type"] == "figure"][0]
        text = build_node_embedding_text(fig_node)
        assert "Patient management caption" in text
        assert "Mermaid graph description" in text


class TestEmbedNodes:
    def _nodes(self) -> dict[str, Any]:
        return {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Intro",
                "content": {"text": "Hello world."},
                "children": [],
            },
            "sec_002": {
                "id": "sec_002",
                "type": "section",
                "title": "More",
                "content": {"text": "Hello again."},
                "children": [],
            },
        }

    def test_returns_computed_vectors(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import asyncio

        import guideatlas.pipeline.graph_builder as gb

        nodes = self._nodes()

        async def fake_embed(client: Any, text: str) -> list[float]:
            return [0.1, 0.2]

        monkeypatch.setattr(gb, "async_embed_with_retry", fake_embed)

        vectors = asyncio.run(_embed_nodes(nodes, object()))
        assert vectors == {"sec_001": [0.1, 0.2], "sec_002": [0.1, 0.2]}
        assert all("embedding" not in node for node in nodes.values())

    def test_failed_embed_omitted_from_result(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import asyncio

        import guideatlas.pipeline.graph_builder as gb

        nodes = self._nodes()

        async def fake_embed(client: Any, text: str) -> list[float] | None:
            return [0.1] if "world" in text else None

        monkeypatch.setattr(gb, "async_embed_with_retry", fake_embed)

        vectors = asyncio.run(_embed_nodes(nodes, object()))
        assert vectors == {"sec_001": [0.1]}

    def test_skip_ids_are_not_embedded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import asyncio

        import guideatlas.pipeline.graph_builder as gb

        nodes = self._nodes()
        calls: list[str] = []

        async def fake_embed(client: Any, text: str) -> list[float]:
            calls.append(text)
            return [0.1]

        monkeypatch.setattr(gb, "async_embed_with_retry", fake_embed)

        vectors = asyncio.run(
            _embed_nodes(nodes, object(), skip={"sec_001"})
        )
        assert vectors == {"sec_002": [0.1]}
        assert len(calls) == 1

    def test_write_output_has_no_search_index(self, tmp_path: Path) -> None:
        nodes = {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Intro",
                "parent_id": None,
                "content": {"text": ""},
                "children": [],
            }
        }
        out = write_output("ep1", nodes, tmp_path)
        data = json.loads(out.read_text(encoding="utf-8"))
        assert "search_index" not in data
        assert set(data.keys()) == {"metadata", "nodes", "toc"}


class TestWriteOutputFigures:
    def test_metadata_includes_figure_count(self, tmp_path: Path) -> None:

        figures_dir = tmp_path / "figures"
        figures_dir.mkdir()
        (figures_dir / "ehad195-f1.md").write_text("Figure 1 content.")
        (figures_dir / "ehad195-f1.txt").write_text("Figure 1 caption.")

        body = "<h2>Results</h2>\n[ehad195-f1]"
        nodes = build_hierarchy(body, tmp_path)
        compute_paths(nodes)
        compute_siblings(nodes)

        toc = build_toc_tree(nodes)

        output = {
            "metadata": {
                "source": "test_ep",
                "generated_at": "2024-01-01T00:00:00+00:00",
                "total_nodes": len(nodes),
                "sections": sum(1 for n in nodes.values() if n["type"] == "section"),
                "tables": sum(1 for n in nodes.values() if n["type"] == "table"),
                "figures": sum(1 for n in nodes.values() if n["type"] == "figure"),
            },
            "nodes": nodes,
            "toc": toc,
        }

        assert output["metadata"]["figures"] == 1
        assert output["metadata"]["total_nodes"] == 2


class TestWalkPathsFigures:
    def test_figure_level_assigned(self, tmp_path: Path) -> None:
        figures_dir = tmp_path / "figures"
        figures_dir.mkdir()
        (figures_dir / "ehad195-f1.md").write_text("Figure content.")

        body = "<h2>Results</h2>\n[ehad195-f1]"
        nodes = build_hierarchy(body, tmp_path)
        compute_paths(nodes)

        fig = [n for n in nodes.values() if n["type"] == "figure"][0]
        assert fig["level"] == 2


class TestWriteOutputTitle:
    def test_metadata_includes_title_when_provided(self, tmp_path: Path) -> None:
        nodes = {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Intro",
                "parent_id": None,
                "content": {"text": ""},
                "children": [],
            }
        }
        out = write_output("ep1", nodes, tmp_path, title="2021 HF Guidelines")
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["metadata"]["title"] == "2021 HF Guidelines"
        assert data["metadata"]["source"] == "ep1"

    def test_metadata_omits_title_when_none(self, tmp_path: Path) -> None:
        nodes = {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Intro",
                "parent_id": None,
                "content": {"text": ""},
                "children": [],
            }
        }
        out = write_output("ep1", nodes, tmp_path, title=None)
        data = json.loads(out.read_text(encoding="utf-8"))
        assert "title" not in data["metadata"]


class TestLoadEpisodeMeta:
    def test_returns_none_when_missing(self, tmp_path: Path) -> None:
        assert load_episode_meta(tmp_path) is None

    def test_returns_dict(self, tmp_path: Path) -> None:
        meta = {"title": "T", "doi": "10.1093/eurheartj/eha1", "year": 2021}
        (tmp_path / "meta.json").write_text(
            json.dumps(meta), encoding="utf-8"
        )
        assert load_episode_meta(tmp_path) == meta

    def test_returns_none_on_invalid_json(self, tmp_path: Path) -> None:
        (tmp_path / "meta.json").write_text("{not json", encoding="utf-8")
        assert load_episode_meta(tmp_path) is None

    def test_returns_none_on_non_dict(self, tmp_path: Path) -> None:
        (tmp_path / "meta.json").write_text("[1, 2]", encoding="utf-8")
        assert load_episode_meta(tmp_path) is None


class TestWriteOutputMeta:
    def _nodes(self) -> dict[str, Any]:
        return {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Intro",
                "parent_id": None,
                "content": {"text": ""},
                "children": [],
            }
        }

    def test_metadata_includes_meta_fields(self, tmp_path: Path) -> None:
        meta = {
            "title": "2021 HF Guidelines",
            "doi": "10.1093/eurheartj/ehab368",
            "published_online": "2021-08-27",
            "published_print": "2021/09/21",
            "year": 2021,
        }
        out = write_output(
            "ep1", self._nodes(), tmp_path, title="2021 HF Guidelines",
            meta=meta,
        )
        data = json.loads(out.read_text(encoding="utf-8"))
        m = data["metadata"]
        assert m["title"] == "2021 HF Guidelines"
        assert m["doi"] == "10.1093/eurheartj/ehab368"
        assert m["published_online"] == "2021-08-27"
        assert m["published_print"] == "2021/09/21"
        assert m["year"] == 2021

    def test_metadata_omits_missing_meta_fields(self, tmp_path: Path) -> None:
        out = write_output(
            "ep1", self._nodes(), tmp_path, meta={"year": 2021}
        )
        data = json.loads(out.read_text(encoding="utf-8"))
        m = data["metadata"]
        assert m["year"] == 2021
        for key in ("doi", "published_online", "published_print"):
            assert key not in m

    def test_meta_none_omits_keys(self, tmp_path: Path) -> None:
        out = write_output("ep1", self._nodes(), tmp_path, meta=None)
        data = json.loads(out.read_text(encoding="utf-8"))
        m = data["metadata"]
        for key in ("doi", "published_online", "published_print", "year"):
            assert key not in m


class TestProcessEpisodeMeta:
    def _write_episode(
        self, base: Path, title: str = "2021 ESC HF Guidelines",
        meta: dict[str, Any] | None = None,
    ) -> Path:
        ep = base / "ehab368"
        ep.mkdir(parents=True)
        (ep / "body.txt").write_text(
            f"<h1>{title}</h1>\n<h2>Intro</h2>\nSome text.",
            encoding="utf-8",
        )
        if meta is not None:
            (ep / "meta.json").write_text(
                json.dumps(meta), encoding="utf-8"
            )
        return ep

    def test_title_from_meta_json(self, tmp_path: Path) -> None:
        ep = self._write_episode(
            tmp_path,
            meta={
                "title": "Meta Title",
                "doi": "10.1093/eurheartj/ehab368",
                "published_online": "2021-08-27",
                "published_print": "2021/09/21",
                "year": 2021,
            },
        )
        out = process_episode(ep, tmp_path / "graphs")
        data = json.loads(out.read_text(encoding="utf-8"))
        m = data["metadata"]
        assert m["title"] == "Meta Title"
        assert m["doi"] == "10.1093/eurheartj/ehab368"
        assert m["published_online"] == "2021-08-27"
        assert m["published_print"] == "2021/09/21"
        assert m["year"] == 2021

    def test_title_falls_back_to_h1(self, tmp_path: Path) -> None:
        ep = self._write_episode(tmp_path)
        out = process_episode(ep, tmp_path / "graphs")
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["metadata"]["title"] == "2021 ESC HF Guidelines"
        for key in ("doi", "published_online", "published_print", "year"):
            assert key not in data["metadata"]

    def test_invalid_meta_json_falls_back_to_h1(self, tmp_path: Path) -> None:
        ep = self._write_episode(tmp_path)
        (ep / "meta.json").write_text("{not json", encoding="utf-8")
        out = process_episode(ep, tmp_path / "graphs")
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["metadata"]["title"] == "2021 ESC HF Guidelines"


class TestEmbeddingSidecarIo:
    def test_sidecar_path_derived_from_graph(self, tmp_path: Path) -> None:
        path = tmp_path / "ehab368_node_graph.json"
        assert embedding_sidecar_path(path) == tmp_path / "ehab368_node_graph_embeddings.json"

    def test_loads_vectors_by_node_id(self, tmp_path: Path) -> None:
        path = tmp_path / "ep_embeddings.json"
        path.write_text(
            json.dumps({"a": [1.0], "b": 5}), encoding="utf-8"
        )
        assert load_embedding_sidecar(path) == {"a": [1.0]}

    def test_missing_file_returns_empty(self, tmp_path: Path) -> None:
        assert load_embedding_sidecar(tmp_path / "nope.json") == {}

    def test_invalid_json_returns_empty(self, tmp_path: Path) -> None:
        path = tmp_path / "ep_embeddings.json"
        path.write_text("{not json", encoding="utf-8")
        assert load_embedding_sidecar(path) == {}

    def test_non_dict_returns_empty(self, tmp_path: Path) -> None:
        path = tmp_path / "ep_embeddings.json"
        path.write_text("[1, 2]", encoding="utf-8")
        assert load_embedding_sidecar(path) == {}


class TestWriteOutputEmbeddings:
    def _nodes(self) -> dict[str, Any]:
        return {
            "sec_001": {
                "id": "sec_001",
                "type": "section",
                "title": "Intro",
                "parent_id": None,
                "content": {"text": ""},
                "children": [],
            }
        }

    def test_graph_file_never_contains_vectors(self, tmp_path: Path) -> None:
        out = write_output(
            "ep1", self._nodes(), tmp_path,
            existing_embeddings={"sec_001": [1.0, 2.0]},
        )
        data = json.loads(out.read_text(encoding="utf-8"))
        assert "embedding" not in data["nodes"]["sec_001"]
        sidecar = embedding_sidecar_path(out)
        assert json.loads(sidecar.read_text(encoding="utf-8")) == {
            "sec_001": [1.0, 2.0]
        }

    def test_no_vectors_writes_no_sidecar(self, tmp_path: Path) -> None:
        out = write_output("ep1", self._nodes(), tmp_path)
        assert not embedding_sidecar_path(out).exists()

    def test_stale_sidecar_removed(self, tmp_path: Path) -> None:
        # Simulate a previous embedded build whose nodes no longer match.
        first = write_output(
            "ep1", self._nodes(), tmp_path,
            existing_embeddings={"sec_001": [1.0]},
        )
        sidecar = embedding_sidecar_path(first)
        assert sidecar.exists()

        write_output("ep1", self._nodes(), tmp_path)
        assert not sidecar.exists()

    def test_only_live_vectors_kept(self, tmp_path: Path) -> None:
        out = write_output(
            "ep1", self._nodes(), tmp_path,
            existing_embeddings={"sec_001": [1.0], "ghost": [9.9]},
        )
        sidecar = embedding_sidecar_path(out)
        assert json.loads(sidecar.read_text(encoding="utf-8")) == {
            "sec_001": [1.0]
        }

    def test_embed_tops_up_missing_only(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        import guideatlas.pipeline.graph_builder as gb

        nodes = dict(self._nodes())
        nodes["sec_002"] = {
            "id": "sec_002",
            "type": "section",
            "title": "More",
            "parent_id": None,
            "content": {"text": ""},
            "children": [],
        }
        calls: list[str] = []

        async def fake_embed(client: Any, text: str) -> list[float]:
            calls.append(text)
            return [0.1, 0.2]

        monkeypatch.setattr(gb, "async_embed_with_retry", fake_embed)

        out = write_output(
            "ep1", nodes, tmp_path, embed=True,
            existing_embeddings={"sec_001": [9.0]},
        )
        assert len(calls) == 1  # only sec_002
        sidecar = embedding_sidecar_path(out)
        assert json.loads(sidecar.read_text(encoding="utf-8")) == {
            "sec_001": [9.0],
            "sec_002": [0.1, 0.2],
        }


class TestEmbeddingCarryOver:
    def _episode(self, base: Path) -> Path:
        ep = base / "ep1"
        ep.mkdir(parents=True)
        (ep / "body.txt").write_text(
            "<h1>T</h1>\n<h2>S</h2>\nParagraph one.\n\nParagraph two.",
            encoding="utf-8",
        )
        return ep

    def _graph_nodes(self, out_path: Path) -> dict[str, Any]:
        return json.loads(out_path.read_text(encoding="utf-8"))["nodes"]

    def _write_sidecar(self, out_path: Path, vectors: dict[str, list[float]]) -> Path:
        sidecar = embedding_sidecar_path(out_path)
        sidecar.write_text(json.dumps(vectors), encoding="utf-8")
        return sidecar

    def _sidecar_vectors(self, out_path: Path) -> dict[str, list[float]]:
        sidecar = embedding_sidecar_path(out_path)
        if not sidecar.exists():
            return {}
        return json.loads(sidecar.read_text(encoding="utf-8"))

    def test_rebuild_carries_over_embeddings(self, tmp_path: Path) -> None:
        ep = self._episode(tmp_path)
        out = process_episode(ep, tmp_path / "graphs")
        self._write_sidecar(out, {"sec_001_s": [9.0, 9.0]})

        out2 = process_episode(ep, tmp_path / "graphs")
        nodes2 = self._graph_nodes(out2)
        assert all("embedding" not in n for n in nodes2.values())
        assert self._sidecar_vectors(out2) == {"sec_001_s": [9.0, 9.0]}

    def test_embed_tops_up_missing_only(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import guideatlas.pipeline.graph_builder as gb

        ep = self._episode(tmp_path)
        out = process_episode(ep, tmp_path / "graphs")
        self._write_sidecar(out, {"sec_001_s": [9.0, 9.0]})

        calls: list[str] = []

        async def fake_embed(client: Any, text: str) -> list[float]:
            calls.append(text)
            return [0.1, 0.2]

        monkeypatch.setattr(gb, "async_embed_with_retry", fake_embed)

        def cid(seq: int, text: str) -> str:
            import hashlib

            return f"chk_001_{seq:02d}_{hashlib.sha1(text.encode('utf-8')).hexdigest()[:8]}"

        out2 = process_episode(ep, tmp_path / "graphs", embed=True)
        assert len(calls) == 2  # only the nodes without embeddings
        assert self._sidecar_vectors(out2) == {
            "sec_001_s": [9.0, 9.0],
            cid(1, "Paragraph one."): [0.1, 0.2],
            cid(2, "Paragraph two."): [0.1, 0.2],
        }

    def test_overwrite_recomputes_all(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import guideatlas.pipeline.graph_builder as gb

        ep = self._episode(tmp_path)
        out = process_episode(ep, tmp_path / "graphs")
        node_ids = list(self._graph_nodes(out))
        self._write_sidecar(out, {nid: [9.0, 9.0] for nid in node_ids})

        calls: list[str] = []

        async def fake_embed(client: Any, text: str) -> list[float]:
            calls.append(text)
            return [0.5, 0.5]

        monkeypatch.setattr(gb, "async_embed_with_retry", fake_embed)

        out2 = process_episode(ep, tmp_path / "graphs", embed=True, overwrite=True)
        assert len(calls) == 3  # section + 2 chunks, none carried over
        assert self._sidecar_vectors(out2) == {
            nid: [0.5, 0.5] for nid in node_ids
        }

    def test_embed_all_fresh_when_no_prior_graph(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import guideatlas.pipeline.graph_builder as gb

        ep = self._episode(tmp_path)
        calls: list[str] = []

        async def fake_embed(client: Any, text: str) -> list[float]:
            calls.append(text)
            return [0.1]

        monkeypatch.setattr(gb, "async_embed_with_retry", fake_embed)

        out = process_episode(ep, tmp_path / "graphs", embed=True)
        assert len(calls) == 3  # section + 2 chunks
        assert set(self._sidecar_vectors(out)) == set(self._graph_nodes(out))

    def test_unmatched_sidecar_dropped_on_rebuild(self, tmp_path: Path) -> None:
        ep = self._episode(tmp_path)
        out = process_episode(ep, tmp_path / "graphs")
        self._write_sidecar(out, {"ghost": [1.0]})

        out2 = process_episode(ep, tmp_path / "graphs")
        assert not embedding_sidecar_path(out2).exists()

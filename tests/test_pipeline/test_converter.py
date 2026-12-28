"""Tests for pipeline.converter (two-stage figure + structured table OCR)."""

import asyncio
import io
import json
import logging
from dataclasses import replace
from pathlib import Path

from PIL import Image

from guideatlas.pipeline.config import config
from guideatlas.pipeline.converter import convert_tif_to_jpg


def _patch_figure_ocr_concurrency(monkeypatch, limit: int) -> None:
    """Patch figure_ocr concurrency in pipeline.converter's config binding."""
    new_config = replace(
        config,
        conversion=replace(
            config.conversion,
            concurrency=replace(config.conversion.concurrency, figure_ocr=limit),
        ),
    )
    monkeypatch.setattr("guideatlas.pipeline.converter.config", new_config)


def _patch_table_ocr_concurrency(monkeypatch, limit: int) -> None:
    new_config = replace(
        config,
        conversion=replace(
            config.conversion,
            concurrency=replace(config.conversion.concurrency, table_ocr=limit),
        ),
    )
    monkeypatch.setattr("guideatlas.pipeline.converter.config", new_config)


# ---------------------------------------------------------------------------
# Mock helpers — match AsyncOpenAI's exact attribute names (lowercase)
# ---------------------------------------------------------------------------


def _make_mock_client(
    captured_messages: list[list[dict]] | None = None,
    responses: list[str] | None = None,
    default: str = "result",
) -> type:
    """Build a MockClient whose chat.completions.create records messages.

    Each call returns the next item of *responses*; *default* when exhausted.
    """
    if captured_messages is None:
        captured_messages = []
    if responses is None:
        responses = []
    state = {"i": 0}

    def _content():
        i = state["i"]
        state["i"] += 1
        return responses[i] if i < len(responses) else default

    class Completions:  # noqa: N801
        @staticmethod
        async def create(**kwargs):
            captured_messages.append(kwargs["messages"])
            return type(
                "Response",
                (),
                {
                    "choices": [
                        type(
                            "Choice",
                            (),
                            {
                                "message": type(
                                    "Message", (), {"content": _content()}
                                )
                            },
                        )()
                    ]
                },
            )()

    class Chat:  # noqa: N801
        completions = Completions()

    class MockClient:
        def __init__(self, **kwargs):
            pass

        chat = Chat()

        async def close(self):
            pass

    return MockClient


def _message_text(messages: list[dict]) -> str:
    content = messages[0]["content"]
    if isinstance(content, str):
        return content
    for part in content:
        if part.get("type") == "text":
            return part["text"]
    raise AssertionError("no text part in message")


def _make_jpg(path: Path) -> Path:
    img = Image.new("RGB", (10, 10), (0, 0, 255))
    img.save(path)
    return path


# ---------------------------------------------------------------------------
# TIF -> JPG
# ---------------------------------------------------------------------------


class TestConvertTifToJpg:
    def test_converts_rgba_to_jpg(self, tmp_path: Path) -> None:
        tif_path = tmp_path / "test.tif"
        img = Image.new("RGBA", (10, 10), (255, 0, 0, 255))
        img.save(tif_path)

        result = convert_tif_to_jpg(tif_path)
        assert result is True
        assert (tmp_path / "test.jpg").exists()

    def test_converts_grayscale_to_jpg(self, tmp_path: Path) -> None:
        tif_path = tmp_path / "gray.tif"
        img = Image.new("L", (10, 10), 128)
        img.save(tif_path)

        result = convert_tif_to_jpg(tif_path)
        assert result is True
        assert (tmp_path / "gray.jpg").exists()

    def test_preserves_rgb(self, tmp_path: Path) -> None:
        tif_path = tmp_path / "rgb.tif"
        img = Image.new("RGB", (10, 10), (0, 255, 0))
        img.save(tif_path)

        result = convert_tif_to_jpg(tif_path)
        assert result is True
        assert (tmp_path / "rgb.jpg").exists()

    def test_returns_false_on_bad_path(self) -> None:
        result = convert_tif_to_jpg(Path("/tmp/does-not-exist-12345.tif"))
        assert result is False


# ---------------------------------------------------------------------------
# Figure caption reading
# ---------------------------------------------------------------------------


class TestReadFigureCaption:
    def test_reads_caption_from_txt(self, tmp_path: Path) -> None:
        from guideatlas.pipeline.converter import _read_figure_caption

        jpg_path = tmp_path / "fig1.jpg"
        jpg_path.write_text("", encoding="utf-8")
        txt_path = tmp_path / "fig1.txt"
        txt_path.write_text("This is a figure caption.", encoding="utf-8")

        result = _read_figure_caption(jpg_path)
        assert result == "This is a figure caption."

    def test_returns_empty_when_no_txt(self, tmp_path: Path) -> None:
        from guideatlas.pipeline.converter import _read_figure_caption

        jpg_path = tmp_path / "fig1.jpg"
        jpg_path.write_text("", encoding="utf-8")

        result = _read_figure_caption(jpg_path)
        assert result == ""


# ---------------------------------------------------------------------------
# JSON parsing of VLM responses
# ---------------------------------------------------------------------------


class TestParseJson:
    def test_plain_json(self) -> None:
        from guideatlas.pipeline.converter import _parse_json

        assert _parse_json('{"a": 1}') == {"a": 1}

    def test_strips_code_fences(self) -> None:
        from guideatlas.pipeline.converter import _parse_json

        assert _parse_json('```json\n{"a": 1}\n```') == {"a": 1}

    def test_extracts_object_from_padding(self) -> None:
        from guideatlas.pipeline.converter import _parse_json

        assert _parse_json('Sure! {"a": 1} Hope that helps.') == {"a": 1}

    def test_invalid_raises(self) -> None:
        import pytest

        from guideatlas.pipeline.converter import _parse_json

        with pytest.raises(json.JSONDecodeError):
            _parse_json("not json at all")

    def test_repair_recovers_trailing_garbage(self, tmp_path: Path) -> None:
        from guideatlas.pipeline.converter import _parse_json

        debug = tmp_path / ".debug" / "f1_attempt1.txt"
        raw = '{"a": 1} trailing commentary'
        assert _parse_json(raw, debug_path=debug) == {"a": 1}
        assert debug.read_text(encoding="utf-8") == raw

    def test_repair_recovers_missing_comma(self, tmp_path: Path) -> None:
        from guideatlas.pipeline.converter import _parse_json

        debug = tmp_path / ".debug" / "f1_attempt1.txt"
        raw = '{"a": 1 "b": 2}'
        assert _parse_json(raw, debug_path=debug) == {"a": 1, "b": 2}
        assert debug.read_text(encoding="utf-8") == raw

    def test_repair_prose_still_raises(self, tmp_path: Path) -> None:
        import pytest

        from guideatlas.pipeline.converter import _parse_json

        debug = tmp_path / ".debug" / "f1_attempt1.txt"
        raw = "The figure shows a chart."
        with pytest.raises(json.JSONDecodeError):
            _parse_json(raw, debug_path=debug)
        # raw response is persisted for inspection either way
        assert debug.read_text(encoding="utf-8") == raw


# ---------------------------------------------------------------------------
# classify_figure
# ---------------------------------------------------------------------------


class TestClassifyFigure:
    def test_valid_classification(self, tmp_path: Path, monkeypatch) -> None:
        from guideatlas.pipeline.converter import classify_figure

        jpg = _make_jpg(tmp_path / "f1.jpg")
        captured: list[list[dict]] = []
        mock = _make_mock_client(
            captured, responses=['{"type": "chart", "summary": "A bar chart."}']
        )
        monkeypatch.setattr("guideatlas.pipeline.converter.AsyncOpenAI", mock)

        result = asyncio.run(classify_figure(mock(), jpg, caption="A chart."))
        assert result["type"] == "chart"
        assert result["summary"] == "A bar chart."
        assert "Figure caption: A chart." in _message_text(captured[0])

    def test_composite_panels_normalized(self, tmp_path: Path, monkeypatch) -> None:
        from guideatlas.pipeline.converter import classify_figure

        jpg = _make_jpg(tmp_path / "f1.jpg")
        payload = json.dumps(
            {
                "type": "COMPOSITE",
                "summary": "Two panels.",
                "panels": [
                    {"label": "A", "type": "chart"},
                    {"label": "", "type": "weird"},
                ],
            }
        )
        mock = _make_mock_client([], responses=[payload])
        monkeypatch.setattr("guideatlas.pipeline.converter.AsyncOpenAI", mock)

        result = asyncio.run(classify_figure(mock(), jpg))
        assert result["type"] == "composite"
        assert result["panels"][0] == {"label": "A", "type": "chart"}
        # invalid panel type falls back to unknown; empty label gets numbered
        assert result["panels"][1] == {"label": "2", "type": "unknown"}

    def test_invalid_json_retries_then_falls_back_unknown(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from guideatlas.pipeline.converter import classify_figure

        jpg = _make_jpg(tmp_path / "f1.jpg")
        captured: list[list[dict]] = []
        mock = _make_mock_client(captured, responses=["garbage", "still garbage"])
        monkeypatch.setattr("guideatlas.pipeline.converter.AsyncOpenAI", mock)

        result = asyncio.run(classify_figure(mock(), jpg))
        assert result["type"] == "unknown"
        # second attempt carries the nudge
        assert "not valid JSON" in _message_text(captured[1])

    def test_failed_classify_saves_debug_responses(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from guideatlas.pipeline.converter import classify_figure

        jpg = _make_jpg(tmp_path / "f1.jpg")
        mock = _make_mock_client(
            [], responses=["garbage prose", "still garbage prose"]
        )
        monkeypatch.setattr("guideatlas.pipeline.converter.AsyncOpenAI", mock)

        result = asyncio.run(classify_figure(mock(), jpg))
        assert result["type"] == "unknown"
        for attempt in (1, 2):
            debug = (
                tmp_path / ".debug"
                / f"f1_figure_classify_attempt{attempt}.txt"
            )
            assert debug.exists(), f"missing debug file for attempt {attempt}"
        assert (
            (tmp_path / ".debug" / "f1_figure_classify_attempt1.txt").read_text(
                encoding="utf-8"
            )
            == "garbage prose"
        )


# ---------------------------------------------------------------------------
# extract_figure
# ---------------------------------------------------------------------------


FREE_PAYLOAD = json.dumps(
    {
        "summary": "Steps for X.",
        "confidence": "high",
        "structure": {
            "steps": ["Start", "End"],
            "edges": ["Start -> End (Y)"],
        },
        "markdown": "1. Start\n2. End (via Y)",
    }
)


class TestExtractFigure:
    def test_valid_free_payload(self, tmp_path: Path, monkeypatch) -> None:
        from guideatlas.pipeline.converter import extract_figure

        jpg = _make_jpg(tmp_path / "f1.jpg")
        captured: list[list[dict]] = []
        mock = _make_mock_client(captured, responses=[FREE_PAYLOAD])
        monkeypatch.setattr("guideatlas.pipeline.converter.AsyncOpenAI", mock)

        payload = asyncio.run(extract_figure(mock(), jpg, caption="Cap."))
        assert payload["summary"] == "Steps for X."
        assert payload["confidence"] == "high"
        assert payload["structure"]["steps"] == ["Start", "End"]
        assert payload["markdown"] == "1. Start\n2. End (via Y)"
        assert "Figure caption: Cap." in _message_text(captured[0])

    def test_invalid_retries_with_nudge(self, tmp_path: Path, monkeypatch) -> None:
        from guideatlas.pipeline.converter import extract_figure

        jpg = _make_jpg(tmp_path / "f1.jpg")
        captured: list[list[dict]] = []
        mock = _make_mock_client(
            captured, responses=["not json", FREE_PAYLOAD]
        )
        monkeypatch.setattr("guideatlas.pipeline.converter.AsyncOpenAI", mock)

        payload = asyncio.run(extract_figure(mock(), jpg))
        assert payload["markdown"] == "1. Start\n2. End (via Y)"
        assert "not valid JSON" in _message_text(captured[1])
        assert "not valid JSON" not in _message_text(captured[0])

    def test_missing_markdown_falls_back_to_prose(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from guideatlas.pipeline.converter import extract_figure

        jpg = _make_jpg(tmp_path / "f1.jpg")
        bad = json.dumps(
            {"summary": "s", "confidence": "high", "structure": {"a": 1}}
        )
        captured: list[list[dict]] = []
        mock = _make_mock_client(
            captured, responses=[bad, bad, "A prose description."]
        )
        monkeypatch.setattr("guideatlas.pipeline.converter.AsyncOpenAI", mock)

        payload = asyncio.run(extract_figure(mock(), jpg))
        assert payload["confidence"] == "low"
        assert payload["structure"] == {"description": "A prose description."}
        assert payload["markdown"] == "A prose description."
        # 2 JSON attempts + 1 prose fallback
        assert len(captured) == 3

    def test_repaired_payload_succeeds_without_retry(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from guideatlas.pipeline.converter import extract_figure

        jpg = _make_jpg(tmp_path / "f1.jpg")
        raw = FREE_PAYLOAD + " Trailing commentary."
        captured: list[list[dict]] = []
        mock = _make_mock_client(captured, responses=[raw])
        monkeypatch.setattr("guideatlas.pipeline.converter.AsyncOpenAI", mock)

        payload = asyncio.run(extract_figure(mock(), jpg))
        assert payload["markdown"] == "1. Start\n2. End (via Y)"
        # repaired on the first attempt: no nudge retry
        assert len(captured) == 1
        debug = tmp_path / ".debug" / "f1_figure_extract_attempt1.txt"
        assert debug.read_text(encoding="utf-8") == raw


# ---------------------------------------------------------------------------
# _convert_figure (end-to-end with fake client)
# ---------------------------------------------------------------------------


class TestConvertFigure:
    def test_writes_structured_and_markdown(self, tmp_path: Path, monkeypatch) -> None:
        from guideatlas.pipeline.converter import _convert_figure

        figures = tmp_path / "ep" / "figures"
        figures.mkdir(parents=True)
        jpg = _make_jpg(figures / "ep-f1.jpg")
        (figures / "ep-f1.txt").write_text("Algorithm caption.", encoding="utf-8")

        classify = json.dumps({"type": "algorithm", "summary": "Overall."})
        captured: list[list[dict]] = []
        mock = _make_mock_client(
            captured, responses=[classify, FREE_PAYLOAD]
        )
        monkeypatch.setattr("guideatlas.pipeline.converter.AsyncOpenAI", mock)

        ok = asyncio.run(_convert_figure(mock(), jpg))
        assert ok is True

        structured = json.loads(
            (figures / "ep-f1_structured.json").read_text(encoding="utf-8")
        )
        assert structured["figure_id"] == "ep-f1"
        assert structured["type"] == "algorithm"
        assert structured["summary"] == "Steps for X."
        assert structured["confidence"] == "high"
        assert structured["structure"]["steps"] == ["Start", "End"]
        assert structured["markdown"] == "1. Start\n2. End (via Y)"

        md = (figures / "ep-f1.md").read_text(encoding="utf-8")
        assert md == "1. Start\n2. End (via Y)"  # verbatim from envelope

    def test_composite_single_call_with_panel_labels(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from guideatlas.pipeline.converter import _convert_figure

        figures = tmp_path / "ep" / "figures"
        figures.mkdir(parents=True)
        jpg = _make_jpg(figures / "ep-f2.jpg")

        classify = json.dumps(
            {
                "type": "composite",
                "summary": "A and B.",
                "panels": [
                    {"label": "A", "type": "chart"},
                    {"label": "B", "type": "photo"},
                ],
            }
        )
        captured: list[list[dict]] = []
        mock = _make_mock_client(captured, responses=[classify, FREE_PAYLOAD])
        monkeypatch.setattr("guideatlas.pipeline.converter.AsyncOpenAI", mock)

        ok = asyncio.run(_convert_figure(mock(), jpg))
        assert ok is True

        structured = json.loads(
            (figures / "ep-f2_structured.json").read_text(encoding="utf-8")
        )
        assert structured["type"] == "composite"
        assert structured["panels"] == [
            {"label": "A", "type": "chart"},
            {"label": "B", "type": "photo"},
        ]
        assert structured["markdown"] == "1. Start\n2. End (via Y)"
        # one classify call + one free extract call (no per-panel calls)
        assert len(captured) == 2


class TestConvertFigureRobustness:
    def test_hard_vlm_error_returns_false_without_outputs(
        self, tmp_path: Path
    ) -> None:
        from guideatlas.pipeline.converter import _convert_figure

        class ErrorCompletions:  # noqa: N801
            @staticmethod
            async def create(**kwargs):
                raise RuntimeError("502 Bad Gateway")

        class Chat:  # noqa: N801
            completions = ErrorCompletions()

        class BadClient:
            chat = Chat()

            async def close(self) -> None:
                pass

        figures = tmp_path / "ep" / "figures"
        figures.mkdir(parents=True)
        jpg = _make_jpg(figures / "ep-f9.jpg")

        ok = asyncio.run(_convert_figure(BadClient(), jpg))
        assert ok is False
        assert not (figures / "ep-f9_structured.json").exists()
        assert not (figures / "ep-f9.md").exists()


# ---------------------------------------------------------------------------
# ocr_figures — orchestration
# ---------------------------------------------------------------------------


class TestOcrFigures:
    def test_reads_figure_captions(self, tmp_path: Path, monkeypatch) -> None:
        from guideatlas.pipeline.converter import ocr_figures

        figures = tmp_path / "ep" / "figures"
        figures.mkdir(parents=True)
        _make_jpg(figures / "ep-f1.jpg")
        (figures / "ep-f1.txt").write_text("Caption for fig1.", encoding="utf-8")

        classify = json.dumps({"type": "photo", "summary": "s"})
        captured: list[list[dict]] = []
        mock = _make_mock_client(captured, responses=[classify, FREE_PAYLOAD])
        monkeypatch.setattr("guideatlas.pipeline.converter.AsyncOpenAI", mock)
        monkeypatch.setattr("guideatlas.pipeline.converter.DATA_DIR", tmp_path)

        asyncio.run(ocr_figures(data_dir=tmp_path, overwrite=True))

        assert "Figure caption: Caption for fig1." in _message_text(captured[0])
        assert (figures / "ep-f1_structured.json").exists()
        assert (figures / "ep-f1.md").exists()
        envelope = json.loads(
            (figures / "ep-f1_structured.json").read_text(encoding="utf-8")
        )
        assert envelope["markdown"] == "1. Start\n2. End (via Y)"

    def test_skips_when_structured_and_md_exist(self, tmp_path: Path, monkeypatch) -> None:
        from guideatlas.pipeline.converter import ocr_figures

        figures = tmp_path / "ep" / "figures"
        figures.mkdir(parents=True)
        _make_jpg(figures / "ep-f1.jpg")
        (figures / "ep-f1_structured.json").write_text(
            '{"figure_id": "ep-f1", "type": "photo", "summary": "s", '
            '"confidence": "low", "structure": {"description": "d"}, '
            '"markdown": "d"}',
            encoding="utf-8",
        )
        (figures / "ep-f1.md").write_text("d", encoding="utf-8")

        captured: list[list[dict]] = []
        mock = _make_mock_client(captured)
        monkeypatch.setattr("guideatlas.pipeline.converter.AsyncOpenAI", mock)

        log_capture = io.StringIO()
        handler = logging.StreamHandler(log_capture)
        handler.setLevel(logging.INFO)
        logger = logging.getLogger("guideatlas.pipeline.converter")
        logger.setLevel(logging.INFO)
        logger.addHandler(handler)
        try:
            asyncio.run(ocr_figures(data_dir=tmp_path, overwrite=False))
        finally:
            logger.removeHandler(handler)

        assert "SKIP" in log_capture.getvalue()
        assert captured == []

    def test_rerenders_md_without_vlm(self, tmp_path: Path, monkeypatch) -> None:
        from guideatlas.pipeline.converter import ocr_figures

        figures = tmp_path / "ep" / "figures"
        figures.mkdir(parents=True)
        _make_jpg(figures / "ep-f1.jpg")
        envelope = {
            "figure_id": "ep-f1",
            "type": "chart",
            "summary": "s",
            "confidence": "high",
            "structure": {"values": ["1", "2"]},
            "markdown": "Chart: 1, 2",
        }
        (figures / "ep-f1_structured.json").write_text(
            json.dumps(envelope), encoding="utf-8"
        )

        captured: list[list[dict]] = []
        mock = _make_mock_client(captured)
        monkeypatch.setattr("guideatlas.pipeline.converter.AsyncOpenAI", mock)

        asyncio.run(ocr_figures(data_dir=tmp_path, overwrite=False))

        md = (figures / "ep-f1.md").read_text(encoding="utf-8")
        assert md == "Chart: 1, 2"  # re-rendered from the envelope
        assert captured == []

    def test_reconverts_legacy_envelope_without_markdown(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from guideatlas.pipeline.converter import ocr_figures

        figures = tmp_path / "ep" / "figures"
        figures.mkdir(parents=True)
        _make_jpg(figures / "ep-f1.jpg")
        legacy = {
            "figure_id": "ep-f1",
            "type": "algorithm",
            "summary": "s",
            "confidence": "high",
            "structure": {
                "nodes": [{"id": "n1", "label": "Start"}],
                "edges": [],
            },
        }
        (figures / "ep-f1_structured.json").write_text(
            json.dumps(legacy), encoding="utf-8"
        )

        classify = json.dumps({"type": "algorithm", "summary": "s"})
        captured: list[list[dict]] = []
        mock = _make_mock_client(
            captured, responses=[classify, FREE_PAYLOAD]
        )
        monkeypatch.setattr("guideatlas.pipeline.converter.AsyncOpenAI", mock)

        asyncio.run(ocr_figures(data_dir=tmp_path, overwrite=False))

        assert len(captured) == 2  # VLM was re-run
        envelope = json.loads(
            (figures / "ep-f1_structured.json").read_text(encoding="utf-8")
        )
        assert envelope["markdown"] == "1. Start\n2. End (via Y)"
        assert (figures / "ep-f1.md").exists()

    def test_uses_figure_semaphore_limit(self, tmp_path: Path, monkeypatch) -> None:
        from guideatlas.pipeline.converter import ocr_figures

        figures = tmp_path / "ep" / "figures"
        figures.mkdir(parents=True)
        _make_jpg(figures / "ep-f1.jpg")

        mock = _make_mock_client()
        monkeypatch.setattr("guideatlas.pipeline.converter.AsyncOpenAI", mock)

        _patch_figure_ocr_concurrency(monkeypatch, 3)
        log_capture = io.StringIO()
        handler = logging.StreamHandler(log_capture)
        handler.setLevel(logging.INFO)
        logger = logging.getLogger("guideatlas.pipeline.converter")
        logger.setLevel(logging.INFO)
        logger.addHandler(handler)
        try:
            asyncio.run(ocr_figures(data_dir=tmp_path, overwrite=True))
        finally:
            logger.removeHandler(handler)

        assert "Figure OCR concurrency: 3" in log_capture.getvalue()

    def test_no_figure_files(self, tmp_path: Path, monkeypatch) -> None:
        from guideatlas.pipeline.converter import ocr_figures

        log_capture = io.StringIO()
        handler = logging.StreamHandler(log_capture)
        handler.setLevel(logging.WARNING)
        logger = logging.getLogger("guideatlas.pipeline.converter")
        logger.setLevel(logging.WARNING)
        logger.addHandler(handler)
        try:
            asyncio.run(ocr_figures(data_dir=tmp_path, overwrite=True))
        finally:
            logger.removeHandler(handler)

        assert "No .jpg files found for figures" in log_capture.getvalue()


# ---------------------------------------------------------------------------
# ocr_tables — graphic tables
# ---------------------------------------------------------------------------

TABLE_PAYLOAD = json.dumps(
    {
        "summary": "Risk factors table.",
        "confidence": "high",
        "headers": ["Factor", "Strategy"],
        "rows": [
            ["Sedentary habit", "Physical activity"],
            ["Smoking", "Cessation"],
        ],
        "footnotes": ["CAD = coronary artery disease."],
    }
)


class TestOcrTables:
    def test_writes_structured_and_markdown(self, tmp_path: Path, monkeypatch) -> None:
        from guideatlas.pipeline.converter import ocr_tables

        tables = tmp_path / "ep" / "tables"
        tables.mkdir(parents=True)
        _make_jpg(tables / "ep-T1.jpg")

        captured: list[list[dict]] = []
        mock = _make_mock_client(captured, responses=[TABLE_PAYLOAD])
        monkeypatch.setattr("guideatlas.pipeline.converter.AsyncOpenAI", mock)

        asyncio.run(ocr_tables(data_dir=tmp_path, overwrite=True))

        structured = json.loads(
            (tables / "ep-T1_structured.json").read_text(encoding="utf-8")
        )
        assert structured["table_id"] == "ep-T1"
        assert structured["structure"]["headers"] == ["Factor", "Strategy"]

        md = (tables / "ep-T1.md").read_text(encoding="utf-8")
        assert md.startswith("| Factor | Strategy |")
        assert "| Sedentary habit | Physical activity |" in md
        assert "CAD = coronary artery disease." in md
        # no title heading in the rendered markdown
        assert "## " not in md

    def test_context_included_in_prompt(self, tmp_path: Path, monkeypatch) -> None:
        from guideatlas.pipeline.converter import ocr_tables

        tables = tmp_path / "ep" / "tables"
        tables.mkdir(parents=True)
        _make_jpg(tables / "ep-T1.jpg")
        (tables / "ep-T1_extra.json").write_text(
            json.dumps({"title_content": "My title", "footer_content": "My footer"}),
            encoding="utf-8",
        )

        captured: list[list[dict]] = []
        mock = _make_mock_client(captured, responses=[TABLE_PAYLOAD])
        monkeypatch.setattr("guideatlas.pipeline.converter.AsyncOpenAI", mock)

        asyncio.run(ocr_tables(data_dir=tmp_path, overwrite=True))

        text = _message_text(captured[0])
        assert "Title: My title" in text
        assert "Footer: My footer" in text

    def test_invalid_fails_without_outputs(self, tmp_path: Path, monkeypatch) -> None:
        from guideatlas.pipeline.converter import ocr_tables

        tables = tmp_path / "ep" / "tables"
        tables.mkdir(parents=True)
        _make_jpg(tables / "ep-T1.jpg")

        mock = _make_mock_client([], responses=["garbage", "still garbage"])
        monkeypatch.setattr("guideatlas.pipeline.converter.AsyncOpenAI", mock)

        asyncio.run(ocr_tables(data_dir=tmp_path, overwrite=True))

        assert not (tables / "ep-T1_structured.json").exists()
        assert not (tables / "ep-T1.md").exists()

    def test_repaired_payload_saves_debug(self, tmp_path: Path, monkeypatch) -> None:
        from guideatlas.pipeline.converter import ocr_tables

        tables = tmp_path / "ep" / "tables"
        tables.mkdir(parents=True)
        _make_jpg(tables / "ep-T1.jpg")
        raw = TABLE_PAYLOAD + " extra"

        mock = _make_mock_client([], responses=[raw])
        monkeypatch.setattr("guideatlas.pipeline.converter.AsyncOpenAI", mock)

        asyncio.run(ocr_tables(data_dir=tmp_path, overwrite=True))

        assert (tables / "ep-T1.md").exists()  # repaired, conversion succeeded
        debug = tables / ".debug" / "ep-T1_table_ocr_attempt1.txt"
        assert debug.read_text(encoding="utf-8") == raw

    def test_skips_when_structured_and_md_exist(self, tmp_path: Path, monkeypatch) -> None:
        from guideatlas.pipeline.converter import ocr_tables

        tables = tmp_path / "ep" / "tables"
        tables.mkdir(parents=True)
        _make_jpg(tables / "ep-T1.jpg")
        (tables / "ep-T1_structured.json").write_text(
            json.dumps(
                {
                    "table_id": "ep-T1",
                    "summary": "s",
                    "confidence": "high",
                    "structure": {
                        "headers": ["A"],
                        "rows": [["1"]],
                        "footnotes": [],
                    },
                }
            ),
            encoding="utf-8",
        )
        (tables / "ep-T1.md").write_text("| A |\n| :--- |\n| 1 |", encoding="utf-8")

        captured: list[list[dict]] = []
        mock = _make_mock_client(captured)
        monkeypatch.setattr("guideatlas.pipeline.converter.AsyncOpenAI", mock)

        log_capture = io.StringIO()
        handler = logging.StreamHandler(log_capture)
        handler.setLevel(logging.INFO)
        logger = logging.getLogger("guideatlas.pipeline.converter")
        logger.setLevel(logging.INFO)
        logger.addHandler(handler)
        try:
            asyncio.run(ocr_tables(data_dir=tmp_path, overwrite=False))
        finally:
            logger.removeHandler(handler)

        assert "SKIP" in log_capture.getvalue()
        assert captured == []

    def test_no_table_files(self, tmp_path: Path, monkeypatch) -> None:
        from guideatlas.pipeline.converter import ocr_tables

        log_capture = io.StringIO()
        handler = logging.StreamHandler(log_capture)
        handler.setLevel(logging.WARNING)
        logger = logging.getLogger("guideatlas.pipeline.converter")
        logger.setLevel(logging.WARNING)
        logger.addHandler(handler)
        try:
            asyncio.run(ocr_tables(data_dir=tmp_path, overwrite=True))
        finally:
            logger.removeHandler(handler)

        assert "No .jpg files found for tables" in log_capture.getvalue()


# ---------------------------------------------------------------------------
# JSON tables -> markdown (LLM)
# ---------------------------------------------------------------------------


class TestConvertJsonToMarkdown:
    def test_writes_markdown(self, tmp_path: Path, monkeypatch) -> None:
        from guideatlas.pipeline.converter import convert_json_to_markdown

        tables = tmp_path / "ep" / "tables"
        tables.mkdir(parents=True)
        json_path = tables / "ep-T2.json"
        json_path.write_text(json.dumps({"0": ["a", "b"]}), encoding="utf-8")

        captured: list[list[dict]] = []
        mock = _make_mock_client(
            captured, responses=["| a | b |"]
        )
        monkeypatch.setattr("guideatlas.pipeline.converter.AsyncOpenAI", mock)

        asyncio.run(convert_json_to_markdown(data_dir=tmp_path, overwrite=True))

        assert (tables / "ep-T2.md").read_text(encoding="utf-8") == "| a | b |"
        # _structured.json files must not be picked up as table JSON
        assert "Table data: " in _message_text(captured[0])

    def test_excludes_structured_json(self, tmp_path: Path, monkeypatch) -> None:
        from guideatlas.pipeline.converter import convert_json_to_markdown

        tables = tmp_path / "ep" / "tables"
        tables.mkdir(parents=True)
        (tables / "ep-T1.jpg").write_text("", encoding="utf-8")
        (tables / "ep-T1_structured.json").write_text("{}", encoding="utf-8")

        log_capture = io.StringIO()
        handler = logging.StreamHandler(log_capture)
        handler.setLevel(logging.WARNING)
        logger = logging.getLogger("guideatlas.pipeline.converter")
        logger.setLevel(logging.WARNING)
        logger.addHandler(handler)
        try:
            asyncio.run(convert_json_to_markdown(data_dir=tmp_path, overwrite=True))
        finally:
            logger.removeHandler(handler)

        assert "No table JSON files found" in log_capture.getvalue()

    def test_empty_response_saved_to_debug(self, tmp_path: Path, monkeypatch) -> None:
        from guideatlas.pipeline.converter import convert_json_to_markdown

        tables = tmp_path / "ep" / "tables"
        tables.mkdir(parents=True)
        (tables / "ep-T1.json").write_text(
            json.dumps({"a": ["x"], "b": ["y"]}), encoding="utf-8"
        )

        mock = _make_mock_client([], responses=["   "])
        monkeypatch.setattr("guideatlas.pipeline.converter.AsyncOpenAI", mock)

        asyncio.run(convert_json_to_markdown(data_dir=tmp_path, overwrite=True))

        assert not (tables / "ep-T1.md").exists()
        debug = tables / ".debug" / "ep-T1_table_json_attempt1.txt"
        assert debug.read_text(encoding="utf-8") == "   "


# ---------------------------------------------------------------------------
# Episode scoping
# ---------------------------------------------------------------------------


def _figure_setup(tmp_path: Path, episodes: list[str]) -> None:
    for ep in episodes:
        d = tmp_path / ep / "figures"
        d.mkdir(parents=True)
        _make_jpg(d / f"{ep}-f1.jpg")


class TestEpisodeScoping:
    def test_ocr_figures_scoped_to_episodes(self, tmp_path: Path, monkeypatch) -> None:
        from guideatlas.pipeline.converter import ocr_figures

        _figure_setup(tmp_path, ["ep1", "ep2"])
        classify = json.dumps({"type": "photo", "summary": "s"})
        mock = _make_mock_client([], responses=[classify, FREE_PAYLOAD])
        monkeypatch.setattr("guideatlas.pipeline.converter.AsyncOpenAI", mock)

        asyncio.run(ocr_figures(data_dir=tmp_path, overwrite=True, episodes=["ep1"]))

        assert (tmp_path / "ep1/figures/ep1-f1_structured.json").exists()
        assert (tmp_path / "ep1/figures/ep1-f1.md").exists()
        # ep2 untouched
        assert not (tmp_path / "ep2/figures/ep2-f1_structured.json").exists()
        assert not (tmp_path / "ep2/figures/ep2-f1.md").exists()

    def test_ocr_figures_multiple_episodes(self, tmp_path: Path, monkeypatch) -> None:
        from guideatlas.pipeline.converter import ocr_figures

        _figure_setup(tmp_path, ["ep1", "ep2", "ep3"])
        classify = json.dumps({"type": "photo", "summary": "s"})
        responses = [classify, FREE_PAYLOAD] * 2
        mock = _make_mock_client([], responses=responses)
        monkeypatch.setattr("guideatlas.pipeline.converter.AsyncOpenAI", mock)

        asyncio.run(
            ocr_figures(data_dir=tmp_path, overwrite=True, episodes=["ep1", "ep3"])
        )

        assert (tmp_path / "ep1/figures/ep1-f1.md").exists()
        assert (tmp_path / "ep3/figures/ep3-f1.md").exists()
        assert not (tmp_path / "ep2/figures/ep2-f1.md").exists()

    def test_ocr_tables_scoped_to_episodes(self, tmp_path: Path, monkeypatch) -> None:
        from guideatlas.pipeline.converter import ocr_tables

        for ep in ("ep1", "ep2"):
            d = tmp_path / ep / "tables"
            d.mkdir(parents=True)
            _make_jpg(d / f"{ep}-T1.jpg")
        mock = _make_mock_client([], responses=[TABLE_PAYLOAD])
        monkeypatch.setattr("guideatlas.pipeline.converter.AsyncOpenAI", mock)

        asyncio.run(ocr_tables(data_dir=tmp_path, overwrite=True, episodes=["ep2"]))

        assert (tmp_path / "ep2/tables/ep2-T1.md").exists()
        assert not (tmp_path / "ep1/tables/ep1-T1.md").exists()

    def test_unknown_episode_warns_and_does_nothing(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from guideatlas.pipeline.converter import ocr_figures

        log_capture = io.StringIO()
        handler = logging.StreamHandler(log_capture)
        handler.setLevel(logging.WARNING)
        logger = logging.getLogger("guideatlas.pipeline.converter")
        logger.setLevel(logging.WARNING)
        logger.addHandler(handler)
        try:
            asyncio.run(
                ocr_figures(data_dir=tmp_path, overwrite=True, episodes=["nope"])
            )
        finally:
            logger.removeHandler(handler)

        assert "nope" in log_capture.getvalue()
        assert "No .jpg files found for figures" in log_capture.getvalue()

    def test_json_tables_scoped_to_episodes(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        from guideatlas.pipeline.converter import convert_json_to_markdown

        for ep in ("ep1", "ep2"):
            d = tmp_path / ep / "tables"
            d.mkdir(parents=True)
            (d / f"{ep}-T2.json").write_text(
                json.dumps({"0": ["a"]}), encoding="utf-8"
            )
        mock = _make_mock_client([], responses=["| a |"])
        monkeypatch.setattr("guideatlas.pipeline.converter.AsyncOpenAI", mock)

        asyncio.run(
            convert_json_to_markdown(data_dir=tmp_path, overwrite=True, episodes=["ep1"])
        )

        assert (tmp_path / "ep1/tables/ep1-T2.md").exists()
        assert not (tmp_path / "ep2/tables/ep2-T2.md").exists()

    def test_run_convert_passes_episodes_through(self, tmp_path: Path, monkeypatch) -> None:
        from guideatlas.pipeline.converter import run_convert

        _figure_setup(tmp_path, ["ep1", "ep2"])

        classify = json.dumps({"type": "photo", "summary": "s"})
        photo = json.dumps(
            {"summary": "s", "confidence": "high", "description": "d"}
        )
        mock = _make_mock_client([], responses=[classify, photo])
        monkeypatch.setattr("guideatlas.pipeline.converter.AsyncOpenAI", mock)
        monkeypatch.setattr("guideatlas.pipeline.converter.convert_all_tifs", lambda *a, **k: None)

        run_convert(data_dir=tmp_path, overwrite=True, episodes=["ep1"])

        assert (tmp_path / "ep1/figures/ep1-f1.md").exists()
        assert not (tmp_path / "ep2/figures/ep2-f1.md").exists()

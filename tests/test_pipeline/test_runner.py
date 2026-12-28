"""Tests for guideatlas.pipeline.runner CLI argument parsing."""

from guideatlas.pipeline.runner import _parse_args, _parse_episodes


class TestParseEpisodes:
    def test_none_means_all(self) -> None:
        assert _parse_episodes(None) is None

    def test_empty_means_all(self) -> None:
        assert _parse_episodes("") is None

    def test_single(self) -> None:
        assert _parse_episodes("ehab368") == ["ehab368"]

    def test_multiple_with_whitespace(self) -> None:
        assert _parse_episodes("ehab368, ehac237 ,ehad192") == [
            "ehab368",
            "ehac237",
            "ehad192",
        ]

    def test_blank_entries_dropped(self) -> None:
        assert _parse_episodes("a,,b,") == ["a", "b"]

    def test_only_separators_means_all(self) -> None:
        assert _parse_episodes(",,") is None


class TestParseArgs:
    def test_convert_episode_list(self) -> None:
        args = _parse_args(["convert", "--episode", "ehab368,ehac237"])
        assert args.stage == "convert"
        assert args.episode == "ehab368,ehac237"

    def test_convert_episode_defaults_none(self) -> None:
        args = _parse_args(["convert"])
        assert args.stage == "convert"
        assert args.episode is None

    def test_all_keeps_episode_flag(self) -> None:
        args = _parse_args(
            ["all", "--urls", "urls.txt", "--episode", "ehab368"]
        )
        assert args.stage == "all"
        assert args.episode == "ehab368"

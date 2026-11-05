"""Tests for ``_pva/cli.py``: headless argument parsing, the frozen/dev
re-entry command, and the progress-line protocol.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from _pva.cli import HeadlessArgs, headless_command, parse_headless, parse_progress_line


class TestVersion:
    def test_version_line_has_version_and_copyright(self):
        import _pva
        from _pva.cli import version_line

        line = version_line()
        assert _pva.__version__ in line
        assert "©" in line

    def test_print_version_if_requested(self, capsys):
        import _pva
        from _pva.cli import print_version_if_requested

        assert print_version_if_requested(["--version"]) is True
        out = capsys.readouterr().out
        assert _pva.__version__ in out and "©" in out
        assert print_version_if_requested(["a.pyv"]) is False
        assert capsys.readouterr().out == ""

    def test_run_main_prints_version_and_returns_zero_without_headless(
        self, monkeypatch, capsys
    ):
        import _pva
        from _pva import run

        monkeypatch.setattr("sys.argv", ["pva", "--version"])
        assert run.main() == 0
        out = capsys.readouterr().out
        assert _pva.__version__ in out and "©" in out


class TestParseHeadless:
    def test_returns_none_without_headless_flag(self):
        assert parse_headless(["some.pyv"]) is None
        assert parse_headless([]) is None
        assert parse_headless(["--screenshot", "out.png"]) is None

    def test_screenshot_form(self):
        args = parse_headless(
            ["--headless", "a.pyv", "--screenshot", "out.png", "--size", "640x360"]
        )
        assert isinstance(args, HeadlessArgs)
        assert args.session == Path("a.pyv")
        assert args.screenshot == Path("out.png")
        assert args.animate is None
        assert args.size == (640, 360)
        assert args.jobs == 0
        assert args.keep_frames is False
        assert args.frames_only is False

    def test_sonification_flag_parses_with_headless(self):
        args = parse_headless(
            ["--headless", "a.pyv", "--screenshot", "o.png", "--sonification"]
        )
        assert isinstance(args, HeadlessArgs)
        assert args.screenshot == Path("o.png")

    def test_frames_only_flag(self):
        args = parse_headless(["--headless", "a.pyv", "--animate", "--frames-only"])
        assert args.frames_only is True

    def test_animate_form_with_no_value_uses_blank_name(self):
        args = parse_headless(["--headless", "a.pyv", "--animate"])
        assert args.animate == ""
        assert args.screenshot is None

    def test_animate_form_with_name(self):
        args = parse_headless(["--headless", "a.pyv", "--animate", "orbit"])
        assert args.animate == "orbit"

    def test_animate_form_with_yaml_path(self):
        args = parse_headless(["--headless", "a.pyv", "--animate", "spec.yaml"])
        assert args.animate == "spec.yaml"

    def test_full_animate_options(self):
        args = parse_headless(
            [
                "--headless",
                "a.pyv",
                "--animate",
                "orbit",
                "--out",
                "movie.mp4",
                "--plotter",
                "7",
                "--jobs",
                "4",
                "--frames-dir",
                "frames",
                "--keep-frames",
            ]
        )
        assert args.out == Path("movie.mp4")
        assert args.plotter == 7
        assert args.jobs == 4
        assert args.frames_dir == Path("frames")
        assert args.keep_frames is True

    def test_size_none_when_not_given(self):
        args = parse_headless(["--headless", "a.pyv", "--screenshot", "out.png"])
        assert args.size is None

    def test_bad_size_exits_2(self):
        with pytest.raises(SystemExit) as exc:
            parse_headless(
                ["--headless", "a.pyv", "--screenshot", "out.png", "--size", "abc"]
            )
        assert exc.value.code == 2

    def test_bad_size_missing_height_exits_2(self):
        with pytest.raises(SystemExit) as exc:
            parse_headless(
                ["--headless", "a.pyv", "--screenshot", "out.png", "--size", "640"]
            )
        assert exc.value.code == 2

    def test_neither_screenshot_nor_animate_exits_2(self):
        with pytest.raises(SystemExit) as exc:
            parse_headless(["--headless", "a.pyv"])
        assert exc.value.code == 2

    def test_both_screenshot_and_animate_exits_2(self):
        with pytest.raises(SystemExit) as exc:
            parse_headless(
                ["--headless", "a.pyv", "--screenshot", "out.png", "--animate", "orbit"]
            )
        assert exc.value.code == 2

    def test_export_scene_form(self):
        args = parse_headless(["--headless", "a.pyv", "--export-scene", "out.gltf"])
        assert args.export_scene == Path("out.gltf")
        assert args.screenshot is None
        assert args.animate is None
        assert args.zoom == 1.0

    def test_export_scene_with_screenshot_exits_2(self):
        with pytest.raises(SystemExit) as exc:
            parse_headless(
                [
                    "--headless",
                    "a.pyv",
                    "--export-scene",
                    "out.gltf",
                    "--screenshot",
                    "out.png",
                ]
            )
        assert exc.value.code == 2

    def test_export_scene_with_animate_exits_2(self):
        with pytest.raises(SystemExit) as exc:
            parse_headless(
                ["--headless", "a.pyv", "--export-scene", "out.gltf", "--animate"]
            )
        assert exc.value.code == 2

    def test_zoom_parses(self):
        args = parse_headless(
            ["--headless", "a.pyv", "--screenshot", "out.png", "--zoom", "2.5"]
        )
        assert args.zoom == 2.5

    @pytest.mark.parametrize("value", ["0", "-1", "-0.5"])
    def test_non_positive_zoom_exits_2(self, value):
        with pytest.raises(SystemExit) as exc:
            parse_headless(
                ["--headless", "a.pyv", "--screenshot", "out.png", "--zoom", value]
            )
        assert exc.value.code == 2

    def test_new_fields_default_when_constructed_by_keyword(self):
        args = HeadlessArgs(
            session=Path("a.pyv"),
            screenshot=Path("out.png"),
            animate=None,
            out=None,
            plotter=None,
            size=None,
            jobs=0,
            frames_dir=None,
            keep_frames=False,
        )
        assert args.export_scene is None
        assert args.zoom == 1.0

    def test_missing_headless_value_exits_2(self):
        with pytest.raises(SystemExit) as exc:
            parse_headless(["--headless"])
        assert exc.value.code == 2


class TestHeadlessCommand:
    def test_dev_command_uses_module_invocation(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delattr("sys.frozen", raising=False)
        cmd = headless_command()
        assert cmd[1:] == ["-m", "_pva.run"]
        assert cmd[0]  # sys.executable, non-empty

    def test_frozen_command_is_bare_executable(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setattr("sys.frozen", True, raising=False)
        cmd = headless_command()
        assert cmd == [__import__("sys").executable]


class TestParseProgressLine:
    def test_progress_line(self):
        assert parse_progress_line("PVA_PROGRESS 3 10") == ("PVA_PROGRESS", "3", "10")

    def test_done_line(self):
        assert parse_progress_line("PVA_FRAMES /x/y-frames") == (
            "PVA_FRAMES",
            "/x/y-frames",
        )
        assert parse_progress_line("PVA_DONE /tmp/out.png") == (
            "PVA_DONE",
            "/tmp/out.png",
        )

    def test_done_line_with_spaces_in_path(self):
        assert parse_progress_line("PVA_DONE /tmp/a dir/out.png") == (
            "PVA_DONE",
            "/tmp/a dir/out.png",
        )

    def test_error_line(self):
        assert parse_progress_line("PVA_ERROR node 3: boom") == (
            "PVA_ERROR",
            "node 3: boom",
        )

    def test_jobs_line(self):
        assert parse_progress_line("PVA_JOBS 4 512 8192") == (
            "PVA_JOBS",
            "4",
            "512",
            "8192",
        )

    def test_malformed_jobs_line_is_none(self):
        assert parse_progress_line("PVA_JOBS 4 512") is None
        assert parse_progress_line("PVA_JOBS 4 512 8192 1") is None

    def test_unrecognized_prefix_is_none(self):
        assert parse_progress_line("some random stdout") is None

    def test_blank_line_is_none(self):
        assert parse_progress_line("") is None
        assert parse_progress_line("\n") is None

    def test_malformed_progress_line_is_none(self):
        assert parse_progress_line("PVA_PROGRESS 3") is None
        assert parse_progress_line("PVA_PROGRESS 3 10 20") is None

    def test_bare_prefix_with_no_space_is_none(self):
        assert parse_progress_line("PVA_DONE") is None

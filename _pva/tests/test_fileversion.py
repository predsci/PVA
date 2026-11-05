"""Tests for ``base/fileversion.py`` -- the file-format-version gate
shared by sessions (``.pyv``) and templates (``.pyvt``)."""

from __future__ import annotations

import pytest

from _pva.base import SessionError
from _pva.base.fileversion import (
    FORMAT_VERSION,
    check_file_version,
    compatible,
    parse_version,
)


class TestParseVersion:
    def test_accepts_major_minor_patch(self) -> None:
        assert parse_version("0.2.0") == (0, 2, 0)

    def test_rejects_two_component(self) -> None:
        with pytest.raises(ValueError):
            parse_version("0.2")

    def test_rejects_v_prefix(self) -> None:
        with pytest.raises(ValueError):
            parse_version("v0.2.0")

    def test_rejects_empty(self) -> None:
        with pytest.raises(ValueError):
            parse_version("")


def _same_minor_other_patch() -> str:
    """The app's major.minor with a different patch component."""
    major, minor, patch = parse_version(FORMAT_VERSION)
    return f"{major}.{minor}.{patch + 7}"


def _shifted_minor(delta: int) -> str:
    """The app's major with the minor shifted by ``delta``."""
    major, minor, _ = parse_version(FORMAT_VERSION)
    return f"{major}.{minor + delta}.0"


class TestCompatible:
    def test_same_major_minor_different_patch(self) -> None:
        assert compatible(_same_minor_other_patch()) is True

    def test_lower_minor(self) -> None:
        major, minor, _ = parse_version(FORMAT_VERSION)
        if minor == 0:
            pytest.skip("app minor is 0; no lower minor exists")
        assert compatible(_shifted_minor(-1)) is True

    def test_higher_minor(self) -> None:
        assert compatible(_shifted_minor(1)) is False

    def test_other_major(self) -> None:
        major, minor, _ = parse_version(FORMAT_VERSION)
        assert compatible(f"{major + 1}.{minor}.0") is False

    def test_unparsable(self) -> None:
        assert compatible("not-a-version") is False


class TestCheckFileVersion:
    def test_same_major_minor_other_patch_accepted(self) -> None:
        check_file_version(_same_minor_other_patch(), "src", "session file")

    def test_lower_minor_accepted(self) -> None:
        major, minor, _ = parse_version(FORMAT_VERSION)
        if minor == 0:
            pytest.skip("app minor is 0; no lower minor exists")
        check_file_version(_shifted_minor(-1), "src", "session file")
        assert compatible(_shifted_minor(-1)) is True

    def test_higher_minor_refused_with_both_versions(self) -> None:
        newer = _shifted_minor(1)
        with pytest.raises(SessionError) as excinfo:
            check_file_version(newer, "src.pyv", "session file")
        message = str(excinfo.value)
        assert newer in message
        assert FORMAT_VERSION in message
        assert compatible(newer) is False

    def test_other_major_refused(self) -> None:
        major, minor, _ = parse_version(FORMAT_VERSION)
        for other in (major + 1, major - 1):
            if other < 0:
                continue
            with pytest.raises(SessionError):
                check_file_version(f"{other}.{minor}.0", "src.pyv", "session file")

    def test_integer_refused_mentions_app_version(self) -> None:
        with pytest.raises(SessionError) as excinfo:
            check_file_version(6, "src.pyv", "session file")
        assert FORMAT_VERSION in str(excinfo.value)

    def test_none_refused(self) -> None:
        with pytest.raises(SessionError):
            check_file_version(None, "src.pyv", "session file")

    def test_bool_refused(self) -> None:
        with pytest.raises(SessionError):
            check_file_version(True, "src.pyv", "session file")

    def test_names_kind_and_source(self) -> None:
        with pytest.raises(SessionError) as excinfo:
            check_file_version(_shifted_minor(1), "my.pyvt", "template")
        message = str(excinfo.value)
        assert "template" in message
        assert "my.pyvt" in message


class TestFormatVersionGate:
    def test_gate_ignores_app_version(self, monkeypatch) -> None:
        from _pva.base import fileversion

        monkeypatch.setattr(fileversion, "APP_VERSION", "9.9.9")
        check_file_version(FORMAT_VERSION, "src.pyv", "session file")
        with pytest.raises(SessionError):
            check_file_version(_shifted_minor(1), "src.pyv", "session file")


class TestVariantSuffix:
    def test_file_version_with_letter_refused(self) -> None:
        with pytest.raises(SessionError):
            check_file_version(FORMAT_VERSION + "s", "src.pyv", "session file")

    def test_format_version_has_no_suffix(self) -> None:
        assert parse_version(FORMAT_VERSION) is not None
        assert FORMAT_VERSION[-1].isdigit()

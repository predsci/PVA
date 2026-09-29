"""Tests for ``base/fileversion.py`` -- the app-version file-format gate
shared by sessions (``.pyv``) and templates (``.pyvt``)."""

from __future__ import annotations

import pytest

from _pva.base import SessionError
from _pva.base.fileversion import (
    APP_VERSION,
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


class TestCompatible:
    def test_same_major_minor_different_patch(self) -> None:
        assert compatible("0.1.7") is True

    def test_different_minor(self) -> None:
        assert compatible("0.2.0") is False

    def test_unparsable(self) -> None:
        assert compatible("not-a-version") is False


class TestCheckFileVersion:
    def test_same_major_minor_other_patch_accepted(self) -> None:
        check_file_version("0.1.7", "src", "session file")

    def test_other_minor_refused_with_both_versions(self) -> None:
        with pytest.raises(SessionError) as excinfo:
            check_file_version("0.2.0", "src.pyv", "session file")
        message = str(excinfo.value)
        assert "0.2.0" in message
        assert APP_VERSION in message

    def test_other_minor_higher_refused_with_both_versions(self) -> None:
        with pytest.raises(SessionError) as excinfo:
            check_file_version("0.3.0", "src.pyv", "session file")
        message = str(excinfo.value)
        assert "0.3.0" in message
        assert APP_VERSION in message

    def test_other_major_refused(self) -> None:
        with pytest.raises(SessionError):
            check_file_version("1.2.0", "src.pyv", "session file")

    def test_integer_refused_mentions_app_version(self) -> None:
        with pytest.raises(SessionError) as excinfo:
            check_file_version(6, "src.pyv", "session file")
        assert APP_VERSION in str(excinfo.value)

    def test_none_refused(self) -> None:
        with pytest.raises(SessionError):
            check_file_version(None, "src.pyv", "session file")

    def test_bool_refused(self) -> None:
        with pytest.raises(SessionError):
            check_file_version(True, "src.pyv", "session file")

    def test_names_kind_and_source(self) -> None:
        with pytest.raises(SessionError) as excinfo:
            check_file_version("0.2.0", "my.pyvt", "template")
        message = str(excinfo.value)
        assert "template" in message
        assert "my.pyvt" in message

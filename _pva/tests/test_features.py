"""Tests for ``_pva.base.features``: the hidden feature switches."""

from __future__ import annotations

import sys

import pytest

from _pva.base import features
from _pva.base.features import (
    FEATURES_FILENAME,
    SONIFICATION,
    SONIFICATION_ENV,
    SONIFICATION_FLAG,
    feature_enabled,
    feature_forced,
    features_path,
    forced_reason,
    load_features,
    reset_feature_cache,
    save_feature,
    set_sonification,
    sonification_enabled,
)


@pytest.fixture(autouse=True)
def _clean_switches(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(SONIFICATION_ENV, raising=False)
    monkeypatch.setattr(sys, "argv", ["pva"])
    reset_feature_cache()
    yield
    reset_feature_cache()


class TestEnvironment:
    @pytest.mark.parametrize("value", ["1", "true", "TRUE", "On", "yes", " yes "])
    def test_truthy_values_enable(self, monkeypatch, value):
        monkeypatch.setenv(SONIFICATION_ENV, value)
        assert sonification_enabled() is True

    @pytest.mark.parametrize("value", ["", "0", "false", "off", "no", "2"])
    def test_other_values_do_not(self, monkeypatch, value):
        monkeypatch.setenv(SONIFICATION_ENV, value)
        assert sonification_enabled() is False

    def test_default_is_off(self):
        assert sonification_enabled() is False


class TestArgv:
    def test_flag_enables(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["pva", SONIFICATION_FLAG])
        assert sonification_enabled() is True

    def test_flag_read_at_first_call(self, monkeypatch):
        assert sonification_enabled() is False
        monkeypatch.setattr(sys, "argv", ["pva", SONIFICATION_FLAG])
        assert sonification_enabled() is False  # cached
        reset_feature_cache()
        assert sonification_enabled() is True


class TestEnvOverride:
    @pytest.mark.parametrize(
        ("value", "expected"), [("1", True), ("0", False), ("", None)]
    )
    def test_values(self, monkeypatch, value, expected):
        monkeypatch.setenv(SONIFICATION_ENV, value)
        assert features.env_override(SONIFICATION) is expected

    def test_unset(self):
        assert features.env_override(SONIFICATION) is None


class TestForced:
    def test_env(self, monkeypatch):
        monkeypatch.setenv(SONIFICATION_ENV, "yes")
        assert feature_forced(SONIFICATION) is True

    def test_flag(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["pva", SONIFICATION_FLAG])
        assert feature_forced(SONIFICATION) is True

    def test_neither_ignores_the_file(self):
        save_feature(SONIFICATION, True)
        assert feature_forced(SONIFICATION) is False
        assert feature_forced("unknown") is False


class TestFile:
    def test_path_under_pva_home(self, pva_home):
        assert features_path() == pva_home / "user-settings" / FEATURES_FILENAME

    def test_round_trip(self):
        path = save_feature(SONIFICATION, True)
        assert path == features_path()
        assert load_features() == {SONIFICATION: True}
        assert sonification_enabled() is True

    def test_save_merges_other_entries(self):
        save_feature("other", True)
        save_feature(SONIFICATION, False)
        assert load_features() == {"other": True, SONIFICATION: False}
        save_feature(SONIFICATION, True)
        assert load_features() == {"other": True, SONIFICATION: True}

    def test_save_leaves_no_temporary_file(self):
        path = save_feature(SONIFICATION, True)
        assert sorted(p.name for p in path.parent.iterdir()) == [FEATURES_FILENAME]

    def test_explicit_path(self, tmp_path):
        target = tmp_path / "sub" / "f.yaml"
        assert save_feature(SONIFICATION, True, target) == target
        assert load_features(target) == {SONIFICATION: True}

    def test_missing_file(self):
        assert load_features() == {}

    @pytest.mark.parametrize("text", ["[unclosed", "- a\n- b\n", "just text", ""])
    def test_malformed_file(self, text):
        path = features_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        assert load_features() == {}
        assert sonification_enabled() is False

    def test_non_bool_values_dropped(self):
        path = features_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("sonification: maybe\nother: true\n", encoding="utf-8")
        assert load_features() == {"other": True}


class TestPrecedence:
    def test_env_beats_file(self, monkeypatch):
        save_feature(SONIFICATION, False)
        monkeypatch.setenv(SONIFICATION_ENV, "1")
        assert sonification_enabled() is True

    def test_env_zero_beats_file(self, monkeypatch):
        save_feature(SONIFICATION, True)
        monkeypatch.setenv(SONIFICATION_ENV, "0")
        assert sonification_enabled() is False

    def test_env_zero_beats_flag(self, monkeypatch):
        monkeypatch.setenv(SONIFICATION_ENV, "0")
        monkeypatch.setattr(sys, "argv", ["pva", SONIFICATION_FLAG])
        assert sonification_enabled() is False

    def test_file_applies_without_env(self):
        save_feature(SONIFICATION, True)
        assert sonification_enabled() is True


class TestCache:
    def test_cached_until_reset(self):
        assert sonification_enabled() is False
        save_feature(SONIFICATION, True)
        assert sonification_enabled() is False
        reset_feature_cache()
        assert sonification_enabled() is True

    def test_one_value_per_name(self):
        assert feature_enabled("unknown") is False
        save_feature("unknown", True)
        assert feature_enabled("unknown") is False
        reset_feature_cache()
        assert feature_enabled("unknown") is True

    def test_none_is_always_on(self):
        assert feature_enabled(None) is True

    def test_cache_is_module_state(self):
        feature_enabled(SONIFICATION)
        assert SONIFICATION in features._CACHE
        reset_feature_cache()
        assert features._CACHE == {}


class TestSetSonification:
    def test_flips_in_the_same_process(self):
        assert sonification_enabled() is False
        path = set_sonification(True)
        assert path == features_path()
        assert load_features() == {SONIFICATION: True}
        assert sonification_enabled() is True
        set_sonification(False)
        assert sonification_enabled() is False


class TestForcedReason:
    def test_environment_on(self, monkeypatch):
        monkeypatch.setenv(SONIFICATION_ENV, "1")
        assert forced_reason(SONIFICATION) == f"{SONIFICATION_ENV}=1"

    def test_environment_off(self, monkeypatch):
        monkeypatch.setenv(SONIFICATION_ENV, "0")
        assert forced_reason(SONIFICATION) == f"{SONIFICATION_ENV}=0"

    def test_flag(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["pva", SONIFICATION_FLAG])
        assert forced_reason(SONIFICATION) == SONIFICATION_FLAG

    def test_environment_beats_flag(self, monkeypatch):
        monkeypatch.setenv(SONIFICATION_ENV, "0")
        monkeypatch.setattr(sys, "argv", ["pva", SONIFICATION_FLAG])
        assert forced_reason(SONIFICATION) == f"{SONIFICATION_ENV}=0"

    def test_none(self):
        save_feature(SONIFICATION, True)
        assert forced_reason(SONIFICATION) is None
        assert forced_reason("unknown") is None

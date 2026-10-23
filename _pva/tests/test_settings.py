"""Headless tests for base/settings.py.

Tests never touch the real user config: every load/save goes through an
explicit tmp path.
"""

from __future__ import annotations

import yaml
import pytest

import _pva.base.settings as settings_mod
from _pva.base import PvaError, ValidationError
from _pva.base import Settings, get_settings
from _pva.base.settings import (
    NAMESPACE_LABELS,
    SETTING_SPECS,
    SettingKind,
    SettingSpec,
    check_setting_bounds,
    load_user_settings,
)


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------


class TestDefaults:
    def test_representative_keys_present(self):
        s = Settings()
        for key in (
            "cache.threshold",
            "align.rtol",
            "render.colormap",
            "render.opacity",
            "render.dim_stale",
            "units.length",
            "units.angle",
            "tracer.n",
            "tracer.r",
            "tracer.buffer_size",
            "tracer.timeout",
            "picking.picker",
            "picking.tolerance",
        ):
            assert key in s

    def test_schema_pinned_defaults(self):
        s = Settings()
        assert s.get("align.rtol") == 1e-5

    def test_picking_defaults(self):
        # picking.* seed the ⌖ one-shot pick's options; "point" /
        # 0.025 match today's pyvista default (no pick-options plan).
        s = Settings()
        assert s.get("picking.picker") == "point"
        assert s.get("picking.tolerance") == 0.025

    def test_defaults_are_plain_data(self):
        text = yaml.safe_dump(Settings.DEFAULTS)
        assert yaml.safe_load(text) == Settings.DEFAULTS

    def test_animation_fps_removed(self):
        # The Animators node family is gone; its settings key with it.
        assert "animation.fps" not in Settings.DEFAULTS
        assert "animation.fps" not in Settings.LIVE_KEYS


# ---------------------------------------------------------------------------
# Creation-default vs live-policy split
# ---------------------------------------------------------------------------


class TestKeySplit:
    def test_key_sets_are_disjoint(self):
        assert not Settings.CREATION_KEYS & Settings.LIVE_KEYS

    def test_key_sets_partition_defaults(self):
        assert set(Settings.DEFAULTS) == Settings.CREATION_KEYS | Settings.LIVE_KEYS

    def test_schema_examples_classified(self):
        # SCHEMA § Global settings: creation defaults vs live policies.
        assert "render.colormap" in Settings.CREATION_KEYS
        assert "tracer.n" in Settings.CREATION_KEYS
        assert "cache.threshold" in Settings.LIVE_KEYS
        assert "align.rtol" in Settings.LIVE_KEYS

    def test_picking_keys_are_live(self):
        # Read at arm time (⌖ one-shot pick), not seeded into a node --
        # a live policy, not a creation default.
        assert "picking.picker" in Settings.LIVE_KEYS
        assert "picking.tolerance" in Settings.LIVE_KEYS

    def test_export_directory_setting(self):
        from _pva.base.settings import SETTING_SPECS, SettingKind

        key = "data.export_directory"
        assert key in SETTING_SPECS
        assert SETTING_SPECS[key].kind is SettingKind.DIRECTORY
        assert Settings.DEFAULTS[key] == ""
        assert key in Settings.LIVE_KEYS

    def test_tracer_timeout_is_live(self):
        # Read at build/call time (the mapfl subprocess pipe wait), not
        # seeded into a node -- a live policy, not a creation default.
        assert Settings.DEFAULTS["tracer.timeout"] == 60.0
        assert "tracer.timeout" in Settings.LIVE_KEYS
        assert "tracer.timeout" not in Settings.CREATION_KEYS


# ---------------------------------------------------------------------------
# get / set
# ---------------------------------------------------------------------------


class TestGetSet:
    def test_set_then_get(self):
        s = Settings()
        s.set("render.colormap", "plasma")
        assert s.get("render.colormap") == "plasma"

    def test_mapping_dunders(self):
        s = Settings()
        s["cache.threshold"] = 0.5
        assert s["cache.threshold"] == 0.5
        assert len(s) == len(Settings.DEFAULTS)
        assert set(iter(s)) == set(Settings.DEFAULTS)

    def test_unknown_key_get_raises(self):
        with pytest.raises(KeyError):
            Settings().get("no.such.key")

    def test_unknown_key_set_raises(self):
        with pytest.raises(KeyError):
            Settings().set("no.such.key", 1)

    def test_set_does_not_mutate_class_defaults(self):
        s = Settings()
        s.set("tracer.n", 5)
        assert Settings.DEFAULTS["tracer.n"] == 100
        assert Settings().get("tracer.n") == 100

    def test_set_bad_type_raises(self):
        # A wrong-typed value fails immediately at set() time,
        # not later as a bare ValueError deep in an evaluation pass.
        s = Settings()
        with pytest.raises(PvaError):
            s.set("cache.threshold", "fast")
        assert s.get("cache.threshold") == Settings.DEFAULTS["cache.threshold"]

    def test_set_int_widens_to_float(self):
        # An int value is accepted where a float default lives.
        s = Settings()
        s.set("cache.threshold", 1)
        assert s.get("cache.threshold") == 1

    def test_set_float_rejected_where_int_expected(self):
        s = Settings()
        with pytest.raises(PvaError):
            s.set("tracer.n", 5.5)

    def test_set_bool_rejected_everywhere(self):
        # bool is an int subclass but never widens.
        s = Settings()
        with pytest.raises(PvaError):
            s.set("tracer.n", True)

    def test_reset(self):
        s = Settings()
        s.set("tracer.n", 5)
        s.set("render.opacity", 0.5)
        s.reset("tracer.n")
        assert s.get("tracer.n") == Settings.DEFAULTS["tracer.n"]
        assert s.get("render.opacity") == 0.5
        s.reset()
        assert s.get("render.opacity") == Settings.DEFAULTS["render.opacity"]


# ---------------------------------------------------------------------------
# load / save
# ---------------------------------------------------------------------------


class TestPersistence:
    def test_save_load_round_trip(self, tmp_path):
        cfg = tmp_path / "settings.yaml"
        s = Settings(path=cfg)
        s.set("render.colormap", "magma")
        s.set("cache.threshold", 0.25)
        written = s.save()
        assert written == cfg
        assert cfg.exists()

        s2 = Settings(path=cfg).load()
        assert s2.get("render.colormap") == "magma"
        assert s2.get("cache.threshold") == 0.25
        # untouched keys keep their defaults
        assert s2.get("align.rtol") == 1e-5

    def test_explicit_path_argument_overrides(self, tmp_path):
        cfg = tmp_path / "elsewhere.yaml"
        s = Settings(path=tmp_path / "unused.yaml")
        s.set("tracer.n", 7)
        s.save(cfg)
        assert cfg.exists() and not (tmp_path / "unused.yaml").exists()
        s2 = Settings(path=tmp_path / "unused.yaml")
        s2.load(cfg)
        assert s2.get("tracer.n") == 7

    def test_save_creates_parent_dirs(self, tmp_path):
        cfg = tmp_path / "a" / "b" / "settings.yaml"
        Settings(path=cfg).save()
        assert cfg.exists()

    def test_saved_file_is_plain_yaml(self, tmp_path):
        cfg = tmp_path / "settings.yaml"
        Settings(path=cfg).save()
        data = yaml.safe_load(cfg.read_text())
        assert data == Settings.DEFAULTS

    def test_load_missing_file_is_noop(self, tmp_path):
        s = Settings(path=tmp_path / "absent.yaml").load()
        assert s.get("tracer.n") == Settings.DEFAULTS["tracer.n"]

    def test_load_empty_file_is_noop(self, tmp_path):
        cfg = tmp_path / "settings.yaml"
        cfg.write_text("")
        s = Settings(path=cfg).load()
        assert dict(s.items()) == Settings.DEFAULTS

    def test_load_ignores_unknown_keys(self, tmp_path):
        cfg = tmp_path / "settings.yaml"
        cfg.write_text(yaml.safe_dump({"tracer.n": 3, "future.key": 1}))
        s = Settings(path=cfg).load()
        assert s.get("tracer.n") == 3
        with pytest.raises(KeyError):
            s.get("future.key")

    def test_load_bad_type_raises(self, tmp_path):
        cfg = tmp_path / "settings.yaml"
        cfg.write_text(yaml.safe_dump({"cache.threshold": "fast"}))
        with pytest.raises(PvaError):
            Settings(path=cfg).load()

    def test_load_non_mapping_raises(self, tmp_path):
        cfg = tmp_path / "settings.yaml"
        cfg.write_text("- just\n- a\n- list\n")
        with pytest.raises(PvaError):
            Settings(path=cfg).load()

    def test_default_path_is_user_config(self):
        from _pva.base.paths import pva_home

        s = Settings()
        assert s.path == pva_home() / "user-settings" / "settings.yaml"


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Settings-window spec table
# ---------------------------------------------------------------------------


class TestSettingSpecs:
    def test_specs_cover_every_key(self):
        assert set(SETTING_SPECS) == set(Settings.DEFAULTS)

    def test_every_namespace_labelled(self):
        assert {spec.namespace for spec in SETTING_SPECS.values()} == set(
            NAMESPACE_LABELS
        )

    def test_defaults_satisfy_their_own_specs(self):
        # Setting each key to its own default must never raise -- the
        # import-time assert already checks this once at import; this
        # re-derives it through the public API.
        s = Settings()
        for key in SETTING_SPECS:
            s.set(key, Settings.DEFAULTS[key])
            assert s.get(key) == Settings.DEFAULTS[key]

    def test_unit_choices_match_codebase_vocabulary(self):
        from _pva.base.nodes.materializers import _AXIS_UNITS

        assert set(SETTING_SPECS["units.length"].choices) == set(_AXIS_UNITS["r"])
        assert set(SETTING_SPECS["units.angle"].choices) == set(_AXIS_UNITS["t"])

    def test_render_colormap_is_a_colormap_kind(self):
        # The default colormap is a COLORMAP kind (the flat,
        # type-to-filter picker) -- ``choices`` stays unset.
        from _pva.base.settings import SettingKind

        spec = SETTING_SPECS["render.colormap"]
        assert spec.kind is SettingKind.COLORMAP
        assert spec.choices is None

        s = Settings()
        s.validate("render.colormap", "viridis")
        s.validate("render.colormap", "viridis_r")  # legacy _r twin
        with pytest.raises(ValidationError):
            s.validate("render.colormap", "nope")

    def test_render_colormap_default_is_itself_a_valid_colormap(self):
        """The import-time ``SETTING_SPECS``-vs-``DEFAULTS`` invariant
        (base/settings.py, bottom of module) skips COLORMAP specs --
        building the colormap catalog pays the sunpy import, which must
        not happen merely from importing the module -- so
        ``DEFAULTS["render.colormap"]`` is never checked against its
        own spec at import time.  This is the deferred check."""
        from _pva.base.colormaps import is_colormap

        default = Settings.DEFAULTS["render.colormap"]
        is_reversed_twin = default.endswith("_r") and is_colormap(default[:-2])
        assert is_colormap(default) or is_reversed_twin

    def test_picking_picker_is_a_choice_of_the_pick_options_pickers(self):
        from _pva.base.settings import SettingKind

        spec = SETTING_SPECS["picking.picker"]
        assert spec.kind is SettingKind.CHOICE
        assert spec.choices == ("point", "cell", "hardware")

    def test_picking_tolerance_is_a_bounded_float(self):
        from _pva.base.settings import SettingKind

        spec = SETTING_SPECS["picking.tolerance"]
        assert spec.kind is SettingKind.FLOAT
        assert spec.minimum == 0.0
        assert spec.maximum == 1.0

    def test_tracer_timeout_spec(self):
        from _pva.base.settings import SettingKind

        spec = SETTING_SPECS["tracer.timeout"]
        assert spec.kind is SettingKind.FLOAT
        assert spec.unit == "s"
        assert spec.namespace == "tracer"
        assert spec.minimum == 1.0
        assert spec.maximum is None

    def test_capture_specs(self):
        """Export screenshot settings (SCHEMA, "Capture"): a blank-default
        DIRECTORY folder (a str with a Browse… button), an INT scale
        bounded 1..4, and a yes/no CHOICE for transparency (no BOOL
        settings kind exists)."""
        from _pva.base.settings import SettingKind

        directory = SETTING_SPECS["capture.directory"]
        assert directory.kind is SettingKind.DIRECTORY
        assert Settings.DEFAULTS["capture.directory"] == ""

        scale = SETTING_SPECS["capture.scale"]
        assert scale.kind is SettingKind.INT
        assert (scale.minimum, scale.maximum) == (1, 4)
        assert Settings.DEFAULTS["capture.scale"] == 1

        transparent = SETTING_SPECS["capture.transparent"]
        assert transparent.kind is SettingKind.CHOICE
        assert transparent.choices == ("no", "yes")
        assert Settings.DEFAULTS["capture.transparent"] == "no"

    def test_capture_keys_are_live_not_creation(self):
        for key in ("capture.directory", "capture.scale", "capture.transparent"):
            assert key in Settings.LIVE_KEYS
            assert key not in Settings.CREATION_KEYS

    def test_capture_ffmpeg_spec_and_default(self):
        """The ffmpeg-path override (headless animation rendering): a
        blank-default STR, live, no bounds."""
        from _pva.base.settings import SettingKind

        spec = SETTING_SPECS["capture.ffmpeg"]
        assert spec.kind is SettingKind.STR
        assert "shipped inside the app" in spec.doc
        assert Settings.DEFAULTS["capture.ffmpeg"] == ""
        assert "capture.ffmpeg" in Settings.LIVE_KEYS
        assert "capture.ffmpeg" not in Settings.CREATION_KEYS

    def test_capture_jobs_spec_and_default(self):
        """Animation worker-process count: an INT bounded 0..64, 0
        meaning auto (half the machine's CPU count)."""
        from _pva.base.settings import SettingKind

        spec = SETTING_SPECS["capture.jobs"]
        assert spec.kind is SettingKind.INT
        assert (spec.minimum, spec.maximum) == (0, 64)
        assert Settings.DEFAULTS["capture.jobs"] == 0
        assert "capture.jobs" in Settings.LIVE_KEYS
        assert "capture.jobs" not in Settings.CREATION_KEYS

    def test_evaluation_slow_warning_spec_and_default(self):
        """Slow-computation terminal warning: a FLOAT bounded at 0, 0
        meaning disabled; whole-second steps."""
        from _pva.base.settings import SettingKind

        spec = SETTING_SPECS["evaluation.slow_warning"]
        assert spec.kind is SettingKind.FLOAT
        assert spec.minimum == 0.0
        assert spec.step == 1.0
        assert Settings.DEFAULTS["evaluation.slow_warning"] == 3.0
        assert "evaluation.slow_warning" in Settings.LIVE_KEYS
        assert "evaluation.slow_warning" not in Settings.CREATION_KEYS

    def test_capture_namespace_is_labelled_last(self):
        assert list(NAMESPACE_LABELS)[-1] == "capture"
        assert NAMESPACE_LABELS["capture"] == "Capture"

    def test_directory_kind_validates_as_a_plain_string(self, tmp_path):
        # DIRECTORY carries no bounds/choices: any str passes, non-str fails.
        settings = Settings(path=tmp_path / "s.yaml")
        settings.validate("capture.directory", "/some/where")
        settings.validate("capture.directory", "")
        with pytest.raises(PvaError):
            settings.validate("capture.directory", 3)

    def test_data_directory_spec_and_default(self):
        """A Reader node's psi-data-utils fetch destination override
        (base/datafiles.py's ``data_directory``): a blank-default
        DIRECTORY, live (consulted at evaluate time, not seeded into a
        node)."""
        from _pva.base.settings import SettingKind

        spec = SETTING_SPECS["data.directory"]
        assert spec.kind is SettingKind.DIRECTORY
        assert Settings.DEFAULTS["data.directory"] == ""
        assert "data.directory" in Settings.LIVE_KEYS
        assert "data.directory" not in Settings.CREATION_KEYS

    def test_data_namespace_is_labelled_directly_before_capture(self):
        labels = list(NAMESPACE_LABELS)
        assert labels.index("data") == labels.index("capture") - 1
        assert NAMESPACE_LABELS["data"] == "Data"


class TestSettingBounds:
    def test_set_below_minimum_raises_and_leaves_value(self):
        s = Settings()
        with pytest.raises(ValidationError):
            s.set("tracer.n", 0)
        assert s.get("tracer.n") == Settings.DEFAULTS["tracer.n"]

    def test_set_above_maximum_raises_and_leaves_value(self):
        s = Settings()
        with pytest.raises(ValidationError):
            s.set("tracer.n", 100_001)
        assert s.get("tracer.n") == Settings.DEFAULTS["tracer.n"]

    def test_set_tracer_timeout_below_minimum_raises_and_leaves_value(self):
        s = Settings()
        with pytest.raises(ValidationError):
            s.set("tracer.timeout", 0.5)
        assert s.get("tracer.timeout") == Settings.DEFAULTS["tracer.timeout"]

    def test_set_tracer_timeout_has_no_maximum(self):
        s = Settings()
        s.set("tracer.timeout", 600.0)
        assert s.get("tracer.timeout") == 600.0

    def test_set_bad_choice_raises_and_leaves_value(self):
        s = Settings()
        with pytest.raises(ValidationError):
            s.set("units.length", "parsecs")
        assert s.get("units.length") == Settings.DEFAULTS["units.length"]

    def test_at_bounds_ok(self):
        s = Settings()
        s.set("tracer.n", 1)
        assert s.get("tracer.n") == 1
        s.set("tracer.n", 100_000)
        assert s.get("tracer.n") == 100_000
        s.set("render.opacity", 0.0)
        s.set("render.opacity", 1.0)

    def test_capture_scale_out_of_bounds_raises(self):
        s = Settings()
        with pytest.raises(ValidationError):
            s.set("capture.scale", 5)
        assert s.get("capture.scale") == Settings.DEFAULTS["capture.scale"]

    def test_capture_transparent_bad_choice_raises(self):
        s = Settings()
        with pytest.raises(ValidationError):
            s.set("capture.transparent", "maybe")
        assert s.get("capture.transparent") == Settings.DEFAULTS["capture.transparent"]
        assert s.get("render.opacity") == 1.0

    def test_capture_jobs_out_of_bounds_raises(self):
        s = Settings()
        with pytest.raises(ValidationError):
            s.set("capture.jobs", 65)
        assert s.get("capture.jobs") == Settings.DEFAULTS["capture.jobs"]

    def test_capture_jobs_at_bounds_ok(self):
        s = Settings()
        s.set("capture.jobs", 0)
        assert s.get("capture.jobs") == 0
        s.set("capture.jobs", 64)
        assert s.get("capture.jobs") == 64

    def test_capture_ffmpeg_accepts_any_string(self):
        s = Settings()
        s.set("capture.ffmpeg", "/usr/local/bin/ffmpeg")
        assert s.get("capture.ffmpeg") == "/usr/local/bin/ffmpeg"

    def test_load_with_out_of_bounds_value_raises(self, tmp_path):
        cfg = tmp_path / "settings.yaml"
        cfg.write_text(yaml.safe_dump({"tracer.n": 0}))
        with pytest.raises(ValidationError):
            Settings(path=cfg).load()

    def test_set_bad_colormap_name_raises_and_leaves_value(self):
        s = Settings()
        with pytest.raises(ValidationError):
            s.set("render.colormap", "not_a_real_colormap")
        assert s.get("render.colormap") == Settings.DEFAULTS["render.colormap"]

    def test_set_bad_picker_name_raises_and_leaves_value(self):
        s = Settings()
        with pytest.raises(ValidationError):
            s.set("picking.picker", "volume")
        assert s.get("picking.picker") == Settings.DEFAULTS["picking.picker"]

    def test_color_kind_bounds(self):
        """``check_setting_bounds``'s COLOR branch (validated by
        :func:`~_pva.base.params.normalize_color`) -- no
        :data:`SETTING_SPECS` key uses COLOR yet (the Plotter page's
        curated pyvista-theme fields, ``base/plotter_theme.py``, are
        its first consumer)."""
        spec = SettingSpec("test.color", "Test", "A color field.", SettingKind.COLOR)
        check_setting_bounds(spec, "#123456")
        check_setting_bounds(spec, "red")
        with pytest.raises(ValidationError):
            check_setting_bounds(spec, "not-a-color")
        assert not any(s.kind is SettingKind.COLOR for s in SETTING_SPECS.values())

    def test_set_tolerance_above_maximum_raises_and_leaves_value(self):
        s = Settings()
        with pytest.raises(ValidationError):
            s.set("picking.tolerance", 1.5)
        assert s.get("picking.tolerance") == Settings.DEFAULTS["picking.tolerance"]

    def test_set_valid_colormap_name_ok(self):
        s = Settings()
        s.set("render.colormap", "plasma")
        assert s.get("render.colormap") == "plasma"


# ---------------------------------------------------------------------------
# render.dim_stale (BOOL kind) and Settings.validate
# ---------------------------------------------------------------------------


class TestDimStaleBoolSetting:
    def test_bool_kind_exists(self):
        from _pva.base.settings import SettingKind

        assert hasattr(SettingKind, "BOOL")

    def test_default_is_false(self):
        assert Settings.DEFAULTS["render.dim_stale"] is False

    def test_is_a_live_key(self):
        assert "render.dim_stale" in Settings.LIVE_KEYS
        assert "render.dim_stale" not in Settings.CREATION_KEYS

    def test_spec_is_bool_in_render_namespace(self):
        from _pva.base.settings import SettingKind

        spec = SETTING_SPECS["render.dim_stale"]
        assert spec.kind is SettingKind.BOOL
        assert spec.namespace == "render"

    def test_set_refuses_non_bool_int(self):
        s = Settings()
        with pytest.raises(PvaError):
            s.set("render.dim_stale", 1)
        assert s.get("render.dim_stale") is False

    def test_set_refuses_non_bool_string(self):
        s = Settings()
        with pytest.raises(PvaError):
            s.set("render.dim_stale", "yes")
        assert s.get("render.dim_stale") is False

    def test_set_accepts_bool(self):
        s = Settings()
        s.set("render.dim_stale", True)
        assert s.get("render.dim_stale") is True


class TestConfirmReloadSetting:
    def test_spec_and_default(self):
        from _pva.base.settings import SettingKind

        spec = SETTING_SPECS["editing.confirm_reload"]
        assert spec.kind is SettingKind.BOOL
        assert Settings.DEFAULTS["editing.confirm_reload"] is True


class TestValidate:
    def test_validate_does_not_mutate_on_success(self):
        s = Settings()
        s.validate("tracer.n", 55)
        assert s.get("tracer.n") == Settings.DEFAULTS["tracer.n"]

    def test_validate_raises_on_bad_value_and_leaves_value(self):
        s = Settings()
        with pytest.raises(ValidationError):
            s.validate("tracer.n", 0)
        assert s.get("tracer.n") == Settings.DEFAULTS["tracer.n"]

    def test_validate_raises_on_bad_type_and_leaves_value(self):
        s = Settings()
        with pytest.raises(PvaError):
            s.validate("cache.threshold", "fast")
        assert s.get("cache.threshold") == Settings.DEFAULTS["cache.threshold"]

    def test_validate_raises_on_unknown_key(self):
        s = Settings()
        with pytest.raises(KeyError):
            s.validate("no.such.key", 1)

    def test_validate_then_set_is_equivalent_to_set(self):
        s = Settings()
        s.validate("render.dim_stale", True)
        s.set("render.dim_stale", True)
        assert s.get("render.dim_stale") is True


# ---------------------------------------------------------------------------
# load_user_settings
# ---------------------------------------------------------------------------


class TestLoadUserSettings:
    def test_reads_pva_home(self, pva_home):
        settings_mod._SettingsSingleton.instance = None
        try:
            cfg = pva_home / "user-settings" / "settings.yaml"
            cfg.parent.mkdir(parents=True, exist_ok=True)
            cfg.write_text(yaml.safe_dump({"tracer.n": 7}))
            settings, message = load_user_settings()
            assert message is None
            assert settings.get("tracer.n") == 7
            assert get_settings() is settings
        finally:
            settings_mod._SettingsSingleton.instance = None

    def test_bad_file_resets_to_defaults_with_message(self, pva_home):
        settings_mod._SettingsSingleton.instance = None
        try:
            cfg = pva_home / "user-settings" / "settings.yaml"
            cfg.parent.mkdir(parents=True, exist_ok=True)
            cfg.write_text(yaml.safe_dump({"tracer.n": -1}))
            settings, message = load_user_settings()
            assert message is not None
            assert settings.get("tracer.n") == Settings.DEFAULTS["tracer.n"]
        finally:
            settings_mod._SettingsSingleton.instance = None

    def test_missing_file_is_silent(self, pva_home):
        settings_mod._SettingsSingleton.instance = None
        try:
            settings, message = load_user_settings()
            assert message is None
            assert dict(settings.items()) == Settings.DEFAULTS
        finally:
            settings_mod._SettingsSingleton.instance = None

    def test_tolerates_unrecognized_colormap_name(self, pva_home):
        # C1: an invalid saved colormap name resets to defaults with a
        # message, same tolerance as any other out-of-bounds value --
        # never takes the app down.
        settings_mod._SettingsSingleton.instance = None
        try:
            cfg = pva_home / "user-settings" / "settings.yaml"
            cfg.parent.mkdir(parents=True, exist_ok=True)
            cfg.write_text(yaml.safe_dump({"render.colormap": "not_a_colormap"}))
            settings, message = load_user_settings()
            assert message is not None
            assert (
                settings.get("render.colormap")
                == (Settings.DEFAULTS["render.colormap"])
            )
        finally:
            settings_mod._SettingsSingleton.instance = None

    def test_invalid_yaml_resets_to_defaults_with_message_and_does_not_raise(
        self, pva_home
    ):
        # Settings.load() propagates yaml.safe_load's own ParserError for
        # unparseable text (not a PvaError) -- load_user_settings must
        # widen its except clause to catch that too, exactly as
        # base/recents.py's load_recents already tolerates malformed YAML.
        settings_mod._SettingsSingleton.instance = None
        try:
            cfg = pva_home / "user-settings" / "settings.yaml"
            cfg.parent.mkdir(parents=True, exist_ok=True)
            cfg.write_text("tracer.n: [unclosed")
            settings, message = load_user_settings()
            assert message is not None
            assert dict(settings.items()) == Settings.DEFAULTS
        finally:
            settings_mod._SettingsSingleton.instance = None


class TestSingleton:
    def test_get_settings_returns_one_instance(self):
        try:
            a = get_settings()
            b = get_settings()
            assert a is b
            assert isinstance(a, Settings)
        finally:
            settings_mod._SettingsSingleton.instance = None  # keep test isolation

    def test_singleton_starts_from_defaults_without_touching_disk(self):
        try:
            settings_mod._SettingsSingleton.instance = None
            s = get_settings()
            assert dict(s.items()) == Settings.DEFAULTS
        finally:
            settings_mod._SettingsSingleton.instance = None

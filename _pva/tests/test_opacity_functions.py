"""Custom opacity functions: validation, sampling, the entry codec, the
tolerant file I/O, the store and the process-wide resolution."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from _pva.base.errors import SessionError, ValidationError
from _pva.base.opacity_functions import (
    OPACITY_FUNCTIONS_FILENAME,
    OpacityFunction,
    OpacityFunctions,
    clear_overlay,
    custom_name,
    embedded_entries,
    flip_horizontal,
    flip_vertical,
    fn_from_entry,
    fn_to_entry,
    functions_from_document,
    is_custom,
    library,
    load_opacity_functions,
    opacity_functions_path,
    register_overlay,
    resolve,
    sample_count,
    save_opacity_functions,
    set_library,
)


def _fn(name: str = "A", interp: str = "linear") -> OpacityFunction:
    return OpacityFunction(name, ((0.0, 0.0), (0.5, 1.0), (1.0, 0.2)), interp)


class TestValidation:
    @pytest.mark.parametrize(
        "points",
        [
            ((0.0, 0.0),),
            ((0.0, 0.0), (0.5, 0.5)),
            ((0.1, 0.0), (1.0, 1.0)),
            ((0.0, 0.0), (0.5, 1.5), (1.0, 1.0)),
            ((0.0, -0.1), (1.0, 1.0)),
            ((0.0, 0.0), (0.5, 0.5), (0.5, 0.6), (1.0, 1.0)),
            ((0.0, 0.0), (0.8, 0.5), (0.4, 0.6), (1.0, 1.0)),
            ((0.0, 0.0), (float("nan"), 0.5), (1.0, 1.0)),
        ],
    )
    def test_bad_points_are_refused(self, points):
        with pytest.raises(ValidationError):
            OpacityFunction("x", points)

    def test_unknown_interp_is_refused(self):
        with pytest.raises(ValidationError):
            OpacityFunction("x", ((0.0, 0.0), (1.0, 1.0)), "cubic")  # type: ignore

    def test_points_are_normalized_to_float_tuples(self):
        fn = OpacityFunction("x", [[0, 0], [1, 1]])  # type: ignore[arg-type]
        assert fn.points == ((0.0, 0.0), (1.0, 1.0))


class TestSample:
    def test_linear(self):
        out = _fn().sample(5)
        assert out.shape == (5,)
        assert np.allclose(out, [0.0, 0.5, 1.0, 0.6, 0.2])

    def test_step_holds_the_previous_point(self):
        out = _fn(interp="step").sample(5)
        assert np.allclose(out, [0.0, 0.0, 1.0, 1.0, 0.2])

    def test_smooth_is_monotone_between_monotone_points(self):
        fn = OpacityFunction("s", ((0.0, 0.0), (0.5, 0.2), (1.0, 1.0)), "smooth")
        out = fn.sample(64)
        assert np.all(np.diff(out) >= -1e-12)
        assert out.min() >= 0.0 and out.max() <= 1.0
        assert out[0] == 0.0 and out[-1] == 1.0

    @pytest.mark.parametrize("interp", ["linear", "step", "smooth"])
    def test_floats_within_unit_range(self, interp):
        out = _fn(interp=interp).sample(128)
        assert out.dtype.kind == "f"
        assert out.min() >= 0.0 and out.max() <= 1.0


class TestSampleCount:
    def test_defaults(self):
        assert sample_count([], polarity=False) == 128
        assert sample_count([], polarity=True) == 4

    def test_collision_decrements(self):
        assert sample_count([128], polarity=False) == 127
        assert sample_count([128, 127, 126], polarity=False) == 125
        assert sample_count([4, 3], polarity=True) == 2

    def test_unrelated_sizes_do_not_change_it(self):
        assert sample_count([10, 200], polarity=False) == 128


class TestCustomValues:
    def test_prefix_helpers(self):
        assert is_custom("@ramp")
        assert not is_custom("linear") and not is_custom(0.5) and not is_custom(None)
        assert custom_name("@ramp") == "ramp"


class TestEntryCodec:
    def test_round_trip(self):
        fn = _fn("Z", "smooth")
        entry = fn_to_entry(fn)
        assert list(entry) == ["name", "points", "interp"]
        assert fn_from_entry(entry) == fn

    @pytest.mark.parametrize(
        "bad",
        [
            "junk",
            {"name": "x", "points": [[0, 0], [1, 1]]},
            {"name": "", "points": [[0, 0], [1, 1]], "interp": "linear"},
            {"name": "x", "points": [[0, 0]], "interp": "linear"},
            {"name": "x", "points": [[0, 0], [1, "a"]], "interp": "linear"},
            {"name": "x", "points": [[0, 0], [1, 1]], "interp": "cubic"},
            {"name": "x", "points": [[0, 0], [1, 1]], "interp": "linear", "z": 1},
        ],
    )
    def test_bad_entry_is_none(self, bad):
        assert fn_from_entry(bad) is None

    def test_document_helper_is_strict(self):
        assert functions_from_document(None, "doc") == []
        good = fn_to_entry(_fn())
        assert functions_from_document([good], "doc") == [_fn()]
        with pytest.raises(SessionError):
            functions_from_document({"a": 1}, "doc")
        with pytest.raises(SessionError, match=r"opacity_functions\[1\]"):
            functions_from_document([good, {"name": "x"}], "doc")


class TestFileIO:
    def test_default_path_under_user_settings(self, pva_home: Path):
        path = opacity_functions_path()
        assert path.name == OPACITY_FUNCTIONS_FILENAME
        assert path.parent == pva_home / "user-settings"

    def test_round_trip_under_pva_home(self, pva_home: Path):
        save_opacity_functions([_fn("A"), _fn("B", "step")])
        assert load_opacity_functions() == [_fn("A"), _fn("B", "step")]

    def test_tolerant_load(self, tmp_path: Path):
        assert load_opacity_functions(tmp_path / "missing.yaml") == []
        bad = tmp_path / "bad.yaml"
        bad.write_text("{: not yaml", encoding="utf-8")
        assert load_opacity_functions(bad) == []
        scalar = tmp_path / "scalar.yaml"
        scalar.write_text("3", encoding="utf-8")
        assert load_opacity_functions(scalar) == []
        mixed = tmp_path / "mixed.yaml"
        mixed.write_text(
            yaml.safe_dump([fn_to_entry(_fn("A")), {"junk": 1}, fn_to_entry(_fn("A"))]),
            encoding="utf-8",
        )
        assert [f.name for f in load_opacity_functions(mixed)] == ["A"]


class TestStore:
    def test_add_remove_rename_and_autosave(self, pva_home: Path):
        store = OpacityFunctions()
        seen: list[int] = []
        store.subscribe(lambda: seen.append(1))
        assert store.add(_fn("A")) and not store.add(_fn("A"))
        assert store.add(_fn("B"))
        assert store.rename("A", "C") and not store.rename("C", "B")
        assert store.names() == ["C", "B"]
        assert store.remove("B") and not store.remove("B")
        assert len(seen) == 4
        assert OpacityFunctions.load().names() == ["C"]

    def test_replace_overwrites_in_place(self):
        store = OpacityFunctions([_fn("A"), _fn("B")], autosave=False)
        other = OpacityFunction("A", ((0.0, 1.0), (1.0, 0.0)), "step")
        assert store.replace(other) and not store.replace(other)
        assert store.get("A") == other and store.names() == ["A", "B"]

    def test_unique_name_and_contains(self):
        store = OpacityFunctions([_fn("Opacity 1")], autosave=False)
        assert store.unique_name() == "Opacity 2"
        assert "Opacity 1" in store and "x" not in store

    def test_import_missing_adds_only_absent_names_with_one_notification(self):
        store = OpacityFunctions([_fn("A")], autosave=False)
        seen: list[int] = []
        store.subscribe(lambda: seen.append(1))
        added = store.import_missing([_fn("A", "step"), _fn("B"), _fn("C")])
        assert added == ["B", "C"]
        assert store.get("A").interp == "linear"
        assert len(seen) == 1
        assert store.import_missing([_fn("B")]) == []
        assert len(seen) == 1

    def test_unsubscribe(self):
        store = OpacityFunctions(autosave=False)
        seen: list[int] = []

        def cb() -> None:
            seen.append(1)

        store.subscribe(cb)
        store.unsubscribe(cb)
        store.unsubscribe(cb)
        store.add(_fn())
        assert seen == []


class TestResolution:
    def test_library_loads_lazily_from_disk(self, pva_home: Path):
        save_opacity_functions([_fn("Disk")])
        set_library(None)
        assert library().names() == ["Disk"]
        assert resolve("Disk") == _fn("Disk")

    def test_library_wins_over_the_overlay(self):
        set_library(OpacityFunctions([_fn("A", "step")], autosave=False))
        register_overlay([_fn("A", "linear"), _fn("O")])
        assert resolve("A").interp == "step"
        assert resolve("O") == _fn("O")
        assert resolve("missing") is None

    def test_overlay_is_never_persisted(self, pva_home: Path):
        register_overlay([_fn("O")])
        assert not opacity_functions_path().exists()
        clear_overlay()
        assert resolve("O") is None

    def test_embedded_entries_skip_unknown_and_dedupe(self):
        set_library(OpacityFunctions([_fn("A")], autosave=False))
        entries = embedded_entries(["@A", "@A", "@nope", "linear", 0.5, None])
        assert [e["name"] for e in entries] == ["A"]


class TestFlips:
    def test_flip_vertical_inverts_y_and_keeps_x(self) -> None:
        pts = ((0.0, 0.0), (0.25, 0.4), (1.0, 1.0))
        assert flip_vertical(pts) == ((0.0, 1.0), (0.25, 0.6), (1.0, 0.0))

    def test_flip_horizontal_linear_mirrors_and_reverses(self) -> None:
        pts = ((0.0, 0.1), (0.3, 0.5), (0.7, 0.9), (1.0, 0.2))
        out = flip_horizontal(pts)
        assert [y for _, y in out] == [0.2, 0.9, 0.5, 0.1]
        assert out[0][0] == 0.0 and out[-1][0] == 1.0
        assert out[1][0] == pytest.approx(0.3) and out[2][0] == pytest.approx(0.7)
        xs = [x for x, _ in out]
        assert all(b > a for a, b in zip(xs, xs[1:]))
        OpacityFunction("F", out, "linear")

    @pytest.mark.parametrize("interp", ["linear", "smooth"])
    def test_double_horizontal_flip_is_identity(self, interp) -> None:
        pts = ((0.0, 0.1), (0.3, 0.5), (0.7, 0.9), (1.0, 0.2))
        again = flip_horizontal(flip_horizontal(pts, interp), interp)
        assert [y for _, y in again] == [y for _, y in pts]
        assert [x for x, _ in again] == pytest.approx([x for x, _ in pts])

    def test_step_flip_shifts_values_by_one_point(self) -> None:
        pts = ((0.0, 0.0), (0.5, 1.0), (1.0, 1.0))
        assert flip_horizontal(pts, "step") == ((0.0, 1.0), (0.5, 0.0), (1.0, 0.0))

    def test_step_flip_samples_mirror_the_original(self) -> None:
        pts = ((0.0, 0.2), (0.5, 0.9), (1.0, 0.4))
        original = OpacityFunction("A", pts, "step").sample(10)
        flipped = OpacityFunction("B", flip_horizontal(pts, "step"), "step").sample(10)
        # Sample 0 of the mirror is the original's value at x = 1, which a
        # hold-left curve only shows at x = 1 itself.
        assert np.allclose(flipped[1:], np.flip(original)[1:])

    def test_step_flip_samples_mirror_unequally_spaced_points(self) -> None:
        pts = ((0.0, 0.2), (0.13, 0.9), (0.41, 0.05), (0.77, 0.6), (1.0, 0.35))
        original = OpacityFunction("A", pts, "step").sample(11)
        flipped = OpacityFunction("B", flip_horizontal(pts, "step"), "step").sample(11)
        assert np.allclose(flipped[1:], np.flip(original)[1:])

    def test_flip_horizontal_leaves_no_float_noise(self) -> None:
        pts = ((0.0, 0.0), (0.41, 0.3), (1.0, 1.0))
        once = flip_horizontal(pts)
        assert once[1][0] == 0.59
        assert flip_horizontal(once)[1][0] == 0.41

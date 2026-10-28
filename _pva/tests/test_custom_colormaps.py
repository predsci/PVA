"""Custom colormaps: validation, sampling, Oklab, flips, the entry codec,
the tolerant file I/O, the store, the process-wide resolution and the
matplotlib registry mirror."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pytest
import yaml

from _pva.base.custom_colormaps import (
    CUSTOM_COLORMAPS_FILENAME,
    MAX_STOPS,
    CustomColormap,
    CustomColormaps,
    clear_overlay,
    cmap_from_entry,
    cmap_to_entry,
    colormaps_from_document,
    custom_colormap_names,
    custom_colormaps_path,
    custom_name,
    embedded_entries,
    flip_stops,
    is_custom,
    library,
    lightness,
    load_custom_colormaps,
    normalize_stop_color,
    oklab_to_srgb,
    register_overlay,
    resolve,
    save_custom_colormaps,
    set_library,
    srgb_to_oklab,
    stops_from_colormap,
    sync_registry,
)
from _pva.base.errors import SessionError, ValidationError


def _cm(name: str = "A", interp: str = "linear") -> CustomColormap:
    return CustomColormap(name, ((0.0, "#000000"), (0.5, "#ff0000"), (1.0, "#ffffff")), interp)


def _registered(name: str) -> bool:
    return name in matplotlib.colormaps


class TestValidation:
    @pytest.mark.parametrize(
        "stops",
        [
            ((0.0, "#000000"),),
            ((0.0, "#000000"), (0.5, "#ffffff")),
            ((0.1, "#000000"), (1.0, "#ffffff")),
            ((0.0, "#000000"), (0.5, "#111111"), (0.5, "#222222"), (1.0, "#ffffff")),
            ((0.0, "#000000"), (0.8, "#111111"), (0.4, "#222222"), (1.0, "#ffffff")),
            ((0.0, "#000000"), (float("nan"), "#111111"), (1.0, "#ffffff")),
            ((0.0, "#000000"), (1.0, "notacolor")),
            ((0.0, "#000000"), (1.0, 5)),
            tuple((i / 64, "#000000") for i in range(65)),
        ],
    )
    def test_bad_stops_are_refused(self, stops):
        with pytest.raises(ValidationError):
            CustomColormap("x", stops)

    def test_max_stops_is_accepted(self):
        stops = tuple((i / (MAX_STOPS - 1), "#102030") for i in range(MAX_STOPS))
        stops = (*stops[:-1], (1.0, "#102030"))
        assert len(CustomColormap("x", stops).stops) == MAX_STOPS

    def test_unknown_interp_is_refused(self):
        with pytest.raises(ValidationError):
            CustomColormap("x", ((0.0, "red"), (1.0, "blue")), "cubic")  # type: ignore

    def test_colon_in_name_is_refused(self):
        with pytest.raises(ValidationError):
            CustomColormap("a:b", ((0.0, "red"), (1.0, "blue")))

    def test_stops_are_normalized(self):
        cm = CustomColormap("x", [[0, "red"], [1, "#ABCDEF"]])  # type: ignore[arg-type]
        assert cm.stops == ((0.0, "#ff0000"), (1.0, "#abcdef"))

    def test_normalize_stop_color(self):
        assert normalize_stop_color("red") == "#ff0000"
        assert normalize_stop_color(" #00FF00 ") == "#00ff00"
        with pytest.raises(ValidationError):
            normalize_stop_color("nope")


class TestSample:
    def test_linear(self):
        out = _cm().sample(5)
        assert out.shape == (5, 4)
        assert np.allclose(out[:, 3], 1.0)
        assert np.allclose(out[0, :3], 0.0)
        assert np.allclose(out[2, :3], [1.0, 0.0, 0.0])
        assert np.allclose(out[1, :3], [0.5, 0.0, 0.0])
        assert np.allclose(out[4, :3], 1.0)

    def test_step_holds_left_at_the_midpoint(self):
        out = _cm(interp="step").sample(5)
        assert np.allclose(out[1, :3], 0.0)
        assert np.allclose(out[2, :3], [1.0, 0.0, 0.0])
        assert np.allclose(out[3, :3], [1.0, 0.0, 0.0])
        assert np.allclose(out[4, :3], 1.0)

    @pytest.mark.parametrize("interp", ["linear", "step", "perceptual"])
    def test_endpoints_are_exact(self, interp):
        cm = CustomColormap("e", ((0.0, "#336699"), (0.3, "#ffffff"), (1.0, "#cc9933")), interp)
        out = cm.sample(256)
        assert out.min() >= 0.0 and out.max() <= 1.0
        assert tuple(int(round(v * 255)) for v in out[0, :3]) == (0x33, 0x66, 0x99)
        assert tuple(int(round(v * 255)) for v in out[-1, :3]) == (0xCC, 0x99, 0x33)

    def test_perceptual_midpoint_is_lighter_than_the_linear_one(self):
        stops = ((0.0, "#0000ff"), (1.0, "#ffff00"))
        lin = CustomColormap("l", stops, "linear").sample(3)
        per = CustomColormap("p", stops, "perceptual").sample(3)
        assert lightness(per)[1] > lightness(lin)[1]

    def test_sample_count_must_be_positive(self):
        with pytest.raises(ValidationError):
            _cm().sample(0)

    def test_color_at(self):
        cm = CustomColormap("c", ((0.0, "#000000"), (1.0, "#ffffff")))
        assert cm.color_at(0.0) == "#000000"
        assert cm.color_at(1.0) == "#ffffff"
        assert cm.color_at(-3) == "#000000"
        mid = cm.color_at(0.5)
        assert mid in ("#7f7f7f", "#808080")

    def test_to_matplotlib(self):
        mapped = _cm("Q").to_matplotlib()
        assert mapped.name == "@Q"
        assert np.allclose(mapped(1.0)[:3], (1.0, 1.0, 1.0))


class TestOklab:
    def test_round_trip_on_a_color_grid(self):
        axis = np.linspace(0.0, 1.0, 6)
        grid = np.array([[r, g, b] for r in axis for g in axis for b in axis])
        assert np.allclose(oklab_to_srgb(srgb_to_oklab(grid)), grid, atol=1e-6)

    def test_lightness_of_black_and_white(self):
        out = lightness(np.array([[0, 0, 0, 1.0], [1, 1, 1, 1.0]]))
        assert out[0] == pytest.approx(0.0, abs=1e-9)
        assert out[1] == pytest.approx(1.0, abs=1e-6)


class TestFlip:
    STOPS = ((0.0, "#111111"), (0.3, "#222222"), (0.7, "#333333"), (1.0, "#444444"))

    def test_mirrors_and_reverses(self):
        out = flip_stops(self.STOPS)
        assert [c for _, c in out] == ["#444444", "#333333", "#222222", "#111111"]
        assert out[0][0] == 0.0 and out[-1][0] == 1.0
        assert [x for x, _ in out] == pytest.approx([0.0, 0.3, 0.7, 1.0])
        CustomColormap("F", out)

    @pytest.mark.parametrize("interp", ["linear", "perceptual"])
    def test_double_flip_restores(self, interp):
        again = flip_stops(flip_stops(self.STOPS, interp), interp)
        assert again == self.STOPS

    def test_step_flip_shifts_colors(self):
        stops = ((0.0, "#000000"), (0.5, "#ff0000"), (1.0, "#ffffff"))
        assert flip_stops(stops, "step") == (
            (0.0, "#ff0000"),
            (0.5, "#000000"),
            (1.0, "#000000"),
        )

    def test_step_flip_samples_mirror_the_original(self):
        stops = ((0.0, "#102030"), (0.13, "#aa0000"), (0.41, "#00bb00"), (1.0, "#0000cc"))
        original = CustomColormap("A", stops, "step").sample(11)
        flipped = CustomColormap("B", flip_stops(stops, "step"), "step").sample(11)
        assert np.allclose(flipped[1:], np.flip(original, axis=0)[1:])

    def test_no_float_noise(self):
        stops = ((0.0, "#000000"), (0.41, "#777777"), (1.0, "#ffffff"))
        once = flip_stops(stops)
        assert once[1][0] == 0.59
        assert flip_stops(once)[1][0] == 0.41


class TestStopsFromColormap:
    def test_endpoints_match_the_map(self):
        stops = stops_from_colormap("viridis", 5)
        assert len(stops) == 5
        assert stops[0] == (0.0, "#440154")
        assert stops[-1] == (1.0, "#fde725")
        CustomColormap("v", stops)

    def test_count_clamps(self):
        assert len(stops_from_colormap("viridis", 1)) == 2
        assert len(stops_from_colormap("viridis", 10_000)) == MAX_STOPS

    def test_default_count(self):
        assert len(stops_from_colormap("plasma")) == 9

    def test_unknown_map_raises(self):
        with pytest.raises(KeyError):
            stops_from_colormap("not_a_map_name")


class TestCustomValues:
    def test_prefix_helpers(self):
        assert is_custom("@ramp") and not is_custom("viridis") and not is_custom(None)
        assert custom_name("@ramp") == "ramp"


class TestEntryCodec:
    def test_round_trip(self):
        cm = _cm("Z", "perceptual")
        entry = cmap_to_entry(cm)
        assert list(entry) == ["name", "stops", "interp"]
        assert entry["stops"][1] == [0.5, "#ff0000"]
        assert cmap_from_entry(entry) == cm

    @pytest.mark.parametrize(
        "bad",
        [
            "junk",
            {"name": "x", "stops": [[0, "red"], [1, "blue"]]},
            {"name": "", "stops": [[0, "red"], [1, "blue"]], "interp": "linear"},
            {"name": "x", "stops": [[0, "red"]], "interp": "linear"},
            {"name": "x", "stops": [[0, "red"], [1, 5]], "interp": "linear"},
            {"name": "x", "stops": [[0, "red"], [True, "blue"]], "interp": "linear"},
            {"name": "x", "stops": [[0, "red"], [1, "blue"]], "interp": "cubic"},
            {"name": "x", "stops": [[0, "red"], [1, "blue"]], "interp": "linear", "z": 1},
            {"name": "x", "stops": "red", "interp": "linear"},
        ],
    )
    def test_bad_entry_is_none(self, bad):
        assert cmap_from_entry(bad) is None

    def test_document_helper_is_strict(self):
        assert colormaps_from_document(None, "doc") == []
        good = cmap_to_entry(_cm())
        assert colormaps_from_document([good], "doc") == [_cm()]
        with pytest.raises(SessionError, match="'colormaps' must be a list"):
            colormaps_from_document({"a": 1}, "doc")
        with pytest.raises(SessionError, match=r"colormaps\[1\] is not a valid colormap"):
            colormaps_from_document([good, {"name": "x"}], "doc")


class TestFileIO:
    def test_default_path_under_user_settings(self, pva_home: Path):
        path = custom_colormaps_path()
        assert path.name == CUSTOM_COLORMAPS_FILENAME
        assert path.parent == pva_home / "user-settings"

    def test_round_trip_under_pva_home(self, pva_home: Path):
        save_custom_colormaps([_cm("A"), _cm("B", "step")])
        assert load_custom_colormaps() == [_cm("A"), _cm("B", "step")]

    def test_tolerant_load(self, tmp_path: Path):
        assert load_custom_colormaps(tmp_path / "missing.yaml") == []
        bad = tmp_path / "bad.yaml"
        bad.write_text("{: not yaml", encoding="utf-8")
        assert load_custom_colormaps(bad) == []
        scalar = tmp_path / "scalar.yaml"
        scalar.write_text("3", encoding="utf-8")
        assert load_custom_colormaps(scalar) == []
        mixed = tmp_path / "mixed.yaml"
        mixed.write_text(
            yaml.safe_dump([cmap_to_entry(_cm("A")), {"junk": 1}, cmap_to_entry(_cm("A"))]),
            encoding="utf-8",
        )
        assert [c.name for c in load_custom_colormaps(mixed)] == ["A"]


class TestStore:
    def test_add_remove_rename_and_autosave(self, pva_home: Path):
        store = CustomColormaps()
        seen: list[int] = []
        store.subscribe(lambda: seen.append(1))
        assert store.add(_cm("A")) and not store.add(_cm("A"))
        assert store.add(_cm("B"))
        assert store.rename("A", "C") and not store.rename("C", "B")
        assert store.names() == ["C", "B"]
        assert store.remove("B") and not store.remove("B")
        assert len(seen) == 4
        assert CustomColormaps.load().names() == ["C"]

    def test_rename_refuses_a_colon(self):
        store = CustomColormaps([_cm("A")], autosave=False)
        assert not store.rename("A", "a:b")

    def test_replace_overwrites_in_place(self):
        store = CustomColormaps([_cm("A"), _cm("B")], autosave=False)
        other = CustomColormap("A", ((0.0, "#ffffff"), (1.0, "#000000")), "step")
        assert store.replace(other) and not store.replace(other)
        assert store.get("A") == other and store.names() == ["A", "B"]

    def test_unique_name_and_contains(self):
        store = CustomColormaps([_cm("Colormap 1")], autosave=False)
        assert store.unique_name() == "Colormap 2"
        assert "Colormap 1" in store and "x" not in store
        assert len(store) == 1 and [c.name for c in store] == ["Colormap 1"]

    def test_import_missing_adds_only_absent_names_with_one_notification(self):
        store = CustomColormaps([_cm("A")], autosave=False)
        seen: list[int] = []
        store.subscribe(lambda: seen.append(1))
        added = store.import_missing([_cm("A", "step"), _cm("B"), _cm("C")])
        assert added == ["B", "C"]
        assert store.get("A").interp == "linear"
        assert len(seen) == 1
        assert store.import_missing([_cm("B")]) == []
        assert len(seen) == 1

    def test_unsubscribe(self):
        store = CustomColormaps(autosave=False)
        seen: list[int] = []

        def cb() -> None:
            seen.append(1)

        store.subscribe(cb)
        store.unsubscribe(cb)
        store.unsubscribe(cb)
        store.add(_cm())
        assert seen == []


class TestResolution:
    def test_library_loads_lazily_from_disk(self, pva_home: Path):
        save_custom_colormaps([_cm("Disk")])
        set_library(None)
        assert library().names() == ["Disk"]
        assert resolve("Disk") == _cm("Disk")
        assert _registered("@Disk")

    def test_library_wins_over_the_overlay(self):
        set_library(CustomColormaps([_cm("A", "step")], autosave=False))
        register_overlay([_cm("A", "linear"), _cm("O")])
        assert resolve("A").interp == "step"
        assert resolve("O") == _cm("O")
        assert resolve("missing") is None

    def test_overlay_is_never_persisted(self, pva_home: Path):
        register_overlay([_cm("O")])
        assert not custom_colormaps_path().exists()
        clear_overlay()
        assert resolve("O") is None

    def test_embedded_entries_skip_unknown_and_dedupe(self):
        set_library(CustomColormaps([_cm("A")], autosave=False))
        entries = embedded_entries(["@A", "@A", "@nope", "viridis", 0.5, None])
        assert [e["name"] for e in entries] == ["A"]

    def test_custom_colormap_names_order(self):
        set_library(CustomColormaps([_cm("B"), _cm("A")], autosave=False))
        register_overlay([_cm("Z"), _cm("M"), _cm("A")])
        assert custom_colormap_names() == ("@B", "@A", "@M", "@Z")


class TestRegistry:
    def test_add_and_remove_sync_the_registry(self, pva_home: Path):
        store = CustomColormaps()
        set_library(store)
        store.add(_cm("Pal"))
        assert _registered("@Pal") and _registered("@Pal_r")
        store.remove("Pal")
        assert not _registered("@Pal") and not _registered("@Pal_r")

    def test_replace_updates_the_registered_map(self):
        store = CustomColormaps([_cm("Pal")], autosave=False)
        set_library(store)
        before = matplotlib.colormaps["@Pal"](1.0)
        store.replace(CustomColormap("Pal", ((0.0, "#000000"), (1.0, "#00ff00"))))
        after = matplotlib.colormaps["@Pal"](1.0)
        assert tuple(before[:3]) != tuple(after[:3])
        assert after[:3] == pytest.approx((0.0, 1.0, 0.0))

    def test_overlay_registers_and_clears(self):
        register_overlay([_cm("Ov")])
        assert _registered("@Ov") and _registered("@Ov_r")
        clear_overlay()
        assert not _registered("@Ov")

    def test_stale_entries_are_unregistered(self):
        matplotlib.colormaps.register(_cm("Stale").to_matplotlib(), name="@Stale", force=True)
        sync_registry()
        assert not _registered("@Stale")

    def test_library_wins_over_an_overlay_twin(self):
        set_library(
            CustomColormaps(
                [CustomColormap("T", ((0.0, "#ff0000"), (1.0, "#ff0000")))], autosave=False
            )
        )
        register_overlay([CustomColormap("T", ((0.0, "#0000ff"), (1.0, "#0000ff")))])
        assert matplotlib.colormaps["@T"](0.5)[:3] == pytest.approx((1.0, 0.0, 0.0))

    def test_reversed_twin_is_the_mirror(self):
        register_overlay([_cm("Mir")])
        forward = matplotlib.colormaps["@Mir"](np.linspace(0, 1, 256))
        reverse = matplotlib.colormaps["@Mir_r"](np.linspace(0, 1, 256))
        assert np.allclose(reverse, forward[::-1])

    def test_stock_catalog_is_untouched(self):
        from _pva.base.colormaps import colormap_names

        register_overlay([_cm("Cat")])
        assert not any(n.startswith("@") for n in colormap_names())

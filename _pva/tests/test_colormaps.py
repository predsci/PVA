"""Tests for base/colormaps.py (C1: the grouped colormap catalog).

Headless -- calls matplotlib/sunpy through the module's own lazy
imports; no Qt or pyvista involved.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pytest

from _pva.base import colormaps as colormaps_module
from _pva.base.colormaps import (
    colormap_catalog,
    colormap_names,
    compose_cmap,
    is_colormap,
)

#: Exact category order (SCHEMA § Global settings).
_EXPECTED_ORDER = (
    "Perceptually uniform",
    "Sequential",
    "Sequential (2)",
    "Diverging",
    "Cyclic",
    "Qualitative",
    "Miscellaneous",
)

#: A representative sample from each hardcoded category -- present
#: regardless of the installed matplotlib version (every entry is a
#: long-standing, stable matplotlib colormap name).
_EXPECTED_MEMBERS = {
    "Perceptually uniform": {"viridis", "plasma", "inferno", "magma", "cividis"},
    "Sequential": {"Greys", "Blues", "YlOrRd"},
    "Sequential (2)": {"gray", "hot", "cool"},
    "Diverging": {"PiYG", "RdBu", "coolwarm", "seismic"},
    "Cyclic": {"twilight", "hsv"},
    "Qualitative": {"tab10", "Set1", "Paired"},
    "Miscellaneous": {"jet", "turbo", "rainbow"},
}

_ALIASES = {"Grays", "grey", "gist_grey", "gist_yerg"}


class TestCategoryOrderAndContents:
    def test_hardcoded_categories_appear_in_order(self):
        headers = [header for header, _names in colormap_catalog()]
        # Every expected header is present, in the declared order
        # (SunPy / Other may or may not follow, version-dependent).
        expected_iter = iter(_EXPECTED_ORDER)
        target = next(expected_iter)
        for header in headers:
            if header == target:
                try:
                    target = next(expected_iter)
                except StopIteration:
                    break
        else:
            pytest.fail(f"not all expected headers found in order: {headers}")

    def test_representative_members_present(self):
        by_header = dict(colormap_catalog())
        for header, expected in _EXPECTED_MEMBERS.items():
            assert header in by_header, header
            assert expected <= set(by_header[header]), header

    def test_aliases_never_appear(self):
        for _header, names in colormap_catalog():
            assert not (_ALIASES & set(names))


class TestEveryNameRegistered:
    def test_every_catalog_name_is_a_registered_colormap(self):
        for name in colormap_names():
            assert name in matplotlib.colormaps, name

    def test_every_name_r_resolves(self):
        for name in colormap_names():
            assert f"{name}_r" in matplotlib.colormaps, name


class TestSunpyCategory:
    def test_sunpy_category_present_when_importable(self):
        pytest.importorskip("sunpy.visualization.colormaps")
        headers = [header for header, _names in colormap_catalog()]
        assert "SunPy instruments" in headers

    def test_sunpy_category_is_sorted(self):
        pytest.importorskip("sunpy.visualization.colormaps")
        by_header = dict(colormap_catalog())
        names = by_header.get("SunPy instruments")
        if names is not None:
            assert list(names) == sorted(names)


class TestNoDuplicates:
    def test_no_name_appears_twice(self):
        names = colormap_names()
        assert len(names) == len(set(names))


class TestCustomNamesStayOut:
    def test_registered_custom_colormap_never_enters_the_catalog(self):
        # A library '@name' registered with matplotlib before the
        # catalog is first built must not be swept into "Other": the
        # catalog is cached for the process, so it would outlive the
        # colormap's deletion and the picker would then resolve a name
        # that no longer exists.
        from matplotlib.colors import ListedColormap

        name = "@catalog_probe"
        matplotlib.colormaps.register(ListedColormap(["#000000", "#ffffff"]), name=name)
        colormap_catalog.cache_clear()
        try:
            assert name not in colormap_names()
            assert not any(n.startswith("@") for n in colormap_names())
        finally:
            matplotlib.colormaps.unregister(name)
            colormap_catalog.cache_clear()


class TestIsColormap:
    def test_known_name(self):
        assert is_colormap("viridis") is True

    def test_unknown_name(self):
        assert is_colormap("not_a_real_colormap") is False


class TestPsiCategory:
    def test_psi_category_matches_bundled_stems(self):
        psi_dir = Path(colormaps_module.__file__).parent / "psi_palettes"
        expected = {f"psi_{p.stem}" for p in psi_dir.glob("*.dat")}
        assert expected, "no .dat fixtures found under _pva/base/psi_palettes"
        by_header = dict(colormap_catalog())
        assert "PSI" in by_header
        assert set(by_header["PSI"]) == expected

    def test_psi_category_before_sunpy(self):
        pytest.importorskip("sunpy.visualization.colormaps")
        headers = [header for header, _names in colormap_catalog()]
        assert headers.index("PSI") < headers.index("SunPy instruments")

    def test_psi_blue_red_registered_with_first_row_dropped_and_1024_entries(self):
        assert "psi_blue_red" in matplotlib.colormaps
        assert "psi_blue_red_r" in matplotlib.colormaps
        cmap = matplotlib.colormaps["psi_blue_red"]
        assert cmap.N == 1024
        # blue_red.dat's dropped first row is white (255, 255, 255) --
        # the map's own first sample must not be white.
        assert tuple(cmap(0.0)[:3]) != (1.0, 1.0, 1.0)

    def test_is_colormap_and_compose_cmap(self):
        assert is_colormap("psi_blue_red") is True
        assert compose_cmap("psi_blue_red", True) == "psi_blue_red_r"


class TestPsiCategoryMalformedFile:
    def test_malformed_file_is_skipped_with_a_warning_rest_still_load(
        self, tmp_path, monkeypatch, caplog
    ):
        (tmp_path / "good.dat").write_text(
            "10 20 30\n40 50 60\n70 80 90\n100 110 120\n130 140 150\n"
        )
        (tmp_path / "bad.dat").write_text("not a valid palette file\n")

        monkeypatch.setattr(colormaps_module, "_psi_palettes_dir", lambda: tmp_path)

        with caplog.at_level("WARNING", logger="_pva.base.colormaps"):
            names = colormaps_module._psi_category()

        assert names == ("psi_good",)
        assert "psi_good" in matplotlib.colormaps
        assert "psi_bad" not in matplotlib.colormaps
        assert any("bad.dat" in record.getMessage() for record in caplog.records)


class TestComposeCmap:
    def test_blank_is_none(self):
        assert compose_cmap(None, False) is None
        assert compose_cmap(None, True) is None
        assert compose_cmap("", True) is None

    def test_no_reverse_passes_through(self):
        assert compose_cmap("viridis", False) == "viridis"
        assert compose_cmap("viridis_r", False) == "viridis_r"

    def test_reverse_appends_suffix(self):
        assert compose_cmap("viridis", True) == "viridis_r"

    def test_reverse_toggles_existing_suffix_off(self):
        assert compose_cmap("viridis_r", True) == "viridis"

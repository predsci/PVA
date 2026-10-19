"""Tests for the Geometry engine (N-D HDF datasets sharing a point
layout, read into a point stack or `FieldLines`) and the Geometry File
reader node.

All fixtures are small synthetic HDF5 files written directly via
h5py -- no real PSI data is needed except the opt-in integration test
at the bottom, which runs only when the psi-data-utils example
fieldline file is cached on disk.
"""

from __future__ import annotations

from pathlib import Path

import astropy.units as u
import h5py
import numpy as np
import pytest

from _pva.base import EngineError, EvaluationError, FieldLines, StackDataset
from _pva.base.engines.geometry_file import GeometryEngine
from _pva.base.geometry import xyz_to_rtp
from _pva.base.nodes.abc import Kind
from _pva.base.nodes.materializers import ReadNode
from _pva.base.nodes.readers import GeometryFileNode, _FileSourceMixin

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def geom_points_h5(tmp_path: Path) -> Path:
    """A rank-2 point stack: ``pts`` (4, 3) with distinguishable
    r/t/p columns, a matching ``val``/``val2`` value array each, and a
    mismatched-length ``bad`` array."""
    path = tmp_path / "points.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset(
            "pts",
            data=np.array(
                [
                    [10.0, 0.1, 0.5],
                    [20.0, 0.2, 0.6],
                    [30.0, 0.3, 0.7],
                    [40.0, 0.4, 0.8],
                ]
            ),
        )
        f.create_dataset("val", data=np.array([100.0, 200.0, 300.0, 400.0]))
        f.create_dataset("bad", data=np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
        f.create_dataset("val2", data=np.array([1000.0, 2000.0, 3000.0, 4000.0]))
    return path


@pytest.fixture()
def geom_lines_h5(tmp_path: Path) -> Path:
    """A rank-3 field-line bundle: ``lines`` (4, 5, 3) -- M and N both
    differ from 3 so the length-3 axis is unambiguous -- one line's
    (index 1) last point NaN-padded, plus a matching ``vals`` (4, 5)
    value array."""
    path = tmp_path / "lines.h5"
    lines = np.empty((4, 5, 3))
    for m in range(4):
        for n in range(5):
            lines[m, n, 0] = 100.0 + m
            lines[m, n, 1] = 0.1 * m + 0.01 * n
            lines[m, n, 2] = 0.2 * m + 0.01 * n
    lines[1, 4, :] = np.nan
    vals = np.arange(20.0).reshape(4, 5)
    with h5py.File(path, "w") as f:
        f.create_dataset("lines", data=lines)
        f.create_dataset("vals", data=vals)
    return path


@pytest.fixture()
def geom_xyz_h5(tmp_path: Path) -> Path:
    """A (3, N) Cartesian layout -- the length-3 axis sits first
    (axis 0), exercising auto-detection away from the last axis."""
    path = tmp_path / "xyz.h5"
    x = np.array([1.0, 0.0, 0.0, 1.0, 2.0])
    y = np.array([0.0, 1.0, 0.0, 1.0, 0.0])
    z = np.array([0.0, 0.0, 1.0, 1.0, 2.0])
    with h5py.File(path, "w") as f:
        f.create_dataset("xyzcol", data=np.stack((x, y, z), axis=0))
    return path


@pytest.fixture()
def geom_ambiguous_h5(tmp_path: Path) -> Path:
    """A (3, 3) dataset: both axes are candidate length-3 axes."""
    path = tmp_path / "ambiguous.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("amb", data=np.arange(9.0).reshape(3, 3))
    return path


# ---------------------------------------------------------------------------
# Engine: metadata / dataset listing
# ---------------------------------------------------------------------------


class TestGeometryEngineMetadata:
    def test_dataset_names_lists_all_ranks(self, geom_points_h5, geom_lines_h5):
        points_engine = GeometryEngine(geom_points_h5, geometry="pts")
        assert set(points_engine.dataset_names()) == {"pts", "val", "bad", "val2"}

        lines_engine = GeometryEngine(geom_lines_h5, geometry="lines")
        assert set(lines_engine.dataset_names()) == {"lines", "vals"}

    def test_unknown_angle_unit_raises(self, geom_points_h5):
        with pytest.raises(EngineError, match="angle_unit"):
            GeometryEngine(geom_points_h5, geometry="pts", angle_unit="bogus")


# ---------------------------------------------------------------------------
# Engine: readall (points / lines)
# ---------------------------------------------------------------------------


class TestGeometryEngineReadall:
    def test_points_rtp_readall(self, geom_points_h5):
        engine = GeometryEngine(geom_points_h5, geometry="pts", values=("val",))
        out = engine.call("readall")
        assert isinstance(out, StackDataset)
        assert not isinstance(out, FieldLines)
        assert out.r.unit == u.R_sun
        np.testing.assert_allclose(out.r.value, [10.0, 20.0, 30.0, 40.0])
        np.testing.assert_allclose(out.t.value, [0.1, 0.2, 0.3, 0.4])
        np.testing.assert_allclose(out.p.value, [0.5, 0.6, 0.7, 0.8])
        np.testing.assert_allclose(
            out.values["val"].value, [100.0, 200.0, 300.0, 400.0]
        )

    def test_length_unit_converts_radii_to_r_sun(self, geom_points_h5):
        """A non-default ``unit`` must change the numbers, not just the
        tag: consumers read ``r.value`` as solar radii."""
        engine = GeometryEngine(geom_points_h5, geometry="pts", unit="km")
        out = engine.call("readall")
        assert out.r.unit == u.R_sun
        expected = (np.array([10.0, 20.0, 30.0, 40.0]) * u.km).to_value(u.R_sun)
        np.testing.assert_allclose(out.r.value, expected)
        assert out.r.value[0] < 1e-3  # 10 km is a tiny fraction of a solar radius

    def test_length_unit_applies_to_cartesian_columns(self, geom_xyz_h5):
        engine = GeometryEngine(
            geom_xyz_h5, geometry="xyzcol", components="x,y,z", unit="AU"
        )
        out = engine.call("readall")
        assert out.r.unit == u.R_sun
        x = np.array([1.0, 0.0, 0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 0.0, 1.0, 0.0])
        z = np.array([0.0, 0.0, 1.0, 1.0, 2.0])
        expected = (xyz_to_rtp(np.stack((x, y, z), axis=0))[0] * u.AU).to_value(u.R_sun)
        np.testing.assert_allclose(out.r.value, expected)

    def test_lines_readall_is_fieldlines_with_nan_padding(self, geom_lines_h5):
        engine = GeometryEngine(geom_lines_h5, geometry="lines", values=("vals",))
        out = engine.call("readall")
        assert isinstance(out, FieldLines)
        assert out.r.shape == (4, 5)
        assert not np.isfinite(out.r.value[1, 4])
        assert not np.isfinite(out.t.value[1, 4])
        assert not np.isfinite(out.p.value[1, 4])
        assert np.all(np.isfinite(out.r.value[:1]))
        assert np.all(np.isfinite(out.r.value[2:]))
        assert np.all(np.isfinite(out.r.value[1, :4]))
        assert out.values["vals"].shape == (4, 5)

    def test_xyz_columns_convert_to_rtp(self, geom_xyz_h5):
        engine = GeometryEngine(geom_xyz_h5, geometry="xyzcol", components="x,y,z")
        out = engine.call("readall")
        x = np.array([1.0, 0.0, 0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 0.0, 1.0, 0.0])
        z = np.array([0.0, 0.0, 1.0, 1.0, 2.0])
        expected = xyz_to_rtp(np.stack((x, y, z), axis=0))
        assert out.r.unit == u.R_sun
        np.testing.assert_allclose(out.r.value, expected[0])
        np.testing.assert_allclose(out.t.value, expected[1])
        np.testing.assert_allclose(out.p.value, expected[2])

    def test_components_permutation(self, geom_points_h5):
        engine = GeometryEngine(geom_points_h5, geometry="pts", components="p,t,r")
        out = engine.call("readall")
        np.testing.assert_allclose(out.r.value, [0.5, 0.6, 0.7, 0.8])
        np.testing.assert_allclose(out.t.value, [0.1, 0.2, 0.3, 0.4])
        np.testing.assert_allclose(out.p.value, [10.0, 20.0, 30.0, 40.0])

    def test_angle_unit_deg(self, geom_points_h5):
        engine = GeometryEngine(geom_points_h5, geometry="pts", angle_unit="deg")
        out = engine.call("readall")
        np.testing.assert_allclose(out.r.value, [10.0, 20.0, 30.0, 40.0])
        np.testing.assert_allclose(out.t.value, np.deg2rad([0.1, 0.2, 0.3, 0.4]))
        np.testing.assert_allclose(out.p.value, np.deg2rad([0.5, 0.6, 0.7, 0.8]))

    def test_axis_autodetect_and_override(self, geom_ambiguous_h5):
        ambiguous = GeometryEngine(geom_ambiguous_h5, geometry="amb")
        with pytest.raises(EngineError, match=r"multiple axes.*\(0, 1\)"):
            ambiguous.call("readall")

        resolved = GeometryEngine(geom_ambiguous_h5, geometry="amb", axis=0)
        out = resolved.call("readall")
        assert isinstance(out, StackDataset)
        assert out.r.shape == (3,)

    def test_value_shape_mismatch_errors(self, geom_points_h5):
        engine = GeometryEngine(geom_points_h5, geometry="pts", values=("bad",))
        with pytest.raises(EngineError, match="bad"):
            engine.call("readall")

    def test_bad_components_string_errors(self, geom_points_h5):
        engine = GeometryEngine(geom_points_h5, geometry="pts", components="a,b,c")
        with pytest.raises(EngineError, match="permutation"):
            engine.call("readall")

    def test_bad_unit_string_errors(self, geom_points_h5):
        engine = GeometryEngine(geom_points_h5, geometry="pts", unit="not-a-unit")
        with pytest.raises(EngineError, match="not-a-unit"):
            engine.call("readall")

    def test_only_readall(self, geom_points_h5):
        engine = GeometryEngine(geom_points_h5, geometry="pts")
        with pytest.raises(EngineError, match="readall"):
            engine.call("interpolate")
        with pytest.raises(EngineError, match="unknown parameters"):
            engine.call("readall", foo=1)


# ---------------------------------------------------------------------------
# Node: registration, domains, engine construction
# ---------------------------------------------------------------------------


class TestGeometryFileNode:
    def test_zero_arg_constructible_and_file_source_mixin(self):
        node = GeometryFileNode()
        assert isinstance(node, _FileSourceMixin)
        assert node.inputs == {}
        assert node.output_kind() == Kind("generator", "reader")

    def test_refresh_domains_narrows_geometry_and_values(
        self, geom_points_h5, geom_lines_h5
    ):
        node = GeometryFileNode()
        node.params.set("path", str(geom_points_h5))
        node.refresh_domains({})
        names = set(node.params["geometry"].choices)
        assert names == {"pts", "val", "bad", "val2"}
        assert set(node.params["values"].choices) == names

        node.params.set("geometry", "pts")
        node.params.set("values", {"val", "bad"})

        node.params.set("path", str(geom_lines_h5))
        node.refresh_domains({})
        assert node.params["geometry"].value is None
        assert not node.params["values"].value
        assert set(node.params["geometry"].choices) == {"lines", "vals"}

    def test_build_engine_orders_values_by_choices(self, geom_points_h5):
        node = GeometryFileNode()
        node.params.set("path", str(geom_points_h5))
        node.refresh_domains({})
        node.params.set("geometry", "pts")
        node.params.set("values", {"val2", "val"})

        engine = node.evaluate({})
        out = engine.call("readall")
        assert list(out.values) == ["val", "val2"]

    def test_directory_mode_reads_by_sequence(self, tmp_path):
        # `{var}` must be present in the pattern even though a single
        # literal quantity name ("line") is the only one configured.
        for seq, offset in enumerate((0.0, 10.0), start=1):
            pts = np.array([[1.0 + offset, 0.1, 0.2], [2.0 + offset, 0.3, 0.4]])
            with h5py.File(tmp_path / f"line{seq:06d}.h5", "w") as f:
                f.create_dataset("pts", data=pts)

        node = GeometryFileNode()
        node.params.set("source", "directory")
        node.params.set("directory", str(tmp_path))
        node.params.set("pattern", "{var}{seq:06d}.h5")
        node.params.set("quantities", [{"name": "line"}])
        node.refresh_domains({})
        assert "pts" in node.params["geometry"].choices
        node.params.set("geometry", "pts")

        from _pva.base.engines.fileset import FileSetEngine

        engine = node.evaluate({})
        assert isinstance(engine, FileSetEngine)
        out = engine.reader("line", 2).call("readall")
        np.testing.assert_allclose(out.r.value, [11.0, 12.0])


# ---------------------------------------------------------------------------
# Read: method='all' dispatch for a GeometryEngine reader
# ---------------------------------------------------------------------------


class TestReadWithGeometryEngine:
    def test_read_method_all_returns_stack_from_geometry_engine(self, geom_points_h5):
        engine = GeometryEngine(geom_points_h5, geometry="pts", values=("val",))
        node = ReadNode()
        out = node.evaluate({"reader": engine})
        assert isinstance(out, StackDataset)
        assert not isinstance(out, FieldLines)

    def test_read_rejects_index_method_for_geometry_engine(self, geom_points_h5):
        engine = GeometryEngine(geom_points_h5, geometry="pts")
        node = ReadNode()
        node.params.set("method", "index")
        with pytest.raises(EvaluationError, match="method='all'"):
            node.evaluate({"reader": engine})
        node.params.set("method", "all")
        out = node.evaluate({"reader": engine})
        assert isinstance(out, StackDataset)


# ---------------------------------------------------------------------------
# Real file (marker: realdata) -- the psi-data-utils Examples/fieldline
# example datafile, both its HDF5 and HDF4 twins.
# ---------------------------------------------------------------------------

_FIELDLINE_H5 = Path("~/Library/Caches/psi/example_datafiles/fieldline.h5").expanduser()
_FIELDLINE_HDF4 = Path(
    "~/Library/Caches/psi/example_datafiles/fieldline.hdf"
).expanduser()


@pytest.mark.realdata
class TestRealFieldlineFile:
    def test_h5_fieldline_reads_as_points(self):
        if not _FIELDLINE_H5.exists():
            pytest.skip(f"real fieldline example datafile not found: {_FIELDLINE_H5}")
        engine = GeometryEngine(_FIELDLINE_H5, geometry="Data")
        out = engine.call("readall")
        assert isinstance(out, StackDataset)
        assert not isinstance(out, FieldLines)
        assert out.r.shape == (2578,)
        assert out.r.unit == u.R_sun
        assert 135.0 <= out.r.value.min() <= out.r.value.max() <= 230.0

    def test_hdf4_fieldline_lists_and_reads_its_dataset(self):
        if not _FIELDLINE_HDF4.exists():
            pytest.skip(
                f"real fieldline HDF4 example datafile not found: {_FIELDLINE_HDF4}"
            )
        engine = GeometryEngine(_FIELDLINE_HDF4, geometry="Data-Set-2")
        assert "Data-Set-2" in engine.dataset_names()
        out = engine.call("readall")
        assert isinstance(out, StackDataset)
        assert out.r.shape == (2578,)

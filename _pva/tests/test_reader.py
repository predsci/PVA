"""Tests for the Reader engine (raw generic backend + the mas
PsiData path) and the ten Reader node types ("readers as
primitives").

All fixtures are small synthetic HDF5 files written directly via h5py
(dimension scales) or psi_io's write functions -- no real MAS data is
needed.  An opt-in integration test at the bottom runs only when real
MAS field files are discoverable.
"""

from __future__ import annotations

from pathlib import Path

import astropy.units as u
import h5py
import numpy as np
import psi_io
import pytest

from _pva.base import GridDataset, StackDataset
from _pva.base.engines.reader import (
    MODES,
    ReaderEngine,
    ReaderMetadata,
    _place_by_name,
    format_mesh,
)
from _pva.base.engines.table import TableEngine
from _pva.base import EngineError, EvaluationError
from _pva.base.nodes.abc import Kind
from _pva.base.nodes.readers import (
    MAS_VARIABLES,
    POT3D_VARIABLES,
    Custom3DFileNode,
    GeometryFileNode,
    HDF1DFileNode,
    LongLatFileNode,
    MapFileNode,
    MASFileNode,
    POT3DFileNode,
    TableCSVNode,
    TableDATNode,
    TableHDFNode,
    _FileSourceMixin,
)
from _pva.base.nodes.materializers import ReadNode, _Upstream
from _pva.base import Array, FileRef
from _pva.base import NODE_REGISTRY
from _pva.base import datafiles
from _pva.base.params import ParamKind
from _pva.tests.helpers import MAS_F as F_MAS
from _pva.tests.helpers import MAS_P as P_MAS
from _pva.tests.helpers import MAS_R as R_MAS
from _pva.tests.helpers import MAS_T as T_MAS

# ---------------------------------------------------------------------------
# Fixtures: synthetic HDF5 files (h5py dimension scales)
# ---------------------------------------------------------------------------

R3 = np.linspace(1.0, 2.0, 5)
T3 = np.linspace(0.0, 3.0, 4)
P3 = np.linspace(0.0, 6.0, 3)
#: Physical-order (nr, nt, np) values, unique per cell.
F3 = np.arange(60, dtype=np.float64).reshape(5, 4, 3)


def _write_raw(
    path: Path,
    data: np.ndarray,
    scales: dict[int, tuple[str, np.ndarray]] | None = None,
) -> None:
    """Write ``data`` to ``path`` as ``"Data"``, attaching one named
    h5py dimension scale per ``scales`` entry (``axis index -> (scale
    dataset name, values)``); axes not in ``scales`` carry no attached
    scale at all."""
    with h5py.File(path, "w") as f:
        dset = f.create_dataset("Data", data=data)
        for axis, (name, values) in (scales or {}).items():
            scale_ds = f.create_dataset(name, data=values)
            dset.dims[axis].attach_scale(scale_ds)


@pytest.fixture()
def raw3d(tmp_path: Path) -> Path:
    path = tmp_path / "raw3d.h5"
    _write_raw(
        path,
        F3,
        {0: ("r_scale", R3), 1: ("t_scale", T3), 2: ("p_scale", P3)},
    )
    return path


@pytest.fixture()
def raw2d(tmp_path: Path) -> Path:
    path = tmp_path / "raw2d.h5"
    f = np.arange(20.0).reshape(5, 4)  # physical (nr, nt)
    _write_raw(path, f, {0: ("r_scale", R3), 1: ("t_scale", T3)})
    return path


@pytest.fixture()
def raw1d(tmp_path: Path) -> Path:
    path = tmp_path / "raw1d.h5"
    _write_raw(path, np.arange(7.0), {0: ("r_scale", np.linspace(0.0, 1.0, 7))})
    return path


@pytest.fixture()
def raw3d_psi(tmp_path: Path) -> Path:
    """A rank-3 raw file written via psi_io's own convention
    (``wrhdf_3d``) -- :meth:`ReaderEngine._call_interpolate` delegates
    to ``psi_io.interpolate_positions_from_hdf`` unchanged
    (interpretation kwargs never apply to interpolate), which reads
    the file's scales through psi_io's own generic mechanism rather
    than the raw backend's ``axes``/``order`` placement -- so this
    fixture matches that reading path exactly, unlike the
    h5py-dimension-scale fixtures (``raw3d`` etc.) written for the raw
    placement pipeline."""
    path = tmp_path / "raw3d_psi.h5"
    psi_io.wrhdf_3d(str(path), R3, T3, P3, np.ascontiguousarray(np.transpose(F3)))
    return path


@pytest.fixture()
def synthetic_pot3d_br(tmp_path: Path) -> Path:
    """A synthetic POT3D ``br`` field file (name-parseable) -- mirrors
    conftest.py's ``synthetic_mas_br`` pattern (same scales/values;
    only the model differs at read time)."""
    path = tmp_path / "br001.h5"
    psi_io.wrhdf_3d(
        str(path), R_MAS, T_MAS, P_MAS, np.ascontiguousarray(np.transpose(F_MAS))
    )
    return path


@pytest.fixture()
def multi_mas(synthetic_mas_br: Path) -> Path:
    """``synthetic_mas_br`` plus a second dataset ('second') sharing its
    scales -- a MAS-model-conformant multi-dataset file (mas mode's
    ``build()`` opens PsiData eagerly, so ``target`` listing needs a
    genuinely MAS-shaped file, unlike the plain-h5py ``multi``
    fixture)."""
    with h5py.File(synthetic_mas_br, "a") as f:
        src = f["Data"]
        second = f.create_dataset("second", data=src[...] * 3.0)
        for i, dim in enumerate(src.dims):
            for scale in dim.values():
                second.dims[i].attach_scale(scale)
    return synthetic_mas_br


@pytest.fixture()
def multi(tmp_path: Path) -> Path:
    """A file holding two datasets ('Data' and 'second') with scales."""
    path = tmp_path / "multi.h5"
    _write_raw(
        path,
        F3,
        {0: ("r_scale", R3), 1: ("t_scale", T3), 2: ("p_scale", P3)},
    )
    with h5py.File(path, "a") as f:
        src = f["Data"]
        second = f.create_dataset("second", data=src[...] * 3.0)
        for i, dim in enumerate(src.dims):
            for scale in dim.values():
                second.dims[i].attach_scale(scale)
    return path


# ---------------------------------------------------------------------------
# Engine: lifecycle and laziness
# ---------------------------------------------------------------------------


class TestEngineLifecycle:
    def test_modes(self):
        assert MODES == ("raw", "mas")
        with pytest.raises(EngineError):
            ReaderEngine("x.h5", mode="bogus")

    def test_build_is_lazy_no_read_calls(self, raw3d, monkeypatch):
        calls = []
        real = psi_io.read_hdf_meta
        monkeypatch.setattr(
            psi_io,
            "read_hdf_meta",
            lambda *a, **k: calls.append(1) or real(*a, **k),
        )
        engine = ReaderEngine(raw3d, axes="r,t,p")
        assert not engine.built
        engine.build()
        assert engine.built
        # The one eager metadata read; no array read yet.
        assert calls == [1]
        engine.dataset_names()
        assert calls == [1]  # cached, not re-read

    def test_build_missing_file_raises(self, tmp_path):
        engine = ReaderEngine(tmp_path / "nope.h5")
        with pytest.raises(EngineError, match="not found"):
            engine.build()

    def test_build_idempotent_and_dispose_twice(self, raw3d, monkeypatch):
        calls = []
        real = psi_io.read_hdf_meta
        monkeypatch.setattr(
            psi_io,
            "read_hdf_meta",
            lambda *a, **k: calls.append(1) or real(*a, **k),
        )
        engine = ReaderEngine(raw3d, axes="r,t,p")
        engine.build()
        engine.build()
        engine.dataset_names()
        assert calls == [1]
        engine.dispose()
        assert not engine.built
        engine.dispose()  # safe twice
        engine.dataset_names()
        assert calls == [1, 1]

    def test_call_rebuilds_after_dispose(self, raw3d):
        engine = ReaderEngine(raw3d, axes="r,t,p")
        engine.build()
        engine.dispose()
        out = engine.call("slice")
        assert isinstance(out, GridDataset)

    def test_dispose_closes_a_live_mas_reader(self, synthetic_mas_br):
        engine = ReaderEngine(synthetic_mas_br, mode="mas")
        engine.build()
        reader = engine._mas_reader()
        assert reader.cached is False  # sanity: nothing loaded yet
        engine.dispose()
        with pytest.raises(TypeError):
            reader.select("Data")  # closed: the file handle is gone

    def test_value_names_mas(self, synthetic_mas_br):
        engine = ReaderEngine(synthetic_mas_br, mode="mas")
        assert engine.value_names == ("br",)

    def test_value_names_raw_scalar(self, raw3d):
        engine = ReaderEngine(raw3d, axes="r,t,p", name="my_field")
        assert engine.value_names == ("my_field",)

    def test_dispose_logs_close_failure(self, synthetic_mas_br, monkeypatch):
        engine = ReaderEngine(synthetic_mas_br, mode="mas")
        engine.build()

        class _Boom:
            def close(self):
                raise OSError("disk unplugged")

        monkeypatch.setattr(engine, "_reader", _Boom())
        with pytest.warns(UserWarning, match="close failed"):
            engine.dispose()


# ---------------------------------------------------------------------------
# Engine: domains (raw + mas, remesh independently cached)
# ---------------------------------------------------------------------------


class TestEngineDomains:
    def test_dataset_names(self, raw3d):
        engine = ReaderEngine(raw3d, axes="r,t,p")
        assert engine.dataset_names() == ("Data",)

    def test_axis_domains(self, raw3d):
        engine = ReaderEngine(raw3d, axes="r,t,p")
        domains = engine.axis_domains()
        assert [d.name for d in domains] == ["r", "t", "p"]
        assert [d.size for d in domains] == [5, 4, 3]
        assert domains[0].lo == pytest.approx(1.0)
        assert domains[0].hi == pytest.approx(2.0)
        assert domains[2].hi == pytest.approx(6.0)
        assert all(d.unit is None for d in domains)

    def test_axis_domains_mas_units(self, synthetic_mas_br):
        engine = ReaderEngine(synthetic_mas_br, mode="mas")
        domains = engine.axis_domains()
        assert domains[0].unit == psi_io.PSI_rsun
        assert domains[1].unit == psi_io.PSI_angle
        assert [d.size for d in domains] == [6, 4, 5]

    def test_axis_domains_mas_remesh_independent_slots(self, synthetic_mas_br):
        # remesh is a per-call flag, not engine identity -- both
        # domain slots are independently cached on ONE engine instance.
        engine = ReaderEngine(synthetic_mas_br, mode="mas")
        staggered = engine.axis_domains(remesh=False)
        remeshed = engine.axis_domains(remesh=True)
        assert [d.size for d in staggered] == [6, 4, 5]
        assert [d.size for d in remeshed] == [5, 4, 5]
        assert remeshed[0].lo == pytest.approx(0.5 * (R_MAS[0] + R_MAS[1]))
        assert remeshed[0].hi == pytest.approx(0.5 * (R_MAS[-2] + R_MAS[-1]))
        assert remeshed[0].unit == psi_io.PSI_rsun
        assert remeshed[1].lo == pytest.approx(T_MAS[0])
        # Re-fetching each slot returns the same cached tuples.
        assert engine.axis_domains(remesh=False) is staggered
        assert engine.axis_domains(remesh=True) is remeshed

    def test_build_prewarms_both_remesh_slots_for_rank3_mas(self, synthetic_mas_br):
        engine = ReaderEngine(synthetic_mas_br, mode="mas")
        engine.build()
        assert set(engine._domains) == {False, True}

    def test_axis_domains_rank1(self, raw1d):
        engine = ReaderEngine(raw1d, axes="r")
        domains = engine.axis_domains()
        assert len(domains) == 1
        assert domains[0].size == 7

    def test_unknown_target_raises(self, raw3d):
        engine = ReaderEngine(raw3d, axes="r,t,p")
        with pytest.raises(EngineError, match="no dataset"):
            engine.axis_domains("nope")


# ---------------------------------------------------------------------------
# Engine: slice (index space) -- raw generic backend
# ---------------------------------------------------------------------------


class TestSlice:
    def test_full_read_grid(self, raw3d):
        engine = ReaderEngine(raw3d, axes="r,t,p")
        out = engine.call("slice")
        assert isinstance(out, GridDataset)
        assert out.shape == (5, 4, 3)
        assert out.variant == "scalar"
        assert list(out.values) == ["Data"]
        np.testing.assert_allclose(out.component("values").value, F3)
        np.testing.assert_allclose(out.r.value, R3)
        np.testing.assert_allclose(out.t.value, T3)
        np.testing.assert_allclose(out.p.value, P3)
        assert out.component("values").unit == u.dimensionless_unscaled

    def test_windows_inclusive(self, raw3d):
        engine = ReaderEngine(raw3d, axes="r,t,p")
        out = engine.call("slice", r=(1, 3), t=(2, 2))
        assert out.shape == (3, 1, 3)
        np.testing.assert_allclose(out.component("values").value, F3[1:4, 2:3, :])
        np.testing.assert_allclose(out.r.value, R3[1:4])
        np.testing.assert_allclose(out.t.value, T3[2:3])

    def test_scales_false_returns_array(self, raw3d):
        engine = ReaderEngine(raw3d, axes="r,t,p")
        out = engine.call("slice", r=(0, 1), scales=False)
        assert isinstance(out, Array)
        assert out.shape == (2, 4, 3)
        np.testing.assert_allclose(out.quantity.value, F3[0:2])

    def test_dtype_preserved(self, tmp_path):
        path = tmp_path / "f32.h5"
        f32 = F3.astype(np.float32)
        _write_raw(
            path, f32, {0: ("r_scale", R3), 1: ("t_scale", T3), 2: ("p_scale", P3)}
        )
        out = ReaderEngine(path, axes="r,t,p").call("slice", scales=False)
        assert out.dtype == np.float32

    def test_target_selection(self, multi):
        engine = ReaderEngine(multi, axes="r,t,p", target="second")
        assert set(engine.dataset_names()) == {"Data", "second"}
        out = engine.call("slice", r=(0, 1))
        assert list(out.values) == ["second"]
        np.testing.assert_allclose(out.component("values").value, F3[0:2] * 3.0)
        bad = ReaderEngine(multi, axes="r,t,p", target="nope")
        with pytest.raises(EngineError, match="no dataset"):
            bad.call("slice")

    def test_target_is_engine_config_not_a_call_kwarg(self, multi):
        engine = ReaderEngine(multi, axes="r,t,p")
        with pytest.raises(EngineError, match="unknown parameters"):
            engine.call("slice", target="second")

    def test_rank1_padded_grid(self, raw1d):
        engine = ReaderEngine(raw1d, axes="r")
        out = engine.call("slice")
        assert isinstance(out, GridDataset)
        assert out.shape == (7, 1, 1)
        np.testing.assert_allclose(
            out.component("values").value.ravel(), np.arange(7.0)
        )
        out2 = engine.call("slice", r=(2, 4), scales=False)
        assert isinstance(out2, Array)
        assert out2.shape == (3,)

    def test_rank2_padded_grid(self, raw2d):
        engine = ReaderEngine(raw2d, axes="r,t")
        out = engine.call("slice", r=(1, 2))
        assert out.shape == (2, 4, 1)
        np.testing.assert_allclose(out.r.value, R3[1:3])

    def test_window_beyond_rank_raises(self, raw2d):
        engine = ReaderEngine(raw2d, axes="r,t")
        with pytest.raises(EngineError, match="rank 2"):
            engine.call("slice", p=(0, 1))

    def test_bad_windows_raise(self, raw3d):
        engine = ReaderEngine(raw3d, axes="r,t,p")
        with pytest.raises(EngineError, match="outside"):
            engine.call("slice", r=(0, 5))
        with pytest.raises(EngineError, match="integers"):
            engine.call("slice", r=(0.5, 2.0))
        with pytest.raises(EngineError, match="pair"):
            engine.call("slice", r=(1, 2, 3))

    def test_unknown_routine_and_kwargs(self, raw3d):
        engine = ReaderEngine(raw3d, axes="r,t,p")
        with pytest.raises(EngineError, match="no routine"):
            engine.call("bogus")
        with pytest.raises(EngineError, match="unknown parameters"):
            engine.call("slice", bogus=1)
        with pytest.raises(EngineError, match="unknown parameters"):
            engine.call("readall", r=(0, 1))

    def test_remesh_is_a_legal_kwarg_and_ignored_on_raw(self, raw3d):
        engine = ReaderEngine(raw3d, axes="r,t,p")
        plain = engine.call("readall")
        remeshed = engine.call("readall", remesh=True)
        np.testing.assert_allclose(
            plain.component("values").value, remeshed.component("values").value
        )

    def test_readall_is_windowless_slice(self, raw3d):
        engine = ReaderEngine(raw3d, axes="r,t,p")
        out = engine.call("readall")
        assert isinstance(out, GridDataset)
        assert out.shape == (5, 4, 3)
        np.testing.assert_allclose(out.component("values").value, F3)


# ---------------------------------------------------------------------------
# Engine: constructor guards (mode-specific kwargs)
# ---------------------------------------------------------------------------


class TestEngineGuards:
    def test_raw_rejects_mas_only_kwargs(self, raw3d):
        with pytest.raises(EngineError, match="mas"):
            ReaderEngine(raw3d, mode="raw", mesh="mm")
        with pytest.raises(EngineError, match="mas"):
            ReaderEngine(raw3d, mode="raw", scalar=True)
        with pytest.raises(EngineError, match="mas"):
            ReaderEngine(raw3d, mode="raw", model="pot3d")
        ReaderEngine(raw3d, mode="raw", model="mas")  # the default: no error

    def test_mas_rejects_part_g_kwargs(self, synthetic_mas_br):
        with pytest.raises(EngineError, match="raw"):
            ReaderEngine(synthetic_mas_br, mode="mas", scales_mode="index")
        with pytest.raises(EngineError, match="raw"):
            ReaderEngine(synthetic_mas_br, mode="mas", scale_overrides={"r": "x"})
        with pytest.raises(EngineError, match="raw"):
            ReaderEngine(synthetic_mas_br, mode="mas", components="first")
        with pytest.raises(EngineError, match="raw"):
            ReaderEngine(synthetic_mas_br, mode="mas", convention="longlat")

    def test_blank_unit_mesh_overrides_ignored(self, synthetic_mas_br):
        engine = ReaderEngine(synthetic_mas_br, mode="mas", unit="", mesh="")
        out = engine.call("slice")
        assert out.component("values").unit == psi_io.MAS_b


# ---------------------------------------------------------------------------
# Engine: vslice (value space)
# ---------------------------------------------------------------------------


class TestVSlice:
    def test_value_window(self, raw3d):
        engine = ReaderEngine(raw3d, axes="r,t,p")
        out = engine.call("vslice", r=(1.2, 1.6))
        assert out.r.value.min() <= 1.2 and out.r.value.max() >= 1.2

    def test_dimensionless_quantity_ok_others_raise(self, raw3d):
        engine = ReaderEngine(raw3d, axes="r,t,p")
        out = engine.call("vslice", r=u.Quantity([1.2, 1.6]))
        assert isinstance(out, GridDataset)
        with pytest.raises(EngineError, match="no unit metadata"):
            engine.call("vslice", r=u.Quantity([1.2, 1.6], u.km))

    def test_point_window_interpolates(self, raw3d):
        out = ReaderEngine(raw3d, axes="r,t,p").call("vslice", r=(1.1, 1.1))
        assert out.shape == (1, 4, 3)
        np.testing.assert_allclose(out.r.value, [1.1])
        np.testing.assert_allclose(
            out.component("values").value, F3[0:1] + 0.4 * (F3[1:2] - F3[0:1])
        )

    def test_point_window_on_grid_point(self, raw3d):
        out = ReaderEngine(raw3d, axes="r,t,p").call("vslice", r=(1.25, 1.25))
        assert out.shape == (1, 4, 3)
        np.testing.assert_allclose(out.r.value, [1.25])
        np.testing.assert_allclose(out.component("values").value, F3[1:2])

    def test_two_point_axes(self, raw3d):
        out = ReaderEngine(raw3d, axes="r,t,p").call(
            "vslice", r=(1.1, 1.1), t=(0.5, 0.5)
        )
        assert out.shape == (1, 1, 3)
        wr = 0.4
        wt = 0.5  # T3 step is 1.0
        expected = np.zeros((1, 1, 3))
        for ir, fr in ((0, 1 - wr), (1, wr)):
            for it, ft in ((0, 1 - wt), (1, wt)):
                expected += fr * ft * F3[ir : ir + 1, it : it + 1, :]
        np.testing.assert_allclose(out.component("values").value, expected)

    def test_point_window_out_of_range_clamps(self, raw3d):
        engine = ReaderEngine(raw3d, axes="r,t,p")
        low = engine.call("vslice", r=(0.5, 0.5))
        assert low.shape == (1, 4, 3)
        np.testing.assert_allclose(low.component("values").value, F3[0:1])
        np.testing.assert_allclose(low.r.value, [1.0])
        high = engine.call("vslice", r=(3.0, 3.0))
        np.testing.assert_allclose(high.component("values").value, F3[4:5])
        np.testing.assert_allclose(high.r.value, [2.0])

    def test_point_window_scales_false(self, raw3d):
        out = ReaderEngine(raw3d, axes="r,t,p").call(
            "vslice", r=(1.1, 1.1), scales=False
        )
        assert isinstance(out, Array)
        assert out.shape == (1, 4, 3)
        np.testing.assert_allclose(
            out.quantity.value, F3[0:1] + 0.4 * (F3[1:2] - F3[0:1])
        )

    def test_non_point_window_still_covers(self, raw3d):
        out = ReaderEngine(raw3d, axes="r,t,p").call("vslice", r=(1.1, 1.3))
        assert out.shape == (3, 4, 3)

    def test_point_window_descending_scale(self, tmp_path):
        path = tmp_path / "desc.h5"
        _write_raw(
            path,
            F3[::-1].copy(),
            {0: ("r_scale", R3[::-1].copy()), 1: ("t_scale", T3), 2: ("p_scale", P3)},
        )
        out = ReaderEngine(path, axes="r,t,p").call("vslice", r=(1.1, 1.1))
        assert out.shape == (1, 4, 3)
        np.testing.assert_allclose(out.r.value, [1.1])
        np.testing.assert_allclose(
            out.component("values").value, F3[0:1] + 0.4 * (F3[1:2] - F3[0:1])
        )


# ---------------------------------------------------------------------------
# Engine: MAS mode (staggering, units, remesh per call)
# ---------------------------------------------------------------------------


class TestMASMode:
    def test_slice_native_units_and_name(self, synthetic_mas_br):
        engine = ReaderEngine(synthetic_mas_br, mode="mas")
        out = engine.call("slice")
        assert isinstance(out, GridDataset)
        assert out.shape == (6, 4, 5)
        assert list(out.values) == ["br"]
        assert out.component("values").unit == psi_io.MAS_b
        assert out.r.unit == psi_io.PSI_rsun
        assert out.t.unit == psi_io.PSI_angle
        np.testing.assert_allclose(out.component("values").value, F_MAS)
        np.testing.assert_allclose(out.r.value, R_MAS)

    def test_remesh_averages_half_axis(self, synthetic_mas_br):
        engine = ReaderEngine(synthetic_mas_br, mode="mas")
        out = engine.call("slice", remesh=True)
        assert out.shape == (5, 4, 5)
        np.testing.assert_allclose(
            out.component("values").value, 0.5 * (F_MAS[:-1] + F_MAS[1:])
        )
        np.testing.assert_allclose(out.r.value, 0.5 * (R_MAS[:-1] + R_MAS[1:]))
        np.testing.assert_allclose(out.t.value, T_MAS)

    def test_remesh_false_keeps_stagger(self, synthetic_mas_br):
        engine = ReaderEngine(synthetic_mas_br, mode="mas")
        out = engine.call("slice", remesh=False)
        assert out.shape == (6, 4, 5)

    def test_one_engine_serves_both_remesh_states(self, synthetic_mas_br):
        # R9/A1: remesh is a per-call flag -- the same engine object
        # answers both without a rebuild.
        engine = ReaderEngine(synthetic_mas_br, mode="mas")
        staggered = engine.call("slice", remesh=False)
        remeshed = engine.call("slice", remesh=True)
        assert staggered.shape == (6, 4, 5)
        assert remeshed.shape == (5, 4, 5)

    def test_slice_window(self, synthetic_mas_br):
        engine = ReaderEngine(synthetic_mas_br, mode="mas")
        out = engine.call("slice", r=(1, 3), t=(0, 0))
        assert out.shape == (3, 1, 5)
        np.testing.assert_allclose(out.component("values").value, F_MAS[1:4, 0:1, :])

    def test_vslice_unit_conversion(self, synthetic_mas_br):
        engine = ReaderEngine(synthetic_mas_br, mode="mas")
        out_deg = engine.call("vslice", p=u.Quantity([90.0, 270.0], u.deg))
        out_rad = engine.call("vslice", p=(np.pi / 2.0, 3.0 * np.pi / 2.0))
        np.testing.assert_allclose(out_deg.p.value, out_rad.p.value)
        assert out_deg.p.size < P_MAS.size

    def test_vslice_point_window(self, synthetic_mas_br):
        engine = ReaderEngine(synthetic_mas_br, mode="mas")
        out = engine.call("vslice", r=(1.25, 1.25))
        assert out.shape == (1, 4, 5)
        np.testing.assert_allclose(out.r.value, [1.25])
        np.testing.assert_allclose(
            out.component("values").value,
            0.75 * F_MAS[1:2] + 0.25 * F_MAS[2:3],
        )

    def test_vslice_point_window_units(self, synthetic_mas_br):
        engine = ReaderEngine(synthetic_mas_br, mode="mas")
        plain = engine.call("vslice", r=(1.25, 1.25))
        quant = engine.call(
            "vslice", r=u.Quantity([1.25, 1.25], psi_io.PSI_rsun)
        )
        np.testing.assert_allclose(
            quant.component("values").value, plain.component("values").value
        )
        np.testing.assert_allclose(quant.r.value, [1.25])
        deg = engine.call("vslice", p=u.Quantity([90.0, 90.0], u.deg))
        rad = engine.call("vslice", p=(np.pi / 2.0, np.pi / 2.0))
        assert deg.shape[2] == 1
        np.testing.assert_allclose(deg.p.value, rad.p.value)
        np.testing.assert_allclose(
            deg.component("values").value, rad.component("values").value
        )

    def test_mas_vslice_point_window_reaches_psi_io_as_scalar(
        self, synthetic_mas_br
    ):
        engine = ReaderEngine(synthetic_mas_br, mode="mas")
        engine.build()
        reader = engine._reader
        real_vslice = reader.vslice
        vslice_args = []

        def spy_vslice(*args, **kwargs):
            vslice_args.append(args)
            return real_vslice(*args, **kwargs)

        reader.vslice = spy_vslice
        engine.call("vslice", r=(1.25, 1.25))
        assert vslice_args[0][0] == 1.25
        assert not isinstance(vslice_args[0][0], tuple)

    def test_vslice_bad_unit_raises(self, synthetic_mas_br):
        engine = ReaderEngine(synthetic_mas_br, mode="mas")
        with pytest.raises(EngineError, match="cannot convert"):
            engine.call("vslice", r=u.Quantity([1.0, 2.0], u.s))

    def test_scales_false(self, synthetic_mas_br):
        engine = ReaderEngine(synthetic_mas_br, mode="mas")
        out = engine.call("slice", scales=False, remesh=True)
        assert isinstance(out, Array)
        assert out.shape == (5, 4, 5)
        assert out.quantity.unit == psi_io.MAS_b

    def test_mas_vslice_passes_bounds_error_false(self, synthetic_mas_br):
        engine = ReaderEngine(synthetic_mas_br, mode="mas")
        engine.build()
        reader = engine._reader
        real_vslice = reader.vslice
        vslice_calls = []

        def spy_vslice(*args, **kwargs):
            vslice_calls.append(kwargs)
            return real_vslice(*args, **kwargs)

        reader.vslice = spy_vslice
        engine.call("vslice", r=(1.0, 1.5))
        assert vslice_calls[0]["bounds_error"] is False

        real_read = reader.read
        read_calls = []

        def spy_read(*args, **kwargs):
            read_calls.append(kwargs)
            return real_read(*args, **kwargs)

        reader.read = spy_read
        engine.call("slice", r=(0, 2))
        assert "bounds_error" not in read_calls[0]

    def test_metadata_warning_suppressed_only_for_custom(
        self, synthetic_mas_br, recwarn
    ):
        # R14: a custom model's MetaDataWarnings are suppressed.
        custom = ReaderEngine(
            synthetic_mas_br,
            mode="mas",
            model="custom",
            name="br",
            mesh="hmm",
            scalar=True,
            order="F",
            axes="r,t,p",
        )
        custom.build()
        assert not any(
            issubclass(w.category, psi_io.mhd_io.MetaDataWarning) for w in recwarn.list
        )


# ---------------------------------------------------------------------------
# Engine: model-aware metadata kwargs (name/scalar/order/axes)
# ---------------------------------------------------------------------------


class TestScalesParsing:
    def test_comma_string_is_split_and_stripped(self):
        assert ReaderEngine._parse_scales("r, t ,p") == ("r", "t", "p")

    def test_tuple_passes_through(self):
        assert ReaderEngine._parse_scales(("r", "t", "p")) == ("r", "t", "p")

    def test_none_and_blank_stay_none(self):
        assert ReaderEngine._parse_scales(None) is None
        assert ReaderEngine._parse_scales("") is None
        assert ReaderEngine._parse_scales(" , ") is None


# ---------------------------------------------------------------------------
# Engine: scales placed by name (mas mode) vs. raw generic
# ---------------------------------------------------------------------------

#: A 2-D custom file with phi (axis 0) and mu = cos(theta) (axis 1)
#: scales, no radial axis -- mirrors a theta-phi map.
P_PT = np.linspace(0.0, 2.0 * np.pi, 6)
T_PT = np.linspace(-1.0, 1.0, 5)
F_PT = np.arange(30.0, dtype=np.float64).reshape(6, 5)  # physical (p, t)


@pytest.fixture()
def custom2d(tmp_path: Path) -> Path:
    path = tmp_path / "custom2d.h5"
    psi_io.wrhdf_2d(str(path), P_PT, T_PT, np.ascontiguousarray(np.transpose(F_PT)))
    return path


class TestScalesByNameMas:
    @staticmethod
    def _engine(path: Path, axes: str) -> ReaderEngine:
        return ReaderEngine(
            path,
            mode="mas",
            model="custom",
            name="x",
            mesh="mm",
            scalar=True,
            order="F",
            axes=axes,
        )

    def test_names_place_axes_pt(self, custom2d):
        engine = self._engine(custom2d, "p,t")
        out = engine.call("readall")
        assert out.shape == (1, len(T_PT), len(P_PT))
        np.testing.assert_allclose(out.t.value, T_PT)
        np.testing.assert_allclose(out.p.value, P_PT)
        assert out.r.size == 1
        np.testing.assert_allclose(out.component("values").value[0], F_PT.T)

    def test_names_not_positions_drive_placement(self, custom2d):
        engine = self._engine(custom2d, "t,p")
        out = engine.call("readall")
        assert out.shape == (1, len(P_PT), len(T_PT))

    def test_window_by_name_and_missing_axis(self, custom2d):
        engine = self._engine(custom2d, "p,t")
        out = engine.call("slice", t=(1, 3))
        assert out.shape == (1, 3, len(P_PT))
        with pytest.raises(EngineError, match="axis 'r'"):
            engine.call("slice", r=(0, 0))

    def test_unknown_scale_name_raises(self, custom2d):
        engine = self._engine(custom2d, "x,t")
        with pytest.raises(EngineError, match="'x'"):
            engine.call("readall")

    def test_duplicate_scale_name_raises(self):
        data = np.zeros((2, 3))
        scales = [np.zeros(2), np.zeros(3)]
        with pytest.raises(EngineError, match="duplicate"):
            _place_by_name(data, scales, ("r", "r"))


class TestPartGRawGeneric:
    """The raw generic backend's own interpretation surface: ``order``
    / ``axes`` / ``scales_mode`` / ``scale_overrides`` / ``components``
    / ``convention``."""

    def test_raw_mode_stays_positional_by_default(self, raw2d):
        engine = ReaderEngine(raw2d, axes="r,t")
        out = engine.call("slice")
        assert out.shape == (5, 4, 1)
        expected = np.arange(20.0).reshape(5, 4)
        np.testing.assert_allclose(out.component("values").value[:, :, 0], expected)

    def test_order_c_reverses_axes(self, tmp_path):
        # Data stored (p, t, r) -- order='C' + axes='r,t,p' says "axis 0
        # is the *last* declared name".
        path = tmp_path / "orderc.h5"
        f_c = np.transpose(F3)  # (p, t, r)
        _write_raw(
            path, f_c, {0: ("p_scale", P3), 1: ("t_scale", T3), 2: ("r_scale", R3)}
        )
        engine = ReaderEngine(path, order="C", axes="r,t,p")
        out = engine.call("readall")
        assert out.shape == (5, 4, 3)
        np.testing.assert_allclose(out.component("values").value, F3)
        np.testing.assert_allclose(out.r.value, R3)

    def test_unscaled_falls_back_to_index(self, tmp_path):
        path = tmp_path / "unscaled.h5"
        _write_raw(path, F3, {})
        engine = ReaderEngine(path, axes="r,t,p")
        out = engine.call("readall")
        np.testing.assert_allclose(out.r.value, np.arange(5.0))

    def test_partial_scaling_mixes_attached_and_index(self, tmp_path):
        path = tmp_path / "partial.h5"
        _write_raw(path, F3, {1: ("t_scale", T3)})
        engine = ReaderEngine(path, axes="r,t,p")
        out = engine.call("readall")
        np.testing.assert_allclose(out.r.value, np.arange(5.0))
        np.testing.assert_allclose(out.t.value, T3)

    def test_scales_mode_index_ignores_attached_scale(self, raw3d):
        engine = ReaderEngine(raw3d, axes="r,t,p", scales_mode="index")
        out = engine.call("readall")
        np.testing.assert_allclose(out.r.value, np.arange(5.0))

    def test_scales_mode_none_same_as_index(self, raw3d):
        engine = ReaderEngine(raw3d, axes="r,t,p", scales_mode="none")
        out = engine.call("readall")
        np.testing.assert_allclose(out.r.value, np.arange(5.0))

    def test_axes_t_p_pads_r(self, tmp_path):
        path = tmp_path / "tp_only.h5"
        f_tp = np.arange(12.0).reshape(4, 3)  # (t, p) physical
        _write_raw(path, f_tp, {0: ("t_scale", T3), 1: ("p_scale", P3)})
        engine = ReaderEngine(path, axes="t,p")
        out = engine.call("readall")
        assert out.r.size == 1
        assert out.shape == (1, 4, 3)

    def test_components_last_splits_vector(self, tmp_path):
        path = tmp_path / "vector.h5"
        f_vec = np.stack([F3, F3 * 2, F3 * 3], axis=-1)
        _write_raw(
            path,
            f_vec,
            {0: ("r_scale", R3), 1: ("t_scale", T3), 2: ("p_scale", P3)},
        )
        engine = ReaderEngine(path, axes="r,t,p", components="last")
        out = engine.call("readall")
        assert out.variant == "vector"
        values = list(out.values.values())
        np.testing.assert_allclose(values[0].value, F3)
        np.testing.assert_allclose(values[1].value, F3 * 2)
        np.testing.assert_allclose(values[2].value, F3 * 3)

    def test_components_axis_uses_canonical_keys(self, tmp_path):
        """The raw components axis split names its three
        arrays with the literal VECTOR_COMPONENTS keys, not a
        name-prefixed 'values_r' convention keyed off the target name."""
        from _pva.base.dataset import VECTOR_COMPONENTS

        path = tmp_path / "vector2.h5"
        f_vec = np.stack([F3, F3 * 2, F3 * 3], axis=-1)
        _write_raw(
            path,
            f_vec,
            {0: ("r_scale", R3), 1: ("t_scale", T3), 2: ("p_scale", P3)},
        )
        engine = ReaderEngine(path, axes="r,t,p", components="last")
        out = engine.call("readall")
        assert set(out.values) == set(VECTOR_COMPONENTS)
        assert engine.value_names == VECTOR_COMPONENTS

    def test_components_wrong_length_raises(self, tmp_path):
        # Any components-axis length >= 2 is a valid split (canonical
        # at 3, indexed multi otherwise) -- only a length < 2 axis is
        # refused.
        path = tmp_path / "one_component.h5"
        data = F3.reshape(1, 5, 4, 3)
        _write_raw(path, data)
        engine = ReaderEngine(path, axes="r,t,p", components="first")
        with pytest.raises(EngineError, match="length >= 2"):
            engine.call("readall")

    def test_components_length_four_uses_indexed_multi_names(self, tmp_path):
        """A components axis of length >= 2 other than 3 splits into
        N multi-variant value arrays named ``f'{name}_{k}'``
        by component index -- not the canonical ``VECTOR_COMPONENTS``,
        reserved for exactly N == 3."""
        path = tmp_path / "four_component.h5"
        data = np.stack([F3, F3 * 2, F3 * 3, F3 * 4], axis=0)  # (4, 5, 4, 3)
        _write_raw(
            path,
            data,
            {1: ("r_scale", R3), 2: ("t_scale", T3), 3: ("p_scale", P3)},
        )
        engine = ReaderEngine(path, axes="r,t,p", components="first", name="field")
        out = engine.call("readall")
        assert out.variant == "multi"
        assert set(out.values) == {"field_0", "field_1", "field_2", "field_3"}
        np.testing.assert_allclose(out.values["field_0"].value, F3)
        np.testing.assert_allclose(out.values["field_2"].value, F3 * 3)

    def test_scale_override_reads_named_1d_dataset(self, tmp_path):
        path = tmp_path / "override.h5"
        _write_raw(path, F3, {1: ("t_scale", T3)})
        with h5py.File(path, "a") as f:
            f.create_dataset("my_r_scale", data=R3 * 10)
        engine = ReaderEngine(path, axes="r,t,p", scale_overrides={"r": "my_r_scale"})
        out = engine.call("readall")
        np.testing.assert_allclose(out.r.value, R3 * 10)

    def test_scale_candidates_lists_extra_1d_datasets(self, tmp_path):
        path = tmp_path / "candidates.h5"
        _write_raw(path, F3, {})
        with h5py.File(path, "a") as f:
            f.create_dataset("extra_scale", data=np.arange(5.0))
        engine = ReaderEngine(path, axes="r,t,p")
        assert "extra_scale" in engine.scale_candidates()

    def test_longlat_convention_converts_and_sorts_ascending(self, tmp_path):
        lon = np.linspace(0, 350, 6)
        lat = np.linspace(90, -90, 5)  # descending
        f_ll = np.arange(30.0).reshape(6, 5)  # (lon, lat) storage
        path = tmp_path / "longlat.h5"
        _write_raw(path, f_ll, {0: ("lon", lon), 1: ("lat", lat)})
        engine = ReaderEngine(path, axes="p,t", convention="longlat")
        out = engine.call("readall")
        assert np.all(np.diff(out.t.value) > 0)
        np.testing.assert_allclose(out.p.value, np.deg2rad(lon))
        # lat is descending, so theta = deg2rad(90 - lat) is already
        # ascending -- no sort/flip needed here.
        expected_t = np.deg2rad(90.0 - lat)
        np.testing.assert_allclose(out.t.value, expected_t)

    def test_unit_attaches_to_values(self, raw3d):
        engine = ReaderEngine(raw3d, axes="r,t,p", unit="G")
        out = engine.call("readall")
        assert out.component("values").unit == u.G


# ---------------------------------------------------------------------------
# Engine: interpolate
# ---------------------------------------------------------------------------


class TestInterpolateRoutine:
    def test_grid_point_values_exact(self, raw3d_psi):
        engine = ReaderEngine(raw3d_psi, axes="r,t,p")
        points = np.array([[R3[1], R3[3]], [T3[2], T3[0]], [P3[0], P3[2]]])
        out = engine.call("interpolate", points=points)
        assert isinstance(out, Array)
        np.testing.assert_allclose(
            np.asarray(out.quantity.value, dtype=float),
            [F3[1, 2, 0], F3[3, 0, 2]],
        )

    def test_bad_points_raise(self, raw3d):
        engine = ReaderEngine(raw3d, axes="r,t,p")
        with pytest.raises(EngineError, match=r"\(3, N\)"):
            engine.call("interpolate", points=np.zeros((2, 4)))
        with pytest.raises(EngineError, match="points"):
            engine.call("interpolate")
        with pytest.raises(EngineError, match="unknown parameters"):
            engine.call("interpolate", points=np.zeros((3, 2)), bogus=1)

    def test_rank3_required(self, raw1d):
        engine = ReaderEngine(raw1d, axes="r")
        with pytest.raises(EngineError, match="rank"):
            engine.call("interpolate", points=np.zeros((3, 2)))

    def test_remesh_kwarg_rejected(self, raw3d):
        # remesh has no meaning for interpolate (not in its kwarg set).
        engine = ReaderEngine(raw3d, axes="r,t,p")
        with pytest.raises(EngineError, match="unknown parameters"):
            engine.call("interpolate", points=np.zeros((3, 2)), remesh=True)


# ---------------------------------------------------------------------------
# Engine: determinism
# ---------------------------------------------------------------------------


def test_deterministic_for_identical_params(raw3d):
    engine = ReaderEngine(raw3d, axes="r,t,p")
    a = engine.call("slice", r=(1, 3))
    b = engine.call("slice", r=(1, 3))
    np.testing.assert_array_equal(
        a.component("values").value, b.component("values").value
    )
    fresh = ReaderEngine(raw3d, axes="r,t,p")
    c = fresh.call("slice", r=(1, 3))
    np.testing.assert_array_equal(
        a.component("values").value, c.component("values").value
    )


# ---------------------------------------------------------------------------
# Nodes: registration, no ports/drive ports, family
# ---------------------------------------------------------------------------

_READER_TYPES = (
    ("MAS File", MASFileNode),
    ("POT3D File", POT3DFileNode),
    ("Custom 3D File", Custom3DFileNode),
    ("Map File", MapFileNode),
    ("LongLat File", LongLatFileNode),
    ("HDF 1D File", HDF1DFileNode),
    ("Table HDF", TableHDFNode),
    ("Table CSV", TableCSVNode),
    ("Table DAT", TableDATNode),
    ("Geometry File", GeometryFileNode),
)


class TestReaderRegistration:
    @pytest.mark.parametrize("name, cls", _READER_TYPES)
    def test_registered(self, name, cls):
        spec = NODE_REGISTRY.get(name)
        assert spec.cls is cls
        assert spec.family == "generators"
        assert spec.menu_path[:2] == ("Generators", "Reader")
        assert cls.type_name == name

    @pytest.mark.parametrize("name, cls", _READER_TYPES)
    def test_no_ports_no_drive_ports(self, name, cls):
        node = cls()
        assert node.inputs == {}
        assert node.output_kind() == Kind("generator", "reader")

    @pytest.mark.parametrize("name, cls", _READER_TYPES)
    def test_zero_arg_constructible_and_file_source_mixin(self, name, cls):
        node = cls()
        assert isinstance(node, _FileSourceMixin)

    def test_hdf_1d_and_read_share_one_menu_path_no_flatten(self):
        assert NODE_REGISTRY.get("HDF 1D File").menu_path == ("Generators", "Reader")
        assert NODE_REGISTRY.get("Read").menu_path == ("Generators", "Reader")


# ---------------------------------------------------------------------------
# Nodes: shared _FileSourceMixin surface (source/path/dataset/file,
# download_key, quiet narrowing, identity-dirty-per-edit)
# ---------------------------------------------------------------------------


class TestFileSourceMixin:
    _FAKE_KEYS = (
        "run/cor/mhd/br002.h5",
        "run/cor/mhd/bp002.h5",
        "run/cor/pfss/br.h5",
    )

    @pytest.fixture(autouse=True)
    def _reset_datafiles_cache(self):
        datafiles.reset_catalog()
        yield
        datafiles.reset_catalog()

    def _fake_registry(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(datafiles, "registry_keys", lambda: self._FAKE_KEYS)
        datafiles.reset_catalog()

    def test_declares_source_path_dataset_file(self, monkeypatch):
        self._fake_registry(monkeypatch)
        node = MASFileNode()
        assert node.params["source"].kind is ParamKind.CHOICE
        assert list(node.params["source"].choices) == [
            "path",
            "psi-data-utils",
            "directory",
            "cache",
            "psi-data-utils-run",
        ]
        assert node.params["source"].value == "path"
        assert node.params["path"].kind is ParamKind.PATH
        assert list(node.params["dataset"].choices) == ["MAS corona", "PFSS"]

    def test_visible_params_follow_source(self, monkeypatch):
        self._fake_registry(monkeypatch)
        node = MASFileNode()
        assert node.visible_params()[:2] == ("source", "path")
        node.params.set("source", "psi-data-utils")
        assert node.visible_params()[:3] == ("source", "dataset", "file")
        node.params.set("source", "path")
        assert node.visible_params()[:2] == ("source", "path")

    def test_dataset_narrows_file_quietly_and_preselects_first(self, monkeypatch):
        self._fake_registry(monkeypatch)
        node = MASFileNode()
        seen = []
        node.on_changed = lambda n, p: seen.append(p.name)
        node.params.set("dataset", "MAS corona")
        assert list(node.params["file"].choices) == ["br002", "bp002"]
        assert node.params["file"].value == "br002"
        # The nested `file` narrowing does not fire its own extra
        # notification beyond the outer `dataset` edit that triggered it.
        assert seen == ["dataset"]

    def test_dataset_none_restores_placeholder(self, monkeypatch):
        self._fake_registry(monkeypatch)
        node = MASFileNode()
        node.params.set("dataset", "MAS corona")
        node.params.set("dataset", None)
        assert list(node.params["file"].choices) == [""]
        assert node.params["file"].is_blank

    def test_every_param_edit_is_identity_defining(self, monkeypatch):
        self._fake_registry(monkeypatch)
        node = MASFileNode()
        node.params.set("path", "/data/br.h5")
        assert node.identity_dirty is True
        node._identity_dirty = False
        node.params.set("unit", "G")
        assert node.identity_dirty is True

    def test_download_key_validation(self, monkeypatch):
        self._fake_registry(monkeypatch)
        node = MASFileNode()
        node.params.set("source", "psi-data-utils")
        with pytest.raises(Exception, match="choose a dataset"):
            node.download_key()
        node.params.set("dataset", "MAS corona")
        node.params.set("file", "br002")
        assert node.download_key() == "run/cor/mhd/br002.h5"

        def _unavailable():
            raise datafiles.DataFilesError("psi-data-utils unavailable")

        monkeypatch.setattr(datafiles, "registry_keys", _unavailable)
        datafiles.reset_catalog()
        broken = MASFileNode()
        broken.params.set("source", "psi-data-utils")
        with pytest.raises(Exception, match="psi-data-utils"):
            broken.download_key()

    def test_resolve_file_path_mode(self):
        node = MASFileNode()
        node.params.set("path", "/data/run/br002.h5")
        out = node.resolve_file()
        assert isinstance(out, FileRef)
        assert out.path == "/data/run/br002.h5"

    def test_resolve_file_blank_path_raises(self):
        node = MASFileNode()
        with pytest.raises(EvaluationError, match="path"):
            node.resolve_file()

    def test_resolve_file_picker_mode_fetches(self, monkeypatch, tmp_path):
        self._fake_registry(monkeypatch)
        node = MASFileNode()
        node.params.set("source", "psi-data-utils")
        node.params.set("dataset", "MAS corona")
        node.params.set("file", "br002")

        fetched = tmp_path / "run" / "cor" / "mhd" / "br002.h5"
        calls: list[str] = []

        def fake_fetch(key, *, directory=None, make_pooch=None):
            calls.append(key)
            return datafiles.FetchResult(fetched, downloaded=True)

        import _pva.base.nodes.readers as readers_mod

        monkeypatch.setattr(readers_mod, "fetch_datafile", fake_fetch)
        out = node.resolve_file()
        assert calls == ["run/cor/mhd/br002.h5"]
        assert isinstance(out, FileRef)
        assert out.path == str(fetched)
        assert node.params["path"].is_blank  # never written by a download


class TestPsiRunSource:
    """MAS File's ``psi-data-utils-run`` source: a directory set over a
    psi-data-utils run's cache folder."""

    _KEYS = (
        "run/cor/mhd/br002.h5",
        "run/cor/mhd/rho002.h5",
        "run/cor/pfss/br.h5",
        "run/hel/mhd/vr002.h5",
    )

    @pytest.fixture(autouse=True)
    def _fake_registry(self, monkeypatch):
        datafiles.reset_catalog()
        monkeypatch.setattr(datafiles, "registry_keys", lambda: self._KEYS)
        yield
        datafiles.reset_catalog()

    @pytest.fixture()
    def data_root(self, monkeypatch, tmp_path):
        import _pva.base.nodes.readers as readers_mod
        from _pva.base.settings import Settings

        settings = Settings(tmp_path / "settings.yaml")
        root = tmp_path / "data"
        settings.set("data.directory", str(root))
        monkeypatch.setattr(readers_mod, "get_settings", lambda: settings)
        return root

    @staticmethod
    def _run_node(*quantities: str) -> MASFileNode:
        node = MASFileNode()
        node.params.set("source", "psi-data-utils-run")
        node.params.set("dataset", "MAS corona")
        node.params.set("quantities", [{"name": q} for q in quantities])
        return node

    def test_only_mas_file_offers_the_choice(self):
        mas = MASFileNode().params["source"]
        assert "psi-data-utils-run" in mas.choices
        assert mas.choice_labels == {
            "cache": "Cache Directory",
            "psi-data-utils-run": "psi-data-utils (run)",
        }
        for cls in (POT3DFileNode, Custom3DFileNode):
            assert "psi-data-utils-run" not in cls().params["source"].choices

    def test_visible_rows_per_source(self):
        node = MASFileNode()
        node.params.set("source", "psi-data-utils-run")
        assert node.visible_params()[:5] == (
            "source",
            "dataset",
            "time_mode",
            "time_index",
            "quantities",
        )
        assert "variable" not in node.visible_params()
        node.params.set("source", "psi-data-utils")
        assert node.visible_params()[:3] == ("source", "dataset", "file")
        node.params.set("source", "directory")
        assert node.visible_params()[:3] == ("source", "directory", "pattern")

    def test_dataset_choices_follow_the_source(self):
        node = MASFileNode()
        assert list(node.params["dataset"].choices) == [
            "MAS corona",
            "MAS heliosphere",
            "PFSS",
        ]
        node.params.set("source", "psi-data-utils-run")
        assert list(node.params["dataset"].choices) == [
            "MAS corona",
            "MAS heliosphere",
        ]
        node.params.set("source", "psi-data-utils")
        assert "PFSS" in node.params["dataset"].choices

    def test_dataset_change_narrows_quantities_from_the_catalog(self, monkeypatch):
        def no_scan(*args, **kwargs):
            raise AssertionError("the run mode never scans the disk")

        import _pva.base.nodes.readers as readers_mod

        monkeypatch.setattr(readers_mod, "scan_quantities", no_scan)
        node = MASFileNode()
        node.params.set("source", "psi-data-utils-run")
        node.params.set("dataset", "MAS corona")
        assert tuple(node.params["quantities"].choices) == ("br", "rho")
        node.params.set("dataset", "MAS heliosphere")
        assert tuple(node.params["quantities"].choices) == ("vr",)

    def test_resolve_fetches_each_quantity_and_returns_a_directory_spec(
        self, monkeypatch, data_root
    ):
        import _pva.base.nodes.readers as readers_mod
        from _pva.base.engines.fileset import DirectorySpec

        calls: list[tuple[str, object]] = []

        def fake_fetch(key, *, directory=None, make_pooch=None):
            calls.append((key, directory))
            return datafiles.FetchResult(Path(directory) / key, downloaded=True)

        monkeypatch.setattr(readers_mod, "fetch_datafile", fake_fetch)
        node = self._run_node("br", "rho")
        spec = node.resolve_source()
        assert [key for key, _ in calls] == [
            "run/cor/mhd/br002.h5",
            "run/cor/mhd/rho002.h5",
        ]
        assert all(directory == data_root for _, directory in calls)
        assert isinstance(spec, DirectorySpec)
        assert spec.directory == str(data_root / "run/cor/mhd")
        assert spec.pattern == "{var}{seq:03d}.h5"
        assert spec.quantities == ("br", "rho")
        assert spec.time.t0 == "2000-01-01T00:00:00"
        assert spec.time.scale == "linear"
        assert spec.time.dt is None
        assert spec.time.default_unit == u.Unit("FNORMT")
        assert [e["name"] for e in node._quantity_entries] == ["br", "rho"]
        assert node.params["path"].is_blank

    def test_blank_dataset_and_empty_quantities_fail_clearly(
        self, monkeypatch, data_root
    ):
        import _pva.base.nodes.readers as readers_mod

        def forbidden(*args, **kwargs):
            raise AssertionError("nothing may be fetched")

        monkeypatch.setattr(readers_mod, "fetch_datafile", forbidden)
        node = MASFileNode()
        node.params.set("source", "psi-data-utils-run")
        with pytest.raises(EvaluationError, match="choose a dataset first"):
            node.resolve_source()
        node.params.set("dataset", "MAS corona")
        with pytest.raises(EvaluationError, match="quantities is blank"):
            node.resolve_source()

    def test_a_non_run_dataset_is_cleared_when_entering_run_mode(
        self, monkeypatch, data_root
    ):
        node = self._run_node("br")
        node.params.set("source", "psi-data-utils")
        node.params.set("dataset", "PFSS")
        node.params.set("source", "psi-data-utils-run")
        assert node.params["dataset"].value is None
        with pytest.raises(EvaluationError, match="choose a dataset first"):
            node.resolve_source()

    def test_a_non_run_dataset_fails_clearly(self, monkeypatch, data_root):
        node = self._run_node("br")
        node.params["dataset"]._value = "PFSS"
        with pytest.raises(EvaluationError, match="not a run dataset"):
            node.resolve_source()

    def test_pattern_and_t0_edits_keep_the_catalog_choices(self):
        node = self._run_node("br")
        node.params.set("pattern", "{var}{seq:03d}.h5")
        node.params.set("t0", "2001-01-01T00:00:00")
        node.params.set("directory", "/does/not/exist")
        assert tuple(node.params["quantities"].choices) == ("br", "rho")

    def test_evaluate_reads_the_fetched_files(self, monkeypatch, data_root):
        import shutil

        import _pva.base.nodes.readers as readers_mod
        from _pva.base import Graph
        from _pva.tests.helpers import write_mas_file

        template = data_root.parent / "template.h5"
        template.parent.mkdir(parents=True, exist_ok=True)
        write_mas_file(template)

        def fake_fetch(key, *, directory=None, make_pooch=None):
            target = Path(directory) / key
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(template, target)
            return datafiles.FetchResult(target, downloaded=True)

        monkeypatch.setattr(readers_mod, "fetch_datafile", fake_fetch)
        graph = Graph()
        reader = self._run_node("br")
        read = ReadNode()
        graph.add_node(reader)
        graph.add_node(read)
        graph.connect(reader.id, read.id, "reader")
        result = graph.evaluate([read.id])
        assert read.id not in result.failed, result.failed
        assert (data_root / "run/cor/mhd/br002.h5").is_file()


# ---------------------------------------------------------------------------
# Nodes: per-class param surfaces / engine wiring
# ---------------------------------------------------------------------------


class TestMASAndPOT3DFileNodes:
    def test_param_surfaces(self):
        mas = MASFileNode()
        pot3d = POT3DFileNode()
        for node, variables in ((mas, MAS_VARIABLES), (pot3d, POT3D_VARIABLES)):
            names = [p.name for p in node.params.declared]
            assert names == [
                "source",
                "path",
                "dataset",
                "file",
                "directory",
                "pattern",
                "t0",
                "sequence_scale",
                "dt",
                "ratio",
                "deltas",
                "table_path",
                "time_mode",
                "time_index",
                "time",
                "time_value",
                "quantities",
                "target",
                "variable",
                "unit",
                "mesh",
            ]
            variable = node.params["variable"]
            assert variable.kind is ParamKind.CHOICE
            assert tuple(variable.choices) == variables
            assert variable.value is None
            # No remesh param on the Reader itself (moved to Read, R9).
            assert "remesh" not in node.params

    def test_evaluate_returns_engine_handle(self, synthetic_mas_br):
        node = MASFileNode()
        node.params.set("path", str(synthetic_mas_br))
        out = node.evaluate({})
        assert isinstance(out, ReaderEngine)
        assert out.mode == "mas"
        assert out is node.engine

    def test_mas_variable_override(self, synthetic_mas_br):
        node = MASFileNode()
        node.params.set("path", str(synthetic_mas_br))
        node.params.set("variable", "vr")
        engine = node.evaluate({})
        out = engine.call("readall")
        assert out.component("values").unit == psi_io.MAS_v

    def test_pot3d_default_unit(self, synthetic_pot3d_br):
        node = POT3DFileNode()
        node.params.set("path", str(synthetic_pot3d_br))
        engine = node.evaluate({})
        out = engine.call("readall")
        assert out.component("values").unit == psi_io.POT3D_b

    def test_refresh_domains_populates_target(self, multi_mas):
        node = MASFileNode()
        node.params.set("path", str(multi_mas))
        node.refresh_domains({})
        assert set(node.params["target"].choices) == {"Data", "second"}

    def test_refresh_domains_swallows_failures(self, tmp_path):
        node = MASFileNode()
        node.refresh_domains({})  # blank path: domains stay pending
        node.params.set("path", str(tmp_path / "missing.h5"))
        node.refresh_domains({})


class TestCustom3DFileNode:
    def test_mode_mas_when_attached_and_mesh_set(self, synthetic_mas_br):
        node = Custom3DFileNode()
        node.params.set("path", str(synthetic_mas_br))
        node.params.set("variable", "x")
        node.params.set("mesh", "mmm")
        node.params.set("scalar", True)
        node.params.set("order", "F")
        node.params.set("axes", "r,t,p")
        assert node._engine_mode() == "mas"
        engine = node.evaluate({})
        out = engine.call("readall")
        assert out.shape == (6, 4, 5)
        np.testing.assert_allclose(out.component("values").value, F_MAS)

    def test_mode_raw_when_mesh_blank(self, raw3d):
        node = Custom3DFileNode()
        node.params.set("path", str(raw3d))
        node.params.set("axes", "r,t,p")
        assert node._engine_mode() == "raw"
        engine = node.evaluate({})
        assert engine.mode == "raw"
        out = engine.call("readall")
        np.testing.assert_allclose(out.component("values").value, F3)

    def test_mode_raw_when_scales_not_attached(self, raw3d):
        node = Custom3DFileNode()
        node.params.set("path", str(raw3d))
        node.params.set("axes", "r,t,p")
        node.params.set("mesh", "mm")
        node.params.set("scales", "index")
        assert node._engine_mode() == "raw"

    def test_visible_params_gate_mesh_scalar_and_scale_overrides(self):
        node = Custom3DFileNode()
        names = node.visible_params()
        assert "mesh" in names and "scalar" in names  # scales == "attached" default
        assert "scale_r" in names and "scale_t" in names and "scale_p" in names
        node.params.set("scales", "index")
        names = node.visible_params()
        assert "mesh" not in names and "scalar" not in names
        # scale_overrides still apply under scales='index' (checked first).
        assert "scale_r" in names
        node.params.set("scales", "none")
        names = node.visible_params()
        assert "scale_r" not in names and "scale_t" not in names

    def test_visible_scale_overrides_follow_axes(self):
        node = Custom3DFileNode()
        node.params.set("axes", "t,p")
        names = node.visible_params()
        assert "scale_r" not in names
        assert "scale_t" in names and "scale_p" in names

    def test_missing_required_field_raises(self, synthetic_mas_br):
        node = Custom3DFileNode()
        node.params.set("path", str(synthetic_mas_br))
        node.params.set("variable", "x")
        node.params.set("scalar", True)
        node.params.set("order", "F")
        node.params.set("axes", "r,t,p")
        node.params.set("mesh", "mmm")
        # Force mas mode with a bogus mesh code PsiData won't accept.
        node.params.set("mesh", "not-a-real-mesh-code")
        with pytest.raises(EvaluationError):
            node.evaluate({})

    def test_scale_candidates_narrow_scale_r_t_p(self, tmp_path):
        path = tmp_path / "custom_scaled.h5"
        _write_raw(path, F3, {})
        with h5py.File(path, "a") as f:
            f.create_dataset("my_r", data=R3)
        node = Custom3DFileNode()
        node.params.set("path", str(path))
        node.params.set("axes", "r,t,p")
        node.refresh_domains({})
        assert "my_r" in node.params["scale_r"].choices


class TestMapFileNode:
    def test_fixed_kwargs(self, synthetic_mas_br):
        node = MapFileNode()
        node.params.set("path", str(synthetic_mas_br))
        assert node._engine_mode() == "mas"
        kwargs = node._engine_kwargs()
        assert kwargs["mesh"] == "mm"
        assert kwargs["axes"] == ("t", "p")
        assert kwargs["scalar"] is True
        assert kwargs["order"] == "F"
        assert kwargs["name"] == "Data"
        # Only unit (+ file source + directory group + target) is
        # user-editable.
        assert [p.name for p in node.params.declared] == [
            "source",
            "path",
            "dataset",
            "file",
            "directory",
            "pattern",
            "t0",
            "sequence_scale",
            "dt",
            "ratio",
            "deltas",
            "table_path",
            "time_mode",
            "time_index",
            "time",
            "time_value",
            "quantities",
            "target",
            "unit",
        ]

    def test_refresh_unit_derived(self, synthetic_mas_br):
        node = MapFileNode()
        assert node.params["unit"].derived == "dimensionless"
        node.params.set("path", str(synthetic_mas_br))
        node.refresh_domains({})
        assert node.params["unit"].is_blank
        assert node.params["unit"].derived is not None


class TestLongLatFileNode:
    def test_axes_choice_maps_to_engine_axes(self, tmp_path):
        lon = np.linspace(0, 350, 6)
        lat = np.linspace(90, -90, 5)
        f_ll = np.arange(30.0).reshape(6, 5)
        path = tmp_path / "longlat.h5"
        _write_raw(path, f_ll, {0: ("lon", lon), 1: ("lat", lat)})
        node = LongLatFileNode()
        node.params.set("path", str(path))
        node.params.set("axes", "lon,lat")
        assert node._engine_kwargs()["axes"] == ("p", "t")
        node.params.set("axes", "lat,lon")
        assert node._engine_kwargs()["axes"] == ("t", "p")
        engine = node.evaluate({})
        assert engine.mode == "raw"
        out = engine.call("readall")
        assert np.all(np.diff(out.t.value) > 0)


class TestHDF1DFileNode:
    def test_axis_choice_and_engine_kwargs(self, raw1d):
        node = HDF1DFileNode()
        node.params.set("path", str(raw1d))
        assert node.params["axis"].value == "r"
        assert node._engine_kwargs()["axes"] == ("r",)
        node.params.set("axis", "t")
        assert node._engine_kwargs()["axes"] == ("t",)
        engine = node.evaluate({})
        out = engine.call("readall")
        np.testing.assert_allclose(
            out.component("values").value.ravel(), np.arange(7.0)
        )


class TestResolvedMetadata:
    def test_resolved_metadata_mas(self, synthetic_mas_br):
        engine = _mas_reader_engine(synthetic_mas_br)
        assert engine.resolved_metadata() == ReaderMetadata("br", "MAS_b", "HMM")

    def test_resolved_metadata_pot3d(self, synthetic_pot3d_br):
        engine = _mas_reader_engine(synthetic_pot3d_br, model="pot3d")
        assert engine.resolved_metadata() == ReaderMetadata("br", "POT3D_b", "MHH")

    def test_resolved_metadata_honors_overrides(self, synthetic_mas_br):
        engine = _mas_reader_engine(synthetic_mas_br, name="vr", unit="G", mesh="mmm")
        assert engine.resolved_metadata() == ReaderMetadata("vr", "G", "MMM")

    def test_resolved_metadata_raw(self, raw3d):
        engine = _reader(raw3d, name="my_field")
        assert engine.resolved_metadata() == ReaderMetadata(
            "my_field", "dimensionless", None
        )
        engine = _reader(raw3d, name="my_field", unit="G")
        assert engine.resolved_metadata().unit == "G"

    def test_format_mesh_order_is_rtp(self):
        from psi_io.models import Mesh

        assert format_mesh(Mesh.parse(0b100, 3)) == "HMM"
        assert format_mesh([False, True, True]) == "MHH"


class TestDerivedMetadata:
    def test_refresh_domains_sets_derived_metadata(self, synthetic_mas_br):
        node = MASFileNode()
        node.params.set("path", str(synthetic_mas_br))
        node.refresh_domains({})
        for name, expected in (("variable", "br"), ("unit", "MAS_b"), ("mesh", "HMM")):
            param = node.params[name]
            assert param.derived == expected
            assert param.is_blank
            assert param.effective == expected
            assert name not in node.params.forwarded()

    def test_refresh_domains_pot3d_derived(self, synthetic_pot3d_br):
        node = POT3DFileNode()
        node.params.set("path", str(synthetic_pot3d_br))
        node.refresh_domains({})
        assert node.params["variable"].derived == "br"
        assert node.params["unit"].derived == "POT3D_b"
        assert node.params["mesh"].derived == "MHH"

    def test_typed_value_wins_over_derived(self, synthetic_mas_br):
        node = MASFileNode()
        node.params.set("path", str(synthetic_mas_br))
        node.params.set("unit", "G")
        node.refresh_domains({})
        unit = node.params["unit"]
        assert unit.value == "G"
        assert unit.effective == "G"
        assert unit.derived is not None
        node.params.set("unit", None)
        node.refresh_domains({})
        assert unit.derived == "MAS_b"

    def test_refresh_domains_failure_clears_blank_derived_keeps_typed(
        self, synthetic_mas_br, tmp_path
    ):
        node = MASFileNode()
        node.params.set("path", str(synthetic_mas_br))
        node.params.set("unit", "G")
        node.refresh_domains({})
        node.params.set("path", str(tmp_path / "missing.h5"))
        node.refresh_domains({})
        assert node.params["variable"].derived is None
        assert node.params["mesh"].derived is None
        assert node.params["unit"].derived is not None

    def test_freeze_omits_blank_variable_and_derived(self, synthetic_mas_br):
        node = MASFileNode()
        node.params.set("path", str(synthetic_mas_br))
        node.refresh_domains({})
        frozen = node.params.freeze()
        for name in ("variable", "unit", "mesh"):
            assert name not in frozen

    @pytest.mark.parametrize(
        "cls", [Custom3DFileNode, MapFileNode, LongLatFileNode, HDF1DFileNode]
    )
    def test_unit_derived_dimensionless_at_declaration(self, cls):
        assert cls().params["unit"].derived == "dimensionless"
        assert MASFileNode().params["unit"].derived is None

    def test_raw_refresh_keeps_dimensionless_and_sets_variable_name(self, raw3d):
        node = Custom3DFileNode()
        node.params.set("path", str(raw3d))
        node.params.set("axes", "r,t,p")
        node.refresh_domains({})
        assert node.params["unit"].derived == "dimensionless"
        assert node.params["variable"].derived == "Data"
        assert node.params["mesh"].derived is None



# ---------------------------------------------------------------------------
# Read node
# ---------------------------------------------------------------------------


def _reader(path, **kwargs) -> ReaderEngine:
    kwargs.setdefault("axes", "r,t,p")
    engine = ReaderEngine(path, **kwargs)
    engine.build()
    return engine


def _mas_reader_engine(path, **kwargs) -> ReaderEngine:
    engine = ReaderEngine(path, mode="mas", **kwargs)
    engine.build()
    return engine


class TestReadNodeRegistration:
    def test_registered(self):
        spec = NODE_REGISTRY.get("Read")
        assert spec.cls is ReadNode
        assert spec.family == "materializers"
        assert spec.menu_path == ("Generators", "Reader")

    def test_ports(self):
        node = ReadNode()
        assert set(node.inputs) >= {"reader", "lps"}
        assert node.inputs["reader"].accepts(Kind("generator", "reader"))
        assert not node.inputs["reader"].accepts(Kind("generator", "tracer"))
        assert node.inputs["lps"].optional

    def test_lps_is_quiet_and_relevant_only_for_points(self):
        node = ReadNode()
        assert node.inputs["lps"].quiet is True
        assert not node.inputs["reader"].quiet
        assert node.quiet_ports() == ("lps",)
        assert node.visible_ports() is None
        node.params.set("method", "points")
        assert node.visible_ports() == ("lps",)
        node.params.set("method", "index")
        assert node.visible_ports() is None

    def test_graph_shows_lps_for_points_or_when_wired(self):
        from _pva.base import Graph

        graph = Graph()
        node = ReadNode()
        graph.add_node(node)
        assert graph.visible_inputs(node.id) == ("reader",)
        node.params.set("method", "points")
        assert graph.visible_inputs(node.id) == ("reader", "lps")

    def test_six_drive_ports(self):
        node = ReadNode()
        assert set(node.inputs) == {"lps", "reader"}
        assert set(node.port_catalog()) == {
            "r_index",
            "t_index",
            "p_index",
            "r",
            "t",
            "p",
        }


class TestReadNodeOutputKind:
    def test_output_kind_all_scales_true_is_grid(self):
        node = ReadNode()
        assert node.output_kind() == Kind("dataset", "grid")

    def test_output_kind_scales_false_is_array(self):
        node = ReadNode()
        node.params.set("scales", False)
        assert node.output_kind() == Kind("primitive", "array")

    def test_output_kinds_include_surface(self):
        assert Kind("dataset", "surface") in ReadNode().output_kinds()

    def test_lps_port_accepts_surface(self):
        port = {p.name: p for p in ReadNode().declare_ports()}["lps"]
        assert Kind("dataset", "surface") in port.accepted
        assert Kind("dataset", "grid") in port.accepted

    def test_output_kind_points_is_stack(self):
        node = ReadNode()
        node.params.set("method", "points")
        assert node.output_kind() == Kind("dataset", "stack")

    def test_output_kinds_explicit(self):
        node = ReadNode()
        assert set(node.output_kinds()) == {
            Kind("dataset", "grid"),
            Kind("primitive", "array"),
            Kind("dataset", "stack"),
            Kind("dataset", "surface"),
        }


class TestReadNodeVisibleParams:
    def test_default_all(self):
        node = ReadNode()
        assert node.visible_params() == ("method", "scales")

    def test_index(self):
        node = ReadNode()
        node.params.set("method", "index")
        assert node.visible_params() == (
            "method",
            "r_index",
            "t_index",
            "p_index",
            "scales",
        )

    def test_value(self):
        node = ReadNode()
        node.params.set("method", "value")
        assert node.visible_params() == ("method", "r", "t", "p", "scales")

    def test_points_hides_scales(self):
        node = ReadNode()
        node.params.set("method", "points")
        assert node.visible_params() == ("method",)

    def test_remesh_visibility_lifecycle(self, synthetic_mas_br):
        node = ReadNode()
        assert "remesh" not in node.visible_params()
        engine = _mas_reader_engine(synthetic_mas_br)
        node.refresh_domains({"reader": engine})
        assert "remesh" in node.visible_params()
        node.on_input_kinds("reader", None)
        assert "remesh" not in node.visible_params()

    def test_remesh_stays_hidden_for_raw_rank3(self, raw3d):
        node = ReadNode()
        node.refresh_domains({"reader": _reader(raw3d)})
        assert "remesh" not in node.visible_params()

    def test_remesh_stays_hidden_for_mas_rank_not_3(self):
        # A real rank-1/2 MAS file is awkward to synthesize; the rank
        # gate itself is exercised directly against `_upstream`.
        node = ReadNode()
        node._upstream = _Upstream("mas", 1)
        assert "remesh" not in node.visible_params()


class TestReadNodeEvaluate:
    def test_missing_engine_raises(self):
        node = ReadNode()
        with pytest.raises(EvaluationError, match="ReaderEngine"):
            node.evaluate({})

    def test_all_strips_index_and_value_sets(self, raw3d):
        node = ReadNode()
        node.params.set("r_index", (0, 1))
        node.params.set("r", (1.0, 2.0))
        out = node.evaluate({"reader": _reader(raw3d)})
        assert isinstance(out, GridDataset)
        assert out.shape == (5, 4, 3)

    def test_index_method_forwards_r_index_as_r(self, raw3d):
        node = ReadNode()
        node.params.set("method", "index")
        node.params.set("r_index", (1, 3))
        node.params.set("t_index", (2, 2))
        out = node.evaluate({"reader": _reader(raw3d)})
        assert out.shape == (3, 1, 3)
        np.testing.assert_allclose(out.component("values").value, F3[1:4, 2:3, :])

    def test_value_method_ignores_index_set(self, raw3d):
        node = ReadNode()
        node.params.set("method", "value")
        node.params["r"].set_unit("R_sun")
        node.params.set("r", (1.2, 1.6))
        out = node.evaluate({"reader": _reader(raw3d)})
        assert out.r.value.min() <= 1.2

    def test_value_method_equal_pair_reads_one_sample(self, raw3d):
        node = ReadNode()
        node.params.set("method", "value")
        node.params["r"].set_unit("R_sun")
        node.params.set("r", (1.1, 1.1))
        out = node.evaluate({"reader": _reader(raw3d)})
        assert out.shape[0] == 1
        np.testing.assert_allclose(out.r.value, [1.1])

    def test_raw_engine_value_window_degrades_to_bare_floats(self, raw3d):
        node = ReadNode()
        node.params.set("method", "value")
        node.params["r"].set_unit("R_sun")
        node.params.set("r", (1.2, 1.6))
        # Should not raise on unit conversion -- raw engine strips units.
        out = node.evaluate({"reader": _reader(raw3d)})
        assert isinstance(out, GridDataset)

    def test_scales_false_returns_array(self, raw3d):
        node = ReadNode()
        node.params.set("scales", False)
        out = node.evaluate({"reader": _reader(raw3d)})
        assert isinstance(out, Array)

    def test_remesh_forwarded_only_for_mas_rank3(self, synthetic_mas_br):
        node = ReadNode()
        engine = _mas_reader_engine(synthetic_mas_br)
        node.refresh_domains({"reader": engine})
        node.params.set("remesh", True)
        out = node.evaluate({"reader": engine})
        assert out.shape == (5, 4, 5)

    def test_remesh_not_forwarded_when_upstream_unknown(self, raw3d, monkeypatch):
        node = ReadNode()
        # No refresh_domains call: _upstream stays None -- remesh must
        # not reach a raw engine's call() (harmless either way, but the
        # strip is exercised here via a spy on the class method).
        engine = _reader(raw3d)
        calls = []
        real_call = ReaderEngine.call

        def spy(self, routine, **kwargs):
            calls.append(kwargs)
            return real_call(self, routine, **kwargs)

        monkeypatch.setattr(ReaderEngine, "call", spy)
        node.evaluate({"reader": engine})
        assert "remesh" not in calls[0]

    def test_points_requires_lps(self, raw3d):
        node = ReadNode()
        node.params.set("method", "points")
        with pytest.raises(EvaluationError, match="lps"):
            node.evaluate({"reader": _reader(raw3d)})

    def test_points_matches_old_interpolate_result(self, raw3d_psi):
        node = ReadNode()
        node.params.set("method", "points")
        points = Array(np.array([[R3[1], R3[3]], [T3[2], T3[0]], [P3[0], P3[2]]]))
        out = node.evaluate({"reader": _reader(raw3d_psi), "lps": points})
        assert isinstance(out, StackDataset)
        assert "sampled" in out.values
        np.testing.assert_allclose(
            np.asarray(out.values["sampled"].value, dtype=float),
            [F3[1, 2, 0], F3[3, 0, 2]],
        )
        np.testing.assert_allclose(out.r.value, [R3[1], R3[3]])
        assert out.shape == (2,)

    def test_points_array_keeps_nan_columns(self, raw3d_psi):
        node = ReadNode()
        node.params.set("method", "points")
        points = Array(
            np.array([[R3[1], np.nan, R3[3]], [T3[2], np.nan, T3[0]], [P3[0], np.nan, P3[2]]])
        )
        out = node.evaluate({"reader": _reader(raw3d_psi), "lps": points})
        assert out.shape == (3,)
        sampled = np.asarray(out.values["sampled"].value, dtype=float)
        assert np.isnan(sampled[1])
        np.testing.assert_allclose(sampled[[0, 2]], [F3[1, 2, 0], F3[3, 0, 2]])

    def test_points_on_fieldlines_keeps_shape_and_nan(self, raw3d_psi):
        from _pva.base import FieldLines

        r = np.array([[R3[1], R3[2], np.nan], [R3[3], R3[4], np.nan]])
        t = np.array([[T3[1], T3[2], np.nan], [T3[0], T3[3], np.nan]])
        p = np.array([[P3[0], P3[1], np.nan], [P3[2], P3[0], np.nan]])
        lines = FieldLines(
            r * u.R_sun, t * u.rad, p * u.rad, {"integral": np.ones((2, 3)) * u.s}
        )
        node = ReadNode()
        node.params.set("method", "points")
        out = node.evaluate({"reader": _reader(raw3d_psi), "lps": lines})
        assert isinstance(out, FieldLines)
        assert out.shape == (2, 3)
        sampled = np.asarray(out.values["sampled"].value, dtype=float)
        np.testing.assert_array_equal(np.isnan(sampled), np.isnan(r))
        expected = np.array(
            [[F3[1, 1, 0], F3[2, 2, 1]], [F3[3, 0, 2], F3[4, 3, 0]]]
        )
        np.testing.assert_allclose(sampled[:, :2], expected)
        assert list(out.values) == ["sampled", "integral"]

    def test_points_on_reader_grid_returns_grid(self, raw3d_psi):
        grid = GridDataset(R3 * u.R_sun, T3 * u.rad, P3 * u.rad)
        node = ReadNode()
        node.params.set("method", "points")
        out = node.evaluate({"reader": _reader(raw3d_psi), "lps": grid})
        assert isinstance(out, GridDataset)
        np.testing.assert_allclose(
            np.asarray(out.values["sampled"].value, dtype=float), F3
        )
        np.testing.assert_array_equal(out.r.value, R3)
        np.testing.assert_array_equal(out.t.value, T3)
        np.testing.assert_array_equal(out.p.value, P3)

    def test_points_on_surface_keeps_faces(self, raw3d_psi):
        from _pva.base import SurfaceDataset

        faces = np.array([3, 0, 1, 2])
        surf = SurfaceDataset(
            np.array([R3[1], R3[2], R3[3]]) * u.R_sun,
            np.array([T3[1], T3[2], T3[0]]) * u.rad,
            np.array([P3[0], P3[1], P3[2]]) * u.rad,
            faces=faces,
        )
        node = ReadNode()
        node.params.set("method", "points")
        out = node.evaluate({"reader": _reader(raw3d_psi), "lps": surf})
        assert isinstance(out, SurfaceDataset)
        np.testing.assert_array_equal(out.faces, faces)
        np.testing.assert_allclose(
            np.asarray(out.values["sampled"].value, dtype=float),
            [F3[1, 1, 0], F3[2, 2, 1], F3[3, 0, 2]],
        )

    def test_points_mas_grid_samples_back_exactly(self, synthetic_mas_br):
        engine = _mas_reader_engine(synthetic_mas_br)
        read_all = ReadNode()
        grid = read_all.evaluate({"reader": engine})
        node = ReadNode()
        node.params.set("method", "points")
        out = node.evaluate({"reader": engine, "lps": grid})
        assert isinstance(out, GridDataset)
        sampled = np.asarray(out.values["sampled"].value, dtype=float)
        assert np.isfinite(sampled[-1]).all()  # outermost r shell
        np.testing.assert_allclose(
            sampled, np.asarray(grid.values[next(iter(grid.values))].value, dtype=float)
        )

    def test_points_psi_rsun_grid(self, raw3d_psi):
        grid = GridDataset(
            R3 * u.Unit("PSI_rsun"), T3 * u.rad, P3 * u.rad
        )
        node = ReadNode()
        node.params.set("method", "points")
        out = node.evaluate({"reader": _reader(raw3d_psi), "lps": grid})
        sampled = np.asarray(out.values["sampled"].value, dtype=float)
        assert np.isfinite(sampled).all()
        np.testing.assert_allclose(sampled, F3)

    def test_table_engine_requires_method_all(self, tmp_path):
        path = tmp_path / "t.csv"
        path.write_text("r,t,p,v\n1,0.1,0.2,10\n2,0.3,0.4,20\n")
        engine = TableEngine(path, format="csv", coords=("r", "t", "p"), values=("v",))
        engine.build()
        node = ReadNode()
        node.params.set("method", "index")
        with pytest.raises(EvaluationError, match="method='all'"):
            node.evaluate({"reader": engine})
        node.params.set("method", "all")
        out = node.evaluate({"reader": engine})
        assert isinstance(out, StackDataset)

    def test_bounds_rederive_on_method_and_remesh_change(self, synthetic_mas_br):
        node = ReadNode()
        engine = _mas_reader_engine(synthetic_mas_br)
        node.refresh_domains({"reader": engine})
        staggered_max = node.params["r_index"].maximum
        node.params.set("remesh", True)
        remeshed_max = node.params["r_index"].maximum
        assert staggered_max != remeshed_max

    def test_angle_windows_default_to_degrees(self, synthetic_mas_br):
        """Degrees are the app-wide angle default -- the t/p value
        windows open in degrees, and the derived bounds arrive
        already converted onto that unit."""
        node = ReadNode()
        for name in ("t", "p"):
            assert node.params[name].unit == "deg"
            assert node.params[name].unit_choices == ["deg", "rad"]
        engine = _mas_reader_engine(synthetic_mas_br)
        node.refresh_domains({"reader": engine})
        assert node.params["p"].derived[1] == pytest.approx(360.0, abs=1.0)

    def test_bounds_rederive_on_unit_change(self, synthetic_mas_br):
        node = ReadNode()
        engine = _mas_reader_engine(synthetic_mas_br)
        node.refresh_domains({"reader": engine})
        deg_max = node.params["p"].derived[1]  # windows open in degrees
        node.params["p"].set_unit("rad")
        rad_max = node.params["p"].derived[1]
        assert rad_max == pytest.approx(np.radians(deg_max))

    def test_refresh_domains_swallows_failures(self):
        node = ReadNode()
        node.refresh_domains({})  # no engine: domains stay pending


# ---------------------------------------------------------------------------
# Read window defaults
# ---------------------------------------------------------------------------


class TestReadWindowDefaults:
    """Every index/value window starts blank (full extent): no static
    constructor default and no seeding at the first domain refresh."""

    def test_fresh_windows_are_blank(self):
        node = ReadNode()
        for name in ("r_index", "t_index", "p_index", "r", "t", "p"):
            assert node.params[name].value is None

    def test_index_method_with_only_defaults_reads_full_extent(self, raw3d):
        node = ReadNode()
        node.params.set("method", "index")
        out = node.evaluate({"reader": _reader(raw3d)})
        assert out.shape == F3.shape  # the whole array, no windowing

    def test_refresh_does_not_seed_blank_windows(self, synthetic_mas_br):
        node = ReadNode()
        engine = _mas_reader_engine(synthetic_mas_br)
        node.refresh_domains({"reader": engine})
        assert node.params["r"].value is None
        assert node.params["r_index"].value is None
        # Value windows are advisory: no hard bounds, but the derived
        # default still shows the file's range (converted to R_sun).
        assert node.params["r"].minimum is None
        assert node.params["r"].maximum is None
        lo, hi = node.params["r"].derived
        expected = u.Quantity([R_MAS[0], R_MAS[-1]], psi_io.PSI_rsun).to("R_sun").value
        assert lo == pytest.approx(expected[0])
        assert hi == pytest.approx(expected[1])

    def test_value_window_below_file_extent_survives_refresh(self, synthetic_mas_br):
        node = ReadNode()
        node.params.set("r", (1.0, 1.0))
        engine = _mas_reader_engine(synthetic_mas_br)
        node.refresh_domains({"reader": engine})
        assert node.params["r"].value == (1.0, 1.0)
        assert node.params["r"].minimum is None
        assert node.params["r"].maximum is None
        lo, hi = node.params["r"].derived
        expected = u.Quantity([R_MAS[0], R_MAS[-1]], psi_io.PSI_rsun).to("R_sun").value
        assert lo == pytest.approx(expected[0])
        assert hi == pytest.approx(expected[1])

    def test_index_window_out_of_range_clamps_to_the_axis(self, synthetic_mas_br):
        node = ReadNode()
        node.params.set("r_index", (0, 99))
        engine = _mas_reader_engine(synthetic_mas_br)
        node.refresh_domains({"reader": engine})
        assert node.params["r_index"].value == (0, 5)  # 6 shells -- last index 5

    def test_index_window_set_before_domain_survives_refresh(self, synthetic_mas_br):
        node = ReadNode()
        node.params.set("r_index", (0, 0))  # no domain yet: no bounds to violate
        engine = _mas_reader_engine(synthetic_mas_br)
        node.refresh_domains({"reader": engine})
        assert node.params["r_index"].value == (0, 0)  # already inside the axis

    def test_index_window_beyond_axis_clamps(self, synthetic_mas_br):
        engine = _mas_reader_engine(synthetic_mas_br)

        # Unlocked: each endpoint pins independently into the axis.
        node = ReadNode()
        node.params.set("r_index", (500, 500))
        node.refresh_domains({"reader": engine})
        assert node.params["r_index"].value == (5, 5)  # 6 shells -- last index 5

        # Locked: Parameter.set's own width-lock coercion keeps the
        # pair's width, sliding it down to end at the axis's last index.
        locked = ReadNode()
        locked.params.set("t_index", (3, 5))
        locked.params["t_index"].set_lock(True)
        locked.refresh_domains({"reader": engine})
        assert locked.params["t_index"].value == (1, 3)  # 4 t-shells -- last index 3

    def test_index_window_locked_width_beyond_axis_blanks(self, synthetic_mas_br):
        """A locked window whose own width no longer fits anywhere on
        the shrunk axis would slide its low endpoint negative and fail
        validation -- it blanks (full extent) instead of raising."""
        node = ReadNode()
        node.params.set("t_index", (0, 9))
        node.params["t_index"].set_lock(True)
        engine = _mas_reader_engine(synthetic_mas_br)
        node.refresh_domains({"reader": engine})  # must not raise
        assert node.params["t_index"].value is None


class TestReadNodeClipsValueWindows:
    def test_value_window_below_extent_clips_to_first_shell(self, synthetic_mas_br):
        node = ReadNode()
        node.params.set("method", "value")
        node.params.set("r", (0.5, 0.9))
        engine = _mas_reader_engine(synthetic_mas_br)
        out = node.evaluate({"reader": engine})
        assert out.r.value.size <= 2
        assert out.r.value.min() == pytest.approx(R_MAS[0])


# ---------------------------------------------------------------------------
# Table readers: time_unit/time_origin
# ---------------------------------------------------------------------------


class TestTableNodeTimeParams:
    def _node_with_columns(self, tmp_path):
        path = tmp_path / "t.csv"
        path.write_text("r,t,p,v,tm\n1,0.1,0.2,10,0\n2,0.3,0.4,20,1\n3,0.5,0.6,30,2\n")
        node = TableCSVNode()
        node.params.set("path", str(path))
        node.refresh_domains({})
        return node

    def test_time_unit_and_time_origin_hidden_while_time_is_blank(self, tmp_path):
        node = self._node_with_columns(tmp_path)
        assert node.params["time_column"].value is None
        assert "time_unit" not in node.visible_params()
        assert "time_origin" not in node.visible_params()

    def test_time_unit_and_time_origin_visible_once_time_column_is_set(self, tmp_path):
        node = self._node_with_columns(tmp_path)
        node.params.set("time_column", "tm")
        assert "time_unit" in node.visible_params()
        assert "time_origin" in node.visible_params()

    def test_build_engine_forwards_time_unit_and_time_origin_as_engine_t0(
        self, tmp_path
    ):
        node = self._node_with_columns(tmp_path)
        node.params.set("c1", "r")
        node.params.set("c2", "t")
        node.params.set("c3", "p")
        node.params.set("time_column", "tm")
        node.params.set("time_unit", "h")
        node.params.set("time_origin", "2020-01-01T00:00:00")
        out = node.evaluate({})
        stack = out.call("readall")
        from _pva.base.primitives import mjd_from_iso

        expected = (
            mjd_from_iso("2020-01-01T00:00:00") + np.array([0.0, 1.0, 2.0]) / 24.0
        )
        np.testing.assert_allclose(stack.time.value, expected)


class TestReadNodeParamPortsEndToEnd:
    def test_range_drives_r(self, raw3d):
        from _pva.base import Graph
        from _pva.base.nodes.primitives import RangeNode

        graph = Graph()
        # A raw-mode reader configured via Custom 3D avoids needing a
        # real MAS file for this pure wiring smoke test.
        custom = Custom3DFileNode()
        custom.params.set("path", str(raw3d))
        custom.params.set("axes", "r,t,p")
        range_node = RangeNode()
        read_node = ReadNode()
        read_node.params.set("method", "value")
        graph.add_node(custom)
        graph.add_node(range_node)
        graph.add_node(read_node)
        range_node.params.set("value", (1.2, 1.6))
        range_node.params.set("unit", "R_sun")
        graph.connect(custom.id, read_node.id, "reader")
        graph.expose_port(read_node.id, "r")  # catalog-eligible
        graph.connect(range_node.id, read_node.id, "r")
        result = graph.evaluate([read_node.id])
        assert read_node.id not in result.failed
        payload = result.root_payloads[read_node.id]
        assert isinstance(payload, GridDataset)

    def test_array_2_drives_r_index(self, raw3d):
        from _pva.base import Graph
        from _pva.base.nodes.primitives import ManualArrayNode

        graph = Graph()
        custom = Custom3DFileNode()
        custom.params.set("path", str(raw3d))
        custom.params.set("axes", "r,t,p")
        arr_node = ManualArrayNode()
        arr_node.params.set("values", "1, 3")
        read_node = ReadNode()
        read_node.params.set("method", "index")
        graph.add_node(custom)
        graph.add_node(arr_node)
        graph.add_node(read_node)
        graph.connect(custom.id, read_node.id, "reader")
        graph.expose_port(read_node.id, "r_index")  # catalog-eligible
        graph.connect(arr_node.id, read_node.id, "r_index")
        result = graph.evaluate([read_node.id])
        assert read_node.id not in result.failed
        payload = result.root_payloads[read_node.id]
        assert payload.shape == (3, 4, 3)


# ---------------------------------------------------------------------------
# Opt-in integration: real MAS data (skipped unless discoverable)
# ---------------------------------------------------------------------------


@pytest.mark.realdata
def test_integration_real_mas_slice(real_mas_file):
    engine = ReaderEngine(real_mas_file, mode="mas")
    domains = engine.axis_domains(remesh=True)
    assert len(domains) == 3
    out = engine.call("slice", r=(0, 2))
    assert isinstance(out, GridDataset)
    assert out.r.unit == psi_io.PSI_rsun

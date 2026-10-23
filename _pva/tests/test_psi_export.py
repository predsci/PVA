"""Tests for _pva/base/psi_export.py: the Qt-free PSI-layout multi-dataset writer
and the exporter destination helpers."""

from __future__ import annotations

import tempfile
from pathlib import Path

import h5py
import numpy as np
import psi_io
import pytest
from astropy import units as u

from _pva.base import EngineError
from _pva.base.engines.reader import ReaderEngine
from _pva.base.paths import exports_dir
from _pva.base.psi_export import (
    PsiDataset,
    export_directory,
    parse_attribute_text,
    parse_pairs,
    temp_export_directory,
    write_psi_file,
)
from _pva.base.settings import Settings


PSI_RSUN = u.Unit("PSI_rsun")


def _scales(nr=3, nt=4, np_=2):
    r = u.Quantity(np.linspace(1.0, 2.0, nr), PSI_RSUN)
    t = u.Quantity(np.linspace(0.1, 3.0, nt), u.rad)
    p = u.Quantity(np.linspace(0.2, 6.0, np_), u.rad)
    return r, t, p


def _value(shape=(3, 4, 2), unit=u.G):
    n = int(np.prod(shape))
    return u.Quantity(np.arange(1.0, n + 1.0).reshape(shape), unit)


def _read_back(path: Path, target: str | None = None):
    kwargs = {"target": target} if target else {}
    engine = ReaderEngine(path, mode="mas", model="mas", **kwargs)
    engine.build()
    return engine.call("readall")


def _assert_round_trip(path: Path, r, t, p, value, name="br", target=None):
    grid = _read_back(path, target)
    np.testing.assert_allclose(grid.values[name].value, value.value)
    assert grid.values[name].unit == value.unit
    np.testing.assert_allclose(grid.r.to(PSI_RSUN).value, r.value)
    np.testing.assert_allclose(grid.t.to(u.rad).value, t.value)
    np.testing.assert_allclose(grid.p.to(u.rad).value, p.value)


def _one(path, value=None, *, dataset_id="Data", name="br", **kwargs):
    r, t, p = _scales()
    value = _value() if value is None else value
    order = kwargs.pop("order", "F")
    scale_names = kwargs.pop("scale_names", None)
    return write_psi_file(
        path,
        r,
        t,
        p,
        [PsiDataset(dataset_id, name, value, **kwargs)],
        order=order,
        scale_names=scale_names,
    )


class TestHdf5Layout:
    def test_one_file_with_three_datasets(self, tmp_path):
        r, t, p = _scales()
        values = {
            n: _value() * (i + 1) for i, n in enumerate(("br", "bt", "bp"))
        }
        path = write_psi_file(
            tmp_path / "all.h5",
            r,
            t,
            p,
            [PsiDataset(n, n, v) for n, v in values.items()],
        )
        with h5py.File(path, "r") as handle:
            assert set(handle) == {"br", "bt", "bp", "dim1", "dim2", "dim3"}
            for n in values:
                data = handle[n]
                assert data.shape == (2, 4, 3)
                assert [d.label for d in data.dims] == ["dim1", "dim2", "dim3"]
                assert [len(d) for d in data.dims] == [1, 1, 1]
                assert data.attrs["name"] == n
                assert data.attrs["order"] == "F"
                assert data.attrs["scales"] == "r,t,p"
                assert bool(data.attrs["scalar"]) is True
                assert data.attrs["unit"] == "G"
        engine = ReaderEngine(path, mode="mas", model="mas", target="bt")
        engine.build()
        assert set(engine.dataset_names()) == {"bp", "br", "bt"}
        grid = engine.call("readall")
        np.testing.assert_allclose(grid.values["bt"].value, values["bt"].value)
        np.testing.assert_allclose(grid.r.to(PSI_RSUN).value, r.value)

    def test_f_order_default_layout_and_round_trip(self, tmp_path):
        r, t, p = _scales()
        value = _value()
        path = _one(tmp_path / "subset.h5", value)
        with h5py.File(path, "r") as handle:
            assert set(handle) == {"Data", "dim1", "dim2", "dim3"}
            assert handle["Data"].shape == (2, 4, 3)
        _data, *scales = psi_io.read_hdf_data(path)
        assert [len(s) for s in scales] == [3, 4, 2]
        _assert_round_trip(path, r, t, p, value)

    def test_c_order_layout_and_round_trip(self, tmp_path):
        r, t, p = _scales()
        value = _value()
        path = _one(tmp_path / "subset.h5", value, order="C")
        with h5py.File(path, "r") as handle:
            assert handle["Data"].shape == (3, 4, 2)
            assert handle["Data"].attrs["order"] == "C"
        _assert_round_trip(path, r, t, p, value)

    def test_custom_dataset_and_scale_names(self, tmp_path):
        r, t, p = _scales()
        value = _value()
        path = _one(
            tmp_path / "subset.h5",
            value,
            dataset_id="field",
            scale_names=("r", "t", "p"),
        )
        with h5py.File(path, "r") as handle:
            assert set(handle) == {"field", "r", "t", "p"}
            assert [d.label for d in handle["field"].dims] == ["r", "t", "p"]
        _assert_round_trip(path, r, t, p, value, target="field")


class TestValidation:
    def test_duplicate_dataset_ids_raise(self, tmp_path):
        r, t, p = _scales()
        items = [PsiDataset("a", "x", _value()), PsiDataset("a", "y", _value())]
        with pytest.raises(EngineError, match="unique"):
            write_psi_file(tmp_path / "a.h5", r, t, p, items)

    def test_dataset_id_equal_to_scale_name_raises(self, tmp_path):
        with pytest.raises(EngineError, match="scale names"):
            _one(tmp_path / "a.h5", dataset_id="dim1")

    def test_hdf_suffix_raises(self, tmp_path):
        with pytest.raises(EngineError, match=r"writes \.h5 files"):
            _one(tmp_path / "a.hdf")

    def test_bad_order_raises(self, tmp_path):
        with pytest.raises(EngineError, match="order"):
            _one(tmp_path / "a.h5", order="X")


class TestUnits:
    def test_scales_converted_to_code_units(self, tmp_path):
        r = u.Quantity(np.linspace(1.0, 2.0, 3), u.R_sun)
        t = u.Quantity(np.linspace(10.0, 100.0, 4), u.deg)
        p = u.Quantity(np.linspace(0.0, 90.0, 2), u.deg)
        path = write_psi_file(
            tmp_path / "a.h5",
            r,
            t,
            p,
            [PsiDataset("Data", "br", _value(unit=u.km))],
        )
        with h5py.File(path, "r") as handle:
            np.testing.assert_allclose(handle["dim1"][()], r.to(PSI_RSUN).value)
            np.testing.assert_allclose(handle["dim2"][()], t.to(u.rad).value)
            np.testing.assert_allclose(handle["dim3"][()], p.to(u.rad).value)
            assert handle["Data"].attrs["unit"] == "km"
        assert not np.allclose(r.value, r.to(PSI_RSUN).value)

    def test_mixed_dtypes_give_float64_scales(self, tmp_path):
        r, t, p = _scales()
        low = _value().astype(np.float32)
        path = write_psi_file(
            tmp_path / "a.h5",
            r,
            t,
            p,
            [PsiDataset("a", "a", low), PsiDataset("b", "b", _value())],
        )
        with h5py.File(path, "r") as handle:
            assert handle["dim1"].dtype == np.float64
            assert handle["a"].dtype == np.float32
        only = _one(tmp_path / "c.h5", low)
        with h5py.File(only, "r") as handle:
            assert handle["dim1"].dtype == np.float32

    def test_dimensionless_value_has_no_unit_attribute(self, tmp_path):
        path = _one(tmp_path / "a.h5", _value(unit=u.dimensionless_unscaled), name="x")
        with h5py.File(path, "r") as handle:
            assert "unit" not in handle["Data"].attrs


class TestAttributes:
    def test_mesh_only_when_given(self, tmp_path):
        bare = _one(tmp_path / "a.h5")
        meshed = _one(tmp_path / "b.h5", mesh="hmm")
        with h5py.File(bare, "r") as handle:
            assert "mesh" not in handle["Data"].attrs
        with h5py.File(meshed, "r") as handle:
            assert handle["Data"].attrs["mesh"] == "hmm"

    def test_user_attributes_written(self, tmp_path):
        path = _one(tmp_path / "a.h5", attributes={"origin": "test"})
        with h5py.File(path, "r") as handle:
            assert handle["Data"].attrs["origin"] == "test"

    def test_colliding_user_attribute_raises(self, tmp_path):
        with pytest.raises(EngineError, match="name"):
            _one(tmp_path / "a.h5", attributes={"name": "other"})

    def test_parse_pairs(self):
        assert parse_pairs(["a=b", " ", "c = d=e"], what="X") == {
            "a": "b",
            "c": "d=e",
        }
        with pytest.raises(EngineError, match="Attributes"):
            parse_pairs(["foo"], what="Attributes")
        with pytest.raises(EngineError, match="Attributes"):
            parse_pairs(["=bar"], what="Attributes")

    def test_parse_attribute_text(self):
        assert parse_attribute_text("a=1; b=2;") == {"a": "1", "b": "2"}
        assert parse_attribute_text("  ") == {}
        with pytest.raises(EngineError, match="Attributes"):
            parse_attribute_text("a=1; bad")


class TestDirectories:
    def test_export_directory_default_and_override(self, tmp_path):
        settings = Settings()
        assert export_directory(settings) == exports_dir()
        custom = tmp_path / "out"
        settings.set("data.export_directory", str(custom))
        assert export_directory(settings) == custom

    def test_export_directory_expands_user(self):
        settings = Settings()
        settings.set("data.export_directory", "~/exports")
        assert export_directory(settings) == Path("~/exports").expanduser()

    def test_temp_export_directory(self):
        folder = temp_export_directory()
        assert folder.name == "pva-exports"
        assert folder.parent == Path(tempfile.gettempdir())


class TestAtomicWrite:
    def test_write_over_a_file_a_reader_holds_open(self, tmp_path):
        path = tmp_path / "br.h5"
        r, t, p = _scales()
        write_psi_file(path, r, t, p, [PsiDataset("Data", "br", _value(), None, {})])
        old = ReaderEngine(path, mode="mas", model="mas")
        old.build()
        try:
            new_value = _value() * 10
            write_psi_file(
                path, r, t, p, [PsiDataset("Data", "br", new_value, None, {})]
            )
            np.testing.assert_allclose(
                old.call("readall").values["br"].value, _value().value
            )
            fresh = _read_back(path)
            np.testing.assert_allclose(fresh.values["br"].value, new_value.value)
        finally:
            old.dispose()

    def test_failure_after_open_keeps_the_target(self, tmp_path, monkeypatch):
        path = tmp_path / "br.h5"
        r, t, p = _scales()
        write_psi_file(path, r, t, p, [PsiDataset("Data", "br", _value(), None, {})])
        before = path.read_bytes()
        original = h5py.Group.create_dataset
        calls = []

        def flaky(self, *args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise OSError("disk full")
            return original(self, *args, **kwargs)

        monkeypatch.setattr(h5py.Group, "create_dataset", flaky)
        with pytest.raises(OSError, match="disk full"):
            write_psi_file(
                path, r, t, p, [PsiDataset("Data", "br", _value() * 2, None, {})]
            )
        assert path.read_bytes() == before
        assert not list(tmp_path.glob(".*.partial"))

"""Tests for :mod:`_pva.base.engines.fileset` (directory-backed reader
handle, "directory sets")."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy import units as u

from _pva.base.engines.fileset import (
    DirectorySpec,
    FileSetEngine,
    QuantityView,
    scan_directory,
    scan_quantities,
)
from _pva.base.engines.reader import ReaderEngine
from _pva.base.engines.table import TableEngine
from _pva.base.errors import EngineError
from _pva.base.primitives import FileRef
from _pva.base.timeaxis import TimeSpec
from _pva.tests.helpers import write_mas_file


def _reader_factory(file_ref: FileRef, quantity: str) -> ReaderEngine:
    return ReaderEngine(file_ref, mode="mas", model="mas", name=quantity)


def _table_reader_factory(file_ref: FileRef, quantity: str) -> TableEngine:
    return TableEngine(
        file_ref, format="csv", coords=("r", "t", "p"), values=("val",)
    )


def _write_sequence(directory: Path, quantity: str, seq: int, *, scale: float = 1.0) -> None:
    write_mas_file(directory / f"{quantity}{seq:06d}.h5", scale=scale)


def _write_table_sequence(directory: Path, quantity: str, seq: int, *, r: float) -> None:
    (directory / f"{quantity}{seq:06d}.csv").write_text(
        f"r,t,p,val\n{r},0.1,0.2,{r * 10.0}\n"
    )


def _spec(
    directory: Path,
    *,
    quantities: tuple[str, ...] = ("br",),
    pattern: str = "{var}{seq:06d}.h5",
) -> DirectorySpec:
    time = TimeSpec(
        t0="2024-01-01T00:00:00",
        scale="linear",
        dt=u.Quantity(1.0, "h"),
        ratio=2.0,
        deltas=(),
        table_path="",
        default_unit=u.h,
    )
    return DirectorySpec(
        directory=str(directory),
        pattern=pattern,
        quantities=quantities,
        time=time,
    )


class TestScanDirectory:
    def test_finds_matching_files(self, tmp_path):
        _write_sequence(tmp_path, "br", 1)
        _write_sequence(tmp_path, "br", 2)
        found = scan_directory(str(tmp_path), "{var}{seq:06d}.h5", ("br",))
        assert set(found["br"]) == {1, 2}

    def test_missing_directory_raises(self):
        with pytest.raises(EngineError):
            scan_directory("/no/such/directory", "{var}{seq:06d}.h5", ("br",))

    def test_quantity_with_no_files_reports_empty(self, tmp_path):
        _write_sequence(tmp_path, "br", 1)
        found = scan_directory(str(tmp_path), "{var}{seq:06d}.h5", ("br", "bt"))
        assert found["bt"] == {}

    def test_does_not_cross_match_quantities(self, tmp_path):
        _write_sequence(tmp_path, "br", 1)
        _write_sequence(tmp_path, "bt", 1)
        found = scan_directory(str(tmp_path), "{var}{seq:06d}.h5", ("br", "bt"))
        assert set(found["br"]) == {1}
        assert set(found["bt"]) == {1}


class TestScanQuantities:
    """:func:`scan_quantities` -- the Quantities dropdown's own scan:
    sorted unique ``var`` names, never raising."""

    def test_sorted_unique_names_from_directory(self, tmp_path):
        _write_sequence(tmp_path, "br", 1)
        _write_sequence(tmp_path, "br", 2)
        _write_sequence(tmp_path, "bt", 1)
        _write_sequence(tmp_path, "bp", 1)
        assert scan_quantities(str(tmp_path), "{var}{seq:06d}.h5") == (
            "bp",
            "br",
            "bt",
        )

    def test_ignores_non_matching_files(self, tmp_path):
        _write_sequence(tmp_path, "br", 1)
        (tmp_path / "readme.txt").write_text("not a match")
        (tmp_path / "br_not_a_seq.h5").write_text("")
        assert scan_quantities(str(tmp_path), "{var}{seq:06d}.h5") == ("br",)

    def test_ignores_subdirectories(self, tmp_path):
        _write_sequence(tmp_path, "br", 1)
        (tmp_path / "bt000001.h5").mkdir()
        assert scan_quantities(str(tmp_path), "{var}{seq:06d}.h5") == ("br",)

    def test_missing_directory_returns_empty(self):
        assert scan_quantities("/no/such/directory", "{var}{seq:06d}.h5") == ()

    def test_blank_directory_returns_empty(self, tmp_path):
        assert scan_quantities("", "{var}{seq:06d}.h5") == ()

    def test_blank_pattern_returns_empty(self, tmp_path):
        _write_sequence(tmp_path, "br", 1)
        assert scan_quantities(str(tmp_path), "") == ()

    def test_invalid_pattern_returns_empty(self, tmp_path):
        _write_sequence(tmp_path, "br", 1)
        assert scan_quantities(str(tmp_path), "no tokens here") == ()


class TestFileSetEngineBuild:
    def test_missing_directory_raises(self):
        spec = _spec(Path("/no/such/directory"))
        engine = FileSetEngine(spec, reader_factory=_reader_factory)
        with pytest.raises(EngineError, match="directory"):
            engine.build()

    def test_quantity_with_no_files_raises(self, tmp_path):
        _write_sequence(tmp_path, "br", 1)
        spec = _spec(tmp_path, quantities=("br", "bt"))
        engine = FileSetEngine(spec, reader_factory=_reader_factory)
        with pytest.raises(EngineError, match="bt"):
            engine.build()

    def test_no_common_sequence_raises(self, tmp_path):
        _write_sequence(tmp_path, "br", 1)
        _write_sequence(tmp_path, "bt", 2)
        spec = _spec(tmp_path, quantities=("br", "bt"))
        engine = FileSetEngine(spec, reader_factory=_reader_factory)
        with pytest.raises(EngineError, match="sequence"):
            engine.build()

    def test_build_resolves_sequences_and_time_axis(self, tmp_path):
        for seq in (1, 2, 3):
            _write_sequence(tmp_path, "br", seq)
        spec = _spec(tmp_path)
        engine = FileSetEngine(spec, reader_factory=_reader_factory)
        engine.build()
        assert engine.sequences == (1, 2, 3)
        assert engine.n_sequences == 3
        assert engine.time_axis.n == 3
        assert not hasattr(spec, "first_sequence")
        assert engine.summary().caption == "files \u00b7 1\u20133 (3 steps) \u00b7 1 quantities"

    def test_idempotent(self, tmp_path):
        _write_sequence(tmp_path, "br", 1)
        spec = _spec(tmp_path)
        engine = FileSetEngine(spec, reader_factory=_reader_factory)
        engine.build()
        engine.build()
        assert engine.built


class TestFileSetEngineReaderCache:
    def test_reader_hit_order_and_lru_eviction(self, tmp_path):
        for seq in range(1, 6):
            _write_sequence(tmp_path, "br", seq)
        spec = _spec(tmp_path)
        engine = FileSetEngine(spec, reader_factory=_reader_factory, cache_size=2)
        engine.build()
        r1 = engine.reader("br", 1)
        r2 = engine.reader("br", 2)
        # Re-touching seq 1 makes it the most-recently-used; a third
        # distinct reader then evicts seq 2 (the LRU entry), not seq 1.
        assert engine.reader("br", 1) is r1
        r3 = engine.reader("br", 3)
        assert not r2.built
        assert engine.reader("br", 1) is r1
        assert engine.reader("br", 3) is r3

    def test_dispose_disposes_every_cached_reader(self, tmp_path):
        _write_sequence(tmp_path, "br", 1)
        _write_sequence(tmp_path, "br", 2)
        spec = _spec(tmp_path)
        engine = FileSetEngine(spec, reader_factory=_reader_factory)
        engine.build()
        r1 = engine.reader("br", 1)
        r2 = engine.reader("br", 2)
        engine.dispose()
        assert not r1.built
        assert not r2.built

    def test_path_for_unknown_sequence_raises(self, tmp_path):
        _write_sequence(tmp_path, "br", 1)
        spec = _spec(tmp_path)
        engine = FileSetEngine(spec, reader_factory=_reader_factory)
        engine.build()
        with pytest.raises(EngineError):
            engine.path_for("br", 99)


class TestResolveQuantity:
    def test_single_quantity_default(self, tmp_path):
        _write_sequence(tmp_path, "br", 1)
        spec = _spec(tmp_path)
        engine = FileSetEngine(spec, reader_factory=_reader_factory)
        engine.build()
        assert engine.resolve_quantity(None) == "br"

    def test_explicit_component(self, tmp_path):
        _write_sequence(tmp_path, "br", 1)
        _write_sequence(tmp_path, "bt", 1)
        spec = _spec(tmp_path, quantities=("br", "bt"))
        engine = FileSetEngine(spec, reader_factory=_reader_factory)
        engine.build()
        assert engine.resolve_quantity("bt") == "bt"

    def test_ambiguous_without_component_names_connect(self, tmp_path):
        _write_sequence(tmp_path, "br", 1)
        _write_sequence(tmp_path, "bt", 1)
        spec = _spec(tmp_path, quantities=("br", "bt"))
        engine = FileSetEngine(spec, reader_factory=_reader_factory)
        engine.build()
        with pytest.raises(EngineError, match="connect one quantity dot"):
            engine.resolve_quantity(None)

    def test_unknown_component_raises(self, tmp_path):
        _write_sequence(tmp_path, "br", 1)
        spec = _spec(tmp_path)
        engine = FileSetEngine(spec, reader_factory=_reader_factory)
        engine.build()
        with pytest.raises(EngineError, match="unknown quantity"):
            engine.resolve_quantity("bogus")


class TestSub:
    def test_returns_quantity_view(self, tmp_path):
        _write_sequence(tmp_path, "br", 1)
        spec = _spec(tmp_path)
        engine = FileSetEngine(spec, reader_factory=_reader_factory)
        engine.build()
        view = engine.sub("br")
        assert isinstance(view, QuantityView)
        assert view.reader(1) is engine.reader("br", 1)

    def test_unknown_quantity_raises(self, tmp_path):
        _write_sequence(tmp_path, "br", 1)
        spec = _spec(tmp_path)
        engine = FileSetEngine(spec, reader_factory=_reader_factory)
        engine.build()
        with pytest.raises(EngineError):
            engine.sub("bogus")


class TestGenericReaderDelegation:
    def test_dataset_names_axis_domains_mode_model(self, tmp_path):
        _write_sequence(tmp_path, "br", 1)
        spec = _spec(tmp_path)
        engine = FileSetEngine(spec, reader_factory=_reader_factory)
        engine.build()
        assert engine.dataset_names()
        assert engine.axis_domains()
        assert engine.mode == "mas"
        assert engine.model == "mas"


class TestTableFactoryAndProbe:
    """A ``reader_factory`` is not limited to :class:`ReaderEngine`
    (module docstring): a table/geometry file set builds a
    :class:`TableEngine`/:class:`GeometryEngine` per sequence instead,
    and :meth:`FileSetEngine.probe` lets a consumer discover that."""

    def test_fileset_with_table_factory_reads_per_sequence(self, tmp_path):
        _write_table_sequence(tmp_path, "pos", 1, r=1.0)
        _write_table_sequence(tmp_path, "pos", 2, r=2.0)
        spec = _spec(tmp_path, quantities=("pos",), pattern="{var}{seq:06d}.csv")
        engine = FileSetEngine(spec, reader_factory=_table_reader_factory)
        engine.build()
        assert engine.sequences == (1, 2)
        out = engine.reader("pos", 2).call("readall")
        np.testing.assert_allclose(out.r.value, [2.0])
        np.testing.assert_allclose(out.values["val"].value, [20.0])

    def test_probe_reports_reader_kind(self, tmp_path):
        _write_table_sequence(tmp_path, "pos", 1, r=1.0)
        spec = _spec(tmp_path, quantities=("pos",), pattern="{var}{seq:06d}.csv")
        engine = FileSetEngine(spec, reader_factory=_table_reader_factory)
        engine.build()
        assert isinstance(engine.probe(), TableEngine)

        _write_sequence(tmp_path, "br", 1)
        grid_spec = _spec(tmp_path, quantities=("br",))
        grid_engine = FileSetEngine(grid_spec, reader_factory=_reader_factory)
        grid_engine.build()
        assert isinstance(grid_engine.probe(), ReaderEngine)


class TestSummary:
    def test_none_before_build(self, tmp_path):
        spec = _spec(tmp_path)
        engine = FileSetEngine(spec, reader_factory=_reader_factory)
        assert engine.summary() is None

    def test_one_component_per_quantity(self, tmp_path):
        _write_sequence(tmp_path, "br", 1)
        _write_sequence(tmp_path, "br", 2)
        _write_sequence(tmp_path, "bt", 1)
        _write_sequence(tmp_path, "bt", 2)
        spec = _spec(tmp_path, quantities=("br", "bt"))
        engine = FileSetEngine(spec, reader_factory=_reader_factory)
        engine.build()
        summary = engine.summary()
        assert summary.kind == "fileset"
        assert summary.caption == "files · 1–2 (2 steps) · 2 quantities"
        names = {c.name for c in summary.components}
        assert names == {"br", "bt"}
        for comp in summary.components:
            assert comp.role == "file"
            assert comp.shape == (2,)
            assert comp.dtype == "path"
            assert comp.unit == ""
            assert comp.caption == spec.pattern.replace("{var}", comp.name)


class TestSelectedSequence:
    def _engine(self, tmp_path) -> FileSetEngine:
        for seq in (1, 2, 4):
            _write_sequence(tmp_path, "br", seq, scale=float(seq))
        return FileSetEngine(_spec(tmp_path), reader_factory=_reader_factory)

    def test_sequence_defaults_to_the_first_before_any_select(self, tmp_path):
        engine = self._engine(tmp_path)
        assert engine.sequence == 1
        assert engine.sub("br").sequence == 1

    def test_select_rejects_a_sequence_not_on_disk(self, tmp_path):
        engine = self._engine(tmp_path)
        with pytest.raises(EngineError, match="sequence 3 is not on disk"):
            engine.select(3)
        assert engine.sequence == 1

    def test_reader_and_call_default_to_the_selected_sequence(self, tmp_path):
        engine = self._engine(tmp_path)
        engine.select(4)
        assert engine.sequence == 4
        assert engine.reader("br") is engine.reader("br", 4)
        assert engine.sub("br").reader() is engine.reader("br", 4)
        out = engine.call("readall", quantity="br")
        expected = engine.reader("br", 4).call("readall")
        (name,) = out.values
        np.testing.assert_allclose(out.values[name].value, expected.values[name].value)

    def test_dispose_clears_the_selection(self, tmp_path):
        engine = self._engine(tmp_path)
        engine.select(4)
        engine.dispose()
        assert engine.sequence == 1

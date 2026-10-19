"""Tests for ``base/usedfiles.py``: the files an engine handle reads."""

from __future__ import annotations

import dataclasses
import os

import numpy as np
import psi_io

from _pva.base.engines.fileset import FileSetEngine
from _pva.base.engines.reader import ReaderEngine
from _pva.base.engines.table import TableEngine
from _pva.base.engines.tracer import TracerEngine
from _pva.base.engines.vector_field import Member, VectorFieldEngine
from _pva.base.primitives import FileRef
from _pva.base.usedfiles import absolute, engine_files
from _pva.tests.helpers import MAS_F, MAS_P, MAS_R, MAS_T
from _pva.tests.test_directory_sets import synthetic_table_dir  # noqa: F401 (fixture)
from _pva.tests.test_fileset import _reader_factory, _spec, _table_reader_factory


def _fileset(directory, quantities=("br",), table_path=""):
    spec = _spec(directory, quantities=tuple(quantities))
    if table_path:
        spec = dataclasses.replace(
            spec, time=dataclasses.replace(spec.time, table_path=table_path)
        )
    engine = FileSetEngine(spec, reader_factory=_reader_factory)
    engine.build()
    return engine


def _write_triplet(directory, count=2):
    directory.mkdir(exist_ok=True)
    for seq in range(1, count + 1):
        for q in ("br", "bt", "bp"):
            psi_io.wrhdf_3d(
                str(directory / f"{q}{seq:06d}.h5"),
                MAS_R,
                MAS_T,
                MAS_P,
                np.ascontiguousarray(np.transpose(MAS_F * seq)),
            )


class TestAbsolute:
    def test_expands_user_and_makes_absolute(self):
        assert absolute("~/x.h5") == os.path.expanduser("~/x.h5")
        assert os.path.isabs(absolute("rel/x.h5"))


class TestEngineFiles:
    def test_single_file_reader_reports_its_path(self, synthetic_mas_dir):
        path = synthetic_mas_dir / "br000001.h5"
        engine = ReaderEngine(FileRef(str(path)))
        assert engine_files(engine) == (("file", str(path)),)

    def test_relative_path_is_made_absolute(self, synthetic_mas_dir, monkeypatch):
        monkeypatch.chdir(synthetic_mas_dir)
        engine = ReaderEngine(FileRef("br000001.h5"))
        ((_, path),) = engine_files(engine)
        assert path == os.path.abspath("br000001.h5")

    def test_table_reader_reports_its_path(self, synthetic_table_dir):
        path = synthetic_table_dir / "pos000001.csv"
        engine = _table_reader_factory(FileRef(str(path)), "pos")
        assert engine_files(engine) == (("file", str(path)),)

    def test_unbuilt_fileset_reports_nothing(self, synthetic_mas_dir):
        engine = FileSetEngine(
            _spec(synthetic_mas_dir), reader_factory=_reader_factory
        )
        assert engine_files(engine) == ()

    def test_fileset_all_quantities_follow_the_selected_sequence(self, tmp_path):
        directory = tmp_path / "triplet"
        _write_triplet(directory)
        engine = _fileset(directory, ("br", "bt", "bp"))
        engine.select(2)
        assert engine_files(engine) == tuple(
            (q, str(directory / f"{q}000002.h5")) for q in ("br", "bt", "bp")
        )

    def test_fileset_component_names_that_quantity_only(self, tmp_path):
        directory = tmp_path / "triplet"
        _write_triplet(directory)
        engine = _fileset(directory, ("br", "bt", "bp"))
        engine.select(1)
        assert engine_files(engine, "bt") == (("bt", str(directory / "bt000001.h5")),)

    def test_fileset_time_table_entry(self, synthetic_mas_dir, tmp_path):
        table = tmp_path / "times.txt"
        engine = _fileset(synthetic_mas_dir, table_path=str(table))
        files = dict(engine_files(engine))
        assert files["time table"] == str(table)
        assert files["br"] == str(synthetic_mas_dir / "br000001.h5")

    def test_table_fileset_reports_the_selected_file(self, synthetic_table_dir):
        engine = FileSetEngine(
            _spec(synthetic_table_dir, quantities=("pos",), pattern="{var}{seq:06d}.csv"),
            reader_factory=_table_reader_factory,
        )
        engine.build()
        engine.select(3)
        assert engine_files(engine) == (
            ("pos", str(synthetic_table_dir / "pos000003.csv")),
        )

    def test_tracer_reports_br_bt_bp(self, tmp_path, fake_tracer):
        _write_triplet(tmp_path)
        paths = [tmp_path / f"{q}000001.h5" for q in ("br", "bt", "bp")]
        engine = TracerEngine(*(FileRef(str(p)) for p in paths))
        assert engine_files(engine) == tuple(
            (q, str(p)) for q, p in zip(("br", "bt", "bp"), paths)
        )

    def test_vector_field_reports_plain_and_fileset_members(self, tmp_path):
        _write_triplet(tmp_path)
        plain = ReaderEngine(FileRef(str(tmp_path / "bt000001.h5")))
        handle = _fileset(tmp_path, ("br",))
        handle.select(2)
        engine = VectorFieldEngine(
            Member(handle, "br"),
            Member(plain, None),
            Member(ReaderEngine(FileRef(str(tmp_path / "bp000002.h5"))), None),
        )
        assert engine_files(engine) == (
            ("r", str(tmp_path / "br000002.h5")),
            ("t", str(tmp_path / "bt000001.h5")),
            ("p", str(tmp_path / "bp000002.h5")),
        )

    def test_unknown_engine_reports_nothing(self):
        assert engine_files(object()) == ()
        assert engine_files(None) == ()

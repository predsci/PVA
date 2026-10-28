"""Tests for the directory-set reader surface end to end:
``base/nodes/readers.py``'s directory group (including the reader's
``time_mode``/``time_index``/``time``/``time_value`` step rows), Read
and Tracer consuming the sequence the reader selected, the DateTime
controller, and Rule 3's generator-port occupancy exception.

Everything here runs against a *synthetic* MAS directory
(:func:`~_pva.tests.conftest.synthetic_mas_dir`, three ``br`` sequences
written via :func:`~_pva.tests.helpers.write_mas_file`) -- no real MAS
data, and the real
``~/Desktop/mas_dumps_3d.txt``-style listing is never read at test
time (:mod:`test_timeaxis` covers the table-scale parser against a
copied fixture of a few of its lines).

Every reader offers a directory source:
:data:`synthetic_table_dir` / :data:`synthetic_geometry_dir` are the
Table/Geometry counterparts of :func:`~_pva.tests.conftest.
synthetic_mas_dir` -- a stack fileset (one whole file read per step)
rather than a grid one.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from _pva.base import EvaluationError, Graph, NODE_REGISTRY, ParamKind, SessionError
from _pva.base.errors import TopologyError, ValidationError
from _pva.base.nodes.generators import TracerNode, VectorFieldNode
from _pva.base.nodes.materializers import ReadNode
from _pva.base.nodes.readers import (
    Custom3DFileNode,
    GeometryFileNode,
    MASFileNode,
    TableCSVNode,
)
from _pva.base.primitives import TimeStamp, iso_from_mjd, mjd_from_iso
from _pva.base.session import load_session, save_session
from _pva.tests.test_reader import _READER_TYPES


def _directory_reader(directory) -> MASFileNode:
    node = MASFileNode()
    node.params.set("source", "directory")
    node.params.set("directory", str(directory))
    node.params.set("pattern", "{var}{seq:06d}.h5")
    node.params.set("t0", "2024-01-01T00:00:00")
    node.params.set("quantities", [{"name": "br"}])
    return node


@pytest.fixture()
def synthetic_table_dir(tmp_path) -> Path:
    """A directory of three synthetic Table CSV sequence files
    (directory sets): ``pos000001.csv``..``pos000003.csv`` under the
    ``"{var}{seq:06d}.csv"`` pattern, one row each, ``r`` increasing
    per step (1.0, 2.0, 3.0) -- no real data needed."""
    directory = tmp_path / "table_dir"
    directory.mkdir()
    for seq, r in enumerate((1.0, 2.0, 3.0), start=1):
        (directory / f"pos{seq:06d}.csv").write_text(
            f"r,t,p,val\n{r},0.1,0.2,{r * 10.0}\n"
        )
    return directory


@pytest.fixture()
def synthetic_geometry_dir(tmp_path) -> Path:
    """A directory of three synthetic Geometry File sequence files:
    ``line000001.h5``..``line000003.h5`` under ``"{var}{seq:06d}.h5"``,
    each a rank-2 ``pts`` (4, 3) point stack offset by the sequence
    number (0.0, 1.0, 2.0) -- no real data needed."""
    directory = tmp_path / "geometry_dir"
    directory.mkdir()
    for seq, offset in enumerate((0.0, 1.0, 2.0), start=1):
        pts = np.array(
            [
                [10.0 + offset, 0.1, 0.2],
                [20.0 + offset, 0.2, 0.3],
                [30.0 + offset, 0.3, 0.4],
                [40.0 + offset, 0.4, 0.5],
            ]
        )
        with h5py.File(directory / f"line{seq:06d}.h5", "w") as f:
            f.create_dataset("pts", data=pts)
    return directory


def _table_directory_reader(directory) -> TableCSVNode:
    node = TableCSVNode()
    node.params.set("source", "directory")
    node.params.set("directory", str(directory))
    node.params.set("pattern", "{var}{seq:06d}.csv")
    node.params.set("t0", "2024-01-01T00:00:00")
    node.params.set("quantities", [{"name": "pos"}])
    node.refresh_domains({})
    node.params.set("c1", "r")
    node.params.set("c2", "t")
    node.params.set("c3", "p")
    node.params.set("values", {"val"})
    return node


def _geometry_directory_reader(directory) -> GeometryFileNode:
    node = GeometryFileNode()
    node.params.set("source", "directory")
    node.params.set("directory", str(directory))
    node.params.set("pattern", "{var}{seq:06d}.h5")
    node.params.set("t0", "2024-01-01T00:00:00")
    node.params.set("quantities", [{"name": "line"}])
    node.refresh_domains({})
    node.params.set("geometry", "pts")
    return node


# ---------------------------------------------------------------------------
# Reader directory surface
# ---------------------------------------------------------------------------


class TestReaderDirectorySurface:
    def test_visibility_per_scale(self, synthetic_mas_dir):
        node = _directory_reader(synthetic_mas_dir)
        base = {"directory", "pattern", "quantities", "t0", "sequence_scale"}

        node.params.set("sequence_scale", "linear")
        assert set(node.visible_params()) >= base | {"dt"}
        assert "ratio" not in node.visible_params()
        assert "deltas" not in node.visible_params()
        assert "table_path" not in node.visible_params()

        node.params.set("sequence_scale", "geometric")
        assert set(node.visible_params()) >= base | {"dt", "ratio"}

        node.params.set("sequence_scale", "explicit")
        names = node.visible_params()
        assert "dt" not in names
        assert "deltas" in names

        node.params.set("sequence_scale", "table")
        names = node.visible_params()
        assert "dt" not in names
        assert "table_path" in names

    @pytest.mark.parametrize("name, cls", _READER_TYPES)
    def test_every_reader_offers_directory_source(self, name, cls):
        assert "directory" in cls().params["source"].choices

    def test_identity_dirty_on_every_new_param(self, synthetic_mas_dir):
        for name, value in (
            ("directory", str(synthetic_mas_dir)),
            ("pattern", "{var}{seq:06d}.h5"),
            ("quantities", [{"name": "br"}]),
            ("t0", "2024-01-01T00:00:00"),
            ("sequence_scale", "geometric"),
            ("dt", 2.0),
            ("ratio", 3.0),
            ("deltas", ("1 h",)),
            ("table_path", "somewhere.txt"),
        ):
            node = MASFileNode()
            node.params.set("source", "directory")
            node._identity_dirty = False  # reset the baseline `source` edit's flag
            node.params.set(name, value)
            assert node.identity_dirty, f"{name} did not mark identity dirty"

    def test_step_params_are_not_identity_defining(self, synthetic_mas_dir):
        for name, value in (
            ("time_mode", "value"),
            ("time_index", 2),
            ("time", "2024-01-01T00:00:00"),
            ("time_value", 2.0),
        ):
            node = _directory_reader(synthetic_mas_dir)
            node._identity_dirty = False
            node.params.set(name, value)
            assert not node.identity_dirty, f"{name} marked identity dirty"

    def test_time_mode_displays_by_sequence_by_date_and_by_time(self):
        node = MASFileNode()
        assert node.params["time_mode"].choice_labels == {
            "index": "By Sequence",
            "value": "By Date",
            "elapsed": "By Time",
        }
        assert node.params["time_mode"].label == "Time Mode"

    def test_step_rows_follow_time_mode(self, synthetic_mas_dir):
        node = _directory_reader(synthetic_mas_dir)
        names = node.visible_params()
        assert "time_index" in names and "time" not in names
        node.params.set("time_mode", "value")
        names = node.visible_params()
        assert "time" in names and "time_index" not in names
        node.params.set("time_mode", "elapsed")
        names = node.visible_params()
        assert "time_value" in names
        assert "time_index" not in names and "time" not in names

    def test_t0_defaults_blank(self):
        node = MASFileNode()
        assert node.params["t0"].is_blank
        assert node.params["t0"].label == "t0 (optional)"

    def test_catalog_is_exactly_the_three_step_ports(self):
        node = MASFileNode()
        assert set(node.port_catalog()) == {"time_index", "time", "time_value"}

    def test_mas_dt_unit_choices_fnormt_first(self):
        node = MASFileNode()
        assert node.params["dt"].unit_choices[0] == "FNORMT"

    def test_custom3d_dt_unit_choices_hours_first(self):
        node = Custom3DFileNode()
        assert node.params["dt"].unit_choices[0] == "h"


# ---------------------------------------------------------------------------
# Read (directory set)
# ---------------------------------------------------------------------------


class TestReadNodeDirectorySet:
    def test_no_target_or_component_param(self):
        node = ReadNode()
        assert "target" not in node.params
        assert "component" not in node.params

    @staticmethod
    def _wired(reader, *, refresh=True, **read_params):
        graph = Graph()
        read = ReadNode()
        read.params.set("method", "all")
        for key, value in read_params.items():
            read.params.set(key, value)
        graph.add_node(reader)
        graph.add_node(read)
        graph.connect(reader.id, read.id, "reader")
        if refresh:
            graph.mark_dirty(reader.id)  # the controller's edit hook: domains stale
        return graph, read

    def test_read_declares_no_time_rows(self):
        node = ReadNode()
        for name in ("time_index", "time", "time_value", "time_interp"):
            assert name not in node.params
        assert not hasattr(node, "last_time_step")

    def test_bounds_and_derived_on_refresh(self, synthetic_mas_dir):
        reader = _directory_reader(synthetic_mas_dir)
        graph, read = self._wired(reader)
        # `refresh_domains` runs inside `evaluate()`'s own pass.
        graph.evaluate([read.id])
        assert reader.params["time_index"].minimum == 1
        assert reader.params["time_index"].maximum == 3
        assert reader.params["time_index"].derived == 1
        first_iso = reader.params["time"].minimum
        last_iso = reader.params["time"].maximum
        assert reader.params["time"].derived == first_iso
        assert mjd_from_iso(first_iso) < mjd_from_iso(last_iso)

    def test_reader_time_index_selects_the_file(self, synthetic_mas_dir):
        reader = _directory_reader(synthetic_mas_dir)
        graph, read = self._wired(reader)
        graph.evaluate([read.id])  # warm up: builds the engine, refreshes domains
        reader.params.set("time_index", 3)  # sequence 3, scale=3.0
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        payload = result.root_payloads[read.id]
        assert payload.values["br"].value[0, 0, 0] == pytest.approx(3.0)

    @staticmethod
    def _gapped_read(synthetic_mas_dir):
        """A reader + Read over sequences 1, 2 and 6 (sequence 3's file
        moved to 6): a gap for ``time_index`` to snap across."""
        (synthetic_mas_dir / "br000003.h5").rename(synthetic_mas_dir / "br000006.h5")
        reader = _directory_reader(synthetic_mas_dir)
        graph, read = TestReadNodeDirectorySet._wired(reader)
        graph.evaluate([read.id])  # warm up: builds the engine, refreshes domains
        return graph, reader, read

    def test_time_index_gap_snaps_to_nearest_and_ties_lower(self, synthetic_mas_dir):
        graph, reader, read = self._gapped_read(synthetic_mas_dir)
        assert reader.params["time_index"].maximum == 6
        for index, scale, seq in ((3, 2.0, 2), (4, 2.0, 2), (5, 3.0, 6)):
            reader.params.set("time_index", index)
            result = graph.evaluate([read.id])
            assert read.id not in result.failed
            value = result.root_payloads[read.id].values["br"].value[0, 0, 0]
            assert value == pytest.approx(scale)
            assert reader.last_time_step.sequence == seq

    def test_time_index_outside_range_fails_naming_range(self, synthetic_mas_dir):
        graph, reader, read = self._gapped_read(synthetic_mas_dir)
        for index in (0, 7):
            reader.params["time_index"].set_bounds(None, None)
            reader.params.set("time_index", index)
            result = graph.evaluate([read.id])
            assert reader.id in result.failed
            assert "1..6" in str(result.failed[reader.id])

    def test_blank_time_index_reads_first_sequence(self, synthetic_mas_dir):
        graph, reader, read = self._gapped_read(synthetic_mas_dir)
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        assert reader.params["time_index"].value is None
        assert reader.last_time_step.sequence == 1
        assert result.root_payloads[read.id].values["br"].value[0, 0, 0] == pytest.approx(1.0)

    def test_reader_sets_last_time_step(self, synthetic_mas_dir):
        reader = _directory_reader(synthetic_mas_dir)
        graph, read = self._wired(reader)
        reader.params.set("time_index", 2)
        graph.evaluate([read.id])
        note = reader.last_time_step
        assert note.files == ("br000002.h5",)
        assert note.sequence == 2
        assert note.iso
        assert note.caption().startswith("br000002.h5 \u00b7 seq 2 \u00b7 ")
        assert not hasattr(read, "last_time_step")

    def test_note_names_a_file_for_every_quantity(self, synthetic_mas_dir):
        import numpy as np
        import psi_io

        from _pva.tests.helpers import MAS_F, MAS_P, MAS_R, MAS_T

        for seq in (1, 2, 3):
            psi_io.wrhdf_3d(
                str(synthetic_mas_dir / f"bt{seq:06d}.h5"),
                MAS_R,
                MAS_T,
                MAS_P,
                np.ascontiguousarray(np.transpose(MAS_F)),
            )
        reader = _directory_reader(synthetic_mas_dir)
        reader.params.set("quantities", [{"name": "br"}, {"name": "bt"}])
        graph, read = self._wired(reader)
        read.inputs["reader"].component = "br"
        reader.params.set("time_index", 2)
        graph.evaluate([read.id])
        assert reader.last_time_step.files == ("br000002.h5", "bt000002.h5")

    def test_value_mode_reads_the_sequence_at_the_time(self, synthetic_mas_dir):
        reader = _directory_reader(synthetic_mas_dir)
        graph, read = self._wired(reader)
        reader.params.set("time_mode", "value")
        graph.evaluate([read.id])  # warm up: builds the engine, refreshes domains
        # The last sequence's own timestamp -> exact hit.
        reader.params.set("time", reader.params["time"].maximum)
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        payload = result.root_payloads[read.id]
        assert payload.values["br"].value[0, 0, 0] == pytest.approx(3.0)

    def test_value_mode_blank_time_fails(self, synthetic_mas_dir):
        reader = _directory_reader(synthetic_mas_dir)
        graph, read = self._wired(reader, refresh=False)
        reader.params.set("time_mode", "value")
        # No domain refresh ran, so `time` has no derived default.
        graph._stale_domains.discard(reader.id)
        result = graph.evaluate([read.id])
        assert reader.id in result.failed
        assert "time is blank" in str(result.failed[reader.id])

    def test_value_mode_blank_time_with_derived_default_reads_first(
        self, synthetic_mas_dir
    ):
        reader = _directory_reader(synthetic_mas_dir)
        graph, read = self._wired(reader)
        reader.params.set("time_mode", "value")
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        assert reader.params["time"].is_blank
        assert reader.last_time_step.sequence == 1

    @staticmethod
    def _spy_reader_calls(monkeypatch) -> list[tuple[str, dict]]:
        """Wrap ``ReaderEngine.call`` to count/record every actual
        read."""
        from _pva.base.engines.reader import ReaderEngine

        calls: list[tuple[str, dict]] = []
        original_call = ReaderEngine.call

        def spy_call(self, routine_name, **kwargs):
            calls.append((routine_name, kwargs))
            return original_call(self, routine_name, **kwargs)

        monkeypatch.setattr(ReaderEngine, "call", spy_call)
        return calls

    def test_value_mode_off_knot_reads_exactly_one_nearer_file(
        self, synthetic_mas_dir, monkeypatch
    ):
        calls = self._spy_reader_calls(monkeypatch)
        reader = _directory_reader(synthetic_mas_dir)
        graph, read = self._wired(reader)
        reader.params.set("time_mode", "value")
        graph.evaluate([read.id])  # warm up
        lo = mjd_from_iso(reader.params["time"].minimum)
        hi = mjd_from_iso(reader.params["time"].maximum)
        # 0.125 of the span: nearer sequence 1 (scale 1.0) than 2.
        reader.params.set("time", iso_from_mjd(lo + 0.125 * (hi - lo)))
        calls.clear()
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        payload = result.root_payloads[read.id]
        assert payload.values["br"].value[0, 0, 0] == pytest.approx(1.0, rel=1e-3)
        assert len(calls) == 1
        assert reader.last_time_step.sequence == 1
        # 0.375 of the span: nearer sequence 2 (scale 2.0).
        reader.params.set("time", iso_from_mjd(lo + 0.375 * (hi - lo)))
        calls.clear()
        result = graph.evaluate([read.id])
        payload = result.root_payloads[read.id]
        assert payload.values["br"].value[0, 0, 0] == pytest.approx(2.0, rel=1e-3)
        assert len(calls) == 1

    def test_elapsed_mode_reads_the_sequence_at_the_time(self, synthetic_mas_dir):
        reader = _directory_reader(synthetic_mas_dir)
        graph, read = self._wired(reader)
        reader.params.set("time_mode", "elapsed")
        graph.evaluate([read.id])  # warm up: builds the engine, refreshes domains
        reader.params.set("time_value", reader.params["time_value"].maximum)
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        payload = result.root_payloads[read.id]
        assert payload.values["br"].value[0, 0, 0] == pytest.approx(3.0)

    def test_elapsed_mode_off_knot_reads_exactly_one_nearer_file(
        self, synthetic_mas_dir, monkeypatch
    ):
        calls = self._spy_reader_calls(monkeypatch)
        reader = _directory_reader(synthetic_mas_dir)
        graph, read = self._wired(reader)
        reader.params.set("time_mode", "elapsed")
        graph.evaluate([read.id])  # warm up
        lo = reader.params["time_value"].minimum
        hi = reader.params["time_value"].maximum
        reader.params.set("time_value", lo + 0.125 * (hi - lo))
        calls.clear()
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        payload = result.root_payloads[read.id]
        assert payload.values["br"].value[0, 0, 0] == pytest.approx(1.0, rel=1e-3)
        assert len(calls) == 1
        assert reader.last_time_step.sequence == 1

    def test_elapsed_mode_blank_time_value_reads_first(self, synthetic_mas_dir):
        reader = _directory_reader(synthetic_mas_dir)
        graph, read = self._wired(reader)
        reader.params.set("time_mode", "elapsed")
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        assert reader.params["time_value"].is_blank
        assert reader.last_time_step.sequence == 1

    def test_elapsed_mode_unit_change_rederives_bounds(self, synthetic_mas_dir):
        reader = _directory_reader(synthetic_mas_dir)
        graph, read = self._wired(reader)
        reader.params.set("time_mode", "elapsed")
        graph.evaluate([read.id])
        fnormt_max = reader.params["time_value"].maximum
        reader.params["time_value"].set_unit("h")
        graph.mark_dirty(reader.id)
        graph.evaluate([read.id])
        # One FNORMT is ~1445.87 s, i.e. ~0.4 h.
        assert reader.params["time_value"].maximum == pytest.approx(
            fnormt_max * 1445.87 / 3600.0, rel=1e-3
        )
        reader.params.set("time_value", reader.params["time_value"].maximum)
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        assert reader.last_time_step.sequence == 3

    def test_blank_t0_fails_by_date_but_not_by_sequence_or_time(
        self, synthetic_mas_dir
    ):
        reader = _directory_reader(synthetic_mas_dir)
        reader.params.set("t0", "")
        graph, read = self._wired(reader)
        reader.params.set("time_mode", "value")
        result = graph.evaluate([read.id])
        assert reader.id in result.failed
        assert "t0" in str(result.failed[reader.id])
        for mode in ("index", "elapsed"):
            reader.params.set("time_mode", mode)
            graph.mark_dirty(reader.id)
            result = graph.evaluate([read.id])
            assert read.id not in result.failed, mode
            note = reader.last_time_step
            assert note.iso is None
            assert note.elapsed.startswith("t = ")
            assert reader.params["time"].is_blank

    def test_ambiguous_quantity_without_component_fails(self, tmp_path, synthetic_mas_dir):
        import numpy as np
        import psi_io

        from _pva.tests.helpers import MAS_F, MAS_P, MAS_R, MAS_T

        psi_io.wrhdf_3d(
            str(synthetic_mas_dir / "bt000001.h5"),
            MAS_R,
            MAS_T,
            MAS_P,
            np.ascontiguousarray(np.transpose(MAS_F)),
        )
        graph = Graph()
        reader = _directory_reader(synthetic_mas_dir)
        reader.params.set("quantities", [{"name": "br"}, {"name": "bt"}])
        read = ReadNode()
        graph.add_node(reader)
        graph.add_node(read)
        graph.connect(reader.id, read.id, "reader")
        result = graph.evaluate([read.id])
        assert read.id in result.failed
        assert "connect one quantity dot" in str(result.failed[read.id])

    def test_component_drag_resolves_quantity(self, tmp_path, synthetic_mas_dir):
        import numpy as np
        import psi_io

        from _pva.tests.helpers import MAS_F, MAS_P, MAS_R, MAS_T

        psi_io.wrhdf_3d(
            str(synthetic_mas_dir / "bt000001.h5"),
            MAS_R,
            MAS_T,
            MAS_P,
            np.ascontiguousarray(np.transpose(MAS_F * 5.0)),
        )
        graph = Graph()
        reader = _directory_reader(synthetic_mas_dir)
        reader.params.set("quantities", [{"name": "br"}, {"name": "bt"}])
        read = ReadNode()
        read.params.set("method", "all")
        graph.add_node(reader)
        graph.add_node(read)
        graph.connect(reader.id, read.id, "reader")
        # A quantity drag sets `Port.component` directly (via
        # `_apply_component_selection` -- a controller-layer concern;
        # Rule 3's occupancy exception already means the edge itself
        # never carries a component here).
        read.inputs["reader"].component = "bt"
        graph.evaluate([read.id])  # warm up: builds the engine, refreshes domains
        reader.params.set("time_index", 1)
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        payload = result.root_payloads[read.id]
        (name,) = payload.values
        assert name == "bt"
        assert payload.values["bt"].value[0, 0, 0] == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# Tracer (directory set)
# ---------------------------------------------------------------------------


class TestTracerDirectorySet:
    def test_non_mas_fileset_fails_naming_port(self, synthetic_mas_dir, fake_tracer):
        graph = Graph()
        # A fresh Custom 3D File defaults to raw mode (scales="attached"
        # but mesh blank -> raw) -- a legitimate directory set, just
        # not a MAS-format one mapfl can trace.
        raw_reader = Custom3DFileNode()
        raw_reader.params.set("source", "directory")
        raw_reader.params.set("directory", str(synthetic_mas_dir))
        raw_reader.params.set("pattern", "{var}{seq:06d}.h5")
        raw_reader.params.set("quantities", [{"name": "br"}])
        raw_reader.params.set("axes", "r,t,p")
        tracer = TracerNode()
        graph.add_node(raw_reader)
        graph.add_node(tracer)
        graph.connect(raw_reader.id, tracer.id, "br")
        result = graph.evaluate([tracer.id])
        assert tracer.id in result.failed
        assert "'br'" in str(result.failed[tracer.id])

    def test_tracer_declares_no_time_rows(self, synthetic_mas_dir, fake_tracer):
        graph = Graph()
        reader = _directory_reader(synthetic_mas_dir)
        tracer = TracerNode()
        graph.add_node(reader)
        graph.add_node(tracer)
        assert tracer.visible_params() == ()
        for name in ("time_mode", "time_index", "time", "time_value"):
            assert name not in tracer.params
        assert not hasattr(tracer, "last_time_step")
        graph.connect(reader.id, tracer.id, "br")
        graph.evaluate([tracer.id])  # warm up (fails on missing bt/bp)
        assert tracer.visible_params() == ()

    @staticmethod
    def _write_triplet_dir(directory) -> None:
        import numpy as np
        import psi_io

        from _pva.tests.helpers import MAS_F, MAS_P, MAS_R, MAS_T

        directory.mkdir(exist_ok=True)
        for seq, scale in enumerate((1.0, 2.0, 3.0), start=1):
            for q in ("br", "bt", "bp"):
                psi_io.wrhdf_3d(
                    str(directory / f"{q}{seq:06d}.h5"),
                    MAS_R,
                    MAS_T,
                    MAS_P,
                    np.ascontiguousarray(np.transpose(MAS_F * scale)),
                )

    def test_reader_step_swap_avoids_restart_but_source_change_does_not(
        self, tmp_path, fake_tracer
    ):
        directory = tmp_path / "mas_dir"
        self._write_triplet_dir(directory)

        graph = Graph()
        reader = MASFileNode()
        reader.params.set("source", "directory")
        reader.params.set("directory", str(directory))
        reader.params.set("pattern", "{var}{seq:06d}.h5")
        reader.params.set("t0", "2024-01-01T00:00:00")
        reader.params.set("quantities", [{"name": "br"}, {"name": "bt"}, {"name": "bp"}])
        tracer = TracerNode()
        graph.add_node(reader)
        graph.add_node(tracer)
        for port in ("br", "bt", "bp"):
            graph.connect(reader.id, tracer.id, port, port)
            tracer.inputs[port].component = port

        result = graph.evaluate([tracer.id])
        assert tracer.id not in result.failed
        assert len(fake_tracer.instances) == 1
        (inst,) = fake_tracer.instances
        assert inst.load_calls == []

        # A same-source step change on the reader: neither node goes
        # identity dirty, no subprocess restart, but the live handle
        # receives the new paths via `load_fields`.
        reader.params.set("time_index", 2)
        assert reader.identity_dirty is False
        assert tracer.identity_dirty is False
        result = graph.evaluate([tracer.id])
        assert tracer.id not in result.failed
        assert reader.identity_dirty is False
        assert tracer.identity_dirty is False
        assert len(fake_tracer.instances) == 1  # no restart
        assert len(inst.load_calls) == 1
        new_br, new_bt, new_bp = inst.load_calls[0]
        assert "000002" in new_br and "000002" in new_bt and "000002" in new_bp

        # A genuine source change (a different directory) DOES dirty
        # identity and rebuild the subprocess.
        other_directory = tmp_path / "mas_dir_2"
        self._write_triplet_dir(other_directory)
        reader.params.set("directory", str(other_directory))
        result = graph.evaluate([tracer.id])
        assert tracer.id not in result.failed
        assert len(fake_tracer.instances) == 2  # restarted

    def _triplet_tracer(self, tmp_path, *, refresh=True):
        directory = tmp_path / "mas_dir"
        self._write_triplet_dir(directory)
        graph = Graph()
        reader = MASFileNode()
        reader.params.set("source", "directory")
        reader.params.set("directory", str(directory))
        reader.params.set("pattern", "{var}{seq:06d}.h5")
        reader.params.set("t0", "2024-01-01T00:00:00")
        reader.params.set("quantities", [{"name": "br"}, {"name": "bt"}, {"name": "bp"}])
        tracer = TracerNode()
        graph.add_node(reader)
        graph.add_node(tracer)
        for port in ("br", "bt", "bp"):
            graph.connect(reader.id, tracer.id, port, port)
            tracer.inputs[port].component = port
        if refresh:
            graph.mark_dirty(reader.id)  # the controller's edit hook: domains stale
        return graph, reader, tracer

    def test_reader_step_bounds_after_tracer_evaluation(self, tmp_path, fake_tracer):
        graph, reader, tracer = self._triplet_tracer(tmp_path)
        result = graph.evaluate([tracer.id])
        assert tracer.id not in result.failed
        index = reader.params["time_index"]
        assert (index.minimum, index.maximum, index.derived) == (1, 3, 1)
        time = reader.params["time"]
        assert time.derived == time.minimum
        assert reader.params["time_index"].label == "Sequence"
        assert reader.params["time"].label == "Date (nearest file)"

    def test_reader_time_index_is_a_sequence_number(self, tmp_path, fake_tracer):
        graph, reader, tracer = self._triplet_tracer(tmp_path)
        graph.evaluate([tracer.id])
        reader.params.set("time_index", 3)
        result = graph.evaluate([tracer.id])
        assert tracer.id not in result.failed
        (inst,) = fake_tracer.instances
        assert all("000003" in path for path in inst.load_calls[-1])

    def test_value_mode_blank_time_fails(self, tmp_path, fake_tracer):
        graph, reader, tracer = self._triplet_tracer(tmp_path, refresh=False)
        reader.params.set("time_mode", "value")
        # No domain refresh ran, so `time` has no derived default.
        graph._stale_domains.discard(reader.id)
        result = graph.evaluate([tracer.id])
        assert reader.id in result.failed
        assert "time is blank" in str(result.failed[reader.id])

    def test_value_mode_time_at_a_knot_loads_that_sequence(self, tmp_path, fake_tracer):
        graph, reader, tracer = self._triplet_tracer(tmp_path)
        graph.evaluate([tracer.id])
        reader.params.set("time_mode", "value")
        reader.params.set("time", reader.params["time"].maximum)
        result = graph.evaluate([tracer.id])
        assert tracer.id not in result.failed
        (inst,) = fake_tracer.instances
        assert all("000003" in path for path in inst.load_calls[-1])
        assert len(inst.load_calls[-1]) == 3


# ---------------------------------------------------------------------------
# Rule 3's occupancy exception on real reader/tracer ports
# ---------------------------------------------------------------------------


class TestGeneratorPortOccupancy:
    def test_read_reader_port_ignores_component(self):
        graph = Graph()
        a, b, read = MASFileNode(), MASFileNode(), ReadNode()
        for node in (a, b, read):
            graph.add_node(node)
        graph.connect(a.id, read.id, "reader")
        with pytest.raises(TopologyError, match="regardless of quantity"):
            graph.connect(b.id, read.id, "reader", component="bt")

    def test_tracer_br_port_ignores_component(self, fake_tracer):
        graph = Graph()
        a, b, tracer = MASFileNode(), MASFileNode(), TracerNode()
        for node in (a, b, tracer):
            graph.add_node(node)
        graph.connect(a.id, tracer.id, "br")
        with pytest.raises(TopologyError, match="regardless of quantity"):
            graph.connect(b.id, tracer.id, "br", component="bt")


# ---------------------------------------------------------------------------
# DateTime controller
# ---------------------------------------------------------------------------


class TestDateTimeNode:
    def test_registered(self):
        spec = NODE_REGISTRY.get("DateTime")
        assert spec.family == "primitives"

    def test_output_kind(self):
        node = NODE_REGISTRY.get("DateTime").cls()
        from _pva.base.nodes.abc import Kind

        assert node.output_kind() == Kind("primitive", "time")

    def test_evaluate_wraps_timestamp(self):
        node = NODE_REGISTRY.get("DateTime").cls()
        node.params.set("value", "2024-06-01T12:00:00")
        out = node.evaluate({})
        assert isinstance(out, TimeStamp)
        assert out.index is None
        assert out.iso == "2024-06-01T12:00:00"

    def test_blank_value_fails(self):
        node = NODE_REGISTRY.get("DateTime").cls()
        with pytest.raises(EvaluationError, match="blank"):
            node.evaluate({})

    def test_value_kind_is_datetime(self):
        node = NODE_REGISTRY.get("DateTime").cls()
        assert node.params["value"].kind is ParamKind.DATETIME


# ---------------------------------------------------------------------------
# Directory-set Quantities cards (Stage "Directory-set Quantities
# cards"): declared/visible order, per-entry engine kwargs, the
# Custom 3D mode rule, and the refused old STRLIST shape.
# ---------------------------------------------------------------------------


class TestDirectoryModeParamOrder:
    """Design decision 6: ``source, directory, pattern,
    t0, sequence_scale, [dt|ratio|deltas|table_path],
    time_mode, time_index|time, quantities, target, <remaining extras>``."""

    def test_mas_directory_visible_order(self, synthetic_mas_dir):
        node = _directory_reader(synthetic_mas_dir)
        assert node.visible_params() == (
            "source",
            "directory",
            "pattern",
            "t0",
            "sequence_scale",
            "dt",
            "time_mode",
            "time_index",
            "quantities",
            "target",
        )

    def test_mas_directory_visible_order_by_time(self, synthetic_mas_dir):
        node = _directory_reader(synthetic_mas_dir)
        node.params.set("time_mode", "value")
        assert node.visible_params() == (
            "source",
            "directory",
            "pattern",
            "t0",
            "sequence_scale",
            "dt",
            "time_mode",
            "time",
            "quantities",
            "target",
        )

    def test_mas_directory_visible_order_by_elapsed_time(self, synthetic_mas_dir):
        node = _directory_reader(synthetic_mas_dir)
        node.params.set("time_mode", "elapsed")
        assert node.visible_params() == (
            "source",
            "directory",
            "pattern",
            "t0",
            "sequence_scale",
            "dt",
            "time_mode",
            "time_value",
            "quantities",
            "target",
        )

    def test_custom3d_directory_visible_order(self, synthetic_mas_dir):
        node = Custom3DFileNode()
        node.params.set("source", "directory")
        node.params.set("directory", str(synthetic_mas_dir))
        node.params.set("pattern", "{var}{seq:06d}.h5")
        assert node.visible_params() == (
            "source",
            "directory",
            "pattern",
            "t0",
            "sequence_scale",
            "dt",
            "time_mode",
            "time_index",
            "quantities",
            "target",
            "scalar",
            "order",
            "axes",
            "scales",
            "scale_r",
            "scale_t",
            "scale_p",
        )


class TestSharedFieldsHiddenInDirectoryMode:
    def test_mas_variable_unit_mesh_hidden_in_directory_visible_in_path(
        self, synthetic_mas_dir
    ):
        node = _directory_reader(synthetic_mas_dir)
        names = node.visible_params()
        assert "variable" not in names
        assert "unit" not in names
        assert "mesh" not in names

        node.params.set("source", "path")
        names = node.visible_params()
        assert "variable" in names
        assert "unit" in names
        assert "mesh" in names

    def test_custom3d_variable_unit_mesh_hidden_in_directory_visible_in_path(
        self, synthetic_mas_dir
    ):
        node = Custom3DFileNode()
        node.params.set("source", "directory")
        node.params.set("directory", str(synthetic_mas_dir))
        node.params.set("pattern", "{var}{seq:06d}.h5")
        names = node.visible_params()
        assert "variable" not in names
        assert "unit" not in names
        assert "mesh" not in names

        node.params.set("source", "path")
        names = node.visible_params()
        assert "variable" in names
        assert "unit" in names
        assert "mesh" in names


class TestQuantitiesRescan:
    def test_editing_directory_and_pattern_narrows_choices_without_touching_value(
        self, synthetic_mas_dir
    ):
        node = MASFileNode()
        node.params.set("source", "directory")
        node.params.set("quantities", [{"name": "stale"}])
        node.params.set("pattern", "{var}{seq:06d}.h5")
        node.params.set("directory", str(synthetic_mas_dir))
        assert node.params["quantities"].choices == ["br"]
        assert node.params["quantities"].value == (
            {"name": "stale", "quantity": "", "unit": "", "mesh": ""},
        )


class TestQuantitiesDerived:
    def test_refresh_sets_per_entry_derived(self, synthetic_mas_dir):
        node = _directory_reader(synthetic_mas_dir)
        node.refresh_domains({})
        quantities = node.params["quantities"]
        assert quantities.derived == (
            {"name": "br", "quantity": "br", "unit": "MAS_b", "mesh": "HMM"},
        )
        assert quantities.value == (
            {"name": "br", "quantity": "", "unit": "", "mesh": ""},
        )

    def test_entry_override_reflected_in_derived(self, synthetic_mas_dir):
        node = _directory_reader(synthetic_mas_dir)
        node.params.set("quantities", [{"name": "br", "quantity": "vr"}])
        node.refresh_domains({})
        entry = node.params["quantities"].derived[0]
        assert entry["quantity"] == "vr"
        assert entry["unit"] == "MAS_v"

    def test_refresh_failure_clears_quantities_derived(
        self, synthetic_mas_dir, tmp_path
    ):
        node = _directory_reader(synthetic_mas_dir)
        node.refresh_domains({})
        assert node.params["quantities"].derived is not None
        node.params.set("directory", str(tmp_path / "nowhere"))
        node.refresh_domains({})
        assert node.params["quantities"].derived is None

    def test_shared_params_not_derived_in_directory_mode(self, synthetic_mas_dir):
        node = _directory_reader(synthetic_mas_dir)
        node.refresh_domains({})
        for name in ("variable", "unit", "mesh"):
            assert node.params[name].derived is None

    def test_custom3d_raw_directory_derived_unit_dimensionless(
        self, synthetic_mas_dir
    ):
        node = Custom3DFileNode()
        node.params.set("source", "directory")
        node.params.set("directory", str(synthetic_mas_dir))
        node.params.set("pattern", "{var}{seq:06d}.h5")
        node.params.set("axes", "r,t,p")
        node.params.set("quantities", [{"name": "br"}])
        assert node._engine_mode() == "raw"
        node.refresh_domains({})
        entry = node.params["quantities"].derived[0]
        assert entry["unit"] == "dimensionless"
        assert entry["mesh"] == ""


class TestPerEntryEngineKwargs:
    """Design decision 5: ``name`` is the quantity override or the
    discovered name (both engine modes); ``unit``/``mesh`` apply only
    when the entry's own value is non-blank."""

    @staticmethod
    def _spy_reader_engine(monkeypatch) -> list[tuple[str, dict]]:
        import _pva.base.nodes.readers as readers_mod

        calls: list[tuple[str, dict]] = []
        real_engine = readers_mod.ReaderEngine

        class _SpyEngine:
            def __init__(self, file, mode="raw", **kwargs):
                calls.append((mode, dict(kwargs)))
                self._delegate = real_engine(file, mode=mode, **kwargs)

            def __getattr__(self, item):
                return getattr(self._delegate, item)

        monkeypatch.setattr(readers_mod, "ReaderEngine", _SpyEngine)
        return calls

    def test_mas_mode_applies_quantity_override_and_non_blank_unit(
        self, synthetic_mas_dir, monkeypatch
    ):
        calls = self._spy_reader_engine(monkeypatch)
        node = MASFileNode()
        node.params.set("source", "directory")
        node.params.set("directory", str(synthetic_mas_dir))
        node.params.set("pattern", "{var}{seq:06d}.h5")
        node.params.set(
            "quantities",
            [{"name": "br", "quantity": "vr", "unit": "G", "mesh": ""}],
        )
        engine = node.evaluate({})
        engine.reader("br", 1)
        mode, kwargs = calls[-1]
        assert mode == "mas"
        assert kwargs["name"] == "vr"
        assert kwargs["unit"] == "G"
        assert "mesh" not in kwargs or not kwargs["mesh"]

    def test_mas_mode_applies_non_blank_mesh(self, synthetic_mas_dir, monkeypatch):
        calls = self._spy_reader_engine(monkeypatch)
        node = MASFileNode()
        node.params.set("source", "directory")
        node.params.set("directory", str(synthetic_mas_dir))
        node.params.set("pattern", "{var}{seq:06d}.h5")
        node.params.set("quantities", [{"name": "br", "mesh": "mmm"}])
        engine = node.evaluate({})
        engine.reader("br", 1)
        mode, kwargs = calls[-1]
        assert mode == "mas"
        assert kwargs["mesh"] == "mmm"

    def test_mas_mode_falls_back_to_discovered_name_when_quantity_blank(
        self, synthetic_mas_dir, monkeypatch
    ):
        calls = self._spy_reader_engine(monkeypatch)
        node = MASFileNode()
        node.params.set("source", "directory")
        node.params.set("directory", str(synthetic_mas_dir))
        node.params.set("pattern", "{var}{seq:06d}.h5")
        node.params.set("quantities", [{"name": "br"}])
        engine = node.evaluate({})
        engine.reader("br", 1)
        mode, kwargs = calls[-1]
        assert mode == "mas"
        assert kwargs["name"] == "br"

    def test_raw_mode_gets_discovered_name_as_array_label(
        self, synthetic_mas_dir, monkeypatch
    ):
        calls = self._spy_reader_engine(monkeypatch)
        node = Custom3DFileNode()
        node.params.set("source", "directory")
        node.params.set("directory", str(synthetic_mas_dir))
        node.params.set("pattern", "{var}{seq:06d}.h5")
        node.params.set("axes", "r,t,p")
        node.params.set("quantities", [{"name": "br"}])  # mesh blank -> raw
        assert node._engine_mode() == "raw"
        engine = node.evaluate({})
        engine.reader("br", 1)
        mode, kwargs = calls[-1]
        assert mode == "raw"
        assert kwargs["name"] == "br"


class TestCustom3DDirectoryModeRule:
    """Design decision 5: Custom 3D directory mode is ``'mas'`` iff
    ``scales == 'attached'`` and every entry's ``mesh`` is non-blank,
    else ``'raw'``."""

    @staticmethod
    def _node(directory) -> Custom3DFileNode:
        node = Custom3DFileNode()
        node.params.set("source", "directory")
        node.params.set("directory", str(directory))
        node.params.set("pattern", "{var}{seq:06d}.h5")
        node.params.set("axes", "r,t,p")
        return node

    def test_all_entries_with_mesh_selects_mas(self, synthetic_mas_dir):
        node = self._node(synthetic_mas_dir)
        node.params.set(
            "quantities",
            [{"name": "br", "mesh": "mmm"}, {"name": "bt", "mesh": "mmm"}],
        )
        assert node._engine_mode() == "mas"

    def test_one_blank_mesh_selects_raw(self, synthetic_mas_dir):
        node = self._node(synthetic_mas_dir)
        node.params.set(
            "quantities",
            [{"name": "br", "mesh": "mmm"}, {"name": "bt", "mesh": ""}],
        )
        assert node._engine_mode() == "raw"


class TestStaleQuantityFailsAtEvaluate:
    def test_stale_entry_name_fails_with_matched_no_files(self, synthetic_mas_dir):
        graph = Graph()
        reader = MASFileNode()
        reader.params.set("source", "directory")
        reader.params.set("directory", str(synthetic_mas_dir))
        reader.params.set("pattern", "{var}{seq:06d}.h5")
        reader.params.set("quantities", [{"name": "typo_quantity"}])
        read = ReadNode()
        graph.add_node(reader)
        graph.add_node(read)
        graph.connect(reader.id, read.id, "reader")
        # The FileSetEngine builds (and so scans the directory) eagerly
        # at reader-evaluate time (`GeneratorNode.engine`'s own
        # `engine.build()` call) -- the failure lands on the reader,
        # not the downstream Read that never gets to run.
        result = graph.evaluate([read.id])
        assert reader.id in result.failed
        assert "matched no files" in str(result.failed[reader.id])


class TestOldQuantitiesShapeRefused:
    """The old ``.pyv`` shape (a plain list of names) is refused, not
    migrated."""

    def test_plain_list_of_names_raises_validation_error_on_set(
        self, synthetic_mas_dir
    ):
        node = _directory_reader(synthetic_mas_dir)
        with pytest.raises(ValidationError, match="mapping"):
            node.params.set("quantities", ["br", "bt"])

    def test_plain_list_of_names_raises_session_error_on_load(self, tmp_path):
        graph = Graph()
        reader = _directory_reader(tmp_path)
        graph.add_node(reader)
        target = save_session(graph, tmp_path / "case")

        import yaml

        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        (entry,) = (e for e in doc["nodes"] if e["id"] == reader.id)
        entry["params"]["quantities"] = ["br"]
        target.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")

        with pytest.raises(SessionError):
            load_session(target)


# ---------------------------------------------------------------------------
# Stack (Table/Geometry) directory sets: one whole file per step,
# the reader's step rows choose the file.
# ---------------------------------------------------------------------------


class TestTableDirectorySet:
    def test_table_directory_read_all_time_index_picks_step(
        self, synthetic_table_dir
    ):
        graph = Graph()
        reader = _table_directory_reader(synthetic_table_dir)
        read = ReadNode()
        graph.add_node(reader)
        graph.add_node(read)
        graph.connect(reader.id, read.id, "reader")
        graph.evaluate([read.id])  # warm up: builds the engine, refreshes domains
        reader.params.set("time_index", 3)
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        payload = result.root_payloads[read.id]
        assert payload.r.value == pytest.approx([3.0])
        assert payload.values["val"].value == pytest.approx([30.0])

    def test_table_directory_time_param_nearest_picks_step(self, synthetic_table_dir):
        graph = Graph()
        reader = _table_directory_reader(synthetic_table_dir)
        read = ReadNode()
        graph.add_node(reader)
        graph.add_node(read)
        graph.connect(reader.id, read.id, "reader")
        reader.params.set("time_mode", "value")
        graph.evaluate([read.id])  # warm up
        # The last sequence's own timestamp -> exact hit.
        reader.params.set("time", reader.params["time"].maximum)
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        payload = result.root_payloads[read.id]
        assert payload.r.value == pytest.approx([3.0])

        # Strictly between seq 1 (r=1.0) and seq 2 (r=2.0), off knot --
        # nearer seq 1.
        lo = mjd_from_iso(reader.params["time"].minimum)
        hi = mjd_from_iso(reader.params["time"].maximum)
        reader.params.set("time", iso_from_mjd(lo + 0.125 * (hi - lo)))
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        payload = result.root_payloads[read.id]
        assert payload.r.value == pytest.approx([1.0])
        assert reader.last_time_step.sequence == 1

    def test_table_directory_elapsed_mode_nearest_picks_step(
        self, synthetic_table_dir
    ):
        graph = Graph()
        reader = _table_directory_reader(synthetic_table_dir)
        read = ReadNode()
        graph.add_node(reader)
        graph.add_node(read)
        graph.connect(reader.id, read.id, "reader")
        reader.params.set("time_mode", "elapsed")
        graph.evaluate([read.id])  # warm up
        reader.params.set("time_value", reader.params["time_value"].maximum)
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        assert result.root_payloads[read.id].r.value == pytest.approx([3.0])
        lo = reader.params["time_value"].minimum
        hi = reader.params["time_value"].maximum
        reader.params.set("time_value", lo + 0.125 * (hi - lo))
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        assert result.root_payloads[read.id].r.value == pytest.approx([1.0])
        assert reader.last_time_step.sequence == 1

    def test_reader_sets_last_time_step_for_stack_fileset(self, synthetic_table_dir):
        graph = Graph()
        reader = _table_directory_reader(synthetic_table_dir)
        read = ReadNode()
        graph.add_node(reader)
        graph.add_node(read)
        graph.connect(reader.id, read.id, "reader")
        reader.params.set("time_index", 2)
        graph.evaluate([read.id])
        assert reader.last_time_step.files == ("pos000002.csv",)
        reader.params.set("time_mode", "value")
        reader.params.set("time", reader.params["time"].maximum)
        graph.evaluate([read.id])
        assert reader.last_time_step.sequence == 3

    def test_table_directory_method_index_refused(self, synthetic_table_dir):
        graph = Graph()
        reader = _table_directory_reader(synthetic_table_dir)
        read = ReadNode()
        read.params.set("method", "index")
        graph.add_node(reader)
        graph.add_node(read)
        graph.connect(reader.id, read.id, "reader")
        result = graph.evaluate([read.id])
        assert read.id in result.failed
        assert "method='all'" in str(result.failed[read.id])

    def test_directory_table_dots_summary(self, synthetic_table_dir):
        reader = _table_directory_reader(synthetic_table_dir)
        summary = reader.evaluate({}).summary()
        (component,) = summary.components
        assert component.name == "pos"

    def test_read_over_stack_fileset_shows_no_time_rows(self, synthetic_table_dir):
        graph = Graph()
        reader = _table_directory_reader(synthetic_table_dir)
        read = ReadNode()
        graph.add_node(reader)
        graph.add_node(read)
        graph.connect(reader.id, read.id, "reader")
        graph.evaluate([read.id])  # warm up: builds the engine, refreshes domains
        assert read.visible_params() == ("method",)

    def test_table_reader_time_column_is_the_column_picker(self, synthetic_table_dir):
        reader = _table_directory_reader(synthetic_table_dir)
        assert "time_column" in reader.params
        assert reader.params["time_column"].label == "Time Column (optional)"
        assert reader.params["time"].label == "Date (nearest file)"

    def test_table_directory_narrows_column_pickers_from_first_step(
        self, synthetic_table_dir
    ):
        node = TableCSVNode()
        node.params.set("source", "directory")
        node.params.set("directory", str(synthetic_table_dir))
        node.params.set("pattern", "{var}{seq:06d}.csv")
        node.params.set("quantities", [{"name": "pos"}])
        node.refresh_domains({})
        assert set(node.params["c1"].choices) == {"r", "t", "p", "val"}
        assert set(node.params["values"].choices) == {"r", "t", "p", "val"}

    def test_tracer_refuses_table_fileset_cleanly(self, synthetic_table_dir):
        graph = Graph()
        reader = _table_directory_reader(synthetic_table_dir)
        tracer = TracerNode()
        graph.add_node(reader)
        graph.add_node(tracer)
        graph.connect(reader.id, tracer.id, "br")
        result = graph.evaluate([tracer.id])
        assert tracer.id in result.failed
        assert "requires a MAS reader handle" in str(result.failed[tracer.id])

    def test_vector_field_refuses_table_fileset_cleanly(self, synthetic_table_dir):
        graph = Graph()
        reader = _table_directory_reader(synthetic_table_dir)
        vf = VectorFieldNode()
        graph.add_node(reader)
        graph.add_node(vf)
        # Wire all three ports (the unwired-port check fires first
        # otherwise) -- the table fileset refusal fires at build time.
        graph.connect(reader.id, vf.id, "r")
        graph.connect(reader.id, vf.id, "t")
        graph.connect(reader.id, vf.id, "p")
        result = graph.evaluate([vf.id])
        assert vf.id in result.failed
        assert "supports grid readers only" in str(result.failed[vf.id])


class TestGeometryDirectorySet:
    def test_geometry_directory_read_all_by_time_index(self, synthetic_geometry_dir):
        graph = Graph()
        reader = _geometry_directory_reader(synthetic_geometry_dir)
        read = ReadNode()
        graph.add_node(reader)
        graph.add_node(read)
        graph.connect(reader.id, read.id, "reader")
        graph.evaluate([read.id])  # warm up
        reader.params.set("time_index", 2)
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        payload = result.root_payloads[read.id]
        # sequence 2 -> the second sequence file, offset 1.0.
        np.testing.assert_allclose(payload.r.value, [11.0, 21.0, 31.0, 41.0])

    def test_geometry_directory_value_mode_picks_nearest_file(
        self, synthetic_geometry_dir
    ):
        graph = Graph()
        reader = _geometry_directory_reader(synthetic_geometry_dir)
        read = ReadNode()
        graph.add_node(reader)
        graph.add_node(read)
        graph.connect(reader.id, read.id, "reader")
        reader.params.set("time_mode", "value")
        graph.evaluate([read.id])  # warm up
        lo = mjd_from_iso(reader.params["time"].minimum)
        hi = mjd_from_iso(reader.params["time"].maximum)
        reader.params.set("time", iso_from_mjd(lo + 0.125 * (hi - lo)))
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        np.testing.assert_allclose(
            result.root_payloads[read.id].r.value, [10.0, 20.0, 30.0, 40.0]
        )
        assert reader.last_time_step.sequence == 1


class TestUsedFiles:
    """``used_files()`` after evaluation names the selected sequence's
    files, absolute."""

    def test_reader_is_empty_before_evaluation(self, synthetic_mas_dir):
        assert _directory_reader(synthetic_mas_dir).used_files() == ()

    def test_reader_names_the_selected_sequence_file(self, synthetic_mas_dir):
        reader = _directory_reader(synthetic_mas_dir)
        graph, read = TestReadNodeDirectorySet._wired(reader)
        graph.evaluate([read.id])
        reader.params.set("time_index", 3)
        graph.evaluate([read.id])
        assert reader.used_files() == (
            ("br", str(synthetic_mas_dir / "br000003.h5")),
        )

    def test_read_is_empty_before_evaluation_and_names_the_file_after(
        self, synthetic_mas_dir
    ):
        reader = _directory_reader(synthetic_mas_dir)
        graph, read = TestReadNodeDirectorySet._wired(reader)
        assert read.used_files() == ()
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        assert read.used_files() == (("br", str(synthetic_mas_dir / "br000001.h5")),)

    def test_read_with_a_component_names_that_quantity_only(self, tmp_path):
        TestTracerDirectorySet._write_triplet_dir(tmp_path)
        reader = MASFileNode()
        reader.params.set("source", "directory")
        reader.params.set("directory", str(tmp_path))
        reader.params.set("pattern", "{var}{seq:06d}.h5")
        reader.params.set("quantities", [{"name": "br"}, {"name": "bt"}])
        graph, read = TestReadNodeDirectorySet._wired(reader)
        read.inputs["reader"].component = "bt"
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        assert read.used_files() == (("bt", str(tmp_path / "bt000001.h5")),)

    def test_tracer_names_the_triplet_for_the_selected_sequence(
        self, tmp_path, fake_tracer
    ):
        directory = tmp_path / "mas_dir"
        TestTracerDirectorySet._write_triplet_dir(directory)
        graph = Graph()
        reader = MASFileNode()
        reader.params.set("source", "directory")
        reader.params.set("directory", str(directory))
        reader.params.set("pattern", "{var}{seq:06d}.h5")
        reader.params.set(
            "quantities", [{"name": "br"}, {"name": "bt"}, {"name": "bp"}]
        )
        tracer = TracerNode()
        graph.add_node(reader)
        graph.add_node(tracer)
        for port in ("br", "bt", "bp"):
            graph.connect(reader.id, tracer.id, port, port)
            tracer.inputs[port].component = port
        reader.params.set("time_index", 2)
        result = graph.evaluate([tracer.id])
        assert tracer.id not in result.failed
        assert tracer.used_files() == tuple(
            (q, str(directory / f"{q}000002.h5")) for q in ("br", "bt", "bp")
        )

    def test_vector_field_names_the_member_files(self, tmp_path):
        directory = tmp_path / "mas_dir"
        TestTracerDirectorySet._write_triplet_dir(directory)
        graph = Graph()
        reader = MASFileNode()
        reader.params.set("source", "directory")
        reader.params.set("directory", str(directory))
        reader.params.set("pattern", "{var}{seq:06d}.h5")
        reader.params.set("quantities", [{"name": "br"}])
        vf = VectorFieldNode()
        graph.add_node(reader)
        graph.add_node(vf)
        for port in ("r", "t", "p"):
            graph.connect(reader.id, vf.id, port)
            vf.inputs[port].component = "br"
        graph.evaluate([vf.id])
        assert vf.used_files() == tuple(
            (slot, str(directory / "br000001.h5")) for slot in ("r", "t", "p")
        )

    def test_table_reader_names_its_file(self, synthetic_table_dir):
        reader = _table_directory_reader(synthetic_table_dir)
        graph, read = TestReadNodeDirectorySet._wired(reader)
        reader.params.set("time_index", 2)
        graph.evaluate([read.id])
        assert reader.used_files() == (
            ("pos", str(synthetic_table_dir / "pos000002.csv")),
        )

    def test_trace_nodes_name_the_tracer_files(self, tmp_path, fake_tracer):
        from _pva.base.nodes.materializers import (
            TraceDomainNode,
            TraceMultiDomainNode,
        )

        directory = tmp_path / "mas_dir"
        TestTracerDirectorySet._write_triplet_dir(directory)
        graph = Graph()
        reader = MASFileNode()
        reader.params.set("source", "directory")
        reader.params.set("directory", str(directory))
        reader.params.set("pattern", "{var}{seq:06d}.h5")
        reader.params.set(
            "quantities", [{"name": "br"}, {"name": "bt"}, {"name": "bp"}]
        )
        tracer = TracerNode()
        trace = TraceDomainNode()
        multi = TraceMultiDomainNode()
        for node in (reader, tracer, trace, multi):
            graph.add_node(node)
        for port in ("br", "bt", "bp"):
            graph.connect(reader.id, tracer.id, port, port)
            tracer.inputs[port].component = port
        graph.connect(tracer.id, trace.id, "tracer")
        graph.connect(tracer.id, multi.id, "cor")
        graph.connect(tracer.id, multi.id, "hel")
        assert trace.used_files() == ()
        graph.evaluate([trace.id, multi.id])  # outcome irrelevant: files are read first
        expected = tuple((q, str(directory / f"{q}000001.h5")) for q in ("br", "bt", "bp"))
        assert trace.used_files() == expected
        assert multi.used_files() == tuple(
            (f"{dom} {q}", path) for dom in ("cor", "hel") for q, path in expected
        )


class TestCacheSource:
    """``source == "cache"``: the directory group over the export cache
    folder."""

    @pytest.fixture()
    def cache(self, monkeypatch, tmp_path) -> Path:
        import _pva.base.nodes.readers as readers_mod
        from _pva.base.settings import Settings
        from _pva.tests.helpers import write_mas_file

        folder = tmp_path / "exports"
        folder.mkdir()
        settings = Settings(tmp_path / "settings.yaml")
        settings.set("data.export_directory", str(folder))
        monkeypatch.setattr(readers_mod, "get_settings", lambda: settings)
        for name in ("br001.h5", "bt001.h5"):
            write_mas_file(folder / name)
        return folder

    @pytest.mark.parametrize("name, cls", _READER_TYPES)
    def test_every_directory_capable_reader_offers_cache(self, name, cls):
        param = cls().params["source"]
        assert param.choices.index("cache") == param.choices.index("directory") + 1
        assert param.choice_labels["cache"] == "Cache Directory"

    def test_a_reader_without_directory_source_does_not_offer_it(self):
        class _PathOnly(MASFileNode):
            __slots__ = ()
            _DIRECTORY_SOURCE = False

        assert "cache" not in _PathOnly().params["source"].choices

    def test_visible_rows_are_the_directory_rows_minus_directory(self):
        node = MASFileNode()
        node.params.set("source", "directory")
        directory_rows = node.visible_params()
        node.params.set("source", "cache")
        rows = node.visible_params()
        assert "directory" not in rows
        assert rows == tuple(name for name in directory_rows if name != "directory")
        assert "quantities" in rows and "pattern" in rows

    def test_cache_mode_scans_the_export_folder(self, cache):
        node = MASFileNode()
        node.params.set("source", "cache")
        node.refresh_domains({})
        assert node.params["quantities"].choices == ["br", "bt"]

    def test_pattern_change_rescans_in_cache_mode(self, cache):
        node = MASFileNode()
        node.params.set("source", "cache")
        node.params.set("pattern", "{var}{seq:06d}.h5")
        assert node.params["quantities"].choices == []

    def test_resolves_a_directory_spec_over_the_folder(self, cache):
        from _pva.base.engines.fileset import DirectorySpec

        node = MASFileNode()
        node.params.set("source", "cache")
        node.params.set("quantities", [{"name": "br"}, {"name": "bt"}])
        spec = node.resolve_source()
        assert isinstance(spec, DirectorySpec)
        assert spec.directory == str(cache)
        assert spec.pattern == "{var}{seq:03d}.h5"
        assert spec.quantities == ("br", "bt")

    def test_blank_quantities_fail(self, cache):
        node = MASFileNode()
        node.params.set("source", "cache")
        with pytest.raises(EvaluationError, match="quantities is blank"):
            node.resolve_source()

    def test_watched_directory(self, cache, synthetic_mas_dir):
        node = MASFileNode()
        assert node.watched_directory() is None
        node.params.set("source", "cache")
        assert node.watched_directory() == str(cache.resolve())
        directory = _directory_reader(synthetic_mas_dir)
        assert directory.watched_directory() == str(synthetic_mas_dir.resolve())

    def test_files_changed_dirties_a_cache_reader_with_no_used_files(
        self, cache, tmp_path
    ):
        graph = Graph()
        watcher = MASFileNode()
        watcher.params.set("source", "cache")
        watcher.params.set("quantities", [{"name": "br"}])
        elsewhere = MASFileNode()
        elsewhere.params.set("source", "path")
        elsewhere.params.set("path", str(tmp_path / "other" / "br001.h5"))
        graph.add_node(watcher)
        graph.add_node(elsewhere)
        assert watcher.used_files() == ()
        watcher._identity_dirty = False
        elsewhere._identity_dirty = False
        hits = graph.files_changed([cache / "bp001.h5"])
        assert hits == (watcher.id,)
        assert watcher.identity_dirty
        assert not elsewhere.identity_dirty
        assert graph.files_changed([tmp_path / "other" / "bp001.h5"]) == ()

    def test_session_round_trip(self, cache, tmp_path):
        graph = Graph()
        node = MASFileNode()
        graph.add_node(node)
        node.params.set("source", "cache")
        node.params.set("quantities", [{"name": "br"}])
        loaded = load_session(save_session(graph, tmp_path / "case"))
        restored = loaded.node(node.id)
        assert restored.params["source"].value == "cache"
        assert restored.params["quantities"].choices == ["br", "bt"]
        assert restored.params["quantities"].value[0]["name"] == "br"

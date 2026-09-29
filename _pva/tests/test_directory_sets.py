"""Tests for the directory-set reader surface end to end:
``base/nodes/readers.py``'s directory group, ``ReadNode``'s
``time_index``/``time``/``time_interp``, ``TracerNode``'s
``time_mode``/``time_index``/``time``, the DateTime controller, and
Rule 3's generator-port occupancy exception.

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
synthetic_mas_dir` -- a stack fileset (one whole file read per step,
nearest-only time interpolation) rather than a grid one.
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
        base = {"directory", "pattern", "quantities", "first_sequence", "t0", "sequence_scale"}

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
            ("first_sequence", 1),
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

    def test_bounds_and_derived_on_refresh(self, synthetic_mas_dir):
        graph = Graph()
        reader = _directory_reader(synthetic_mas_dir)
        read = ReadNode()
        graph.add_node(reader)
        graph.add_node(read)
        graph.connect(reader.id, read.id, "reader")
        # `refresh_domains` runs inside `evaluate()`'s own pass (stale
        # domains -- `try_refresh_domains` only peeks an *already
        # built* engine, which a never-evaluated reader has none of).
        graph.evaluate([read.id])
        assert read.params["time_index"].minimum == 0
        assert read.params["time_index"].maximum == 2
        assert read.params["time_index"].derived == 0
        first_iso = read.params["time"].minimum
        last_iso = read.params["time"].maximum
        assert read.params["time"].derived == first_iso
        assert mjd_from_iso(first_iso) < mjd_from_iso(last_iso)

    def test_all_method_uses_time_index(self, synthetic_mas_dir):
        graph = Graph()
        reader = _directory_reader(synthetic_mas_dir)
        read = ReadNode()
        read.params.set("method", "all")
        graph.add_node(reader)
        graph.add_node(read)
        graph.connect(reader.id, read.id, "reader")
        graph.evaluate([read.id])  # warm up: builds the engine, refreshes domains
        read.params.set("time_index", 2)  # third sequence, scale=3.0
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        payload = result.root_payloads[read.id]
        assert payload.values["br"].value[0, 0, 0] == pytest.approx(3.0)

    def test_value_method_nearest(self, synthetic_mas_dir):
        graph = Graph()
        reader = _directory_reader(synthetic_mas_dir)
        read = ReadNode()
        read.params.set("method", "value")
        read.params.set("time_interp", "nearest")
        graph.add_node(reader)
        graph.add_node(read)
        graph.connect(reader.id, read.id, "reader")
        graph.evaluate([read.id])  # warm up: builds the engine, refreshes domains
        # The last sequence's own timestamp -> exact hit, nearest == it.
        read.params.set("time", read.params["time"].maximum)
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        payload = result.root_payloads[read.id]
        assert payload.values["br"].value[0, 0, 0] == pytest.approx(3.0)

    @staticmethod
    def _spy_reader_calls(monkeypatch) -> list[tuple[str, dict]]:
        """Wrap ``ReaderEngine.call`` to count/record every actual read
        -- the one point-in-time signal that distinguishes a genuine
        blend (two reads) from the nearest short-circuit (exactly
        one), since both can otherwise report the same *values* when
        reading either neighbor happens to differ only per this
        fixture's per-sequence ``scale``."""
        from _pva.base.engines.reader import ReaderEngine

        calls: list[tuple[str, dict]] = []
        original_call = ReaderEngine.call

        def spy_call(self, routine_name, **kwargs):
            calls.append((routine_name, kwargs))
            return original_call(self, routine_name, **kwargs)

        monkeypatch.setattr(ReaderEngine, "call", spy_call)
        return calls

    def test_value_method_linear_blends_off_knot_reads_both(
        self, synthetic_mas_dir, monkeypatch
    ):
        calls = self._spy_reader_calls(monkeypatch)
        graph = Graph()
        reader = _directory_reader(synthetic_mas_dir)
        read = ReadNode()
        read.params.set("method", "value")
        read.params.set("time_interp", "linear")
        graph.add_node(reader)
        graph.add_node(read)
        graph.connect(reader.id, read.id, "reader")
        graph.evaluate([read.id])  # warm up: builds the engine, refreshes domains
        lo = mjd_from_iso(read.params["time"].minimum)
        hi = mjd_from_iso(read.params["time"].maximum)
        # Strictly between seq 1 (scale=1.0) and seq 2 (scale=2.0) --
        # *not* the midpoint knot hit: w = 0.25 -> linear 1.25.
        read.params.set("time", iso_from_mjd(lo + 0.125 * (hi - lo)))
        calls.clear()
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        payload = result.root_payloads[read.id]
        assert payload.values["br"].value[0, 0, 0] == pytest.approx(1.25, rel=1e-3)
        assert len(calls) == 2  # both bracketing sequences actually read

    def test_value_method_nearest_off_knot_reads_exactly_one(
        self, synthetic_mas_dir, monkeypatch
    ):
        # Nearest never opens the other bracketing sequence at all,
        # blend or not.
        calls = self._spy_reader_calls(monkeypatch)
        graph = Graph()
        reader = _directory_reader(synthetic_mas_dir)
        read = ReadNode()
        read.params.set("method", "value")
        read.params.set("time_interp", "nearest")
        graph.add_node(reader)
        graph.add_node(read)
        graph.connect(reader.id, read.id, "reader")
        graph.evaluate([read.id])  # warm up
        lo = mjd_from_iso(read.params["time"].minimum)
        hi = mjd_from_iso(read.params["time"].maximum)
        # Same off-knot point as the linear test above: w = 0.25 <=
        # 0.5 -> nearest is seq 1 (scale=1.0), unblended.
        read.params.set("time", iso_from_mjd(lo + 0.125 * (hi - lo)))
        calls.clear()
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        payload = result.root_payloads[read.id]
        assert payload.values["br"].value[0, 0, 0] == pytest.approx(1.0, rel=1e-3)
        assert len(calls) == 1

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
        read.params.set("time_index", 0)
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

    def test_time_mode_visible_only_with_fileset_input(self, synthetic_mas_dir, fake_tracer):
        graph = Graph()
        reader = _directory_reader(synthetic_mas_dir)
        tracer = TracerNode()
        graph.add_node(reader)
        graph.add_node(tracer)
        assert tracer.visible_params() == ()
        graph.connect(reader.id, tracer.id, "br")
        graph.evaluate([tracer.id])  # warm up (fails on missing bt/bp; refresh still ran)
        assert "time_mode" in tracer.visible_params()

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

    def test_time_index_swap_avoids_restart_but_source_change_does_not(
        self, tmp_path, fake_tracer
    ):
        directory = tmp_path / "mas_dir"
        self._write_triplet_dir(directory)

        graph = Graph()
        reader = MASFileNode()
        reader.params.set("source", "directory")
        reader.params.set("directory", str(directory))
        reader.params.set("pattern", "{var}{seq:06d}.h5")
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

        # A same-source time-step change: no identity dirty, no
        # subprocess restart, but the live handle receives the new
        # paths via `load_fields`.
        tracer.params.set("time_index", 1)
        assert tracer.identity_dirty is False
        result = graph.evaluate([tracer.id])
        assert tracer.id not in result.failed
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
    """Design decision 6: ``source, directory, pattern, first_sequence,
    t0, sequence_scale, [dt|ratio|deltas|table_path], quantities,
    target, <remaining extras>``."""

    def test_mas_directory_visible_order(self, synthetic_mas_dir):
        node = _directory_reader(synthetic_mas_dir)
        assert node.visible_params() == (
            "source",
            "directory",
            "pattern",
            "first_sequence",
            "t0",
            "sequence_scale",
            "dt",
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
            "first_sequence",
            "t0",
            "sequence_scale",
            "dt",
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
# nearest-only time interpolation.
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
        read.params.set("time_index", 2)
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
        graph.evaluate([read.id])  # warm up
        # The last sequence's own timestamp -> exact hit, nearest == it.
        read.params.set("time", read.params["time"].maximum)
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        payload = result.root_payloads[read.id]
        assert payload.r.value == pytest.approx([3.0])

        # Strictly between seq 1 (r=1.0) and seq 2 (r=2.0), off knot --
        # w = 0.25 <= 0.5 -> nearest rounds down to seq 1, unblended.
        lo = mjd_from_iso(read.params["time"].minimum)
        hi = mjd_from_iso(read.params["time"].maximum)
        read.params.set("time", iso_from_mjd(lo + 0.125 * (hi - lo)))
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        payload = result.root_payloads[read.id]
        assert payload.r.value == pytest.approx([1.0])

    def test_table_directory_linear_interp_refused(self, synthetic_table_dir):
        graph = Graph()
        reader = _table_directory_reader(synthetic_table_dir)
        read = ReadNode()
        graph.add_node(reader)
        graph.add_node(read)
        graph.connect(reader.id, read.id, "reader")
        graph.evaluate([read.id])  # warm up
        read.params.set("time", read.params["time"].maximum)
        read.params.set("time_interp", "linear")
        result = graph.evaluate([read.id])
        assert read.id in result.failed
        assert "linear interpolation is not available" in str(result.failed[read.id])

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

    def test_read_refresh_shows_time_rows_for_stack_fileset(self, synthetic_table_dir):
        graph = Graph()
        reader = _table_directory_reader(synthetic_table_dir)
        read = ReadNode()
        graph.add_node(reader)
        graph.add_node(read)
        graph.connect(reader.id, read.id, "reader")
        graph.evaluate([read.id])  # warm up: builds the engine, refreshes domains
        names = read.visible_params()
        assert "time_index" in names
        assert "time" in names
        assert "time_interp" in names
        assert "r_index" not in names
        assert "remesh" not in names
        assert "scales" not in names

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
        read.params.set("time_index", 1)
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        payload = result.root_payloads[read.id]
        # seq index 1 -> the second sequence file, offset 1.0.
        np.testing.assert_allclose(payload.r.value, [11.0, 21.0, 31.0, 41.0])

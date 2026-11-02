"""Tests for Read over a Vector Field (``base/nodes/materializers.py``'s
``ReadNode``)."""

from __future__ import annotations

import pytest

from _pva.base import Graph
from _pva.base.dataset import VECTOR_COMPONENTS, GridDataset, StackDataset
from _pva.base.engines.reader import ReaderEngine
from _pva.base.engines.vector_field import VectorFieldEngine
from _pva.base.mesh import to_mesh
from _pva.base.nodes.abc import Kind, PrimitiveNode
from _pva.base.nodes.generators import VectorFieldNode
from _pva.base.nodes.materializers import ReadNode
from _pva.base.primitives import Array, iso_from_mjd, mjd_from_iso
from _pva.tests.helpers import point_stack, write_mas_file


class _LPSSource(PrimitiveNode):
    """``[] -> dataset(stack)``: a fixed launch-points payload (test
    fodder for Read's ``method='points'`` -- avoids wiring a full
    constructor chain just to supply one point)."""

    def __init__(self, stack, subtype: str = "stack") -> None:
        self._stack = stack
        self._subtype = subtype
        super().__init__()

    def output_kind(self) -> Kind:
        return Kind("dataset", self._subtype)

    def evaluate(self, inputs: dict[str, object]):
        return self._stack


def _reader_node(path: str, scale: float = 1.0):
    """A real ``MAS File`` node (production wiring) reading a fresh
    ``br``-quantity file at ``scale`` -- every member keeps the *same*
    MAS variable (``br`` is only genuinely staggered the same way as
    itself; a different real MAS quantity like ``bt`` remeshes to a
    different grid size, which Vector Field correctly refuses to
    merge -- see :class:`TestRealMasTriplet` for the genuine
    br/bt/bp case)."""
    from _pva.base.nodes.readers import MASFileNode

    node = MASFileNode()
    node.params.set("path", path)
    node.params.set("variable", "br")
    return node


def _static_graph(tmp_path):
    """A graph with one Vector Field (three ``MAS File`` reader nodes,
    each its own file/scale but all the *same* MAS quantity -- so their
    remeshed grids genuinely agree) wired r/t/p into a Read."""
    graph = Graph()
    vf = VectorFieldNode()
    read = ReadNode()
    graph.add_node(vf)
    graph.add_node(read)
    for i, port in enumerate(("r", "t", "p"), start=1):
        path = tmp_path / f"member{i}" / "br002001.h5"
        path.parent.mkdir(parents=True)
        write_mas_file(path, scale=float(i))
        node = _reader_node(str(path))
        graph.add_node(node)
        graph.connect(node.id, vf.id, port)
    graph.connect(vf.id, read.id, "reader")
    return graph, vf, read


class TestReadOverVectorFieldDomains:
    def test_upstream_kind_and_visibility(self, tmp_path):
        graph, vf, read = _static_graph(tmp_path)
        graph.evaluate([read.id])
        assert read._upstream is not None
        assert read._upstream.kind == "vector_field"
        assert "remesh" not in read.visible_params()
        assert "scales" in read.visible_params()

    def test_time_rows_hidden_when_untimed(self, tmp_path):
        graph, vf, read = _static_graph(tmp_path)
        read.params.set("method", "all")
        graph.evaluate([read.id])
        assert not {"time_index", "time", "time_interp"} & set(read.visible_params())

    def test_no_time_rows_when_timed(self, tmp_path):
        graph, vf, read, _fs = _timed_graph(tmp_path)
        read.params.set("method", "all")
        graph.evaluate([read.id])
        assert not {"time_index", "time", "time_interp"} & set(read.visible_params())


def _timed_graph(tmp_path):
    """One directory-mode MAS node (a single quantity, ``br``, 3
    sequences -- scales 1/2/3) wired to ``r``; two static ``br`` MAS
    files (scales 9.0, 5.0) wired to ``t``/``p`` -- every member is the
    ``br`` variable, so their remeshed grids agree (module note).  A
    bare :meth:`Graph.connect` does not set ``Port.component`` (only
    ``_restore_edge``/the controller do); a single-quantity fileset
    resolves via ``resolve_quantity(None)``, so none is needed here."""
    from _pva.base.nodes.readers import MASFileNode

    directory = tmp_path / "mas_dir"
    directory.mkdir()
    for seq, scale in enumerate((1.0, 2.0, 3.0), start=1):
        write_mas_file(directory / f"br{seq:06d}.h5", scale=scale)
    t_path = tmp_path / "t" / "br002001.h5"
    t_path.parent.mkdir()
    write_mas_file(t_path, scale=9.0)
    p_path = tmp_path / "p" / "br002001.h5"
    p_path.parent.mkdir()
    write_mas_file(p_path, scale=5.0)

    graph = Graph()
    vf = VectorFieldNode()
    read = ReadNode()
    fs_node = MASFileNode()
    fs_node.params.set("source", "directory")
    fs_node.params.set("directory", str(directory))
    fs_node.params.set("pattern", "{var}{seq:06d}.h5")
    fs_node.params.set("t0", "2024-01-01T00:00:00")
    fs_node.params.set("quantities", [{"name": "br"}])
    t_node = _reader_node(str(t_path), scale=9.0)
    p_node = _reader_node(str(p_path), scale=5.0)

    graph.add_node(vf)
    graph.add_node(read)
    graph.add_node(fs_node)
    graph.add_node(t_node)
    graph.add_node(p_node)
    graph.connect(fs_node.id, vf.id, "r")
    graph.connect(t_node.id, vf.id, "t")
    graph.connect(p_node.id, vf.id, "p")
    graph.connect(vf.id, read.id, "reader")
    return graph, vf, read, fs_node


class TestReadOverVectorFieldMaterialize:
    def test_remesh_always_forwarded(self, tmp_path, monkeypatch):
        graph, vf, read = _static_graph(tmp_path)
        calls: list[dict] = []
        original = VectorFieldEngine.call

        def spy(self, routine, **kwargs):
            calls.append(kwargs)
            return original(self, routine, **kwargs)

        monkeypatch.setattr(VectorFieldEngine, "call", spy)
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        assert calls and all(kw.get("remesh") is True for kw in calls)

    def test_window_forwarded_once_and_reaches_each_member(self, tmp_path, monkeypatch):
        """An index window set on Read appears exactly once in the
        single top-level `VectorFieldEngine.call` this evaluate makes,
        and reaches every one of the three members' own
        `ReaderEngine.call` (same window value, not re-derived per
        member)."""
        graph, vf, read = _static_graph(tmp_path)
        read.params.set("method", "index")
        read.params.set("r_index", (0, 1))

        vf_calls: list[dict] = []
        original_vf_call = VectorFieldEngine.call

        def vf_spy(self, routine, **kwargs):
            vf_calls.append(kwargs)
            return original_vf_call(self, routine, **kwargs)

        monkeypatch.setattr(VectorFieldEngine, "call", vf_spy)

        member_calls: list[dict] = []
        original_reader_call = ReaderEngine.call

        def reader_spy(self, routine, **kwargs):
            member_calls.append(kwargs)
            return original_reader_call(self, routine, **kwargs)

        monkeypatch.setattr(ReaderEngine, "call", reader_spy)

        result = graph.evaluate([read.id])
        assert read.id not in result.failed

        # Read calls the vector field handle exactly once per
        # evaluate -- the window appears once in that one call's
        # forwarded kwargs.
        assert len(vf_calls) == 1
        assert vf_calls[0]["r"] == (0, 1)
        # ... and the same window value reaches each of the three
        # members' own underlying reader call.
        assert len(member_calls) == 3
        assert all(kw.get("r") == (0, 1) for kw in member_calls)

    def test_canonical_grid_and_mesh(self, tmp_path):
        graph, vf, read = _static_graph(tmp_path)
        read.params.set("method", "all")
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        payload = result.root_payloads[read.id]
        assert payload.is_vector
        assert set(payload.values) == set(VECTOR_COMPONENTS)
        mesh_ds = to_mesh(payload)
        assert "vector" in mesh_ds.mesh.point_data

    def test_component_selects_scalar_grid(self, tmp_path):
        graph, vf, read = _static_graph(tmp_path)
        read.params.set("method", "all")
        read.inputs["reader"].component = "values_theta"
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        payload = result.root_payloads[read.id]
        assert set(payload.values) == {"values_theta"}

    def test_points_method_stack_with_n_values(self, tmp_path):
        graph, vf, read = _static_graph(tmp_path)
        read.params.set("method", "points")
        lps = _LPSSource(point_stack(1.5, 1.0, 1.0))
        graph.add_node(lps)
        graph.connect(lps.id, read.id, "lps")
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        payload = result.root_payloads[read.id]
        assert isinstance(payload, StackDataset)
        assert set(payload.values) == set(VECTOR_COMPONENTS)

    def test_points_on_fieldlines_keeps_shape(self, tmp_path):
        import numpy as np
        from astropy import units as u

        from _pva.base.dataset import FieldLines

        r = np.array([[1.3, 1.5, np.nan], [1.4, 1.6, np.nan]])
        t = np.where(np.isnan(r), np.nan, 1.0)
        p = np.where(np.isnan(r), np.nan, 2.0)
        lines = FieldLines(r * u.R_sun, t * u.rad, p * u.rad)
        graph, vf, read = _static_graph(tmp_path)
        read.params.set("method", "points")
        lps = _LPSSource(lines)
        graph.add_node(lps)
        graph.connect(lps.id, read.id, "lps")
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        payload = result.root_payloads[read.id]
        assert isinstance(payload, FieldLines)
        assert payload.shape == (2, 3)
        assert list(payload.values) == list(VECTOR_COMPONENTS)
        for name in VECTOR_COMPONENTS:
            arr = payload.values[name].value
            assert arr.shape == (2, 3)
            np.testing.assert_array_equal(np.isnan(arr), np.isnan(r))

    def test_points_on_value_free_grid_is_vector_grid(self, tmp_path):
        import numpy as np
        from astropy import units as u

        grid = GridDataset(
            np.array([1.3, 1.6]) * u.R_sun,
            np.array([0.8, 1.6, 2.4]) * u.rad,
            np.array([0.7, 2.0]) * u.rad,
        )
        graph, vf, read = _static_graph(tmp_path)
        read.params.set("method", "points")
        lps = _LPSSource(grid, "grid")
        graph.add_node(lps)
        graph.connect(lps.id, read.id, "lps")
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        payload = result.root_payloads[read.id]
        assert isinstance(payload, GridDataset)
        assert payload.variant == "vector"
        assert payload.shape == (2, 3, 2)

    def test_points_on_grid_with_values_is_multi_sampled_first(self, tmp_path):
        import numpy as np
        from astropy import units as u

        grid = GridDataset(
            np.array([1.3, 1.6]) * u.R_sun,
            np.array([0.8, 1.6, 2.4]) * u.rad,
            np.array([0.7, 2.0]) * u.rad,
            {"temp": np.ones((2, 3, 2)) * u.K},
        )
        graph, vf, read = _static_graph(tmp_path)
        read.params.set("method", "points")
        lps = _LPSSource(grid, "grid")
        graph.add_node(lps)
        graph.connect(lps.id, read.id, "lps")
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        payload = result.root_payloads[read.id]
        assert payload.variant == "multi"
        assert list(payload.values) == [*VECTOR_COMPONENTS, "temp"]

    def test_scales_false_returns_array(self, tmp_path):
        graph, vf, read = _static_graph(tmp_path)
        read.params.set("method", "all")
        read.params.set("scales", False)
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        payload = result.root_payloads[read.id]
        assert isinstance(payload, Array)
        assert payload.shape[0] == 3

    def test_ports_map_to_components(self, tmp_path):
        """Scales 1/2/3 on r/t/p -- port order alone defines which
        member becomes which canonical component, no name-suffix
        heuristics."""
        graph, vf, read = _static_graph(tmp_path)
        read.params.set("method", "all")
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        payload = result.root_payloads[read.id]
        base = payload.values["values_r"].value.flat[0]
        assert payload.values["values_theta"].value.flat[0] == pytest.approx(2 * base)
        assert payload.values["values_phi"].value.flat[0] == pytest.approx(3 * base)


class TestReadOverVectorFieldTiming:
    @staticmethod
    def _first_value(graph, read):
        return graph.evaluate([read.id]).root_payloads[read.id].values[
            "values_r"
        ].value[0, 0, 0]

    def test_member_reader_time_index_selects_one_sequence(self, tmp_path):
        # Vector Field forces remesh=True (unlike a plain fileset Read,
        # whose own `remesh` defaults off) -- br's r-stagger averaging
        # means the remeshed value is no longer exactly `scale`, but
        # remesh is linear, so the ratio between two sequences' values
        # still equals the ratio of their raw `scale` factors (1 : 3).
        graph, vf, read, fs = _timed_graph(tmp_path)
        read.params.set("method", "all")
        fs.params.set("time_index", 1)
        base = self._first_value(graph, read)
        fs.params.set("time_index", 3)  # sequence 3, scale=3.0
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        payload = result.root_payloads[read.id]
        assert payload.values["values_r"].value[0, 0, 0] == pytest.approx(3.0 * base)

    def test_value_mode_off_knot_picks_the_nearer_file_with_one_call(
        self, tmp_path, monkeypatch
    ):
        graph, vf, read, fs = _timed_graph(tmp_path)
        read.params.set("method", "all")
        fs.params.set("time_index", 1)  # scale=1.0, remeshed baseline
        base = self._first_value(graph, read)

        fs.params.set("time_mode", "value")
        graph.evaluate([read.id])  # warm up: refreshes the 'time' bounds
        lo = mjd_from_iso(fs.params["time"].minimum)
        hi = mjd_from_iso(fs.params["time"].maximum)
        fs.params.set("time", iso_from_mjd(lo + 0.125 * (hi - lo)))

        calls: list[str] = []
        original = VectorFieldEngine.call

        def spy(self, routine, **kwargs):
            calls.append(routine)
            return original(self, routine, **kwargs)

        monkeypatch.setattr(VectorFieldEngine, "call", spy)
        result = graph.evaluate([read.id])
        assert read.id not in result.failed
        payload = result.root_payloads[read.id]
        # Nearer sequence 1 (scale=1.0) than 2: the baseline, unblended.
        assert payload.values["values_r"].value[0, 0, 0] == pytest.approx(
            base, rel=1e-3
        )
        assert len(calls) == 1

    def test_members_at_different_sequences_fail_naming_the_ports(self, tmp_path):
        from _pva.base.nodes.readers import MASFileNode

        graph, vf, read, fs = _timed_graph(tmp_path)
        other = MASFileNode()
        other.params.set("source", "directory")
        other.params.set("directory", fs.params["directory"].value)
        other.params.set("pattern", "{var}{seq:06d}.h5")
        other.params.set("t0", "2024-01-01T00:00:00")
        other.params.set("quantities", [{"name": "br"}])
        graph.add_node(other)
        graph.disconnect(vf.id, "t")
        graph.connect(other.id, vf.id, "t")
        read.params.set("method", "all")
        fs.params.set("time_index", 1)
        other.params.set("time_index", 3)
        result = graph.evaluate([read.id])
        assert read.id in result.failed
        message = str(result.failed[read.id])
        assert "sequences differ across ports" in message
        assert "r #1" in message and "t #3" in message

    def test_a_step_change_does_not_rebuild_the_vector_field_engine(self, tmp_path):
        graph, vf, read, fs = _timed_graph(tmp_path)
        read.params.set("method", "all")
        fs.params.set("time_index", 1)
        graph.evaluate([read.id])
        before = vf.engine
        fs.params.set("time_index", 3)
        graph.evaluate([read.id])
        assert vf.engine is before


# ---------------------------------------------------------------------------
# Real data (marker: realdata) -- the psi-pinned acceptance case
# ---------------------------------------------------------------------------


@pytest.mark.realdata
class TestRealMasTriplet:
    def test_three_mas_files_yield_canonical_vector_by_port_order(
        self, real_mas_triplet
    ):
        """Three real MAS br/bt/bp field files, wired r<-br, t<-bt,
        p<-bp -> Read materializes a canonical vector GridDataset by
        port order alone (the real triplet's independently-remeshed
        member grids agree in shape/lo-hi but drift elementwise well
        past ``align.rtol`` -- Vector Field's own default `tolerance`
        param, 1e-2, is what actually lets this succeed)."""
        from _pva.base.nodes.readers import MASFileNode

        graph = Graph()
        vf = VectorFieldNode()
        read = ReadNode()
        graph.add_node(vf)
        graph.add_node(read)
        for port, name in (("r", "br"), ("t", "bt"), ("p", "bp")):
            node = MASFileNode()
            node.params.set("path", real_mas_triplet[name])
            graph.add_node(node)
            graph.connect(node.id, vf.id, port)
        graph.connect(vf.id, read.id, "reader")

        result = graph.evaluate([read.id])
        assert read.id not in result.failed, result.failed

        payload = result.root_payloads[read.id]
        assert isinstance(payload, GridDataset)
        assert payload.is_vector
        assert set(payload.values) == set(VECTOR_COMPONENTS)

        mesh_ds = to_mesh(payload)
        assert "vector" in mesh_ds.mesh.point_data

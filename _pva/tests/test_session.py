"""Tests for ``base/session.py``: the ``.pyv`` session file.

Covers the full save -> load -> save round trip on a real graph (2.1
node types), Snapshot payload sidecars, versioning (older minors load,
newer minors and other majors refused), malformed-file errors,
extension handling, id-counter advance, and plain-data purity of the
dumped YAML.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
import yaml
from astropy import units as u

from _pva.base import session
from _pva.base.animation import DEFAULT_BITRATE, Driver
from _pva.base.engines.abc import Engine
from _pva.base import SessionError
from _pva.base import Graph
from _pva.base.nodes.abc import (
    GeneratorNode,
    Kind,
    Node,
    Port,
)
from _pva.base.nodes.snapshot import SnapshotNode

if TYPE_CHECKING:
    from _pva.base.nodes.accumulator import AccumulatorNode
from _pva.base import Array, GridDataset
from _pva.base.nodes.constructors import GridScalarNode
from _pva.base.nodes.functions.conditionals import ApplyNode
from _pva.base.fileversion import FORMAT_VERSION
from _pva.base.nodes.primitives import (
    ArrayNode,
    IntegerNode,
    IntegerRangeNode,
    IntegerVectorNode,
    ManualArrayNode,
    NumberNode,
)
from _pva.base.params import Parameter, ParameterSet, ParamKind
from _pva.base.registries import register_node
from _pva.base.session import (
    CURRENT_VERSION,
    graph_from_document,
    load_session,
    save_session,
    session_document,
)
from _pva.tests.helpers import PathSource, point_stack


# ---------------------------------------------------------------------------
# Stub types (throwaway registry keys, suffixed _16)
# ---------------------------------------------------------------------------


class StubEngine16(Engine):
    """A do-nothing engine handle for generator round trips."""

    subtype = "stub16"

    def build(self) -> None:
        self._built = True

    def dispose(self) -> None:
        self._built = False

    def call(self, routine_name: str, **kwargs: object) -> object:
        return kwargs


@register_node(
    family="generators",
    icon="mdi.test-tube",
    menu_path=("Test",),
    name="Gen_16",
)
class StubGeneratorNode16(GeneratorNode):
    """A generator with declared + passthrough params and one routine."""

    __slots__ = ()

    def declare_ports(self):
        return (
            Port(
                "src",
                (Kind("primitive", "file"),),
                optional=True,
                doc="Stub file source",
            ),
        )

    def declare_params(self) -> ParameterSet:
        params = ParameterSet(
            (
                Parameter("n", ParamKind.INT, 100),
                Parameter(
                    "r",
                    ParamKind.FLOAT,
                    1.05,
                    unit="km",
                    unit_choices=("km", "m"),
                ),
            )
        )
        params.seed_passthrough({"cubic": False, "ds_min": 0.001, "method": "rk4"})
        return params

    def build_engine(self) -> Engine:
        return StubEngine16()

    def output_kind(self) -> Kind:
        return Kind("generator", "stub16")

    def evaluate(self, inputs: dict[str, object]) -> Engine:
        return self.engine


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _array_node(values: str, unit: str = "") -> ArrayNode:
    node = ManualArrayNode()
    node.params.set("values", values)
    if unit:
        node.params.set("unit", unit)
    return node


def build_real_graph() -> tuple[Graph, dict[str, Node]]:
    """File + Arrays -> GridScalar, plus Number (unit-bearing edits) and
    a stub generator (changed passthrough)."""
    graph = Graph()
    nodes: dict[str, Node] = {}

    nodes["file"] = PathSource()
    nodes["file"].params.set("path", "/data/run42.h5")
    nodes["file"].title = "input file"
    nodes["file"].position = (10.0, 20.0)

    nodes["r"] = _array_node("1 2 3", unit="km")
    nodes["r"].position = (0.0, 100.0)
    nodes["t"] = _array_node("0.5")
    nodes["p"] = _array_node("0.25 0.75")
    nodes["vals"] = _array_node("7 8 9")
    nodes["vals"].title = "Br samples"

    nodes["grid"] = GridScalarNode()
    nodes["grid"].params.set("name", "br")
    nodes["grid"].title = "Br grid"
    nodes["grid"].position = (200.0, 50.0)
    nodes["grid"].cache_policy = "always"

    nodes["num"] = NumberNode()
    nodes["num"].params["value"].set_unit("km")
    nodes["num"].params.set("value", 3.5)
    nodes["num"].cache_policy = "never"

    nodes["num_blank"] = NumberNode()
    nodes["num_blank"].params.set("value", None)  # user-blanked

    nodes["gen"] = StubGeneratorNode16()
    nodes["gen"].params.set("n", 250)
    nodes["gen"].params["r"].set_unit("m")
    nodes["gen"].params.set("r", 2.5)
    nodes["gen"].params.set("ds_min", 0.002)  # sparse passthrough override

    for node in nodes.values():
        graph.add_node(node)
    graph.connect(nodes["r"].id, nodes["grid"].id, "r")
    graph.connect(nodes["t"].id, nodes["grid"].id, "t")
    graph.connect(nodes["p"].id, nodes["grid"].id, "p")
    graph.connect(nodes["vals"].id, nodes["grid"].id, "values")
    graph.connect(nodes["file"].id, nodes["gen"].id, "src")
    graph.add_group("Br grid", [nodes["vals"].id, nodes["grid"].id], collapsed=True)
    return graph, nodes


def _write_doc(tmp_path: Path, doc: object, name: str = "doc.pyv") -> Path:
    target = tmp_path / name
    target.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return target


def _empty_doc() -> dict[str, object]:
    return {
        "version": CURRENT_VERSION,
        "nodes": [],
        "edges": [],
        "groups": [],
        "notes": [],
        "camera": None,
    }


# ---------------------------------------------------------------------------
# Full round trip (real graph)
# ---------------------------------------------------------------------------


class TestFullRoundTrip:
    def test_round_trip_restores_graph(self, tmp_path: Path) -> None:
        graph, nodes = build_real_graph()
        graph.active_camera_id = nodes["num"].id
        target = save_session(graph, tmp_path / "case")
        loaded = load_session(target)

        assert loaded.active_camera_id == nodes["num"].id
        assert sorted(n.id for n in loaded.nodes()) == sorted(
            n.id for n in graph.nodes()
        )
        for original in graph.nodes():
            copy = loaded.node(original.id)
            assert type(copy) is type(original)
            assert copy.type_name == original.type_name
            assert copy.title == original.title
            assert copy.position == original.position
            assert copy.cache_policy == original.cache_policy
            assert copy.params.freeze() == original.params.freeze()
        assert set(loaded.data_edges()) == set(graph.data_edges())
        (group,) = loaded.groups()
        (original_group,) = graph.groups()
        assert group.id == original_group.id
        assert group.name == original_group.name
        assert group.members == original_group.members
        assert group.collapsed == original_group.collapsed

    def test_round_trip_parameter_detail(self, tmp_path: Path) -> None:
        graph, nodes = build_real_graph()
        target = save_session(graph, tmp_path / "case")
        loaded = load_session(target)

        num = loaded.node(nodes["num"].id)
        assert num.params["value"].unit == "km"
        assert num.params["value"].value == 3.5

        num_blank = loaded.node(nodes["num_blank"].id)
        assert num_blank.params["value"].is_blank

        gen = loaded.node(nodes["gen"].id)
        assert gen.params["n"].value == 250
        assert gen.params["r"].unit == "m"
        assert gen.params["r"].value == 2.5
        # The saved passthrough override counts as user-changed again.
        assert gen.params.is_changed("ds_min")
        assert gen.params["ds_min"].value == 0.002
        # Untouched passthrough entries keep their seeded defaults,
        # unforwarded.
        assert not gen.params.is_changed("cubic")
        assert not gen.params.is_changed("method")
        assert "cubic" not in gen.params.forwarded()

        grid = loaded.node(nodes["grid"].id)
        assert grid.params["name"].value == "br"

    def test_loaded_nodes_start_dirty(self, tmp_path: Path) -> None:
        graph, _ = build_real_graph()
        target = save_session(graph, tmp_path / "case")
        loaded = load_session(target)
        assert all(node.dirty for node in loaded.nodes())

    def test_resave_is_byte_stable(self, tmp_path: Path) -> None:
        graph, nodes = build_real_graph()
        graph.active_camera_id = nodes["num"].id
        first = save_session(graph, tmp_path / "one")
        loaded = load_session(first)
        second = save_session(loaded, tmp_path / "two")
        assert first.read_bytes() == second.read_bytes()


# ---------------------------------------------------------------------------
# Reader node: source/dataset/file CHOICE round trip (the psi-data-utils
# picker pair over base/datafiles.py's catalog, folded into every
# Reader via _FileSourceMixin) --
# restore order (declared: source, path, dataset, file, target, ...)
# re-derives file's domain from the restored dataset before file's own
# saved value is set.
# ---------------------------------------------------------------------------


def test_reader_source_dataset_and_file_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from _pva.base import datafiles
    from _pva.base.nodes.readers import MASFileNode

    monkeypatch.setattr(
        datafiles,
        "registry_keys",
        lambda: ("run/cor/mhd/br002.h5", "run/cor/mhd/bp002.h5"),
    )
    datafiles.reset_catalog()
    try:
        graph = Graph()
        node = MASFileNode()
        graph.add_node(node)
        node.params.set("source", "psi-data-utils")
        node.params.set("dataset", "MAS corona")
        node.params.set("file", "bp002")

        target = save_session(graph, tmp_path / "case")
        loaded = load_session(target)

        restored = loaded.node(node.id)
        assert restored.params["source"].value == "psi-data-utils"
        assert restored.params["dataset"].value == "MAS corona"
        assert restored.params["file"].value == "bp002"
        assert restored.params["path"].is_blank
        assert restored.download_key() == "run/cor/mhd/bp002.h5"
    finally:
        datafiles.reset_catalog()


def test_mas_variable_blank_round_trips_as_absent(tmp_path: Path) -> None:
    from _pva.base.nodes.readers import MASFileNode

    graph = Graph()
    node = MASFileNode()
    graph.add_node(node)
    target = save_session(graph, tmp_path / "blank")
    saved = yaml.safe_load(target.read_text())
    assert "variable" not in saved["nodes"][0].get("params", {})
    restored = load_session(target).node(node.id)
    assert restored.params["variable"].value is None

    doc = _empty_doc()
    doc["nodes"] = [
        {
            "id": 0,
            "type": "MAS File",
            "title": "MAS File",
            "position": [0.0, 0.0],
            "params": {"variable": ""},
        }
    ]
    legacy = load_session(_write_doc(tmp_path, doc)).node(0)
    assert legacy._engine_kwargs()["name"] is None


def test_restore_admits_saved_multichoice_outside_seeded_choices(tmp_path: Path) -> None:
    """A freshly loaded node's payload-derived MULTICHOICE domain (a
    table or geometry reader's value-column selection) starts seeded
    narrow (``[""]``, the constructor default) -- ``refresh_domains``
    only re-derives it from the file after restore. A saved selection
    made before save must still admit on load, the same widening
    :func:`~_pva.base.session.restore_params` already applies to a
    saved CHOICE value outside its seeded domain."""
    import h5py

    from _pva.base.nodes.readers import TableHDFNode

    path = tmp_path / "table.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("r", data=np.array([1.0, 2.0]))
        f.create_dataset("t", data=np.array([0.1, 0.2]))
        f.create_dataset("p", data=np.array([0.3, 0.4]))
        f.create_dataset("val", data=np.array([10.0, 20.0]))

    graph = Graph()
    node = TableHDFNode()
    graph.add_node(node)
    node.params.set("path", str(path))
    node.refresh_domains({})
    node.params.set("c1", "r")
    node.params.set("c2", "t")
    node.params.set("c3", "p")
    node.params.set("values", {"val"})

    target = save_session(graph, tmp_path / "case")
    loaded = load_session(target)

    restored = loaded.node(node.id)
    assert restored.params["values"].value == {"val"}


# ---------------------------------------------------------------------------
# Multi-port edge order round-trips (graph/wiring order, not
# a re-sort by source id)
# ---------------------------------------------------------------------------


class TestEdgeOrderRoundTrip:
    def test_edges_save_and_load_in_graph_order(self, tmp_path: Path) -> None:
        from _pva.base.nodes.leaves import CameraNode
        from _pva.base.nodes.plotter import XYZPlotterNode

        graph = Graph()
        plotter = XYZPlotterNode()
        cameras = [CameraNode() for _ in range(3)]
        graph.add_node(plotter)
        for cam in cameras:
            graph.add_node(cam)
        # Wire in a deliberately non-source-id-sorted order.
        order = [cameras[2], cameras[0], cameras[1]]
        for cam in order:
            graph.connect(cam.id, plotter.id, "scene")

        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        assert [e["src"] for e in doc["edges"]] == [cam.id for cam in order]

        loaded = load_session(target)
        assert [e.src for e in loaded.data_edges()] == [cam.id for cam in order]


# ---------------------------------------------------------------------------
# Camera node focus modes -- round trip + old-document load
# ---------------------------------------------------------------------------


class TestCameraFocusModeRoundTrip:
    def test_fov_mode_round_trips(self, tmp_path: Path) -> None:
        from _pva.base.nodes.leaves import CameraNode

        graph = Graph()
        camera = CameraNode()
        camera.params.set("focus_mode", "fov")
        camera.params.set("los_view", (-3.0, 3.0, -3.0, 3.0))
        camera.params.set("fov_rmin", 5.0)
        camera.params.set("p_angle", 12.5)
        graph.add_node(camera)

        target = save_session(graph, tmp_path / "case")
        loaded = load_session(target)
        restored = loaded.node(camera.id)

        assert restored.params["focus_mode"].value == "fov"
        assert restored.params["los_view"].value == (-3.0, 3.0, -3.0, 3.0)
        assert restored.params["fov_rmin"].value == 5.0
        assert restored.params["p_angle"].value == 12.5

    def test_old_document_without_the_new_keys_loads_with_defaults(
        self, tmp_path: Path
    ) -> None:
        """An older ``.pyv`` that never wrote ``p_angle``/
        ``focus_mode``/``los_view``/``fov_rmin`` for a Camera node --
        under the minimal-params loader contract (absent = constructor
        default), each stays at its declared default rather than being
        blanked, and ``CameraNode.evaluate`` must still produce a valid
        spec from them."""
        doc = _empty_doc()
        doc["nodes"] = [
            {
                "id": 1,
                "type": "Camera",
                "title": "Camera",
                "position": [0.0, 0.0],
                "cache_policy": "auto",
                "params": {
                    "position": [5.0, 0.5, 1.0],
                    "active": True,
                },
            }
        ]
        target = _write_doc(tmp_path, doc)

        loaded = load_session(target)
        camera = loaded.node(1)
        assert camera.params["focus_mode"].value == "explicit"  # constructor default
        assert camera.params["los_view"].value == (-2.0, 2.0, -2.0, 2.0)
        assert camera.params["fov_rmin"].value == 2.0
        assert camera.params["p_angle"].value == 0.0

        spec = camera.evaluate({})
        assert spec.focus_mode == "explicit"
        assert spec.los_view == (-2.0, 2.0, -2.0, 2.0)
        assert spec.fov_rmin == 2.0
        assert spec.p_angle == 0.0
        assert spec.position == (5.0, 0.5, 1.0)
        assert spec.active is True

    def test_document_with_solar_north_param_is_refused(self, tmp_path: Path) -> None:
        """``solar_north`` moved off the Camera node
        entirely (no session migration, per project rule) -- a saved
        document still carrying it as a param fails to load rather
        than silently dropping it."""
        doc = _empty_doc()
        doc["nodes"] = [
            {
                "id": 1,
                "type": "Camera",
                "title": "Camera",
                "position": [0.0, 0.0],
                "cache_policy": "auto",
                "params": {
                    "position": [5.0, 0.5, 1.0],
                    "active": True,
                    "solar_north": True,
                },
            }
        ]
        target = _write_doc(tmp_path, doc, "solar_north.pyv")

        with pytest.raises(SessionError, match="no parameter named 'solar_north'"):
            load_session(target)

    def test_document_with_up_param_is_refused(self, tmp_path: Path) -> None:
        """``up`` was removed from the Camera node (no session
        migration, per project rule) -- a saved document still carrying
        it as a param fails to load rather than silently dropping it."""
        doc = _empty_doc()
        doc["nodes"] = [
            {
                "id": 1,
                "type": "Camera",
                "title": "Camera",
                "position": [0.0, 0.0],
                "cache_policy": "auto",
                "params": {
                    "position": [5.0, 0.5, 1.0],
                    "active": True,
                    "up": [0.0, 0.0, 1.0],
                },
            }
        ]
        target = _write_doc(tmp_path, doc, "up.pyv")

        with pytest.raises(SessionError, match="no parameter named 'up'"):
            load_session(target)

    def test_document_with_zoom_param_is_refused(self, tmp_path: Path) -> None:
        """``zoom``/``parallel_projection`` were removed from
        the Camera node entirely (no session migration, per project
        rule) -- a saved document still carrying either as a param
        fails to load rather than silently dropping it."""
        doc = _empty_doc()
        doc["nodes"] = [
            {
                "id": 1,
                "type": "Camera",
                "title": "Camera",
                "position": [0.0, 0.0],
                "cache_policy": "auto",
                "params": {
                    "position": [5.0, 0.5, 1.0],
                    "active": True,
                    "zoom": 1.0,
                },
            }
        ]
        target = _write_doc(tmp_path, doc, "zoom.pyv")

        with pytest.raises(SessionError, match="no parameter named 'zoom'"):
            load_session(target)


class TestMinimalParamsLoader:
    """The minimal-params loader contract: a node entry's ``params``
    map -- and the whole ``params``/``cache_policy`` keys -- are
    optional; an absent
    declared parameter keeps its constructor default, and a user-
    blanked parameter whose default is non-blank round-trips as an
    explicit ``null``."""

    def test_hand_written_partial_params_keeps_other_defaults(
        self, tmp_path: Path
    ) -> None:
        doc = _empty_doc()
        doc["nodes"] = [
            {
                "id": 0,
                "type": "Sphere",
                "title": "Sphere",
                "position": [0.0, 0.0],
                "params": {"radius": {"value": 1.5, "unit": "R_sun"}},
            }
        ]
        target = _write_doc(tmp_path, doc)
        graph = load_session(target)
        sphere = graph.node(0)
        assert sphere.params["radius"].value == 1.5
        assert sphere.params["theta_resolution"].value == 30  # constructor default
        assert sphere.params["phi_resolution"].value == 30  # constructor default

    def test_node_entry_without_params_or_cache_policy_loads(
        self, tmp_path: Path
    ) -> None:
        doc = _empty_doc()
        doc["nodes"] = [
            {
                "id": 0,
                "type": "MAS File",
                "title": "MAS File",
                "position": [0.0, 0.0],
            }
        ]
        target = _write_doc(tmp_path, doc)
        graph = load_session(target)
        node = graph.node(0)
        assert node.params["path"].value == ""  # constructor default
        assert node.params["source"].value == "path"  # constructor default
        assert node.cache_policy == "auto"  # constructor default

    def test_explicit_null_restores_blank_and_keeps_unit(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["nodes"] = [
            {
                "id": 0,
                "type": "Sphere",
                "title": "Sphere",
                "position": [0.0, 0.0],
                "params": {"radius": {"value": None, "unit": "AU"}},
            }
        ]
        target = _write_doc(tmp_path, doc)
        graph = load_session(target)
        sphere = graph.node(0)
        assert sphere.params["radius"].is_blank
        assert sphere.params["radius"].unit == "AU"

    def test_blanked_defaulted_param_round_trips_still_blank(
        self, tmp_path: Path
    ) -> None:
        from _pva.base.nodes.shapes import SphereNode

        graph = Graph()
        sphere = SphereNode()
        sphere.params.set("radius", None)
        graph.add_node(sphere)
        first = save_session(graph, tmp_path / "one")
        loaded = load_session(first)
        assert loaded.node(sphere.id).params["radius"].is_blank

        second = save_session(loaded, tmp_path / "two")
        assert first.read_bytes() == second.read_bytes()

    def test_minimal_doc_save_matches_its_own_fingerprint(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["nodes"] = [
            {
                "id": 0,
                "type": "MAS File",
                "title": "MAS File",
                "position": [0.0, 0.0],
            }
        ]
        target = _write_doc(tmp_path, doc)
        loaded = load_session(target)
        fingerprint = session.session_fingerprint(loaded)
        resaved = save_session(loaded, tmp_path / "resaved")
        assert resaved.read_text(encoding="utf-8") == fingerprint


class TestEdgeComponentRoundTrip:
    def test_component_edge_restores_port_component(self, tmp_path: Path) -> None:
        """A saved component edge into a Binary-Function-style port
        (Apply's ``x``, which reads its target off
        ``node.inputs['x'].component`` directly, not a declared param)
        restores that attribute on load -- the same gap fixed in
        ``GraphEditingController._add_batch`` existed here
        too, since a bare ``Graph.connect`` only stores
        ``DataEdge.component``."""
        graph = Graph()
        grid = GridScalarNode()
        apply_node = ApplyNode()
        apply_node.params.set("condition", "isfinite")
        apply_node.params.set("function", "arccos")
        graph.add_node(grid)
        graph.add_node(apply_node)
        graph.connect(grid.id, apply_node.id, "x", "scale_theta")

        target = save_session(graph, tmp_path / "case")
        loaded = load_session(target)

        assert loaded.node(apply_node.id).inputs["x"].component == "scale_theta"


class TestVectorFieldSessionRoundTrip:
    """A Vector Field's three per-port component selections (a
    directory set's quantity dot, one per port) round-trip through a
    plain ``Graph.connect`` replay (:meth:`base.session.load_session`),
    which naturally re-syncs ``Port.component`` (no dedicated
    persistence)."""

    def test_component_selections_round_trip(self, tmp_path: Path) -> None:
        from _pva.base.nodes.generators import VectorFieldNode
        from _pva.base.nodes.readers import MASFileNode

        graph = Graph()
        vf = VectorFieldNode()
        graph.add_node(vf)
        reader = MASFileNode()
        reader.params.set("source", "directory")
        reader.params.set("directory", "/tmp/does-not-need-to-exist")
        reader.params.set("pattern", "{var}{seq:06d}.h5")
        reader.params.set(
            "quantities", [{"name": "bp"}, {"name": "br"}, {"name": "bt"}]
        )
        graph.add_node(reader)
        graph.connect(reader.id, vf.id, "p", "bp")
        graph.connect(reader.id, vf.id, "r", "br")
        graph.connect(reader.id, vf.id, "t", "bt")

        target = save_session(graph, tmp_path / "case")
        loaded = load_session(target)

        restored = loaded.node(vf.id)
        assert restored.inputs["r"].component == "br"
        assert restored.inputs["t"].component == "bt"
        assert restored.inputs["p"].component == "bp"
        assert {e.port: e.component for e in loaded.producers(vf.id)} == {
            "r": "br",
            "t": "bt",
            "p": "bp",
        }


class TestDirectorySetRoundTrip:
    """The directory group's new param kinds
    (QUANTITIES/DATETIME/PATTERN) and the DateTime primitive round-trip;
    a quantity drag's ``Port.component`` (set directly on the port, not
    a declared param -- the same mechanism ``TestEdgeComponentRoundTrip``
    covers for a Binary Function) survives too."""

    def test_directory_reader_params_and_component_round_trip(
        self, tmp_path: Path
    ) -> None:
        from _pva.base.nodes.materializers import ReadNode
        from _pva.base.nodes.readers import MASFileNode

        graph = Graph()
        reader = MASFileNode()
        reader.params.set("source", "directory")
        reader.params.set("directory", str(tmp_path))
        reader.params.set("pattern", "{var}{seq:06d}.h5")
        reader.params.set("quantities", [{"name": "br"}, {"name": "bt"}])
        reader.params.set("t0", "2024-03-01T12:00:00")
        read = ReadNode()
        graph.add_node(reader)
        graph.add_node(read)
        # A quantity drag's edge carries its own `component` (Rule 3
        # only relaxes *occupancy*, never whether a
        # successful connect's own component is recorded) -- the
        # controller's `_apply_component_selection` fallback then sets
        # `Port.component` from it, exactly like `TestEdgeComponentRoundTrip`.
        graph.connect(reader.id, read.id, "reader", "bt")
        read.inputs["reader"].component = "bt"

        target = save_session(graph, tmp_path / "case")
        loaded = load_session(target)

        loaded_reader = loaded.node(reader.id)
        assert loaded_reader.params["source"].value == "directory"
        assert loaded_reader.params["quantities"].value == (
            {"name": "br", "quantity": "", "unit": "", "mesh": ""},
            {"name": "bt", "quantity": "", "unit": "", "mesh": ""},
        )
        assert loaded_reader.params["t0"].value == "2024-03-01T12:00:00"
        assert loaded_reader.params["pattern"].value == "{var}{seq:06d}.h5"
        loaded_read = loaded.node(read.id)
        assert loaded_read.inputs["reader"].component == "bt"

    def test_reader_step_rows_and_exposed_time_port_round_trip(
        self, tmp_path: Path
    ) -> None:
        from _pva.base import NODE_REGISTRY
        from _pva.base.nodes.readers import MASFileNode

        graph = Graph()
        reader = MASFileNode()
        reader.params.set("source", "directory")
        reader.params.set("directory", str(tmp_path))
        reader.params.set("pattern", "{var}{seq:06d}.h5")
        reader.params.set("quantities", [{"name": "br"}])
        reader.params.set("time_mode", "value")
        reader.params.set("time_index", 7)
        reader.params.set("time", "2024-03-01T12:00:00")
        date_time = NODE_REGISTRY.get("DateTime").cls()
        date_time.params.set("value", "2024-03-01T12:00:00")
        graph.add_node(reader)
        graph.add_node(date_time)
        graph.expose_port(reader.id, "time")
        graph.connect(date_time.id, reader.id, "time")

        target = save_session(graph, tmp_path / "case")
        loaded = load_session(target)

        loaded_reader = loaded.node(reader.id)
        assert loaded_reader.params["time_mode"].value == "value"
        assert loaded_reader.params["time_index"].value == 7
        assert loaded_reader.params["time"].value == "2024-03-01T12:00:00"
        assert "time" in loaded_reader.exposed_ports
        assert any(
            edge.src == date_time.id and edge.dst == reader.id and edge.port == "time"
            for edge in loaded.data_edges()
        )

    def test_reader_time_value_row_and_exposed_port_round_trip(
        self, tmp_path: Path
    ) -> None:
        from _pva.base.nodes.readers import MASFileNode

        graph = Graph()
        reader = MASFileNode()
        reader.params.set("source", "directory")
        reader.params.set("directory", str(tmp_path))
        reader.params.set("pattern", "{var}{seq:06d}.h5")
        reader.params.set("quantities", [{"name": "br"}])
        reader.params.set("time_mode", "elapsed")
        reader.params.set("time_value", 7.5)
        reader.params["time_value"].set_unit("h")
        number = NumberNode()
        number.params.set("value", 3.0)
        graph.add_node(reader)
        graph.add_node(number)
        graph.expose_port(reader.id, "time_value")
        graph.connect(number.id, reader.id, "time_value")

        target = save_session(graph, tmp_path / "case")
        loaded = load_session(target)

        loaded_reader = loaded.node(reader.id)
        assert loaded_reader.params["time_mode"].value == "elapsed"
        assert loaded_reader.params["time_value"].value == 7.5
        assert loaded_reader.params["time_value"].unit == "h"
        assert loaded_reader.params["t0"].is_blank
        assert "time_value" in loaded_reader.exposed_ports
        assert any(
            edge.src == number.id
            and edge.dst == reader.id
            and edge.port == "time_value"
            for edge in loaded.data_edges()
        )

    def test_datetime_node_round_trips(self, tmp_path: Path) -> None:
        from _pva.base import NODE_REGISTRY

        graph = Graph()
        node = NODE_REGISTRY.get("DateTime").cls()
        node.params.set("value", "2024-06-01T00:00:00")
        graph.add_node(node)

        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        (entry,) = (e for e in doc["nodes"] if e["id"] == node.id)
        assert entry["type"] == "DateTime"

        loaded = load_session(target)
        loaded_node = loaded.node(node.id)
        assert loaded_node.params["value"].value == "2024-06-01T00:00:00"


# ---------------------------------------------------------------------------
# Port-shadowed values are saved (only BUTTON and blank are
# skipped), so disconnecting after reload restores the user's own entry
# ---------------------------------------------------------------------------


class TestShadowedParamsPersist:
    def test_shadowed_n_r_survive_save_load(self, tmp_path: Path) -> None:
        from _pva.base.nodes.generators import TracerNode
        from _pva.base.nodes.materializers import TraceDomainNode

        graph = Graph()
        tracer = TracerNode()
        trace = TraceDomainNode()
        lps = _array_node("1 2 3")
        graph.add_node(tracer)
        graph.add_node(trace)
        graph.add_node(lps)
        trace.params.set("n", 250)
        trace.params.set("r", 2.5)
        graph.connect(tracer.id, trace.id, "tracer")
        graph.expose_port(trace.id, "lps")  # catalog-eligible
        graph.connect(lps.id, trace.id, "lps")  # shadows n / r
        assert not trace.params["n"].enabled
        assert not trace.params["r"].enabled

        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        (trace_entry,) = (e for e in doc["nodes"] if e["id"] == trace.id)
        assert trace_entry["params"]["n"] == 250  # saved despite being disabled

        loaded = load_session(target)
        loaded_trace = loaded.node(trace.id)
        assert not loaded_trace.params["n"].enabled  # re-disabled on reconnect
        loaded.disconnect(loaded_trace.id, "lps")
        assert loaded_trace.params["n"].enabled
        assert loaded_trace.params["n"].value == 250
        assert loaded_trace.params["r"].value == 2.5


class TestLegacyTraceTypes:
    def _write(self, tmp_path: Path) -> Path:
        nodes = []
        for index, (old, extra) in enumerate(
            (
                ("Trace Forward", {}),
                ("Trace Backward", {"n": 7}),
                ("Trace Forward & Backward", {}),
            )
        ):
            nodes.append(
                {
                    "id": index + 1,
                    "type": old,
                    "title": old,
                    "position": [0.0, 120.0 * index],
                    "params": extra,
                }
            )
        doc = {
            "version": FORMAT_VERSION,
            "nodes": nodes,
            "edges": [],
            "groups": [],
            "notes": [],
        }
        path = tmp_path / "legacy.pyv"
        path.write_text(yaml.safe_dump(doc), encoding="utf-8")
        return path

    def test_old_type_names_load_as_trace_domain(self, tmp_path: Path) -> None:
        from _pva.base.nodes.materializers import TraceDomainNode

        loaded = load_session(self._write(tmp_path))
        nodes = [loaded.node(i) for i in (1, 2, 3)]
        assert all(isinstance(node, TraceDomainNode) for node in nodes)
        assert [node.params["direction"].value for node in nodes] == [
            "forward",
            "backward",
            "both",
        ]
        assert nodes[1].params["n"].value == 7

    def test_saved_trace_domain_writes_current_type(self, tmp_path: Path) -> None:
        loaded = load_session(self._write(tmp_path))
        target = save_session(loaded, tmp_path / "again")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        assert {entry["type"] for entry in doc["nodes"]} == {"Trace Domain"}
        reloaded = load_session(target)
        assert [reloaded.node(i).params["direction"].value for i in (1, 2, 3)] == [
            "forward",
            "backward",
            "both",
        ]


# ---------------------------------------------------------------------------
# Parameter ports (SCHEMA § parameter ports) -- session round trip
# ---------------------------------------------------------------------------


class TestParamPortRoundTrip:
    def test_number_to_drive_port_edge_round_trips(self, tmp_path: Path) -> None:
        """A Number wired into an auto drive port saves/loads like any
        other edge; the params map holds the disabled parameter's
        *stored* ``_value`` -- never a live wired one, even when the
        port is actually wired (via ``set_wired`` directly, simulating
        a completed pass) to a different value at save time, per
        ``ParameterSet.freeze``'s deliberate `_value`-only contract."""
        graph = Graph()
        num = NumberNode()
        gen = StubGeneratorNode16()
        graph.add_node(num)
        graph.add_node(gen)
        num.params.set("value", 42.0)
        gen.params.set("n", 7)
        graph.expose_port(gen.id, "n")  # catalog-eligible
        graph.connect(num.id, gen.id, "n")
        assert not gen.params["n"].enabled  # shadowed while the drive port is connected
        gen.params["n"].set_wired(99)  # simulate a completed pass -- a *different* value

        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        (gen_entry,) = (e for e in doc["nodes"] if e["id"] == gen.id)
        assert gen_entry["params"]["n"] == 7  # the stored _value, not the live wired 99
        edge_entries = [
            e for e in doc["edges"] if e["dst"] == gen.id and e["port"] == "n"
        ]
        assert len(edge_entries) == 1
        assert edge_entries[0]["src"] == num.id

        loaded = load_session(target)
        loaded_gen = loaded.node(gen.id)
        assert not loaded_gen.params["n"].enabled  # re-disabled on reconnect
        assert loaded_gen.params["n"].value == 7  # unwired: reads the stored value
        assert not loaded_gen.params["n"].is_wired
        loaded.disconnect(loaded_gen.id, "n")
        assert loaded_gen.params["n"].enabled
        assert loaded_gen.params["n"].value == 7


# ---------------------------------------------------------------------------
# Width lock (RANGE / INTRANGE) -- session round trip
# ---------------------------------------------------------------------------


class TestLocks:
    def test_locked_range_round_trips(self, tmp_path: Path) -> None:
        from _pva.base.nodes.functions import SliceNode

        graph = Graph()
        node = SliceNode()
        node.params.set("r", (0, 3))
        node.params["r"].set_lock(True)
        graph.add_node(node)
        target = save_session(graph, tmp_path / "case")

        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        assert doc["nodes"][0]["locks"] == ["r"]

        loaded = load_session(target)
        restored = loaded.node(node.id)
        assert restored.params["r"].lock is True
        assert restored.params["r"].value == (0, 3)

    def test_no_locked_params_omits_key(self, tmp_path: Path) -> None:
        from _pva.base.nodes.functions import SliceNode

        graph = Graph()
        graph.add_node(SliceNode())
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        assert "locks" not in doc["nodes"][0]

        loaded = load_session(target)
        assert loaded.nodes()[0].params["r"].lock is False

    def test_read_index_r_index_lock_round_trips(self, tmp_path: Path) -> None:
        from _pva.base.nodes.materializers import ReadNode

        graph = Graph()
        node = ReadNode()
        node.params.set("method", "index")
        node.params.set("r_index", (0, 3))
        node.params["r_index"].set_lock(True)
        graph.add_node(node)
        target = save_session(graph, tmp_path / "case")

        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        assert doc["nodes"][0]["locks"] == ["r_index"]

        loaded = load_session(target)
        restored = loaded.node(node.id)
        assert restored.params["method"].value == "index"
        assert restored.params["r_index"].lock is True
        assert restored.params["r_index"].value == (0, 3)

    def test_read_hidden_value_window_survives_round_trip(self, tmp_path: Path) -> None:
        """A Read node's ``r``/``t``/``p`` value-window params stay
        hidden while ``method != 'value'`` (:meth:`ReadNode.
        visible_params`) -- presentation-only: a hidden
        parameter's value still saves and restores."""
        from _pva.base.nodes.materializers import ReadNode

        graph = Graph()
        node = ReadNode()
        node.params.set("method", "index")  # hides r/t/p (the value set)
        node.params.set("r", (1.5, 2.5))
        assert "r" not in node.visible_params()
        graph.add_node(node)
        target = save_session(graph, tmp_path / "case")

        loaded = load_session(target)
        restored = loaded.node(node.id)
        assert "r" not in restored.visible_params()
        assert restored.params["r"].value == (1.5, 2.5)

    def test_derived_never_saved(self, tmp_path: Path) -> None:
        from _pva.base.nodes.functions import SliceNode

        graph = Graph()
        node = SliceNode()
        node.params["r"].set_derived((0, 9))
        graph.add_node(node)
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        assert "r" not in doc["nodes"][0]["params"]  # still blank: not forwarded
        text = target.read_text(encoding="utf-8")
        assert "derived" not in text


# ---------------------------------------------------------------------------
# Symmetric ranges (RANGE / INTRANGE) -- session round trip
# ---------------------------------------------------------------------------


class TestSymmetricRanges:
    def test_symmetric_range_round_trips(self, tmp_path: Path) -> None:
        from _pva.base.nodes.functions import SliceNode

        graph = Graph()
        node = SliceNode()
        node.params["r"].set_symmetric(True)
        node.params.set("r", (3, 9))  # mirrored via the low endpoint: (-3, 3)
        graph.add_node(node)
        target = save_session(graph, tmp_path / "case")

        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        assert doc["nodes"][0]["symmetric"] == ["r"]

        loaded = load_session(target)
        restored = loaded.node(node.id)
        assert restored.params["r"].symmetric is True
        assert restored.params["r"].value == (-3, 3)

    def test_no_symmetric_params_omits_key(self, tmp_path: Path) -> None:
        from _pva.base.nodes.functions import SliceNode

        graph = Graph()
        graph.add_node(SliceNode())
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        assert "symmetric" not in doc["nodes"][0]

        loaded = load_session(target)
        assert loaded.nodes()[0].params["r"].symmetric is False

    def test_unknown_symmetric_name_refused(self, tmp_path: Path) -> None:
        from _pva.base.nodes.functions import SliceNode

        graph = Graph()
        graph.add_node(SliceNode())
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["nodes"][0]["symmetric"] = ["nope"]
        target.write_text(
            yaml.safe_dump(doc, sort_keys=False, default_flow_style=False),
            encoding="utf-8",
        )
        with pytest.raises(SessionError, match="nope"):
            load_session(target)


# ---------------------------------------------------------------------------
# Framed position VECTORs (display frame + per-component units)
# ---------------------------------------------------------------------------


class TestFrames:
    @staticmethod
    def _saved(tmp_path: Path, *, frame=None, units=None):
        from _pva.base.nodes.shapes import SphereNode

        graph = Graph()
        node = SphereNode()
        node.params.set("center", (2.0, 1.0, 0.5))
        if frame is not None:
            node.params["center"].set_frame(frame)
        if units is not None:
            node.params["center"].set_display_units(units)
        graph.add_node(node)
        target = save_session(graph, tmp_path / "case")
        return node, target, yaml.safe_load(target.read_text(encoding="utf-8"))

    def test_frame_and_display_units_round_trip(self, tmp_path: Path) -> None:
        node, target, doc = self._saved(
            tmp_path, frame="xyz", units=("km", None, None)
        )
        assert doc["nodes"][0]["frames"] == {"center": "xyz"}
        assert doc["nodes"][0]["display_units"] == {"center": ["km", None, None]}

        restored = load_session(target).node(node.id)
        center = restored.params["center"]
        assert center.frame == "xyz"
        assert center.display_units == ("km", None, None)
        assert center.value == (2.0, 1.0, 0.5)

    def test_default_frame_omits_both_keys(self, tmp_path: Path) -> None:
        node, target, doc = self._saved(tmp_path)
        assert "frames" not in doc["nodes"][0]
        assert "display_units" not in doc["nodes"][0]
        center = load_session(target).node(node.id).params["center"]
        assert center.frame == "rtp"
        assert center.display_units is None

    def test_keys_follow_symmetric_and_precede_cache_policy(
        self, tmp_path: Path
    ) -> None:
        _node, _target, doc = self._saved(
            tmp_path, frame="latlon", units=("km", None, None)
        )
        keys = list(doc["nodes"][0])
        assert keys.index("params") < keys.index("frames")
        assert keys.index("frames") < keys.index("display_units")
        assert keys.index("display_units") < keys.index("cache_policy")

    def _refused(self, tmp_path: Path, mutate, match: str) -> None:
        _node, _target, doc = self._saved(tmp_path)
        mutate(doc["nodes"][0])
        stale = _write_doc(tmp_path, doc, "bad.pyv")
        with pytest.raises(SessionError, match=match):
            load_session(stale)

    def test_unknown_frame_name_refused(self, tmp_path: Path) -> None:
        self._refused(
            tmp_path, lambda e: e.update(frames={"center": "polar"}), "polar"
        )

    def test_frames_on_unframed_param_refused(self, tmp_path: Path) -> None:
        self._refused(
            tmp_path, lambda e: e.update(frames={"nope": "xyz"}), "nope"
        )
        self._refused(
            tmp_path, lambda e: e.update(frames={"radius": "xyz"}), "radius"
        )

    def test_display_units_wrong_family_refused(self, tmp_path: Path) -> None:
        self._refused(
            tmp_path,
            lambda e: e.update(display_units={"center": ["deg", None, None]}),
            "center",
        )

    def test_display_units_wrong_shape_refused(self, tmp_path: Path) -> None:
        self._refused(
            tmp_path,
            lambda e: e.update(display_units={"center": ["km", None]}),
            "center",
        )
        self._refused(
            tmp_path,
            lambda e: e.update(display_units={"center": "km"}),
            "center",
        )

    def test_fingerprint_changes_on_frame_change(self) -> None:
        from _pva.base.nodes.shapes import SphereNode

        graph = Graph()
        node = SphereNode()
        graph.add_node(node)
        before = session.session_fingerprint(graph)
        node.params["center"].set_frame("latlon")
        after_frame = session.session_fingerprint(graph)
        assert after_frame != before
        node.params["center"].set_display_units((None, "rad", None))
        assert session.session_fingerprint(graph) != after_frame

    def test_old_cartesian_grid_extent_refused(self, tmp_path: Path) -> None:
        from _pva.base.nodes.functions import CartesianGridNode

        graph = Graph()
        graph.add_node(CartesianGridNode())
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["nodes"][0].setdefault("params", {})["extent"] = 0.2
        stale = _write_doc(tmp_path, doc, "stale.pyv")

        with pytest.raises(SessionError, match="extent"):
            load_session(stale)


class TestPortSidesRoundTrip:
    """Per-node port sides (SCHEMA, "Node representation")
    -- the optional ``ports`` key."""

    def test_non_default_sides_round_trip(self, tmp_path: Path) -> None:
        graph = Graph()
        node = NumberNode()
        node.set_port_sides("top", "bottom")
        graph.add_node(node)
        target = save_session(graph, tmp_path / "case")

        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        assert doc["nodes"][0]["ports"] == {"inputs": "top", "outputs": "bottom"}

        loaded = load_session(target)
        restored = loaded.node(node.id)
        assert restored.input_side == "top"
        assert restored.output_side == "bottom"

    def test_file_without_ports_key_loads_with_defaults(self, tmp_path: Path) -> None:
        graph = Graph()
        graph.add_node(NumberNode())
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        del doc["nodes"][0]["ports"]
        bad = _write_doc(tmp_path, doc, "no_ports.pyv")

        loaded = load_session(bad)
        restored = loaded.nodes()[0]
        assert restored.input_side == "left"
        assert restored.output_side == "right"

    def test_invalid_port_side_raises_mentioning_node_id(self, tmp_path: Path) -> None:
        graph = Graph()
        node = NumberNode()
        graph.add_node(node)
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["nodes"][0]["ports"] = {"inputs": "diagonal", "outputs": "right"}
        bad = _write_doc(tmp_path, doc, "bad.pyv")

        with pytest.raises(SessionError, match=str(node.id)):
            load_session(bad)

    @staticmethod
    def _saved_with_override(tmp_path: Path) -> tuple[Path, int]:
        from _pva.base.nodes.functions.conditionals import ApplyNode

        graph = Graph()
        node = ApplyNode()
        node.set_port_side("operand", "top")
        graph.add_node(node)
        return save_session(graph, tmp_path / "case"), node.id

    def test_per_port_override_round_trips_beside_ports(self, tmp_path: Path) -> None:
        target, node_id = self._saved_with_override(tmp_path)
        entry = yaml.safe_load(target.read_text(encoding="utf-8"))["nodes"][0]
        assert entry["port_sides"] == {"operand": "top"}
        assert entry["ports"] == {"inputs": "left", "outputs": "right"}

        restored = load_session(target).node(node_id)
        assert restored.port_sides == {"operand": "top"}
        assert restored.effective_input_side("operand") == "top"
        assert restored.effective_input_side("x") == "left"

    def test_no_overrides_writes_no_port_sides_key(self, tmp_path: Path) -> None:
        graph = Graph()
        graph.add_node(NumberNode())
        target = save_session(graph, tmp_path / "case")
        entry = yaml.safe_load(target.read_text(encoding="utf-8"))["nodes"][0]
        assert "port_sides" not in entry

    def test_absent_key_means_no_overrides(self, tmp_path: Path) -> None:
        target, node_id = self._saved_with_override(tmp_path)
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        del doc["nodes"][0]["port_sides"]
        stripped = _write_doc(tmp_path, doc, "stripped.pyv")
        # The released build ignores the key: the same document with the
        # key removed must load with the role defaults only.
        restored = load_session(stripped).node(node_id)
        assert restored.port_sides == {}
        assert restored.input_side == "left"

    @pytest.mark.parametrize(
        "bad",
        [["operand"], {"operand": 3}, {"operand": "diagonal"}, {"nope": "top"}],
    )
    def test_malformed_port_sides_raise_naming_the_node(
        self, tmp_path: Path, bad
    ) -> None:
        target, node_id = self._saved_with_override(tmp_path)
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["nodes"][0]["port_sides"] = bad
        bad_file = _write_doc(tmp_path, doc, "bad_sides.pyv")
        with pytest.raises(SessionError, match=str(node_id)):
            load_session(bad_file)

    def test_fingerprint_changes_after_a_port_override(self, tmp_path: Path) -> None:
        from _pva.base.nodes.functions.conditionals import ApplyNode

        graph = Graph()
        node = ApplyNode()
        graph.add_node(node)
        before = session.session_fingerprint(graph)
        node.set_port_side("x", "bottom")
        assert session.session_fingerprint(graph) != before

    def test_fingerprint_changes_after_a_port_side_edit(self) -> None:
        graph, nodes = build_real_graph()
        before = session.session_fingerprint(graph)
        nodes["file"].set_port_sides("top", nodes["file"].output_side)
        assert session.session_fingerprint(graph) != before


# ---------------------------------------------------------------------------
# Snapshot nodes (payload sidecars)
# ---------------------------------------------------------------------------


def _snapshot_payload() -> GridDataset:
    return GridDataset(
        np.array([1.0, 2.0]) * u.R_sun,
        np.array([0.0, 1.0]) * u.rad,
        np.array([0.0, 1.0]) * u.rad,
        {"br": np.arange(8.0).reshape(2, 2, 2) * u.G},
    )


class TestSnapshotRoundTrip:
    def _build(self) -> tuple[Graph, SnapshotNode]:
        graph = Graph()
        node = SnapshotNode(_snapshot_payload(), title="Br grid snapshot")
        graph.add_node(node)
        return graph, node

    def test_sidecar_written_and_referenced(self, tmp_path: Path) -> None:
        graph, node = self._build()
        target = save_session(graph, tmp_path / "case")
        relative = f"case.data/node-{node.id}.npz"
        assert (tmp_path / relative).exists()
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        (entry,) = doc["nodes"]
        assert entry["state"] == relative
        assert "routines" not in entry and "binding" not in entry

    def test_payload_round_trip(self, tmp_path: Path) -> None:
        graph, node = self._build()
        target = save_session(graph, tmp_path / "case")
        loaded = load_session(target)
        copy = loaded.node(node.id)
        assert isinstance(copy, SnapshotNode)
        assert copy.title == "Br grid snapshot"
        assert copy.cache_policy == "always"
        # A Snapshot reloads ready to serve: clean and cached.
        assert not copy.dirty and copy.has_cache
        payload = copy.payload
        original = node.payload
        assert isinstance(payload, GridDataset)
        for name in ("r", "t", "p"):
            got, want = getattr(payload, name), getattr(original, name)
            assert got.unit == want.unit
            assert np.array_equal(got.value, want.value)
        assert list(payload.values) == ["br"]
        assert payload.values["br"].unit == u.G
        assert np.array_equal(payload.values["br"].value, original.values["br"].value)

    def test_array_payload_round_trip(self, tmp_path: Path) -> None:
        graph = Graph()
        node = SnapshotNode(Array(np.arange(5.0) * u.km))
        graph.add_node(node)
        target = save_session(graph, tmp_path / "arr")
        loaded = load_session(target)
        copy = loaded.node(node.id)
        assert isinstance(copy.payload, Array)
        assert copy.payload.quantity.unit == u.km
        assert np.array_equal(copy.payload.quantity.value, np.arange(5.0))

    def test_snapshot_byte_stable(self, tmp_path: Path) -> None:
        # Save -> load -> save under the same session name (different
        # directories): identical bytes, sidecar reference included.
        graph, _ = self._build()
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        first = save_session(graph, tmp_path / "a" / "case")
        loaded = load_session(first)
        second = save_session(loaded, tmp_path / "b" / "case")
        assert first.read_bytes() == second.read_bytes()

    def test_missing_reference_construction_fails(self, tmp_path: Path) -> None:
        # A Snapshot with no 'state' sidecar reference falls through to
        # the default no-arg ``cls()`` -- SnapshotNode requires a
        # payload, so construction fails cleanly.
        graph, _ = self._build()
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        for entry in doc["nodes"]:
            entry.pop("state", None)
        bad = _write_doc(tmp_path, doc, "bad.pyv")
        with pytest.raises(SessionError, match="could not be constructed"):
            load_session(bad)

    def test_state_entry_on_a_node_without_state_is_ignored(
        self, tmp_path: Path
    ) -> None:
        # A 'state' entry on a node whose persistent_state() is always
        # None restores through the default cls() + no-op restore_state
        # -- harmless, not refused (the generic sidecar hook is opt-in
        # per node class, not a validated contract).
        graph = Graph()
        graph.add_node(PathSource())
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["nodes"][0]["state"] = "case.data/node-0.npz"
        bad = _write_doc(tmp_path, doc, "bad.pyv")
        with pytest.raises(SessionError, match="cannot read node state"):
            load_session(bad)  # the referenced sidecar was never written

    def test_missing_sidecar_refused(self, tmp_path: Path) -> None:
        graph, node = self._build()
        target = save_session(graph, tmp_path / "case")
        (tmp_path / f"case.data/node-{node.id}.npz").unlink()
        with pytest.raises(SessionError, match="node state payload"):
            load_session(target)


# ---------------------------------------------------------------------------
# The generic node-state sidecar (a second adopter besides Snapshot):
# Accumulator, plus event ("src_port") edges and the "plotter" key.
# ---------------------------------------------------------------------------


class TestAccumulatorStateSidecar:
    def _build(self) -> tuple[Graph, AccumulatorNode]:
        from _pva.base.nodes.accumulator import AccumulatorNode

        graph = Graph()
        node = AccumulatorNode()
        node.evaluate({"x": point_stack(1.0)})
        node.evaluate({"x": point_stack(2.0)})
        graph.add_node(node)
        return graph, node

    def test_sidecar_written_and_referenced(self, tmp_path: Path) -> None:
        graph, node = self._build()
        target = save_session(graph, tmp_path / "case")
        relative = f"case.data/node-{node.id}.npz"
        assert (tmp_path / relative).exists()
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        (entry,) = doc["nodes"]
        assert entry["state"] == relative

    def test_entries_round_trip(self, tmp_path: Path) -> None:
        graph, node = self._build()
        target = save_session(graph, tmp_path / "case")
        loaded = load_session(target)
        copy = loaded.node(node.id)
        assert len(copy.entries) == 2
        result = copy.evaluate({})
        np.testing.assert_allclose(result.r.value, [1.0, 2.0])

    def test_empty_accumulator_has_no_state_key(self, tmp_path: Path) -> None:
        from _pva.base.nodes.accumulator import AccumulatorNode

        graph = Graph()
        graph.add_node(AccumulatorNode())
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        (entry,) = doc["nodes"]
        assert "state" not in entry


class TestHolderStateSidecar:
    """The Pick Point/Pick Mesh/Track Camera event holders adopt the
    same generic node-state sidecar as Snapshot/Accumulator -- their
    last-fired (cached) payload persists across save/load."""

    def _build(self):
        from _pva.base.nodes.holders import PickPointHolder

        graph = Graph()
        node = PickPointHolder()
        node.evaluate({"event": point_stack(3.0)})
        node.mark_clean()
        node.store_cache(point_stack(3.0))
        graph.add_node(node)
        return graph, node

    def test_sidecar_written_and_referenced(self, tmp_path: Path) -> None:
        graph, node = self._build()
        target = save_session(graph, tmp_path / "case")
        relative = f"case.data/node-{node.id}.npz"
        assert (tmp_path / relative).exists()
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        (entry,) = doc["nodes"]
        assert entry["state"] == relative

    def test_round_trip_restores_clean_and_cached(self, tmp_path: Path) -> None:
        graph, node = self._build()
        target = save_session(graph, tmp_path / "case")
        loaded = load_session(target)
        copy = loaded.node(node.id)
        assert not copy.dirty
        assert copy.has_cache
        np.testing.assert_allclose(copy.cached_payload.r.value, [3.0])

    def test_never_fired_holder_has_no_state_key(self, tmp_path: Path) -> None:
        from _pva.base.nodes.holders import PickMeshHolder

        graph = Graph()
        graph.add_node(PickMeshHolder())
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        (entry,) = doc["nodes"]
        assert "state" not in entry


class TestOlderPickMeshHolder:
    def test_older_format_session_with_a_stack_pick_mesh_holder_loads(
        self, tmp_path: Path
    ) -> None:
        from _pva.base.nodes.holders import PickMeshHolder

        graph = Graph()
        node = PickMeshHolder()
        graph.add_node(node)
        node.store_cache(point_stack(3.0))
        node.mark_clean()
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        major, minor, _ = CURRENT_VERSION.split(".")
        doc["version"] = f"{major}.{int(minor) - 1}.0"
        target.write_text(yaml.safe_dump(doc), encoding="utf-8")
        copy = load_session(target).node(node.id)
        assert copy.has_cache
        np.testing.assert_allclose(copy.cached_payload.r.value, [3.0])


class TestVectorAndColormapRoundTrip:
    """C1/C2: the Plot node's declared ``cmap``/``reverse`` and a
    Shape's VECTOR ``center`` round-trip; legacy STR-shaped session
    values (a comma string, a bare colormap name) still load."""

    def test_cmap_and_reverse_round_trip(self, tmp_path: Path) -> None:
        from _pva.base.nodes.leaves import PlotNode

        graph = Graph()
        plot = PlotNode()
        plot.params.set("cmap", "plasma")
        plot.params.set("reverse", True)
        graph.add_node(plot)
        target = save_session(graph, tmp_path / "case")
        loaded = load_session(target)
        copy = loaded.node(plot.id)
        assert copy.params["cmap"].value == "plasma"
        assert copy.params["reverse"].value is True

    def test_vector_center_round_trips_as_a_list(self, tmp_path: Path) -> None:
        from _pva.base.nodes.shapes import SphereNode

        graph = Graph()
        sphere = SphereNode()
        sphere.params.set("center", (1.0, 2.0, 3.0))
        graph.add_node(sphere)
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        (entry,) = doc["nodes"]
        assert entry["params"]["center"] == [1.0, 2.0, 3.0]

        loaded = load_session(target)
        copy = loaded.node(sphere.id)
        assert copy.params["center"].value == (1.0, 2.0, 3.0)

    def test_legacy_center_comma_string_loads(self, tmp_path: Path) -> None:
        """A hand-edited (or pre-VECTOR-migration) session with a
        comma-separated ``center`` string still loads correctly --
        ``restore_params`` just calls ``Parameter.set``, and VECTOR's
        own validator still parses the legacy string form."""
        from _pva.base.nodes.shapes import SphereNode

        graph = Graph()
        graph.add_node(SphereNode())
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["nodes"][0]["params"]["center"] = "1,2,3"
        target.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")

        loaded = load_session(target)
        copy = loaded.nodes()[0]
        assert copy.params["center"].value == (1.0, 2.0, 3.0)

    def test_legacy_reversed_cmap_name_loads_directly(self, tmp_path: Path) -> None:
        """A session whose free-text ``cmap`` already carried a
        ``_r`` suffix loads verbatim.  ``cmap`` is a COLORMAP parameter
        now, not CHOICE -- its own validator admits the legacy ``_r`` twin
        directly, so ``restore_params``'s CHOICE-domain-widening
        mechanism (still used by a payload-derived CHOICE, e.g. a
        reader's target dataset list) no longer applies here at all."""
        from _pva.base.nodes.leaves import PlotNode

        graph = Graph()
        graph.add_node(PlotNode())
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["nodes"][0]["params"]["cmap"] = "viridis_r"
        target.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")

        loaded = load_session(target)
        copy = loaded.nodes()[0]
        assert copy.params["cmap"].value == "viridis_r"


class TestPlotRenderOptionRoundTrip:
    """The Plot node's former "Advanced" render keywords, now declared
    COLOR / NUMCHOICE / plain rows, round-trip like any other declared
    parameter."""

    def test_plot_color_and_opacity_name_roundtrip(self, tmp_path: Path) -> None:
        from _pva.base.nodes.leaves import PlotNode

        graph = Graph()
        plot = PlotNode()
        plot.params.set("color", "#00ff00")
        plot.params.set("opacity", "geom")
        plot.params.set("line_width", None)
        graph.add_node(plot)
        target = save_session(graph, tmp_path / "case")
        loaded = load_session(target)
        copy = loaded.node(plot.id)
        assert copy.params["color"].value == "#00ff00"
        assert copy.params["opacity"].value == "geom"
        assert copy.params["line_width"].is_blank


class TestRgbaAndDepthPeelingRoundTrip:
    """``color_by = 'rgba'`` + the ``colors`` edge, and the
    Plotter's depth-peeling trio, round-trip like any other declared
    parameter/edge."""

    def test_color_by_rgba_and_colors_edge_round_trip(self, tmp_path: Path) -> None:
        from _pva.base.nodes.leaves import PlotNode
        from _pva.base.nodes.primitives import ManualArrayNode

        graph = Graph()
        source = ManualArrayNode()
        source.params.set("values", "1,0,0")
        plot = PlotNode()
        plot.params.set("color_by", "rgba")
        graph.add_node(source)
        graph.add_node(plot)
        graph.connect(source.id, plot.id, "colors")
        target = save_session(graph, tmp_path / "case")

        loaded = load_session(target)
        copy = loaded.node(plot.id)
        assert copy.params["color_by"].value == "rgba"
        (edge,) = [e for e in loaded.data_edges() if e.dst == plot.id]
        assert edge.port == "colors"
        assert edge.src == source.id

    def test_depth_peeling_round_trip(self, tmp_path: Path) -> None:
        from _pva.base.nodes.plotter import XYZPlotterNode

        graph = Graph()
        plotter = XYZPlotterNode()
        plotter.params.set("depth_peeling", True)
        plotter.params.set("peels", 6)
        graph.add_node(plotter)
        target = save_session(graph, tmp_path / "case")

        loaded = load_session(target)
        copy = loaded.node(plotter.id)
        assert copy.params["depth_peeling"].value is True
        assert copy.params["peels"].value == 6


class TestPlotterWithoutRetiredParams:
    def test_plotter_entry_without_pick_mode_or_camera_events_loads(
        self, tmp_path: Path
    ) -> None:
        """The Plotter has no ``pick_mode``/``camera_events``
        params -- an ordinary save/load never writes or expects them."""
        from _pva.base.nodes.plotter import XYZPlotterNode

        graph = Graph()
        plotter = XYZPlotterNode()
        plotter.params.set("show_axes", True)
        graph.add_node(plotter)
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        (entry,) = doc["nodes"]
        assert "pick_mode" not in entry.get("params", {})
        assert "camera_events" not in entry.get("params", {})

        loaded = load_session(target)
        copy = loaded.node(plotter.id)
        assert bool(copy.params["show_axes"].value) is True


class TestEventEdgesAndPlotterKey:
    def test_event_edge_round_trips_with_src_port(self, tmp_path: Path) -> None:
        from _pva.base.nodes.accumulator import AccumulatorNode
        from _pva.base.nodes.plotter import XYZPlotterNode

        graph = Graph()
        plotter, accumulator = XYZPlotterNode(), AccumulatorNode()
        graph.add_node(plotter)
        graph.add_node(accumulator)
        graph.connect(plotter.id, accumulator.id, "x", src_port="pick_point")
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        (edge,) = doc["edges"]
        assert edge["src_port"] == "pick_point"

        loaded = load_session(target)
        (loaded_edge,) = loaded.data_edges()
        assert loaded_edge.src_port == "pick_point"
        assert loaded_edge.src == plotter.id and loaded_edge.dst == accumulator.id

    def test_plotter_key_round_trips(self, tmp_path: Path) -> None:
        from _pva.base.nodes.plotter import XYZPlotterNode

        graph = Graph()
        plotter = XYZPlotterNode()
        graph.add_node(plotter)
        graph.main_plotter_id = plotter.id
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        assert doc["plotter"] == plotter.id

        loaded = load_session(target)
        assert loaded.main_plotter_id == plotter.id

    def test_plotter_key_defaults_to_null(self, tmp_path: Path) -> None:
        graph = Graph()
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        assert doc["plotter"] is None
        loaded = load_session(target)
        assert loaded.main_plotter_id is None

    def test_stale_plotter_reference_refused(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["plotter"] = 999
        bad = _write_doc(tmp_path, doc, "bad.pyv")
        with pytest.raises(SessionError, match="unknown node 999"):
            load_session(bad)

    def test_stale_camera_reference_refused(self, tmp_path: Path) -> None:
        # camera is validated the same way as plotter.
        doc = _empty_doc()
        doc["camera"] = 999
        bad = _write_doc(tmp_path, doc, "bad.pyv")
        with pytest.raises(SessionError, match="unknown node 999"):
            load_session(bad)

    def test_non_integer_camera_rejected(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["camera"] = "not-an-id"
        bad = _write_doc(tmp_path, doc, "bad.pyv")
        with pytest.raises(SessionError, match="'camera' must be a node id"):
            load_session(bad)


# ---------------------------------------------------------------------------
# Groups (SCHEMA, "Groups"; session v6)
# ---------------------------------------------------------------------------


class TestGroupsRoundTrip:
    def test_ids_preserved(self, tmp_path: Path) -> None:
        graph = Graph()
        a, b = PathSource(), PathSource()
        graph.add_node(a)
        graph.add_node(b)
        graph.add_group("Stray", [a.id], group_id=5)
        graph.add_group("Pair", [b.id])
        target = save_session(graph, tmp_path / "case")
        loaded = load_session(target)
        assert {g.id: g.name for g in loaded.groups()} == {
            5: "Stray",
            6: "Pair",
        }

    def test_byte_stable_resave_with_a_group(self, tmp_path: Path) -> None:
        graph, nodes = build_real_graph()
        first = save_session(graph, tmp_path / "one")
        loaded = load_session(first)
        second = save_session(loaded, tmp_path / "two")
        assert first.read_bytes() == second.read_bytes()

    def test_missing_groups_key_refused(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        del doc["groups"]
        bad = _write_doc(tmp_path, doc)
        with pytest.raises(SessionError, match="missing top-level key 'groups'"):
            load_session(bad)

    def test_unknown_member_refused(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["groups"] = [
            {
                "id": 0,
                "name": "G",
                "members": [999],
                "collapsed": False,
                "parent": None,
            }
        ]
        bad = _write_doc(tmp_path, doc)
        with pytest.raises(SessionError, match="group 0"):
            load_session(bad)

    def test_overlapping_groups_refused(self, tmp_path: Path) -> None:
        """A member the file lists under two unrelated groups is a
        genuine "partial overlap" once A is restored first and B's
        declared parent (an unrelated existing group C) disagrees with
        the node's now-actual owner, A."""
        graph = Graph()
        node1, node2 = PathSource(), PathSource()
        graph.add_node(node1)
        graph.add_node(node2)
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["groups"] = [
            {
                "id": 0,
                "name": "A",
                "members": [node1.id],
                "collapsed": False,
                "parent": None,
            },
            {
                "id": 1,
                "name": "C",
                "members": [node2.id],
                "collapsed": False,
                "parent": None,
            },
            {
                "id": 2,
                "name": "B",
                "members": [node1.id],
                "collapsed": False,
                "parent": 1,
            },
        ]
        bad = _write_doc(tmp_path, doc, "bad.pyv")
        with pytest.raises(SessionError, match="straddles more than one group"):
            load_session(bad)

    def test_entry_missing_key(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["groups"] = [{"id": 0, "name": "G"}]
        bad = _write_doc(tmp_path, doc)
        with pytest.raises(SessionError, match="missing key 'members'"):
            load_session(bad)

    def test_missing_parent_key_refused(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["groups"] = [{"id": 0, "name": "G", "members": [], "collapsed": False}]
        bad = _write_doc(tmp_path, doc)
        with pytest.raises(SessionError, match="missing key 'parent'"):
            load_session(bad)

    def test_bad_member_type_refused(self, tmp_path: Path) -> None:
        graph = Graph()
        graph.add_node(PathSource())
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["groups"] = [
            {
                "id": 0,
                "name": "G",
                "members": ["not-an-id"],
                "collapsed": False,
                "parent": None,
            }
        ]
        bad = _write_doc(tmp_path, doc, "bad.pyv")
        with pytest.raises(SessionError, match="'members' must be a list"):
            load_session(bad)

    def test_bad_collapsed_type_refused(self, tmp_path: Path) -> None:
        graph = Graph()
        graph.add_node(PathSource())
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["groups"] = [
            {
                "id": 0,
                "name": "G",
                "members": [0],
                "collapsed": "yes",
                "parent": None,
            }
        ]
        bad = _write_doc(tmp_path, doc, "bad.pyv")
        with pytest.raises(SessionError, match="'collapsed' must be a bool"):
            load_session(bad)

    def test_bad_parent_type_refused(self, tmp_path: Path) -> None:
        graph = Graph()
        graph.add_node(PathSource())
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["groups"] = [
            {
                "id": 0,
                "name": "G",
                "members": [0],
                "collapsed": False,
                "parent": "nope",
            }
        ]
        bad = _write_doc(tmp_path, doc, "bad.pyv")
        with pytest.raises(SessionError, match="'parent' must be an integer or null"):
            load_session(bad)

    def test_unknown_parent_refused(self, tmp_path: Path) -> None:
        graph = Graph()
        graph.add_node(PathSource())
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["groups"] = [
            {
                "id": 0,
                "name": "G",
                "members": [0],
                "collapsed": False,
                "parent": 999,
            }
        ]
        bad = _write_doc(tmp_path, doc, "bad.pyv")
        with pytest.raises(SessionError, match="unknown parent group 999"):
            load_session(bad)

    def test_parent_cycle_refused(self, tmp_path: Path) -> None:
        graph = Graph()
        a, b = PathSource(), PathSource()
        graph.add_node(a)
        graph.add_node(b)
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["groups"] = [
            {
                "id": 0,
                "name": "A",
                "members": [a.id],
                "collapsed": False,
                "parent": 1,
            },
            {
                "id": 1,
                "name": "B",
                "members": [b.id],
                "collapsed": False,
                "parent": 0,
            },
        ]
        bad = _write_doc(tmp_path, doc, "bad.pyv")
        with pytest.raises(SessionError, match="parent cycle detected"):
            load_session(bad)

    def test_nested_parent_round_trip_byte_stable(self, tmp_path: Path) -> None:
        graph = Graph()
        a, b = PathSource(), PathSource()
        graph.add_node(a)
        graph.add_node(b)
        inner = graph.add_group("Inner", [b.id])
        outer = graph.add_group("Outer", [a.id], children=[inner.id])
        assert graph.group(inner.id).parent == outer.id
        first = save_session(graph, tmp_path / "one")
        loaded = load_session(first)
        assert loaded.group(inner.id).parent == outer.id
        assert loaded.group(outer.id).parent is None
        assert loaded.group(outer.id).members == frozenset({a.id})
        assert loaded.group(inner.id).members == frozenset({b.id})
        second = save_session(loaded, tmp_path / "two")
        assert first.read_bytes() == second.read_bytes()

    def test_v5_refused(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["version"] = 5
        bad = _write_doc(tmp_path, doc, "v5.pyv")
        with pytest.raises(SessionError, match="older format"):
            load_session(bad)

    def test_group_sides_round_trip_and_ports_after_parent(
        self, tmp_path: Path
    ) -> None:
        graph = Graph()
        node = PathSource()
        graph.add_node(node)
        group = graph.add_group("G", [node.id], input_side="top", output_side="bottom")
        target = save_session(graph, tmp_path / "case")
        text = target.read_text(encoding="utf-8")
        doc = yaml.safe_load(text)
        (entry,) = doc["groups"]
        assert list(entry.keys())[-2:] == ["parent", "ports"]
        assert entry["ports"] == {"inputs": "top", "outputs": "bottom"}

        loaded = load_session(target)
        assert loaded.group(group.id).input_side == "top"
        assert loaded.group(group.id).output_side == "bottom"

    def test_group_without_ports_loads_left_right(self, tmp_path: Path) -> None:
        graph = Graph()
        node = PathSource()
        graph.add_node(node)
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["groups"] = [
            {
                "id": 0,
                "name": "G",
                "members": [node.id],
                "collapsed": False,
                "parent": None,
            }
        ]
        legacy = _write_doc(tmp_path, doc, "legacy.pyv")
        loaded = load_session(legacy)
        assert loaded.group(0).input_side == "left"
        assert loaded.group(0).output_side == "right"

    @pytest.mark.parametrize(
        "ports",
        [
            {"inputs": "diagonal", "outputs": "right"},
            {"inputs": "left"},
            "not-a-mapping",
        ],
        ids=["illegal-side", "missing-key", "non-mapping"],
    )
    def test_group_malformed_ports_refused(self, tmp_path: Path, ports) -> None:
        graph = Graph()
        graph.add_node(PathSource())
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["groups"] = [
            {
                "id": 0,
                "name": "G",
                "members": [0],
                "collapsed": False,
                "parent": None,
                "ports": ports,
            }
        ]
        bad = _write_doc(tmp_path, doc, "bad.pyv")
        with pytest.raises(SessionError, match=r"group 0: 'ports'"):
            load_session(bad)

    def test_first_save_writes_ports_and_resave_is_byte_stable(
        self, tmp_path: Path
    ) -> None:
        graph = Graph()
        node = PathSource()
        graph.add_node(node)
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["groups"] = [
            {
                "id": 0,
                "name": "G",
                "members": [node.id],
                "collapsed": False,
                "parent": None,
            }
        ]
        legacy = _write_doc(tmp_path, doc, "legacy.pyv")
        loaded = load_session(legacy)
        resaved = save_session(loaded, tmp_path / "resaved")
        assert (
            "ports" in yaml.safe_load(resaved.read_text(encoding="utf-8"))["groups"][0]
        )
        second = save_session(loaded, tmp_path / "resaved-again")
        assert resaved.read_bytes() == second.read_bytes()


# ---------------------------------------------------------------------------
# Notes (SCHEMA, "Notes")
# ---------------------------------------------------------------------------


class TestNotesRoundTrip:
    def test_free_node_and_group_hosted_notes_round_trip(self, tmp_path: Path) -> None:
        graph = Graph()
        node = PathSource()
        graph.add_node(node)
        group = graph.add_group("G", [node.id])
        body = "line one\n leading space\n\nlast line"
        graph.add_note("Free", body, (5.0, 6.0), collapsed=True)
        graph.add_note("On node", "x", host=("node", node.id))
        graph.add_note("On group", "y", host=("group", group.id))
        target = save_session(graph, tmp_path / "case")
        loaded = load_session(target)
        by_title = {n.title: n for n in loaded.notes()}
        assert by_title["Free"].body == body
        assert by_title["Free"].position == (5.0, 6.0)
        assert by_title["Free"].host is None
        assert by_title["Free"].collapsed is True
        assert by_title["On node"].host == ("node", node.id)
        assert by_title["On group"].host == ("group", group.id)

    def test_byte_stable_resave_with_notes(self, tmp_path: Path) -> None:
        graph, nodes = build_real_graph()
        (group,) = graph.groups()
        graph.add_note("Free", "hello")
        graph.add_note("On node", "x", host=("node", nodes["file"].id))
        graph.add_note("On group", "y", host=("group", group.id))
        first = save_session(graph, tmp_path / "one")
        loaded = load_session(first)
        second = save_session(loaded, tmp_path / "two")
        assert first.read_bytes() == second.read_bytes()

    def test_missing_notes_key_refused(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        del doc["notes"]
        bad = _write_doc(tmp_path, doc)
        with pytest.raises(SessionError, match="missing top-level key 'notes'"):
            load_session(bad)

    def test_entry_missing_common_key(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["notes"] = [
            {"id": 0, "body": "", "collapsed": False, "position": [0.0, 0.0]}
        ]
        bad = _write_doc(tmp_path, doc)
        with pytest.raises(SessionError, match="missing key 'title'"):
            load_session(bad)

    def test_entry_with_two_host_shapes_refused(self, tmp_path: Path) -> None:
        graph = Graph()
        node = PathSource()
        graph.add_node(node)
        graph.add_group("G", [node.id])
        target = save_session(graph, tmp_path / "case")
        base_doc = yaml.safe_load(target.read_text(encoding="utf-8"))

        doc = dict(base_doc)
        doc["notes"] = [
            {
                "id": 0,
                "title": "N",
                "body": "",
                "collapsed": False,
                "position": [0.0, 0.0],
                "node": 0,
            }
        ]
        bad = _write_doc(tmp_path, doc, "position_and_node.pyv")
        with pytest.raises(SessionError, match="exactly one of"):
            load_session(bad)

        doc = dict(base_doc)
        doc["notes"] = [
            {
                "id": 0,
                "title": "N",
                "body": "",
                "collapsed": False,
                "node": 0,
                "group": 0,
            }
        ]
        bad = _write_doc(tmp_path, doc, "node_and_group.pyv")
        with pytest.raises(SessionError, match="exactly one of"):
            load_session(bad)

    def test_legacy_attached_to_offset_entry_refused(self, tmp_path: Path) -> None:
        graph = Graph()
        graph.add_node(PathSource())
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["notes"] = [
            {
                "id": 0,
                "title": "N",
                "body": "",
                "collapsed": False,
                "attached_to": 0,
                "offset": [0.0, 0.0],
            }
        ]
        bad = _write_doc(tmp_path, doc, "bad.pyv")
        with pytest.raises(SessionError, match="exactly one of"):
            load_session(bad)

    def test_note_on_unknown_node_refused(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["notes"] = [
            {
                "id": 0,
                "title": "N",
                "body": "",
                "collapsed": False,
                "node": 999,
            }
        ]
        bad = _write_doc(tmp_path, doc)
        with pytest.raises(SessionError, match="note 0"):
            load_session(bad)

    def test_note_on_unknown_group_refused(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["notes"] = [
            {
                "id": 0,
                "title": "N",
                "body": "",
                "collapsed": False,
                "group": 999,
            }
        ]
        bad = _write_doc(tmp_path, doc)
        with pytest.raises(SessionError, match="note 0"):
            load_session(bad)

    def test_two_notes_on_one_host_refused(self, tmp_path: Path) -> None:
        graph = Graph()
        node = PathSource()
        graph.add_node(node)
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["notes"] = [
            {"id": 0, "title": "A", "body": "", "collapsed": False, "node": node.id},
            {"id": 1, "title": "B", "body": "", "collapsed": False, "node": node.id},
        ]
        bad = _write_doc(tmp_path, doc, "bad.pyv")
        with pytest.raises(SessionError, match="already has a note"):
            load_session(bad)

    def test_host_id_must_be_int(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["notes"] = [
            {
                "id": 0,
                "title": "N",
                "body": "",
                "collapsed": False,
                "node": True,
            }
        ]
        bad = _write_doc(tmp_path, doc)
        with pytest.raises(SessionError, match="'node' must be a node id"):
            load_session(bad)

    def test_duplicate_note_ids_refused(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["notes"] = [
            {
                "id": 0,
                "title": "A",
                "body": "",
                "collapsed": False,
                "position": [0.0, 0.0],
            },
            {
                "id": 0,
                "title": "B",
                "body": "",
                "collapsed": False,
                "position": [1.0, 1.0],
            },
        ]
        bad = _write_doc(tmp_path, doc)
        with pytest.raises(SessionError, match="duplicate note id"):
            load_session(bad)

    def test_body_not_string_refused(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["notes"] = [
            {
                "id": 0,
                "title": "N",
                "body": 42,
                "collapsed": False,
                "position": [0.0, 0.0],
            }
        ]
        bad = _write_doc(tmp_path, doc)
        with pytest.raises(SessionError, match="'body' must be a string"):
            load_session(bad)

    def test_fingerprint_changes_when_a_note_is_edited(self) -> None:
        graph, nodes = build_real_graph()
        note = graph.add_note("N", "body")
        before = session.session_fingerprint(graph)
        note.body = "changed"
        assert session.session_fingerprint(graph) != before


# ---------------------------------------------------------------------------
# Macros (SCHEMA, "Macros") -- optional on read
# ---------------------------------------------------------------------------


class TestMacrosRoundTrip:
    def test_macro_round_trips(self, tmp_path: Path) -> None:
        graph, nodes = build_real_graph()
        graph.add_macro(nodes["num"].id, "value", "increment", "Shift+Up", amount=0.5)
        target = save_session(graph, tmp_path / "case")
        loaded = load_session(target)
        (macro,) = loaded.macros()
        assert macro.node_id == nodes["num"].id
        assert macro.param == "value"
        assert macro.action == "increment"
        assert macro.keys == "Shift+Up"
        assert macro.amount == 0.5
        assert macro.component is None

    def test_byte_stable_resave_with_macros(self, tmp_path: Path) -> None:
        graph, nodes = build_real_graph()
        graph.add_macro(nodes["num"].id, "value", "increment", "Shift+Up", amount=0.5)
        graph.add_macro(nodes["num"].id, "value", "decrement", "Shift+Down", amount=0.5)
        first = save_session(graph, tmp_path / "one")
        loaded = load_session(first)
        second = save_session(loaded, tmp_path / "two")
        assert first.read_bytes() == second.read_bytes()

    def test_two_macros_on_one_param_round_trip(self, tmp_path: Path) -> None:
        """Several macros may target the
        same parameter."""
        graph, nodes = build_real_graph()
        graph.add_macro(nodes["num"].id, "value", "increment", "Shift+Up", amount=0.5)
        graph.add_macro(nodes["num"].id, "value", "decrement", "Shift+Down", amount=0.5)
        target = save_session(graph, tmp_path / "case")
        loaded = load_session(target)
        assert len(loaded.macros()) == 2
        assert {m.action for m in loaded.macros()} == {"increment", "decrement"}
        assert {m.param for m in loaded.macros()} == {"value"}

    def test_missing_macros_key_loads_as_empty(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        assert "macros" not in doc
        bad = _write_doc(tmp_path, doc)
        loaded = load_session(bad)
        assert loaded.macros() == ()

    def test_non_list_macros_refused(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["macros"] = {"id": 0}
        bad = _write_doc(tmp_path, doc)
        with pytest.raises(SessionError, match="'macros' must be a list"):
            load_session(bad)

    def test_entry_missing_key_refused(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["macros"] = [{"id": 0, "node": 0, "param": "value", "action": "increment"}]
        bad = _write_doc(tmp_path, doc)
        with pytest.raises(SessionError, match="missing key 'keys'"):
            load_session(bad)

    def test_bool_id_refused(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["macros"] = [
            {
                "id": True,
                "node": 0,
                "param": "value",
                "action": "increment",
                "keys": "Shift+Up",
                "amount": 0.5,
                "component": None,
            }
        ]
        bad = _write_doc(tmp_path, doc)
        with pytest.raises(SessionError, match="macro id must be an integer"):
            load_session(bad)

    def test_unknown_node_refused(self, tmp_path: Path) -> None:
        graph = Graph()
        graph.add_node(NumberNode())
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["macros"] = [
            {
                "id": 0,
                "node": 999_999,
                "param": "value",
                "action": "increment",
                "keys": "Shift+Up",
                "amount": 0.5,
                "component": None,
            }
        ]
        bad = _write_doc(tmp_path, doc, "bad.pyv")
        with pytest.raises(SessionError, match="macro 0"):
            load_session(bad)

    def test_bad_action_refused(self, tmp_path: Path) -> None:
        graph = Graph()
        node = NumberNode()
        graph.add_node(node)
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["macros"] = [
            {
                "id": 0,
                "node": node.id,
                "param": "value",
                "action": "toggle",
                "keys": "Shift+Up",
                "amount": None,
                "component": None,
            }
        ]
        bad = _write_doc(tmp_path, doc, "bad.pyv")
        with pytest.raises(SessionError, match="macro 0"):
            load_session(bad)

    def test_duplicate_macro_ids_refused(self, tmp_path: Path) -> None:
        graph = Graph()
        node = NumberNode()
        graph.add_node(node)
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["macros"] = [
            {
                "id": 0,
                "node": node.id,
                "param": "value",
                "action": "increment",
                "keys": "Shift+Up",
                "amount": 0.5,
                "component": None,
            },
            {
                "id": 0,
                "node": node.id,
                "param": "value",
                "action": "decrement",
                "keys": "Shift+Down",
                "amount": 0.5,
                "component": None,
            },
        ]
        bad = _write_doc(tmp_path, doc, "bad.pyv")
        with pytest.raises(SessionError, match="duplicate macro id"):
            load_session(bad)

    def test_duplicate_macro_keys_refused(self, tmp_path: Path) -> None:
        graph = Graph()
        node = NumberNode()
        graph.add_node(node)
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["macros"] = [
            {
                "id": 0,
                "node": node.id,
                "param": "value",
                "action": "increment",
                "keys": "Shift+Up",
                "amount": 0.5,
                "component": None,
            },
            {
                "id": 1,
                "node": node.id,
                "param": "value",
                "action": "decrement",
                "keys": "Shift+Up",
                "amount": 0.5,
                "component": None,
            },
        ]
        bad = _write_doc(tmp_path, doc, "bad.pyv")
        with pytest.raises(SessionError, match="macro 1"):
            load_session(bad)

    def test_fingerprint_changes_when_a_macro_is_added(self) -> None:
        graph, nodes = build_real_graph()
        before = session.session_fingerprint(graph)
        graph.add_macro(nodes["num"].id, "value", "increment", "Shift+Up", amount=0.5)
        assert session.session_fingerprint(graph) != before


# ---------------------------------------------------------------------------
# Animations (SCHEMA, "Animations") -- optional on read
# ---------------------------------------------------------------------------


class TestAnimationsRoundTrip:
    def test_animations_key_is_written(self, tmp_path: Path) -> None:
        graph, nodes = build_real_graph()
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        assert doc["animations"] == []

    def test_missing_animations_key_loads_as_empty(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        assert "animations" not in doc
        bad = _write_doc(tmp_path, doc)
        loaded = load_session(bad)
        assert loaded.animations() == ()

    def test_non_list_animations_refused(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["animations"] = {"id": 0}
        bad = _write_doc(tmp_path, doc)
        with pytest.raises(SessionError, match="'animations' must be a list"):
            load_session(bad)

    def test_animation_bitrate_round_trips(self, tmp_path: Path) -> None:
        graph, nodes = build_real_graph()
        driver = Driver(
            node_id=nodes["num"].id,
            param="value",
            component=None,
            mode="range",
            start=0.0,
            stop=10.0,
            steps=3,
            values=(),
        )
        graph.add_animation("a", None, [driver], codec="libopenh264", bitrate=6.5)
        target = save_session(graph, tmp_path / "case")
        loaded = load_session(target)
        assert loaded.animations()[0].bitrate == 6.5

    def test_animation_entry_without_bitrate_loads_default(self, tmp_path: Path) -> None:
        graph, nodes = build_real_graph()
        driver = Driver(
            node_id=nodes["num"].id,
            param="value",
            component=None,
            mode="range",
            start=0.0,
            stop=10.0,
            steps=3,
            values=(),
        )
        graph.add_animation("a", None, [driver])
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        del doc["animations"][0]["bitrate"]
        bad = _write_doc(tmp_path, doc, "no_bitrate.pyv")
        loaded = load_session(bad)
        assert loaded.animations()[0].bitrate == DEFAULT_BITRATE

    def test_animation_encode_is_written_and_defaults_true_when_absent(
        self, tmp_path: Path
    ) -> None:
        graph, nodes = build_real_graph()
        driver = Driver(
            node_id=nodes["num"].id,
            param="value",
            component=None,
            mode="range",
            start=0.0,
            stop=10.0,
            steps=3,
            values=(),
        )
        graph.add_animation("a", None, [driver], encode=False)
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        assert doc["animations"][0]["encode"] is False
        assert load_session(target).animations()[0].encode is False
        del doc["animations"][0]["encode"]
        bad = _write_doc(tmp_path, doc, "no_encode.pyv")
        assert load_session(bad).animations()[0].encode is True


# ---------------------------------------------------------------------------
# Versioning
# ---------------------------------------------------------------------------


class TestIntegerTwins:
    """Integer node types are written as their float twin plus
    ``dtype: integer`` and load back as the Integer class."""

    @pytest.mark.parametrize(
        ("cls", "twin"),
        [
            (IntegerNode, "Number"),
            (IntegerRangeNode, "Range"),
            (IntegerVectorNode, "Vector"),
        ],
    )
    def test_round_trip(self, tmp_path: Path, cls, twin: str) -> None:
        graph = Graph()
        node = cls()
        graph.add_node(node)
        value = node.params["value"].value
        target = save_session(graph, tmp_path / "case")
        entry = yaml.safe_load(target.read_text(encoding="utf-8"))["nodes"][0]
        assert (entry["type"], entry["dtype"]) == (twin, "integer")
        loaded = load_session(target).node(node.id)
        assert type(loaded) is cls
        assert loaded.params["value"].value == value

    def test_plain_number_has_no_dtype(self, tmp_path: Path) -> None:
        graph = Graph()
        graph.add_node(NumberNode())
        target = save_session(graph, tmp_path / "case")
        entry = yaml.safe_load(target.read_text(encoding="utf-8"))["nodes"][0]
        assert entry["type"] == "Number"
        assert "dtype" not in entry


class TestVersioning:
    """Tolerant loading: a file with :data:`CURRENT_VERSION`'s major and an
    equal or older minor loads; a newer minor or another major is refused
    with a clear message."""

    def test_refuse_newer_minor(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["version"] = "1.99.0"
        bad = _write_doc(tmp_path, doc)
        with pytest.raises(SessionError) as excinfo:
            load_session(bad)
        message = str(excinfo.value)
        assert "1.99.0" in message
        assert CURRENT_VERSION in message

    def test_older_minor_loads(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        major, minor, _ = CURRENT_VERSION.split(".")
        doc["version"] = f"{major}.{int(minor) - 1}.0"
        target = _write_doc(tmp_path, doc, "old.pyv")
        assert len(load_session(target)) == 0

    def test_refuse_other_major(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["version"] = "2.0.0"
        bad = _write_doc(tmp_path, doc, "major.pyv")
        with pytest.raises(SessionError, match="2.0.0"):
            load_session(bad)

    def test_same_minor_other_patch_loads(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        major, minor, _ = CURRENT_VERSION.split(".")
        doc["version"] = f"{major}.{minor}.99"
        target = _write_doc(tmp_path, doc, "patch.pyv")
        graph = load_session(target)
        assert len(graph) == 0

    def test_ancient_integer_version_refused_the_same_way(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["version"] = 0
        target = _write_doc(tmp_path, doc, "ancient.pyv")
        with pytest.raises(SessionError, match="older format"):
            load_session(target)

    def test_v6_integer_version_refused(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["version"] = 6
        target = _write_doc(tmp_path, doc, "v6.pyv")
        with pytest.raises(SessionError, match="older format"):
            load_session(target)

    def test_save_session_writes_format_version(self, tmp_path: Path) -> None:
        target = save_session(Graph(), tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        assert doc["version"] == FORMAT_VERSION

    def test_current_version_loads(self, tmp_path: Path) -> None:
        target = _write_doc(tmp_path, _empty_doc())
        graph = load_session(target)
        assert len(graph) == 0
        assert graph.active_camera_id is None

    def test_unknown_node_type_at_current_version(self, tmp_path: Path) -> None:
        # "Range" is a real registered type (parameter
        # ports, Primitives > Range) -- "Sequence" is still an
        # unregistered placeholder name.
        doc = _empty_doc()
        doc["nodes"] = [
            {
                "id": 0,
                "type": "Sequence",
                "title": "Sequence",
                "position": [0.0, 0.0],
                "params": {},
                "cache_policy": "auto",
            }
        ]
        bad = _write_doc(tmp_path, doc, "unknown_type.pyv")
        with pytest.raises(SessionError, match="unknown node type 'Sequence'"):
            load_session(bad)

    def test_retired_file_type_refused(self, tmp_path: Path) -> None:
        # Pre-release, no session-file migration/compat machinery:
        # a `.pyv` that still names the retired File
        # primitive is refused with the ordinary "unknown node type"
        # error, exactly
        # like any other unregistered type name -- intended.
        doc = _empty_doc()
        doc["nodes"] = [
            {
                "id": 0,
                "type": "File",
                "title": "File",
                "position": [0.0, 0.0],
                "params": {},
                "cache_policy": "auto",
            }
        ]
        bad = _write_doc(tmp_path, doc, "retired_file.pyv")
        with pytest.raises(SessionError, match="unknown node type 'File'"):
            load_session(bad)


# ---------------------------------------------------------------------------
# Malformed files
# ---------------------------------------------------------------------------


class TestMalformed:
    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(SessionError, match="cannot read"):
            load_session(tmp_path / "absent.pyv")

    def test_top_level_not_a_mapping(self, tmp_path: Path) -> None:
        bad = _write_doc(tmp_path, [1, 2, 3])
        with pytest.raises(SessionError, match="top level must be a mapping"):
            load_session(bad)

    def test_invalid_yaml(self, tmp_path: Path) -> None:
        bad = tmp_path / "broken.pyv"
        bad.write_text("nodes: [unclosed", encoding="utf-8")
        with pytest.raises(SessionError, match="not valid YAML"):
            load_session(bad)

    def test_unparsable_version_string(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["version"] = "one"
        bad = _write_doc(tmp_path, doc)
        with pytest.raises(SessionError, match="version string"):
            load_session(bad)

    def test_missing_top_level_key(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        del doc["nodes"]
        bad = _write_doc(tmp_path, doc)
        with pytest.raises(SessionError, match="missing top-level key 'nodes'"):
            load_session(bad)

    def test_unknown_node_type(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["nodes"] = [
            {
                "id": 0,
                "type": "NoSuchType_16",
                "title": "x",
                "position": [0.0, 0.0],
                "params": {},
                "cache_policy": "auto",
            }
        ]
        bad = _write_doc(tmp_path, doc)
        with pytest.raises(SessionError, match="unknown node type 'NoSuchType_16'"):
            load_session(bad)

    def test_node_entry_missing_key(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["nodes"] = [{"id": 0, "title": "x"}]
        bad = _write_doc(tmp_path, doc)
        with pytest.raises(SessionError, match="missing key 'type'"):
            load_session(bad)

    def test_edge_to_missing_node(self, tmp_path: Path) -> None:
        graph, nodes = build_real_graph()
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["edges"].append({"src": 999999, "dst": nodes["grid"].id, "port": "r"})
        bad = _write_doc(tmp_path, doc, "bad.pyv")
        with pytest.raises(SessionError, match="edge 999999 ->"):
            load_session(bad)

    def test_unknown_parameter_name(self, tmp_path: Path) -> None:
        graph = Graph()
        graph.add_node(PathSource())
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["nodes"][0]["params"]["bogus"] = 1
        bad = _write_doc(tmp_path, doc, "bad.pyv")
        with pytest.raises(SessionError, match="no parameter named 'bogus'"):
            load_session(bad)

    def test_ensure_plain_rejects_non_plain_data(self) -> None:
        with pytest.raises(SessionError, match="not plain session data"):
            session.ensure_plain({"fn": object()}, "session document")


# ---------------------------------------------------------------------------
# Extension handling
# ---------------------------------------------------------------------------


class TestExtension:
    def test_extension_appended(self, tmp_path: Path) -> None:
        target = save_session(Graph(), tmp_path / "sess")
        assert target.name == "sess.pyv"
        assert target.exists()

    def test_extension_kept(self, tmp_path: Path) -> None:
        target = save_session(Graph(), tmp_path / "sess.pyv")
        assert target.name == "sess.pyv"

    def test_foreign_suffix_gets_extension(self, tmp_path: Path) -> None:
        target = save_session(Graph(), tmp_path / "sess.yaml")
        assert target.name == "sess.yaml.pyv"


# ---------------------------------------------------------------------------
# Id-counter advance
# ---------------------------------------------------------------------------


class TestIdAdvance:
    def test_new_node_id_exceeds_loaded_ids(self, tmp_path: Path) -> None:
        graph = Graph()
        graph.add_node(PathSource())
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        big_id = 10**6
        doc["nodes"][0]["id"] = big_id
        bumped = _write_doc(tmp_path, doc, "bumped.pyv")
        loaded = load_session(bumped)
        assert big_id in loaded
        fresh = ArrayNode()
        assert fresh.id > big_id


# ---------------------------------------------------------------------------
# Plain-data purity
# ---------------------------------------------------------------------------


class TestPurity:
    def test_no_python_tags(self, tmp_path: Path) -> None:
        graph, nodes = build_real_graph()
        graph.active_camera_id = nodes["num"].id
        target = save_session(graph, tmp_path / "case")
        text = target.read_text(encoding="utf-8")
        assert "!!python" not in text
        assert "&" not in text  # no anchors
        # The safe loader reads the whole document back.
        doc = yaml.safe_load(text)
        assert doc["version"] == CURRENT_VERSION
        assert "control_edges" not in doc and "animation" not in doc
        assert [entry["id"] for entry in doc["nodes"]] == sorted(
            entry["id"] for entry in doc["nodes"]
        )

    def test_snapshot_entry_is_plain(self, tmp_path: Path) -> None:
        graph = Graph()
        node = SnapshotNode(Array(np.arange(3.0)))
        graph.add_node(node)
        target = save_session(graph, tmp_path / "snap")
        text = target.read_text(encoding="utf-8")
        assert "!!python" not in text
        doc = yaml.safe_load(text)
        (entry,) = doc["nodes"]
        assert entry["state"] == f"snap.data/node-{node.id}.npz"


# ---------------------------------------------------------------------------
# session_document / session_fingerprint (SessionController's unsaved-
# changes tracking, base/session.py factored out of save_session)
# ---------------------------------------------------------------------------


class TestSessionDocumentNoTarget:
    def test_omits_state_and_writes_no_sidecar(self) -> None:
        graph = Graph()
        node = SnapshotNode(Array(np.arange(3.0)))
        graph.add_node(node)
        doc = session.session_document(graph, None)
        (entry,) = doc["nodes"]
        assert "state" not in entry


class TestSessionFingerprint:
    def test_stable_across_two_calls(self) -> None:
        graph, _nodes = build_real_graph()
        assert session.session_fingerprint(graph) == session.session_fingerprint(graph)

    def test_changes_after_a_param_edit(self) -> None:
        graph, nodes = build_real_graph()
        before = session.session_fingerprint(graph)
        nodes["num"].params.set("value", 9.5)
        assert session.session_fingerprint(graph) != before

    def test_changes_after_a_node_move(self) -> None:
        graph, nodes = build_real_graph()
        before = session.session_fingerprint(graph)
        x, y = nodes["file"].position
        nodes["file"].position = (x + 1.0, y)
        assert session.session_fingerprint(graph) != before

    def test_changes_after_a_group_add(self) -> None:
        graph, nodes = build_real_graph()
        before = session.session_fingerprint(graph)
        graph.add_group("New Group", [nodes["file"].id])
        assert session.session_fingerprint(graph) != before


# ---------------------------------------------------------------------------
# graph_from_document (factored out of
# load_session for HistoryController's structural restore)
# ---------------------------------------------------------------------------


class TestExposedPersistence:
    """``exposed:`` (SCHEMA § parameter ports) round trip and
    strict-restore failure modes."""

    def test_round_trip_asserts_exposed_list_and_omission(
        self, tmp_path: Path
    ) -> None:
        graph = Graph()
        num = NumberNode()
        gen = StubGeneratorNode16()
        graph.add_node(num)
        graph.add_node(gen)
        graph.expose_port(gen.id, "n")
        graph.connect(num.id, gen.id, "n")

        other = NumberNode()
        graph.add_node(other)  # exposes nothing -- "exposed" key omitted

        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        (gen_entry,) = (e for e in doc["nodes"] if e["id"] == gen.id)
        assert gen_entry["exposed"] == ["n"]
        (other_entry,) = (e for e in doc["nodes"] if e["id"] == other.id)
        assert "exposed" not in other_entry

        loaded = load_session(target)
        assert loaded.node(gen.id).exposed_ports == ("n",)

    def test_unknown_exposed_port_is_session_error(self, tmp_path: Path) -> None:
        graph = Graph()
        graph.add_node(NumberNode())
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["nodes"][0]["exposed"] = ["bogus"]
        target.write_text(yaml.safe_dump(doc), encoding="utf-8")
        with pytest.raises(SessionError, match="unknown port 'bogus'"):
            load_session(target)

    def test_wrong_type_exposed_is_session_error(self, tmp_path: Path) -> None:
        graph = Graph()
        graph.add_node(NumberNode())
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["nodes"][0]["exposed"] = "value"
        target.write_text(yaml.safe_dump(doc), encoding="utf-8")
        with pytest.raises(SessionError, match="'exposed' must be a list"):
            load_session(target)

    def test_edge_into_unexposed_catalog_port_is_session_error(
        self, tmp_path: Path
    ) -> None:
        graph = Graph()
        num = NumberNode()
        gen = StubGeneratorNode16()
        graph.add_node(num)
        graph.add_node(gen)
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["edges"] = [{"src": num.id, "dst": gen.id, "port": "n"}]
        target.write_text(yaml.safe_dump(doc), encoding="utf-8")
        with pytest.raises(SessionError, match="is not added on node"):
            load_session(target)


class TestQuietPortPersistence:
    """A pinned quiet port rides the ``exposed`` key; a wire into an
    unpinned quiet port needs no key at all."""

    @staticmethod
    def _plot_graph():
        from _pva.base.nodes.leaves import PlotNode

        graph = Graph()
        colors = ManualArrayNode()
        plot = PlotNode()
        graph.add_node(colors)
        graph.add_node(plot)
        return graph, colors, plot

    def test_pinned_quiet_port_round_trips_through_exposed(
        self, tmp_path: Path
    ) -> None:
        graph, _, plot = self._plot_graph()
        graph.expose_port(plot.id, "colors")
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        (entry,) = (e for e in doc["nodes"] if e["id"] == plot.id)
        assert entry["exposed"] == ["colors"]
        loaded = load_session(target)
        assert loaded.node(plot.id).is_exposed("colors")
        assert loaded.visible_inputs(plot.id) == ("in", "colors")

    def test_unpinned_quiet_port_writes_no_exposed_key(self, tmp_path: Path) -> None:
        graph, _, plot = self._plot_graph()
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        (entry,) = (e for e in doc["nodes"] if e["id"] == plot.id)
        assert "exposed" not in entry

    def test_edge_into_an_unpinned_quiet_port_loads_without_exposed(
        self, tmp_path: Path
    ) -> None:
        graph, colors, plot = self._plot_graph()
        graph.connect(colors.id, plot.id, "colors")
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        (entry,) = (e for e in doc["nodes"] if e["id"] == plot.id)
        assert "exposed" not in entry
        loaded = load_session(target)
        assert not loaded.node(plot.id).is_exposed("colors")
        assert loaded.visible_inputs(plot.id) == ("in", "colors")  # wired

    def test_unknown_name_is_still_refused(self, tmp_path: Path) -> None:
        graph, _, plot = self._plot_graph()
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        (entry,) = (e for e in doc["nodes"] if e["id"] == plot.id)
        entry["exposed"] = ["in"]
        target.write_text(yaml.safe_dump(doc), encoding="utf-8")
        with pytest.raises(SessionError, match="unknown port 'in'"):
            load_session(target)


class TestGraphFromDocument:
    def test_round_trip_equals_load_session_for_every_stock_template(self) -> None:
        from _pva.base.project_templates import stock_project_templates

        paths = stock_project_templates().flat().values()
        assert paths  # the stock set is non-empty
        for path in paths:
            doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
            via_load = load_session(path)
            via_document = graph_from_document(doc, source=str(path))
            assert session.session_document(via_load, None) == session.session_document(
                via_document, None
            ), path

    def test_inline_state_key_is_honoured_ahead_of_a_disk_sidecar(self) -> None:
        payload = Array(np.arange(3.0))
        node = SnapshotNode(payload)
        graph = Graph()
        graph.add_node(node)
        states = {node.id: node.persistent_state()}
        doc = session_document(graph, None, states=states)
        (entry,) = doc["nodes"]
        assert entry["_state"] is payload
        assert "state" not in entry  # no on-disk sidecar was written

        restored = graph_from_document(doc, source="<undo>")
        restored_node = restored.node(node.id)
        assert isinstance(restored_node, SnapshotNode)
        assert restored_node.payload is payload  # by reference, not a copy

    def test_states_skips_ensure_plain_but_an_ordinary_call_still_runs_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``states=`` opts a document out of :func:`~_pva.base.session.
        ensure_plain` (a captured payload is not plain data) -- an
        ordinary call (no ``states``, :func:`save_session` /
        :func:`~_pva.base.session.session_fingerprint`'s own path)
        must still run it, unaffected."""
        graph = Graph()
        node = SnapshotNode(Array(np.arange(3.0)))
        graph.add_node(node)

        calls: list[str] = []
        original = session.ensure_plain

        def spy(value: object, where: str) -> None:
            calls.append(where)
            original(value, where)

        monkeypatch.setattr(session, "ensure_plain", spy)

        session_document(graph, None, states={node.id: node.persistent_state()})
        assert calls == []  # skipped: a live payload sits under "_state"

        session_document(graph, None)
        assert calls and calls[0] == "session document"  # ordinary: still enforced


# ---------------------------------------------------------------------------
# Viewport cameras
# ---------------------------------------------------------------------------


def _pose(x: float = 1.0) -> dict[str, object]:
    return {
        "position": [x, 2.0, 3.0],
        "focal": [0.0, 0.0, 0.0],
        "up": [0.0, 0.0, 1.0],
        "view_angle": 30.0,
        "parallel": False,
    }


def _viewport_graph() -> tuple[Graph, int, int, int]:
    """The real graph plus two Plotters; returns (graph, main, extra, num)."""
    from _pva.base.nodes.plotter import XYZPlotterNode

    graph, nodes = build_real_graph()
    main, extra = XYZPlotterNode(), XYZPlotterNode()
    graph.add_node(main)
    graph.add_node(extra)
    return graph, main.id, extra.id, nodes["num"].id


def _entry(plotter: object, **over: object) -> dict[str, object]:
    entry: dict[str, object] = {
        "plotter": plotter,
        "camera": _pose(),
        "view": "fov",
        "solar_north": False,
        "letterbox": 1.0,
    }
    entry.update(over)
    return entry


def _doc_with(graph: Graph, entries: object) -> dict[str, object]:
    doc = session_document(graph)
    doc["viewports"] = entries
    return doc


class TestViewportsRoundTrip:
    def test_writer_emits_empty_list_by_default(self, tmp_path: Path) -> None:
        graph, *_ = _viewport_graph()
        target = save_session(graph, tmp_path / "plain")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        assert doc["viewports"] == []
        keys = list(doc)
        assert keys.index("animations") < keys.index("viewports") < keys.index("camera")

    def test_writer_shape_sorted_and_canonical(self, tmp_path: Path) -> None:
        graph, main, extra, _ = _viewport_graph()
        vcs = [
            session.ViewportCamera(extra, _pose(2.0), "los", True, None),
            session.ViewportCamera(main, _pose(1.0), "fov", False, 1.5),
        ]
        target = save_session(graph, tmp_path / "vp", viewports=vcs)
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        assert [e["plotter"] for e in doc["viewports"]] == sorted([main, extra])
        first = doc["viewports"][0]
        assert list(first) == [
            "plotter",
            "camera",
            "view",
            "solar_north",
            "letterbox",
            "wheel",
        ]
        assert list(first["camera"]) == [
            "position",
            "focal",
            "up",
            "view_angle",
            "parallel",
        ]
        by_id = {e["plotter"]: e for e in doc["viewports"]}
        assert by_id[main] == {
            "plotter": main,
            "camera": _pose(1.0),
            "view": "fov",
            "solar_north": False,
            "letterbox": 1.5,
            "wheel": "dolly",
        }
        assert by_id[extra]["letterbox"] is None
        assert by_id[extra]["solar_north"] is True

    def test_writer_emits_wheel_dolly_by_default(self, tmp_path: Path) -> None:
        graph, main, *_ = _viewport_graph()
        vcs = [session.ViewportCamera(main, _pose(), "fov", False, None)]
        doc = yaml.safe_load(
            save_session(graph, tmp_path / "w", viewports=vcs).read_text(encoding="utf-8")
        )
        assert doc["viewports"][0]["wheel"] == "dolly"

    def test_round_trip_wheel_view_angle(self, tmp_path: Path) -> None:
        graph, main, *_ = _viewport_graph()
        vcs = [session.ViewportCamera(main, _pose(), "fov", False, None, wheel="view_angle")]
        target = save_session(graph, tmp_path / "wa", viewports=vcs)
        assert (
            yaml.safe_load(target.read_text(encoding="utf-8"))["viewports"][0]["wheel"]
            == "view_angle"
        )
        doc = session.read_session_document(target)
        loaded = graph_from_document(doc, source=target)
        assert session.viewports_from_document(doc, loaded, source=target)[0].wheel == "view_angle"

    def test_absent_wheel_reads_as_dolly(self) -> None:
        graph, main, *_ = _viewport_graph()
        got = session.viewports_from_document(_doc_with(graph, [_entry(main)]), graph)
        assert "wheel" not in _entry(main)
        assert got[0].wheel == "dolly"

    def test_round_trip_two_entries(self, tmp_path: Path) -> None:
        graph, main, extra, _ = _viewport_graph()
        vcs = [
            session.ViewportCamera(main, _pose(1.0), "fov", True, 1.25),
            session.ViewportCamera(extra, _pose(2.0), "explicit", False, None),
        ]
        target = save_session(graph, tmp_path / "rt", viewports=vcs)
        doc = session.read_session_document(target)
        loaded = graph_from_document(doc, source=target)
        got = session.viewports_from_document(doc, loaded, source=target)
        assert got == tuple(sorted(vcs, key=lambda v: v.plotter_id))
        assert isinstance(load_session(target), Graph)

    def test_missing_key_is_none(self) -> None:
        graph, *_ = _viewport_graph()
        doc = session_document(graph)
        del doc["viewports"]
        assert session.viewports_from_document(doc, graph) == ()

    def test_non_list_refused(self, tmp_path: Path) -> None:
        graph, *_ = _viewport_graph()
        doc = _doc_with(graph, {"a": 1})
        with pytest.raises(SessionError, match="'viewports' must be a list"):
            session.viewports_from_document(doc, graph)
        with pytest.raises(SessionError, match="'viewports' must be a list"):
            load_session(_write_doc(tmp_path, doc))

    def test_bad_entries_refused(self, tmp_path: Path) -> None:
        graph, main, extra, num = _viewport_graph()
        bad_pose = _pose()
        bad_pose["position"] = [1.0, 2.0]
        cases = [
            ([_entry(9999)], "unknown node"),
            ([_entry(num)], "not a Plotter"),
            ([_entry(main), _entry(main)], "duplicate"),
            ([_entry(main, view="sideways")], "'view' must be one of"),
            ([_entry(main, solar_north="yes")], "'solar_north' must be a bool"),
            ([_entry(main, letterbox=-1.0)], "'letterbox'"),
            ([_entry(main, letterbox=0)], "'letterbox'"),
            ([_entry(main, letterbox=float("nan"))], "'letterbox'"),
            ([_entry(main, letterbox="wide")], "'letterbox'"),
            ([_entry(main, wheel="zoom")], "'wheel' must be one of"),
            ([_entry(main, extra=1)], "must be a mapping with keys"),
            ([_entry(main, camera=bad_pose)], "camera 'position' must be a 3-list"),
            ([_entry(main, camera={"position": [0, 0, 0]})], "'camera' must be a mapping"),
            ([_entry("3")], "'plotter' must be a node id"),
            (["nope"], "must be a mapping"),
        ]
        for i, (entries, match) in enumerate(cases):
            doc = _doc_with(graph, entries)
            with pytest.raises(SessionError, match=match):
                session.viewports_from_document(doc, graph)
            with pytest.raises(SessionError, match=match):
                load_session(_write_doc(tmp_path, doc, f"bad{i}.pyv"))

    def test_fingerprint_ignores_viewports(self) -> None:
        graph, main, *_ = _viewport_graph()
        before = session.session_fingerprint(graph)
        # session_fingerprint takes no viewports: it is the same call either way
        assert before == session.session_fingerprint(graph)
        doc = session_document(
            graph, viewports=[session.ViewportCamera(main, _pose(), "fov", False, None)]
        )
        assert doc["viewports"]
        assert "viewports: []" in before

    def test_unknown_plotter_raises_at_save(self) -> None:
        graph, *_ = _viewport_graph()
        with pytest.raises(SessionError, match="unknown node"):
            session_document(
                graph, viewports=[session.ViewportCamera(9999, _pose(), "fov", False, None)]
            )

    def test_checked_pose_entry_prefix(self) -> None:
        from _pva.base.animation import checked_pose_entry

        with pytest.raises(SessionError, match="^where here: 'camera' must be"):
            checked_pose_entry({}, "where here")


class TestRemovedReaderParams:
    def test_saved_first_sequence_refused(self, tmp_path: Path) -> None:
        """``first_sequence`` was removed from the directory group (no
        session migration): a saved reader entry still carrying it
        refuses to load."""
        from _pva.base.nodes.readers import MASFileNode

        graph = Graph()
        graph.add_node(MASFileNode())
        target = save_session(graph, tmp_path / "case")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["nodes"][0]["params"]["first_sequence"] = 1
        stale = _write_doc(tmp_path, doc, "stale.pyv")

        with pytest.raises(SessionError, match="first_sequence"):
            load_session(stale)


class TestOpacityFunctionsEmbedding:
    @staticmethod
    def _plot_graph(value: str = "@ramp"):
        from _pva.base.nodes.leaves import PlotNode

        graph = Graph()
        plot = PlotNode()
        plot.params.set("opacity", value)
        graph.add_node(plot)
        return graph

    @staticmethod
    def _ramp(name: str = "ramp"):
        from _pva.base.opacity_functions import OpacityFunction

        return OpacityFunction(name, ((0.0, 0.0), (0.5, 0.9), (1.0, 1.0)), "smooth")

    def test_writer_embeds_referenced_functions_only(self) -> None:
        from _pva.base.opacity_functions import OpacityFunctions, set_library

        set_library(
            OpacityFunctions([self._ramp(), self._ramp("unused")], autosave=False)
        )
        doc = session_document(self._plot_graph())
        assert [e["name"] for e in doc["opacity_functions"]] == ["ramp"]
        assert doc["opacity_functions"][0]["interp"] == "smooth"

    def test_unresolvable_name_is_skipped(self) -> None:
        doc = session_document(self._plot_graph("@missing"))
        assert doc["opacity_functions"] == []

    def test_round_trip_registers_overlay_without_touching_disk(
        self, tmp_path: Path, pva_home: Path
    ) -> None:
        from _pva.base.opacity_functions import (
            OpacityFunctions,
            clear_overlay,
            opacity_functions_path,
            resolve,
            set_library,
        )

        set_library(OpacityFunctions([self._ramp()], autosave=False))
        target = save_session(self._plot_graph(), tmp_path / "scene")
        set_library(OpacityFunctions([], autosave=False))
        clear_overlay()
        assert resolve("ramp") is None
        load_session(target)
        assert resolve("ramp") == self._ramp()
        assert not opacity_functions_path().exists()

    def test_missing_key_is_tolerated(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc.pop("opacity_functions", None)
        assert load_session(_write_doc(tmp_path, doc)) is not None

    def test_bad_entry_is_refused(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["opacity_functions"] = [{"name": "x", "points": [[0, 0]], "interp": "linear"}]
        with pytest.raises(SessionError, match=r"opacity_functions\[0\]"):
            load_session(_write_doc(tmp_path, doc))

    def test_non_list_is_refused(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["opacity_functions"] = {"a": 1}
        with pytest.raises(SessionError, match="opacity_functions"):
            load_session(_write_doc(tmp_path, doc))

    def test_byte_stable_save_load_save(self, tmp_path: Path) -> None:
        from _pva.base.opacity_functions import OpacityFunctions, set_library

        set_library(OpacityFunctions([self._ramp()], autosave=False))
        first = save_session(self._plot_graph(), tmp_path / "a")
        second = save_session(load_session(first), tmp_path / "a2")
        assert first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8")

    def test_headless_style_load_resolves_without_a_library(
        self, tmp_path: Path
    ) -> None:
        from _pva.base.nodes.leaves import PlotNode
        from _pva.base.opacity_functions import (
            OpacityFunctions,
            clear_overlay,
            set_library,
        )
        from _pva.tests.test_leaves import grid

        set_library(OpacityFunctions([self._ramp()], autosave=False))
        target = save_session(self._plot_graph(), tmp_path / "scene")
        set_library(None)
        clear_overlay()
        graph = load_session(target)
        (plot,) = [n for n in graph.nodes() if isinstance(n, PlotNode)]
        spec = plot.evaluate({"in": grid(3, 4, 1)})
        assert spec.passthrough["opacity"].shape == (128,)


def test_reader_psi_data_utils_run_source_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from _pva.base import datafiles
    from _pva.base.nodes.readers import MASFileNode

    monkeypatch.setattr(
        datafiles,
        "registry_keys",
        lambda: ("run/cor/mhd/br002.h5", "run/cor/mhd/rho002.h5"),
    )
    datafiles.reset_catalog()
    try:
        graph = Graph()
        node = MASFileNode()
        graph.add_node(node)
        node.params.set("source", "psi-data-utils-run")
        node.params.set("dataset", "MAS corona")
        node.params.set("quantities", [{"name": "br"}, {"name": "rho"}])

        target = save_session(graph, tmp_path / "case")
        loaded = load_session(target)

        restored = loaded.node(node.id)
        assert restored.params["source"].value == "psi-data-utils-run"
        assert restored.params["dataset"].value == "MAS corona"
        assert [e["name"] for e in restored.params["quantities"].value] == [
            "br",
            "rho",
        ]
        assert restored.params["path"].is_blank
        assert restored.params["directory"].is_blank
        assert tuple(restored.params["quantities"].choices) == ("br", "rho")

        from _pva.base.templates import (
            instantiate_template,
            template_from_doc,
            template_from_graph,
            template_to_doc,
        )

        tmpl = template_from_graph(graph, [node.id], "Run")
        tmpl = template_from_doc(template_to_doc(tmpl))
        (fresh,), _edges, _groups = instantiate_template(tmpl)
        assert fresh.params["source"].value == "psi-data-utils-run"
        assert fresh.params["dataset"].value == "MAS corona"
        assert tuple(fresh.params["quantities"].choices) == ("br", "rho")
    finally:
        datafiles.reset_catalog()


class TestEdgeRoutePersistence:
    """An edge's optional ``route`` (angled-link break points): absent
    when unset, round-tripped when set, a malformed value names the edge."""

    @staticmethod
    def _graph():
        from _pva.base.nodes.leaves import CameraNode

        graph = Graph()
        array = ManualArrayNode()
        array.params.set("values", "1,2,3")
        camera = CameraNode()
        graph.add_node(array)
        graph.add_node(camera)
        graph.expose_port(camera.id, "pos")
        edge = graph.connect(array.id, camera.id, "pos")
        return graph, array, camera, edge

    def test_edge_without_route_loads_and_saves_without_one(
        self, tmp_path: Path
    ) -> None:
        graph, _a, _c, edge = self._graph()
        target = save_session(graph, tmp_path / "plain")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        assert "route" not in doc["edges"][0]
        loaded = load_session(target)
        (loaded_edge,) = loaded.data_edges()
        assert loaded.edge_route(loaded_edge) is None
        again = save_session(loaded, tmp_path / "again")
        assert "route" not in yaml.safe_load(again.read_text(encoding="utf-8"))["edges"][0]

    def test_route_round_trips_with_floats_preserved(self, tmp_path: Path) -> None:
        graph, _a, _c, edge = self._graph()
        graph.set_edge_route(edge, [(10.25, -3.5), (7.0, 1e-3)])
        target = save_session(graph, tmp_path / "routed")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        assert doc["edges"][0]["route"] == [[10.25, -3.5], [7.0, 1e-3]]
        loaded = load_session(target)
        (loaded_edge,) = loaded.data_edges()
        assert loaded.edge_route(loaded_edge) == ((10.25, -3.5), (7.0, 1e-3))
        again = save_session(loaded, tmp_path / "routed2")
        assert again.read_text(encoding="utf-8") == target.read_text(encoding="utf-8")

    @pytest.mark.parametrize(
        "bad", ["nope", [1.0, 2.0], [[1.0]], [[1.0, 2.0, 3.0]], [["a", 1.0]], [[True, 1.0]]]
    )
    def test_malformed_route_raises_naming_the_edge(
        self, tmp_path: Path, bad: object
    ) -> None:
        graph, array, camera, _edge = self._graph()
        target = save_session(graph, tmp_path / "bad")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["edges"][0]["route"] = bad
        target.write_text(yaml.safe_dump(doc), encoding="utf-8")
        with pytest.raises(SessionError, match=rf"edge {array.id} -> {camera.id}"):
            load_session(target)

    def test_non_finite_route_raises_naming_the_edge(self, tmp_path: Path) -> None:
        graph, array, camera, _edge = self._graph()
        target = save_session(graph, tmp_path / "inf")
        doc = yaml.safe_load(target.read_text(encoding="utf-8"))
        doc["edges"][0]["route"] = [[float("nan"), 1.0]]
        target.write_text(yaml.safe_dump(doc), encoding="utf-8")
        with pytest.raises(SessionError, match=rf"edge {array.id} -> {camera.id}"):
            load_session(target)


class TestColormapsEmbedding:
    @staticmethod
    def _graph(plot_value: str = "@ember", node_value: str | None = None):
        from _pva.base.nodes.functions.colors import ColormapNode
        from _pva.base.nodes.leaves import PlotNode

        graph = Graph()
        plot = PlotNode()
        plot.params.set("cmap", plot_value)
        graph.add_node(plot)
        if node_value is not None:
            node = ColormapNode()
            node.params.set("cmap", node_value)
            graph.add_node(node)
        return graph

    @staticmethod
    def _ember(name: str = "ember"):
        from _pva.base.custom_colormaps import CustomColormap

        return CustomColormap(
            name, ((0.0, "#000000"), (0.4, "#aa2200"), (1.0, "#ffcc00")), "perceptual"
        )

    def test_writer_embeds_referenced_maps_from_plot_and_colormap_nodes(self) -> None:
        from _pva.base.custom_colormaps import CustomColormaps, set_library

        set_library(
            CustomColormaps(
                [self._ember(), self._ember("other"), self._ember("unused")],
                autosave=False,
            )
        )
        doc = session_document(self._graph("@ember", "@other"))
        assert [e["name"] for e in doc["colormaps"]] == ["ember", "other"]
        assert doc["colormaps"][0]["interp"] == "perceptual"

    def test_unresolvable_name_is_skipped(self) -> None:
        doc = session_document(self._graph("@missing"))
        assert doc["colormaps"] == []

    def test_stock_names_are_not_embedded(self) -> None:
        assert session_document(self._graph("viridis"))["colormaps"] == []

    def test_round_trip_registers_overlay_without_touching_disk(
        self, tmp_path: Path, pva_home: Path
    ) -> None:
        from _pva.base.custom_colormaps import (
            CustomColormaps,
            clear_overlay,
            custom_colormaps_path,
            resolve,
            set_library,
        )

        set_library(CustomColormaps([self._ember()], autosave=False))
        target = save_session(self._graph(), tmp_path / "scene")
        set_library(CustomColormaps([], autosave=False))
        clear_overlay()
        assert resolve("ember") is None
        load_session(target)
        assert resolve("ember") == self._ember()
        assert not custom_colormaps_path().exists()

    def test_missing_key_is_tolerated(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc.pop("colormaps", None)
        assert load_session(_write_doc(tmp_path, doc)) is not None

    def test_bad_entry_is_refused(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["colormaps"] = [{"name": "x", "stops": [[0, "red"]], "interp": "linear"}]
        with pytest.raises(SessionError, match=r"colormaps\[0\]"):
            load_session(_write_doc(tmp_path, doc))

    def test_non_list_is_refused(self, tmp_path: Path) -> None:
        doc = _empty_doc()
        doc["colormaps"] = {"a": 1}
        with pytest.raises(SessionError, match="'colormaps' must be a list"):
            load_session(_write_doc(tmp_path, doc))

    def test_byte_stable_save_load_save(self, tmp_path: Path) -> None:
        from _pva.base.custom_colormaps import CustomColormaps, set_library

        set_library(CustomColormaps([self._ember()], autosave=False))
        first = save_session(self._graph(), tmp_path / "a")
        second = save_session(load_session(first), tmp_path / "a2")
        assert first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8")


def test_streamlines_legacy_source_port_and_params_load(tmp_path: Path) -> None:
    doc = _empty_doc()
    doc["nodes"] = [
        {
            "id": 0,
            "type": "Array",
            "title": "Array",
            "position": [0.0, 0.0],
            "params": {"values": "1.5, 1.0, 1.0"},
        },
        {
            "id": 1,
            "type": "Streamlines",
            "title": "Streamlines",
            "position": [200.0, 0.0],
            "exposed": ["source"],
            "params": {
                "source_center": [0.0, 0.0, 0.0],
                "source_radius": 2.0,
                "n_points": 50,
                "max_steps": 10,
            },
        },
    ]
    doc["edges"] = [{"src": 0, "dst": 1, "port": "source"}]
    graph = load_session(_write_doc(tmp_path, doc))
    node = graph.node(1)
    assert node.params["n"].value == 50
    assert node.params["max_steps"].value == 10
    assert [(e.src, e.dst, e.port) for e in graph.data_edges()] == [(0, 1, "lps")]
    assert "lps" in node.exposed_ports

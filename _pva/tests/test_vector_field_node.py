"""Tests for base/nodes/generators.py::VectorFieldNode."""

from __future__ import annotations

import pytest
from astropy import units as u

from _pva.base import EvaluationError, Graph, TopologyError
from _pva.base.engines.fileset import DirectorySpec, FileSetEngine
from _pva.base.engines.reader import ReaderEngine
from _pva.base.engines.vector_field import Member, VectorFieldEngine
from _pva.base.nodes import functions, generators, materializers  # noqa: F401 -- registry
from _pva.base.nodes.abc import Kind, kind_of
from _pva.base.nodes.generators import TracerNode, VectorFieldNode
from _pva.base.nodes.materializers import ReadNode
from _pva.base.registries import NODE_REGISTRY
from _pva.base.timeaxis import TimeSpec
from _pva.views.menus import menu_tree
from _pva.tests.helpers import ArraySource, all_actions, write_mas_file


class TestRegistrationAndMenu:
    def test_registered(self):
        spec = NODE_REGISTRY.get("Vector Field")
        assert spec.cls is VectorFieldNode
        assert spec.family == "generators"

    def test_menu_flattens_to_generators_vector_field(self):
        tree = menu_tree(NODE_REGISTRY)
        assert "Vector Field" in all_actions(tree["submenus"]["Generators"])
        # A single type at its menu_path flattens -- no "Vector Field"
        # submenu under Generators, just the one action.
        assert "Vector Field" not in tree["submenus"]["Generators"]["submenus"]


class TestPorts:
    def test_three_single_ports_with_docs(self):
        node = VectorFieldNode()
        assert list(node.inputs) == ["r", "t", "p"]
        for name in ("r", "t", "p"):
            port = node.inputs[name]
            assert not port.multi
            assert port.accepts(Kind("generator", "reader"))
            assert not port.accepts(Kind("generator", "tracer"))
            assert port.doc

    def test_zero_drive_ports(self):
        node = VectorFieldNode()
        assert not node.auto_param_ports

    def test_output_kind(self):
        assert VectorFieldNode().output_kind() == Kind("generator", "reader")

    def test_only_tolerance_param(self):
        node = VectorFieldNode()
        assert [p.name for p in node.params.declared] == ["tolerance"]


class TestRuleAcceptance:
    def test_check_connect_rejects_array_and_tracer(self):
        graph = Graph()
        source, vf = ArraySource(), VectorFieldNode()
        tracer = TracerNode()
        graph.add_node(source)
        graph.add_node(tracer)
        graph.add_node(vf)
        with pytest.raises(TopologyError, match="kind mismatch"):
            graph.check_connect(source.id, vf.id, "r")
        with pytest.raises(TopologyError, match="kind mismatch"):
            graph.check_connect(tracer.id, vf.id, "r")

    def test_second_edge_on_r_refused(self):
        graph = Graph()
        a, b, vf = VectorFieldNode(), VectorFieldNode(), VectorFieldNode()
        graph.add_node(a)
        graph.add_node(b)
        graph.add_node(vf)
        graph.connect(a.id, vf.id, "r")
        with pytest.raises(TopologyError, match="takes one handle"):
            graph.check_connect(b.id, vf.id, "r")

    def test_vector_field_to_read_accepted(self):
        graph = Graph()
        vf = VectorFieldNode()
        read = ReadNode()
        graph.add_node(vf)
        graph.add_node(read)
        # Legal: generator(reader) -> Read's 'reader' port.
        graph.check_connect(vf.id, read.id, "reader")

    def test_vector_field_to_log_rejected(self):
        graph = Graph()
        vf = VectorFieldNode()
        log = NODE_REGISTRY.get("Log").cls()
        graph.add_node(vf)
        graph.add_node(log)
        with pytest.raises(TopologyError):
            graph.check_connect(vf.id, log.id, "x")


class TestIdentity:
    def test_on_input_kinds_none_clears_members(self):
        node = VectorFieldNode()
        node._members = (object(), object(), object())  # type: ignore[assignment]
        node.on_input_kinds("r", None)
        assert node._members is None

    def test_tolerance_edit_dirties_identity(self):
        node = VectorFieldNode()
        assert not node.identity_dirty
        node.params.set("tolerance", 0.05)
        assert node.identity_dirty


@pytest.fixture()
def mas_file(tmp_path):
    """One real, name-parseable synthetic MAS file -- ``ReaderEngine``
    instances below override ``name=`` explicitly, so its own filename
    inference never runs; a single file backs several distinctly-named
    readers (:attr:`ReaderEngine.value_names` needs a real ``build()``,
    but never touches array data)."""
    path = tmp_path / "br002001.h5"
    write_mas_file(path)
    return path


def _mas_reader(mas_file, name: str = "br") -> ReaderEngine:
    # Every port's reader is deliberately the *same* MAS quantity
    # ("br") -- a different real quantity (e.g. "bt") remeshes to a
    # genuinely different grid size (module docstring's real-triplet
    # caveat), which these plumbing tests are not exercising; kept
    # distinct only where a test needs a fresh, distinguishable handle.
    return ReaderEngine(mas_file, mode="mas", model="mas", name=name)


def _inputs(mas_file) -> dict[str, object]:
    return {
        "r": _mas_reader(mas_file),
        "t": _mas_reader(mas_file),
        "p": _mas_reader(mas_file),
    }


class TestEvaluate:
    def test_evaluate_fails_naming_unwired_ports(self, mas_file):
        node = VectorFieldNode()
        with pytest.raises(EvaluationError, match=r"'t'.*'p'"):
            node.evaluate({"r": _mas_reader(mas_file, "br")})

    def test_evaluate_rejects_vector_field_payload(self, mas_file):
        node = VectorFieldNode()
        inner = VectorFieldEngine(
            Member(_mas_reader(mas_file, "br"), None),
            Member(_mas_reader(mas_file, "bt"), None),
            Member(_mas_reader(mas_file, "bp"), None),
        )
        inputs = _inputs(mas_file)
        inputs["r"] = inner
        with pytest.raises(EvaluationError, match="port 'r'"):
            node.evaluate(inputs)

    def test_evaluate_returns_engine(self, mas_file):
        node = VectorFieldNode()
        engine = node.evaluate(_inputs(mas_file))
        assert isinstance(engine, VectorFieldEngine)
        assert kind_of(engine) == Kind("generator", "reader")

    def test_same_handles_do_not_rebuild(self, mas_file):
        node = VectorFieldNode()
        inputs = _inputs(mas_file)
        node.evaluate(inputs)
        first = node.engine
        node.evaluate(inputs)
        assert node.engine is first

    def test_identity_dirty_on_member_change_and_tolerance_edit(self, mas_file):
        node = VectorFieldNode()
        node.evaluate(_inputs(mas_file))
        first = node.engine
        node.evaluate({**_inputs(mas_file), "r": _mas_reader(mas_file, "br")})
        assert node.engine is not first
        node.params.set("tolerance", 0.05)
        assert node.identity_dirty

    def test_stale_component_ignored_for_plain_reader(self, mas_file):
        """A plain reader payload never consumes ``Port.component`` --
        a stale value left over from a since-rewired fileset connection
        (never reset on disconnect, module docstring) must not stop
        evaluation."""
        node = VectorFieldNode()
        node.inputs["r"].component = "br"
        engine = node.evaluate(_inputs(mas_file))
        assert isinstance(engine, VectorFieldEngine)

    def test_fileset_component_forwarded(self, tmp_path):
        write_mas_file(tmp_path / "br000001.h5", scale=1.0)
        spec = DirectorySpec(
            directory=str(tmp_path),
            pattern="{var}{seq:06d}.h5",
            quantities=("br",),
            first_sequence=1,
            time=TimeSpec(
                t0="2024-01-01T00:00:00",
                scale="linear",
                dt=u.Quantity(1.0, "h"),
                ratio=1.0,
                deltas=(),
                table_path="",
                default_unit=u.h,
            ),
        )
        fs = FileSetEngine(
            spec,
            reader_factory=lambda file_ref, quantity: ReaderEngine(
                file_ref, mode="mas", model="mas", name=quantity
            ),
        )
        node = VectorFieldNode()
        node.inputs["r"].component = "br"
        member = node._resolve_member("r", fs)
        assert member.handle is fs
        assert member.component == "br"

"""Tests for base/groups.py -- the pure boundary-port derivation."""

from __future__ import annotations

import pytest

from _pva.base import Graph, ValidationError
from _pva.base.groups import Group, boundary_ports, check_group_port_sides, port_label
from _pva.base.nodes.abc import EventPort, FunctionNode, Kind, LeafNode, Port
from _pva.base.params import Parameter, ParameterSet, ParamKind


class Src(FunctionNode):
    __slots__ = ()

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs):
        return 1.0


class OneIn(FunctionNode):
    __slots__ = ()

    def declare_ports(self):
        return (Port("x", (Kind("primitive", "number"),)),)

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs):
        return inputs.get("x", 0.0)


class MultiIn(FunctionNode):
    __slots__ = ()

    def declare_ports(self):
        return (Port("x", (Kind("primitive", "number"),), multi=True),)

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs):
        return sum(inputs.get("x", []))


class Sink(LeafNode):
    __slots__ = ()

    def declare_ports(self):
        return (Port("in", (Kind("primitive", "number"),)),)

    def evaluate(self, inputs):
        return None


class EventedGen(FunctionNode):
    """Stand-in with one event port (mirrors the Plotter event-port
    boundary rule without depending on the real PlotterNode wiring)."""

    __slots__ = ()

    def declare_events(self):
        return (EventPort("fired", Kind("primitive", "number")),)

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs):
        return 1.0


class ParamDriven(FunctionNode):
    """A FLOAT param with no explicit port -- grows an auto drive port
    (SCHEMA § parameter ports)."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet([Parameter("n", ParamKind.FLOAT, 1.0)])

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs):
        return inputs.get("n", self.params["n"].value)


def _group(graph: Graph, *node_ids: int) -> Group:
    """A registered group over ``node_ids`` (``boundary_ports`` reads
    ``graph.all_members``, which needs the group actually stored)."""
    return graph.add_group("G", node_ids)


class TestBoundaryInputs:
    def test_unconnected_port_included(self):
        graph = Graph()
        node = OneIn()
        graph.add_node(node)
        group = _group(graph, node.id)
        result = boundary_ports(graph, group)
        assert result.inputs == ((node.id, "x"),)

    def test_internally_fed_port_excluded(self):
        graph = Graph()
        src, dst = Src(), OneIn()
        graph.add_node(src)
        graph.add_node(dst)
        graph.connect(src.id, dst.id, "x")
        group = _group(graph, src.id, dst.id)
        result = boundary_ports(graph, group)
        assert (dst.id, "x") not in result.inputs

    def test_externally_fed_port_included(self):
        graph = Graph()
        src, dst = Src(), OneIn()
        graph.add_node(src)
        graph.add_node(dst)
        graph.connect(src.id, dst.id, "x")
        group = _group(graph, dst.id)  # src is outside
        result = boundary_ports(graph, group)
        assert (dst.id, "x") in result.inputs

    def test_multi_port_fed_inside_and_outside_still_an_input(self):
        graph = Graph()
        inside_src, outside_src, dst = Src(), Src(), MultiIn()
        for n in (inside_src, outside_src, dst):
            graph.add_node(n)
        graph.connect(inside_src.id, dst.id, "x")
        graph.connect(outside_src.id, dst.id, "x")
        group = _group(graph, inside_src.id, dst.id)  # outside_src excluded
        result = boundary_ports(graph, group)
        assert (dst.id, "x") in result.inputs

    def test_unexposed_catalog_port_excluded(self):
        """An unexposed catalog port never bloats the boundary -- it
        is simply absent from ``node.inputs`` until the user presses
        ⊕ (SCHEMA § parameter ports)."""
        graph = Graph()
        node = ParamDriven()
        graph.add_node(node)
        group = _group(graph, node.id)
        result = boundary_ports(graph, group)
        assert (node.id, "n") not in result.inputs

    def test_exposed_unconnected_catalog_port_included(self):
        """Once exposed, an unconnected catalog port is an ordinary
        boundary input, like any other unconnected fixed port -- the
        user deliberately added it and may want to wire it from
        outside the group (SCHEMA § parameter ports)."""
        graph = Graph()
        node = ParamDriven()
        graph.add_node(node)
        graph.expose_port(node.id, "n")
        group = _group(graph, node.id)
        result = boundary_ports(graph, group)
        assert (node.id, "n") in result.inputs

    def test_internally_fed_drive_port_excluded(self):
        graph = Graph()
        src, dst = Src(), ParamDriven()
        graph.add_node(src)
        graph.add_node(dst)
        graph.expose_port(dst.id, "n")
        graph.connect(src.id, dst.id, "n")
        group = _group(graph, src.id, dst.id)
        result = boundary_ports(graph, group)
        assert (dst.id, "n") not in result.inputs

    def test_externally_fed_drive_port_included(self):
        graph = Graph()
        src, dst = Src(), ParamDriven()
        graph.add_node(src)
        graph.add_node(dst)
        graph.expose_port(dst.id, "n")
        graph.connect(src.id, dst.id, "n")
        group = _group(graph, dst.id)  # src is outside
        result = boundary_ports(graph, group)
        assert (dst.id, "n") in result.inputs


class QuietIn(FunctionNode):
    """A required port plus a quiet optional one."""

    __slots__ = ()

    def declare_ports(self):
        number = (Kind("primitive", "number"),)
        return (Port("x", number), Port("q", number, optional=True))

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs):
        return inputs.get("x", 0.0)


class TestQuietBoundary:
    def test_hidden_quiet_port_is_skipped(self):
        graph = Graph()
        node = QuietIn()
        graph.add_node(node)
        group = _group(graph, node.id)
        assert boundary_ports(graph, group).inputs == ((node.id, "x"),)

    def test_externally_connected_quiet_port_is_included(self):
        graph = Graph()
        src, dst = Src(), QuietIn()
        graph.add_node(src)
        graph.add_node(dst)
        graph.connect(src.id, dst.id, "q")
        group = _group(graph, dst.id)
        assert boundary_ports(graph, group).inputs == ((dst.id, "x"), (dst.id, "q"))

    def test_internally_connected_quiet_port_is_not_a_boundary_dot(self):
        graph = Graph()
        src, dst = Src(), QuietIn()
        graph.add_node(src)
        graph.add_node(dst)
        graph.connect(src.id, dst.id, "q")
        group = _group(graph, src.id, dst.id)
        assert boundary_ports(graph, group).inputs == ((dst.id, "x"),)

    def test_pinned_quiet_port_is_included(self):
        graph = Graph()
        node = QuietIn()
        graph.add_node(node)
        graph.expose_port(node.id, "q")
        group = _group(graph, node.id)
        assert boundary_ports(graph, group).inputs == ((node.id, "x"), (node.id, "q"))


class TestBoundaryOutputs:
    def test_leaf_member_included(self):
        graph = Graph()
        node = Src()
        graph.add_node(node)
        group = _group(graph, node.id)
        result = boundary_ports(graph, group)
        assert (node.id, None) in result.outputs

    def test_externally_consumed_member_included(self):
        graph = Graph()
        src, dst = Src(), Sink()
        graph.add_node(src)
        graph.add_node(dst)
        graph.connect(src.id, dst.id, "in")
        group = _group(graph, src.id)  # dst is outside
        result = boundary_ports(graph, group)
        assert (src.id, None) in result.outputs

    def test_only_internally_consumed_member_excluded(self):
        graph = Graph()
        src, dst = Src(), Sink()
        graph.add_node(src)
        graph.add_node(dst)
        graph.connect(src.id, dst.id, "in")
        group = _group(graph, src.id, dst.id)  # fully internal
        result = boundary_ports(graph, group)
        assert (src.id, None) not in result.outputs

    def test_member_with_no_output_kind_excluded(self):
        graph = Graph()
        node = Sink()
        graph.add_node(node)
        group = _group(graph, node.id)
        result = boundary_ports(graph, group)
        assert not any(mid == node.id and port is None for mid, port in result.outputs)


class TestEventBoundary:
    def test_event_port_only_when_consumed_outside(self):
        graph = Graph()
        gen, inside, outside = EventedGen(), Sink(), Sink()
        graph.add_node(gen)
        graph.add_node(inside)
        graph.add_node(outside)
        graph.connect(gen.id, inside.id, "in", src_port="fired")
        group = _group(graph, gen.id, inside.id)  # outside excluded
        result = boundary_ports(graph, group)
        assert (gen.id, "fired") not in result.outputs

        graph.connect(gen.id, outside.id, "in", src_port="fired")
        result = boundary_ports(graph, group)
        assert (gen.id, "fired") in result.outputs

    def test_unconnected_event_not_a_boundary_output(self):
        graph = Graph()
        gen = EventedGen()
        graph.add_node(gen)
        group = _group(graph, gen.id)
        result = boundary_ports(graph, group)
        assert (gen.id, "fired") not in result.outputs


class TestPortLabel:
    def test_label_format(self):
        assert port_label("MAS File", "file") == "MAS File · file"


class TestNestedBoundary:
    """``boundary_ports`` walks the *transitive* member set
    (``Graph.all_members``) -- an edge from a direct member of an outer
    group P into a nested child C is internal to P's card (both ends
    lie inside P's subtree) but a genuine boundary input for C's own
    card (C's subtree alone does not include the producer)."""

    def test_edge_from_outer_member_is_internal_to_p_but_boundary_for_c(self):
        graph = Graph()
        a, c = Src(), OneIn()
        graph.add_node(a)
        graph.add_node(c)
        graph.connect(a.id, c.id, "x")
        group_c = graph.add_group("C", [c.id])
        group_p = graph.add_group("P", [a.id], children=[group_c.id])

        c_result = boundary_ports(graph, group_c)
        assert (c.id, "x") in c_result.inputs

        p_result = boundary_ports(graph, group_p)
        assert (c.id, "x") not in p_result.inputs


class TestGroupPortSides:
    """A group's own collapsed-card boundary-port sides
    (``Group.input_side``/``output_side``, ``check_group_port_sides``)."""

    def test_group_sides_default_and_validate(self):
        group = Group(id=0, name="G", members=frozenset({1}))
        assert group.input_side == "left"
        assert group.output_side == "right"

        check_group_port_sides("top", "bottom")  # does not raise

        with pytest.raises(ValueError):
            check_group_port_sides("diagonal", "right")
        with pytest.raises(ValueError):
            check_group_port_sides("left", "diagonal")
        with pytest.raises(ValueError):
            Group(id=1, name="G", members=frozenset({1}), input_side="diagonal")

    def test_add_group_sides_stored_and_illegal_is_validation_error(self):
        graph = Graph()
        node = Src()
        graph.add_node(node)
        group = graph.add_group("G", [node.id], input_side="top", output_side="bottom")
        assert group.input_side == "top"
        assert group.output_side == "bottom"
        assert graph.group(group.id).input_side == "top"

        other = Src()
        graph.add_node(other)
        with pytest.raises(ValidationError):
            graph.add_group("H", [other.id], input_side="diagonal")

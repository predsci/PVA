"""Tests for ``base/arming.py``'s :func:`resolve_event_edge`:
the pure resolution rule behind the Plotter's plain ``events`` output
dot -- an explicit ``src_port`` passes through unchanged, a Plotter-like
source resolves to the target holder's own event name (or is refused
for anything else), and an ordinary data source resolves to ``None``.
"""

from __future__ import annotations

import pytest

from _pva.base import Graph
from _pva.base.arming import resolve_event_edge
from _pva.base.errors import TopologyError
from _pva.base.nodes.accumulator import AccumulatorNode
from _pva.base.nodes.holders import PickMeshHolder, PickPointHolder, TrackCameraHolder
from _pva.base.nodes.plotter import PlotterNode
from _pva.base.nodes.primitives import NumberNode
from _pva.base.nodes.readers import MASFileNode


def test_resolve_event_edge_explicit_src_port_passthrough():
    graph = Graph()
    plotter, holder = PlotterNode(), PickPointHolder()
    graph.add_node(plotter)
    graph.add_node(holder)
    # An explicit src_port is returned unchanged, with no further
    # lookups needed -- even onto a non-holder port.
    assert (
        resolve_event_edge(graph, plotter.id, holder.id, "event", "pick_point")
        == "pick_point"
    )


@pytest.mark.parametrize(
    "holder_cls, event_name",
    [
        (PickPointHolder, "pick_point"),
        (PickMeshHolder, "pick_mesh"),
        (TrackCameraHolder, "camera"),
    ],
)
def test_resolve_event_edge_plotter_to_each_holder_kind(holder_cls, event_name):
    graph = Graph()
    plotter, holder = PlotterNode(), holder_cls()
    graph.add_node(plotter)
    graph.add_node(holder)
    assert (
        resolve_event_edge(graph, plotter.id, holder.id, "event", None) == event_name
    )


def test_resolve_event_edge_plotter_to_non_holder_refused():
    graph = Graph()
    plotter, acc = PlotterNode(), AccumulatorNode()
    graph.add_node(plotter)
    graph.add_node(acc)
    with pytest.raises(TopologyError) as excinfo:
        resolve_event_edge(graph, plotter.id, acc.id, "x", None)
    message = str(excinfo.value)
    assert "Pick Point" in message
    assert "Pick Mesh" in message
    assert "Track Camera" in message


def test_resolve_event_edge_data_source_returns_none():
    graph = Graph()
    src, dst = NumberNode(), MASFileNode()
    graph.add_node(src)
    graph.add_node(dst)
    assert resolve_event_edge(graph, src.id, dst.id, "x", None) is None

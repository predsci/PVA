"""Tests for base/cancel.py and the evaluator's cooperative cancel."""

from __future__ import annotations

import pytest

from _pva.base import Graph
from _pva.base.cancel import check_cancelled, evaluation_scope
from _pva.base.errors import EvaluationCancelled
from _pva.base.nodes.abc import Kind, Port, PrimitiveNode
from _pva.base.params import ParameterSet


class _Slow(PrimitiveNode):
    """A source that polls the cancel seam while evaluating."""

    __slots__ = ("count",)

    def __init__(self, title: str | None = None) -> None:
        self.count = 0
        super().__init__(title)

    def declare_params(self) -> ParameterSet:
        return ParameterSet([])

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        self.count += 1
        check_cancelled()
        return 1.0


def test_check_outside_scope_is_noop():
    check_cancelled()


def test_none_scope_is_noop():
    with evaluation_scope(None):
        check_cancelled()


def test_check_inside_scope_raises_when_cancelled():
    with evaluation_scope(lambda: True):
        with pytest.raises(EvaluationCancelled):
            check_cancelled()
    check_cancelled()  # scope restored


def test_check_inside_scope_quiet_when_not_cancelled():
    with evaluation_scope(lambda: False):
        check_cancelled()


def test_graph_cancel_mid_node_leaves_node_dirty():
    graph = Graph()
    node = _Slow()
    graph.add_node(node)
    calls = []

    def cancel() -> bool:
        calls.append(1)
        return len(calls) > 1  # False at the between-node checkpoint

    result = graph.evaluate([node.id], cancel=cancel)
    assert result.canceled is True
    assert result.failed == {}
    assert result.evaluated == []
    assert node.dirty
    assert node.error is None


def test_graph_without_cancel_evaluates_normally():
    graph = Graph()
    node = _Slow()
    graph.add_node(node)
    result = graph.evaluate([node.id], cancel=lambda: False)
    assert result.canceled is False
    assert result.evaluated == [node.id]
    assert not node.dirty

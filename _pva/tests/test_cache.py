"""Tests for base/cache.py."""

from __future__ import annotations

import numpy as np
import pytest

from _pva.base.cache import should_cache
from _pva.base.errors import ValidationError
from _pva.base.nodes.abc import Kind, Node
from _pva.base.nodes.snapshot import SnapshotNode
from _pva.base.primitives import Array


class PolicyStub(Node):
    """A minimal concrete node whose cache policy is the test subject."""

    __slots__ = ()

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return 1


def _node(policy: str) -> PolicyStub:
    node = PolicyStub()
    node.cache_policy = policy
    return node


class TestAlwaysNever:
    def test_always_caches_regardless_of_triggers(self):
        node = _node("always")
        assert should_cache(node, fan_out=0, timing=None, threshold=0.1)
        assert should_cache(node, fan_out=1, timing=0.0, threshold=0.1)

    def test_never_refuses_regardless_of_triggers(self):
        node = _node("never")
        assert not should_cache(node, fan_out=5, timing=None, threshold=0.1)
        assert not should_cache(node, fan_out=1, timing=9.9, threshold=0.1)


class TestAuto:
    def test_no_trigger_no_cache(self):
        node = _node("auto")
        assert not should_cache(node, fan_out=0, timing=None, threshold=0.1)
        assert not should_cache(node, fan_out=1, timing=0.01, threshold=0.1)

    def test_fan_out_trigger(self):
        node = _node("auto")
        assert should_cache(node, fan_out=2, timing=None, threshold=0.1)
        assert should_cache(node, fan_out=7, timing=0.0, threshold=0.1)

    def test_timing_trigger_strictly_above_threshold(self):
        node = _node("auto")
        assert should_cache(node, fan_out=1, timing=0.2, threshold=0.1)
        assert not should_cache(node, fan_out=1, timing=0.1, threshold=0.1)

    def test_untimed_node_does_not_trip_the_cost_trigger(self):
        node = _node("auto")
        assert not should_cache(node, fan_out=1, timing=None, threshold=0.1)


class TestSnapshotNode:
    def test_snapshot_always_caches(self):
        node = SnapshotNode(Array(np.arange(3.0)))
        assert node.cache_policy == "always"
        assert should_cache(node, fan_out=0, timing=None, threshold=0.1)

    def test_snapshot_policy_is_pinned(self):
        node = SnapshotNode(Array(np.arange(3.0)))
        node.cache_policy = "always"  # a no-op re-pin is fine
        with pytest.raises(ValidationError):
            node.cache_policy = "auto"

    def test_snapshot_constructed_clean_and_cached(self):
        payload = Array(np.arange(3.0))
        node = SnapshotNode(payload)
        assert not node.dirty
        assert node.has_cache
        assert node.cached_payload is payload

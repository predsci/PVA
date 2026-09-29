"""Tests for base/nodes/snapshot.py: the SnapshotNode session-sidecar
hook and its ``save_payload`` / ``load_payload`` codec.

``SnapshotNode`` itself (cache pinning, no ports/params, payload-typed
``output_kind``) is already covered by ``test_nodes_abc.py``'s
``TestSnapshotNode``, and a full session-file round trip (with the
sidecar on disk) by ``test_session.py``.  This file focuses on the two
things neither covers: the ``persistent_state`` / ``from_state`` pair
directly (the generic session-sidecar hook contract, base A -- no
session file involved), and ``save_payload`` / ``load_payload`` for
every payload kind the codec supports, including its list form (an
Accumulator's entries) and its error paths.
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import Array, GridDataset, Number, StackDataset
from _pva.base.errors import SessionError
from _pva.base.nodes.snapshot import SnapshotNode, load_payload, save_payload


# ---------------------------------------------------------------------------
# Payload builders
# ---------------------------------------------------------------------------


def _array() -> Array:
    return Array(u.Quantity([1.0, 2.0, 3.0], u.km))


def _number() -> Number:
    return Number(u.Quantity(3.0, u.G))


def _grid() -> GridDataset:
    r = u.Quantity([1.0, 2.0], u.R_sun)
    t = u.Quantity([0.1, 0.2], u.rad)
    p = u.Quantity([0.0], u.rad)
    values = {"br": u.Quantity(np.ones((2, 2, 1)), u.G)}
    return GridDataset(r, t, p, values)


def _stack() -> StackDataset:
    r = u.Quantity([1.0, 2.0, 3.0], u.R_sun)
    t = u.Quantity([0.1, 0.2, 0.3], u.rad)
    p = u.Quantity([0.0, 0.1, 0.2], u.rad)
    return StackDataset(r, t, p, {"speed": u.Quantity([1.0, 2.0, 3.0], u.km / u.s)})


# ---------------------------------------------------------------------------
# SnapshotNode: the generic session-sidecar hook, without a session file
# ---------------------------------------------------------------------------


class TestPersistentStateHook:
    def test_persistent_state_is_the_payload(self):
        payload = _array()
        node = SnapshotNode(payload)
        assert node.persistent_state() is payload

    def test_from_state_reconstructs_the_node(self):
        payload = _grid()
        node = SnapshotNode.from_state(payload)
        assert isinstance(node, SnapshotNode)
        assert node.payload is payload
        assert node.evaluate({}) is payload

    def test_from_state_overrides_the_default_cls_pathway(self):
        # SnapshotNode's constructor requires the payload, so
        # from_state cannot use the default cls() + restore_state
        # pathway; it must construct directly from the saved state.
        payload = _number()
        node = SnapshotNode.from_state(payload)
        assert node.cache_policy == "always"
        assert node.dirty is False


# ---------------------------------------------------------------------------
# save_payload / load_payload: single-payload round trips
# ---------------------------------------------------------------------------


class TestSinglePayloadRoundTrip:
    def test_array_round_trip(self, tmp_path):
        payload = _array()
        path = save_payload(tmp_path / "array.npz", payload)
        out = load_payload(path)
        assert isinstance(out, Array)
        assert out.quantity.unit == payload.quantity.unit
        np.testing.assert_allclose(out.quantity.value, payload.quantity.value)

    def test_number_round_trip(self, tmp_path):
        payload = _number()
        path = save_payload(tmp_path / "number.npz", payload)
        out = load_payload(path)
        assert isinstance(out, Number)
        assert out.quantity == payload.quantity

    def test_grid_dataset_round_trip(self, tmp_path):
        payload = _grid()
        path = save_payload(tmp_path / "grid.npz", payload)
        out = load_payload(path)
        assert isinstance(out, GridDataset)
        np.testing.assert_allclose(out.r.value, payload.r.value)
        assert out.r.unit == payload.r.unit
        assert set(out.values) == set(payload.values)
        np.testing.assert_allclose(out.values["br"].value, payload.values["br"].value)

    def test_stack_dataset_round_trip(self, tmp_path):
        payload = _stack()
        path = save_payload(tmp_path / "stack.npz", payload)
        out = load_payload(path)
        assert isinstance(out, StackDataset)
        np.testing.assert_allclose(out.p.value, payload.p.value)
        np.testing.assert_allclose(
            out.values["speed"].value, payload.values["speed"].value
        )

    def test_snapshot_node_payload_survives_the_round_trip(self, tmp_path):
        node = SnapshotNode(_stack(), title="my snapshot")
        path = save_payload(tmp_path / "node.npz", node.persistent_state())
        restored = SnapshotNode.from_state(load_payload(path))
        np.testing.assert_allclose(restored.payload.r.value, node.payload.r.value)


# ---------------------------------------------------------------------------
# The stack time scale round trip (meta["time"], absent -> None)
# ---------------------------------------------------------------------------


class TestStackTimeRoundTrip:
    def test_time_scale_round_trips(self, tmp_path):
        payload = StackDataset(
            *(_stack().r, _stack().t, _stack().p),
            {"speed": u.Quantity([1.0, 2.0, 3.0], u.km / u.s)},
            time=u.Quantity([0.0, 1.0, 2.0], u.day),
        )
        path = save_payload(tmp_path / "stack_time.npz", payload)
        out = load_payload(path)
        assert isinstance(out, StackDataset)
        assert out.time is not None
        np.testing.assert_allclose(out.time.value, payload.time.value)
        assert out.time.unit == u.day

    def test_sidecar_without_time_restores_none(self, tmp_path):
        # A sidecar saved with no scale (any such payload)
        # round-trips with time=None -- no KeyError on the missing key.
        payload = _stack()
        assert payload.time is None
        path = save_payload(tmp_path / "no_time.npz", payload)
        out = load_payload(path)
        assert isinstance(out, StackDataset)
        assert out.time is None

    def test_grid_dataset_ignores_time_key(self, tmp_path):
        # GridDataset carries no time scale at all -- the codec must
        # never try to read/write a "time" meta entry for it.
        path = save_payload(tmp_path / "grid_time.npz", _grid())
        out = load_payload(path)
        assert isinstance(out, GridDataset)


# ---------------------------------------------------------------------------
# save_payload / load_payload: list form (an Accumulator's entries)
# ---------------------------------------------------------------------------


class TestListPayloadRoundTrip:
    def test_mixed_entry_list_round_trips(self, tmp_path):
        entries = [_array(), _number(), _grid(), _stack()]
        path = save_payload(tmp_path / "entries.npz", entries)
        out = load_payload(path)
        assert isinstance(out, list)
        assert [type(item) for item in out] == [type(item) for item in entries]
        np.testing.assert_allclose(out[0].quantity.value, entries[0].quantity.value)

    def test_empty_entry_list_round_trips(self, tmp_path):
        path = save_payload(tmp_path / "empty.npz", [])
        assert load_payload(path) == []


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------


class TestErrors:
    def test_unsupported_payload_type_raises_on_save(self, tmp_path):
        with pytest.raises(SessionError):
            save_payload(tmp_path / "bad.npz", object())

    def test_missing_file_raises_on_load(self, tmp_path):
        with pytest.raises(SessionError):
            load_payload(tmp_path / "does-not-exist.npz")

    def test_malformed_file_raises_on_load(self, tmp_path):
        target = tmp_path / "malformed.npz"
        np.savez(target, meta=np.array("not valid json"))
        with pytest.raises(SessionError):
            load_payload(target)

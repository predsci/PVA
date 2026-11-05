"""The ``primitive(audio)`` kind plumbing: ``kind_of``, adapters,
payload summary, table projection, and Snapshot persistence."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import Array
from _pva.base.adapters import admits, adapt_payload
from _pva.base.audio import AudioSignal
from _pva.base.nodes.abc import Kind, Port, kind_of
from _pva.base.nodes.snapshot import SnapshotNode, load_payload, save_payload
from _pva.base.tabular import LongTable, table_for
from _pva.models.payload import payload_summary

AUDIO = Kind("primitive", "audio")
ARRAY = Kind("primitive", "array")


def _mono() -> AudioSignal:
    return AudioSignal(np.linspace(-1, 1, 200), 100)


def _stereo() -> AudioSignal:
    return AudioSignal(np.stack([np.linspace(-1, 1, 50), np.zeros(50)], axis=1), 50)


def test_kind_of_audio() -> None:
    assert kind_of(_mono()) == AUDIO


def test_array_port_admits_audio() -> None:
    assert admits([ARRAY], AUDIO)
    assert not admits([AUDIO], ARRAY)


def test_adapt_payload_to_dimensionless_array() -> None:
    out = adapt_payload(Port("x", (ARRAY,)), _mono())
    assert isinstance(out, Array)
    assert out.quantity.unit == u.dimensionless_unscaled
    assert out.shape == (200,)


def test_audio_port_keeps_audio() -> None:
    sig = _mono()
    assert adapt_payload(Port("x", (AUDIO,)), sig) is sig


def test_summary_caption() -> None:
    s = payload_summary(_mono())
    assert s is not None
    assert s.kind == "audio"
    assert s.caption == "audio · mono · 2.00 s @ 100 Hz"
    assert s.shape == (200,)
    assert s.dtype == "float32"
    s2 = payload_summary(_stereo())
    assert "stereo" in s2.caption


def test_table_mono_columns() -> None:
    t = table_for(_mono())
    assert isinstance(t, LongTable)
    assert [c.name for c in t.columns] == ["index", "time", "sample"]
    assert t.columns[1].unit == "s"
    assert t.n_rows == 200


def test_table_stereo_columns() -> None:
    t = table_for(_stereo())
    assert [c.name for c in t.columns] == ["index", "time", "left", "right"]


@pytest.mark.parametrize("make", [_mono, _stereo])
def test_snapshot_round_trip(tmp_path, make) -> None:
    sig = make()
    path = save_payload(tmp_path / "audio.npz", sig)
    back = load_payload(path)
    assert isinstance(back, AudioSignal)
    assert back.sample_rate == sig.sample_rate
    np.testing.assert_array_equal(back.samples, sig.samples)


def test_snapshot_node_accepts_audio() -> None:
    node = SnapshotNode(_mono())
    assert node.output_kind() == AUDIO


def test_voiced_summary_and_table() -> None:
    sig = AudioSignal(np.ones((6, 100)) * 0.1, 100, voices=(6,))
    s = payload_summary(sig)
    assert s.caption == "audio · 6 voices · mono · 1.00 s @ 100 Hz"
    t = table_for(sig)
    assert [c.name for c in t.columns] == ["index", "time", "mix sample"]
    stereo = AudioSignal(np.ones((2, 50, 2)), 50, voices=(2,))
    assert [c.name for c in table_for(stereo).columns][2:] == ["mix left", "mix right"]

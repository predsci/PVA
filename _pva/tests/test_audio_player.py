"""Tests for the looping source and hot swap in ``views/audio_player.py``
(offscreen; no real audio sink is needed)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from PySide6.QtTest import QTest

from _pva.base.audio import AudioSignal
from _pva.views.audio_player import STOP_FADE_MS, AudioPlayer, LoopSource


def _pcm(n: int, ch: int = 1, offset: int = 0) -> np.ndarray:
    base = (np.arange(n, dtype=np.int16) + offset).reshape(n, 1)
    return np.repeat(base, ch, axis=1).astype(np.int16)


def _frames(data: bytes, ch: int = 1) -> np.ndarray:
    return np.frombuffer(data, dtype="<i2").reshape(-1, ch)


def _wait_until(condition, timeout_ms: int = 2000) -> bool:
    """Process events until ``condition()`` holds (a loaded test host can
    delay a short single-shot timer well past its interval)."""
    waited = 0
    while not condition():
        if waited >= timeout_ms:
            return False
        QTest.qWait(10)
        waited += 10
    return True


class TestLoopSource:
    def test_loop_serves_across_the_boundary(self, offscreen_qapp) -> None:
        src = LoopSource(_pcm(10), loop=True)
        first = _frames(src.readData(14))
        second = _frames(src.readData(14))
        assert first[:, 0].tolist() == list(range(7))
        assert second[:, 0].tolist() == [7, 8, 9, 0, 1, 2, 3]
        assert src.frames_played == 4

    def test_loop_read_larger_than_buffer(self, offscreen_qapp) -> None:
        src = LoopSource(_pcm(4), loop=True)
        out = _frames(src.readData(2 * 10))
        assert out[:, 0].tolist() == [0, 1, 2, 3, 0, 1, 2, 3, 0, 1]

    def test_frames_played_wraps(self, offscreen_qapp) -> None:
        src = LoopSource(_pcm(10), loop=True)
        src.readData(2 * 25)
        assert src.frames_played == 5

    def test_non_loop_serves_remainder_then_empty(self, offscreen_qapp) -> None:
        src = LoopSource(_pcm(6), loop=False)
        assert _frames(src.readData(2 * 4))[:, 0].tolist() == [0, 1, 2, 3]
        assert _frames(src.readData(2 * 10))[:, 0].tolist() == [4, 5]
        assert src.readData(2 * 10) == b""
        assert src.bytesAvailable() == 0

    def test_set_loop_false_mid_stream_ends_at_buffer_end(self, offscreen_qapp) -> None:
        src = LoopSource(_pcm(6), loop=True)
        src.readData(2 * 4)
        src.loop = False
        assert _frames(src.readData(2 * 10))[:, 0].tolist() == [4, 5]
        assert src.readData(2 * 10) == b""

    def test_stereo_frames_stay_whole(self, offscreen_qapp) -> None:
        src = LoopSource(_pcm(5, 2), loop=True)
        out = src.readData(7)  # 7 bytes: one whole 4-byte frame
        assert len(out) == 4

    def test_bridge_is_served_before_the_main_buffer(self, offscreen_qapp) -> None:
        src = LoopSource(_pcm(20), loop=True)
        src.readData(2 * 5)
        new = _pcm(20, offset=1000)
        src.replace(new, 4)
        assert src.bridge is not None and src.bridge.shape[0] == 4
        out = _frames(src.readData(2 * 8))[:, 0]
        assert out[0] == 5  # old[5], start of the ramp
        assert out[3] == 1008  # new[5 + 3], end of the ramp
        assert out[4:].tolist() == [1009, 1010, 1011, 1012]
        assert src.bridge is None

    def test_swap_continues_at_position_plus_bridge(self, offscreen_qapp) -> None:
        src = LoopSource(_pcm(20), loop=True)
        src.readData(2 * 17)
        src.replace(_pcm(12, offset=500), 6)
        assert src.position == (17 + 6) % 12
        assert src.pcm.shape[0] == 12


class TestLoopSourceEdges:
    def test_edge_ramps_every_pass(self, offscreen_qapp) -> None:
        src = LoopSource(_pcm(100, offset=1000), loop=True, edge_frames=10)
        out = _frames(src.readData(2 * 200))[:, 0]
        for base in (0, 100):
            for k in range(10):
                assert out[base + k] == round((1000 + k) * (k + 1) / 10)
            assert out[base + 10 : base + 90].tolist() == list(range(1010, 1090))
            for j in range(10):
                assert out[base + 90 + j] == round((1090 + j) * (10 - j) / 10)

    def test_edge_ramps_default_off(self, offscreen_qapp) -> None:
        src = LoopSource(_pcm(10, offset=1000), loop=True)
        assert _frames(src.readData(2 * 3))[:, 0].tolist() == [1000, 1001, 1002]
        assert src.edge_frames == 0

    def test_edge_ramps_leave_the_bridge_alone(self, offscreen_qapp) -> None:
        src = LoopSource(_pcm(40, offset=1000), loop=True, edge_frames=10)
        src.readData(2 * 20)
        src.replace(_pcm(40, offset=3000), 4)
        bridge = src.bridge.copy()
        out = _frames(src.readData(2 * 4))[:, 0]
        assert out.tolist() == bridge[:, 0].tolist()

    def test_fade_out_ramps_then_ends(self, offscreen_qapp) -> None:
        src = LoopSource(_pcm(20, offset=1000), loop=True)
        src.readData(2 * 5)
        src.fade_out(4)
        assert src.bytesAvailable() == 4 * 2
        out = _frames(src.readData(2 * 10))[:, 0]
        assert out.tolist() == [
            round(1005 * 0.75), round(1006 * 0.5), round(1007 * 0.25), 0,
        ]
        assert src.bytesAvailable() == 0
        assert src.readData(2 * 10) == b""

    def test_fade_out_on_a_non_looping_source_reports_what_remains(
        self, offscreen_qapp
    ) -> None:
        src = LoopSource(_pcm(10, offset=1000), loop=False)
        src.readData(2 * 8)
        src.fade_out(5)
        assert src.bytesAvailable() == 2 * 2
        assert _frames(src.readData(2 * 10)).shape[0] == 2
        assert src.bytesAvailable() == 0
        assert src.readData(2 * 10) == b""

    def test_fade_out_crosses_a_bridge(self, offscreen_qapp) -> None:
        src = LoopSource(_pcm(20, offset=1000), loop=True)
        src.readData(2 * 5)
        src.replace(_pcm(20, offset=3000), 3)
        bridge = src.bridge.copy()[:, 0].astype(float)
        src.fade_out(5)
        out = _frames(src.readData(2 * 10))[:, 0]
        assert out.shape == (5,)
        ramp = np.array([4, 3, 2, 1, 0]) / 5.0
        raw = np.concatenate([bridge, [3000 + 8, 3000 + 9]])
        assert out.tolist() == np.round(raw * ramp).astype(int).tolist()
        assert out[-1] == 0


class _FakeSink:
    def __init__(self, *args) -> None:
        self.stops = 0
        self.stateChanged = SimpleNamespace(
            connect=lambda slot: None, disconnect=lambda slot: None
        )

    def start(self, source) -> None:
        pass

    def stop(self) -> None:
        self.stops += 1

    def deleteLater(self) -> None:
        pass


def _fake_mm() -> SimpleNamespace:
    device = SimpleNamespace(isNull=lambda: False, isFormatSupported=lambda f: True)
    return SimpleNamespace(
        QMediaDevices=SimpleNamespace(defaultAudioOutput=lambda: device),
        QAudioSink=_FakeSink,
    )


class _Fmt:
    SampleFormat = SimpleNamespace(Int16=0)

    def setSampleRate(self, rate) -> None:
        pass

    def setChannelCount(self, channels) -> None:
        pass

    def setSampleFormat(self, fmt) -> None:
        pass


def _faked_player() -> AudioPlayer:
    player = AudioPlayer()
    mm = _fake_mm()
    mm.QAudioFormat = _Fmt
    player._mm = mm
    player.load(AudioSignal(np.zeros(800), 8000))
    return player


class TestAudioPlayerStop:
    def test_stop_is_immediate_for_the_caller_and_fades_the_sink(
        self, offscreen_qapp, monkeypatch
    ) -> None:
        player = _faked_player()
        states: list[bool] = []
        player.stateChanged.connect(states.append)
        assert player.play()
        sink, source = player._sink, player._source
        fades: list[int] = []
        closes: list[int] = []
        real_fade, real_close = source.fade_out, source.close
        monkeypatch.setattr(source, "fade_out", lambda n: (fades.append(n), real_fade(n)))
        monkeypatch.setattr(source, "close", lambda: (closes.append(1), real_close()))
        states.clear()
        player.stop()
        assert not player.playing
        assert states == [False]
        assert fades == [round(STOP_FADE_MS * 8000 / 1000)]
        assert sink.stops == 0
        assert _wait_until(lambda: sink.stops == 1)
        assert closes == [1]
        assert not player._retiring

    def test_play_after_stop_starts_a_new_sink(self, offscreen_qapp) -> None:
        player = _faked_player()
        assert player.play()
        first = player._sink
        player.stop()
        assert player.play()
        second = player._sink
        assert second is not first
        assert first.stops == 0 and second.stops == 0
        assert _wait_until(lambda: first.stops == 1)
        assert second.stops == 0
        player.stop()
        assert _wait_until(lambda: second.stops == 1)

    def test_play_passes_edge_frames(self, offscreen_qapp) -> None:
        player = _faked_player()
        assert player.play()
        assert player._source.edge_frames == round(5 * 8000 / 1000)
        sink = player._sink
        player.stop()
        assert _wait_until(lambda: sink.stops == 1)


class TestAudioPlayerSwap:
    def _signal(self, rate: int = 8000, channels: int = 1) -> AudioSignal:
        shape = (100,) if channels == 1 else (100, 2)
        return AudioSignal(np.zeros(shape), rate)

    def test_swap_while_idle_loads(self, offscreen_qapp) -> None:
        player = AudioPlayer()
        sig = self._signal()
        assert player.swap(sig) is True
        assert player.signal is sig
        assert not player.playing

    def test_format_change_restarts(self, offscreen_qapp, monkeypatch) -> None:
        player = AudioPlayer()
        player.load(self._signal())
        player._playing = True
        player._source = LoopSource(_pcm(100), loop=True)
        calls: list[str] = []
        monkeypatch.setattr(player, "load", lambda s: calls.append("load"))
        monkeypatch.setattr(player, "play", lambda: calls.append("play") or True)
        assert player.swap(self._signal(rate=16000)) is True
        assert calls == ["load", "play"]

    def test_same_format_swaps_in_place(self, offscreen_qapp, monkeypatch) -> None:
        player = AudioPlayer()
        player.load(self._signal())
        player._playing = True
        player._source = LoopSource(_pcm(100), loop=True)
        calls: list[str] = []
        monkeypatch.setattr(player, "load", lambda s: calls.append("load"))
        monkeypatch.setattr(player, "play", lambda: calls.append("play") or True)
        new = AudioSignal(np.ones(100) * 0.5, 8000)
        assert player.swap(new) is True
        assert calls == []
        assert player.signal is new
        assert player._source.bridge is not None
        player._playing = False

    def test_set_loop_reaches_the_source(self, offscreen_qapp) -> None:
        player = AudioPlayer()
        player._source = LoopSource(_pcm(10), loop=False)
        player.set_loop(True)
        assert player.loop and player._source.loop
        player.set_loop(False)
        assert not player._source.loop


class TestVoicedLoad:
    def test_load_plays_the_mixdown(self, offscreen_qapp) -> None:
        player = AudioPlayer()
        stereo = AudioSignal(np.full((3, 100, 2), 0.1), 8000, voices=(3,))
        player.load(stereo)
        assert player.signal.voices == ()
        assert player.signal.channels == 2
        assert player._pcm.shape == (100, 2)
        mono = AudioSignal(np.full((2, 100), 0.1), 8000, voices=(2,))
        player.load(mono)
        assert player._pcm.shape == (100, 1)
        player.swap(stereo)
        assert player.signal.voices == ()

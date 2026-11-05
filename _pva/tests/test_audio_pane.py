"""Tests for ``views/audio_pane.py`` and ``views/audio_player.py``
(offscreen; a stub player stands in for the real audio sink)."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QObject, Signal

from _pva.base import Graph
from _pva.base.audio import AudioSignal
from _pva.base.nodes.snapshot import SnapshotNode
from _pva.base.nodes.sonification import AudifyNode, SpeakerNode
from _pva.models.graph import GraphModel
from _pva.views import audio_player
from _pva.views.audio_pane import AudioPane, WaveformWidget
from _pva.views.audio_player import AudioPlayer


class StubPlayer(QObject):
    positionChanged = Signal(float)
    stateChanged = Signal(bool)
    finished = Signal()

    def __init__(self, available: bool = True) -> None:
        super().__init__()
        self.available = available
        self.unavailable_reason = "" if available else "no sink"
        self.loaded: AudioSignal | None = None
        self.played = 0
        self.stopped = 0
        self.loop = False
        self.looped: list[bool] = []
        self.swapped: list[AudioSignal] = []
        self.running = False

    def load(self, signal) -> None:
        self.loaded = signal

    def play(self) -> bool:
        self.played += 1
        self.running = True
        self.stateChanged.emit(True)
        return True

    def stop(self) -> None:
        self.stopped += 1
        if self.running:
            self.running = False
            self.stateChanged.emit(False)

    def set_loop(self, flag: bool) -> None:
        self.loop = bool(flag)
        self.looped.append(self.loop)

    def swap(self, signal) -> bool:
        self.swapped.append(signal)
        return True


def _tone(n: int = 400) -> AudioSignal:
    return AudioSignal(np.sin(np.linspace(0, 20, n)), 8000)


def _speaker(graph: Graph, payload=None, cached: bool = True) -> SpeakerNode:
    """A Speaker fed by an audio Snapshot; its own cache holds ``payload``
    (the Snapshot's sound by default) unless ``cached`` is False."""
    snap = SnapshotNode(payload if payload is not None else _tone())
    speaker = SpeakerNode()
    graph.add_node(snap)
    graph.add_node(speaker)
    graph.connect(snap.id, speaker.id, "x")
    if cached:
        speaker.store_cache(snap.cached_payload)
    return speaker


class Hooks:
    def __init__(self) -> None:
        self.evaluated: list[int] = []
        self.logs: list[tuple[str, str, bool]] = []

    def evaluate(self, node_id: int) -> None:
        self.evaluated.append(node_id)

    def log(self, source: str, message: str, ok: bool) -> None:
        self.logs.append((source, message, ok))


def _pane(graph: Graph, player=None, hooks: Hooks | None = None):
    hooks = hooks or Hooks()
    pane = AudioPane(
        GraphModel(graph),
        evaluate_now=hooks.evaluate,
        log=hooks.log,
        player=player if player is not None else StubPlayer(),
    )
    return pane, hooks


class TestNodeList:
    def test_lists_only_speakers(self, offscreen_qapp) -> None:
        graph = Graph()
        audify = AudifyNode()
        graph.add_node(audify)
        graph.add_node(SnapshotNode(_tone()))
        a, b = _speaker(graph), _speaker(graph)
        pane, _ = _pane(graph)
        assert pane.node_ids() == [a.id, b.id]
        assert audify.id not in pane.node_ids()

    def test_follows_selection(self, offscreen_qapp) -> None:
        graph = Graph()
        a, b = _speaker(graph), _speaker(graph, _tone(200))
        pane, _ = _pane(graph)
        pane._graph_model.selectionChanged.emit((b.id,))
        assert pane.current_node_id() == b.id
        pane._graph_model.selectionChanged.emit((a.id,))
        assert pane.current_node_id() == a.id


class TestWaveform:
    @pytest.mark.parametrize(
        "shape, voices",
        [((400,), ()), ((400, 2), ()), ((3, 400), (3,)), ((2, 400, 2), (2,))],
    )
    def test_paints_a_signal(self, offscreen_qapp, shape, voices) -> None:
        w = WaveformWidget()
        w.resize(300, 100)
        w.set_signal(
            AudioSignal(np.random.default_rng(1).uniform(-1, 1, shape), 8000, voices=voices)
        )
        w.set_playhead(0.5)
        assert not w.grab().isNull()
        w.set_stale(True)
        assert not w.grab().isNull()

    def test_paints_empty(self, offscreen_qapp) -> None:
        w = WaveformWidget()
        w.resize(200, 80)
        assert not w.grab().isNull()

    def test_envelope_bounds(self) -> None:
        lo, hi = WaveformWidget.envelope(np.array([0.0, 1.0, -1.0, 0.5]), 2)
        assert lo.tolist() == [0.0, -1.0]
        assert hi.tolist() == [1.0, 0.5]

    def test_envelope_short_signal(self) -> None:
        lo, hi = WaveformWidget.envelope(np.array([0.2, 0.4]), 100)
        assert lo.shape == (2,)


class TestPlay:
    def test_cached_payload_plays(self, offscreen_qapp) -> None:
        graph = Graph()
        speaker = _speaker(graph)
        player = StubPlayer()
        pane, hooks = _pane(graph, player)
        pane.play()
        assert player.played == 1
        assert hooks.evaluated == []
        assert player.loaded is speaker.cached_payload

    def test_no_payload_requests_one_evaluation(self, offscreen_qapp) -> None:
        graph = Graph()
        speaker = _speaker(graph, cached=False)
        player = StubPlayer()
        pane, hooks = _pane(graph, player)
        pane.play()
        assert hooks.evaluated == [speaker.id]
        assert player.played == 0

    def test_stale_speaker_reevaluates_instead_of_playing(self, offscreen_qapp) -> None:
        graph = Graph()
        speaker = _speaker(graph)
        player = StubPlayer()
        pane, hooks = _pane(graph, player)
        assert pane._payload is not None
        speaker.mark_dirty()
        pane._graph_model.nodeDirtied.emit(speaker.id)
        pane.play()
        assert hooks.evaluated == [speaker.id]
        assert player.played == 0

    def test_pass_completion_starts_pending_play(self, offscreen_qapp) -> None:
        from _pva.base.graph import PassResult

        graph = Graph()
        speaker = _speaker(graph, cached=False)
        player = StubPlayer()
        pane, _ = _pane(graph, player)
        pane.play()
        speaker.store_cache(_tone())
        pane.pass_completed(PassResult(evaluated=(speaker.id,)), (speaker.id,))
        assert player.played == 1

    def test_failed_pass_logs_and_does_not_play(self, offscreen_qapp) -> None:
        from _pva.base.graph import PassResult

        graph = Graph()
        speaker = _speaker(graph, cached=False)
        player = StubPlayer()
        pane, hooks = _pane(graph, player)
        pane.play()
        pane.pass_completed(PassResult(failed={speaker.id: "boom"}), (speaker.id,))
        assert player.played == 0
        assert any("boom" in m and not ok for _s, m, ok in hooks.logs)

    def test_dirtying_the_speaker_stops_playback(self, offscreen_qapp) -> None:
        graph = Graph()
        speaker = _speaker(graph)
        player = StubPlayer()
        pane, _ = _pane(graph, player)
        before = player.stopped
        pane._graph_model.nodeDirtied.emit(speaker.id)
        assert player.stopped > before


class TestUnavailable:
    def test_missing_multimedia_disables_play(self, offscreen_qapp, monkeypatch) -> None:
        def boom():
            raise ImportError("no QtMultimedia")

        monkeypatch.setattr(audio_player, "_import_multimedia", boom)
        player = AudioPlayer()
        assert not player.available
        assert "no QtMultimedia" in player.unavailable_reason
        assert player.play() is False

        graph = Graph()
        _speaker(graph)
        pane, hooks = _pane(graph, player)
        assert not pane.play_button.isEnabled()
        assert "no QtMultimedia" in pane.play_button.toolTip()
        pane.play()  # a no-op: nothing is requested
        assert hooks.evaluated == []
        assert sum(1 for s, _m, ok in hooks.logs if s == "audio" and not ok) == 1

    def test_stub_unavailable_path(self, offscreen_qapp) -> None:
        graph = Graph()
        _speaker(graph)
        pane, _ = _pane(graph, StubPlayer(available=False))
        assert not pane.play_button.isEnabled()


class TestLoop:
    def _looping(self, offscreen_qapp):
        from _pva.base.graph import PassResult

        graph = Graph()
        node = _speaker(graph)
        player = StubPlayer()
        pane, hooks = _pane(graph, player)
        pane.loop_switch.setChecked(True)
        pane.play()
        assert player.played == 1
        return graph, node, player, pane, hooks, PassResult

    def test_toggle_calls_set_loop(self, offscreen_qapp) -> None:
        graph = Graph()
        _speaker(graph)
        player = StubPlayer()
        pane, _ = _pane(graph, player)
        assert not pane.loop
        pane.loop_switch.setChecked(True)
        assert pane.loop and player.looped == [True]
        pane.loop_switch.setChecked(False)
        assert player.looped == [True, False]

    def test_dirtied_while_looping_marks_stale_without_stopping(
        self, offscreen_qapp
    ) -> None:
        _g, node, player, pane, hooks, _r = self._looping(offscreen_qapp)
        stopped = player.stopped
        node.mark_dirty()
        pane._graph_model.nodeDirtied.emit(node.id)
        assert hooks.evaluated == []
        assert player.stopped == stopped
        assert pane.waveform._stale

    def test_pass_completed_swaps_fresh_payload(self, offscreen_qapp) -> None:
        _g, node, player, pane, _hooks, PassResult = self._looping(offscreen_qapp)
        node.mark_dirty()
        pane._graph_model.nodeDirtied.emit(node.id)
        fresh = _tone(300)
        node.store_cache(fresh)
        stopped, played = player.stopped, player.played
        loaded = player.loaded
        pane.pass_completed(PassResult(evaluated=(node.id,)), (node.id,))
        assert player.swapped == [fresh]
        assert player.stopped == stopped
        assert player.played == played
        assert player.loaded is loaded
        assert not pane.waveform._stale
        assert pane._payload is fresh

    def test_failed_pass_keeps_playing(self, offscreen_qapp) -> None:
        _g, node, player, pane, hooks, PassResult = self._looping(offscreen_qapp)
        node.mark_dirty()
        pane._graph_model.nodeDirtied.emit(node.id)
        stopped = player.stopped
        pane.pass_completed(PassResult(failed={node.id: "boom"}), (node.id,))
        assert player.stopped == stopped
        assert player.swapped == []
        assert pane.waveform._stale
        assert any("boom" in m and not ok for _s, m, ok in hooks.logs)

    def test_dirtied_without_loop_stops(self, offscreen_qapp) -> None:
        graph = Graph()
        snap = _speaker(graph)
        player = StubPlayer()
        pane, hooks = _pane(graph, player)
        pane.play()
        before = player.stopped
        pane._graph_model.nodeDirtied.emit(snap.id)
        assert player.stopped > before
        assert hooks.evaluated == []

    def test_node_switch_while_looping_stops(self, offscreen_qapp) -> None:
        graph = Graph()
        a, b = _speaker(graph), _speaker(graph, _tone(200))
        player = StubPlayer()
        pane, _ = _pane(graph, player)
        pane.loop_switch.setChecked(True)
        pane.play()
        before = player.stopped
        pane._graph_model.selectionChanged.emit((b.id,))
        assert player.stopped > before
        assert pane.loop


class TestVoicedCaption:
    def test_caption_mentions_voices_and_mixdown(self, offscreen_qapp) -> None:
        pane, _ = _pane(Graph())
        pane._payload = AudioSignal(np.ones((3, 400)) * 0.1, 8000, voices=(3,))
        pane._show_payload()
        text = pane.caption.text()
        assert "3 voices" in text and "mixed down" in text
        assert "voices" not in _caption_of(pane, AudioSignal(np.ones(400), 8000))


def _caption_of(pane, signal) -> str:
    pane._payload = signal
    pane._show_payload()
    return pane.caption.text()

"""The Audio pane: pick a Speaker, see its waveform, and play it.

:class:`AudioPane` lists the graph's Speaker nodes, follows the canvas
selection among them, draws the Speaker's cached
:class:`~_pva.base.audio.AudioSignal` in a :class:`WaveformWidget`, and
plays it through :class:`~_pva.views.audio_player.AudioPlayer`.  An
active Speaker is a demand root, so the automatic pass re-evaluates it
whenever anything upstream changes.  Pressing Play on a Speaker whose
payload is not retained evaluates it once, then plays when the pass
lands (:meth:`AudioPane.pass_completed`).

Playback stops when the playing Speaker is dirtied, removed, or
re-evaluated, and when another Speaker is chosen -- except in Loop mode,
where the sound repeats and a dirtied Speaker keeps playing until the
next pass lands (:meth:`AudioPane.pass_completed` swaps the new sound in
with a short crossfade, never stopping), so turning a parameter retunes
the loop live.  The pane never requests an evaluation on a dirtied node.
When QtMultimedia or an output device is missing, Play is disabled with
the reason as its tooltip and one Terminal line.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from superqt import QToggleSwitch

from ..base.audio import AudioSignal
from ..base.graph import PassResult
from ..base.nodes.sonification import SpeakerNode
from ..models.graph import GraphModel
from .audio_player import AudioPlayer
from .style import CHROME, apply_pane_margins, compact_combo

__all__ = ["AudioPane", "WaveformWidget"]


def _clock(seconds: float) -> str:
    return f"{seconds:.2f}"


class WaveformWidget(QWidget):
    """A min/max envelope of an :class:`AudioSignal`, one lane per
    channel, with a playhead line.  Draws "not evaluated" while no
    payload is set and dims the envelope while the payload is stale."""

    _MIN_HEIGHT = 80

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._signal: AudioSignal | None = None
        self._stale = False
        self._playhead: float | None = None
        self.setMinimumHeight(self._MIN_HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_signal(self, signal: AudioSignal | None) -> None:
        """Show ``signal``; a voiced one is drawn as its mixdown."""
        self._signal = None if signal is None else signal.mixdown()
        self.update()

    def set_stale(self, stale: bool) -> None:
        self._stale = bool(stale)
        self.update()

    def set_playhead(self, fraction: float | None) -> None:
        """The playhead as a 0..1 fraction of the signal (``None`` hides it)."""
        self._playhead = None if fraction is None else max(0.0, min(1.0, fraction))
        self.update()

    @staticmethod
    def envelope(samples: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
        """Per-pixel-column ``(min, max)`` of a mono channel over
        ``width`` columns (fewer when the signal is shorter)."""
        n = samples.shape[0]
        cols = max(1, min(width, n))
        edges = np.linspace(0, n, cols + 1).astype(int)
        starts = edges[:-1]
        lo = np.minimum.reduceat(samples, starts)
        hi = np.maximum.reduceat(samples, starts)
        return lo, hi

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        rect = QRectF(self.rect())
        painter.fillRect(rect, QColor(CHROME["surface"]))
        if self._signal is None:
            painter.setPen(QColor(CHROME["text_muted"]))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "not evaluated")
            painter.end()
            return
        samples = self._signal.samples
        channels = [samples] if samples.ndim == 1 else [samples[:, 0], samples[:, 1]]
        lane_h = rect.height() / len(channels)
        color = QColor(CHROME["text_disabled" if self._stale else "text_muted"])
        width = max(1, int(rect.width()))
        for i, channel in enumerate(channels):
            top = rect.top() + i * lane_h
            mid = top + lane_h / 2
            painter.setPen(QPen(QColor(CHROME["border_subtle"]), 1.0))
            painter.drawLine(int(rect.left()), int(mid), int(rect.right()), int(mid))
            lo, hi = self.envelope(channel, width)
            scale = lane_h / 2 * 0.95
            painter.setPen(QPen(color, 1.0))
            step = rect.width() / lo.shape[0]
            for x in range(lo.shape[0]):
                px = rect.left() + (x + 0.5) * step
                painter.drawLine(
                    int(px),
                    int(mid - float(np.clip(hi[x], -1, 1)) * scale),
                    int(px),
                    int(mid - float(np.clip(lo[x], -1, 1)) * scale),
                )
        if self._playhead is not None:
            x = rect.left() + self._playhead * rect.width()
            painter.setPen(QPen(QColor(CHROME["focus"]), 2.0))
            painter.drawLine(int(x), int(rect.top()), int(x), int(rect.bottom()))
        painter.end()


class AudioPane(QWidget):
    """The Audio pane (see the module docstring).

    Parameters
    ----------
    graph_model : GraphModel
        The observable graph adapter this pane lists Speaker nodes from
        and follows the selection of (rebound on a session load by
        :meth:`set_graph_model`).
    evaluate_now : callable
        ``(node_id) -> None`` -- ``PassDispatch.evaluate_now``.
    log : callable
        ``(source, message, ok) -> None`` -- routed to the terminal pane.
    parent : QWidget, optional
        The usual Qt ownership parent.
    player : AudioPlayer, optional
        The playback backend; a fresh :class:`AudioPlayer` by default.
    """

    def __init__(
        self,
        graph_model: GraphModel,
        *,
        evaluate_now: Callable[[int], None],
        log: Callable[[str, str, bool], None],
        parent: QWidget | None = None,
        player: AudioPlayer | None = None,
    ) -> None:
        super().__init__(parent)
        self._graph_model = graph_model
        self._evaluate_now = evaluate_now
        self._log = log
        self._updating = False
        self._pending: int | None = None
        self._warned = False
        self._title_connections: dict[int, object] = {}
        self._payload: AudioSignal | None = None
        self._playing = False

        self.player = player if player is not None else AudioPlayer(self)
        self.player.positionChanged.connect(self._on_position)
        self.player.stateChanged.connect(self._on_state)
        self.player.finished.connect(self._on_finished)

        self.node_combo = QComboBox(self)
        compact_combo(self.node_combo)
        self.waveform = WaveformWidget(self)
        self.play_button = QPushButton("Play", self)
        self.stop_button = QPushButton("Stop", self)
        self.loop_switch = QToggleSwitch("Loop", self)
        self.time_label = QLabel(f"{_clock(0)} / {_clock(0)} s", self)
        self.caption = QLabel("", self)
        self.caption.setProperty("role", "muted")

        transport = QHBoxLayout()
        transport.addWidget(self.play_button)
        transport.addWidget(self.stop_button)
        transport.addWidget(self.loop_switch)
        transport.addWidget(self.time_label)
        transport.addStretch(1)
        transport.addWidget(self.caption)

        layout = QVBoxLayout(self)
        apply_pane_margins(layout)
        layout.addWidget(self.node_combo)
        layout.addWidget(self.waveform, 1)
        layout.addLayout(transport)

        self.play_button.clicked.connect(self.play)
        self.stop_button.clicked.connect(self.stop)
        self.loop_switch.toggled.connect(self._on_loop_toggled)
        self.node_combo.currentIndexChanged.connect(self._on_node_changed)

        if not self.player.available:
            self.play_button.setEnabled(False)
            self.play_button.setToolTip(self.player.unavailable_reason)
        self.stop_button.setEnabled(False)

        self._connect_model(graph_model)
        self._rebuild_combo()

    # -- graph wiring ------------------------------------------------------------

    def _connect_model(self, model: GraphModel) -> None:
        model.nodeAdded.connect(self._on_structure_changed)
        model.nodeRemoved.connect(self._on_node_removed)
        model.nodeDirtied.connect(self._on_node_dirtied)
        model.selectionChanged.connect(self._on_selection_changed)

    def _disconnect_model(self, model: GraphModel) -> None:
        for signal, slot in (
            (model.nodeAdded, self._on_structure_changed),
            (model.nodeRemoved, self._on_node_removed),
            (model.nodeDirtied, self._on_node_dirtied),
            (model.selectionChanged, self._on_selection_changed),
        ):
            with contextlib.suppress(RuntimeError, TypeError):
                signal.disconnect(slot)
        for node_model in self._title_connections.values():
            with contextlib.suppress(RuntimeError, TypeError):
                node_model.titleChanged.disconnect(self._on_renamed)  # type: ignore[attr-defined]
        self._title_connections = {}

    def detach_model(self) -> None:
        """Stop playback and disconnect from the current graph model
        (the pane is about to be deleted or rebound)."""
        self.stop()
        self._disconnect_model(self._graph_model)

    def set_graph_model(self, graph_model: GraphModel) -> None:
        """Rebind onto a fresh ``GraphModel`` after a session load."""
        self._pending = None
        self.detach_model()
        self._graph_model = graph_model
        self._connect_model(graph_model)
        self._rebuild_combo()

    # -- node combo ------------------------------------------------------------------

    def node_ids(self) -> list[int]:
        """The ids listed in the combo, in order."""
        return [self.node_combo.itemData(i) for i in range(self.node_combo.count())]

    def current_node_id(self) -> int | None:
        data = self.node_combo.currentData()
        return None if data is None else int(data)

    def _audio_nodes(self) -> list:
        return [n for n in self._graph_model.base.nodes() if isinstance(n, SpeakerNode)]

    def _rebuild_combo(self) -> None:
        nodes = self._audio_nodes()
        live = {n.id for n in nodes}
        for nid in [i for i in self._title_connections if i not in live]:
            node_model = self._title_connections.pop(nid)
            with contextlib.suppress(RuntimeError, TypeError):
                node_model.titleChanged.disconnect(self._on_renamed)  # type: ignore[attr-defined]
        for node in nodes:
            if node.id not in self._title_connections:
                node_model = self._graph_model.node_model(node.id)
                node_model.titleChanged.connect(self._on_renamed)
                self._title_connections[node.id] = node_model
        previous = self.current_node_id()
        self._updating = True
        try:
            self.node_combo.clear()
            for node in nodes:
                self.node_combo.addItem(self._graph_model.node_model(node.id).title, node.id)
            index = self.node_combo.findData(previous) if previous is not None else -1
            if index < 0 and self.node_combo.count():
                index = 0
            self.node_combo.setCurrentIndex(index)
        finally:
            self._updating = False
        if previous != self.current_node_id():
            self._on_node_changed()
        else:
            self._refresh_payload()

    def _on_structure_changed(self, _node_id: int) -> None:
        self._rebuild_combo()

    def _on_renamed(self, _title: str) -> None:
        self._rebuild_combo()

    def _on_node_removed(self, node_id: int) -> None:
        if self._pending == node_id:
            self._pending = None
        self._rebuild_combo()

    def _on_selection_changed(self, selection: tuple[int, ...]) -> None:
        if len(selection) != 1:
            return
        index = self.node_combo.findData(selection[0])
        if index >= 0 and index != self.node_combo.currentIndex():
            self.node_combo.setCurrentIndex(index)

    def _on_node_changed(self, *_args: object) -> None:
        if self._updating:
            return
        self.stop()
        self._pending = None
        self._refresh_payload()
        if (
            self.current_node_id() is not None
            and not self.player.available
            and not self._warned
        ):
            self._warned = True
            self._log("audio", self.player.unavailable_reason, False)

    # -- payload ---------------------------------------------------------------------

    def _current_payload(self) -> AudioSignal | None:
        node_id = self.current_node_id()
        graph = self._graph_model.base
        if node_id is None or node_id not in graph:
            return None
        node = graph.node(node_id)
        if node.has_cache and isinstance(node.cached_payload, AudioSignal):
            return node.cached_payload
        return None

    def _refresh_payload(self) -> None:
        self._payload = self._current_payload()
        self.player.load(self._payload)
        self.waveform.set_playhead(None)
        self._show_payload()

    def _show_payload(self) -> None:
        """Draw ``self._payload`` and refresh the caption and clock."""
        self.waveform.set_signal(self._payload)
        self.waveform.set_stale(False)
        if self._payload is None:
            self.caption.setText("")
            self.time_label.setText(f"{_clock(0)} / {_clock(0)} s")
        else:
            channels = "mono" if self._payload.channels == 1 else "stereo"
            voices = (
                f"{self._payload.n_voices} voices · mixed down · "
                if self._payload.voices
                else ""
            )
            self.caption.setText(f"{voices}{channels} · {self._payload.sample_rate} Hz")
            self.time_label.setText(f"{_clock(0)} / {_clock(self._payload.duration)} s")

    # -- transport -------------------------------------------------------------------

    def play(self) -> None:
        """Play the current Speaker, evaluating it once first when its
        payload is not retained."""
        node_id = self.current_node_id()
        if node_id is None or not self.player.available:
            return
        payload = self._current_payload()
        if payload is not None and payload is not self._payload:
            self._refresh_payload()
        if payload is None:
            model = self._graph_model.node_model(node_id)
            self._pending = node_id
            self._evaluate_now(node_id)
            self._log("audio", f"evaluating {model.title}", True)
            return
        if not self.player.play():
            self._log("audio", self.player.unavailable_reason, False)

    def stop(self) -> None:
        self.player.stop()

    @property
    def loop(self) -> bool:
        """True while the Loop switch is on."""
        return self.loop_switch.isChecked()

    def _on_loop_toggled(self, on: bool) -> None:
        self.player.set_loop(on)

    def _looping_live(self) -> bool:
        return self.loop and self._playing

    def _on_state(self, playing: bool) -> None:
        self._playing = bool(playing)
        self.stop_button.setEnabled(playing)
        if not playing:
            self.waveform.set_playhead(None)

    def _on_finished(self) -> None:
        if self._payload is not None:
            self.time_label.setText(
                f"{_clock(0)} / {_clock(self._payload.duration)} s"
            )

    def _on_position(self, seconds: float) -> None:
        if self._payload is None:
            return
        duration = self._payload.duration
        if duration:
            seconds %= duration
        self.waveform.set_playhead(seconds / duration if duration else 0.0)
        self.time_label.setText(f"{_clock(seconds)} / {_clock(duration)} s")

    # -- graph events ----------------------------------------------------------------

    def _on_node_dirtied(self, node_id: int) -> None:
        if node_id != self.current_node_id():
            return
        if self._looping_live():
            self.waveform.set_stale(True)
            self._pending = node_id
            return
        self.stop()
        self.waveform.set_stale(True)

    def _swap_in_current(self) -> None:
        """Hot-swap the current node's fresh sound into the loop."""
        payload = self._current_payload()
        if payload is None:
            return
        self._payload = payload
        if not self.player.swap(payload):
            self._log("audio", self.player.unavailable_reason, False)
        self._show_payload()

    def pass_completed(self, result: PassResult, roots: tuple[int, ...]) -> None:
        """Chained into ``PassDispatch.on_pass_completed``: refresh the
        waveform when the current node was re-evaluated, and start a
        pending Play once its payload lands."""
        del roots
        node_id = self.current_node_id()
        pending = self._pending
        if pending is not None:
            if pending in result.failed:
                self._pending = None
                self._log("audio", f"evaluation failed: {result.failed[pending]}", False)
                return
            graph = self._graph_model.base
            if pending in graph and graph.node(pending).has_cache:
                self._pending = None
                if pending == node_id:
                    if self._looping_live():
                        self._swap_in_current()
                        return
                    self._refresh_payload()
                    if self._payload is not None:
                        self.play()
                    return
        if node_id is not None and (
            node_id in result.evaluated or node_id in result.root_payloads
        ):
            if self._looping_live() and self._current_payload() is not None:
                self._swap_in_current()
                return
            self.stop()
            self._refresh_payload()

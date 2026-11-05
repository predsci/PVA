"""Live playback of an :class:`~_pva.base.audio.AudioSignal`.

:class:`AudioPlayer` wraps ``QAudioSink`` on the default output device.
QtMultimedia is imported lazily inside :func:`_import_multimedia`, only
when a player is constructed, so importing this module (and everything
under ``_pva.base``) never loads it; a missing module or output device
leaves :attr:`AudioPlayer.available` False with a human-readable
:attr:`AudioPlayer.unavailable_reason` instead of raising.
"""

from __future__ import annotations

from types import ModuleType

import numpy as np
from PySide6.QtCore import QIODevice, QMutex, QMutexLocker, QObject, QTimer, Signal

from ..base.audio import CROSSFADE_MS, AudioSignal, crossfade_bridge, pcm16_array

__all__ = ["AudioPlayer", "LoopSource"]

#: ``bytesAvailable`` reported while looping (the source never runs dry).
_ENDLESS = 1 << 30

#: Playhead polling interval, milliseconds.
_POLL_MS = 50

#: Length of the ramp applied to the start and end of every pass of the
#: buffer, milliseconds.
EDGE_MS = 5

#: Length of the fade-out that ends playback on stop, milliseconds.
STOP_FADE_MS = 5


def _import_multimedia() -> ModuleType:
    """The ``PySide6.QtMultimedia`` module (the lazy, guarded import)."""
    from PySide6 import QtMultimedia

    return QtMultimedia


class LoopSource(QIODevice):
    """A pull-mode PCM source for ``QAudioSink`` that can loop and can
    have its sound replaced in place.

    Parameters
    ----------
    pcm : numpy.ndarray
        int16 samples shaped ``(frames, channels)``.
    loop : bool
        Wrap to the start at the end of ``pcm``; otherwise serve to the
        end and then report no more data (the sink goes idle).
    edge_frames : int
        Every pass of the main buffer ramps up over its first and down
        over its last ``edge_frames`` frames (0 serves it untouched), so
        starts, loop wraps and ends are click-free.  A crossfade bridge
        is served as is.

    :meth:`fade_out` ramps the next served frames to zero and then ends
    the stream.  All state is guarded by a mutex, so the audio backend
    may pull from any thread while the GUI thread swaps the sound.
    """

    def __init__(
        self,
        pcm: np.ndarray,
        loop: bool = False,
        parent: QObject | None = None,
        *,
        edge_frames: int = 0,
    ) -> None:
        super().__init__(parent)
        self._lock = QMutex()
        self._pcm = np.ascontiguousarray(pcm, dtype="<i2")
        self._position = 0
        self._loop = bool(loop)
        self._bridge: np.ndarray | None = None
        self._bridge_at = 0
        self._edge = max(0, int(edge_frames))
        self._fade_total = 0
        self._fade_done = 0

    # -- state ---------------------------------------------------------------

    @property
    def pcm(self) -> np.ndarray:
        with QMutexLocker(self._lock):
            return self._pcm

    @property
    def position(self) -> int:
        """The next frame of the main buffer to be served."""
        with QMutexLocker(self._lock):
            return self._position

    @property
    def frames_played(self) -> int:
        """The position in the main buffer (wrapped under loop)."""
        return self.position

    @property
    def loop(self) -> bool:
        with QMutexLocker(self._lock):
            return self._loop

    @loop.setter
    def loop(self, flag: bool) -> None:
        with QMutexLocker(self._lock):
            self._loop = bool(flag)

    @property
    def bridge(self) -> np.ndarray | None:
        """The crossfade still waiting to be served, if any."""
        with QMutexLocker(self._lock):
            if self._bridge is None:
                return None
            return self._bridge[self._bridge_at :]

    @property
    def edge_frames(self) -> int:
        """The per-pass edge ramp length, in frames."""
        return self._edge

    def fade_out(self, frames: int) -> None:
        """Ramp the next ``frames`` served frames to zero, then serve
        nothing more (looping or not).  A second call is ignored."""
        with QMutexLocker(self._lock):
            if self._fade_total:
                return
            self._fade_total = max(1, int(frames))
            self._fade_done = 0

    def _edge_env(self, start: int, count: int) -> np.ndarray | None:
        """The edge envelope for main-buffer frames ``start`` to
        ``start + count - 1`` as a ``(count, 1)`` column, or None when
        edge ramps are off.  The caller holds the lock."""
        r = self._edge
        if r == 0:
            return None
        n = self._pcm.shape[0]
        p = np.arange(start, start + count, dtype=np.float64)
        env = np.minimum(1.0, np.minimum((p + 1.0) / r, (n - p) / r))
        return env.astype(np.float32)[:, None]

    def replace(self, pcm: np.ndarray, crossfade_frames: int) -> None:
        """Swap in ``pcm`` at the current position: a crossfade from the
        old sound is served first, then the new sound continues at the
        frame the old one would have reached."""
        new = np.ascontiguousarray(pcm, dtype="<i2")
        with QMutexLocker(self._lock):
            bridge = crossfade_bridge(self._pcm, new, self._position, crossfade_frames)
            self._position = (self._position + bridge.shape[0]) % new.shape[0]
            self._pcm = new
            self._bridge = bridge if bridge.shape[0] else None
            self._bridge_at = 0

    # -- QIODevice -----------------------------------------------------------

    def isSequential(self) -> bool:  # noqa: N802
        return True

    def bytesAvailable(self) -> int:  # noqa: N802
        with QMutexLocker(self._lock):
            frame = self._pcm.shape[1] * 2
            pending = 0 if self._bridge is None else (
                (self._bridge.shape[0] - self._bridge_at) * frame
            )
            if self._loop:
                remaining = _ENDLESS
            else:
                remaining = max(0, self._pcm.shape[0] - self._position) * frame
            if self._fade_total:
                pending = min(
                    (self._fade_total - self._fade_done) * frame, pending + remaining
                )
                remaining = 0
        return pending + remaining + super().bytesAvailable()

    def readData(self, maxlen: int) -> bytes:  # noqa: N802
        with QMutexLocker(self._lock):
            if self._fade_total and self._fade_done >= self._fade_total:
                return b""
            frame = self._pcm.shape[1] * 2
            want = int(maxlen) // frame
            chunks: list[tuple[np.ndarray, np.ndarray | None]] = []
            if self._bridge is not None and want > 0:
                part = self._bridge[self._bridge_at : self._bridge_at + want]
                chunks.append((part, None))
                self._bridge_at += part.shape[0]
                want -= part.shape[0]
                if self._bridge_at >= self._bridge.shape[0]:
                    self._bridge = None
                    self._bridge_at = 0
            n = self._pcm.shape[0]
            while want > 0:
                if self._position >= n:
                    if not self._loop:
                        break
                    self._position = 0
                part = self._pcm[self._position : self._position + want]
                chunks.append((part, self._edge_env(self._position, part.shape[0])))
                self._position += part.shape[0]
                want -= part.shape[0]
            if self._loop and self._position >= n:
                self._position = 0
            if not chunks:
                return b""
            if not self._fade_total and all(env is None for _, env in chunks):
                return b"".join(c.tobytes() for c, _ in chunks)
            wave = np.concatenate(
                [
                    part.astype(np.float32) if env is None else part * env
                    for part, env in chunks
                ]
            )
            if self._fade_total:
                total = self._fade_total
                count = min(wave.shape[0], total - self._fade_done)
                i = np.arange(self._fade_done, self._fade_done + count, dtype=np.float32)
                wave = wave[:count] * ((total - 1.0 - i) / total)[:, None]
                self._fade_done += count
            return np.round(wave).astype("<i2").tobytes()

    def writeData(self, _data, _len=0) -> int:  # noqa: N802
        return -1


class AudioPlayer(QObject):
    """Play one signal at a time through the default audio output,
    optionally looping, with the sound replaceable while it plays.

    Signals
    -------
    positionChanged(float)
        The playhead, in seconds, every 50 ms while playing.
    stateChanged(bool)
        True when playback starts, False when it stops or finishes.
    finished()
        Playback reached the end of the signal (never while looping).
    """

    positionChanged = Signal(float)
    stateChanged = Signal(bool)
    finished = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._mm: ModuleType | None = None
        self._reason = ""
        self._signal: AudioSignal | None = None
        self._pcm: np.ndarray | None = None
        self._source: LoopSource | None = None
        self._loop = False
        self._sink = None
        self._sink_slot = None
        self._retiring: set[tuple[object, LoopSource]] = set()
        self._playing = False
        self._timer = QTimer(self)
        self._timer.setInterval(_POLL_MS)
        self._timer.timeout.connect(self._poll)
        try:
            self._mm = _import_multimedia()
        except Exception as exc:  # noqa: BLE001 -- optional dependency
            self._reason = f"audio playback is unavailable: {exc}"
            return
        try:
            if self._mm.QMediaDevices.defaultAudioOutput().isNull():
                self._mm = None
                self._reason = "audio playback is unavailable: no audio output device"
        except Exception as exc:  # noqa: BLE001 -- platform audio stack
            self._mm = None
            self._reason = f"audio playback is unavailable: {exc}"

    # -- state -------------------------------------------------------------

    @property
    def available(self) -> bool:
        """True iff QtMultimedia loaded and an output device exists."""
        return self._mm is not None

    @property
    def unavailable_reason(self) -> str:
        """Why playback is unavailable (``""`` when it is available)."""
        return self._reason

    @property
    def playing(self) -> bool:
        return self._playing

    @property
    def signal(self) -> AudioSignal | None:
        """The loaded signal."""
        return self._signal

    @property
    def loop(self) -> bool:
        return self._loop

    @property
    def position_s(self) -> float:
        """The playhead in seconds within the sound (0 when stopped)."""
        if not self._playing or self._source is None or self._signal is None:
            return 0.0
        return min(
            self._source.frames_played / self._signal.sample_rate,
            self._signal.duration,
        )

    # -- control -------------------------------------------------------------

    def load(self, signal: AudioSignal | None) -> None:
        """Make ``signal`` the loaded sound (stopping any playback)."""
        self.stop()
        signal = None if signal is None else signal.mixdown()
        self._signal = signal
        self._pcm = None if signal is None else pcm16_array(signal)

    def set_loop(self, flag: bool) -> None:
        """Loop (or stop looping) the sound, live.  Turning it off while
        playing lets the current pass finish, then ``finished`` fires."""
        self._loop = bool(flag)
        if self._source is not None:
            self._source.loop = self._loop

    def swap(self, signal: AudioSignal) -> bool:
        """Replace the sound without interrupting playback: a short
        crossfade at the current position, keeping the time offset.
        Idle, this is :meth:`load`; a different sample rate or channel
        count cannot be bridged, so it restarts from the beginning.
        Returns False only if a needed restart could not play."""
        signal = signal.mixdown()
        old = self._signal
        if not self._playing or self._source is None or old is None:
            self.load(signal)
            return True
        if old.sample_rate != signal.sample_rate or old.channels != signal.channels:
            self.load(signal)
            return self.play()
        frames = int(round(CROSSFADE_MS * signal.sample_rate / 1000.0))
        pcm = pcm16_array(signal)
        self._source.replace(pcm, frames)
        self._signal = signal
        self._pcm = pcm
        return True

    def play(self) -> bool:
        """Play the loaded signal from the start; False (with
        :attr:`unavailable_reason` updated when relevant) if it cannot."""
        if self._mm is None or self._signal is None or self._pcm is None:
            return False
        self.stop()
        mm = self._mm
        fmt = mm.QAudioFormat()
        fmt.setSampleRate(self._signal.sample_rate)
        fmt.setChannelCount(self._signal.channels)
        fmt.setSampleFormat(mm.QAudioFormat.SampleFormat.Int16)
        device = mm.QMediaDevices.defaultAudioOutput()
        if not device.isFormatSupported(fmt):
            self._reason = (
                f"the audio device does not support {self._signal.sample_rate} Hz "
                f"{'mono' if self._signal.channels == 1 else 'stereo'}"
            )
            return False
        self._source = LoopSource(
            self._pcm,
            self._loop,
            self,
            edge_frames=round(EDGE_MS * self._signal.sample_rate / 1000),
        )
        self._source.open(QIODevice.OpenModeFlag.ReadOnly)
        self._sink = mm.QAudioSink(device, fmt, self)
        self._sink_slot = lambda: self._on_sink_state()
        self._sink.stateChanged.connect(self._sink_slot)
        self._playing = True
        self._sink.start(self._source)
        self._timer.start()
        self.stateChanged.emit(True)
        return True

    def stop(self) -> None:
        """Stop playback (a no-op when idle).  The player is stopped at
        once from the caller's point of view; the sound itself fades
        out over a few milliseconds before the sink is torn down."""
        was_playing = self._playing
        self._playing = False
        self._timer.stop()
        sink, self._sink = self._sink, None
        source, self._source = self._source, None
        if sink is not None and source is not None:
            sink.stateChanged.disconnect(self._sink_slot)
            if source.isOpen() and self._signal is not None:
                source.fade_out(round(STOP_FADE_MS * self._signal.sample_rate / 1000))
            pair = (sink, source)
            self._retiring.add(pair)
            QTimer.singleShot(STOP_FADE_MS + 30, self, lambda: self._retire(pair))
        elif sink is not None:
            sink.stateChanged.disconnect(self._sink_slot)
            sink.stop()
            sink.deleteLater()
        elif source is not None:
            source.close()
            source.deleteLater()
        if was_playing:
            self.stateChanged.emit(False)

    # -- internals -----------------------------------------------------------

    def _retire(self, pair: tuple[object, LoopSource]) -> None:
        sink, source = pair
        self._retiring.discard(pair)
        sink.stop()
        sink.deleteLater()
        source.close()
        source.deleteLater()

    def _poll(self) -> None:
        if self._playing:
            self.positionChanged.emit(self.position_s)

    def _on_sink_state(self) -> None:
        # The signal's argument does not convert for a Python slot, so
        # the state is read from the sink (a QtAudio.State, not QAudio.State).
        if self._mm is None or not self._playing or self._sink is None:
            return
        if self._sink.state() == self._mm.QtAudio.State.IdleState:
            # A pull-mode sink goes idle once the buffer is drained; while
            # looping it is only an underrun, so playback state is kept.
            if self._loop:
                return
            self.stop()
            self.finished.emit()

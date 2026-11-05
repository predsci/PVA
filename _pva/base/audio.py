"""Sound payload and the pure numerics behind the sonification nodes.

:class:`AudioSignal` is the ``primitive(audio)`` payload: float32
samples (``(n,)`` mono or ``(n, 2)`` stereo when unvoiced, nominally within
[-1, 1]) plus a sample rate.  Leading axes are **voices**: a signal of
``voices=(3,)`` holds samples shaped ``(3, n)`` (mono) or ``(3, n, 2)``
(stereo), so several parallel sounds travel together until something
mixes them.  Everything else here is a pure NumPy
function -- series extraction, value-to-pitch/level mapping, control
resampling, synthesis (audification, oscillator, notes), signal
shaping (fade, mix, stereo) and WAV I/O -- so the node layer
(:mod:`~_pva.base.nodes.sonification`) stays a thin wrapper and this
module stays Qt- and pyvista-free.

The ordering axis of a series is whatever the upstream graph produced
(array index, arc length, radius, a time sequence); time enters only as
a synthesis parameter (duration, note spacing).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np

from .errors import ValidationError

__all__ = [
    "AudioSignal",
    "MAX_FRAMES",
    "WAVEFORMS",
    "SCALES",
    "QUANTIZE",
    "COUNT_BY",
    "check_frames",
    "as_voices",
    "as_series",
    "map_range",
    "fold_hz",
    "quantize_hz",
    "harmonize",
    "stretch",
    "audify",
    "oscillator",
    "notes",
    "fade",
    "mix",
    "stereo",
    "normalize_peak",
    "write_wav",
    "read_wav",
    "pcm16_bytes",
    "pcm16_array",
    "crossfade_bridge",
    "CROSSFADE_MS",
]

#: Hard cap on the frames one synthesis step may allocate (about
#: 100 minutes at 44.1 kHz), so a long series with a fixed note spacing
#: fails with a clear error instead of exhausting memory.
MAX_FRAMES = 2**28

#: The oscillator waveforms.
WAVEFORMS = ("sine", "triangle", "sawtooth", "square")

#: Pitch quantization scales: semitone offsets from A (A4 = 440 Hz).
SCALES: dict[str, tuple[int, ...]] = {
    "chromatic": tuple(range(12)),
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "pentatonic": (0, 2, 4, 7, 9),
}

#: Quantization choices: the musical scales plus whole octaves and
#: whole harmonics of the root.
QUANTIZE = (*SCALES, "octaves", "harmonics")

#: How :func:`harmonize` numbers voices.
COUNT_BY = ("all voices", "innermost axis", "outermost axis")


@dataclass(frozen=True, eq=False)
class AudioSignal:
    """A sampled sound.

    Parameters
    ----------
    samples : array-like
        Shape ``voices + (n,)`` (mono) or ``voices + (n, 2)`` (stereo);
        coerced to C-contiguous float32.  Without voices that is
        ``(n,)`` or ``(n, 2)``.
    sample_rate : int
        Samples per second, > 0.
    voices : tuple of int
        Sizes of the leading voice axes (empty for a single sound).

    Raises
    ------
    ValidationError
        If ``samples`` does not match ``voices``, is empty, or
        ``sample_rate`` is not positive.
    """

    samples: np.ndarray
    sample_rate: int
    voices: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        arr = np.asarray(self.samples, dtype=np.float32)
        voices = tuple(int(v) for v in self.voices)
        nv = len(voices)
        if any(v < 1 for v in voices):
            raise ValidationError(f"every voice axis must have at least 1 element; got {voices}")
        stereo = arr.ndim == nv + 2 and arr.shape[-1] == 2
        if not (arr.ndim == nv + 1 or stereo) or arr.shape[:nv] != voices:
            raise ValidationError(
                f"audio samples must have shape {voices + ('n',)} or "
                f"{voices + ('n', 2)}; got {arr.shape}"
            )
        if arr.shape[nv] < 1:
            raise ValidationError("audio must contain at least one sample")
        rate = int(self.sample_rate)
        if rate <= 0:
            raise ValidationError(f"sample rate must be positive; got {self.sample_rate}")
        object.__setattr__(self, "samples", np.ascontiguousarray(arr))
        object.__setattr__(self, "sample_rate", rate)
        object.__setattr__(self, "voices", voices)

    @property
    def channels(self) -> int:
        """1 (mono) or 2 (stereo)."""
        return 1 if self.samples.ndim == len(self.voices) + 1 else 2

    @property
    def frames(self) -> int:
        """Samples per channel."""
        return int(self.samples.shape[len(self.voices)])

    @property
    def duration(self) -> float:
        """Length in seconds."""
        return self.frames / self.sample_rate

    @property
    def n_voices(self) -> int:
        """Number of voices (1 when unvoiced)."""
        return int(np.prod(self.voices, dtype=np.int64)) if self.voices else 1

    @property
    def shape(self) -> tuple[int, ...]:
        """The sample array shape."""
        return tuple(self.samples.shape)

    @property
    def nbytes(self) -> int:
        """Payload memory in bytes."""
        return int(self.samples.nbytes)

    def mixdown(self, peak: float = 0.9) -> AudioSignal:
        """The voices summed to one sound and peak-normalized to ``peak``
        (``self`` when there are no voices)."""
        if not self.voices:
            return self
        total = self.samples.astype(np.float64).sum(axis=tuple(range(len(self.voices))))
        return AudioSignal(normalize_peak(total, peak), self.sample_rate)


# ---------------------------------------------------------------------------
# Series extraction and mapping
# ---------------------------------------------------------------------------


def as_voices(
    payload: Any,
    *,
    voice_axis: int | None | str = "auto",
    order: tuple[int, ...] | None = None,
) -> np.ndarray:
    """A float64 voice/series array from an ``Array`` (or array-like).

    Three layouts, chosen by ``voice_axis``:

    - ``"auto"``: singleton axes are squeezed away, the last axis is
      the series and every leading axis is a voice, giving
      ``(*voices, n)``.  ``order`` is ignored.
    - an integer axis of the raw input (negative counts from the end):
      that axis holds the voices and the remaining axes unravel into
      the series in ``order`` (slowest first; ``None`` is ascending),
      giving ``(V, n)``, or ``(n,)`` when ``V == 1``.
    - ``None``: no voices; every axis unravels into one series in
      ``order`` (``None`` is ascending, a plain C-order ravel).

    A 1-D input is always the series, whatever the layout.  NaN/inf are
    kept as NaN.

    Raises
    ------
    ValidationError
        If the axis or order is invalid for the input's dimensions, or
        the series has fewer than 2 samples.
    """
    quantity = getattr(payload, "quantity", payload)
    values = getattr(quantity, "value", quantity)
    arr = np.asarray(values, dtype=np.float64)
    if isinstance(voice_axis, str) and voice_axis == "auto":
        arr = np.squeeze(arr)
        if arr.ndim < 1:
            raise ValidationError("a series needs at least 2 samples; got 1")
    else:
        ndim = arr.ndim
        if ndim < 1:
            raise ValidationError("a series needs at least 2 samples; got 1")
        if ndim == 1:
            pass  # a lone series: the layout has nothing to arrange
        elif voice_axis is None:
            axes = tuple(order) if order else tuple(range(ndim))
            if any(not -ndim <= a < ndim for a in axes) or sorted(
                a % ndim for a in axes
            ) != list(range(ndim)):
                raise ValidationError(
                    f"series order must list each axis of a {ndim}-D input exactly "
                    f"once; got {order}"
                )
            arr = np.transpose(arr, axes).reshape(-1)
        else:
            v = int(voice_axis)
            if not -ndim <= v < ndim:
                raise ValidationError(
                    f"voice axis {v} is out of range for a {ndim}-D input"
                )
            v %= ndim
            rest = [i for i in range(ndim) if i != v]
            axes = tuple(order) if order else tuple(rest)
            if any(not -ndim <= a < ndim for a in axes) or sorted(
                a % ndim for a in axes
            ) != rest:
                raise ValidationError(
                    f"series order must list each of the remaining axes {tuple(rest)} "
                    f"exactly once; got {order}"
                )
            arr = np.transpose(arr, (v, *axes)).reshape(arr.shape[v], -1)
            if arr.shape[0] == 1:
                arr = arr[0]
    if arr.shape[-1] < 2:
        raise ValidationError(f"a series needs at least 2 samples; got {arr.shape[-1]}")
    return np.where(np.isfinite(arr), arr, np.nan)


def as_series(payload: Any) -> np.ndarray:
    """A float64 1-D series from an ``Array`` (or array-like).

    Like :func:`as_voices`, but the squeezed shape must be 1-D.

    Raises
    ------
    ValidationError
        If the squeezed shape is not 1-D or has fewer than 2 samples.
    """
    arr = as_voices(payload)
    if arr.ndim != 1:
        quantity = getattr(payload, "quantity", payload)
        values = getattr(quantity, "value", quantity)
        raise ValidationError(
            f"expected a 1-D series (got shape {tuple(np.shape(values))}); "
            "use Extract, Slice, or Sample upstream"
        )
    return arr


def map_range(
    series: np.ndarray,
    low: float,
    high: float,
    *,
    scale: str = "linear",
    percentiles: tuple[float, float] = (0.0, 100.0),
    invert: bool = False,
    per_voice: bool = False,
) -> np.ndarray:
    """Map ``series`` onto ``[low, high]``.

    The series is clipped to its ``percentiles`` (of the finite values),
    normalized to [0, 1], optionally inverted, then interpolated
    linearly or geometrically (``scale="log"``, needs ``low, high > 0``).
    NaN stays NaN; a constant series maps to the midpoint.  With
    ``per_voice`` every row along the last axis is mapped on its own
    range; otherwise all values share one range.
    """
    if scale not in ("linear", "log"):
        raise ValidationError(f"unknown scale {scale!r}; use 'linear' or 'log'")
    if scale == "log" and (low <= 0 or high <= 0):
        raise ValidationError("a log scale needs positive low and high values")
    x = np.asarray(series, dtype=np.float64)
    if per_voice and x.ndim > 1:
        rows = x.reshape(-1, x.shape[-1])
        mapped = [
            map_range(
                row, low, high, scale=scale, percentiles=percentiles, invert=invert
            )
            for row in rows
        ]
        return np.stack(mapped).reshape(x.shape)
    finite = x[np.isfinite(x)]
    out = np.full(x.shape, np.nan)
    if finite.size == 0:
        return out
    p_lo, p_hi = float(percentiles[0]), float(percentiles[1])
    lo, hi = np.percentile(finite, [p_lo, p_hi])
    if hi > lo:
        norm = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    else:
        norm = np.where(np.isfinite(x), 0.5, np.nan)
    if invert:
        norm = 1.0 - norm
    if scale == "log":
        out = low * (high / low) ** norm
    else:
        out = low + norm * (high - low)
    return np.where(np.isfinite(x), out, np.nan)


def fold_hz(values: np.ndarray, low: float, ratio: float) -> np.ndarray:
    """Fold the magnitude of ``values`` into the band ``[low, low * ratio)``.

    Each value is read as a frequency and multiplied or divided by
    ``ratio`` until it lies in the band (octaves for ``ratio = 2``).
    Zero and non-finite values become NaN; the shape is preserved.
    """
    if not low > 0:
        raise ValidationError("the fold band must start above 0 Hz")
    if not ratio > 1:
        raise ValidationError(f"the fold ratio must exceed 1; got {ratio}")
    a = np.abs(np.asarray(values, dtype=np.float64))
    valid = np.isfinite(a) & (a > 0)
    out = np.full(a.shape, np.nan)
    if not valid.any():
        return out
    v = a[valid]
    log_v, log_r = np.log(v), np.log(ratio)
    n = np.ceil((np.log(low) - log_v) / log_r)
    half = np.trunc(n / 2.0)
    folded = v * ratio**half * ratio ** (n - half)
    folded = np.where(folded < low, folded * ratio, folded)
    folded = np.where(folded >= low * ratio, folded / ratio, folded)
    out[valid] = folded
    return out


def quantize_hz(hz: np.ndarray, scale: str, root: float = 440.0) -> np.ndarray:
    """Snap frequencies to the nearest allowed pitch.

    ``scale`` is one of :data:`QUANTIZE`: a musical scale (semitone
    offsets from ``root``), ``"octaves"`` (``root * 2**k``) or
    ``"harmonics"`` (``root * k`` for whole ``k >= 1``, nearest in
    log space).  NaN and non-positive frequencies pass through
    unchanged.
    """
    if scale not in QUANTIZE:
        raise ValidationError(
            f"unknown scale {scale!r}; use one of {', '.join(QUANTIZE)}"
        )
    if not root > 0:
        raise ValidationError(f"the root frequency must be positive; got {root}")
    f = np.asarray(hz, dtype=np.float64)
    valid = np.isfinite(f) & (f > 0)
    out = f.copy()
    if not valid.any():
        return out
    ratio = f[valid] / root
    if scale == "octaves":
        out[valid] = root * 2.0 ** np.round(np.log2(ratio))
        return out
    if scale == "harmonics":
        # k is nearest when ratio lies between sqrt((k-1)k) and sqrt(k(k+1)).
        k = np.ceil((-1.0 + np.sqrt(1.0 + 4.0 * ratio**2)) / 2.0)
        out[valid] = root * np.maximum(k, 1.0)
        return out
    semis = 12.0 * np.log2(ratio)
    lo, hi = int(np.floor(semis.min())) - 12, int(np.ceil(semis.max())) + 12
    allowed = np.array(
        [m for m in range(lo, hi + 1) if m % 12 in SCALES[scale]], dtype=np.float64
    )
    idx = np.searchsorted(allowed, semis)
    idx = np.clip(idx, 1, allowed.size - 1)
    below, above = allowed[idx - 1], allowed[idx]
    snapped = np.where(semis - below <= above - semis, below, above)
    out[valid] = root * 2.0 ** (snapped / 12.0)
    return out


def harmonize(
    hz: np.ndarray,
    ratio: float,
    *,
    offset: int = 0,
    count_by: str = "all voices",
) -> np.ndarray:
    """Transpose each voice of ``hz`` (``(*voices, n)``) by a multiple
    of a frequency ``ratio``.

    Voice ``k`` (counted per ``count_by``: the flat C-order index over
    all voices, the index along the innermost voice axis, or along the
    outermost one) plus ``offset`` is scaled by ``ratio ** k``; a ratio
    below 1 steps down.  A 1-D input is voice 0.  NaN passes through.
    """
    step = float(ratio)
    if not (np.isfinite(step) and step > 0):
        raise ValidationError(f"the step ratio must be positive; got {ratio}")
    short = {c: c.split()[0] for c in COUNT_BY}
    mode = short.get(str(count_by), str(count_by))
    if mode not in short.values():
        raise ValidationError(
            f"unknown count_by {count_by!r}; use one of {', '.join(COUNT_BY)}"
        )
    f = np.asarray(hz, dtype=np.float64)
    shape = f.shape
    if f.ndim <= 1:
        k = np.zeros(1)
    elif mode == "all":
        k = np.arange(int(np.prod(shape[:-1])), dtype=np.float64).reshape(shape[:-1] + (1,))
    elif mode == "innermost":
        k = np.arange(shape[-2], dtype=np.float64).reshape(shape[-2], 1)
    else:
        k = np.arange(shape[0], dtype=np.float64).reshape((shape[0],) + (1,) * (f.ndim - 1))
    k = k + int(offset)
    return f * step**k


def stretch(control: np.ndarray, n: int, *, mode: str = "linear") -> np.ndarray:
    """Resample a control series to ``n`` output samples, by linear
    interpolation or zero-order hold.  NaN control gives NaN output.
    A ``(*voices, m)`` control is resampled along its last axis to
    ``(*voices, n)``."""
    c = np.asarray(control, dtype=np.float64)
    if c.ndim > 1:
        rows = c.reshape(-1, c.shape[-1])
        out = np.stack([_stretch_row(r, n, mode) for r in rows])
        return out.reshape(c.shape[:-1] + (n,))
    return _stretch_row(c.ravel(), n, mode)


def _stretch_row(c: np.ndarray, n: int, mode: str) -> np.ndarray:
    if c.size == 0:
        raise ValidationError("a control series needs at least one sample")
    if mode not in ("linear", "hold"):
        raise ValidationError(f"unknown interpolation {mode!r}; use 'linear' or 'hold'")
    if c.size == 1:
        return np.full(n, c[0])
    if mode == "hold":
        idx = np.minimum((np.arange(n) * c.size) // max(n, 1), c.size - 1)
        return c[idx]
    pos = np.linspace(0.0, c.size - 1.0, n)
    nan_at = np.isnan(c)
    out = np.interp(pos, np.arange(c.size), np.where(nan_at, 0.0, c))
    if nan_at.any():
        # np.interp has no NaN semantics: interpolate over zeros, then
        # mark every output sample that touches a NaN neighbor.
        lo_i = np.floor(pos).astype(int)
        hi_i = np.minimum(lo_i + 1, c.size - 1)
        frac = pos - lo_i
        bad = (nan_at[lo_i] & (frac < 1.0)) | (nan_at[hi_i] & (frac > 0.0))
        out = np.where(bad, np.nan, out)
    return out


def check_frames(frames: float, voices: int = 1) -> int:
    """Round ``frames`` to a whole sample count, refusing none or more
    than :data:`MAX_FRAMES` in total across ``voices``."""
    n = int(round(frames))
    if n < 1:
        raise ValidationError("the sound would contain no samples")
    if n * voices > MAX_FRAMES:
        what = f"{n} samples long in each of {voices} voices" if voices > 1 else f"{n} samples long"
        raise ValidationError(
            f"the sound would be {what} (limit {MAX_FRAMES} in total); "
            "shorten the duration or spacing, or use fewer series samples or voices"
        )
    return n


# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------


def normalize_peak(
    samples: np.ndarray, peak: float = 0.9, axis: int | None = None
) -> np.ndarray:
    """``samples`` scaled so the largest magnitude is ``peak`` (an all-zero
    input is returned unchanged).  With ``axis`` each slice along that
    axis is scaled on its own."""
    s = np.asarray(samples, dtype=np.float64)
    if axis is not None:
        top = np.max(np.abs(s), axis=axis, keepdims=True) if s.size else np.zeros(1)
        ok = (top > 0.0) & np.isfinite(top)
        return s * np.where(ok, peak / np.where(ok, top, 1.0), 1.0)
    top = float(np.max(np.abs(s))) if s.size else 0.0
    if top <= 0.0 or not np.isfinite(top):
        return s
    return s * (peak / top)


def audify(
    series: np.ndarray,
    *,
    sample_rate: int,
    duration: float,
    normalize: bool = True,
    remove_mean: bool = True,
    attack: float = 0.0,
    release: float = 0.0,
) -> np.ndarray:
    """Play the series as a waveform: stretched to ``sample_rate *
    duration`` samples, NaN as silence, optionally mean-removed and
    peak-normalized to 0.9, with linear ``attack`` / ``release`` ramps
    (seconds).  A ``(*voices, m)`` series gives ``(*voices, n)``, each
    voice processed on its own."""
    series = np.asarray(series, dtype=np.float64)
    n = check_frames(sample_rate * duration, int(np.prod(series.shape[:-1])))
    wave = stretch(series, n)
    wave = np.where(np.isnan(wave), 0.0, wave)
    if remove_mean:
        wave = wave - wave.mean(axis=-1, keepdims=True)
    if normalize:
        wave = normalize_peak(wave, 0.9, axis=-1)
    if attack or release:
        return fade(wave, sample_rate, attack, release, 1.0, voices=wave.shape[:-1])
    return wave.astype(np.float32)


def _wave(phase: np.ndarray, waveform: str) -> np.ndarray:
    if waveform == "sine":
        return np.sin(phase)
    if waveform == "triangle":
        return (2.0 / np.pi) * np.arcsin(np.sin(phase))
    if waveform == "sawtooth":
        return 2.0 * ((phase / (2.0 * np.pi)) % 1.0) - 1.0
    if waveform == "square":
        return np.where(np.sin(phase) >= 0.0, 1.0, -1.0)
    raise ValidationError(f"unknown waveform {waveform!r}; use one of {', '.join(WAVEFORMS)}")


def oscillator(
    frequency: np.ndarray,
    amplitude: np.ndarray,
    *,
    waveform: str,
    sample_rate: int,
    n: int,
    attack: float = 0.0,
    release: float = 0.0,
) -> np.ndarray:
    """A waveform whose frequency (Hz) and amplitude follow per-sample
    controls (``(*voices, n)``, ``n`` long, or scalars; they broadcast
    against each other).  Phase accumulates, so glides are click-free;
    a NaN frequency or amplitude is silence.  Linear ``attack`` /
    ``release`` ramps (seconds) start and end it at zero."""
    f = np.asarray(frequency, dtype=np.float64)
    a = np.asarray(amplitude, dtype=np.float64)
    try:
        shape = np.broadcast_shapes(f.shape, a.shape, (n,))
    except ValueError as exc:
        raise ValidationError(
            f"frequency shape {f.shape} and amplitude shape {a.shape} do not broadcast"
        ) from exc
    f = np.broadcast_to(f, shape)
    a = np.broadcast_to(a, shape)
    silent = np.isnan(f) | np.isnan(a)
    f = np.where(silent, 0.0, f)
    step = 2.0 * np.pi * f / sample_rate
    phase = np.cumsum(step, axis=-1) - step
    out = (np.where(silent, 0.0, a) * _wave(phase, waveform)).astype(np.float32)
    if attack or release:
        return fade(out, sample_rate, attack, release, 1.0, voices=out.shape[:-1])
    return out


def notes(
    frequencies: np.ndarray,
    amplitudes: np.ndarray | float,
    *,
    note_duration: float,
    spacing: float,
    attack: float,
    release: float,
    waveform: str,
    sample_rate: int,
) -> np.ndarray:
    """One note per element of ``frequencies``: a ``waveform`` tone of
    ``note_duration`` seconds starting every ``spacing`` seconds, with
    linear attack/release ramps.  Overlapping notes are summed; a NaN
    pitch or amplitude is a rest.  The result is
    ``(n - 1) * spacing + note_duration`` seconds long.  A
    ``(*voices, m)`` input gives ``(*voices, total)``, one line of
    notes per voice; ``amplitudes`` broadcasts to ``frequencies``."""
    freq = np.asarray(frequencies, dtype=np.float64)
    if freq.ndim == 0:
        freq = freq.reshape(1)
    count = freq.shape[-1]
    amps = np.broadcast_to(np.asarray(amplitudes, dtype=np.float64), freq.shape)
    n_voices = int(np.prod(freq.shape[:-1]))
    total = check_frames(((count - 1) * spacing + note_duration) * sample_rate, n_voices)
    length = check_frames(note_duration * sample_rate)
    n_attack = min(int(round(attack * sample_rate)), length)
    n_release = min(int(round(release * sample_rate)), length)
    env = np.ones(length)
    if n_attack:
        env[:n_attack] = np.linspace(0.0, 1.0, n_attack, endpoint=False)
    if n_release:
        env[length - n_release :] *= np.linspace(1.0, 0.0, n_release)
    t = np.arange(length) / sample_rate
    rows = freq.reshape(-1, count)
    amp_rows = amps.reshape(-1, count)
    out = np.zeros((rows.shape[0], total), dtype=np.float32)
    for v in range(rows.shape[0]):
        f, a = rows[v], amp_rows[v]
        row = np.zeros(total)
        for i in range(count):
            if np.isnan(f[i]) or np.isnan(a[i]) or a[i] == 0.0 or f[i] <= 0.0:
                continue
            start = int(round(i * spacing * sample_rate))
            stop = min(start + length, total)
            if stop <= start:
                continue
            tone = _wave(2.0 * np.pi * f[i] * t[: stop - start], waveform)
            row[start:stop] += a[i] * env[: stop - start] * tone
        out[v] = row
    return out.reshape(freq.shape[:-1] + (total,))


# ---------------------------------------------------------------------------
# Signal shaping
# ---------------------------------------------------------------------------


def fade(
    samples: np.ndarray,
    sample_rate: int,
    fade_in: float,
    fade_out: float,
    gain: float,
    voices: tuple[int, ...] = (),
) -> np.ndarray:
    """Linear fade-in/out (seconds) and ``gain`` applied to mono or
    stereo samples; ``voices`` names the leading voice axes, so the
    time axis is the one after them."""
    s = np.asarray(samples, dtype=np.float64)
    axis = len(voices)
    n = s.shape[axis]
    env = np.ones(n)
    n_in = min(int(round(fade_in * sample_rate)), n)
    n_out = min(int(round(fade_out * sample_rate)), n)
    if n_in:
        env[:n_in] = np.linspace(0.0, 1.0, n_in, endpoint=False)
    if n_out:
        env[n - n_out :] *= np.linspace(1.0, 0.0, n_out)
    if s.ndim == axis + 2:
        env = env[:, None]
    return (s * env * gain).astype(np.float32)


def _resample(samples: np.ndarray, rate_from: int, rate_to: int) -> np.ndarray:
    if rate_from == rate_to:
        return samples
    n_in = samples.shape[0]
    n_out = max(1, int(round(n_in * rate_to / rate_from)))
    pos = np.linspace(0.0, n_in - 1.0, n_out)
    grid = np.arange(n_in)
    if samples.ndim == 1:
        return np.interp(pos, grid, samples)
    return np.stack([np.interp(pos, grid, samples[:, c]) for c in range(2)], axis=1)


def _conform(signals: list[AudioSignal]) -> tuple[list[np.ndarray], int, list[str]]:
    """Bring ``signals`` to one rate, channel count, and length."""
    warnings: list[str] = []
    rate = max(s.sample_rate for s in signals)
    if any(s.sample_rate != rate for s in signals):
        warnings.append(f"sample rates differ; resampled to {rate} Hz")
    arrays = [
        _resample(s.samples.astype(np.float64), s.sample_rate, rate) for s in signals
    ]
    if any(a.ndim == 2 for a in arrays) and any(a.ndim == 1 for a in arrays):
        warnings.append("mixed mono and stereo inputs; mono upmixed to stereo")
        arrays = [np.stack([a, a], axis=1) if a.ndim == 1 else a for a in arrays]
    longest = max(a.shape[0] for a in arrays)
    if any(a.shape[0] != longest for a in arrays):
        warnings.append("lengths differ; shorter inputs padded with silence")
        arrays = [
            np.pad(a, [(0, longest - a.shape[0])] + [(0, 0)] * (a.ndim - 1))
            for a in arrays
        ]
    return arrays, rate, warnings


def mix(
    signals: list[AudioSignal], *, gain: float = 1.0, normalize: bool = True
) -> tuple[AudioSignal, list[str]]:
    """Sum ``signals`` (resampled to the highest rate, zero-padded to
    the longest, mono upmixed when mixed with stereo), scaled by
    ``gain`` and optionally peak-normalized to 0.9.  Voices (of every
    input) are summed into the one unvoiced result.  Returns the
    signal and any adjustment warnings."""
    if not signals:
        raise ValidationError("nothing to mix")
    arrays, rate, warnings = _conform([s.mixdown() for s in signals])
    total = np.sum(arrays, axis=0) * gain
    if normalize:
        total = normalize_peak(total, 0.9)
    return AudioSignal(total, rate), warnings


def _resample_last(samples: np.ndarray, rate_from: int, rate_to: int) -> np.ndarray:
    """Resample mono ``(*voices, n)`` samples along the last axis."""
    if rate_from == rate_to:
        return samples
    n_in = samples.shape[-1]
    n_out = max(1, int(round(n_in * rate_to / rate_from)))
    pos = np.linspace(0.0, n_in - 1.0, n_out)
    grid = np.arange(n_in)
    rows = samples.reshape(-1, n_in)
    out = np.stack([np.interp(pos, grid, r) for r in rows])
    return out.reshape(samples.shape[:-1] + (n_out,))


def stereo(
    left: AudioSignal,
    right: AudioSignal | None = None,
    pan: np.ndarray | None = None,
    spread: bool = False,
) -> tuple[AudioSignal, list[str]]:
    """A two-channel signal: ``left`` + ``right`` as a pair; else
    constant-power panning of mono ``left`` by a ``pan`` series in
    [-1, 1] (-1 left, +1 right); else, with ``spread``, voice ``k`` of
    ``V`` panned to ``-1 + 2k / (V - 1)`` (a single voice is centered);
    else ``left`` duplicated.  ``left`` may be voiced; ``right`` must
    be unvoiced or have the same voices, and ``pan`` (``(*voices, m)``)
    broadcasts to them.  The result keeps ``left``'s voices.  Returns
    the signal and any adjustment warnings."""
    if left.channels != 1 or (right is not None and right.channels != 1):
        raise ValidationError("Stereo needs mono inputs")
    voices = left.voices
    if right is not None:
        if right.voices not in ((), voices):
            raise ValidationError(
                f"'right' voices {right.voices} do not match 'left' voices {voices}"
            )
        warnings: list[str] = []
        rate = max(left.sample_rate, right.sample_rate)
        if left.sample_rate != right.sample_rate:
            warnings.append(f"sample rates differ; resampled to {rate} Hz")
        l_arr = _resample_last(left.samples.astype(np.float64), left.sample_rate, rate)
        r_arr = _resample_last(right.samples.astype(np.float64), right.sample_rate, rate)
        longest = max(l_arr.shape[-1], r_arr.shape[-1])
        if l_arr.shape[-1] != r_arr.shape[-1]:
            warnings.append("lengths differ; shorter inputs padded with silence")

        def _pad(a: np.ndarray) -> np.ndarray:
            return np.pad(a, [(0, 0)] * (a.ndim - 1) + [(0, longest - a.shape[-1])])

        l_arr, r_arr = _pad(l_arr), _pad(r_arr)
        r_arr = np.broadcast_to(r_arr, l_arr.shape)
        return AudioSignal(np.stack([l_arr, r_arr], axis=-1), rate, voices), warnings
    mono = left.samples.astype(np.float64)
    if pan is not None:
        p = stretch(np.asarray(pan, dtype=np.float64), mono.shape[-1])
        try:
            p = np.broadcast_to(p, mono.shape)
        except ValueError as exc:
            raise ValidationError(
                f"'pan' shape {np.shape(pan)} does not match the voices {voices}"
            ) from exc
        p = np.nan_to_num(p, nan=0.0)
    elif spread:
        count = left.n_voices
        k = np.arange(count, dtype=np.float64)
        p = -1.0 + 2.0 * k / (count - 1) if count > 1 else np.zeros(1)
        p = np.broadcast_to(p.reshape(voices + (1,)), mono.shape)
    else:
        return AudioSignal(np.stack([mono, mono], axis=-1), left.sample_rate, voices), []
    theta = (np.clip(p, -1.0, 1.0) + 1.0) * np.pi / 4.0
    out = np.stack([mono * np.cos(theta), mono * np.sin(theta)], axis=-1)
    return AudioSignal(out, left.sample_rate, voices), []


# ---------------------------------------------------------------------------
# WAV I/O
# ---------------------------------------------------------------------------


def _require_unvoiced(signal: AudioSignal) -> None:
    if signal.voices:
        raise ValidationError("mix voices down first")


def write_wav(
    path: str | os.PathLike, signal: AudioSignal, encoding: str = "int16"
) -> None:
    """Write ``signal`` as a WAV file, ``encoding`` ``int16`` (clipped
    at +-1) or ``float32``.  A voiced signal must be mixed down first."""
    from scipy.io import wavfile

    _require_unvoiced(signal)

    if encoding == "int16":
        data: np.ndarray = np.round(np.clip(signal.samples, -1.0, 1.0) * 32767.0).astype(
            np.int16
        )
    elif encoding == "float32":
        data = signal.samples
    else:
        raise ValidationError(f"unknown encoding {encoding!r}; use 'int16' or 'float32'")
    wavfile.write(os.fspath(path), signal.sample_rate, data)


def read_wav(path: str | os.PathLike) -> AudioSignal:
    """Read a WAV file written by :func:`write_wav` (int16 scaled to
    +-1)."""
    from scipy.io import wavfile

    rate, data = wavfile.read(os.fspath(path))
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32767.0
    return AudioSignal(data, rate)


#: Length of the crossfade used when a playing sound is replaced, in
#: milliseconds.
CROSSFADE_MS = 20


def pcm16_array(signal: AudioSignal) -> np.ndarray:
    """Little-endian int16 PCM shaped ``(frames, channels)``."""
    _require_unvoiced(signal)
    pcm = np.round(np.clip(signal.samples, -1.0, 1.0) * 32767.0).astype("<i2")
    return pcm.reshape(pcm.shape[0], signal.channels)


def pcm16_bytes(signal: AudioSignal) -> bytes:
    """Interleaved little-endian int16 PCM, for the player."""
    return pcm16_array(signal).tobytes()


def crossfade_bridge(
    old: np.ndarray, new: np.ndarray, position: int, frames: int
) -> np.ndarray:
    """Bridge samples from ``old`` to ``new`` starting at frame ``position``.

    Both are int16 arrays shaped ``(n,)`` or ``(n, ch)`` with equal
    channel counts.  A linear ramp runs over ``frames`` (clamped to the
    shorter buffer): the first output sample is ``old[position]`` and the
    last is ``new[position + frames - 1]``.  Indices wrap modulo each
    buffer's length, so the bridge is defined when ``position`` exceeds
    the new buffer or the ramp crosses a loop boundary.  Returns int16
    of the same rank as the inputs.
    """
    frames = min(int(frames), old.shape[0], new.shape[0])
    if frames < 1:
        return np.zeros((0,) + old.shape[1:], dtype=np.int16)
    idx = int(position) + np.arange(frames)
    a = old[idx % old.shape[0]].astype(np.float32)
    b = new[idx % new.shape[0]].astype(np.float32)
    w = np.linspace(0.0, 1.0, frames, dtype=np.float32)
    if a.ndim == 2:
        w = w[:, None]
    out = np.round(a * (1.0 - w) + b * w)
    return np.clip(out, -32768, 32767).astype(np.int16)

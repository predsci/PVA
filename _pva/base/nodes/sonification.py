"""The Sonification node family: turn ordered series into sound.

A series is the last axis of whatever array the upstream graph produced
-- array index, arc length along a field line, radius of a radial
profile, a time sequence; the ordering axis is the graph's choice and
time enters only as a synthesis parameter (duration, note spacing).
Any leading axes are **voices** (several field lines, a profile per
latitude): they survive through mapping and synthesis, and ``Mix``
(or a ``Speaker``) sums them.  ``Voices`` arranges an N-D array into
voices and series once per data stream (which axis holds the voices, or
none, and how the remaining axes unravel into the series); reshaping
upstream with Move Axis or Transpose works too.  The family is a small
pipeline:

- **Mapping** (``Pitch Map``, ``Level Map``, ``Harmonize``, ``Voices``):
  series -> control array (Hz, or a 0..1 level), or an array arranged
  into voices.
- **Synthesis** (``Audify``, ``Oscillator``, ``Notes``): series or
  control arrays -> :class:`~_pva.base.audio.AudioSignal`.
- **Signal** (``Mix``, ``Fade``, ``Stereo``): audio -> audio.
- **Output** (``Speaker``, ``Audio Exporter``): ``Speaker`` is the sink
  the Audio pane lists and plays (the analog of a Plotter); ``Audio
  Exporter`` writes a WAV file.

Every bounded numeric parameter carries the dial hint
(``editor="dial"`` / ``"dial:log"``).  Numerics live in
:mod:`~_pva.base.audio`; the nodes here only wire ports and parameters
to them.  Qt-free.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from fractions import Fraction
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from astropy import units as u

from .. import audio
from ..audio import AudioSignal
from ..params import Parameter, ParameterSet, ParamKind
from ..paths import atomic_target
from ..primitives import Array
from ..registries import register_node
from .abc import FunctionNode, Kind, Port
from .functions._scaffold import evaluation_error, get_input, guard, require
from .leaves import ExporterNode, ExportResult

__all__ = [
    "PitchMapNode",
    "LevelMapNode",
    "HarmonizeNode",
    "VoicesNode",
    "AudifyNode",
    "OscillatorNode",
    "NotesNode",
    "MixNode",
    "FadeNode",
    "StereoNode",
    "SpeakerNode",
    "AudioExporterNode",
]

_ARRAY = Kind("primitive", "array")
_AUDIO = Kind("primitive", "audio")

_WAVEFORMS = list(audio.WAVEFORMS)
_SCALES = ["linear", "log"]
_QUANTIZE = ["none", *audio.QUANTIZE]
_PITCH_SCALES = [*_SCALES, "fold"]
_VOICE_AXES = ["none", "last", "0", "1", "2", "3", "4", "5"]

#: Ratio pairs (numerator, denominator) of the retired named intervals.
_NAMED_RATIOS = {
    "octave": (2, 1),
    "twelfth": (3, 1),
    "fifth": (3, 2),
    "fourth": (4, 3),
    "major third": (5, 4),
    "harmonic": (2, 1),
}


# ---------------------------------------------------------------------------
# Parameter + evaluation helpers
# ---------------------------------------------------------------------------


def _hz(name: str, value: float, label: str, **kw: object) -> Parameter:
    return Parameter(
        name,
        ParamKind.FLOAT,
        value,
        minimum=20.0,
        maximum=20000.0,
        unit="Hz",
        editor="dial:log",
        label=label,
        **kw,
    )


def _seconds(
    name: str, value: float, lo: float, hi: float, label: str
) -> Parameter:
    return Parameter(
        name,
        ParamKind.FLOAT,
        value,
        minimum=lo,
        maximum=hi,
        unit="s",
        editor="dial",
        label=label,
    )


def _unit_level(name: str, value: float, label: str) -> Parameter:
    return Parameter(
        name,
        ParamKind.FLOAT,
        value,
        minimum=0.0,
        maximum=1.0,
        editor="dial",
        label=label,
    )


def _sample_rate() -> Parameter:
    return Parameter(
        "sample_rate",
        ParamKind.INT,
        44100,
        minimum=8000,
        maximum=96000,
        editor="dial",
        label="Sample Rate",
    )


def _waveform() -> Parameter:
    return Parameter(
        "waveform", ParamKind.CHOICE, "sine", choices=_WAVEFORMS, label="Waveform"
    )


def _num(node: FunctionNode, name: str) -> float:
    """A parameter's numeric value; blank is an error."""
    value = node.params[name].value
    require(node, value is not None, f"{name!r} is blank")
    return float(value)  # type: ignore[arg-type]


def _ratio_param(name: str, label: str) -> Parameter:
    """A frequency ratio as a numerator / denominator integer pair."""
    return Parameter(
        name,
        ParamKind.INTVECTOR,
        (2, 1),
        length=2,
        component_labels=("×", "÷"),
        minimum=1,
        maximum=64,
        label=label,
    )


def _ratio(node: FunctionNode, name: str) -> float:
    """A ratio pair's ``numerator / denominator``; blank is an error."""
    value = node.params[name].value
    require(node, value is not None, f"{name!r} is blank")
    num, den = value  # type: ignore[misc]
    return float(num) / float(den)


def _voice_params(ratio_name: str, ratio_label: str) -> tuple[Parameter, ...]:
    """The ratio / voice counting params shared by the voice-stepping
    controls."""
    return (
        _ratio_param(ratio_name, ratio_label),
        Parameter(
            "count_by",
            ParamKind.CHOICE,
            audio.COUNT_BY[0],
            choices=list(audio.COUNT_BY),
            label="Count By",
        ),
        Parameter(
            "offset",
            ParamKind.INT,
            0,
            minimum=0,
            maximum=64,
            editor="dial",
            label="Offset",
        ),
    )


def _legacy_pair(name: object, ratio: object, direction: object) -> tuple[int, int]:
    """The ratio pair an earlier named interval (or custom float ratio)
    and direction stand for."""
    pair = _NAMED_RATIOS.get(str(name), (2, 1))
    if name == "ratio" and isinstance(ratio, (int, float)) and not isinstance(ratio, bool):
        try:
            exact = Fraction(float(ratio))
            frac = exact.limit_denominator(64)
            if frac.numerator > 64:
                frac = 1 / (1 / exact).limit_denominator(64)
        except (ValueError, OverflowError):
            frac = Fraction(2, 1)
        if frac > 0:
            pair = (frac.numerator, frac.denominator)
    if direction == "down":
        pair = (pair[1], pair[0])
    return (min(max(pair[0], 1), 64), min(max(pair[1], 1), 64))


def _series(node: FunctionNode, inputs: dict[str, object], name: str) -> np.ndarray:
    """The float series on port ``name``, shaped ``(*voices, n)``
    (guarded by the caller)."""
    return audio.as_voices(get_input(node, inputs, name))


def _control(
    node: FunctionNode, payload: object, port: str, *, hz: bool
) -> np.ndarray:
    """A wired control array: dimensionless, or Hz when ``hz`` (any
    other unit is refused); returned as plain float64 values shaped
    ``(*voices, n)``."""
    q = payload.quantity  # type: ignore[attr-defined]
    if q.unit.is_equivalent(u.dimensionless_unscaled):
        values = q.to(u.dimensionless_unscaled).value
    elif hz and q.unit.is_equivalent(u.Hz):
        values = q.to(u.Hz).value
    else:
        allowed = "Hz or dimensionless" if hz else "dimensionless"
        raise evaluation_error(
            node, f"port {port!r} expects a control in {allowed}; got unit {q.unit}"
        )
    return audio.as_voices(Array(np.asarray(values)))


# ---------------------------------------------------------------------------
# Mapping
# ---------------------------------------------------------------------------


class _MapNode(FunctionNode):
    """Unregistered base of the two mapping nodes."""

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "x",
                (_ARRAY,),
                doc="The series to map (last axis; leading axes are voices)",
            ),
        )

    def output_kind(self) -> Kind:
        return _ARRAY

    def _mapped(self, inputs: dict[str, object]) -> np.ndarray:
        series = _series(self, inputs, "x")
        p = self.params
        require(self, p["percentiles"].value is not None, "'percentiles' is blank")
        return audio.map_range(
            series,
            _num(self, "low"),
            _num(self, "high"),
            scale=str(p["scale"].value),
            percentiles=tuple(p["percentiles"].value),  # type: ignore[arg-type]
            invert=bool(p["invert"].value),
            per_voice=bool(p["per_voice"].value),
        )


@register_node(
    family="functions",
    icon="mdi.music-note",
    menu_path=("Sonification", "Mapping"),
    name="Pitch Map",
    feature="sonification",
)
class PitchMapNode(_MapNode):
    """``[x: array] -> array[Hz]`` -- map a series onto a pitch range.

    The ``linear`` and ``log`` scales clip the series to its
    **Percentiles**, normalize it, and interpolate between **Low** and
    **High** (geometrically for ``log``, which tracks how pitch is
    heard).  Leading axes are voices: they share one range unless
    **Per Voice** is on.

    The ``fold`` scale instead reads each value's magnitude as a
    frequency, ignoring the data's unit, and multiplies or divides it by
    **Fold Ratio** until it lies in ``[Low, Low x ratio)`` (octaves for
    2/1).  Zero and non-finite values become NaN.

    **Quantize** then snaps to the notes of a musical scale around
    **Root**, or to whole ``octaves`` / ``harmonics`` of the root.
    **Voice Step** finally transposes voice ``k`` by ``ratio ** k``
    (**Step Ratio**; a ratio below 1 steps down), so voices stack as an
    octave ladder, a fifth ladder, and so on.  The order is map,
    quantize, step, so pure ratios stay pure.
    """

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "scale",
                    ParamKind.CHOICE,
                    "log",
                    choices=_PITCH_SCALES,
                    label="Scale",
                ),
                _hz("low", 220.0, "Low"),
                _hz("high", 880.0, "High"),
                _ratio_param("fold_ratio", "Fold Ratio"),
                Parameter(
                    "percentiles",
                    ParamKind.RANGE,
                    (0.0, 100.0),
                    minimum=0.0,
                    maximum=100.0,
                    label="Percentiles",
                ),
                Parameter(
                    "quantize",
                    ParamKind.CHOICE,
                    "none",
                    choices=_QUANTIZE,
                    label="Quantize",
                ),
                _hz("root", 440.0, "Root"),
                Parameter("invert", ParamKind.BOOL, False, label="Invert"),
                Parameter("per_voice", ParamKind.BOOL, False, label="Per Voice"),
                Parameter("voice_step", ParamKind.BOOL, False, label="Voice Step"),
                *_voice_params("step_ratio", "Step Ratio"),
            )
        )

    def visible_params(self) -> tuple[str, ...]:
        """``root`` shows when quantizing, ``fold_ratio`` for the fold
        scale (which hides the range-normalizing rows), and the
        voice-step params when stepping."""
        hidden: set[str] = set()
        if self.params["quantize"].value == "none":
            hidden.add("root")
        if self.params["scale"].value == "fold":
            hidden.update(("high", "percentiles", "invert", "per_voice"))
        else:
            hidden.add("fold_ratio")
        if not self.params["voice_step"].value:
            hidden.update(("step_ratio", "count_by", "offset"))
        return tuple(p.name for p in self.params.declared if p.name not in hidden)

    def evaluate(self, inputs: dict[str, object]) -> Array:
        with guard(self):
            if self.params["scale"].value == "fold":
                hz = audio.fold_hz(
                    _series(self, inputs, "x"),
                    _num(self, "low"),
                    _ratio(self, "fold_ratio"),
                )
            else:
                hz = self._mapped(inputs)
            quantize = str(self.params["quantize"].value)
            if quantize != "none":
                hz = audio.quantize_hz(hz, quantize, _num(self, "root"))
            if self.params["voice_step"].value:
                hz = audio.harmonize(
                    hz,
                    _ratio(self, "step_ratio"),
                    offset=int(_num(self, "offset")),
                    count_by=str(self.params["count_by"].value),
                )
            return Array(u.Quantity(hz, u.Hz))

    def legacy_params(self, saved: Mapping[str, Any]) -> dict[str, Any]:
        """Translate the earlier named-interval voice step: the
        interval name, custom ratio, and direction become a ``step_ratio``
        pair."""
        out = dict(saved)
        ratio = out.pop("voice_ratio", None)
        direction = out.pop("direction", None)
        step = out.get("voice_step")
        if isinstance(step, str):
            if step == "none":
                out["voice_step"] = False
            else:
                out["voice_step"] = True
                out["step_ratio"] = _legacy_pair(step, ratio, direction)
        return out


@register_node(
    family="functions",
    icon="mdi.signal-cellular-3",
    menu_path=("Sonification", "Mapping"),
    name="Level Map",
    feature="sonification",
)
class LevelMapNode(_MapNode):
    """``[x: array] -> array`` -- map a series onto a 0..1 level, with
    the same percentile clipping, scaling, inversion, and per-voice
    option as **Pitch Map**.

    Wire the result to the ``a`` (amplitude) port of **Oscillator** or
    **Notes** to make loudness follow the data, or to the ``pan`` port
    of **Stereo**.
    """

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "scale", ParamKind.CHOICE, "linear", choices=_SCALES, label="Scale"
                ),
                _unit_level("low", 0.0, "Low"),
                _unit_level("high", 1.0, "High"),
                Parameter(
                    "percentiles",
                    ParamKind.RANGE,
                    (0.0, 100.0),
                    minimum=0.0,
                    maximum=100.0,
                    label="Percentiles",
                ),
                Parameter("invert", ParamKind.BOOL, False, label="Invert"),
                Parameter("per_voice", ParamKind.BOOL, False, label="Per Voice"),
            )
        )

    def evaluate(self, inputs: dict[str, object]) -> Array:
        with guard(self):
            return Array(u.Quantity(self._mapped(inputs), u.dimensionless_unscaled))


@register_node(
    family="functions",
    icon="mdi.music-clef-treble",
    menu_path=("Sonification", "Mapping"),
    name="Harmonize",
    feature="sonification",
)
class HarmonizeNode(FunctionNode):
    """``[f: array[Hz]] -> array[Hz]`` -- transpose each voice by a
    multiple of a ratio.

    Voice ``k`` (numbered per **Count By**, plus **Offset**) is scaled
    by ``ratio ** k``, where **Ratio** is a numerator and denominator:
    2/1 stacks octaves, 3/1 twelfths, 3/2 fifths; a ratio below 1 steps
    down.  A dimensionless input stays dimensionless.
    """

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "f",
                (_ARRAY,),
                doc="Frequencies (Hz) or a dimensionless control; leading axes are voices",
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                *_voice_params("ratio", "Ratio"),
            )
        )

    def output_kind(self) -> Kind:
        return _ARRAY

    def evaluate(self, inputs: dict[str, object]) -> Array:
        with guard(self):
            payload = get_input(self, inputs, "f")
            values = _control(self, payload, "f", hz=True)
            out = audio.harmonize(
                values,
                _ratio(self, "ratio"),
                offset=int(_num(self, "offset")),
                count_by=str(self.params["count_by"].value),
            )
            unit = u.dimensionless_unscaled
            if not payload.quantity.unit.is_equivalent(u.dimensionless_unscaled):  # type: ignore[attr-defined]
                unit = u.Hz
            return Array(u.Quantity(out, unit))

    def legacy_params(self, saved: Mapping[str, Any]) -> dict[str, Any]:
        """Translate the earlier named interval, float ratio, and
        direction into a ``ratio`` pair."""
        out = dict(saved)
        interval = out.pop("interval", None)
        ratio = out.pop("ratio", None)
        direction = out.pop("direction", None)
        if isinstance(ratio, (int, float)) and not isinstance(ratio, bool):
            out["ratio"] = _legacy_pair(interval or "octave", ratio, direction)
        elif interval is not None or direction is not None:
            out["ratio"] = _legacy_pair(interval or "octave", None, direction)
        elif ratio is not None:
            out["ratio"] = ratio
        return out


@register_node(
    family="functions",
    icon="mdi.view-sequential",
    menu_path=("Sonification", "Mapping"),
    name="Voices",
    feature="sonification",
)
class VoicesNode(FunctionNode):
    """``[x: array] -> array`` -- arrange an N-D array into voices and
    series.

    **Voice Axis** picks which axis of the input holds the voices (or
    ``none`` for a single series; ``last`` counts from the end).  The
    remaining axes unravel into the series, slowest first, in the order
    given by **Series Order** (comma-separated axis numbers of the
    remaining axes; blank is ascending).  The output is ``(V, n)``, or
    ``(n,)`` for one voice; a 1-D input passes through.  Downstream
    nodes read leading axes as voices and the last as the series.
    """

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "x",
                (_ARRAY,),
                doc="The N-D series to arrange into voices",
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "voice_axis",
                    ParamKind.CHOICE,
                    "0",
                    choices=_VOICE_AXES,
                    label="Voice Axis",
                ),
                Parameter("series_order", ParamKind.STR, "", label="Series Order"),
            )
        )

    def output_kind(self) -> Kind:
        return _ARRAY

    def evaluate(self, inputs: dict[str, object]) -> Array:
        with guard(self):
            payload = get_input(self, inputs, "x")
            choice = str(self.params["voice_axis"].value)
            text = str(self.params["series_order"].value or "")
            try:
                items = tuple(int(part) for part in text.split(",") if part.strip() != "")
            except ValueError as exc:
                raise evaluation_error(
                    self, f"series order: cannot parse {text!r} as comma-separated ints"
                ) from exc
            order = items or None
            voice_axis: int | None
            if choice == "none":
                voice_axis = None
            elif choice == "last":
                voice_axis = -1
            else:
                voice_axis = int(choice)
            out = audio.as_voices(payload, voice_axis=voice_axis, order=order)
            return Array(u.Quantity(out, payload.quantity.unit))  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------


@register_node(
    family="functions",
    icon="mdi.waveform",
    menu_path=("Sonification", "Synthesis"),
    name="Audify",
    feature="sonification",
)
class AudifyNode(FunctionNode):
    """``[x: array] -> audio`` -- play the series itself as the
    waveform, stretched over **Duration**, with linear **Attack** /
    **Release** ramps.  Each voice is mean-removed and normalized on
    its own.
    """

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (Port(
                "x",
                (_ARRAY,),
                doc="The series to play as a waveform (last axis; leading axes are voices)",
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _sample_rate(),
                _seconds("duration", 5.0, 0.1, 60.0, "Duration"),
                Parameter("normalize", ParamKind.BOOL, True, label="Normalize"),
                Parameter("remove_mean", ParamKind.BOOL, True, label="Remove Mean"),
                _seconds("attack", 0.005, 0.0, 2.0, "Attack"),
                _seconds("release", 0.005, 0.0, 2.0, "Release"),
            )
        )

    def output_kind(self) -> Kind:
        return _AUDIO

    def evaluate(self, inputs: dict[str, object]) -> AudioSignal:
        with guard(self):
            series = _series(self, inputs, "x")
            rate = int(_num(self, "sample_rate"))
            duration = _num(self, "duration")
            samples = audio.audify(
                series,
                sample_rate=rate,
                duration=duration,
                normalize=bool(self.params["normalize"].value),
                remove_mean=bool(self.params["remove_mean"].value),
                attack=_num(self, "attack"),
                release=_num(self, "release"),
            )
            return AudioSignal(samples, rate, samples.shape[:-1])


@register_node(
    family="functions",
    icon="mdi.sine-wave",
    menu_path=("Sonification", "Synthesis"),
    name="Oscillator",
    feature="sonification",
)
class OscillatorNode(FunctionNode):
    """``[f?: array[Hz], a?: array] -> audio`` -- one continuous tone
    whose frequency and amplitude follow control series.

    A wired ``f`` / ``a`` overrides the **Frequency** / **Amplitude**
    field; the control is stretched over **Duration** (linearly, or held
    stepwise).  Phase accumulates, so glides are click-free, and linear
    **Attack** / **Release** ramps start and end the tone at zero.
    Leading axes of ``f`` / ``a`` are voices; their shapes broadcast.
    """

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "f",
                (_ARRAY,),
                optional=True,
                quiet=False,
                doc="Frequency control (Hz); overrides the Frequency field when connected",
            ),
            Port(
                "a",
                (_ARRAY,),
                optional=True,
                quiet=False,
                doc="Amplitude control; overrides the Amplitude field when connected",
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _hz("frequency", 440.0, "Frequency"),
                _unit_level("amplitude", 0.8, "Amplitude"),
                _waveform(),
                _seconds("duration", 5.0, 0.1, 60.0, "Duration"),
                Parameter(
                    "interpolation",
                    ParamKind.CHOICE,
                    "linear",
                    choices=["linear", "hold"],
                    label="Interpolation",
                ),
                _seconds("attack", 0.005, 0.0, 2.0, "Attack"),
                _seconds("release", 0.005, 0.0, 2.0, "Release"),
                _sample_rate(),
            )
        )

    def output_kind(self) -> Kind:
        return _AUDIO

    def evaluate(self, inputs: dict[str, object]) -> AudioSignal:
        with guard(self):
            rate = int(_num(self, "sample_rate"))
            mode = str(self.params["interpolation"].value)
            f_in, a_in = inputs.get("f"), inputs.get("a")
            f_ctl = _control(self, f_in, "f", hz=True) if f_in is not None else None
            a_ctl = _control(self, a_in, "a", hz=False) if a_in is not None else None
            f_voices = f_ctl.shape[:-1] if f_ctl is not None else ()
            a_voices = a_ctl.shape[:-1] if a_ctl is not None else ()
            try:
                voices = np.broadcast_shapes(f_voices, a_voices)
            except ValueError:
                raise evaluation_error(
                    self,
                    f"voice shapes {f_voices} and {a_voices} do not broadcast; "
                    "ports 'f' and 'a'",
                ) from None
            n = audio.check_frames(
                rate * _num(self, "duration"), int(np.prod(voices, dtype=np.int64))
            )
            if f_ctl is not None:
                f = audio.stretch(f_ctl, n, mode=mode)
            else:
                f = np.full(n, _num(self, "frequency"))
            if a_ctl is not None:
                a = audio.stretch(a_ctl, n, mode=mode)
            else:
                a = np.full(n, _num(self, "amplitude"))
            samples = audio.oscillator(
                f,
                a,
                waveform=str(self.params["waveform"].value),
                sample_rate=rate,
                n=n,
                attack=_num(self, "attack"),
                release=_num(self, "release"),
            )
            return AudioSignal(samples, rate, samples.shape[:-1])


@register_node(
    family="functions",
    icon="mdi.music",
    menu_path=("Sonification", "Synthesis"),
    name="Notes",
    feature="sonification",
)
class NotesNode(FunctionNode):
    """``[f: array[Hz], a?: array] -> audio`` -- one note per element of
    ``f``, started every **Spacing** seconds and lasting **Note
    Duration**, with linear attack and release ramps.

    A wired ``a`` supplies a per-note amplitude (its last axis must
    match ``f`` in length) and overrides the **Amplitude** field.  A NaN
    pitch is a rest.  Leading axes of ``f`` are voices, each playing its
    own line of notes; ``a`` broadcasts to them.
    """

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port("f", (_ARRAY,), doc="One pitch (Hz) per note"),
            Port(
                "a",
                (_ARRAY,),
                optional=True,
                doc="One amplitude per note; overrides the Amplitude field when connected",
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _unit_level("amplitude", 0.8, "Amplitude"),
                _seconds("note_duration", 0.25, 0.01, 5.0, "Note Duration"),
                _seconds("spacing", 0.25, 0.01, 5.0, "Spacing"),
                _seconds("attack", 0.01, 0.0, 2.0, "Attack"),
                _seconds("release", 0.1, 0.0, 2.0, "Release"),
                _waveform(),
                _sample_rate(),
            )
        )

    def output_kind(self) -> Kind:
        return _AUDIO

    def evaluate(self, inputs: dict[str, object]) -> AudioSignal:
        with guard(self):
            f = _control(self, get_input(self, inputs, "f"), "f", hz=True)
            a_in = inputs.get("a")
            if a_in is not None:
                amplitudes = _control(self, a_in, "a", hz=False)
                require(
                    self,
                    amplitudes.shape[-1] == f.shape[-1],
                    f"port 'a' has {amplitudes.shape[-1]} elements but port 'f' has "
                    f"{f.shape[-1]}; they must match",
                )
                try:
                    amplitudes = np.broadcast_to(amplitudes, f.shape)
                except ValueError:
                    raise evaluation_error(
                        self,
                        f"voice shapes {f.shape[:-1]} and {amplitudes.shape[:-1]} "
                        "do not broadcast; ports 'f' and 'a'",
                    ) from None
            else:
                amplitudes = np.full(f.shape, _num(self, "amplitude"))
            rate = int(_num(self, "sample_rate"))
            samples = audio.notes(
                f,
                amplitudes,
                note_duration=_num(self, "note_duration"),
                spacing=_num(self, "spacing"),
                attack=_num(self, "attack"),
                release=_num(self, "release"),
                waveform=str(self.params["waveform"].value),
                sample_rate=rate,
            )
            return AudioSignal(samples, rate, samples.shape[:-1])


# ---------------------------------------------------------------------------
# Signal
# ---------------------------------------------------------------------------


@register_node(
    family="functions",
    icon="mdi.call-merge",
    menu_path=("Sonification", "Signal"),
    name="Mix",
    feature="sonification",
)
class MixNode(FunctionNode):
    """``[x: audio (multi)] -> audio`` -- sum several sounds.

    Inputs are resampled to the highest rate, padded with silence to the
    longest, and (when mono meets stereo) upmixed; each adjustment is
    reported as a warning.  Voices (of every input) are summed too, so
    the result is a single unvoiced sound.
    """

    __slots__ = ("last_warnings",)

    def __init__(self, title: str | None = None) -> None:
        super().__init__(title)
        #: Adjustment warnings from the most recent :meth:`evaluate`
        #: (routed to the terminal, duck-typed in ``worker.py``).
        self.last_warnings: tuple[str, ...] = ()

    def declare_ports(self) -> Iterable[Port]:
        return (Port("x", (_AUDIO,), multi=True, doc="The sounds to mix"),)

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "gain",
                    ParamKind.FLOAT,
                    1.0,
                    minimum=0.0,
                    maximum=4.0,
                    editor="dial",
                    label="Gain",
                ),
                Parameter("normalize", ParamKind.BOOL, True, label="Normalize"),
            )
        )

    def output_kind(self) -> Kind:
        return _AUDIO

    def evaluate(self, inputs: dict[str, object]) -> AudioSignal:
        self.last_warnings = ()
        with guard(self):
            signals = inputs.get("x")
            require(self, bool(signals), "connect at least one sound to port 'x'")
            require(
                self,
                all(isinstance(s, AudioSignal) for s in signals),  # type: ignore[union-attr]
                "port 'x' takes audio signals",
            )
            mixed, warnings = audio.mix(
                list(signals),  # type: ignore[arg-type]
                gain=_num(self, "gain"),
                normalize=bool(self.params["normalize"].value),
            )
            self.last_warnings = tuple(warnings)
            return mixed


@register_node(
    family="functions",
    icon="mdi.volume-high",
    menu_path=("Sonification", "Signal"),
    name="Fade",
    feature="sonification",
)
class FadeNode(FunctionNode):
    """``[x: audio] -> audio`` -- linear fade-in and fade-out, and gain."""

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (Port("x", (_AUDIO,), doc="The sound to shape"),)

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                _seconds("fade_in", 0.05, 0.0, 10.0, "Fade In"),
                _seconds("fade_out", 0.05, 0.0, 10.0, "Fade Out"),
                Parameter(
                    "gain",
                    ParamKind.FLOAT,
                    1.0,
                    minimum=0.0,
                    maximum=4.0,
                    editor="dial",
                    label="Gain",
                ),
            )
        )

    def output_kind(self) -> Kind:
        return _AUDIO

    def evaluate(self, inputs: dict[str, object]) -> AudioSignal:
        with guard(self):
            sound = get_input(self, inputs, "x")
            require(self, isinstance(sound, AudioSignal), "port 'x' takes audio")
            samples = audio.fade(
                sound.samples,  # type: ignore[union-attr]
                sound.sample_rate,  # type: ignore[union-attr]
                _num(self, "fade_in"),
                _num(self, "fade_out"),
                _num(self, "gain"),
                sound.voices,  # type: ignore[union-attr]
            )
            return AudioSignal(
                samples,
                sound.sample_rate,  # type: ignore[union-attr]
                sound.voices,  # type: ignore[union-attr]
            )


@register_node(
    family="functions",
    icon="mdi.headphones",
    menu_path=("Sonification", "Signal"),
    name="Stereo",
    feature="sonification",
)
class StereoNode(FunctionNode):
    """``[left: audio, right?: audio, pan?: array] -> audio`` -- a
    two-channel sound.

    With ``right`` wired the two mono sounds are paired; else with
    ``pan`` wired the mono ``left`` is panned (constant power) by the
    series in [-1, 1] (-1 left, +1 right); else ``left`` is duplicated to
    both channels.  When both ``right`` and ``pan`` are wired, ``right``
    wins and a warning is reported.

    A voiced ``left`` stays voiced.
    """

    __slots__ = ("last_warnings",)

    def __init__(self, title: str | None = None) -> None:
        super().__init__(title)
        #: Adjustment warnings from the most recent :meth:`evaluate`.
        self.last_warnings: tuple[str, ...] = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port("left", (_AUDIO,), doc="The (left) mono sound"),
            Port("right", (_AUDIO,), optional=True, doc="The right mono sound"),
            Port(
                "pan",
                (_ARRAY,),
                optional=True,
                doc="Pan control in [-1, 1]; ignored when 'right' is connected",
            ),
        )

    def output_kind(self) -> Kind:
        return _AUDIO

    def evaluate(self, inputs: dict[str, object]) -> AudioSignal:
        self.last_warnings = ()
        with guard(self):
            left = get_input(self, inputs, "left")
            require(self, isinstance(left, AudioSignal), "port 'left' takes audio")
            right, pan_in = inputs.get("right"), inputs.get("pan")
            require(
                self,
                right is None or isinstance(right, AudioSignal),
                "port 'right' takes audio",
            )
            warnings: list[str] = []
            pan = None
            if right is not None and pan_in is not None:
                warnings.append("both 'right' and 'pan' are connected; using 'right'")
            elif pan_in is not None:
                pan = _control(self, pan_in, "pan", hz=False)
            out, more = audio.stereo(left, right, pan)  # type: ignore[arg-type]
            self.last_warnings = tuple([*warnings, *more])
            return out


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


@register_node(
    family="leaves",
    icon="mdi.speaker",
    menu_path=("Sonification", "Output"),
    name="Speaker",
    feature="sonification",
)
class SpeakerNode(FunctionNode):
    """``[x: audio] -> audio`` -- the sink the Audio pane plays (the
    analog of a Plotter).

    The Audio pane lists Speakers only.  While **Active** is on the
    Speaker is a demand root: any change upstream re-evaluates it with
    the next automatic pass, and Run evaluates it.

    **Voices** ``mix`` sums a voiced sound into one; ``spread`` pans
    voice ``k`` of ``V`` to ``-1 + 2k / (V - 1)`` first, so the first
    voice sits hard left and the last hard right (ignored, with a
    warning, when the sound is already stereo).  The output is always
    unvoiced.  **Gain** scales it; **Normalize** then scales the peak to
    0.9.  Wire an **Audio Exporter** from the Speaker to save what you
    hear.
    """

    __slots__ = ("last_warnings",)

    #: Pinned cache policy: the pane plays the cached result.
    cache_policy_pinned: ClassVar[str | None] = "always"

    def __init__(self, title: str | None = None) -> None:
        super().__init__(title)
        #: Adjustment warnings from the most recent :meth:`evaluate`.
        self.last_warnings: tuple[str, ...] = ()

    def declare_ports(self) -> Iterable[Port]:
        return (Port("x", (_AUDIO,), doc="The sound to play"),)

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter("active", ParamKind.BOOL, True, label="Active"),
                Parameter(
                    "voices",
                    ParamKind.CHOICE,
                    "mix",
                    choices=["mix", "spread"],
                    label="Voices",
                ),
                Parameter(
                    "gain",
                    ParamKind.FLOAT,
                    1.0,
                    minimum=0.0,
                    maximum=4.0,
                    editor="dial",
                    label="Gain",
                ),
                Parameter("normalize", ParamKind.BOOL, True, label="Normalize"),
            )
        )

    @property
    def active(self) -> bool:
        """The demand-root flag: whether the Speaker is evaluated by
        every pass."""
        return bool(self.params["active"].value)

    def output_kind(self) -> Kind:
        return _AUDIO

    def evaluate(self, inputs: dict[str, object]) -> AudioSignal:
        self.last_warnings = ()
        with guard(self):
            sound = get_input(self, inputs, "x")
            require(self, isinstance(sound, AudioSignal), "port 'x' takes audio")
            warnings: list[str] = []
            if self.params["voices"].value == "spread":
                if sound.channels != 1:  # type: ignore[union-attr]
                    warnings.append("'spread' ignored: the sound is already stereo")
                    mixed = sound.mixdown()  # type: ignore[union-attr]
                else:
                    mixed = audio.stereo(sound, spread=True)[0].mixdown()  # type: ignore[arg-type]
            else:
                mixed = sound.mixdown()  # type: ignore[union-attr]
            samples = mixed.samples.astype(np.float64) * _num(self, "gain")
            if self.params["normalize"].value:
                samples = audio.normalize_peak(samples, 0.9)
            self.last_warnings = tuple(warnings)
            return AudioSignal(samples, mixed.sample_rate)


@register_node(
    family="leaves",
    icon="mdi.file-music",
    menu_path=("Sonification", "Output"),
    name="Audio Exporter",
    feature="sonification",
)
class AudioExporterNode(ExporterNode):
    """``[x?: audio] -> []`` -- write a sound to a WAV file.

    **Encoding** ``int16`` is the portable default; ``float32`` keeps the
    samples unquantized.  A voiced sound is mixed down to one file.
    """

    __slots__ = ()

    _DEFAULT_SUFFIX: ClassVar[str] = ".wav"

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "x",
                (_AUDIO,),
                optional=True,
                quiet=False,
                doc="The sound to write out",
            ),
        )

    def _format_params(self) -> tuple[Parameter, ...]:
        return (
            Parameter(
                "encoding",
                ParamKind.CHOICE,
                "int16",
                choices=["int16", "float32"],
                label="Encoding",
            ),
        )

    def _write(
        self, payload: object, path: Path, protected: Mapping[str, str]
    ) -> ExportResult:
        if not isinstance(payload, AudioSignal):
            self._fail(
                "the Audio Exporter takes an audio signal; got "
                f"{type(payload).__name__}"
            )
        self._guard(path, protected)
        voiced = payload.n_voices if payload.voices else 0
        payload = payload.mixdown()
        with atomic_target(path) as tmp:
            audio.write_wav(tmp, payload, str(self.params["encoding"].value))
        channels = "mono" if payload.channels == 1 else "stereo"
        note = f", {voiced} voices mixed down" if voiced else ""
        return ExportResult(
            f"{path} ({payload.duration:.2f} s, {payload.sample_rate} Hz, {channels}{note})",
            (path,),
        )

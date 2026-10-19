"""Animations: parameter drivers rendered to a movie (SCHEMA, "Animations").

An :class:`Animation` holds zero or more :class:`Driver`\\ s -- each
one parameter (or one VECTOR component) stepped over a linear range,
a start+delta+count progression, or an explicit value list --
combined into a frame sequence (nested / zipped / sequential,
:data:`COMBINE_MODES`) and rendered through ffmpeg; a render or
preview needs at least one driver, but an animation with none is a
legal, if inert, record. This module is pure and Qt-free: the value
math (:func:`driver_values`, :func:`frame_count`,
:func:`frame_assignments`), the write seam (:func:`apply_assignments`,
the same "skip when unchanged" convention :mod:`~.macros` uses),
construction-time validation (:func:`validate_animation`), the ffmpeg
command line (:func:`ffmpeg_command`, :func:`find_ffmpeg`), and the
session/YAML entry shape (:func:`animation_entry` /
:func:`checked_animation_entry` / :func:`animation_from_entry` -- the
same shape a headless CLI spec file uses).  Storage and id bookkeeping
live on :class:`~.graph.Graph`; the headless renderer and the GUI
editor are separate layers.

A driver's ``start``/``stop`` are stored already typed to match the
target parameter's own value type: a Python ``int`` for an INT range
(where ``steps`` is the stride passed to ``range()``), a Python
``float`` for a FLOAT or VECTOR-component range (where ``steps`` is
the inclusive step count passed to :func:`numpy.linspace`), or a
naive-UTC ISO-8601 ``str`` for a DATETIME range (also a step count). A
delta driver stores the same per-kind ``start`` typing (plus a CHOICE
member) alongside a ``delta`` increment and a ``steps`` frame count,
with ``stop`` always ``None`` -- each of its ``steps`` frames is
``start`` plus a multiple of ``delta``, checked and typed the same way
a range driver's own values are.  :func:`driver_values` dispatches on
the target :class:`~.params.Parameter`'s own kind, but
:func:`frame_count` -- deliberately kept graph-free, for a live frame-
count caption while a driver is still being edited -- infers the INT/
stride case from the stored Python type of ``start``/``stop`` instead
(a delta driver's length is simply its own ``steps``); every
:class:`Driver` this module itself constructs or restores
(:func:`animation_from_entry`) preserves that typing, so the two stay
consistent.
"""

from __future__ import annotations

import datetime
import itertools
import os
import shlex
import shutil
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np

from .errors import PvaError, SessionError, ValidationError
from .nodes.plotter import PlotterNode
from .params import ParamKind, Parameter

if TYPE_CHECKING:
    from .graph import Graph
    from .settings import Settings

__all__ = [
    "checked_pose_entry",
    "frames_kept",
    "frames_directory",
    "clear_frames",
    "DRIVER_RANGE_KINDS",
    "DRIVER_LIST_KINDS",
    "DRIVER_DELTA_KINDS",
    "WINDOW_KINDS",
    "COMBINE_MODES",
    "CODECS",
    "EXTERNAL_CODECS",
    "PIX_FMTS",
    "CODEC_PIX_FMTS",
    "CODEC_QUALITY",
    "DEFAULT_BITRATE",
    "BITRATE_RANGE",
    "Driver",
    "Assignment",
    "Animation",
    "driver_values",
    "frame_count",
    "frame_assignments",
    "apply_assignments",
    "validate_animation",
    "ffmpeg_command",
    "bundled_ffmpeg",
    "find_ffmpeg",
    "animation_entry",
    "checked_animation_entry",
    "animation_from_entry",
]

#: Parameter kinds a linear range driver may target.
DRIVER_RANGE_KINDS: frozenset[ParamKind] = frozenset(
    {
        ParamKind.INT,
        ParamKind.FLOAT,
        ParamKind.VECTOR,
        ParamKind.INTVECTOR,
        ParamKind.DATETIME,
        ParamKind.INTRANGE,
        ParamKind.RANGE,
    }
)

#: Parameter kinds an explicit value-list driver may target -- every
#: range-drivable kind, plus the kinds a range has no meaning for.
DRIVER_LIST_KINDS: frozenset[ParamKind] = DRIVER_RANGE_KINDS | {
    ParamKind.CHOICE,
    ParamKind.BOOL,
    ParamKind.NUMCHOICE,
}

#: Parameter kinds a delta driver (start + delta + count) may target --
#: every range-drivable kind, plus CHOICE (start choice + index delta
#: through the choice list); BOOL/NUMCHOICE stay list-only.
DRIVER_DELTA_KINDS: frozenset[ParamKind] = DRIVER_RANGE_KINDS | {ParamKind.CHOICE}

#: The kinds whose value is a fixed-length component tuple; a driver
#: targets one component of them.
_VECTOR_KINDS: frozenset[ParamKind] = frozenset(
    {ParamKind.VECTOR, ParamKind.INTVECTOR}
)

#: The window kinds -- INTRANGE and RANGE -- whose value is an
#: inclusive ``(lo, hi)`` pair rather than a scalar: a window driver's
#: ``start``/``stop`` (range mode) and each of its ``values`` (list
#: mode) are pairs too, each validated by the target parameter's own
#: :meth:`~.params.Parameter._validate` (:func:`driver_values`).
WINDOW_KINDS: frozenset[ParamKind] = frozenset({ParamKind.INTRANGE, ParamKind.RANGE})

#: The three ways an animation's drivers combine into a frame sequence
#: (:func:`frame_count` / :func:`frame_assignments`).
COMBINE_MODES: tuple[str, ...] = ("nested", "zipped", "sequential")

#: The ffmpeg video codecs an animation may render with.
CODECS: tuple[str, ...] = (
    "libopenh264",
    "libvpx-vp9",
    "libsvtav1",
    "prores_ks",
    "mpeg4",
    "libx264",
    "libx265",
)

#: Codecs the app's own bundled ffmpeg cannot encode (no libx264/libx265
#: in the LGPL build it ships); still selectable when an external ffmpeg
#: on PATH or the ``capture.ffmpeg`` setting supplies them.
EXTERNAL_CODECS: frozenset[str] = frozenset({"libx264", "libx265"})

#: The ffmpeg pixel formats an animation may render with.
PIX_FMTS: tuple[str, ...] = ("yuv420p", "yuv444p", "rgb24")

#: Per-codec narrowing of :data:`PIX_FMTS` -- a codec absent here
#: accepts any of them; libopenh264 encodes 4:2:0 only.
CODEC_PIX_FMTS: dict[str, tuple[str, ...]] = {"libopenh264": ("yuv420p",)}

#: Each codec's quality knob (:func:`ffmpeg_command`): ``"crf"`` (a
#: constant-quality scale via ``-crf``), ``"q"`` (a quantizer scale via
#: ``-q:v``, for a codec with no CRF concept), or ``"bitrate"``
#: (libopenh264's rate control is bitrate-based, not CRF).
CODEC_QUALITY: dict[str, str] = {
    "libopenh264": "bitrate",
    "libvpx-vp9": "crf",
    "libsvtav1": "crf",
    "prores_ks": "q",
    "mpeg4": "q",
    "libx264": "crf",
    "libx265": "crf",
}

#: libopenh264's default target bitrate, in Mbit/s (:class:`Animation`).
DEFAULT_BITRATE: float = 8.0

#: The legal range for :attr:`Animation.bitrate`, in Mbit/s.
BITRATE_RANGE: tuple[float, float] = (0.1, 200.0)

#: The ffmpeg video filter that pads odd frame dimensions up to even
#: (:func:`ffmpeg_command`); a no-op on frames that are already even.
_EVEN_PAD_FILTER: str = "pad=ceil(iw/2)*2:ceil(ih/2)*2"

#: The keys every animation entry carries, always (canonical order).
_ANIMATION_ENTRY_KEYS: tuple[str, ...] = (
    "id",
    "name",
    "plotter",
    "combine",
    "drivers",
    "width",
    "height",
    "fps",
    "codec",
    "crf",
    "bitrate",
    "pix_fmt",
    "extra_args",
    "output",
    "keep_frames",
    "encode",
    "camera",
    "camera_view",
)

#: The subset of :data:`_ANIMATION_ENTRY_KEYS` written by the saver but
#: optional on read -- a hand-written or older entry that omits one
#: means "constructor default" (the same rule ``session.py``'s
#: ``_NODE_KEYS`` follows for ``params``/``cache_policy``).
_OPTIONAL_ANIMATION_ENTRY_KEYS: frozenset[str] = frozenset(
    {"bitrate", "encode", "camera_view"}
)

#: The keys every driver entry carries, always (canonical order).
_DRIVER_ENTRY_KEYS: tuple[str, ...] = (
    "node",
    "param",
    "component",
    "mode",
    "start",
    "stop",
    "steps",
    "delta",
    "values",
)

#: The keys a non-null camera entry carries -- a plain dict-of-lists
#: shape (position / focal / up as 3-vectors, view_angle a float,
#: parallel a bool) matching ``CameraPose.pose_to_entry``'s own shape
#: (``base/plot3d.py``), so an animation's captured pose round-trips
#: through the same plain-data encoding a session/YAML file uses.
_CAMERA_ENTRY_KEYS: frozenset[str] = frozenset(
    {"position", "focal", "up", "view_angle", "parallel"}
)


# ---------------------------------------------------------------------------
# The records
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Driver:
    """One parameter (or one VECTOR component) stepped over a range, an
    explicit value list, or a start+delta+count progression.

    Parameters
    ----------
    node_id : int
        The target node's id.
    param : str
        The target parameter's name (a declared, non-port-wired
        parameter of ``node_id``).
    component : int or None
        The VECTOR component index this driver targets; ``None`` for
        every other kind (:func:`validate_animation`: required iff the
        parameter's kind is VECTOR).
    mode : "range", "delta", or "list"
        Linear range (:data:`DRIVER_RANGE_KINDS`), start+delta+count
        (:data:`DRIVER_DELTA_KINDS`), or explicit value list
        (:data:`DRIVER_LIST_KINDS`).
    start, stop : object
        Range mode: the inclusive endpoints, already typed to match the
        target parameter's value (``int`` for INT, ``float`` for FLOAT/
        VECTOR, an ISO-8601 ``str`` for DATETIME) -- see the module
        docstring.  For a window kind (:data:`WINDOW_KINDS`) each
        endpoint is itself an inclusive ``(lo, hi)`` pair -- a window
        driver moves from a start window to a stop window, never a
        single value.  Delta mode: ``start`` is the first value (the
        same per-kind typing as range mode's own ``start``, plus a
        CHOICE member) and ``stop`` is always ``None``.  Both ``None``
        in list mode.
    steps : int or None
        Range mode: the INT stride (``>= 1``, passed to ``range()``),
        the INTRANGE stride (``>= 1``, applied to whichever endpoint is
        driving -- see :func:`driver_values`), or the FLOAT/VECTOR/
        DATETIME/RANGE inclusive step count (``>= 2``, passed to
        :func:`numpy.linspace`).  Delta mode: the frame count (``>= 1``).
        ``None`` in list mode.
    delta : object
        Delta mode only: the increment added to ``start`` at each of
        ``steps`` frames -- an ``int`` for INT/CHOICE (an index step
        through the parameter's ``choices``), a ``float`` for FLOAT/
        VECTOR, seconds (a non-bool ``int``/``float``) for DATETIME, or
        a ``(dlo, dhi)`` pair (ints for INTRANGE, floats for RANGE) for
        a window kind.  Never zero.  ``None`` outside delta mode.
    values : tuple
        List mode only: the raw candidate values, each validated by
        :func:`driver_values` against the target parameter -- a window
        kind's candidates are ``(lo, hi)`` pairs.  ``()`` outside list
        mode.
    """

    node_id: int
    param: str
    component: int | None
    mode: Literal["range", "delta", "list"]
    start: Any
    stop: Any
    steps: int | None
    delta: Any = field(default=None, kw_only=True)
    values: tuple[Any, ...]


class Assignment(NamedTuple):
    """One parameter write: ``node_id``'s ``param`` (VECTOR
    ``component``, or ``None``) set to ``value`` -- one entry of one
    frame's :func:`frame_assignments` tuple, applied by
    :func:`apply_assignments`."""

    node_id: int
    param: str
    component: int | None
    value: Any


@dataclass(slots=True)
class Animation:
    """One saved animation: its drivers, combine mode, and render
    settings.

    Parameters
    ----------
    id : int
        The animation's id, unique within its owning
        :class:`~.graph.Graph` (a separate id space from node/group/
        note/macro ids).
    name : str
        Display name; unique within the owning graph
        (:func:`validate_animation`).
    plotter_id : int or None
        The target :class:`~.nodes.plotter.PlotterNode`'s id, or
        ``None`` for the graph's main Plotter.
    drivers : tuple of Driver
        Zero or more; a render or preview needs at least one
        (:func:`validate_animation`).
    combine : str
        One of :data:`COMBINE_MODES`.
    width, height : int
        The rendered frame size, in pixels; both must be even and
        positive.
    fps : int
        The output frame rate (``>= 1``).
    codec : str
        One of :data:`CODECS`.
    crf : int
        The codec's quality/quantizer setting (:func:`ffmpeg_command`),
        used when :data:`CODEC_QUALITY` maps ``codec`` to ``"crf"`` or
        ``"q"``.
    bitrate : float
        Target bitrate in Mbit/s for a codec whose quality knob is
        bitrate (libopenh264); ignored otherwise.
    pix_fmt : str
        One of :data:`PIX_FMTS`.
    extra_args : str
        Extra ffmpeg command-line arguments, shell-split
        (:func:`ffmpeg_command`) and appended just before the output
        path.
    output : str
        The output movie path; blank means "resolve to
        ``capture_directory(settings) / f'{name}.mp4'`` at render
        time" -- never stored resolved.
    keep_frames : bool
        Keep the rendered PNG frame sequence after assembly.
    encode : bool
        Assemble the frames into a movie with ffmpeg; ``False`` renders
        the PNG sequence only, which is then always kept.
    camera : dict or None
        A captured camera pose, or ``None`` to use the scene's own
        camera at render time -- the same plain-dict shape
        ``CameraPose.pose_to_entry`` produces (``base/plot3d.py``):
        ``{"position": [x, y, z], "focal": [x, y, z], "up": [x, y, z],
        "view_angle": float, "parallel": bool}``.
    camera_view : str or None
        The name of the saved camera view (``base/camera_views.py``)
        the pose in ``camera`` was taken from, or ``None`` for the live
        viewport.  The name is never checked against the store, so a
        session stays portable; the renderer resolves it at render time.
    """

    id: int
    name: str
    plotter_id: int | None
    drivers: tuple[Driver, ...]
    combine: str = "nested"
    width: int = 1280
    height: int = 720
    fps: int = 30
    codec: str = "libopenh264"
    crf: int = 18
    bitrate: float = DEFAULT_BITRATE
    pix_fmt: str = "yuv420p"
    extra_args: str = ""
    output: str = ""
    keep_frames: bool = False
    encode: bool = True
    camera: dict[str, Any] | None = None
    camera_view: str | None = None


# ---------------------------------------------------------------------------
# Value math
# ---------------------------------------------------------------------------


def _iso_to_epoch(iso: str) -> float:
    """A naive-UTC ISO-8601 string to epoch seconds (treated as UTC)."""
    dt = datetime.datetime.fromisoformat(iso).replace(tzinfo=datetime.UTC)
    return dt.timestamp()


def _epoch_to_iso(epoch: float) -> str:
    """Epoch seconds, rounded to whole seconds, to a naive-UTC ISO-8601
    string."""
    dt = datetime.datetime.fromtimestamp(round(epoch), tz=datetime.UTC)
    return dt.replace(tzinfo=None).isoformat(timespec="seconds")


def driver_values(driver: Driver, parameter: Parameter) -> tuple[Any, ...]:
    """The actual sequence of values ``driver`` produces against
    ``parameter``.

    List mode: each of ``driver.values``, validated by ``parameter``'s
    own validator (:meth:`~.params.Parameter._validate` -- the same
    side-effect-free seam ``base/param_ports.py`` uses to check a
    converted payload without committing it) -- except a VECTOR driver,
    whose entries are the *component*'s own scalar values (bounds-
    checked against ``parameter``'s shared per-component bounds), not
    full vector tuples: :func:`apply_assignments` does the component
    merge at apply time.

    Range mode: FLOAT and VECTOR-component drivers are
    ``numpy.linspace(start, stop, steps)`` (inclusive endpoints,
    ``steps >= 2``); DATETIME is the same linspace taken over epoch
    seconds, rounded to whole seconds and converted back to ISO
    strings; INT is ``range(start, stop + 1, steps)`` with ``steps``
    read as the stride (``>= 1``), inclusive of ``stop`` when it lands
    on the stride.  ``start``/``stop`` are checked against
    ``parameter``'s own bounds first (:meth:`~.params.Parameter.
    _check_bounds`) -- an out-of-bounds endpoint is refused, never
    clamped.

    Range mode over a window kind (:data:`WINDOW_KINDS`): ``start``/
    ``stop`` are ``(lo, hi)`` pairs, each normalized and bounds-checked
    through ``parameter``'s own :meth:`~.params.Parameter._validate`.
    RANGE treats ``steps`` as an inclusive step count (``>= 2``, like
    FLOAT): ``lo`` and ``hi`` each move on their own
    ``numpy.linspace``.  INTRANGE treats ``steps`` as a stride applied
    to whichever endpoint actually moves: when ``start``'s and
    ``stop``'s ``lo`` differ, ``lo`` steps from ``start``'s ``lo`` to
    ``stop``'s ``lo`` by that stride (ascending or descending, mirrored
    to match direction) and ``hi`` is interpolated by ``lo``'s actual
    fraction of travel between ``start``'s and ``stop``'s own ``hi``
    (rounded to the nearest int) -- not by step index, so a fixed-width
    window stays fixed-width even when the stride does not land exactly
    on ``stop``; when ``lo`` does not move (a growing/shrinking window
    held at a fixed ``lo``, e.g. a Read axis's radial window), ``hi``
    alone steps by the stride instead.  Every produced pair is
    re-validated through ``parameter._validate`` -- a pair whose ``lo``
    would end up greater than its ``hi`` is refused with the
    parameter's own message, never silently reordered.

    Delta mode: ``steps`` frames starting at ``start`` and adding
    ``delta`` each frame -- an INT/CHOICE increments by an integer (a
    CHOICE by walking ``parameter.choices`` that many entries at a
    time), FLOAT/VECTOR by a float, DATETIME by a number of seconds,
    and a window kind by a ``(dlo, dhi)`` pair added to ``start``'s own
    ``(lo, hi)``.  Every produced value is bounds-/shape-checked the
    same way range mode's own values are; a zero ``delta`` is refused,
    and a CHOICE delta that walks past either end of ``choices`` is
    refused rather than wrapping or clamping.

    Raises
    ------
    ValidationError
        An out-of-bounds or malformed value, a range whose ``steps``/
        stride is missing or too small, a delta driver with a missing/
        zero ``delta`` or a ``steps`` below 1, an empty value list, a
        VECTOR driver with no ``component``, or a kind/mode combination
        that is not drivable (:data:`DRIVER_RANGE_KINDS` /
        :data:`DRIVER_DELTA_KINDS` / :data:`DRIVER_LIST_KINDS`).
    """
    kind = parameter.kind
    if driver.mode == "delta":
        return _delta_driver_values(driver, parameter, kind)

    if driver.mode == "list":
        if not driver.values:
            raise ValidationError("animation: list driver needs at least one value")
        if kind not in DRIVER_LIST_KINDS:
            raise ValidationError(
                f"animation: {kind.name} parameters do not support list drivers"
            )
        if kind in _VECTOR_KINDS:
            if driver.component is None:
                raise ValidationError(
                    f"animation: {kind.name} driver requires a component"
                )
            integer = kind is ParamKind.INTVECTOR
            out: list[int | float] = []
            for value in driver.values:
                if isinstance(value, (bool, np.bool_)) or not isinstance(
                    value,
                    (int, np.integer)
                    if integer
                    else (int, float, np.integer, np.floating),
                ):
                    raise ValidationError(
                        f"animation: {kind.name} component value must be "
                        f"{'an integer' if integer else 'a real number'}, "
                        f"got {value!r}"
                    )
                num = int(value) if integer else float(value)
                parameter._check_bounds(num)
                out.append(num)
            return tuple(out)
        return tuple(parameter._validate(value) for value in driver.values)

    if driver.mode != "range":
        raise ValidationError(f"animation: unknown driver mode {driver.mode!r}")
    if kind not in DRIVER_RANGE_KINDS:
        raise ValidationError(
            f"animation: {kind.name} parameters do not support range drivers"
        )
    if kind in _VECTOR_KINDS and driver.component is None:
        raise ValidationError(f"animation: {kind.name} driver requires a component")

    if kind is ParamKind.INT or kind is ParamKind.INTVECTOR:
        stride = driver.steps
        if stride is None or stride < 1:
            raise ValidationError(
                f"animation: {kind.name} range driver stride must be >= 1"
            )
        parameter._check_bounds(driver.start)
        parameter._check_bounds(driver.stop)
        return tuple(range(int(driver.start), int(driver.stop) + 1, int(stride)))

    if kind is ParamKind.INTRANGE:
        stride = driver.steps
        if stride is None or stride < 1:
            raise ValidationError(
                f"animation: {kind.name} range driver stride must be >= 1"
            )
        lo0, hi0 = parameter._validate(driver.start)
        lo1, hi1 = parameter._validate(driver.stop)
        if lo0 == lo1:
            # A growing/shrinking window held at a fixed lo: hi alone
            # steps by the stride.
            his = (
                range(hi0, hi1 + 1, stride)
                if hi1 >= hi0
                else range(hi0, hi1 - 1, -stride)
            )
            pairs = [(lo0, hi) for hi in his]
        else:
            los = list(
                range(lo0, lo1 + 1, stride)
                if lo1 >= lo0
                else range(lo0, lo1 - 1, -stride)
            )
            span = lo1 - lo0
            pairs = [(lo, hi0 + round((hi1 - hi0) * (lo - lo0) / span)) for lo in los]
        return tuple(parameter._validate(pair) for pair in pairs)

    if kind is ParamKind.RANGE:
        steps = driver.steps
        if steps is None or steps < 2:
            raise ValidationError(
                f"animation: {kind.name} range driver needs steps >= 2"
            )
        lo0, hi0 = parameter._validate(driver.start)
        lo1, hi1 = parameter._validate(driver.stop)
        los = np.linspace(lo0, lo1, steps)
        his = np.linspace(hi0, hi1, steps)
        return tuple(
            parameter._validate((float(lo), float(hi))) for lo, hi in zip(los, his)
        )

    if kind is ParamKind.DATETIME:
        steps = driver.steps
        if steps is None or steps < 2:
            raise ValidationError("animation: DATETIME range driver needs steps >= 2")
        parameter._check_bounds(driver.start)
        parameter._check_bounds(driver.stop)
        start_epoch = _iso_to_epoch(driver.start)
        stop_epoch = _iso_to_epoch(driver.stop)
        epochs = np.linspace(start_epoch, stop_epoch, steps)
        return tuple(_epoch_to_iso(float(epoch)) for epoch in epochs)

    # FLOAT, or a VECTOR component (checked above: component is set).
    steps = driver.steps
    if steps is None or steps < 2:
        raise ValidationError(f"animation: {kind.name} range driver needs steps >= 2")
    parameter._check_bounds(driver.start)
    parameter._check_bounds(driver.stop)
    return tuple(float(x) for x in np.linspace(driver.start, driver.stop, steps))


def _as_delta_pair(delta: Any, kind: ParamKind) -> tuple[Any, Any]:
    """A window kind's ``delta`` -- a ``(dlo, dhi)`` pair, typed to
    match the kind (ints for INTRANGE, floats for RANGE)."""
    if not isinstance(delta, (tuple, list)) or len(delta) != 2:
        raise ValidationError(
            f"animation: {kind.name} delta must be a (dlo, dhi) pair"
        )
    dlo, dhi = delta
    if kind is ParamKind.INTRANGE:
        for value in (dlo, dhi):
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValidationError(
                    "animation: INTRANGE delta must be a pair of integers"
                )
        return int(dlo), int(dhi)
    for value in (dlo, dhi):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValidationError("animation: RANGE delta must be a pair of numbers")
    return float(dlo), float(dhi)


def _delta_driver_values(
    driver: Driver, parameter: Parameter, kind: ParamKind
) -> tuple[Any, ...]:
    """:func:`driver_values`'s delta-mode branch (a separate function
    for readability): ``driver.steps`` frames starting at
    ``driver.start`` and adding ``driver.delta`` each frame."""
    if kind not in DRIVER_DELTA_KINDS:
        raise ValidationError(
            f"animation: {kind.name} parameters do not support delta drivers"
        )
    if kind in _VECTOR_KINDS and driver.component is None:
        raise ValidationError(f"animation: {kind.name} driver requires a component")
    count = driver.steps
    if count is None or count < 1:
        raise ValidationError("animation: delta driver needs a count >= 1")
    delta = driver.delta
    if delta is None:
        raise ValidationError("animation: delta driver requires a delta")

    if kind is ParamKind.CHOICE:
        if isinstance(delta, bool) or not isinstance(delta, int):
            raise ValidationError("animation: CHOICE delta must be an integer")
        if delta == 0:
            raise ValidationError("animation: delta driver requires a nonzero delta")
        choices = parameter.choices
        if not choices:
            raise ValidationError(
                f"animation: parameter {driver.param!r} has no choices"
            )
        if driver.start not in choices:
            raise ValidationError(
                f"animation: delta driver start {driver.start!r} not in choices "
                f"{choices!r}"
            )
        i0 = choices.index(driver.start)
        out_choice: list[Any] = []
        for k in range(count):
            i = i0 + k * delta
            if not (0 <= i < len(choices)):
                raise ValidationError(
                    "animation: delta driver runs past the choice list"
                )
            out_choice.append(choices[i])
        return tuple(out_choice)

    if kind in WINDOW_KINDS:
        lo0, hi0 = parameter._validate(driver.start)
        dlo, dhi = _as_delta_pair(delta, kind)
        if dlo == 0 and dhi == 0:
            raise ValidationError("animation: delta driver requires a nonzero delta")
        convert = int if kind is ParamKind.INTRANGE else float
        out_pairs = [
            parameter._validate((convert(lo0 + k * dlo), convert(hi0 + k * dhi)))
            for k in range(count)
        ]
        return tuple(out_pairs)

    if kind is ParamKind.DATETIME:
        if isinstance(delta, bool) or not isinstance(delta, (int, float)):
            raise ValidationError(
                "animation: DATETIME delta must be a number of seconds"
            )
        if delta == 0:
            raise ValidationError("animation: delta driver requires a nonzero delta")
        parameter._check_bounds(driver.start)
        start_epoch = _iso_to_epoch(driver.start)
        out_dt: list[str] = []
        for k in range(count):
            iso = _epoch_to_iso(start_epoch + k * delta)
            parameter._check_bounds(iso)
            out_dt.append(iso)
        return tuple(out_dt)

    if kind is ParamKind.INT or kind is ParamKind.INTVECTOR:
        if isinstance(delta, bool) or not isinstance(delta, int):
            raise ValidationError(f"animation: {kind.name} delta must be an integer")
        if delta == 0:
            raise ValidationError("animation: delta driver requires a nonzero delta")
        parameter._check_bounds(driver.start)
        out_int: list[int] = []
        for k in range(count):
            value = int(driver.start) + k * delta
            parameter._check_bounds(value)
            out_int.append(value)
        return tuple(out_int)

    # FLOAT, or a VECTOR component (checked above: component is set).
    if isinstance(delta, bool) or not isinstance(delta, (int, float)):
        raise ValidationError("animation: delta must be a number")
    if delta == 0:
        raise ValidationError("animation: delta driver requires a nonzero delta")
    parameter._check_bounds(driver.start)
    out_float: list[float] = []
    for k in range(count):
        value = float(driver.start) + k * float(delta)
        parameter._check_bounds(value)
        out_float.append(value)
    return tuple(out_float)


def _driver_length(driver: Driver) -> int:
    """``driver``'s own frame count, without consulting the graph
    (:func:`frame_count`'s per-driver building block).

    List mode: ``len(driver.values)``.  Delta mode: ``driver.steps``
    itself is the frame count (``0`` when unset).  Range mode infers
    the INT/stride case from the stored Python type of ``start``/
    ``stop``, and a pair-typed ``start``/``stop`` whose elements are
    ints (not bools) from the INTRANGE stride case (mirroring
    :func:`driver_values`'s own lo-driven/hi-driven choice); a float-
    element pair is the RANGE step-count case (see the module
    docstring) -- the same convention every :class:`Driver`-
    constructing path in this module upholds, so this agrees with
    :func:`driver_values`'s own (authoritative, :class:`~.params.
    Parameter`-kind-based) dispatch on any driver this module built.
    """
    if driver.mode == "list":
        return len(driver.values)
    if driver.mode == "delta":
        return driver.steps if driver.steps is not None else 0
    start, stop, steps = driver.start, driver.stop, driver.steps
    if (
        isinstance(start, (tuple, list))
        and len(start) == 2
        and isinstance(stop, (tuple, list))
        and len(stop) == 2
    ):
        (lo0, hi0), (lo1, hi1) = start, stop
        if (
            isinstance(lo0, int)
            and not isinstance(lo0, bool)
            and isinstance(lo1, int)
            and not isinstance(lo1, bool)
        ):
            stride = steps if steps and steps > 0 else 1
            if lo0 != lo1:
                rng = (
                    range(lo0, lo1 + 1, stride)
                    if lo1 >= lo0
                    else range(lo0, lo1 - 1, -stride)
                )
            else:
                rng = (
                    range(hi0, hi1 + 1, stride)
                    if hi1 >= hi0
                    else range(hi0, hi1 - 1, -stride)
                )
            return len(rng)
        return steps if steps is not None else 0
    is_int_range = (
        isinstance(start, int)
        and not isinstance(start, bool)
        and isinstance(stop, int)
        and not isinstance(stop, bool)
    )
    if is_int_range:
        stride = steps if steps and steps > 0 else 1
        return len(range(start, stop + 1, stride))
    return steps if steps is not None else 0


def frame_count(anim: Animation) -> int:
    """The number of frames ``anim`` renders.

    Nested: the product of each driver's own frame count.  Zipped: the
    common length -- this function assumes the drivers already agree
    (:func:`validate_animation` is the actual gate for a mismatch; a
    caller that has not validated ``anim`` gets the first driver's
    length here, not an error).  Sequential: the sum of each driver's
    frame count.  Zero drivers is zero frames.
    """
    if not anim.drivers:
        return 0
    lengths = [_driver_length(driver) for driver in anim.drivers]
    if anim.combine == "zipped":
        return lengths[0]
    if anim.combine == "sequential":
        return sum(lengths)
    total = 1
    for length in lengths:
        total *= length
    return total


def _driver_assignments(driver: Driver, graph: Graph) -> tuple[Assignment, ...]:
    node = graph.node(driver.node_id)
    parameter = node.params[driver.param]
    values = driver_values(driver, parameter)
    return tuple(
        Assignment(driver.node_id, driver.param, driver.component, value)
        for value in values
    )


def frame_assignments(anim: Animation, graph: Graph) -> list[tuple[Assignment, ...]]:
    """One tuple of :class:`Assignment`\\ s per output frame, combined
    per ``anim.combine``.

    Nested: :func:`itertools.product` over each driver's own assignment
    list, the first driver outermost (slowest-varying). Zipped:
    :func:`zip` over each driver's list (equal length required --
    checked defensively here too, though :func:`validate_animation` is
    the primary gate). Sequential: driver 1's frames with every other
    driver held at its own first value, then driver 2's frames with driver
    1 held at its own last value and drivers 3+ at their first, and so
    on. Every combo lists its assignments in driver-declaration order,
    regardless of combine mode.
    """
    per_driver = [_driver_assignments(driver, graph) for driver in anim.drivers]
    if not per_driver:
        return []

    if anim.combine == "nested":
        return list(itertools.product(*per_driver))

    if anim.combine == "zipped":
        lengths = {len(s) for s in per_driver}
        if len(lengths) > 1:
            raise ValidationError(
                "animation: zipped drivers must all have the same frame count"
            )
        return list(zip(*per_driver))

    if anim.combine == "sequential":
        n = len(per_driver)
        frames: list[tuple[Assignment, ...]] = []
        for i, driver_assignments in enumerate(per_driver):
            for assignment in driver_assignments:
                combo = []
                for j in range(n):
                    if j == i:
                        combo.append(assignment)
                    elif j < i:
                        combo.append(per_driver[j][-1])
                    else:
                        combo.append(per_driver[j][0])
                frames.append(tuple(combo))
        return frames

    raise ValidationError(f"animation: unknown combine mode {anim.combine!r}")


def apply_assignments(graph: Graph, assignments: Iterable[Assignment]) -> None:
    """Write every assignment to its target parameter (the same seam
    :class:`~_pva.controllers.macros.MacroController.fire` uses).

    A VECTOR assignment (``component`` set) is merged into a tuple copy
    of the parameter's current :attr:`~.params.Parameter.effective`
    value with that component replaced; every other assignment writes
    its value directly. :meth:`~.params.Parameter.set` is skipped
    entirely when the new value already equals :attr:`~.params.
    Parameter.effective` (no redundant dirtying/re-evaluation).
    """
    for assignment in assignments:
        node = graph.node(assignment.node_id)
        param = node.params[assignment.param]
        if assignment.component is not None:
            components = list(param.effective)
            components[assignment.component] = assignment.value
            new_value: Any = tuple(components)
        else:
            new_value = assignment.value
        if new_value == param.effective:
            continue
        param.set(new_value)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_animation(graph: Graph, anim: Animation) -> None:
    """Validate ``anim`` before it is stored (:meth:`~.graph.Graph.
    add_animation` / :meth:`~.graph.Graph.update_animation`).

    Raises
    ------
    ValidationError
        ``name`` is blank or already used by another animation in
        ``graph`` (excluding ``anim``'s own id); ``plotter_id`` is
        given but not a :class:`~.nodes.plotter.PlotterNode`; a
        driver's node/param does not exist, is not a declared (non-
        port-wired) parameter, has a kind/mode combination that is not
        drivable, is missing (or wrongly carries) a VECTOR
        ``component``, or has an out-of-bounds/degenerate range, a
        missing/zero delta, or an empty value list; a window kind's
        range or delta driver whose width varies while the parameter
        is width-locked; zipped drivers disagree on frame count;
        ``width``/``height`` are not even and positive; ``fps`` < 1;
        ``codec``/``pix_fmt`` are not a legal choice; ``pix_fmt`` is
        not one ``codec`` can encode (:data:`CODEC_PIX_FMTS`);
        ``bitrate`` is out of :data:`BITRATE_RANGE`; ``camera_view`` is a
        blank string; or there are
        drivers and the resulting frame count is 0.  Zero drivers is
        legal (a render or preview needs at least one, but that is
        their own gate, not this one's).
    """
    if not anim.name or not anim.name.strip():
        raise ValidationError("animation: name must be non-empty")
    if anim.camera_view is not None and not anim.camera_view.strip():
        raise ValidationError("animation: camera_view must be a name or None")
    for other in graph.animations():
        if other.id != anim.id and other.name == anim.name:
            raise ValidationError(f"animation: name {anim.name!r} already in use")

    if anim.plotter_id is not None:
        if anim.plotter_id not in graph:
            raise ValidationError(f"animation: unknown plotter node {anim.plotter_id}")
        if not isinstance(graph.node(anim.plotter_id), PlotterNode):
            raise ValidationError(f"animation: node {anim.plotter_id} is not a Plotter")

    driver_lengths: list[int] = []
    for driver in anim.drivers:
        if driver.node_id not in graph:
            raise ValidationError(
                f"animation: driver targets unknown node {driver.node_id}"
            )
        node = graph.node(driver.node_id)
        if driver.param not in node.params:
            raise ValidationError(
                f"animation: node {driver.node_id} has no parameter {driver.param!r}"
            )
        parameter = node.params[driver.param]
        if parameter not in node.params.declared:
            raise ValidationError(
                f"animation: parameter {driver.param!r} is not a declared parameter"
            )
        if parameter.is_wired:
            raise ValidationError(
                f"animation: parameter {driver.param!r} is driven by a connected port"
            )
        kind = parameter.kind

        if driver.mode == "range" and kind not in DRIVER_RANGE_KINDS:
            raise ValidationError(
                f"animation: {kind.name} parameters do not support range drivers"
            )
        if driver.mode == "delta" and kind not in DRIVER_DELTA_KINDS:
            raise ValidationError(
                f"animation: {kind.name} parameters do not support delta drivers"
            )
        if driver.mode == "list" and kind not in DRIVER_LIST_KINDS:
            raise ValidationError(
                f"animation: {kind.name} parameters do not support list drivers"
            )
        if driver.mode not in ("range", "delta", "list"):
            raise ValidationError(f"animation: unknown driver mode {driver.mode!r}")

        if kind in _VECTOR_KINDS:
            if driver.component is None:
                raise ValidationError(
                    f"animation: {kind.name} driver requires a component"
                )
            assert parameter.length is not None
            if not (0 <= driver.component < parameter.length):
                raise ValidationError(
                    f"animation: component {driver.component} out of range "
                    f"[0, {parameter.length})"
                )
        elif driver.component is not None:
            raise ValidationError(f"animation: {kind.name} drivers take no component")

        if driver.mode == "range":
            # A window driver's start == stop is a legitimate, if
            # static, one-frame window (e.g. a freshly seeded driver on
            # a Read axis whose default is already the full extent) --
            # frame_count's own >= 1 check below is the real gate.  A
            # window driver may also legitimately run lo-descending
            # (the window sliding backward) or hi-only (a fixed lo
            # growing window), so the plain start < stop ordering only
            # applies to a scalar range too.
            if kind not in WINDOW_KINDS:
                if driver.start == driver.stop:
                    raise ValidationError(
                        "animation: range driver is degenerate (start == stop)"
                    )
                if driver.start > driver.stop:
                    raise ValidationError(
                        "animation: range driver requires start < stop"
                    )
            if kind in WINDOW_KINDS and parameter.lock:
                start_pair = parameter._validate(driver.start)
                stop_pair = parameter._validate(driver.stop)
                if (start_pair[1] - start_pair[0]) != (stop_pair[1] - stop_pair[0]):
                    raise ValidationError(
                        f"animation: parameter {driver.param!r} is width-locked; "
                        "driver start and stop must have the same width"
                    )
        elif driver.mode == "delta":
            if driver.delta is None:
                raise ValidationError("animation: delta driver requires a delta")
            if driver.steps is None or driver.steps < 1:
                raise ValidationError("animation: delta driver needs a count >= 1")
            zero_delta = driver.delta == 0 or (
                isinstance(driver.delta, (tuple, list))
                and len(driver.delta) == 2
                and driver.delta[0] == 0
                and driver.delta[1] == 0
            )
            if zero_delta:
                raise ValidationError(
                    "animation: delta driver requires a nonzero delta"
                )
            if kind in WINDOW_KINDS and parameter.lock:
                if not (isinstance(driver.delta, (tuple, list)) and len(driver.delta) == 2):
                    raise ValidationError(
                        f"animation: {kind.name} delta must be a (dlo, dhi) pair"
                    )
                dlo, dhi = driver.delta
                if dlo != dhi:
                    raise ValidationError(
                        f"animation: parameter {driver.param!r} is width-locked; "
                        "delta driver dlo and dhi must be equal"
                    )
        elif not driver.values:
            raise ValidationError("animation: list driver needs at least one value")

        # driver_values re-checks bounds/shape and is the source of
        # truth for this driver's own frame count.
        values = driver_values(driver, parameter)
        driver_lengths.append(len(values))

    if anim.combine not in COMBINE_MODES:
        raise ValidationError(f"animation: unknown combine mode {anim.combine!r}")
    if anim.combine == "zipped" and len(set(driver_lengths)) > 1:
        raise ValidationError(
            "animation: zipped drivers must all have the same frame count"
        )

    if anim.width <= 0 or anim.width % 2:
        raise ValidationError(
            f"animation: width must be a positive even number, got {anim.width}"
        )
    if anim.height <= 0 or anim.height % 2:
        raise ValidationError(
            f"animation: height must be a positive even number, got {anim.height}"
        )
    if anim.fps < 1:
        raise ValidationError(f"animation: fps must be >= 1, got {anim.fps}")
    if anim.codec not in CODECS:
        raise ValidationError(f"animation: unknown codec {anim.codec!r}")
    if anim.pix_fmt not in PIX_FMTS:
        raise ValidationError(f"animation: unknown pixel format {anim.pix_fmt!r}")
    allowed_pix_fmts = CODEC_PIX_FMTS.get(anim.codec)
    if allowed_pix_fmts is not None and anim.pix_fmt not in allowed_pix_fmts:
        raise ValidationError(
            f"animation: codec {anim.codec!r} encodes only "
            f"{'/'.join(allowed_pix_fmts)}, got pixel format {anim.pix_fmt!r}"
        )
    if isinstance(anim.bitrate, bool) or not (
        BITRATE_RANGE[0] <= anim.bitrate <= BITRATE_RANGE[1]
    ):
        raise ValidationError(
            f"animation: bitrate must be between {BITRATE_RANGE[0]} and "
            f"{BITRATE_RANGE[1]} Mbit/s, got {anim.bitrate!r}"
        )
    if anim.drivers and frame_count(anim) < 1:
        raise ValidationError("animation: resulting frame count must be >= 1")


# ---------------------------------------------------------------------------
# ffmpeg
# ---------------------------------------------------------------------------


def _quality_args(anim: Animation) -> list[str]:
    """``anim``'s codec-appropriate quality flags (:data:`CODEC_QUALITY`):
    ``-b:v`` for a bitrate-controlled codec (libopenh264), ``-q:v`` for a
    quantizer-scale codec (``prores_ks`` / ``mpeg4``), or ``-crf`` for a
    constant-quality codec -- ``libvpx-vp9`` additionally needs ``-b:v
    0`` alongside ``-crf`` to put it in true constant-quality mode
    (otherwise it targets a bitrate cap instead)."""
    quality = CODEC_QUALITY.get(anim.codec, "crf")
    if quality == "bitrate":
        return ["-b:v", f"{anim.bitrate:g}M"]
    if quality == "q":
        return ["-q:v", str(anim.crf)]
    if anim.codec == "libvpx-vp9":
        return ["-crf", str(anim.crf), "-b:v", "0"]
    return ["-crf", str(anim.crf)]


def frames_kept(anim: Animation) -> bool:
    """Whether ``anim``'s rendered frame sequence is kept: when asked
    for, and always when no movie is assembled."""
    return anim.keep_frames or not anim.encode


def frames_directory(out: Path) -> Path:
    """The kept-frames sibling folder for the movie path ``out``:
    ``<movie stem>-frames`` beside it."""
    return out.with_name(f"{out.stem}-frames")


def clear_frames(directory: Path) -> int:
    """Remove every ``frame-<digits>.png`` directly inside ``directory``
    (other files are untouched), creating the folder when missing.
    Returns the number of frames removed."""
    directory.mkdir(parents=True, exist_ok=True)
    removed = 0
    for path in directory.glob("frame-[0-9]*.png"):
        path.unlink()
        removed += 1
    return removed


def ffmpeg_command(
    ffmpeg: str, anim: Animation, frames_dir: Path, out: Path
) -> list[str]:
    """The ffmpeg command line that assembles ``frames_dir``'s
    ``frame-%05d.png`` sequence into ``out``.

    ``anim.extra_args`` is shell-split (:func:`shlex.split`) and
    appended just before ``out``. The quality flags come from
    :func:`_quality_args`: ``-b:v`` for libopenh264 (:attr:`Animation.
    bitrate`), ``-q:v`` for a quantizer-scale codec (``prores_ks`` /
    ``mpeg4``), and ``-crf`` for every other codec (:data:`CODEC_QUALITY`).

    Every frame passes through :data:`_EVEN_PAD_FILTER`, which pads
    odd frame dimensions up to even.  A letterboxed LOS/FOV view can
    render at a width the animation's own even ``width`` never saw,
    and chroma-subsampled pixel formats (``yuv420p``) make the encoder
    reject odd sizes outright; the pad is a no-op on even frames.
    """
    return [
        ffmpeg,
        "-y",
        "-framerate",
        str(anim.fps),
        "-i",
        str(frames_dir / "frame-%05d.png"),
        "-vf",
        _EVEN_PAD_FILTER,
        "-c:v",
        anim.codec,
        *_quality_args(anim),
        "-pix_fmt",
        anim.pix_fmt,
        *shlex.split(anim.extra_args),
        str(out),
    ]


def bundled_ffmpeg() -> Path | None:
    """The ffmpeg executable PyInstaller collected into the frozen
    app's own bundle (``deploy/pva.spec``), or ``None`` when this
    process is not a frozen app or the executable is not there.

    A frozen app's ``sys._MEIPASS`` is the bundle's own resource
    directory (a macOS ``.app``'s ``Contents/Frameworks``, a Linux
    onedir build's ``_internal``); the spec places the collected
    ffmpeg launcher directly under it, beside the app's other
    top-level binaries.
    """
    if not getattr(sys, "frozen", False):
        return None
    meipass = getattr(sys, "_MEIPASS", None)
    if not meipass:
        return None
    exe = Path(meipass) / "ffmpeg"
    if exe.is_file() and os.access(exe, os.X_OK):
        return exe
    return None


def find_ffmpeg(settings: Settings) -> str:
    """Resolve the ffmpeg executable to render with.

    Preference order: the ``capture.ffmpeg`` setting when non-blank,
    else the ffmpeg bundled inside a frozen app (:func:`bundled_ffmpeg`),
    else the ``imageio-ffmpeg`` package's own resolver (import- and
    RuntimeError-guarded -- the package may not be installed, or, in a
    frozen app that reaches this far, it finds no binary of its own to
    resolve), else whatever ``ffmpeg`` is on ``PATH``.

    Raises
    ------
    PvaError
        No ffmpeg executable can be found by any of the four routes.
    """
    configured = str(settings.get("capture.ffmpeg")).strip()
    if configured:
        return configured
    bundled = bundled_ffmpeg()
    if bundled is not None:
        return str(bundled)
    try:
        import imageio_ffmpeg
    except ImportError:
        pass
    else:
        try:
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except RuntimeError:
            exe = None
        if exe:
            return exe
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise PvaError(
        "ffmpeg not found (set the capture.ffmpeg setting or install ffmpeg on PATH)"
    )


# ---------------------------------------------------------------------------
# Entries (session / YAML spec shape)
# ---------------------------------------------------------------------------


def _pair_to_list(value: Any) -> Any:
    """A window driver's ``(lo, hi)`` tuple to a YAML/JSON-safe list;
    any other value (scalar, str, ``None``) is passed through unchanged."""
    if isinstance(value, tuple) and len(value) == 2:
        return list(value)
    return value


def _list_to_pair(value: Any) -> Any:
    """The inverse of :func:`_pair_to_list`: a 2-list back to a tuple;
    any other value is passed through unchanged."""
    if isinstance(value, list) and len(value) == 2:
        return tuple(value)
    return value


def _driver_entry(driver: Driver) -> dict[str, Any]:
    return {
        "node": driver.node_id,
        "param": driver.param,
        "component": driver.component,
        "mode": driver.mode,
        "start": _pair_to_list(driver.start),
        "stop": _pair_to_list(driver.stop),
        "steps": driver.steps,
        "delta": _pair_to_list(driver.delta),
        "values": [_pair_to_list(value) for value in driver.values],
    }


def animation_entry(anim: Animation) -> dict[str, Any]:
    """``anim``'s session/YAML entry (canonical key order; every key
    present). Also the shape a headless-mode animation spec file uses,
    self-describing enough to reconstruct the :class:`Animation` given
    only its owning graph (for :func:`validate_animation`)."""
    return {
        "id": anim.id,
        "name": anim.name,
        "plotter": anim.plotter_id,
        "combine": anim.combine,
        "drivers": [_driver_entry(driver) for driver in anim.drivers],
        "width": anim.width,
        "height": anim.height,
        "fps": anim.fps,
        "codec": anim.codec,
        "crf": anim.crf,
        "bitrate": anim.bitrate,
        "pix_fmt": anim.pix_fmt,
        "extra_args": anim.extra_args,
        "output": anim.output,
        "keep_frames": anim.keep_frames,
        "encode": anim.encode,
        "camera": None if anim.camera is None else dict(anim.camera),
        "camera_view": anim.camera_view,
    }


def checked_pose_entry(entry: Any, where: str) -> dict[str, Any]:
    """Validate a camera pose entry (``position``, ``focal``, ``up``,
    ``view_angle``, ``parallel``); ``where`` prefixes every message."""
    if not isinstance(entry, dict) or set(entry) != _CAMERA_ENTRY_KEYS:
        raise SessionError(
            f"{where}: 'camera' must be a mapping with keys "
            f"{sorted(_CAMERA_ENTRY_KEYS)}; got {entry!r}"
        )
    for key in ("position", "focal", "up"):
        value = entry[key]
        if (
            not isinstance(value, list)
            or len(value) != 3
            or not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) for v in value
            )
        ):
            raise SessionError(
                f"{where}: camera {key!r} must be a 3-list of "
                f"numbers; got {value!r}"
            )
    view_angle = entry["view_angle"]
    if isinstance(view_angle, bool) or not isinstance(view_angle, (int, float)):
        raise SessionError(
            f"{where}: camera 'view_angle' must be a number; "
            f"got {view_angle!r}"
        )
    parallel = entry["parallel"]
    if not isinstance(parallel, bool):
        raise SessionError(
            f"{where}: camera 'parallel' must be a bool; got {parallel!r}"
        )
    return entry


def _checked_window_value(value: Any, anim_id: Any, what: str) -> None:
    """Shape-check a driver ``start``/``stop``/``values`` entry that is a
    list -- a window driver's endpoint or candidate, which must be
    exactly two non-bool numbers.  A non-list value (a scalar/str/
    ``None`` scalar driver entry) is not this function's concern; kind/
    parameter-specific checks are :func:`validate_animation`'s job.
    """
    if isinstance(value, list) and (
        len(value) != 2
        or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in value
        )
    ):
        raise SessionError(
            f"animation {anim_id}: driver {what} must be a 2-list of numbers; "
            f"got {value!r}"
        )


def _checked_driver_entry(entry: Any, anim_id: Any) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise SessionError(
            f"animation {anim_id}: driver entry must be a mapping; got "
            f"{type(entry).__name__}: {entry!r}"
        )
    for key in _DRIVER_ENTRY_KEYS:
        if key not in entry:
            raise SessionError(
                f"animation {anim_id}: driver entry missing key {key!r}: {entry!r}"
            )
    node_id = entry["node"]
    if isinstance(node_id, bool) or not isinstance(node_id, int):
        raise SessionError(
            f"animation {anim_id}: driver 'node' must be an integer; got {node_id!r}"
        )
    param = entry["param"]
    if not isinstance(param, str) or not param:
        raise SessionError(
            f"animation {anim_id}: driver 'param' must be a non-empty string; "
            f"got {param!r}"
        )
    component = entry["component"]
    if component is not None and (
        isinstance(component, bool) or not isinstance(component, int)
    ):
        raise SessionError(
            f"animation {anim_id}: driver 'component' must be an integer or "
            f"null; got {component!r}"
        )
    mode = entry["mode"]
    if mode not in ("range", "delta", "list"):
        raise SessionError(
            f"animation {anim_id}: driver 'mode' must be 'range', 'delta', or "
            f"'list'; got {mode!r}"
        )
    steps = entry["steps"]
    if steps is not None and (isinstance(steps, bool) or not isinstance(steps, int)):
        raise SessionError(
            f"animation {anim_id}: driver 'steps' must be an integer or null; "
            f"got {steps!r}"
        )
    _checked_window_value(entry["start"], anim_id, "'start'")
    _checked_window_value(entry["stop"], anim_id, "'stop'")
    delta = entry["delta"]
    _checked_window_value(delta, anim_id, "'delta'")
    if delta is not None and not isinstance(delta, list) and (
        isinstance(delta, bool) or not isinstance(delta, (int, float))
    ):
        raise SessionError(
            f"animation {anim_id}: driver 'delta' must be a number, a 2-list "
            f"of numbers, or null; got {delta!r}"
        )
    values = entry["values"]
    if not isinstance(values, list):
        raise SessionError(
            f"animation {anim_id}: driver 'values' must be a list; got "
            f"{type(values).__name__}"
        )
    for value in values:
        _checked_window_value(value, anim_id, "'values' entry")
    return entry


def checked_animation_entry(entry: Any) -> dict[str, Any]:
    """Validate one animation entry's shape (keys, types, and choice
    membership for ``combine``/``codec``/``pix_fmt``) -- the same
    shape check for a session-loaded entry and a headless-mode YAML
    spec file.

    Raises
    ------
    SessionError
        On a missing/wrongly typed key, an out-of-choice ``combine``/
        ``codec``/``pix_fmt``, or a malformed driver/camera sub-entry.
        Semantic checks (unknown node/param, drivable kind, bounds,
        ...) are :func:`validate_animation`'s job, not this one's.
    """
    if not isinstance(entry, dict):
        raise SessionError(
            f"animation entry must be a mapping; got {type(entry).__name__}: {entry!r}"
        )
    for key in _ANIMATION_ENTRY_KEYS:
        if key not in entry and key not in _OPTIONAL_ANIMATION_ENTRY_KEYS:
            raise SessionError(f"animation entry missing key {key!r}: {entry!r}")
    anim_id = entry["id"]
    if isinstance(anim_id, bool) or not isinstance(anim_id, int):
        raise SessionError(f"animation id must be an integer; got {anim_id!r}")
    name = entry["name"]
    if not isinstance(name, str) or not name:
        raise SessionError(
            f"animation {anim_id}: 'name' must be a non-empty string; got {name!r}"
        )
    plotter = entry["plotter"]
    if plotter is not None and (
        isinstance(plotter, bool) or not isinstance(plotter, int)
    ):
        raise SessionError(
            f"animation {anim_id}: 'plotter' must be an integer or null; "
            f"got {plotter!r}"
        )
    combine = entry["combine"]
    if combine not in COMBINE_MODES:
        raise SessionError(
            f"animation {anim_id}: 'combine' must be one of {COMBINE_MODES}; "
            f"got {combine!r}"
        )
    drivers = entry["drivers"]
    if not isinstance(drivers, list):
        raise SessionError(
            f"animation {anim_id}: 'drivers' must be a list; got {type(drivers).__name__}"
        )
    for driver_entry in drivers:
        _checked_driver_entry(driver_entry, anim_id)
    for key in ("width", "height", "fps", "crf"):
        value = entry[key]
        if isinstance(value, bool) or not isinstance(value, int):
            raise SessionError(
                f"animation {anim_id}: {key!r} must be an integer; got {value!r}"
            )
    if "bitrate" in entry:
        bitrate = entry["bitrate"]
        if isinstance(bitrate, bool) or not isinstance(bitrate, (int, float)):
            raise SessionError(
                f"animation {anim_id}: 'bitrate' must be a number; got {bitrate!r}"
            )
    codec = entry["codec"]
    if codec not in CODECS:
        raise SessionError(
            f"animation {anim_id}: 'codec' must be one of {CODECS}; got {codec!r}"
        )
    pix_fmt = entry["pix_fmt"]
    if pix_fmt not in PIX_FMTS:
        raise SessionError(
            f"animation {anim_id}: 'pix_fmt' must be one of {PIX_FMTS}; got {pix_fmt!r}"
        )
    for key in ("extra_args", "output"):
        value = entry[key]
        if not isinstance(value, str):
            raise SessionError(
                f"animation {anim_id}: {key!r} must be a string; got {value!r}"
            )
    keep_frames = entry["keep_frames"]
    if not isinstance(keep_frames, bool):
        raise SessionError(
            f"animation {anim_id}: 'keep_frames' must be a bool; got {keep_frames!r}"
        )
    if "encode" in entry and not isinstance(entry["encode"], bool):
        raise SessionError(
            f"animation {anim_id}: 'encode' must be a bool; got {entry['encode']!r}"
        )
    camera = entry["camera"]
    if camera is not None:
        checked_pose_entry(camera, f"animation {anim_id}")
    camera_view = entry.get("camera_view")
    if "camera_view" in entry and camera_view is not None:
        if not isinstance(camera_view, str) or not camera_view:
            raise SessionError(
                f"animation {anim_id}: 'camera_view' must be a non-empty "
                f"string or null; got {camera_view!r}"
            )
    return entry


def animation_from_entry(entry: dict[str, Any]) -> Animation:
    """Reconstruct an :class:`Animation` from an already-checked entry
    (:func:`checked_animation_entry`)."""
    drivers = tuple(
        Driver(
            node_id=driver_entry["node"],
            param=driver_entry["param"],
            component=driver_entry["component"],
            mode=driver_entry["mode"],
            start=_list_to_pair(driver_entry["start"]),
            stop=_list_to_pair(driver_entry["stop"]),
            steps=driver_entry["steps"],
            delta=_list_to_pair(driver_entry["delta"]),
            values=tuple(_list_to_pair(v) for v in driver_entry["values"]),
        )
        for driver_entry in entry["drivers"]
    )
    camera = entry["camera"]
    return Animation(
        id=entry["id"],
        name=entry["name"],
        plotter_id=entry["plotter"],
        drivers=drivers,
        combine=entry["combine"],
        width=entry["width"],
        height=entry["height"],
        fps=entry["fps"],
        codec=entry["codec"],
        crf=entry["crf"],
        bitrate=float(entry.get("bitrate", DEFAULT_BITRATE)),
        pix_fmt=entry["pix_fmt"],
        extra_args=entry["extra_args"],
        output=entry["output"],
        keep_frames=entry["keep_frames"],
        encode=entry.get("encode", True),
        camera=None if camera is None else dict(camera),
        camera_view=entry.get("camera_view"),
    )

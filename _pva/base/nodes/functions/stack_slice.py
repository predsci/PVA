"""Stack Slice: slice a stack along its entry axis, by index or by time
(SCHEMA, Functions > Structural).

``StackSliceNode`` ``[x: dataset(stack)|dataset(surface)] -> same``
complements the existing ``Slice`` node's ``line``/``point`` index
windows (``structural.py``) with a **time**-addressed alternative,
sharing the same inclusive-window resolution
(:func:`~_pva.base.nodes.functions.structural._inclusive_window`) for
index mode and the pure :mod:`~_pva.base.stacktime` helpers for value
mode:

- ``method='index'`` — an inclusive ``window`` INTRANGE over the
  entry axis (axis 0 -- N points of a 1-D stack, M lines of a
  `~_pva.base.dataset.FieldLines`), exactly like ``Slice``'s own
  ``point``/``line`` windows; blank keeps the whole stack, ``lo == hi``
  pins to a single entry (dropping a `~_pva.base.dataset.SurfaceDataset`'s
  faces, per `~_pva.base.dataset.rebuild_stack`'s point-count rule).
- ``method='value'`` — addresses the stack's time scale instead
  (requires one; use Set Time to attach it first): ``time_mode='instant'``
  picks (or linearly interpolates, ``time_interp``)
  :func:`~_pva.base.stacktime.instant` at one requested ``time``
  (out-of-range **clamps** to the nearest end, never errors -- so a
  DateTime controller spanning a wider model range still works with
  every stack it drives); ``time_mode='window'`` keeps every entry
  in ``[t_start, t_end]`` inclusive (:func:`~_pva.base.stacktime.
  window_mask`, a blank end open).

This is the exact replacement for the former ``Slice point: [0, 0]``
idiom a spacecraft ephemeris template used to pick "the point nearest
now" -- one point, hand-picked at session-build time; Stack Slice
(value, instant) picks it live, driven by one shared DateTime
controller (SCHEMA, "Ephemeris Camera" -- the library example).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ... import stacktime
from ...dataset import StackDataset
from ...params import Parameter, ParamKind, ParameterSet
from ...primitives import iso_from_mjd, mjd_from_iso
from ...registries import register_node
from ..abc import FunctionNode, Kind, Port
from ._scaffold import evaluation_error, get_input, guard, require
from .structural import _inclusive_window

__all__ = ["StackSliceNode"]


@register_node(
    family="functions",
    icon="mdi.clock-outline",
    menu_path=("Functions", "Structural"),
    name="Stack Slice",
)
class StackSliceNode(FunctionNode):
    """Slice a stack along its entry axis, by index or by time (module
    docstring).

    Parameters
    ----------
    method : {'index', 'value'}
        ``'index'`` -- an inclusive ``window`` over the entry axis
        (default). ``'value'`` -- address the time scale instead.
    window : (int, int) or None
        ``method='index'`` only: an inclusive index window (blank =
        full extent; ``lo == hi`` pins). Bounds/derived re-derived from
        the wired input's entry count.
    time_mode : {'instant', 'window'}
        ``method='value'`` only: a single (interpolated) instant, or an
        inclusive time window.
    time : str or None
        ``instant`` only: the requested naive-UTC ISO time (derived
        default: the stack's first stamp; a blank value falls back to
        that derived default at evaluate time -- unlike most
        DATETIME params, never a hard "blank" failure, so a shared
        DateTime controller left at its default still evaluates).
    time_interp : {'nearest', 'linear'}
        ``instant`` only: how to resolve a requested time that falls
        between two entries (:func:`~_pva.base.stacktime.instant`).
    t_start, t_end : str or None
        ``window`` only: the inclusive time bounds (blank = open on
        that side); derived defaults are the stack's first/last stamp.

    Raises
    ------
    EvaluationError
        If the input is not a stack-family dataset; ``method='value'``
        with no time scale attached (use Set Time); an index window
        out of range; a time window with no start/end resolvable and
        reversed, or selecting no entries.
    """

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "x",
                (Kind("dataset", "stack"), Kind("dataset", "surface")),
                doc="The stack to slice along its entry axis (by index or by time)",
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "method", ParamKind.CHOICE, "index", choices=["index", "value"]
                ),
                Parameter("window", ParamKind.INTRANGE, None),
                Parameter(
                    "time_mode",
                    ParamKind.CHOICE,
                    "instant",
                    choices=["instant", "window"],
                    label="Time Mode",
                ),
                Parameter("time", ParamKind.DATETIME, None, label="Time"),
                Parameter(
                    "time_interp",
                    ParamKind.CHOICE,
                    "nearest",
                    choices=["nearest", "linear"],
                    label="Interpolation",
                ),
                Parameter("t_start", ParamKind.DATETIME, None, label="Start"),
                Parameter("t_end", ParamKind.DATETIME, None, label="End"),
            )
        )

    def output_kind(self) -> Kind:
        return Kind("dataset", "stack")

    def output_kinds(self) -> tuple[Kind, ...]:
        return (Kind("dataset", "stack"), Kind("dataset", "surface"))

    # -- relevance -----------------------------------------------------

    def visible_params(self) -> tuple[str, ...]:
        if self.params["method"].value == "value":
            names = ["method", "time_mode"]
            if self.params["time_mode"].value == "window":
                names += ["t_start", "t_end"]
            else:
                names += ["time", "time_interp"]
            return tuple(names)
        return ("method", "window")

    # -- interface refresh (SCHEMA, derived defaults) -------------------

    def on_input_kinds(self, port: str, kinds: tuple[Kind, ...] | None) -> None:
        """A disconnect clears every derived default (mirrors
        ``Spacecraft Read``'s own ``on_input_kinds``) -- a stale hint
        from a previous payload must never leak into an unwired port's
        presentation."""
        if port != "x" or kinds is not None:
            return
        self.params["window"].set_derived(None)
        for name in ("time", "t_start", "t_end"):
            self.params[name].set_derived(None)

    def refresh_domains(self, inputs: dict[str, object]) -> None:
        """Derive ``window``'s bounds/derived from the wired stack's
        entry count, and (when a time scale is attached)
        ``time``/``t_start``/``t_end``'s derived ISO defaults from its
        span; a timeless stack clears the latter three. Never raises:
        an unwired or non-stack input leaves the domains as they are."""
        x = inputs.get("x")
        if not isinstance(x, StackDataset):
            return
        n = stacktime.entry_count(x)
        self.params["window"].set_bounds(0, n - 1)
        self.params["window"].set_derived((0, n - 1))
        if x.time is not None:
            lo, hi = x.time_range
            lo_iso, hi_iso = iso_from_mjd(lo), iso_from_mjd(hi)
            self.params["time"].set_derived(lo_iso)
            self.params["t_start"].set_derived(lo_iso)
            self.params["t_end"].set_derived(hi_iso)
        else:
            for name in ("time", "t_start", "t_end"):
                self.params[name].set_derived(None)

    # -- evaluation --------------------------------------------------------

    def evaluate(self, inputs: dict[str, object]) -> StackDataset:
        with guard(self):
            x = get_input(self, inputs, "x")
            if not isinstance(x, StackDataset):
                raise evaluation_error(
                    self, f"port 'x' requires a dataset(stack); got {type(x).__name__}"
                )
            if self.params["method"].value == "index":
                return self._slice_index(x)
            return self._slice_value(x)

    def _slice_index(self, x: StackDataset) -> StackDataset:
        value = self.params["window"].value
        if value is None:
            return x
        lo, hi = value
        window = _inclusive_window(self, lo, hi, stacktime.entry_count(x), "window")
        return stacktime.take_entries(x, window)

    def _slice_value(self, x: StackDataset) -> StackDataset:
        require(
            self,
            x.time is not None,
            "this stack carries no time scale; use method=index, or attach "
            "one with Set Time",
        )
        if self.params["time_mode"].value == "instant":
            return self._slice_instant(x)
        return self._slice_window(x)

    def _slice_instant(self, x: StackDataset) -> StackDataset:
        time_param = self.params["time"]
        # Unlike a hard-failing DATETIME param, a blank 'time'
        # falls back to its own derived default here -- so a shared
        # DateTime controller left at its (first-stamp) default still
        # evaluates cleanly.
        iso = time_param.value if time_param.value is not None else time_param.derived
        require(self, iso is not None, "'time' is blank")
        mjd = mjd_from_iso(iso)
        interp = self.params["time_interp"].value
        return stacktime.instant(x, mjd, mode=interp)

    def _slice_window(self, x: StackDataset) -> StackDataset:
        t_start = self.params["t_start"]
        t_end = self.params["t_end"]
        lo = mjd_from_iso(t_start.value) if t_start.value else None
        hi = mjd_from_iso(t_end.value) if t_end.value else None
        if lo is not None and hi is not None:
            require(
                self,
                lo <= hi,
                f"window start {t_start.value!r} is after end {t_end.value!r}",
            )
        mask = stacktime.window_mask(x.time.value, lo, hi)
        if not bool(mask.any()):
            span_lo, span_hi = x.time_range
            raise evaluation_error(
                self,
                f"no entries between {t_start.value!r} and {t_end.value!r}; "
                f"the stack spans {iso_from_mjd(span_lo)} .. {iso_from_mjd(span_hi)}",
            )
        return stacktime.take_entries(x, np.nonzero(mask)[0])

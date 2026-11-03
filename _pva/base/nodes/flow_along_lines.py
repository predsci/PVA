"""Flow Along Lines: field lines re-timed by the plasma speed along them.

Flow Along Lines (``[lines: dataset(stack), field: generator(reader)] ->
dataset(stack)``) takes existing field lines and a steady Vector Field
(``vr``, ``vt``, ``vp``) in the corotating frame the MAS output is
written in.  It re-times each line by the field-aligned speed and
resamples it at uniform travel-time instants, so the point index is a
uniform time grid and a Slice window over it follows the plasma speed.
With flow starts each line at its upstream end and moves it downstream;
Against flow starts at the downstream end and moves upstream.
"""

from __future__ import annotations

import functools
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from astropy import units as u

from ..dataset import FieldLines, StackDataset
from ..engines.vector_field import VectorFieldEngine
from ..errors import EngineError, EvaluationError
from ..geometry import rtp_to_xyz, xyz_to_rtp
from ..params import ParamKind, Parameter, ParameterSet
from ..pathlines import resample_by_time, rotate_to_xyz, travel_times
from ..quantity import as_quantity, is_dimensionless, to_unit
from ..registries import register_node
from ..sampling import FlatPoints, flatten_points, sample_flat
from ..usedfiles import engine_files
from .abc import Kind, MaterializerNode, Port

__all__ = ["FlowAlongLinesNode"]

_TIME_UNITS = ("h", "d", "min", "FNORMT")
_MAS_MESSAGE = "Vector Field members must be mas-mode (scales in PSI_rsun)"


def _field_port() -> Port:
    return Port(
        "field",
        (Kind("generator", "reader"),),
        label="Vector Field",
        doc="The Vector Field (vr, vt, vp) that supplies the velocity",
    )


def _duration_param(label: str = "Duration") -> Parameter:
    return Parameter(
        "duration",
        ParamKind.FLOAT,
        None,
        minimum=0,
        unit_choices=list(_TIME_UNITS),
        label=label,
    )


def _bundle(xyz: np.ndarray) -> np.ndarray:
    """``(M, 3, N)`` Cartesian -> ``(M, 3, N)`` native (r, t, p), NaN
    preserved (a non-finite point stays entirely NaN)."""
    m, _, n = xyz.shape
    flat = np.moveaxis(xyz, 1, 0).reshape(3, m * n)
    rtp = xyz_to_rtp(flat)
    rtp[:, ~np.all(np.isfinite(flat), axis=0)] = np.nan
    return np.moveaxis(rtp.reshape(3, m, n), 0, 1)


def _require_mas(node: MaterializerNode, engine: VectorFieldEngine) -> None:
    try:
        mode = engine.mode
    except EngineError as exc:
        node._fail(str(exc), cause=exc)
    if mode != "mas":
        node._fail(_MAS_MESSAGE)


@register_node(
    family="materializers",
    icon="mdi.timer-outline",
    menu_path=("Generators", "Tracer"),
    name="Flow Along Lines",
)
class FlowAlongLinesNode(MaterializerNode):
    """``[lines: dataset(stack), field: generator(reader)] ->
    dataset(stack)`` -- re-time field lines by the field-aligned speed
    of a steady Vector Field and resample each at uniform travel-time
    instants.

    The speed along each line is the Vector Field's velocity (at the
    reader's selected step, corotating frame) projected on the line's
    direction, sampled at segment midpoints.  ``flow`` is With flow (the
    particle starts at the line's upstream end and moves downstream;
    output point ``k`` is where the plasma now at the start will be
    after ``k`` samples of travel time) or Against flow (it starts at
    the downstream end and moves upstream; output point ``k`` is where
    that plasma was ``k`` samples ago).  The sign of the length-weighted
    mean parallel speed over the line decides which end is upstream; a
    line whose mean is zero keeps its stored order.  Index 0 is where
    travel starts, so a line that runs the other way comes out in
    reversed point order; ``elapsed`` is positive in both modes (time
    back along the flow under Against flow).
    A segment slower than ``stall`` stalls the particle there: the
    line is NaN from that point on.  Output point ``k`` of every line
    is the position after ``k / (samples - 1)`` of ``duration`` (blank:
    the longest finite total travel time among the lines).  ``values``
    carries the input's own value arrays along (per-line constants such
    as polarity pass through exactly), or the elapsed time, or the
    field-aligned speed.  A 1-D stack is one line; the input's
    per-line ``time`` is kept.
    """

    __slots__ = ("_used_files",)

    def __init__(self, title: str | None = None) -> None:
        self._used_files: tuple[tuple[str, str], ...] = ()
        super().__init__(title)

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "lines",
                (Kind("dataset", "stack"),),
                doc="The field lines to re-time (FieldLines, or a 1-D stack as one line)",
            ),
            _field_port(),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "samples", ParamKind.INT, 100, minimum=2, label="Samples"
                ),
                _duration_param(),
                Parameter(
                    "flow",
                    ParamKind.CHOICE,
                    "with",
                    choices=["with", "against"],
                    choice_labels={
                        "with": "With flow",
                        "against": "Against flow",
                    },
                    label="Flow",
                ),
                Parameter(
                    "stall",
                    ParamKind.FLOAT,
                    1.0,
                    minimum=0.0,
                    unit="km / s",
                    label="Stall Speed",
                ),
                Parameter(
                    "values",
                    ParamKind.CHOICE,
                    "input",
                    choices=["input", "elapsed", "speed"],
                    label="Line Values",
                ),
            )
        )

    def legacy_params(self, saved: Mapping[str, Any]) -> dict[str, Any]:
        params = dict(saved)
        if params.get("flow") in ("along", "auto"):
            params["flow"] = "with"
        return params

    def output_kind(self) -> Kind:
        return Kind("dataset", "stack")

    def used_files(self) -> tuple[tuple[str, str], ...]:
        """The Vector Field's files at the selected step."""
        return self._used_files

    def _line_geometry(
        self, lines: StackDataset
    ) -> tuple[np.ndarray, FlatPoints]:
        """``(M, 3, N)`` Cartesian points of the lines (a 1-D stack is
        one line)."""
        try:
            flat = flatten_points(lines)
        except EvaluationError as exc:
            self._fail(str(exc), cause=exc)
        shape = flat.shape if len(flat.shape) == 2 else (1, flat.shape[0])
        rtp = flat.rtp.reshape(3, *shape)
        xyz = rtp_to_xyz(rtp.reshape(3, -1)).reshape(3, *shape)
        return np.moveaxis(xyz, 0, 1), flat

    def evaluate(self, inputs: dict[str, object]) -> FieldLines:
        self._used_files = ()
        engine = self.require_engine(inputs, "field", VectorFieldEngine)
        _require_mas(self, engine)
        self._used_files = engine_files(engine)
        lines = inputs.get("lines")
        if not isinstance(lines, StackDataset):
            self._fail(
                "requires a field-line or point stack on the 'lines' port; got "
                f"{type(lines).__name__}"
            )
        unit = engine.axis_domains()[0].unit
        if unit is None or is_dimensionless(u.Quantity(1.0, unit)):
            self._fail(_MAS_MESSAGE)
        speed_unit = unit / u.day

        xyz_all, _ = self._line_geometry(lines)
        m, _, n = xyz_all.shape
        finite = np.all(np.isfinite(xyz_all), axis=1)  # (M, N)
        prefix = np.where(
            finite.all(axis=1), n, np.argmin(finite, axis=1)
        ).astype(int)

        # Segment midpoints of every line's finite prefix, sampled once.
        segs = [
            (0.5 * (xyz_all[i, :, : prefix[i] - 1] + xyz_all[i, :, 1 : prefix[i]]))
            for i in range(m)
        ]
        counts = [s.shape[1] for s in segs]
        total = sum(counts)
        v_par: list[np.ndarray] = [np.empty(0)] * m
        seg_len: list[np.ndarray] = [np.empty(0)] * m
        v_member_unit = None
        if total:
            mid_xyz = np.concatenate(segs, axis=1)
            mid_rtp = xyz_to_rtp(mid_xyz)
            flat = FlatPoints(mid_rtp, (total,), np.ones(total, dtype=bool))
            sampled = sample_flat(
                lambda pts: self.run_engine(
                    functools.partial(engine.call, "interpolate"),
                    "vector field interpolate",
                    points=pts,
                ),
                flat,
            )
            v_member_unit = sampled.unit
            v_rtp = to_unit(sampled, speed_unit).value
            v_xyz = rotate_to_xyz(v_rtp, mid_rtp[1], mid_rtp[2])
            start = 0
            for i in range(m):
                k = counts[i]
                pts = xyz_all[i, :, : prefix[i]]
                seg = np.diff(pts, axis=1)
                length = np.sqrt((seg**2).sum(axis=0))
                with np.errstate(invalid="ignore", divide="ignore"):
                    unit_seg = seg / length
                seg_len[i] = length
                v_par[i] = (v_xyz[:, start : start + k] * unit_seg).sum(axis=0)
                start += k

        stall_q = to_unit(
            as_quantity(self.params["stall"].forwarded_value()), speed_unit
        )
        stall = float(stall_q.value)
        flow = self.params["flow"].value
        times: list[np.ndarray] = []
        signed: list[np.ndarray] = []
        reversed_line = np.zeros(m, dtype=bool)
        for i in range(m):
            v = v_par[i]
            # The length-weighted mean parallel speed says which end is
            # upstream: a line whose net is negative runs downstream
            # toward index 0 and is reversed under With flow (positive
            # net under Against flow).  Reversing negates the tangent, so
            # the reversed line's parallel speed is -v[::-1]; Against flow
            # negates once more.  Net: with = +v or -v[::-1];
            # against = -v or +v[::-1].  Zero or undefined net keeps the
            # stored order.
            with np.errstate(invalid="ignore"):
                net = float(np.nansum(v * seg_len[i]))
            if flow == "with":
                reverse = bool(net < 0.0)
            else:
                reverse = bool(net > 0.0)
            negate = reverse != (flow == "against")
            if reverse:
                v = v[::-1]
            if negate:
                v = -v
            reversed_line[i] = reverse
            signed.append(v)
            if prefix[i] >= 1:
                pts = xyz_all[i, :, : prefix[i]]
                if reverse:
                    pts = pts[:, ::-1]
                times.append(travel_times(pts, v, stall=stall))
            else:
                times.append(np.empty(0))

        samples = int(self.params["samples"].value)
        duration = self.params["duration"].forwarded_value()
        if duration is None:
            totals = [t[-1] for t in times if t.size and np.isfinite(t[-1])]
            days = max(totals) if totals else 0.0
            if not days > 0.0:
                self._fail(
                    "every line stalls (no finite travel time); set "
                    "'duration' or lower 'stall'"
                )
        else:
            days = float(to_unit(as_quantity(duration), u.day).value)
            if not days > 0.0:
                self._fail("'duration' must be greater than zero")
        t_out = np.linspace(0.0, days, samples)

        choice = self.params["values"].value
        out_xyz = np.full((m, 3, samples), np.nan)
        value_names = list(lines.values) if choice == "input" else []
        out_values = {
            name: np.full((m, samples), np.nan) for name in value_names
        }
        speed_out = np.full((m, samples), np.nan) if choice == "speed" else None
        for i in range(m):
            k = int(prefix[i])
            if k == 0:
                continue
            arrays = {}
            if choice == "input":
                arrays = {
                    name: np.asarray(q.value, dtype=np.float64).reshape(m, n)[i, :k]
                    for name, q in lines.values.items()
                }
            pts_i = xyz_all[i, :, :k]
            if reversed_line[i]:
                pts_i = pts_i[:, ::-1]
                arrays = {name: arr[::-1] for name, arr in arrays.items()}
            xyz_i, vals_i = resample_by_time(pts_i, arrays, times[i], t_out)
            out_xyz[i] = xyz_i
            for name, arr in vals_i.items():
                out_values[name][i] = arr
            if speed_out is not None and signed[i].size:
                t_prefix = times[i]
                seg_index = np.clip(
                    np.searchsorted(t_prefix, t_out, side="right") - 1,
                    0,
                    signed[i].size - 1,
                )
                reached = np.isfinite(xyz_i).all(axis=0)
                speed_out[i] = np.where(reached, np.abs(signed[i][seg_index]), np.nan)

        bundle = _bundle(out_xyz)
        present = np.isfinite(bundle[:, 0, :])
        values: dict[str, u.Quantity] = {}
        if choice == "input":
            for name, q in lines.values.items():
                values[name] = u.Quantity(out_values[name], q.unit)
        elif choice == "elapsed":
            dunit = u.Unit(self.params["duration"].unit)
            elapsed = u.Quantity(t_out, u.day).to(dunit).value
            values["elapsed"] = u.Quantity(
                np.where(present, elapsed[None, :], np.nan), dunit
            )
        else:
            member = v_member_unit if v_member_unit is not None else speed_unit
            values["speed"] = u.Quantity(speed_out, speed_unit).to(member)
        time = lines.time if isinstance(lines, FieldLines) else None
        return FieldLines.from_bundle(bundle, values, time=time)

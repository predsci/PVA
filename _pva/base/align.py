"""Binary/conditional alignment rules (SCHEMA, Binary Functions "alignment & broadcasting").

Every binary component operation has a **target** (port ``a``'s
component selection — the component being modified) and an **operand**
(port ``b``'s selection). This module validates the pair per axis and
hands back the operand in a form that broadcasts against the target,
plus the bookkeeping a Binary Function needs to build its output dataset. It
never converts the operand's *data* unit (that is the operator's unit
policy) and never resamples: misalignment always raises
`~_pva.base.errors.AlignmentError` carrying the remedy text
`REMEDY` ("slice / vslice to a common window, pair-average the
offending axis, or re-materialize with remesh").

All tolerances are the caller's: every entry point takes ``rtol``
(default `DEFAULT_RTOL` = 1e-5, the ``align.rtol`` live policy).

Public API
----------
``scales_close(a, b, rtol, atol=None)``
    Elementwise scale equality after unit conversion, relative at
    ``rtol`` and floored at ``rtol`` times one grid spacing of ``a``
    (a remeshed axis that starts a round-off away from an exact zero
    still aligns; a half-cell shift still does not). Returns False
    (never raises) on incompatible units or a length mismatch.

``align_values_values(target, operand, target_scales, operand_scales, rtol)``
    The values-vs-values case: both arguments are canonical rank-3
    ``(nr, nt, np)`` component arrays with their datasets' 1-D scale
    tuples (an entry may be None for a scale-less operand, e.g. a bare
    Array — then only sizes are checked on that axis). Per axis:

    * both non-singular: sizes must match and the scales must be
      elementwise close, else AlignmentError; the **target's** scale
      survives.
    * target singular, operand non-singular: the target broadcasts up;
      the **operand's** scale survives (this is why reducers force
      keepdims — ``field - mean(field, axis=...)`` wires directly).
    * operand singular: it broadcasts; the target's scale survives.

``align_values_scale(target, target_scales, operand_scale, axis, rtol)``
    The values-vs-scale case: the operand is a scale component
    (``scale_r`` / ``scale_theta`` / ``scale_phi`` of dataset ``b``),
    given 1-D or orientation-tagged, with ``axis`` naming which axis it
    belongs to (0..2 or 'r'/'theta'/'phi'). A non-singular operand
    scale must be elementwise close to the *target's* scale on that
    axis (per-point data attaches to ``a``'s grid only if the points
    coincide); a length-1 operand broadcasts. The result's ``operand``
    is orientation-tagged rank-3, ready to broadcast.

``align_scale_scale(target_scale, operand_scale, rtol)``
    The scale-vs-scale case: the target itself is a scale. Length
    check only — the scales *are* the data here, so there is no
    coordinate check (``A.rscale - B.rscale``, comparing two grids, is
    legal). The operand is returned reshaped to the target's own form
    (1-D or orientation-tagged, whichever the target was given as).

``broadcast_onto(operand, target_shape)``
    The shape rule, used whenever the operand must land exactly on the
    target's shape (notably any operand modifying a scale target): the
    operand must broadcast **onto** ``target_shape`` — every axis of
    the (singular-squeezed) operand must be size 1 or equal to the
    target's. A full 3-D values operand can therefore never modify a
    1-D scale target unless it is singular down to that axis. Returns
    the operand reshaped broadcast-ready; raises AlignmentError
    otherwise.

Alignment results
-----------------
The ``align_*`` functions return an `AlignmentResult`:

* ``operand`` — the operand Quantity, reshaped (never resampled, never
  unit-converted) so that ``target (op) result.operand`` broadcasts
  under numpy rules.
* ``scales`` — the surviving 1-D scale per axis ``(r, theta, phi)``
  for the output dataset's grid; an entry is None where no scale is
  known (scale-less operand on a broadcast axis, or a scale-target
  case where grid bookkeeping does not apply).
* ``scale_sources`` — per axis, ``'target'`` or ``'operand'``: whose
  scale survived. For values-vs-values this is 'operand' exactly on
  axes where a singular target broadcast against a non-singular
  operand; the Binary Function must then carry that operand scale into its
  output grid. For scale targets all entries are 'target' (the output
  dataset keeps every *other* component of ``a`` unchanged).

The typical Binary Function call sequence is::

    tgt = a.component(sel_a); opd = b.component(sel_b)
    if   both values-like: res = align_values_values(tgt, opd, a.scales, b.scales, rtol)
    elif operand is scale: res = align_values_scale(tgt, a.scales, opd, SCALE_AXES[sel_b], rtol)
    elif target is scale and operand is scale: res = align_scale_scale(tgt, opd, rtol)
    else (scale target, values operand): opd = broadcast_onto(opd, tgt.shape)
    out = ufunc(tgt, res.operand)   # unit policy applied by the operator
    ... build output: copy of a with sel_a replaced by out, grid scales
    ... taken from res.scales / res.scale_sources
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy import units as u

from .dataset import AXIS_NAMES, _flatten_scale
from .errors import AlignmentError, ValidationError
from .quantity import as_quantity

__all__ = [
    "DEFAULT_RTOL",
    "cell_size",
    "scale_mismatch_detail",
    "REMEDY",
    "AlignmentResult",
    "scales_close",
    "align_values_values",
    "align_values_scale",
    "align_scale_scale",
    "broadcast_onto",
]

#: Default scale-alignment tolerance (the ``align.rtol`` live policy).
DEFAULT_RTOL: float = 1e-5

#: The remedy text carried by every AlignmentError raised here.
REMEDY: str = (
    "slice / vslice to a common window, pair-average the offending axis, "
    "or re-materialize with remesh"
)

#: Per-axis 1-D scales (an entry may be None where no scale is known).
ScaleTriple = tuple[u.Quantity | None, u.Quantity | None, u.Quantity | None]


@dataclass(frozen=True)
class AlignmentResult:
    """The outcome of a successful alignment check.

    Attributes
    ----------
    operand : Quantity
        The operand, reshaped broadcast-ready against the target (its
        data and unit untouched).
    scales : tuple of (Quantity or None)
        The surviving 1-D scale per axis (r, theta, phi) for the
        output grid; None where unknown / not applicable.
    scale_sources : tuple of str
        Per axis, ``'target'`` or ``'operand'`` — whose scale
        survives in the output.
    """

    operand: u.Quantity
    scales: ScaleTriple
    scale_sources: tuple[str, str, str]


def _scale_1d(q: u.Quantity, what: str) -> u.Quantity:
    """Normalize a scale given 1-D or orientation-tagged to 1-D (wraps
    `dataset._flatten_scale`'s `ValidationError` as this module's
    `AlignmentError`, carrying `REMEDY`)."""
    q = as_quantity(q)
    try:
        return _flatten_scale(what, q)
    except ValidationError as exc:
        raise AlignmentError(str(exc), remedy=REMEDY) from exc


def _resolve_axis(axis: int | str) -> int:
    """Normalize an axis given as index or name to 0..2."""
    if isinstance(axis, str):
        aliases = {"r": 0, "theta": 1, "phi": 2}
        if axis not in aliases:
            raise AlignmentError(
                f"unknown axis {axis!r}; expected one of {AXIS_NAMES}",
                remedy=REMEDY,
            )
        return aliases[axis]
    if axis not in (0, 1, 2):
        raise AlignmentError(
            f"axis index {axis} out of range for a rank-3 dataset",
            remedy=REMEDY,
        )
    return int(axis)


def cell_size(values: np.ndarray) -> float:
    """One grid spacing of a 1-D scale: its extent over the number of
    intervals (zero for fewer than two points)."""
    flat = np.asarray(values, dtype=float).ravel()
    if flat.size < 2:
        return 0.0
    return float(np.ptp(flat)) / float(flat.size - 1)


def scales_close(
    a: u.Quantity,
    b: u.Quantity,
    rtol: float = DEFAULT_RTOL,
    atol: float | None = None,
) -> bool:
    """Elementwise scale equality after unit conversion.

    Parameters
    ----------
    a, b : Quantity
        Scales to compare, 1-D or orientation-tagged (singular
        off-axis shapes are flattened).
    rtol : float
        Relative tolerance for `numpy.isclose`.
    atol : float, optional
        Absolute tolerance for `numpy.isclose`, in ``a``'s unit.  None
        (the default) floors the tolerance at ``rtol`` times one grid
        spacing of ``a`` (:func:`cell_size`): a point that is exactly
        zero on one scale and a round-off away from zero on the other
        (a remeshed half-mesh axis next to the main mesh) then compares
        against the mesh spacing rather than against zero, while a
        shift of a fraction of a cell still fails.  Pass ``0.0`` for a
        purely relative comparison.

    Returns
    -------
    bool
        True iff the scales have compatible units, equal lengths, and
        are elementwise close. Never raises: incompatible units or a
        length mismatch simply return False.
    """
    try:
        av = _scale_1d(a, "scale")
        bv = _scale_1d(b, "scale")
    except AlignmentError:
        return False
    if av.shape != bv.shape:
        return False
    try:
        b_in_a = bv.to_value(av.unit)
    except u.UnitConversionError:
        return False
    if atol is None:
        atol = rtol * cell_size(av.value)
    return bool(np.all(np.isclose(av.value, b_in_a, rtol=rtol, atol=atol)))


def scale_mismatch_detail(
    a: u.Quantity,
    b: u.Quantity,
    rtol: float = DEFAULT_RTOL,
    atol: float | None = None,
) -> str:
    """One clause describing why two same-length scales are not close:
    the largest deviation, where it sits, and the tolerance that
    applied there (``atol + rtol * |a|``, the `numpy.isclose` rule) --
    so a Terminal line tells a mesh offset apart from a tolerance set
    too tight.  Falls back to a unit or length note when the scales
    cannot be compared at all."""
    try:
        av = _scale_1d(a, "scale")
        bv = _scale_1d(b, "scale")
    except AlignmentError as exc:
        return str(exc)
    if av.shape != bv.shape:
        return f"lengths {av.size} vs {bv.size}"
    try:
        b_in_a = bv.to_value(av.unit)
    except u.UnitConversionError:
        return f"units {av.unit} vs {bv.unit} do not convert"
    if atol is None:
        atol = rtol * cell_size(av.value)
    diff = np.abs(np.asarray(av.value, dtype=float) - np.asarray(b_in_a, dtype=float))
    allowed = atol + rtol * np.abs(np.asarray(av.value, dtype=float))
    excess = diff - allowed
    index = int(np.argmax(excess))
    unit = f" {av.unit}" if av.unit != u.dimensionless_unscaled else ""
    return (
        f"max deviation {diff[index]:.3g}{unit} at index {index} "
        f"({av.value[index]:.6g} vs {b_in_a[index]:.6g}); tolerance there "
        f"{allowed[index]:.3g}{unit} (rtol={rtol:g}, floor {atol:.3g}{unit})"
    )


def _per_axis(
    target: u.Quantity,
    operand: u.Quantity,
    target_scales: ScaleTriple,
    operand_scales: ScaleTriple,
    rtol: float,
) -> tuple[ScaleTriple, tuple[str, str, str]]:
    """Run the per-axis alignment rules for two rank-3 arrays."""
    scales: list[u.Quantity | None] = []
    sources: list[str] = []
    for ax in range(3):
        name = AXIS_NAMES[ax]
        n_t, n_o = target.shape[ax], operand.shape[ax]
        if n_o == 1:
            scales.append(target_scales[ax])
            sources.append("target")
        elif n_t == 1:
            scales.append(operand_scales[ax])
            sources.append("operand")
        else:
            if n_t != n_o:
                raise AlignmentError(
                    f"axis {name}: operand size {n_o} does not align with "
                    f"target size {n_t} and neither is singular",
                    remedy=REMEDY,
                )
            t_s, o_s = target_scales[ax], operand_scales[ax]
            if t_s is not None and o_s is not None and not scales_close(t_s, o_s, rtol):
                raise AlignmentError(
                    f"axis {name}: sizes agree ({n_t}) but the operand scale "
                    f"does not match the target scale within tolerance: "
                    f"{scale_mismatch_detail(t_s, o_s, rtol)}",
                    remedy=REMEDY,
                )
            scales.append(target_scales[ax])
            sources.append("target")
    return (scales[0], scales[1], scales[2]), (sources[0], sources[1], sources[2])


def _require_rank3(q: u.Quantity, what: str) -> u.Quantity:
    q = as_quantity(q)
    if q.ndim != 3:
        raise AlignmentError(
            f"{what} must be a canonical rank-3 (nr, nt, np) array; got "
            f"shape {q.shape}",
            remedy=REMEDY,
        )
    return q


def align_values_values(
    target: u.Quantity,
    operand: u.Quantity,
    target_scales: ScaleTriple,
    operand_scales: ScaleTriple,
    rtol: float = DEFAULT_RTOL,
) -> AlignmentResult:
    """Validate a values operand against a values target (case 1).

    See the module docstring for the per-axis rules. Both arrays must
    be canonical rank-3; the scale tuples are per-axis 1-D scales
    (None entries skip the coordinate check on that axis — a
    scale-less bare-Array operand aligns by size alone).

    Returns
    -------
    AlignmentResult
        ``operand`` unchanged (rank-3 arrays already broadcast), plus
        the surviving-scale bookkeeping.

    Raises
    ------
    AlignmentError
        On a non-singular size mismatch or misaligned non-singular
        scales; carries `REMEDY`.
    """
    target = _require_rank3(target, "target")
    operand = _require_rank3(operand, "operand")
    scales, sources = _per_axis(target, operand, target_scales, operand_scales, rtol)
    return AlignmentResult(operand, scales, sources)


def align_values_scale(
    target: u.Quantity,
    target_scales: ScaleTriple,
    operand_scale: u.Quantity,
    axis: int | str,
    rtol: float = DEFAULT_RTOL,
) -> AlignmentResult:
    """Validate a scale operand against a values target (case 2).

    The operand is a scale component of dataset ``b``, belonging to
    ``axis`` (index 0..2 or name 'r'/'theta'/'phi'). A non-singular
    operand must be elementwise close to the target's scale on that
    axis (per-point data attaches to ``a``'s grid only if the points
    coincide); a length-1 operand broadcasts.

    Returns
    -------
    AlignmentResult
        ``operand`` orientation-tagged rank-3 (singular off-axis),
        broadcast-ready, plus surviving-scale bookkeeping (the
        operand's own values double as its scale on ``axis``).

    Raises
    ------
    AlignmentError
        On a length mismatch or coordinate mismatch on ``axis``;
        carries `REMEDY`.
    """
    target = _require_rank3(target, "target")
    ax = _resolve_axis(axis)
    op = _scale_1d(operand_scale, "operand scale")
    shape = [1, 1, 1]
    shape[ax] = op.size
    oriented = op.reshape(tuple(shape))
    op_scales: list[u.Quantity | None] = [None, None, None]
    op_scales[ax] = op
    scales, sources = _per_axis(
        target,
        oriented,
        target_scales,
        (op_scales[0], op_scales[1], op_scales[2]),
        rtol,
    )
    return AlignmentResult(oriented, scales, sources)


def align_scale_scale(
    target_scale: u.Quantity,
    operand_scale: u.Quantity,
    rtol: float = DEFAULT_RTOL,
) -> AlignmentResult:
    """Validate a scale operand against a scale target (case 3).

    Length check only — the scales *are* the data here, so there is
    no coordinate check: comparing two grids
    (``A.rscale - B.rscale``) is legal. A length-1 operand broadcasts.

    Both arguments may be 1-D or orientation-tagged; the returned
    operand is reshaped to the target's own form so the combining
    ufunc broadcasts directly.

    Returns
    -------
    AlignmentResult
        ``operand`` shaped like the target; ``scales`` all None and
        ``scale_sources`` all 'target' (the output dataset keeps every
        other component of the target dataset unchanged — the combined
        scale itself is the caller's output).

    Raises
    ------
    AlignmentError
        On a non-singular length mismatch; carries `REMEDY`.
    """
    tq = as_quantity(target_scale)
    t1 = _scale_1d(tq, "target scale")
    o1 = _scale_1d(operand_scale, "operand scale")
    if o1.size != 1 and o1.size != t1.size:
        raise AlignmentError(
            f"scale lengths differ: operand has {o1.size} points, target "
            f"has {t1.size}, and the operand is not singular",
            remedy=REMEDY,
        )
    if tq.ndim > 1:
        # Orientation-tagged target: orient the operand the same way.
        shape = tuple(n if n == 1 else o1.size for n in tq.shape)
        # A singular operand must stay singular everywhere.
        if o1.size == 1:
            shape = (1,) * tq.ndim
        operand = o1.reshape(shape)
    else:
        operand = o1
    return AlignmentResult(operand, (None, None, None), ("target",) * 3)


def broadcast_onto(operand: u.Quantity, target_shape: tuple[int, ...]) -> u.Quantity:
    """Enforce the shape rule: operand must broadcast **onto** the target.

    Every axis of the operand (after squeezing singular axes when its
    rank exceeds the target's) must be size 1 or equal to the target's
    size — the broadcast result is exactly ``target_shape``, never
    larger. A full 3-D values operand therefore cannot modify a 1-D
    scale target unless it is singular down to that axis.

    A bare 1-D operand (an ``Array``, not orientation-tagged) whose
    length matches exactly one of ``target_shape``'s non-singular axes
    is oriented onto that axis before the broadcast check: plain
    right-aligned numpy broadcasting would otherwise place
    it on the *last* axis, which is wrong whenever the target's own
    non-singular axis is not the last one (a scale target's shape is
    ``(nr, 1, 1)``, ``(1, nt, 1)``, or ``(1, 1, np)`` — only
    orientation-tagged data, never a bare 1-D length, names which).
    Ambiguous (more than one axis of that length) or already-1-D-safe
    operands are left alone.

    Parameters
    ----------
    operand : Quantity
        The operand array (any rank).
    target_shape : tuple of int
        The target component's shape, which the output must keep.

    Returns
    -------
    Quantity
        The operand, reshaped (squeezed, or oriented) as needed so
        that ``np.broadcast_shapes(result.shape, target_shape) ==
        target_shape``.

    Raises
    ------
    AlignmentError
        If the operand cannot broadcast onto the target's shape;
        carries `REMEDY`.
    """
    operand = as_quantity(operand)
    out = operand
    if operand.ndim > len(target_shape):
        non_singular = tuple(n for n in operand.shape if n > 1)
        if len(non_singular) > len(target_shape):
            raise AlignmentError(
                f"operand of shape {operand.shape} cannot broadcast onto "
                f"target shape {target_shape}: it is not singular down to "
                f"the target's rank",
                remedy=REMEDY,
            )
        out = operand.reshape(non_singular or (1,) * len(target_shape))
    elif operand.ndim == 1 and len(target_shape) > 1 and operand.shape[0] != 1:
        matches = [
            axis
            for axis, size in enumerate(target_shape)
            if size == operand.shape[0] and size != 1
        ]
        if len(matches) == 1:
            shape = [1] * len(target_shape)
            shape[matches[0]] = operand.shape[0]
            out = operand.reshape(tuple(shape))
    try:
        result_shape = np.broadcast_shapes(out.shape, target_shape)
    except ValueError:
        result_shape = None
    if result_shape != tuple(target_shape):
        raise AlignmentError(
            f"operand of shape {operand.shape} cannot broadcast onto the "
            f"target's shape {tuple(target_shape)}",
            remedy=REMEDY,
        )
    return out

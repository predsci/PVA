"""Trilinear magnetic null-point finding (Haynes & Parnell 2007).

The method is the trilinear null-point finder of Haynes & Parnell 2007
as implemented in PlasmaPy's ``plasmapy.analysis.nullpoint``; this
module is written independently, without that dependency.

Pure numerics over a rectilinear vector field sampled as three
same-shape arrays ``(fr, ft, fp)`` -- native units, unit-free,
index-space throughout.  Nothing here imports Qt or pyvista; every
function takes and returns plain :class:`numpy.ndarray` objects, so the
module is importable and unit-testable in any headless context.  The
node wrapper (``base/nodes/functions/calculus.py``'s ``NullPointsNode``)
owns the unit bookkeeping, the physical (metric-scaled) Jacobian, and
the mesh payload.

Method, in three stages over each cell of the ``(nr-1, nt-1, np-1)``
grid of cells:

1. :func:`candidate_cells` -- a vectorized sign-change filter: a cell
   is a candidate only if each of the three components can vanish
   somewhere inside it (its corner values span zero).  Cheap, but
   admits false positives (each component crosses zero somewhere in
   the cell, but not all three at the same point).
2. :func:`cell_has_null` (built on :func:`face_crossings`) -- the
   bilinear face-curve existence test: on each of the cell's 6 faces,
   two of the three components are exactly bilinear; where their zero
   curves cross, the third component's value is evaluated.  A null can
   exist in the cell only if, for every one of the three axis-aligned
   face pairings, the pooled evaluations of the "third" component
   change sign (or hit exact zero) -- a necessary condition that
   eliminates stage 1's false positives.
3. :func:`newton_trilinear` -- Newton's method on the exact trilinear
   interpolant, started from the cell center, the midpoint of stage
   2's two opposite-sign face points, and each of those face points
   nudged inward; the first start to converge wins, and a null proven
   to exist by stage 2 is never dropped even when every start fails
   (the face-point midpoint is kept as a fallback position with its
   residual).

:func:`find_nulls` drives all three stages and deduplicates nulls found
from more than one candidate cell sharing a face, edge, or corner.
:func:`classify` turns a physical 3x3 Jacobian at a null into its
type, spiral flag, determinant, and spine / fan-normal eigenvectors
(Parnell et al. 1996 sign convention).

Corner convention: a cell's eight corner values are indexed
``c[a, b, c]`` for ``a`` along r, ``b`` along theta, ``c`` along phi,
each in ``{0, 1}``; local cell coordinates ``xi = (x, y, z)`` in
``[0, 1]**3`` run along the same three axes.  The trilinear interpolant
is
``f(xi) = sum_abc c[a, b, c] * w(a, x) * w(b, y) * w(c, z)``
with ``w(0, u) = 1 - u`` and ``w(1, u) = u``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "NullCells",
    "candidate_cells",
    "face_crossings",
    "cell_has_null",
    "cell_jacobian",
    "newton_trilinear",
    "find_nulls",
    "classify",
]

#: Face-parameter tolerance: a root just outside [0, 1] by this much is
#: still kept (grazing intersections at a cell boundary).
_FACE_EPS = 1e-9

#: Newton convergence / cell-escape tolerances (module docstring,
#: stage 3).
_NEWTON_MAX_ITER = 50
_NEWTON_STEP_TOL = 1e-12
_NEWTON_RESIDUAL_SCALE = 1e-14
_NEWTON_ESCAPE = 0.25

#: A converged xi must fall within this margin of [0, 1]**3 to be
#: accepted (then clamped to [0, 1]**3); outside it, convergence is
#: reported as failure so the caller falls through to the next start
#: -- a root genuinely outside the cell is not this cell's null.
_NEWTON_ACCEPT_MARGIN = 1e-9

#: Dedup tolerance on a null's global (cell + xi) index-space position.
_DEDUP_TOL = 1e-6

#: How far a face-crossing restart point is nudged off the boundary
#: before being handed to Newton.
_NUDGE = 1e-3


@dataclass
class NullCells:
    """One :func:`find_nulls` result set.

    Parameters
    ----------
    cells : ndarray
        ``(M, 3)`` int, the lower-corner index of each null's cell.
    xi : ndarray
        ``(M, 3)`` float, each null's local cell coordinate in
        ``[0, 1]**3``.
    residual : ndarray
        ``(M,)`` float, each null's dimensionless Newton residual
        (module docstring, stage 3).
    """

    cells: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.int64))
    xi: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float64))
    residual: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float64))


# ---------------------------------------------------------------------------
# Stage 1 -- candidate cells
# ---------------------------------------------------------------------------


def _corner_views(v: np.ndarray) -> tuple[np.ndarray, ...]:
    """The eight corner views of every cell in ``v`` (shape ``(nr-1,
    nt-1, np-1)`` each; no copies)."""
    return (
        v[:-1, :-1, :-1],
        v[:-1, :-1, 1:],
        v[:-1, 1:, :-1],
        v[:-1, 1:, 1:],
        v[1:, :-1, :-1],
        v[1:, :-1, 1:],
        v[1:, 1:, :-1],
        v[1:, 1:, 1:],
    )


def _can_vanish(v: np.ndarray) -> np.ndarray:
    """Per cell: True where this component's eight corners span zero
    and none is NaN.

    Accumulates ``lo``/``hi`` in place, one corner view at a time,
    rather than stacking all eight into one ``(8, ...)`` array first
    (``np.minimum.reduce``/``np.maximum.reduce`` on a tuple do exactly
    that) -- on a 201x201x401 field this is the difference between a
    multi-gigabyte transient and a few hundred megabytes. NaN
    propagates through ``np.minimum``/``np.maximum``, so ``lo`` alone
    carries the NaN-exclusion signal."""
    corners = _corner_views(v)
    lo = corners[0].copy()
    hi = corners[0].copy()
    for c in corners[1:]:
        np.minimum(lo, c, out=lo)
        np.maximum(hi, c, out=hi)
    return (lo <= 0.0) & (hi >= 0.0) & ~np.isnan(lo)


def candidate_cells(fr: np.ndarray, ft: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """Cells where every component's corners span zero (module
    docstring, stage 1).

    Returns
    -------
    ndarray
        ``(M, 3)`` int, the lower-corner index of each candidate cell.
    """
    fr = np.asarray(fr, dtype=np.float64)
    ft = np.asarray(ft, dtype=np.float64)
    fp = np.asarray(fp, dtype=np.float64)
    mask = _can_vanish(fr) & _can_vanish(ft) & _can_vanish(fp)
    return np.argwhere(mask)


# ---------------------------------------------------------------------------
# Stage 2 -- bilinear face-curve existence test
# ---------------------------------------------------------------------------


def _bilinear_coeffs(face: np.ndarray) -> tuple[float, float, float, float]:
    """``f(s, t) = a + b s + c t + d s t`` coefficients from a face's
    2x2 corner array (``face[0, 0]`` at ``(s, t) = (0, 0)``, etc.)."""
    f00 = float(face[0, 0])
    f10 = float(face[1, 0])
    f01 = float(face[0, 1])
    f11 = float(face[1, 1])
    return f00, f10 - f00, f01 - f00, f11 - f10 - f01 + f00


def _solve_face_pair(
    fi: tuple[float, float, float, float],
    fj: tuple[float, float, float, float],
    fk: tuple[float, float, float, float],
) -> list[tuple[float, float, float]]:
    """Where the zero curves ``fi = 0`` and ``fj = 0`` cross on one
    face, evaluating ``fk`` at each crossing.

    Returns a list of ``(s, t, fk_value)``, kept only where both ``s``
    and ``t`` fall in ``[-eps, 1 + eps]``.
    """
    ai, bi, ci, di = fi
    aj, bj, cj, dj = fj
    ak, bk, ck, dk = fk
    a2 = bi * dj - bj * di
    a1 = ai * dj + bi * cj - aj * di - bj * ci
    a0 = ai * cj - aj * ci
    scale = max(abs(ai), abs(bi), abs(ci), abs(di), abs(aj), abs(bj), abs(cj), abs(dj), 1.0)

    roots: list[float] = []
    if abs(a2) < 1e-14 * scale:
        if abs(a1) < 1e-14 * scale:
            return []  # parallel / coincident: no isolated crossing
        roots.append(-a0 / a1)
    else:
        disc = a1 * a1 - 4.0 * a2 * a0
        if disc < 0.0:
            return []
        sq = np.sqrt(disc)
        roots.append((-a1 + sq) / (2.0 * a2))
        roots.append((-a1 - sq) / (2.0 * a2))

    out: list[tuple[float, float, float]] = []
    for s in roots:
        if not (-_FACE_EPS <= s <= 1.0 + _FACE_EPS):
            continue
        di_s = ci + di * s
        dj_s = cj + dj * s
        if abs(di_s) >= abs(dj_s):
            denom, num = di_s, ai + bi * s
        else:
            denom, num = dj_s, aj + bj * s
        if abs(denom) < 1e-300:
            continue
        t = -num / denom
        if not (-_FACE_EPS <= t <= 1.0 + _FACE_EPS):
            continue
        fk_val = ak + bk * s + ck * t + dk * s * t
        out.append((s, t, fk_val))
    return out


def _face_points(
    c1: np.ndarray, c2: np.ndarray, c3: np.ndarray
) -> dict[int, list[tuple[np.ndarray, float]]]:
    """For each of the three cyclic pairings -- keyed by ``k``, the
    "third" component evaluated -- every ``(xi, fk_value)`` candidate
    point pooled from **all six faces** of the cell: ``(fi, fj)`` are
    the other two components, whose zero curves are intersected on
    each face in turn (a trilinear component restricted to any face is
    bilinear in that face's two free coordinates, regardless of which
    axis the face fixes), and ``fk`` is evaluated at each kept
    intersection (module docstring, stage 2)."""
    comps = (
        np.asarray(c1, dtype=np.float64),
        np.asarray(c2, dtype=np.float64),
        np.asarray(c3, dtype=np.float64),
    )
    out: dict[int, list[tuple[np.ndarray, float]]] = {0: [], 1: [], 2: []}
    for k in range(3):
        fi_idx, fj_idx = (a for a in range(3) if a != k)
        for ax in range(3):
            free = [a for a in range(3) if a != ax]
            for v in (0, 1):
                fi = _bilinear_coeffs(np.take(comps[fi_idx], v, axis=ax))
                fj = _bilinear_coeffs(np.take(comps[fj_idx], v, axis=ax))
                fk = _bilinear_coeffs(np.take(comps[k], v, axis=ax))
                for s, t, fk_val in _solve_face_pair(fi, fj, fk):
                    xi = np.empty(3, dtype=np.float64)
                    xi[ax] = float(v)
                    xi[free[0]] = s
                    xi[free[1]] = t
                    out[k].append((xi, fk_val))
    return out


def _has_sign_change(values: list[float]) -> bool:
    if not values:
        return False
    if any(v == 0.0 for v in values):
        return True
    return any(v > 0.0 for v in values) and any(v < 0.0 for v in values)


def _cell_has_null_from_points(points: dict[int, list[tuple[np.ndarray, float]]]) -> bool:
    """The :func:`cell_has_null` test, given an already-computed
    :func:`_face_points` result (:func:`find_nulls` computes it once
    per candidate cell and shares it with :func:`_face_crossings_from_points`,
    rather than recomputing it for each)."""
    for k in range(3):
        values = [fk for _, fk in points[k]]
        if not _has_sign_change(values):
            return False
    return True


def cell_has_null(c1: np.ndarray, c2: np.ndarray, c3: np.ndarray) -> bool:
    """True iff, for every one of the three cyclic pairings, the
    pooled ``fk`` values from :func:`face_crossings`' underlying
    analysis contain both signs (or an exact zero) -- module
    docstring, stage 2.  ``c1``/``c2``/``c3`` are each one cell's
    ``(2, 2, 2)`` corner values (r/theta/phi components, in that
    order)."""
    return _cell_has_null_from_points(_face_points(c1, c2, c3))


def _face_crossings_from_points(
    points: dict[int, list[tuple[np.ndarray, float]]]
) -> tuple[np.ndarray, np.ndarray]:
    """The :func:`face_crossings` result, given an already-computed
    :func:`_face_points` result (see :func:`_cell_has_null_from_points`)."""
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    for k in range(3):
        pts = points[k]
        if not pts:
            continue
        values = [fk for _, fk in pts]
        i_max = int(np.argmax(values))
        i_min = int(np.argmin(values))
        if values[i_max] < 0.0 or values[i_min] > 0.0:
            continue  # this pairing's pooled values do not straddle zero
        separation = values[i_max] - values[i_min]
        if best is None or separation > best[0]:
            best = (separation, pts[i_max][0], pts[i_min][0])
    if best is None:
        nan = np.full(3, np.nan)
        return nan, nan.copy()
    return best[1], best[2]


def face_crossings(
    c1: np.ndarray, c2: np.ndarray, c3: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The two opposite-sign face points, from the pairing whose signs
    are best separated, used as Newton restarts (module docstring,
    stage 2 / 3).

    Returns
    -------
    tuple of ndarray
        Two ``(3,)`` local cell coordinates whose ``fk`` values (see
        :func:`cell_has_null`) have opposite sign; both arrays are
        filled with NaN when no pairing has a sign-straddling pair of
        face points.
    """
    return _face_crossings_from_points(_face_points(c1, c2, c3))


# ---------------------------------------------------------------------------
# Stage 3 -- Newton refinement on the trilinear interpolant
# ---------------------------------------------------------------------------


def _bilinear_eval2(d: np.ndarray, u: float, v: float) -> float:
    return float(
        d[0, 0] * (1.0 - u) * (1.0 - v)
        + d[1, 0] * u * (1.0 - v)
        + d[0, 1] * (1.0 - u) * v
        + d[1, 1] * u * v
    )


def _trilinear_eval(corner: np.ndarray, x: float, y: float, z: float) -> float:
    wx = (1.0 - x, x)
    wy = (1.0 - y, y)
    wz = (1.0 - z, z)
    total = 0.0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                total += corner[a, b, c] * wx[a] * wy[b] * wz[c]
    return float(total)


def _trilinear_grad(corner: np.ndarray, x: float, y: float, z: float) -> np.ndarray:
    """``d f / d(x, y, z)`` of the trilinear interpolant -- each
    partial is the bilinear interpolation, over the other two axes, of
    the corner difference along its own axis (a trilinear function is
    affine in each variable, so its partial derivative w.r.t. that
    variable does not depend on it)."""
    dx = corner[1] - corner[0]  # over (y, z)
    dy = corner[:, 1] - corner[:, 0]  # over (x, z)
    dz = corner[:, :, 1] - corner[:, :, 0]  # over (x, y)
    return np.array(
        [
            _bilinear_eval2(dx, y, z),
            _bilinear_eval2(dy, x, z),
            _bilinear_eval2(dz, x, y),
        ]
    )


def cell_jacobian(c1: np.ndarray, c2: np.ndarray, c3: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """The 3x3 local-coordinate Jacobian ``d F / d xi`` of the
    trilinear interpolant at ``xi``, ``F = (f_r, f_theta, f_phi)``
    (row ``m`` is component ``m``'s gradient) -- the module helper the
    node scales to a physical Jacobian (module docstring)."""
    x, y, z = (float(c) for c in xi)
    comps = (
        np.asarray(c1, dtype=np.float64),
        np.asarray(c2, dtype=np.float64),
        np.asarray(c3, dtype=np.float64),
    )
    return np.stack([_trilinear_grad(c, x, y, z) for c in comps], axis=0)


def newton_trilinear(
    c1: np.ndarray, c2: np.ndarray, c3: np.ndarray, xi0: np.ndarray
) -> tuple[np.ndarray, bool]:
    """Newton's method on the trilinear interpolant, from ``xi0``
    (module docstring, stage 3).

    A converged ``xi`` is only **accepted** -- clamped to ``[0,
    1]**3`` and reported converged -- when it falls within
    :data:`_NEWTON_ACCEPT_MARGIN` of that cube; a root that converges
    cleanly but lands outside it is not this cell's null, and is
    reported as a failed start so the caller (:func:`find_nulls`)
    falls through to the next one.

    Returns
    -------
    xi : ndarray
        ``(3,)``, the (accepted or last) local cell coordinate;
        clamped to ``[0, 1]**3`` only when accepted.
    converged : bool
        True iff the step or residual tolerance was met, **and** the
        resulting ``xi`` was within the acceptance margin of ``[0,
        1]**3``, before the iteration budget ran out or ``xi`` left
        the cell's (wider) escape bounds.
    """
    comps = (
        np.asarray(c1, dtype=np.float64),
        np.asarray(c2, dtype=np.float64),
        np.asarray(c3, dtype=np.float64),
    )
    corner_max = max(float(np.max(np.abs(c))) for c in comps)
    scale = corner_max if corner_max > 0.0 else 1.0
    xi = np.array(xi0, dtype=np.float64, copy=True)

    def _accept(candidate: np.ndarray) -> tuple[np.ndarray, bool]:
        margin = _NEWTON_ACCEPT_MARGIN
        if np.all(candidate >= -margin) and np.all(candidate <= 1.0 + margin):
            return np.clip(candidate, 0.0, 1.0), True
        return candidate, False

    for _ in range(_NEWTON_MAX_ITER):
        x, y, z = xi
        f_val = np.array([_trilinear_eval(c, x, y, z) for c in comps])
        if np.max(np.abs(f_val)) < _NEWTON_RESIDUAL_SCALE * scale:
            return _accept(xi)
        jac = np.stack([_trilinear_grad(c, x, y, z) for c in comps], axis=0)
        try:
            delta = np.linalg.solve(jac, f_val)
        except np.linalg.LinAlgError:
            return xi, False
        xi = xi - delta
        if np.any(xi < -_NEWTON_ESCAPE) or np.any(xi > 1.0 + _NEWTON_ESCAPE):
            return xi, False
        if np.max(np.abs(delta)) < _NEWTON_STEP_TOL:
            return _accept(xi)
    return xi, False


# ---------------------------------------------------------------------------
# Orchestration -- find_nulls
# ---------------------------------------------------------------------------


def _nudge_inward(p: np.ndarray, eps: float = _NUDGE) -> np.ndarray:
    q = np.array(p, dtype=np.float64, copy=True)
    q[q <= 0.0] = eps
    q[q >= 1.0] = 1.0 - eps
    return q


def _residual_at(
    c1: np.ndarray, c2: np.ndarray, c3: np.ndarray, xi: np.ndarray
) -> float:
    x, y, z = xi
    f_val = np.array(
        [_trilinear_eval(c1, x, y, z), _trilinear_eval(c2, x, y, z), _trilinear_eval(c3, x, y, z)]
    )
    corners = np.stack([c1, c2, c3], axis=-1).reshape(-1, 3)
    corner_max = float(np.max(np.linalg.norm(corners, axis=-1)))
    denom = corner_max if corner_max > 0.0 else 1.0
    return float(np.linalg.norm(f_val) / denom)


def _dedupe(
    cells: np.ndarray, xi: np.ndarray, residual: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drop later nulls whose global (cell + xi) index-space position
    matches an earlier one within :data:`_DEDUP_TOL` on every axis
    (module docstring: the same null found via a shared face / edge /
    corner)."""
    n = cells.shape[0]
    if n == 0:
        return cells, xi, residual
    positions = cells.astype(np.float64) + xi
    keep = np.ones(n, dtype=bool)
    for a in range(n):
        if not keep[a]:
            continue
        for b in range(a + 1, n):
            if keep[b] and np.all(np.abs(positions[a] - positions[b]) < _DEDUP_TOL):
                keep[b] = False
    return cells[keep], xi[keep], residual[keep]


def find_nulls(fr: np.ndarray, ft: np.ndarray, fp: np.ndarray) -> NullCells:
    """Locate every null in a rectilinear vector field (module
    docstring, stages 1-3, then dedup).

    Parameters
    ----------
    fr, ft, fp : ndarray
        The three components, native units, all shape ``(nr, nt,
        np)`` with ``nr, nt, np >= 2``.

    Returns
    -------
    NullCells
    """
    fr = np.asarray(fr, dtype=np.float64)
    ft = np.asarray(ft, dtype=np.float64)
    fp = np.asarray(fp, dtype=np.float64)

    cells_out: list[np.ndarray] = []
    xi_out: list[np.ndarray] = []
    residual_out: list[float] = []

    center = np.array([0.5, 0.5, 0.5])
    for ijk in candidate_cells(fr, ft, fp):
        ii, jj, kk = (int(v) for v in ijk)
        c1 = fr[ii : ii + 2, jj : jj + 2, kk : kk + 2]
        c2 = ft[ii : ii + 2, jj : jj + 2, kk : kk + 2]
        c3 = fp[ii : ii + 2, jj : jj + 2, kk : kk + 2]
        points = _face_points(c1, c2, c3)  # shared by both stage-2 checks below
        if not _cell_has_null_from_points(points):
            continue
        p_pos, p_neg = _face_crossings_from_points(points)
        if np.any(np.isnan(p_pos)) or np.any(np.isnan(p_neg)):
            # cell_has_null already proved existence; every
            # _has_sign_change pairing also satisfies the straddle
            # check above, so this should not happen in practice --
            # fall back to the cell center rather than dropping a
            # proven null.
            mid = center
            starts = (center,)
        else:
            mid = 0.5 * (p_pos + p_neg)
            starts = (
                center,
                mid,
                _nudge_inward(p_pos),
                _nudge_inward(p_neg),
            )
        result_xi: np.ndarray | None = None
        for start in starts:
            xi, converged = newton_trilinear(c1, c2, c3, start)
            if converged:
                result_xi = xi
                break
        if result_xi is None:
            # The face test proved existence -- never drop a proven null.
            result_xi = np.clip(mid, 0.0, 1.0)

        cells_out.append(np.array([ii, jj, kk], dtype=np.int64))
        xi_out.append(result_xi)
        residual_out.append(_residual_at(c1, c2, c3, result_xi))

    cells_arr = (
        np.stack(cells_out, axis=0) if cells_out else np.empty((0, 3), dtype=np.int64)
    )
    xi_arr = np.stack(xi_out, axis=0) if xi_out else np.empty((0, 3), dtype=np.float64)
    residual_arr = np.asarray(residual_out, dtype=np.float64)

    cells_arr, xi_arr, residual_arr = _dedupe(cells_arr, xi_arr, residual_arr)
    return NullCells(cells_arr, xi_arr, residual_arr)


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def _unit(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    if norm <= 0.0:
        return v
    return v / norm


def _sign_fixed(v: np.ndarray) -> np.ndarray:
    """Flip ``v`` so its first component with magnitude > 1e-12 is
    positive (module docstring's fixed sign convention)."""
    for c in v:
        if abs(c) > 1e-12:
            return -v if c < 0.0 else v
    return v


def classify(J: np.ndarray) -> tuple[int, int, float, np.ndarray, np.ndarray]:
    """Classify a null from its physical 3x3 Jacobian (Parnell et al.
    1996 sign convention; module docstring).

    Parameters
    ----------
    J : ndarray
        The physical Jacobian in the local orthonormal spherical frame
        at the null (built by the node -- see
        ``base/nodes/functions/calculus.py``'s ``NullPointsNode``).

    Returns
    -------
    type : int
        ``+1`` (positive / B-type, ``det(J) < 0``), ``-1`` (negative /
        A-type, ``det(J) > 0``), or ``0`` (degenerate, ``det(J)`` ~ 0).
    spiral : int
        ``1`` iff the two non-spine eigenvalues are a complex
        conjugate pair, else ``0``.
    det : float
        ``det(J)``.
    spine : ndarray
        ``(3,)`` unit spine eigenvector (all-NaN when no eigenvalue is
        real).
    fan_normal : ndarray
        ``(3,)`` unit normal to the fan plane -- the matching real
        left eigenvector of ``J`` (right eigenvector of ``J.T``);
        all-NaN alongside ``spine``.
    """
    j = np.asarray(J, dtype=np.float64)
    det = float(np.linalg.det(j))
    w, v = np.linalg.eig(j)

    max_abs_w = float(np.max(np.abs(w))) if w.size else 0.0
    tol = 1e-9 * max_abs_w if max_abs_w > 0.0 else 1e-9
    is_real = np.abs(w.imag) <= tol
    real_idx = np.flatnonzero(is_real)

    if real_idx.size == 0:
        nan = np.full(3, np.nan)
        return 0, 0, det, nan, nan.copy()

    det_sign = 0.0 if abs(det) < 1e-300 else float(np.sign(det))
    matching = [i for i in real_idx if det_sign != 0.0 and np.sign(w[i].real) == det_sign]
    candidates = matching if matching else list(real_idx)
    spine_idx = max(candidates, key=lambda i: abs(w[i].real))
    lam = w[spine_idx].real

    other_idx = [i for i in range(3) if i != spine_idx]
    spiral = 1 if all(not is_real[i] for i in other_idx) else 0

    spine = _sign_fixed(_unit(v[:, spine_idx].real))

    w_t, v_t = np.linalg.eig(j.T)
    fan_idx = int(np.argmin(np.abs(w_t - lam)))
    fan_normal = _sign_fixed(_unit(v_t[:, fan_idx].real))

    type_ = 0 if abs(det) < 1e-300 else (1 if det < 0.0 else -1)
    return type_, spiral, det, spine, fan_normal

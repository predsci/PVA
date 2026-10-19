"""Analytic base shapes that seed an opacity function's control points.

Each :class:`Shape` is a fixed curve over the normalized scalar 0..1.
:func:`sample_shape` evaluates it on a fine grid and squashes the result
to span exactly 0..1; :func:`shape_points` thins that to a handful of
control points that form a valid
:attr:`~_pva.base.opacity_functions.OpacityFunction.points` tuple.
Qt-free; the interactive editor offers the shapes as starting curves.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .errors import ValidationError
from .opacity_functions import Interp

__all__ = [
    "DEFAULT_SHAPE_POINTS",
    "SHAPES",
    "SHAPE_SAMPLES",
    "Shape",
    "get_shape",
    "sample_shape",
    "shape_names",
    "shape_points",
]

#: Samples the shape is evaluated at before thinning.
SHAPE_SAMPLES = 256

#: Default number of control points a shape is thinned to.
DEFAULT_SHAPE_POINTS = 17


@dataclass(frozen=True)
class Shape:
    """One analytic base shape.

    Attributes
    ----------
    name : str
        The display name.
    fn : callable
        Maps ``x`` in 0..1 (an array) to raw values.
    interp : str
        The interpolation the editor suggests for the shape.
    """

    name: str
    fn: Callable[[np.ndarray], np.ndarray]
    interp: Interp


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-10.0 * (x - 0.5)))


def _gaussian(x: np.ndarray) -> np.ndarray:
    return np.exp(-((x - 0.5) ** 2) / (2.0 * 0.15**2))


def _staircase(x: np.ndarray) -> np.ndarray:
    return np.where(x < 1.0 / 3.0, 0.0, np.where(x < 2.0 / 3.0, 0.5, 1.0))


#: The shapes, in editor order (ramps, S-curves, bumps, steps).  Mirror
#: images are left to the editor's flip buttons, so no shape here is the
#: reverse or inversion of another.
SHAPES: tuple[Shape, ...] = (
    Shape("linear", lambda x: x, "smooth"),
    Shape("quadratic", lambda x: x**2, "smooth"),
    Shape("square root", np.sqrt, "smooth"),
    Shape("cubic", lambda x: x**3, "smooth"),
    Shape("exponential", lambda x: np.exp(4.0 * x), "smooth"),
    Shape("logarithmic", lambda x: np.log(1.0 + 9.0 * x), "smooth"),
    Shape("sigmoid", _sigmoid, "smooth"),
    Shape("smoothstep", lambda x: 0.5 - 0.5 * np.cos(np.pi * x), "smooth"),
    Shape("gaussian", _gaussian, "smooth"),
    Shape("sine bump", lambda x: np.sin(np.pi * x), "smooth"),
    Shape("triangle", lambda x: 1.0 - np.abs(2.0 * x - 1.0), "linear"),
    Shape("step", lambda x: (x >= 0.5).astype(float), "step"),
    Shape("staircase", _staircase, "step"),
)


def shape_names() -> tuple[str, ...]:
    """The shape names, in editor order."""
    return tuple(shape.name for shape in SHAPES)


def get_shape(name: str) -> Shape:
    """The shape called ``name``.

    Raises
    ------
    ~_pva.base.errors.ValidationError
        If no shape has that name.
    """
    for shape in SHAPES:
        if shape.name == name:
            return shape
    raise ValidationError(f"unknown opacity shape {name!r}")


def _squash(values: np.ndarray) -> np.ndarray:
    """``values`` min-max scaled to 0..1 (zeros when constant)."""
    values = np.asarray(values, dtype=float)
    low, high = float(values.min()), float(values.max())
    if not high > low:
        return np.zeros_like(values)
    return (values - low) / (high - low)


def sample_shape(name: str, n: int = SHAPE_SAMPLES) -> np.ndarray:
    """The shape ``name`` at ``n`` evenly spaced scalars over 0..1,
    squashed so its minimum is 0 and its maximum 1."""
    return _squash(get_shape(name).fn(np.linspace(0.0, 1.0, n)))


def shape_points(
    name: str, count: int = DEFAULT_SHAPE_POINTS
) -> tuple[tuple[float, float], ...]:
    """The shape ``name`` thinned to ``count`` control points.

    ``count`` is clamped to 2..:data:`SHAPE_SAMPLES`.  A step shape is
    evaluated at the points directly, so a sparse result keeps its hard
    edges.
    """
    count = min(SHAPE_SAMPLES, max(2, int(count)))
    shape = get_shape(name)
    grid = np.linspace(0.0, 1.0, SHAPE_SAMPLES)
    xs = np.linspace(0.0, 1.0, count)
    if shape.interp == "step":
        # Evaluate the jump function at the points themselves, scaled by
        # the dense samples' range, so an edge that falls between grid
        # samples still lands on the right-hand side of the jump.
        raw = np.asarray(shape.fn(grid), dtype=float)
        low, high = float(raw.min()), float(raw.max())
        scale = (high - low) or 1.0
        ys = (np.asarray(shape.fn(xs), dtype=float) - low) / scale
    else:
        ys = np.interp(xs, grid, sample_shape(name))
    ys = np.clip(np.round(ys, 6), 0.0, 1.0)
    return tuple((float(x), float(y)) for x, y in zip(xs, ys))

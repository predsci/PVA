"""Colors: RGBA construction Functions for the Plot node's ``colors``
port (``color_by = 'rgba'``).

SCHEMA (Functions > Colors): three hand-written nodes, each outputting
a plain ``primitive(array)`` of shape ``(N, 4)`` float64 0-1
(dimensionless) -- exactly the shape :func:`~_pva.base.nodes.leaves.
colors_rows` accepts on the Plot node's ``colors`` port.

- :class:`ColormapNode` -- matplotlib colormap lookup over a scalar
  array or dataset component, mirroring the Plot node's own
  ``cmap``/``reverse``/``clim``/``log_scale`` rows (:mod:`_pva.base.
  colormaps`) plus an optional per-row ``alpha`` override.
- :class:`RandomColorsNode` -- a deterministic (seeded) random fill,
  sized from an explicit ``n`` or from an upstream payload's own row
  count (``like``) -- the quick stand-in for "some distinguishable
  color per line/point" with nothing real to map.
- :class:`ComposeRgbaNode` -- assembles separate r/g/b/(optional a)
  channels (arrays or scalars, broadcast together) into rows, honoring
  a 0-1 or 0-255 input convention.

matplotlib is imported lazily inside :meth:`ColormapNode.evaluate` --
importing this module alone never pulls it in (mirrors ``base/
colormaps.py``'s own lazy-import discipline).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from astropy import units as u

from ... import custom_colormaps
from ...colormaps import colormap_names, compose_cmap
from ...dataset import FieldLines, GridDataset, StackDataset
from ...mesh import MeshDataset
from ...params import Parameter, ParameterSet, ParamKind
from ...primitives import Array, Number
from ...registries import register_node
from ...settings import get_settings
from ..abc import FunctionNode, Kind, Port
from ._scaffold import (
    default_component,
    evaluation_error,
    get_input,
    guard,
    refresh_component_param,
    require,
)
from .registry_entries import COMPONENT_CHOICES

__all__ = ["ColormapNode", "RandomColorsNode", "ComposeRgbaNode"]

#: A port accepting either a bare number or an array (Compose RGBA's
#: r/g/b/a channels, Random Colors'/Colormap's ``alpha``).
_NUMBER_OR_ARRAY: tuple[Kind, ...] = (
    Kind("primitive", "array"),
    Kind("primitive", "number"),
)


def _row_alpha(
    node: FunctionNode, payload: object, n: int, default: float
) -> np.ndarray:
    """The ``(n,)`` alpha column: ``payload`` (a connected ``alpha``
    port's value) when given, else ``default`` (the ``alpha``
    parameter) broadcast to every row.

    Raises
    ------
    EvaluationError
        If ``payload`` is neither a Number nor an Array, or an Array
        whose length is not ``n``.
    """
    if payload is None:
        return np.full(n, default)
    if isinstance(payload, Number):
        return np.full(n, float(payload.quantity.value))
    if isinstance(payload, Array):
        arr = np.asarray(payload.quantity.value, dtype=np.float64).reshape(-1)
        require(
            node,
            arr.size == n,
            f"alpha has {arr.size} rows; expected {n} (one per row)",
        )
        return arr
    raise evaluation_error(
        node, f"alpha must be a number or array; got {type(payload).__name__}"
    )


@register_node(
    family="functions",
    icon="mdi.palette",
    menu_path=("Functions", "Colors"),
    name="Colormap",
)
class ColormapNode(FunctionNode):
    """``[x: array|dataset, alpha?: array|number] -> Array(N, 4)`` --
    a matplotlib colormap lookup over ``x``'s values.

    Mirrors the Plot node's own colormap rows (``cmap``/``reverse``/
    ``clim``/``log_scale``, :mod:`_pva.base.colormaps`): ``clim`` blank
    auto-ranges to ``x``'s finite min/max (honoring
    :attr:`~_pva.base.params.Parameter.symmetric`, same as Plot's own
    auto-symmetric ``clim``); ``log_scale`` requires a positive lower
    limit. A dataset ``x`` addresses one component via the ``component``
    CHOICE (narrowed by :func:`~_pva.base.nodes.functions._scaffold.
    refresh_component_param`, the Extract pattern) -- blank defaults to
    :func:`~_pva.base.nodes.functions._scaffold.default_component`.

    ``alpha`` (FLOAT; no drive port of its own -- already shadowed by
    the hand-declared ``alpha`` catalog port below) is the uniform
    default; a connected (exposed) ``alpha`` port (a scalar or one
    value per row) overrides
    it, for every **finite** ``x`` row only -- a non-finite ``x`` value
    always renders fully transparent (matplotlib's own colormap
    "bad"-value convention), regardless of the requested alpha.
    """

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "x",
                (Kind("primitive", "array"), Kind("dataset")),
                doc="Scalar values to map (array, or a dataset component)",
                resolves_component=True,
            ),
            Port(
                "alpha",
                _NUMBER_OR_ARRAY,
                optional=True,
                shadows=("alpha",),
                label="Alpha",
                doc="Per-row alpha override (a scalar, or one value per row)",
            ),
        )

    def declare_params(self) -> ParameterSet:
        settings = get_settings()
        names = colormap_names()
        default_cmap = str(settings.get("render.colormap"))
        if default_cmap not in names:
            default_cmap = None
        return ParameterSet(
            (
                Parameter(
                    "component", ParamKind.CHOICE, choices=list(COMPONENT_CHOICES)
                ),
                Parameter(
                    "cmap",
                    ParamKind.COLORMAP,
                    default_cmap,
                    label="Colormap",
                ),
                Parameter("reverse", ParamKind.BOOL, False, label="Reverse colormap"),
                Parameter("clim", ParamKind.RANGE, label="Color limits"),
                Parameter("log_scale", ParamKind.BOOL, False),
                Parameter(
                    "alpha",
                    ParamKind.FLOAT,
                    1.0,
                    minimum=0.0,
                    maximum=1.0,
                    step=0.05,
                ),
            )
        )

    def output_kind(self) -> Kind:
        return Kind("primitive", "array")

    def refresh_domains(self, inputs: dict[str, object]) -> None:
        refresh_component_param(self.params["component"], inputs.get("x"))

    def evaluate(self, inputs: dict[str, object]) -> Array:
        with guard(self):
            import matplotlib  # local: keep base import light
            from matplotlib.colors import LogNorm, Normalize

            x = get_input(self, inputs, "x")
            values = self._values(x)
            lo, hi = self._clim(values)
            log_scale = bool(self.params["log_scale"].value)
            if log_scale:
                require(
                    self,
                    lo > 0.0,
                    f"log_scale requires a positive lower color limit; got {lo:g}",
                )
                norm = LogNorm(vmin=lo, vmax=hi)
            else:
                norm = Normalize(vmin=lo, vmax=hi)
            cmap_name = compose_cmap(
                self.params["cmap"].value, bool(self.params["reverse"].value)
            )
            require(self, cmap_name is not None, "no colormap selected")
            cmap_value = self.params["cmap"].value
            if custom_colormaps.is_custom(cmap_value):
                require(
                    self,
                    custom_colormaps.resolve(custom_colormaps.custom_name(cmap_value))
                    is not None,
                    f"unknown colormap {cmap_value!r}: not in the library or "
                    "this session",
                )
            cmap = matplotlib.colormaps[cmap_name]
            rgba = np.array(cmap(norm(values)), dtype=np.float64)
            alpha_value = self.params["alpha"].value
            alpha = _row_alpha(
                self,
                inputs.get("alpha"),
                values.size,
                1.0 if alpha_value is None else float(alpha_value),
            )
            finite = np.isfinite(values)
            rgba[finite, 3] = alpha[finite]
            return Array(u.Quantity(rgba, u.dimensionless_unscaled))

    def _values(self, x: object) -> np.ndarray:
        if isinstance(x, Array):
            return np.asarray(x.quantity.value, dtype=np.float64).reshape(-1)
        if isinstance(x, (GridDataset, StackDataset)):
            selection = self.params["component"].value or default_component(self, x)
            return np.asarray(
                x.component(selection).value, dtype=np.float64
            ).reshape(-1)
        raise evaluation_error(
            self, f"expected a primitive array or dataset; got {type(x).__name__}"
        )

    def _clim(self, values: np.ndarray) -> tuple[float, float]:
        clim_param = self.params["clim"]
        if not clim_param.is_blank:
            lo, hi = (float(v) for v in clim_param.value)
            return lo, hi
        finite = values[np.isfinite(values)]
        require(self, finite.size > 0, "x has no finite values to map")
        lo, hi = float(np.min(finite)), float(np.max(finite))
        if clim_param.symmetric:
            m = max(abs(lo), abs(hi))
            lo, hi = -m, m
        return lo, hi


@register_node(
    family="functions",
    icon="mdi.dice-multiple-outline",
    menu_path=("Functions", "Colors"),
    name="Random Colors",
)
class RandomColorsNode(FunctionNode):
    """``[like?: array|dataset, alpha?: array|number] -> Array(N, 4)`` --
    ``default_rng(seed).random((n, 3))`` plus alpha: a
    deterministic random fill for when there is no real value array to
    color by.

    ``n`` (INT; no drive port of its own -- already shadowed by the
    hand-declared ``like`` catalog port) is the row count
    when ``like`` is unconnected; connected, ``like`` supplies it
    instead -- an array's first dimension, a `FieldLines`' line count,
    or any other dataset's point count.
    """

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "like",
                (Kind("primitive", "array"), Kind("dataset")),
                optional=True,
                shadows=("n",),
                label="Rows",
                doc=(
                    "Row count source: an array's first dimension, a "
                    "FieldLines' line count, else a dataset's point count"
                ),
            ),
            Port(
                "alpha",
                _NUMBER_OR_ARRAY,
                optional=True,
                shadows=("alpha",),
                label="Alpha",
                doc="Per-row alpha override (a scalar, or one value per row)",
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "n", ParamKind.INT, 32, minimum=1, label="Rows (n)"
                ),
                Parameter("seed", ParamKind.INT, 0, minimum=0),
                Parameter(
                    "alpha",
                    ParamKind.FLOAT,
                    1.0,
                    minimum=0.0,
                    maximum=1.0,
                    step=0.05,
                ),
            )
        )

    def output_kind(self) -> Kind:
        return Kind("primitive", "array")

    def evaluate(self, inputs: dict[str, object]) -> Array:
        with guard(self):
            n = self._row_count(inputs.get("like"))
            seed = int(self.params["seed"].value or 0)
            rows = np.random.default_rng(seed).random((n, 3))
            alpha_value = self.params["alpha"].value
            alpha = _row_alpha(
                self,
                inputs.get("alpha"),
                n,
                1.0 if alpha_value is None else float(alpha_value),
            )
            rgba = np.concatenate([rows, alpha[:, np.newaxis]], axis=1)
            return Array(u.Quantity(rgba, u.dimensionless_unscaled))

    def _row_count(self, like: object) -> int:
        if like is None:
            return int(self.params["n"].value or 32)
        if isinstance(like, Array):
            require(self, like.ndim >= 1, "'like' must have at least one dimension")
            return int(like.shape[0])
        if isinstance(like, FieldLines):
            return like.n_lines
        if isinstance(like, MeshDataset):
            return like.n_points
        if isinstance(like, GridDataset):
            return int(np.prod(like.shape))
        if isinstance(like, StackDataset):
            return int(like.r.size)
        raise evaluation_error(
            self, f"'like' must be an array or dataset; got {type(like).__name__}"
        )


@register_node(
    family="functions",
    icon="mdi.palette-swatch",
    menu_path=("Functions", "Colors"),
    name="Compose RGBA",
)
class ComposeRgbaNode(FunctionNode):
    """``[r, g, b: array|number, a?: array|number] -> Array(N, 4)`` --
    assemble separate channels into RGBA rows.

    Each of ``r``/``g``/``b``/``a`` is a bare number (broadcasts to
    every row) or an array (one value per row); ``a`` absent defaults
    to 1.0 (opaque). ``input_range`` selects whether the channels are
    already 0-1 or 0-255; either way the result is clipped to 0-1.

    Raises
    ------
    EvaluationError
        On a channel that is neither a Number nor an Array, or whose
        array length disagrees with the others (once broadcast).
    """

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port("r", _NUMBER_OR_ARRAY, doc="Red channel"),
            Port("g", _NUMBER_OR_ARRAY, doc="Green channel"),
            Port("b", _NUMBER_OR_ARRAY, doc="Blue channel"),
            Port(
                "a",
                _NUMBER_OR_ARRAY,
                optional=True,
                doc="Alpha channel (default 1.0, opaque)",
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "input_range",
                    ParamKind.CHOICE,
                    "0-1",
                    choices=["0-1", "0-255"],
                    label="Input range",
                ),
            )
        )

    def output_kind(self) -> Kind:
        return Kind("primitive", "array")

    def evaluate(self, inputs: dict[str, object]) -> Array:
        with guard(self):
            a_payload = inputs.get("a")
            has_alpha_channel = a_payload is not None
            names = ("r", "g", "b", "a") if has_alpha_channel else ("r", "g", "b")
            channels = {
                name: self._channel(get_input(self, inputs, name), name)
                for name in ("r", "g", "b")
            }
            if has_alpha_channel:
                channels["a"] = self._channel(a_payload, "a")
            n = max(arr.size for arr in channels.values())
            rows = []
            for name in names:
                arr = channels[name]
                if arr.size == 1:
                    arr = np.full(n, arr[0])
                require(
                    self,
                    arr.size == n,
                    f"{name} has {arr.size} rows; expected 1 or {n}",
                )
                rows.append(arr)
            result = np.stack(rows, axis=1).astype(np.float64)
            if self.params["input_range"].value == "0-255":
                result = result / 255.0
            result = np.clip(result, 0.0, 1.0)
            if not has_alpha_channel:
                # The default alpha (opaque) is already 0-1 -- never the
                # 0-255 convention's concern, and joined after clipping
                # so it is never itself clipped down to it either.
                result = np.concatenate([result, np.ones((n, 1))], axis=1)
            return Array(u.Quantity(result, u.dimensionless_unscaled))

    def _channel(self, payload: object, name: str) -> np.ndarray:
        if isinstance(payload, Number):
            return np.asarray([payload.quantity.value], dtype=np.float64)
        if isinstance(payload, Array):
            return np.asarray(payload.quantity.value, dtype=np.float64).reshape(-1)
        raise evaluation_error(
            self, f"{name} must be a number or array; got {type(payload).__name__}"
        )

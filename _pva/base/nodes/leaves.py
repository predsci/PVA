"""Leaf nodes: Plot, Exporter, Camera — the headless halves.

The Leaves family (SCHEMA, "Graph Schema" > Leaves): scene-terminal
nodes.  This module is Qt-free and never imports pyvisual, pyvista, or
Qt — the ``Plot3d.add_*`` signatures its dispatch tables mirror were
grounded by introspecting the installed pyvisual 1.0.3, and the
viewport is the sole executor of the specs produced here.

- :class:`PlotNode` evaluates to a :class:`RenderSpec` — the Qt-free
  product of render dispatch: which ``Plot3d.add_*`` call, on which
  payload, with which declared arguments and sparse passthrough
  keywords.  Its output kind is ``render(actor)`` (SCHEMA, Plotter):
  the spec renders only once wired into a Plotter's ``scene`` port.
  Plot parameters are **render-only**: the class sets
  ``dirties_on_edit = False``, so editing one redraws the actor and
  never dirties the graph.  A `~_pva.base.dataset.VolumeDataset`
  input dispatches to ``add_volume_dataset`` -- a render-only cube
  with no color_by/color/style/look rows of its own (SCHEMA §
  ``dataset(volume)``).
- :class:`ExporterNode` is the unregistered abstract base for
  :class:`CsvExporterNode` / :class:`HdfExporterNode` /
  :class:`TextExporterNode` — one node per file format, each writing to
  disk on its **export** BUTTON or, with Auto Export on, after every
  pass that began with it dirty (:meth:`ExporterNode.perform_export`, which
  dispatches to the subclass's ``_write``); evaluation alone writes
  nothing.  The screenshot / movie kinds are
  dropped until built (no CHOICE dispatch here any more — the format
  *is* the type).  This is the one true no-output Leaf family
  (:class:`~_pva.base.nodes.abc.LeafNode`).
- :class:`CameraNode` evaluates to a :class:`CameraSpec` (output kind
  ``render(camera)``, same Plotter-wiring contract as Plot); its sole
  optional port, ``pos``, shadows the ``position`` parameter (``Port``'s
  generic ``shadows``).

Plot and Camera are plain :class:`~_pva.base.nodes.abc.Node`\\ s,
not Leaves — they have an output now (SCHEMA, Plotter) — but stay
registered under the ``"leaves"`` family (the Nodes-menu grouping is
unchanged; their menu path now lives under **Plotter**, the Exporters
under a top-level **Export** menu).

Coordinate convention: everything here stays in (r, t, p) — the
rtp → xyz transformation and the float32 render-dtype conversion happen
inside the viewport's ``Plot3d.add_*`` execution, never in the graph.
"""

from __future__ import annotations

import csv
from abc import abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from astropy import units as u

from .. import stacktime
from ..colormaps import colormap_names, compose_cmap
from ..dataset import (
    FieldLines,
    GridDataset,
    StackDataset,
    SurfaceDataset,
    VolumeDataset,
)
from ..errors import EngineError, EvaluationError
from ..geometry import point_from_payload
from ..mesh import MeshDataset, is_lines_only
from ..observer import (
    FOCUS_MODE_LABELS,
    FOCUS_MODES,
    VIEW_MODE_ORDER,
    fov_to_los,
)
from .. import custom_colormaps
from ..opacity_functions import (
    custom_name,
    is_custom,
    library,
    resolve,
    sample_count,
)
from ..params import Parameter, ParameterSet, ParamKind
from ..paths import atomic_target, canonical_path, ensure_dir
from ..plotter_theme import plotter_value
from ..primitives import Array, Number
from ..psi_export import (
    PsiDataset,
    export_directory,
    parse_attribute_text,
    parse_pairs,
    temp_export_directory,
    validate_psi_datasets,
    write_psi_file,
)
from ..registries import register_node
from ..render import CameraSpec, RenderSpec, select_value_array
from ..settings import get_settings
from .abc import Kind, LeafNode, Node, Port
from ._vectors import _POSITION_VECTOR

__all__ = [
    "GRID_DISPATCH",
    "STACK_FORMS",
    "SLICE_TYPES",
    "MESH_STYLES",
    "VOLUME_BLENDINGS",
    "SURFACE_METHODS",
    "SURFACE_POINT_LIMIT",
    "surface_point_count",
    "OPACITY_TRANSFER_FUNCTIONS",
    "plot_relevant_rows",
    "fieldline_coloring",
    "render_counts",
    "colors_rows",
    "reorder_point_rows",
    "RenderSpec",
    "PlotNode",
    "ExportResult",
    "ExporterNode",
    "CsvExporterNode",
    "HdfExporterNode",
    "TextExporterNode",
    "CameraSpec",
    "CameraNode",
]


# ---------------------------------------------------------------------------
# Render dispatch vocabulary (grounded in pyvisual 1.0.3)
# ---------------------------------------------------------------------------

#: Grid free-axis count -> ``Plot3d`` call name (SCHEMA, Leaves).
GRID_DISPATCH: dict[int, str] = {
    0: "add_point",
    1: "add_1d_slice",
    2: "add_2d_slice",
    3: "add_3d_slice",
}

#: Stack render forms -> ``Plot3d`` call name. ``mesh`` renders a
#: `SurfaceDataset`'s own native faces (no reconstruction); ``surface``
#: reconstructs a surface from scattered points (``method``). There is
#: no ``"fieldlines"`` form: a splines-form stack with the
#: ``fieldlines`` BOOL checked dispatches to :data:`FIELDLINES_CALL`
#: instead (``PlotNode._dispatch_stack``).
STACK_FORMS: dict[str, str] = {
    "points": "add_points",
    "splines": "add_splines",
    "surface": "add_surface",
    "mesh": "add_surface_mesh",
}

#: The call a splines-form stack dispatches to when the ``fieldlines``
#: BOOL is checked (``PlotNode._dispatch_stack``).
FIELDLINES_CALL = "add_fieldlines"

#: ``add_3d_slice``'s slice_type literals.
SLICE_TYPES: tuple[str, ...] = ("points", "splines", "slices")

#: ``add_mesh_dataset``'s ``style`` literals -- pyvista's own
#: ``add_mesh(style=...)`` values (SCHEMA § Plot relevance).
MESH_STYLES: tuple[str, ...] = ("surface", "wireframe", "points")

#: ``add_volume_dataset``'s ``blending`` literals -- pyvista's own
#: ``add_volume(blending=...)`` values (SCHEMA § Plot relevance).
VOLUME_BLENDINGS: tuple[str, ...] = (
    "composite",
    "maximum",
    "minimum",
    "additive",
    "average",
)

#: pyvista's named opacity transfer functions (pyvista 0.48.4,
#: ``pyvista.plotting.tools.opacity_transfer_function``) -- the
#: ``opacity`` NUMCHOICE row's ``choices`` (SCHEMA § Plot relevance).
OPACITY_TRANSFER_FUNCTIONS: tuple[str, ...] = (
    "linear",
    "linear_r",
    "geom",
    "geom_r",
    "sigmoid",
    "sigmoid_r",
    "sigmoid_1",
    "sigmoid_2",
    "sigmoid_3",
    "sigmoid_4",
    "sigmoid_5",
    "sigmoid_6",
    "sigmoid_7",
    "sigmoid_8",
    "sigmoid_9",
    "sigmoid_10",
    "sigmoid_15",
    "sigmoid_20",
    "sigmoid_3_r",
    "sigmoid_4_r",
    "sigmoid_5_r",
    "sigmoid_6_r",
    "sigmoid_7_r",
    "sigmoid_8_r",
    "sigmoid_9_r",
    "sigmoid_10_r",
    "foreground",
)

#: ``add_surface``'s method literals (``SurfaceReconstructionType``).
SURFACE_METHODS: tuple[str, ...] = (
    "delaunay_2d",
    "delaunay_3d",
    "reconstruct_surface",
)

#: The most finite points ``add_surface`` reconstructs through. VTK's
#: Delaunay triangulation slows roughly with the square of the point
#: count on traced lines (tens of seconds at 100k points, on the
#: main thread); a stack beyond this is refused at evaluation with a
#: pointer to Downsample instead of freezing the window.
SURFACE_POINT_LIMIT: int = 25_000

#: Declared argument names per dispatched call, in signature order.
#: Blank entries are dropped at spec-build time (engine defaults stand).
_CALL_ARGS: dict[str, tuple[str, ...]] = {
    "add_point": ("dataid",),
    "add_1d_slice": ("dataid",),
    "add_2d_slice": ("dataid",),
    "add_3d_slice": ("axis", "dataid", "slice_type"),
    "add_points": ("axis", "dataid"),
    "add_splines": ("axis", "dataid"),
    "add_fieldlines": ("axis", "dataid"),
    "add_surface": ("axis", "dataid", "method"),
    "add_surface_mesh": ("dataid",),
    "add_mesh_dataset": ("dataid", "style"),
    "add_volume_dataset": ("dataid",),
}

#: The Plot node's declared row names, in declaration order -- the row
#: universe :func:`plot_relevant_rows` filters against (SCHEMA § Plot
#: relevance).  Mirrors :meth:`PlotNode.declare_params`'s order
#: exactly; ``call is None`` returns this tuple verbatim ("show every
#: row").
_PLOT_ROW_ORDER: tuple[str, ...] = (
    "show",
    "color_by",
    "dataid",
    "form",
    "fieldlines",
    "style",
    "axis",
    "slice_type",
    "polarity",
    "random",
    "method",
    "cmap",
    "reverse",
    "color",
    "opacity",
    "blending",
    "shade",
    "clim",
    "log_scale",
    "show_scalar_bar",
    "show_edges",
    "line_width",
    "render_lines_as_tubes",
    "point_size",
    "render_points_as_spheres",
)

#: The ``add_mesh`` / ``add_volume`` keyword layer (SCHEMA § Plot
#: relevance, "render kwargs"): every declared row a call may forward
#: as a passthrough keyword, filtered by relevance and non-blank
#: (``cmap`` rides separately -- it is composed from ``cmap``+
#: ``reverse``, SCHEMA "Global settings").
_RENDER_KWARGS: tuple[str, ...] = (
    "color",
    "opacity",
    "clim",
    "log_scale",
    "show_scalar_bar",
    "show_edges",
    "line_width",
    "render_lines_as_tubes",
    "point_size",
    "render_points_as_spheres",
    "blending",
    "shade",
)

#: Calls whose rendered geometry has edges worth toggling
#: (``show_edges``'s "surface look" relevance group).
_SURFACE_LOOK_CALLS: frozenset[str] = frozenset(
    {"add_2d_slice", "add_surface", "add_surface_mesh"}
)

#: Calls that render as connected lines (the "line look" relevance
#: group -- ``line_width`` and ``render_lines_as_tubes`` -- sans the
#: surface-look/``show_edges`` combination).  pyvisual's own spline
#: and 1-D presets turn tubes *on*; the declared BOOL (default False)
#: forwards whenever the group is relevant, so tubes are an explicit
#: opt-in here, exactly like ``render_points_as_spheres``.
_LINE_LOOK_CALLS: frozenset[str] = frozenset(
    {"add_1d_slice", "add_splines", "add_fieldlines"}
)

#: Calls that render as discrete points (``point_size`` /
#: ``render_points_as_spheres``'s "point look" relevance group).
_POINT_LOOK_CALLS: frozenset[str] = frozenset({"add_point", "add_points"})

#: ``STACK_FORMS`` inverted (call name -> form CHOICE value) -- lets
#: evaluate-time relevance recover the dispatched ``form`` from the
#: dispatched ``call`` without threading it through separately.
#: ``add_fieldlines`` is not itself a member of ``STACK_FORMS`` (it is
#: the splines form's ``fieldlines``-checked dispatch), but it still
#: needs to map back to the ``'splines'`` form for relevance purposes.
_STACK_FORM_BY_CALL: dict[str, str] = {
    call: form for form, call in STACK_FORMS.items()
} | {FIELDLINES_CALL: "splines"}

#: Calls whose own builder does ``moveaxis(axis -> 0)`` before
#: raveling its coordinate arrays (Verified facts) -- ``add_points``'s
#: own ``build_point_polydata`` does this exactly like the spline/slice
#: builders, not only the ones that go on to group points into cells --
#: the only calls whose per-point ``colors`` rows need
#: :func:`reorder_point_rows`; every other call's own point order
#: already matches the payload's flat C order.
_AXIS_REORDER_CALLS: frozenset[str] = frozenset(
    {"add_points", "add_splines", "add_fieldlines", "add_3d_slice"}
)


# ---------------------------------------------------------------------------
# RGBA color resolution: `color_by = 'rgba'`
# ---------------------------------------------------------------------------


def render_counts(
    call: str,
    dataset: MeshDataset | GridDataset | StackDataset,
    *,
    axis: int,
    slice_type: str | None,
) -> tuple[int, int] | None:
    """The ``(P, K)`` point/cell counts ``call`` will render ``dataset``
    with, mirroring pyvisual's own ``build_*_polydata`` builders --
    the pure prediction :meth:`PlotNode.evaluate`'s rgba path
    cross-checks an explicit ``colors`` row count against.

    ``None`` for a call this function does not (or, ``add_surface``,
    deliberately does not) predict -- refused outright by the caller
    rather than guessed at.
    """
    if call == "add_surface":
        return None
    if isinstance(dataset, MeshDataset):
        if call != "add_mesh_dataset":
            return None
        return dataset.n_points, dataset.n_cells
    if isinstance(dataset, SurfaceDataset):
        if call != "add_surface_mesh":
            return None
        return int(dataset.r.size), dataset.n_faces
    if isinstance(dataset, GridDataset):
        shape = dataset.shape
        size = int(np.prod(shape))
        if call == "add_point":
            return 1, 1
        if call == "add_1d_slice":
            return size, 1
        if call == "add_2d_slice":
            free = [n for n in shape if n > 1]
            if len(free) != 2:
                raise ValueError(
                    f"add_2d_slice requires exactly two free axes; got shape {shape}"
                )
            a, b = free
            return size, (a - 1) * (b - 1)
        if call == "add_3d_slice":
            if slice_type == "points":
                return size, size
            if slice_type == "splines":
                return size, size // shape[axis]
            if slice_type == "slices":
                others = [n for i, n in enumerate(shape) if i != axis]
                return size, shape[axis] * (others[0] - 1) * (others[1] - 1)
        return None
    if isinstance(dataset, StackDataset):
        size = int(dataset.r.size)
        shape = dataset.r.shape
        if call in ("add_points", "add_splines", "add_fieldlines") and (
            axis < 0 or axis >= len(shape)
        ):
            raise IndexError(f"axis {axis} out of range for a {len(shape)}-D stack")
        if call == "add_points":
            return size, size
        if call in ("add_splines", "add_fieldlines"):
            return size, size // shape[axis]
        return None
    return None


def _normalize_colors(raw: np.ndarray) -> np.ndarray:
    """``raw`` (any dtype) to float64 0-1: uint8 divides by 255; every
    other dtype is taken as already 0-1, with a non-finite or
    out-of-range value raising."""
    if raw.dtype == np.uint8:
        return raw.astype(np.float64) / 255.0
    values = raw.astype(np.float64)
    if not np.all(np.isfinite(values)):
        raise EvaluationError("colors must be finite")
    lo, hi = float(np.min(values)), float(np.max(values))
    if lo < 0.0 or hi > 1.0:
        raise EvaluationError(
            "colors must be 0-1 (or uint8 0-255); got range "
            f"[{lo:g}, {hi:g}]"
        )
    return values


#: The value-array names a colors stack may use for each channel,
#: compared without regard to case.
_COLOR_CHANNEL_ALIASES: dict[str, tuple[str, ...]] = {
    "r": ("r", "red"),
    "g": ("g", "green"),
    "b": ("b", "blue"),
    "a": ("a", "alpha"),
}


def _color_channel_name(values: Mapping[str, object], channel: str) -> str | None:
    """The value-array name carrying color ``channel`` (``r``/``g``/
    ``b``/``a``) in ``values``, or ``None`` when absent.  Names match
    the channel's aliases without regard to case.

    Raises
    ------
    EvaluationError
        Two value arrays name the same channel (``R`` and ``red``).
    """
    aliases = _COLOR_CHANNEL_ALIASES[channel]
    matches = [name for name in values if name.lower() in aliases]
    if len(matches) > 1:
        raise EvaluationError(
            f"colors stack names the {channel!r} channel more than once: "
            + ", ".join(matches)
        )
    return matches[0] if matches else None


def colors_rows(payload: object) -> tuple[np.ndarray, bool]:
    """The ``colors`` port payload as ``(N, 4)`` float64 rows in
    ``[0, 1]``, plus whether it carried a genuine alpha channel.

    Accepts a `~_pva.base.primitives.Array` of ndim >= 2 whose trailing
    dimension is 3 or 4 (flattened in C order; its unit is ignored), or
    a `StackDataset` carrying red/green/blue value arrays (plus an
    optional alpha), matched by name without regard to case under the
    aliases ``r``/``red``, ``g``/``green``, ``b``/``blue`` and
    ``a``/``alpha``.  A uint8 array (or component) divides by 255;
    every other dtype is taken as already 0-1 (out-of-range or
    non-finite raises, naming the offending extremum).  A 3-column
    result gets a solid alpha of 1.0 appended -- ``has_alpha`` is False
    in that case (SCHEMA § Plot relevance: an all-opaque fill is
    not "carrying alpha").

    Raises
    ------
    EvaluationError
        On any other payload type, a malformed array shape, a stack
        missing a red/green/blue channel or naming one twice (``r`` and
        ``red``), or an out-of-range/non-finite value.
    """
    if isinstance(payload, Array):
        arr = np.asarray(payload.quantity.value)
        if arr.ndim < 2 or arr.shape[-1] not in (3, 4):
            raise EvaluationError(
                "colors array must have a trailing dimension of 3 or 4; "
                f"got shape {arr.shape}"
            )
        raw = arr.reshape(-1, arr.shape[-1])
        has_alpha = raw.shape[1] == 4
    elif isinstance(payload, StackDataset):
        values = payload.values
        found = {ch: _color_channel_name(values, ch) for ch in "rgba"}
        missing = [ch for ch in "rgb" if found[ch] is None]
        if missing:
            raise EvaluationError(
                "colors stack is missing component(s): " + ", ".join(missing)
            )
        columns = [np.asarray(values[found[ch]].value).reshape(-1) for ch in "rgb"]
        has_alpha = found["a"] is not None
        if has_alpha:
            columns.append(np.asarray(values[found["a"]].value).reshape(-1))
        raw = np.stack(columns, axis=1)
    else:
        raise EvaluationError(
            "colors must be an array (N, 3|4) or a stack with r/g/b[/a] "
            f"values; got {type(payload).__name__}"
        )
    normalized = _normalize_colors(raw)
    if not has_alpha:
        normalized = np.concatenate(
            [normalized, np.ones((normalized.shape[0], 1))], axis=1
        )
    return normalized, has_alpha


def reorder_point_rows(
    rows: np.ndarray, shape: tuple[int, ...], axis: int
) -> np.ndarray:
    """Per-point ``colors`` rows (given in the payload's own flat C
    order) reordered to match a builder that ``moveaxis(axis -> 0)``
    then ravels its coordinate arrays before grouping points into cells
    (Verified facts) -- shared by the ``add_splines``/
    ``add_fieldlines``/``add_3d_slice`` dispatches
    (:data:`_AXIS_REORDER_CALLS`)."""
    reshaped = rows.reshape(*shape, rows.shape[-1])
    moved = np.moveaxis(reshaped, axis, 0)
    return np.ascontiguousarray(moved).reshape(-1, rows.shape[-1])


def plot_relevant_rows(
    call: str | None,
    *,
    n_free: int | None = None,
    slice_type: str | None = None,
    form: str | None = None,
    style: str | None = None,
    has_values: bool = True,
    solid: bool = False,
    coloring: str | None = None,
    show_edges: bool = False,
    rgba: bool = False,
    colors_wired: bool = False,
    colors_alpha: bool = False,
    opacity_fn: bool = False,
    lines_only: bool = False,
) -> tuple[str, ...]:
    """The Plot declared rows relevant to one dispatched ``call``
    (SCHEMA § Plot relevance) -- the single pure function driving both
    :meth:`PlotNode.visible_params` (presentation) and
    :meth:`PlotNode.evaluate` (forwarding): what you see is exactly
    what pyvista gets.

    Parameters
    ----------
    call : str or None
        The dispatched ``Plot3d.add_*`` name, or ``None`` for no/mixed
        producer or a non-dataset input -- every declared row is then
        relevant (today's fallback behavior).
    n_free : int, optional
        A grid input's free-axis count (``add_3d_slice`` only; ``None``
        while unknown -- SCHEMA: unknown is treated as 3, i.e. never
        suppresses the row).
    slice_type : str, optional
        The ``slice_type`` CHOICE's current value (selects
        ``add_3d_slice``'s look: points/splines/slices).
    form : str, optional
        The dispatched stack ``form`` (only meaningful when ``call``
        came from :data:`STACK_FORMS`; drives ``method``'s relevance).
    style : str, optional
        The dispatched mesh ``style`` CHOICE's current value (only
        meaningful when ``call`` is ``'add_mesh_dataset'``; selects the
        surface/wireframe/points look in place of a stack ``form`` or
        grid ``slice_type``).
    has_values : bool, optional
        Whether the payload carries a value array to color by (default
        True -- the pre-payload assumption).
    solid : bool, optional
        Whether the ``color_by`` CHOICE reads ``'solid'`` -- masks the
        colormap rows and the fieldline ``coloring`` preset, and shows
        (only then) the ``color`` row.
    coloring : str, optional
        The *effective* ``add_fieldlines`` coloring preset -- not a
        declared row itself (there is no ``coloring`` Parameter any
        more): ``'polarity'`` | ``'random'`` | ``None``, as computed by
        :func:`fieldline_coloring` from the three declared BOOL rows
        (``fieldlines``, ``polarity``, ``random``).
    show_edges : bool, optional
        The ``show_edges`` BOOL's current value -- a surface with edges
        shown also needs the line-look rows (``line_width``, the edge
        line width, and ``render_lines_as_tubes``).
    rgba : bool, optional
        Whether the *effective* ``color_by`` CHOICE reads ``'rgba'`` --
        masks the colormap rows, ``color``,
        ``polarity``/``random``, and (with ``colors_alpha``) ``opacity``,
        exactly like ``solid`` masks the colormap group.
    colors_wired : bool, optional
        Whether the ``colors`` port is connected --
        alongside ``has_values``, gates ``color_by``'s own relevance: an
        explicit RGBA source needs no payload value array to color by.
    colors_alpha : bool, optional
        Whether the wired ``colors`` payload carries a genuine alpha
        channel -- while ``rgba``, this additionally hides
        ``opacity`` (the colors already carry it).
    opacity_fn : bool, optional
        Whether the ``opacity`` row holds a function (custom or named)
        -- while ``solid``, ``dataid`` and ``clim`` become relevant
        (the value array and window the function is evaluated over) and
        ``random`` is hidden (the explicit colors win).
    lines_only : bool, optional
        Whether an ``add_mesh_dataset`` mesh is a polyline-only
        :class:`pyvista.PolyData` (:func:`~_pva.base.mesh.is_lines_only`):
        there is no surface to shade, so ``show_edges`` is irrelevant
        and the line-look rows (``line_width``,
        ``render_lines_as_tubes``) apply whatever the ``style``.

    Returns
    -------
    tuple of str
        The relevant row names, in :data:`_PLOT_ROW_ORDER`.
    """
    if call is None:
        return _PLOT_ROW_ORDER
    if call == "add_volume_dataset":
        # A volume has no color_by/color/style/look rows -- render-
        # only, always colored by its one value array (SCHEMA §
        # dataset(volume)); early return, unlike every other call.
        volume_relevant = {
            "show",
            "opacity",
            "dataid",
            "cmap",
            "reverse",
            "clim",
            "log_scale",
            "show_scalar_bar",
            "blending",
            "shade",
        }
        return tuple(name for name in _PLOT_ROW_ORDER if name in volume_relevant)
    relevant: set[str] = {"show", "opacity"}
    if rgba and colors_alpha:
        relevant.discard("opacity")
    if call == "add_mesh_dataset":
        relevant.add("style")
    elif call == "add_3d_slice" and (n_free is None or n_free >= 3):
        relevant.update({"axis", "slice_type"})
    elif call in _STACK_FORM_BY_CALL:
        relevant.add("form")
        if call != "add_surface_mesh":
            relevant.add("axis")
        if call in ("add_splines", "add_fieldlines"):
            relevant.add("fieldlines")
        if form == "surface":
            relevant.add("method")
    if call == "add_fieldlines" and has_values and not solid and not rgba:
        relevant.add("polarity")
    solid_fn = solid and opacity_fn and not rgba
    if call == "add_fieldlines" and (solid or not has_values) and not rgba:
        if not solid_fn:
            relevant.add("random")
    fieldline_colored = call == "add_fieldlines" and coloring == "polarity"
    if has_values or colors_wired:
        relevant.add("color_by")
    if (
        (solid or not has_values)
        and not rgba
        and not (call == "add_fieldlines" and coloring == "random")
    ):
        relevant.add("color")
    if has_values and not solid and not rgba and not fieldline_colored:
        relevant.update(
            {"dataid", "cmap", "reverse", "clim", "log_scale", "show_scalar_bar"}
        )
    if solid_fn:
        relevant.update({"dataid", "clim"})
    if fieldline_colored:
        # The polarity palette owns the colormap rows, but the bar
        # itself stays show/hide-able.
        relevant.add("show_scalar_bar")
    if call == "add_mesh_dataset" and not solid and not rgba:
        relevant.add("dataid")
    if call == "add_mesh_dataset":
        surface_look = style in (None, "surface") and not lines_only
        line_look = style == "wireframe" or lines_only
        point_look = style == "points"
    else:
        surface_look = call in _SURFACE_LOOK_CALLS or (
            call == "add_3d_slice" and slice_type == "slices"
        )
        line_look = call in _LINE_LOOK_CALLS or (
            call == "add_3d_slice" and slice_type == "splines"
        )
        point_look = call in _POINT_LOOK_CALLS or (
            call == "add_3d_slice" and slice_type == "points"
        )
    if surface_look:
        relevant.add("show_edges")
    if surface_look and show_edges:
        line_look = True
    if line_look:
        relevant.update({"line_width", "render_lines_as_tubes"})
    if point_look:
        relevant.update({"point_size", "render_points_as_spheres"})
    return tuple(name for name in _PLOT_ROW_ORDER if name in relevant)


def surface_point_count(dataset: StackDataset) -> int:
    """How many of ``dataset``'s points have all three coordinates
    finite -- the count ``add_surface`` reconstructs through, since
    `PvaPlotMixin.add_surface` drops the NaN-padded rest."""
    finite = (
        np.isfinite(dataset.r.value)
        & np.isfinite(dataset.t.value)
        & np.isfinite(dataset.p.value)
    )
    return int(finite.sum())


def solid_opacity_function(params: ParameterSet, *, solid: bool) -> bool:
    """Whether a solid color is shaded by an opacity function: ``solid``
    and the ``opacity`` row holds a string (a custom ``@name`` or a
    named pyvista transfer function)."""
    if not solid:
        return False
    opacity = params["opacity"]
    return (
        opacity.enabled
        and not opacity.is_blank
        and isinstance(opacity.forwarded_value(), str)
    )


def fieldline_coloring(params: ParameterSet, *, has_values: bool) -> str | None:
    """The effective ``add_fieldlines`` preset from the three declared
    BOOL rows (SCHEMA § Plot relevance) -- the single source both
    :meth:`PlotNode.visible_params` and :meth:`PlotNode.evaluate` read,
    mirroring how :func:`plot_relevant_rows` is the single source for
    relevance itself.

    ``'polarity'`` when ``color_by`` is values, the payload has a value
    array, and the ``polarity`` BOOL is on; ``'random'`` when
    (``color_by`` is solid or the payload has no values) and the
    ``random`` BOOL is on; ``None`` otherwise (including, unconditionally,
    while ``color_by`` reads ``'rgba'`` -- explicit colors
    win, no fieldlines coloring preset applies) and while a solid color
    is shaded by an opacity function (the explicit colors win there
    too).
    """
    if params["color_by"].value == "rgba":
        return None
    solid = has_values and params["color_by"].value == "solid"
    if solid_opacity_function(params, solid=solid):
        return None
    if has_values and not solid and bool(params["polarity"].effective):
        return "polarity"
    if (solid or not has_values) and bool(params["random"].effective):
        return "random"
    return None


def _dataid_default(
    dataset: GridDataset | StackDataset | MeshDataset | VolumeDataset,
) -> str | None:
    """The dataid display default: the input's (first) value-array
    name, with display units (SCHEMA, "Naming and metadata").

    A `MeshDataset` has no unit-tagged component addressing: its
    default is simply the first **point** array's own name (cell
    arrays are not considered for the default; blank means solid). A
    stack with no value arrays but a time scale
    defaults to ``"time [d]"`` instead of blank -- it is colorable by
    time (:func:`~_pva.base.render.select_value_array`).  A
    `VolumeDataset` falls through the same ``dataset.values.items()``
    loop as a grid/stack -- it always carries at least one array, so
    the loop's ``return`` always fires on the first iteration."""
    if isinstance(dataset, MeshDataset):
        for name, _ncomp, _dtype in dataset.point_arrays():
            return name
        return None
    for name, value in dataset.values.items():
        unit = value.unit
        if unit == u.dimensionless_unscaled:
            return name
        return f"{name} [{unit}]"
    if isinstance(dataset, StackDataset) and dataset.time is not None:
        return "time [d]"
    return None


def _forwards(param: Parameter) -> bool:
    """Whether a Plot row reaches pyvista: non-blank and either enabled
    or port-shadowed while its drive port is connected -- a wired row
    is disabled for editing yet must still forward, exactly as
    :meth:`ParameterSet.forwarded` admits it (SCHEMA § parameter
    ports)."""
    return (param.enabled or param.is_wired) and not param.is_blank


def _colored_array(
    dataset: GridDataset | StackDataset | MeshDataset | VolumeDataset,
    dataid: str | None,
) -> np.ndarray | None:
    """The array the Plot node is currently coloring by (the Plot
    node's auto-symmetric ``clim``, :meth:`PlotNode.evaluate`).

    A `MeshDataset` looks ``dataid`` up in its point arrays, then its
    cell arrays (mirroring ``mesh_filters._array_minmax``) -- ``None``
    (blank ``dataid``) or an unknown name resolves to nothing.  A
    `GridDataset` / `StackDataset` looks the stripped ``dataid`` (its
    trailing ``" [unit]"`` display suffix, if any) up in ``values``,
    falling back to the first ``values`` entry (insertion order) when
    that name is not (or ``dataid`` is blank) a member -- a scalar-
    variant grid or a stack has just the one entry to fall back to, but
    a vector-variant grid's three ``values_r``/``values_theta``/
    ``values_phi`` entries fall back to ``values_r``.  ``None`` when the
    dataset has no value array at all.
    """
    if isinstance(dataset, MeshDataset):
        if not dataid:
            return None
        mesh = dataset.mesh
        if dataid in mesh.point_data:
            return np.asarray(mesh.point_data[dataid])
        if dataid in mesh.cell_data:
            return np.asarray(mesh.cell_data[dataid])
        return None
    selection = select_value_array(dataset, dataid)
    if selection is None:
        return None
    return np.asarray(selection[1].value)


def _mesh_has_values(dataset: MeshDataset) -> bool:
    """Whether a mesh has at least one point or cell array to color by
    (SCHEMA § Plot relevance)."""
    return bool(dataset.point_arrays()) or bool(dataset.cell_arrays())


def _default_form(dataset: StackDataset) -> str:
    """The blank-``form`` default for a stack payload: ``'mesh'`` for a
    `SurfaceDataset` (render its own native faces), ``'splines'`` for
    `FieldLines` (the 1-D rule below already yields this, but the
    explicit branch keeps the ``FieldLines`` -> splines intent visible
    -- the ``fieldlines`` BOOL, not ``form``, is what then opts a
    `FieldLines` payload into ``add_fieldlines``) or any other 1-D
    plain stack (a trajectory renders as a connected track, not a
    point cloud), ``'points'`` otherwise.  Shared by
    :meth:`PlotNode.refresh_domains` (the presentation-only derived
    default) and :meth:`PlotNode._dispatch_stack` (the evaluate-time
    fallback)."""
    if isinstance(dataset, SurfaceDataset):
        return "mesh"
    if isinstance(dataset, FieldLines):
        return "splines"
    if dataset.r.ndim == 1:
        return "splines"
    return "points"


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _PayloadHint:
    """The last :meth:`PlotNode.refresh_domains` payload's relevance-
    relevant shape, recorded so :meth:`PlotNode.visible_params` can
    narrow rows before the *next* evaluation even sees a payload
    (SCHEMA § Plot relevance).

    Attributes
    ----------
    subtype : str
        ``'grid'`` | ``'stack'`` | ``'surface'`` | ``'mesh'`` |
        ``'volume'`` -- must match the wired port's own subtype, or
        :meth:`PlotNode.visible_params` ignores it (a rewire's stale
        hint must never leak into the new kind's relevance).
    n_free : int or None
        A grid's free-axis count; ``None`` for stack/surface/mesh.
    has_values : bool
        Whether the payload carries something to color by (a grid
        mesh variant, a stack/surface with no ``values`` and no time
        scale, or a `MeshDataset` with no point/cell arrays, is False
        -- a stack/surface with no ``values`` but a time
        scale still counts as True).
    colors_alpha : bool or None
        Whether the wired ``colors`` port's payload carries a genuine
        alpha channel, best-effort via
        :func:`colors_rows` -- ``None`` while the port is unwired or the
        payload cannot yet be resolved (an unwritten/invalid payload is
        never a reason to fail the presentation-only refresh).
    lines_only : bool
        Whether a ``'mesh'`` payload is a polyline-only
        :class:`pyvista.PolyData` (:func:`~_pva.base.mesh.is_lines_only`);
        ``False`` for every other subtype.
    """

    subtype: str
    n_free: int | None
    has_values: bool
    colors_alpha: bool | None
    lines_only: bool = False


def _colors_hint(payload: object) -> bool | None:
    """Whether a wired ``colors`` payload carries a genuine alpha
    channel, best-effort -- ``None`` while unwired or not
    yet resolvable via :func:`colors_rows`.  :meth:`PlotNode.
    refresh_domains` must never fail on a ``colors`` payload only
    :meth:`PlotNode.evaluate` ultimately validates."""
    if payload is None:
        return None
    try:
        _, has_alpha = colors_rows(payload)
    except EvaluationError:
        return None
    return has_alpha


@register_node(
    family="leaves",
    icon="mdi.chart-scatter-plot",
    menu_path=("Plotter", "Plot"),
    name="Plot",
)
class PlotNode(Node):
    """``[in: dataset] -> render(actor)`` — rendering as an explicit node.

    A scene-terminal node (SCHEMA, Plotter): the spec it evaluates to
    renders only once wired into a Plotter's ``scene`` port; unwired,
    it is inert (never a demand root, ``worker.demand_roots``).  Each
    Plot node owns exactly one scene actor and a show/hide toggle
    (the ``show`` BOOL parameter — the demand-root flag, surfaced as
    :attr:`visible`).  Evaluation dispatches on the input and returns a
    :class:`RenderSpec`:

    - a grid's free-axis count selects the call — 0 → ``add_point``,
      1 → ``add_1d_slice``, 2 → ``add_2d_slice``, 3 → ``add_3d_slice``;
    - a stack dispatches through the ``form`` CHOICE — points / splines
      / surface / mesh; a blank ``form`` defaults to ``'splines'`` for
      `FieldLines` input and ``'points'`` otherwise. There is no
      ``fieldlines`` form: a splines-form stack additionally shows a
      **Fieldlines** BOOL (derived True for a `FieldLines` payload,
      seeded by :meth:`refresh_domains` like ``form`` itself) that, when
      checked, dispatches to ``add_fieldlines`` instead of
      ``add_splines``; with that dispatch, a **Polarity coloring** BOOL
      (shown while ``color_by`` is values and the payload has values)
      selects pyvisual's polarity preset, and a **Random coloring** BOOL
      (shown while solid or value-less) selects the random-hue preset —
      :func:`fieldline_coloring` computes the effective preset from
      those two BOOLs, the single source :meth:`visible_params` and
      :meth:`evaluate` both read.

    Every ``add_mesh`` render keyword pyvisual exposes (SCHEMA §
    Global settings) is now a plain declared row alongside the
    dispatch args: a solid ``color`` (COLOR), ``opacity`` (NUMCHOICE —
    a number or a pyvista opacity-transfer-function name), ``clim``,
    ``log_scale``, ``show_scalar_bar``, ``show_edges``, ``line_width``,
    ``render_lines_as_tubes``, ``point_size``, ``render_points_as_spheres``
    — there is no
    passthrough layer here (Tracer is the only remaining passthrough
    user).  :func:`plot_relevant_rows` is the single pure function
    deciding, for the dispatched call, which of these rows have a
    bearing on the render: :meth:`visible_params` uses it to filter
    what the form shows, and :meth:`evaluate` uses the *same* function
    to decide what forwards — a row hidden by relevance is also not
    forwarded (unlike every other node family, where a hidden row still
    forwards; SCHEMA § Plot relevance is the documented exception).
    A ``color_by`` CHOICE (``'values'`` default, or ``'solid'``) makes
    the choice between value-coloring and a solid ``color`` explicit:
    ``color_by = 'solid'`` accordingly hides *and* stops forwarding the
    colormap rows (``dataid``/``cmap``/``reverse``/``clim``/
    ``log_scale``/``show_scalar_bar``) and ships no value array
    (:attr:`RenderSpec.solid`, honored at ``views/viewport.py``'s
    ``render_call_arrays`` boundary — the one way a solid ``color``
    reliably beats pyvista's own scalars-first rule on a surface or
    native mesh); the effective fieldlines ``coloring`` preset
    (:func:`fieldline_coloring`) does the same to the scalar-coloring
    group when it is ``'polarity'``.  A payload with no value array to begin with
    (``has_values`` False) hides ``color_by`` itself and always shows
    ``color`` (today's behavior, unaffected by this CHOICE).

    While ``color_by = 'solid'`` and ``opacity`` holds a function (a
    custom ``@name`` or a pyvista transfer-function name), the solid
    color is shaded per point or cell: the node builds RGBA rows with
    constant RGB from ``color`` (the plotter theme's mesh color while
    blank) and alpha from the function at the colored value array
    (``dataid``) normalized over ``clim`` (the array's finite range
    while blank; NaN values are transparent), and ships them through
    the rgba route.  ``dataid`` and ``clim`` are relevant then and
    ``random`` is hidden; ``add_surface`` is refused.

    ``color_by = 'rgba'`` instead takes its colors from the
    optional ``colors`` port -- an ``(N, 3|4)`` array (float 0-1 or
    uint8) or a stack with ``r``/``g``/``b``/(optional ``a``) value
    arrays (:func:`colors_rows`) -- one row per rendered cell or point,
    matched against the dispatched call's own counts
    (:func:`render_counts`; a mismatch fails naming both counts).  It
    hides and stops forwarding the whole colormap/solid-color/
    fieldlines-coloring group (``dataid``, ``cmap``, ``reverse``,
    ``clim``, ``log_scale``, ``show_scalar_bar``, ``color``,
    ``polarity``, ``random``) and ``opacity`` too once the colors
    themselves carry an alpha channel; is relevant (as a ``color_by``
    choice) whenever the payload has values *or* ``colors`` is wired;
    and requires the port actually connected at evaluate time (an
    ``EvaluationError`` otherwise).  Not supported on a reconstructed
    surface (``form = 'surface'``) -- use the ``'mesh'``
    Stack Form (native faces) or Functions > To Mesh first.

    ``clim`` blank *and* :attr:`~_pva.base.params.Parameter.symmetric`
    (SCHEMA, symmetric ranges) computes ``±max(|min|, |max|)`` from the
    colored array (:func:`_colored_array`) at evaluate time instead of
    forwarding nothing -- an auto-symmetric color scale with no
    placeholder derived default of its own.

    A `~_pva.base.dataset.VolumeDataset` input dispatches to
    ``add_volume_dataset`` instead: render-only, always colored by its
    one value array (no ``color_by``/``color``/``style``/look rows --
    :func:`plot_relevant_rows` early-returns a fixed set for this
    call), with the existing ``dataid``/``cmap``/``reverse``/``opacity``/
    ``clim``/``log_scale``/``show_scalar_bar`` rows plus two volume-only
    ones, ``blending`` and ``shade``, mapping 1:1 onto pyvista's
    ``add_volume`` keywords.  A wired ``colors`` port is ignored (the
    row is not relevant).  NaN outside the interpolated grid's domain
    is filled at commit time, never here (``base/plot3d.py``'s
    ``add_volume_dataset``); committing one onto a spherical (RTP)
    Plotter raises a clear error instead -- a Cartesian cube has no
    meaning there.

    **Render-only contract**: ``dirties_on_edit = False`` — editing any
    Plot parameter redraws the actor and never dirties the graph
    (SCHEMA, "Invalidation and evaluation", Non-events).
    """

    __slots__ = ("_input_kinds", "_payload_hint", "_colors_wired")

    #: Plot-parameter edits never dirty the graph (render-only).
    dirties_on_edit: ClassVar[bool] = False

    def __init__(self, title: str | None = None) -> None:
        super().__init__(title)
        #: The wired ``in`` port's current kinds (connect-time hook,
        #: SCHEMA § Plot relevance) -- None while unconnected.
        self._input_kinds: tuple[Kind, ...] | None = None
        #: The last :meth:`refresh_domains` payload's shape, reset
        #: whenever :attr:`_input_kinds` changes -- distinguishes a
        #: small grid (< 3 free axes) from a 3-free-axis one before any
        #: payload has actually arrived.
        self._payload_hint: _PayloadHint | None = None
        #: Whether the ``colors`` port is currently connected --
        #: alongside ``has_values``, gates ``color_by``'s own
        #: relevance (:meth:`visible_params`).
        self._colors_wired: bool = False

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port("in", (Kind("dataset"),), doc="The dataset to render"),
            Port(
                "colors",
                (Kind("primitive", "array"), Kind("dataset", "stack")),
                optional=True,
                doc=(
                    "Explicit RGB/RGBA rows (N×3 or N×4, float "
                    "0-1 or uint8), or a stack with r,g,b[,a] values; "
                    "one row per cell or per point"
                ),
            ),
        )

    def visible_ports(self) -> tuple[str, ...] | None:
        """``colors`` is relevant exactly while ``color_by`` reads
        ``'rgba'``."""
        if self.params["color_by"].value == "rgba":
            return ("colors",)
        return None

    def declare_params(self) -> ParameterSet:
        settings = get_settings()
        names = colormap_names()
        default_cmap = str(settings.get("render.colormap"))
        if default_cmap not in names:
            default_cmap = None
        return ParameterSet(
            (
                Parameter(
                    "show",
                    ParamKind.BOOL,
                    True,
                    doc="Shows or hides the drawing; a hidden Plot is not evaluated.",
                ),
                Parameter(
                    "color_by",
                    ParamKind.CHOICE,
                    "values",
                    choices=["values", "solid", "rgba"],
                    label="Color by",
                    doc="Colors by a value array, by one solid color, or by explicit RGBA rows from the colors port.",
                ),
                Parameter(
                    "dataid",
                    ParamKind.STR,
                    "",
                    doc="Names the value array that colors the drawing; blank uses the first array.",
                ),
                Parameter(
                    "form",
                    ParamKind.CHOICE,
                    choices=list(STACK_FORMS),
                    label="Stack Form",
                    doc="How a stack is drawn: points, connected splines, a reconstructed surface, or its own mesh faces.",
                ),
                Parameter(
                    "fieldlines",
                    ParamKind.BOOL,
                    label="Fieldlines",
                    doc="Draws splines with the field-line renderer, which adds polarity and random coloring.",
                ),
                Parameter(
                    "style",
                    ParamKind.CHOICE,
                    "surface",
                    choices=list(MESH_STYLES),
                    label="Mesh Style",
                    doc="Draws a mesh dataset as a shaded surface, a wireframe or its points.",
                ),
                Parameter(
                    "axis",
                    ParamKind.INT,
                    0,
                    doc=(
                        "For points and splines, the dimension along one line; for 3-D slices, "
                        "the fixed dimension of each sheet. A traced bundle needs 1."
                    ),
                ),
                Parameter(
                    "slice_type",
                    ParamKind.CHOICE,
                    "points",
                    choices=list(SLICE_TYPES),
                    doc="Draws a 3-D grid as a point cloud, as splines along axis, or as one quad sheet per axis index.",
                ),
                Parameter(
                    "polarity",
                    ParamKind.BOOL,
                    False,
                    label="Polarity coloring",
                    doc="Colors field lines with the polarity palette; needs the payload's first array to be polarity.",
                ),
                Parameter(
                    "random",
                    ParamKind.BOOL,
                    False,
                    label="Random coloring",
                    doc="Gives each field line its own random hue instead of a value-based color.",
                ),
                Parameter(
                    "method",
                    ParamKind.CHOICE,
                    "delaunay_2d",
                    choices=list(SURFACE_METHODS),
                    doc="Chooses how the surface form reconstructs a sheet through the points.",
                ),
                Parameter(
                    "cmap",
                    ParamKind.COLORMAP,
                    default_cmap,
                    label="Colormap",
                    doc="Maps the colored array to colors; a stock name or an @name custom colormap.",
                ),
                Parameter(
                    "reverse",
                    ParamKind.BOOL,
                    False,
                    label="Reverse colormap",
                    doc="Reverses the colormap, stock or custom.",
                ),
                Parameter(
                    "color",
                    ParamKind.COLOR,
                    label="Solid color",
                    doc="The single color used when coloring solid, or when the payload has no value array.",
                ),
                Parameter(
                    "opacity",
                    ParamKind.NUMCHOICE,
                    float(settings.get("render.opacity")),
                    minimum=0.0,
                    maximum=1.0,
                    step=0.05,
                    choices=list(OPACITY_TRANSFER_FUNCTIONS),
                    editor="opacity_function",
                    doc="A number from 0 to 1, a named transfer function, or an @name curve over the color range.",
                ),
                Parameter(
                    "blending",
                    ParamKind.CHOICE,
                    "composite",
                    choices=list(VOLUME_BLENDINGS),
                    doc="How a volume's samples along each ray combine into one pixel.",
                ),
                Parameter(
                    "shade",
                    ParamKind.BOOL,
                    False,
                    doc="Lets the volume mapper apply lighting; some blendings ignore it.",
                ),
                Parameter(
                    "clim",
                    ParamKind.RANGE,
                    label="Color limits",
                    doc="The data range mapped onto the colormap; blank uses the colored array's range.",
                ),
                Parameter(
                    "log_scale",
                    ParamKind.BOOL,
                    False,
                    doc="Maps values to colors on a logarithmic scale; values below zero map to the lowest color.",
                ),
                Parameter(
                    "show_scalar_bar",
                    ParamKind.BOOL,
                    True,
                    doc="Draws the color bar for the colored array.",
                ),
                Parameter(
                    "show_edges",
                    ParamKind.BOOL,
                    False,
                    doc="Draws the cell edges of a surface; makes the line width and tube rows apply.",
                ),
                Parameter(
                    "line_width",
                    ParamKind.FLOAT,
                    minimum=0.0,
                    doc="The thickness of lines; blank uses the viewport default.",
                ),  # blank
                Parameter(
                    "render_lines_as_tubes",
                    ParamKind.BOOL,
                    False,
                    doc="Draws lines as shaded tubes whose diameter is the line width instead of flat lines.",
                ),
                Parameter(
                    "point_size",
                    ParamKind.FLOAT,
                    minimum=0.0,
                    doc="The size of points; blank uses the viewport default.",
                ),  # blank
                Parameter(
                    "render_points_as_spheres",
                    ParamKind.BOOL,
                    False,
                    doc="Draws points as shaded spheres instead of flat dots.",
                ),
            )
        )

    def output_kind(self) -> Kind:
        return Kind("render", "actor")

    # -- show/hide ---------------------------------------------------------

    @property
    def visible(self) -> bool:
        """The show/hide toggle — the demand-root flag (SCHEMA,
        "Invalidation and evaluation", Demand roots)."""
        return bool(self.params["show"].value)

    # -- relevance (SCHEMA § Plot relevance) --------------------------------

    def on_input_kinds(self, port: str, kinds: tuple[Kind, ...] | None) -> None:
        """Connect-time hook: cache the wired ``in`` port's kinds and
        reset the payload hint (a rewire's stale hint must never leak
        into the new kind's relevance); also caches whether ``colors``
        is connected (``color_by``'s own relevance)."""
        if port == "colors":
            self._colors_wired = kinds is not None
            return
        if port != "in":
            return
        self._input_kinds = kinds
        self._payload_hint = None

    def coerce_inputs(self, inputs: dict[str, object]) -> dict[str, object]:
        """Identity (mesh-native, SCHEMA § ``dataset(mesh)``): Plot
        renders a `MeshDataset` natively -- it must not be
        silently demoted first."""
        return inputs

    def visible_params(self) -> tuple[str, ...] | None:
        """The declared rows relevant to the wired input's kind/form/
        fieldlines/coloring/slice_type state, via
        :func:`plot_relevant_rows` (SCHEMA § Plot relevance).

        Unknown or mixed input (no producer, or producers offering more
        than one distinct kind, or a non-dataset kind) shows every
        declared row.  Otherwise the dispatched call is derived from
        the wired subtype plus the last :meth:`refresh_domains` hint
        (a grid's unknown free-axis count is treated as 3; a stack's or
        surface's blank ``form`` falls back to its own default, and a
        splines-form dispatch further redirects to ``add_fieldlines``
        when the ``fieldlines`` BOOL is on) and handed to
        :func:`plot_relevant_rows` alongside the current ``color_by``/
        effective-``coloring``/``show_edges`` state.
        """
        kinds = self._input_kinds
        if not kinds:
            return None
        subtypes = {(k.currency, k.subtype) for k in kinds}
        if len(subtypes) != 1:
            return None
        currency, subtype = next(iter(subtypes))
        if currency != "dataset":
            return None
        hint = self._payload_hint
        slice_type = self.params["slice_type"].value
        form: str | None = None
        style: str | None = None
        n_free: int | None = None
        colors_alpha = False
        lines_only = False
        if subtype == "grid":
            matched = hint if hint is not None and hint.subtype == "grid" else None
            n_free = matched.n_free if matched is not None else 3
            has_values = matched.has_values if matched is not None else True
            colors_alpha = bool(matched.colors_alpha) if matched is not None else False
            call = GRID_DISPATCH[n_free if n_free is not None else 3]
        elif subtype == "stack":
            matched = hint if hint is not None and hint.subtype == "stack" else None
            has_values = matched.has_values if matched is not None else True
            colors_alpha = bool(matched.colors_alpha) if matched is not None else False
            form = self.params["form"].effective or "points"
            call = STACK_FORMS[form]
            if form == "splines" and bool(self.params["fieldlines"].effective):
                call = FIELDLINES_CALL
        elif subtype == "surface":
            matched = hint if hint is not None and hint.subtype == "surface" else None
            has_values = matched.has_values if matched is not None else True
            colors_alpha = bool(matched.colors_alpha) if matched is not None else False
            form = self.params["form"].effective or "mesh"
            call = STACK_FORMS[form]
            if form == "splines" and bool(self.params["fieldlines"].effective):
                call = FIELDLINES_CALL
        elif subtype == "mesh":
            matched = hint if hint is not None and hint.subtype == "mesh" else None
            has_values = matched.has_values if matched is not None else True
            colors_alpha = bool(matched.colors_alpha) if matched is not None else False
            lines_only = matched.lines_only if matched is not None else False
            style = self.params["style"].effective or "surface"
            call = "add_mesh_dataset"
        elif subtype == "volume":
            has_values = True
            call = "add_volume_dataset"
        else:
            return None
        colors_wired = self._colors_wired
        rgba = (has_values or colors_wired) and self.params["color_by"].value == "rgba"
        solid = has_values and self.params["color_by"].value == "solid"
        return plot_relevant_rows(
            call,
            n_free=n_free,
            slice_type=slice_type,
            form=form,
            style=style,
            has_values=has_values,
            solid=solid,
            coloring=fieldline_coloring(self.params, has_values=has_values),
            show_edges=bool(self.params["show_edges"].value),
            rgba=rgba,
            colors_wired=colors_wired,
            colors_alpha=colors_alpha,
            opacity_fn=solid_opacity_function(self.params, solid=solid),
            lines_only=lines_only,
        )

    # -- interface refresh -------------------------------------------------

    def refresh_domains(self, inputs: dict[str, object]) -> None:
        """Seed display defaults from the input payload's metadata.

        A blank ``dataid`` defaults to the input's (first) value-array name
        with display units; a blank ``form`` defaults to ``'mesh'`` for
        a `SurfaceDataset` (render its own native faces), and
        ``'splines'`` for `FieldLines` input or any other 1-D plain
        stack (a trajectory renders as a connected track, not a point
        cloud).  A blank ``fieldlines`` BOOL defaults to True for a
        `FieldLines` payload (opting a splines-form dispatch into
        ``add_fieldlines``).  Seeded through
        :meth:`~_pva.base.params.Parameter.set_derived` (SCHEMA:
        ``derived`` is the only value ``refresh_domains`` ever sets) so
        a rewire to a different payload family re-derives the default
        instead of sticking as a stale user value; a user-set value is
        never overwritten.  Also records the :class:`_PayloadHint`
        :meth:`visible_params` reads (SCHEMA § Plot relevance).
        """
        self.params["opacity"].narrow_choices(
            [*OPACITY_TRANSFER_FUNCTIONS, *(f"@{name}" for name in library().names())]
        )
        dataset = inputs.get("in")
        colors_alpha = _colors_hint(inputs.get("colors"))
        if isinstance(dataset, MeshDataset):
            default = _dataid_default(dataset)
            if default is not None:
                self.params["dataid"].set_derived(default)
            self._payload_hint = _PayloadHint(
                "mesh",
                None,
                _mesh_has_values(dataset),
                colors_alpha,
                lines_only=is_lines_only(dataset.mesh),
            )
            return
        if isinstance(dataset, VolumeDataset):
            default = _dataid_default(dataset)
            if default is not None:
                self.params["dataid"].set_derived(default)
            self._payload_hint = _PayloadHint("volume", None, True, colors_alpha)
            return
        if not isinstance(dataset, (GridDataset, StackDataset)):
            return
        default = _dataid_default(dataset)
        if default is not None:
            self.params["dataid"].set_derived(default)
        if isinstance(dataset, StackDataset):
            self.params["form"].set_derived(_default_form(dataset))
            self.params["fieldlines"].set_derived(isinstance(dataset, FieldLines))
        if isinstance(dataset, GridDataset):
            self._payload_hint = _PayloadHint(
                "grid", len(dataset.free_axes), dataset.variant != "mesh", colors_alpha
            )
        elif isinstance(dataset, SurfaceDataset):
            self._payload_hint = _PayloadHint(
                "surface",
                None,
                bool(dataset.values) or dataset.time is not None,
                colors_alpha,
            )
        else:
            self._payload_hint = _PayloadHint(
                "stack",
                None,
                bool(dataset.values) or dataset.time is not None,
                colors_alpha,
            )

    # -- evaluation --------------------------------------------------------

    def evaluate(self, inputs: dict[str, object]) -> RenderSpec:
        """Dispatch on the input dataset and return the `RenderSpec`.

        Computes the same :func:`plot_relevant_rows` relevance set
        :meth:`visible_params` would show for this *actual* payload
        (not a pre-payload hint) and uses it to filter both the
        dispatch args (:meth:`_declared_args`) and the ``add_mesh``
        keyword layer (:data:`_RENDER_KWARGS`) -- a row hidden by
        relevance never reaches pyvista (SCHEMA § Plot relevance).

        Raises
        ------
        EvaluationError
            If the input is missing or not a dataset.
        """
        dataset = inputs.get("in")
        if not isinstance(
            dataset, (MeshDataset, GridDataset, StackDataset, VolumeDataset)
        ):
            self._fail(f"requires a dataset input; got {type(dataset).__name__}")
        style: str | None = None
        lines_only = False
        if isinstance(dataset, MeshDataset):
            call = "add_mesh_dataset"
            lines_only = is_lines_only(dataset.mesh)
            n_free: int | None = None
            form: str | None = None
            style = self.params["style"].value
            has_values = _mesh_has_values(dataset)
        elif isinstance(dataset, VolumeDataset):
            call = "add_volume_dataset"
            n_free = None
            form = None
            has_values = True
        elif isinstance(dataset, GridDataset):
            call = self._dispatch_grid(dataset)
            n_free = len(dataset.free_axes)
            form = None
            has_values = dataset.variant != "mesh"
        else:
            call = self._dispatch_stack(dataset)
            if call == "add_surface":
                count = surface_point_count(dataset)
                if count > SURFACE_POINT_LIMIT:
                    self._fail(
                        "surface reconstruction is limited to "
                        f"{SURFACE_POINT_LIMIT:,} finite points; this stack "
                        f"has {count:,} -- thin it with an upstream "
                        "Downsample node (stride mode), or trace fewer or "
                        "shorter lines, before choosing the 'surface' "
                        "Stack Form"
                    )
            n_free = None
            form = _STACK_FORM_BY_CALL.get(call)
            # A values-less stack with a time scale is still
            # colorable (by time) -- has_values must reflect that, or
            # an ephemeris/launch-point stack renders solid with no
            # colormap row ever shown.
            has_values = bool(dataset.values) or dataset.time is not None

        is_volume = call == "add_volume_dataset"
        colors_payload = inputs.get("colors")
        rgba = (
            not is_volume
            and (has_values or colors_payload is not None)
            and self.params["color_by"].value == "rgba"
        )
        if is_volume:
            # A wired colors port is ignored for a volume -- the row is
            # not relevant (SCHEMA § dataset(volume)), so no rgba path
            # ever applies here regardless of the raw ``color_by`` value.
            colors_arr, colors_on, colors_alpha = None, None, False
        else:
            colors_arr, colors_on, colors_alpha = self._resolve_colors(
                rgba, colors_payload, call, dataset
            )

        solid = (
            not is_volume and has_values and self.params["color_by"].value == "solid"
        )
        coloring = fieldline_coloring(self.params, has_values=has_values)
        solid_fn = (
            not rgba
            and not is_volume
            and solid_opacity_function(self.params, solid=solid)
        )
        relevant = set(
            plot_relevant_rows(
                call,
                n_free=n_free,
                slice_type=self.params["slice_type"].value,
                form=form,
                style=style,
                has_values=has_values,
                solid=solid,
                coloring=coloring,
                show_edges=bool(self.params["show_edges"].value),
                rgba=rgba,
                colors_wired=colors_payload is not None,
                colors_alpha=colors_alpha,
                opacity_fn=solid_fn,
                lines_only=lines_only,
            )
        )
        if call == "add_fieldlines" and coloring == "polarity":
            # pyvisual's own check fires only at commit time, with a
            # truncated message; fail here with the actionable one.
            first = next(iter(dataset.values), None)
            if first != "polarity":
                got = f"'{first}'" if first is not None else "no value array"
                self._fail(
                    "'polarity' coloring requires the payload's value array "
                    "to be 'polarity' (set the upstream Tracer's Line Values "
                    f"to 'polarity'); got {got}"
                )
        args = self._declared_args(call, dataset, relevant)
        if call == "add_fieldlines" and coloring is not None:
            args = {**args, "coloring": coloring}
        if call == "add_surface_mesh":
            args = {**args, "faces": dataset.faces}
        passthrough = self._render_kwargs(relevant)
        if solid_fn:
            colors_arr, colors_on = self._solid_opacity_rows(
                passthrough["opacity"],
                dataset,
                call,
            )
            args = {k: v for k, v in args.items() if k != "dataid"}
            passthrough = {
                k: v
                for k, v in passthrough.items()
                if k not in ("opacity", "color", "clim")
            }
        elif rgba and isinstance(passthrough.get("opacity"), str):
            self._fail(
                "rgba coloring requires a numeric opacity; got the "
                f"transfer-function name {passthrough['opacity']!r}"
            )
        if is_custom(passthrough.get("opacity")):
            passthrough = {
                **passthrough,
                "opacity": self._sample_opacity(
                    passthrough["opacity"],
                    dataset,
                    call,
                    has_values=has_values,
                    polarity=coloring == "polarity",
                ),
            }
        clim_param = self.params["clim"]
        if (
            not solid_fn
            and "clim" in relevant
            and clim_param.enabled
            and clim_param.is_blank
            and clim_param.symmetric
        ):
            array = _colored_array(dataset, self.params["dataid"].effective)
            if array is not None and array.size and not np.isnan(array).all():
                m = max(abs(float(np.nanmin(array))), abs(float(np.nanmax(array))))
                if np.isfinite(m):
                    passthrough = {**passthrough, "clim": (-m, m)}
        cmap_value = self.params["cmap"].value
        if (
            "cmap" in relevant
            and custom_colormaps.is_custom(cmap_value)
            and custom_colormaps.resolve(custom_colormaps.custom_name(cmap_value))
            is None
        ):
            self._fail(
                f"unknown colormap {cmap_value!r}: not in the library or "
                "this session"
            )
        composed_cmap = compose_cmap(cmap_value, bool(self.params["reverse"].value))
        if composed_cmap is not None and "cmap" in relevant:
            passthrough = {**passthrough, "cmap": composed_cmap}
        return RenderSpec(
            node_id=self.id,
            call=call,
            data=dataset,
            args=args,
            passthrough=passthrough,
            visible=self.visible,
            solid=solid,
            colors=colors_arr,
            colors_on=colors_on,
        )

    def _sample_opacity(
        self,
        value: str,
        dataset: MeshDataset | GridDataset | StackDataset | VolumeDataset,
        call: str,
        *,
        has_values: bool,
        polarity: bool,
    ) -> np.ndarray:
        """The float array a custom ``@name`` opacity samples to.

        Raises
        ------
        EvaluationError
            If the payload has no value array (pyvista would silently
            ignore an opacity array without scalars to map it over) or
            the name is in neither the library nor the session's
            embedded functions.
        """
        if not has_values:
            self._fail("custom opacity needs a value array to map over")
        fn = resolve(custom_name(value))
        if fn is None:
            self._fail(
                f"unknown opacity function {value!r}: not in the library or "
                "this session"
            )
        axis = int(self.params["axis"].value or 0)
        sizes = self._opacity_sizes(dataset, call, axis)
        return fn.sample(sample_count(sizes, polarity=polarity))

    def _opacity_sizes(
        self,
        dataset: MeshDataset | GridDataset | StackDataset | VolumeDataset,
        call: str,
        axis: int,
    ) -> list[int]:
        """The point and cell counts pyvista would read an opacity
        array of that exact length as per-element opacity for."""
        if isinstance(dataset, VolumeDataset):
            shape = next(iter(dataset.values.values())).shape
            return [
                int(np.prod(shape)),
                int(np.prod([n - 1 for n in shape])),
            ]
        try:
            counts = render_counts(
                call, dataset, axis=axis, slice_type=self.params["slice_type"].value
            )
        except (IndexError, ValueError):
            counts = None
        return list(counts) if counts is not None else []

    def _resolve_colors(
        self,
        rgba: bool,
        colors_payload: object,
        call: str,
        dataset: MeshDataset | GridDataset | StackDataset,
    ) -> tuple[np.ndarray | None, str | None, bool]:
        """The rgba path's ``(colors, colors_on, colors_alpha)`` triple
        -- ``(None, None, False)`` while not in rgba mode.

        Raises
        ------
        EvaluationError
            If ``colors_payload`` is missing, ``call`` is refused
            (``add_surface``), the payload is malformed
            (:func:`colors_rows`), or its row count matches neither the
            rendered geometry's point nor cell count (:func:`render_counts`).
        """
        if not rgba:
            return None, None, False
        if colors_payload is None:
            self._fail(
                "color_by='rgba' requires the 'colors' port to be connected"
            )
        if call == "add_surface":
            self._fail(
                f"rgba coloring is not supported for {call!r} -- use the "
                "'mesh' Stack Form (native faces) or Functions > To Mesh first"
            )
        try:
            rows, colors_alpha = colors_rows(colors_payload)
        except EvaluationError as exc:
            self._fail(str(exc), cause=exc)
        rows, colors_on = self._place_rows(rows, call, dataset, label="colors")
        return rows, colors_on, colors_alpha

    def _place_rows(
        self,
        rows: np.ndarray,
        call: str,
        dataset: MeshDataset | GridDataset | StackDataset,
        *,
        label: str,
    ) -> tuple[np.ndarray, str]:
        """Match per-element ``rows`` (``label`` names them in
        messages) to the rendered geometry: ``(rows, on)`` with ``on``
        ``'points'`` or ``'cells'`` by row count, point rows reordered
        for the axis-moving calls.

        Raises
        ------
        EvaluationError
            If the axis is invalid for ``call``, ``call`` has no render
            counts, or the row count matches neither the point nor the
            cell count.
        """
        axis_value = int(self.params["axis"].value or 0)
        try:
            counts = render_counts(
                call,
                dataset,
                axis=axis_value,
                slice_type=self.params["slice_type"].value,
            )
        except (IndexError, ValueError) as exc:
            self._fail(f"invalid axis {axis_value} for {call!r}: {exc}", cause=exc)
        if counts is None:
            self._fail(f"rgba coloring is not supported for {call!r}")
        p_count, k_count = counts
        n = rows.shape[0]
        if n == p_count:
            colors_on = "points"
        elif n == k_count:
            colors_on = "cells"
        else:
            message = (
                f"{label} has {n} rows; the rendered {call!r} has "
                f"{p_count} points and {k_count} cells"
            )
            if (
                isinstance(dataset, StackDataset)
                and axis_value == 0
                and dataset.r.ndim >= 1
                and n == dataset.r.shape[0]
            ):
                message += (
                    " (hint: a FieldLines payload needs axis = 1 for one "
                    "row per line)"
                )
            self._fail(message)
        if colors_on == "points" and call in _AXIS_REORDER_CALLS:
            shape = (
                dataset.shape if isinstance(dataset, GridDataset) else dataset.r.shape
            )
            rows = reorder_point_rows(rows, shape, axis_value)
        return rows, colors_on

    def _solid_opacity_rows(
        self,
        value: str,
        dataset: MeshDataset | GridDataset | StackDataset,
        call: str,
    ) -> tuple[np.ndarray, str]:
        """The RGBA rows of a solid color shaded by the opacity function
        ``value``: constant RGB from the ``color`` row (the plotter
        theme's mesh color while blank) and, per element, alpha from the
        function at the colored value array (its magnitude for a vector
        mesh array) normalized over ``clim`` (the array's finite range
        while ``clim`` is blank); NaN values get alpha 0 and a
        degenerate window maps to 0.5.

        Raises
        ------
        EvaluationError
            For ``add_surface``, a payload without a value array, an
            unknown function name, or a value array matching neither the
            rendered point nor cell count.
        """
        if call == "add_surface":
            self._fail(
                f"rgba coloring is not supported for {call!r} -- use the "
                "'mesh' Stack Form (native faces) or Functions > To Mesh first"
            )
        dataid = self.params["dataid"].effective or _dataid_default(dataset)
        array = _colored_array(dataset, dataid)
        if array is None:
            self._fail(
                "an opacity function on a solid color needs a value array; "
                "this payload has none"
            )
        values = np.asarray(array, dtype=np.float64)
        if isinstance(dataset, MeshDataset) and values.ndim > 1:
            values = np.linalg.norm(values.reshape(values.shape[0], -1), axis=1)
        flat = values.ravel()
        finite = flat[np.isfinite(flat)]
        clim_param = self.params["clim"]
        window: tuple[float, float] | None = None
        if _forwards(clim_param):
            lo, hi = clim_param.forwarded_value()
            window = (float(lo), float(hi))
        elif finite.size:
            if clim_param.enabled and clim_param.symmetric:
                m = max(abs(float(finite.min())), abs(float(finite.max())))
                window = (-m, m)
            else:
                window = (float(finite.min()), float(finite.max()))
        samples = self._opacity_samples(value)
        alpha = np.zeros(flat.shape)
        if window is not None:
            lo, hi = window
            if hi == lo:
                norm = np.full(flat.shape, 0.5)
            else:
                norm = np.clip((flat - lo) / (hi - lo), 0.0, 1.0)
            alpha = np.interp(norm, np.linspace(0.0, 1.0, samples.size), samples)
        alpha = np.where(np.isfinite(flat), alpha, 0.0)
        rgb = self._solid_rgb()
        rows = np.column_stack([np.tile(rgb, (flat.size, 1)), alpha])
        return self._place_rows(rows, call, dataset, label="opacity values")

    def _opacity_samples(self, value: str) -> np.ndarray:
        """256 float samples (0-1) of the opacity function ``value``: a
        custom ``@name`` from the library or session, or a named pyvista
        transfer function."""
        if is_custom(value):
            fn = resolve(custom_name(value))
            if fn is None:
                self._fail(
                    f"unknown opacity function {value!r}: not in the library "
                    "or this session"
                )
            return np.asarray(fn.sample(256), dtype=np.float64)
        import pyvista

        try:
            samples = pyvista.opacity_transfer_function(value, 256)
        except (KeyError, ValueError) as exc:
            self._fail(f"unknown opacity function {value!r}", cause=exc)
        return np.asarray(samples, dtype=np.float64) / 255.0

    def _solid_rgb(self) -> tuple[float, float, float]:
        """The solid ``color`` row as float RGB; the plotter theme's mesh
        color while the row is blank."""
        import pyvista

        color = self.params["color"]
        if color.enabled and not color.is_blank:
            return tuple(pyvista.Color(color.forwarded_value()).float_rgb)
        return tuple(pyvista.Color(plotter_value("color")).float_rgb)

    # -- dispatch ----------------------------------------------------------

    def _dispatch_grid(self, dataset: GridDataset) -> str:
        """Free-axis count -> call name."""
        return GRID_DISPATCH[len(dataset.free_axes)]

    def _dispatch_stack(self, dataset: StackDataset) -> str:
        """The ``form`` CHOICE -> call name; blank defaults via
        :func:`_default_form` (mirroring :meth:`refresh_domains`). A
        splines-form dispatch further redirects to ``add_fieldlines``
        when the ``fieldlines`` BOOL is checked -- its own blank
        default is recomputed fresh from the actual payload here
        (``isinstance(dataset, FieldLines)``), exactly like ``form``
        above, rather than trusted via ``.effective``: a stale derived
        value from an earlier, unrelated payload must never leak
        across a rewire (the same concern ``form`` already
        guards against)."""
        form = self.params["form"].value
        if form is None:
            form = _default_form(dataset)
        if form == "mesh" and not isinstance(dataset, SurfaceDataset):
            self._fail(
                "the 'mesh' Stack Form requires a dataset(surface) input "
                f"(native faces); got {type(dataset).__name__}"
            )
        checked = self.params["fieldlines"].value
        if checked is None:
            checked = isinstance(dataset, FieldLines)
        if form == "splines" and checked:
            return FIELDLINES_CALL
        return STACK_FORMS[form]

    # -- spec assembly -----------------------------------------------------

    def _declared_args(
        self,
        call: str,
        dataset: MeshDataset | GridDataset | StackDataset,
        relevant: set[str],
    ) -> dict[str, Any]:
        """The dispatched call's declared argument values, filtered by
        ``relevant`` (SCHEMA § Plot relevance -- a row hidden by
        relevance is not forwarded either).

        Blank parameters are dropped (engine defaults stand), except a
        blank ``dataid`` which falls back to the payload's value-array
        name (SCHEMA, "Naming and metadata") -- only when ``dataid``
        itself is relevant.
        """
        args: dict[str, Any] = {}
        for name in _CALL_ARGS[call]:
            if name not in relevant:
                continue
            param = self.params[name]
            if _forwards(param):
                args[name] = param.forwarded_value()
        if "dataid" not in args and "dataid" in relevant:
            default = _dataid_default(dataset)
            if default is not None:
                args["dataid"] = default
        return args

    def _render_kwargs(self, relevant: set[str]) -> dict[str, Any]:
        """The ``add_mesh`` keyword layer: every forwarding
        (:func:`_forwards`) :data:`_RENDER_KWARGS` row that is
        ``relevant`` (SCHEMA § Plot relevance) -- ``cmap`` rides
        separately (:meth:`evaluate` composes it from ``cmap``/
        ``reverse`` only when relevant)."""
        return {
            name: self.params[name].forwarded_value()
            for name in _RENDER_KWARGS
            if name in relevant and _forwards(self.params[name])
        }


# ---------------------------------------------------------------------------
# Exporter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExportResult:
    """What an export produced: ``message`` is what the terminal prints
    (the written path(s), or the echoed text for the Text Exporter);
    ``paths`` are the files written."""

    message: str
    paths: tuple[Path, ...]


class ExporterNode(LeafNode):
    """``[x?: dataset|primitive] -> []`` — write to disk on demand.

    The unregistered abstract base for the per-format exporters
    (:class:`CsvExporterNode` / :class:`HdfExporterNode` /
    :class:`TextExporterNode`, each registered under a top-level
    **Export** menu): dispatch is by *type* now, not a ``kind`` ×
    ``format`` CHOICE pair.  The **export** BUTTON is the demand that
    pulls and writes (its handler is wired by the controllers, running
    :meth:`perform_export` with the freshly pulled payload); nothing is
    written on evaluation alone — :meth:`evaluate` returns None.
    :meth:`perform_export` runs the shared preamble (mesh and volume
    refusal) then resolves the output folder -- the ``cache`` folder
    (the ``data.export_directory`` setting or
    ``<PVA_HOME>/cache/exports``), the ``temp`` folder, or a browsed
    ``directory`` -- and the **File Name** (the format's fixed suffix is
    shown beside the box and appended here; a typed suffix is not
    doubled), and dispatches to the subclass's :meth:`_write`.  The
    screenshot / movie kinds are dropped until built (SCHEMA: they need
    the viewport).

    Writes are atomic: each file is written beside its target and swapped
    in.  A file that a reader in the graph holds open is replaced and
    that reader re-reads on the next run; a file read upstream of the
    exporter is refused.

    With **Auto Export** on and the input connected, the exporter is a
    demand root in every pass, like a visible wired Plot, and the
    controllers write after every pass that began with the exporter
    dirty: an upstream change, an edit to its own rows (the next pass
    writes under the new settings) or a session load (nodes start
    dirty).  A pass with nothing changed writes nothing.
    The Export button still works and writes once.  The upstream-file
    protection applies as for the button; a file written here and read
    back elsewhere in the graph re-dirties that reader and is not
    guarded further.
    """

    __slots__ = ()

    #: The format's fixed file suffix, appended to every file name.
    _DEFAULT_SUFFIX: ClassVar[str]

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "x",
                (Kind("primitive"), Kind("dataset")),
                optional=True,
                quiet=False,
                doc="The value or dataset to write out",
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "destination",
                    ParamKind.CHOICE,
                    "cache",
                    choices=["cache", "temp", "browse"],
                    choice_labels={
                        "cache": "Cache Directory",
                        "temp": "Temporary Directory",
                        "browse": "Browse Directory",
                    },
                    label="Destination",
                ),
                Parameter("directory", ParamKind.DIRECTORY, "", label="Directory"),
                Parameter(
                    "filename",
                    ParamKind.STR,
                    "",
                    editor=f"suffix:{self._DEFAULT_SUFFIX}",
                    label="File Name",
                ),
                *self._format_params(),
                Parameter("auto", ParamKind.BOOL, False, label="Auto Export"),
                Parameter("export", ParamKind.BUTTON, label="Export"),
            )
        )

    @property
    def auto(self) -> bool:
        """True when the exporter writes after every pass that begins
        with it dirty."""
        return bool(self.params["auto"].value)

    def _format_params(self) -> tuple[Parameter, ...]:
        """The format-specific rows between the file-name row and the
        Auto Export switch; none by default."""
        return ()

    def _format_visible(self) -> tuple[str, ...]:
        """The format rows currently shown; every one by default."""
        return tuple(p.name for p in self._format_params())

    def visible_params(self) -> tuple[str, ...] | None:
        """``directory`` only for the ``browse`` destination; the
        format rows come from :meth:`_format_visible`."""
        names = ["destination"]
        if self.params["destination"].value == "browse":
            names.append("directory")
        return (*names, "filename", *self._format_visible(), "auto", "export")

    def legacy_params(self, saved: Mapping[str, Any]) -> dict[str, Any]:
        """Translate the earlier ``path`` / ``file`` destination layout:
        a saved path becomes the ``browse`` destination with its folder
        and file name; a blank path is dropped."""
        out = dict(saved)
        path = out.pop("path", None)
        if out.get("destination") == "file":
            out["destination"] = "browse"
        if isinstance(path, str) and path.strip():
            target = Path(path).expanduser()
            stem = target.name
            if stem.lower().endswith(self._DEFAULT_SUFFIX):
                stem = stem[: -len(self._DEFAULT_SUFFIX)]
            out["destination"] = "browse"
            out["directory"] = str(target.parent)
            out["filename"] = stem
        return out

    def coerce_inputs(self, inputs: dict[str, object]) -> dict[str, object]:
        """Identity (mesh-native, SCHEMA § ``dataset(mesh)``): a mesh is
        not exportable yet (:meth:`perform_export` raises a clear
        error) -- it must not be silently demoted first."""
        return inputs

    def evaluate(self, inputs: dict[str, object]) -> None:
        """Evaluation alone writes nothing (SCHEMA: export happens only
        on the BUTTON press, the demand that pulls and writes)."""
        return None

    # -- export ------------------------------------------------------------

    def perform_export(
        self,
        payload: object,
        viewport: object | None = None,
        *,
        protected: Mapping[str, str] | None = None,
    ) -> ExportResult:
        """Write ``payload`` to disk at the resolved destination.

        Writes are atomic (a temp file beside the target, swapped in), so
        a file a reader in the graph holds open is replaced and that
        reader re-reads on the next run.  A file read upstream of this
        exporter (``protected``) is refused before anything is written.

        Invoked by the export button's handler
        (``PassDispatch.run_export``) after the demand pull; callable
        directly in headless use.  The shared preamble (mesh refusal,
        volume refusal, destination resolution) runs here; the actual
        write is the subclass's :meth:`_write`.

        Parameters
        ----------
        payload : object
            The pulled ``x`` payload (dataset or primitive).
        viewport : object, optional
            The viewport handle a future screenshot / movie exporter
            will need; unused here (kept for the worker's call shape).
        protected : mapping of str to str, optional
            Canonical path -> title of the node reading it upstream of
            this exporter; writing to one of these is refused.

        Returns
        -------
        ExportResult
            ``message`` is the written path (several, joined with
            ``"; "``, for a multi-value grid) — or, for the Text
            Exporter, the echoed string for the terminal pane;
            ``paths`` are the files written.

        Raises
        ------
        EvaluationError
            On a native mesh or dataset(volume) payload, a blank path, a
            target an upstream reader reads, or a payload the subclass
            cannot write.
        """
        if isinstance(payload, MeshDataset):
            self._fail(
                "a native mesh cannot be exported yet — convert it "
                "first with From Mesh, then export that result"
            )
        if isinstance(payload, VolumeDataset):
            self._fail("exporters do not accept dataset(volume) payloads")
        return self._write(
            payload,
            self._resolve_target(self._default_stem(payload)),
            protected or {},
        )

    def _guard(self, target: Path, protected: Mapping[str, str]) -> None:
        """Refuse a ``target`` that a node upstream of this exporter
        reads (the export would overwrite its own source)."""
        title = protected.get(canonical_path(target))
        if title is not None:
            self._fail(
                f"refusing to overwrite {target}: {title} reads it upstream "
                "of this exporter"
            )

    @staticmethod
    def _default_stem(payload: object) -> str:
        """The file stem used when the file name is blank: the single
        value name of a one-value grid or stack, else ``export``."""
        if isinstance(payload, (GridDataset, StackDataset)) and len(payload.values) == 1:
            return next(iter(payload.values))
        return "export"

    def _resolve_directory(self) -> Path:
        """The output folder for the current destination, created if
        missing.

        Raises
        ------
        EvaluationError
            For the ``browse`` destination with a blank directory.
        """
        destination = self.params["destination"].value
        if destination == "cache":
            folder = export_directory(get_settings())
        elif destination == "temp":
            folder = temp_export_directory()
        else:
            if self.params["directory"].is_blank:
                self._fail("directory is blank — choose an output directory")
            folder = Path(self.params["directory"].value).expanduser()
        ensure_dir(folder)
        return folder

    def _typed_stem(self) -> str:
        """The typed **File Name** without the format's suffix (blank
        when nothing was typed)."""
        name = str(self.params["filename"].value or "").strip()
        suffix = self._DEFAULT_SUFFIX
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)].rstrip()
        return name

    def _resolve_target(self, default_stem: str) -> Path:
        """The output path: the resolved folder plus the typed file name
        (or ``default_stem`` when blank) and the format's suffix.

        Parameters
        ----------
        default_stem : str
            The file stem used when the file name is blank.
        """
        folder = self._resolve_directory()
        return folder / f"{self._typed_stem() or default_stem}{self._DEFAULT_SUFFIX}"

    @abstractmethod
    def _write(
        self, payload: object, path: Path, protected: Mapping[str, str]
    ) -> ExportResult:
        """Write ``payload`` to ``path`` (guarding every target against
        ``protected`` before writing) and return the result."""

    # -- shared table helpers (CSV / HDF) -----------------------------------

    def _table_columns(self, payload: object) -> dict[str, np.ndarray]:
        """Name -> 1-D column arrays, shared between
        :class:`CsvExporterNode` and :class:`HdfExporterNode`.

        A `GridDataset` is refused here, naming the HDF Exporter (which
        writes grids itself, before reaching this helper)."""
        if isinstance(payload, StackDataset):
            # One column per component: points r/t/p + value arrays,
            # columns named by value-array names, the time scale (when
            # present) last.
            columns = {
                "r": payload.r.value.reshape(-1),
                "t": payload.t.value.reshape(-1),
                "p": payload.p.value.reshape(-1),
            }
            for name, value in payload.values.items():
                columns[name] = value.value.reshape(-1)
            if payload.time is not None:
                columns["time"] = stacktime.broadcast_time(payload).reshape(-1)
            return columns
        if isinstance(payload, GridDataset):
            self._fail("a grid exports to HDF only — use the HDF Exporter")
        if isinstance(payload, Array):
            return {"values": payload.quantity.value.reshape(-1)}
        self._fail(
            "this exporter takes a stack, grid, or array; got "
            f"{type(payload).__name__} — use the Text Exporter for a Number"
        )

    def _write_csv(self, path: Path, columns: dict[str, np.ndarray]) -> None:
        lengths = {v.shape[0] for v in columns.values()}
        if len(lengths) != 1:
            self._fail(
                "table columns disagree in length: "
                f"{ {k: v.shape[0] for k, v in columns.items()} }"
            )
        with atomic_target(path) as tmp:
            with tmp.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(columns.keys())
                writer.writerows(zip(*columns.values()))

    @staticmethod
    def _write_hdf(path: Path, columns: dict[str, np.ndarray]) -> None:
        import h5py  # local: keep base import light

        with atomic_target(path) as tmp:
            with h5py.File(tmp, "w") as handle:
                for name, column in columns.items():
                    handle.create_dataset(name, data=column)


@register_node(
    family="leaves",
    icon="mdi.export",
    menu_path=("Export",),
    name="CSV Exporter",
)
class CsvExporterNode(ExporterNode):
    """``[x?: dataset|primitive] -> []`` — write a stack, grid, or array
    to a CSV table (:meth:`~ExporterNode._table_columns`).

    A stack writes one column per component (points r/t/p plus value
    arrays, columns named by value-array names); a bare `Array` writes
    a single column.  A `GridDataset` is rejected (CSV cannot carry an
    n-D array; use the HDF Exporter); a `Number` is rejected (use the
    Text Exporter).
    """

    __slots__ = ()

    _DEFAULT_SUFFIX: ClassVar[str] = ".csv"

    def _write(
        self, payload: object, path: Path, protected: Mapping[str, str]
    ) -> ExportResult:
        columns = self._table_columns(payload)
        self._guard(path, protected)
        self._write_csv(path, columns)
        return ExportResult(str(path), (path,))


@register_node(
    family="leaves",
    icon="mdi.export",
    menu_path=("Export",),
    name="HDF Exporter",
)
class HdfExporterNode(ExporterNode):
    """``[x?: dataset|primitive] -> []`` — write a grid in PSI layout, or
    a stack / array as a flat HDF5 table.

    A `GridDataset` writes HDF5 files (``.h5``, shown beside **File
    Name**) in the PSI layout: value datasets with three attached
    coordinate scales and the ``name`` / ``unit`` / ``order`` /
    ``scales`` attributes, so a file reads back through a MAS File node
    and feeds the Tracer.

    The **Scales** box has one row per scale (``r``, ``t``, ``p``); its
    text names that scale's dataset (blank: ``dim1`` / ``dim2`` /
    ``dim3``).  The **Datasets** box has one row per value array: **Dataset**
    names the HDF dataset (blank: ``Data`` with **Separate Files** on --
    the only name mapfl reads -- else the value's own name) and
    **Variable** is the PSI ``name`` attribute (blank: the value's own
    name; set it to ``br`` / ``bt`` / ``bp`` for the Tracer).  **Array Order** ``F`` stores ``(np, nt, nr)`` (the
    PSI standard), ``C`` stores ``(nr, nt, np)``.

    **Separate Files** on writes one file per value, named
    ``<prefix><File Name><suffix>.h5`` from the value's row in the
    **Files** box (a blank **File Name** with blank affixes uses the
    value's name), each with its own mesh staggering and ``key=value;``
    attributes.  Off writes every value into one file sharing a single
    set of scale datasets, with one shared **Mesh Staggering** and
    **Attributes** list; read such a file one dataset at a time through
    the reader's Target dropdown.

    A stack writes one dataset per component (points r/t/p plus value
    arrays) and a bare `Array` writes a single dataset, both ignoring
    the grid rows.  A `Number` is rejected (use the Text Exporter).
    """

    __slots__ = ()

    _DEFAULT_SUFFIX: ClassVar[str] = ".h5"

    #: Dataset names the Scales box hints while a row is blank.
    _SCALE_HINTS: ClassVar[dict[str, str]] = {"r": "dim1", "t": "dim2", "p": "dim3"}

    @staticmethod
    def _dataset_field() -> Parameter:
        return Parameter("dataset", ParamKind.STR, "", label="Dataset ID")

    def _format_params(self) -> tuple[Parameter, ...]:
        scales = Parameter(
            "scales",
            ParamKind.QUANTITIES,
            (),
            choices=list(self._SCALE_HINTS),
            editor="fixed",
            fields=(self._dataset_field(),),
            label="Scales",
        )
        scales.set_derived(
            [{"name": n, "dataset": hint} for n, hint in self._SCALE_HINTS.items()]
        )
        return (
            Parameter("separate_files", ParamKind.BOOL, True, label="Separate Files"),
            Parameter(
                "order",
                ParamKind.CHOICE,
                "F",
                choices=["F", "C"],
                label="Array Order",
            ),
            scales,
            Parameter(
                "values",
                ParamKind.QUANTITIES,
                (),
                choices=[],
                editor="fixed",
                fields=(
                    self._dataset_field(),
                    Parameter("variable", ParamKind.STR, "", label="Variable"),
                ),
                label="Datasets",
            ),
            Parameter(
                "files",
                ParamKind.QUANTITIES,
                (),
                choices=[],
                editor="fixed",
                fields=(
                    Parameter("prefix", ParamKind.STR, "", label="File Prefix"),
                    Parameter("suffix", ParamKind.STR, "", label="File Suffix"),
                    Parameter(
                        "mesh",
                        ParamKind.STR,
                        "",
                        label="Mesh Staggering (e.g. hmm)",
                    ),
                    Parameter(
                        "attributes",
                        ParamKind.STR,
                        "",
                        label="Attributes (key=value; …)",
                    ),
                ),
                label="Files",
            ),
            Parameter(
                "mesh", ParamKind.STR, "", label="Mesh Staggering (e.g. hmm)"
            ),
            Parameter("attributes", ParamKind.STRLIST, (), label="Attributes"),
        )

    def _format_visible(self) -> tuple[str, ...]:
        self._push_value_hints()
        common = ("separate_files", "order", "scales", "values")
        if self.params["separate_files"].value:
            return (*common, "files")
        return (*common, "mesh", "attributes")

    def legacy_params(self, saved: Mapping[str, Any]) -> dict[str, Any]:
        """As :meth:`ExporterNode.legacy_params`, also dropping the
        free-text HDF rows an earlier layout wrote."""
        out = super().legacy_params(saved)
        for key in ("dataset", "scale_names", "name_map"):
            out.pop(key, None)
        return out

    # -- interface refresh --------------------------------------------------

    def _push_value_hints(self) -> None:
        """Show each value's defaults in the Datasets box: the dataset is
        ``Data`` while writing separate files, else the value's name;
        the variable is always the value's name."""
        param = self.params["values"]
        separate = bool(self.params["separate_files"].value)
        param.set_derived(
            [
                {"name": n, "dataset": "Data" if separate else n, "variable": n}
                for n in (param.choices or ())
            ]
        )

    def refresh_domains(self, inputs: dict[str, object]) -> None:
        payload = inputs.get("x")
        if payload is None:
            return
        names = list(payload.values) if isinstance(payload, GridDataset) else []
        for key in ("values", "files"):
            param = self.params[key]
            param.narrow_choices(names)
            if isinstance(payload, GridDataset):
                kept = tuple(e for e in param.value or () if e["name"] in names)
                if kept != tuple(param.value or ()):
                    param.set(kept, notify=False)
        self._push_value_hints()

    # -- export --------------------------------------------------------------

    def _entries(self, key: str) -> dict[str, dict[str, str]]:
        """The ``key`` box's entries by value name."""
        return {e["name"]: e for e in self.params[key].value or ()}

    def _write(
        self, payload: object, path: Path, protected: Mapping[str, str]
    ) -> ExportResult:
        if not isinstance(payload, GridDataset):
            columns = self._table_columns(payload)
            self._guard(path, protected)
            self._write_hdf(path, columns)
            return ExportResult(str(path), (path,))
        if not payload.values:
            self._fail("a grid with no values has nothing to export")
        rows = self._entries("scales")
        scale_names = tuple(
            rows.get(n, {}).get("dataset", "").strip() or hint
            for n, hint in self._SCALE_HINTS.items()
        )
        try:
            if self.params["separate_files"].value:
                return self._write_separate(
                    payload, path.parent, scale_names, protected
                )
            return self._write_combined(payload, path, scale_names, protected)
        except EngineError as exc:
            self._fail(str(exc), cause=exc)

    def _write_combined(
        self,
        payload: GridDataset,
        path: Path,
        scale_names: tuple[str, ...],
        protected: Mapping[str, str],
    ) -> ExportResult:
        """Every value as a dataset of the single file ``path``."""
        self._guard(path, protected)
        rows = self._entries("values")
        mesh = str(self.params["mesh"].value or "").strip() or None
        attributes = parse_pairs(self.params["attributes"].value or (), what="Attributes")
        datasets = [
            PsiDataset(
                rows.get(n, {}).get("dataset", "").strip() or n,
                rows.get(n, {}).get("variable", "").strip() or n,
                quantity,
                mesh,
                attributes,
            )
            for n, quantity in payload.values.items()
        ]
        write_psi_file(
            path,
            payload.r,
            payload.t,
            payload.p,
            datasets,
            order=self.params["order"].value,
            scale_names=scale_names,
        )
        return ExportResult(str(path), (path,))

    def _write_separate(
        self,
        payload: GridDataset,
        folder: Path,
        scale_names: tuple[str, ...],
        protected: Mapping[str, str],
    ) -> ExportResult:
        """One file per value, named from its Files row."""
        typed = self._typed_stem()
        dataset_rows = self._entries("values")
        file_rows = self._entries("files")
        plan: list[tuple[Path, PsiDataset]] = []
        for name, quantity in payload.values.items():
            row = file_rows.get(name, {})
            prefix = row.get("prefix", "").strip()
            suffix = row.get("suffix", "").strip()
            stem = typed or (name if not prefix and not suffix else "")
            target = folder / f"{prefix}{stem}{suffix}{self._DEFAULT_SUFFIX}"
            plan.append(
                (
                    target,
                    PsiDataset(
                        dataset_rows.get(name, {}).get("dataset", "").strip()
                        or "Data",
                        dataset_rows.get(name, {}).get("variable", "").strip()
                        or name,
                        quantity,
                        row.get("mesh", "").strip() or None,
                        parse_attribute_text(row.get("attributes", "")),
                    ),
                )
            )
        targets = [str(t) for t, _ in plan]
        repeated = sorted({t for t in targets if targets.count(t) > 1})
        if repeated:
            self._fail(
                f"file names must be unique; repeated: {repeated} — set a "
                "File Prefix or File Suffix per value"
            )
        for _target, dataset in plan:
            validate_psi_datasets([dataset], scale_names)
        for target, _dataset in plan:
            self._guard(target, protected)
        for target, dataset in plan:
            write_psi_file(
                target,
                payload.r,
                payload.t,
                payload.p,
                [dataset],
                order=self.params["order"].value,
                scale_names=scale_names,
            )
        return ExportResult("; ".join(targets), tuple(t for t, _ in plan))


@register_node(
    family="leaves",
    icon="mdi.export",
    menu_path=("Export",),
    name="Text Exporter",
)
class TextExporterNode(ExporterNode):
    """``[x?: dataset|primitive] -> []`` — write a `Number` (or small
    `Array`) to a text file.

    The echoed string is written to ``path`` and also returned (for the
    terminal pane).  A stack, grid, or other payload is rejected.
    """

    __slots__ = ()

    _DEFAULT_SUFFIX: ClassVar[str] = ".txt"

    def _write(
        self, payload: object, path: Path, protected: Mapping[str, str]
    ) -> ExportResult:
        if isinstance(payload, Number):
            echoed = f"{payload.quantity}"
        elif isinstance(payload, Array):
            echoed = np.array2string(payload.quantity.value)
            if payload.quantity.unit != u.dimensionless_unscaled:
                echoed = f"{echoed} {payload.quantity.unit}"
        else:
            self._fail(
                "the Text Exporter takes a Number (or small array); got "
                f"{type(payload).__name__}"
            )
        self._guard(path, protected)
        with atomic_target(path) as tmp:
            tmp.write_text(echoed + "\n", encoding="utf-8")
        return ExportResult(echoed, (path,))


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------


@register_node(
    family="leaves",
    icon="mdi.video-outline",
    menu_path=("Plotter", "Camera"),
    name="Camera",
)
class CameraNode(Node):
    """``[pos?: primitive(array)|dataset] -> render(camera)`` — the
    scene camera as a node.

    A scene-terminal node (SCHEMA, Plotter): applies only once wired
    into a Plotter's ``scene`` port, alongside its active toggle and
    at least one connected port (``worker.demand_roots``).

    ``pos`` is the node's **sole** input port -- optional, and shadows
    the ``position`` VECTOR parameter (r, θ, φ; blank = leave the
    plotter's current value) while connected (``Port``'s generic
    ``shadows``, honored by the Graph).  It takes anything that yields
    a point: a 3-element `Array` (any shape, read by raw value
    regardless of unit) or any dataset (stack, grid, surface, mesh --
    a mesh wire is demoted by the default ``coerce_inputs`` seam before
    this node ever sees it); a multi-point dataset payload takes its
    first finite point (:func:`~_pva.base.geometry.point_from_payload`,
    the Shapes convention).  The other positional property
    (``focal``) is a plain VECTOR parameter -- there is no ``focal``
    port (only one required parameter).

    ``focus_mode`` (shown as **View**, with the Camera pane's labels
    Field of View / Line of Sight / Explicit Focus over the stored
    values) picks which of three sources supplies the focal point,
    mirroring the Camera pane's View dropdown: ``"explicit"`` (the ``focal`` parameter, as
    before), ``"los"`` (``los_view``, a line-of-sight angular extent
    placed on the Thomson sphere), or ``"fov"`` (``fov_rmin``, a
    minimum impact radius converted to a symmetric LOS view via
    :func:`~_pva.base.observer.fov_to_los`).  Only the row matching the
    current mode is visible (:meth:`visible_params`); in ``los``/``fov``
    mode the ``focal`` parameter is ignored.  ``p_angle`` (position
    angle, roll about the line of sight) applies regardless of
    ``focus_mode`` -- see ``views/viewport.py``'s
    ``_PickArming.apply_camera`` for the one documented apply order
    shared with the Camera pane.  There is no ``solar_north`` parameter
    (dropped from the node; the Camera pane's own checkbox
    stays as a live pane-only toggle).

    A **freshly added** Camera node (the Nodes-menu/palette/canvas
    add path only -- never a template drop, session load, duplicate,
    or group copy) is seeded from the Camera pane: the live camera of
    the pane's selected Plotter (what the pane's fields show), plus the
    pane's View mode, falling back to the pane's own field values
    when there is no live plotter
    (``GraphEditingController.camera_seed``, ``controllers/editing.py``).

    At most one Camera node is **active** at a time; the ``active``
    BOOL is the toggle's state only — the single-active enforcement
    (activating one deactivates the rest) is a controller
    concern, as is treating the active Camera's connected ports as
    demand roots.
    """

    __slots__ = ()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "pos",
                (Kind("primitive", "array"), Kind("dataset")),
                optional=True,
                shadows=("position",),
                label="Position",
                doc=(
                    "Camera position; overrides the position parameter "
                    "while connected -- an array, stack, grid, surface, "
                    "or mesh (first finite point)"
                ),
            ),
        )

    #: ``focus_mode`` -> the one of ``focal``/``los_view``/``fov_rmin``
    #: it shows/uses (:meth:`visible_params`, :meth:`evaluate`).
    _FOCUS_PARAM: ClassVar[dict[str, str]] = {
        "explicit": "focal",
        "los": "los_view",
        "fov": "fov_rmin",
    }

    #: Declared defaults, reused in :meth:`evaluate` as the fallback for
    #: a blanked value (``restore_params``: an *absent* declared
    #: parameter -- e.g. one missing from an old saved document written
    #: before this param existed -- now simply keeps its constructor
    #: default on load, so this fallback only ever matters for an
    #: *explicit* ``null`` -- a value the user blanked by hand; mirrors
    #: ``base/nodes/shapes.py``'s ``_direction_frame`` "value or
    #: default" idiom for the same blank-value gap).
    _DEFAULT_FOCUS_MODE: ClassVar[str] = "explicit"
    _DEFAULT_LOS_VIEW: ClassVar[tuple[float, float, float, float]] = (
        -2.0,
        2.0,
        -2.0,
        2.0,
    )
    _DEFAULT_FOV_RMIN: ClassVar[float] = 2.0
    _DEFAULT_P_ANGLE: ClassVar[float] = 0.0

    def declare_params(self) -> ParameterSet:
        rtp_kw: dict[str, Any] = dict(_POSITION_VECTOR)
        return ParameterSet(
            (
                Parameter("position", ParamKind.VECTOR, None, **rtp_kw),
                Parameter(
                    "p_angle",
                    ParamKind.FLOAT,
                    self._DEFAULT_P_ANGLE,
                    unit="deg",
                    label="P-angle",
                ),
                Parameter(
                    "focus_mode",
                    ParamKind.CHOICE,
                    self._DEFAULT_FOCUS_MODE,
                    choices=list(VIEW_MODE_ORDER),
                    choice_labels=dict(FOCUS_MODE_LABELS),
                    label="View",
                ),
                Parameter("focal", ParamKind.VECTOR, None, **rtp_kw),
                Parameter(
                    "los_view",
                    ParamKind.VECTOR,
                    self._DEFAULT_LOS_VIEW,
                    length=4,
                    component_labels=("x0", "x1", "y0", "y1"),
                    component_units=("deg",) * 4,
                    label="LOS view",
                ),
                Parameter(
                    "fov_rmin",
                    ParamKind.FLOAT,
                    self._DEFAULT_FOV_RMIN,
                    minimum=0.0,
                    unit="R_sun",
                    label="FOV rmin",
                ),
                Parameter("active", ParamKind.BOOL, False),
            )
        )

    @property
    def active(self) -> bool:
        """The single-active toggle's state (enforcement is a
        controller concern)."""
        return bool(self.params["active"].value)

    def output_kind(self) -> Kind:
        return Kind("render", "camera")

    def visible_params(self) -> tuple[str, ...] | None:
        """Hides ``focal``/``los_view``/``fov_rmin`` except the one
        matching ``focus_mode`` (module docstring; the shapes'
        ``direction_frame`` two-rows-one-shown idiom,
        ``base/nodes/shapes.py``)."""
        mode = self.params["focus_mode"].value
        shown = self._FOCUS_PARAM.get(mode, "focal")
        hidden = {name for name in self._FOCUS_PARAM.values() if name != shown}
        return tuple(p.name for p in self.params.declared if p.name not in hidden)

    def evaluate(self, inputs: dict[str, object]) -> CameraSpec:
        """Merge the ``pos`` port payload over the ``position`` parameter
        (plus the manual ``focal`` parameter) into a `CameraSpec`.

        A connected ``pos`` port wins over (and disables) ``position``;
        unconnected, ``position`` (and ``focal``) falls back to
        its own VECTOR parameter, blank meaning None (leave the
        plotter's current value).

        ``focal`` is populated only in ``"explicit"`` focus mode (else
        ``None``, ignoring the parameter -- module docstring).  In
        ``"fov"`` mode with a known ``position``, the requested
        ``fov_rmin`` is validated against it right away via
        :func:`~_pva.base.observer.fov_to_los` (a blank/port-driven
        position defers validation to apply time, when the plotter's
        current position is known).

        ``focus_mode``/``los_view``/``fov_rmin``/``p_angle`` each fall
        back to their declared default when blank -- a never-touched
        fresh node, or a value the user explicitly blanked (an
        absent declared parameter, by contrast, now simply keeps its
        constructor default on load, so an older saved document, which
        never wrote these four params on an older Camera node, reloads
        with them already at that same default, not blank).

        Raises
        ------
        EvaluationError
            On a ``pos`` payload :func:`~_pva.base.geometry.
            point_from_payload` cannot read, a parameter that is not an
            rtp triple, an unrecognized ``focus_mode``, or (in ``"fov"``
            mode with a known position) an ``fov_rmin`` not smaller
            than the observer distance.
        """
        focus_mode = self.params["focus_mode"].value
        if focus_mode is None:
            focus_mode = self._DEFAULT_FOCUS_MODE
        if focus_mode not in FOCUS_MODES:
            self._fail(
                f"focus_mode must be one of {FOCUS_MODES}; got {focus_mode!r}"
            )
        position = self._position(inputs)
        los_view_param = self.params["los_view"].value
        los_view = tuple(
            float(c) for c in (los_view_param or self._DEFAULT_LOS_VIEW)
        )
        fov_rmin_param = self.params["fov_rmin"].value
        fov_rmin = float(
            fov_rmin_param if fov_rmin_param is not None else self._DEFAULT_FOV_RMIN
        )
        if focus_mode == "fov" and position is not None:
            try:
                fov_to_los(fov_rmin, position[0])
            except ValueError as exc:
                self._fail(str(exc), cause=exc)
        focal = self._param_triple("focal") if focus_mode == "explicit" else None
        p_angle_param = self.params["p_angle"].value
        return CameraSpec(
            node_id=self.id,
            position=position,
            focal=focal,
            active=self.active,
            focus_mode=focus_mode,
            los_view=los_view,
            fov_rmin=fov_rmin,
            p_angle=float(
                p_angle_param if p_angle_param is not None else self._DEFAULT_P_ANGLE
            ),
        )

    def _position(
        self, inputs: dict[str, object]
    ) -> tuple[float, float, float] | None:
        """The ``position`` triple: the ``pos`` port's first point
        (:func:`~_pva.base.geometry.point_from_payload`) if connected,
        else the ``position`` VECTOR parameter, else None."""
        payload = inputs.get("pos")
        if payload is not None:
            try:
                point = point_from_payload(payload)
            except EvaluationError as exc:
                self._fail(str(exc), cause=exc)
            return (float(point[0]), float(point[1]), float(point[2]))
        return self._param_triple("position")

    def _param_triple(self, name: str) -> tuple[float, float, float] | None:
        """A VECTOR parameter's own (r, t, p) tuple, or None while
        blank."""
        param = self.params[name]
        if param.is_blank:
            return None
        return param.value

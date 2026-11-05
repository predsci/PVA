"""``ComponentSummary`` / ``PayloadSummary``: the shared, Qt-free
payload description vocabulary (SCHEMA, "Node representation" / "GUI
surfaces").

Both the metrics pane's per-node payload section and the canvas's
nested payload boxes describe a node's cached payload for display;
:func:`summarize_payload` is the single place that builds that
description, read straight off cheap direct attributes (``ds.values``,
``ds.r`` / ``.t`` / ``.p``, ``Array.shape`` / ``.dtype``,
``Number.quantity``) rather than ``Dataset.component(name)`` -- that
call reshapes scales and can raise a `~_pva.base.errors.
ValidationError` for a mixed-unit stack points bundle.

:func:`summarize_payload` dispatches by type and maps an unrecognized
or non-data payload (an ``Engine`` handle, a ``RenderSpec``, ``None``,
a ``FileRef``) to ``None``; it raises on an unexpected attribute-access
failure like anything else.  :func:`payload_summary` wraps it and
**never raises**: that same failure degrades to ``None`` there instead
of propagating to the GUI thread.  A caller for whom "no components"
and "the description itself is broken" must stay distinguishable (the
evaluation worker's per-pass payload summaries, which a stale-wiring
prune reads) calls :func:`summarize_payload` directly and handles its
own exception.
"""

from __future__ import annotations

from dataclasses import replace

from astropy import units as u

from ..base.audio import AudioSignal
from ..base.dataset import (
    POINT_COMPONENTS,
    SCALE_COMPONENTS,
    FieldLines,
    GridDataset,
    StackDataset,
    SurfaceDataset,
)
from ..base.engines.abc import Engine
from ..base.graph import Graph, PassResult
from ..base.mesh import MeshDataset, expand_array_name
from ..base.primitives import Array, Number, TimeStamp, iso_from_mjd
from ..base.summary import ComponentSummary, PayloadSummary

__all__ = [
    "ComponentSummary",
    "PayloadSummary",
    "pass_payload_feed",
    "payload_summary",
    "summarize_payload",
]


def _unit_str(quantity: object) -> str:
    try:
        return str(quantity.unit)  # type: ignore[attr-defined]
    except Exception:
        return ""


def _dtype_str(quantity: object) -> str:
    try:
        return str(quantity.dtype)  # type: ignore[attr-defined]
    except Exception:
        return ""


def _grid_summary(ds: GridDataset) -> PayloadSummary:
    variant = ds.variant
    # Name-based lookup (``ds.component``), not a positional zip against
    # ``ds.values.values()``: a vector grid's dict insertion order is
    # not guaranteed canonical (key-set check only).
    names = tuple(n for n in ds.components() if n not in SCALE_COMPONENTS)
    comps = [
        ComponentSummary(name, "value", tuple(q.shape), _dtype_str(q), _unit_str(q))
        for name, q in ((n, ds.component(n)) for n in names)
    ]
    comps.extend(
        ComponentSummary(
            name, "scale", tuple(scale.shape), _dtype_str(scale), _unit_str(scale)
        )
        for name, scale in zip(SCALE_COMPONENTS, (ds.r, ds.t, ds.p))
    )
    caption = f"grid · {variant}"
    if variant == "multi":
        caption += f" · {len(ds.values)} values"
    return PayloadSummary(
        kind="grid",
        caption=caption,
        variant=variant,
        free_axes=ds.free_axes,
        nbytes=ds.nbytes,
        components=tuple(comps),
    )


def _points_component(ds: StackDataset) -> ComponentSummary:
    """The stack's ``'points'`` bundle component, described without
    calling ``component('points')`` -- which would materialize the
    stacked array and raise on incompatible units.  A mixed-unit bundle
    reports ``unit="mixed"`` instead of raising."""
    r, t, p = ds.r, ds.t, ds.p
    try:
        mixed = not (r.unit.is_equivalent(t.unit) and r.unit.is_equivalent(p.unit))
    except Exception:
        mixed = True
    unit = "mixed" if mixed else _unit_str(r)
    axis = type(ds).bundle_axis
    shape = list(r.shape)
    shape.insert(axis, 3)
    return ComponentSummary("points", "points", tuple(shape), _dtype_str(r), unit)


def _time_suffix(ds: StackDataset) -> str:
    """`` · <iso0> -> <iso1>`` appended to a stack/fieldlines/surface
    caption when a time scale is present; ``""``
    otherwise."""
    if ds.time is None:
        return ""
    lo, hi = ds.time_range
    return f" · {iso_from_mjd(lo)} → {iso_from_mjd(hi)}"


def _stack_summary(ds: StackDataset) -> PayloadSummary:
    comps = [_points_component(ds)]
    comps.extend(
        ComponentSummary(name, "points", tuple(q.shape), _dtype_str(q), _unit_str(q))
        for name, q in zip(POINT_COMPONENTS, (ds.r, ds.t, ds.p))
    )
    comps.extend(
        ComponentSummary(name, "value", tuple(q.shape), _dtype_str(q), _unit_str(q))
        for name, q in ds.values.items()
    )
    if ds.time is not None:
        lo, hi = ds.time_range
        comps.append(
            ComponentSummary(
                "time",
                "scale",
                tuple(ds.time.shape),
                _dtype_str(ds.time),
                "d",
                caption=f"{iso_from_mjd(lo)} → {iso_from_mjd(hi)}",
            )
        )
    return PayloadSummary(
        kind="stack",
        caption="stack" + _time_suffix(ds),
        nbytes=ds.nbytes,
        components=tuple(comps),
    )


def _fieldlines_summary(ds: FieldLines) -> PayloadSummary:
    stack = _stack_summary(ds)
    caption = f"fieldlines · {ds.n_lines} lines · {ds.n_points} points" + _time_suffix(ds)
    return replace(stack, kind="fieldlines", caption=caption)


def _surface_summary(ds: SurfaceDataset) -> PayloadSummary:
    stack = _stack_summary(ds)
    caption = f"surface · {ds.r.size} pts · {ds.n_faces} faces" + _time_suffix(ds)
    return replace(stack, kind="surface", caption=caption)


def _mesh_summary(ds: MeshDataset) -> PayloadSummary:
    """A native mesh payload's summary: the demotion vocabulary
    (:func:`~_pva.base.mesh.expand_array_name`) as ``'value'``
    components, plus the fixed ``points`` / ``points_r`` /
    ``points_t`` / ``points_p`` components (points are always (R_sun,
    rad, rad); the bundle unit is ``"mixed"`` -- length and angle are
    never mutually convertible).  Computed from metadata only, no
    conversion."""
    n = ds.n_points
    comps: list[ComponentSummary] = [
        ComponentSummary("points", "points", (n, 3), "float64", "mixed"),
    ]
    comps.extend(
        ComponentSummary(name, "points", (n,), "float64", unit)
        for name, unit in zip(
            ("points_r", "points_t", "points_p"), ("R_sun", "rad", "rad")
        )
    )
    for name, ncomp, dtype in ds.point_arrays():
        unit = str(ds.units.get(name, u.dimensionless_unscaled))
        comps.extend(
            ComponentSummary(comp_name, "value", (n,), dtype, unit)
            for comp_name in expand_array_name(name, ncomp)
        )
    return PayloadSummary(
        kind="mesh",
        caption=f"mesh · {type(ds.mesh).__name__} · {n} pts · {ds.n_cells} cells",
        nbytes=ds.nbytes,
        components=tuple(comps),
    )


def _array_summary(a: Array) -> PayloadSummary:
    q = a.quantity
    return PayloadSummary(
        kind="array",
        caption="array",
        shape=tuple(a.shape),
        dtype=_dtype_str(q),
        unit=_unit_str(q),
        nbytes=a.nbytes,
    )


def _number_summary(n: Number) -> PayloadSummary:
    q = n.quantity
    return PayloadSummary(
        kind="number",
        caption="number",
        shape=(),
        dtype=_dtype_str(q),
        unit=_unit_str(q),
        nbytes=n.nbytes,
    )


def _audio_summary(a: AudioSignal) -> PayloadSummary:
    channels = "mono" if a.channels == 1 else "stereo"
    voices = f"{a.n_voices} voices · " if a.voices else ""
    return PayloadSummary(
        kind="audio",
        caption=f"audio · {voices}{channels} · {a.duration:.2f} s @ {a.sample_rate} Hz",
        shape=tuple(a.shape),
        dtype="float32",
        unit="",
        nbytes=a.nbytes,
    )


def summarize_payload(payload: object) -> PayloadSummary | None:
    """Describe ``payload`` for display, or ``None`` for a non-data
    payload (an ``Engine`` handle, a ``RenderSpec``, ``None``, a
    ``FileRef``, or anything unrecognized).

    The exact dispatch chain, with no exception handling of its own:
    an attribute-access failure on a recognized type propagates to the
    caller. :func:`payload_summary` is the never-raises wrapper most
    callers want; this name is for a caller that needs to tell "no
    components (a genuinely non-data payload)" apart from "the
    description itself is broken."
    """
    if isinstance(payload, Engine):
        return payload.summary()
    if isinstance(payload, TimeStamp):
        caption = (
            f"#{payload.index} · {payload.iso}"
            if payload.index is not None
            else payload.iso
        )
        return PayloadSummary(kind="time", caption=caption, nbytes=payload.nbytes)
    if isinstance(payload, MeshDataset):
        return _mesh_summary(payload)
    if isinstance(payload, FieldLines):
        return _fieldlines_summary(payload)
    if isinstance(payload, GridDataset):
        return _grid_summary(payload)
    if isinstance(payload, SurfaceDataset):
        return _surface_summary(payload)
    if isinstance(payload, StackDataset):
        return _stack_summary(payload)
    if isinstance(payload, Array):
        return _array_summary(payload)
    if isinstance(payload, Number):
        return _number_summary(payload)
    if isinstance(payload, AudioSignal):
        return _audio_summary(payload)
    return None


def payload_summary(payload: object) -> PayloadSummary | None:
    """:func:`summarize_payload`, guarded: any exception (an unexpected
    or partially-constructed payload) degrades to ``None`` instead of
    propagating to the GUI thread.

    Most callers (the metrics pane, the canvas's nested payload boxes)
    want this form -- a broken description must never take down
    display code.  A caller that needs to react differently to "no
    components" versus "summarizing raised" calls
    :func:`summarize_payload` directly instead.
    """
    try:
        return summarize_payload(payload)
    except Exception:
        return None


def pass_payload_feed(
    result: PassResult, graph: Graph
) -> dict[int, PayloadSummary | None]:
    """Decide each node's nested-payload-box update for one applied pass.

    Per evaluated node, prefer the pass's own evaluation-time summary
    (``result.summaries``) -- an explicit ``None`` there **is** the
    correct "clear the box" signal (the node evaluated to a non-data
    payload, e.g. a Plot's RenderSpec).  When a node is evaluated but
    absent from ``summaries`` (an override seam, mainly test doubles,
    that fed none), fall back to ``root_payloads`` then the node's
    cache; missing all three, the node is **absent** from the returned
    dict -- a box is never cleared for missing information, only for an
    explicit non-data result.

    A root reported in ``root_payloads`` without running ``evaluate()``
    (a clean cache hit) is summarized straight from its payload.  Every
    other node is untouched (also absent).
    """
    feed: dict[int, PayloadSummary | None] = {}
    evaluated = set(result.evaluated)
    for nid in result.evaluated:
        if nid in result.summaries:
            feed[nid] = result.summaries[nid]
        elif nid in result.root_payloads:
            feed[nid] = payload_summary(result.root_payloads[nid])
        elif nid in graph and graph.node(nid).has_cache:
            feed[nid] = payload_summary(graph.node(nid).cached_payload)
        # else: no information -- skip, leave the box untouched.
    for nid in result.root_payloads:
        if nid not in evaluated:
            feed[nid] = payload_summary(result.root_payloads[nid])
    return feed

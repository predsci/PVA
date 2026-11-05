"""Port adaptation: what a payload may become on its way into a port.

Kind matching alone is a pure tag match; this module adds the obvious
conversions so a wire is not refused for a mere difference of wrapper --
a one-element array *is* a number, a number *is* a one-element array, a
grid's or stack's value array *is* an array.  :data:`COERCIONS` is the
kind-level relation (used at connect time by the ghost wire, Rule 1 and
the acceptor menu through :func:`admits`); :func:`adapt_inputs` is the
payload-level conversion the Graph applies once per node, after mesh
demotion (:meth:`~_pva.base.nodes.abc.Node.coerce_inputs`) and before
drive ports are applied.  A payload whose *shape* does not fit fails the
node at evaluate time with a message naming the port.

:func:`component_array` is the extraction a component edge performs on a
port that does not resolve the selection itself.

Qt-free (precedent: :mod:`~_pva.base.acceptors`).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from astropy import units as u

from .audio import AudioSignal
from .dataset import GridDataset, StackDataset
from .errors import EvaluationError, ValidationError
from .geometry import points_from_payload
from .mesh import MeshDataset, from_mesh, vector_groups
from .nodes.abc import Kind, Node, Port, kind_of
from .primitives import Array, Number
from .quantity import to_unit

__all__ = [
    "COERCIONS",
    "admits",
    "component_array",
    "default_array",
    "adapt_payload",
    "adapt_inputs",
]

_NUMBER = Kind("primitive", "number")
_ARRAY = Kind("primitive", "array")
_AUDIO = Kind("primitive", "audio")

#: What a payload of a given kind may become (in order of preference).
#: Volume, time, generator and render payloads adapt to nothing.
COERCIONS: dict[Kind, tuple[Kind, ...]] = {
    _NUMBER: (_ARRAY,),
    _ARRAY: (_NUMBER,),
    _AUDIO: (_ARRAY,),
    Kind("dataset", "grid"): (_ARRAY, _NUMBER),
    Kind("dataset", "stack"): (_ARRAY, _NUMBER),
    Kind("dataset", "surface"): (_ARRAY, _NUMBER),
    Kind("dataset", "mesh"): (_ARRAY, _NUMBER),
}


def admits(accepted: Iterable[Kind], kind: Kind) -> bool:
    """True iff ``kind`` matches an accepted kind directly or after one
    of its :data:`COERCIONS`."""
    accepted = tuple(accepted)
    if any(a.matches(kind) for a in accepted):
        return True
    return any(a.matches(c) for c in COERCIONS.get(kind, ()) for a in accepted)


def _points_array(ds: StackDataset | GridDataset) -> Array:
    """A dataset's coordinates as a dimensionless rtp-native array,
    ``(3,)`` for a single point and ``(3, N)`` otherwise."""
    pts = points_from_payload(ds)
    if pts.shape[1] == 1:
        pts = pts.reshape(3)
    return Array(pts)


def _vector_group_array(payload: GridDataset | StackDataset, name: str) -> Array:
    """The ``name_r`` / ``name_t`` / ``name_p`` components stacked along
    a new leading axis, converted to ``name_r``'s unit."""
    first = payload.component(f"{name}_r")
    parts = [first]
    for suffix in ("_t", "_p"):
        try:
            parts.append(to_unit(payload.component(f"{name}{suffix}"), first.unit))
        except ValidationError as exc:
            raise EvaluationError(
                f"vector group {name!r} has incompatible component units: {exc}"
            ) from exc
    return Array(u.Quantity(np.stack([q.value for q in parts]), first.unit))


def component_array(payload: object, name: str) -> Array:
    """Extract one named component of a dataset payload as an `Array`.

    A `MeshDataset` is demoted first (its components are the demotion
    vocabulary).  A name that is a vector group of the dataset (``X``
    with ``X_r``, ``X_t`` and ``X_p`` all present) returns the three
    components stacked along a new leading axis in ``X_r``'s unit,
    shape ``(3, *point_shape)``.  A stack's ``points`` come back
    dimensionless in the rtp-native ``(R_sun, rad, rad)`` convention
    (the raw bundle fails on mixed units); every other name keeps its
    unit and orientation.

    Raises
    ------
    EvaluationError
        On a non-dataset payload, an unknown component (the message
        names the component and lists the available ones), or a vector
        group whose components carry incompatible units.
    """
    if isinstance(payload, MeshDataset):
        try:
            payload = from_mesh(payload)
        except ValidationError as exc:
            raise EvaluationError(f"cannot demote the mesh: {exc}") from exc
    if not isinstance(payload, (GridDataset, StackDataset)):
        raise EvaluationError(
            f"cannot extract component {name!r} from a {type(payload).__name__}; "
            "expected a dataset"
        )
    components = payload.components()
    if name not in components and name in vector_groups(components):
        return _vector_group_array(payload, name)
    if name not in components:
        raise EvaluationError(
            f"{name!r} is not a component of this dataset; components are "
            f"{payload.components()}"
        )
    try:
        return Array(payload.component(name))
    except ValidationError as exc:
        if isinstance(payload, StackDataset) and name == "points":
            # Mixed point units (R_sun / rad) cannot bundle: fall back
            # to the dimensionless rtp-native form.
            return _points_array(payload)
        raise EvaluationError(str(exc)) from exc


def default_array(ds: object) -> Array:
    """A dataset's default value array (the whole-dataset -> primitive
    rule).

    A scalar grid gives its ``values``; a stack with one value array
    gives that array; a stack with no value arrays gives its points
    (see :func:`component_array`).

    Raises
    ------
    EvaluationError
        For a vector/multi/mesh grid or a stack with several value
        arrays, listing the components (a component drag targets one),
        and for a non-dataset payload.
    """
    if isinstance(ds, MeshDataset):
        try:
            ds = from_mesh(ds)
        except ValidationError as exc:
            raise EvaluationError(f"cannot demote the mesh: {exc}") from exc
    if isinstance(ds, GridDataset):
        if ds.variant == "scalar":
            return Array(ds.component("values"))
        raise EvaluationError(
            f"a {ds.variant} grid has no single value array; drag one of its "
            f"component dots (components: {ds.components()})"
        )
    if isinstance(ds, StackDataset):
        names = tuple(ds.values.keys())
        if len(names) == 1:
            return Array(ds.values[names[0]])
        if not names:
            return _points_array(ds)
        raise EvaluationError(
            "this stack has several value arrays; drag one of its component "
            f"dots (components: {ds.components()})"
        )
    raise EvaluationError(f"expected a dataset; got {type(ds).__name__}")


def adapt_payload(port: Port, payload: object) -> object:
    """Adapt one payload to what ``port`` accepts.

    A payload whose kind the port already accepts is returned as the
    same object; a ``multi`` port is never adapted.  A payload whose
    kind cannot adapt to any accepted kind (or that is not a payload
    type at all) is also returned unchanged; the node's own checks
    report it.

    Raises
    ------
    EvaluationError
        When the kinds are compatible but the payload's shape is not
        (an array of several elements into a single-value port, a
        vector grid into a primitive port, ...), naming the port.
    """
    if port.multi:
        return payload
    try:
        kind = kind_of(payload)
    except ValidationError:
        return payload
    if port.accepts(kind) or not admits(port.accepted, kind):
        return payload
    current = payload
    if isinstance(current, AudioSignal):
        # Voices pass through as the leading axes of the array.
        current = Array(u.Quantity(current.samples, u.dimensionless_unscaled))
        if port.accepts(_ARRAY):
            return current
    if kind.currency == "dataset":
        try:
            current = default_array(payload)
        except EvaluationError as exc:
            raise EvaluationError(f"port {port.name!r}: {exc}") from exc
        if port.accepts(kind_of(current)):
            return current
    if isinstance(current, Number):
        return Array(current.quantity.reshape(1))
    if isinstance(current, Array):
        q = current.quantity
        if q.size == 1 and port.accepts(_NUMBER):
            return Number(q.reshape(()))
        raise EvaluationError(
            f"port {port.name!r}: expected a single value; got array of "
            f"shape {tuple(q.shape)}"
        )
    accepted = "|".join(str(a) for a in port.accepted)
    raise EvaluationError(
        f"port {port.name!r}: cannot adapt {kind} to {accepted}"
    )


def adapt_inputs(node: Node, inputs: dict[str, object]) -> dict[str, object]:
    """Adapt every non-``multi`` input of ``node`` to its port.

    Returns ``inputs`` itself when nothing changed, otherwise a new
    dict.
    """
    ports = node.inputs
    out: dict[str, object] | None = None
    for name, value in inputs.items():
        port = ports.get(name)
        if port is None:
            continue
        adapted = adapt_payload(port, value)
        if adapted is not value:
            if out is None:
                out = dict(inputs)
            out[name] = adapted
    return inputs if out is None else out

"""Shared node scaffolding + the per-function factory.

Split out of ``registry_entries.py`` (which otherwise grew into a
670-line module doing four unrelated jobs): this module hosts the
pieces every category module in ``base/nodes/functions/`` builds its
``evaluate``/``refresh_domains`` on --

- the :func:`guard` error boundary (+ :func:`evaluation_error` /
  :func:`require`) every node's ``evaluate`` wraps in;
- the payload helper :func:`get_input`;
- component-default resolution (:func:`default_components`,
  :func:`default_component`, :func:`grid_value_key`,
  :func:`refresh_component_param`);
- the naming rule and per-function class factory (:func:`type_name_for`,
  :func:`class_identifier`, :func:`make_function_nodes` — SCHEMA §
  Naming: the Nodes-menu entry *is* the specific function).

``registry_entries.py`` re-exports every name here (``from ._scaffold
import ...``) so nothing importing them from their previous home
breaks; new code may import from either module.

Everything here is Qt-free and headless.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager

from ...dataset import SCALE_COMPONENTS, GridDataset, StackDataset
from ...errors import EvaluationError, PvaError
from ...params import Parameter
from ...primitives import Array, Number
from ...registries import register_node
from ..abc import FunctionNode

__all__ = [
    "Payload",
    "guard",
    "evaluation_error",
    "require",
    "get_input",
    "default_components",
    "default_component",
    "grid_value_key",
    "refresh_component_param",
    "NAME_OVERRIDES",
    "type_name_for",
    "class_identifier",
    "make_function_nodes",
]

#: Every payload type a Function node port may carry: the two
#: primitives plus the two dataset variants a Function evaluates
#: against (a `SurfaceDataset` reaches Functions only as a
#: `StackDataset`-kind payload, so it is not named separately here).
type Payload = Array | Number | GridDataset | StackDataset


# ---------------------------------------------------------------------------
# The error boundary
# ---------------------------------------------------------------------------


def evaluation_error(node: FunctionNode, message: str) -> EvaluationError:
    """Build an EvaluationError carrying the node context."""
    return EvaluationError(
        f"{type(node).type_name} (node {node.id}): {message}", node_id=node.id
    )


@contextmanager
def guard(node: FunctionNode) -> Iterator[None]:
    """Error boundary for ``evaluate``: everything raises EvaluationError.

    An EvaluationError passes through (node id attached when missing);
    any other exception — ValidationError, AlignmentError (its remedy
    text is kept via ``str()``), or an unexpected numpy failure — is
    wrapped with the node context.
    """
    try:
        yield
    except EvaluationError as exc:
        if exc.node_id is None:
            exc.node_id = node.id
        raise
    except Exception as exc:  # the declared boundary — deliberately broad
        raise evaluation_error(node, str(exc)) from exc


def require(node: FunctionNode, condition: bool, message: str) -> None:
    """Raise :func:`evaluation_error` unless ``condition`` holds."""
    if not condition:
        raise evaluation_error(node, message)


# ---------------------------------------------------------------------------
# Payload helpers
# ---------------------------------------------------------------------------


def get_input(
    node: FunctionNode,
    inputs: dict[str, object],
    name: str,
    required: bool = True,
) -> Payload | None:
    """Fetch the payload on port ``name``; error when a required port is
    unconnected."""
    payload = inputs.get(name)
    if payload is None and required:
        raise evaluation_error(node, f"input port {name!r} is not connected")
    return payload


# ---------------------------------------------------------------------------
# Component-default resolution
# ---------------------------------------------------------------------------


def default_components(
    node: FunctionNode, ds: GridDataset | StackDataset
) -> tuple[str, ...]:
    """The default (multi) component target of a dataset: its value(s)
    (post-relaxation: simply every non-scale component -- empty for a
    mesh grid, which then carries nothing to iterate over)."""
    return tuple(n for n in ds.components() if n not in SCALE_COMPONENTS)


def default_component(node: FunctionNode, ds: GridDataset | StackDataset) -> str:
    """The default *single* component selection of a dataset port.

    Scalar grid -> ``'values'``; a vector/multi grid has no default
    (SCHEMA: its choice must be explicit); a stack defaults to its sole
    value array.
    """
    if isinstance(ds, GridDataset):
        if ds.variant == "scalar":
            return "values"
        raise evaluation_error(
            node,
            f"a {ds.variant} grid has no default component; set the "
            "port's component selection explicitly",
        )
    names = tuple(ds.values.keys())
    if len(names) == 1:
        return names[0]
    raise evaluation_error(
        node,
        "this stack has no single default component; set the port's "
        f"component selection explicitly (components: {ds.components()})",
    )


def grid_value_key(ds: GridDataset, selection: str) -> str:
    """Map a grid component selection to the underlying value-array
    name: the alias ``'values'`` resolves to the scalar variant's one
    real key; every other selection (vector/multi) is already the
    literal key (post-relaxation: no positional index)."""
    if selection == "values" and ds.variant == "scalar":
        return next(iter(ds.values))
    if selection in ds.values:
        return selection
    raise PvaError(f"{selection!r} is not a value component of this grid")


def refresh_component_param(
    param: Parameter, ds: object, extra: Sequence[str] = ()
) -> None:
    """Interface refresh: re-derive a component CHOICE/MULTICHOICE domain
    from an upstream dataset payload.

    Selections that remain valid are kept; a MULTICHOICE entry naming a
    vanished component is dropped; an invalidated CHOICE resets to blank
    (its default).  ``extra`` names are appended to the dataset's
    components as further choices.
    """
    if not isinstance(ds, (GridDataset, StackDataset)):
        return
    choices = [*ds.components(), *(n for n in extra if n not in ds.components())]
    param.narrow_choices(choices)
    value = param.value
    if value is None:
        return
    if isinstance(value, set):
        param.set({item for item in value if item in choices}, notify=False)
    elif value not in choices:
        param.set(None, notify=False)


# ---------------------------------------------------------------------------
# Naming rule + per-function class factory
# ---------------------------------------------------------------------------

#: Curated Nodes-menu name overrides for numpy identifiers the default
#: title-casing rule would mangle or that read better with an inserted
#: word (SCHEMA § Naming: the Nodes-menu entry is the specific function).
NAME_OVERRIDES: dict[str, str] = {
    "nan_to_num": "NaN to Num",
    "deg2rad": "Deg to Rad",
    "rad2deg": "Rad to Deg",
    "ptp": "Peak to Peak",
    "moveaxis": "Move Axis",
    "fmax": "Fmax",
    "fmin": "Fmin",
    "arctan2": "Arctan2",
}


def type_name_for(func_name: str) -> str:
    """The Nodes-menu type name for a numpy/registry function name.

    Title-cased, underscores -> spaces (SCHEMA § Naming: the Nodes-menu
    entry *is* the specific function -- there is no function CHOICE to
    follow any more); a few curated overrides
    (:data:`NAME_OVERRIDES`) replace names the default rule would
    mangle (``ptp`` -> ``Peak to Peak``, ...).
    """
    if func_name in NAME_OVERRIDES:
        return NAME_OVERRIDES[func_name]
    return " ".join(
        word.capitalize() for word in func_name.replace("_", " ").split(" ")
    )


def class_identifier(type_name: str) -> str:
    """The ``FooBarNode`` Python identifier for an Nodes-menu type name.

    Every word of ``type_name`` is capitalized and the spaces dropped
    (a lower-cased connector word in a curated override -- ``"NaN to
    Num"`` -- capitalizes here too: ``NaNToNumNode``), then ``"Node"``
    is appended.
    """
    return (
        "".join(word[:1].upper() + word[1:] for word in type_name.split(" ")) + "Node"
    )


def make_function_nodes(
    base: type[FunctionNode],
    names: Iterable[str],
    *,
    family: str,
    icon: str,
    menu_path: tuple[str, ...],
) -> dict[str, type[FunctionNode]]:
    """Build and register one zero-extra-param subclass of ``base`` per
    name in ``names`` (SCHEMA § Naming: the Nodes-menu entry is the
    specific function -- there is no function CHOICE any more).

    Each subclass pins ``_FUNCTION`` to its numpy/registry name; the
    shared evaluate pipeline (declared on ``base``) still dispatches on
    that name.  Every subclass registers individually, under
    :func:`type_name_for`'s naming rule.

    Returns
    -------
    dict
        ``{class_name: class}`` -- fold into the caller's module
        namespace (``globals().update(...)``) and ``__all__`` so the
        generated types are discoverable like any hand-written class.
    """
    built: dict[str, type[FunctionNode]] = {}
    for name in names:
        type_name = type_name_for(name)
        class_name = class_identifier(type_name)
        cls = type(
            class_name,
            (base,),
            {
                "__slots__": (),
                "_FUNCTION": name,
                "__module__": base.__module__,
                "__doc__": (
                    f"``{name}`` -- see :class:`{base.__name__}` for the "
                    "shared evaluate pipeline."
                ),
            },
        )
        register_node(family=family, icon=icon, menu_path=menu_path, name=type_name)(
            cls
        )
        built[class_name] = cls
    return built

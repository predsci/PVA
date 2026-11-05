"""Acceptor lookups: which registered node types can consume a given
output/component dot's payload kind(s) (SCHEMA § "Canvas right-click
menu", the acceptor menu).

Qt-free (precedent: :mod:`~_pva.base.arming`), so the lookup and the
flat/"More" split are headless-testable; the actual Qt menu
construction lives in :mod:`~_pva.views.menus`.

:func:`input_port_table` builds, once per distinct registry snapshot, a
per-type table of ``(port name, accepted kinds)`` in declared order --
the same "construct with ``cls()``" cost every addable type already
pays once at startup (the Nodes-menu icon lookup does the same).
:func:`source_kinds` is shared by the canvas (the right-click branch)
and the keyboard shortcut path, so they never disagree about which
kind(s) a given node's output currently carries.  :func:`acceptors_for`
applies Rule 1 (kind matching with adaptation, first declared accepting port only) and
Rule 2 (currency restrictions) exactly as
:meth:`~_pva.base.graph.Graph.check_connect` would, without mutating
anything.  :func:`split_for_menu` is the flat-section-plus-"More"
partition the menu builder renders.
"""

from __future__ import annotations

from .adapters import admits
from .errors import ValidationError
from .features import feature_enabled, sonification_enabled
from .nodes.abc import GeneratorNode, Kind, MaterializerNode, kind_of
from .nodes.holders import EventHolderNode
from .nodes.plotter import PlotterNode
from .registries import NodeSpec
from ..utils.registry import Registry

__all__ = [
    "PRIORITY",
    "FLAT_CAP",
    "input_port_table",
    "source_kinds",
    "acceptors_for",
    "split_for_menu",
]

#: The acceptor menu's flat-section priority order (SCHEMA, "Canvas
#: right-click menu") -- names present here surface first, in this
#: order; every other match falls back to registry order, either
#: topping up the flat section to :data:`FLAT_CAP` or landing in the
#: "More" submenu.
PRIORITY: tuple[str, ...] = (
    "MAS File",
    "Custom 3D File",
    "Tracer",
    "Slice",
    "Plot",
    "Camera",
    "Number",
    "Trace Domain",
    "Read",
    "Extract",
    "Set Scale",
    "Downsample",
    "Glyph",
    "Contour",
    "Streamlines",
)

#: The flat section's maximum entry count before the remainder moves
#: into the "More" submenu.
FLAT_CAP: int = 10

#: One table per distinct registry snapshot (a test module registering
#: extra types changes the key) -- lazy, never invalidated: a snapshot
#: that has already been built is cheap to reuse, and registries are
#: write-once (SCHEMA, "Registries").
_TABLE_CACHE: dict[
    tuple[tuple[str, ...], bool], dict[str, tuple[tuple[str, tuple[Kind, ...]], ...]]
] = {}


def input_port_table(
    registry: Registry[str, NodeSpec],
) -> dict[str, tuple[tuple[str, tuple[Kind, ...]], ...]]:
    """Every addable, non-holder type's declared input ports, in
    declared order, as ``(port name, accepted kinds)`` pairs.

    Skips types with no ``menu_path`` (Snapshot -- never user-added),
    types whose feature switch is off, and every
    :class:`~_pva.base.nodes.holders.EventHolderNode` subclass (added only
    through the holder menu, never an acceptor pick).  Each remaining type is instantiated once (``spec.cls()``)
    to read its declared ``inputs``.
    """
    key = (tuple(registry.keys()), sonification_enabled())
    cached = _TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    table: dict[str, tuple[tuple[str, tuple[Kind, ...]], ...]] = {}
    for type_name, spec in registry.items():
        if not spec.menu_path or not feature_enabled(spec.feature):
            continue
        if issubclass(spec.cls, EventHolderNode):
            continue
        node = spec.cls()
        table[type_name] = tuple(
            (name, port.accepted) for name, port in node.inputs.items()
        )
    _TABLE_CACHE[key] = table
    return table


def source_kinds(node: object, component: str | None = None) -> tuple[Kind, ...]:
    """The kind(s) ``node``'s output currently carries, shared by the
    canvas context-menu branch and the keyboard-shortcut path so they
    never disagree (module docstring).

    ``()`` for a Leaf/Plotter (:meth:`~_pva.base.nodes.abc.Node.
    output_kind` is ``None``); the cached payload's own exact kind
    (:func:`~_pva.base.nodes.abc.kind_of`) whenever one is stored and
    not ``None`` (a `ValidationError` -- an unrecognized cached value
    -- falls back to the static kinds below); otherwise every kind the
    node's output may take (:meth:`~_pva.base.nodes.abc.Node.
    output_kinds`, Rule 1's polymorphic-output candidates).

    With a ``component`` on a dataset-currency source (a component dot's
    drag) the kind is ``primitive(array)`` instead: a port that does not
    resolve the selection itself receives the component already
    extracted.
    """
    kinds = _output_kinds(node)
    if component is not None and any(k.currency == "dataset" for k in kinds):
        return (Kind("primitive", "array"),)
    return kinds


def _output_kinds(node: object) -> tuple[Kind, ...]:
    if node.output_kind() is None:  # type: ignore[attr-defined]
        return ()
    if node.has_cache:  # type: ignore[attr-defined]
        payload = node.cached_payload  # type: ignore[attr-defined]
        if payload is not None:
            try:
                return (kind_of(payload),)
            except ValidationError:
                pass
    return node.output_kinds()  # type: ignore[attr-defined]


def _first_accepting_port(
    ports: tuple[tuple[str, tuple[Kind, ...]], ...], kinds: tuple[Kind, ...]
) -> tuple[str, Kind] | None:
    """The first declared port accepting any of ``kinds``, paired with
    the specific kind it matched (Rule 2 is evaluated against that one
    kind, not the whole candidate tuple)."""
    for port_name, accepted in ports:
        for kind in kinds:
            if admits(accepted, kind):
                return port_name, kind
    return None


def acceptors_for(
    kinds: tuple[Kind, ...], registry: Registry[str, NodeSpec]
) -> list[tuple[str, str]]:
    """Every registered type that can accept at least one of ``kinds``
    on some declared port, as ``(type_name, port_name)`` -- one entry
    per type (its first accepting port only), in registry order.

    Applies Rule 1 (kind matching) and Rule 2 (currency restrictions --
    a ``generator`` kind is consumable only by a
    :class:`~_pva.base.nodes.abc.GeneratorNode`/
    :class:`~_pva.base.nodes.abc.MaterializerNode`; a ``render`` kind
    only by a :class:`~_pva.base.nodes.plotter.PlotterNode`) exactly as
    :meth:`~_pva.base.graph.Graph.check_connect` would.  ``[]`` for
    empty ``kinds`` (a Leaf/Plotter source).
    """
    if not kinds:
        return []
    table = input_port_table(registry)
    matches: list[tuple[str, str]] = []
    for type_name, ports in table.items():
        hit = _first_accepting_port(ports, kinds)
        if hit is None:
            continue
        port_name, matched_kind = hit
        spec = registry.get(type_name)
        if matched_kind.currency == "generator" and not issubclass(
            spec.cls, (GeneratorNode, MaterializerNode)
        ):
            continue
        if matched_kind.currency == "render" and not issubclass(spec.cls, PlotterNode):
            continue
        matches.append((type_name, port_name))
    return matches


def split_for_menu(
    matches: list[tuple[str, str]], cap: int = FLAT_CAP
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Partition ``matches`` (registry order, as :func:`acceptors_for`
    returns) into the acceptor menu's flat section and its "More"
    remainder.

    The flat section holds every :data:`PRIORITY` name present (in
    :data:`PRIORITY` order), topped up in registry order to ``cap``
    entries total; ``rest`` is whatever is left, in registry order. No
    name appears twice across the two lists.
    """
    by_name = dict(matches)
    order = [name for name, _ in matches]
    flat_names = [name for name in PRIORITY if name in by_name][:cap]
    seen = set(flat_names)
    for name in order:
        if len(flat_names) >= cap:
            break
        if name not in seen:
            flat_names.append(name)
            seen.add(name)
    flat = [(name, by_name[name]) for name in flat_names]
    rest = [(name, by_name[name]) for name in order if name not in seen]
    return flat, rest

"""Templates: named, reusable subgraph snapshots (SCHEMA, "Groups" /
"Templates").

A :class:`Template` is a small, self-contained recipe -- node types,
titles, wiring, relative layout, param values/locks/cache_policy, and a
nested :attr:`Template.groups` tree -- snapshotted from a live selection
(:func:`template_from_graph`) or shipped as a stock ``.pyvt`` YAML file
(:data:`_pva.base.stock_groups`, located via :func:`stock_groups`).
Dropping a template (:func:`instantiate_template`) builds fresh, unwired
-to-the-graph nodes and index-based edges the caller (``controllers.
editing.GraphEditingController.add_template``) adds and connects, then
rebuilds the recorded group tree over them (SCHEMA, "Groups": nesting)
-- a group whose recorded ``parent`` is ``None`` and whose recorded
transitive members are every node in the template becomes the drop's
root, renamed to the template's own name; otherwise a fresh root named
after the template wraps the free nodes and top-level recorded groups.

Templates deliberately reuse the session writer's node-recipe helpers
(``base/session.py``'s ``node_recipe`` / ``restore_params`` /
``restore_locks`` / ``restore_symmetric`` / ``restore_position`` /
``restore_port_sides`` / ``restore_exposed`` / ``restore_cache_policy``
/ ``ensure_plain``): a template node entry is exactly a session node
entry minus its id and any persistent state.

Both the stock (``_pva/base/stock_groups/``) and user
(``PVA_HOME/groups``) roots are **nested**: a subfolder is a Stock ▸
/ Saved ▸ submenu (title = folder name verbatim), a ``.pyvt`` file
inside it is an entry (label = the template's own inner ``name``).
:func:`scan_template_tree` walks a root into a :class:`TemplateTree`
(folder-name-sorted subfolders, template-name-sorted entries, hidden
names and ``__pycache__`` skipped); :func:`stock_groups` /
:func:`user_groups` are its two callers.  Nesting is purely a
filesystem convention -- there is no manifest to keep in sync; dropping
a ``.pyvt`` file into a subfolder is enough to create a new submenu.
"Save Group…" always writes to the groups root -- nesting a saved
group is something the user does afterward, in the file system.

File format (``.pyvt``, plain YAML, key order canonical)::

    version: 1.12.0
    name: MAS Reader
    nodes:
      - type: File
        title: File
        position: [0.0, 0.0]
        ports: {inputs: left, outputs: right}  # optional; absent -> node
                                # class defaults ("left"/"right")
        port_sides: {x: top}    # optional per-input side overrides; omitted
                                # when empty
        exposed: [lps]          # optional; absent -> no catalog port exposed
                                # and no quiet port pinned visible (SCHEMA
                                # § parameter ports; strict -- an edge
                                # indexing an unexposed catalog port fails)
        params: {...}          # optional; absent keys (or the whole map) keep
                                # constructor defaults
        locks: [...]           # optional; absent -> nothing locked
        symmetric: [...]       # optional; absent -> nothing symmetric
        frames: {...}          # optional; absent -> every framed VECTOR "rtp"
        display_units: {...}   # optional; absent -> no per-component overrides
        cache_policy: auto     # optional; absent -> constructor default
      - type: MAS File
        title: MAS File
        position: [212.0, 0.0]
    edges:
      - {src: 0, dst: 1, port: file}
      - {src: 2, dst: 3, port: event, src_port: pick_point}  # optional; absent
                                # -> an ordinary data edge (component too)
    groups:
      - {name: MAS Reader, members: [0, 1], collapsed: false, parent: null,
         ports: {inputs: left, outputs: right}}  # optional; absent -> "left"/"right"
    notes:
      - {title: Note, body: "", node: 1, collapsed: false}
      - {title: Note, body: "", group: 0, collapsed: false}
    opacity_functions:    # optional; absent -> none.  The custom opacity
                          # functions the saved Plots reference (``@name``)
      - {name: ramp, points: [[0.0, 0.0], [1.0, 1.0]], interp: linear}
    colormaps:            # optional; absent -> none.  The custom colormaps
                          # the saved COLORMAP parameters reference (``@name``)
      - {name: ember, stops: [[0.0, "#000000"], [1.0, "#ff8000"]], interp: linear}

``nodes`` positions are absolute scene units relative to the
template's own minimum corner (so ``(0, 0)`` is always some member's
position); ``edges`` index into ``nodes`` (``src``/``dst`` are node
indices, not graph ids -- a template has no graph to reference).
``groups`` (always written, empty list when the selection carried no
whole group) records the tree of groups the selection's *whole* groups
formed (:func:`~_pva.base.groups.whole_groups`): each entry's
``members`` are direct node indices, and ``parent`` is ``null`` or the
index of an *earlier* entry in the same list (parents always precede
children, guaranteeing no cycles); a partially-covered group is not
recorded at all -- its nodes stay as free members of the nearest kept
ancestor (or the eventual drop root).  ``notes`` (always written,
required like ``groups``) records every note hosted on a saved node or
a recorded (*whole*) group (SCHEMA, "Notes"): ``node``/``group`` index
into ``nodes``/the ``groups`` list above, exactly one present per
entry.  A note hosted on a partially-covered (dropped) group, or a
free note, is never part of a template.  Dropping a template rebuilds
each recorded note onto its node's/group's fresh id
(``GraphEditingController.add_template``, after the group tree itself
is rebuilt).
"""

from __future__ import annotations

import importlib.resources
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ..utils.typing import PathLike
from .errors import SessionError, ValidationError
from .fileversion import FORMAT_VERSION, check_file_version
from .graph import Graph
from . import custom_colormaps
from .custom_colormaps import CustomColormap
from .groups import whole_groups
from .nodes.abc import INPUT_SIDES, OUTPUT_SIDES, Node
from .nodes.leaves import PlotNode
from .notes import NoteHost
from .opacity_functions import (
    OpacityFunction,
    custom_name,
    fn_to_entry,
    functions_from_document,
    is_custom,
    register_overlay,
    resolve,
)
from .paths import groups_dir
from .registries import NODE_REGISTRY, hidden_types
from .session import (
    INTEGER_TWINS,
    TWIN_INTEGERS,
    ensure_plain,
    legacy_type,
    node_recipe,
    restore_cache_policy,
    restore_display_units,
    restore_exposed,
    restore_frames,
    restore_locks,
    restore_params,
    restore_port_overrides,
    restore_port_sides,
    restore_position,
    restore_symmetric,
)

__all__ = [
    "TEMPLATE_VERSION",
    "TEMPLATE_EXTENSION",
    "TemplateNode",
    "TemplateEdge",
    "TemplateGroup",
    "TemplateNote",
    "Template",
    "template_from_graph",
    "template_to_doc",
    "template_from_doc",
    "save_template",
    "load_template",
    "instantiate_template",
    "TemplateTree",
    "template_node_types",
    "template_offered",
    "scan_template_tree",
    "stock_groups_dir",
    "stock_groups",
    "user_groups",
    "slugify",
    "template_path",
    "rename_template",
    "delete_template",
]

#: The template-file format version
#: (:data:`~_pva.base.fileversion.FORMAT_VERSION`; the app version moves
#: independently), same rule as :data:`~_pva.base.session.CURRENT_VERSION`
#: (SCHEMA, "Session file").
TEMPLATE_VERSION: str = FORMAT_VERSION

#: The template-file extension.
TEMPLATE_EXTENSION: str = ".pyvt"

#: Template-edge index tuple, as handed to
#: ``GraphEditingController._add_batch``: a 5-tuple always (component
#: and src_port are ``None`` for an ordinary data edge).
TemplateEdgeTuple = tuple[int, int, str, str | None, str | None]


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TemplateNode:
    """One template member: type, title, relative position, port
    sides, and optional param/lock/symmetric/frames/display_units/
    cache_policy/exposed overrides.

    ``params`` / ``locks`` / ``symmetric`` / ``cache_policy`` absent
    (``None`` / empty) means "constructor defaults" -- a template need
    not pin every value, only the ones that make it useful (e.g. a
    pre-filled file path).  ``input_side`` / ``output_side`` default to
    the node class's own defaults (``"left"`` / ``"right"``);
    ``port_sides`` holds per-input side overrides (``None`` = none).
    ``exposed`` (SCHEMA § parameter ports) lists the catalog ports this
    template member carries pre-added and the quiet ports it pins
    visible -- empty means "no catalog port exposed"; an edge indexing
    a port not in ``exposed`` (and not a fixed port) fails at drop time
    exactly like a session edge into an unexposed catalog port (strict,
    no migrations).
    """

    type: str
    title: str
    position: tuple[float, float]
    params: dict[str, Any] | None = None
    locks: tuple[str, ...] = ()
    symmetric: tuple[str, ...] = ()
    frames: dict[str, str] | None = None
    display_units: dict[str, list[str | None]] | None = None
    cache_policy: str | None = None
    input_side: str = "left"
    output_side: str = "right"
    exposed: tuple[str, ...] = ()
    port_sides: dict[str, str] | None = None


@dataclass(frozen=True, slots=True)
class TemplateEdge:
    """One template edge, indexing into the owning :class:`Template`'s
    ``nodes`` tuple (not graph ids -- a template has no graph)."""

    src: int
    dst: int
    port: str
    component: str | None = None
    src_port: str | None = None


@dataclass(frozen=True, slots=True)
class TemplateGroup:
    """One recorded group in a template's group tree, indexing
    into the owning :class:`Template`'s ``nodes`` tuple (``members``)
    and its own ``groups`` tuple (``parent`` -- SCHEMA, "Groups":
    nesting).

    ``parent`` is ``None`` at the top level, else the index of an
    *earlier* entry in :attr:`Template.groups` (parents always precede
    children -- guarantees parents-first order and no cycles).
    ``input_side`` / ``output_side`` default to the group class's own
    defaults (``"left"`` / ``"right"``), like :class:`TemplateNode`'s.
    """

    name: str
    members: tuple[int, ...]
    collapsed: bool
    parent: int | None
    input_side: str = "left"
    output_side: str = "right"


@dataclass(frozen=True, slots=True)
class TemplateNote:
    """One recorded note hosted on a saved node or a recorded (*whole*)
    group (SCHEMA, "Notes"): ``host`` is a :data:`~_pva.base.notes.
    NoteHost`-shaped pair, indexing into the owning :class:`Template`'s
    ``nodes`` tuple (``host == ("node", i)``) or its own ``groups``
    tuple (``host == ("group", i)``).

    Only a note hosted on a *selected* (saved) node, or a *whole*
    recorded group, is recorded -- a free note, or one hosted on a
    partially-covered (dropped) group, is never part of a template."""

    title: str
    body: str
    host: NoteHost
    collapsed: bool


@dataclass(frozen=True, slots=True)
class Template:
    """A named, self-contained subgraph snapshot."""

    name: str
    nodes: tuple[TemplateNode, ...]
    edges: tuple[TemplateEdge, ...]
    groups: tuple[TemplateGroup, ...] = ()
    notes: tuple[TemplateNote, ...] = ()
    opacity_functions: tuple[OpacityFunction, ...] = ()
    colormaps: tuple[CustomColormap, ...] = ()


# ---------------------------------------------------------------------------
# Snapshotting a live selection
# ---------------------------------------------------------------------------


def template_from_graph(graph: Graph, member_ids: Iterable[int], name: str) -> Template:
    """Snapshot ``member_ids`` (a live selection) as a :class:`Template`.

    Positions are recorded relative to the members' own minimum corner
    (so the template carries no absolute-scene-position assumption);
    only edges with both endpoints inside ``member_ids`` are kept
    (external wiring is not part of a template).  Every *whole* group
    (:func:`~_pva.base.groups.whole_groups`) inside ``member_ids`` is
    recorded as a :class:`TemplateGroup` (``_snapshot_groups``); a
    partially-covered group is dropped, its own direct members re-homed
    to the nearest kept ancestor (or left free).

    Raises
    ------
    ValidationError
        Empty ``member_ids``, an id not in ``graph``, or a member whose
        ``persistent_state()`` is not ``None`` (a Snapshot or
        Accumulator -- a template is a recipe, not a payload carrier).
    SessionError
        If a member's type is not registered in ``NODE_REGISTRY`` under
        its own class (propagated from ``node_recipe``).
    """
    ids = sorted(set(member_ids))
    if not ids:
        raise ValidationError("a template needs at least one member")
    unknown = [nid for nid in ids if nid not in graph]
    if unknown:
        raise ValidationError(f"unknown member id(s) {unknown}")
    for nid in ids:
        node = graph.node(nid)
        if node.persistent_state() is not None and node.template_state == "refuse":
            raise ValidationError(
                f"node {nid} ({node.title!r}) holds captured state and "
                "cannot be saved in a template"
            )
    index = {nid: i for i, nid in enumerate(ids)}
    min_x = min(graph.node(nid).position[0] for nid in ids)
    min_y = min(graph.node(nid).position[1] for nid in ids)

    nodes: list[TemplateNode] = []
    for nid in ids:
        recipe = node_recipe(graph.node(nid))
        pos_x, pos_y = recipe["position"]
        ports = recipe["ports"]
        nodes.append(
            TemplateNode(
                type=TWIN_INTEGERS.get(recipe["type"], recipe["type"])
                if recipe.get("dtype") == "integer"
                else recipe["type"],
                title=recipe["title"],
                position=(pos_x - min_x, pos_y - min_y),
                params=recipe["params"],
                locks=tuple(recipe.get("locks", ())),
                symmetric=tuple(recipe.get("symmetric", ())),
                frames=recipe.get("frames"),
                display_units=recipe.get("display_units"),
                cache_policy=recipe["cache_policy"],
                input_side=ports["inputs"],
                output_side=ports["outputs"],
                exposed=tuple(recipe.get("exposed", ())),
                port_sides=recipe.get("port_sides"),
            )
        )

    edges: list[TemplateEdge] = []
    for edge in graph.data_edges():
        if edge.src in index and edge.dst in index:
            edges.append(
                TemplateEdge(
                    src=index[edge.src],
                    dst=index[edge.dst],
                    port=edge.port,
                    component=edge.component,
                    src_port=edge.src_port,
                )
            )

    groups, group_index = _snapshot_groups(graph, set(ids), index)
    notes: list[TemplateNote] = []
    for nid in ids:
        note = graph.note_of(("node", nid))
        if note is not None:
            notes.append(
                TemplateNote(
                    title=note.title,
                    body=note.body,
                    host=("node", index[nid]),
                    collapsed=bool(note.collapsed),
                )
            )
    for gid, gi in group_index.items():
        note = graph.note_of(("group", gid))
        if note is not None:
            notes.append(
                TemplateNote(
                    title=note.title,
                    body=note.body,
                    host=("group", gi),
                    collapsed=bool(note.collapsed),
                )
            )
    return Template(
        name=name,
        nodes=tuple(nodes),
        edges=tuple(edges),
        groups=groups,
        notes=tuple(notes),
        opacity_functions=_referenced_opacity_functions(graph, ids),
        colormaps=_referenced_colormaps(graph, ids),
    )


def _referenced_opacity_functions(
    graph: Graph, ids: Iterable[int]
) -> tuple[OpacityFunction, ...]:
    """The custom opacity functions the Plot members among ``ids``
    reference (first-use order); unresolvable names are skipped."""
    out: dict[str, OpacityFunction] = {}
    for nid in ids:
        node = graph.node(nid)
        if not isinstance(node, PlotNode):
            continue
        value = node.params["opacity"].value
        if is_custom(value) and custom_name(value) not in out:
            fn = resolve(custom_name(value))
            if fn is not None:
                out[fn.name] = fn
    return tuple(out.values())


def _referenced_colormaps(
    graph: Graph, ids: Iterable[int]
) -> tuple[CustomColormap, ...]:
    """The custom colormaps the COLORMAP parameters of the members among
    ``ids`` reference (first-use order); unresolvable names are
    skipped."""
    out: dict[str, CustomColormap] = {}
    for value in custom_colormaps.colormap_values(graph.node(nid) for nid in ids):
        if not custom_colormaps.is_custom(value):
            continue
        name = custom_colormaps.custom_name(value)
        if name in out:
            continue
        cmap = custom_colormaps.resolve(name)
        if cmap is not None:
            out[name] = cmap
    return tuple(out.values())


def _snapshot_groups(
    graph: Graph, id_set: set[int], index: dict[int, int]
) -> tuple[tuple[TemplateGroup, ...], dict[int, int]]:
    """The nested :class:`TemplateGroup` tree recorded for a
    :func:`template_from_graph` snapshot, plus the graph gid ->
    template group index map used to record group-hosted notes.

    Only *whole* groups (:func:`~_pva.base.groups.whole_groups`: every
    transitive member inside ``id_set``) are recorded; a partially
    covered group is dropped entirely -- its direct members are not
    re-homed to any surviving descendant, they simply become free
    template nodes owned by the nearest *kept* ancestor of their own
    direct owner (or no group at all, if none of that owner's ancestors
    are kept either).  Kept groups are ordered ``(depth_of_group, id)``
    -- parents always precede children -- so each entry's ``parent``
    (the nearest kept ancestor's own index in this list, else ``None``)
    always names an earlier entry.
    """
    kept = whole_groups(graph, id_set)
    ordered = sorted(kept, key=lambda gid: (graph.depth_of_group(gid), gid))
    group_index = {gid: i for i, gid in enumerate(ordered)}

    def nearest_kept_owner(nid: int) -> int | None:
        owner = graph.group_of(nid)
        if owner is None:
            return None
        if owner.id in kept:
            return owner.id
        for ancestor in graph.ancestors_of_group(owner.id):
            if ancestor in kept:
                return ancestor
        return None

    members_by_group: dict[int, list[int]] = {gid: [] for gid in ordered}
    for nid in sorted(id_set):
        owner_gid = nearest_kept_owner(nid)
        if owner_gid is not None:
            members_by_group[owner_gid].append(index[nid])

    groups: list[TemplateGroup] = []
    for gid in ordered:
        group = graph.group(gid)
        parent_index: int | None = None
        for ancestor in graph.ancestors_of_group(gid):
            if ancestor in kept:
                parent_index = group_index[ancestor]
                break
        groups.append(
            TemplateGroup(
                name=group.name,
                members=tuple(sorted(members_by_group[gid])),
                collapsed=bool(group.collapsed),
                parent=parent_index,
                input_side=group.input_side,
                output_side=group.output_side,
            )
        )
    return tuple(groups), group_index


# ---------------------------------------------------------------------------
# YAML (de)serialization
# ---------------------------------------------------------------------------


def template_to_doc(tmpl: Template) -> dict[str, Any]:
    """``tmpl`` as a plain-data document (key order is canonical)."""
    return {
        "version": TEMPLATE_VERSION,
        "name": tmpl.name,
        "nodes": [_template_node_entry(node) for node in tmpl.nodes],
        "edges": [_template_edge_entry(edge) for edge in tmpl.edges],
        "groups": [_template_group_entry(group) for group in tmpl.groups],
        "notes": [_template_note_entry(note) for note in tmpl.notes],
        "opacity_functions": [fn_to_entry(fn) for fn in tmpl.opacity_functions],
        "colormaps": [custom_colormaps.cmap_to_entry(c) for c in tmpl.colormaps],
    }


def _template_node_entry(node: TemplateNode) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "type": INTEGER_TWINS.get(node.type, node.type),
        "title": node.title,
        "position": [float(node.position[0]), float(node.position[1])],
        "ports": {"inputs": node.input_side, "outputs": node.output_side},
    }
    if node.port_sides:
        entry["port_sides"] = dict(node.port_sides)
    if node.type in INTEGER_TWINS:
        entry["dtype"] = "integer"
    if node.exposed:
        entry["exposed"] = list(node.exposed)
    if node.params is not None:
        entry["params"] = node.params
    if node.locks:
        entry["locks"] = list(node.locks)
    if node.symmetric:
        entry["symmetric"] = list(node.symmetric)
    if node.frames:
        entry["frames"] = node.frames
    if node.display_units:
        entry["display_units"] = node.display_units
    if node.cache_policy is not None:
        entry["cache_policy"] = node.cache_policy
    return entry


def _template_edge_entry(edge: TemplateEdge) -> dict[str, Any]:
    entry: dict[str, Any] = {"src": edge.src, "dst": edge.dst, "port": edge.port}
    if edge.component is not None:
        entry["component"] = edge.component
    if edge.src_port is not None:
        entry["src_port"] = edge.src_port
    return entry


def _template_group_entry(group: TemplateGroup) -> dict[str, Any]:
    return {
        "name": group.name,
        "members": list(group.members),
        "collapsed": bool(group.collapsed),
        "parent": group.parent,
        "ports": {"inputs": group.input_side, "outputs": group.output_side},
    }


def _template_note_entry(note: TemplateNote) -> dict[str, Any]:
    kind, index = note.host
    return {
        "title": note.title,
        "body": note.body,
        kind: index,
        "collapsed": bool(note.collapsed),
    }


def template_from_doc(doc: Any, source: str = "<template>") -> Template:
    """Validate and parse a template document.

    Raises
    ------
    SessionError
        On any structural problem -- a non-mapping top level, a version
        whose ``(major, minor)`` does not match :data:`TEMPLATE_VERSION`'s,
        a malformed node or edge entry, or an edge index out of range.
    """
    if not isinstance(doc, dict):
        raise SessionError(f"{source}: top level must be a mapping")
    check_file_version(doc.get("version"), source, "template")
    name = doc.get("name")
    if not isinstance(name, str) or not name:
        raise SessionError(f"{source}: 'name' must be a non-empty string")
    nodes_doc = doc.get("nodes")
    if not isinstance(nodes_doc, list) or not nodes_doc:
        raise SessionError(f"{source}: 'nodes' must be a non-empty list")
    nodes = [
        _checked_template_node(entry, i, source) for i, entry in enumerate(nodes_doc)
    ]
    edges_doc = doc.get("edges", [])
    if not isinstance(edges_doc, list):
        raise SessionError(f"{source}: 'edges' must be a list")
    edges = [
        _checked_template_edge(entry, i, len(nodes), source)
        for i, entry in enumerate(edges_doc)
    ]
    groups_doc = doc.get("groups")
    if not isinstance(groups_doc, list):
        raise SessionError(f"{source}: 'groups' must be a list (required)")
    groups = _checked_template_groups(groups_doc, len(nodes), source)
    notes_doc = doc.get("notes")
    if not isinstance(notes_doc, list):
        raise SessionError(f"{source}: 'notes' must be a list (required)")
    notes = tuple(
        _checked_template_note(entry, i, len(nodes), len(groups), source)
        for i, entry in enumerate(notes_doc)
    )
    functions = tuple(
        functions_from_document(doc.get("opacity_functions"), source)
    )
    colormaps = tuple(
        custom_colormaps.colormaps_from_document(doc.get("colormaps"), source)
    )
    return Template(
        name=name,
        nodes=tuple(nodes),
        edges=tuple(edges),
        groups=groups,
        notes=notes,
        opacity_functions=functions,
        colormaps=colormaps,
    )


def _checked_template_node(entry: Any, index: int, source: str) -> TemplateNode:
    if not isinstance(entry, dict):
        raise SessionError(f"{source}: node[{index}] must be a mapping")
    for key in ("type", "title", "position"):
        if key not in entry:
            raise SessionError(f"{source}: node[{index}] missing key {key!r}")
    type_name = entry["type"]
    if not isinstance(type_name, str):
        raise SessionError(f"{source}: node[{index}] 'type' must be a string")
    if entry.get("dtype") == "integer":
        type_name = TWIN_INTEGERS.get(type_name, type_name)
    title = entry["title"]
    if not isinstance(title, str):
        raise SessionError(f"{source}: node[{index}] 'title' must be a string")
    position = entry["position"]
    if (
        not isinstance(position, list)
        or len(position) != 2
        or not all(isinstance(value, (int, float)) for value in position)
    ):
        raise SessionError(
            f"{source}: node[{index}] 'position' must be a 2-list of "
            f"numbers; got {position!r}"
        )
    params = entry.get("params")
    if params is not None and not isinstance(params, dict):
        raise SessionError(f"{source}: node[{index}] 'params' must be a mapping")
    type_name, params = legacy_type(type_name, params)
    locks = entry.get("locks", [])
    if not isinstance(locks, list) or not all(isinstance(name, str) for name in locks):
        raise SessionError(f"{source}: node[{index}] 'locks' must be a list of strings")
    symmetric = entry.get("symmetric", [])
    if not isinstance(symmetric, list) or not all(
        isinstance(name, str) for name in symmetric
    ):
        raise SessionError(
            f"{source}: node[{index}] 'symmetric' must be a list of strings"
        )
    frames = entry.get("frames")
    if frames is not None and not isinstance(frames, dict):
        raise SessionError(f"{source}: node[{index}] 'frames' must be a mapping")
    display_units = entry.get("display_units")
    if display_units is not None and not isinstance(display_units, dict):
        raise SessionError(
            f"{source}: node[{index}] 'display_units' must be a mapping"
        )
    exposed = entry.get("exposed", [])
    if not isinstance(exposed, list) or not all(
        isinstance(name, str) for name in exposed
    ):
        raise SessionError(
            f"{source}: node[{index}] 'exposed' must be a list of strings"
        )
    cache_policy = entry.get("cache_policy")
    if cache_policy is not None and not isinstance(cache_policy, str):
        raise SessionError(f"{source}: node[{index}] 'cache_policy' must be a string")
    port_sides = entry.get("port_sides")
    if port_sides is not None and (
        not isinstance(port_sides, dict)
        or not all(
            isinstance(name, str) and isinstance(side, str)
            for name, side in port_sides.items()
        )
    ):
        raise SessionError(
            f"{source}: node[{index}] 'port_sides' must be a mapping of "
            "input name to side"
        )
    input_side, output_side = _checked_template_ports(entry, f"node[{index}]", source)
    return TemplateNode(
        type=type_name,
        title=title,
        position=(float(position[0]), float(position[1])),
        params=params,
        locks=tuple(locks),
        symmetric=tuple(symmetric),
        frames=frames,
        display_units=display_units,
        cache_policy=cache_policy,
        input_side=input_side,
        output_side=output_side,
        exposed=tuple(exposed),
        port_sides=port_sides or None,
    )


def _checked_template_ports(
    entry: dict[str, Any], label: str, source: str
) -> tuple[str, str]:
    """Validate ``entry``'s optional ``ports`` key, defaulting to
    ``("left", "right")`` when absent (like ``locks``/``cache_policy``,
    missing means "constructor defaults") -- shared by node and group
    entries; ``label`` names the entry in a raised error (e.g.
    ``"node[0]"``, ``"group[0]"``)."""
    ports = entry.get("ports")
    if ports is None:
        return "left", "right"
    if (
        not isinstance(ports, dict)
        or set(ports) != {"inputs", "outputs"}
        or not isinstance(ports["inputs"], str)
        or not isinstance(ports["outputs"], str)
        or ports["inputs"] not in INPUT_SIDES
        or ports["outputs"] not in OUTPUT_SIDES
    ):
        raise SessionError(
            f"{source}: {label} 'ports' must be a mapping "
            f"{{'inputs': <side>, 'outputs': <side>}} with sides in "
            f"{INPUT_SIDES}; got {ports!r}"
        )
    return ports["inputs"], ports["outputs"]


def _checked_template_edge(
    entry: Any, index: int, n_nodes: int, source: str
) -> TemplateEdge:
    if not isinstance(entry, dict) or not all(
        key in entry for key in ("src", "dst", "port")
    ):
        raise SessionError(
            f"{source}: edge entry must be a mapping with 'src', 'dst', "
            f"'port'; got {entry!r}"
        )
    src, dst, port = entry["src"], entry["dst"], entry["port"]
    for label, value in (("src", src), ("dst", dst)):
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not (0 <= value < n_nodes)
        ):
            raise SessionError(
                f"{source}: edge {label!r} index {value!r} out of range "
                f"(0..{n_nodes - 1})"
            )
    if not isinstance(port, str):
        raise SessionError(f"{source}: edge 'port' must be a string")
    component = entry.get("component")
    if component is not None and not isinstance(component, str):
        raise SessionError(f"{source}: edge[{index}] 'component' must be a string")
    src_port = entry.get("src_port")
    if src_port is not None and not isinstance(src_port, str):
        raise SessionError(f"{source}: edge[{index}] 'src_port' must be a string")
    return TemplateEdge(
        src=src, dst=dst, port=port, component=component, src_port=src_port
    )


_TEMPLATE_GROUP_KEYS: frozenset[str] = frozenset(
    {"name", "members", "collapsed", "parent"}
)


def _checked_template_groups(
    groups_doc: list[Any], n_nodes: int, source: str
) -> tuple[TemplateGroup, ...]:
    """Validate and parse the whole ``groups`` list: each entry's
    own shape, disjoint ``members`` across entries, and every entry's
    ``parent`` naming an earlier index (parents-first order, no
    cycles) -- then a second pass refusing any entry left with neither
    members nor a child (a group must have one or the other)."""
    seen_members: set[int] = set()
    groups: list[TemplateGroup] = []
    for i, entry in enumerate(groups_doc):
        group, members = _checked_template_group(entry, i, n_nodes, source)
        overlap = seen_members & members
        if overlap:
            raise SessionError(
                f"{source}: group[{i}] member(s) {sorted(overlap)} already "
                "belong to another group"
            )
        seen_members |= members
        groups.append(group)
    has_child = [False] * len(groups)
    for group in groups:
        if group.parent is not None:
            has_child[group.parent] = True
    for i, group in enumerate(groups):
        if not group.members and not has_child[i]:
            raise SessionError(f"{source}: group[{i}] has no members and no children")
    return tuple(groups)


def _checked_template_group(
    entry: Any, index: int, n_nodes: int, source: str
) -> tuple[TemplateGroup, set[int]]:
    if not isinstance(entry, dict):
        raise SessionError(f"{source}: group[{index}] must be a mapping")
    allowed_keys = _TEMPLATE_GROUP_KEYS | {"ports"}
    if not (_TEMPLATE_GROUP_KEYS <= set(entry) <= allowed_keys):
        raise SessionError(
            f"{source}: group[{index}] must have exactly the keys "
            f"{sorted(_TEMPLATE_GROUP_KEYS)} (optionally 'ports'); "
            f"got {sorted(entry)}"
        )
    name = entry["name"]
    if not isinstance(name, str) or not name:
        raise SessionError(
            f"{source}: group[{index}] 'name' must be a non-empty string"
        )
    members_doc = entry["members"]
    if not isinstance(members_doc, list) or not all(
        isinstance(m, int) and not isinstance(m, bool) for m in members_doc
    ):
        raise SessionError(
            f"{source}: group[{index}] 'members' must be a list of node "
            f"indices; got {members_doc!r}"
        )
    out_of_range = [m for m in members_doc if not (0 <= m < n_nodes)]
    if out_of_range:
        raise SessionError(
            f"{source}: group[{index}] member index {out_of_range[0]} out "
            f"of range (0..{n_nodes - 1})"
        )
    collapsed = entry["collapsed"]
    if not isinstance(collapsed, bool):
        raise SessionError(f"{source}: group[{index}] 'collapsed' must be a bool")
    parent = entry["parent"]
    if parent is not None and (
        isinstance(parent, bool)
        or not isinstance(parent, int)
        or not (0 <= parent < index)
    ):
        raise SessionError(
            f"{source}: group[{index}] 'parent' must be null or an "
            f"integer < {index}; got {parent!r}"
        )
    input_side, output_side = _checked_template_ports(entry, f"group[{index}]", source)
    members = tuple(sorted(members_doc))
    return (
        TemplateGroup(
            name=name,
            members=members,
            collapsed=collapsed,
            parent=parent,
            input_side=input_side,
            output_side=output_side,
        ),
        set(members),
    )


#: The keys every template note entry must carry regardless of host
#: kind (SCHEMA, "Notes"); exactly one of ``node``/``group`` additionally
#: applies -- see :func:`_checked_template_note`.
_TEMPLATE_NOTE_COMMON_KEYS: frozenset[str] = frozenset({"title", "body", "collapsed"})


def _checked_template_note(
    entry: Any, index: int, n_nodes: int, n_groups: int, source: str
) -> TemplateNote:
    """Validate one ``notes[index]`` entry (SCHEMA, "Notes"): the
    common keys plus exactly one of ``node``/``group``, range-checked
    against ``n_nodes``/``n_groups`` respectively (the same shape as
    :func:`_checked_template_group`)."""
    if not isinstance(entry, dict):
        raise SessionError(f"{source}: note[{index}] must be a mapping")
    valid_shapes = (
        _TEMPLATE_NOTE_COMMON_KEYS | {"node"},
        _TEMPLATE_NOTE_COMMON_KEYS | {"group"},
    )
    if set(entry) not in valid_shapes:
        raise SessionError(
            f"{source}: note[{index}] must have exactly the keys "
            f"{sorted(_TEMPLATE_NOTE_COMMON_KEYS)} plus one of 'node'/'group'; "
            f"got {sorted(entry)}"
        )
    title = entry["title"]
    if not isinstance(title, str):
        raise SessionError(f"{source}: note[{index}] 'title' must be a string")
    body = entry["body"]
    if not isinstance(body, str):
        raise SessionError(f"{source}: note[{index}] 'body' must be a string")
    shape = "node" if "node" in entry else "group"
    host_index = entry[shape]
    limit = n_nodes if shape == "node" else n_groups
    if (
        isinstance(host_index, bool)
        or not isinstance(host_index, int)
        or not (0 <= host_index < limit)
    ):
        raise SessionError(
            f"{source}: note[{index}] {shape!r} index {host_index!r} out of "
            f"range (0..{limit - 1})"
        )
    collapsed = entry["collapsed"]
    if not isinstance(collapsed, bool):
        raise SessionError(f"{source}: note[{index}] 'collapsed' must be a bool")
    return TemplateNote(
        title=title,
        body=body,
        host=(shape, host_index),
        collapsed=collapsed,
    )


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------


def save_template(tmpl: Template, directory: PathLike) -> Path:
    """Write ``tmpl`` as ``<directory>/<slug(tmpl.name)>.pyvt``.

    Returns
    -------
    pathlib.Path
        The file written.

    Raises
    ------
    SessionError
        On non-plain data (should not happen for a well-formed
        :class:`Template`) or a write failure.
    """
    target = template_path(directory, tmpl.name)
    doc = template_to_doc(tmpl)
    ensure_plain(doc, "template document")
    text = yaml.safe_dump(
        doc, sort_keys=False, default_flow_style=False, allow_unicode=True
    )
    try:
        target.write_text(text, encoding="utf-8")
    except OSError as exc:
        raise SessionError(f"cannot write template file {target}: {exc}") from exc
    return target


def load_template(path: PathLike) -> Template:
    """Read and validate a ``.pyvt`` file.

    Raises
    ------
    SessionError
        On an unreadable, malformed, or wrong-version file.
    """
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise SessionError(f"cannot read template file {source}: {exc}") from exc
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise SessionError(f"template file {source} is not valid YAML: {exc}") from exc
    return template_from_doc(doc, str(source))


# ---------------------------------------------------------------------------
# Instantiation
# ---------------------------------------------------------------------------


def instantiate_template(
    tmpl: Template,
) -> tuple[list[Node], list[TemplateEdgeTuple], tuple[TemplateGroup, ...]]:
    """Build fresh, unadded nodes and index-based edges from ``tmpl``.

    Each node's ``position`` is set to its template-relative offset
    (still relative -- ``GraphEditingController._add_batch`` adds the
    drop anchor); port sides and param/lock/cache_policy/exposed
    overrides are applied where the template carries them, else the
    constructor defaults stand -- catalog ports are exposed *before*
    this function returns, so an edge indexing one (SCHEMA § parameter
    ports) connects successfully once ``_add_batch`` wires it.
    ``tmpl.groups`` is passed through unchanged -- rebuilding the group
    tree over the newly added node ids is the caller's job
    (``GraphEditingController.add_template``).

    Returns
    -------
    (nodes, edges, groups)
        ``nodes`` in ``tmpl.nodes`` order; ``edges`` as 5-tuples
        ``(src_idx, dst_idx, port, component, src_port)`` indexing into
        ``nodes``, ready for ``_add_batch``; ``groups`` is ``tmpl.groups``
        verbatim.

    Raises
    ------
    SessionError
        If a member's type is not registered in ``NODE_REGISTRY``, or
        a saved param/lock could not be restored.
    """
    register_overlay(tmpl.opacity_functions)
    custom_colormaps.register_overlay(tmpl.colormaps)
    nodes: list[Node] = []
    for i, tnode in enumerate(tmpl.nodes):
        if tnode.type not in NODE_REGISTRY:
            raise SessionError(
                f"template {tmpl.name!r}: unknown node type {tnode.type!r}"
            )
        cls = NODE_REGISTRY.get(tnode.type).cls
        node = cls(tnode.title)
        restore_position(node, list(tnode.position), i)
        restore_port_sides(
            node, {"inputs": tnode.input_side, "outputs": tnode.output_side}, i
        )
        if tnode.cache_policy is not None:
            restore_cache_policy(node, tnode.cache_policy, i)
        if tnode.params is not None:
            restore_params(node, tnode.params, i)
        restore_locks(node, list(tnode.locks) or None, i)
        restore_symmetric(node, list(tnode.symmetric) or None, i)
        restore_frames(node, tnode.frames, i)
        restore_display_units(node, tnode.display_units, i)
        restore_exposed(node, list(tnode.exposed) or None, i)
        restore_port_overrides(node, tnode.port_sides, i)
        nodes.append(node)
    edges: list[TemplateEdgeTuple] = [
        (edge.src, edge.dst, edge.port, edge.component, edge.src_port)
        for edge in tmpl.edges
    ]
    return nodes, edges, tmpl.groups


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TemplateTree:
    """A nested tree of discovered templates -- ``.pyvt`` groups or
    ``.pyv`` project templates -- one level of a Stock ▸ / Saved ▸
    submenu (module docstring; :mod:`~_pva.base.project_templates`
    reuses this same dataclass for project templates).

    Parameters
    ----------
    folders : tuple of (str, TemplateTree)
        Subfolders (submenus), folder-name-sorted.
    entries : tuple of (str, pathlib.Path)
        Templates at this level, keyed by their own inner
        :attr:`Template.name` (not the filename), template-name-sorted.
    """

    folders: tuple[tuple[str, TemplateTree], ...] = ()
    entries: tuple[tuple[str, Path], ...] = ()

    @property
    def is_empty(self) -> bool:
        """True if this tree holds no entries anywhere below it (an
        all-empty chain of subfolders counts as empty, too)."""
        if self.entries:
            return False
        return all(subtree.is_empty for _, subtree in self.folders)

    def flat(self) -> dict[str, Path]:
        """A flat ``{label: path}`` mapping (:meth:`iter_paths`,
        collected); a later duplicate label overwrites an earlier one,
        same as any ``dict`` build."""
        return dict(self.iter_paths())

    def iter_paths(self) -> Iterator[tuple[str, Path]]:
        """Yield every ``(label, path)`` pair, depth-first: each
        subfolder's own entries (label-prefixed with the folder name),
        then this level's entries -- the same order :func:`~_pva.
        views.menus._fill_template_menu` renders the menu tree in.  A
        label is ``" / "``-joined ancestor folder names then the
        template's own name (e.g. ``"Readers / MAS Reader"``)."""
        for name, subtree in self.folders:
            for label, path in subtree.iter_paths():
                yield f"{name} / {label}", path
        yield from self.entries


def template_node_types(path: PathLike) -> tuple[str, ...]:
    """The node type of every node in a ``.pyvt`` or ``.pyv`` file.

    Raises
    ------
    SessionError
        On an unreadable or malformed file.
    """
    source = Path(path)
    try:
        doc = yaml.safe_load(source.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise SessionError(f"cannot read template file {source}: {exc}") from exc
    nodes = doc.get("nodes") if isinstance(doc, dict) else None
    if not isinstance(nodes, list):
        raise SessionError(f"template file {source} has no node list")
    return tuple(
        str(node["type"]) for node in nodes if isinstance(node, dict) and "type" in node
    )


def template_offered(path: PathLike) -> bool:
    """Whether no node in the file belongs to a disabled feature."""
    return not hidden_types(template_node_types(path))


def scan_template_tree(root: PathLike, *, offered_only: bool = False) -> TemplateTree:
    """Recursively scan ``root`` into a :class:`TemplateTree`.

    Hidden names (a leading ``.``) and ``__pycache__`` are skipped;
    only ``.pyvt`` files become entries (each loaded to read its inner
    ``name`` -- a malformed file raises :class:`SessionError` exactly
    as :func:`load_template` does elsewhere).  A missing ``root``
    returns an empty tree (never an error -- nothing has been saved/
    shipped there yet).  With ``offered_only``, a file using a node
    type of a disabled feature is left out (:func:`template_offered`),
    and so is a folder left with no entries anywhere below it.
    """
    directory = Path(root)
    if not directory.is_dir():
        return TemplateTree()
    folders: list[tuple[str, TemplateTree]] = []
    entries: list[tuple[str, Path]] = []
    for entry in directory.iterdir():
        if entry.name.startswith(".") or entry.name == "__pycache__":
            continue
        if entry.is_dir():
            subtree = scan_template_tree(entry, offered_only=offered_only)
            if offered_only and subtree.is_empty:
                continue
            folders.append((entry.name, subtree))
        elif entry.suffix == TEMPLATE_EXTENSION:
            if offered_only and not template_offered(entry):
                continue
            entries.append((load_template(entry).name, entry))
    folders.sort(key=lambda item: item[0])
    entries.sort(key=lambda item: item[0])
    return TemplateTree(folders=tuple(folders), entries=tuple(entries))


def stock_groups_dir() -> Path:
    """The directory the stock groups ship in
    (``_pva/base/stock_groups/``), located via :mod:`importlib.
    resources` so a packaged build finds it the same way; an app run
    from source resolves it as a plain directory.  The directory may
    not exist."""
    return Path(str(importlib.resources.files("_pva.base") / "stock_groups"))


def stock_groups() -> TemplateTree:
    """Stock groups shipped under ``_pva/base/stock_groups/``,
    as a nested :class:`TemplateTree`.

    Located through :func:`stock_groups_dir`.  Groups using a node type
    of a disabled feature are left out.
    """
    return scan_template_tree(stock_groups_dir(), offered_only=True)


def user_groups(directory: PathLike | None = None) -> TemplateTree:
    """User-saved groups under ``directory`` (default
    :func:`~_pva.base.paths.groups_dir`), as a nested
    :class:`TemplateTree` -- a subfolder becomes a Saved ▸ submenu.

    A missing directory returns an empty tree (never an error --
    nothing has been saved yet).
    """
    root = Path(directory) if directory is not None else groups_dir()
    return scan_template_tree(root)


# ---------------------------------------------------------------------------
# Naming
# ---------------------------------------------------------------------------

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(name: str) -> str:
    """A filesystem-safe slug for ``name`` (lowercase, non-alphanumeric
    runs collapsed to a single ``-``, no leading/trailing ``-``).

    A name that slugifies to nothing (e.g. all punctuation) falls back
    to ``"template"``.
    """
    slug = _SLUG_RE.sub("-", name.strip().lower()).strip("-")
    return slug or "template"


def template_path(directory: PathLike, name: str) -> Path:
    """Where a template called ``name`` lives under ``directory``:
    ``<directory>/<slugify(name)>.pyvt``.  Several display names share
    one slug (case, spacing, punctuation), so a save prompt checks this
    path for an existing file before :func:`save_template` overwrites
    it."""
    return Path(directory) / f"{slugify(name)}{TEMPLATE_EXTENSION}"


# ---------------------------------------------------------------------------
# Editing (the Settings window's Groups tab: rename / delete)
# ---------------------------------------------------------------------------


def _resolve_inside(
    path: PathLike, directory: PathLike | None = None
) -> tuple[Path, Path]:
    """Resolve ``path`` and ``directory`` (default :func:`~_pva.base.
    paths.groups_dir`), refusing a ``path`` outside ``directory`` --
    the guard :func:`rename_template` / :func:`delete_template` share so
    a stock group (shipped under ``base/stock_groups/``, never under
    the user's groups directory) can never be renamed or deleted.

    Returns
    -------
    (pathlib.Path, pathlib.Path)
        The resolved ``(path, directory)`` pair.

    Raises
    ------
    ValidationError
        If ``path`` does not resolve inside ``directory``.
    """
    root = (Path(directory) if directory is not None else groups_dir()).resolve()
    target = Path(path).resolve()
    if target != root and root not in target.parents:
        raise ValidationError(f"{target} is outside the groups directory {root}")
    return target, root


def rename_template(
    path: PathLike, new_name: str, directory: PathLike | None = None
) -> Path:
    """Rename a user template in place: rewrite its inner ``name`` and
    move the file to ``<slugify(new_name)>.pyvt`` -- **in its own
    folder** (a nested template stays nested; only its filename
    changes).

    A rename whose new slug matches the current file's rewrites in
    place (no move); a blank ``new_name`` (after stripping), or one
    whose slug collides with a *different* existing file in the same
    folder, is refused with neither file touched.

    Parameters
    ----------
    path : path-like
        The template file to rename.
    new_name : str
        The new display name.
    directory : path-like, optional
        Override :func:`~_pva.base.paths.groups_dir` (used by tests).

    Returns
    -------
    pathlib.Path
        The (possibly new) file path.

    Raises
    ------
    ValidationError
        On a blank name, a slug collision with a different file, or a
        ``path`` outside ``directory``.
    SessionError
        If ``path`` cannot be read/parsed, or the file cannot be
        written/removed.
    """
    target, _root = _resolve_inside(path, directory)
    stripped = new_name.strip()
    if not stripped:
        raise ValidationError("a template name cannot be blank")
    tmpl = load_template(target)
    new_path = template_path(target.parent, stripped)
    if new_path != target and new_path.exists():
        raise ValidationError(
            f"a template named {stripped!r} already exists ({new_path})"
        )
    renamed = Template(
        name=stripped,
        nodes=tmpl.nodes,
        edges=tmpl.edges,
        groups=tmpl.groups,
        notes=tmpl.notes,
    )
    doc = template_to_doc(renamed)
    ensure_plain(doc, "template document")
    text = yaml.safe_dump(
        doc, sort_keys=False, default_flow_style=False, allow_unicode=True
    )
    try:
        new_path.write_text(text, encoding="utf-8")
    except OSError as exc:
        raise SessionError(f"cannot write template file {new_path}: {exc}") from exc
    if new_path != target:
        try:
            target.unlink()
        except OSError as exc:
            raise SessionError(
                f"cannot remove old template file {target}: {exc}"
            ) from exc
    return new_path


def delete_template(path: PathLike, directory: PathLike | None = None) -> None:
    """Delete a user template file.

    Parameters
    ----------
    path : path-like
        The template file to delete.
    directory : path-like, optional
        Override :func:`~_pva.base.paths.groups_dir` (used by tests).

    Raises
    ------
    ValidationError
        If ``path`` is outside ``directory``.
    SessionError
        If ``path`` does not exist or cannot be removed.
    """
    target, _root = _resolve_inside(path, directory)
    try:
        target.unlink()
    except OSError as exc:
        raise SessionError(f"cannot delete template file {target}: {exc}") from exc

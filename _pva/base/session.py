"""Session save/load: the ``.pyv`` YAML on-disk form of Rule 7.

A session is one YAML document (SCHEMA, "Session file"), read and written
exclusively through :func:`load_session` / :func:`save_session` using the
yaml *safe* API.  Content is restricted to plain scalars, lists, and maps
-- no anchors, no custom tags -- so files stay portable, diffable, and
hand-editable.

Document structure (top-level key order is canonical)::

    version: 0.1.0
    nodes:            # sorted by id
      - id: 3
        type: File            # registered type name
        title: input file
        position: [10.0, 20.0]
        ports: {inputs: left, outputs: right}  # port placement (optional;
                               # missing -> node-class defaults, "left"/
                               # "right"; SCHEMA "Node representation")
        exposed: [lps]         # catalog ports added via the pane's ⊕ (SCHEMA
                               # § parameter ports); optional, omitted
                               # when nothing is exposed -- strict: an unknown
                               # or wrong-type entry is a SessionError, never
                               # silently dropped or migrated
        params: {...}         # declared values + sparse passthrough; optional --
                               # a missing key (or a missing entry within it)
                               # means "constructor default"; a user-blanked
                               # parameter whose default is non-blank is saved
                               # as an explicit null (unit-bearing:
                               # {value: null, unit: <u>})
        locks: [window]       # RANGE/INTRANGE params with the width lock on
                               # (key omitted when no parameter is locked)
        symmetric: [clim]     # RANGE/INTRANGE params "symmetric about zero"
                               # (key omitted when none are; mutually
                               # exclusive with locks, per parameter)
        cache_policy: auto    # optional; missing -> constructor default ("auto")
        state: <file>.npz     # only for a node whose persistent_state()
                               # is non-None (Snapshot, Accumulator, ...)
    edges:            # graph (insertion / wiring) order
      - {src: 3, dst: 7, port: r}
      - {src: 9, dst: 7, port: scene}             # a data edge
      - {src: 9, dst: 12, port: x, src_port: pick_point}  # an event edge
    groups:           # sorted by id (SCHEMA, "Groups"); nestable via parent
      - {id: 0, name: MAS Reader, members: [3, 7], collapsed: true, parent: null,
         ports: {inputs: left, outputs: right}}  # the card's own boundary-
                               # port placement (optional; missing -> "left"/
                               # "right")
    notes:            # sorted by id (SCHEMA, "Notes"); required, even when empty
      - {id: 0, title: Note, body: "", position: [40.0, 20.0], collapsed: false}
      - {id: 1, title: Note, body: "", node: 3, collapsed: false}
      - {id: 2, title: Note, body: "", group: 0, collapsed: false}
    macros:           # sorted by id (SCHEMA, "Macros"); optional on read --
                       # missing -> []; the writer always emits it
      - {id: 0, node: 3, param: opacity, action: increment, keys: Shift+Up,
         amount: 0.1, component: null}
    animations:       # sorted by id (SCHEMA, "Animations"); optional on
                       # read -- missing -> []; the writer always emits it
      - {id: 0, name: orbit, plotter: null, combine: nested,
         drivers: [{node: 3, param: opacity, component: null, mode: range,
                   start: 0.0, stop: 1.0, steps: 5, values: []}],
         width: 1280, height: 720, fps: 30, codec: libx264, crf: 18,
         pix_fmt: yuv420p, extra_args: "", output: "", keep_frames: false,
         camera: null}   # camera is null or {position, focal, up,
                          # view_angle, parallel} (base/plot3d.py's
                          # CameraPose.pose_to_entry shape)
    camera: ...       # active Camera node id or null
    plotter: ...      # the main Plotter node id or null

Payloads, actors, and derived state are never stored -- with one
deliberate exception, the generic node-state sidecar
(:meth:`~_pva.base.nodes.abc.Node.persistent_state`): a Snapshot
*is* its captured payload and an Accumulator *is* its entry list, and
either is saved to an ``.npz`` sidecar in a ``<session>.data/``
directory next to the ``.pyv`` file and referenced relatively (the
session and its sidecars move as a bundle).  Node ids are preserved
verbatim across save/load.  The saved ``version`` is the application
version (:data:`_pva.__version__`) that wrote the file; a file loads iff
its ``(major, minor)`` matches the running application's -- pre-release,
there is no session migration machinery, ever: any other version --
older or newer, or an old integer-versioned file -- is refused with a
clear message (:func:`~_pva.base.fileversion.check_file_version`);
rebuild the graph and save again.  Loaded nodes start dirty (fresh nodes
are dirty by construction): re-evaluating the graph per Rule 7 is the
caller's job.

The round-trip contract is byte-stability: save -> load -> save produces
an identical file (canonical ordering throughout; params in declaration
order via :meth:`ParameterSet.freeze`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from ..utils.typing import PathLike
from .animation import animation_entry, animation_from_entry, checked_animation_entry
from .errors import SessionError, ValidationError
from .fileversion import APP_VERSION, check_file_version
from .graph import DataEdge, Graph
from .groups import Group
from .macros import Macro
from .notes import Note
from .nodes.abc import INPUT_SIDES, OUTPUT_SIDES, Node
from .nodes.snapshot import load_payload, save_payload
from .params import ParameterSet, ParamKind
from .registries import NODE_REGISTRY

__all__ = [
    "CURRENT_VERSION",
    "EXTENSION",
    "save_session",
    "load_session",
    "graph_from_document",
    "session_document",
    "session_fingerprint",
    "node_recipe",
    "restore_params",
    "restore_locks",
    "restore_symmetric",
    "restore_position",
    "restore_port_sides",
    "restore_cache_policy",
    "checked_port_sides",
    "ensure_plain",
]

#: The session-file structure version written by :func:`save_session`:
#: the running application version (:data:`~_pva.base.fileversion.
#: APP_VERSION`).  A file loads iff its ``(major, minor)`` matches --
#: pre-release, there is no migration machinery, ever (see
#: ``_check_version``); any other version, older or newer, is refused.
CURRENT_VERSION: str = APP_VERSION

#: The session-file extension (SCHEMA, "Session file").
EXTENSION: str = ".pyv"

#: The keys every node entry must carry.  ``params`` and ``cache_policy``
#: are written by the saver but optional on read -- a hand-written or
#: minimal-params entry omits either (or both) to mean "constructor
#: default" (:func:`_restore_node`).
_NODE_KEYS: tuple[str, ...] = (
    "id",
    "type",
    "title",
    "position",
)

#: The keys every group entry must carry (``parent`` last: v6).
_GROUP_KEYS: tuple[str, ...] = ("id", "name", "members", "collapsed", "parent")

#: The keys every note entry must carry, regardless of shape (SCHEMA,
#: "Notes"); exactly one of ``position`` / ``node`` / ``group``
#: additionally applies -- see :func:`_checked_note_entry`.
_NOTE_KEYS: tuple[str, ...] = ("id", "title", "body", "collapsed")

#: The keys every macro entry carries, always (SCHEMA, "Macros") --
#: ``amount``/``component`` are null where the action carries none.
#: Optional on read (an absent top-level ``macros`` key restores to an
#: empty list -- macros were added without a session version bump).
_MACRO_KEYS: tuple[str, ...] = (
    "id",
    "node",
    "param",
    "action",
    "keys",
    "amount",
    "component",
)


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------


def session_document(
    graph: Graph,
    target: Path | None = None,
    *,
    states: dict[int, Any] | None = None,
) -> dict[str, Any]:
    """Build the plain-data session document for ``graph`` -- the exact
    shape :func:`save_session` writes -- without touching disk beyond
    any persistent-state sidecar ``target`` implies.

    Parameters
    ----------
    graph : Graph
        The graph to serialize.  Every node's type must be registered in
        ``NODE_REGISTRY`` under its ``type_name`` (Rule 7: the file must
        be reloadable).  ``graph.active_camera_id`` is saved
        as the top-level ``camera`` key, beside ``main_plotter_id`` /
        ``plotter``.
    target : pathlib.Path, optional
        The eventual session file path, threaded through to
        :func:`_node_entry` for its persistent-state sidecar.  ``None``
        (:func:`session_fingerprint`'s use) skips every sidecar write
        and omits the ``state`` key entirely -- pass the real target
        when the document is going to be written as a session.
    states : dict of int to object, optional
        In-memory ``{node.id: node.persistent_state()}`` (a Snapshot's
        captured payload, an Accumulator's entries, ...), held by
        reference -- :class:`~_pva.controllers.history.
        HistoryController`'s own use.  When given, each node in
        ``states`` gets an ``"_state"`` entry (:func:`_node_entry`)
        alongside (or instead of, when ``target`` is ``None``) the
        on-disk ``"state"`` sidecar key, and the whole-document
        :func:`ensure_plain` check is skipped -- a captured payload is
        not plain data, and only :func:`save_session` needs that
        guarantee.

    Returns
    -------
    dict
        The plain-data document (canonical key order).

    Raises
    ------
    SessionError
        On an unregistered node type, non-plain data anywhere in the
        document, or an invalid ``active_camera_id`` value.
    """
    camera = graph.active_camera_id
    if camera is not None and (isinstance(camera, bool) or not isinstance(camera, int)):
        raise SessionError(
            f"active_camera_id must be a node id (int) or None; got {camera!r}"
        )
    doc: dict[str, Any] = {
        "version": CURRENT_VERSION,
        "nodes": [
            _node_entry(node, target, states)
            for node in sorted(graph.nodes(), key=lambda n: n.id)
        ],
        # Graph (insertion) order: multi-port payload order
        # is edge order, so the saved order must reproduce it (a
        # Plotter's ``scene`` actor-add order, most visibly).
        "edges": [_edge_entry(edge) for edge in graph.data_edges()],
        "groups": [
            _group_entry(group) for group in sorted(graph.groups(), key=lambda g: g.id)
        ],
        "notes": [
            _note_entry(note) for note in sorted(graph.notes(), key=lambda n: n.id)
        ],
        "macros": [
            _macro_entry(macro) for macro in sorted(graph.macros(), key=lambda m: m.id)
        ],
        "animations": [
            animation_entry(anim)
            for anim in sorted(graph.animations(), key=lambda a: a.id)
        ],
        "camera": camera,
        "plotter": graph.main_plotter_id,
    }
    if states is None:
        ensure_plain(doc, "session document")
    return doc


def session_fingerprint(graph: Graph) -> str:
    """A stable text fingerprint of ``graph``'s session-document shape.

    ``yaml.safe_dump`` of :func:`session_document` with no target (so
    no persistent-state sidecar is written and no ``state`` key is
    included -- an Accumulator's evaluation-time entries never count).
    Positions, port sides, params, groups, and edges all count.  Two calls on
    unchanged graph content yield an identical string; used by
    :class:`~_pva.controllers.session.SessionController` to detect
    unsaved changes without diffing the graph directly.
    """
    return yaml.safe_dump(
        session_document(graph, None),
        sort_keys=False,
        default_flow_style=False,
        allow_unicode=True,
    )


def save_session(graph: Graph, path: PathLike) -> Path:
    """Write ``graph`` (plus camera state) as one ``.pyv`` file.

    Parameters
    ----------
    graph : Graph
        The graph to serialize; see :func:`session_document`.
    path : path-like
        The target file; the ``.pyv`` extension is appended when absent.

    Returns
    -------
    pathlib.Path
        The path actually written (extension enforced).

    Raises
    ------
    SessionError
        On an unregistered node type, non-plain data anywhere in the
        document, an invalid ``active_camera_id`` value, or a write
        failure.
    """
    target = _ensure_extension(Path(path))
    doc = session_document(graph, target)
    text = yaml.safe_dump(
        doc, sort_keys=False, default_flow_style=False, allow_unicode=True
    )
    try:
        target.write_text(text, encoding="utf-8")
    except OSError as exc:
        raise SessionError(f"cannot write session file {target}: {exc}") from exc
    return target


def node_recipe(node: Node) -> dict[str, Any]:
    """One node's type/title/position/ports/exposed/params/locks/
    symmetric/cache_policy recipe -- no id, no persistent state.

    Shared by the session writer's :func:`_node_entry` and template
    snapshotting (``base/templates.py``'s ``template_from_graph``):
    both need "everything that reproduces this node except its id and
    any captured state".

    ``exposed`` (SCHEMA § parameter ports) lists
    :attr:`~_pva.base.nodes.abc.Node.exposed_ports`, written right
    after ``ports`` and omitted entirely when empty (the common case --
    most nodes expose no catalog port).

    Raises
    ------
    SessionError
        If ``node``'s type is not registered in ``NODE_REGISTRY``
        under its own class (the recipe would not be reloadable/
        instantiable, Rule 7).
    """
    type_name = type(node).type_name
    if type_name not in NODE_REGISTRY or (
        NODE_REGISTRY.get(type_name).cls is not type(node)
    ):
        raise SessionError(
            f"node {node.id} ({type(node).__name__}): type "
            f"{type_name!r} is not registered in NODE_REGISTRY -- the "
            "session would not be reloadable (Rule 7)"
        )
    entry: dict[str, Any] = {
        "type": type_name,
        "title": node.title,
        "position": [float(node.position[0]), float(node.position[1])],
        "ports": {"inputs": node.input_side, "outputs": node.output_side},
    }
    exposed = list(node.exposed_ports)
    if exposed:
        entry["exposed"] = exposed
    entry["params"] = node.params.freeze()
    locks = [
        param.name
        for param in node.params
        if param.kind in (ParamKind.RANGE, ParamKind.INTRANGE) and param.lock
    ]
    if locks:
        entry["locks"] = locks
    symmetric = [
        param.name
        for param in node.params
        if param.kind in (ParamKind.RANGE, ParamKind.INTRANGE) and param.symmetric
    ]
    if symmetric:
        entry["symmetric"] = symmetric
    entry["cache_policy"] = node.cache_policy
    return entry


def _node_entry(
    node: Node, target: Path | None, states: dict[int, Any] | None = None
) -> dict[str, Any]:
    """One node's session entry (key order is canonical).

    A node whose :meth:`~_pva.base.nodes.abc.Node.persistent_state`
    is non-``None`` (a Snapshot's captured payload, an Accumulator's
    entries) has that state written to the ``<session>.data/`` sidecar
    directory here, and referenced relatively as the ``state`` key --
    unless ``target`` is ``None`` (:func:`session_fingerprint`'s call),
    in which case no sidecar is written and no ``state`` key is added.

    ``states`` (:func:`session_document`'s own keyword) instead embeds
    the state object itself, in memory, under an ``"_state"`` key, for
    every node id it carries -- :class:`~_pva.controllers.history.
    HistoryController`'s use: history documents hold no file on disk to
    sidecar into, and the state must survive by reference, not by a
    round trip through ``.npz``.
    """
    entry: dict[str, Any] = {"id": node.id, **node_recipe(node)}
    if states is not None and node.id in states:
        entry["_state"] = states[node.id]
    if target is None:
        return entry
    state = node.persistent_state()
    if state is not None:
        relative = Path(f"{target.stem}.data") / f"node-{node.id}.npz"
        save_payload(target.parent / relative, state)
        entry["state"] = relative.as_posix()
    return entry


def _group_entry(group: Group) -> dict[str, Any]:
    """One group's session entry (key order is canonical; ``parent``
    last: v6, ``ports`` after ``parent``)."""
    return {
        "id": group.id,
        "name": group.name,
        "members": sorted(group.members),
        "collapsed": bool(group.collapsed),
        "parent": group.parent,
        "ports": {"inputs": group.input_side, "outputs": group.output_side},
    }


def _note_entry(note: Note) -> dict[str, Any]:
    """One note's session entry (key order is canonical): ``position``
    for a free note, or ``node``/``group`` for a hosted one -- the
    three shapes are mutually exclusive (SCHEMA, "Notes")."""
    entry: dict[str, Any] = {
        "id": note.id,
        "title": note.title,
        "body": note.body,
    }
    if note.host is None:
        entry["position"] = [float(note.position[0]), float(note.position[1])]
    else:
        kind, hid = note.host
        entry[kind] = hid
    entry["collapsed"] = bool(note.collapsed)
    return entry


def _macro_entry(macro: Macro) -> dict[str, Any]:
    """One macro's session entry (key order is canonical, SCHEMA
    "Macros"): every key is always present; ``amount``/``component``
    are null where the macro's action carries none."""
    return {
        "id": macro.id,
        "node": macro.node_id,
        "param": macro.param,
        "action": macro.action,
        "keys": macro.keys,
        "amount": macro.amount,
        "component": macro.component,
    }


def _edge_entry(edge: DataEdge) -> dict[str, Any]:
    """One data (or event) edge's entry; ``component`` / ``src_port``
    only where one applies."""
    entry: dict[str, Any] = {
        "src": edge.src,
        "dst": edge.dst,
        "port": edge.port,
    }
    if edge.component is not None:
        entry["component"] = edge.component
    if edge.src_port is not None:
        entry["src_port"] = edge.src_port
    return entry


def _ensure_extension(path: Path) -> Path:
    """Append :data:`EXTENSION` when the path does not already carry it."""
    if path.suffix == EXTENSION:
        return path
    return path.with_name(path.name + EXTENSION)


def ensure_plain(value: Any, where: str) -> None:
    """Verify ``value`` is pure plain data (exact scalar types only).

    Raises
    ------
    SessionError
        On any object outside None / bool / int / float / str / list /
        str-keyed dict -- the subset ``yaml.safe_dump`` emits without
        python tags.
    """
    if value is None or type(value) in (bool, int, float, str):
        return
    if type(value) is list:
        for index, item in enumerate(value):
            ensure_plain(item, f"{where}[{index}]")
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise SessionError(f"{where}: mapping key {key!r} is not a string")
            ensure_plain(item, f"{where}.{key}")
        return
    raise SessionError(
        f"{where}: {type(value).__name__} value {value!r} is not plain "
        "session data (scalars, lists, maps only)"
    )


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_session(path: PathLike) -> Graph:
    """Read a ``.pyv`` file and reconstruct its graph.

    The document's ``version`` must share :data:`CURRENT_VERSION`'s
    ``(major, minor)`` -- pre-release, there is no migration machinery,
    ever; an older *or* newer file is refused outright by
    ``_check_version``.  Nodes
    are instantiated from ``NODE_REGISTRY`` by type (any node whose
    saved entry carries a ``state`` key is restored via the generic
    ``cls.from_state(state)`` hook -- a Snapshot's captured payload, an
    Accumulator's entries, or any future adopter), their saved ids
    restored verbatim (advancing the id counter so new nodes never
    collide), parameters restored (units included; saved passthrough
    entries count as user-changed; a CHOICE value outside the seeded
    domain is admitted -- payload-derived domains re-derive on the next
    interface refresh), then all data edges are connected in the saved
    (graph) order (re-validated by the Graph), then every saved group
    is re-created shallowest-first (``_restore_groups``, SCHEMA
    "Groups": nesting via each entry's ``parent`` key, v6) -- a
    required top-level key, unlike the pre-v5 ``minimized`` flag it
    replaced.  Every saved note is then re-created (``_restore_notes``,
    SCHEMA "Notes") -- also a required top-level key.  The stored
    ``camera`` key lands on
    ``graph.active_camera_id``, beside ``graph.
    main_plotter_id`` -- both are validated the same way (a node id
    belonging to a loaded node, or null).

    Loaded nodes start dirty -- fresh nodes are dirty by construction --
    so re-evaluating the graph to reproduce the scene (Rule 7) is the
    caller's job.

    Parameters
    ----------
    path : path-like
        The session file to read.

    Returns
    -------
    Graph
        The reconstructed graph.

    Raises
    ------
    SessionError
        On an unreadable or malformed file, a version whose
        ``(major, minor)`` does not match the application's (older or
        newer -- no migrations pre-release), an unknown node type, an
        unrestorable parameter, or an edge that fails re-validation.
    """
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise SessionError(f"cannot read session file {source}: {exc}") from exc
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise SessionError(f"session file {source} is not valid YAML: {exc}") from exc
    if not isinstance(doc, dict):
        raise SessionError(
            f"session file {source}: top level must be a mapping; got "
            f"{type(doc).__name__}"
        )
    doc = _check_version(doc, source)

    for key in ("nodes", "edges", "groups", "notes"):
        if key not in doc:
            raise SessionError(f"session file {source}: missing top-level key {key!r}")
        if not isinstance(doc[key], list):
            raise SessionError(
                f"session file {source}: {key!r} must be a list; got "
                f"{type(doc[key]).__name__}"
            )
    macro_entries = doc.get("macros", [])
    if not isinstance(macro_entries, list):
        raise SessionError(
            f"session file {source}: 'macros' must be a list; got "
            f"{type(macro_entries).__name__}"
        )
    animation_entries = doc.get("animations", [])
    if not isinstance(animation_entries, list):
        raise SessionError(
            f"session file {source}: 'animations' must be a list; got "
            f"{type(animation_entries).__name__}"
        )
    return graph_from_document(doc, source=source)


def graph_from_document(doc: dict[str, Any], *, source: PathLike = "<document>") -> Graph:
    """Reconstruct a :class:`Graph` from a plain-data session document
    (:func:`session_document`'s own shape) -- the reconstruction half
    of :func:`load_session`, factored out so a caller that already
    holds a validated, in-memory document (never a file on disk) can
    reuse it directly: :class:`~_pva.controllers.history.
    HistoryController`'s structural undo/redo restore (``source="<undo>"``).

    Skips everything :func:`load_session` layers on top for the on-disk
    form (YAML parsing, the version check, the top-level key/type
    checks, ``ensure_plain``) -- ``doc`` is assumed already shaped like
    :func:`session_document`'s output.  A node entry's in-memory
    ``"_state"`` key (:func:`session_document`'s ``states=`` keyword)
    is honored ahead of an on-disk ``"state"`` sidecar path
    (:func:`_restore_node`).

    Parameters
    ----------
    doc : dict
        The session document.
    source : path-like, optional
        Named only in raised :class:`SessionError` messages and (when
        an entry carries an on-disk ``"state"`` sidecar path, never the
        case for a history document) as the directory the sidecar
        resolves relative to; defaults to a placeholder label for a
        document with no file of its own.

    Returns
    -------
    Graph
        The reconstructed graph.

    Raises
    ------
    SessionError
        On an unknown node type, an unrestorable parameter, an edge
        that fails re-validation, or an unknown ``plotter``/``camera``
        node id.
    """
    source = Path(source)
    graph = Graph()
    entries = [_checked_node_entry(entry) for entry in doc["nodes"]]
    for entry in sorted(entries, key=lambda e: e["id"]):
        graph.add_node(_restore_node(entry, source.parent))
    for entry in doc["edges"]:
        _restore_edge(graph, entry)
    _restore_groups(graph, doc["groups"], source)
    _restore_notes(graph, doc["notes"], source)
    # "macros" is optional on read (SCHEMA, "Macros"): added without a
    # session version bump, so an older file simply has none.
    macro_entries = doc.get("macros", [])
    _restore_macros(graph, macro_entries, source)
    # "animations" is optional on read (SCHEMA, "Animations"): added
    # without a session version bump, so an older file simply has none.
    animation_entries = doc.get("animations", [])
    _restore_animations(graph, animation_entries, source)
    plotter = doc.get("plotter")
    if plotter is not None:
        if isinstance(plotter, bool) or not isinstance(plotter, int):
            raise SessionError(
                f"{source}: 'plotter' must be a node id (int) or null; got {plotter!r}"
            )
        if plotter not in graph:
            raise SessionError(f"{source}: 'plotter' references unknown node {plotter}")
    graph.main_plotter_id = plotter

    camera = doc.get("camera")
    if camera is not None:
        if isinstance(camera, bool) or not isinstance(camera, int):
            raise SessionError(
                f"{source}: 'camera' must be a node id (int) or null; got {camera!r}"
            )
        if camera not in graph:
            raise SessionError(f"{source}: 'camera' references unknown node {camera}")
    graph.active_camera_id = camera
    return graph


def _check_version(doc: dict[str, Any], source: Path) -> dict[str, Any]:
    """Refuse any version whose ``(major, minor)`` does not match
    :data:`CURRENT_VERSION`'s (pre-release: no migration machinery -- an
    older *or* newer file is refused outright with a clear message,
    never migrated; see the module docstring)."""
    check_file_version(doc.get("version"), str(source), "session file")
    return doc


def _checked_node_entry(entry: Any) -> dict[str, Any]:
    """Validate one node entry's shape (keys and id type)."""
    if not isinstance(entry, dict):
        raise SessionError(
            f"node entry must be a mapping; got {type(entry).__name__}: {entry!r}"
        )
    for key in _NODE_KEYS:
        if key not in entry:
            raise SessionError(f"node entry missing key {key!r}: {entry!r}")
    node_id = entry["id"]
    if isinstance(node_id, bool) or not isinstance(node_id, int):
        raise SessionError(f"node id must be an integer; got {node_id!r}")
    return entry


def _checked_group_entry(entry: Any) -> dict[str, Any]:
    """Validate one group entry's shape (keys, id/name/members/collapsed
    types, ``parent`` int-or-null -- v6, and the optional ``ports``
    key)."""
    if not isinstance(entry, dict):
        raise SessionError(
            f"group entry must be a mapping; got {type(entry).__name__}: {entry!r}"
        )
    for key in _GROUP_KEYS:
        if key not in entry:
            raise SessionError(f"group entry missing key {key!r}: {entry!r}")
    group_id = entry["id"]
    if isinstance(group_id, bool) or not isinstance(group_id, int):
        raise SessionError(f"group id must be an integer; got {group_id!r}")
    name = entry["name"]
    if not isinstance(name, str):
        raise SessionError(f"group {group_id}: 'name' must be a string; got {name!r}")
    members = entry["members"]
    if not isinstance(members, list) or not all(
        isinstance(m, int) and not isinstance(m, bool) for m in members
    ):
        raise SessionError(
            f"group {group_id}: 'members' must be a list of node ids; got {members!r}"
        )
    collapsed = entry["collapsed"]
    if not isinstance(collapsed, bool):
        raise SessionError(
            f"group {group_id}: 'collapsed' must be a bool; got {collapsed!r}"
        )
    parent = entry["parent"]
    if parent is not None and (isinstance(parent, bool) or not isinstance(parent, int)):
        raise SessionError(
            f"group {group_id}: 'parent' must be an integer or null; got {parent!r}"
        )
    checked_port_sides(entry.get("ports"), f"group {group_id}")
    return entry


def _group_depth(
    group_id: int,
    entries_by_id: dict[int, dict[str, Any]],
    depths: dict[int, int],
    seen: frozenset[int] = frozenset(),
) -> int:
    """``group_id``'s depth among the *saved* entries (0 at the top
    level), memoized in ``depths``; ``seen`` is the ancestor chain
    walked so far, so a cycle back to an already-visited id is caught
    instead of recursing forever."""
    if group_id in depths:
        return depths[group_id]
    if group_id in seen:
        raise SessionError(f"group {group_id}: parent cycle detected")
    parent = entries_by_id[group_id]["parent"]
    if parent is None:
        depth = 0
    else:
        if parent not in entries_by_id:
            raise SessionError(f"group {group_id}: unknown parent group {parent}")
        depth = 1 + _group_depth(parent, entries_by_id, depths, seen | {group_id})
    depths[group_id] = depth
    return depth


def _saved_transitive_members(
    group_id: int,
    entries_by_id: dict[int, dict[str, Any]],
    children_by_parent: dict[int | None, list[int]],
    cache: dict[int, set[int]],
) -> set[int]:
    """``group_id``'s full transitive member set, computed from the
    *saved* tree (children not yet created as live groups) -- the
    over-inclusive set every group is actually created with, so that
    each of its declared members' current direct owner (whichever
    not-yet-carved ancestor most recently absorbed it) matches its own
    declared parent when :func:`_restore_groups` creates it, shallowest
    first."""
    if group_id in cache:
        return cache[group_id]
    members = set(entries_by_id[group_id]["members"])
    for child_id in children_by_parent.get(group_id, ()):
        members |= _saved_transitive_members(
            child_id, entries_by_id, children_by_parent, cache
        )
    cache[group_id] = members
    return members


def _restore_groups(graph: Graph, entries: list[Any], source: Path) -> None:
    """Re-create every saved group, shallowest (lowest depth) first.

    Each group is created with its full *saved* transitive member set
    (:func:`_saved_transitive_members`) and its saved ``parent`` --
    ``Graph.add_group``'s own "members move down from the parent"
    effect then carves each not-yet-created descendant back out as its
    own group is reached, so the final tree matches the saved one
    exactly.  Restoring in any other order would ask ``add_group`` to
    nest a group under a parent that does not exist yet.
    """
    checked = [_checked_group_entry(entry) for entry in entries]
    ids = [e["id"] for e in checked]
    if len(set(ids)) != len(ids):
        dupes = sorted({gid for gid in ids if ids.count(gid) > 1})
        raise SessionError(f"duplicate group id(s) {dupes}")
    entries_by_id: dict[int, dict[str, Any]] = {e["id"]: e for e in checked}
    children_by_parent: dict[int | None, list[int]] = {}
    for entry in checked:
        children_by_parent.setdefault(entry["parent"], []).append(entry["id"])
    depths: dict[int, int] = {}
    for group_id in entries_by_id:
        _group_depth(group_id, entries_by_id, depths)
    member_cache: dict[int, set[int]] = {}
    for entry in sorted(checked, key=lambda e: (depths[e["id"]], e["id"])):
        group_id = entry["id"]
        full_members = _saved_transitive_members(
            group_id, entries_by_id, children_by_parent, member_cache
        )
        input_side, output_side = checked_port_sides(
            entry.get("ports"), f"group {group_id}"
        )
        try:
            graph.add_group(
                entry["name"],
                sorted(full_members),
                entry["collapsed"],
                group_id=group_id,
                parent=entry["parent"],
                input_side=input_side,
                output_side=output_side,
            )
        except ValidationError as exc:
            raise SessionError(f"group {group_id}: {exc}") from exc


def _checked_note_entry(entry: Any) -> dict[str, Any]:
    """Validate one note entry's shape (SCHEMA, "Notes"): the common
    keys, then exactly one of the three mutually exclusive host shapes
    -- a free note's ``position``, or a hosted note's ``node`` or
    ``group``."""
    if not isinstance(entry, dict):
        raise SessionError(
            f"note entry must be a mapping; got {type(entry).__name__}: {entry!r}"
        )
    for key in _NOTE_KEYS:
        if key not in entry:
            raise SessionError(f"note entry missing key {key!r}: {entry!r}")
    note_id = entry["id"]
    if isinstance(note_id, bool) or not isinstance(note_id, int):
        raise SessionError(f"note id must be an integer; got {note_id!r}")
    title = entry["title"]
    if not isinstance(title, str):
        raise SessionError(f"note {note_id}: 'title' must be a string; got {title!r}")
    body = entry["body"]
    if not isinstance(body, str):
        raise SessionError(f"note {note_id}: 'body' must be a string; got {body!r}")
    collapsed = entry["collapsed"]
    if not isinstance(collapsed, bool):
        raise SessionError(
            f"note {note_id}: 'collapsed' must be a bool; got {collapsed!r}"
        )
    shapes_present = [key for key in ("position", "node", "group") if key in entry]
    if len(shapes_present) != 1:
        raise SessionError(
            f"note {note_id}: must have exactly one of 'position', 'node' or 'group'"
        )
    (shape,) = shapes_present
    if shape == "position":
        position = entry["position"]
        if (
            not isinstance(position, list)
            or len(position) != 2
            or not all(isinstance(v, (int, float)) for v in position)
        ):
            raise SessionError(
                f"note {note_id}: 'position' must be a 2-list of numbers; "
                f"got {position!r}"
            )
    else:
        host_id = entry[shape]
        if isinstance(host_id, bool) or not isinstance(host_id, int):
            raise SessionError(
                f"note {note_id}: {shape!r} must be a {shape} id (int); got {host_id!r}"
            )
    return entry


def _restore_notes(graph: Graph, entries: list[Any], source: Path) -> None:
    """Re-create every saved note (SCHEMA, "Notes").

    A duplicate saved id, or a base validation failure (a ``node``/
    ``group`` key referencing an unknown id, or a host that already
    carries a note), is wrapped as a :class:`SessionError` naming
    ``source``.
    """
    checked = [_checked_note_entry(entry) for entry in entries]
    ids = [e["id"] for e in checked]
    if len(set(ids)) != len(ids):
        dupes = sorted({nid for nid in ids if ids.count(nid) > 1})
        raise SessionError(f"session file {source}: duplicate note id(s) {dupes}")
    for entry in checked:
        note_id = entry["id"]
        if "position" in entry:
            position = (float(entry["position"][0]), float(entry["position"][1]))
            host = None
        elif "node" in entry:
            position = (0.0, 0.0)
            host = ("node", entry["node"])
        else:
            position = (0.0, 0.0)
            host = ("group", entry["group"])
        try:
            graph.add_note(
                entry["title"],
                entry["body"],
                position,
                host=host,
                collapsed=entry["collapsed"],
                note_id=note_id,
            )
        except ValidationError as exc:
            raise SessionError(f"note {note_id}: {exc}") from exc


def _checked_macro_entry(entry: Any) -> dict[str, Any]:
    """Validate one macro entry's shape (SCHEMA, "Macros"): every key
    in :data:`_MACRO_KEYS` must be present, typed as documented there."""
    if not isinstance(entry, dict):
        raise SessionError(
            f"macro entry must be a mapping; got {type(entry).__name__}: {entry!r}"
        )
    for key in _MACRO_KEYS:
        if key not in entry:
            raise SessionError(f"macro entry missing key {key!r}: {entry!r}")
    macro_id = entry["id"]
    if isinstance(macro_id, bool) or not isinstance(macro_id, int):
        raise SessionError(f"macro id must be an integer; got {macro_id!r}")
    node_id = entry["node"]
    if isinstance(node_id, bool) or not isinstance(node_id, int):
        raise SessionError(
            f"macro {macro_id}: 'node' must be an integer; got {node_id!r}"
        )
    for key in ("param", "action", "keys"):
        value = entry[key]
        if not isinstance(value, str) or not value:
            raise SessionError(
                f"macro {macro_id}: {key!r} must be a non-empty string; got {value!r}"
            )
    amount = entry["amount"]
    if amount is not None and (
        isinstance(amount, bool) or not isinstance(amount, (int, float))
    ):
        raise SessionError(
            f"macro {macro_id}: 'amount' must be a number or null; got {amount!r}"
        )
    component = entry["component"]
    if component is not None and (
        isinstance(component, bool) or not isinstance(component, int)
    ):
        raise SessionError(
            f"macro {macro_id}: 'component' must be an integer or null; "
            f"got {component!r}"
        )
    return entry


def _restore_macros(graph: Graph, entries: list[Any], source: Path) -> None:
    """Re-create every saved macro (SCHEMA, "Macros").

    A duplicate saved id, or a base validation failure (an unknown
    node/param, an action not legal for the parameter's kind, a
    missing/non-integral amount, an out-of-range component, or a
    ``keys`` combo already bound to another macro), is wrapped as a
    :class:`SessionError` naming ``source``.
    """
    checked = [_checked_macro_entry(entry) for entry in entries]
    ids = [e["id"] for e in checked]
    if len(set(ids)) != len(ids):
        dupes = sorted({mid for mid in ids if ids.count(mid) > 1})
        raise SessionError(f"session file {source}: duplicate macro id(s) {dupes}")
    for entry in checked:
        macro_id = entry["id"]
        try:
            graph.add_macro(
                entry["node"],
                entry["param"],
                entry["action"],
                entry["keys"],
                amount=entry["amount"],
                component=entry["component"],
                macro_id=macro_id,
            )
        except ValidationError as exc:
            raise SessionError(f"macro {macro_id}: {exc}") from exc


def _restore_animations(graph: Graph, entries: list[Any], source: Path) -> None:
    """Re-create every saved animation (SCHEMA, "Animations").

    Each entry's shape is checked first (:func:`~.animation.
    checked_animation_entry`, raising :class:`SessionError` directly);
    a duplicate saved id, or a semantic validation failure from
    :func:`~.animation.validate_animation` (an unknown node/param, a
    non-drivable kind, a zipped length mismatch, ...), is wrapped as a
    :class:`SessionError` naming ``source``.
    """
    checked = [checked_animation_entry(entry) for entry in entries]
    ids = [e["id"] for e in checked]
    if len(set(ids)) != len(ids):
        dupes = sorted({aid for aid in ids if ids.count(aid) > 1})
        raise SessionError(f"session file {source}: duplicate animation id(s) {dupes}")
    for entry in checked:
        animation_id = entry["id"]
        built = animation_from_entry(entry)
        try:
            graph.add_animation(
                built.name,
                built.plotter_id,
                built.drivers,
                combine=built.combine,
                width=built.width,
                height=built.height,
                fps=built.fps,
                codec=built.codec,
                crf=built.crf,
                bitrate=built.bitrate,
                pix_fmt=built.pix_fmt,
                extra_args=built.extra_args,
                output=built.output,
                keep_frames=built.keep_frames,
                camera=built.camera,
                animation_id=animation_id,
            )
        except ValidationError as exc:
            raise SessionError(f"animation {animation_id}: {exc}") from exc


def _restore_node(entry: dict[str, Any], base_dir: Path) -> Node:
    """Instantiate and restore one node from its session entry.

    An in-memory ``"_state"`` entry (:func:`session_document`'s
    ``states=`` keyword -- :class:`~_pva.controllers.history.
    HistoryController`'s own documents) is honored ahead of an on-disk
    ``"state"`` sidecar path: it needs no ``load_payload`` round trip
    (there is no file on disk to read it from), and fixes the
    ``cls()`` ``TypeError`` a state-carrying node with no *saved*
    sidecar (a :class:`~_pva.base.nodes.snapshot.SnapshotNode`'s
    constructor requires its payload) would otherwise hit.
    """
    node_id: int = entry["id"]
    type_name = entry["type"]
    if type_name not in NODE_REGISTRY:
        raise SessionError(f"unknown node type {type_name!r} (node {node_id})")
    cls = NODE_REGISTRY.get(type_name).cls
    inline_state = entry.get("_state")
    state_entry = entry.get("state")
    try:
        if inline_state is not None:
            node: Node = cls.from_state(inline_state)
        elif state_entry is not None:
            if not isinstance(state_entry, str):
                raise SessionError(
                    f"node {node_id} (type {type_name!r}): 'state' must "
                    f"be a sidecar path string; got {state_entry!r}"
                )
            state = load_payload(base_dir / state_entry)
            node = cls.from_state(state)
        else:
            node = cls()
    except SessionError:
        raise
    except Exception as exc:
        raise SessionError(
            f"node {node_id} (type {type_name!r}) could not be constructed: {exc}"
        ) from exc
    node.restore_id(node_id)

    node.title = str(entry["title"])
    restore_position(node, entry["position"], node_id)
    restore_port_sides(node, entry.get("ports"), node_id)
    restore_exposed(node, entry.get("exposed"), node_id)
    saved_cache_policy = entry.get("cache_policy")
    if saved_cache_policy is not None:
        restore_cache_policy(node, saved_cache_policy, node_id)
    saved_params = entry.get("params")
    if saved_params is not None:
        restore_params(node, saved_params, node_id)
    restore_locks(node, entry.get("locks"), node_id)
    restore_symmetric(node, entry.get("symmetric"), node_id)
    return node


def restore_position(node: Node, saved: Any, node_id: Any) -> None:
    """Restore ``node.position`` from its saved ``[x, y]`` pair.

    Shared by :func:`_restore_node` and template instantiation
    (``base/templates.py``); ``node_id`` is only used to name the
    entry in a raised error and need not be an integer (a template
    node has no session id).
    """
    if (
        not isinstance(saved, list)
        or len(saved) != 2
        or not all(isinstance(value, (int, float)) for value in saved)
    ):
        raise SessionError(
            f"node {node_id}: position must be a 2-list of numbers; got {saved!r}"
        )
    node.position = (float(saved[0]), float(saved[1]))


def restore_port_sides(node: Node, saved: Any, node_id: Any) -> None:
    """Restore ``node.input_side`` / ``node.output_side`` from the saved
    ``{"inputs": ..., "outputs": ...}`` mapping.

    Shared by :func:`_restore_node` and template instantiation
    (``base/templates.py``); ``saved`` of ``None`` (a file predating
    this key, or a template node with no override) leaves the node's
    constructor defaults (``"left"``/``"right"``) in place -- like
    :func:`restore_locks`, this key is optional and missing means
    "unchanged".
    """
    if saved is None:
        return
    if (
        not isinstance(saved, dict)
        or set(saved) != {"inputs", "outputs"}
        or not isinstance(saved["inputs"], str)
        or not isinstance(saved["outputs"], str)
    ):
        raise SessionError(
            f"node {node_id}: 'ports' must be a mapping "
            f"{{'inputs': <side>, 'outputs': <side>}}; got {saved!r}"
        )
    try:
        node.set_port_sides(saved["inputs"], saved["outputs"])
    except ValueError as exc:
        raise SessionError(f"node {node_id}: {exc}") from exc


def restore_exposed(node: Node, saved: Any, node_id: Any) -> None:
    """Restore the catalog ports exposed on ``node`` from its saved
    ``exposed`` list (SCHEMA § parameter ports -- strict, no
    session migrations).

    Shared by :func:`_restore_node` and template instantiation
    (``base/templates.py``); ``saved`` of ``None`` (a file predating
    this key, or a node/template entry that exposes nothing) leaves
    every catalog port unexposed -- the constructor default.  Order is
    irrelevant; each name is exposed via
    :meth:`~_pva.base.nodes.abc.Node.expose_port`.

    Raises
    ------
    SessionError
        If ``saved`` is not a list of strings, or any name is not a
        member of ``node``'s catalog (SCHEMA: an old ``.pyv`` whose
        edge targets a now-unexposed catalog port is refused, not
        silently migrated).
    """
    if saved is None:
        return
    if not isinstance(saved, list) or not all(isinstance(name, str) for name in saved):
        raise SessionError(
            f"node {node_id}: 'exposed' must be a list of port names; got {saved!r}"
        )
    catalog = node.port_catalog()
    for name in saved:
        if name not in catalog:
            raise SessionError(
                f"node {node_id}: unknown port {name!r} (catalog: {sorted(catalog)})"
            )
        node.expose_port(name)


def checked_port_sides(saved: Any, label: str) -> tuple[str, str]:
    """Validate an optional ``{"inputs": <side>, "outputs": <side>}``
    port-sides mapping, returning ``(input_side, output_side)``;
    ``saved`` of ``None`` defaults to ``("left", "right")`` -- like
    :func:`restore_port_sides`, this key is optional and missing means
    "defaults".

    Shared by :func:`_checked_group_entry` (a group's own optional
    ``ports`` key); ``label`` names the entry in a raised error (e.g.
    ``"group 3"``).

    Raises
    ------
    SessionError
        If ``saved`` is present but not a ``{"inputs": <side>,
        "outputs": <side>}`` mapping with legal sides.
    """
    if saved is None:
        return "left", "right"
    if (
        not isinstance(saved, dict)
        or set(saved) != {"inputs", "outputs"}
        or not isinstance(saved["inputs"], str)
        or not isinstance(saved["outputs"], str)
        or saved["inputs"] not in INPUT_SIDES
        or saved["outputs"] not in OUTPUT_SIDES
    ):
        raise SessionError(
            f"{label}: 'ports' must be a mapping "
            f"{{'inputs': <side>, 'outputs': <side>}}; got {saved!r}"
        )
    return saved["inputs"], saved["outputs"]


def restore_cache_policy(node: Node, saved: Any, node_id: Any) -> None:
    """Restore ``node.cache_policy`` from its saved value.

    Shared by :func:`_restore_node` and template instantiation.
    """
    try:
        node.cache_policy = saved
    except ValidationError as exc:
        raise SessionError(f"node {node_id}: {exc}") from exc


def restore_params(node: Node, saved: Any, node_id: Any) -> None:
    """Restore a node's parameter state from its saved ``params`` map.

    Saved entries are set (``{"value", "unit"}`` maps as unit + value, so
    units restore too; a set on a passthrough entry marks it user-changed
    -- the sparse override survives the round trip).  A saved entry of
    plain ``None`` blanks the parameter *without* touching its unit (a
    user-blanked, otherwise-non-blank-defaulted parameter --
    :meth:`ParameterSet.freeze`'s ``null`` branch); ``{"value": None,
    "unit": u}`` sets the unit, then blanks.  A declared parameter
    *absent* from the saved map is left untouched at its constructor
    default -- and the whole ``params`` map is itself optional on a node
    entry (:func:`_restore_node`), so an absent ``params`` key means
    "every parameter at its constructor default".  Untouched passthrough
    entries keep their seeded engine defaults and stay unforwarded.  A
    saved CHOICE or MULTICHOICE value that falls outside the
    parameter's currently seeded domain (a payload-derived domain --
    a reader's target dataset list, a table or geometry reader's value
    columns -- is seeded narrow and only re-derived on the next
    interface refresh) is admitted by widening the domain first.
    """
    params: ParameterSet = node.params
    if not isinstance(saved, dict):
        raise SessionError(
            f"node {node_id}: 'params' must be a mapping; got {type(saved).__name__}"
        )
    for name, value in saved.items():
        if name not in params:
            raise SessionError(f"node {node_id}: no parameter named {name!r}")
        parameter = params[name]
        try:
            if (
                parameter.kind is ParamKind.CHOICE
                and value is not None
                and not isinstance(value, dict)
                and parameter.choices is not None
                and value not in parameter.choices
            ):
                # Payload-derived CHOICE domains (a reader's target
                # dataset list) are seeded narrow and re-derived on the
                # next interface refresh: admit the saved value.
                parameter.narrow_choices([*parameter.choices, value])
            elif (
                parameter.kind is ParamKind.MULTICHOICE
                and value is not None
                and not isinstance(value, str)
                and parameter.choices is not None
            ):
                # Same rationale as the CHOICE branch above, for a
                # payload-derived MULTICHOICE domain (a table or
                # geometry reader's value-column selection): admit
                # every saved member not yet in the seeded domain.
                missing = [item for item in value if item not in parameter.choices]
                if missing:
                    parameter.narrow_choices([*parameter.choices, *missing])
            if isinstance(value, dict):
                if set(value) != {"value", "unit"}:
                    raise SessionError(
                        f"node {node_id}: parameter {name!r}: a mapping "
                        "value must be a {'value', 'unit'} pair; got "
                        f"{value!r}"
                    )
                parameter.set_unit(value["unit"])
                parameter.set(value["value"])
            elif value is None:
                parameter.set(None)
            else:
                if parameter.unit is not None:
                    parameter.set_unit(None)
                parameter.set(value)
        except ValidationError as exc:
            raise SessionError(f"node {node_id}: parameter {name!r}: {exc}") from exc


def restore_locks(node: Node, saved: Any, node_id: Any) -> None:
    """Restore the locked RANGE/INTRANGE parameter names.

    Applied after :func:`restore_params` so each parameter's value is
    already in place before its lock (width-preserving on a future
    edit, not on this restore) is turned on.  Absent or empty ``saved``
    (the common case -- ``locks`` is written only when non-empty)
    leaves every parameter unlocked.
    """
    if saved is None:
        return
    if not isinstance(saved, list) or not all(isinstance(name, str) for name in saved):
        raise SessionError(
            f"node {node_id}: 'locks' must be a list of parameter names; got {saved!r}"
        )
    for name in saved:
        if name not in node.params:
            raise SessionError(f"node {node_id}: no parameter named {name!r} to lock")
        try:
            node.params[name].set_lock(True)
        except ValidationError as exc:
            raise SessionError(f"node {node_id}: lock {name!r}: {exc}") from exc


def restore_symmetric(node: Node, saved: Any, node_id: Any) -> None:
    """Restore the "symmetric about zero" RANGE/INTRANGE parameter
    names.

    Applied after :func:`restore_locks` (each parameter's value and
    lock state are already in place).  Absent or empty ``saved`` (the
    common case -- ``symmetric`` is written only when non-empty) leaves
    every parameter non-symmetric.
    """
    if saved is None:
        return
    if not isinstance(saved, list) or not all(isinstance(name, str) for name in saved):
        raise SessionError(
            f"node {node_id}: 'symmetric' must be a list of parameter names; "
            f"got {saved!r}"
        )
    for name in saved:
        if name not in node.params:
            raise SessionError(
                f"node {node_id}: no parameter named {name!r} to mark symmetric"
            )
        try:
            node.params[name].set_symmetric(True)
        except ValidationError as exc:
            raise SessionError(f"node {node_id}: symmetric {name!r}: {exc}") from exc


def _restore_edge(graph: Graph, entry: Any) -> DataEdge:
    """Re-connect one saved data (or event) edge (the Graph
    re-validates).

    ``Graph.connect`` alone stores only ``DataEdge.component`` -- for a
    Binary-Function-style consumer (Apply/Multiply/Replace) that reads
    its target off ``node.inputs[port].component`` directly (SCHEMA
    § Node representation), a saved component edge additionally sets
    that attribute here, mirroring the assignment
    ``GraphEditingController._apply_component_selection`` falls
    through to for the same case (its earlier ``target``/``component``
    param branches are ordinary declared params, already restored by
    :func:`restore_params` from the saved ``params`` map -- nothing
    else to duplicate at this base level, and no controller here to
    route a notification through; the next interface refresh after
    load picks it up like any other restored state).
    """
    if not isinstance(entry, dict) or not all(
        key in entry for key in ("src", "dst", "port")
    ):
        raise SessionError(
            f"edge entry must be a mapping with 'src', 'dst', and 'port'; got {entry!r}"
        )
    src, dst, port = entry["src"], entry["dst"], entry["port"]
    component = entry.get("component")
    src_port = entry.get("src_port")
    try:
        edge = graph.connect(src, dst, port, component, src_port=src_port)
    except ValidationError as exc:
        raise SessionError(
            f"edge {src} -> {dst} (port {port!r}"
            + (f", component {component!r}" if component is not None else "")
            + (f", src_port {src_port!r}" if src_port is not None else "")
            + f") could not be restored: {exc}"
        ) from exc
    if component is not None:
        port_obj = graph.node(dst).inputs.get(port)
        if port_obj is not None and hasattr(port_obj, "component"):
            port_obj.component = component
    return edge

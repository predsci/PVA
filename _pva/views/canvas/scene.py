"""The graph canvas: :class:`GraphScene` and :class:`GraphView`.

The scene builds and tears down canvas items from :class:`GraphModel`
signals (``nodeAdded`` -> :class:`~.node_item.NodeItem` via
``node_model(id)``, ``edgeAdded`` -> :class:`~.edge_item.EdgeItem`;
removals tear down), syncs selection both ways (a Qt multi-selection --
Cmd-click or a fully-contained rubber band -- round-trips as
``GraphModel.select_many``), and drives the interaction gestures:

- **Drag-to-connect**: a **left** press on an output (or inner
  component, or event) port starts a :class:`~.edge_item.GhostEdge`
  that follows the cursor (a right press on the same dot starts no
  ghost at all -- it opens the acceptor menu instead, below);
  compatible input ports highlight and the ghost tints with the live
  verdict of an **injected validator callback** -- the view never
  imports base validation.  Dropping on an input port emits
  ``connectRequested(src, dst, port, component, src_port)``; the
  controller calls ``GraphModel.connect`` and reports rejections to the
  terminal pane.  ``src_port`` names an event port (SCHEMA § Plotter)
  for a drag started from an event dot, ``None`` otherwise.  A
  collapsed group's boundary :class:`~.node_item.PortDot`\\ s
  (:class:`~.group_item.GroupCardItem`) carry the **member's** real
  node id and port/event name, so this pathway needs no group-specific
  branching at all.
- **Component drags** ride the same pathway with ``component`` set --
  the graphical form of component selection.
- **Acceptor menu** (SCHEMA § "Canvas right-click menu"): right-clicking
  an output or component dot -- the Plotter's own plain ``events`` dot
  excepted, which keeps its holder menu -- opens
  :func:`~_pva.views.menus.build_acceptor_menu` over every registered
  type that can consume the dot's current kind(s)
  (:func:`~_pva.base.acceptors.source_kinds`/:func:`~_pva.base.
  acceptors.acceptors_for`); picking one emits ``acceptorRequested(src,
  type_name, port_name, component)``.  :meth:`GraphScene.
  _acceptor_menu_for` is the shared lookup :meth:`contextMenuEvent` and
  the Connect Menu keyboard shortcut
  (:meth:`open_acceptor_menu_for_selection`) both build the menu from.
- **Edge disconnect**: right-clicking an edge (its hit zone is widened
  past the drawn stroke) opens a context menu; choosing Disconnect
  emits ``disconnectRequested(src, dst, port, component)``, handled by
  the editing controller -- the view never mutates the graph.  ``src``
  disambiguates which edge to drop when a ``multi`` port (the Plotter's
  ``scene``) holds more than one connection into the same ``(port,
  component)``.
- **Node/group context menu**: right-clicking a node, a collapsed
  group's card, or an expanded group's title band opens the shared
  actions menu (:mod:`~_pva.views.menus`, the same vocabulary as the
  parameter pane's Actions dropdown) with the clicked entity's members
  selected first if they weren't already; choosing an entry emits
  ``graphActionRequested(key)``.  A node/card hit wins over an edge hit
  at the same point (checked first); a box is hit only within its
  title band, so an edge under its body still gets its own menu.
  A right-click on something already inside the current selection
  keeps the whole selection (:func:`~.grouping.context_selection`),
  so the menu -- Group included -- applies to all of it; a
  right-click elsewhere replaces the selection with the hit, as a
  left-click would.  With a favorites store the menu also ends in the
  favorites entry: a node's Add to / Remove from Favorites toggle for
  its type, or a group's "Add to Favorites…" (emitting the
  ``"favorite_group"`` action key, handled by the window).
- **Groups** (SCHEMA, "Groups"): a group renders as a collapsed
  :class:`~.group_item.GroupCardItem` (a black-box card exposing the
  subgraph's boundary ports, over its full transitive member set) or
  an expanded :class:`~.group_item.GroupBoxItem` (a frame around the
  visible member cards and any nested group's own card/box), nestable
  via ``Group.parent``: any group change is rebuilt wholesale, deepest
  first, from the :class:`~_pva.models.group.GroupModel`'s own
  ``collapsedChanged``/``membersChanged`` signals via
  :meth:`_rebuild_all_groups`.  ``display_item(node_id)`` returns the
  card's member proxy for a node hidden inside a collapsed group
  (however deeply nested) -- purely display-side: topology,
  evaluation, and demand roots are untouched.
- **Notes** (SCHEMA, "Notes"): a :class:`~.note_item.NoteItem` is a
  free note, its own absolute (draggable) position; a
  :class:`~.host_note_item.HostNoteItem` is hosted on one node or
  group, rendering as a small corner icon plus a fixed, non-draggable
  post-it, always following its host (:meth:`_host_corner`,
  :meth:`~.host_note_item.HostNoteItem.reanchor`).  A node's / group
  card's / group box's own right-click offers "Add Note" or "Delete
  Note" (:meth:`_host_note_option`, at most one note per host); a
  note's own right-click offers "Delete Note"
  (:func:`~_pva.views.menus.build_note_menu`); the empty-canvas menu
  offers "Add Note" (free only).  A note is Qt-selectable
  (:meth:`selected_note_ids`) but never enters ``GraphModel.
  selection``, and is excluded from an expanded group's frame
  (:meth:`_frame_rects`) -- a hosted note whose host is itself hidden
  inside a collapsed ancestor is hidden too
  (:meth:`_apply_note_visibility`).
- **Stacking order** (SCHEMA, "Groups" -- Stacking order, view-only,
  never persisted): a single global depth-first order
  (:class:`~.stacking.StackOrder`, ``self._order``) over every node and
  group, kept in sync with the live graph (:meth:`_sync_stacking`, on
  every add/remove and group rebuild) and turned into actual z-values
  by :meth:`apply_stacking` (:func:`~.stacking.compute_z`) -- a
  group's box always lands directly under its own members (the whole
  group reorders as one solid unit against the rest of the canvas), an
  edge always sits at the constant :data:`~.style.Z_EDGE`, beneath the
  whole ranked band -- beneath every node, card, and box, by design
  (an edge fully covered by a member card is hidden, same
  as before the box fill went translucent) -- and a hosted note rides
  just above its own host entry's z (:meth:`_apply_note_z`).
  :meth:`restack` applies one of the four
  Send to Back / Backward / Forward / Send to Front actions
  (:data:`~_pva.views.menus.ORDER_ACTIONS`) to the current selection
  (:func:`~.stacking.selection_entries`); the live keyboard shortcuts
  are installed on :class:`GraphView` by :func:`install_view_shortcuts`
  (the Actions-menu's own copies of the same four entries carry no
  shortcut, so a press never fires twice).  Hit-testing
  (:meth:`_target_at`) walks the scene once so it matches paint order
  exactly: a group box's body (outside its title band) still blocks a
  node/card/note/box-title hit stacked beneath it, by design.  An edge
  is the one exception (:meth:`_edge_at`, used only for the right-click
  Disconnect menu): a box's fill is translucent
  (:data:`~.style.METRICS`'s ``group_fill_opacity``), so an edge drawn
  through its body is visible and is exactly what that right-click
  should reach -- the box is looked past rather than blocking it.

:class:`GraphView` adds trackpad/wheel navigation and middle-drag
panning: a trackpad two-finger scroll pans the canvas (Ctrl, i.e. ⌘ on
macOS, flips it to zoom instead -- ``APP["scroll_pans"]`` flips the
default), a pinch zooms about the cursor, and a plain mouse wheel
always zooms, proportionally to the number of notches.  It also
installs its own live ``QShortcut``\\ s (:func:`install_view_
shortcuts`: stacking order, copy/deep_copy, select_all, view.reset,
and the Cmd+arrow nudge), which read ``self.scene()`` at fire time so
they survive a session load's scene swap.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QKeyEvent,
    QMouseEvent,
    QNativeGestureEvent,
    QPainter,
    QPainterPath,
    QPainterPathStroker,
    QPen,
    QPolygonF,
    QShortcut,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QGraphicsScene,
    QGraphicsSceneContextMenuEvent,
    QGraphicsSceneMouseEvent,
    QGraphicsView,
    QMenu,
    QWidget,
)

from ...base.acceptors import acceptors_for, source_kinds
from ...base.favorites import Favorites
from ...base.graph import DataEdge
from ...base.groups import boundary_ports, whole_groups
from ...base.nodes.holders import HOLDER_TYPES
from ...base.registries import NODE_REGISTRY
from ...base.templates import TemplateTree
from ...models.graph import GraphModel
from ..favorites_ui import GROUP_FAVORITE_LABEL, favorite_rows, node_favorite_option
from ..keymap import key_sequences
from ..menus import (
    ORDER_ACTIONS,
    action_enablement,
    build_acceptor_menu,
    build_actions_menu,
    build_canvas_menu,
    build_holder_menu,
    build_note_menu,
    load_template_or_report,
)
from ..style import APP, CANVAS_COLORS, METRICS, Z_EDGE, Z_NODE, Z_NOTE
from .card_layout import (
    grid_snap,
    insert_waypoint,
    polyline_crosses,
    remove_waypoint,
    shift_segment,
    snap_point,
    snap_value,
)
from .edge_item import (
    EDGE_STYLE_CHOICES,
    CutLineItem,
    EdgeAnchor,
    EdgeItem,
    EventAnchorItem,
    GhostEdge,
)
from .group_item import GroupBoxItem, GroupCardItem
from .grouping import (
    card_selected,
    collapsed_owner_map,
    context_selection,
    expand_selection,
    hidden_group_ids,
)
from .host_note_item import HostNoteItem
from .node_item import NodeItem, PortDot
from .note_item import NoteItem
from .plotter_item import PlotterItem
from .stacking import (
    NOTE_LIFT,
    StackOrder,
    StackZ,
    compute_z,
    group_entry,
    node_entry,
    selection_entries,
)

#: Registered type name -> the NodeItem subclass its card renders as
#: (keyed by type name, not family -- the Plotter's own family
#: ("plotter") also covers the Pick Point/Pick Mesh/Track Camera event
#: holders, which must render as ordinary rectangular :class:`NodeItem`
#: cards, not circular ``PlotterItem`` ones); absent type names fall
#: back to the ordinary :class:`NodeItem`.  Both Plotter leaves
#: share the one circular card
#: -- :meth:`~.plotter_item.PlotterItem.paint` distinguishes the
#: RTP one with a small caption.
_ITEM_FACTORY: dict[str, type[NodeItem]] = {
    "XYZ Plotter": PlotterItem,
    "RTP Plotter": PlotterItem,
}

if TYPE_CHECKING:
    from ...base.notes import NoteHost
    from ...models.payload import PayloadSummary

__all__ = ["GraphScene", "GraphView"]

#: ``validator(src, dst, port, component, src_port) -> bool | (bool,
#: reason)`` -- injected by the controller; the view never validates
#: itself.  ``src_port`` names an event port for a drag from an event
#: dot (SCHEMA, Plotter); ``None`` for an ordinary data/component drag.
Validator = Callable[[int, int, str, str | None, str | None], object]

#: ``can_deep_copy(node_id) -> bool`` -- injected static deep-copy
#: eligibility reader (``GraphEditingController.can_deep_copy``) for
#: the node context menu's Deep Copy enablement.
CanDeepCopy = Callable[[int], bool]

#: ``() -> (stock, user)`` -- injected :func:`~_pva.views.menus.
#: groups_snapshot` partial for the empty-canvas context menu's
#: Stock ▸ / Saved ▸ submenus; ``None`` skips that menu entirely.
#: Each side is a nested
#: :class:`~_pva.base.templates.TemplateTree`, not a flat mapping --
#: a folder renders as a submenu (:mod:`~_pva.views.menus`'s
#: ``_fill_template_menu``).
TemplatesProvider = Callable[[], tuple[TemplateTree, TemplateTree]]

#: The context-menu / selection target types (a node card, a collapsed
#: group's card, or an expanded group's box).
_ContextTarget = NodeItem | GroupCardItem | GroupBoxItem


def _base_scene_rect() -> QRectF:
    """The square of ``APP["scene_extent"]`` around the origin that every
    scene offers at least (:meth:`GraphScene.grow_scene_rect`)."""
    extent = float(APP["scene_extent"])
    return QRectF(-extent, -extent, 2 * extent, 2 * extent)


class GraphScene(QGraphicsScene):
    """Canvas scene over one :class:`GraphModel`.

    Parameters
    ----------
    graph_model : GraphModel
        The observed graph model; items are built for its current
        contents and kept in sync through its signals.
    validator : callable, optional
        The injected drag-to-connect validator (see module docstring);
        ``None`` treats every drop as tentatively valid (base still
        rejects on connect).
    can_deep_copy : callable, optional
        The injected static deep-copy eligibility reader for the node
        context menu's Deep Copy enablement; ``None`` treats every node
        as eligible (base's own runtime refusal still applies).
    templates_provider : callable, optional
        The injected :data:`TemplatesProvider` for the empty-canvas
        right-click menu's Stock ▸ / Saved ▸ submenus; ``None``
        (the default) falls through to the ordinary rubber-band/no-menu
        behavior on empty canvas.
    parent : QObject, optional
        The usual Qt ownership parent.
    favorites : Favorites, optional
        The favorites store: when given, a node's context menu offers
        its type's Add to / Remove from Favorites toggle, a group's
        offers "Add to Favorites…" (emitting the ``"favorite_group"``
        action key through ``graphActionRequested``), and the
        empty-canvas menu grows a Favorites ▸ submenu.

    Attributes
    ----------
    on_error : callable, optional
        ``on_error(message)`` -- called instead of raising when a
        Stock/Saved entry picked from the canvas menu fails to load
        (malformed or missing); set by the caller (``app.py``, shared
        with the Groups menu's own ``on_error``).
    """

    #: (src id, dst id, port name, component or None, src_port or None)
    #: on ghost drop -- ``src_port`` names an event port for a drag
    #: started from an event dot (SCHEMA, Plotter).
    connectRequested = Signal(int, int, str, object, object)
    #: The selected port changed: ``(node id, role, name)`` or ``None``
    #: (:attr:`selected_port`).
    portSelectionChanged = Signal(object)
    #: (src id, dst id, port name, component or None) from an edge's
    #: context-menu Disconnect -- ``src`` disambiguates a ``multi``
    #: port's several connections into the same ``(port, component)``.
    disconnectRequested = Signal(int, int, str, object)
    #: A group card's expand control, or a group box's collapse
    #: control, was pressed: ``(group id, requested collapsed state)``.
    groupCollapseToggled = Signal(int, bool)
    #: A node card's cache-override radio was pressed (relayed from
    #: every ``NodeItem``'s own signal of the same name): (node id,
    #: requested ``force_cache`` state).
    cacheToggleRequested = Signal(int, bool)
    #: A node card's table icon was pressed (relayed from every
    #: ``NodeItem``'s own signal of the same name): (node id, the
    #: selected component name -- ``""`` for a primitive's own value).
    tableRequested = Signal(int, str)
    #: The node/group context menu's chosen action key (evaluate / copy
    #: / deep_copy / delete / group / ungroup / save_group) -- the same
    #: vocabulary as the parameter pane's Actions dropdown.
    graphActionRequested = Signal(str)
    #: The canvas's Cmd+arrow nudge: (dx, dy) in scene units.
    nudgeRequested = Signal(float, float)
    #: ``portSideRequested(node_id, role, name, side)`` -- the ⌘⌥+arrow
    #: chord: put the selected port on ``side``.
    portSideRequested = Signal(int, str, str, str)
    #: A Nodes-tree entry was picked from the empty-canvas menu:
    #: (type name, scene x, scene y) -- the click position.
    addRequested = Signal(str, float, float)
    #: A Stock/Saved entry was picked from the empty-canvas menu and
    #: loaded successfully: (the parsed Template, scene x, scene y).
    templateRequested = Signal(object, float, float)
    #: A Plotter's right-click "Add Pick Point/Pick Mesh/Track Camera"
    #: context-menu action was picked: (Plotter node id,
    #: holder type name).
    holderRequested = Signal(int, str)
    #: An acceptor menu entry was picked, from an output/component dot's
    #: right-click (or the Connect Menu keyboard shortcut, SCHEMA §
    #: "Canvas right-click menu"): (source node id, picked type name,
    #: destination port name, component or None -- the dot's own
    #: ``Port.component``, applied exactly like a drag would).
    acceptorRequested = Signal(int, str, str, object)
    #: :meth:`set_edge_style` changed the current link style -- the new
    #: style string (a member of :data:`~.edge_item.EDGE_STYLE_CHOICES`).
    edgeStyleChanged = Signal(str)
    #: A node/group/canvas context menu's "Add Note" was picked
    #: (SCHEMA, "Notes"): (host, x, y) -- ``host`` is a
    #: :data:`~_pva.base.notes.NoteHost` pair for a node/group's own
    #: menu, or ``None`` (``x``/``y`` then the absolute scene position)
    #: for the empty-canvas menu's free note.
    noteAddRequested = Signal(object, float, float)
    #: A note's own context menu "Delete Note" was picked, or the
    #: Delete key over selected notes: the note id(s), as a tuple.
    noteDeleteRequested = Signal(object)
    #: A group's own visible frame (card or box) moved, or was just
    #: (re)built: the group id -- :meth:`group_frame_origin` reads the
    #: current corner.  The Canvas tab's whole-group X/Y (group mode)
    #: binds to this.
    groupFrameMoved = Signal(int)
    #: An interactive canvas drag started/moved/ended: a
    #: ``NodeItem`` / ``NoteItem`` press, a
    #: ``GroupBoxItem`` title-band press, or a collapsed
    #: ``GroupCardItem`` press, aggregated here into one coalescing
    #: scope -- ``dragStarted`` carries the dragged ids (the current
    #: selection for a node press already part of it, just that one id
    #: otherwise, or a group's transitive members) and is the app's own
    #: signal to capture the *pre-drag* snapshot (``GraphEditingController.
    #: begin_drag``, before any position write); ``dragMoved`` fires
    #: once, on the drag's first reported position change (just a
    #: "something actually moved" flag -- ``record_drag_move``, so a
    #: plain click's spurious snapshot gets discarded on release);
    #: ``dragEnded`` on release (``end_drag``).
    dragStarted = Signal(object)  # tuple[int, ...]
    dragMoved = Signal()
    dragEnded = Signal()
    #: Cut Connections released over edges: the crossed edges' scene
    #: keys ``(src, dst, port, component, src_port)``, as a tuple.
    cutRequested = Signal(object)
    #: An angled link's segment drag started / first moved / ended
    #: (``GraphEditingController.begin_route_drag`` and friends); the
    #: started signal carries the :class:`~_pva.base.graph.DataEdge`.
    routeDragStarted = Signal(object)
    routeDragMoved = Signal()
    routeDragEnded = Signal()
    #: A double-click added or removed a break point: ``(edge, new
    #: waypoints)`` -- an empty tuple returns the link to its
    #: automatic route.
    routeEditRequested = Signal(object, object)
    #: An edge menu's "Reset path" was picked.
    resetRouteRequested = Signal(object)

    def __init__(
        self,
        graph_model: GraphModel,
        validator: Validator | None = None,
        can_deep_copy: CanDeepCopy | None = None,
        templates_provider: TemplatesProvider | None = None,
        parent: QWidget | None = None,
        favorites: Favorites | None = None,
    ) -> None:
        super().__init__(parent)
        self.graph_model = graph_model
        self._favorites = favorites
        self._validator = validator
        self._can_deep_copy: CanDeepCopy = (
            can_deep_copy if can_deep_copy is not None else (lambda _id: True)
        )
        self._templates_provider = templates_provider
        self.on_error: Callable[[str], None] | None = None
        self._node_items: dict[int, NodeItem] = {}
        self._note_items: dict[int, NoteItem | HostNoteItem] = {}
        #: host -> its note's id (SCHEMA, "Notes": at most one note per
        #: host) -- the reverse lookup :meth:`_reanchor_host` uses.
        self._host_notes: dict[NoteHost, int] = {}
        self._group_cards: dict[int, GroupCardItem] = {}
        self._group_boxes: dict[int, GroupBoxItem] = {}
        #: member id -> owning (collapsed) group id -- recomputed
        #: wholesale on every group change (cheap; avoids incremental
        #: add/remove bookkeeping bugs).
        self._collapsed_owner: dict[int, int] = {}
        self._edge_items: dict[
            tuple[int, int, str, str | None, str | None], EdgeItem
        ] = {}
        #: node id -> the edge items touching it as src or dst:
        #: maintained in :meth:`_on_edge_added` / :meth:`_drop_edge_item`
        #: so :meth:`_update_edges_for_ids` need not scan every edge on
        #: every drag frame.
        self._edges_by_node: dict[int, set[EdgeItem]] = {}
        self._ghost: GhostEdge | None = None
        #: The Cut Connections line while Alt + right-drag is active.
        self._cut: CutLineItem | None = None
        #: An angled link's segment drag in progress: the edge item,
        #: the dragged segment, the route geometry and press position
        #: it started from, and whether it has moved yet.
        self._route_drag: _RouteDrag | None = None
        self._drag_src: tuple[int, str | None, str | None] | None = None
        #: The port picked for the Canvas tab's Port card: ``(node id,
        #: role, name)`` with role ``'input'`` or ``'output'``, or
        #: ``None``.  View-only; never saved.
        self.selected_port: tuple[int, str, str] | None = None
        #: An output dot under the left button and where it went down:
        #: a release over it without movement selects it.
        self._port_press: tuple[PortDot, QPointF] | None = None
        self._sel_guard = False
        #: A title-band group drag in progress (start positions and the
        #: accumulated delta), used for grid snapping.
        self._group_drag: _GroupDrag | None = None
        #: The ids of the interactive drag currently in progress,
        #: or ``None`` outside one; and
        #: whether ``dragMoved`` has already fired for it once (further
        #: moves within the same drag are not re-reported).
        self._dragging_ids: frozenset[int] | None = None
        self._drag_recorded = False
        #: The stacking order (SCHEMA, "Groups" -- Stacking order) and
        #: its last-computed z-values; view-only, rebuilt from scratch
        #: by :meth:`_sync_stacking`, never persisted.
        self._order = StackOrder()
        self._stack_z = StackZ({}, 1.0)
        #: The current link (edge) style -- a member of
        #: :data:`~.edge_item.EDGE_STYLE_CHOICES`; startup default from
        #: ``APP["edge_style"]``, changed live by the Canvas tab's Links
        #: combo (a view preference, never saved in a session).
        self._edge_style = "curved"
        try:
            self.set_edge_style(str(APP["edge_style"]))
        except ValueError as exc:
            warnings.warn(str(exc), stacklevel=2)
        self._base_scene_rect = _base_scene_rect()
        self.setSceneRect(self._base_scene_rect)
        # A node graph is a small, highly dynamic scene: cards resize as
        # ports come and go, edges grow a glow halo while a pass runs,
        # groups are torn down and rebuilt.  Qt's spatial index gains
        # nothing at this item count and depends on every item
        # announcing a bounding-rect change before it happens; a plain
        # linear scan has no such contract to break.
        self.setItemIndexMethod(QGraphicsScene.ItemIndexMethod.NoIndex)

        graph_model.nodeAdded.connect(self._on_node_added)
        graph_model.nodeRemoved.connect(self._on_node_removed)
        graph_model.nodeDirtied.connect(self._on_node_dirtied)
        graph_model.edgeAdded.connect(self._on_edge_added)
        graph_model.edgeRemoved.connect(self._on_edge_removed)
        graph_model.edgeRouteChanged.connect(self._on_edge_route_changed)
        graph_model.groupAdded.connect(self._on_group_added)
        graph_model.groupRemoved.connect(self._on_group_removed)
        graph_model.noteAdded.connect(self._on_note_added)
        graph_model.noteRemoved.connect(self._on_note_removed)
        graph_model.selectionChanged.connect(self._on_model_selection)
        graph_model.selectionChanged.connect(lambda _ids: self._set_selected_port(None))
        self.selectionChanged.connect(self._on_qt_selection)

        # Build items for a pre-populated graph (a loaded session).
        for model in graph_model.node_models():
            self._on_node_added(model.node_id)
        for note_model in graph_model.note_models():
            self._on_note_added(note_model.note_id)
        for edge in graph_model.base.data_edges():
            self._on_edge_added(edge)
        for group in graph_model.base.groups():
            self._wire_group_model(group.id)
        if graph_model.base.groups():
            self._rebuild_all_groups()
        self._sync_stacking()

    # -- public lookups ------------------------------------------------------

    def node_item(self, node_id: int) -> NodeItem | None:
        """The card item for ``node_id`` (hidden members included)."""
        return self._node_items.get(node_id)

    def group_card(self, group_id: int) -> GroupCardItem | None:
        """The card item for ``group_id``, while collapsed."""
        return self._group_cards.get(group_id)

    def group_box(self, group_id: int) -> GroupBoxItem | None:
        """The box item for ``group_id``, while expanded."""
        return self._group_boxes.get(group_id)

    def note_item(self, note_id: int) -> NoteItem | HostNoteItem | None:
        """The item for ``note_id`` (SCHEMA, "Notes")."""
        return self._note_items.get(note_id)

    def selected_note_ids(self) -> tuple[int, ...]:
        """The ids of every currently Qt-selected note (SCHEMA,
        "Notes": a note is Qt-selectable but never enters ``GraphModel.
        selection``, so this is the Delete-key handler's own read of
        the canvas selection)."""
        return tuple(
            item.note_id for item in self._note_items.values() if item.isSelected()
        )

    def display_item(self, node_id: int) -> EdgeAnchor | None:
        """The item currently anchoring ``node_id``'s edges: a member
        proxy on its group's card while collapsed, its own card
        otherwise."""
        owner = self._collapsed_owner.get(node_id)
        if owner is not None:
            card = self._group_cards.get(owner)
            if card is not None:
                return card.proxy(node_id)
        return self._node_items.get(node_id)

    def incoming_edge_items(self, node_id: int) -> list[EdgeItem]:
        """All visible data/component edge items into ``node_id`` (the
        evaluation-feedback animation targets)."""
        return [
            item
            for item in self._edges_by_node.get(node_id, ())
            if item.edge.dst == node_id and item.isVisible()
        ]

    # -- link (edge) style ------------------------------------------------

    @property
    def edge_style(self) -> str:
        """The current link style (a member of
        :data:`~.edge_item.EDGE_STYLE_CHOICES`) -- read live by every
        :class:`~.edge_item.EdgeItem` / :class:`~.edge_item.GhostEdge`
        this scene builds (:meth:`_current_edge_style`)."""
        return self._edge_style

    def set_edge_style(self, style: str) -> None:
        """Set the link style, rebuilding every edge's path and
        emitting :attr:`edgeStyleChanged`.

        A view preference, not a graph edit -- never saved in a
        session.

        Raises
        ------
        ValueError
            If ``style`` is not a member of
            :data:`~.edge_item.EDGE_STYLE_CHOICES`.
        """
        if style not in EDGE_STYLE_CHOICES:
            raise ValueError(
                f"unknown edge style {style!r}; expected one of {EDGE_STYLE_CHOICES}"
            )
        self._edge_style = style
        self._refresh_all_edges()
        self.edgeStyleChanged.emit(style)

    def _current_edge_style(self) -> str:
        """Bound accessor handed to every :class:`~.edge_item.EdgeItem`
        / :class:`~.edge_item.GhostEdge` this scene builds -- avoids a
        fresh per-call lambda in the hot drag-to-connect path."""
        return self._edge_style

    def set_node_payload(self, node_id: int, summary: PayloadSummary | None) -> None:
        """Feed a node's payload description (called after evaluation
        with :func:`~_pva.models.payload.payload_summary` of its
        last payload; ``None`` makes the card collapsed-only)."""
        item = self._node_items.get(node_id)
        if item is not None:
            item.set_payload(summary)

    # -- stacking order (SCHEMA, "Groups" -- Stacking order) ------------------

    def _sync_stacking(self) -> None:
        """Rebuild :attr:`_order` from the live graph's current nodes
        and groups (:meth:`~.stacking.StackOrder.sync`), then reapply
        every item's z-value.  Called at the end of ``__init__`` and
        from :meth:`_rebuild_all_groups`."""
        node_ids = [model.node_id for model in self.graph_model.node_models()]
        self._order.sync(node_ids, self.graph_model.base.groups())
        self.apply_stacking()

    def apply_stacking(self) -> None:
        """Recompute every entry's z-value from the current order
        (:func:`~.stacking.compute_z`) and set it on every live item --
        node cards, group cards/boxes, then every edge (the constant
        ``Z_EDGE``) and every note (derived from its host entry)."""
        self._stack_z = compute_z(self._order, Z_NODE, Z_NOTE)
        z = self._stack_z.z
        for node_id, item in self._node_items.items():
            value = z.get(node_entry(node_id))
            if value is not None:
                item.setZValue(value)
        for group_id, card in self._group_cards.items():
            value = z.get(group_entry(group_id))
            if value is not None:
                card.setZValue(value)
        for group_id, box in self._group_boxes.items():
            value = z.get(group_entry(group_id))
            if value is not None:
                box.setZValue(value)
        for item in self._edge_items.values():
            self._apply_edge_z(item)
        for item in self._note_items.values():
            self._apply_note_z(item)

    def _display_z(self, node_id: int) -> float:
        """The z-value of ``node_id``'s current *visible*
        representation: its owning collapsed group's card while hidden
        inside one (:meth:`display_item`'s own resolution), else its
        own card -- what an edge or note anchored to it should measure
        against."""
        owner = self._collapsed_owner.get(node_id)
        entry = group_entry(owner) if owner is not None else node_entry(node_id)
        return self._stack_z.z.get(entry, Z_NODE)

    def _apply_edge_z(self, item: EdgeItem) -> None:
        """An edge always sits at the constant :data:`~.style.Z_EDGE`,
        beneath the whole ranked band -- beneath every node,
        card, and box, by design; a box's translucent fill
        (``METRICS["group_fill_opacity"]``) keeps an edge crossing
        under it visible anyway, though one fully covered by an
        opaque member card is still hidden, as before."""
        item.setZValue(Z_EDGE)

    def _apply_note_z(self, item: NoteItem | HostNoteItem) -> None:
        """A hosted note rides just above its host entry's own z
        (:data:`~.stacking.NOTE_LIFT`; a node host resolves through its
        *displayed* z, :meth:`_display_z`, same as an edge); a free
        note stays at the fixed :data:`~.style.Z_NOTE`."""
        host = item.model.host
        if host is None:
            item.setZValue(Z_NOTE)
            return
        kind, hid = host
        if kind == "node":
            z = self._display_z(hid)
        else:
            z = self._stack_z.z.get(group_entry(hid), Z_NODE)
        item.setZValue(z + NOTE_LIFT * self._stack_z.unit)

    def restack(self, action: str) -> bool:
        """Apply one stacking-order ``action`` (a member of
        :data:`~_pva.views.menus.ORDER_ACTIONS`) to the current
        selection (:func:`~.stacking.selection_entries`) -- a selection
        covering a whole group moves it as one unit; a partial
        selection reorders only among its own siblings.

        Returns
        -------
        bool
            True iff the order actually changed (:meth:`apply_stacking`
            is only called then).
        """
        graph = self.graph_model.base
        selection = self.graph_model.selection
        whole = whole_groups(graph, selection)
        entries = selection_entries(selection, whole, graph.groups())
        changed = self._order.apply(action, entries)
        if changed:
            self.apply_stacking()
        return changed

    def select_all(self) -> None:
        """Select every node in the graph (``graph.select_all``)
        -- mirrors how :meth:`restack`
        reaches the model."""
        self.graph_model.select_many(
            model.node_id for model in self.graph_model.node_models()
        )

    # -- item construction / teardown: nodes ---------------------------------

    def _on_node_added(self, node_id: int) -> None:
        if node_id in self._node_items:
            return
        model = self.graph_model.node_model(node_id)
        item_cls = _ITEM_FACTORY.get(type(model.base).type_name, NodeItem)
        item = item_cls(model)
        self._node_items[node_id] = item
        self.addItem(item)
        item.moved.connect(self._on_node_item_moved)
        item.expandedChanged.connect(self._on_expanded_changed)
        item.cacheToggled.connect(self.cacheToggleRequested)
        item.tableRequested.connect(self.tableRequested)
        item.dragStarted.connect(self._on_node_drag_started)
        item.dragEnded.connect(self._end_drag)
        model.portsChanged.connect(partial(self._on_node_ports_changed, node_id))
        self._order.ensure(node_entry(node_id), None)
        self.apply_stacking()
        self.grow_scene_rect()

    def grow_scene_rect(self) -> None:
        """Widen the scene so every item stays reachable by scrolling.

        The scene starts as the square of ``APP["scene_extent"]`` around
        the origin; a graph laid out past that square (a long chain, a
        session built far from the origin) would otherwise leave its
        outer cards unreachable.  The rect becomes the union of that
        square and the items' bounding rect padded by
        ``METRICS["fit_pad"]``; it never shrinks back below the base
        square."""
        pad = float(METRICS["fit_pad"])
        items = self.itemsBoundingRect().adjusted(-pad, -pad, pad, pad)
        rect = self._base_scene_rect.united(items)
        if rect != self.sceneRect():
            self.setSceneRect(rect)

    def _on_node_dirtied(self, node_id: int) -> None:
        """Relay of ``Graph.on_dirtied``: a node whose output kind
        depends on its own
        parameters (Read's ``method``/``scales``) may have just
        changed it -- ask the item to re-check and repaint its out-dot
        only when it actually did (:meth:`~.node_item.NodeItem.
        refresh_output_kind`).  A no-op for a hidden group member's
        item (still updated -- collapsing/expanding the group re-reads
        member state) and for nodes with no card yet."""
        item = self._node_items.get(node_id)
        if item is not None:
            item.refresh_output_kind()

    def _on_node_removed(self, node_id: int) -> None:
        for key in [k for k in self._edge_items if node_id in k[:2]]:
            self._drop_edge_item(key)
        item = self._node_items.pop(node_id, None)
        if item is not None:
            self.removeItem(item)
        self._check_selected_port()
        self._order.remove(node_entry(node_id))
        self.apply_stacking()

    # -- item construction / teardown: notes (SCHEMA, "Notes") ---------------

    def _on_note_added(self, note_id: int) -> None:
        if note_id in self._note_items:
            return
        model = self.graph_model.note_model(note_id)
        host = model.host
        item: NoteItem | HostNoteItem
        if host is None:
            item = NoteItem(model)
            item.moved.connect(self._on_note_item_moved)
            item.dragStarted.connect(self._on_note_drag_started)
            item.dragEnded.connect(self._end_drag)
        else:
            item = HostNoteItem(model, partial(self._host_corner, host))
            self._host_notes[host] = note_id
        self._note_items[note_id] = item
        self.addItem(item)
        self._apply_note_z(item)
        self._apply_note_visibility()

    def _on_note_removed(self, note_id: int) -> None:
        item = self._note_items.pop(note_id, None)
        if item is not None:
            host = item.model.host
            if host is not None:
                self._host_notes.pop(host, None)
            item.detach()
            self.removeItem(item)

    def _host_corner(self, host: NoteHost) -> QPointF | None:
        """``host``'s current corner point in scene coordinates, or
        ``None`` while it has no live item -- re-resolved on every call
        (:meth:`~.host_note_item.HostNoteItem.reanchor`) so it survives
        a group rebuild tearing down and recreating the host's own
        card/box (SCHEMA, "Notes")."""
        kind, hid = host
        if kind == "node":
            if hid in self._collapsed_owner:
                return None
            item = self._node_items.get(hid)
            return item.note_corner_scene() if item is not None else None
        box = self._group_boxes.get(hid)
        if box is not None:
            return box.note_corner_scene()
        card = self._group_cards.get(hid)
        return card.note_corner_scene() if card is not None else None

    def _reanchor_host(self, host: NoteHost) -> None:
        """Reanchor ``host``'s note item, if it has one -- a no-op
        otherwise (most nodes/groups host no note)."""
        note_id = self._host_notes.get(host)
        if note_id is None:
            return
        item = self._note_items.get(note_id)
        if isinstance(item, HostNoteItem):
            item.reanchor()

    def _apply_note_visibility(self) -> None:
        """Hide a note whose host is hidden inside a collapsed group
        (a node host directly, or a group host with neither a card nor
        a box currently built -- itself hidden inside a collapsed
        ancestor); a free note is always visible.  Reanchors every
        newly-visible hosted note (its host may have moved, or been
        rebuilt, while hidden).  Called from :meth:`_on_note_added` and
        from :meth:`_rebuild_all_groups`, after :meth:`_apply_group_
        visibility` -- notes are not part of any group's frame."""
        for item in self._note_items.values():
            host = item.model.host
            if host is None:
                item.setVisible(True)
                continue
            kind, hid = host
            if kind == "node":
                visible = hid not in self._collapsed_owner
            else:
                visible = hid in self._group_boxes or hid in self._group_cards
            item.setVisible(visible)
            if visible and isinstance(item, HostNoteItem):
                item.reanchor()

    def _on_edge_added(self, edge: DataEdge) -> None:
        item = EdgeItem(
            edge,
            self.display_item,
            edge_style=self._current_edge_style,
            route=partial(self.graph_model.edge_route, edge),
        )
        self._edge_items[item.key] = item
        self._edges_by_node.setdefault(edge.src, set()).add(item)
        self._edges_by_node.setdefault(edge.dst, set()).add(item)
        self.addItem(item)
        self._apply_edge_visibility(item)
        self._apply_edge_z(item)
        item.update_path()

    def _on_edge_removed(self, edge: DataEdge) -> None:
        self._drop_edge_item(
            (edge.src, edge.dst, edge.port, edge.component, edge.src_port)
        )

    def _on_edge_route_changed(self, edge: DataEdge) -> None:
        item = self._edge_items.get(
            (edge.src, edge.dst, edge.port, edge.component, edge.src_port)
        )
        if item is not None:
            item.update_path()

    def _on_node_ports_changed(self, node_id: int) -> None:
        """A catalog port was exposed or unexposed (or a quiet port
        shown or hidden) on ``node_id``'s node (SCHEMA § parameter
        ports): the node's own
        ``NodeItem`` already rebuilds its dots (subscribed directly to
        ``NodeModel.portsChanged``, ``views/canvas/node_item.py``) --
        this only refits an enclosing group's collapsed boundary dots,
        which also derive from ``Graph.visible_inputs`` (``base/groups.py``'s
        ``boundary_ports``); a no-op for a free (ungrouped) node."""
        self._check_selected_port()
        if self.graph_model.base.group_of(node_id) is not None:
            self._rebuild_all_groups()

    def _drop_edge_item(
        self, key: tuple[int, int, str, str | None, str | None]
    ) -> None:
        item = self._edge_items.pop(key, None)
        if item is not None:
            self._untrack_edge(item.edge.src, item)
            self._untrack_edge(item.edge.dst, item)
            self.removeItem(item)

    def _untrack_edge(self, node_id: int, item: EdgeItem) -> None:
        """Discard ``item`` from ``_edges_by_node[node_id]``, popping the
        entry entirely once it empties -- otherwise a removed node's (or
        a fully disconnected node's) id lingers in the index forever."""
        edges = self._edges_by_node.get(node_id)
        if edges is None:
            return
        edges.discard(item)
        if not edges:
            del self._edges_by_node[node_id]

    # -- item construction / teardown: groups --------------------------------

    def _wire_group_model(self, group_id: int) -> None:
        model = self.graph_model.group_model(group_id)
        model.collapsedChanged.connect(lambda _collapsed: self._rebuild_all_groups())
        model.membersChanged.connect(lambda _members: self._rebuild_all_groups())
        model.portSidesChanged.connect(lambda _in, _out: self._rebuild_all_groups())

    def group_frame_origin(self, group_id: int) -> tuple[float, float] | None:
        """``group_id``'s own visible-frame corner: a collapsed card's
        position, else an expanded box's own position (its top-left,
        ``GroupBoxItem.refit``'s ``setPos``), else ``None`` when the
        group currently draws no item at all (hidden inside a
        collapsed ancestor).  The Canvas tab's whole-group X/Y (group
        mode) reads this."""
        card = self._group_cards.get(group_id)
        if card is not None:
            return (card.x(), card.y())
        box = self._group_boxes.get(group_id)
        if box is not None:
            return (box.x(), box.y())
        return None

    def _on_group_added(self, group_id: int) -> None:
        self._wire_group_model(group_id)
        self._rebuild_all_groups()

    def _on_group_removed(self, group_id: int) -> None:
        self._rebuild_all_groups()

    def _teardown_group_items(self, group_id: int) -> None:
        card = self._group_cards.pop(group_id, None)
        if card is not None:
            card.detach()
            self.removeItem(card)
        box = self._group_boxes.pop(group_id, None)
        if box is not None:
            box.detach()
            self.removeItem(box)

    def _rebuild_all_groups(self) -> None:
        """Rebuild every group's card/box from scratch (SCHEMA,
        "Groups": nesting).

        Any group change (add/remove/collapse toggle/membership) can
        alter the owner map, ancestor box frames, descendant
        visibility, and z-ordering all at once, so a full rebuild is
        simplest and correct -- group counts stay in the tens, so this
        is cheap.  Torn down and rebuilt under the selection guard
        (hiding/removing items makes Qt deselect them and emit its own
        ``selectionChanged`` synchronously, which would otherwise
        collapse the model selection); built **deepest first**,
        skipping every :func:`~.grouping.hidden_group_ids` entry (a
        group nested inside a collapsed ancestor draws no item at all)
        -- an expanded box's frame (:meth:`_frame_rects`) includes its
        own children's card/box rects, so those must already exist by
        the time it is built.  :meth:`_sync_stacking` runs here too
        (SCHEMA, "Groups" -- Stacking order): any group change can also
        move entries between containers.
        """
        self._sel_guard = True
        try:
            for group_id in [*self._group_cards, *self._group_boxes]:
                self._teardown_group_items(group_id)
            graph = self.graph_model.base
            groups = graph.groups()
            self._collapsed_owner = collapsed_owner_map(groups)
            hidden = hidden_group_ids(groups)
            for group in sorted(groups, key=lambda g: -graph.depth_of_group(g.id)):
                if group.id in hidden:
                    continue
                self._build_group_item(group.id)
            self._apply_group_visibility()
            self._apply_note_visibility()
            self._sync_stacking()
            self._refresh_all_edges()
        finally:
            self._sel_guard = False
        self._on_model_selection(self.graph_model.selection)
        for group_id in [*self._group_cards, *self._group_boxes]:
            self.groupFrameMoved.emit(group_id)

    def _build_group_item(self, group_id: int) -> None:
        """Build the card (collapsed) or box (expanded) for one group,
        assuming it is not hidden and every deeper group it may nest
        already has its own item (:meth:`_rebuild_all_groups`'s
        deepest-first order)."""
        graph = self.graph_model.base
        group_model = self.graph_model.group_model(group_id)
        group = graph.group(group_id)
        if group_model.collapsed:
            members = [
                self.graph_model.node_model(mid)
                for mid in sorted(graph.all_members(group_id))
            ]
            boundary = boundary_ports(graph, group)
            card = GroupCardItem(group_model, members, boundary)
            self._group_cards[group_id] = card
            self.addItem(card)
            card.moved.connect(self._on_group_card_moved)
            card.dragStarted.connect(self._on_group_card_drag_started)
            card.dragEnded.connect(self._end_drag)
            # Deferred: the toggle rebuilds every group item, destroying
            # the very card whose mouse handler emitted the click -- Qt
            # must finish dispatching that press before the card goes.
            card.expandClicked.connect(
                lambda gid=group_id: QTimer.singleShot(
                    0, lambda: self.groupCollapseToggled.emit(gid, False)
                )
            )
        else:
            members = [
                self.graph_model.node_model(mid) for mid in sorted(group.members)
            ]
            box = GroupBoxItem(
                group_model,
                members,
                self._frame_rects(group_id),
                on_select=self._on_group_band_pressed,
                on_drag=self._drag_group,
                on_drag_end=self._end_drag,
            )
            self._group_boxes[group_id] = box
            self.addItem(box)
            box.collapseClicked.connect(
                lambda gid=group_id: QTimer.singleShot(
                    0, lambda: self.groupCollapseToggled.emit(gid, True)
                )
            )

    def _member_rects(
        self, member_ids: Iterable[int]
    ) -> list[tuple[float, float, float, float]]:
        rects = []
        for mid in member_ids:
            item = self._node_items.get(mid)
            if item is not None:
                rect = item.sceneBoundingRect()
                rects.append((rect.x(), rect.y(), rect.width(), rect.height()))
        return rects

    def _frame_rects(self, group_id: int) -> list[tuple[float, float, float, float]]:
        """An expanded box's frame source rects: its direct members'
        own ``NodeItem`` rects, plus each direct child group's own
        card/box ``sceneBoundingRect()`` (SCHEMA, "Groups": a nested
        group is one visual unit inside its parent's box, whichever
        form it currently renders as)."""
        graph = self.graph_model.base
        group = graph.group(group_id)
        rects = self._member_rects(sorted(group.members))
        for child_id in graph.children_of(group_id):
            item = self._group_cards.get(child_id) or self._group_boxes.get(child_id)
            if item is not None:
                rect = item.sceneBoundingRect()
                rects.append((rect.x(), rect.y(), rect.width(), rect.height()))
        return rects

    def _fit_group_chain(self, group_id: int) -> None:
        """Refit ``group_id``'s box (if it has one -- a collapsed
        group's card is not fit, it is fully derived elsewhere) and
        every ancestor's box, outward, on a member move/expand or a
        card move: an inner box growing/moving changes its own
        ``sceneBoundingRect()``, which the next box out includes as one
        of its own :meth:`_frame_rects`.  Also reanchors every entry's
        own hosted note along the chain (SCHEMA, "Notes"), whether it
        currently renders as a box or a card."""
        graph = self.graph_model.base
        gid: int | None = group_id
        while gid is not None and graph.has_group(gid):
            box = self._group_boxes.get(gid)
            if box is not None:
                box.refit(self._frame_rects(gid))
                self.groupFrameMoved.emit(gid)
            self._reanchor_host(("group", gid))
            gid = graph.parent_of(gid)

    def _apply_group_visibility(self) -> None:
        hidden = set(self._collapsed_owner)
        for node_id, item in self._node_items.items():
            item.setVisible(node_id not in hidden)

    def _select_group(self, group_id: int) -> None:
        """A ``GroupBoxItem`` title-band press: select every transitive
        member (SCHEMA, "Groups")."""
        members = self.graph_model.base.all_members(group_id)
        self.graph_model.select_many(sorted(members))

    def _on_group_band_pressed(self, group_id: int) -> None:
        """A ``GroupBoxItem`` title-band press (before any drag):
        select every member (:meth:`_select_group`), then arm move-
        coalescing over the whole group."""
        self._select_group(group_id)
        members = self.graph_model.base.all_members(group_id)
        self._begin_drag(members)
        self._group_drag = self._group_drag_state(members)

    def _group_drag_state(self, members: Iterable[int]) -> _GroupDrag:
        """The members' start positions for a title-band drag, with an
        empty accumulated delta."""
        origin = {
            member_id: tuple(self.graph_model.node_model(member_id).position)
            for member_id in members
        }
        return _GroupDrag(origin, 0.0, 0.0)

    def _drag_group(self, group_id: int, dx: float, dy: float) -> None:
        """A ``GroupBoxItem`` title-band drag delta: shift every
        transitive member's position -- their own ``NodeItem.moved``
        signals do the edge re-path and box refit
        (:meth:`_on_node_item_moved`), and a nested collapsed card
        re-syncs its own position from its members the same way.

        With node snapping active the deltas accumulate from the
        drag's start positions and each member lands on
        ``origin + accumulated``, snapped to the grid."""
        members = self.graph_model.base.all_members(group_id)
        spacing = grid_snap("nodes")
        if spacing is None:
            for member_id in members:
                model = self.graph_model.node_model(member_id)
                mx, my = model.position
                model.set_position(mx + dx, my + dy)
            if self._group_drag is not None:
                self._group_drag.dx += dx
                self._group_drag.dy += dy
            return
        drag = self._group_drag
        if drag is None:
            drag = self._group_drag = self._group_drag_state(members)
        drag.dx += dx
        drag.dy += dy
        for member_id, (ox, oy) in drag.origin.items():
            model = self.graph_model.node_model(member_id)
            model.set_position(*snap_point(ox + drag.dx, oy + drag.dy, spacing))

    def drop_point(self, pos: QPointF) -> QPointF:
        """``pos`` snapped to the grid when node snapping is active (the
        add-at-cursor placement), else unchanged."""
        spacing = grid_snap("nodes")
        if spacing is None:
            return pos
        return QPointF(*snap_point(pos.x(), pos.y(), spacing))

    # -- interactive drag move-coalescing -------------------------------------

    def _on_node_drag_started(self, node_id: int) -> None:
        """A ``NodeItem`` press: arm move-coalescing over the whole
        current selection when the pressed node is part of it (Qt
        drags a multi-selection together), else just this node."""
        selection = self.graph_model.selection
        ids = selection if node_id in selection else (node_id,)
        self._begin_drag(ids)

    def _on_note_drag_started(self, note_id: int) -> None:
        """A free ``NoteItem`` press: arm move-coalescing over just
        this note (notes are never part of ``GraphModel.selection``,
        SCHEMA "Notes")."""
        self._begin_drag((note_id,))

    def _on_group_card_drag_started(self, group_id: int) -> None:
        """A collapsed ``GroupCardItem`` press: arm move-coalescing over
        the whole (transitive) group -- selection is Qt's own (the card
        is ``ItemIsSelectable``), unlike ``GroupBoxItem``'s unselectable
        title band."""
        self._begin_drag(self.graph_model.base.all_members(group_id))

    def _begin_drag(self, ids: Iterable[int]) -> None:
        self._dragging_ids = frozenset(ids)
        self._drag_recorded = False
        self.dragStarted.emit(tuple(sorted(self._dragging_ids)))

    def _end_drag(self, *_args: object) -> None:
        """The drag's release -- accepts (and ignores) an optional
        group id, so it doubles as ``GroupBoxItem``'s ``on_drag_end``
        callback and as a bare-signal ``dragEnded`` slot."""
        self._group_drag = None
        if self._dragging_ids is not None:
            self._dragging_ids = None
            self._drag_recorded = False
            self.dragEnded.emit()

    def _report_drag_move(self) -> None:
        """The drag's first reported position change: emit
        ``dragMoved`` once per drag (further calls before
        :meth:`_end_drag` are no-ops) -- a no-op outside an armed drag
        (a programmatic move, e.g. a structural undo/redo restore)."""
        if self._dragging_ids is None or self._drag_recorded:
            return
        self._drag_recorded = True
        self.dragMoved.emit()

    # -- selection sync (both ways) -----------------------------------------

    def _on_qt_selection(self) -> None:
        if self._sel_guard:
            return
        self._sel_guard = True
        try:
            node_ids: list[int] = []
            card_ids: list[int] = []
            # A selected NoteItem simply falls through this loop
            # unmatched (SCHEMA, "Notes": Qt-selectable, but a note
            # never enters GraphModel.selection) -- selected_note_ids()
            # is the Delete-key handler's own read of it.
            for item in self.selectedItems():
                if isinstance(item, GroupCardItem):
                    card_ids.append(item.group_id)
                elif isinstance(item, NodeItem):
                    node_ids.append(item.node_id)
            card_groups = {
                gid: frozenset(m.node_id for m in card.members)
                for gid, card in self._group_cards.items()
            }
            expanded = expand_selection(card_ids, card_groups)
            seen: set[int] = set()
            ids: list[int] = []
            for node_id in [*node_ids, *sorted(expanded)]:
                if node_id not in seen:
                    seen.add(node_id)
                    ids.append(node_id)
            self.graph_model.select_many(ids)
        finally:
            self._sel_guard = False

    def _on_model_selection(self, ids: tuple[int, ...]) -> None:
        if self._sel_guard:
            return
        self._sel_guard = True
        try:
            self.clearSelection()
            for node_id in ids:
                if node_id in self._collapsed_owner:
                    continue  # a hidden member selects its card, below
                item = self._node_items.get(node_id)
                if item is not None:
                    item.setSelected(True)
            for card in self._group_cards.values():
                if card_selected((m.node_id for m in card.members), ids):
                    card.setSelected(True)
        finally:
            self._sel_guard = False

    # -- geometry upkeep -----------------------------------------------------

    def _on_node_item_moved(self, node_id: int) -> None:
        self._report_drag_move()
        self._update_edges_for_ids({node_id})
        self._reanchor_host(("node", node_id))
        group = self.graph_model.base.group_of(node_id)
        if group is not None:
            self._fit_group_chain(group.id)
        self.grow_scene_rect()

    def _on_note_item_moved(self, _note_id: int) -> None:
        self._report_drag_move()
        self.grow_scene_rect()

    def _on_group_card_moved(self, group_id: int) -> None:
        card = self._group_cards.get(group_id)
        if card is None:
            return
        self._report_drag_move()
        self._update_edges_for_ids({m.node_id for m in card.members})
        self._fit_group_chain(group_id)
        self.groupFrameMoved.emit(group_id)
        self.grow_scene_rect()

    def _on_expanded_changed(self, node_id: int, _expanded: bool) -> None:
        self._update_edges_for_ids({node_id})
        self._reanchor_host(("node", node_id))
        group = self.graph_model.base.group_of(node_id)
        if group is not None:
            self._fit_group_chain(group.id)

    def _update_edges_for_ids(self, ids: set[int]) -> None:
        touched: set[EdgeItem] = set()
        for node_id in ids:
            touched |= self._edges_by_node.get(node_id, set())
        for item in touched:
            item.update_path()

    def _refresh_all_edges(self) -> None:
        for item in self._edge_items.values():
            self._apply_edge_visibility(item)
            item.update_path()

    def _apply_edge_visibility(self, item: EdgeItem) -> None:
        src_owner = self._collapsed_owner.get(item.edge.src)
        dst_owner = self._collapsed_owner.get(item.edge.dst)
        internal = src_owner is not None and src_owner == dst_owner
        item.setVisible(not internal)

    # -- context menus: node/group actions, edge disconnect ------------------

    def _target_at(
        self, scene_pos: QPointF
    ) -> NoteItem | HostNoteItem | _ContextTarget | None:
        """The single topmost note/node/card/box (title band only) item
        under ``scene_pos`` -- one walk over ``items(scene_pos)`` so
        hit-testing matches paint order exactly (SCHEMA, "Groups" --
        Stacking order): the first ``NoteItem``/``HostNoteItem``/
        ``NodeItem``/``GroupCardItem`` hit wins outright; the first
        ``GroupBoxItem`` hit wins only inside its own title band -- a
        body hit returns ``None`` outright rather than falling through
        to whatever is lower.  (:meth:`_edge_at` looks past a box body
        instead, for the edge Disconnect menu, consistent with the
        module docstring.)"""
        for item in self.items(scene_pos):
            if isinstance(item, (NoteItem, HostNoteItem, NodeItem, GroupCardItem)):
                return item
            if isinstance(item, GroupBoxItem):
                local = item.mapFromScene(scene_pos)
                if item._title_rect().contains(local):
                    return item
                return None
        return None

    def _edge_at(self, scene_pos: QPointF) -> EdgeItem | None:
        """The topmost edge item under ``scene_pos``, unless a note,
        node, or collapsed card covers it.

        A ``GroupBoxItem`` never blocks: by the time this is called,
        :meth:`_target_at` has already claimed a title-band hit, so any
        box this walk reaches is a body hit -- and a group box's body
        is translucent (SCHEMA, "Groups" -- Stacking order), so an edge
        drawn through it (edges sit at a constant Z beneath every box)
        is exactly what a right-click there should reach. Only the
        opaque items -- nodes, cards, notes -- hide an edge stacked
        beneath them."""
        for item in self.items(scene_pos):
            if isinstance(item, (NoteItem, HostNoteItem, NodeItem, GroupCardItem)):
                return None
            if isinstance(item, GroupBoxItem):
                continue
            if isinstance(item, EdgeItem):
                return item
        return None

    def _edge_menu(self, item: EdgeItem) -> QMenu:
        """The edge's right-click menu: Disconnect, and Reset path
        (enabled only while the edge carries a route)."""
        menu = QMenu()
        menu.addAction("Disconnect")
        reset = menu.addAction("Reset path")
        reset.setEnabled(self.graph_model.edge_route(item.edge) is not None)
        return menu

    def _context_ids(self, item: _ContextTarget) -> tuple[int, ...]:
        if isinstance(item, NodeItem):
            return (item.node_id,)
        if isinstance(item, GroupBoxItem):
            # A box's own `.members` are direct only (its visible member
            # cards); a right-click on its title band selects the whole
            # transitive subtree, consistent with GroupCardItem (whose
            # `.members` are already transitive) and with _select_group's
            # left-click behavior.
            return tuple(sorted(self.graph_model.base.all_members(item.group_id)))
        return tuple(sorted(m.node_id for m in item.members))

    def _any_grouped(self, selection: Iterable[int]) -> bool:
        graph = self.graph_model.base
        return any(
            nid in graph and graph.group_of(nid) is not None for nid in selection
        )

    def contextMenuEvent(  # noqa: N802 (Qt API)
        self, event: QGraphicsSceneContextMenuEvent
    ) -> None:
        if event.modifiers() & Qt.KeyboardModifier.AltModifier:
            # Alt + right press starts a Cut Connections drag; macOS
            # opens the context menu on the press itself.
            event.accept()
            return
        port = self._port_at(event.scenePos())
        if port is not None:
            menu = self._acceptor_menu_for(port)
            if menu is not None:
                menu.exec(event.screenPos())
                event.accept()
                return
        target = self._target_at(event.scenePos())
        if isinstance(target, (NoteItem, HostNoteItem)):
            note = target
            menu = build_note_menu(
                partial(self.noteDeleteRequested.emit, (note.note_id,))
            )
            menu.exec(event.screenPos())
            event.accept()
            return
        node = target
        if node is not None:
            ids = context_selection(self._context_ids(node), self.graph_model.selection)
            if ids is not None:
                self.graph_model.select_many(ids)
            selection = self.graph_model.selection
            # A Plotter, alone selected, additionally offers "Add Pick
            # Point/Pick Mesh/Track Camera" -- the context-menu
            # counterpart of Nodes ▸ Plotter ▸ Events -- and, when it is
            # not already the main one, "Set as Main Plotter":
            # the right-click already selected it above,
            # so no further card-specific plumbing is needed.
            holder_types: tuple[str, ...] = ()
            on_holder: Callable[[str], None] | None = None
            main_plotter_candidate = False
            if isinstance(node, PlotterItem) and selection == (node.node_id,):
                holder_types = HOLDER_TYPES
                on_holder = partial(self.holderRequested.emit, node.node_id)
                main_plotter_candidate = (
                    node.node_id != self.graph_model.base.main_plotter_id
                )
            enablement = action_enablement(
                len(selection),
                any(self._can_deep_copy(nid) for nid in selection),
                self._any_grouped(selection),
                main_plotter_candidate=main_plotter_candidate,
            )
            # "Add Note"/"Delete Note" (SCHEMA, "Notes"): a node's own
            # card, or a group's own card/box, may each host at most
            # one note.
            on_note, note_present = self._host_note_option(node)
            favorite_kwargs: dict[str, Any] = {}
            if self._favorites is not None:
                if isinstance(node, NodeItem):
                    type_name = type(
                        self.graph_model.node_model(node.node_id).base
                    ).type_name
                    label, callback = node_favorite_option(self._favorites, type_name)
                else:
                    label = GROUP_FAVORITE_LABEL
                    callback = partial(self.graphActionRequested.emit, "favorite_group")
                favorite_kwargs = {"on_favorite": callback, "favorite_label": label}
            # Parentless, like the edge Disconnect menu below: a scene
            # is not a QWidget, and exec() blocks while the local ref
            # keeps the menu alive.
            menu = build_actions_menu(
                enablement,
                self.graphActionRequested.emit,
                None,
                holder_types=holder_types,
                on_holder=on_holder,
                on_note=on_note,
                note_present=note_present,
                **favorite_kwargs,
            )
            menu.exec(event.screenPos())
            event.accept()
            return
        item = self._edge_at(event.scenePos())
        if item is not None:
            menu = self._edge_menu(item)
            chosen = menu.exec(event.screenPos())
            edge = item.edge
            if chosen is not None and chosen.text() == "Disconnect":
                self.disconnectRequested.emit(
                    edge.src, edge.dst, edge.port, edge.component
                )
            elif chosen is not None and chosen.text() == "Reset path":
                self.resetRouteRequested.emit(edge)
            event.accept()
            return
        # Empty canvas: the Nodes tree + Stock ▸ / Saved ▸, plus
        # "Add Note" and "Optimize Layout",
        # anchored at the click position -- falls through to the
        # ordinary rubber-band/no-menu behavior without an injected
        # provider.
        if self._templates_provider is None:
            super().contextMenuEvent(event)
            return
        pos = event.scenePos()
        stock, user = self._templates_provider()
        favorite_kwargs = {}
        if self._favorites is not None:
            favorite_nodes, favorite_groups = favorite_rows(
                self._favorites, NODE_REGISTRY, stock, user
            )
            favorite_kwargs = {
                "favorite_nodes": favorite_nodes,
                "favorite_groups": [(label, path) for _k, label, path in favorite_groups],
                "favorites_shown": True,
            }
        menu = build_canvas_menu(
            NODE_REGISTRY,
            lambda type_name: self._on_canvas_add(type_name, pos.x(), pos.y()),
            lambda path: self._on_canvas_template(path, pos.x(), pos.y()),
            stock,
            user,
            None,
            on_note=lambda: self.noteAddRequested.emit(None, pos.x(), pos.y()),
            on_layout=lambda: self.graphActionRequested.emit("optimize_layout"),
            **favorite_kwargs,
        )
        menu.exec(event.screenPos())
        event.accept()

    def _host_note_option(
        self, target: _ContextTarget
    ) -> tuple[Callable[[], None], bool]:
        """The node/group context menu's "Add Note"/"Delete Note"
        option (SCHEMA, "Notes"): ``(callback, note already present)``
        -- :func:`~_pva.views.menus.build_actions_menu` labels the
        entry from ``note_present``; the callback itself emits
        whichever of ``noteAddRequested``/``noteDeleteRequested``
        applies. The note id is captured here, when the menu is
        built, which is safe because ``menu.exec`` blocks until the
        user picks an entry."""
        host: NoteHost = (
            ("node", target.node_id)
            if isinstance(target, NodeItem)
            else ("group", target.group_id)
        )
        note = self.graph_model.base.note_of(host)
        note_id = note.id if note is not None else None
        return partial(self._on_host_note, host, note_id), note is not None

    def _on_host_note(self, host: NoteHost, note_id: int | None) -> None:
        """Emit the add or delete request for one node/group's own
        note entry (SCHEMA, "Notes"): ``x``/``y`` are unused for a
        hosted note (its placement is entirely derived from its host),
        so ``(0.0, 0.0)`` is a harmless placeholder."""
        if note_id is None:
            self.noteAddRequested.emit(host, 0.0, 0.0)
        else:
            self.noteDeleteRequested.emit((note_id,))

    def _on_canvas_add(self, type_name: str, x: float, y: float) -> None:
        self.addRequested.emit(type_name, x, y)

    def _on_canvas_template(self, path: Path, x: float, y: float) -> None:
        tmpl = load_template_or_report(path, self.on_error)
        if tmpl is not None:
            self.templateRequested.emit(tmpl, x, y)

    # -- drag-to-connect -----------------------------------------------------

    def _port_at(self, scene_pos: QPointF) -> PortDot | None:
        for item in self.items(scene_pos):
            if isinstance(item, PortDot):
                return item
        return None

    def _selected_dot(self) -> PortDot | None:
        """The dot :attr:`selected_port` names, if it is still drawn."""
        if self.selected_port is None:
            return None
        node_id, role, name = self.selected_port
        item = self._node_items.get(node_id)
        if item is None or not item.isVisible():
            return None
        if role == "input":
            return item.in_ports.get(name)
        return item.out_port

    def _set_selected_port(self, selection: tuple[int, str, str] | None) -> None:
        """Select ``selection`` (``None`` clears), moving the ring and
        emitting :attr:`portSelectionChanged` on a change."""
        if selection == self.selected_port:
            return
        old = self._selected_dot()
        if old is not None:
            old.set_selected(False)
        self.selected_port = selection
        new = self._selected_dot()
        if new is not None:
            new.set_selected(True)
        self.portSelectionChanged.emit(selection)

    def _check_selected_port(self) -> None:
        """Clear the selection when its node left the graph or its dot is
        no longer drawn; otherwise redraw the ring on the (possibly
        rebuilt) dot."""
        if self.selected_port is None:
            return
        dot = self._selected_dot()
        if dot is None:
            self._set_selected_port(None)
        else:
            dot.set_selected(True)

    def _selectable_port(self, port: PortDot) -> bool:
        """Whether ``port`` can be picked for the Port card: an input
        or the ordinary output of a node whose card honors port sides."""
        if port.role not in ("input", "output") or self._event_name(port) is not None:
            return False
        if port.node_id not in self._node_items:
            return False
        return self.graph_model.node_model(port.node_id).supports_port_sides

    def _pick_port(self, port: PortDot) -> None:
        """Select ``port`` (and its node, which the Port card follows)."""
        if self.graph_model.selection != (port.node_id,):
            self.graph_model.select_many([port.node_id])
        self._set_selected_port((port.node_id, port.role, port.name))

    def _event_name(self, port: PortDot) -> str | None:
        """``port.name`` if it names a declared event of its owning
        node (an event dot, not the ordinary single output dot -- both
        share ``role == 'output'``), else None."""
        if port.role != "output":
            return None
        if port.node_id not in self.graph_model.base:
            return None
        node = self.graph_model.base.node(port.node_id)
        return port.name if port.name in node.events else None

    def _acceptor_menu_for(self, port: PortDot) -> QMenu | None:
        """The acceptor menu for one output/component dot (SCHEMA §
        "Canvas right-click menu"), or ``None`` when ``port`` does not
        qualify -- a plain input dot, an event dot (the Plotter keeps
        its own holder menu there, :meth:`_event_name`), a dot whose
        owning node has left the graph, or one with no matching
        acceptor at all.  Shared by :meth:`contextMenuEvent`,
        :meth:`open_acceptor_menu_for_selection`, and the tests; the
        returned menu is never executed here."""
        if port.role not in ("output", "component"):
            return None
        if self._event_name(port) is not None:
            return None
        graph = self.graph_model.base
        if port.node_id not in graph:
            return None
        node_id = port.node_id
        component = port.name if port.role == "component" else None
        kinds = source_kinds(graph.node(node_id), component)
        matches = acceptors_for(kinds, NODE_REGISTRY)
        if not matches:
            return None

        def _on_pick(type_name: str, port_name: str) -> None:
            self.acceptorRequested.emit(node_id, type_name, port_name, component)

        return build_acceptor_menu(matches, NODE_REGISTRY, _on_pick)

    def open_acceptor_menu_for_selection(self, view: GraphView) -> bool:
        """Open the acceptor menu at the selected node's output dot --
        the Connect Menu keyboard shortcut's own entry point (SCHEMA §
        "Canvas right-click menu").

        A no-op (``False``) unless exactly one node is selected, it is
        not hidden inside a collapsed group, and its display item
        carries an output dot (a Leaf has none).  A selected Plotter
        opens its holder menu instead
        (:func:`~_pva.views.menus.build_holder_menu`) -- the keyboard
        counterpart of :meth:`contextMenuEvent`'s own Plotter block;
        any other node defers to :meth:`_acceptor_menu_for` (``False``
        when it finds nothing to offer).  The menu opens at the dot's
        own anchor, mapped to a global point the same way
        :meth:`~._open_palette`-style callers do.
        """
        selection = self.graph_model.selection
        if len(selection) != 1:
            return False
        node_id = selection[0]
        if node_id in self._collapsed_owner:
            return False
        item = self.display_item(node_id)
        out_port = getattr(item, "out_port", None)
        if out_port is None:
            return False
        if isinstance(item, PlotterItem):
            menu = build_holder_menu(
                HOLDER_TYPES, partial(self.holderRequested.emit, node_id)
            )
        else:
            menu = self._acceptor_menu_for(out_port)
            if menu is None:
                return False
        point = view.viewport().mapToGlobal(view.mapFromScene(out_port.anchor()))
        menu.exec(point)
        return True

    def _port_normal(self, port: PortDot, event_name: str | None) -> QPointF:
        """The outward normal a ghost edge should leave ``port`` along
        -- mirrors
        :meth:`~.edge_item.EdgeItem.update_path`'s own source-normal
        resolution, via the same :meth:`display_item` the edge pathway
        uses (so a collapsed group's boundary dot resolves through its
        member proxy exactly like a real edge would)."""
        item = self.display_item(port.node_id)
        if item is None:
            return QPointF(1.0, 0.0)
        if event_name is not None and isinstance(item, EventAnchorItem):
            return item.event_normal(event_name)
        if port.role == "component":
            return item.component_normal(port.name)
        return item.output_normal()

    def _verdict(self, dst: PortDot) -> bool:
        """The live validation verdict for dropping the current drag on
        ``dst`` (via the injected validator; permissive without one)."""
        if self._drag_src is None:
            return False
        if self._validator is None:
            return True
        src_id, component, src_port = self._drag_src
        result = self._validator(src_id, dst.node_id, dst.name, component, src_port)
        if isinstance(result, tuple):
            return bool(result[0])
        return bool(result)

    def _input_dots(self) -> list[PortDot]:
        # Every declared input dot is real and always-visible (SCHEMA §
        # parameter ports) -- the only visibility filter left
        # is the item's own (a collapsed group hides its members' cards
        # entirely).
        dots = [
            dot
            for item in self._node_items.values()
            if item.isVisible()
            for dot in item.in_ports.values()
        ]
        dots.extend(
            dot for card in self._group_cards.values() for dot in card.in_dots.values()
        )
        return dots

    def _clear_highlights(self) -> None:
        for dot in self._input_dots():
            dot.set_highlight(False)

    def mousePressEvent(  # noqa: N802 (Qt API)
        self, event: QGraphicsSceneMouseEvent
    ) -> None:
        port = self._port_at(event.scenePos())
        self._port_press = None
        if event.button() == Qt.MouseButton.LeftButton:
            if port is not None and port.role == "input" and self._selectable_port(port):
                self._pick_port(port)
                event.accept()
                return
            if port is not None and port.role == "output" and self._selectable_port(port):
                self._port_press = (port, QPointF(event.scenePos()))
            self._set_selected_port(None)
        if (
            port is not None
            and port.role in ("output", "component")
            and event.button() == Qt.MouseButton.LeftButton
        ):
            src_port = self._event_name(port)
            component = (
                port.name if port.role == "component" and src_port is None else None
            )
            self._drag_src = (port.node_id, component, src_port)
            self._ghost = GhostEdge(
                port.anchor(),
                self._port_normal(port, src_port),
                edge_style=self._current_edge_style,
            )
            self._ghost.set_free_end(event.scenePos())
            self.addItem(self._ghost)
            # Compatible ports highlight while dragging (Rule 1 via the
            # injected validator).
            for dot in self._input_dots():
                if dot.node_id != port.node_id:
                    dot.set_highlight(self._verdict(dot))
            event.accept()
            return
        alt = bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
        if (
            port is None
            and alt
            and event.button() == Qt.MouseButton.RightButton
            and self._target_at(event.scenePos()) is None
        ):
            self._cut = CutLineItem(event.scenePos())
            self.addItem(self._cut)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and port is None and not alt:
            hit = self._segment_hit(event.scenePos())
            if hit is not None:
                item, (seg_index, _orientation) = hit
                geometry = item.geometry
                assert geometry is not None
                self._route_drag = _RouteDrag(
                    item, seg_index, geometry, QPointF(event.scenePos())
                )
                self.routeDragStarted.emit(item.edge)
                event.accept()
                return
        super().mousePressEvent(event)

    def _segment_hit(
        self, scene_pos: QPointF
    ) -> tuple[EdgeItem, tuple[int, str]] | None:
        """The angled edge and draggable segment under ``scene_pos``
        (nothing but the canvas or an edge there), else ``None``."""
        if self._target_at(scene_pos) is not None:
            return None
        item = self._edge_at(scene_pos)
        return None if item is None else self._segment_pair(item, scene_pos)

    @staticmethod
    def _segment_pair(
        item: EdgeItem, scene_pos: QPointF
    ) -> tuple[EdgeItem, tuple[int, str]] | None:
        segment = item.segment_at(scene_pos)
        return None if segment is None else (item, segment)

    def mouseMoveEvent(  # noqa: N802 (Qt API)
        self, event: QGraphicsSceneMouseEvent
    ) -> None:
        if self._ghost is not None:
            self._ghost.set_free_end(event.scenePos())
            dst = self._port_at(event.scenePos())
            if dst is not None and dst.role == "input":
                self._ghost.set_verdict(self._verdict(dst))
            else:
                self._ghost.set_verdict(None)
            event.accept()
            return
        if self._cut is not None:
            self._cut.set_end(event.scenePos())
            self._update_cut_preview()
            event.accept()
            return
        if self._route_drag is not None:
            drag = self._route_drag
            delta = event.scenePos() - drag.press
            dx, dy = delta.x(), delta.y()
            spacing = grid_snap("links")
            if spacing is not None:
                x0, y0 = drag.geometry.points[drag.segment]
                dx = snap_value(x0 + dx, spacing) - x0
                dy = snap_value(y0 + dy, spacing) - y0
            shifted = shift_segment(
                drag.item.waypoints(), drag.geometry, drag.segment, dx, dy
            )
            if not drag.moved:
                drag.moved = True
                self.routeDragMoved.emit()
            self.graph_model.set_edge_route(drag.item.edge, shifted)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(  # noqa: N802 (Qt API)
        self, event: QGraphicsSceneMouseEvent
    ) -> None:
        if self._ghost is not None:
            drag_src = self._drag_src
            self.removeItem(self._ghost)
            self._ghost = None
            self._drag_src = None
            self._clear_highlights()
            dst = self._port_at(event.scenePos())
            press, self._port_press = self._port_press, None
            if (
                press is not None
                and dst is press[0]
                and (event.scenePos() - press[1]).manhattanLength() < 4.0
            ):
                self._pick_port(dst)
            elif drag_src is not None and dst is not None and dst.role == "input":
                src_id, component, src_port = drag_src
                self.connectRequested.emit(
                    src_id, dst.node_id, dst.name, component, src_port
                )
            event.accept()
            return
        if self._cut is not None:
            self._cut.set_end(event.scenePos())
            keys = tuple(item.key for item in self._crossed_edges())
            self._end_cut()
            if keys:
                self.cutRequested.emit(keys)
            event.accept()
            return
        if self._route_drag is not None:
            self._route_drag = None
            self.routeDragEnded.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(  # noqa: N802 (Qt API)
        self, event: QGraphicsSceneMouseEvent
    ) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.scenePos()
            target = self._target_at(pos)
            item = self._edge_at(pos) if target is None else None
            if item is not None and item.geometry is not None:
                waypoints = item.waypoints()
                index = item.waypoint_at(pos)
                if index is not None:
                    edited = remove_waypoint(waypoints, index)
                else:
                    segment = item.segment_at(pos)
                    point = (pos.x(), pos.y())
                    spacing = grid_snap("links")
                    if spacing is not None:
                        point = snap_point(*point, spacing)
                    edited = (
                        None
                        if segment is None
                        else insert_waypoint(waypoints, item.geometry, segment[0], point)
                    )
                if edited is not None:
                    self.routeEditRequested.emit(item.edge, tuple(edited))
                    event.accept()
                    return
            if target is None and item is None:
                gid = self._box_at(pos)
                if gid is not None:
                    QTimer.singleShot(
                        0, lambda: self.groupCollapseToggled.emit(gid, True)
                    )
                    event.accept()
                    return
        super().mouseDoubleClickEvent(event)

    def _box_at(self, scene_pos: QPointF) -> int | None:
        """The id of the innermost expanded group box whose frame
        contains ``scene_pos``, or ``None``."""
        best: tuple[float, int] | None = None
        for gid, box in self._group_boxes.items():
            rect = box._card_rect()
            if rect.contains(box.mapFromScene(scene_pos)):
                area = rect.width() * rect.height()
                if best is None or area < best[0]:
                    best = (area, gid)
        return None if best is None else best[1]

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 (Qt API)
        if event.key() == Qt.Key.Key_Escape and self._cancel_gestures():
            event.accept()
            return
        super().keyPressEvent(event)

    # -- cut connections / route drags -----------------------------------------

    def _visible_edges(self) -> list[EdgeItem]:
        return [item for item in self._edge_items.values() if item.isVisible()]

    def _crossed_edges(self) -> list[EdgeItem]:
        """The visible edges the cut line currently crosses."""
        cut = self._cut
        if cut is None:
            return []
        line = cut.line()
        c0, c1 = (line.x1(), line.y1()), (line.x2(), line.y2())
        thin = QPainterPathStroker()
        thin.setWidth(1.0)
        cut_path = QPainterPath(QPointF(*c0))
        cut_path.lineTo(QPointF(*c1))
        cut_shape = thin.createStroke(cut_path)
        crossed: list[EdgeItem] = []
        for item in self._visible_edges():
            polyline = item.cut_polyline
            if polyline is not None:
                hit = polyline_crosses(polyline, c0, c1)
            else:
                hit = thin.createStroke(item.path()).intersects(cut_shape)
            if hit:
                crossed.append(item)
        return crossed

    def _update_cut_preview(self) -> None:
        crossed = {id(item) for item in self._crossed_edges()}
        for item in self._edge_items.values():
            item.set_cut_preview(id(item) in crossed)

    def _end_cut(self) -> None:
        if self._cut is not None:
            self.removeItem(self._cut)
            self._cut = None
        for item in self._edge_items.values():
            item.set_cut_preview(False)

    def _cancel_gestures(self) -> bool:
        """Abort an active cut or segment drag (Escape); True if one
        was active."""
        if self._cut is not None:
            self._end_cut()
            return True
        if self._route_drag is not None:
            drag = self._route_drag
            self._route_drag = None
            edge = drag.item.edge
            if edge in self.graph_model.base.data_edges():
                self.graph_model.set_edge_route(edge, drag.start_waypoints)
            self.routeDragEnded.emit()
            return True
        return False


class _GroupDrag:
    """State of one title-band group drag: each member's start position
    and the delta accumulated since the press."""

    __slots__ = ("origin", "dx", "dy")

    def __init__(
        self, origin: dict[int, tuple[float, float]], dx: float, dy: float
    ) -> None:
        self.origin = origin
        self.dx = dx
        self.dy = dy


class _RouteDrag:
    """State of one angled-link segment drag (see
    :attr:`GraphScene._route_drag`)."""

    __slots__ = ("item", "segment", "geometry", "press", "moved", "start_waypoints")

    def __init__(
        self, item: EdgeItem, segment: int, geometry: Any, press: QPointF
    ) -> None:
        self.item = item
        self.segment = segment
        self.geometry = geometry
        self.press = press
        self.moved = False
        #: The route the drag began from (``None`` = automatic), for
        #: Escape to restore.
        self.start_waypoints = item.waypoints() or None


def _is_trackpad_scroll(event: QWheelEvent) -> bool:
    """True for a trackpad/Magic-Mouse scroll, False for a mouse wheel.

    Keys on phase / pixel delta, not device type: a synthesized wheel
    event with a ``ScrollUpdate`` phase still reports
    ``device().type() == Mouse``, but real macOS trackpads and the
    Magic Mouse set phase (and usually pixel delta); Windows precision
    touchpads set phase with a null pixel delta.
    """
    return (
        event.phase() != Qt.ScrollPhase.NoScrollPhase or not event.pixelDelta().isNull()
    )


def _scroll_delta(event: QWheelEvent) -> QPoint:
    """The pan delta for a trackpad scroll: ``pixelDelta()`` when the
    device reports it, else ``angleDelta()`` as a documented fallback
    (touchpads that report phase but no pixels) with angle units used
    as pixels."""
    pixel = event.pixelDelta()
    return pixel if not pixel.isNull() else event.angleDelta()


def _fire_graph_action(view: GraphView, action: str) -> None:
    scene = view.scene()
    if isinstance(scene, GraphScene):
        scene.graphActionRequested.emit(action)


def _fire_nudge(view: GraphView, ux: float, uy: float, far: bool) -> None:
    """Emit a nudge along the unit direction ``(ux, uy)``: one grid cell
    (``NUDGE_FAR_CELLS`` with ``far``) while node snapping is active,
    else :data:`NUDGE_STEP` (:data:`NUDGE_FAR_STEP`)."""
    scene = view.scene()
    if isinstance(scene, GraphScene):
        spacing = grid_snap("nodes")
        if spacing is None:
            step = NUDGE_FAR_STEP if far else NUDGE_STEP
        else:
            step = spacing * (NUDGE_FAR_CELLS if far else 1)
        scene.nudgeRequested.emit(ux * step, uy * step)


def _fire_port_side(view: GraphView, side: str) -> None:
    """Request the selected port's side; a silent no-op with no port
    selected or a non-:class:`GraphScene` scene."""
    scene = view.scene()
    if isinstance(scene, GraphScene) and scene.selected_port is not None:
        scene.portSideRequested.emit(*scene.selected_port, side)


def _fire_select_all(view: GraphView) -> None:
    scene = view.scene()
    if isinstance(scene, GraphScene):
        scene.select_all()


#: The ``graphActionRequested`` keys installed as live ``QShortcut``\ s
#: on :class:`GraphView`: the Actions-menu's own copies of these seven
#: carry no shortcut, so a press never fires twice.
_GRAPH_ACTION_SHORTCUTS: tuple[str, ...] = (
    *ORDER_ACTIONS,
    "copy",
    "deep_copy",
    "optimize_layout",
)


#: Nudge step in scene units (the Canvas tab's X/Y unit) and its
#: Shift-held multiple.
NUDGE_STEP = 1.0
NUDGE_FAR_STEP = 10.0
#: The Shift-held nudge in grid cells while node snapping is active.
NUDGE_FAR_CELLS = 5

#: Nudge command id -> (unit dx, unit dy, far); canvas y grows downward.
_NUDGE_DELTAS: tuple[tuple[str, float, float, bool], ...] = (
    ("graph.nudge_left", -1.0, 0.0, False),
    ("graph.nudge_right", 1.0, 0.0, False),
    ("graph.nudge_up", 0.0, -1.0, False),
    ("graph.nudge_down", 0.0, 1.0, False),
    ("graph.nudge_left_far", -1.0, 0.0, True),
    ("graph.nudge_right_far", 1.0, 0.0, True),
    ("graph.nudge_up_far", 0.0, -1.0, True),
    ("graph.nudge_down_far", 0.0, 1.0, True),
)

#: Port-side command id -> the side it selects.
_PORT_SIDE_COMMANDS: tuple[tuple[str, str], ...] = (
    ("graph.port_left", "left"),
    ("graph.port_right", "right"),
    ("graph.port_up", "top"),
    ("graph.port_down", "bottom"),
)


def install_view_shortcuts(view: GraphView) -> tuple[QShortcut, ...]:
    """Install every live ``QShortcut`` :class:`GraphView` owns
    directly: the stacking-order commands plus copy / deep_copy /
    optimize_layout (:data:`_GRAPH_ACTION_SHORTCUTS`, SCHEMA "Groups"
    -- Stacking order), ``graph.select_all``, ``view.reset``, and the
    eight ``graph.nudge_*`` arrow chords (:data:`_NUDGE_DELTAS`) and
    the four ``graph.port_*`` port-side chords
    (:data:`_PORT_SIDE_COMMANDS`), which use widget-with-children
    context so they fire only with the canvas focused.

    ``view.zoom_in``/``view.zoom_out``/``view.fit_selection``/
    ``view.fit_all`` moved to ``QAction``s on the View menu
    (``views/view_menu.py``) -- a ``QAction`` and a ``GraphView``
    ``QShortcut`` bound to the same sequence would be ambiguous and
    neither would fire, so those four are no longer installed here.
    ``view.reset`` has no menu entry and stays a GraphView-only
    shortcut.

    Each slot reads ``view.scene()`` (or calls ``view`` itself, for
    ``view.reset``) at fire time rather than closing over a scene
    reference, so the bindings keep working across a session load's
    scene swap (``GraphView.setScene`` -- :class:`PvaMainWindow` builds
    a fresh :class:`GraphScene` on every load); the graph-action,
    select-all, nudge, and port-side slots are a silent no-op when the current
    scene is not (yet) a :class:`GraphScene`.  Called once, from
    :meth:`GraphView.__init__`.
    """
    shortcuts: list[QShortcut] = []
    for action in _GRAPH_ACTION_SHORTCUTS:
        for sequence in key_sequences(f"graph.{action}"):
            shortcut = QShortcut(sequence, view)
            shortcut.activated.connect(partial(_fire_graph_action, view, action))
            shortcuts.append(shortcut)
    for command, ux, uy, far in _NUDGE_DELTAS:
        for sequence in key_sequences(command):
            shortcut = QShortcut(sequence, view)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(partial(_fire_nudge, view, ux, uy, far))
            shortcuts.append(shortcut)
    for command, side in _PORT_SIDE_COMMANDS:
        for sequence in key_sequences(command):
            shortcut = QShortcut(sequence, view)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(partial(_fire_port_side, view, side))
            shortcuts.append(shortcut)
    for sequence in key_sequences("graph.select_all"):
        shortcut = QShortcut(sequence, view)
        shortcut.activated.connect(partial(_fire_select_all, view))
        shortcuts.append(shortcut)
    for sequence in key_sequences("view.reset"):
        shortcut = QShortcut(sequence, view)
        shortcut.activated.connect(view.reset_view)
        shortcuts.append(shortcut)
    return tuple(shortcuts)


class GraphView(QGraphicsView):
    """Zoomable, pannable view over a :class:`GraphScene`.

    A trackpad two-finger scroll pans the canvas (pixel-accurate,
    momentum included); Ctrl (⌘ on macOS) flips it to zoom instead,
    or -- with ``APP["scroll_pans"]`` set to ``False`` -- trackpad
    scroll zooms and Ctrl+scroll pans.  A pinch (native zoom gesture)
    always zooms about the cursor.  A plain mouse wheel always zooms,
    proportionally to the number of notches.  Middle-drag switches to
    hand panning.  The rubber band selects only items fully contained
    in the drawn rectangle (``ContainsItemShape``,
    set once here -- the drag-mode restores elsewhere in this module
    leave selection mode untouched).

    :attr:`zoomChanged` (the canvas bar's zoom spin) fires
    on every scale change from any source -- wheel, pinch,
    :meth:`set_zoom_percent`, or :meth:`reset_view` -- always clamped
    to ``APP["zoom_min_pct"]`` / ``["zoom_max_pct"]``.
    """

    #: The current zoom, as a percent (``transform().m11() * 100``),
    #: after any scale change.
    zoomChanged = Signal(float)

    def __init__(self, scene: GraphScene, parent: QWidget | None = None) -> None:
        super().__init__(scene, parent)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        self.setRubberBandSelectionMode(Qt.ItemSelectionMode.ContainsItemShape)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(QBrush(QColor(CANVAS_COLORS["background"])))
        self._view_shortcuts = install_view_shortcuts(self)

    # -- background ------------------------------------------------------------

    def drawBackground(  # noqa: N802 (Qt API)
        self, painter: QPainter, rect: QRectF
    ) -> None:
        """The canvas fill (``setBackgroundBrush``) plus a fine dot
        grid, toggled by ``APP["show_grid"]`` and skipped once zoomed
        out past ``METRICS["grid_min_scale"]`` (a solid-fill wash of
        dots at that point, not a helpful grid)."""
        super().drawBackground(painter, rect)
        if not APP["show_grid"]:
            return
        if self.transform().m11() < float(METRICS["grid_min_scale"]):
            return
        spacing = float(METRICS["grid_spacing"])
        left = math.floor(rect.left() / spacing) * spacing
        top = math.floor(rect.top() / spacing) * spacing
        points: list[QPointF] = []
        x = left
        while x < rect.right():
            y = top
            while y < rect.bottom():
                points.append(QPointF(x, y))
                y += spacing
            x += spacing
        if not points:
            return
        pen = QPen(QColor(CANVAS_COLORS["grid_dot"]), float(METRICS["grid_dot_size"]))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.drawPoints(QPolygonF(points))

    # -- navigation ----------------------------------------------------------

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802 (Qt API)
        ctrl = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        if _is_trackpad_scroll(event):
            if bool(APP["scroll_pans"]) != ctrl:
                self._pan_by(_scroll_delta(event))
            elif event.phase() != Qt.ScrollPhase.ScrollMomentum:
                self._zoom_by_notches(event.angleDelta().y() / 120.0)
        else:
            self._zoom_by_notches(event.angleDelta().y() / 120.0)
        event.accept()

    def viewportEvent(self, event: QEvent) -> bool:  # noqa: N802 (Qt API)
        if (
            isinstance(event, QNativeGestureEvent)
            and event.gestureType() == Qt.NativeGestureType.ZoomNativeGesture
        ):
            self._zoom_by(1.0 + event.value())
            event.accept()
            return True
        return super().viewportEvent(event)

    def _pan_by(self, delta: QPoint) -> None:
        hbar = self.horizontalScrollBar()
        vbar = self.verticalScrollBar()
        hbar.setValue(hbar.value() - delta.x())
        vbar.setValue(vbar.value() - delta.y())

    def _zoom_by_notches(self, notches: float) -> None:
        if notches:
            step = float(APP["zoom_step"])
            self._zoom_by(step**notches)

    def _zoom_by(self, factor: float) -> None:
        """Scale by ``factor`` about the cursor (wheel/pinch), clamped
        to the zoom-percent bounds; emits :attr:`zoomChanged`."""
        if factor <= 0:
            return
        current = self.transform().m11()
        if current <= 0:
            return
        target = self._clamp_scale(current * factor)
        applied = target / current
        if applied != 1.0:
            self.scale(applied, applied)
        self.zoomChanged.emit(self.zoom_percent())

    @staticmethod
    def _clamp_scale(scale: float) -> float:
        lo = float(APP["zoom_min_pct"]) / 100.0
        hi = float(APP["zoom_max_pct"]) / 100.0
        return max(lo, min(hi, scale))

    def zoom_percent(self) -> float:
        """The current zoom, as a percent (``100`` = 1:1)."""
        return self.transform().m11() * 100.0

    def set_zoom_percent(self, pct: float) -> None:
        """Set the zoom to ``pct`` percent, clamped to ``APP[
        "zoom_min_pct"]``/``["zoom_max_pct"]``, scaling about the view
        centerc (not the cursor -- there may be no cursor over the view
        for a bar-driven edit); emits :attr:`zoomChanged`."""
        current = self.transform().m11()
        if current <= 0:
            return
        target = self._clamp_scale(float(pct) / 100.0)
        factor = target / current
        if factor != 1.0:
            self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
            try:
                self.scale(factor, factor)
            finally:
                self.setTransformationAnchor(
                    QGraphicsView.ViewportAnchor.AnchorUnderMouse
                )
        self.zoomChanged.emit(self.zoom_percent())

    def scene_pos_under_cursor(self) -> tuple[float, float] | None:
        """The scene position under the mouse cursor, or ``None`` when
        the cursor sits outside this view's viewport.

        The point is grid-snapped while node snapping is active
        (:meth:`GraphScene.drop_point`).

        Used by ``app.py``'s ``_open_palette`` / ``_on_add_node`` so a
        keyboard-triggered add lands under the cursor when it is over
        the canvas, and cascades otherwise.  Deliberately does **not**
        try to detect an in-progress menu click here: Qt hides a menu
        *before* ``QAction.triggered``
        fires, so ``QApplication.activePopupWidget()`` already reads
        ``None`` inside the handler and cannot distinguish a menu pick
        from a keyboard shortcut -- that detection lives in
        ``views/menus.py``'s ``build_add_menu`` instead (an
        ``aboutToHide``-driven click tracker).
        """
        viewport = self.viewport()
        local = viewport.mapFromGlobal(QCursor.pos())
        if not viewport.rect().contains(local):
            return None
        scene_pos = self.mapToScene(local)
        scene = self.scene()
        if isinstance(scene, GraphScene):
            scene_pos = scene.drop_point(scene_pos)
        return (scene_pos.x(), scene_pos.y())

    def reset_view(self) -> None:
        """Reset to identity scale (100 %) and centerc on the scene's
        items (the origin, with no items); emits :attr:`zoomChanged`."""
        self.resetTransform()
        scene = self.scene()
        if scene is not None and scene.items():
            self.centerOn(scene.itemsBoundingRect().center())
        else:
            self.centerOn(0.0, 0.0)
        self.zoomChanged.emit(self.zoom_percent())

    def fit_all(self) -> None:
        """Fit every item on the canvas into the viewport (Canvas tab
        "Fit all" / ``Ctrl+Shift+-``): ``fitInView``
        over ``itemsBoundingRect()`` padded by ``METRICS["fit_pad"]``,
        aspect ratio kept -- falls back to :meth:`reset_view` when the
        scene has no items.  ``fitInView`` picks whatever scale fits,
        bypassing the ordinary zoom-percent bounds, so the result is
        re-clamped (:meth:`_clamp_after_fit`) immediately after; emits
        :attr:`zoomChanged` either way."""
        scene = self.scene()
        if scene is None or not scene.items():
            self.reset_view()
            return
        pad = float(METRICS["fit_pad"])
        rect = scene.itemsBoundingRect().adjusted(-pad, -pad, pad, pad)
        self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)
        self._clamp_after_fit(float(APP["zoom_max_pct"]))

    def fit_selection(self) -> None:
        """Fit the scene's selected items into the viewport (Canvas
        tab "Fit selection" / ``Ctrl+Shift+=``): the union of ``item.
        sceneBoundingRect()`` over ``scene.selectedItems()`` -- nodes,
        group cards/boxes, notes, whatever is Qt-selected and visible
        -- padded by ``METRICS["fit_pad"]`` like :meth:`fit_all`, aspect
        ratio kept.  Falls back to :meth:`fit_all` when nothing is
        selected (or there is no scene).  Capped at ``APP[
        "fit_selection_max_pct"]`` (on top of the ordinary ``[
        "zoom_max_pct"]`` ceiling) via :meth:`_clamp_after_fit`, so
        fitting a single small node does not blow it up to the full
        800 % zoom bound; emits :attr:`zoomChanged` either way."""
        scene = self.scene()
        items = scene.selectedItems() if scene is not None else []
        if not items:
            self.fit_all()
            return
        rect = items[0].sceneBoundingRect()
        for item in items[1:]:
            rect = rect.united(item.sceneBoundingRect())
        pad = float(METRICS["fit_pad"])
        rect = rect.adjusted(-pad, -pad, pad, pad)
        self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)
        hi_pct = min(float(APP["zoom_max_pct"]), float(APP["fit_selection_max_pct"]))
        self._clamp_after_fit(hi_pct)

    def _clamp_after_fit(self, hi_pct: float) -> None:
        """Re-clamp the scale a ``fitInView`` call just set (it
        bypasses the ordinary zoom-percent bounds) to ``[zoom_min_pct,
        hi_pct]``; emits :attr:`zoomChanged`.  Shared by :meth:`fit_all`
        (``hi_pct = zoom_max_pct``) and :meth:`fit_selection` (``hi_pct
        = min(zoom_max_pct, fit_selection_max_pct)``).

        The corrective ``scale()`` is anchored at the view center, not
        the cursor (same rationale/pattern as :meth:`set_zoom_percent`):
        ``fitInView`` already centered the viewport on the fitted rect,
        and this view's default anchor is ``AnchorUnderMouse`` (wheel/
        pinch zoom) -- left alone, a clamp that actually fires would
        re-scale about wherever the OS cursor happens to be instead,
        drifting the fitted rect off-center."""
        current = self.transform().m11()
        if current > 0:
            lo = float(APP["zoom_min_pct"]) / 100.0
            hi = hi_pct / 100.0
            target = max(lo, min(hi, current))
            applied = target / current
            if applied != 1.0:
                self.setTransformationAnchor(
                    QGraphicsView.ViewportAnchor.AnchorViewCenter
                )
                try:
                    self.scale(applied, applied)
                finally:
                    self.setTransformationAnchor(
                        QGraphicsView.ViewportAnchor.AnchorUnderMouse
                    )
        self.zoomChanged.emit(self.zoom_percent())

    def zoom_in(self) -> None:
        """Step the zoom in by one ``APP["zoom_step"]`` factor
        (``Ctrl+=``, Shortcuts page "Zoom In") -- the same step size as one
        wheel notch, anchored at the viewport center
        (:meth:`set_zoom_percent`, which already clamps and emits
        :attr:`zoomChanged`)."""
        step = float(APP["zoom_step"])
        self.set_zoom_percent(self.zoom_percent() * step)

    def zoom_out(self) -> None:
        """Step the zoom out by one ``APP["zoom_step"]`` factor
        (``Ctrl+-``, Shortcuts page "Zoom Out") -- see :meth:`zoom_in`."""
        step = float(APP["zoom_step"])
        self.set_zoom_percent(self.zoom_percent() / step)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.MiddleButton:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        super().mouseReleaseEvent(event)
        if event.button() == Qt.MouseButton.MiddleButton:
            self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)

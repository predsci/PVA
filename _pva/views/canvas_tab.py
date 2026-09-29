"""The Canvas tab: the selected node's position/port-side placement,
canvas-wide zoom controls, and the shared node-actions dropdown
(SCHEMA, "GUI surfaces") -- one pane of the dockable bottom panes'
tabbed Metrics/Canvas/Camera group (:class:`~_pva.views.pane_docks.
PaneDocks`).

:class:`CanvasTab` is a self-wiring, pyvista-free widget: for a plain
node selection it reads :class:`~_pva.models.graph.GraphModel`
selection and :class:`~_pva.models.node.NodeModel` state directly and
writes back only through model setters (``set_position`` /
``set_port_sides``); for a whole-group selection (below) it instead
routes every edit through the injected ``editing`` controller
(:class:`~_pva.controllers.editing.GraphEditingController`) --
``move_group`` / ``set_group_port_sides`` -- never a member
``NodeModel`` directly.  It drives :class:`~_pva.views.canvas.scene.
GraphView`'s zoom API (``zoom_percent`` / ``set_zoom_percent`` /
``reset_view`` / ``fit_all`` / ``fit_selection`` / ``zoomChanged``) --
never ``base`` directly, matching every other view.  Its Actions dropdown (Evaluate / Run Graph / Copy /
Deep Copy / Delete / Group / Ungroup / Save Group…, SCHEMA "Copying" +
"Groups" + "Auto execution") is
the vocabulary :mod:`~_pva.views.menus` shares with the canvas node
context menu -- moved here from the (now action-free)
:class:`~_pva.views.panes.ParameterPane` header.  The Run button and
Auto switch sit alongside it in the top button row (below).

Selection rules (per-node port sides):

- The X/Y position fields are enabled and live-editable only while
  **exactly one** node is selected (blank/disabled otherwise).
- The Inputs/Outputs side combos act on **every** selected node at
  once (each keeping its own other side), enabled only while at least
  one node is selected and every selected node's
  ``NodeModel.supports_port_sides`` is True (a Plotter's fixed
  circular card has no such combo); when the selection's own sides
  disagree, the combo shows blank (``setCurrentIndex(-1)``).
- With nothing selected, every node control is disabled.
- **Group mode**: a selection that exactly matches a
  whole group (``PaneDocks.render_selection``'s
  ``SelectionDisplay.kind == "group"``, snapshotted against the live
  selection so a stale display from a later selection change is
  ignored) drives the **group as a unit** instead of its flattened
  member ids: X/Y is the group's own visible frame corner (collapsed
  card's or expanded box's top-left, ``GraphScene.
  group_frame_origin``) and moves every transitive member by the
  delta (``editing.move_group``); the side combos set the **group's
  own** boundary-port sides (``editing.set_group_port_sides``),
  editable in both collapse states.  A partial selection, or an
  expanded 1-member group, keeps the ordinary node-selection behavior
  above.

:meth:`CanvasTab.set_graph_model` rebinds the tab onto a fresh
``GraphModel`` after a session load (``PaneDocks.rebind``) -- the
predecessor ``CanvasBar`` was never rebound (a latent bug this class
fixes); it also clears any group-mode state (a fresh graph carries no
selection).
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterable
from typing import TYPE_CHECKING

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from superqt import QToggleSwitch

from ..models.graph import GraphModel
from ..models.node import NodeModel
from .canvas.edge_item import EDGE_STYLE_CHOICES
from .cards import ParamCard, card_row, card_stack
from .canvas.scene import GraphScene, GraphView
from .menus import action_enablement, build_actions_menu
from .spinboxes import CompactDoubleSpinBox, CompactSpinBox
from .style import (
    APP,
    apply_pane_margins,
    compact_combo,
    pack_row,
)

if TYPE_CHECKING:
    from ..controllers.editing import GraphEditingController, SelectionDisplay
    from ..models.group import GroupModel

__all__ = ["CanvasTab"]

#: The four port-placement sides, in combo-box order, paired with their
#: display label -- both the Inputs and Outputs combo list all four
#: (either port kind may sit on any side).
_SIDE_ITEMS: tuple[tuple[str, str], ...] = (
    ("left", "Left"),
    ("top", "Top"),
    ("right", "Right"),
    ("bottom", "Bottom"),
)

#: The Links combo's entries, in order -- kept in sync with
#: :data:`~.canvas.edge_item.EDGE_STYLE_CHOICES` (asserted below).
_LINK_ITEMS: tuple[tuple[str, str], ...] = (
    ("curved", "Curved"),
    ("angled", "Angled"),
    ("straight", "Straight"),
)
assert tuple(value for value, _label in _LINK_ITEMS) == EDGE_STYLE_CHOICES


def _muted_label(text: str, parent: QWidget) -> QLabel:
    label = QLabel(text, parent)
    label.setProperty("role", "muted")
    return label


class CanvasTab(QWidget):
    """The Canvas tab: a top button row (the Actions dropdown, Reset
    view, Fit all, Focus, Run, Auto), then node position/port-side
    controls, zoom, and link style -- each a boxed card
    (:mod:`~_pva.views.cards`, the Parameter pane's row style).

    Signals
    -------
    graphActionRequested(str)
        The Actions dropdown, plus the Run button: the pressed action's
        key -- ``evaluate`` / ``run`` / ``copy`` / ``deep_copy`` /
        ``delete`` / ``group`` / ``ungroup`` / ``save_group`` (SCHEMA,
        "Copying" + "Groups") -- routed by the app over the current
        selection (``run`` ignores it: it evaluates every stale node).
        The canvas node context menu (:class:`~_pva.views.canvas.scene.
        GraphScene`) emits the same-shaped signal independently.
    autoExecuteToggled(bool)
        The Auto switch flipped by the user; the app routes this to
        :meth:`~_pva.controllers.viewport.ViewportController.
        set_auto_evaluate`.

    Parameters
    ----------
    graph_model : GraphModel
        The observable graph adapter this tab reads the selection and
        every :class:`~_pva.models.node.NodeModel` from.
    view : GraphView
        The canvas view this tab's zoom controls drive.
    editing : GraphEditingController, optional
        The controller group-mode edits route through
        (``move_group`` / ``set_group_port_sides``); without one
        (headless tests), a selection that would otherwise be group
        mode falls back to ordinary node-selection behavior.
    parent : QWidget, optional
        The usual Qt ownership parent.
    """

    graphActionRequested = Signal(str)
    autoExecuteToggled = Signal(bool)

    def __init__(
        self,
        graph_model: GraphModel,
        view: GraphView,
        parent: QWidget | None = None,
        *,
        editing: GraphEditingController | None = None,
    ) -> None:
        super().__init__(parent)
        self._graph_model = graph_model
        self._view = view
        self._editing = editing
        self._selected_models: tuple[NodeModel, ...] = ()
        self._current_model: NodeModel | None = None
        #: The parameter pane's rendering decision for the current
        #: selection (``set_selection_display``), and the live
        #: selection it was computed against -- group mode only
        #: applies while the two still agree (the firing-order guard,
        #: module docstring).
        self._display: SelectionDisplay | None = None
        self._display_selection: tuple[int, ...] | None = None
        #: The group model currently driving group mode, or ``None``.
        self._group_model: GroupModel | None = None
        self._updating = False
        self._updating_zoom = False
        self._actions_enablement: dict[str, bool] = action_enablement(0, False)
        #: The scene the Links combo drives, or ``None`` under a plain
        #: ``QGraphicsScene`` (tests) -- the combo is disabled then.
        self._scene: GraphScene | None = None

        content = QWidget(self)
        stack = card_stack(content)
        #: The boxed rows by key (``position`` / ``ports`` / ``zoom`` /
        #: ``links``), in stack order below the button row.
        self.cards: dict[str, ParamCard] = {}

        #: The top button row (Actions, Reset view, Fit all, Focus) --
        #: a bare packed row above the cards.
        self.buttons_row = buttons_row = QHBoxLayout()
        self.actions_button = QToolButton(content)
        self.actions_button.setText("Actions")
        self.actions_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self._rebuild_actions_menu()
        self.reset_button = QToolButton(content)
        self.reset_button.setText("Reset view")
        self.reset_button.setToolTip("Reset Canvas View")
        self.fit_button = QToolButton(content)
        self.fit_button.setText("Fit all")
        self.fit_button.setToolTip("Fit Canvas to Graph")
        #: Drives ``GraphView.fit_selection``.
        self.fit_selection_button = QToolButton(content)
        self.fit_selection_button.setText("Focus")
        self.fit_selection_button.setToolTip("Fit Canvas to Selection")
        #: Explicit "run everything stale now" -- ignores :attr:`
        #: autoExecuteToggled` entirely (SCHEMA, Auto execution).
        self.run_button = QToolButton(content)
        self.run_button.setText("Run")
        self.run_button.setToolTip("Run Graph (evaluate everything stale now)")
        #: The Auto execution switch (transient, on at every launch).
        self.auto_switch = QToggleSwitch("Auto", content)
        self.auto_switch.setToolTip(
            "Auto Execution: evaluate automatically when the graph changes"
        )
        buttons_row.addWidget(self.actions_button)
        buttons_row.addWidget(self.reset_button)
        buttons_row.addWidget(self.fit_button)
        buttons_row.addWidget(self.fit_selection_button)
        buttons_row.addWidget(self.run_button)
        buttons_row.addWidget(self.auto_switch)
        pack_row(buttons_row)
        stack.addLayout(buttons_row)

        position_row = QHBoxLayout()
        self.x_spin = CompactDoubleSpinBox(content)
        self.y_spin = CompactDoubleSpinBox(content)
        extent = float(APP["scene_extent"])
        for spin in (self.x_spin, self.y_spin):
            spin.setDecimals(0)
            spin.setRange(-extent, extent)
        position_row.addWidget(_muted_label("X", content))
        position_row.addWidget(self.x_spin)
        position_row.addWidget(_muted_label("Y", content))
        position_row.addWidget(self.y_spin)
        pack_row(position_row)
        self.cards["position"] = card_row("Position", position_row, content)
        stack.addWidget(self.cards["position"])

        ports_row = QHBoxLayout()
        self.input_combo = QComboBox(content)
        self.output_combo = QComboBox(content)
        for combo in (self.input_combo, self.output_combo):
            for side, text in _SIDE_ITEMS:
                combo.addItem(text, side)
            compact_combo(combo)
        ports_row.addWidget(_muted_label("Inputs", content))
        ports_row.addWidget(self.input_combo)
        ports_row.addWidget(_muted_label("Outputs", content))
        ports_row.addWidget(self.output_combo)
        pack_row(ports_row)
        self.cards["ports"] = card_row("Ports", ports_row, content)
        stack.addWidget(self.cards["ports"])

        self.zoom_spin = CompactSpinBox(content)
        self.zoom_spin.setSuffix(" %")
        self.zoom_spin.setRange(int(APP["zoom_min_pct"]), int(APP["zoom_max_pct"]))
        self.zoom_spin.setSingleStep(10)
        self.cards["zoom"] = card_row("Zoom", self.zoom_spin, content)
        stack.addWidget(self.cards["zoom"])

        self.links_combo = QComboBox(content)
        for value, text in _LINK_ITEMS:
            self.links_combo.addItem(text, value)
        compact_combo(self.links_combo)
        self.cards["links"] = card_row("Links", self.links_combo, content)
        stack.addWidget(self.cards["links"])
        stack.addStretch(1)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)

        layout = QVBoxLayout(self)
        apply_pane_margins(layout)
        layout.addWidget(scroll)

        # -- wiring -----------------------------------------------------
        graph_model.selectionChanged.connect(self._refresh)
        self.x_spin.valueChanged.connect(self._on_x_changed)
        self.y_spin.valueChanged.connect(self._on_y_changed)
        self.input_combo.currentIndexChanged.connect(self._on_input_side_changed)
        self.output_combo.currentIndexChanged.connect(self._on_output_side_changed)
        view.zoomChanged.connect(self._on_zoom_changed)
        self.zoom_spin.valueChanged.connect(self._on_zoom_spin_changed)
        self.reset_button.clicked.connect(view.reset_view)
        self.fit_button.clicked.connect(view.fit_all)
        self.fit_selection_button.clicked.connect(view.fit_selection)
        self.run_button.clicked.connect(lambda: self.graphActionRequested.emit("run"))
        self.auto_switch.toggled.connect(self.autoExecuteToggled)

        self._bind_scene()

        self._refresh()
        self._on_zoom_changed(view.zoom_percent())

    # -- graph rebind (session load, PaneDocks.rebind) -----------------------

    def set_graph_model(self, graph_model: GraphModel) -> None:
        """Rebind onto a fresh ``GraphModel`` after a session load --
        the predecessor ``CanvasBar`` was never rebound (a latent bug):
        disconnects this tab's ``selectionChanged`` handler from the
        old model, connects it to ``graph_model``, re-binds the Links
        combo onto ``self._view``'s (also freshly swapped, ``app.py``'s
        ``_on_graph_replaced``) scene (:meth:`_bind_scene`), clears any
        group-mode state (a fresh graph carries no selection, and its
        group ids are unrelated to the old graph's), then re-derives
        every control from the new (empty, just after a load)
        selection."""
        with contextlib.suppress(RuntimeError, TypeError):
            self._graph_model.selectionChanged.disconnect(self._refresh)
        if self._current_model is not None:
            with contextlib.suppress(RuntimeError, TypeError):
                self._current_model.positionChanged.disconnect(self._refresh)
            with contextlib.suppress(RuntimeError, TypeError):
                self._current_model.portSidesChanged.disconnect(self._refresh)
            self._current_model = None
        if self._group_model is not None:
            with contextlib.suppress(RuntimeError, TypeError):
                self._group_model.portSidesChanged.disconnect(self._refresh)
            self._group_model = None
        self._display = None
        self._display_selection = None
        self._graph_model = graph_model
        graph_model.selectionChanged.connect(self._refresh)
        self._bind_scene()
        self._refresh()

    # -- Auto execution --------------------------------------------------

    def set_auto_execute(self, flag: bool) -> None:
        """Sync :attr:`auto_switch` to ``flag`` without re-firing
        :attr:`autoExecuteToggled` -- the app's back-sync hook
        (``ViewportController.on_auto_evaluate_changed``) and the
        initial sync at construction both call this rather than
        setting the switch directly."""
        blocked = self.auto_switch.blockSignals(True)
        self.auto_switch.setChecked(bool(flag))
        self.auto_switch.blockSignals(blocked)

    # -- Actions dropdown -------------------------------------------------

    def set_actions_enablement(self, enablement: dict[str, bool]) -> None:
        """Rebuild the Actions dropdown's menu from ``enablement`` (an
        :func:`~_pva.views.menus.action_enablement` result)."""
        self._actions_enablement = enablement
        self._rebuild_actions_menu()

    def _rebuild_actions_menu(self) -> None:
        """Rebuild the Actions dropdown's menu from the current
        enablement -- :func:`~_pva.views.menus.build_actions_menu` is a
        thin, stateless Qt walk, so a fresh menu is simplest for a
        rare, selection-driven change."""
        old = self.actions_button.menu()
        menu = build_actions_menu(
            self._actions_enablement, self._on_action_triggered, self
        )
        self.actions_button.setMenu(menu)
        if old is not None:
            old.deleteLater()

    def _on_action_triggered(self, key: str) -> None:
        self.graphActionRequested.emit(key)

    # -- selection -----------------------------------------------------------

    def set_selection_display(self, display: SelectionDisplay) -> None:
        """Store ``PaneDocks.render_selection``'s rendering decision
        for the current selection, snapshotted against the live
        selection, then re-derive every control (:meth:`_refresh`).

        Called *before* the enablement call, on every selection change
        (module docstring, "Group mode") -- the snapshot is how
        :meth:`_group_id` tells a fresh ``display`` from a stale one:
        the controller's own selection slot runs before this tab's
        ``selectionChanged`` handler, so without it a group-mode
        ``display`` could still be honored one event late, against an
        already-different selection.
        """
        self._display = display
        self._display_selection = self._graph_model.selection
        self._refresh()

    def _group_id(self) -> int | None:
        """The whole group ``self._display`` describes, iff group mode
        currently applies: an ``editing`` controller was injected, the
        stored display is fresh (kind ``"group"``, snapshot matching
        the live selection), and its ``group_id`` still names a live
        group.  ``None`` otherwise -- the caller falls back to ordinary
        node-selection behavior."""
        if self._editing is None or self._display is None:
            return None
        if self._display.kind != "group":
            return None
        if self._display_selection != self._graph_model.selection:
            return None
        group_id = self._display.group_id
        if group_id is None:
            return None
        try:
            self._graph_model.group_model(group_id)
        except KeyError:
            return None
        return group_id

    def _frame_origin(self, group_id: int) -> tuple[float, float] | None:
        """``group_id``'s visible-frame corner (``GraphScene.
        group_frame_origin``), or ``None`` under a plain
        ``QGraphicsScene`` (tests) or while the group currently draws
        no item."""
        if self._scene is None:
            return None
        return self._scene.group_frame_origin(group_id)

    def _refresh_group(self, group_id: int) -> None:
        """The group-mode branch of :meth:`_refresh`: X/Y shows the
        group's own visible-frame corner (disabled while it currently
        has none -- hidden inside a collapsed ancestor); the side
        combos show the group's own boundary-port sides, always
        enabled (editable in both collapse states)."""
        model = self._graph_model.group_model(group_id)
        self._group_model = model
        model.portSidesChanged.connect(self._refresh)
        self._selected_models = ()
        self._current_model = None

        self._updating = True
        try:
            origin = self._frame_origin(group_id)
            has_origin = origin is not None
            self.x_spin.setEnabled(has_origin)
            self.y_spin.setEnabled(has_origin)
            if origin is not None:
                x, y = origin
                self.x_spin.setValue(x)
                self.y_spin.setValue(y)

            self.input_combo.setEnabled(True)
            self.output_combo.setEnabled(True)
            self._set_combo_side(self.input_combo, model.input_side)
            self._set_combo_side(self.output_combo, model.output_side)
        finally:
            self._updating = False

    def _refresh(self) -> None:
        """Re-derive every control from the current selection.

        Also the slot for the current single node's own
        ``positionChanged``/``portSidesChanged``, and (group mode) the
        current group's own ``portSidesChanged`` (all connected below,
        disconnected here first on every call -- selection changes and
        a live drag/side-edit alike route through this one method).
        """
        if self._current_model is not None:
            with contextlib.suppress(RuntimeError, TypeError):
                self._current_model.positionChanged.disconnect(self._refresh)
            with contextlib.suppress(RuntimeError, TypeError):
                self._current_model.portSidesChanged.disconnect(self._refresh)
            self._current_model = None
        if self._group_model is not None:
            with contextlib.suppress(RuntimeError, TypeError):
                self._group_model.portSidesChanged.disconnect(self._refresh)
            self._group_model = None

        group_id = self._group_id()
        if group_id is not None:
            self._refresh_group(group_id)
            return

        models: list[NodeModel] = []
        for node_id in self._graph_model.selection:
            try:
                models.append(self._graph_model.node_model(node_id))
            except KeyError:
                continue
        self._selected_models = tuple(models)

        self._updating = True
        try:
            if len(models) == 1:
                model = models[0]
                self._current_model = model
                model.positionChanged.connect(self._refresh)
                model.portSidesChanged.connect(self._refresh)
                x, y = model.position
                self.x_spin.setValue(x)
                self.y_spin.setValue(y)
                self.x_spin.setEnabled(True)
                self.y_spin.setEnabled(True)
            else:
                self.x_spin.setEnabled(False)
                self.y_spin.setEnabled(False)

            supports = bool(models) and all(m.supports_port_sides for m in models)
            self.input_combo.setEnabled(supports)
            self.output_combo.setEnabled(supports)
            if supports:
                self._set_combo_side(
                    self.input_combo, _common_side(m.input_side for m in models)
                )
                self._set_combo_side(
                    self.output_combo, _common_side(m.output_side for m in models)
                )
            else:
                self._set_combo_side(self.input_combo, None)
                self._set_combo_side(self.output_combo, None)
        finally:
            self._updating = False

    @staticmethod
    def _set_combo_side(combo: QComboBox, side: str | None) -> None:
        combo.setCurrentIndex(-1 if side is None else combo.findData(side))

    # -- X / Y position --------------------------------------------------

    def _on_x_changed(self, value: float) -> None:
        if self._updating:
            return
        group_id = self._group_id()
        if group_id is not None:
            origin = self._frame_origin(group_id)
            if origin is not None and self._editing is not None:
                corner_x, _corner_y = origin
                self._editing.move_group(group_id, value - corner_x, 0)
            return
        if self._current_model is None:
            return
        self._record_position_edit("x")
        _x, y = self._current_model.position
        self._current_model.set_position(value, y)

    def _on_y_changed(self, value: float) -> None:
        if self._updating:
            return
        group_id = self._group_id()
        if group_id is not None:
            origin = self._frame_origin(group_id)
            if origin is not None and self._editing is not None:
                _corner_x, corner_y = origin
                self._editing.move_group(group_id, 0, value - corner_y)
            return
        if self._current_model is None:
            return
        self._record_position_edit("y")
        x, _y = self._current_model.position
        self._current_model.set_position(x, value)

    def _record_position_edit(self, field: str) -> None:
        """A single-node X/Y spin edit: coalesced per field like a
        parameter pane edit -- the whole-
        group branch above needs none of this, ``move_group`` records
        its own (coalesced per group).  ``"position"``, not
        ``"param"``: a real parameter could legitimately be named ``x``
        or ``y``, and a coalescing-key collision with a pane edit would
        wrongly merge two unrelated edits into one entry."""
        if self._editing is None or self._editing.history is None:
            return
        node_id = self._current_model.node_id
        self._editing.history.record(
            "Move", key=("position", node_id, field)
        )

    # -- port sides ------------------------------------------------------

    def _on_input_side_changed(self, index: int) -> None:
        if self._updating or index < 0:
            return
        side = self.input_combo.itemData(index)
        group_id = self._group_id()
        if group_id is not None:
            if self._editing is not None and self._group_model is not None:
                self._editing.set_group_port_sides(
                    group_id, side, self._group_model.output_side
                )
            return
        for model in self._selected_models:
            if model.supports_port_sides:
                model.set_port_sides(side, model.output_side)

    def _on_output_side_changed(self, index: int) -> None:
        if self._updating or index < 0:
            return
        side = self.output_combo.itemData(index)
        group_id = self._group_id()
        if group_id is not None:
            if self._editing is not None and self._group_model is not None:
                self._editing.set_group_port_sides(
                    group_id, self._group_model.input_side, side
                )
            return
        for model in self._selected_models:
            if model.supports_port_sides:
                model.set_port_sides(model.input_side, side)

    # -- zoom --------------------------------------------------------------

    def _on_zoom_changed(self, pct: float) -> None:
        self._updating_zoom = True
        try:
            self.zoom_spin.setValue(round(pct))
        finally:
            self._updating_zoom = False

    def _on_zoom_spin_changed(self, value: int) -> None:
        if self._updating_zoom:
            return
        self._view.set_zoom_percent(float(value))

    # -- link (edge) style ---------------------------------------------------

    def _bind_scene(self) -> None:
        """(Re)resolve ``self._view``'s current scene and (re)wire the
        Links combo to it.

        Called from :meth:`__init__` and from :meth:`set_graph_model`:
        a session load swaps the view's scene wholesale
        (``app.py``'s ``_on_graph_replaced`` builds a fresh
        ``GraphScene`` and calls ``graph_view.setScene(...)`` before
        ``PaneDocks.rebind`` reaches here) -- without re-resolving,
        the combo would keep driving the discarded scene.  Any
        previously bound scene's ``edgeStyleChanged``/``groupFrameMoved``
        (and the combo's own ``currentIndexChanged``) is disconnected
        first.

        On the *first* bind (:attr:`_scene` was ``None``, e.g.
        ``__init__``) the combo syncs from the scene's own (startup-
        default) style.  On a **rebind** (a scene already backed the
        combo) the combo's *current* style is pushed into the fresh
        scene instead -- SCHEMA already promises the Links choice is
        live for the session, and a session load is not a fresh start.

        Also (re)wires ``groupFrameMoved`` (:meth:`_on_group_frame_moved`)
        -- group mode's X/Y tracks a live card drag/box refit through
        this signal, not a model signal (SCHEMA, "Groups": a group's
        frame is derived, never stored).

        Under a plain ``QGraphicsScene`` (tests), the combo is left
        disconnected and disabled, and group mode's X/Y stays disabled
        (:meth:`_frame_origin`).
        """
        first_bind = self._scene is None
        if self._scene is not None:
            with contextlib.suppress(RuntimeError, TypeError):
                self._scene.edgeStyleChanged.disconnect(self._on_edge_style_changed)
            with contextlib.suppress(RuntimeError, TypeError):
                self._scene.groupFrameMoved.disconnect(self._on_group_frame_moved)
            with contextlib.suppress(RuntimeError, TypeError):
                self.links_combo.currentIndexChanged.disconnect(self._on_links_changed)
            self._scene = None

        scene = self._view.scene()
        if not isinstance(scene, GraphScene):
            self.links_combo.setEnabled(False)
            return

        self._scene = scene
        if first_bind:
            self._set_links_index(scene.edge_style)
        else:
            scene.set_edge_style(self.links_combo.currentData())
        self.links_combo.currentIndexChanged.connect(self._on_links_changed)
        scene.edgeStyleChanged.connect(self._on_edge_style_changed)
        scene.groupFrameMoved.connect(self._on_group_frame_moved)
        self.links_combo.setEnabled(True)

    def _on_group_frame_moved(self, group_id: int) -> None:
        """A group's visible frame moved (or was just rebuilt) --
        refresh iff it is the group currently driving group mode."""
        if self._group_id() == group_id:
            self._refresh()

    def _set_links_index(self, style: str) -> None:
        self._updating = True
        try:
            self.links_combo.setCurrentIndex(self.links_combo.findData(style))
        finally:
            self._updating = False

    def _on_links_changed(self, index: int) -> None:
        if self._updating or self._scene is None or index < 0:
            return
        self._scene.set_edge_style(self.links_combo.itemData(index))

    def _on_edge_style_changed(self, style: str) -> None:
        self._set_links_index(style)


def _common_side(sides: Iterable[str]) -> str | None:
    """The one side every value in ``sides`` shares, or ``None`` when
    they disagree (the combo shows blank, ``setCurrentIndex(-1)``)."""
    unique = set(sides)
    return unique.pop() if len(unique) == 1 else None

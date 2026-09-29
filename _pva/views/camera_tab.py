"""The Camera tab: get/set/follow the targeted Plotter's camera in
spherical (observer) coordinates, exposing pyvisual's ``ObserverMixin``
(:mod:`~_pva.views.camera`) -- one pane of the dockable bottom panes'
tabbed Metrics/Canvas/Camera group (:class:`~_pva.views.pane_docks.
PaneDocks`).

:class:`CameraTab` is the Qt half: a Plotter combo (main first, tagged
"(main)", following a single-Plotter canvas selection) drives a
:class:`~_pva.views.camera.CameraObserver` bound to that Plotter's live
viewport (resolved through an injected ``resolve_viewport`` callable --
the app passes ``ViewportController.viewport_for_plotter``, so this
module stays pyvista-free).

Focus: a ``focus_mode_combo``
(``FOCUS_MODES``/``FOCUS_MODE_LABELS``, :mod:`~_pva.base.observer`)
picks which one of three focal-point rows is shown -- Focus (r, θ, φ),
LOS view, or FOV rmin (their cards' ``setVisible``) -- mutually
exclusive with each other, mirroring the Camera node's own
``focus_mode`` param.  One **Set** button now applies pose + the
chosen focus source + p-angle + solar north in one call
(:meth:`~_pva.views.camera.CameraObserver.apply_state`), replacing the
former pose-only Set plus the LOS/FOV rows' own per-row Apply buttons;
a ``ValueError`` (FOV rmin not smaller than the observer distance, or
a degenerate pose rejected by
:func:`~_pva.base.observer.check_pose`) shows on the inline
``apply_error`` label rather than reaching the plotter.  The former
camera-state text overlay row is gone outright -- the Camera node
never had one.

**Get** and **Reset** show that same label, fields left unchanged,
when the *plotter's own* pose already reads back degenerate
(:meth:`~_pva.views.camera.CameraObserver.read` raising) -- a stale
``NaN`` already in ``camera.up``, or a degenerate derived roll.
A **Reset** button sits between Set and Follow: fits the
camera to the visible scene, replacing the VTK ``r`` key OnChar binding
the app swallows (:meth:`~_pva.views.camera.CameraObserver.reset`).  It
does not clear the letterbox, and refills the pose spins from the
resulting state same as Get.

The Position row, and the Focus row (shown only in Explicit focus
mode), each carry a **⌖** button matching the parameter pane's own
(:mod:`~_pva.views.panes`): the next click in the selected combo
Plotter's own viewport fills that row's three spins, fill-only -- the
camera moves only on a later Set, exactly like typing the values by
hand.  The arming is injected (``arm_pick``, an
``UInputController.arm_plotter_pick``-shaped callable); with none
given (headless, or every other existing construction site) both
buttons are permanently disabled, keeping this module pyvista-free.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import Any

from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from superqt import QToggleSwitch

from ..base.nodes.plotter import PlotterNode
from ..base.observer import FOCUS_MODE_LABELS, FOCUS_MODES
from ..base.units import convert, preferred_unit
from ..models.graph import GraphModel
from ..models.node import NodeModel
from .camera import CameraObserver, ObserverState
from .cards import ParamCard, card_row, card_stack
from .spinboxes import CompactDoubleSpinBox
from .style import (
    METRICS,
    apply_pane_margins,
    compact_combo,
    icon_glyph,
    pack_row,
)

__all__ = ["CameraTab"]

#: The ``CameraTab.cards`` key for each ``focus_mode`` -- the one card
#: visible at a time (:meth:`CameraTab._update_focus_rows`).
_FOCUS_CARDS: dict[str, str] = {"explicit": "focus", "los": "los", "fov": "fov"}

#: Generic sanity spin range shared by every pose spin -- angle,
#: length, and FOV rmin alike.  Wide enough that a length spin
#: displaying km (R_sun's own values run to ~7e5 km per unit) is never
#: silently clamped, matching ``views/editors.py``'s own unbounded-
#: numeric-editor limit (``_FLOAT_LIMIT``).
_SPIN_RANGE = 1e12


def _angle_spin(parent: QWidget, suffix: str) -> CompactDoubleSpinBox:
    spin = CompactDoubleSpinBox(parent)
    spin.setDecimals(int(METRICS["observer_decimals"]))
    spin.setRange(-_SPIN_RANGE, _SPIN_RANGE)
    spin.setSuffix(suffix)
    return spin


#: Spin-box suffix text for a preferred display unit (``deg``/``rad``/
#: ``R_sun``/``AU``/``km``) -- matches the module's own pre-existing
#: suffix style (a leading space, "°" for degrees, "R☉" for R_sun).
_SUFFIXES: dict[str, str] = {
    "deg": " °",
    "rad": " rad",
    "R_sun": " R☉",
    "AU": " AU",
    "km": " km",
}


def suffix_for(unit: str) -> str:
    """The spin-box suffix text for preferred display unit ``unit``."""
    return _SUFFIXES[unit]


class CameraTab(QWidget):
    """The Camera tab: Plotter selector + observer pose form.

    Parameters
    ----------
    graph_model : GraphModel
        The observable graph adapter this tab lists Plotter nodes from
        and follows the selection of.
    resolve_viewport : callable
        ``resolve_viewport(plotter_node_id) -> object | None`` -- the
        commit-target viewport (a ``.plotter`` attribute) for a Plotter
        node, or ``None`` when it has no live viewport yet (headless,
        or an extra Plotter not yet docked).  The app passes
        ``ViewportController.viewport_for_plotter``.
    parent : QWidget, optional
        The usual Qt ownership parent.
    arm_pick : callable, optional
        ``arm_pick(plotter_node_id, callback) -> bool`` -- arms a
        one-shot pick on that Plotter's viewport (the app passes
        ``UInputController.arm_plotter_pick``); ``callback`` is later
        called with the picked ``(r, t, p)``.  With ``None`` (the
        default -- headless, and every other existing construction
        site), the Position/Focus ⌖ buttons are permanently disabled.
    """

    def __init__(
        self,
        graph_model: GraphModel,
        resolve_viewport: Callable[[int], Any | None],
        parent: QWidget | None = None,
        *,
        arm_pick: Callable[[int, Callable[[tuple[float, float, float]], None]], bool]
        | None = None,
    ) -> None:
        super().__init__(parent)
        self._graph_model = graph_model
        self._resolve_viewport = resolve_viewport
        self._arm_pick = arm_pick
        self._camera = CameraObserver()
        self._updating = False
        self._title_connections: dict[int, NodeModel] = {}
        #: The unit each Position/Focus/View up r spin and FOV rmin
        #: (:attr:`_length_unit`), and each θ/φ spin, P-angle, and LOS
        #: view spin (:attr:`_angle_unit`), is *currently showing* --
        #: not necessarily the live setting: :meth:`refresh_units`
        #: reads the fields back against these before updating them, so
        #: a settings edit converts against what the spins actually
        #: hold rather than double-converting against the already-
        #: changed live preference.
        self._angle_unit = preferred_unit("deg")
        self._length_unit = preferred_unit("R_sun")

        content = QWidget(self)
        self._stack = card_stack(content)
        #: The boxed rows by key (``plotter`` / ``position`` / ``viewup``
        #: / ``p_angle`` / ``focus_mode`` / ``focus`` / ``los`` / ``fov``
        #: / ``solar_north``), in stack order below the button row.
        self.cards: dict[str, ParamCard] = {}

        #: The top button row (Get, Set, Reset, Follow) -- a bare packed
        #: row above the cards.
        self.buttons_row = buttons_row = QHBoxLayout()
        self.get_button = QToolButton(content)
        self.get_button.setText("Get")
        self.set_button = QToolButton(content)
        self.set_button.setText("Set")
        self.reset_button = QToolButton(content)
        self.reset_button.setText("Reset")
        self.follow_check = QToggleSwitch("Follow", content)
        buttons_row.addWidget(self.get_button)
        buttons_row.addWidget(self.set_button)
        buttons_row.addWidget(self.reset_button)
        buttons_row.addWidget(self.follow_check)
        pack_row(buttons_row)
        self._stack.addLayout(buttons_row)

        self.plotter_combo = QComboBox(content)
        compact_combo(self.plotter_combo)
        self._add_card("plotter", "Plotter", self.plotter_combo, content)

        row, self.position_spins, self.position_pick = self._vector_row(
            content, pick=True
        )
        self._add_card("position", "Position", row, content)
        row, self.viewup_spins, _viewup_pick = self._vector_row(content)
        self._add_card("viewup", "View up", row, content)

        self.p_angle_spin = _angle_spin(content, "")
        self._add_card("p_angle", "P-angle", self.p_angle_spin, content)

        self.focus_mode_combo = QComboBox(content)
        compact_combo(self.focus_mode_combo)
        for mode in FOCUS_MODES:
            self.focus_mode_combo.addItem(FOCUS_MODE_LABELS[mode], mode)
        self._add_card("focus_mode", "Focus", self.focus_mode_combo, content)

        row, self.focus_spins, self.focus_pick = self._vector_row(content, pick=True)
        self._add_card("focus", "Focus", row, content)

        los_row = QHBoxLayout()
        self.los_spins = tuple(_angle_spin(content, "") for _ in range(4))
        for spin in self.los_spins:
            los_row.addWidget(spin)
        pack_row(los_row)
        self._add_card("los", "LOS view", los_row, content)

        self.fov_spin = CompactDoubleSpinBox(content)
        self.fov_spin.setDecimals(int(METRICS["observer_decimals"]))
        self.fov_spin.setRange(0.0, _SPIN_RANGE)
        self._add_card("fov", "FOV rmin", self.fov_spin, content)

        self.apply_error = QLabel("", content)
        self.apply_error.setProperty("role", "error")
        self.apply_error.setWordWrap(True)
        self.apply_error.setVisible(False)
        self._stack.addWidget(self.apply_error)

        solar_row = QHBoxLayout()
        self.solar_north_check = QToggleSwitch("Up (terrain style)", content)
        solar_row.addWidget(self.solar_north_check)
        pack_row(solar_row)
        self._add_card("solar_north", "Solar north", solar_row, content)
        self._stack.addStretch(1)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        layout = QVBoxLayout(self)
        apply_pane_margins(layout)
        layout.addWidget(scroll)

        #: Every control disabled together when the current Plotter has
        #: no resolvable viewport -- the combo itself stays enabled so
        #: the user can pick a different (docked) Plotter.
        self._controls: tuple[QWidget, ...] = (
            *self.position_spins,
            self.position_pick,
            *self.viewup_spins,
            self.p_angle_spin,
            self.focus_mode_combo,
            *self.focus_spins,
            self.focus_pick,
            *self.los_spins,
            self.fov_spin,
            self.get_button,
            self.set_button,
            self.reset_button,
            self.follow_check,
            self.solar_north_check,
        )

        #: LOS/FOV + Solar north (and the Focus combo that picks
        #: between them) + P-angle: forced off outright on a
        #: ``"spherical"`` viewport -- meaningless without real
        #: solar-frame Cartesian geometry
        #: (:meth:`_bind_current_plotter`).  ``CameraObserver.
        #: apply_state``'s spherical branch never applies p_angle
        #: (mirrors ``_PickArming.apply_camera``'s node-side raw
        #: branch, which ignores ``p_angle`` outright too), so leaving
        #: the spin enabled would silently do nothing on Set.
        self._spherical_disabled: tuple[QWidget, ...] = (
            self.focus_mode_combo,
            *self.los_spins,
            self.fov_spin,
            self.solar_north_check,
            self.p_angle_spin,
        )

        # -- wiring -----------------------------------------------------
        self.plotter_combo.currentIndexChanged.connect(self._on_plotter_changed)
        self.position_pick.clicked.connect(self._on_position_pick)
        self.focus_pick.clicked.connect(self._on_focus_pick)
        self.get_button.clicked.connect(self._on_get)
        self.set_button.clicked.connect(self._on_set)
        self.reset_button.clicked.connect(self._on_reset)
        self.focus_mode_combo.currentIndexChanged.connect(self._on_focus_mode_changed)
        self.follow_check.toggled.connect(self._on_follow_toggled)
        self.solar_north_check.toggled.connect(self._on_solar_north_toggled)
        graph_model.nodeAdded.connect(self._on_graph_structure_changed)
        graph_model.nodeRemoved.connect(self._on_graph_structure_changed)
        graph_model.selectionChanged.connect(self._on_selection_changed)
        # Setting the main Plotter changes the combo's own "(main)"
        # label/sort order and the bound observer's frame, both needing
        # a full rebuild -- exactly like a node add/remove, so the same
        # slot handles it (its argument is ignored either way).
        graph_model.mainPlotterChanged.connect(self._on_graph_structure_changed)

        self._apply_suffixes()
        self._update_focus_rows()
        self._rebuild_combo()

    def _add_card(
        self, key: str, title: str, field: QWidget | QHBoxLayout, content: QWidget
    ) -> ParamCard:
        """Box ``field`` under ``title`` (:func:`~_pva.views.cards.
        card_row`), record it in :attr:`cards` as ``key``, and append it
        to the stack."""
        card = card_row(title, field, content)
        self.cards[key] = card
        self._stack.addWidget(card)
        return card

    @staticmethod
    def _vector_row(
        content: QWidget, *, pick: bool = False
    ) -> tuple[
        QHBoxLayout,
        tuple[CompactDoubleSpinBox, CompactDoubleSpinBox, CompactDoubleSpinBox],
        QPushButton | None,
    ]:
        """One ``(r, θ, φ)`` row (Position / Focus / View up): r stored
        in R_sun, θ/φ in radians (mixin-native units) -- shown in
        whichever unit :meth:`CameraTab._apply_suffixes` last set on
        these spins (their suffix starts blank; the constructor calls
        it once every row exists).  ``pick`` appends a ⌖ button
        (styled like the parameter pane's own,
        :mod:`~_pva.views.panes`) before the row's trailing stretch;
        the returned third element is that button, or ``None``; the
        first is the packed row layout for the caller to box."""
        row = QHBoxLayout()
        r_spin = CompactDoubleSpinBox(content)
        r_spin.setDecimals(int(METRICS["observer_decimals"]))
        r_spin.setRange(-_SPIN_RANGE, _SPIN_RANGE)
        t_spin = _angle_spin(content, "")
        p_spin = _angle_spin(content, "")
        for spin in (r_spin, t_spin, p_spin):
            row.addWidget(spin)
        button: QPushButton | None = None
        if pick:
            button = QPushButton(icon_glyph("pick"), content)
            button.setFixedWidth(int(METRICS["pick_button_width"]))
            button.setProperty("role", "glyph")
            button.setToolTip("Pick from the 3-D view")
            row.addWidget(button)
        pack_row(row)
        return row, (r_spin, t_spin, p_spin), button

    # -- graph rebind (session load, PaneDocks.rebind) -----------------------

    def set_graph_model(self, graph_model: GraphModel) -> None:
        """Rebind onto a fresh ``GraphModel`` after a session load:
        rebind signals, then rebuild the Plotter combo -- which itself
        re-binds the camera observer to the current selection's
        resolved viewport (``_bind_current_plotter``, via
        ``_rebuild_combo``).  ``app.py``'s ``_on_graph_replaced`` runs
        ``ViewportManager.sync()`` *before* ``PaneDocks.rebind``, so
        the fresh main Plotter's viewport is already resolvable here."""
        with contextlib.suppress(RuntimeError, TypeError):
            self._graph_model.nodeAdded.disconnect(self._on_graph_structure_changed)
        with contextlib.suppress(RuntimeError, TypeError):
            self._graph_model.nodeRemoved.disconnect(self._on_graph_structure_changed)
        with contextlib.suppress(RuntimeError, TypeError):
            self._graph_model.mainPlotterChanged.disconnect(
                self._on_graph_structure_changed
            )
        with contextlib.suppress(RuntimeError, TypeError):
            self._graph_model.selectionChanged.disconnect(self._on_selection_changed)
        for model in self._title_connections.values():
            with contextlib.suppress(RuntimeError, TypeError):
                model.titleChanged.disconnect(self._on_plotter_renamed)
        self._title_connections = {}

        self._graph_model = graph_model
        graph_model.nodeAdded.connect(self._on_graph_structure_changed)
        graph_model.nodeRemoved.connect(self._on_graph_structure_changed)
        graph_model.mainPlotterChanged.connect(self._on_graph_structure_changed)
        graph_model.selectionChanged.connect(self._on_selection_changed)

        self._rebuild_combo()

    # -- Plotter combo -----------------------------------------------------

    def _on_graph_structure_changed(self, _node_id: int) -> None:
        self._rebuild_combo()

    def _sync_title_connections(self, plotters: list[Any]) -> None:
        want = {node.id for node in plotters}
        for node_id in list(self._title_connections):
            if node_id not in want:
                model = self._title_connections.pop(node_id)
                with contextlib.suppress(RuntimeError, TypeError):
                    model.titleChanged.disconnect(self._on_plotter_renamed)
        for node in plotters:
            if node.id not in self._title_connections:
                model = self._graph_model.node_model(node.id)
                model.titleChanged.connect(self._on_plotter_renamed)
                self._title_connections[node.id] = model

    def _on_plotter_renamed(self, _title: str) -> None:
        self._rebuild_combo()

    def _rebuild_combo(self) -> None:
        graph = self._graph_model.base
        main_id = graph.main_plotter_id
        plotters = [node for node in graph.nodes() if isinstance(node, PlotterNode)]
        plotters.sort(key=lambda node: (node.id != main_id, node.id))
        self._sync_title_connections(plotters)

        current = self.plotter_combo.currentData()
        self._updating = True
        try:
            self.plotter_combo.clear()
            for node in plotters:
                label = f"{node.title} (main)" if node.id == main_id else node.title
                self.plotter_combo.addItem(label, node.id)
            index = self.plotter_combo.findData(current) if current is not None else -1
            if index < 0 and self.plotter_combo.count():
                index = 0
            self.plotter_combo.setCurrentIndex(index)
        finally:
            self._updating = False
        self._bind_current_plotter()

    def _on_plotter_changed(self, _index: int) -> None:
        if self._updating:
            return
        self._bind_current_plotter()

    def refresh_binding(self) -> None:
        """Re-resolve and re-bind the currently-selected combo entry's
        viewport -- a thin public wrapper over
        :meth:`_bind_current_plotter` for
        ``views/menubar.py``'s ``on_main_plotter_changed``, which must
        call this explicitly, *after* ``ViewportManager.sync()`` and
        ``_apply_main_plotter_settings`` have run: this tab's own
        ``mainPlotterChanged`` self-subscription (below) fires in Qt
        connection order, registered well before that window handler
        even exists, so relying on it alone rebinds against a viewport
        that has not been reconciled yet (a promoted Plotter's dock not
        yet dropped, a demoted one's not yet created) or a main
        viewport whose frame has not been switched yet.  Idempotent:
        the identity guard and the ``frame != self._camera.frame``
        branch inside :meth:`_bind_current_plotter` both no-op when
        nothing has actually changed since the self-subscription's own
        (premature) call already ran."""
        self._bind_current_plotter()

    def _bind_current_plotter(self) -> None:
        node_id = self.plotter_combo.currentData()
        viewport = self._resolve_viewport(int(node_id)) if node_id is not None else None
        plotter = getattr(viewport, "plotter", None) if viewport is not None else None
        frame = getattr(viewport, "frame", "cartesian") if viewport is not None else "cartesian"
        # _rebuild_combo calls this unconditionally (nodeAdded /
        # nodeRemoved / any Plotter's titleChanged), so a genuinely
        # unchanged plotter must be a no-op: CameraObserver.set_plotter
        # unconditionally detaches Follow/solar-north, and re-running it
        # here on every unrelated graph edit would silently drop the
        # solar-north style out from under the user.
        if plotter is not self._camera.plotter:
            self._camera.set_plotter(
                plotter, letterbox=getattr(viewport, "set_letterbox", None), frame=frame
            )
            # set_plotter already detached Solar north from the old
            # plotter; the checkbox must not silently re-apply that
            # state to the *new* one, so it resets to unchecked here --
            # signals blocked, since a checked->unchecked programmatic
            # change must not itself call set_solar_north again.
            blocked = self.solar_north_check.blockSignals(True)
            self.solar_north_check.setChecked(False)
            self.solar_north_check.blockSignals(blocked)
        elif plotter is not None and frame != self._camera.frame:
            # The SAME plotter object flipped frame in place (a
            # main-viewport Plotter-type swap
            # -- ``PlotViewport.set_frame`` never replaces ``.plotter``)
            # -- the identity guard above never fires, so this is the
            # only path that keeps ``CameraObserver.frame`` (and its
            # raw-vs-converted read/apply branch) from going stale.
            # ``set_frame`` (unlike ``set_plotter``) never touches
            # Follow; Solar north is reset the same way the swap branch
            # above does -- meaningless (and possibly still attached)
            # once the frame is no longer cartesian.
            self._camera.set_frame(frame)
            self._camera.set_solar_north(False)
            blocked = self.solar_north_check.blockSignals(True)
            self.solar_north_check.setChecked(False)
            self.solar_north_check.blockSignals(blocked)
        self._set_controls_enabled(plotter is not None)
        if frame == "spherical":
            # LOS/FOV/Solar north: meaningless without
            # real solar-frame Cartesian geometry -- force Focus back
            # to Explicit and disable the lot, overriding the general
            # enable above.
            self.focus_mode_combo.setCurrentIndex(self.focus_mode_combo.findData("explicit"))
            for widget in self._spherical_disabled:
                widget.setEnabled(False)

    def _set_controls_enabled(self, enabled: bool) -> None:
        for widget in self._controls:
            widget.setEnabled(enabled)
        # The ⌖ buttons stay disabled outright with no injected
        # arm_pick (headless, and every other existing construction
        # site), overriding the general enable above.
        if self._arm_pick is None:
            self.position_pick.setEnabled(False)
            self.focus_pick.setEnabled(False)

    # -- selection follow (single Plotter selected on the canvas) -----------

    def _on_selection_changed(self, selection: tuple[int, ...]) -> None:
        if len(selection) != 1:
            return
        node_id = selection[0]
        graph = self._graph_model.base
        if node_id not in graph or not isinstance(graph.node(node_id), PlotterNode):
            return
        index = self.plotter_combo.findData(node_id)
        if index >= 0:
            self.plotter_combo.setCurrentIndex(index)

    # -- Focus mode -------------------------------------------------------

    def _on_focus_mode_changed(self, _index: int) -> None:
        self._update_focus_rows()

    def _update_focus_rows(self) -> None:
        """Show exactly one of the Focus (r, θ, φ) / LOS view / FOV
        rmin cards -- whichever matches the combo's current
        ``focus_mode`` (``_FOCUS_CARDS``)."""
        mode = self.focus_mode_combo.currentData()
        for candidate, key in _FOCUS_CARDS.items():
            self.cards[key].setVisible(candidate == mode)

    # -- ⌖ pick-from-view (Position / Focus) ---------------------------------

    def _on_position_pick(self) -> None:
        self._request_pick(self._fill_position)

    def _on_focus_pick(self) -> None:
        self._request_pick(self._fill_focus)

    def _request_pick(
        self, callback: Callable[[tuple[float, float, float]], None]
    ) -> None:
        """Arm a pick on the combo's currently-selected Plotter; a
        ``False`` return (an unresolvable viewport, already logged by
        the controller) does nothing further."""
        if self._arm_pick is None:
            return
        node_id = self.plotter_combo.currentData()
        if node_id is None:
            return
        self._arm_pick(int(node_id), callback)

    def _rtp_to_display(
        self, rtp: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        """A native ``(r, θ, φ)`` triple (R_sun, rad, rad) as shown in
        the currently tracked display units -- a no-op on a
        ``"spherical"`` viewport, where these are raw, non-physical
        ``camera.position``/``.focal_point``/``.up`` coordinates
        (:meth:`~_pva.views.camera.CameraObserver.read`'s own
        docstring: "meaningless" run through the R_sun/rad spherical
        conversion, exactly like pyvisual's own ``observer_position``
        round trip)."""
        if self._camera.frame != "cartesian":
            return rtp
        r, t, p = rtp
        return (
            convert(r, "R_sun", self._length_unit),
            convert(t, "rad", self._angle_unit),
            convert(p, "rad", self._angle_unit),
        )

    def _rtp_from_display(
        self, rtp: tuple[float, float, float]
    ) -> tuple[float, float, float]:
        """The inverse of :meth:`_rtp_to_display` (same spherical-
        viewport no-op)."""
        if self._camera.frame != "cartesian":
            return rtp
        r, t, p = rtp
        return (
            convert(r, self._length_unit, "R_sun"),
            convert(t, self._angle_unit, "rad"),
            convert(p, self._angle_unit, "rad"),
        )

    def _fill_position(self, rtp: tuple[float, float, float]) -> None:
        """The Position ⌖'s pick callback: fill only -- the camera
        moves only on a later Set."""
        self._updating = True
        try:
            for spin, value in zip(
                self.position_spins, self._rtp_to_display(rtp), strict=True
            ):
                spin.setValue(value)
        finally:
            self._updating = False

    def _fill_focus(self, rtp: tuple[float, float, float]) -> None:
        """The Focus ⌖'s pick callback: fill only -- the camera moves
        only on a later Set."""
        self._updating = True
        try:
            for spin, value in zip(
                self.focus_spins, self._rtp_to_display(rtp), strict=True
            ):
                spin.setValue(value)
        finally:
            self._updating = False

    # -- Get / Set -----------------------------------------------------------

    def _on_get(self) -> None:
        self._show_apply_error(None)
        try:
            state = self._camera.read()
        except ValueError as exc:
            self._show_apply_error(str(exc))
            return
        if state is not None:
            self._fill(state)

    def _fill(self, state: ObserverState) -> None:
        self._updating = True
        try:
            for spin, value in zip(
                self.position_spins, self._rtp_to_display(state.position), strict=True
            ):
                spin.setValue(value)
            for spin, value in zip(
                self.focus_spins, self._rtp_to_display(state.focus), strict=True
            ):
                spin.setValue(value)
            for spin, value in zip(
                self.viewup_spins, self._rtp_to_display(state.viewup), strict=True
            ):
                spin.setValue(value)
            self.p_angle_spin.setValue(convert(state.p_angle, "deg", self._angle_unit))
            for spin, value in zip(self.los_spins, state.los_view, strict=True):
                spin.setValue(convert(value, "deg", self._angle_unit))
            self.fov_spin.setValue(convert(state.fov_rmin, "R_sun", self._length_unit))
        finally:
            self._updating = False

    def _state_from_fields(self) -> ObserverState:
        return ObserverState(
            position=self._rtp_from_display(
                tuple(spin.value() for spin in self.position_spins)
            ),
            focus=self._rtp_from_display(
                tuple(spin.value() for spin in self.focus_spins)
            ),
            viewup=self._rtp_from_display(
                tuple(spin.value() for spin in self.viewup_spins)
            ),
            p_angle=convert(self.p_angle_spin.value(), self._angle_unit, "deg"),
            los_view=tuple(
                convert(spin.value(), self._angle_unit, "deg")
                for spin in self.los_spins
            ),
            fov_rmin=convert(self.fov_spin.value(), self._length_unit, "R_sun"),
        )

    def _apply_suffixes(self) -> None:
        """Re-apply every spin's suffix from the currently tracked
        :attr:`_length_unit`/:attr:`_angle_unit` -- the constructor's
        initial suffixes and :meth:`refresh_units`'s live update share
        this."""
        length_suffix = suffix_for(self._length_unit)
        angle_suffix = suffix_for(self._angle_unit)
        for r_spin, t_spin, p_spin in (
            self.position_spins,
            self.focus_spins,
            self.viewup_spins,
        ):
            r_spin.setSuffix(length_suffix)
            t_spin.setSuffix(angle_suffix)
            p_spin.setSuffix(angle_suffix)
        self.p_angle_spin.setSuffix(angle_suffix)
        for spin in self.los_spins:
            spin.setSuffix(angle_suffix)
        self.fov_spin.setSuffix(length_suffix)

    def refresh_units(self) -> None:
        """Pick up a live Settings-dialog edit to Angle unit / Length
        unit (``PaneDocks.on_setting_applied``): read the fields back
        to native against the unit they are *currently* showing,
        switch to the new preferred units, re-apply every suffix, then
        refill from that native state -- Set's target (always native,
        :meth:`_state_from_fields`) is unaffected either way."""
        state = self._state_from_fields()
        self._angle_unit = preferred_unit("deg")
        self._length_unit = preferred_unit("R_sun")
        self._apply_suffixes()
        self._fill(state)

    def node_seed(self) -> dict[str, object]:
        """A freshly added Camera node's seed values -- the live camera
        of this tab's selected Plotter (as if Get were pressed), falling
        back to this tab's own field values when there is no live
        plotter.  ``GraphEditingController.camera_seed`` calls this and
        sets each key onto the new node's params (``app.py`` wires
        ``camera_seed = camera_tab.node_seed``).

        Returns
        -------
        dict of str to object
            Exactly the Camera node's seven pose params: ``position``,
            ``up``, ``p_angle``, ``focus_mode``, ``focal``, ``los_view``,
            ``fov_rmin`` -- units already match the node's own params
            one-for-one (R_sun / rad / deg), no conversion needed.
        """
        try:
            state = self._camera.read()
        except ValueError:
            state = None
        if state is None:
            state = self._state_from_fields()
        return {
            "position": state.position,
            "up": state.viewup,
            "p_angle": state.p_angle,
            "focus_mode": self.focus_mode_combo.currentData(),
            "focal": state.focus,
            "los_view": state.los_view,
            "fov_rmin": state.fov_rmin,
        }

    def _on_set(self) -> None:
        self._show_apply_error(None)
        try:
            self._camera.apply_state(
                self._state_from_fields(),
                focus_mode=self.focus_mode_combo.currentData(),
                solar_north=self.solar_north_check.isChecked(),
            )
        except ValueError as exc:
            self._show_apply_error(str(exc))

    def _on_reset(self) -> None:
        self._show_apply_error(None)
        try:
            state = self._camera.reset()
        except ValueError as exc:
            self._show_apply_error(str(exc))
            return
        if state is not None:
            self._fill(state)

    def _show_apply_error(self, message: str | None) -> None:
        self.apply_error.setText(message or "")
        self.apply_error.setVisible(message is not None)

    # -- Follow / Solar north --------------------------------------------------

    def _on_follow_toggled(self, checked: bool) -> None:
        self._camera.set_follow(checked, self._on_follow_update)

    def _on_follow_update(self, state: ObserverState) -> None:
        self._fill(state)

    def _on_solar_north_toggled(self, checked: bool) -> None:
        self._camera.set_solar_north(checked)

"""The Camera tab: view and edit the targeted Plotter's camera in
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

The pane remembers its **View** mode, **Solar north** toggle, and
**Scroll wheel** switch per Plotter while it works: switching the combo
back to a Plotter restores what was last set for it
(:attr:`_view_states`, recorded on user edits only), and the session
saves and restores that memory through :meth:`view_state` /
:meth:`restore_view_states`.

**View angle** is a field that tracks ``camera.view_angle`` and is
editable in every View mode; it is pane-only, never a Camera node
parameter.  The rule is two-way: in Explicit Focus an edit applies the
angle directly; in Line of Sight an edit rescales the LOS view about its
center to that height (x by the current aspect) and editing the LOS
y-extent rewrites the angle to ``|y1 - y0|``; in Field of View an edit
sets ``rmin = d_obs * sin(angle / 2)`` and editing rmin rewrites the
angle.  After every apply the field shows the camera's actual angle.

**Scroll wheel** ("Scroll zooms view angle"): with the switch on, the
wheel changes the view angle with the position fixed instead of dollying
(:meth:`~_pva.views.camera.CameraObserver.set_wheel_mode`); Follow then
refills the LOS / FOV rows from the changed angle.

Every edit applies.  A field change -- any pose spin or the **View**
combo -- applies the whole state in one call
(:meth:`~_pva.views.camera.CameraObserver.apply_state`): position,
p-angle, the chosen view source, and solar north.  Spins commit like
the parameter pane's: on Enter, focus-out, or a step, never per
keystroke.  There are no Get, Set, or Follow controls: the fields
always track the camera (a permanent
:meth:`~_pva.views.camera.CameraObserver.set_follow`, so every camera
gesture refills them from the live pose, and binding a Plotter fills
them at once).  A refill never applies back.  There is no View up row;
the applied up vector is the camera's current one, read just before
each apply.

The ``focus_mode_combo`` is titled **View**
(``VIEW_MODE_ORDER``/``FOCUS_MODE_LABELS``, :mod:`~_pva.base.observer`):
Field of View, Line of Sight, or Explicit Focus.  It picks which one of
three focal-point rows is shown -- FOV rmin, LOS view, or Focus
(r, θ, φ) (their cards' ``setVisible``) -- mutually exclusive with each
other, mirroring the Camera node's own ``focus_mode`` param.  A
``ValueError`` (FOV rmin not smaller than the observer distance, or a
degenerate pose rejected by :func:`~_pva.base.observer.check_pose`)
shows on the inline ``apply_error`` label rather than reaching the
plotter; the next successful apply clears it.  With no Plotter bound an
edit does nothing.

**Reset** shows that same label, fields left unchanged, when the
*plotter's own* pose already reads back degenerate
(:meth:`~_pva.views.camera.CameraObserver.read` raising) -- a stale
``NaN`` already in ``camera.up``, or a degenerate derived roll.  It is
the last button of the Views card's row: it fits the camera to the visible scene, replacing
the VTK ``r`` key OnChar binding the app swallows
(:meth:`~_pva.views.camera.CameraObserver.reset`).  It does not clear
the letterbox, and refills the pose spins from the resulting state.

The Position row, and the Focus row (shown only in Explicit Focus
mode), each carry a **⌖** button matching the parameter pane's own
(:mod:`~_pva.views.panes`): the next click in the selected combo
Plotter's own viewport fills that row's three spins and applies at
once, exactly like typing the values by hand.  The arming is injected
(``arm_pick``, an ``UInputController.arm_plotter_pick``-shaped
callable); with none given (headless, or every other existing
construction site) both buttons are permanently disabled, keeping this
module pyvista-free.

Saved views.  The **Views** card leads the tab: a list of named camera
views (the global :class:`~_pva.base.camera_views.CameraViews` store)
with **Save**, **Apply**, **Rename**, **Delete** (two-step), and
**→ Node**.  Save captures the bound viewport's raw pose, the View mode,
Solar north, and the armed letterbox under a prompted name (prefilled
with the next free "View N").  Apply -- also double-click or Enter on a
row, and :meth:`recall_view` for the keyboard recall -- replays the pose
and letterbox onto the viewport (marked fitted) and View / Solar north
onto the pane's per-Plotter memory; on a spherical frame only the raw
pose is replayed.  Rename edits the row inline and reverts on a blank or
duplicate name.  → Node applies the view, then asks the injected
``make_camera_node`` (``GraphEditingController.add_camera_node``) for a
Camera node seeded from the now-live camera; with none given the button
stays disabled.  The pose kit comes from :mod:`~_pva.base.camera_pose`,
never from ``base/plot3d``, so this module stays pyvista-free.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from superqt import QToggleSwitch

from ..base.camera_pose import apply_pose, pose_from_entry, pose_to_entry, read_pose
from ..base.camera_views import CameraView, CameraViews
from ..base.frames import (
    FRAME_LABELS,
    FRAME_ORDER,
    effective_display_units,
    frame_component_labels,
    frame_unit_family,
    from_frame,
    to_frame,
)
from ..base.nodes.plotter import PlotterNode
from ..base.observer import (
    FOCUS_MODE_LABELS,
    VIEW_MODE_ORDER,
    los_view_angle,
    rmin_to_view_angle,
    scale_los_to_view_angle,
    view_angle_to_rmin,
)
from ..base.units import convert, preferred_unit
from ..models.graph import GraphModel
from ..models.node import NodeModel
from .camera import CameraObserver, ObserverState
from .cards import ParamCard, card_row, card_stack
from .menus import ask_name
from .settings import ConfirmButton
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

#: Decimals shown by a Position / Focus component, or any angle-unit spin
#: (P-angle, LOS, View angle), displaying radians (every other unit uses
#: ``METRICS["observer_decimals"]``).
_RAD_DECIMALS = 5

#: Rows the Views list always reserves room for (it scrolls beyond).
_VIEWS_LIST_ROWS = 6

#: The up vector applied when no plotter is bound (and the fallback if
#: the live read fails), as ``(r, θ, φ)``: pyvisual's documented
#: ``ObserverMixin.observer_viewup`` default,
#: ``SphericalCoordinate(r=1.0, t=0.0, p=0.0)`` (pyvisual/core/mixins.py,
#: the ``observer_viewup`` docstring example) -- solar north, ``+z``.
_DEFAULT_VIEWUP: tuple[float, float, float] = (1.0, 0.0, 0.0)


def _angle_spin(parent: QWidget, suffix: str) -> CompactDoubleSpinBox:
    spin = CompactDoubleSpinBox(parent)
    spin.setKeyboardTracking(False)
    spin.setDecimals(int(METRICS["observer_decimals"]))
    spin.setRange(-_SPIN_RANGE, _SPIN_RANGE)
    spin.setSuffix(suffix)
    return spin


def _share_line(spin: CompactDoubleSpinBox) -> CompactDoubleSpinBox:
    """Let ``spin`` take an equal share of its row's width (pair with
    a layout stretch of 1)."""
    spin.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    return spin


@dataclass
class _VectorRow:
    """One Position / Focus ``(r, θ, φ)`` row: ``widget`` (the card's
    field, two lines), its first-line ``layout`` (labels, spins, unit
    buttons), its ``trailing`` second line (frame combo, stretch, ⌖),
    and the controls (``pick`` is ``None`` without a ⌖ button)."""

    widget: QWidget
    layout: QHBoxLayout
    trailing: QHBoxLayout
    labels: tuple[QLabel, QLabel, QLabel]
    spins: tuple[CompactDoubleSpinBox, CompactDoubleSpinBox, CompactDoubleSpinBox]
    unit_buttons: tuple[QToolButton, QToolButton, QToolButton]
    frame_combo: QComboBox
    pick: QPushButton | None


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
    camera_views : CameraViews, optional
        The saved-views store the Views card lists and edits.  With
        ``None`` (every existing construction site) the tab keeps a
        private, never-persisted store.
    make_camera_node : callable, optional
        ``make_camera_node(plotter_node_id) -> int | None`` -- the
        → Node button's action (the app passes
        ``GraphEditingController.add_camera_node``).  With ``None`` the
        button is permanently disabled.
    """

    def __init__(
        self,
        graph_model: GraphModel,
        resolve_viewport: Callable[[int], Any | None],
        parent: QWidget | None = None,
        *,
        arm_pick: Callable[[int, Callable[[tuple[float, float, float]], None]], bool]
        | None = None,
        camera_views: CameraViews | None = None,
        make_camera_node: Callable[[int], int | None] | None = None,
    ) -> None:
        super().__init__(parent)
        self._graph_model = graph_model
        self._resolve_viewport = resolve_viewport
        self._arm_pick = arm_pick
        self._camera_views = (
            camera_views if camera_views is not None else CameraViews(autosave=False)
        )
        self._make_camera_node = make_camera_node
        #: True from the Rename press until the inline editor closes, so
        #: a store notification never rebuilds the list under the editor.
        self._rename_in_flight = False
        self._camera = CameraObserver()
        self._camera.set_follow(True, self._on_follow_update)
        self._updating = False
        self._title_connections: dict[int, NodeModel] = {}
        #: ``{plotter id: (View mode, Solar north, wheel mode)}`` last set
        #: by the user for each Plotter; never-edited Plotters are absent.
        self._view_states: dict[int, tuple[str, bool, str]] = {}
        #: The unit each Position/Focus r spin and FOV rmin
        #: (:attr:`_length_unit`), and each θ/φ spin, P-angle, and LOS
        #: view spin (:attr:`_angle_unit`), is *currently showing* --
        #: not necessarily the live setting: :meth:`refresh_units`
        #: reads the fields back against these before updating them, so
        #: a settings edit converts against what the spins actually
        #: hold rather than double-converting against the already-
        #: changed live preference.
        self._angle_unit = preferred_unit("deg")
        self._length_unit = preferred_unit("R_sun")
        #: Position / Focus rows' in-tab display frame and per-component
        #: unit overrides (not persisted; a frame change clears the
        #: overrides), and the units each row is *currently showing*
        #: (:meth:`_apply_row_units` refreshes it) -- fields are read
        #: back against these, never against the live setting.
        self._frames: dict[str, str] = {"position": "rtp", "focus": "rtp"}
        self._overrides: dict[str, list[str | None]] = {
            "position": [None, None, None],
            "focus": [None, None, None],
        }
        self._shown_units: dict[str, tuple[str, str, str]] = {
            key: effective_display_units("rtp", None) for key in self._frames
        }

        content = QWidget(self)
        self._stack = card_stack(content)
        #: The boxed rows by key (``views`` / ``plotter`` / ``position`` /
        #: ``p_angle`` / ``focus_mode`` / ``focus`` / ``los`` / ``fov``
        #: / ``view_angle`` / ``solar_north`` / ``wheel``), in stack order.
        self.cards: dict[str, ParamCard] = {}

        self._build_views_card(content)

        self.plotter_combo = QComboBox(content)
        compact_combo(self.plotter_combo)
        self._add_card("plotter", "Plotter", self.plotter_combo, content)

        self.position_row = self._vector_row(content, "position", pick=True)
        self.position_spins = self.position_row.spins
        self.position_pick = self.position_row.pick
        self._add_card("position", "Position", self.position_row.widget, content)

        self.p_angle_spin = _angle_spin(content, "")
        self._add_card("p_angle", "P-angle", self.p_angle_spin, content)

        self.focus_mode_combo = QComboBox(content)
        compact_combo(self.focus_mode_combo)
        for mode in VIEW_MODE_ORDER:
            self.focus_mode_combo.addItem(FOCUS_MODE_LABELS[mode], mode)
        self._add_card("focus_mode", "View", self.focus_mode_combo, content)

        self.focus_row = self._vector_row(content, "focus", pick=True)
        self.focus_spins = self.focus_row.spins
        self.focus_pick = self.focus_row.pick
        self._add_card("focus", "Focus", self.focus_row.widget, content)

        los_row = QHBoxLayout()
        self.los_spins = tuple(_angle_spin(content, "") for _ in range(4))
        for spin in self.los_spins:
            los_row.addWidget(_share_line(spin), 1)
        pack_row(los_row, stretch=False)
        self._add_card("los", "LOS view", los_row, content)

        self.fov_spin = CompactDoubleSpinBox(content)
        self.fov_spin.setKeyboardTracking(False)
        self.fov_spin.setDecimals(int(METRICS["observer_decimals"]))
        self.fov_spin.setRange(0.0, _SPIN_RANGE)
        self._add_card("fov", "FOV rmin", self.fov_spin, content)

        self.view_angle_spin = _angle_spin(content, "")
        self.view_angle_spin.setRange(0.0, _SPIN_RANGE)
        self._add_card("view_angle", "View angle", self.view_angle_spin, content)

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

        wheel_row = QHBoxLayout()
        self.wheel_check = QToggleSwitch("Scroll zooms view angle", content)
        wheel_row.addWidget(self.wheel_check)
        pack_row(wheel_row)
        self._add_card("wheel", "Scroll wheel", wheel_row, content)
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
            *self.position_row.unit_buttons,
            self.position_row.frame_combo,
            self.position_pick,
            self.p_angle_spin,
            self.focus_mode_combo,
            *self.focus_spins,
            *self.focus_row.unit_buttons,
            self.focus_row.frame_combo,
            self.focus_pick,
            *self.los_spins,
            self.fov_spin,
            self.view_angle_spin,
            self.reset_button,
            self.solar_north_check,
            self.wheel_check,
        )

        #: LOS/FOV + Solar north (and the Focus combo that picks
        #: between them) + P-angle: forced off outright on a
        #: ``"spherical"`` viewport -- meaningless without real
        #: solar-frame Cartesian geometry
        #: (:meth:`_bind_current_plotter`).  ``CameraObserver.
        #: apply_state``'s spherical branch never applies p_angle
        #: (mirrors ``_PickArming.apply_camera``'s node-side raw
        #: branch, which ignores ``p_angle`` outright too), so leaving
        #: the spin enabled would silently do nothing on apply.
        self._spherical_disabled: tuple[QWidget, ...] = (
            self.position_row.frame_combo,
            *self.position_row.unit_buttons,
            self.focus_row.frame_combo,
            *self.focus_row.unit_buttons,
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
        self.reset_button.clicked.connect(self._on_reset)
        self._wire_views_card()
        self.focus_mode_combo.currentIndexChanged.connect(self._on_focus_mode_changed)
        for spin in (
            *self.position_spins,
            self.p_angle_spin,
            *self.focus_spins,
        ):
            spin.valueChanged.connect(self._on_field_changed)
        for spin in self.los_spins[:2]:
            spin.valueChanged.connect(self._on_field_changed)  # x0, x1: no angle coupling
        for spin in self.los_spins[2:]:
            spin.valueChanged.connect(self._on_los_height_changed)  # y0, y1 -> angle
        self.fov_spin.valueChanged.connect(self._on_fov_changed)  # rmin -> angle
        self.view_angle_spin.valueChanged.connect(self._on_view_angle_changed)
        self.solar_north_check.toggled.connect(self._on_solar_north_toggled)
        self.wheel_check.toggled.connect(self._on_wheel_toggled)
        graph_model.nodeAdded.connect(self._on_graph_structure_changed)
        graph_model.nodeRemoved.connect(self._on_graph_structure_changed)
        graph_model.selectionChanged.connect(self._on_selection_changed)
        # Setting the main Plotter changes the combo's own "(main)"
        # label/sort order and the bound observer's frame, both needing
        # a full rebuild -- exactly like a node add/remove, so the same
        # slot handles it (its argument is ignored either way).
        graph_model.mainPlotterChanged.connect(self._on_graph_structure_changed)

        self._apply_suffixes()
        self._apply_row_units()
        self._update_focus_rows()
        self._rebuild_combo()
        self._rebuild_views_list()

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

    def _vector_row(
        self, content: QWidget, key: str, *, pick: bool = False
    ) -> _VectorRow:
        """One ``(r, θ, φ)`` row (Position / Focus): the stored point
        is r in R_sun, θ/φ in radians (mixin-native units) -- shown in
        the row's display frame and units (:meth:`_apply_row_units`
        sets the labels, unit buttons, and frame combo once every row
        exists).  Each component is a label, an expanding spin box with
        no suffix, and a ``role="unit"`` button whose menu overrides
        that component's unit; ``pick`` appends a ⌖ button (styled like
        the parameter pane's own, :mod:`~_pva.views.panes`), and the
        frame combo closes the row.  The row is packed without a
        trailing stretch, so the spins share the line.  The row is two
        lines inside one widget: the components above, the frame combo
        (left), a stretch, and the ⌖ button below."""
        widget = QWidget(content)
        outer = QVBoxLayout(widget)
        outer.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        trailing = QHBoxLayout()
        outer.addLayout(row)
        outer.addLayout(trailing)
        labels: list[QLabel] = []
        spins: list[CompactDoubleSpinBox] = []
        buttons: list[QToolButton] = []
        for i in range(3):
            label = QLabel("", content)
            labels.append(label)
            row.addWidget(label)
            if i == 0:
                spin = CompactDoubleSpinBox(content)
                spin.setKeyboardTracking(False)
                spin.setDecimals(int(METRICS["observer_decimals"]))
                spin.setRange(-_SPIN_RANGE, _SPIN_RANGE)
            else:
                spin = _angle_spin(content, "")
            spins.append(spin)
            row.addWidget(_share_line(spin), 1)
            button = QToolButton(content)
            button.setProperty("role", "unit")
            button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
            button.setToolTip("Display unit")
            buttons.append(button)
            row.addWidget(button)
        pick_button: QPushButton | None = None
        if pick:
            pick_button = QPushButton(icon_glyph("pick"), content)
            pick_button.setFixedWidth(int(METRICS["pick_button_width"]))
            pick_button.setProperty("role", "glyph")
            pick_button.setToolTip("Pick from the 3-D view")
        combo = QComboBox(content)
        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        combo.setToolTip("Display frame")
        for frame in FRAME_ORDER:
            combo.addItem(FRAME_LABELS[frame], frame)
        combo.currentIndexChanged.connect(
            lambda index, k=key: self._on_frame_changed(k, index)
        )
        pack_row(row, stretch=False)
        trailing.setSpacing(int(METRICS["form_label_spacing"]))
        trailing.addWidget(combo)
        trailing.addStretch(1)
        if pick_button is not None:
            trailing.addWidget(pick_button)
        return _VectorRow(
            widget,
            row,
            trailing,
            tuple(labels),  # type: ignore[arg-type]
            tuple(spins),  # type: ignore[arg-type]
            tuple(buttons),  # type: ignore[arg-type]
            combo,
            pick_button,
        )

    def _vector_rows(self) -> dict[str, _VectorRow]:
        return {"position": self.position_row, "focus": self.focus_row}

    # -- Views card ------------------------------------------------------------

    def _build_views_card(self, content: QWidget) -> None:
        """The Views card: list, button row, inline error -- the first
        card in the stack."""
        body = QWidget(content)
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)

        self.views_list = QListWidget(content)
        self.views_list.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.views_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._reserve_views_list_height()
        self.views_list.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        body_layout.addWidget(self.views_list)

        self.views_buttons_row = QHBoxLayout()
        self.views_save_button = QToolButton(content)
        self.views_save_button.setText("Save")
        self.views_apply_button = QToolButton(content)
        self.views_apply_button.setText("Apply")
        self.views_rename_button = QToolButton(content)
        self.views_rename_button.setText("Rename")
        self.views_delete_button = ConfirmButton("Delete", content)
        self.views_node_button = QToolButton(content)
        self.views_node_button.setText("→ Node")
        for button in (
            self.views_save_button,
            self.views_apply_button,
            self.views_rename_button,
            self.views_delete_button,
            self.views_node_button,
        ):
            self.views_buttons_row.addWidget(button)
        self.reset_button = QToolButton(content)
        self.reset_button.setText("Reset")
        self.views_buttons_row.addWidget(self.reset_button)
        pack_row(self.views_buttons_row)
        body_layout.addLayout(self.views_buttons_row)

        self.views_error = QLabel("", content)
        self.views_error.setProperty("role", "error")
        self.views_error.setWordWrap(True)
        self.views_error.setVisible(False)
        body_layout.addWidget(self.views_error)

        self._add_card("views", "Views", body, content)

    def _reserve_views_list_height(self) -> None:
        """Keep room for :data:`_VIEWS_LIST_ROWS` rows whatever the item
        count (the list scrolls beyond them)."""
        row_height = self.views_list.sizeHintForRow(0)
        if row_height <= 0:
            row_height = self.views_list.fontMetrics().height() + 2 * int(
                METRICS["field_pad_v"]
            )
        self.views_list.setMinimumHeight(
            _VIEWS_LIST_ROWS * row_height + 2 * self.views_list.frameWidth()
        )

    def _wire_views_card(self) -> None:
        self._camera_views.subscribe(self._on_camera_views_changed)
        self.views_list.itemActivated.connect(self._on_view_activated)
        self.views_list.currentItemChanged.connect(self._on_view_current_changed)
        self.views_list.itemChanged.connect(self._on_view_item_edited)
        self.views_list.itemDelegate().closeEditor.connect(self._on_view_editor_closed)
        self.views_save_button.clicked.connect(self._on_view_save)
        self.views_apply_button.clicked.connect(self._on_view_apply)
        self.views_rename_button.clicked.connect(self._on_view_rename)
        self.views_delete_button.confirmed.connect(self._on_view_delete)
        self.views_node_button.clicked.connect(self._on_view_node)

    def _selected_view(self) -> CameraView | None:
        item = self.views_list.currentItem()
        if item is None:
            return None
        return self._camera_views.get(item.data(Qt.ItemDataRole.UserRole))

    def _update_views_buttons(self) -> None:
        bound = self._camera.plotter is not None
        selected = self._selected_view() is not None
        self.views_save_button.setEnabled(bound)
        self.views_apply_button.setEnabled(bound and selected)
        self.views_rename_button.setEnabled(selected)
        self.views_delete_button.setEnabled(selected)
        self.views_node_button.setEnabled(
            bound and selected and self._make_camera_node is not None
        )

    def _rebuild_views_list(self, select: str | None = None) -> None:
        """Rebuild the list from the store, keeping the selection by name
        (or selecting ``select``); skipped while a rename edit is open."""
        if self._rename_in_flight:
            return
        current = select
        if current is None:
            item = self.views_list.currentItem()
            if item is not None:
                current = item.data(Qt.ItemDataRole.UserRole)
        was_updating = self._updating
        self._updating = True
        blocked = self.views_list.blockSignals(True)
        try:
            self.views_list.clear()
            row = -1
            for index, view in enumerate(self._camera_views.views()):
                item = QListWidgetItem(view.name)
                item.setData(Qt.ItemDataRole.UserRole, view.name)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)
                self.views_list.addItem(item)
                if view.name == current:
                    row = index
            if row >= 0:
                self.views_list.setCurrentRow(row)
        finally:
            self.views_list.blockSignals(blocked)
            self._updating = was_updating
        self._reserve_views_list_height()
        self._update_views_buttons()

    def _on_camera_views_changed(self) -> None:
        if self._rename_in_flight:
            return
        self._rebuild_views_list()

    def _on_view_current_changed(self, *_args: object) -> None:
        self._show_views_error(None)
        self._update_views_buttons()

    def _show_views_error(self, message: str | None) -> None:
        self.views_error.setText(message or "")
        self.views_error.setVisible(message is not None)

    def _capture_view(self, name: str) -> CameraView:
        """The bound viewport's full state as a :class:`CameraView`."""
        node_id = self.plotter_combo.currentData()
        viewport = self._resolve_viewport(int(node_id)) if node_id is not None else None
        return CameraView(
            name=name,
            pose=pose_to_entry(read_pose(self._camera.plotter)),
            view=str(self.focus_mode_combo.currentData()),
            solar_north=self.solar_north_check.isChecked(),
            letterbox=getattr(viewport, "letterbox_aspect", None),
        )

    def _on_view_save(self) -> None:
        if self._camera.plotter is None:
            return
        self._show_views_error(None)
        name = ask_name(
            self, "Save View", "Name:", text=self._camera_views.unique_name("View")
        )
        if name is None:
            return
        if not self._camera_views.add(self._capture_view(name)):
            self._show_views_error(f"A view named '{name}' already exists")
            return
        self._select_view_row(name)

    def _select_view_row(self, name: str) -> None:
        for row in range(self.views_list.count()):
            if self.views_list.item(row).data(Qt.ItemDataRole.UserRole) == name:
                self.views_list.setCurrentRow(row)
                return

    def _apply_view(self, view: CameraView) -> bool:
        """Replay ``view`` onto the bound Plotter's viewport; False when
        none is bound.  The fields refill from the resulting camera
        without applying back."""
        node_id = self.plotter_combo.currentData()
        viewport = self._resolve_viewport(int(node_id)) if node_id is not None else None
        plotter = getattr(viewport, "plotter", None) if viewport is not None else None
        if plotter is None:
            return False
        self._show_views_error(None)
        self._show_apply_error(None)
        apply_pose(plotter, pose_from_entry(view.pose))
        viewport.mark_fitted()
        if self._camera.frame != "spherical":
            viewport.set_letterbox(view.letterbox)
            wheel = self._wheel_mode()  # a saved view never changes the wheel mode
            self._show_view_state(view.view, view.solar_north, wheel, reinstall_off=True)
            self._view_states[int(node_id)] = (view.view, view.solar_north, wheel)
        plotter.render()
        self._fill_from_camera()
        return True

    def _on_view_apply(self) -> None:
        view = self._selected_view()
        if view is not None:
            self._apply_view(view)

    def _on_view_activated(self, item: QListWidgetItem) -> None:
        view = self._camera_views.get(item.data(Qt.ItemDataRole.UserRole))
        if view is not None:
            self._apply_view(view)

    def recall_view(self, index: int, plotter_id: int | None = None) -> bool:
        """Apply the ``index``-th saved view (list order, from 0),
        optionally after binding the combo to ``plotter_id`` -- the
        keyboard recall's entry point.  False when ``index`` is out of
        range or no viewport is bound."""
        views = self._camera_views.views()
        if not (0 <= index < len(views)):
            return False
        if plotter_id is not None:
            combo_index = self.plotter_combo.findData(plotter_id)
            if combo_index >= 0:
                self.plotter_combo.setCurrentIndex(combo_index)
        self._select_view_row(views[index].name)
        return self._apply_view(views[index])

    def _on_view_rename(self) -> None:
        item = self.views_list.currentItem()
        if item is None:
            return
        self._rename_in_flight = True
        self.views_list.editItem(item)

    def _on_view_editor_closed(self, *_args: object) -> None:
        """The inline editor closed (committed or canceled): rebuild from
        the store, which any notification during the edit skipped."""
        if not self._rename_in_flight:
            return
        self._rename_in_flight = False
        self._rebuild_views_list()

    def _on_view_item_edited(self, item: QListWidgetItem) -> None:
        if self._updating:
            return
        old = item.data(Qt.ItemDataRole.UserRole)
        new = item.text().strip()
        error: str | None = None
        prior = self._rename_in_flight
        self._rename_in_flight = True
        try:
            if new == old:
                pass
            elif not new:
                error = "A view name is required"
            elif not self._camera_views.rename(old, new):
                error = f"A view named '{new}' already exists"
            else:
                old = new
        finally:
            self._rename_in_flight = prior
        was_updating = self._updating
        self._updating = True
        try:
            item.setData(Qt.ItemDataRole.UserRole, old)
            item.setText(old)
        finally:
            self._updating = was_updating
        self._show_views_error(error)

    def _on_view_delete(self) -> None:
        view = self._selected_view()
        if view is not None:
            self._camera_views.remove(view.name)

    def _on_view_node(self) -> None:
        view = self._selected_view()
        node_id = self.plotter_combo.currentData()
        if view is None or node_id is None or self._make_camera_node is None:
            return
        if not self._apply_view(view):
            return
        self._make_camera_node(int(node_id))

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
        self._view_states = {}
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
        live_ids = {node.id for node in plotters}
        self._view_states = {
            pid: state for pid, state in self._view_states.items() if pid in live_ids
        }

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
        if frame == "spherical":
            # Raw, non-physical coordinates: always the stored r/θ/φ,
            # no frame or unit choice (applied before any refill below).
            self._frames = {"position": "rtp", "focus": "rtp"}
            self._overrides = {k: [None, None, None] for k in self._frames}
            self._apply_row_units()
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
            # plotter; the pane shows what was last set for the *new*
            # one (never-seen: the current View mode, Solar north off),
            # re-installing the terrain style when it was on.  A
            # spherical frame is forced explicit / off below, and
            # nothing is recorded for it.
            if frame != "spherical" and node_id is not None:
                view, solar, wheel = self._view_states.get(
                    int(node_id), (self.focus_mode_combo.currentData(), False, "dolly")
                )
                self._show_view_state(view, solar, wheel, reinstall_off=False)
            else:
                wheel = "dolly"
                if node_id is not None and int(node_id) in self._view_states:
                    wheel = self._view_states[int(node_id)][2]
                self._show_view_state(
                    self.focus_mode_combo.currentData(), False, wheel, reinstall_off=False
                )
            self._fill_from_camera()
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
            if node_id is not None:
                self._view_states[int(node_id)] = ("explicit", False, self._wheel_mode())
            self._fill_from_camera()
        self._set_controls_enabled(plotter is not None)
        if frame == "spherical":
            # LOS/FOV/Solar north: meaningless without
            # real solar-frame Cartesian geometry -- force View back
            # to Explicit Focus and disable the lot, overriding the general
            # enable above.
            self._updating = True
            try:
                self.focus_mode_combo.setCurrentIndex(
                    self.focus_mode_combo.findData("explicit")
                )
            finally:
                self._updating = False
            self._update_focus_rows()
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
        self._update_views_buttons()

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
        self._record_view_state()
        self._on_field_changed()

    def _record_view_state(self) -> None:
        """Remember the current View mode, Solar north, and Scroll wheel switch for the combo's
        Plotter -- a user edit only (never while a programmatic fill is
        running)."""
        node_id = self.plotter_combo.currentData()
        if self._updating or node_id is None:
            return
        self._view_states[int(node_id)] = (
            self.focus_mode_combo.currentData(),
            self.solar_north_check.isChecked(),
            self._wheel_mode(),
        )

    def _show_view_state(
        self, view: str, solar: bool, wheel: str, *, reinstall_off: bool
    ) -> None:
        """Show ``view`` / ``solar`` / ``wheel`` on the pane without
        applying a pose: the combo under ``_updating``, the checks with
        signals blocked, the bound Plotter's terrain style installed when
        ``solar`` (and, with ``reinstall_off``, removed when not), and its
        wheel routed to match."""
        self._updating = True
        try:
            index = self.focus_mode_combo.findData(view)
            if index >= 0:
                self.focus_mode_combo.setCurrentIndex(index)
        finally:
            self._updating = False
        self._update_focus_rows()
        blocked = self.solar_north_check.blockSignals(True)
        self.solar_north_check.setChecked(solar)
        self.solar_north_check.blockSignals(blocked)
        if solar or reinstall_off:
            self._camera.set_solar_north(solar)
        self._show_wheel(wheel)

    def view_state(self, plotter_id: int) -> tuple[str, bool, str]:
        """The ``(View mode, Solar north, wheel mode)`` for
        ``plotter_id``: the live pane values for the combo's current
        Plotter, else what was last set for it, else ``(the combo's
        current mode, False, "dolly")`` -- what the pane shows when
        switched to a Plotter never touched."""
        mode = str(self.focus_mode_combo.currentData())
        if self.plotter_combo.currentData() == plotter_id:
            return (mode, self.solar_north_check.isChecked(), self._wheel_mode())
        return self._view_states.get(plotter_id, (mode, False, "dolly"))

    def restore_view_states(self, states: Mapping[int, tuple[str, bool, str]]) -> None:
        """Replace the per-Plotter memory (a session load) and re-apply it
        to the bound Plotter, then refill the spins from the live camera.
        Ids no longer in the graph are dropped; a spherical frame stays
        Explicit Focus with Solar north off (its wheel mode still
        applies)."""
        graph = self._graph_model.base
        self._view_states = {
            int(pid): (view, bool(solar), wheel)
            for pid, (view, solar, wheel) in states.items()
            if pid in graph
        }
        node_id = self.plotter_combo.currentData()
        viewport = self._resolve_viewport(int(node_id)) if node_id is not None else None
        frame = getattr(viewport, "frame", "cartesian") if viewport is not None else "cartesian"
        if node_id is not None and int(node_id) in self._view_states:
            view, solar, wheel = self._view_states[int(node_id)]
            if frame == "spherical":
                self._show_wheel(wheel)  # View / Solar north stay explicit / off
            else:
                self._show_view_state(view, solar, wheel, reinstall_off=True)
        self._fill_from_camera()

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
        self, rtp: tuple[float, float, float], key: str
    ) -> tuple[float, float, float]:
        """A native ``(r, θ, φ)`` triple (R_sun, rad, rad) as shown in
        row ``key``'s current frame and units -- a no-op on a
        ``"spherical"`` viewport, where these are raw, non-physical
        ``camera.position``/``.focal_point``/``.up`` coordinates
        (:meth:`~_pva.views.camera.CameraObserver.read`'s own
        docstring: "meaningless" run through the R_sun/rad spherical
        conversion, exactly like pyvisual's own ``observer_position``
        round trip)."""
        if self._camera.frame != "cartesian":
            return rtp
        return to_frame(rtp, self._frames[key], self._shown_units[key])

    def _rtp_from_display(
        self, values: tuple[float, float, float], key: str
    ) -> tuple[float, float, float]:
        """The inverse of :meth:`_rtp_to_display` (same spherical-
        viewport no-op)."""
        if self._camera.frame != "cartesian":
            return values
        return from_frame(values, self._frames[key], self._shown_units[key])

    def _fill_position(self, rtp: tuple[float, float, float]) -> None:
        """The Position ⌖'s pick callback: fill the spins, then apply."""
        self._updating = True
        try:
            for spin, value in zip(
                self.position_spins, self._rtp_to_display(rtp, "position"), strict=True
            ):
                spin.setValue(value)
        finally:
            self._updating = False
        self._apply()

    def _fill_focus(self, rtp: tuple[float, float, float]) -> None:
        """The Focus ⌖'s pick callback: fill the spins, then apply."""
        self._updating = True
        try:
            for spin, value in zip(
                self.focus_spins, self._rtp_to_display(rtp, "focus"), strict=True
            ):
                spin.setValue(value)
        finally:
            self._updating = False
        self._apply()

    # -- Fields <-> camera ---------------------------------------------------

    def _fill_from_camera(self) -> None:
        """Fill the fields from the bound plotter's live pose; no
        plotter or an unreadable (degenerate) pose leaves them and the
        error label alone."""
        try:
            state = self._camera.read()
        except ValueError:
            return
        if state is not None:
            self._fill(state)

    def _current_viewup(self) -> tuple[float, float, float]:
        """The camera's current up vector as ``(r, θ, φ)`` -- read live
        when a plotter is bound, else :data:`_DEFAULT_VIEWUP`."""
        if self._camera.plotter is not None:
            try:
                state = self._camera.read()
            except ValueError:
                state = None
            if state is not None:
                return state.viewup
        return _DEFAULT_VIEWUP

    def _fill(self, state: ObserverState) -> None:
        self._updating = True
        try:
            shown_position = self._rtp_to_display(state.position, "position")
            for spin, value in zip(self.position_spins, shown_position, strict=True):
                spin.setValue(value)
            shown_focus = self._rtp_to_display(state.focus, "focus")
            for spin, value in zip(self.focus_spins, shown_focus, strict=True):
                spin.setValue(value)
            self.p_angle_spin.setValue(convert(state.p_angle, "deg", self._angle_unit))
            for spin, value in zip(self.los_spins, state.los_view, strict=True):
                spin.setValue(convert(value, "deg", self._angle_unit))
            self.fov_spin.setValue(convert(state.fov_rmin, "R_sun", self._length_unit))
            self.view_angle_spin.setValue(convert(state.view_angle, "deg", self._angle_unit))
        finally:
            self._updating = False

    def _state_from_fields(self) -> ObserverState:
        return ObserverState(
            position=self._rtp_from_display(
                tuple(spin.value() for spin in self.position_spins), "position"
            ),
            focus=self._rtp_from_display(
                tuple(spin.value() for spin in self.focus_spins), "focus"
            ),
            viewup=self._current_viewup(),
            p_angle=convert(self.p_angle_spin.value(), self._angle_unit, "deg"),
            los_view=self._los_native(),
            fov_rmin=self._fov_native(),
            view_angle=convert(self.view_angle_spin.value(), self._angle_unit, "deg"),
        )

    def _apply_suffixes(self) -> None:
        """Re-apply the P-angle / LOS / View angle / FOV spins' suffixes from the
        currently tracked :attr:`_length_unit`/:attr:`_angle_unit` --
        the constructor's initial suffixes and :meth:`refresh_units`'s
        live update share this.  The Position / Focus rows carry their
        units on buttons instead (:meth:`_apply_row_units`)."""
        length_suffix = suffix_for(self._length_unit)
        angle_suffix = suffix_for(self._angle_unit)
        angle_decimals = (
            _RAD_DECIMALS if self._angle_unit == "rad" else int(METRICS["observer_decimals"])
        )
        for spin in (self.p_angle_spin, *self.los_spins, self.view_angle_spin):
            spin.setSuffix(angle_suffix)
            spin.setDecimals(angle_decimals)
        self.fov_spin.setSuffix(length_suffix)

    def _apply_row_units(self) -> None:
        """Recompute each Position / Focus row's shown units from its
        frame, overrides, and the live length setting, then refresh its
        component labels, unit buttons (text and menu), and frame combo
        -- without applying anything."""
        was_updating = self._updating
        self._updating = True
        try:
            for key, row in self._vector_rows().items():
                frame = self._frames[key]
                units = effective_display_units(frame, self._overrides[key])
                self._shown_units[key] = units
                for label, text in zip(row.labels, frame_component_labels(frame)):
                    label.setText(text)
                for i, button in enumerate(row.unit_buttons):
                    old = button.menu()
                    menu = QMenu(button)
                    for unit in frame_unit_family(frame, i):
                        action = menu.addAction(unit)
                        action.setCheckable(True)
                        action.setChecked(unit == units[i])
                        action.triggered.connect(
                            lambda _checked=False, k=key, c=i, u=unit: (
                                self._on_unit_picked(k, c, u)
                            )
                        )
                    button.setMenu(menu)
                    button.setText(units[i])
                    row.spins[i].setDecimals(
                        _RAD_DECIMALS
                        if units[i] == "rad"
                        else int(METRICS["observer_decimals"])
                    )
                    if old is not None:
                        old.deleteLater()
                row.frame_combo.setCurrentIndex(row.frame_combo.findData(frame))
        finally:
            self._updating = was_updating

    def _on_frame_changed(self, key: str, index: int) -> None:
        """A row's frame combo changed: re-show the same point in the
        new frame (overrides cleared); never applies."""
        if self._updating:
            return
        frame = self._vector_rows()[key].frame_combo.itemData(index)
        if frame is None or frame == self._frames[key]:
            return
        state = self._state_from_fields()
        self._frames[key] = frame
        self._overrides[key] = [None, None, None]
        self._apply_row_units()
        self._fill(state)

    def _on_unit_picked(self, key: str, index: int, unit: str) -> None:
        """A component's unit menu pick: re-show the same point with
        that component in ``unit``; never applies."""
        if self._updating:
            return
        state = self._state_from_fields()
        self._overrides[key][index] = unit
        self._apply_row_units()
        self._fill(state)

    def refresh_units(self) -> None:
        """Pick up a live Settings-dialog edit to Angle unit / Length
        unit (``PaneDocks.on_setting_applied``): read the fields back
        to native against the unit they are *currently* showing,
        switch to the new preferred units, re-apply every suffix and
        row unit, then refill from that native state -- the apply
        target (always native, :meth:`_state_from_fields`) is
        unaffected either way.  Only the P-angle / LOS / FOV spins
        follow the angle setting; the Position / Focus rows follow the
        length setting alone."""
        state = self._state_from_fields()
        self._angle_unit = preferred_unit("deg")
        self._length_unit = preferred_unit("R_sun")
        self._apply_suffixes()
        self._apply_row_units()
        self._fill(state)

    def node_seed(self) -> dict[str, object]:
        """A freshly added Camera node's seed values -- the live camera
        of this tab's selected Plotter (what the fields show), falling
        back to this tab's own field values when there is no live
        plotter.  ``GraphEditingController.camera_seed`` calls this and
        sets each key onto the new node's params (``app.py`` wires
        ``camera_seed = camera_tab.node_seed``).

        Returns
        -------
        dict of str to object
            Exactly the Camera node's six pose params: ``position``,
            ``p_angle``, ``focus_mode``, ``focal``, ``los_view``,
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
            "p_angle": state.p_angle,
            "focus_mode": self.focus_mode_combo.currentData(),
            "focal": state.focus,
            "los_view": state.los_view,
            "fov_rmin": state.fov_rmin,
        }

    def _on_field_changed(self, *_args: object) -> None:
        if self._updating:
            return
        self._apply()

    def _apply(self) -> None:
        """Apply the whole field state to the bound plotter; a no-op
        with none bound, a ``ValueError`` shows inline."""
        if self._camera.plotter is None:
            return
        self._show_apply_error(None)
        try:
            self._camera.apply_state(
                self._state_from_fields(),
                focus_mode=self.focus_mode_combo.currentData(),
                solar_north=self.solar_north_check.isChecked(),
            )
        except ValueError as exc:
            self._show_apply_error(str(exc))
            return
        self._refill_view_angle()

    def _los_native(self) -> tuple[float, float, float, float]:
        return tuple(convert(spin.value(), self._angle_unit, "deg") for spin in self.los_spins)

    def _fov_native(self) -> float:
        return convert(self.fov_spin.value(), self._length_unit, "R_sun")

    def _d_obs(self) -> float:
        """The Position row's observer radius in R_sun -- read back through
        the row's display frame/units (an xyz frame or a km override
        would make the raw spin meaningless)."""
        return self._rtp_from_display(tuple(s.value() for s in self.position_spins), "position")[0]

    def _set_view_angle_native(self, angle: float) -> None:
        self._updating = True
        try:
            self.view_angle_spin.setValue(convert(angle, "deg", self._angle_unit))
        finally:
            self._updating = False

    def _sync_rows_from_view_angle(self) -> None:
        """The two-way rule, angle -> row: LOS mode rescales the LOS view
        about its center to the typed height (x by the current aspect);
        FOV mode sets rmin = d_obs * sin(angle / 2); Explicit touches no
        row (the angle applies directly).  Under ``_updating``."""
        mode = self.focus_mode_combo.currentData()
        angle = convert(self.view_angle_spin.value(), self._angle_unit, "deg")
        self._updating = True
        try:
            if mode == "los":
                scaled = scale_los_to_view_angle(self._los_native(), angle)
                for spin, value in zip(self.los_spins, scaled, strict=True):
                    spin.setValue(convert(value, "deg", self._angle_unit))
            elif mode == "fov":
                rmin = view_angle_to_rmin(angle, self._d_obs())
                self.fov_spin.setValue(convert(rmin, "R_sun", self._length_unit))
        finally:
            self._updating = False

    def _on_view_angle_changed(self, *_args: object) -> None:
        if self._updating:
            return
        self._sync_rows_from_view_angle()
        self._apply()

    def _on_los_height_changed(self, *_args: object) -> None:
        """Row -> angle: a LOS y-edit rewrites the angle spin to |y1 - y0|."""
        if self._updating:
            return
        self._set_view_angle_native(los_view_angle(self._los_native()))
        self._apply()

    def _on_fov_changed(self, *_args: object) -> None:
        """Row -> angle: an rmin edit rewrites the angle spin to
        2 asin(rmin / d_obs); an rmin at or beyond d_obs leaves the angle
        alone (``_apply`` shows that error inline)."""
        if self._updating:
            return
        try:
            angle = rmin_to_view_angle(self._fov_native(), self._d_obs())
        except ValueError:
            pass
        else:
            self._set_view_angle_native(angle)
        self._apply()

    def _refill_view_angle(self) -> None:
        """After a successful apply, show the camera's actual view angle:
        in LOS/FOV mode the applied row decides it (|y1 - y0|, or the
        3-decimal rmin), and a Position edit in FOV mode moves it too."""
        try:
            state = self._camera.read()
        except ValueError:
            return
        if state is not None:
            self._set_view_angle_native(state.view_angle)

    def _wheel_mode(self) -> str:
        return "view_angle" if self.wheel_check.isChecked() else "dolly"

    def _show_wheel(self, wheel: str) -> None:
        """Show ``wheel`` on the switch (signals blocked) and route the
        bound Plotter's wheel to match (``set_wheel_mode`` is idempotent)."""
        blocked = self.wheel_check.blockSignals(True)
        self.wheel_check.setChecked(wheel == "view_angle")
        self.wheel_check.blockSignals(blocked)
        self._camera.set_wheel_mode(wheel)

    def _on_wheel_toggled(self, checked: bool) -> None:
        self._camera.set_wheel_mode("view_angle" if checked else "dolly")
        self._record_view_state()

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

    def _on_follow_update(self, state: ObserverState) -> None:
        self._fill(state)

    def _on_solar_north_toggled(self, checked: bool) -> None:
        self._camera.set_solar_north(checked)
        self._record_view_state()

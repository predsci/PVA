"""AnimateEditor: the Animate builder window (SCHEMA, "Animations").

Modeled on ``macro_ui.py``'s :class:`~_pva.views.macro_ui.MacroEditor`
(injection style, single-live-instance lifecycle, ``rebind``), reusing
its pure :func:`~_pva.views.macro_ui.node_rows` and
:class:`~_pva.views.macro_ui.KindBadgeDelegate`.  Two independent commit
seams:

- The General/Rendering/Encoding tabs commit live, field by field,
  straight through ``graph_model.update_animation`` on each edit -- a
  Settings-page style editor, not a builder-then-submit form.
- The Drivers tab is a builder-then-submit form of its own (Add new
  driver / Update the selected driver / Remove), since a driver is one
  element of the animation's ``drivers`` tuple rather than a field in
  its own right; the animation list and its driver list live in the
  left column, each with its own New/Remove buttons.

The Encoding tab's **Output** combo chooses Movie, Movie and frames, or
Frames only (stored as the animation's ``encode`` / ``keep_frames``
pair); Frames only never runs ffmpeg and grays the codec rows.

Every commit that raises :class:`~_pva.base.errors.ValidationError`
(a duplicate name, an out-of-bounds range, a zipped length mismatch,
...) shows inline in the error label and is never applied -- the
editor never lets a bad edit reach the graph.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..base.animation import (
    BITRATE_RANGE,
    CODEC_QUALITY,
    CODECS,
    COMBINE_MODES,
    EXTERNAL_CODECS,
    PIX_FMTS,
    DRIVER_DELTA_KINDS,
    DRIVER_LIST_KINDS,
    DRIVER_RANGE_KINDS,
    WINDOW_KINDS,
    Animation,
    Driver,
    frame_count,
)
from ..base.camera_views import CameraViews
from ..base.errors import ValidationError
from ..base.nodes.abc import Node
from ..base.nodes.plotter import PlotterNode
from ..base.params import ParamKind, Parameter
from ..controllers.abc import chain_callbacks
from ..controllers.animate import AnimateController
from ..models.graph import GraphModel
from .datetime_edit import OptionalDateTimeEdit
from .macro_ui import _KIND_ROLE, _LABEL_ROLE, KindBadgeDelegate, node_rows
from .settings import ConfirmButton, disable_auto_default
from .spinboxes import CompactDoubleSpinBox, CompactSpinBox
from .style import (
    APP,
    METRICS,
    apply_form_spacing,
    apply_pane_margins,
    card_list_min_height,
    compact_combo,
    pack_row,
)

__all__ = [
    "AnimateEditor",
    "DriverCard",
    "DriverCardList",
    "driver_detail",
    "driver_summary",
    "render_eta_text",
]

#: The Encoding tab's Output combo: ``(label, data)`` in display order.
_OUTPUT_CHOICES: tuple[tuple[str, str], ...] = (
    ("Movie", "movie"),
    ("Movie and frames", "movie+frames"),
    ("Frames only", "frames"),
)

#: Each Output choice's ``(encode, keep_frames)`` pair.
_OUTPUT_FIELDS: dict[str, tuple[bool, bool]] = {
    "movie": (True, False),
    "movie+frames": (True, True),
    "frames": (False, True),
}

#: Item-data role holding the animation id on each row of the
#: animation list, mirroring ``macro_ui.py``'s card-id convention.
_ANIM_ID_ROLE = int(Qt.ItemDataRole.UserRole)

#: The right column's tab indices, in ``QTabWidget.addTab`` order.
_TAB_GENERAL, _TAB_DRIVERS, _TAB_RENDERING, _TAB_ENCODING = range(4)

_RANGE_KIND_INT = "int"
_RANGE_KIND_FLOAT = "float"
_RANGE_KIND_DATETIME = "datetime"
_RANGE_KIND_WINDOW_INT = "window_int"
_RANGE_KIND_WINDOW_FLOAT = "window_float"

#: ``_range_stack``'s page order -- also the ``QStackedWidget.
#: addWidget`` order in :meth:`AnimateEditor._build_range_stack`, so a
#: page's index here is always its actual stack index.
_RANGE_PAGE_ORDER: tuple[str, ...] = (
    _RANGE_KIND_INT,
    _RANGE_KIND_FLOAT,
    _RANGE_KIND_DATETIME,
    _RANGE_KIND_WINDOW_INT,
    _RANGE_KIND_WINDOW_FLOAT,
)


def _range_page_kind(kind: ParamKind) -> str:
    if kind in (ParamKind.INT, ParamKind.INTVECTOR):
        return _RANGE_KIND_INT
    if kind is ParamKind.DATETIME:
        return _RANGE_KIND_DATETIME
    if kind is ParamKind.INTRANGE:
        return _RANGE_KIND_WINDOW_INT
    if kind is ParamKind.RANGE:
        return _RANGE_KIND_WINDOW_FLOAT
    return _RANGE_KIND_FLOAT


#: A delta driver's CHOICE page, distinct from every range page kind.
_DELTA_KIND_CHOICE = "choice"

#: ``_delta_stack``'s page order -- also the ``QStackedWidget.
#: addWidget`` order in :meth:`AnimateEditor._build_delta_stack`.
_DELTA_PAGE_ORDER: tuple[str, ...] = (
    _RANGE_KIND_INT,
    _RANGE_KIND_FLOAT,
    _RANGE_KIND_DATETIME,
    _RANGE_KIND_WINDOW_INT,
    _RANGE_KIND_WINDOW_FLOAT,
    _DELTA_KIND_CHOICE,
)


def _delta_page_kind(kind: ParamKind) -> str:
    """A delta driver's builder page for ``kind`` -- CHOICE gets its
    own page; every other kind reuses :func:`_range_page_kind`'s
    mapping (delta shares the same int/float/datetime/window pages a
    range driver uses)."""
    if kind is ParamKind.CHOICE:
        return _DELTA_KIND_CHOICE
    return _range_page_kind(kind)


#: A DATETIME delta's display unit choices, as (label, seconds) pairs
#: -- the combo's item data is the seconds-per-unit factor stored
#: delta seconds are divided/multiplied by.
_DT_DELTA_UNITS: tuple[tuple[str, int], ...] = (
    ("seconds", 1),
    ("minutes", 60),
    ("hours", 3600),
    ("days", 86400),
)


def _dt_unit_for_seconds(seconds: float) -> tuple[str, int]:
    """The largest :data:`_DT_DELTA_UNITS` unit that divides ``seconds``
    exactly, so a loaded driver's stored delta redisplays in the unit
    the user most likely entered it in -- falls back to seconds when
    no larger unit divides it evenly."""
    for label, factor in reversed(_DT_DELTA_UNITS):
        if seconds % factor == 0:
            return label, factor
    return _DT_DELTA_UNITS[0]


def _muted_label(text: str, parent: QWidget) -> QLabel:
    label = QLabel(text, parent)
    label.setProperty("role", "muted")
    return label


def _component_labels(param: Parameter) -> tuple[str, ...]:
    if param.component_labels is not None:
        return param.component_labels
    assert param.length is not None
    return tuple(str(i) for i in range(param.length))


def driver_detail(driver: Driver) -> str:
    """The mode-summary text for one driver -- ``"range 1.0..2.0 x4"``,
    ``"delta 1.0 by 0.5 x4"``, or ``"list (a, b, c)"`` -- a
    :class:`DriverCard`'s second line, exported for tests."""
    if driver.mode == "range":
        return f"range {driver.start}..{driver.stop} x{driver.steps}"
    if driver.mode == "delta":
        return f"delta {driver.start} by {driver.delta} x{driver.steps}"
    return f"list ({', '.join(str(v) for v in driver.values)})"


def driver_summary(node: Node, driver: Driver, label: str) -> str:
    """One driver's one-line summary, using the target parameter's own
    display ``label`` (never its internal name): ``"<node title> ·
    <label>[<comp>] range 1.0..2.0 x4"`` / ``"... list (a, b, c)"`` --
    exported for tests; :class:`DriverCard` composes the same pieces on
    two lines instead of one."""
    text = label
    if driver.component is not None:
        text = f"{text}[{driver.component}]"
    return f"{node.title} · {text} {driver_detail(driver)}"


def render_eta_text(elapsed_s: float, done: int, total: int) -> str:
    """The Animate editor's ETA label text: elapsed time, plus an
    estimated-remaining time once at least one frame is done and the
    render is not yet complete.

    ``done <= 0`` or ``done >= total`` -- nothing to estimate from, or
    nothing left to estimate -- shows elapsed time alone; otherwise the
    remaining estimate is elapsed time scaled by the fraction of frames
    still outstanding. Times render as ``m:ss``, or ``h:mm:ss`` once
    the value reaches an hour."""

    def fmt(seconds: float) -> str:
        whole = max(0, round(seconds))
        hours, rem = divmod(whole, 3600)
        minutes, secs = divmod(rem, 60)
        if hours:
            return f"{hours}:{minutes:02d}:{secs:02d}"
        return f"{minutes}:{secs:02d}"

    if done <= 0 or done >= total:
        return f"{fmt(elapsed_s)} elapsed"
    remaining = elapsed_s * (total - done) / done
    return f"{fmt(elapsed_s)} elapsed · ~{fmt(remaining)} left"


def _parse_window_token(token: str, kind: ParamKind) -> tuple[Any, Any]:
    """Parse one ``lo:hi`` window-list token against a window ``kind``.

    Raises
    ------
    ValueError
        Not exactly one ``:``, or either side does not parse as the
        window's element type (``int`` for INTRANGE, ``float`` for
        RANGE).
    """
    parts = token.split(":")
    if len(parts) != 2:
        raise ValueError(f"expected lo:hi, got {token!r}")
    convert = int if kind is ParamKind.INTRANGE else float
    lo_text, hi_text = (part.strip() for part in parts)
    return (convert(lo_text), convert(hi_text))


def _parse_list_values(text: str, kind: ParamKind) -> tuple[Any, ...]:
    """Parse a comma-separated Values field against ``kind``.

    A window kind's (:data:`WINDOW_KINDS`) tokens are ``lo:hi`` pairs
    (``"0:0, 5:5, 10:20"``); every other kind's tokens are its own
    scalar values.

    Raises
    ------
    ValueError
        A token does not parse as the target kind's shape/scalar type.
    """
    raw = [piece.strip() for piece in text.split(",") if piece.strip()]
    if kind in WINDOW_KINDS:
        return tuple(_parse_window_token(piece, kind) for piece in raw)
    if kind in (ParamKind.INT, ParamKind.INTVECTOR):
        return tuple(int(piece) for piece in raw)
    if kind in (ParamKind.FLOAT, ParamKind.VECTOR, ParamKind.NUMCHOICE):
        return tuple(float(piece) for piece in raw)
    if kind is ParamKind.BOOL:
        return tuple(piece.lower() in ("1", "true", "yes", "on") for piece in raw)
    return tuple(raw)  # CHOICE / DATETIME: raw strings


def _format_list_values(values: tuple[Any, ...]) -> str:
    """Format each of ``values`` back to Values-field text -- a window
    kind's ``(lo, hi)`` pairs as ``lo:hi`` tokens (the inverse of
    :func:`_parse_window_token`), any other value via ``str``."""
    formatted = []
    for value in values:
        if isinstance(value, tuple) and len(value) == 2:
            formatted.append(f"{value[0]}:{value[1]}")
        else:
            formatted.append(str(value))
    return ", ".join(formatted)


# ---------------------------------------------------------------------------
# DriverCard / DriverCardList: the driver list rendered as clickable cards
# (mirrors macro_ui.MacroCard / MacroCardList's visual language exactly --
# same "macro_card"/"macro_cards"/"macro_card_title" style tokens, same
# "keycap" rounded-pill token reused here for the kind badge)
# ---------------------------------------------------------------------------


class DriverCard(QFrame):
    """One animation driver rendered as a card: a title bar (a ``[KIND]``
    badge pill ahead of ``"<node title> · <param label>[<component>]"``)
    over a muted mode-summary line (:func:`driver_detail`).

    ``node``/``parameter`` are ``None`` when the driver's target node (or
    its named parameter) no longer exists in the graph -- the card
    falls back to naming the missing node id, with no kind badge.
    """

    #: This card's driver index (its position in ``Animation.drivers``).
    clicked = Signal(int)

    def __init__(
        self,
        index: int,
        driver: Driver,
        node: Node | None,
        parameter: Parameter | None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setProperty("role", "macro_card")
        self.setProperty("selected", False)
        self.driver_index = index

        layout = QVBoxLayout(self)
        layout.setSpacing(int(METRICS["macro_card_gap"]))

        title_row = QHBoxLayout()
        if parameter is not None:
            badge = QLabel(parameter.kind.value.upper(), self)
            badge.setProperty("role", "keycap")
            title_row.addWidget(badge)
        if node is None:
            title_text = f"(missing node {driver.node_id}) · {driver.param}"
        else:
            label = parameter.label if parameter is not None else driver.param
            if driver.component is not None:
                label = f"{label}[{driver.component}]"
            title_text = f"{node.title} · {label}"
        self._title = QLabel(title_text, self)
        self._title.setProperty("role", "macro_card_title")
        title_row.addWidget(self._title, 1)
        layout.addLayout(title_row)

        self._detail = QLabel(driver_detail(driver), self)
        self._detail.setProperty("role", "muted")
        layout.addWidget(self._detail)

    def title_text(self) -> str:
        """The title bar's text."""
        return self._title.text()

    def detail_text(self) -> str:
        """The body row's mode-summary text."""
        return self._detail.text()

    def set_selected(self, selected: bool) -> None:
        """Set the ``selected`` dynamic property and re-polish so the
        style picks it up immediately (mirrors ``MacroCard.set_selected``)."""
        self.setProperty("selected", selected)
        self.style().unpolish(self)
        self.style().polish(self)

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.driver_index)
        super().mousePressEvent(event)


class DriverCardList(QScrollArea):
    """The Animate editor's driver list (SCHEMA, "Animations"): one
    :class:`DriverCard` per driver of the loaded animation, stacked in a
    scrollable column -- mirrors ``macro_ui.MacroCardList``, keyed by
    each driver's position in ``Animation.drivers`` (drivers carry no
    stable id of their own)."""

    #: The current driver's index, or ``None``.
    selectionChanged = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("role", "macro_cards")
        self.setWidgetResizable(True)
        self.setMinimumHeight(card_list_min_height(self.fontMetrics()))
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        self._container = QWidget(self)
        self._layout = QVBoxLayout(self._container)
        self._layout.addStretch(1)
        self.setWidget(self._container)
        self._cards: list[DriverCard] = []
        self._current_index: int | None = None

    def set_cards(
        self, entries: list[tuple[Driver, Node | None, Parameter | None]]
    ) -> None:
        """Rebuild the card column from ``entries`` (``(driver, node,
        parameter)`` triples, in display order) -- the current
        selection survives by index; if it is out of range against the
        new entries, selection clears to ``None`` and
        :attr:`selectionChanged` fires."""
        for card in self._cards:
            self._layout.removeWidget(card)
            card.setParent(None)
            card.deleteLater()
        self._cards = []
        for index, (driver, node, parameter) in enumerate(entries):
            card = DriverCard(index, driver, node, parameter, self._container)
            card.clicked.connect(self._on_card_clicked)
            self._layout.insertWidget(self._layout.count() - 1, card)
            self._cards.append(card)
        if self._current_index is not None and self._current_index >= len(entries):
            self._set_current(None)
        else:
            self._apply_selection()

    def _apply_selection(self) -> None:
        for card in self._cards:
            card.set_selected(card.driver_index == self._current_index)

    def _set_current(self, index: int | None) -> None:
        if index == self._current_index:
            return  # clicking the selected card keeps it selected
        self._current_index = index
        self._apply_selection()
        self.selectionChanged.emit(index)

    def _on_card_clicked(self, index: int) -> None:
        self._set_current(index)

    def count(self) -> int:
        """The number of cards currently shown."""
        return len(self._cards)

    def card(self, index: int) -> DriverCard:
        """The card at ``index`` (display order)."""
        return self._cards[index]

    def select(self, index: int | None) -> None:
        """Select ``index`` (or clear selection with ``None``)."""
        self._set_current(index)

    @property
    def current_index(self) -> int | None:
        """The selected driver's index, or ``None``."""
        return self._current_index


class AnimateEditor(QDialog):
    """The non-modal Animate builder window (SCHEMA, "Animations"): a
    left column (the animation list and the selected animation's
    driver list, each with its own New/Remove buttons, then Render/
    Cancel/progress/ETA) and a right column of tabs (General/Drivers/
    Rendering/Encoding) for the loaded animation's own fields.

    Parameters
    ----------
    graph_model : GraphModel
        The observable graph adapter (animations live on
        ``graph_model.base``).
    controller : AnimateController
        Drives Preview (:meth:`~AnimateController.apply_frame`) and
        Render (:meth:`~AnimateController.render`); this editor chains
        onto its ``on_progress``/``on_finished`` hooks rather than
        overwriting them.
    main_plotter_id : callable
        ``() -> int | None`` -- the live graph's main Plotter id.
    viewport_for_plotter : callable
        ``(plotter_id) -> viewport | None`` -- resolved to seed a new
        animation's Width/Height from the live viewport's current
        ``plotter.window_size``.
    clock : callable, optional
        ``() -> float`` -- the render-elapsed clock (default
        :func:`time.monotonic`); a test double injects a fake clock to
        make the ETA label's text deterministic.
    camera_views : CameraViews, optional
        The saved-views store behind the Rendering tab's Camera
        selector; the editor follows its changes while open and
        unsubscribes when closed.  With ``None`` the selector lists only
        the live viewport (plus a "(missing)" entry for a stored name).
    """

    def __init__(
        self,
        graph_model: GraphModel,
        controller: AnimateController,
        *,
        main_plotter_id: Callable[[], int | None],
        viewport_for_plotter: Callable[[int], Any],
        clock: Callable[[], float] = time.monotonic,
        camera_views: CameraViews | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Animate")
        self.resize(int(APP["animate_editor_width"]), int(APP["animate_editor_height"]))
        self.setMinimumSize(
            int(APP["animate_editor_min_width"]), int(APP["animate_editor_min_height"])
        )
        self._graph_model = graph_model
        self._controller = controller
        self._main_plotter_id = main_plotter_id
        self._viewport_for_plotter = viewport_for_plotter
        self._clock = clock
        self._render_started: float | None = None
        self._editing_id: int | None = None
        self._driver_editing_index: int | None = None
        self._loading = False
        self._title_watched: set[int] = set()
        self._camera_views = camera_views

        root = QHBoxLayout(self)
        apply_pane_margins(root)
        # SetNoConstraint: without it, a top-level QHBoxLayout re-derives
        # the dialog's minimum size from its children's own minimum size
        # hints on every activation, overriding the explicit
        # setMinimumSize above.
        root.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)

        root.addLayout(self._build_left(), 1)
        root.addLayout(self._build_right(), 2)
        disable_auto_default(self)

        self._wire_model_signals()
        self._wire_controller_hooks()
        self._rebuild_plotter_combo()
        self._rebuild_driver_node_combo()
        self._rebuild_list()
        self._reset_to_add_mode()
        self._watch_titles()
        if camera_views is not None:
            callback = self._on_camera_views_changed
            camera_views.subscribe(callback)
            self.destroyed.connect(lambda *_a: camera_views.unsubscribe(callback))

    def closeEvent(self, event: Any) -> None:  # noqa: N802 (Qt API)
        if self._camera_views is not None:
            self._camera_views.unsubscribe(self._on_camera_views_changed)
        super().closeEvent(event)

    # -- construction ----------------------------------------------------

    def _build_left(self) -> QVBoxLayout:
        """The left column: the animation list, the selected
        animation's driver list, and the Render/Cancel/progress/ETA
        row -- each list in its own labeled box with its own New/
        Remove buttons."""
        left = QVBoxLayout()

        self._animations_box = QGroupBox("Animations", self)
        animations_layout = QVBoxLayout(self._animations_box)
        self._list = QListWidget(self)
        self._list.currentItemChanged.connect(self._on_animation_selected)
        animations_layout.addWidget(self._list, 1)
        animations_buttons = QHBoxLayout()
        self._new_button = QPushButton("New", self)
        self._new_button.clicked.connect(self._on_new_animation)
        animations_buttons.addWidget(self._new_button)
        self._remove_button = ConfirmButton("Remove", self)
        self._remove_button.setEnabled(False)
        self._remove_button.confirmed.connect(self._on_remove_animation)
        animations_buttons.addWidget(self._remove_button)
        animations_layout.addLayout(animations_buttons)
        left.addWidget(self._animations_box, 1)

        self._drivers_box = QGroupBox("Drivers", self)
        drivers_layout = QVBoxLayout(self._drivers_box)
        self._driver_list = DriverCardList(self)
        self._driver_list.selectionChanged.connect(self._on_driver_selected)
        drivers_layout.addWidget(self._driver_list, 1)
        drivers_buttons = QHBoxLayout()
        self._new_driver_button = QPushButton("New driver", self)
        self._new_driver_button.setEnabled(False)
        self._new_driver_button.clicked.connect(self._on_new_driver)
        drivers_buttons.addWidget(self._new_driver_button)
        self._driver_remove_button = ConfirmButton("Remove driver", self)
        self._driver_remove_button.setEnabled(False)
        self._driver_remove_button.confirmed.connect(self._on_driver_remove)
        drivers_buttons.addWidget(self._driver_remove_button)
        drivers_layout.addLayout(drivers_buttons)
        left.addWidget(self._drivers_box, 1)

        left.addLayout(self._build_render_row())
        return left

    def _build_right(self) -> QVBoxLayout:
        """The right column: a tabbed General/Drivers/Rendering/
        Encoding form for the loaded animation's own fields, with the
        error label fixed below the tabs so it is visible from every
        one of them."""
        right = QVBoxLayout()

        self._tabs = QTabWidget(self)
        self._tabs.addTab(self._build_general_page(), "General")
        self._tabs.addTab(self._build_drivers_page(), "Drivers")
        self._tabs.addTab(self._build_rendering_page(), "Rendering")
        self._tabs.addTab(self._build_encoding_page(), "Encoding")
        right.addWidget(self._tabs, 1)

        self._error = QLabel("", self)
        self._error.setProperty("role", "error")
        self._error.setWordWrap(True)
        self._error.setVisible(False)
        right.addWidget(self._error)
        return right

    def _build_general_page(self) -> QWidget:
        page = QWidget(self)
        form = QFormLayout(page)
        apply_pane_margins(form)
        apply_form_spacing(form)

        self._name_edit = QLineEdit(self)
        self._name_edit.editingFinished.connect(
            lambda: self._commit_field(name=self._name_edit.text())
        )
        form.addRow("Name", self._name_edit)

        self._plotter_combo = QComboBox(self)
        self._plotter_combo.currentIndexChanged.connect(
            lambda _i: self._commit_field(plotter_id=self._plotter_combo.currentData())
        )
        form.addRow("Plotter", self._plotter_combo)

        self._combine_combo = QComboBox(self)
        for mode in COMBINE_MODES:
            self._combine_combo.addItem(mode.title(), mode)
        self._combine_combo.currentIndexChanged.connect(self._on_combine_changed)
        form.addRow("Combine", self._combine_combo)

        output_row = QHBoxLayout()
        self._output_edit = QLineEdit(self)
        self._output_edit.editingFinished.connect(
            lambda: self._commit_field(output=self._output_edit.text())
        )
        output_row.addWidget(self._output_edit, 1)
        browse_button = QPushButton("Browse…", self)
        browse_button.clicked.connect(self._on_browse_output)
        output_row.addWidget(browse_button)
        self._output_edit.setToolTip(
            "Movie path; a kept frame sequence goes to <stem>-frames beside it."
        )
        form.addRow("Output path", output_row)

        self._frames_label = QLabel("0 frames", self)
        form.addRow("Frames", self._frames_label)

        preview_row = QHBoxLayout()
        preview_row.addWidget(QLabel("Frame", self))
        self._frame_spin = CompactSpinBox(self)
        self._frame_spin.setRange(0, 0)
        preview_row.addWidget(self._frame_spin)
        self._apply_frame_button = QPushButton("Apply frame", self)
        self._apply_frame_button.clicked.connect(self._on_apply_frame)
        preview_row.addWidget(self._apply_frame_button)
        pack_row(preview_row)
        form.addRow("Preview", preview_row)

        return page

    def _build_drivers_page(self) -> QWidget:
        page = QWidget(self)
        form = QFormLayout(page)
        apply_pane_margins(form)
        apply_form_spacing(form)

        self._driver_hint = _muted_label("New driver", self)
        form.addRow(self._driver_hint)

        self._driver_node_combo = QComboBox(self)
        self._driver_node_combo.currentIndexChanged.connect(
            self._on_driver_node_changed
        )
        form.addRow("Node", self._driver_node_combo)

        self._driver_param_combo = QComboBox(self)
        self._driver_param_combo.currentIndexChanged.connect(
            self._on_driver_param_changed
        )
        self._driver_kind_delegate = KindBadgeDelegate(self._driver_param_combo)
        self._driver_param_combo.view().setItemDelegate(self._driver_kind_delegate)
        form.addRow("Parameter", self._driver_param_combo)

        self._driver_component_combo = QComboBox(self)
        form.addRow("Component", self._driver_component_combo)

        self._driver_mode_combo = QComboBox(self)
        self._driver_mode_combo.addItem("Range", "range")
        self._driver_mode_combo.addItem("Delta", "delta")
        self._driver_mode_combo.addItem("List", "list")
        self._driver_mode_combo.currentIndexChanged.connect(
            self._on_driver_mode_changed
        )
        form.addRow("Mode", self._driver_mode_combo)

        self._driver_value_stack = QStackedWidget(self)
        self._driver_value_stack.addWidget(self._build_range_stack())
        self._driver_values_edit = QLineEdit(self)
        self._driver_values_edit.setPlaceholderText("comma-separated values")
        self._driver_value_stack.addWidget(self._driver_values_edit)
        self._driver_value_stack.addWidget(self._build_delta_stack())
        form.addRow("Values", self._driver_value_stack)

        self._driver_submit_button = QPushButton("Add driver", self)
        self._driver_submit_button.clicked.connect(self._on_driver_submit)
        form.addRow(self._driver_submit_button)

        return page

    def _build_range_stack(self) -> QStackedWidget:
        self._range_stack = QStackedWidget(self)

        int_page = QWidget(self)
        int_form = QFormLayout(int_page)
        self._int_start = CompactSpinBox(int_page)
        self._int_start.setRange(-2_000_000_000, 2_000_000_000)
        self._int_stop = CompactSpinBox(int_page)
        self._int_stop.setRange(-2_000_000_000, 2_000_000_000)
        self._int_stride = CompactSpinBox(int_page)
        self._int_stride.setRange(1, 2_000_000_000)
        self._int_stride.setValue(1)
        self._full_range_button = QPushButton("Full range", int_page)
        self._full_range_button.clicked.connect(self._on_full_range)
        int_form.addRow("Start", self._int_start)
        int_form.addRow("Stop", self._int_stop)
        int_form.addRow("Stride", self._int_stride)
        int_form.addRow("", self._full_range_button)
        self._range_stack.addWidget(int_page)

        float_page = QWidget(self)
        float_form = QFormLayout(float_page)
        self._float_start = CompactDoubleSpinBox(float_page)
        self._float_start.setRange(-1.0e12, 1.0e12)
        self._float_start.setDecimals(int(METRICS["float_decimals"]))
        self._float_stop = CompactDoubleSpinBox(float_page)
        self._float_stop.setRange(-1.0e12, 1.0e12)
        self._float_stop.setDecimals(int(METRICS["float_decimals"]))
        self._float_steps = CompactSpinBox(float_page)
        self._float_steps.setRange(2, 100_000)
        self._float_steps.setValue(2)
        float_form.addRow("Start", self._float_start)
        float_form.addRow("Stop", self._float_stop)
        float_form.addRow("Steps", self._float_steps)
        self._range_stack.addWidget(float_page)

        dt_page = QWidget(self)
        dt_form = QFormLayout(dt_page)
        self._dt_start = OptionalDateTimeEdit(dt_page)
        self._dt_stop = OptionalDateTimeEdit(dt_page)
        self._dt_steps = CompactSpinBox(dt_page)
        self._dt_steps.setRange(2, 100_000)
        self._dt_steps.setValue(2)
        dt_form.addRow("Start", self._dt_start)
        dt_form.addRow("Stop", self._dt_stop)
        dt_form.addRow("Steps", self._dt_steps)
        self._range_stack.addWidget(dt_page)

        window_int_page = QWidget(self)
        window_int_form = QFormLayout(window_int_page)
        self._window_int_start_lo = CompactSpinBox(window_int_page)
        self._window_int_start_lo.setRange(-2_000_000_000, 2_000_000_000)
        self._window_int_start_hi = CompactSpinBox(window_int_page)
        self._window_int_start_hi.setRange(-2_000_000_000, 2_000_000_000)
        start_row = QHBoxLayout()
        start_row.addWidget(self._window_int_start_lo)
        start_row.addWidget(_muted_label("to", window_int_page))
        start_row.addWidget(self._window_int_start_hi)
        pack_row(start_row)
        window_int_form.addRow("Start", start_row)
        self._window_int_stop_lo = CompactSpinBox(window_int_page)
        self._window_int_stop_lo.setRange(-2_000_000_000, 2_000_000_000)
        self._window_int_stop_hi = CompactSpinBox(window_int_page)
        self._window_int_stop_hi.setRange(-2_000_000_000, 2_000_000_000)
        stop_row = QHBoxLayout()
        stop_row.addWidget(self._window_int_stop_lo)
        stop_row.addWidget(_muted_label("to", window_int_page))
        stop_row.addWidget(self._window_int_stop_hi)
        pack_row(stop_row)
        window_int_form.addRow("Stop", stop_row)
        self._window_int_stride = CompactSpinBox(window_int_page)
        self._window_int_stride.setRange(1, 2_000_000_000)
        self._window_int_stride.setValue(1)
        window_int_form.addRow("Stride", self._window_int_stride)
        self._window_full_range_button = QPushButton("Full range", window_int_page)
        self._window_full_range_button.clicked.connect(self._on_full_range)
        window_int_form.addRow("", self._window_full_range_button)
        self._range_stack.addWidget(window_int_page)

        window_float_page = QWidget(self)
        window_float_form = QFormLayout(window_float_page)
        self._window_float_start_lo = CompactDoubleSpinBox(window_float_page)
        self._window_float_start_lo.setRange(-1.0e12, 1.0e12)
        self._window_float_start_lo.setDecimals(int(METRICS["float_decimals"]))
        self._window_float_start_hi = CompactDoubleSpinBox(window_float_page)
        self._window_float_start_hi.setRange(-1.0e12, 1.0e12)
        self._window_float_start_hi.setDecimals(int(METRICS["float_decimals"]))
        float_start_row = QHBoxLayout()
        float_start_row.addWidget(self._window_float_start_lo)
        float_start_row.addWidget(_muted_label("to", window_float_page))
        float_start_row.addWidget(self._window_float_start_hi)
        pack_row(float_start_row)
        window_float_form.addRow("Start", float_start_row)
        self._window_float_stop_lo = CompactDoubleSpinBox(window_float_page)
        self._window_float_stop_lo.setRange(-1.0e12, 1.0e12)
        self._window_float_stop_lo.setDecimals(int(METRICS["float_decimals"]))
        self._window_float_stop_hi = CompactDoubleSpinBox(window_float_page)
        self._window_float_stop_hi.setRange(-1.0e12, 1.0e12)
        self._window_float_stop_hi.setDecimals(int(METRICS["float_decimals"]))
        float_stop_row = QHBoxLayout()
        float_stop_row.addWidget(self._window_float_stop_lo)
        float_stop_row.addWidget(_muted_label("to", window_float_page))
        float_stop_row.addWidget(self._window_float_stop_hi)
        pack_row(float_stop_row)
        window_float_form.addRow("Stop", float_stop_row)
        self._window_float_steps = CompactSpinBox(window_float_page)
        self._window_float_steps.setRange(2, 100_000)
        self._window_float_steps.setValue(2)
        window_float_form.addRow("Steps", self._window_float_steps)
        self._range_stack.addWidget(window_float_page)

        return self._range_stack

    def _build_delta_stack(self) -> QStackedWidget:
        self._delta_stack = QStackedWidget(self)

        int_page = QWidget(self)
        int_form = QFormLayout(int_page)
        self._delta_int_start = CompactSpinBox(int_page)
        self._delta_int_start.setRange(-2_000_000_000, 2_000_000_000)
        self._delta_int_delta = CompactSpinBox(int_page)
        self._delta_int_delta.setRange(-2_000_000_000, 2_000_000_000)
        self._delta_int_delta.setValue(1)
        self._delta_int_count = CompactSpinBox(int_page)
        self._delta_int_count.setRange(1, 100_000)
        self._delta_int_count.setValue(2)
        int_form.addRow("Start", self._delta_int_start)
        int_form.addRow("Delta", self._delta_int_delta)
        int_form.addRow("Count", self._delta_int_count)
        self._delta_stack.addWidget(int_page)

        float_page = QWidget(self)
        float_form = QFormLayout(float_page)
        self._delta_float_start = CompactDoubleSpinBox(float_page)
        self._delta_float_start.setRange(-1.0e12, 1.0e12)
        self._delta_float_start.setDecimals(int(METRICS["float_decimals"]))
        self._delta_float_delta = CompactDoubleSpinBox(float_page)
        self._delta_float_delta.setRange(-1.0e12, 1.0e12)
        self._delta_float_delta.setDecimals(int(METRICS["float_decimals"]))
        self._delta_float_delta.setValue(1.0)
        self._delta_float_count = CompactSpinBox(float_page)
        self._delta_float_count.setRange(1, 100_000)
        self._delta_float_count.setValue(2)
        float_form.addRow("Start", self._delta_float_start)
        float_form.addRow("Delta", self._delta_float_delta)
        float_form.addRow("Count", self._delta_float_count)
        self._delta_stack.addWidget(float_page)

        dt_page = QWidget(self)
        dt_form = QFormLayout(dt_page)
        self._delta_dt_start = OptionalDateTimeEdit(dt_page)
        dt_form.addRow("Start", self._delta_dt_start)
        self._delta_dt_delta = CompactDoubleSpinBox(dt_page)
        self._delta_dt_delta.setRange(-1.0e12, 1.0e12)
        self._delta_dt_delta.setDecimals(int(METRICS["float_decimals"]))
        self._delta_dt_delta.setValue(1.0)
        self._delta_dt_unit = QComboBox(dt_page)
        for label, factor in _DT_DELTA_UNITS:
            self._delta_dt_unit.addItem(label, factor)
        delta_row = QHBoxLayout()
        delta_row.addWidget(self._delta_dt_delta)
        delta_row.addWidget(self._delta_dt_unit)
        pack_row(delta_row)
        dt_form.addRow("Delta", delta_row)
        self._delta_dt_count = CompactSpinBox(dt_page)
        self._delta_dt_count.setRange(1, 100_000)
        self._delta_dt_count.setValue(2)
        dt_form.addRow("Count", self._delta_dt_count)
        self._delta_stack.addWidget(dt_page)

        window_int_page = QWidget(self)
        window_int_form = QFormLayout(window_int_page)
        self._delta_wint_start_lo = CompactSpinBox(window_int_page)
        self._delta_wint_start_lo.setRange(-2_000_000_000, 2_000_000_000)
        self._delta_wint_start_hi = CompactSpinBox(window_int_page)
        self._delta_wint_start_hi.setRange(-2_000_000_000, 2_000_000_000)
        start_row = QHBoxLayout()
        start_row.addWidget(self._delta_wint_start_lo)
        start_row.addWidget(_muted_label("to", window_int_page))
        start_row.addWidget(self._delta_wint_start_hi)
        pack_row(start_row)
        window_int_form.addRow("Start", start_row)
        self._delta_wint_delta_lo = CompactSpinBox(window_int_page)
        self._delta_wint_delta_lo.setRange(-2_000_000_000, 2_000_000_000)
        self._delta_wint_delta_lo.setValue(1)
        self._delta_wint_delta_hi = CompactSpinBox(window_int_page)
        self._delta_wint_delta_hi.setRange(-2_000_000_000, 2_000_000_000)
        self._delta_wint_delta_hi.setValue(1)
        delta_pair_row = QHBoxLayout()
        delta_pair_row.addWidget(self._delta_wint_delta_lo)
        delta_pair_row.addWidget(_muted_label("and", window_int_page))
        delta_pair_row.addWidget(self._delta_wint_delta_hi)
        pack_row(delta_pair_row)
        window_int_form.addRow("Delta", delta_pair_row)
        self._delta_wint_count = CompactSpinBox(window_int_page)
        self._delta_wint_count.setRange(1, 100_000)
        self._delta_wint_count.setValue(2)
        window_int_form.addRow("Count", self._delta_wint_count)
        self._delta_stack.addWidget(window_int_page)

        window_float_page = QWidget(self)
        window_float_form = QFormLayout(window_float_page)
        self._delta_wfloat_start_lo = CompactDoubleSpinBox(window_float_page)
        self._delta_wfloat_start_lo.setRange(-1.0e12, 1.0e12)
        self._delta_wfloat_start_lo.setDecimals(int(METRICS["float_decimals"]))
        self._delta_wfloat_start_hi = CompactDoubleSpinBox(window_float_page)
        self._delta_wfloat_start_hi.setRange(-1.0e12, 1.0e12)
        self._delta_wfloat_start_hi.setDecimals(int(METRICS["float_decimals"]))
        float_start_row = QHBoxLayout()
        float_start_row.addWidget(self._delta_wfloat_start_lo)
        float_start_row.addWidget(_muted_label("to", window_float_page))
        float_start_row.addWidget(self._delta_wfloat_start_hi)
        pack_row(float_start_row)
        window_float_form.addRow("Start", float_start_row)
        self._delta_wfloat_delta_lo = CompactDoubleSpinBox(window_float_page)
        self._delta_wfloat_delta_lo.setRange(-1.0e12, 1.0e12)
        self._delta_wfloat_delta_lo.setDecimals(int(METRICS["float_decimals"]))
        self._delta_wfloat_delta_lo.setValue(1.0)
        self._delta_wfloat_delta_hi = CompactDoubleSpinBox(window_float_page)
        self._delta_wfloat_delta_hi.setRange(-1.0e12, 1.0e12)
        self._delta_wfloat_delta_hi.setDecimals(int(METRICS["float_decimals"]))
        self._delta_wfloat_delta_hi.setValue(1.0)
        float_delta_row = QHBoxLayout()
        float_delta_row.addWidget(self._delta_wfloat_delta_lo)
        float_delta_row.addWidget(_muted_label("and", window_float_page))
        float_delta_row.addWidget(self._delta_wfloat_delta_hi)
        pack_row(float_delta_row)
        window_float_form.addRow("Delta", float_delta_row)
        self._delta_wfloat_count = CompactSpinBox(window_float_page)
        self._delta_wfloat_count.setRange(1, 100_000)
        self._delta_wfloat_count.setValue(2)
        window_float_form.addRow("Count", self._delta_wfloat_count)
        self._delta_stack.addWidget(window_float_page)

        choice_page = QWidget(self)
        choice_form = QFormLayout(choice_page)
        self._delta_choice_start = QComboBox(choice_page)
        choice_form.addRow("Start", self._delta_choice_start)
        self._delta_choice_delta = CompactSpinBox(choice_page)
        self._delta_choice_delta.setRange(-2_000_000_000, 2_000_000_000)
        self._delta_choice_delta.setValue(1)
        choice_form.addRow("Delta", self._delta_choice_delta)
        self._delta_choice_count = CompactSpinBox(choice_page)
        self._delta_choice_count.setRange(1, 100_000)
        self._delta_choice_count.setValue(2)
        choice_form.addRow("Count", self._delta_choice_count)
        self._delta_stack.addWidget(choice_page)

        return self._delta_stack

    def _build_rendering_page(self) -> QWidget:
        page = QWidget(self)
        form = self._build_rendering_form()
        apply_pane_margins(form)
        page.setLayout(form)
        return page

    def _build_rendering_form(self) -> QFormLayout:
        form = QFormLayout()
        apply_form_spacing(form)

        self._width_spin = CompactSpinBox(self)
        self._width_spin.setRange(2, 16384)
        self._width_spin.setSingleStep(2)
        self._width_spin.editingFinished.connect(
            lambda: self._commit_field(width=self._width_spin.value())
        )
        self._height_spin = CompactSpinBox(self)
        self._height_spin.setRange(2, 16384)
        self._height_spin.setSingleStep(2)
        self._height_spin.editingFinished.connect(
            lambda: self._commit_field(height=self._height_spin.value())
        )
        size_row = QHBoxLayout()
        size_row.addWidget(self._width_spin)
        size_row.addWidget(QLabel("x", self))
        size_row.addWidget(self._height_spin)
        form.addRow("Size", size_row)

        self._fps_spin = CompactSpinBox(self)
        self._fps_spin.setRange(1, 240)
        self._fps_spin.editingFinished.connect(
            lambda: self._commit_field(fps=self._fps_spin.value())
        )
        form.addRow("FPS", self._fps_spin)

        self._camera_combo = QComboBox(self)
        compact_combo(self._camera_combo)
        self._camera_combo.currentIndexChanged.connect(self._on_camera_changed)
        form.addRow("Camera", self._camera_combo)
        self._rebuild_camera_combo(None)
        return form

    def _build_encoding_page(self) -> QWidget:
        page = QWidget(self)
        form = self._build_encoding_form()
        apply_pane_margins(form)
        page.setLayout(form)
        return page

    def _build_encoding_form(self) -> QFormLayout:
        form = QFormLayout()
        apply_form_spacing(form)

        self._codec_combo = QComboBox(self)
        for codec in CODECS:
            label = f"{codec} (external ffmpeg)" if codec in EXTERNAL_CODECS else codec
            self._codec_combo.addItem(label, codec)
        self._codec_combo.currentIndexChanged.connect(self._on_codec_changed)
        form.addRow("Codec", self._codec_combo)

        self._crf_spin = CompactSpinBox(self)
        self._crf_spin.setRange(0, 63)
        self._crf_spin.editingFinished.connect(
            lambda: self._commit_field(crf=self._crf_spin.value())
        )
        self._bitrate_spin = CompactDoubleSpinBox(self)
        self._bitrate_spin.setRange(*BITRATE_RANGE)
        self._bitrate_spin.setSingleStep(0.5)
        self._bitrate_spin.setDecimals(int(METRICS["bitrate_decimals"]))
        self._bitrate_spin.editingFinished.connect(
            lambda: self._commit_field(bitrate=self._bitrate_spin.value())
        )
        self._quality_stack = QStackedWidget(self)
        self._quality_stack.addWidget(self._crf_spin)
        self._quality_stack.addWidget(self._bitrate_spin)
        # A stacked widget defaults to a Preferred size policy, so the
        # form would hand it every spare pixel of the page and stretch
        # the spin inside it; pin it to its (compact spin) size hint.
        self._quality_stack.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )
        self._quality_label = QLabel("Quality (CRF)", self)
        form.addRow(self._quality_label, self._quality_stack)

        self._pixfmt_combo = QComboBox(self)
        for pix_fmt in PIX_FMTS:
            self._pixfmt_combo.addItem(pix_fmt, pix_fmt)
        self._pixfmt_combo.currentIndexChanged.connect(
            lambda _i: self._commit_field(pix_fmt=self._pixfmt_combo.currentData())
        )
        form.addRow("Pixel format", self._pixfmt_combo)

        self._extra_args_edit = QLineEdit(self)
        self._extra_args_edit.editingFinished.connect(
            lambda: self._commit_field(extra_args=self._extra_args_edit.text())
        )
        form.addRow("Extra ffmpeg args", self._extra_args_edit)

        self._output_combo = QComboBox(self)
        compact_combo(self._output_combo)
        for label, data in _OUTPUT_CHOICES:
            self._output_combo.addItem(label, data)
        self._output_combo.currentIndexChanged.connect(self._on_output_changed)
        form.addRow("Output", self._output_combo)
        return form

    def _build_render_row(self) -> QVBoxLayout:
        container = QVBoxLayout()
        row = QHBoxLayout()
        self._render_button = QPushButton("Render", self)
        self._render_button.clicked.connect(self._on_render)
        row.addWidget(self._render_button)
        self._cancel_button = QPushButton("Cancel", self)
        self._cancel_button.clicked.connect(self._controller.cancel)
        row.addWidget(self._cancel_button)
        self._progress_bar = QProgressBar(self)
        self._progress_bar.setRange(0, 1)
        row.addWidget(self._progress_bar, 1)
        container.addLayout(row)
        self._eta_label = QLabel("", self)
        self._eta_label.setProperty("role", "muted")
        container.addWidget(self._eta_label)
        return container

    # -- model / controller wiring --------------------------------------

    def _wire_model_signals(self) -> None:
        gm = self._graph_model
        gm.nodeAdded.connect(self._on_nodes_changed)
        gm.nodeRemoved.connect(self._on_nodes_changed)
        gm.animationAdded.connect(self._on_animations_changed)
        gm.animationRemoved.connect(self._on_animation_removed)
        gm.animationChanged.connect(self._on_animations_changed)

    def _unwire_model_signals(self) -> None:
        gm = self._graph_model
        gm.nodeAdded.disconnect(self._on_nodes_changed)
        gm.nodeRemoved.disconnect(self._on_nodes_changed)
        gm.animationAdded.disconnect(self._on_animations_changed)
        gm.animationRemoved.disconnect(self._on_animation_removed)
        gm.animationChanged.disconnect(self._on_animations_changed)
        # Every watched NodeModel.titleChanged connection too -- a
        # stale model must never signal into the live dialog once
        # rebind() repoints it at a fresh one (mirrors MacroEditor).
        for node_id in self._title_watched:
            with contextlib.suppress(KeyError, RuntimeError):
                gm.node_model(node_id).titleChanged.disconnect(self._on_title_changed)
        self._title_watched.clear()

    def _wire_controller_hooks(self) -> None:
        self._controller.on_progress = chain_callbacks(
            self._controller.on_progress, self._on_progress
        )
        self._controller.on_finished = chain_callbacks(
            self._controller.on_finished, self._on_finished
        )

    def rebind(self, fresh: GraphModel) -> None:
        """Repoint at a fresh :class:`GraphModel` (session load)."""
        self._unwire_model_signals()
        self._graph_model = fresh
        self._wire_model_signals()
        self._rebuild_plotter_combo()
        self._rebuild_driver_node_combo()
        self._rebuild_list()
        self._reset_to_add_mode()
        self._watch_titles()

    def _watch_titles(self) -> None:
        """Connect ``NodeModel.titleChanged`` for every node not
        already watched (mirrors ``MacroEditor._watch_titles``) -- a
        rename anywhere in the graph must refresh every place this
        editor shows a node title: the Plotter combo, the driver Node
        combo, and any loaded animation's driver cards."""
        gm = self._graph_model
        for node in gm.base.nodes():
            if node.id in self._title_watched:
                continue
            try:
                node_model = gm.node_model(node.id)
            except KeyError:
                continue
            node_model.titleChanged.connect(self._on_title_changed)
            self._title_watched.add(node.id)

    def _on_title_changed(self, _title: str) -> None:
        self._rebuild_plotter_combo()
        self._rebuild_driver_node_combo()
        anim = self._current_animation()
        if anim is not None:
            self._rebuild_driver_list(anim)

    def _on_nodes_changed(self, _node_id: int) -> None:
        self._rebuild_plotter_combo()
        self._rebuild_driver_node_combo()
        self._watch_titles()

    def _on_animations_changed(self, anim_id: int) -> None:
        self._rebuild_list()
        if anim_id == self._editing_id:
            anim = self._graph_model.base.animation(anim_id)
            self._rebuild_driver_list(anim)
            self._update_frame_count(anim)

    def _on_animation_removed(self, anim_id: int) -> None:
        self._rebuild_list()
        if self._editing_id == anim_id:
            self._reset_to_add_mode()

    # -- animation list ---------------------------------------------------

    def _rebuild_list(self) -> None:
        self._list.blockSignals(True)
        self._list.clear()
        for anim in self._graph_model.base.animations():
            item = QListWidgetItem(anim.name)
            item.setData(_ANIM_ID_ROLE, anim.id)
            self._list.addItem(item)
            if anim.id == self._editing_id:
                self._list.setCurrentItem(item)
        self._list.blockSignals(False)

    def _on_animation_selected(
        self, current: QListWidgetItem | None, _previous: QListWidgetItem | None
    ) -> None:
        if current is None:
            self._remove_button.setEnabled(False)
            return
        anim_id = current.data(_ANIM_ID_ROLE)
        self._remove_button.setEnabled(True)
        self._load_animation(anim_id)

    def _on_new_animation(self) -> None:
        graph = self._graph_model.base
        base_name = "Animation"
        name = base_name
        n = 1
        existing = {a.name for a in graph.animations()}
        while name in existing:
            n += 1
            name = f"{base_name} {n}"

        plotter_id = self._main_plotter_id()
        width, height = 1280, 720
        if plotter_id is not None:
            viewport = self._viewport_for_plotter(plotter_id)
            if viewport is not None:
                size = getattr(viewport.plotter, "window_size", None)
                if size is not None:
                    # The movie encoder needs even dimensions; a live
                    # viewport is often an odd number of pixels wide
                    # or tall, so round each down to the nearest even
                    # value (never below the smallest legal size).
                    width = max(2, int(size[0]) - int(size[0]) % 2)
                    height = max(2, int(size[1]) - int(size[1]) % 2)

        try:
            anim_id = self._graph_model.add_animation(
                name, None, [], width=width, height=height
            )
        except (ValidationError, TypeError, ValueError) as exc:
            self._show_error(str(exc))
            return
        self._error.setVisible(False)
        self._editing_id = anim_id
        self._rebuild_list()
        self._load_animation(anim_id)
        self._tabs.setCurrentIndex(_TAB_GENERAL)

    def _on_remove_animation(self) -> None:
        item = self._list.currentItem()
        if item is None:
            return
        self._graph_model.remove_animation(item.data(_ANIM_ID_ROLE))
        self._reset_to_add_mode()

    def _reset_to_add_mode(self) -> None:
        self._editing_id = None
        self._error.setVisible(False)
        self._list.setCurrentItem(None)
        self._remove_button.setEnabled(False)
        self._new_driver_button.setEnabled(False)
        self._clear_fields()

    def _clear_fields(self) -> None:
        self._loading = True
        try:
            self._name_edit.setText("")
            self._rebuild_camera_combo(None)
            self._driver_list.set_cards([])
            self._frames_label.setText("0 frames")
            self._frame_spin.setRange(0, 0)
            self._render_button.setEnabled(False)
            self._apply_frame_button.setEnabled(False)
        finally:
            self._loading = False
        self._reset_driver_builder()

    # -- loading an animation into the fields ------------------------------

    def _load_animation(self, anim_id: int) -> None:
        anim = self._graph_model.base.animation(anim_id)
        self._editing_id = anim_id
        self._new_driver_button.setEnabled(True)
        self._loading = True
        try:
            self._name_edit.setText(anim.name)
            idx = self._plotter_combo.findData(anim.plotter_id)
            self._plotter_combo.setCurrentIndex(max(idx, 0))
            idx = self._combine_combo.findData(anim.combine)
            self._combine_combo.setCurrentIndex(max(idx, 0))
            self._width_spin.setValue(anim.width)
            self._height_spin.setValue(anim.height)
            self._fps_spin.setValue(anim.fps)
            self._rebuild_camera_combo(anim.camera_view)
            idx = self._codec_combo.findData(anim.codec)
            self._codec_combo.setCurrentIndex(max(idx, 0))
            self._crf_spin.setValue(anim.crf)
            self._bitrate_spin.setValue(anim.bitrate)
            self._sync_quality_row(anim.codec)
            idx = self._pixfmt_combo.findData(anim.pix_fmt)
            self._pixfmt_combo.setCurrentIndex(max(idx, 0))
            self._extra_args_edit.setText(anim.extra_args)
            self._output_edit.setText(anim.output)
            if not anim.encode:
                mode = "frames"
            elif anim.keep_frames:
                mode = "movie+frames"
            else:
                mode = "movie"
            self._output_combo.setCurrentIndex(self._output_combo.findData(mode))
            self._sync_encode_rows()
        finally:
            self._loading = False
        self._rebuild_driver_list(anim)
        self._update_frame_count(anim)
        self._reset_driver_builder()

    def _update_frame_count(self, anim: Animation) -> None:
        n = frame_count(anim)
        self._frames_label.setText(f"{n} frame{'s' if n != 1 else ''}")
        self._frame_spin.setRange(0, max(n - 1, 0))
        self._render_button.setEnabled(n > 0)
        self._apply_frame_button.setEnabled(n > 0)

    def _on_combine_changed(self, _index: int) -> None:
        if self._loading:
            return
        self._commit_field(combine=self._combine_combo.currentData())

    def _on_output_changed(self, _index: int) -> None:
        if self._loading:
            return
        encode, keep = _OUTPUT_FIELDS[self._output_combo.currentData()]
        self._commit_field(encode=encode, keep_frames=keep)
        self._sync_encode_rows()

    def _sync_encode_rows(self) -> None:
        """Gray the codec rows while the Output choice is Frames only
        (no movie is assembled)."""
        encode = self._output_combo.currentData() != "frames"
        for widget in (
            self._codec_combo,
            self._quality_stack,
            self._quality_label,
            self._pixfmt_combo,
            self._extra_args_edit,
        ):
            widget.setEnabled(encode)

    def _sync_quality_row(self, codec: str) -> None:
        """Show the quality control (and label) matching ``codec``'s
        own rate-control knob (:data:`CODEC_QUALITY`)."""
        quality = CODEC_QUALITY.get(codec, "crf")
        if quality == "bitrate":
            self._quality_label.setText("Bitrate (Mbit/s)")
            self._quality_stack.setCurrentWidget(self._bitrate_spin)
        elif quality == "q":
            self._quality_label.setText("Quality (q:v)")
            self._quality_stack.setCurrentWidget(self._crf_spin)
        else:
            self._quality_label.setText("Quality (CRF)")
            self._quality_stack.setCurrentWidget(self._crf_spin)

    def _on_codec_changed(self, _index: int) -> None:
        codec = self._codec_combo.currentData()
        self._sync_quality_row(codec)
        self._commit_field(codec=codec)

    # -- committing a top/output field --------------------------------------

    def _commit_field(self, **fields: object) -> None:
        if self._loading or self._editing_id is None:
            return
        try:
            self._graph_model.update_animation(self._editing_id, **fields)
        except ValidationError as exc:
            self._show_error(str(exc))
            return
        self._error.setVisible(False)
        anim = self._graph_model.base.animation(self._editing_id)
        self._update_frame_count(anim)
        self._rebuild_list()

    # -- Camera selector ----------------------------------------------------

    def _rebuild_camera_combo(self, current: str | None) -> None:
        """Rebuild the Camera selector -- "Live viewport" (data ``None``),
        one entry per saved view, and a "(missing)" entry for ``current``
        when no saved view has that name -- selecting ``current``.  Never
        commits."""
        was_loading = self._loading
        self._loading = True
        try:
            names = self._camera_views.names() if self._camera_views is not None else []
            self._camera_combo.clear()
            self._camera_combo.addItem("Live viewport", None)
            for name in names:
                self._camera_combo.addItem(name, name)
            if current is not None and current not in names:
                self._camera_combo.addItem(f"{current} (missing)", current)
            self._camera_combo.setCurrentIndex(
                max(self._camera_combo.findData(current), 0)
            )
        finally:
            self._loading = was_loading

    def _on_camera_changed(self, _index: int) -> None:
        if self._loading:
            return
        self._commit_field(camera_view=self._camera_combo.currentData())

    def _on_camera_views_changed(self) -> None:
        self._rebuild_camera_combo(self._camera_combo.currentData())

    def _show_error(self, message: str) -> None:
        self._error.setText(message)
        self._error.setVisible(True)

    # -- Plotter combo ------------------------------------------------------

    def _rebuild_plotter_combo(self) -> None:
        graph = self._graph_model.base
        current = self._plotter_combo.currentData()
        self._plotter_combo.blockSignals(True)
        self._plotter_combo.clear()
        self._plotter_combo.addItem("Main", None)
        for node in graph.nodes():
            if isinstance(node, PlotterNode):
                self._plotter_combo.addItem(node.title, node.id)
        idx = self._plotter_combo.findData(current)
        self._plotter_combo.setCurrentIndex(max(idx, 0))
        self._plotter_combo.blockSignals(False)

    # -- driver list -----------------------------------------------------

    def _rebuild_driver_list(self, anim: Animation) -> None:
        graph = self._graph_model.base
        entries: list[tuple[Driver, Node | None, Parameter | None]] = []
        for driver in anim.drivers:
            node = graph.node(driver.node_id) if driver.node_id in graph else None
            parameter = (
                node.params[driver.param]
                if node is not None and driver.param in node.params
                else None
            )
            entries.append((driver, node, parameter))
        self._driver_list.set_cards(entries)

    def _current_animation(self) -> Animation | None:
        if self._editing_id is None:
            return None
        return self._graph_model.base.animation(self._editing_id)

    def _on_driver_selected(self, index: int | None) -> None:
        self._driver_remove_button.setEnabled(index is not None)
        if index is None:
            return
        anim = self._current_animation()
        if anim is None:
            return
        if not (0 <= index < len(anim.drivers)):
            return
        self._load_driver(anim.drivers[index], index)
        self._tabs.setCurrentIndex(_TAB_DRIVERS)

    def _on_new_driver(self) -> None:
        self._reset_driver_builder()
        self._tabs.setCurrentIndex(_TAB_DRIVERS)

    def _reset_driver_builder(self) -> None:
        self._driver_editing_index = None
        self._driver_submit_button.setText("Add driver")
        self._driver_remove_button.setEnabled(False)
        self._driver_values_edit.setText("")
        self._driver_hint.setText("New driver")
        self._driver_list.select(None)

    def _rebuild_driver_node_combo(self) -> None:
        graph = self._graph_model.base
        current = self._driver_node_combo.currentData()
        self._driver_node_combo.blockSignals(True)
        self._driver_node_combo.clear()
        for node_id, label in node_rows(graph):
            self._driver_node_combo.addItem(label, node_id)
        idx = self._driver_node_combo.findData(current)
        self._driver_node_combo.setCurrentIndex(max(idx, 0))
        self._driver_node_combo.blockSignals(False)
        self._rebuild_driver_param_combo()

    def _on_driver_node_changed(self, _index: int) -> None:
        self._rebuild_driver_param_combo()

    def _rebuild_driver_param_combo(self) -> None:
        node_id = self._driver_node_combo.currentData()
        self._driver_param_combo.blockSignals(True)
        self._driver_param_combo.clear()
        if node_id is not None and node_id in self._graph_model.base:
            node = self._graph_model.base.node(node_id)
            for param in node.params.declared:
                if param.kind not in DRIVER_LIST_KINDS:
                    continue
                kind_text = param.kind.value.upper()
                rest = param.label
                self._driver_param_combo.addItem(f"{kind_text}  {rest}", param.name)
                item = self._driver_param_combo.model().item(
                    self._driver_param_combo.count() - 1
                )
                if item is not None:
                    item.setData(kind_text, _KIND_ROLE)
                    item.setData(rest, _LABEL_ROLE)
                    # A window param can be disabled (a Read axis
                    # absent from the file, ParamKind.enabled False)
                    # exactly like a wired one -- neither has a usable
                    # value to seed a driver from.
                    if param.is_wired or not param.enabled:
                        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEnabled)
        self._driver_param_combo.blockSignals(False)
        self._on_driver_param_changed(self._driver_param_combo.currentIndex())

    def _current_driver_parameter(self) -> Parameter | None:
        node_id = self._driver_node_combo.currentData()
        name = self._driver_param_combo.currentData()
        if node_id is None or name is None or node_id not in self._graph_model.base:
            return None
        node = self._graph_model.base.node(node_id)
        if name not in node.params:
            return None
        return node.params[name]

    def _on_driver_param_changed(self, _index: int) -> None:
        param = self._current_driver_parameter()
        self._driver_component_combo.blockSignals(True)
        self._driver_component_combo.clear()
        show_component = param is not None and param.kind in (
            ParamKind.VECTOR,
            ParamKind.INTVECTOR,
        )
        if show_component and param is not None:
            for i, label in enumerate(_component_labels(param)):
                self._driver_component_combo.addItem(label, i)
        self._driver_component_combo.setEnabled(show_component)
        self._driver_component_combo.blockSignals(False)

        has_bounds = (
            param is not None
            and param.minimum is not None
            and param.maximum is not None
        )
        is_int = param is not None and param.kind is ParamKind.INT
        is_window_int = param is not None and param.kind is ParamKind.INTRANGE
        self._full_range_button.setVisible(is_int and has_bounds)
        self._window_full_range_button.setVisible(is_window_int and has_bounds)

        self._driver_values_edit.setPlaceholderText(
            "lo:hi, lo:hi, ..."
            if param is not None and param.kind in WINDOW_KINDS
            else "comma-separated values"
        )

        self._delta_choice_start.blockSignals(True)
        self._delta_choice_start.clear()
        if param is not None and param.kind is ParamKind.CHOICE and param.choices:
            for choice in param.choices:
                self._delta_choice_start.addItem(param.choice_label(choice), choice)
            if param.effective in param.choices:
                idx = self._delta_choice_start.findData(param.effective)
                if idx >= 0:
                    self._delta_choice_start.setCurrentIndex(idx)
        self._delta_choice_start.blockSignals(False)

        # A list-only kind (BOOL/NUMCHOICE, and CHOICE for Range) has
        # no legal Range and/or Delta form: disable whichever of the
        # two the parameter's kind does not support. The current mode
        # only changes when it is no longer legal for the new
        # parameter, falling back to the first still-enabled mode
        # (Range -> Delta -> List) -- switching between two parameters
        # that both support the current mode leaves it alone, so the
        # builder never dead-ends on a combination validate_animation
        # would refuse anyway, but never surprises the user by
        # resetting a mode that is still perfectly legal.
        range_ok = param is not None and param.kind in DRIVER_RANGE_KINDS
        delta_ok = param is not None and param.kind in DRIVER_DELTA_KINDS
        for data, ok in (("range", range_ok), ("delta", delta_ok)):
            idx = self._driver_mode_combo.findData(data)
            item = self._driver_mode_combo.model().item(idx)
            if item is not None:
                flags = item.flags()
                if ok:
                    item.setFlags(flags | Qt.ItemFlag.ItemIsEnabled)
                else:
                    item.setFlags(flags & ~Qt.ItemFlag.ItemIsEnabled)
        current = self._driver_mode_combo.currentData()
        legal = {"range": range_ok, "delta": delta_ok, "list": True}
        if not legal.get(current, False):
            fallback = "range" if range_ok else "delta" if delta_ok else "list"
            self._driver_mode_combo.blockSignals(True)
            self._driver_mode_combo.setCurrentIndex(
                self._driver_mode_combo.findData(fallback)
            )
            self._driver_mode_combo.blockSignals(False)
        self._on_driver_mode_changed(self._driver_mode_combo.currentIndex())

    def _on_driver_mode_changed(self, _index: int) -> None:
        mode = self._driver_mode_combo.currentData()
        param = self._current_driver_parameter()
        if mode == "range" and param is not None:
            self._driver_value_stack.setCurrentIndex(0)
            self._range_stack.setCurrentIndex(
                _RANGE_PAGE_ORDER.index(_range_page_kind(param.kind))
            )
        elif mode == "delta" and param is not None:
            self._driver_value_stack.setCurrentIndex(2)
            self._delta_stack.setCurrentIndex(
                _DELTA_PAGE_ORDER.index(_delta_page_kind(param.kind))
            )
        else:
            self._driver_value_stack.setCurrentIndex(1)

    def _on_full_range(self) -> None:
        param = self._current_driver_parameter()
        if param is None or param.minimum is None or param.maximum is None:
            return
        if param.kind is ParamKind.INTRANGE:
            lo, hi = int(param.minimum), int(param.maximum)
            self._window_int_start_lo.setValue(lo)
            self._window_int_start_hi.setValue(lo)
            self._window_int_stop_lo.setValue(hi)
            self._window_int_stop_hi.setValue(hi)
            self._window_int_stride.setValue(1)
            return
        self._int_start.setValue(int(param.minimum))
        self._int_stop.setValue(int(param.maximum))
        self._int_stride.setValue(1)

    def _load_driver(self, driver: Driver, index: int) -> None:
        self._driver_editing_index = index
        self._driver_submit_button.setText("Update driver")
        self._driver_remove_button.setEnabled(True)
        self._driver_hint.setText(f"Editing driver {index + 1}")
        idx = self._driver_node_combo.findData(driver.node_id)
        if idx >= 0:
            self._driver_node_combo.setCurrentIndex(idx)
        idx = self._driver_param_combo.findData(driver.param)
        if idx >= 0:
            self._driver_param_combo.setCurrentIndex(idx)
        if driver.component is not None:
            idx = self._driver_component_combo.findData(driver.component)
            if idx >= 0:
                self._driver_component_combo.setCurrentIndex(idx)
        idx = self._driver_mode_combo.findData(driver.mode)
        if idx >= 0:
            self._driver_mode_combo.setCurrentIndex(idx)
        if driver.mode == "range":
            param = self._current_driver_parameter()
            page = (
                _range_page_kind(param.kind) if param is not None else _RANGE_KIND_FLOAT
            )
            if page == _RANGE_KIND_INT:
                self._int_start.setValue(int(driver.start))
                self._int_stop.setValue(int(driver.stop))
                self._int_stride.setValue(int(driver.steps or 1))
            elif page == _RANGE_KIND_DATETIME:
                self._dt_start.set_optional_value(driver.start)
                self._dt_stop.set_optional_value(driver.stop)
                self._dt_steps.setValue(int(driver.steps or 2))
            elif page == _RANGE_KIND_WINDOW_INT:
                lo0, hi0 = driver.start
                lo1, hi1 = driver.stop
                self._window_int_start_lo.setValue(int(lo0))
                self._window_int_start_hi.setValue(int(hi0))
                self._window_int_stop_lo.setValue(int(lo1))
                self._window_int_stop_hi.setValue(int(hi1))
                self._window_int_stride.setValue(int(driver.steps or 1))
            elif page == _RANGE_KIND_WINDOW_FLOAT:
                lo0, hi0 = driver.start
                lo1, hi1 = driver.stop
                self._window_float_start_lo.setValue(float(lo0))
                self._window_float_start_hi.setValue(float(hi0))
                self._window_float_stop_lo.setValue(float(lo1))
                self._window_float_stop_hi.setValue(float(hi1))
                self._window_float_steps.setValue(int(driver.steps or 2))
            else:
                self._float_start.setValue(float(driver.start))
                self._float_stop.setValue(float(driver.stop))
                self._float_steps.setValue(int(driver.steps or 2))
        elif driver.mode == "delta":
            param = self._current_driver_parameter()
            page = (
                _delta_page_kind(param.kind) if param is not None else _RANGE_KIND_FLOAT
            )
            if page == _RANGE_KIND_INT:
                self._delta_int_start.setValue(int(driver.start))
                self._delta_int_delta.setValue(int(driver.delta))
                self._delta_int_count.setValue(int(driver.steps or 1))
            elif page == _RANGE_KIND_DATETIME:
                self._delta_dt_start.set_optional_value(driver.start)
                unit_label, factor = _dt_unit_for_seconds(driver.delta)
                self._delta_dt_delta.setValue(float(driver.delta) / factor)
                idx = self._delta_dt_unit.findText(unit_label)
                if idx >= 0:
                    self._delta_dt_unit.setCurrentIndex(idx)
                self._delta_dt_count.setValue(int(driver.steps or 1))
            elif page == _RANGE_KIND_WINDOW_INT:
                lo0, hi0 = driver.start
                dlo, dhi = driver.delta
                self._delta_wint_start_lo.setValue(int(lo0))
                self._delta_wint_start_hi.setValue(int(hi0))
                self._delta_wint_delta_lo.setValue(int(dlo))
                self._delta_wint_delta_hi.setValue(int(dhi))
                self._delta_wint_count.setValue(int(driver.steps or 1))
            elif page == _RANGE_KIND_WINDOW_FLOAT:
                lo0, hi0 = driver.start
                dlo, dhi = driver.delta
                self._delta_wfloat_start_lo.setValue(float(lo0))
                self._delta_wfloat_start_hi.setValue(float(hi0))
                self._delta_wfloat_delta_lo.setValue(float(dlo))
                self._delta_wfloat_delta_hi.setValue(float(dhi))
                self._delta_wfloat_count.setValue(int(driver.steps or 1))
            elif page == _DELTA_KIND_CHOICE:
                idx = self._delta_choice_start.findData(driver.start)
                if idx >= 0:
                    self._delta_choice_start.setCurrentIndex(idx)
                self._delta_choice_delta.setValue(int(driver.delta))
                self._delta_choice_count.setValue(int(driver.steps or 1))
            else:
                self._delta_float_start.setValue(float(driver.start))
                self._delta_float_delta.setValue(float(driver.delta))
                self._delta_float_count.setValue(int(driver.steps or 1))
        else:
            self._driver_values_edit.setText(_format_list_values(driver.values))

    def _build_driver_from_form(self) -> Driver | None:
        node_id = self._driver_node_combo.currentData()
        param = self._current_driver_parameter()
        if node_id is None or param is None:
            self._show_error("choose a node and parameter to drive")
            return None
        component = (
            self._driver_component_combo.currentData()
            if param.kind in (ParamKind.VECTOR, ParamKind.INTVECTOR)
            else None
        )
        mode = self._driver_mode_combo.currentData()
        if mode == "range":
            page = _range_page_kind(param.kind)
            if page == _RANGE_KIND_INT:
                return Driver(
                    node_id=node_id,
                    param=param.name,
                    component=component,
                    mode="range",
                    start=self._int_start.value(),
                    stop=self._int_stop.value(),
                    steps=self._int_stride.value(),
                    delta=None,
                    values=(),
                )
            if page == _RANGE_KIND_DATETIME:
                start = self._dt_start.optional_value()
                stop = self._dt_stop.optional_value()
                if start is None or stop is None:
                    self._show_error("set both a start and stop date/time")
                    return None
                return Driver(
                    node_id=node_id,
                    param=param.name,
                    component=component,
                    mode="range",
                    start=start,
                    stop=stop,
                    steps=self._dt_steps.value(),
                    delta=None,
                    values=(),
                )
            if page == _RANGE_KIND_WINDOW_INT:
                return Driver(
                    node_id=node_id,
                    param=param.name,
                    component=component,
                    mode="range",
                    start=(
                        self._window_int_start_lo.value(),
                        self._window_int_start_hi.value(),
                    ),
                    stop=(
                        self._window_int_stop_lo.value(),
                        self._window_int_stop_hi.value(),
                    ),
                    steps=self._window_int_stride.value(),
                    delta=None,
                    values=(),
                )
            if page == _RANGE_KIND_WINDOW_FLOAT:
                return Driver(
                    node_id=node_id,
                    param=param.name,
                    component=component,
                    mode="range",
                    start=(
                        self._window_float_start_lo.value(),
                        self._window_float_start_hi.value(),
                    ),
                    stop=(
                        self._window_float_stop_lo.value(),
                        self._window_float_stop_hi.value(),
                    ),
                    steps=self._window_float_steps.value(),
                    delta=None,
                    values=(),
                )
            return Driver(
                node_id=node_id,
                param=param.name,
                component=component,
                mode="range",
                start=self._float_start.value(),
                stop=self._float_stop.value(),
                steps=self._float_steps.value(),
                delta=None,
                values=(),
            )
        if mode == "delta":
            page = _delta_page_kind(param.kind)
            if page == _RANGE_KIND_INT:
                return Driver(
                    node_id=node_id,
                    param=param.name,
                    component=component,
                    mode="delta",
                    start=self._delta_int_start.value(),
                    stop=None,
                    steps=self._delta_int_count.value(),
                    delta=self._delta_int_delta.value(),
                    values=(),
                )
            if page == _RANGE_KIND_DATETIME:
                start = self._delta_dt_start.optional_value()
                if start is None:
                    self._show_error("set a start date/time")
                    return None
                unit = self._delta_dt_unit.currentData()
                return Driver(
                    node_id=node_id,
                    param=param.name,
                    component=component,
                    mode="delta",
                    start=start,
                    stop=None,
                    steps=self._delta_dt_count.value(),
                    delta=self._delta_dt_delta.value() * unit,
                    values=(),
                )
            if page == _RANGE_KIND_WINDOW_INT:
                return Driver(
                    node_id=node_id,
                    param=param.name,
                    component=component,
                    mode="delta",
                    start=(
                        self._delta_wint_start_lo.value(),
                        self._delta_wint_start_hi.value(),
                    ),
                    stop=None,
                    steps=self._delta_wint_count.value(),
                    delta=(
                        self._delta_wint_delta_lo.value(),
                        self._delta_wint_delta_hi.value(),
                    ),
                    values=(),
                )
            if page == _RANGE_KIND_WINDOW_FLOAT:
                return Driver(
                    node_id=node_id,
                    param=param.name,
                    component=component,
                    mode="delta",
                    start=(
                        self._delta_wfloat_start_lo.value(),
                        self._delta_wfloat_start_hi.value(),
                    ),
                    stop=None,
                    steps=self._delta_wfloat_count.value(),
                    delta=(
                        self._delta_wfloat_delta_lo.value(),
                        self._delta_wfloat_delta_hi.value(),
                    ),
                    values=(),
                )
            if page == _DELTA_KIND_CHOICE:
                start = self._delta_choice_start.currentData()
                if start is None:
                    self._show_error("parameter has no choices")
                    return None
                return Driver(
                    node_id=node_id,
                    param=param.name,
                    component=component,
                    mode="delta",
                    start=start,
                    stop=None,
                    steps=self._delta_choice_count.value(),
                    delta=self._delta_choice_delta.value(),
                    values=(),
                )
            return Driver(
                node_id=node_id,
                param=param.name,
                component=component,
                mode="delta",
                start=self._delta_float_start.value(),
                stop=None,
                steps=self._delta_float_count.value(),
                delta=self._delta_float_delta.value(),
                values=(),
            )
        try:
            values = _parse_list_values(self._driver_values_edit.text(), param.kind)
        except ValueError as exc:
            self._show_error(f"bad value list: {exc}")
            return None
        return Driver(
            node_id=node_id,
            param=param.name,
            component=component,
            mode="list",
            start=None,
            stop=None,
            steps=None,
            delta=None,
            values=values,
        )

    def _on_driver_submit(self) -> None:
        self._error.setVisible(False)
        anim = self._current_animation()
        if anim is None:
            self._show_error("select or create an animation first")
            return
        driver = self._build_driver_from_form()
        if driver is None:
            return
        drivers = list(anim.drivers)
        if self._driver_editing_index is None:
            drivers.append(driver)
        else:
            drivers[self._driver_editing_index] = driver
        try:
            self._graph_model.update_animation(self._editing_id, drivers=drivers)
        except ValidationError as exc:
            self._show_error(str(exc))
            return
        self._reset_driver_builder()

    def _on_driver_remove(self) -> None:
        anim = self._current_animation()
        if anim is None or self._driver_editing_index is None:
            return
        drivers = list(anim.drivers)
        del drivers[self._driver_editing_index]
        try:
            self._graph_model.update_animation(self._editing_id, drivers=drivers)
        except ValidationError as exc:
            self._show_error(str(exc))
            return
        self._reset_driver_builder()

    # -- output path browse ------------------------------------------------

    def _on_browse_output(self) -> None:
        path_str, _filter = QFileDialog.getSaveFileName(
            self,
            "Animation Output",
            self._output_edit.text(),
            "Movies (*.mp4 *.mov *.webm)",
        )
        if not path_str:
            return
        self._output_edit.setText(path_str)
        self._commit_field(output=path_str)

    # -- preview / render ---------------------------------------------------

    def _on_apply_frame(self) -> None:
        if self._editing_id is None:
            return
        self._controller.apply_frame(self._editing_id, self._frame_spin.value())

    def _on_render(self) -> None:
        if self._editing_id is None:
            return
        self._eta_label.setText("")
        if not self._controller.render(self._editing_id):
            return  # refused (guarded failure / already running): nothing to wait for
        self._progress_bar.setRange(0, 0)  # busy indicator until the first PVA_PROGRESS
        self._render_started = self._clock()

    def _on_progress(self, done: int, total: int) -> None:
        self._progress_bar.setRange(0, max(total, 1))
        self._progress_bar.setValue(done)
        elapsed = (
            self._clock() - self._render_started
            if self._render_started is not None
            else 0.0
        )
        self._eta_label.setText(render_eta_text(elapsed, done, total))

    def _on_finished(self, _ok: bool) -> None:
        self._progress_bar.setRange(0, 1)
        self._progress_bar.setValue(0)

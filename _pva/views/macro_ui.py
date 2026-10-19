"""MacrosMenu + MacroEditor: the Macros menu and its non-modal builder
window (SCHEMA, "Macros").

Follows ``capture_ui.py``'s injection style (the app wires callables
in; ``for_window`` is the only site touching ``PvaMainWindow``, and
this module stays pyvista-free) and ``session_ui.py``'s single-live-
instance pattern for the editor (``destroyed`` clears the reference).

:class:`MacrosMenu` owns the checkable "Macro Mode" action and the
"Edit Macros…" action that opens (or raises) the one live
:class:`MacroEditor`; :meth:`MacrosMenu.for_window` also installs the
application-wide :class:`~.macro_keys.MacroKeyFilter` once (a
class-level guard, mirroring ``PlotViewport._chord_filter``).

:class:`MacroEditor` is a list-plus-builder ``QDialog`` (layout
modeled on ``settings.py``'s ``SettingsDialog``): the left column
shows every session macro as a :class:`MacroCard` (:class:`MacroCardList`;
title bar composed from :func:`~_pva.base.macros.target_label`, body
from :func:`~.macro_keys.keycap_labels` + :func:`~_pva.base.macros.
action_text`), reserved combos flagged via :func:`~.macro_keys.
macro_problem`; the right builder picks a node, one of its declared
parameters (its combo's open list painted with a :class:`KindBadgeDelegate`
kind badge), an action legal for that parameter's kind, an
amount/component where relevant, and a gesture (:class:`GestureCapture`).
Selecting a card loads it into the builder in edit mode ("Update"); a
"New macro" button clears back to add mode.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import TYPE_CHECKING, ClassVar

from PySide6.QtCore import QModelIndex, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..base.errors import ValidationError
from ..base.graph import Graph
from ..base.macros import (
    Macro,
    MacroAction,
    action_text,
    actions_for_kind,
    default_amount,
    needs_amount,
    needs_component,
    target_label,
)
from ..base.nodes.abc import Node
from ..base.params import ParamKind
from ..controllers.macros import MacroController
from ..models.graph import GraphModel
from .keymap import apply_shortcut
from .macro_keys import (
    keycap_labels,
    macro_problem,
    normalize_keys,
    reserved_macro_keys,
    sequence_text,
    wheel_text,
)
from .settings import ConfirmButton, disable_auto_default
from .spinboxes import CompactDoubleSpinBox, CompactSpinBox
from .style import (
    APP,
    CHROME,
    FONTS,
    METRICS,
    apply_form_spacing,
    apply_pane_margins,
    card_list_min_height,
    icon_glyph,
    type_icon,
)

if TYPE_CHECKING:
    from ..app import PvaMainWindow

__all__ = [
    "GestureCapture",
    "KindBadgeDelegate",
    "MacroCard",
    "MacroCardList",
    "MacrosMenu",
    "MacroEditor",
    "node_rows",
    "param_rows",
]


# ---------------------------------------------------------------------------
# Pure helpers (Qt-free values, exported for tests)
# ---------------------------------------------------------------------------


def _group_chain(graph: Graph, node_id: int) -> tuple[object, ...]:
    """``node_id``'s group ancestry, outermost first, its own direct
    group last -- ``()`` when ungrouped."""
    group = graph.group_of(node_id)
    if group is None:
        return ()
    ancestor_ids = graph.ancestors_of_group(group.id)  # innermost-first
    ancestors = tuple(graph.group(gid) for gid in reversed(ancestor_ids))
    return (*ancestors, group)


def node_rows(graph: Graph) -> list[tuple[int, str]]:
    """Every node's ``(id, label)`` row for the builder's Node combo,
    in graph order -- ``label`` is prefixed by its group chain
    (``"Slices › Slice 2"``) when grouped."""
    rows: list[tuple[int, str]] = []
    for node in graph.nodes():
        prefix = "".join(f"{g.name} › " for g in _group_chain(graph, node.id))
        rows.append((node.id, f"{prefix}{node.title}"))
    return rows


def param_rows(node: Node) -> list[tuple[str, str, ParamKind, bool]]:
    """``node``'s declared parameters that carry at least one macro
    action, as ``(name, label, kind, enabled)`` rows -- Advanced
    passthrough rows are never offered."""
    rows: list[tuple[str, str, ParamKind, bool]] = []
    for param in node.params.declared:
        if not actions_for_kind(param.kind):
            continue
        rows.append((param.name, param.label, param.kind, param.enabled))
    return rows


def _component_labels(param) -> tuple[str, ...]:
    """A VECTOR parameter's component labels, falling back to plain
    indices when it declares none."""
    if param.component_labels is not None:
        return param.component_labels
    assert param.length is not None
    return tuple(str(i) for i in range(param.length))


# ---------------------------------------------------------------------------
# KindBadgeDelegate: the open Parameter combo's rounded [KIND] badge
# ---------------------------------------------------------------------------

#: Item-data roles :class:`KindBadgeDelegate` reads (``MacroEditor.
#: _rebuild_param_combo`` writes them) -- ``_KIND_ROLE`` the upper-case
#: kind name, ``_LABEL_ROLE`` the rest of the row's text.  A row
#: carrying no ``_KIND_ROLE`` paints through the default delegate.
_KIND_ROLE = int(Qt.ItemDataRole.UserRole) + 1
_LABEL_ROLE = int(Qt.ItemDataRole.UserRole) + 2


class KindBadgeDelegate(QStyledItemDelegate):
    """Paints the Parameter combo's **open list** rows with a rounded
    ``[KIND]`` badge ahead of the label -- the closed combo line stays
    the plain ``DisplayRole`` text; this delegate is installed on
    ``self._param_combo.view()`` only."""

    def paint(  # noqa: N802 (Qt API)
        self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex
    ) -> None:
        kind = index.data(_KIND_ROLE)
        if not kind:
            super().paint(painter, option, index)
            return
        label = index.data(_LABEL_ROLE) or ""
        widget = option.widget
        item_style = widget.style() if widget is not None else QApplication.style()
        item_style.drawPrimitive(
            QStyle.PrimitiveElement.PE_PanelItemViewItem, option, painter, widget
        )

        painter.save()
        badge_font = QFont()
        badge_font.setPixelSize(int(FONTS["badge_size"]))
        painter.setFont(badge_font)
        fm = painter.fontMetrics()
        pad_h = METRICS["badge_pad_h"]
        pad_v = METRICS["badge_pad_v"]
        badge_w = fm.horizontalAdvance(kind) + 2 * pad_h
        badge_h = fm.height() + 2 * pad_v
        rect = option.rect
        left = rect.left() + METRICS["chrome_padding_wide"]
        top = rect.top() + (rect.height() - badge_h) / 2
        badge_rect = QRectF(left, top, badge_w, badge_h)
        radius = METRICS["badge_radius"]
        painter.setPen(QColor(str(CHROME["border"])))
        painter.setBrush(QColor(str(CHROME["surface"])))
        painter.drawRoundedRect(badge_rect, radius, radius)
        painter.setPen(QColor(str(CHROME["text_muted"])))
        painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, kind)

        painter.setFont(option.font)
        if option.state & QStyle.StateFlag.State_Selected:
            pen_color = option.palette.color(QPalette.ColorRole.HighlightedText)
        else:
            foreground = index.data(Qt.ItemDataRole.ForegroundRole)
            pen_color = (
                QColor(foreground.color())
                if foreground is not None
                else option.palette.color(QPalette.ColorRole.Text)
            )
        painter.setPen(pen_color)
        text_left = badge_rect.right() + METRICS["badge_gap"]
        text_rect = QRectF(
            text_left, rect.top(), rect.right() - text_left, rect.height()
        )
        painter.drawText(
            text_rect,
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            label,
        )
        painter.restore()

    def sizeHint(  # noqa: N802 (Qt API)
        self, option: QStyleOptionViewItem, index: QModelIndex
    ) -> QSize:
        base = super().sizeHint(option, index)
        row_h = int(METRICS["combo_row_h"])
        kind = index.data(_KIND_ROLE)
        if not kind:
            return QSize(base.width(), max(base.height(), row_h))
        badge_font = QFont()
        badge_font.setPixelSize(int(FONTS["badge_size"]))
        fm = QFontMetrics(badge_font)
        pad_h = METRICS["badge_pad_h"]
        pad_v = METRICS["badge_pad_v"]
        badge_w = fm.horizontalAdvance(kind) + 2 * pad_h
        badge_h = fm.height() + 2 * pad_v
        width = base.width() + badge_w + METRICS["badge_gap"]
        height = max(base.height(), badge_h, row_h)
        return QSize(int(width), int(height))


# ---------------------------------------------------------------------------
# MacroCard / MacroCardList: the macro list rendered as clickable cards
# ---------------------------------------------------------------------------


class MacroCard(QFrame):
    """One session macro rendered as a card (SCHEMA, "Macros"): a title
    bar (``"<node title> · <parameter label>"``, plus a trailing
    ``"(reserved)"`` marker when :func:`~.macro_keys.macro_problem`
    flags it) over a body row of one rounded **keycap** label per
    physical key (:func:`~.macro_keys.keycap_labels`) followed by the
    action text (:func:`~_pva.base.macros.action_text`)."""

    clicked = Signal(int)

    def __init__(
        self, macro: Macro, node: Node, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setProperty("role", "macro_card")
        self.setProperty("selected", False)
        self.macro_id = macro.id
        self._reserved = macro_problem(macro) is not None
        self._keycaps = keycap_labels(macro.keys)

        layout = QVBoxLayout(self)
        layout.setSpacing(int(METRICS["macro_card_gap"]))

        title_row = QHBoxLayout()
        self._title = QLabel(f"{node.title} · {target_label(macro, node)}", self)
        self._title.setProperty("role", "macro_card_title")
        title_row.addWidget(self._title, 1)
        if self._reserved:
            reserved_label = QLabel("(reserved)", self)
            reserved_label.setProperty("role", "error")
            title_row.addWidget(reserved_label)
        layout.addLayout(title_row)

        body_row = QHBoxLayout()
        body_row.setSpacing(int(METRICS["keycap_gap"]))
        for cap in self._keycaps:
            cap_label = QLabel(cap, self)
            cap_label.setProperty("role", "keycap")
            body_row.addWidget(cap_label)
        body_row.addStretch(1)
        self._action_label = QLabel(action_text(macro), self)
        self._action_label.setProperty("role", "muted")
        body_row.addWidget(self._action_label)
        layout.addLayout(body_row)

    def title_text(self) -> str:
        """The title bar's text (``"<node title> · <parameter label>"``,
        without the trailing "(reserved)" marker -- see
        :attr:`is_reserved`)."""
        return self._title.text()

    def keycaps(self) -> tuple[str, ...]:
        """The body row's keycap labels, in order."""
        return self._keycaps

    def action_label_text(self) -> str:
        """The body row's trailing action text."""
        return self._action_label.text()

    @property
    def is_reserved(self) -> bool:
        """Whether this card carries the "(reserved)" title-bar marker."""
        return self._reserved

    def set_selected(self, selected: bool) -> None:
        """Set the ``selected`` dynamic property (the QSS ``MacroCard
        [role="macro_card"][selected="true"]`` selector) and re-polish
        so the style picks it up immediately (same unpolish/polish
        dance as ``ConfirmButton._set_armed``, ``settings.py``)."""
        self.setProperty("selected", selected)
        self.style().unpolish(self)
        self.style().polish(self)

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.macro_id)
        super().mousePressEvent(event)


class MacroCardList(QScrollArea):
    """The Macro editor's left-hand macro list (SCHEMA, "Macros"): one
    :class:`MacroCard` per session macro, stacked in a scrollable
    column -- replaces the former plain ``QListWidget``."""

    #: The current macro id, or ``None``.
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
        self._cards: list[MacroCard] = []
        self._current_id: int | None = None

    def set_cards(self, entries: list[tuple[Macro, Node]]) -> None:
        """Rebuild the card column from ``entries`` (``(macro, node)``
        pairs, in the order they should appear) -- the current
        selection survives by id; if the selected macro is not among
        ``entries`` any more, selection clears to ``None`` and
        :attr:`selectionChanged` fires."""
        ids_present = {macro.id for macro, _node in entries}
        for card in self._cards:
            self._layout.removeWidget(card)
            card.setParent(None)
            card.deleteLater()
        self._cards = []
        for macro, node in entries:
            card = MacroCard(macro, node, self._container)
            card.clicked.connect(self._on_card_clicked)
            self._layout.insertWidget(self._layout.count() - 1, card)
            self._cards.append(card)
        if self._current_id is not None and self._current_id not in ids_present:
            self._set_current(None)
        else:
            self._apply_selection()

    def _apply_selection(self) -> None:
        for card in self._cards:
            card.set_selected(card.macro_id == self._current_id)

    def _set_current(self, macro_id: int | None) -> None:
        if macro_id == self._current_id:
            return  # clicking the selected card keeps it selected
        self._current_id = macro_id
        self._apply_selection()
        self.selectionChanged.emit(macro_id)

    def _on_card_clicked(self, macro_id: int) -> None:
        self._set_current(macro_id)

    def count(self) -> int:
        """The number of cards currently shown."""
        return len(self._cards)

    def card(self, index: int) -> MacroCard:
        """The card at ``index`` (display order)."""
        return self._cards[index]

    def select(self, macro_id: int | None) -> None:
        """Select ``macro_id`` (or clear selection with ``None``)."""
        self._set_current(macro_id)

    @property
    def current_id(self) -> int | None:
        """The selected macro's id, or ``None``."""
        return self._current_id


# ---------------------------------------------------------------------------
# GestureCapture: a read-only QLineEdit recording a key or wheel gesture
# ---------------------------------------------------------------------------


class GestureCapture(QLineEdit):
    """A read-only field that records the next key combo or scroll
    gesture typed/scrolled over it -- styled
    like any other ``QLineEdit`` via ``chrome.qss`` (no bespoke rule
    needed)."""

    gestureChanged = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setPlaceholderText("Press a key combo or scroll…")
        self._gesture = ""

    def gesture(self) -> str:
        """The currently captured gesture text (``""`` when empty)."""
        return self._gesture

    def set_gesture(self, text: str) -> None:
        """Set the captured gesture, updating the display and firing
        :attr:`gestureChanged` when it actually changed."""
        text = text or ""
        self.setText(text)
        if text == self._gesture:
            return
        self._gesture = text
        self.gestureChanged.emit(text)

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        text = sequence_text(event.key(), event.modifiers())
        if text is not None:
            self.set_gesture(text)
        event.accept()

    def wheelEvent(self, event) -> None:  # noqa: N802 (Qt API)
        text = wheel_text(
            event.modifiers(), event.angleDelta().y(), event.pixelDelta().y()
        )
        if text is not None:
            self.set_gesture(text)
        event.accept()


# ---------------------------------------------------------------------------
# The Macro editor
# ---------------------------------------------------------------------------


class MacroEditor(QDialog):
    """The non-modal Macro builder window (SCHEMA, "Macros"): a macro
    list on the left, the add/edit builder on the right."""

    def __init__(
        self, graph_model: GraphModel, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Edit Macros")
        self.resize(int(APP["macro_editor_width"]), int(APP["macro_editor_height"]))
        self._graph_model = graph_model
        self._editing_id: int | None = None
        self._title_watched: set[int] = set()

        root = QHBoxLayout(self)
        apply_pane_margins(root)

        left = QVBoxLayout()
        self._cards = MacroCardList(self)
        self._cards.selectionChanged.connect(self._on_card_selected)
        left.addWidget(self._cards, 1)
        self._remove_button = ConfirmButton("Remove", self)
        self._remove_button.setEnabled(False)
        self._remove_button.confirmed.connect(self._on_remove)
        left.addWidget(self._remove_button)
        self._new_button = QPushButton("New macro", self)
        self._new_button.clicked.connect(self._reset_to_add_mode)
        left.addWidget(self._new_button)
        root.addLayout(left, 1)

        right = QVBoxLayout()
        form = QFormLayout()
        apply_form_spacing(form)
        self._form = form

        self._node_combo = QComboBox(self)
        self._node_combo.currentIndexChanged.connect(self._on_node_changed)
        form.addRow("Node", self._node_combo)

        self._param_combo = QComboBox(self)
        self._param_combo.currentIndexChanged.connect(self._on_param_changed)
        self._kind_badge_delegate = KindBadgeDelegate(self._param_combo)
        self._param_combo.view().setItemDelegate(self._kind_badge_delegate)
        form.addRow("Parameter", self._param_combo)

        self._action_combo = QComboBox(self)
        self._action_combo.currentIndexChanged.connect(self._on_action_changed)
        form.addRow("Action", self._action_combo)

        self._amount_stack = QStackedWidget(self)
        self._amount_int = CompactSpinBox(self._amount_stack)
        self._amount_int.setRange(0, 1_000_000)
        self._amount_float = CompactDoubleSpinBox(self._amount_stack)
        self._amount_float.setDecimals(int(METRICS["float_decimals"]))
        self._amount_float.setRange(0.0, 1.0e9)
        self._amount_stack.addWidget(self._amount_int)
        self._amount_stack.addWidget(self._amount_float)
        form.addRow("Amount", self._amount_stack)

        self._component_combo = QComboBox(self)
        form.addRow("Component", self._component_combo)

        keys_row = QWidget(self)
        keys_box = QHBoxLayout(keys_row)
        keys_box.setContentsMargins(0, 0, 0, 0)
        self._gesture = GestureCapture(keys_row)
        keys_box.addWidget(self._gesture, 1)
        clear_button = QToolButton(keys_row)
        clear_button.setText(icon_glyph("clear"))
        clear_button.setProperty("role", "glyph")
        clear_button.setToolTip("Clear")
        clear_button.clicked.connect(lambda: self._gesture.set_gesture(""))
        keys_box.addWidget(clear_button)
        form.addRow("Keys", keys_row)

        right.addLayout(form)

        self._error = QLabel("", self)
        self._error.setProperty("role", "error")
        self._error.setWordWrap(True)
        self._error.setVisible(False)
        right.addWidget(self._error)

        self._submit_button = QPushButton("Add", self)
        self._submit_button.clicked.connect(self._on_submit)
        right.addWidget(self._submit_button)
        right.addStretch(1)
        root.addLayout(right, 1)
        disable_auto_default(self)

        self._wire_model_signals()
        self._rebuild_node_combo()
        self._rebuild_list()

    # -- model wiring ---------------------------------------------------------

    def _wire_model_signals(self) -> None:
        gm = self._graph_model
        gm.nodeAdded.connect(self._on_node_added)
        gm.nodeRemoved.connect(self._on_node_removed)
        gm.macroAdded.connect(self._on_macros_changed)
        gm.macroRemoved.connect(self._on_macros_changed)
        gm.macroChanged.connect(self._on_macros_changed)
        gm.selectionChanged.connect(self._on_selection_changed)

    def _unwire_model_signals(self) -> None:
        gm = self._graph_model
        gm.nodeAdded.disconnect(self._on_node_added)
        gm.nodeRemoved.disconnect(self._on_node_removed)
        gm.macroAdded.disconnect(self._on_macros_changed)
        gm.macroRemoved.disconnect(self._on_macros_changed)
        gm.macroChanged.disconnect(self._on_macros_changed)
        gm.selectionChanged.disconnect(self._on_selection_changed)
        # Every watched NodeModel.titleChanged connection too -- a
        # stale model must never signal into the live dialog once
        # rebind() repoints it at a fresh one.
        for node_id in self._title_watched:
            with contextlib.suppress(KeyError, RuntimeError):
                gm.node_model(node_id).titleChanged.disconnect(self._on_title_changed)
        self._title_watched.clear()

    def rebind(self, fresh: GraphModel) -> None:
        """Repoint at a fresh :class:`GraphModel` (session load)."""
        self._unwire_model_signals()
        self._graph_model = fresh
        self._wire_model_signals()
        self._reset_to_add_mode()
        self._rebuild_node_combo()
        self._rebuild_list()

    def _on_node_added(self, _node_id: int) -> None:
        self._rebuild_node_combo()

    def _on_node_removed(self, _node_id: int) -> None:
        self._rebuild_node_combo()
        self._rebuild_list()
        if self._editing_id is not None:
            try:
                self._graph_model.base.macro(self._editing_id)
            except ValidationError:
                self._reset_to_add_mode()

    def _on_macros_changed(self, _macro_id: int) -> None:
        self._rebuild_list()

    def _on_selection_changed(self, ids: tuple[int, ...]) -> None:
        if self._editing_id is not None or len(ids) != 1:
            return
        idx = self._node_combo.findData(ids[0])
        if idx >= 0:
            self._node_combo.setCurrentIndex(idx)

    def _on_title_changed(self, _title: str) -> None:
        self._rebuild_list()

    def showEvent(self, event) -> None:  # noqa: N802 (Qt API)
        super().showEvent(event)
        self._rebuild_node_combo()
        self._rebuild_list()

    # -- combo population -----------------------------------------------------

    def _rebuild_node_combo(self) -> None:
        graph = self._graph_model.base
        current = self._node_combo.currentData()
        self._node_combo.blockSignals(True)
        self._node_combo.clear()
        for node_id, label in node_rows(graph):
            node = graph.node(node_id)
            self._node_combo.addItem(type_icon(type(node).type_name), label, node_id)
        if current is not None:
            idx = self._node_combo.findData(current)
            if idx >= 0:
                self._node_combo.setCurrentIndex(idx)
        self._node_combo.blockSignals(False)
        self._rebuild_param_combo()

    def _on_node_changed(self, _index: int) -> None:
        self._rebuild_param_combo()

    def _rebuild_param_combo(self) -> None:
        node_id = self._node_combo.currentData()
        self._param_combo.blockSignals(True)
        self._param_combo.clear()
        if node_id is not None:
            node = self._graph_model.base.node(node_id)
            for name, label, kind, enabled in param_rows(node):
                value = node.params[name].effective
                kind_text = kind.value.upper()
                rest = f"{label} · current: {value!r}"
                text = f"{kind_text}  {rest}"
                self._param_combo.addItem(text, name)
                item = self._param_combo.model().item(self._param_combo.count() - 1)
                if item is not None:
                    item.setData(kind_text, _KIND_ROLE)
                    item.setData(rest, _LABEL_ROLE)
                    if not enabled:
                        item.setForeground(QColor(str(CHROME["text_muted"])))
        self._param_combo.blockSignals(False)
        self._rebuild_action_combo()

    def _on_param_changed(self, _index: int) -> None:
        self._rebuild_action_combo()

    def _current_param(self):
        node_id = self._node_combo.currentData()
        name = self._param_combo.currentData()
        if node_id is None or name is None:
            return None
        node = self._graph_model.base.node(node_id)
        if name not in node.params:
            return None
        return node.params[name]

    def _rebuild_action_combo(self) -> None:
        self._action_combo.blockSignals(True)
        self._action_combo.clear()
        param = self._current_param()
        if param is not None:
            for action in actions_for_kind(param.kind):
                self._action_combo.addItem(action.replace("_", " ").title(), action)
        self._action_combo.blockSignals(False)
        self._rebuild_action_dependent_rows()

    def _on_action_changed(self, _index: int) -> None:
        self._rebuild_action_dependent_rows()

    def _rebuild_action_dependent_rows(self) -> None:
        action: MacroAction | None = self._action_combo.currentData()
        param = self._current_param()

        show_amount = action is not None and needs_amount(action)
        self._form.setRowVisible(self._amount_stack, show_amount)
        if show_amount and param is not None:
            amount = default_amount(param)
            if param.kind in (
                ParamKind.INT,
                ParamKind.INTRANGE,
                ParamKind.INTVECTOR,
            ):
                self._amount_stack.setCurrentWidget(self._amount_int)
                self._amount_int.setValue(int(round(amount)))
            else:
                self._amount_stack.setCurrentWidget(self._amount_float)
                self._amount_float.setValue(float(amount))

        show_component = param is not None and needs_component(param.kind)
        self._form.setRowVisible(self._component_combo, show_component)
        self._component_combo.clear()
        if show_component and param is not None:
            for index, label in enumerate(_component_labels(param)):
                self._component_combo.addItem(label, index)

    def _current_amount(self) -> float:
        if self._amount_stack.currentWidget() is self._amount_int:
            return float(self._amount_int.value())
        return float(self._amount_float.value())

    # -- the macro list ---------------------------------------------------

    def _rebuild_list(self) -> None:
        graph = self._graph_model.base
        entries = [(macro, graph.node(macro.node_id)) for macro in graph.macros()]
        self._cards.set_cards(entries)
        self._watch_titles()

    def _watch_titles(self) -> None:
        graph_model = self._graph_model
        for macro in graph_model.base.macros():
            if macro.node_id in self._title_watched:
                continue
            try:
                node_model = graph_model.node_model(macro.node_id)
            except KeyError:
                continue
            node_model.titleChanged.connect(self._on_title_changed)
            self._title_watched.add(macro.node_id)

    def _on_card_selected(self, macro_id: int | None) -> None:
        self._remove_button.setEnabled(macro_id is not None)
        if macro_id is None:
            return
        self._load_macro(macro_id)

    def _load_macro(self, macro_id: int) -> None:
        macro = self._graph_model.base.macro(macro_id)
        self._editing_id = macro_id
        self._error.setVisible(False)
        idx = self._node_combo.findData(macro.node_id)
        if idx >= 0:
            self._node_combo.setCurrentIndex(idx)
        pidx = self._param_combo.findData(macro.param)
        if pidx >= 0:
            self._param_combo.setCurrentIndex(pidx)
        aidx = self._action_combo.findData(macro.action)
        if aidx >= 0:
            self._action_combo.setCurrentIndex(aidx)
        if macro.amount is not None:
            if self._amount_stack.currentWidget() is self._amount_int:
                self._amount_int.setValue(int(round(macro.amount)))
            else:
                self._amount_float.setValue(float(macro.amount))
        if macro.component is not None:
            cidx = self._component_combo.findData(macro.component)
            if cidx >= 0:
                self._component_combo.setCurrentIndex(cidx)
        self._gesture.set_gesture(macro.keys)
        self._submit_button.setText("Update")

    def _reset_to_add_mode(self) -> None:
        self._editing_id = None
        self._error.setVisible(False)
        self._gesture.set_gesture("")
        self._submit_button.setText("Add")
        self._cards.select(None)
        self._remove_button.setEnabled(False)

    def _on_remove(self) -> None:
        macro_id = self._cards.current_id
        if macro_id is None:
            return
        self._graph_model.remove_macro(macro_id)
        self._reset_to_add_mode()

    # -- Add / Update -------------------------------------------------------

    def _show_error(self, message: str) -> None:
        self._error.setText(message)
        self._error.setVisible(True)

    def _on_submit(self) -> None:
        self._error.setVisible(False)
        node_id = self._node_combo.currentData()
        param_name = self._param_combo.currentData()
        action = self._action_combo.currentData()
        if node_id is None or param_name is None or action is None:
            self._show_error("choose a node, parameter, and action")
            return
        param = self._current_param()
        amount = self._current_amount() if needs_amount(action) else None
        component = (
            self._component_combo.currentData()
            if param is not None and needs_component(param.kind)
            else None
        )
        keys = self._gesture.gesture()
        problem = reserved_macro_keys(keys)
        if problem is not None:
            self._show_error(problem)
            return
        normalized = normalize_keys(keys)
        try:
            if self._editing_id is None:
                self._graph_model.add_macro(
                    node_id,
                    param_name,
                    action,
                    normalized,
                    amount=amount,
                    component=component,
                )
            else:
                self._graph_model.update_macro(
                    self._editing_id,
                    node_id=node_id,
                    param=param_name,
                    action=action,
                    keys=normalized,
                    amount=amount,
                    component=component,
                )
        except ValidationError as exc:
            self._show_error(str(exc))
            return
        self._reset_to_add_mode()


# ---------------------------------------------------------------------------
# MacrosMenu
# ---------------------------------------------------------------------------


class MacrosMenu(QMenu):
    """The Macros menu (SCHEMA, "Macros"): Macro Mode / Edit Macros…"""

    def __init__(
        self,
        window: QWidget,
        *,
        graph_model: Callable[[], GraphModel],
        controller: MacroController,
        set_mode_hint: Callable[[str | None], None],
        log: Callable[[str, str, bool], None] | None = None,
    ) -> None:
        super().__init__("Macros")
        self._window = window
        self._graph_model = graph_model
        self._controller = controller
        self._set_mode_hint = set_mode_hint
        self._log = log if log is not None else (lambda source, message, ok: None)
        self._editor: MacroEditor | None = None

        self.mode_action = self.addAction("Macro Mode")
        self.mode_action.setCheckable(True)
        apply_shortcut(self.mode_action, "macro.toggle")
        self.mode_action.toggled.connect(self._controller.set_active)

        self.edit_action = self.addAction("Edit Macros…")
        apply_shortcut(self.edit_action, "macro.edit")
        self.edit_action.triggered.connect(lambda *_a: self.open_editor())

        controller.on_active_changed = self._on_active_changed

    def _on_active_changed(self, active: bool) -> None:
        if self.mode_action.isChecked() != active:
            self.mode_action.setChecked(active)
        self._set_mode_hint("Macro mode" if active else None)
        self._log("macro", f"Macro Mode {'on' if active else 'off'}", True)

    def open_editor(self) -> MacroEditor:
        """Open the single live :class:`MacroEditor`, or raise it if
        already open."""
        if self._editor is not None:
            self._editor.raise_()
            self._editor.activateWindow()
            return self._editor
        editor = MacroEditor(self._graph_model(), parent=self._window)
        editor.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        editor.destroyed.connect(self._on_editor_destroyed)
        self._editor = editor
        editor.show()
        editor.raise_()
        editor.activateWindow()
        return editor

    def _on_editor_destroyed(self, *_args: object) -> None:
        # `destroyed` (fires regardless of how the window closed), not
        # `finished`/`rejected` -- a stray click on the taskbar/dock
        # closing it must clear the reference too.
        self._editor = None

    def rebind(self, fresh: GraphModel) -> None:
        """Repoint the open editor (if any) at a fresh
        :class:`GraphModel` (session load)."""
        if self._editor is not None:
            self._editor.rebind(fresh)

    #: The application-wide key/wheel filter, installed once
    #: (:meth:`for_window`) -- shared by every window, mirrors
    #: ``PlotViewport._chord_filter``.
    _key_filter: ClassVar[object | None] = None

    @classmethod
    def for_window(cls, window: PvaMainWindow) -> MacrosMenu:
        """Build a :class:`MacrosMenu` wired to a real
        :class:`~_pva.app.PvaMainWindow`, installing the application-
        wide :class:`~.macro_keys.MacroKeyFilter` the first time any
        window needs it."""
        core = window.core
        menu = cls(
            window,
            graph_model=lambda: core.graph_model,
            controller=core.macros,
            set_mode_hint=core.viewport_ctrl.set_mode_hint,
            log=window._log,
        )
        cls._install_key_filter(window)
        return menu

    @classmethod
    def _install_key_filter(cls, window: PvaMainWindow) -> None:
        if cls._key_filter is not None:
            return
        from .macro_keys import MacroKeyFilter

        core = window.core

        def _fire(keys: str, auto_repeat: bool) -> bool:
            return core.macros.fire(keys, auto_repeat=auto_repeat)

        def _has_macro(keys: str) -> bool:
            return core.graph_model.base.macro_for_keys(keys) is not None

        key_filter = MacroKeyFilter(
            _fire,
            lambda: core.macros.active,
            core.viewport_ctrl.owns_widget,
            _has_macro,
        )
        cls._key_filter = key_filter
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(key_filter)

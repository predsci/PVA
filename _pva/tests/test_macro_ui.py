"""Tests for views/macro_ui.py: MacrosMenu, MacroEditor, GestureCapture,
KindBadgeDelegate, MacroCard, MacroCardList, node_rows, param_rows
(SCHEMA, "Macros") -- offscreen_qapp, a real GraphModel over a small
Graph, no pyvista.
"""

from __future__ import annotations

import pytest

from _pva.base import Graph
from _pva.base.macros import Macro
from _pva.base.nodes.abc import FunctionNode, Kind
from _pva.base.params import ParamKind, Parameter, ParameterSet
from _pva.controllers.macros import MacroController
from _pva.models.graph import GraphModel
from _pva.views import keymap
from _pva.views.macro_ui import (
    GestureCapture,
    KindBadgeDelegate,
    MacroCard,
    MacroCardList,
    MacroEditor,
    MacrosMenu,
    _KIND_ROLE,
    _LABEL_ROLE,
    node_rows,
    param_rows,
)


class Widget(FunctionNode):
    """A minimal fixture node: a FLOAT (macro-actionable), a BOOL, and
    a STR (no macro actions) -- no pyvista anywhere near this module."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            [
                Parameter("x", ParamKind.FLOAT, 1.0, minimum=0.0, maximum=10.0, step=0.5),
                Parameter("flag", ParamKind.BOOL, True),
                Parameter("label", ParamKind.STR, "hi"),
            ]
        )

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs):
        return 1.0


def _graph_model() -> tuple[Graph, GraphModel]:
    graph = Graph()
    model = GraphModel(graph)
    model.subscribe()
    return graph, model


def _select(editor: MacroEditor, node_id: int, param_name: str, action: str) -> None:
    idx = editor._node_combo.findData(node_id)
    editor._node_combo.setCurrentIndex(idx)
    pidx = editor._param_combo.findData(param_name)
    editor._param_combo.setCurrentIndex(pidx)
    aidx = editor._action_combo.findData(action)
    editor._action_combo.setCurrentIndex(aidx)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


class TestPureHelpers:
    def test_node_rows(self, offscreen_qapp):
        graph, _model = _graph_model()
        node = Widget()
        node.title = "Widget 1"
        graph.add_node(node)
        assert node_rows(graph) == [(node.id, "Widget 1")]

    def test_node_rows_grouped_prefix(self, offscreen_qapp):
        graph, _model = _graph_model()
        node = Widget()
        node.title = "Inner"
        graph.add_node(node)
        graph.add_group("Slices", [node.id])
        assert node_rows(graph) == [(node.id, "Slices › Inner")]

    def test_param_rows_excludes_no_action_kinds(self, offscreen_qapp):
        node = Widget()
        rows = param_rows(node)
        names = {name for name, _label, _kind, _enabled in rows}
        assert names == {"x", "flag"}  # "label" (STR) has no macro actions

    def test_param_rows_reports_enabled_flag(self, offscreen_qapp):
        node = Widget()
        node.params.disable(["flag"])
        rows = {name: enabled for name, _label, _kind, enabled in param_rows(node)}
        assert rows["flag"] is False
        assert rows["x"] is True


# ---------------------------------------------------------------------------
# MacrosMenu
# ---------------------------------------------------------------------------


class TestMacrosMenu:
    def _make(self, offscreen_qapp):
        from PySide6.QtWidgets import QWidget

        graph, model = _graph_model()
        window = QWidget()
        controller = MacroController(model, request_action=lambda *a: None)
        hints: list[str | None] = []
        menu = MacrosMenu(
            window,
            graph_model=lambda: model,
            controller=controller,
            set_mode_hint=hints.append,
        )
        return menu, controller, hints, model

    def test_actions_carry_the_keymap_shortcuts(self, offscreen_qapp):
        menu, _controller, _hints, _model = self._make(offscreen_qapp)
        assert menu.mode_action.shortcuts() == keymap.key_sequences("macro.toggle")
        assert menu.edit_action.shortcuts() == keymap.key_sequences("macro.edit")

    def test_check_state_follows_on_active_changed(self, offscreen_qapp):
        menu, controller, hints, _model = self._make(offscreen_qapp)
        controller.set_active(True)
        assert menu.mode_action.isChecked() is True
        assert hints == ["Macro mode"]
        controller.set_active(False)
        assert menu.mode_action.isChecked() is False
        assert hints == ["Macro mode", None]

    def test_open_editor_is_a_single_live_instance(self, offscreen_qapp):
        menu, _controller, _hints, _model = self._make(offscreen_qapp)
        editor1 = menu.open_editor()
        editor2 = menu.open_editor()
        assert editor1 is editor2


# ---------------------------------------------------------------------------
# MacroEditor: builder end-to-end, reserved keys, edit mode, remove,
# list refresh, rebind
# ---------------------------------------------------------------------------


class TestMacroEditorBuilder:
    def test_window_is_not_a_tool_window(self, offscreen_qapp):
        from PySide6.QtCore import Qt

        editor, _graph, _model, _node = self._editor(offscreen_qapp)
        assert (editor.windowFlags() & Qt.WindowType.WindowType_Mask) == Qt.WindowType.Window

    def _editor(self, offscreen_qapp):
        graph, model = _graph_model()
        node = Widget()
        node.title = "Widget 1"
        model.add_node(node)  # through the model: registers its NodeModel too
        editor = MacroEditor(model)
        return editor, graph, model, node

    def test_no_button_is_auto_default(self, offscreen_qapp):
        # Enter in the form must not "click" Remove/Add/New
        # (QDialog auto-default) -- same fix as SettingsDialog.
        from PySide6.QtWidgets import QPushButton

        editor, *_ = self._editor(offscreen_qapp)
        buttons = editor.findChildren(QPushButton)
        assert buttons
        assert not any(b.autoDefault() or b.isDefault() for b in buttons)

    def test_builder_adds_a_macro_end_to_end(self, offscreen_qapp):
        editor, graph, _model, node = self._editor(offscreen_qapp)
        _select(editor, node.id, "x", "increment")
        editor._gesture.set_gesture("Shift+Up")
        editor._on_submit()
        assert editor._error.isHidden() is True
        (macro,) = graph.macros()
        assert macro.node_id == node.id
        assert macro.param == "x"
        assert macro.action == "increment"
        assert macro.keys == "Shift+Up"

    def test_reserved_key_shows_inline_error_and_adds_nothing(self, offscreen_qapp):
        editor, graph, _model, node = self._editor(offscreen_qapp)
        _select(editor, node.id, "x", "increment")
        editor._gesture.set_gesture("Up")  # reserved: pyvista zoom
        editor._on_submit()
        assert editor._error.isHidden() is False
        assert graph.macros() == ()

    def test_selecting_a_row_enters_edit_mode_and_update_changes_the_record(
        self, offscreen_qapp
    ):
        editor, graph, model, node = self._editor(offscreen_qapp)
        macro_id = model.add_macro(node.id, "x", "increment", "Shift+Up", amount=0.5)
        editor._cards.select(macro_id)
        assert editor._editing_id == macro_id
        assert editor._submit_button.text() == "Update"
        assert editor._gesture.gesture() == "Shift+Up"

        editor._gesture.set_gesture("Shift+Down")
        aidx = editor._action_combo.findData("decrement")
        editor._action_combo.setCurrentIndex(aidx)
        editor._on_submit()

        updated = graph.macro(macro_id)
        assert updated.keys == "Shift+Down"
        assert updated.action == "decrement"
        assert editor._submit_button.text() == "Add"  # reset to add mode

    def test_two_step_remove(self, offscreen_qapp):
        editor, graph, model, node = self._editor(offscreen_qapp)
        macro_id = model.add_macro(node.id, "x", "increment", "Shift+Up", amount=0.5)
        editor._cards.select(macro_id)
        editor._remove_button._on_clicked()  # arm
        assert graph.macros() != ()
        editor._remove_button._on_clicked()  # confirm
        assert graph.macros() == ()

    def test_list_refreshes_on_node_removed(self, offscreen_qapp):
        editor, graph, model, node = self._editor(offscreen_qapp)
        model.add_macro(node.id, "x", "increment", "Shift+Up", amount=0.5)
        assert editor._cards.count() == 1
        model.remove_node(node.id)
        assert editor._cards.count() == 0
        assert editor._node_combo.count() == 0

    def test_rebind_to_a_fresh_model(self, offscreen_qapp):
        editor, _graph, model, node = self._editor(offscreen_qapp)
        model.add_macro(node.id, "x", "increment", "Shift+Up", amount=0.5)

        fresh_graph = Graph()
        fresh_node = Widget()
        fresh_graph.add_node(fresh_node)
        fresh_model = GraphModel(fresh_graph)
        fresh_model.subscribe()

        editor.rebind(fresh_model)
        assert editor._cards.count() == 0
        assert editor._node_combo.count() == 1

        fresh_model.add_macro(fresh_node.id, "x", "increment", "Shift+Up", amount=0.5)
        assert editor._cards.count() == 1  # signals now route to the fresh model

    def test_rebind_disconnects_old_model_title_watches(self, offscreen_qapp):
        editor, _graph, model, node = self._editor(offscreen_qapp)
        model.add_macro(node.id, "x", "increment", "Shift+Up", amount=0.5)
        assert node.id in editor._title_watched  # watched via _watch_titles

        fresh_graph = Graph()
        fresh_model = GraphModel(fresh_graph)
        fresh_model.subscribe()
        editor.rebind(fresh_model)

        # A second disconnect attempt on an already-gone connection
        # returns False (and PySide warns) -- proving
        # _unwire_model_signals actually detached it, not merely
        # stopped acting on it.
        with pytest.warns(RuntimeWarning):
            already_gone = model.node_model(node.id).titleChanged.disconnect(
                editor._on_title_changed
            )
        assert already_gone is False


class TestReservedListSuffix:
    """A loaded macro whose keys are now
    reserved stays a valid record, marked '(reserved)' in the list."""

    def test_loaded_reserved_macro_shows_suffix(self, offscreen_qapp):
        graph, model = _graph_model()
        node = Widget()
        graph.add_node(node)
        graph.add_macro(node.id, "x", "increment", "Up", amount=0.5)  # base allows it
        editor = MacroEditor(model)
        assert editor._cards.count() == 1
        assert editor._cards.card(0).is_reserved is True

    def test_clean_macro_has_no_suffix(self, offscreen_qapp):
        graph, model = _graph_model()
        node = Widget()
        graph.add_node(node)
        graph.add_macro(node.id, "x", "increment", "Shift+Up", amount=0.5)
        editor = MacroEditor(model)
        assert editor._cards.card(0).is_reserved is False


# ---------------------------------------------------------------------------
# GestureCapture
# ---------------------------------------------------------------------------


class TestGestureCapture:
    def test_records_a_key_press(self, offscreen_qapp):
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtGui import QKeyEvent

        widget = GestureCapture()
        event = QKeyEvent(
            QEvent.Type.KeyPress, Qt.Key.Key_Up, Qt.KeyboardModifier.ShiftModifier
        )
        widget.keyPressEvent(event)
        assert widget.gesture() == "Shift+Up"

    def test_records_a_wheel_gesture(self, offscreen_qapp):
        from PySide6.QtCore import QPoint, QPointF, Qt
        from PySide6.QtGui import QWheelEvent

        widget = GestureCapture()
        event = QWheelEvent(
            QPointF(0, 0),
            QPointF(0, 0),
            QPoint(0, 0),
            QPoint(0, 120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.ShiftModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        widget.wheelEvent(event)
        assert widget.gesture() == "Shift+Wheel Up"

    def test_clear_via_set_gesture_empty(self, offscreen_qapp):
        widget = GestureCapture()
        widget.set_gesture("K")
        widget.set_gesture("")
        assert widget.gesture() == ""
        assert widget.text() == ""


class TestBuilderWheelMacros:
    """A Shift+Wheel Up increment and a Shift+Wheel Down
    decrement on the same float parameter, end to end."""

    def test_shift_wheel_up_and_down_on_the_same_float_param(self, offscreen_qapp):
        graph, model = _graph_model()
        node = Widget()
        graph.add_node(node)
        editor = MacroEditor(model)

        _select(editor, node.id, "x", "increment")
        editor._gesture.set_gesture("Shift+Wheel Up")
        editor._on_submit()
        assert editor._error.isHidden() is True

        _select(editor, node.id, "x", "decrement")
        editor._gesture.set_gesture("Shift+Wheel Down")
        editor._on_submit()
        assert editor._error.isHidden() is True

        assert {m.keys for m in graph.macros()} == {
            "Shift+Wheel Up",
            "Shift+Wheel Down",
        }
        assert {m.param for m in graph.macros()} == {"x"}


# ---------------------------------------------------------------------------
# MacroCard (macro editor restyle -- kind badges, macro
# cards, keycaps)
# ---------------------------------------------------------------------------


class TestMacroCard:
    def _macro_and_node(self, keys: str = "K", **kwargs) -> tuple[Macro, Widget]:
        node = Widget()
        node.title = "Plot 3"
        macro = Macro(1, node.id, "x", "increment", keys, amount=0.1, **kwargs)
        return macro, node

    def test_title_text(self, offscreen_qapp):
        macro, node = self._macro_and_node()
        card = MacroCard(macro, node)
        assert card.title_text() == "Plot 3 · X"

    def test_keycaps_and_role(self, offscreen_qapp):
        from PySide6.QtWidgets import QLabel

        macro, node = self._macro_and_node(keys="K")
        card = MacroCard(macro, node)
        assert card.keycaps() == ("K",)
        keycap_widgets = [
            w for w in card.findChildren(QLabel) if w.property("role") == "keycap"
        ]
        assert len(keycap_widgets) == 1
        assert keycap_widgets[0].text() == "K"

    def test_action_text(self, offscreen_qapp):
        macro, node = self._macro_and_node()
        card = MacroCard(macro, node)
        assert card.action_label_text() == "increment by 0.1"

    def test_reserved_marker_present(self, offscreen_qapp):
        macro, node = self._macro_and_node(keys="Up")  # reserved: pyvista zoom
        card = MacroCard(macro, node)
        assert card.is_reserved is True

    def test_reserved_marker_absent(self, offscreen_qapp):
        macro, node = self._macro_and_node(keys="K")
        card = MacroCard(macro, node)
        assert card.is_reserved is False

    def test_set_selected_toggles_property(self, offscreen_qapp):
        macro, node = self._macro_and_node()
        card = MacroCard(macro, node)
        assert card.property("selected") is False
        card.set_selected(True)
        assert card.property("selected") is True
        card.set_selected(False)
        assert card.property("selected") is False

    def test_clicked_emits_macro_id(self, offscreen_qapp):
        from PySide6.QtCore import QEvent, QPointF, Qt
        from PySide6.QtGui import QMouseEvent

        macro, node = self._macro_and_node()
        card = MacroCard(macro, node)
        received: list[int] = []
        card.clicked.connect(received.append)
        event = QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(5, 5),
            QPointF(5, 5),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        card.mousePressEvent(event)
        assert received == [macro.id]


# ---------------------------------------------------------------------------
# MacroCardList
# ---------------------------------------------------------------------------


class TestMacroCardList:
    def _entries(self, count: int = 2) -> tuple[list[tuple[Macro, Widget]], Graph]:
        graph, _model = _graph_model()
        node = Widget()
        node.title = "Widget 1"
        graph.add_node(node)
        keys = ["Shift+Up", "Shift+Down", "Shift+Left"]
        macros = [
            graph.add_macro(node.id, "x", "increment", keys[i], amount=0.1)
            for i in range(count)
        ]
        return [(m, node) for m in macros], graph

    def test_set_cards_count(self, offscreen_qapp):
        entries, _graph = self._entries()
        cards = MacroCardList()
        cards.set_cards(entries)
        assert cards.count() == 2

    def test_select_and_current_id(self, offscreen_qapp):
        entries, _graph = self._entries()
        cards = MacroCardList()
        cards.set_cards(entries)
        macro_id = entries[0][0].id
        cards.select(macro_id)
        assert cards.current_id == macro_id
        assert cards.card(0).property("selected") is True

    def test_selection_changed_on_click(self, offscreen_qapp):
        entries, _graph = self._entries()
        cards = MacroCardList()
        cards.set_cards(entries)
        received: list[object] = []
        cards.selectionChanged.connect(received.append)
        macro_id = entries[1][0].id
        cards.card(1).clicked.emit(macro_id)
        assert received == [macro_id]
        assert cards.current_id == macro_id

    def test_clicking_the_selected_card_does_not_toggle_off(self, offscreen_qapp):
        entries, _graph = self._entries()
        cards = MacroCardList()
        cards.set_cards(entries)
        macro_id = entries[0][0].id
        cards.select(macro_id)
        received: list[object] = []
        cards.selectionChanged.connect(received.append)
        cards.card(0).clicked.emit(macro_id)
        assert received == []
        assert cards.current_id == macro_id

    def test_selection_changed_when_selected_card_vanishes_on_rebuild(
        self, offscreen_qapp
    ):
        entries, _graph = self._entries()
        cards = MacroCardList()
        cards.set_cards(entries)
        macro_id = entries[0][0].id
        cards.select(macro_id)
        received: list[object] = []
        cards.selectionChanged.connect(received.append)
        cards.set_cards([entries[1]])
        assert received == [None]
        assert cards.current_id is None

    def test_selection_preserved_across_rebuild_when_it_survives(self, offscreen_qapp):
        entries, _graph = self._entries()
        cards = MacroCardList()
        cards.set_cards(entries)
        macro_id = entries[0][0].id
        cards.select(macro_id)
        received: list[object] = []
        cards.selectionChanged.connect(received.append)
        cards.set_cards(entries)
        assert received == []
        assert cards.current_id == macro_id
        assert cards.card(0).property("selected") is True

    def test_macro_card_list_has_minimum_height(self, offscreen_qapp):
        from PySide6.QtWidgets import QSizePolicy

        from _pva.views.style import card_list_min_height

        cards = MacroCardList()
        expected = card_list_min_height(cards.fontMetrics())
        assert cards.minimumHeight() >= expected
        assert cards.sizePolicy().verticalPolicy() == QSizePolicy.Policy.Expanding


# ---------------------------------------------------------------------------
# KindBadgeDelegate
# ---------------------------------------------------------------------------


class TestKindBadgeDelegate:
    def test_closed_combo_shows_upper_case_kind(self, offscreen_qapp):
        graph, model = _graph_model()
        node = Widget()
        node.title = "Widget 1"
        graph.add_node(node)
        editor = MacroEditor(model)
        idx = editor._node_combo.findData(node.id)
        editor._node_combo.setCurrentIndex(idx)
        pidx = editor._param_combo.findData("x")
        editor._param_combo.setCurrentIndex(pidx)
        assert editor._param_combo.currentText().startswith("FLOAT")

    def test_sizehint_rows_share_combo_row_height(self, offscreen_qapp):
        """Popup rows were as thin as their
        text -- badged and plain rows now both clamp to
        ``METRICS["combo_row_h"]``, the same floor the QSS gives every
        other combo popup."""
        from PySide6.QtGui import QStandardItem, QStandardItemModel
        from PySide6.QtWidgets import QStyleOptionViewItem

        from _pva.views.style import METRICS

        model = QStandardItemModel()
        badged = QStandardItem("FLOAT  Opacity")
        badged.setData("FLOAT", _KIND_ROLE)
        badged.setData("Opacity", _LABEL_ROLE)
        plain = QStandardItem("plain")
        model.appendRow(badged)
        model.appendRow(plain)
        delegate = KindBadgeDelegate()
        option = QStyleOptionViewItem()
        row_h = int(METRICS["combo_row_h"])
        for row in range(2):
            assert delegate.sizeHint(option, model.index(row, 0)).height() >= row_h

    def test_sizehint_wider_for_badged_row(self, offscreen_qapp):
        """Regression: comparing two *different* rows' hints is
        tautological (the plain-text row's own display text differs,
        so the base delegate already disagrees before the widening
        branch even runs) -- hold the display text constant and only
        add the badge role, then compare against the plain
        ``QStyledItemDelegate`` on that same row."""
        from PySide6.QtGui import QStandardItem, QStandardItemModel
        from PySide6.QtWidgets import QStyledItemDelegate, QStyleOptionViewItem

        model = QStandardItemModel()
        item = QStandardItem("FLOAT  Opacity · current: 0.5")
        item.setData("FLOAT", _KIND_ROLE)
        item.setData("Opacity · current: 0.5", _LABEL_ROLE)
        model.appendRow(item)
        index = model.index(0, 0)

        option = QStyleOptionViewItem()
        badged_hint = KindBadgeDelegate().sizeHint(option, index)
        plain_hint = QStyledItemDelegate().sizeHint(option, index)
        assert badged_hint.width() > plain_hint.width()

    def test_paint_runs_onto_an_offscreen_pixmap_without_raising(self, offscreen_qapp):
        from PySide6.QtCore import QRect
        from PySide6.QtGui import QPainter, QPixmap, QStandardItem, QStandardItemModel
        from PySide6.QtWidgets import QStyleOptionViewItem

        model = QStandardItemModel()
        item = QStandardItem("FLOAT  Opacity · current: 0.5")
        item.setData("FLOAT", _KIND_ROLE)
        item.setData("Opacity · current: 0.5", _LABEL_ROLE)
        model.appendRow(item)

        delegate = KindBadgeDelegate()
        option = QStyleOptionViewItem()
        option.rect = QRect(0, 0, 220, 24)
        pixmap = QPixmap(220, 24)
        painter = QPainter(pixmap)
        try:
            delegate.paint(painter, option, model.index(0, 0))
        finally:
            painter.end()

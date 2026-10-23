"""Tests for the directory-set editor kinds in
``views/editors.py``: DATETIME, DIRECTORY, PATTERN, STRLIST, QUANTITIES.

Mirrors ``test_panes.py``'s ``TestColorEditor`` -- a bare
:class:`~_pva.base.nodes.abc.FunctionNode` stub declaring one
parameter, driven through :func:`~_pva.views.editors.make_editor`
directly.  Uses the gated ``qapp`` fixture (not the pyvista-free
``offscreen_qapp``): importing ``_pva.base.nodes.abc`` runs
``_pva/base/__init__.py`` first, which registers the pyvista-importing
node families too.
"""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import (
    QFileDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QToolButton,
)
from superqt import QSearchableListWidget

from _pva.base.nodes.abc import FunctionNode, Kind
from _pva.base.params import Parameter, ParameterSet, ParamKind
from _pva.models.params import ParameterSetModel
from _pva.views.editors import make_editor


class _Stub(FunctionNode):
    __slots__ = ("_param",)

    def __init__(self, param: Parameter, title: str | None = None) -> None:
        self._param = param
        super().__init__(title)

    def declare_params(self) -> ParameterSet:
        return ParameterSet((self._param,))

    def output_kind(self) -> Kind:
        return Kind("dataset")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return None


def _row(param: Parameter):
    node = _Stub(param)
    model = ParameterSetModel(node.params)
    return node, model, model.row(param.name)


@pytest.mark.gui
class TestDatetimeEditor:
    def test_commits_typed_value(self, qapp) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        from _pva.views.datetime_edit import OptionalDateTimeEdit

        node, model, row = _row(Parameter("t", ParamKind.DATETIME, "2000-01-01T00:00:00"))
        edit, _updater = make_editor(row, model, on_error=lambda *_a: None)
        assert isinstance(edit, OptionalDateTimeEdit)
        edit.show()
        QTest.qWaitForWindowActive(edit)
        edit.setFocus()
        QTest.keyClicks(edit, "20240102030405")
        QTest.keyClick(edit, Qt.Key.Key_Return)
        assert node.params["t"].value == "2024-01-02T03:04:05"
        edit.hide()

    def test_blank_shows_derived_placeholder(self, qapp) -> None:
        from dataclasses import replace

        node, model, row = _row(Parameter("t", ParamKind.DATETIME, ""))
        edit, updater = make_editor(row, model, on_error=lambda *_a: None)
        updater(replace(row, value="", derived="2000-01-01T00:00:00"))
        assert edit.lineEdit().placeholderText() == "2000-01-01T00:00:00"


@pytest.mark.gui
class TestDirectoryEditor:
    def test_line_edit_commits(self, qapp) -> None:
        node, model, row = _row(Parameter("d", ParamKind.DIRECTORY, ""))
        container, _updater = make_editor(row, model, on_error=lambda *_a: None)
        line_edit = container.findChild(QLineEdit)
        line_edit.setText("/tmp/data")
        line_edit.editingFinished.emit()
        assert node.params["d"].value == "/tmp/data"

    def test_browse_button_opens_existing_directory_dialog(self, qapp, monkeypatch) -> None:
        node, model, row = _row(Parameter("d", ParamKind.DIRECTORY, ""))
        container, _updater = make_editor(row, model, on_error=lambda *_a: None)
        button = container.findChild(QPushButton)

        monkeypatch.setattr(
            QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: "/picked")
        )
        button.click()
        assert node.params["d"].value == "/picked"

    def test_browse_button_never_becomes_a_dialog_default(self, qapp) -> None:
        node, model, row = _row(Parameter("d", ParamKind.DIRECTORY, ""))
        container, _updater = make_editor(row, model, on_error=lambda *_a: None)
        button = container.findChild(QPushButton)
        assert button.autoDefault() is False


@pytest.mark.gui
class TestPatternEditor:
    def test_line_edit_commits(self, qapp) -> None:
        node, model, row = _row(Parameter("pattern", ParamKind.PATTERN, "{var}{seq:03d}.h5"))
        container, _updater = make_editor(row, model, on_error=lambda *_a: None)
        line_edit = container.findChild(QLineEdit)
        line_edit.setText("{var}_{seq:06d}.hdf")
        line_edit.editingFinished.emit()
        assert node.params["pattern"].value == "{var}_{seq:06d}.hdf"

    def test_invalid_pattern_reports_error(self, qapp) -> None:
        errors: list[str | None] = []
        node, model, row = _row(Parameter("pattern", ParamKind.PATTERN, "{var}{seq:03d}.h5"))
        container, _updater = make_editor(row, model, on_error=errors.append)
        line_edit = container.findChild(QLineEdit)
        line_edit.setText("no tokens")
        line_edit.editingFinished.emit()
        assert errors and errors[-1] is not None
        assert node.params["pattern"].value == "{var}{seq:03d}.h5"  # unchanged

    def test_edit_button_calls_open_pattern_editor(self, qapp, monkeypatch) -> None:
        import _pva.views.editors as editors_mod

        seen: list[tuple[object, str, int]] = []

        def _fake_open(parent, pattern, seq):
            seen.append((parent, pattern, seq))
            return "{var}_{seq:04d}.hdf"

        monkeypatch.setattr(editors_mod, "open_pattern_editor", _fake_open)
        node, model, row = _row(Parameter("pattern", ParamKind.PATTERN, "{var}{seq:03d}.h5"))
        container, _updater = make_editor(row, model, on_error=lambda *_a: None)
        button = container.findChild(QPushButton)
        button.click()
        assert len(seen) == 1
        assert seen[0][1] == "{var}{seq:03d}.h5"
        assert node.params["pattern"].value == "{var}_{seq:04d}.hdf"

    def test_edit_button_cancel_leaves_value_unchanged(self, qapp, monkeypatch) -> None:
        import _pva.views.editors as editors_mod

        monkeypatch.setattr(editors_mod, "open_pattern_editor", lambda *_a: None)
        node, model, row = _row(Parameter("pattern", ParamKind.PATTERN, "{var}{seq:03d}.h5"))
        container, _updater = make_editor(row, model, on_error=lambda *_a: None)
        button = container.findChild(QPushButton)
        button.click()
        assert node.params["pattern"].value == "{var}{seq:03d}.h5"


@pytest.mark.gui
class TestStrlistEditor:
    def test_initial_items_populated(self, qapp) -> None:
        node, model, row = _row(Parameter("q", ParamKind.STRLIST, ("br", "bt")))
        container, _updater = make_editor(row, model, on_error=lambda *_a: None)
        listw = container.findChild(QListWidget)
        assert [listw.item(i).text() for i in range(listw.count())] == ["br", "bt"]

    def test_list_height_is_capped_by_metrics(self, qapp) -> None:
        """``multichoice_max_h`` caps the wrapper's *inner*
        ``QListWidget`` alone -- the wrapper's own layout margins are
        zeroed so the filter row no longer eats into the same budget
        and squeezes the list to ~1.5 rows."""
        from _pva.views.style import METRICS

        node, model, row = _row(Parameter("q", ParamKind.STRLIST, ()))
        container, _updater = make_editor(row, model, on_error=lambda *_a: None)
        wrapper = container.findChild(QSearchableListWidget)
        assert wrapper.list_widget.maximumHeight() == int(METRICS["multichoice_max_h"])
        assert wrapper.layout().contentsMargins().left() == 0
        assert wrapper.layout().contentsMargins().top() == 0

    def test_add_button_commits_new_entry(self, qapp) -> None:
        node, model, row = _row(Parameter("q", ParamKind.STRLIST, ("br",)))
        container, _updater = make_editor(row, model, on_error=lambda *_a: None)
        # QSearchableListWidget contributes
        # its own filter QLineEdit -- exclude it to find the "new entry"
        # line edit (findChildren order is no longer just the one).
        filter_widget = container.findChild(QSearchableListWidget).filter_widget
        new_entry = next(
            w for w in container.findChildren(QLineEdit) if w is not filter_widget
        )
        buttons = container.findChildren(QToolButton)
        add_button = next(b for b in buttons if b.toolTip() == "Add")
        new_entry.setText("bt")
        add_button.click()
        assert node.params["q"].value == ("br", "bt")

    def test_remove_button_commits_remaining_entries(self, qapp) -> None:
        node, model, row = _row(Parameter("q", ParamKind.STRLIST, ("br", "bt")))
        container, _updater = make_editor(row, model, on_error=lambda *_a: None)
        listw = container.findChild(QListWidget)
        listw.item(0).setSelected(True)
        buttons = container.findChildren(QToolButton)
        remove_button = next(b for b in buttons if b.toolTip() == "Remove selected")
        remove_button.click()
        assert node.params["q"].value == ("bt",)

    def test_updater_repopulates_the_list(self, qapp) -> None:
        from dataclasses import replace

        node, model, row = _row(Parameter("q", ParamKind.STRLIST, ("br",)))
        container, updater = make_editor(row, model, on_error=lambda *_a: None)
        listw = container.findChild(QListWidget)
        updater(replace(row, value=("br", "bt", "bp")))
        assert [listw.item(i).text() for i in range(listw.count())] == ["br", "bt", "bp"]

    @staticmethod
    def _auto_row():
        """A blank STRLIST param carrying a derived default -- the
        node/model pair are returned too so a test can commit through
        the editor and re-fetch the row from the model afterward."""
        node = _Stub(Parameter("q", ParamKind.STRLIST, ()))
        node.params["q"].set_derived(("br", "bt", "bp"))
        model = ParameterSetModel(node.params)
        return node, model, model.row("q")

    def test_auto_row_shows_derived_entries_in_the_derived_color(self, qapp) -> None:
        from _pva.views.style import CANVAS_COLORS

        node, model, row = self._auto_row()
        assert row.is_auto
        container, _updater = make_editor(row, model, on_error=lambda *_a: None)
        listw = container.findChild(QListWidget)
        assert [listw.item(i).text() for i in range(listw.count())] == ["br", "bt", "bp"]
        derived_color = CANVAS_COLORS["derived_text"]
        for i in range(listw.count()):
            assert listw.item(i).foreground().color().name() == derived_color

    def test_auto_row_disables_add_and_remove(self, qapp) -> None:
        node, model, row = self._auto_row()
        container, _updater = make_editor(row, model, on_error=lambda *_a: None)
        buttons = container.findChildren(QToolButton)
        add_button = next(b for b in buttons if b.toolTip() == "Add")
        remove_button = next(b for b in buttons if b.toolTip() == "Remove selected")
        assert not add_button.isEnabled()
        assert not remove_button.isEnabled()

    def test_auto_row_enter_in_entry_field_adds_nothing(self, qapp) -> None:
        node, model, row = self._auto_row()
        container, _updater = make_editor(row, model, on_error=lambda *_a: None)
        listw = container.findChild(QListWidget)
        filter_widget = container.findChild(QSearchableListWidget).filter_widget
        new_entry = next(
            w for w in container.findChildren(QLineEdit) if w is not filter_widget
        )
        new_entry.setText("extra")
        new_entry.returnPressed.emit()
        assert node.params["q"].value == ()
        assert [listw.item(i).text() for i in range(listw.count())] == ["br", "bt", "bp"]

    def test_editing_an_entry_commits_the_explicit_override(self, qapp) -> None:
        node, model, row = self._auto_row()
        container, updater = make_editor(row, model, on_error=lambda *_a: None)
        listw = container.findChild(QListWidget)
        listw.item(1).setText("xt")
        assert node.params["q"].value == ("br", "xt", "bp")

        # After the commit, the model's own row reflects the explicit,
        # no-longer-auto value -- feeding it back through the updater
        # shows the explicit list and re-enables Add/Remove, exactly as
        # the real app's ``parameterChanged``-driven refresh would.
        new_row = model.row("q")
        assert not new_row.is_auto
        updater(new_row)
        assert [listw.item(i).text() for i in range(listw.count())] == ["br", "xt", "bp"]
        buttons = container.findChildren(QToolButton)
        add_button = next(b for b in buttons if b.toolTip() == "Add")
        remove_button = next(b for b in buttons if b.toolTip() == "Remove selected")
        assert add_button.isEnabled()
        assert remove_button.isEnabled()


@pytest.mark.gui
class TestQuantitiesEditor:
    """QUANTITIES: the checkable-combo picker
    (``views/checkable_combo.py``) plus one
    :class:`~_pva.views.quantities_editor._QuantityCard` per checked
    quantity."""

    @pytest.fixture(autouse=True)
    def _release_focus(self, qapp):
        """Leave no text widget holding keyboard focus: the Edit menu's
        Undo/Redo is a no-op while one does, which would break whichever
        test runs next."""
        yield
        from PySide6.QtCore import QCoreApplication, QEvent
        from PySide6.QtWidgets import QApplication

        focus = QApplication.focusWidget()
        if focus is not None:
            focus.clearFocus()
            focus.window().hide()
            focus.window().deleteLater()
        qapp.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    @staticmethod
    def _fields() -> tuple[Parameter, ...]:
        return (
            Parameter("quantity", ParamKind.CHOICE, "", choices=("", "br", "bt")),
            Parameter("unit", ParamKind.STR, ""),
        )

    def _param(
        self, value: object = (), choices: tuple[str, ...] = ("br", "bt", "bp")
    ) -> Parameter:
        return Parameter(
            "quantities",
            ParamKind.QUANTITIES,
            value,
            choices=list(choices),
            fields=self._fields(),
            label="Quantities",
        )

    def test_checking_a_name_commits_a_blank_entry(self, qapp) -> None:
        from PySide6.QtCore import Qt

        from _pva.views.checkable_combo import CheckableComboBox

        node, model, row = _row(self._param())
        container, _updater = make_editor(row, model, on_error=lambda *_a: None)
        combo = container.findChild(CheckableComboBox)
        combo.showPopup()
        popup_list = combo._popup.list_widget
        item = next(
            popup_list.item(i)
            for i in range(popup_list.count())
            if popup_list.item(i).data(Qt.ItemDataRole.UserRole) == "br"
        )
        item.setCheckState(Qt.CheckState.Checked)
        assert node.params["quantities"].value == (
            {"name": "br", "quantity": "", "unit": ""},
        )

    def test_unchecking_a_name_removes_the_entry(self, qapp) -> None:
        from PySide6.QtCore import Qt

        from _pva.views.checkable_combo import CheckableComboBox

        node, model, row = _row(
            self._param(value=[{"name": "br"}, {"name": "bt"}])
        )
        container, _updater = make_editor(row, model, on_error=lambda *_a: None)
        combo = container.findChild(CheckableComboBox)
        combo.showPopup()
        popup_list = combo._popup.list_widget
        item = next(
            popup_list.item(i)
            for i in range(popup_list.count())
            if popup_list.item(i).data(Qt.ItemDataRole.UserRole) == "br"
        )
        item.setCheckState(Qt.CheckState.Unchecked)
        assert node.params["quantities"].value == (
            {"name": "bt", "quantity": "", "unit": ""},
        )

    def test_card_choice_field_commits_the_updated_entry(self, qapp) -> None:
        from PySide6.QtWidgets import QComboBox

        from _pva.views.quantities_editor import _QuantityCard

        node, model, row = _row(self._param(value=[{"name": "br"}]))
        container, _updater = make_editor(row, model, on_error=lambda *_a: None)
        card = container.findChild(_QuantityCard)
        field_combo = card.findChild(QComboBox)
        target = field_combo.findData("bt")
        assert target >= 0
        field_combo.setCurrentIndex(target)
        assert node.params["quantities"].value == (
            {"name": "br", "quantity": "bt", "unit": ""},
        )

    def test_card_str_field_commits_the_updated_entry(self, qapp) -> None:
        from _pva.views.quantities_editor import _QuantityCard

        node, model, row = _row(self._param(value=[{"name": "br"}]))
        container, _updater = make_editor(row, model, on_error=lambda *_a: None)
        card = container.findChild(_QuantityCard)
        field_edit = card.findChild(QLineEdit)
        field_edit.setText("G")
        field_edit.editingFinished.emit()
        assert node.params["quantities"].value == (
            {"name": "br", "quantity": "", "unit": "G"},
        )

    def test_update_refreshes_popup_and_keeps_not_found_entry_checked(
        self, qapp
    ) -> None:
        from _pva.views.checkable_combo import CheckableComboBox
        from _pva.views.quantities_editor import _QuantityCard

        node, model, row = _row(
            self._param(value=[{"name": "zz"}], choices=("br",))
        )
        container, updater = make_editor(row, model, on_error=lambda *_a: None)
        combo = container.findChild(CheckableComboBox)
        assert combo._names == ["br", "zz"]
        assert combo.checked == ("zz",)
        texts = [
            combo._popup.list_widget.item(i).text()
            for i in range(combo._popup.list_widget.count())
        ]
        assert "zz (not found)" in texts
        assert len(container.findChildren(_QuantityCard)) == 1

        node.params["quantities"].narrow_choices(("br", "bt"))
        updater(model.row("quantities"))
        assert combo._names == ["br", "bt", "zz"]
        assert combo.checked == ("zz",)
        assert len(container.findChildren(_QuantityCard)) == 1

    @staticmethod
    def _derived_row(param, derived):
        from dataclasses import replace

        return replace(
            ParameterSetModel(ParameterSet((param,))).row(param.name), derived=derived
        )

    def test_card_fields_show_derived_placeholders(self, qapp) -> None:
        from PySide6.QtWidgets import QComboBox

        from _pva.views.quantities_editor import _QuantityCard

        node, model, row = _row(self._param(value=[{"name": "br"}]))
        row = self._derived_row(
            node.params["quantities"],
            ({"name": "br", "quantity": "br", "unit": "MAS_b"},),
        )
        container, _updater = make_editor(row, model, on_error=lambda *_a: None)
        card = container.findChild(_QuantityCard)
        field_combo = card.findChild(QComboBox)
        assert field_combo.currentIndex() == -1
        assert field_combo.placeholderText() == "br"
        assert card.findChild(QLineEdit).placeholderText() == "MAS_b"

    def test_typed_card_value_hides_placeholder(self, qapp) -> None:
        from _pva.views.quantities_editor import _QuantityCard

        node, model, row = _row(self._param(value=[{"name": "br", "unit": "G"}]))
        row = self._derived_row(
            node.params["quantities"], ({"name": "br", "unit": "MAS_b"},)
        )
        container, _updater = make_editor(row, model, on_error=lambda *_a: None)
        card = container.findChild(_QuantityCard)
        assert card.findChild(QLineEdit).placeholderText() == ""

    def test_updater_rebuilds_cards_when_derived_arrives(self, qapp) -> None:
        from _pva.views.quantities_editor import _QuantityCard

        node, model, row = _row(self._param(value=[{"name": "br"}]))
        container, updater = make_editor(row, model, on_error=lambda *_a: None)
        card = container.findChild(_QuantityCard)
        assert card.findChild(QLineEdit).placeholderText() == ""
        updater(
            self._derived_row(
                node.params["quantities"], ({"name": "br", "unit": "MAS_b"},)
            )
        )
        card = container.findChild(_QuantityCard)
        assert card.findChild(QLineEdit).placeholderText() == "MAS_b"

    def test_blank_item_still_resets_the_choice_field(self, qapp) -> None:
        from PySide6.QtWidgets import QComboBox

        from _pva.views.quantities_editor import _QuantityCard

        node, model, row = _row(
            self._param(value=[{"name": "br", "quantity": "bt"}])
        )
        row = self._derived_row(
            node.params["quantities"], ({"name": "br", "quantity": "br"},)
        )
        container, _updater = make_editor(row, model, on_error=lambda *_a: None)
        card = container.findChild(_QuantityCard)
        field_combo = card.findChild(QComboBox)
        field_combo.setCurrentIndex(field_combo.findData(""))
        assert node.params["quantities"].value == (
            {"name": "br", "quantity": "", "unit": ""},
        )
        assert field_combo.currentIndex() == -1

    def test_popup_filter_hides_non_matching_rows(self, qapp) -> None:
        from _pva.views.checkable_combo import CheckableComboBox

        node, model, row = _row(self._param())
        container, _updater = make_editor(row, model, on_error=lambda *_a: None)
        combo = container.findChild(CheckableComboBox)
        combo.showPopup()
        combo._popup.filter_edit.setText("br")
        hidden = {
            combo._popup.list_widget.item(i).text(): combo._popup.list_widget.item(
                i
            ).isHidden()
            for i in range(combo._popup.list_widget.count())
        }
        assert hidden == {"br": False, "bt": True, "bp": True}

    # -- long-lived cards (in-place refresh) --------------------------------

    def _wired(self, value=()):
        """An editor whose updater is driven by the model's own
        ``parameterChanged`` -- the parameter pane's wiring, where every
        commit round-trips straight back into ``update``."""
        node, model, row = _row(self._param(value=list(value)))
        container, updater = make_editor(row, model, on_error=lambda *_a: None)
        model.subscribe()
        model.parameterChanged.connect(lambda n: updater(model.row(n)))
        return node, model, container

    def test_checking_a_name_keeps_the_popup_open_in_the_pane(self, qapp) -> None:
        """The user's report: picking a quantity closed the list.  The
        commit's own refresh must leave the popup (and its items) alone."""
        from PySide6.QtCore import Qt

        from _pva.views.checkable_combo import CheckableComboBox
        from _pva.views.panes import ParameterPane

        node = _Stub(self._param())
        model = ParameterSetModel(node.params, node.visible_params, node.port_groups)
        model.subscribe()
        pane = ParameterPane()
        pane.show()
        pane.show_node(node.id, node.title, model)
        qapp.processEvents()
        combo = pane._content.findChild(CheckableComboBox)
        combo.showPopup()
        qapp.processEvents()
        popup_list = combo._popup.list_widget
        first = popup_list.item(0)
        first.setCheckState(Qt.CheckState.Checked)
        qapp.processEvents()
        assert combo._popup.isVisible()
        assert popup_list.item(0) is first  # rows rewritten in place, not cleared
        assert first.checkState() == Qt.CheckState.Checked
        assert node.params["quantities"].value[0]["name"] == "br"
        combo._popup.hide()
        pane.hide()
        qapp.processEvents()

    def test_str_field_commit_keeps_the_same_widgets(self, qapp) -> None:
        from _pva.views.quantities_editor import _QuantityCard

        node, _model, container = self._wired([{"name": "br"}])
        card = container.findChild(_QuantityCard)
        edit = card.findChild(QLineEdit)
        edit.setText("G")
        edit.editingFinished.emit()
        assert node.params["quantities"].value == (
            {"name": "br", "quantity": "", "unit": "G"},
        )
        assert container.findChildren(_QuantityCard) == [card]
        assert card.findChild(QLineEdit) is edit
        assert edit.text() == "G"

    def test_choice_field_commit_keeps_the_same_widgets(self, qapp) -> None:
        from PySide6.QtWidgets import QComboBox

        from _pva.views.quantities_editor import _QuantityCard

        node, _model, container = self._wired([{"name": "br"}])
        card = container.findChild(_QuantityCard)
        field_combo = card.findChild(QComboBox)
        field_combo.setCurrentIndex(field_combo.findData("bt"))
        assert node.params["quantities"].value[0]["quantity"] == "bt"
        assert container.findChildren(_QuantityCard) == [card]
        assert card.findChild(QComboBox) is field_combo
        assert field_combo.currentData() == "bt"

    def test_unchecking_keeps_the_other_card(self, qapp) -> None:
        from PySide6.QtCore import Qt

        from _pva.views.checkable_combo import CheckableComboBox
        from _pva.views.quantities_editor import _QuantityCard

        node, _model, container = self._wired([{"name": "br"}, {"name": "bt"}])
        cards = container.findChildren(_QuantityCard)
        by_title = {c.findChild(QLabel).text(): c for c in cards}
        combo = container.findChild(CheckableComboBox)
        popup_list = combo._popup.list_widget
        item = next(
            popup_list.item(i)
            for i in range(popup_list.count())
            if popup_list.item(i).data(Qt.ItemDataRole.UserRole) == "br"
        )
        item.setCheckState(Qt.CheckState.Unchecked)
        qapp.processEvents()
        live = [c for c in container.findChildren(_QuantityCard) if not c.isHidden()]
        assert live == [by_title["bt"]]
        assert node.params["quantities"].value == (
            {"name": "bt", "quantity": "", "unit": ""},
        )

    def test_derived_arrives_without_replacing_the_card(self, qapp) -> None:
        from PySide6.QtWidgets import QComboBox

        from _pva.views.quantities_editor import _QuantityCard

        node, model, row = _row(self._param(value=[{"name": "br"}]))
        container, updater = make_editor(row, model, on_error=lambda *_a: None)
        card = container.findChild(_QuantityCard)
        edit = card.findChild(QLineEdit)
        field_combo = card.findChild(QComboBox)
        updater(
            self._derived_row(
                node.params["quantities"],
                ({"name": "br", "quantity": "br", "unit": "MAS_b"},),
            )
        )
        assert container.findChildren(_QuantityCard) == [card]
        assert card.findChild(QLineEdit) is edit
        assert edit.placeholderText() == "MAS_b"
        assert field_combo.currentIndex() == -1
        assert field_combo.placeholderText() == "br"

    def test_refresh_never_clobbers_text_being_typed(self, qapp) -> None:
        from dataclasses import replace

        from _pva.views.quantities_editor import _QuantityCard

        node, model, row = _row(self._param(value=[{"name": "br"}]))
        container, updater = make_editor(row, model, on_error=lambda *_a: None)
        container.show()
        qapp.processEvents()
        edit = container.findChild(_QuantityCard).findChild(QLineEdit)
        edit.setFocus()
        qapp.processEvents()
        edit.insert("G")  # a user keystroke: sets the modified flag
        assert edit.isModified()
        updater(replace(model.row("quantities"), value=({"name": "br", "unit": ""},)))
        assert edit.text() == "G"
        container.hide()
        qapp.processEvents()


@pytest.mark.gui
class TestFixedQuantitiesEditor:
    """The ``editor="fixed"`` QUANTITIES variant: one always-present
    entry per choice, no picker."""

    @staticmethod
    def _param(
        choices: tuple[str, ...] = ("r", "t"),
        fields: tuple[Parameter, ...] | None = None,
    ) -> Parameter:
        param = Parameter(
            "scales",
            ParamKind.QUANTITIES,
            (),
            choices=list(choices),
            editor="fixed",
            fields=fields or (Parameter("dataset", ParamKind.STR, "", label="Dataset"),),
            label="Scales",
        )
        if fields is None:
            param.set_derived([{"name": c, "dataset": f"dim-{c}"} for c in choices])
        return param

    def test_every_choice_gets_a_line_and_no_picker(self, qapp) -> None:
        from _pva.views.checkable_combo import CheckableComboBox
        from _pva.views.quantities_editor import _QuantityCard

        _node, model, row = _row(self._param())
        container, _updater = make_editor(row, model, on_error=lambda *_a: None)
        assert container.findChild(CheckableComboBox) is None
        assert container.findChild(_QuantityCard) is None
        assert len(container.findChildren(QLineEdit)) == 2
        assert sorted(w.text() for w in container.findChildren(QLabel)) == ["r", "t"]

    def test_edit_commits_the_full_tuple(self, qapp) -> None:
        node, model, row = _row(self._param())
        container, _updater = make_editor(row, model, on_error=lambda *_a: None)
        first = container.findChildren(QLineEdit)[0]
        first.setText("R")
        first.editingFinished.emit()
        assert node.params["scales"].value == (
            {"name": "r", "dataset": "R"},
            {"name": "t", "dataset": ""},
        )

    def test_placeholder_shows_the_derived_hint_while_blank(self, qapp) -> None:
        _node, model, row = _row(self._param())
        container, _updater = make_editor(row, model, on_error=lambda *_a: None)
        edits = container.findChildren(QLineEdit)
        assert [e.placeholderText() for e in edits] == ["dim-r", "dim-t"]

    def test_existing_value_fills_the_matching_line(self, qapp) -> None:
        param = self._param()
        param.set([{"name": "t", "dataset": "T"}])
        _node, model, row = _row(param)
        container, _updater = make_editor(row, model, on_error=lambda *_a: None)
        edits = container.findChildren(QLineEdit)
        assert [e.text() for e in edits] == ["", "T"]

    def test_empty_choices_show_the_muted_note(self, qapp) -> None:
        _node, model, row = _row(self._param(choices=()))
        container, _updater = make_editor(row, model, on_error=lambda *_a: None)
        labels = container.findChildren(QLabel)
        assert len(labels) == 1
        assert "Connect an input" in labels[0].text()
        assert not container.findChildren(QLineEdit)

    def test_choice_change_rebuilds_the_rows(self, qapp) -> None:
        from dataclasses import replace

        _node, model, row = _row(self._param(choices=()))
        container, updater = make_editor(row, model, on_error=lambda *_a: None)
        updater(replace(row, choices=("a", "b", "c")))
        assert len(container.findChildren(QLineEdit)) == 3
        updater(replace(row, choices=("a",)))
        qapp.processEvents()
        visible = [w for w in container.findChildren(QLineEdit) if w.isVisibleTo(container)]
        assert len(visible) == 1

    def test_multi_field_rows_keep_the_card(self, qapp) -> None:
        from _pva.views.quantities_editor import _QuantityCard

        fields = (
            Parameter("prefix", ParamKind.STR, "", label="File Prefix"),
            Parameter("suffix", ParamKind.STR, "", label="File Suffix"),
        )
        node, model, row = _row(self._param(choices=("a", "b"), fields=fields))
        container, _updater = make_editor(row, model, on_error=lambda *_a: None)
        assert len(container.findChildren(_QuantityCard)) == 2
        edits = container.findChildren(QLineEdit)
        assert len(edits) == 4
        edits[1].setText("_x")
        edits[1].editingFinished.emit()
        assert node.params["scales"].value == (
            {"name": "a", "prefix": "", "suffix": "_x"},
            {"name": "b", "prefix": "", "suffix": ""},
        )

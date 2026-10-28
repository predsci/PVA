"""Tests for ``views/colormap_dialog.py`` (pyvista-free, offscreen)."""

from __future__ import annotations

import pytest
import shiboken6
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor

from _pva.base.custom_colormaps import (
    CustomColormap,
    CustomColormaps,
    clear_overlay,
    flip_stops,
    register_overlay,
    stops_from_colormap,
)
from _pva.views.colormap_dialog import ColormapDialog


def _cm(name: str, color: str = "#ffffff", interp: str = "linear") -> CustomColormap:
    return CustomColormap(name, ((0.0, "#000000"), (1.0, color)), interp)


@pytest.fixture
def store() -> CustomColormaps:
    return CustomColormaps([_cm("A"), _cm("B", "#ff0000", "step")], autosave=False)


@pytest.fixture
def dialog(offscreen_qapp, store):
    dlg = ColormapDialog(store, None)
    yield dlg
    dlg.close()
    shiboken6.delete(dlg)


def _choose_base(dialog: ColormapDialog, name: str) -> None:
    index = dialog._base.findData(name, Qt.ItemDataRole.UserRole)
    assert index >= 0
    dialog._base.setCurrentIndex(index)


class TestDialog:
    def test_lists_the_store_and_follows_it(self, dialog, store) -> None:
        assert [dialog._list.item(i).text() for i in range(dialog._list.count())] == [
            "A",
            "B",
        ]
        store.add(_cm("C"))
        assert dialog._list.count() == 3

    def test_default_name_is_blank(self, dialog) -> None:
        assert dialog.name() == ""

    def test_current_value_is_loaded(self, offscreen_qapp, store) -> None:
        dlg = ColormapDialog(store, "@B")
        assert dlg.name() == "B"
        assert dlg.strip().interp() == "step"
        assert dlg.strip().stops() == ((0.0, "#000000"), (1.0, "#ff0000"))
        dlg.close()
        shiboken6.delete(dlg)

    def test_current_value_from_the_session_overlay(self, offscreen_qapp, store) -> None:
        register_overlay([_cm("Embedded", "#00ff00")])
        dlg = ColormapDialog(store, "@Embedded")
        assert dlg.name() == "Embedded"
        assert dlg.strip().stops()[-1] == (1.0, "#00ff00")
        dlg.close()
        shiboken6.delete(dlg)
        clear_overlay()

    def test_selecting_a_row_loads_it(self, dialog) -> None:
        dialog._list.setCurrentRow(1)
        assert dialog.name() == "B"
        assert dialog._interp.currentText() == "step"

    def test_save_adds_then_overwrites_after_confirming(self, dialog, store, monkeypatch) -> None:
        dialog._name.setText("Mine")
        dialog.strip().add_stop(0.5, "#123456")
        assert dialog.save()
        assert store.get("Mine").stops[1] == (0.5, "#123456")
        dialog.strip().set_color(1, "#654321")
        asked: list[str] = []
        monkeypatch.setattr(dialog, "confirm_overwrite", lambda name: asked.append(name) or True)
        assert dialog.save()
        assert asked == ["Mine"]
        assert store.get("Mine").stops[1] == (0.5, "#654321")
        assert store.names().count("Mine") == 1

    def test_declined_overwrite_keeps_the_saved_colormap(self, dialog, store, monkeypatch) -> None:
        dialog._list.setCurrentRow(0)
        assert dialog.name() == "A"
        dialog.strip().set_color(1, "#00ff00")
        monkeypatch.setattr(dialog, "confirm_overwrite", lambda name: False)
        assert not dialog.save()
        assert store.get("A").stops == _cm("A").stops
        assert dialog._error.isHidden()

    def test_unchanged_resave_does_not_ask(self, dialog, store, monkeypatch) -> None:
        dialog._list.setCurrentRow(0)
        monkeypatch.setattr(dialog, "confirm_overwrite", lambda name: pytest.fail("asked"))
        assert dialog.save()
        assert store.get("A") == _cm("A")

    def test_blank_name_prompts_and_saves_under_the_answer(self, dialog, store, monkeypatch) -> None:
        monkeypatch.setattr(dialog, "ask_name", lambda: " Named ")
        assert dialog.save()
        assert dialog.name() == "Named"
        assert "Named" in store

    def test_cancelled_name_prompt_saves_nothing(self, dialog, store, monkeypatch) -> None:
        dialog._name.setText("  ")
        monkeypatch.setattr(dialog, "ask_name", lambda: None)
        assert not dialog.save()
        assert not dialog._error.isHidden()
        assert len(store) == 2
        monkeypatch.setattr(dialog, "ask_name", lambda: "   ")
        assert not dialog.save()
        assert len(store) == 2

    def test_save_refuses_a_colon_in_the_name(self, dialog, store) -> None:
        dialog._name.setText("a:b")
        assert not dialog.save()
        assert not dialog._error.isHidden()
        assert len(store) == 2

    def test_save_as_refuses_a_taken_name_and_adds_a_new_one(self, dialog, store) -> None:
        assert not dialog.save_as("A")
        assert "already exists" in dialog._error.text()
        assert dialog.save_as("Fresh")
        assert "Fresh" in store and dialog.name() == "Fresh"

    def test_interp_combo_drives_the_strip(self, dialog) -> None:
        dialog._interp.setCurrentText("perceptual")
        assert dialog.strip().interp() == "perceptual"

    def test_delete_removes_from_the_store(self, dialog, store) -> None:
        dialog._list.setCurrentRow(0)
        assert dialog.delete()
        assert store.names() == ["B"]
        assert not dialog.delete()
        assert "is not a saved colormap" in dialog._error.text()

    def test_use_saves_and_returns_the_at_name(self, dialog, store) -> None:
        dialog._name.setText("Chosen")
        dialog.strip().set_stops([(0.0, "#ffffff"), (1.0, "#000000")])
        assert dialog.use()
        assert dialog.result_value() == "@Chosen"
        assert store.get("Chosen").stops == ((0.0, "#ffffff"), (1.0, "#000000"))

    def test_use_prompts_for_a_blank_name(self, dialog, store, monkeypatch) -> None:
        monkeypatch.setattr(dialog, "ask_name", lambda: "Picked")
        assert dialog.use()
        assert dialog.result_value() == "@Picked"
        assert "Picked" in store

    def test_use_on_an_edited_saved_colormap_asks_first(self, dialog, store, monkeypatch) -> None:
        dialog._list.setCurrentRow(1)
        dialog.strip().set_color(1, "#0000ff")
        monkeypatch.setattr(dialog, "confirm_overwrite", lambda name: False)
        assert not dialog.use()
        assert dialog.result_value() is None
        assert store.get("B").stops == _cm("B", "#ff0000", "step").stops
        monkeypatch.setattr(dialog, "confirm_overwrite", lambda name: True)
        assert dialog.use()
        assert dialog.result_value() == "@B"
        assert store.get("B").stops[1] == (1.0, "#0000ff")

    def test_cancel_returns_nothing(self, dialog) -> None:
        dialog._cancel_button.click()
        assert dialog.result_value() is None

    def test_unsubscribes_when_finished(self, dialog, store) -> None:
        dialog.reject()
        store.add(_cm("Late"))
        assert dialog._list.count() == 2

    def test_is_a_top_level_window(self, dialog) -> None:
        assert dialog.windowFlags() & Qt.WindowType.Window


class TestBaseRow:
    def test_combo_and_spin_defaults(self, dialog) -> None:
        assert dialog._base.currentIndex() == -1
        assert dialog._base_count.value() == 9
        assert (dialog._base_count.minimum(), dialog._base_count.maximum()) == (2, 64)

    def test_apply_sets_stops_and_linear(self, dialog) -> None:
        dialog._interp.setCurrentText("step")
        dialog.apply_base("viridis", 5)
        assert dialog.strip().stops() == stops_from_colormap("viridis", 5)
        assert dialog.strip().interp() == "linear"
        assert dialog._interp.currentText() == "linear"

    def test_combo_applies_and_spin_reapplies(self, dialog) -> None:
        _choose_base(dialog, "viridis")
        assert len(dialog.strip().stops()) == 9
        dialog._base_count.setValue(5)
        assert dialog.strip().stops() == stops_from_colormap("viridis", 5)

    def test_spin_does_nothing_without_a_base(self, dialog) -> None:
        dialog._base_count.setValue(7)
        assert len(dialog.strip().stops()) == 2

    def test_loading_a_row_clears_the_base(self, dialog) -> None:
        _choose_base(dialog, "plasma")
        dialog._list.setCurrentRow(0)
        assert dialog._base.currentIndex() == -1
        dialog._base_count.setValue(4)
        assert dialog.strip().stops() == ((0.0, "#000000"), (1.0, "#ffffff"))


class TestFlip:
    def test_flip_mirrors_the_gradient(self, dialog) -> None:
        dialog.apply_base("viridis", 5)
        before = dialog.strip().stops()
        dialog.flip()
        assert dialog.strip().stops() == flip_stops(before, "linear")

    def test_flip_clears_the_base_and_makes_the_spin_inert(self, dialog) -> None:
        _choose_base(dialog, "viridis")
        dialog.flip()
        assert dialog._base.currentIndex() == -1
        flipped = dialog.strip().stops()
        dialog._base_count.setValue(4)
        assert dialog.strip().stops() == flipped

    def test_blank_base_survives_losing_focus_after_a_flip(self, dialog) -> None:
        """Opening the Based-on popup moves focus off its line edit; the
        editing-finished signal that fires then must not pick a map into
        the blank field and overwrite the flipped gradient."""
        _choose_base(dialog, "viridis")
        dialog.flip()
        flipped = dialog.strip().stops()
        dialog._base.lineEdit().editingFinished.emit()
        assert dialog._base.currentIndex() == -1
        assert dialog._base.lineEdit().text() == ""
        assert dialog.strip().stops() == flipped

    def test_blank_base_survives_losing_focus_at_open(self, offscreen_qapp, store) -> None:
        dlg = ColormapDialog(store, "@B")
        loaded = dlg.strip().stops()
        dlg._base.lineEdit().editingFinished.emit()
        assert dlg._base.currentIndex() == -1
        assert dlg.strip().stops() == loaded
        dlg.close()
        shiboken6.delete(dlg)

    def test_button_runs_the_flip(self, dialog) -> None:
        dialog.strip().set_stops([(0.0, "#ff0000"), (1.0, "#0000ff")])
        dialog._flip_button.click()
        assert dialog.strip().stops() == ((0.0, "#0000ff"), (1.0, "#ff0000"))
        assert dialog._flip_button.autoRaise() and dialog._flip_button.toolTip()


class TestStopRow:
    def _three(self, dialog) -> None:
        dialog.strip().set_stops([(0.0, "#000000"), (0.4, "#ff0000"), (1.0, "#ffffff")])

    def test_disabled_with_nothing_selected(self, dialog) -> None:
        assert not dialog._position.isEnabled()
        assert not dialog._swatch.isEnabled()
        assert not dialog._hex.isEnabled()

    def test_position_spin_disabled_on_an_endpoint(self, dialog) -> None:
        self._three(dialog)
        dialog.strip().set_selected(0)
        assert not dialog._position.isEnabled()
        assert dialog._swatch.isEnabled() and dialog._hex.isEnabled()
        assert dialog._hex.text() == "#000000"

    def test_row_follows_the_selected_interior_stop(self, dialog) -> None:
        self._three(dialog)
        dialog.strip().set_selected(1)
        assert dialog._position.isEnabled()
        assert dialog._position.value() == pytest.approx(0.4)
        assert dialog._hex.text() == "#ff0000"

    def test_spin_moves_an_interior_stop(self, dialog) -> None:
        self._three(dialog)
        dialog.strip().set_selected(1)
        dialog._position.setValue(0.7)
        assert dialog.strip().stops()[1][0] == pytest.approx(0.7)

    def test_dragging_updates_the_spin(self, dialog) -> None:
        self._three(dialog)
        dialog.strip().set_selected(1)
        dialog.strip().move_stop(1, 0.55)
        assert dialog._position.value() == pytest.approx(0.55)

    def test_hex_sets_the_color(self, dialog) -> None:
        self._three(dialog)
        dialog.strip().set_selected(1)
        dialog._hex.setText("#00FF00")
        dialog._hex.editingFinished.emit()
        assert dialog.strip().stops()[1][1] == "#00ff00"
        assert dialog._error.isHidden()

    def test_invalid_hex_shows_an_error_and_changes_nothing(self, dialog) -> None:
        self._three(dialog)
        dialog.strip().set_selected(1)
        dialog._hex.setText("nope")
        dialog._hex.editingFinished.emit()
        assert dialog.strip().stops()[1][1] == "#ff0000"
        assert not dialog._error.isHidden()

    def test_swatch_goes_through_the_color_seam(self, dialog, monkeypatch) -> None:
        self._three(dialog)
        seen: list[str] = []

        def fake(initial: QColor) -> QColor:
            seen.append(initial.name())
            return QColor("#0000ff")

        monkeypatch.setattr(dialog, "choose_color", fake)
        dialog.strip().set_selected(1)
        dialog._swatch.click()
        assert seen == ["#ff0000"]
        assert dialog.strip().stops()[1][1] == "#0000ff"
        assert dialog._hex.text() == "#0000ff"

    def test_stop_activated_goes_through_the_color_seam(self, dialog, monkeypatch) -> None:
        self._three(dialog)
        monkeypatch.setattr(dialog, "choose_color", lambda initial: QColor("#00ffff"))
        dialog.strip().stopActivated.emit(2)
        assert dialog.strip().selected() == 2
        assert dialog.strip().stops()[2][1] == "#00ffff"

    def test_cancelled_picker_changes_nothing(self, dialog, monkeypatch) -> None:
        self._three(dialog)
        before = dialog.strip().stops()
        monkeypatch.setattr(dialog, "choose_color", lambda initial: None)
        dialog.strip().set_selected(1)
        dialog._swatch.click()
        dialog.strip().stopActivated.emit(1)
        assert dialog.strip().stops() == before

"""Tests for ``views/opacity_dialog.py`` (pyvista-free, offscreen)."""

from __future__ import annotations

import pytest
import shiboken6
from PySide6.QtCore import Qt

from _pva.base.opacity_functions import (
    flip_horizontal,
    OpacityFunction,
    OpacityFunctions,
    clear_overlay,
    register_overlay,
)
from _pva.base.opacity_shapes import shape_names
from _pva.views.opacity_dialog import OpacityFunctionDialog


def _fn(name: str, y: float = 1.0, interp: str = "linear") -> OpacityFunction:
    return OpacityFunction(name, ((0.0, 0.0), (1.0, y)), interp)


@pytest.fixture
def store() -> OpacityFunctions:
    return OpacityFunctions([_fn("A"), _fn("B", 0.5, "step")], autosave=False)


@pytest.fixture
def dialog(offscreen_qapp, store):
    dlg = OpacityFunctionDialog(store, None)
    yield dlg
    dlg.close()
    shiboken6.delete(dlg)


class TestDialog:
    def test_lists_the_store_and_follows_it(self, dialog, store) -> None:
        assert [dialog._list.item(i).text() for i in range(dialog._list.count())] == [
            "A",
            "B",
        ]
        store.add(_fn("C"))
        assert dialog._list.count() == 3

    def test_default_name_is_unique(self, dialog) -> None:
        assert dialog.name() == "Opacity 1"

    def test_current_value_is_loaded(self, offscreen_qapp, store) -> None:
        dlg = OpacityFunctionDialog(store, "@B")
        assert dlg.name() == "B"
        assert dlg.curve().interp() == "step"
        assert dlg.curve().points() == ((0.0, 0.0), (1.0, 0.5))
        dlg.close()
        shiboken6.delete(dlg)

    def test_current_value_from_the_session_overlay(
        self, offscreen_qapp, store
    ) -> None:
        register_overlay([_fn("Embedded", 0.3)])
        dlg = OpacityFunctionDialog(store, "@Embedded")
        assert dlg.name() == "Embedded"
        assert dlg.curve().points()[-1] == (1.0, 0.3)
        dlg.close()
        shiboken6.delete(dlg)
        clear_overlay()

    def test_selecting_a_row_loads_it(self, dialog) -> None:
        dialog._list.setCurrentRow(1)
        assert dialog.name() == "B"
        assert dialog._interp.currentText() == "step"

    def test_save_adds_then_overwrites(self, dialog, store) -> None:
        dialog._name.setText("Mine")
        dialog.curve().add_point(0.5, 0.9)
        assert dialog.save()
        assert store.get("Mine").points[1] == (0.5, 0.9)
        dialog.curve().move_point(1, 0.5, 0.2)
        assert dialog.save()
        assert store.get("Mine").points[1] == (0.5, 0.2)
        assert store.names().count("Mine") == 1

    def test_save_refuses_a_blank_name(self, dialog, store) -> None:
        dialog._name.setText("  ")
        assert not dialog.save()
        assert not dialog._error.isHidden()
        assert len(store) == 2

    def test_save_as_refuses_a_taken_name_and_adds_a_new_one(
        self, dialog, store
    ) -> None:
        assert not dialog.save_as("A")
        assert dialog.save_as("Fresh")
        assert "Fresh" in store and dialog.name() == "Fresh"

    def test_interp_combo_drives_the_curve(self, dialog) -> None:
        dialog._interp.setCurrentText("smooth")
        assert dialog.curve().interp() == "smooth"

    def test_delete_removes_from_the_store(self, dialog, store) -> None:
        dialog._list.setCurrentRow(0)
        assert dialog.delete()
        assert store.names() == ["B"]
        assert not dialog.delete()

    def test_use_saves_and_returns_the_at_name(self, dialog, store) -> None:
        dialog._name.setText("Chosen")
        dialog.curve().set_points([(0.0, 1.0), (1.0, 0.0)])
        assert dialog.use()
        assert dialog.result_value() == "@Chosen"
        assert store.get("Chosen").points == ((0.0, 1.0), (1.0, 0.0))

    def test_cancel_returns_nothing(self, dialog) -> None:
        dialog._cancel_button.click()
        assert dialog.result_value() is None

    def test_unsubscribes_when_finished(self, dialog, store) -> None:
        dialog.reject()
        store.add(_fn("Late"))
        assert dialog._list.count() == 2

    def test_is_a_top_level_window(self, dialog) -> None:
        from PySide6.QtCore import Qt

        assert dialog.windowFlags() & Qt.WindowType.Window


class TestShapeRow:
    def test_combo_and_spin_defaults(self, dialog) -> None:
        items = [dialog._shape.itemText(i) for i in range(dialog._shape.count())]
        assert items == ["—", *shape_names()]
        assert dialog._shape_count.value() == 17
        assert (dialog._shape_count.minimum(), dialog._shape_count.maximum()) == (2, 256)

    def test_apply_shape_sets_points_and_interp(self, dialog) -> None:
        dialog.apply_shape("gaussian", 9)
        assert len(dialog.curve().points()) == 9
        assert dialog.curve().interp() == "smooth"
        assert dialog._interp.currentText() == "smooth"
        dialog.apply_shape("step", 5)
        assert dialog.curve().interp() == "step"
        assert dialog._interp.currentText() == "step"

    def test_combo_applies_and_spin_reapplies(self, dialog) -> None:
        index = dialog._shape.findText("gaussian")
        dialog._shape.setCurrentIndex(index)
        dialog._shape.activated.emit(index)
        assert len(dialog.curve().points()) == 17
        dialog._shape_count.setValue(7)
        assert len(dialog.curve().points()) == 7

    def test_spin_does_nothing_without_a_shape(self, dialog) -> None:
        dialog._shape_count.setValue(7)
        assert len(dialog.curve().points()) == 2

    def test_loading_a_row_resets_the_combo(self, dialog) -> None:
        index = dialog._shape.findText("sigmoid")
        dialog._shape.setCurrentIndex(index)
        dialog._shape.activated.emit(index)
        dialog._list.setCurrentRow(0)
        assert dialog._shape.currentIndex() == 0

    def test_shape_seeded_curve_round_trips(self, dialog, store) -> None:
        dialog.apply_shape("sigmoid", 11)
        expected = dialog.current_function()
        assert dialog.save()
        assert store.get(dialog.name()) == expected


class TestFlipButtons:
    def _seed(self, dialog, name: str, count: int = 9) -> None:
        index = dialog._shape.findText(name)
        dialog._shape.setCurrentIndex(index)
        dialog.apply_shape(name, count)

    def test_buttons_follow_the_points_spin(self, dialog) -> None:
        def find_row(layout):
            for i in range(layout.count()):
                item = layout.itemAt(i)
                if item.widget() is dialog._shape_count:
                    return layout
                if item.layout() is not None and (found := find_row(item.layout())):
                    return found
            return None

        row = find_row(dialog.layout())
        widgets = [
            row.itemAt(i).widget() for i in range(row.count()) if row.itemAt(i).widget()
        ]
        spin = widgets.index(dialog._shape_count)
        assert widgets[spin + 1 : spin + 3] == [
            dialog._flip_h_button,
            dialog._flip_v_button,
        ]
        for button in (dialog._flip_h_button, dialog._flip_v_button):
            assert button.autoRaise()
            assert button.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly
            assert button.toolTip()

    def test_flip_vertical_inverts_every_y(self, dialog) -> None:
        self._seed(dialog, "gaussian")
        before = dialog.curve().points()
        dialog.flip_vertical()
        after = dialog.curve().points()
        assert [x for x, _ in after] == [x for x, _ in before]
        assert [y for _, y in after] == pytest.approx([1 - y for _, y in before])

    def test_flip_horizontal_mirrors_x_and_reverses_y(self, dialog) -> None:
        self._seed(dialog, "exponential")
        before = dialog.curve().points()
        dialog.flip_horizontal()
        after = dialog.curve().points()
        assert [x for x, _ in after] == pytest.approx([1 - x for x, _ in reversed(before)])
        assert [y for _, y in after] == pytest.approx([y for _, y in reversed(before)])

    @pytest.mark.parametrize("which", ["flip_horizontal", "flip_vertical"])
    def test_flip_clears_the_shape_and_makes_the_spin_inert(self, dialog, which) -> None:
        self._seed(dialog, "gaussian")
        getattr(dialog, which)()
        assert dialog._shape.currentText() == "—"
        points = dialog.curve().points()
        dialog._shape_count.setValue(5)
        assert dialog.curve().points() == points

    def test_step_flip_keeps_interp_and_moves_the_high_side_left(self, dialog) -> None:
        self._seed(dialog, "step", 9)
        dialog.flip_horizontal()
        assert dialog.curve().interp() == "step"
        points = dialog.curve().points()
        assert points[0][1] == 1.0 and points[-1][1] == 0.0
        assert all(y == 1.0 for x, y in points if x < 0.5)

    def test_clicking_runs_the_flips(self, dialog) -> None:
        self._seed(dialog, "gaussian")
        before = dialog.curve().points()
        dialog._flip_v_button.click()
        inverted = dialog.curve().points()
        assert [y for _, y in inverted] == pytest.approx([1 - y for _, y in before])
        dialog._flip_h_button.click()
        expected = flip_horizontal(inverted, "smooth")
        flat = [v for point in dialog.curve().points() for v in point]
        assert flat == pytest.approx([v for point in expected for v in point])

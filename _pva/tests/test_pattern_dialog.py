"""Minimal tests for _pva/views/pattern_dialog.py: PatternEditorDialog
(pyvista-free -- uses the ungated ``offscreen_qapp`` fixture).
"""

from __future__ import annotations

from PySide6.QtWidgets import QDialogButtonBox

from _pva.views.pattern_dialog import PatternEditorDialog


class TestPatternEditorDialog:
    def test_initial_preview_matches_the_starting_pattern(self, offscreen_qapp) -> None:
        dialog = PatternEditorDialog("{var}{seq:03d}.h5", 7)
        assert dialog._preview.text() == "br007.h5"
        assert dialog.pattern() == "{var}{seq:03d}.h5"
        assert dialog._ok_button.isEnabled() is True

    def test_editing_a_field_updates_the_live_preview(self, offscreen_qapp) -> None:
        dialog = PatternEditorDialog("{var}{seq:03d}.h5", 7)
        dialog._prefix.setText("pre_")
        dialog._prefix.textChanged.emit(dialog._prefix.text())
        assert dialog._preview.text() == "pre_br007.h5"
        assert dialog.pattern() == "pre_{var}{seq:03d}.h5"

    def test_ok_button_disables_on_an_invalid_combination(self, offscreen_qapp) -> None:
        dialog = PatternEditorDialog("{var}{seq:03d}.h5", 7)
        dialog.show()  # isVisible() below needs a shown window chain
        # A zero-length prefix/separator/extension with an unpadded
        # seq is still a legal pattern; force an actually invalid one
        # by feeding `_refresh_preview` a pattern with no seq token at
        # all -- reachable only if a future field combination allowed
        # it, but the guard (and the button it disables) must hold.
        dialog._digits.setValue(0)
        dialog._separator.setText("")
        dialog._prefix.setText("")
        dialog._extension.setText("")
        dialog._refresh_preview()
        assert dialog._ok_button.isEnabled() is True  # still a valid pattern

        # Directly exercise the error path `_refresh_preview` guards.
        import _pva.views.pattern_dialog as pattern_dialog_mod

        def _raise(*_args, **_kwargs):
            from _pva.base.errors import ValidationError

            raise ValidationError("no seq token")

        original = pattern_dialog_mod.render_filename
        pattern_dialog_mod.render_filename = _raise
        try:
            dialog._refresh_preview()
        finally:
            pattern_dialog_mod.render_filename = original
        assert dialog._ok_button.isEnabled() is False
        assert dialog._preview.text() == ""
        assert dialog._error_label.isVisible() is True

    def test_button_box_has_ok_and_cancel(self, offscreen_qapp) -> None:
        dialog = PatternEditorDialog("{var}{seq:03d}.h5", 7)
        box = dialog.findChild(QDialogButtonBox)
        assert box is not None
        assert box.button(QDialogButtonBox.StandardButton.Ok) is not None
        assert box.button(QDialogButtonBox.StandardButton.Cancel) is not None

"""``PatternEditorDialog``: the directory-set filename pattern editor
(SCHEMA, "directory sets") -- structured fields over
:class:`~_pva.base.patterns.PatternSpec` (prefix / order / separator /
zero-padding digits / extension) instead of the raw pattern string,
with a live preview (:func:`~_pva.base.patterns.render_filename`
against a representative quantity name).

:func:`open_pattern_editor` is the seam ``views/editors.py``'s PATTERN
editor's "Edit…" button calls -- a plain function so a test can
monkeypatch it instead of driving the modal dialog loop.
"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QWidget,
)

from ..base.errors import ValidationError
from ..base.patterns import PatternSpec, compose_pattern, parse_pattern, render_filename
from .spinboxes import CompactSpinBox
from .style import apply_form_spacing

__all__ = ["PatternEditorDialog", "open_pattern_editor"]

#: The representative quantity name the live preview renders against
#: (SCHEMA's own canonical example -- a MAS radial field component).
_PREVIEW_QUANTITY = "br"

#: A blank/unparseable starting pattern's fallback spec (SCHEMA's own
#: default pattern, decomposed).
_FALLBACK_SPEC = PatternSpec(prefix="", order="var_seq", separator="", digits=3, extension=".h5")


class PatternEditorDialog(QDialog):
    """A modal dialog editing a directory-set filename pattern via its
    structured fields, with a live preview."""

    def __init__(self, pattern: str, seq: int, parent: QWidget | None = None) -> None:
        # Deferred: `.settings` imports from `.editors`, which imports
        # `open_pattern_editor` from this module -- a module-level
        # import here would cycle back before either module finishes
        # loading.
        from .settings import disable_auto_default

        super().__init__(parent)
        self.setWindowTitle("Edit Pattern")
        self._seq = seq
        try:
            spec = parse_pattern(pattern)
        except ValidationError:
            spec = _FALLBACK_SPEC

        form = QFormLayout(self)
        apply_form_spacing(form)

        self._prefix = QLineEdit(spec.prefix, self)
        form.addRow("Prefix", self._prefix)

        self._order = QComboBox(self)
        self._order.addItems(["Variable, then sequence", "Sequence, then variable"])
        self._order.setCurrentIndex(0 if spec.order == "var_seq" else 1)
        form.addRow("Order", self._order)

        self._separator = QLineEdit(spec.separator, self)
        form.addRow("Separator", self._separator)

        self._digits = CompactSpinBox(self)
        self._digits.setRange(0, 10)
        self._digits.setValue(spec.digits)
        form.addRow("Zero-padding digits (0 = none)", self._digits)

        self._extension = QLineEdit(spec.extension, self)
        form.addRow("Extension", self._extension)

        self._preview = QLabel(self)
        self._preview.setProperty("role", "derived")
        form.addRow("Preview", self._preview)

        self._error_label = QLabel("", self)
        self._error_label.setProperty("role", "error")
        self._error_label.setWordWrap(True)
        self._error_label.setVisible(False)
        form.addRow(self._error_label)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        self._ok_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

        self._prefix.textChanged.connect(self._refresh_preview)
        self._separator.textChanged.connect(self._refresh_preview)
        self._extension.textChanged.connect(self._refresh_preview)
        self._order.currentIndexChanged.connect(self._refresh_preview)
        self._digits.valueChanged.connect(self._refresh_preview)

        disable_auto_default(self)
        self._refresh_preview()

    def _current_spec(self) -> PatternSpec:
        return PatternSpec(
            prefix=self._prefix.text(),
            order="var_seq" if self._order.currentIndex() == 0 else "seq_var",
            separator=self._separator.text(),
            digits=self._digits.value(),
            extension=self._extension.text(),
        )

    def _refresh_preview(self, *_args: object) -> None:
        pattern = compose_pattern(self._current_spec())
        try:
            preview = render_filename(pattern, _PREVIEW_QUANTITY, self._seq)
        except ValidationError as exc:
            self._preview.setText("")
            self._error_label.setText(str(exc))
            self._error_label.setVisible(True)
            if self._ok_button is not None:
                self._ok_button.setEnabled(False)
            return
        self._preview.setText(preview)
        self._error_label.setVisible(False)
        if self._ok_button is not None:
            self._ok_button.setEnabled(True)

    def pattern(self) -> str:
        """The composed pattern string (:func:`~_pva.base.patterns.
        compose_pattern`)."""
        return compose_pattern(self._current_spec())


def open_pattern_editor(parent: QWidget | None, pattern: str, seq: int) -> str | None:
    """Open :class:`PatternEditorDialog` modally over ``pattern``
    (previewed at sequence number ``seq``); returns the composed
    pattern string on OK, or ``None`` on Cancel.

    The seam ``views/editors.py``'s PATTERN editor's "Edit…" button
    calls -- a plain function so a test can monkeypatch it instead of
    driving the modal dialog loop.
    """
    dialog = PatternEditorDialog(pattern, seq, parent)
    if dialog.exec() == QDialog.DialogCode.Accepted:
        return dialog.pattern()
    return None

"""Optional-value spin boxes: ``QSpinBox`` / ``QDoubleSpinBox``
subclasses that allow an empty ("blank") state.

SCHEMA § Parameter dictionaries: a blank numeric parameter means "leave
the engine default" -- showing a misleading ``0`` in the editor was the
bug this module fixes.  :class:`OptionalSpinBox` (INT) and
:class:`OptionalDoubleSpinBox` (FLOAT / RANGE / INTRANGE / VECTOR
components) let the line edit go empty and back, reusing the shared
:class:`_OptionalSpinMixin` state machine
(``views/editors.py``'s ``make_spin_editor`` / ``make_range_editor`` /
``make_vector_editor`` are this module's only callers; the Settings
dialog's numeric editors are unaffected).

Both concrete classes declare their own ``edited`` :class:`~PySide6.
QtCore.Signal` -- a ``Signal`` declared on a plain (non-``QObject``)
mixin is unreliable in PySide6, so the mixin itself stays signal-free
and only concrete classes emit.

Both also size themselves compactly: ``sizeHint()``/
``minimumSizeHint()`` are overridden to :func:`~.style.
compact_field_width` instead of Qt's default -- an unbounded range
otherwise sizes a spin box from ``textFromValue`` at its min/max
(198px for a 6-decimal ``±1e12`` range) -- and an ``Expanding``
horizontal size policy lets the field grow to fill its form column.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QSize, Signal
from PySide6.QtGui import QValidator
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QDoubleSpinBox,
    QSizePolicy,
    QSpinBox,
)

from .style import compact_field_width

__all__ = [
    "OptionalSpinBox",
    "OptionalDoubleSpinBox",
    "CompactDoubleSpinBox",
    "CompactSpinBox",
]

#: A private sentinel distinct from every legal ``optional_value()``
#: result (``int`` / ``float`` / ``None``) -- the dedup gate's initial
#: "nothing emitted yet" state.
_UNSET = object()


class _OptionalSpinMixin:
    """Shared blank-state machine for :class:`OptionalSpinBox` /
    :class:`OptionalDoubleSpinBox`.

    Contract
    --------
    - :meth:`optional_value` / :meth:`set_optional_value` -- the
      blank-aware value accessor/mutator; the latter never leaks an
      ``edited`` emission (wrapped in ``blockSignals``, and the
      dedup gate is resynced to the new value regardless).
    - ``edited`` (declared per concrete class) fires on
      ``editingFinished`` with blank text (-> ``None``), on a live
      ``valueChanged`` while not blank, and after :meth:`stepBy` --
      each pass through :meth:`_emit_edited`'s dedup gate, so a
      ``valueChanged`` immediately followed by Enter (or a step that
      lands back on the same value) never double-commits.
    - :meth:`set_placeholder` wraps ``lineEdit().setPlaceholderText``.
    - :meth:`set_step_origin` sets the scalar :meth:`stepBy` seeds
      from while blank (typically a derived default); ``None`` (the
      default) falls back to 0, clamped into range.
    - ``blockSignals(True)`` on the spin also suppresses ``edited``
      (emitted from the same object), so the editors' quiet-refresh
      discipline (``update(r)`` under ``blockSignals``) is unchanged.

    ``_cast`` (``int`` / ``float``, set per concrete class) normalizes
    a value to that class's scalar type.
    """

    _cast: Any  # staticmethod(int) / staticmethod(float), per subclass

    def _init_optional(self) -> None:
        self._blank = True
        self._step_origin: int | float | None = None
        self._last_emitted: Any = _UNSET
        self.setKeyboardTracking(False)
        self.lineEdit().setText("")
        self.editingFinished.connect(self._on_editing_finished)
        self.valueChanged.connect(self._on_value_changed)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    # -- size hints ----------------------------------------------------------

    def sizeHint(self) -> QSize:
        """A compact width (:func:`~.style.compact_field_width`) instead
        of Qt's default, which sizes an unbounded spin box from
        ``textFromValue`` at its min/max -- the field then grows to
        fill the form column via the ``Expanding`` size policy."""
        hint = super().sizeHint()  # type: ignore[misc]
        return QSize(compact_field_width(self.fontMetrics()), hint.height())

    def minimumSizeHint(self) -> QSize:
        hint = super().minimumSizeHint()  # type: ignore[misc]
        return QSize(compact_field_width(self.fontMetrics()), hint.height())

    # -- state -------------------------------------------------------------

    def optional_value(self) -> int | float | None:
        """The current value, or ``None`` while blank."""
        return None if self._blank else self._cast(self.value())

    def set_optional_value(self, value: int | float | None) -> None:
        """Set the blank-aware value programmatically -- ``None``
        blanks the line edit; never emits ``edited``.

        ``blockSignals`` is saved and restored (not unconditionally
        cleared) so this nests correctly inside a caller's own
        ``blockSignals(True)`` (an editor's quiet ``update(r)``
        refresh, e.g.) without prematurely re-enabling signals.
        """
        was_blocked = self.blockSignals(True)
        try:
            if value is None:
                self._blank = True
                self.lineEdit().setText("")
            else:
                self._blank = False
                self.setValue(self._cast(value))
                self.lineEdit().setText(self.textFromValue(self.value()))
        finally:
            self.blockSignals(was_blocked)
        self._last_emitted = self.optional_value()

    def set_placeholder(self, text: str | None) -> None:
        """Set (or clear, with ``None``) the line edit's placeholder
        text -- shown while blank (SCHEMA, derived defaults)."""
        self.lineEdit().setPlaceholderText(text or "")

    def set_step_origin(self, value: int | float | None) -> None:
        """Set the scalar :meth:`stepBy` seeds from while blank
        (typically a derived default); ``None`` falls back to 0,
        clamped into range."""
        self._step_origin = None if value is None else self._cast(value)

    # -- affix-stripped text helpers -----------------------------------------

    def _strip_affixes(self, text: str) -> str:
        """``text`` with this spin box's ``prefix()`` / ``suffix()``
        removed, if present -- Qt's own line-edit validator re-inserts
        them on every edit, so blank detection must look past them."""
        prefix, suffix = self.prefix(), self.suffix()
        if prefix and text.startswith(prefix):
            text = text[len(prefix) :]
        if suffix and text.endswith(suffix):
            text = text[: len(text) - len(suffix)]
        return text

    def _is_blank_text(self, text: str) -> bool:
        return self._strip_affixes(text).strip() == ""

    # -- QAbstractSpinBox overrides ------------------------------------------

    def validate(self, text: str, pos: int) -> tuple[QValidator.State, str, int]:
        if self._is_blank_text(text):
            return (QValidator.State.Acceptable, text, pos)
        return super().validate(text, pos)  # type: ignore[misc]

    def valueFromText(self, text: str) -> int | float:
        if self._is_blank_text(text):
            self._blank = True
            return self.value()  # type: ignore[no-any-return]
        self._blank = False
        return super().valueFromText(text)  # type: ignore[misc,no-any-return]

    def textFromValue(self, value: int | float) -> str:
        # Only the live "blank, and this is the current value" case
        # renders empty -- sizeHint() calls textFromValue(minimum()/
        # maximum()) directly, which must still format normally.
        if self._blank and value == self.value():
            return ""
        return super().textFromValue(value)  # type: ignore[misc,no-any-return]

    def stepEnabled(self) -> QAbstractSpinBox.StepEnabledFlag:
        if self._blank:
            return (
                QAbstractSpinBox.StepEnabledFlag.StepUpEnabled
                | QAbstractSpinBox.StepEnabledFlag.StepDownEnabled
            )
        return super().stepEnabled()  # type: ignore[misc,no-any-return]

    def stepBy(self, steps: int) -> None:
        if self._blank:
            origin = self._step_origin
            if origin is None:
                origin = self._cast(0)
            origin = max(self.minimum(), min(self.maximum(), origin))
            self._blank = False
            was_blocked = self.blockSignals(True)
            self.setValue(origin)
            self.blockSignals(was_blocked)
            self.lineEdit().setText(self.textFromValue(self.value()))
        super().stepBy(steps)  # type: ignore[misc]
        # A step landing back on the (already current, hidden-while-
        # blank) value emits no valueChanged -- emit explicitly so the
        # seed-from-blank case always commits.
        self._emit_edited()

    # -- signal plumbing ------------------------------------------------------

    def _on_editing_finished(self) -> None:
        if self._is_blank_text(self.lineEdit().text()):
            self._blank = True
        self._emit_edited()

    def _on_value_changed(self, _value: int | float) -> None:
        if not self._blank:
            self._emit_edited()

    def _emit_edited(self) -> None:
        value = self.optional_value()
        if value == self._last_emitted:
            return
        self._last_emitted = value
        self.edited.emit(value)  # type: ignore[attr-defined]


class OptionalSpinBox(_OptionalSpinMixin, QSpinBox):
    """The INT flavor of the optional spin box (SCHEMA § Parameter
    dictionaries)."""

    #: ``int`` / ``float`` (or ``None``) -- the committed value.
    edited = Signal(object)

    _cast = staticmethod(int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._init_optional()


class OptionalDoubleSpinBox(_OptionalSpinMixin, QDoubleSpinBox):
    """The FLOAT flavor of the optional spin box (SCHEMA § Parameter
    dictionaries) -- also RANGE/INTRANGE endpoints and VECTOR
    components."""

    #: ``int`` / ``float`` (or ``None``) -- the committed value.
    edited = Signal(object)

    _cast = staticmethod(float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._init_optional()


class CompactDoubleSpinBox(QDoubleSpinBox):
    """A plain ``QDoubleSpinBox`` sized like the parameter pane's
    optional spin fields (:func:`~.style.compact_field_width`, the same
    ``sizeHint``/``minimumSizeHint`` override :class:`OptionalSpinBox`
    uses) -- for fields that are always numeric (the Canvas tab's X/Y,
    the Camera tab's position/focus/etc.), so none of
    :class:`_OptionalSpinMixin`'s blank-state machinery applies."""

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        hint = super().sizeHint()
        return QSize(compact_field_width(self.fontMetrics()), hint.height())

    def minimumSizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        hint = super().minimumSizeHint()
        return QSize(compact_field_width(self.fontMetrics()), hint.height())


class CompactSpinBox(QSpinBox):
    """A plain ``QSpinBox`` sized like the parameter pane's optional
    spin fields (:func:`~.style.compact_field_width`, the same
    ``sizeHint``/``minimumSizeHint`` override :class:`CompactDoubleSpinBox`
    uses) -- for an always-numeric integer field (the Canvas tab's
    zoom-percent spin), so none of :class:`_OptionalSpinMixin`'s
    blank-state machinery applies."""

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        hint = super().sizeHint()
        return QSize(compact_field_width(self.fontMetrics()), hint.height())

    def minimumSizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        hint = super().minimumSizeHint()
        return QSize(compact_field_width(self.fontMetrics()), hint.height())

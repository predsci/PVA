"""``OptionalDateTimeEdit``: a ``QDateTimeEdit`` subclass that allows an
empty ("blank") state (SCHEMA § Parameter dictionaries: "directory
sets").

A blank DATETIME parameter means "leave the engine default" -- the
same convention :mod:`.spinboxes`' ``_OptionalSpinMixin`` establishes
for INT/FLOAT/RANGE/INTRANGE, adapted here to ``QDateTimeEdit``'s
section-based editing (there is no single scalar ``value()`` to blank
and restore the way a spin box has, so "seed from blank" on
:meth:`~OptionalDateTimeEdit.stepBy` follows a fixed precedence:
:attr:`~OptionalDateTimeEdit.set_step_origin`'s value (typically the
derived default) -> the current minimum bound -> the current maximum
bound -> "now", each used only when set) and to UTC-everywhere display
(SCHEMA: ``Qt.TimeSpec.UTC``, ``"yyyy-MM-ddTHH:mm:ss"`` -- no timezone
suffix, since the ISO strings this editor round-trips are always
naive-UTC).

Every ISO<->``QDateTime`` conversion goes through Python's own
``datetime.fromisoformat``/``isoformat`` (never Qt's own string
parsing) so this editor agrees byte-for-byte with
``base/params.py``'s ``Parameter._validate_datetime`` normalization.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from PySide6.QtCore import QDate, QDateTime, QTime, QTimeZone, Signal
from PySide6.QtGui import QKeyEvent, QValidator
from PySide6.QtWidgets import QAbstractSpinBox, QDateTimeEdit, QSizePolicy

#: UTC everywhere (module docstring) -- ``QTimeZone.utc()``/
#: ``setTimeZone`` are the non-deprecated replacements for
#: ``Qt.TimeSpec.UTC``/``setTimeSpec`` (Qt 6.5+).
_UTC = QTimeZone.utc()

__all__ = ["OptionalDateTimeEdit"]

#: The display format everywhere (SCHEMA, UTC everywhere): no
#: timezone suffix -- the value is always naive-UTC.
_DISPLAY_FORMAT = "yyyy-MM-ddTHH:mm:ss"

#: A private sentinel distinct from every legal ``optional_value()``
#: result (``str`` or ``None``) -- the dedup gate's initial "nothing
#: emitted yet" state (mirrors ``spinboxes._UNSET``).
_UNSET: Any = object()


def _iso_to_qdatetime(iso: str) -> QDateTime:
    """A naive-UTC ISO string -> a UTC-tagged ``QDateTime`` (via
    ``datetime.fromisoformat`` -- never Qt's own string parsing)."""
    dt = datetime.fromisoformat(iso)
    return QDateTime(
        QDate(dt.year, dt.month, dt.day),
        QTime(dt.hour, dt.minute, dt.second),
        _UTC,
    )


def _qdatetime_to_iso(qdt: QDateTime) -> str:
    """A ``QDateTime`` -> a naive-UTC ISO string, seconds precision
    (via ``datetime.isoformat`` -- never Qt's own string formatting)."""
    d, t = qdt.date(), qdt.time()
    return datetime(
        d.year(), d.month(), d.day(), t.hour(), t.minute(), t.second()
    ).isoformat(timespec="seconds")


class OptionalDateTimeEdit(QDateTimeEdit):
    """The DATETIME editor kind (SCHEMA § Parameter dictionaries):
    a blank-aware, UTC-displayed date/time spin box with a calendar
    popup.

    Contract (mirrors ``spinboxes._OptionalSpinMixin``)
    -----------------------------------------------------
    - :meth:`optional_value` / :meth:`set_optional_value` -- the
      blank-aware ISO-string accessor/mutator; the latter never leaks
      an ``edited`` emission and resyncs the dedup gate regardless.
    - ``edited`` fires on ``editingFinished`` with blank text (->
      ``None``), on a live ``dateTimeChanged`` while not blank, and
      after :meth:`stepBy` -- each through :meth:`_emit_edited`'s
      dedup gate.
    - :meth:`set_placeholder` wraps ``lineEdit().setPlaceholderText``.
    - :meth:`set_step_origin` sets the ISO string :meth:`stepBy` seeds
      from while blank (typically a derived default); ``None`` (the
      default) falls through to the minimum/maximum/now precedence
      (module docstring).
    - :meth:`set_bounds` sets (or, given ``None``, clears) the
      minimum/maximum ISO bounds.
    - ``blockSignals(True)`` on the widget also suppresses ``edited``,
      matching the optional spin boxes' quiet-refresh discipline.
    """

    #: str (ISO, seconds) or None -- the committed value.
    edited = Signal(object)

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        # Every attribute the overridden virtual methods below touch
        # (`textFromDateTime`/`dateTimeFromText`/`validate`) must exist
        # *before* any setter that might route through them -- Qt may
        # re-format the display text as a side effect of
        # `setDisplayFormat`/`setCalendarPopup`/`setTimeSpec` alike, and
        # an exception raised from inside a Qt virtual-method callback
        # crashes the interpreter rather than propagating normally.
        self._blank = True
        self._step_origin: str | None = None
        self._min_set = False
        self._max_set = False
        self._last_emitted: Any = _UNSET
        self.setDisplayFormat(_DISPLAY_FORMAT)
        self.setCalendarPopup(True)
        self.setTimeZone(_UTC)
        self.setKeyboardTracking(False)
        self.lineEdit().setText("")
        self.editingFinished.connect(self._on_editing_finished)
        self.dateTimeChanged.connect(self._on_datetime_changed)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._sync_blank_internal()

    # -- state -------------------------------------------------------------

    def optional_value(self) -> str | None:
        """The current value (a naive-UTC ISO string), or ``None``
        while blank."""
        return None if self._blank else _qdatetime_to_iso(self.dateTime())

    def set_optional_value(self, value: str | None) -> None:
        """Set the blank-aware value programmatically -- ``None``
        (or ``""``) blanks the line edit; never emits ``edited``.

        ``blockSignals`` is saved and restored (not unconditionally
        cleared) so this nests correctly inside a caller's own
        ``blockSignals(True)`` (an editor's quiet ``update(r)``
        refresh), matching :meth:`~.spinboxes._OptionalSpinMixin.
        set_optional_value`.

        The caret and any section selection survive a non-blank set:
        every commit (an arrow-key step included) round-trips through
        the parameter model and back into this refresh, and a bare
        ``setText`` would park the caret at the end of the text -- the
        seconds section -- so the *next* arrow key would step seconds
        instead of the section the user was on.  The display format is
        fixed-width, so the saved positions stay valid.
        """
        was_blocked = self.blockSignals(True)
        try:
            if not value:
                self._blank = True
                self.lineEdit().setText("")
                self._sync_blank_internal()
            else:
                self._blank = False
                line = self.lineEdit()
                cursor = line.cursorPosition()
                sel_start = line.selectionStart()
                sel_len = len(line.selectedText())
                self.setDateTime(_iso_to_qdatetime(value))
                line.setText(self.textFromDateTime(self.dateTime()))
                if sel_len > 0 and sel_start >= 0:
                    line.setSelection(sel_start, sel_len)
                else:
                    line.setCursorPosition(cursor)
        finally:
            self.blockSignals(was_blocked)
        self._last_emitted = self.optional_value()

    def set_placeholder(self, text: str | None) -> None:
        """Set (or clear, with ``None``) the line edit's placeholder
        text -- shown while blank (SCHEMA, derived defaults)."""
        self.lineEdit().setPlaceholderText(text or "")

    def set_step_origin(self, iso: str | None) -> None:
        """Set the ISO string :meth:`stepBy` seeds from while blank
        (typically a derived default); ``None`` (the default) falls
        through to the minimum/maximum/now precedence (module
        docstring)."""
        self._step_origin = iso or None
        self._sync_blank_internal()

    def set_bounds(self, min_iso: str | None, max_iso: str | None) -> None:
        """Set (or, given ``None``, clear) the minimum/maximum ISO
        bounds -- also :meth:`stepBy`'s blank-seed fallback, after
        :attr:`_step_origin` (module docstring).

        ``blockSignals`` wraps the whole body: `QDateTimeEdit`'s own
        ``setMinimumDateTime``/``setMaximumDateTime`` clamp the live
        internal value in place when it now falls outside the new
        range, firing a live ``dateTimeChanged`` that -- unblocked --
        would reach :meth:`_on_datetime_changed` and wrongly read as a
        user edit (the same "quiet programmatic sets already block
        signals" invariant :meth:`_on_datetime_changed` relies on).
        """
        was_blocked = self.blockSignals(True)
        try:
            if min_iso:
                self.setMinimumDateTime(_iso_to_qdatetime(min_iso))
                self._min_set = True
            else:
                self.clearMinimumDateTime()
                self._min_set = False
            if max_iso:
                self.setMaximumDateTime(_iso_to_qdatetime(max_iso))
                self._max_set = True
            else:
                self.clearMaximumDateTime()
                self._max_set = False
            self._sync_blank_internal()
        finally:
            self.blockSignals(was_blocked)

    def _resolve_step_origin(self) -> QDateTime:
        if self._step_origin:
            return _iso_to_qdatetime(self._step_origin)
        if self._min_set:
            return self.minimumDateTime()
        if self._max_set:
            return self.maximumDateTime()
        return QDateTime.currentDateTimeUtc()

    def _sync_blank_internal(self) -> None:
        """While blank, keep the hidden internal ``QDateTime`` at the
        current :meth:`_resolve_step_origin` resolution -- a calendar
        popup date pick only ever changes the *date* portion of
        whatever ``QDateTime`` is already live, merging it with
        whatever *time* portion happened to be sitting there; without
        this, that time-of-day would be stale (construction-time "now",
        or a previously-committed, since-cleared value) instead of the
        origin's own. A no-op while not blank."""
        if not self._blank:
            return
        was_blocked = self.blockSignals(True)
        try:
            self.setDateTime(self._resolve_step_origin())
        finally:
            self.blockSignals(was_blocked)

    # -- blank-text detection ------------------------------------------------

    def _is_blank_text(self, text: str) -> bool:
        return text.strip() == ""

    # -- QAbstractSpinBox / QDateTimeEdit overrides ---------------------------

    def validate(self, text: str, pos: int) -> tuple[QValidator.State, str, int]:
        if self._is_blank_text(text):
            return (QValidator.State.Acceptable, text, pos)
        return super().validate(text, pos)  # type: ignore[misc]

    def dateTimeFromText(self, text: str) -> QDateTime:  # noqa: N802 (Qt API)
        if self._is_blank_text(text):
            self._blank = True
            return self.dateTime()
        self._blank = False
        return super().dateTimeFromText(text)  # type: ignore[misc,no-any-return]

    def textFromDateTime(self, dt: QDateTime) -> str:  # noqa: N802 (Qt API)
        # Only the live "blank, and this is the current value" case
        # renders empty -- sizeHint-style probes must still format
        # normally.
        if self._blank and dt == self.dateTime():
            return ""
        return super().textFromDateTime(dt)  # type: ignore[misc,no-any-return]

    def stepEnabled(self) -> QAbstractSpinBox.StepEnabledFlag:
        if self._blank:
            return (
                QAbstractSpinBox.StepEnabledFlag.StepUpEnabled
                | QAbstractSpinBox.StepEnabledFlag.StepDownEnabled
            )
        return super().stepEnabled()  # type: ignore[misc,no-any-return]

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 (Qt API)
        """A printable keystroke while blank seeds from
        :meth:`_resolve_step_origin` (un-blanking, refreshing the
        display text) and selects the year section *before* letting
        Qt's own section-based editing process the actual keystroke --
        without an explicit section selection the typed digit has
        nowhere established to land (this is the fix for the "typing
        into a blank field does nothing" gap: :meth:`dateTimeFromText`
        alone never runs on a truly empty line edit's first keystroke,
        since Qt's own per-section key handling intercepts it first)."""
        if self._blank and event.text() and event.text().isprintable():
            origin = self._resolve_step_origin()
            self._blank = False
            was_blocked = self.blockSignals(True)
            self.setDateTime(origin)
            self.blockSignals(was_blocked)
            self.lineEdit().setText(self.textFromDateTime(self.dateTime()))
            self.setSelectedSection(QDateTimeEdit.Section.YearSection)
        super().keyPressEvent(event)  # type: ignore[misc]

    def stepBy(self, steps: int) -> None:
        if self._blank:
            origin = self._resolve_step_origin()
            self._blank = False
            was_blocked = self.blockSignals(True)
            self.setDateTime(origin)
            self.blockSignals(was_blocked)
            self.lineEdit().setText(self.textFromDateTime(self.dateTime()))
        super().stepBy(steps)  # type: ignore[misc]
        # A step landing back on the (already current, hidden-while-
        # blank) value emits no dateTimeChanged -- emit explicitly so
        # the seed-from-blank case always commits.
        self._emit_edited()

    # -- signal plumbing ------------------------------------------------------

    def _on_editing_finished(self) -> None:
        if self._is_blank_text(self.lineEdit().text()):
            self._blank = True
        self._emit_edited()

    def _on_datetime_changed(self, _dt: QDateTime) -> None:
        # Quiet programmatic sets (`set_optional_value`, `_sync_blank_
        # internal`, `stepBy`'s own seed) already wrap in
        # `blockSignals(True)`, so `dateTimeChanged` never reaches here
        # for those -- anything that does is user-driven (typing, a
        # calendar popup pick, or a raw arrow step Qt's own base class
        # handles without going through our `stepBy` override).  While
        # blank that user-driven change is exactly the "calendar pick
        # from blank" case the fix un-blanks for; while not blank it is
        # an ordinary edit.  Either way it commits.
        if self._blank:
            self._blank = False
            self.lineEdit().setText(self.textFromDateTime(self.dateTime()))
        self._emit_edited()

    def _emit_edited(self) -> None:
        value = self.optional_value()
        if value == self._last_emitted:
            return
        self._last_emitted = value
        self.edited.emit(value)

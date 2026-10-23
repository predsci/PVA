"""The QUANTITIES editor: a :class:`~.checkable_combo.CheckableComboBox`
picker over the scanned quantity names, plus one small card per checked
quantity -- factored out of ``editors.py`` (already at 1273 lines
before this).

Checking a name in the popup appends an entry with blank fields, in the
popup's own (choices) order; unchecking removes it.  Each card holds
one editor per field this parameter's own :attr:`~_pva.models.params.
ParamRow.fields` declares (a searchable :class:`QComboBox` for CHOICE,
a plain :class:`QLineEdit` for STR), committing the *whole* entries
tuple on every change -- QUANTITIES is one structured param, not N
dynamic ones, so there is no per-field ``ParameterSet`` entry to edit
in isolation.  A blank field shows the entry's derived value (the
resolved unit, mesh, or quantity, from :attr:`~_pva.models.params.
ParamRow.derived`) as a placeholder hint.

Cards are long-lived: a refresh (the model re-announcing the row after
a commit, or a pass delivering derived hints) updates each existing
card's field widgets in place, and only a change in *which* names are
checked adds or removes a card.  Nothing here ever reparents a card to
``None`` -- turning a visible card into a top-level window and then
destroying it makes Qt close the open picker popup, which is exactly
what the user is clicking in when a check commits.

A row whose ``editor`` hint is ``"fixed"`` gets :func:`_make_fixed_editor`
instead: no picker, one entry per choice, always present.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QVBoxLayout,
    QWidget,
)
from superqt import QSearchableComboBox

from ..base.errors import ValidationError
from ..models.params import FieldSpec, ParameterSetModel, ParamRow
from .checkable_combo import CheckableComboBox
from .style import APP, METRICS, canvas_font, compact_combo

__all__ = ["make_quantities_editor"]

#: Mirrors ``editors.py``'s own hook types (not imported from there --
#: importing ``editors`` here, which imports this module to populate
#: ``EDITOR_BUILDERS``, would be circular).
OnError = Callable[[str | None], None]
OnAction = Callable[[], None]

#: The picker's closed-field placeholder while nothing is checked.
_PLACEHOLDER = "Select quantities…"

#: The note a fixed-row editor shows while it has no choices to list.
_EMPTY_NOTE = "Connect an input and evaluate it to list the values here"


@dataclass
class _CardRecord:
    """One rendered quantity card and its per-field editors, keyed by
    field name -- what :func:`make_quantities_editor`'s refresh walks
    to update values and placeholder hints in place."""

    name: str
    card: _QuantityCard
    fields: dict[str, QComboBox | QLineEdit] = field(default_factory=dict)


def make_quantities_editor(
    row: ParamRow,
    model: ParameterSetModel,
    *,
    on_error: OnError,
    on_action: OnAction | None = None,
) -> tuple[QWidget, Callable[[ParamRow], None]]:
    if row.editor == "fixed":
        return _make_fixed_editor(row, model, on_error=on_error)
    name = row.name

    container = QWidget()
    outer = QVBoxLayout(container)
    outer.setContentsMargins(0, 0, 0, 0)
    outer.setSpacing(int(METRICS["form_row_spacing"]))

    combo = CheckableComboBox(container)
    combo.set_placeholder(_PLACEHOLDER)
    outer.addWidget(combo)

    cards = QVBoxLayout()
    cards.setContentsMargins(0, 0, 0, 0)
    cards.setSpacing(int(METRICS["param_card_gap"]))
    outer.addLayout(cards)

    #: Mutable closure state -- the entries currently shown, the
    #: last-seen choices/derived/fields, and the live card records (in
    #: entry order).
    state: dict[str, Any] = {
        "entries": tuple(dict(e) for e in (row.value or ())),
        "choices": tuple(row.choices or ()),
        "derived": {e["name"]: dict(e) for e in (row.derived or ())},
        "fields": tuple(row.fields or ()),
        "cards": [],
    }

    def _commit_entries(entries: Sequence[dict[str, str]]) -> None:
        state["entries"] = tuple(dict(e) for e in entries)
        try:
            model.set_value(name, [dict(e) for e in entries])
        except ValidationError as exc:
            on_error(str(exc))
        else:
            on_error(None)

    def _on_selection_changed(checked: list[str]) -> None:
        by_name = {e["name"]: e for e in state["entries"]}
        entries = [by_name.get(n) or {"name": n} for n in checked]
        _commit_entries(entries)
        _sync_cards()

    combo.selectionChanged.connect(_on_selection_changed)

    def _on_field_changed(entry_name: str, field_name: str, value: str) -> None:
        entries = [
            {**e, field_name: value} if e["name"] == entry_name else e
            for e in state["entries"]
        ]
        _commit_entries(entries)
        _sync_cards()

    def _hint_for(entry_name: str, field_name: str) -> str:
        return state["derived"].get(entry_name, {}).get(field_name, "")

    # -- card construction ---------------------------------------------------

    def _make_field_widget(
        card: _QuantityCard, entry_name: str, spec: FieldSpec
    ) -> QComboBox | QLineEdit:
        row_layout = QHBoxLayout()
        label = QLabel(spec.label, card)
        label.setProperty("role", "muted")
        row_layout.addWidget(label)
        widget: QComboBox | QLineEdit
        if spec.kind == "CHOICE":
            choices = list(spec.choices or ())
            searchable = len(choices) >= int(APP["searchable_choice_min"])
            widget = QSearchableComboBox() if searchable else QComboBox()
            compact_combo(widget)
            for choice in choices:
                widget.addItem(str(choice) or "(blank)", choice)
            widget.currentIndexChanged.connect(
                partial(_on_choice_field_changed, entry_name, spec.name, widget)
            )
        else:
            widget = QLineEdit(card)
            widget.editingFinished.connect(
                partial(_on_str_field_changed, entry_name, spec.name, widget)
            )
        row_layout.addWidget(widget, 1)
        card.body.addLayout(row_layout)
        return widget

    def _on_choice_field_changed(
        entry_name: str, field_name: str, combo_w: QComboBox, index: int
    ) -> None:
        if not (0 <= index < combo_w.count()):
            return
        value = combo_w.itemData(index)
        if value is None:
            return
        # The commit's own refresh (``_sync_cards``) puts a blank pick
        # back to the empty combo showing the derived hint.
        _on_field_changed(entry_name, field_name, value)

    def _on_str_field_changed(
        entry_name: str, field_name: str, edit: QLineEdit
    ) -> None:
        _on_field_changed(entry_name, field_name, edit.text())

    def _make_card(entry_name: str) -> _CardRecord:
        card = _QuantityCard(container)
        title = QLabel(entry_name, card)
        title.setProperty("role", "param_card_title")
        title.setFont(canvas_font("caption"))
        card.body.addWidget(title)
        record = _CardRecord(entry_name, card)
        for spec in state["fields"]:
            record.fields[spec.name] = _make_field_widget(card, entry_name, spec)
        return record

    # -- in-place refresh ----------------------------------------------------

    def _refresh_choice(combo_w: QComboBox, value: str, hint: str) -> None:
        choices = [combo_w.itemData(i) for i in range(combo_w.count())]
        index = choices.index(value) if value in choices else -1
        if value == "" and hint:
            index = -1
        placeholder = hint if value == "" and hint else ""
        combo_w.blockSignals(True)
        try:
            combo_w.setCurrentIndex(index)
            combo_w.setPlaceholderText(placeholder)
            line = combo_w.lineEdit()
            if line is not None:
                if index < 0:
                    line.clear()
                line.setPlaceholderText(placeholder)
        finally:
            combo_w.blockSignals(False)

    def _refresh_str(edit: QLineEdit, value: str, hint: str) -> None:
        # Never clobber text the user is mid-way through typing: the
        # commit on ``editingFinished`` carries it to the model anyway.
        if edit.text() != value and not (edit.hasFocus() and edit.isModified()):
            edit.setText(value)
        edit.setPlaceholderText(hint if not value else "")

    def _refresh_card(record: _CardRecord, entry: dict[str, str]) -> None:
        for spec in state["fields"]:
            widget = record.fields.get(spec.name)
            if widget is None:
                continue
            value = entry.get(spec.name, "")
            hint = _hint_for(record.name, spec.name)
            if isinstance(widget, QComboBox):
                _refresh_choice(widget, value, hint)
            else:
                _refresh_str(widget, value, hint)

    def _discard(record: _CardRecord) -> None:
        """Retire a card: out of the layout, hidden, and deleted on the
        next event-loop turn -- never ``setParent(None)`` (module
        docstring)."""
        cards.removeWidget(record.card)
        record.card.hide()
        record.card.deleteLater()

    def _sync_cards() -> None:
        """Reconcile the rendered cards with ``state["entries"]``:
        keep every card whose name is still checked (refreshing its
        fields in place), drop the rest, create the missing ones, and
        restore entry order in the layout."""
        names = [e["name"] for e in state["entries"]]
        current: list[_CardRecord] = state["cards"]
        if [r.name for r in current] != names:
            by_name = {r.name: r for r in current}
            for record in current:
                if record.name not in names:
                    _discard(record)
            ordered = [by_name.get(n) or _make_card(n) for n in names]
            while cards.count():
                cards.takeAt(0)
            for record in ordered:
                cards.addWidget(record.card)
            state["cards"] = ordered
        for record, entry in zip(state["cards"], state["entries"], strict=True):
            _refresh_card(record, entry)

    def _rebuild_cards() -> None:
        """Drop every card and build afresh -- only for a change in the
        field templates themselves (``ParamRow.fields``), which never
        happens on a shipped reader; everything else goes through
        :func:`_sync_cards`."""
        for record in state["cards"]:
            _discard(record)
        state["cards"] = []
        _sync_cards()

    def _refresh_combo() -> None:
        combo.blockSignals(True)
        combo.set_items(state["choices"], [e["name"] for e in state["entries"]])
        combo.blockSignals(False)

    _refresh_combo()
    _sync_cards()

    def update(r: ParamRow, c: QWidget = container) -> None:
        entries = tuple(dict(e) for e in (r.value or ()))
        choices = tuple(r.choices or ())
        derived = {e["name"]: dict(e) for e in (r.derived or ())}
        fields = tuple(r.fields or ())
        picker_changed = entries != state["entries"] or choices != state["choices"]
        cards_changed = picker_changed or derived != state["derived"]
        fields_changed = fields != state["fields"]
        state["entries"] = entries
        state["choices"] = choices
        state["derived"] = derived
        state["fields"] = fields
        if picker_changed:
            _refresh_combo()
        if fields_changed:
            _rebuild_cards()
        elif cards_changed:
            _sync_cards()
        c.setEnabled(r.enabled)

    return container, update


def _make_fixed_editor(
    row: ParamRow,
    model: ParameterSetModel,
    *,
    on_error: OnError,
) -> tuple[QWidget, Callable[[ParamRow], None]]:
    """The fixed-row variant: one entry per ``row.choices``, always
    shown, no picker.

    A single-field row renders each entry as one line (muted name label
    plus the field's editor); a multi-field row keeps a titled card per
    entry.  Any edit commits the whole entries tuple -- one entry per
    choice, blank fields as ``""`` -- so the value always mirrors the
    row set.  A change in the choices or field templates rebuilds the
    rows; anything else refreshes the existing widgets in place.  With
    no choices a single muted note stands in.
    """
    name = row.name
    container = QWidget()
    outer = QVBoxLayout(container)
    outer.setContentsMargins(0, 0, 0, 0)
    outer.setSpacing(int(METRICS["param_card_gap"]))

    state: dict[str, Any] = {
        "entries": {e["name"]: dict(e) for e in (row.value or ())},
        "choices": tuple(row.choices or ()),
        "derived": {e["name"]: dict(e) for e in (row.derived or ())},
        "fields": tuple(row.fields or ()),
        #: entry name -> field name -> widget, in choice order.
        "widgets": {},
        "holders": [],
    }

    def _widget_text(widget: QComboBox | QLineEdit) -> str:
        if isinstance(widget, QComboBox):
            data = widget.currentData()
            return "" if data is None else str(data)
        return widget.text()

    def _commit(*_args: object) -> None:
        entries = [
            {
                "name": entry_name,
                **{f: _widget_text(w) for f, w in state["widgets"][entry_name].items()},
            }
            for entry_name in state["choices"]
        ]
        state["entries"] = {e["name"]: dict(e) for e in entries}
        try:
            model.set_value(name, entries)
        except ValidationError as exc:
            on_error(str(exc))
        else:
            on_error(None)

    def _make_widget(parent: QWidget, spec: FieldSpec) -> QComboBox | QLineEdit:
        widget: QComboBox | QLineEdit
        if spec.kind == "CHOICE":
            widget = QComboBox(parent)
            compact_combo(widget)
            for choice in spec.choices or ():
                widget.addItem(str(choice) or "(blank)", choice)
            widget.currentIndexChanged.connect(_commit)
        else:
            widget = QLineEdit(parent)
            widget.editingFinished.connect(_commit)
        return widget

    def _build() -> None:
        for holder in state["holders"]:
            outer.removeWidget(holder)
            holder.hide()
            holder.deleteLater()
        state["holders"] = []
        state["widgets"] = {}
        if not state["choices"]:
            note = QLabel(_EMPTY_NOTE, container)
            note.setProperty("role", "muted")
            note.setWordWrap(True)
            outer.addWidget(note)
            state["holders"].append(note)
            return
        single = len(state["fields"]) == 1
        for entry_name in state["choices"]:
            fields: dict[str, QComboBox | QLineEdit] = {}
            if single:
                holder = QWidget(container)
                line = QHBoxLayout(holder)
                line.setContentsMargins(0, 0, 0, 0)
                label = QLabel(str(entry_name), holder)
                label.setProperty("role", "muted")
                line.addWidget(label)
                spec = state["fields"][0]
                widget = _make_widget(holder, spec)
                fields[spec.name] = widget
                line.addWidget(widget, 1)
            else:
                holder = _QuantityCard(container)
                title = QLabel(str(entry_name), holder)
                title.setProperty("role", "param_card_title")
                title.setFont(canvas_font("caption"))
                holder.body.addWidget(title)
                for spec in state["fields"]:
                    line = QHBoxLayout()
                    label = QLabel(spec.label, holder)
                    label.setProperty("role", "muted")
                    line.addWidget(label)
                    widget = _make_widget(holder, spec)
                    fields[spec.name] = widget
                    line.addWidget(widget, 1)
                    holder.body.addLayout(line)
            outer.addWidget(holder)
            state["holders"].append(holder)
            state["widgets"][entry_name] = fields
        _refresh()

    def _refresh() -> None:
        for entry_name, fields in state["widgets"].items():
            entry = state["entries"].get(entry_name, {})
            hints = state["derived"].get(entry_name, {})
            for field_name, widget in fields.items():
                value = entry.get(field_name, "")
                hint = hints.get(field_name, "")
                widget.blockSignals(True)
                try:
                    if isinstance(widget, QComboBox):
                        index = widget.findData(value)
                        widget.setCurrentIndex(index)
                    else:
                        if widget.text() != value and not (
                            widget.hasFocus() and widget.isModified()
                        ):
                            widget.setText(value)
                        widget.setPlaceholderText(hint if not value else "")
                finally:
                    widget.blockSignals(False)

    _build()

    def update(r: ParamRow, c: QWidget = container) -> None:
        choices = tuple(r.choices or ())
        fields = tuple(r.fields or ())
        rebuild = choices != state["choices"] or fields != state["fields"]
        state["entries"] = {e["name"]: dict(e) for e in (r.value or ())}
        state["derived"] = {e["name"]: dict(e) for e in (r.derived or ())}
        state["choices"] = choices
        state["fields"] = fields
        if rebuild:
            _build()
        else:
            _refresh()
        c.setEnabled(r.enabled)

    return container, update


class _QuantityCard(QFrame):
    """One selected quantity's card -- the QUANTITIES editor's own
    twin of ``views/panes.py``'s private ``_ParamCard`` (not imported
    from there: ``panes.py`` imports ``editors.py``, which would import
    this module, so a reach the other way risks a cycle)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setProperty("role", "param_port_card")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(0, 0, 0, 0)

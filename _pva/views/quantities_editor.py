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
in isolation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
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


def make_quantities_editor(
    row: ParamRow,
    model: ParameterSetModel,
    *,
    on_error: OnError,
    on_action: OnAction | None = None,
) -> tuple[QWidget, Callable[[ParamRow], None]]:
    name = row.name
    fields = row.fields or ()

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

    #: Mutable closure state -- the entries currently shown, and the
    #: last-seen choices/entries pair (so :func:`update` only rebuilds
    #: the cards when something actually changed).
    state: dict[str, Any] = {
        "entries": tuple(dict(e) for e in (row.value or ())),
        "choices": tuple(row.choices or ()),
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
        _rebuild_cards()

    combo.selectionChanged.connect(_on_selection_changed)

    def _on_field_changed(entry_name: str, field_name: str, value: str) -> None:
        entries = [
            {**e, field_name: value} if e["name"] == entry_name else e
            for e in state["entries"]
        ]
        _commit_entries(entries)

    def _make_field_row(card: QFrame, entry: dict[str, str], field: FieldSpec) -> None:
        row_layout = QHBoxLayout()
        label = QLabel(field.label, card)
        label.setProperty("role", "muted")
        row_layout.addWidget(label)
        current = entry.get(field.name, "")
        if field.kind == "CHOICE":
            choices = list(field.choices or ())
            searchable = len(choices) >= int(APP["searchable_choice_min"])
            field_combo: QComboBox = (
                QSearchableComboBox() if searchable else QComboBox()
            )
            compact_combo(field_combo)
            for choice in choices:
                field_combo.addItem(str(choice) or "(blank)", choice)
            index = choices.index(current) if current in choices else -1
            field_combo.setCurrentIndex(index)
            if index < 0 and searchable:
                field_combo.lineEdit().clear()
            field_combo.currentIndexChanged.connect(
                partial(
                    _on_choice_field_changed, entry["name"], field.name, field_combo
                )
            )
            row_layout.addWidget(field_combo, 1)
        else:
            field_edit = QLineEdit(current, card)
            field_edit.editingFinished.connect(
                partial(_on_str_field_changed, entry["name"], field.name, field_edit)
            )
            row_layout.addWidget(field_edit, 1)
        card.body.addLayout(row_layout)

    def _on_choice_field_changed(
        entry_name: str, field_name: str, combo_w: QComboBox, index: int
    ) -> None:
        if not (0 <= index < combo_w.count()):
            return
        value = combo_w.itemData(index)
        if value is None:
            return
        _on_field_changed(entry_name, field_name, value)

    def _on_str_field_changed(
        entry_name: str, field_name: str, edit: QLineEdit
    ) -> None:
        _on_field_changed(entry_name, field_name, edit.text())

    def _make_card(entry: dict[str, str]) -> QFrame:
        card = _QuantityCard(container)
        title = QLabel(entry["name"], card)
        title.setProperty("role", "param_card_title")
        title.setFont(canvas_font("caption"))
        card.body.addWidget(title)
        for field in fields:
            _make_field_row(card, entry, field)
        return card

    def _rebuild_cards() -> None:
        while cards.count():
            item = cards.takeAt(0)
            widget = item.widget()
            if widget is not None:
                # Unparent immediately (not just `deleteLater`, which
                # only schedules the C++ object's destruction for the
                # next event-loop turn -- a query run before then would
                # still find the stale card) -- `deleteLater` still
                # runs, for a clean eventual C++ teardown.
                widget.setParent(None)
                widget.deleteLater()
        for entry in state["entries"]:
            cards.addWidget(_make_card(entry))

    def _refresh_combo() -> None:
        combo.blockSignals(True)
        combo.set_items(state["choices"], [e["name"] for e in state["entries"]])
        combo.blockSignals(False)

    _refresh_combo()
    _rebuild_cards()

    def update(r: ParamRow, c: QWidget = container) -> None:
        entries = tuple(dict(e) for e in (r.value or ()))
        choices = tuple(r.choices or ())
        changed = entries != state["entries"] or choices != state["choices"]
        state["entries"] = entries
        state["choices"] = choices
        if changed:
            _refresh_combo()
            _rebuild_cards()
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

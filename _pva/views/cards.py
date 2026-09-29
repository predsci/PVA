"""Boxed parameter-style row cards, shared by the Parameter, Canvas,
and Camera panes.

Every row is one :class:`ParamCard`: a ``QFrame`` styled by the
``param_card`` / ``param_port_card`` chrome roles (a raised surface,
subtle border, ``param_card_pad`` inset) holding a muted title label
above the row's field line.  :func:`card_row` builds one from a title
and either a single editor widget (stretched across the line, the
Parameter pane's own convention) or a ready-made multi-field
``QHBoxLayout``; :func:`card_stack` is the vertical layout the cards
stack in, spaced by ``param_card_gap``.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from .style import METRICS, canvas_font

__all__ = ["ParamCard", "card_row", "card_stack"]


class ParamCard(QFrame):
    """One row's card: a title label above the editor line (plus, in
    the Parameter pane, an inline error hint).

    ``WA_StyledBackground`` is required for a bare ``QFrame`` to paint
    its QSS background/border/padding at all (the same requirement
    ``MacroCard`` documents, ``views/macro_ui.py``).

    ``body``'s layout margins are zeroed so the QSS ``padding``
    (``param_card`` / ``param_port_card`` in ``chrome.qss``, driven by
    ``param_card_pad``) is the card's *only* inset -- Fusion's default
    ``QVBoxLayout`` margin was otherwise stacking on top of it,
    doubling the visible padding."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setProperty("role", "param_card")
        #: The card's own vertical layout (title, editor line, error
        #: label) -- named to avoid shadowing ``QWidget.layout()``.
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(0, 0, 0, 0)
        #: The field line beneath the title -- set by :func:`card_row`;
        #: ``None`` for a card assembled by hand (the Parameter pane's
        #: group cards).
        self.line: QHBoxLayout | None = None


def card_stack(parent: QWidget) -> QVBoxLayout:
    """The vertical layout a pane's cards stack in: zero margins (the
    pane root already applies ``pane_margin``) and ``param_card_gap``
    between cards."""
    stack = QVBoxLayout(parent)
    stack.setContentsMargins(0, 0, 0, 0)
    stack.setSpacing(int(METRICS["param_card_gap"]))
    return stack


def card_row(title: str, field: QWidget | QHBoxLayout, parent: QWidget) -> ParamCard:
    """One boxed row: ``title`` (muted, ``param_label`` font) above
    ``field`` -- a single widget is stretched across the line; a
    ``QHBoxLayout`` (a multi-field row, already packed via
    :func:`~_pva.views.style.pack_row`) is adopted as the line
    itself."""
    card = ParamCard(parent)
    label = QLabel(title, card)
    label.setProperty("role", "param_card_title")
    label.setFont(canvas_font("param_label"))
    card.body.addWidget(label)
    if isinstance(field, QHBoxLayout):
        line = field
    else:
        line = QHBoxLayout()
        line.addWidget(field, 1)
    card.body.addLayout(line)
    card.line = line
    return card

"""Per-note model: title, body, collapsed state, and position/host
(SCHEMA, "Notes").

:class:`NoteModel` wraps one base :class:`~_pva.base.notes.Note` and is
the GUI's write path for its display attributes -- the same thin-
adapter pattern as :class:`~_pva.models.group.GroupModel`.  A note's
host never changes after creation (SCHEMA, "Notes": detach is gone --
only Delete Note remains), so :attr:`host` is read-only here, with no
change signal.
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from ..base.notes import Note, NoteHost
from .abc import BaseModel

__all__ = ["NoteModel"]


class NoteModel(BaseModel):
    """Thin observable adapter over one base :class:`~_pva.base.notes.Note`.

    Parameters
    ----------
    note : Note
        The wrapped base note.
    parent : QObject, optional
        The usual Qt ownership parent.

    Notes
    -----
    Created and owned by the :class:`~_pva.models.graph.GraphModel`
    registry (``note_model(id)``); dropped when the note is removed.
    """

    titleChanged = Signal(str)
    bodyChanged = Signal(str)
    collapsedChanged = Signal(bool)
    #: The current absolute scene position; meaningless for a hosted
    #: note (its on-screen placement is derived from its host).
    positionChanged = Signal(float, float)

    def __init__(self, note: Note, parent: QObject | None = None) -> None:
        super().__init__(note, parent)

    # -- identity --------------------------------------------------------

    @property
    def note_id(self) -> int:
        """The wrapped note's immutable id."""
        return self.base.id

    @property
    def host(self) -> NoteHost | None:
        """``("node", id)`` or ``("group", id)`` while hosted, else
        ``None`` for a free note.  Read-only -- a note's host never
        changes after creation."""
        return self.base.host

    # -- display attributes (model setters are the GUI write path) -------

    @property
    def title(self) -> str:
        """The note's editable display title."""
        return self.base.title

    @title.setter
    def title(self, value: str) -> None:
        if value == self.base.title:
            return
        self.base.title = value
        self._emit("titleChanged", value)

    @property
    def body(self) -> str:
        """The note's editable, multi-line plain-text body."""
        return self.base.body

    @body.setter
    def body(self, value: str) -> None:
        if value == self.base.body:
            return
        self.base.body = value
        self._emit("bodyChanged", value)

    @property
    def collapsed(self) -> bool:
        """Whether the note renders collapsed to just its title band (a
        free note) or its icon alone (a hosted note)."""
        return self.base.collapsed

    @collapsed.setter
    def collapsed(self, value: bool) -> None:
        value = bool(value)
        if value == self.base.collapsed:
            return
        self.base.collapsed = value
        self._emit("collapsedChanged", value)

    @property
    def position(self) -> tuple[float, float]:
        """The absolute scene position while free; meaningless while
        hosted."""
        return self.base.position

    def set_position(self, x: float, y: float) -> None:
        """Move the note to ``(x, y)``; emits ``positionChanged``."""
        pos = (float(x), float(y))
        if pos == self.base.position:
            return
        self.base.position = pos
        self._emit("positionChanged", *pos)

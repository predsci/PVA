"""Notes: informational, non-evaluating text cards on the canvas
(SCHEMA, "Notes").

A :class:`Note` is a title plus a plain-text body, either **free**
(anywhere on the canvas) or **hosted** on one node or group -- a
:data:`NoteHost` pair -- in which case it renders as a small icon at
the host's corner, with a post-it that expands from it.  Notes never
evaluate, carry no ports, and are not part of the graph's topology --
they are a display-only overlay exactly like :class:`~.groups.Group`,
stored on :class:`~.graph.Graph` and cascaded/cloned by it, but
touching nothing in the dirty walk or evaluation pass.

:attr:`Note.position` means an absolute scene position while the note
is free (``host is None``); it is unused (and left at its default)
while hosted -- a hosted note's on-screen placement is entirely
derived from its host's own geometry (SCHEMA, "Notes": the corner-icon
hook), never stored.  At most one note may be hosted on any given
node/group (:meth:`~.graph.Graph.add_note`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

__all__ = ["Note", "NoteHost", "NoteHostKind"]

#: A note's host kind: a node or a group.
NoteHostKind = Literal["node", "group"]

#: A note's host: ``(kind, id)`` -- the node or group id the note is
#: attached to.
NoteHost = tuple[NoteHostKind, int]


@dataclass(slots=True)
class Note:
    """One note: title, body, position, and optional host.

    Parameters
    ----------
    id : int
        The note's id, unique within its owning :class:`~.graph.Graph`
        (a separate id space from node ids and group ids).
    title : str
        The editable display title.
    body : str, optional
        The editable, multi-line plain-text body.
    position : (float, float), optional
        Absolute scene position while free (``host is None``);
        meaningless (left at its default) while hosted.
    host : NoteHost or None, optional
        ``("node", id)`` or ``("group", id)`` while hosted, else
        ``None`` for a free note.
    collapsed : bool, optional
        Whether the note renders collapsed to just its title band (a
        free note) or its icon alone (a hosted note).
    """

    id: int
    title: str
    body: str = ""
    position: tuple[float, float] = (0.0, 0.0)
    host: NoteHost | None = None
    collapsed: bool = False

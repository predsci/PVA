"""Per-group model: name, collapsed state, and member membership.

:class:`GroupModel` wraps one base :class:`~_pva.base.groups.Group`
and is the GUI's write path for the group's display attributes (name,
collapsed) -- the same thin-adapter pattern as
:class:`~_pva.models.node.NodeModel`.  Membership has no setter here:
it changes only through :class:`~_pva.models.graph.GraphModel`'s
``group``/``ungroup``/``remove_node`` pass-throughs, which call
:meth:`notify_members` after mutating the base ``Group`` directly.
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from ..base.groups import Group, check_group_port_sides
from .abc import BaseModel

__all__ = ["GroupModel"]


class GroupModel(BaseModel):
    """Thin observable adapter over one base
    :class:`~_pva.base.groups.Group`.

    Parameters
    ----------
    group : Group
        The wrapped base group.
    parent : QObject, optional
        The usual Qt ownership parent.

    Notes
    -----
    Created and owned by the :class:`~_pva.models.graph.GraphModel`
    registry (``group_model(id)``); dropped when the group is removed
    (or emptied by the last member's removal).
    """

    nameChanged = Signal(str)
    collapsedChanged = Signal(bool)
    #: The current, sorted member-id tuple.
    membersChanged = Signal(object)  # tuple[int, ...]
    #: ``(input_side, output_side)`` -- the collapsed card's own
    #: boundary-port placement sides.
    portSidesChanged = Signal(str, str)

    def __init__(self, group: Group, parent: QObject | None = None) -> None:
        super().__init__(group, parent)

    # -- identity ------------------------------------------------------------

    @property
    def group_id(self) -> int:
        """The wrapped group's immutable id."""
        return self.base.id

    @property
    def parent_id(self) -> int | None:
        """The enclosing group's id, or ``None`` at the top level
        (SCHEMA, "Groups": the tree rule).  Read-only here -- nesting
        changes only through ``GraphModel.add_group`` /
        ``remove_group`` / ``remove_node``."""
        return self.base.parent

    # -- display attributes (model setters are the GUI write path) -----------

    @property
    def name(self) -> str:
        """The group's editable display name."""
        return self.base.name

    @name.setter
    def name(self, value: str) -> None:
        if value == self.base.name:
            return
        self.base.name = value
        self._emit("nameChanged", value)

    @property
    def collapsed(self) -> bool:
        """Whether the group renders as a collapsed card."""
        return self.base.collapsed

    @collapsed.setter
    def collapsed(self, value: bool) -> None:
        value = bool(value)
        if value == self.base.collapsed:
            return
        self.base.collapsed = value
        self._emit("collapsedChanged", value)

    @property
    def input_side(self) -> str:
        """The collapsed card's input boundary-ports' placement side
        (``'left'`` | ``'top'`` | ``'right'`` | ``'bottom'``)."""
        return self.base.input_side

    @property
    def output_side(self) -> str:
        """The collapsed card's output boundary-ports' placement side
        (``'left'`` | ``'top'`` | ``'right'`` | ``'bottom'``)."""
        return self.base.output_side

    def set_port_sides(self, input_side: str, output_side: str) -> None:
        """Move the group's own boundary ports to ``(input_side,
        output_side)``; emits ``portSidesChanged`` only on an actual
        change (mirrors ``NodeModel.set_port_sides``).

        Raises
        ------
        ValueError
            If either side is not a legal port side
            (:func:`~_pva.base.groups.check_group_port_sides`).
        """
        if (input_side, output_side) == (self.base.input_side, self.base.output_side):
            return
        check_group_port_sides(input_side, output_side)
        self.base.input_side = input_side
        self.base.output_side = output_side
        self._emit("portSidesChanged", input_side, output_side)

    # -- membership (read-only here; see module docstring) --------------------

    @property
    def members(self) -> tuple[int, ...]:
        """The current member ids, sorted."""
        return tuple(sorted(self.base.members))

    def notify_members(self) -> None:
        """Emit ``membersChanged`` with the current member set.

        Called by :class:`~_pva.models.graph.GraphModel` after it has
        already mutated the base ``Group`` (e.g. a member's removal, or
        ``group``/``ungroup``) -- this model holds no membership logic
        of its own.
        """
        self._emit("membersChanged", self.members)

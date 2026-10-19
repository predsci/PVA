"""Per-node model: title, position, and the badge state.

:class:`NodeModel` wraps one base :class:`~_pva.base.nodes.abc.Node`
and is the GUI's write path for the node's display attributes (title,
position — display-only in base, so the model setters are where the
change signals come from) and its read path for the badge.

Badge / state precedence
------------------------
The effective state string (:attr:`NodeModel.badge`) extends the base
:class:`~_pva.base.nodes.abc.NodeState` vocabulary with the runtime
states ``'evaluating'`` and ``'pending'`` (SCHEMA, "Execution model":
pending states dirty → evaluating → clean | error).  Precedence,
highest first::

    evaluating / pending  (runtime override -- see below)
    error                 (base: an error message is recorded)
    dirty                 (base: the dirty flag)
    clean                 (base: neither)

A runtime state, while set, **overrides** the derived base state: a node
being recomputed shows ``evaluating`` even though its base flags still
read dirty (or error, on a retry).  :meth:`clear_runtime_state` falls
back to the derived base state.  Base flags change during dirty walks
and evaluation without any base-side notification, so state emission is
pull-based: :meth:`refresh_state` re-derives the badge and emits
``stateChanged`` only when it actually changed.  The worker never calls
these methods directly: it evaluates on its own thread and reports
plain ``(node_id, action)`` data through queued signals;
:class:`~_pva.controllers.dispatch.PassDispatch` is what calls
:meth:`set_runtime_state` / :meth:`clear_runtime_state` /
:meth:`refresh_state`, on the GUI thread, from that data.  The
GraphModel calls :meth:`refresh_state` too, from its own ``on_dirtied``
relay (a GUI-thread edit, not the worker).  :meth:`refresh_state` is the
pull point for *all* silently-mutating base state, not just the badge:
it also re-reads :attr:`has_cache` and emits ``cacheChanged`` on a
transition -- base mutates ``_cached`` with no notification of its own
(``store_cache`` / ``clear_cache`` / :meth:`~_pva.base.graph.Graph.
recheck_cache`), so the cache-presence dot is pull-based exactly like
the badge.
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from ..base.graph import Graph
from ..base.nodes.abc import Node
from .abc import BaseModel

__all__ = ["RUNTIME_STATES", "NodeModel"]

#: Worker-driven runtime states that override the derived base state.
RUNTIME_STATES: tuple[str, str] = ("evaluating", "pending")


class NodeModel(BaseModel):
    """Thin observable adapter over one base node.

    Parameters
    ----------
    node : Node
        The wrapped base node.
    parent : QObject, optional
        The usual Qt ownership parent.

    Notes
    -----
    Created and owned by the :class:`~_pva.models.graph.GraphModel`
    registry (``node_model(id)``); dropped when the node is removed.
    All setters delegate to base and emit only on an actual change.
    """

    titleChanged = Signal(str)
    positionChanged = Signal(float, float)
    #: The port-placement sides changed (input, output); emitted only
    #: on an actual change (:meth:`set_port_sides`).
    portSidesChanged = Signal(str, str)
    #: The effective state string (badge vocabulary above).
    stateChanged = Signal(str)
    #: The cache-override toggle (SCHEMA, "Caching policy"): ``auto`` <->
    #: ``always``, via :attr:`force_cache`.
    forceCacheChanged = Signal(bool)
    #: Whether the node currently holds a cached payload (pull-based,
    #: see :meth:`refresh_state`).
    cacheChanged = Signal(bool)
    #: The set of drawn input ports changed (a catalog port was added or
    #: removed, SCHEMA § parameter ports, or a quiet port appeared or
    #: disappeared): the card must rebuild its input dots.  Emitted by
    #: :meth:`notify_ports_changed` and :meth:`refresh_ports`; carries no
    #: payload -- the observer re-reads :meth:`visible_inputs`.
    portsChanged = Signal()

    def __init__(
        self,
        node: Node,
        parent: QObject | None = None,
        *,
        graph: Graph | None = None,
    ) -> None:
        super().__init__(node, parent)
        self._graph = graph
        self._last_ports: tuple[str, ...] = self.visible_inputs()
        self._runtime_state: str | None = None
        self._last_badge: str = self._derive_badge()
        self._last_has_cache: bool = node.has_cache

    # -- identity ------------------------------------------------------------

    @property
    def node_id(self) -> int:
        """The wrapped node's immutable id."""
        return self.base.id

    # -- display attributes (model setters are the GUI write path) -----------

    @property
    def title(self) -> str:
        """The node's editable display title."""
        return self.base.title

    @title.setter
    def title(self, value: str) -> None:
        if value == self.base.title:
            return
        self.base.title = value
        self._emit("titleChanged", value)

    @property
    def position(self) -> tuple[float, float]:
        """The node's canvas position ``(x, y)``."""
        return self.base.position

    def set_position(self, x: float, y: float) -> None:
        """Move the node to ``(x, y)``; emits ``positionChanged``."""
        pos = (float(x), float(y))
        if pos == self.base.position:
            return
        self.base.position = pos
        self._emit("positionChanged", *pos)

    @property
    def input_side(self) -> str:
        """The input ports' placement side (``'left'`` | ``'top'`` |
        ``'right'`` | ``'bottom'``)."""
        return self.base.input_side

    @property
    def output_side(self) -> str:
        """The output port's placement side (``'left'`` | ``'top'`` |
        ``'right'`` | ``'bottom'``)."""
        return self.base.output_side

    @property
    def port_sides(self) -> dict[str, str]:
        """A copy of the per-input side overrides (input name -> side)."""
        return dict(self.base.port_sides)

    def effective_input_side(self, name: str) -> str:
        """The side input ``name`` sits on (its override, else
        :attr:`input_side`)."""
        return self.base.effective_input_side(name)

    def set_port_side(self, name: str, side: str) -> None:
        """Place input ``name`` on ``side``; emits ``portSidesChanged``
        only on an actual change.

        Raises
        ------
        ValueError
            If ``side`` is illegal or ``name`` is not an input
            (``Node.set_port_side``).
        """
        if side == self.base.effective_input_side(name):
            # Still validate the request so a bad name or side never
            # succeeds silently.
            self.base.validate_port_side(name, side)
            return
        self.base.set_port_side(name, side)
        self._emit("portSidesChanged", self.base.input_side, self.base.output_side)

    @property
    def supports_port_sides(self) -> bool:
        """Whether this node's card honors per-node port placement
        (``False`` for a Plotter's fixed circular card)."""
        return self.base.supports_port_sides

    def set_port_sides(self, input_side: str, output_side: str) -> None:
        """Move the ports to ``(input_side, output_side)``; emits
        ``portSidesChanged`` only on an actual change.

        Raises
        ------
        ValueError
            If either side is not a legal port side (``Node.
            set_port_sides``).
        """
        if (input_side, output_side) == (
            self.base.input_side,
            self.base.output_side,
        ) and not self.base.port_sides:
            return
        self.base.set_port_sides(input_side, output_side)
        self._emit("portSidesChanged", input_side, output_side)

    @property
    def exposed_ports(self) -> tuple[str, ...]:
        """Read-through to :attr:`~_pva.base.nodes.abc.Node.exposed_ports`
        (SCHEMA § parameter ports)."""
        return self.base.exposed_ports

    def visible_inputs(self) -> tuple[str, ...]:
        """The input port names the card draws, in ``inputs`` order
        (:meth:`~_pva.base.graph.Graph.visible_inputs`); every input
        when this model has no graph (a standalone model)."""
        graph = self._graph
        if graph is None or self.base.id not in graph:
            return tuple(self.base.inputs)
        return graph.visible_inputs(self.base.id)

    def notify_ports_changed(self) -> None:
        """Emit ``portsChanged`` (``GraphModel.set_port_exposed`` -- a
        port was just exposed, unexposed, pinned or unpinned by base,
        unconditionally: the caller already checked the exposure
        actually changed)."""
        self._last_ports = self.visible_inputs()
        self._emit("portsChanged")

    def refresh_ports(self) -> None:
        """Re-derive :meth:`visible_inputs`; emit ``portsChanged`` iff
        the tuple changed (a quiet port became relevant, was wired or
        unwired).  Pull-based like :meth:`refresh_state`."""
        ports = self.visible_inputs()
        if ports != self._last_ports:
            self._last_ports = ports
            self._emit("portsChanged")

    # -- state / badge -------------------------------------------------------

    @property
    def badge(self) -> str:
        """The effective state string, runtime override first.

        One of ``'evaluating'`` | ``'pending'`` (runtime) or
        ``'error'`` | ``'dirty'`` | ``'clean'`` (derived from base).
        """
        return self._derive_badge()

    @property
    def runtime_state(self) -> str | None:
        """The runtime override (applied by ``PassDispatch``, from the
        worker's plain-data report), or None while base state rules."""
        return self._runtime_state

    def set_runtime_state(self, state: str) -> None:
        """Install a runtime state (``'evaluating'`` or ``'pending'``),
        overriding the derived base state.

        Raises
        ------
        ValueError
            If ``state`` is not a known runtime state.
        """
        if state not in RUNTIME_STATES:
            raise ValueError(
                f"unknown runtime state {state!r}; expected one of {RUNTIME_STATES}"
            )
        self._runtime_state = state
        self.refresh_state()

    def clear_runtime_state(self) -> None:
        """Drop the runtime override, falling back to the base state."""
        self._runtime_state = None
        self.refresh_state()

    def refresh_state(self) -> None:
        """Re-derive the badge and the cache indicator; emit
        ``stateChanged`` / ``cacheChanged`` iff either changed.

        Pull-based by design: base flags mutate silently during dirty
        walks and evaluation, so observers (GraphModel's dirty relay,
        ``PassDispatch`` applying the worker's plain-data report) call
        this after any base-state-affecting step.
        """
        badge = self._derive_badge()
        if badge != self._last_badge:
            self._last_badge = badge
            self._emit("stateChanged", badge)
        has_cache = self.base.has_cache
        if has_cache != self._last_has_cache:
            self._last_has_cache = has_cache
            self._emit("cacheChanged", has_cache)

    def _derive_badge(self) -> str:
        if self._runtime_state is not None:
            return self._runtime_state
        return self.base.state.value

    # -- cache policy (SCHEMA, "Caching policy") ------------------------------

    @property
    def force_cache(self) -> bool:
        """Whether the node's cache policy is forced to ``'always'``
        (the card's radio toggle) -- ``False`` while it is ``'auto'``
        (or ``'never'``, file-only)."""
        return self.base.cache_policy == "always"

    @force_cache.setter
    def force_cache(self, value: bool) -> None:
        value = bool(value)
        if value == self.force_cache:
            return
        self.base.cache_policy = "always" if value else "auto"
        self._emit("forceCacheChanged", value)

    @property
    def cache_pinned(self) -> bool:
        """True on a node whose class pins its cache policy (Snapshot,
        Accumulator, event holders) -- the card's radio renders
        muted-filled and inert."""
        return self.base.cache_policy_pinned is not None

    @property
    def has_cache(self) -> bool:
        """True while the node currently holds a cached payload."""
        return self.base.has_cache

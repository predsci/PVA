"""Node contracts: kinds, ports, node state, the Node ABC, family ABCs.

This module is the protocol floor of ``base/nodes/`` (SCHEMA, "Graph
Schema"): every concrete node family codes against these classes, and the
Graph (``base/graph.py``) drives them.

- :class:`Kind` names a payload's currency (+ optional subtype) and hosts
  the Rule 1 refinement rule (:meth:`Kind.matches`); :func:`kind_of` maps
  every payload type to its Kind.
- :class:`Port` is per-instance input-port state (accepted kinds, optional
  flag, per-port component selection, ``multi`` fan-in).  At most one
  connection per port is enforced by the Graph, not here -- except a
  ``multi`` port, whose occupancy check is skipped entirely (unlimited
  fan-in; evaluation passes a list of payloads in edge order).
- :class:`EventPort` names one of a node's outgoing event sources (SCHEMA,
  "Graph Schema"): a Plotter's pick/camera events leave the node as event
  ports, may loop back into the pipeline (event edges are sources, not
  computations, so they never close a data cycle), and are read by
  consumers as :meth:`Node.event_payload`.
- :class:`Node` is the abstract node: immutable unique id, type name,
  editable title, declared ports and parameters, a single output kind,
  declared events, dirty/error state, a cached-payload slot (retention
  *decisions* live in ``base/cache.py``), ``evaluate()``, ``dispose()``,
  and the generic ``handle_action`` / ``persistent_state`` hooks.
- Family ABCs refine the contract per SCHEMA's node tree:
  :class:`PrimitiveNode`, :class:`ConstructorNode`, :class:`FunctionNode`,
  :class:`GeneratorNode`, :class:`MaterializerNode`, :class:`LeafNode`.

Everything here is Qt-free and headless; the only outward hook is the
plain-callable ``on_changed`` slot the Graph subscribes to for the dirty
walk.
"""

from __future__ import annotations

import enum
import itertools
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, ClassVar, NoReturn

from ..audio import AudioSignal
from ..dataset import GridDataset, StackDataset, SurfaceDataset, VolumeDataset
from ..engines.abc import Engine
from ..errors import EvaluationError, ValidationError
from ..mesh import MeshDataset, from_mesh
from ..param_ports import wired_value_for
from ..params import PORTABLE_KINDS, ParamKind, Parameter, ParameterSet
from ..primitives import Array, Number, TimeStamp
from ..render import CameraSpec, RenderSpec

__all__ = [
    "CURRENCIES",
    "CACHE_POLICIES",
    "INPUT_SIDES",
    "OUTPUT_SIDES",
    "Kind",
    "kind_of",
    "Port",
    "PortGroup",
    "EventPort",
    "NodeState",
    "Node",
    "PrimitiveNode",
    "ConstructorNode",
    "FunctionNode",
    "GeneratorNode",
    "MaterializerNode",
    "LeafNode",
]

#: The data-edge currencies (SCHEMA, "Graph Schema"): ``render`` is the
#: scene-terminal currency (Plot/Camera output, consumable only by a
#: Plotter, Rule 2).
CURRENCIES: tuple[str, str, str, str] = (
    "primitive",
    "dataset",
    "generator",
    "render",
)

#: Legal per-node cache policies (SCHEMA, "Caching policy").
CACHE_POLICIES: tuple[str, str, str] = ("auto", "always", "never")

#: Legal port-placement sides (SCHEMA, "Node representation"): any of
#: the four card edges, for either an input or the output -- not
#: constrained to a left-input, right-output split (see
#: :meth:`Node.set_port_sides`).
INPUT_SIDES: tuple[str, str, str, str] = ("left", "top", "right", "bottom")
OUTPUT_SIDES: tuple[str, str, str, str] = INPUT_SIDES


# ---------------------------------------------------------------------------
# Kinds
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Kind:
    """A payload kind: currency plus optional refining subtype.

    Kinds are used by Rule 1 edge validation: an input port declares a
    set of accepted Kinds, and an edge is legal iff the source's output
    kind matches one of them.

    Parameters
    ----------
    currency : str
        One of ``'primitive'`` | ``'dataset'`` | ``'generator'`` |
        ``'render'``.
    subtype : str, optional
        The refinement (``'number'`` / ``'array'`` / ``'time'`` /
        ``'audio'`` for primitives;
        ``'grid'`` / ``'stack'`` / ``'surface'`` / ``'volume'`` for
        datasets; ``'reader'`` / ``'tracer'`` / ``'spacecraft'`` for
        generators; ``'actor'`` / ``'camera'`` for render).  ``None`` on
        an *accepted* kind means "any subtype of this currency".
    """

    currency: str
    subtype: str | None = None

    def __post_init__(self) -> None:
        if self.currency not in CURRENCIES:
            raise ValidationError(
                f"unknown currency {self.currency!r}; expected one of {CURRENCIES}"
            )
        if self.subtype is not None and not isinstance(self.subtype, str):
            raise ValidationError(
                f"subtype must be a str or None; got {self.subtype!r}"
            )

    def matches(self, payload_kind: Kind) -> bool:
        """Rule 1 refinement: does this *accepted* kind admit a payload?

        Parameters
        ----------
        payload_kind : Kind
            The kind of the offered payload (a source's output kind).

        Returns
        -------
        bool
            True iff the currencies are equal and this kind's subtype is
            ``None`` (any subtype) or equal to the payload's.
        """
        return self.currency == payload_kind.currency and (
            self.subtype is None or self.subtype == payload_kind.subtype
        )

    def __str__(self) -> str:
        if self.subtype is None:
            return self.currency
        return f"{self.currency}({self.subtype})"


def kind_of(payload: object) -> Kind:
    """Map a payload object to its :class:`Kind`.

    Parameters
    ----------
    payload : object
        A payload value: `Number`, `Array`, `AudioSignal`, `MeshDataset`,
        `GridDataset`, `StackDataset` / `FieldLines` / `SurfaceDataset`,
        `VolumeDataset`, or an `Engine` handle.  A `FileRef` is never a
        payload (Stage b, "readers as primitives") — it is the Reader
        engines' internal path identity only, never carried on a wire.

    Returns
    -------
    Kind
        ``primitive(number|array|time|audio)``, ``dataset(mesh)``,
        ``dataset(grid)``, ``dataset(stack)``, ``dataset(surface)``,
        ``dataset(volume)``, or ``generator(<engine subtype>)``.

    Raises
    ------
    ValidationError
        If ``payload`` is not a recognized payload type.
    """
    if isinstance(payload, Number):
        return Kind("primitive", "number")
    if isinstance(payload, Array):
        return Kind("primitive", "array")
    if isinstance(payload, TimeStamp):
        return Kind("primitive", "time")
    if isinstance(payload, AudioSignal):
        return Kind("primitive", "audio")
    if isinstance(payload, MeshDataset):  # checked before the array datasets
        return Kind("dataset", "mesh")
    if isinstance(payload, VolumeDataset):  # checked before GridDataset
        return Kind("dataset", "volume")
    if isinstance(payload, GridDataset):
        return Kind("dataset", "grid")
    if isinstance(payload, SurfaceDataset):  # checked before StackDataset
        return Kind("dataset", "surface")
    if isinstance(payload, StackDataset):  # FieldLines included
        return Kind("dataset", "stack")
    if isinstance(payload, Engine):
        return Kind("generator", type(payload).subtype)
    if isinstance(payload, RenderSpec):
        return Kind("render", "actor")
    if isinstance(payload, CameraSpec):
        return Kind("render", "camera")
    raise ValidationError(
        f"{type(payload).__name__} is not a payload type; expected Number, "
        "Array, TimeStamp, AudioSignal, MeshDataset, GridDataset, StackDataset, "
        "FieldLines, SurfaceDataset, VolumeDataset, Engine, RenderSpec, "
        "or CameraSpec"
    )


# ---------------------------------------------------------------------------
# Ports
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Port:
    """Per-instance input-port state.

    Parameters
    ----------
    name : str
        The port name; keys the node's ``inputs`` dict and the
        ``inputs`` mapping handed to :meth:`Node.evaluate`.
    accepted : tuple of Kind
        The kinds this port accepts (Rule 1).
    optional : bool, optional
        A port marked optional works unconnected, falling back to the
        node's parameters.  Default False.
    component : str or None, optional
        The per-port component CHOICE of the Binary Functions (SCHEMA,
        Functions): which component of an incoming dataset this port
        addresses.  ``None`` means the whole payload / the default
        component.
    shadows : tuple of str, optional
        Parameter names this port shadows (SCHEMA, Parameter
        dictionaries): while the port is connected, the Graph disables
        these parameters — they are excluded from the forwarded dict —
        and re-enables them when the port disconnects (the tracer
        materializers' ``lps`` port shadows ``n`` / ``r``).
    multi : bool, optional
        Unlimited fan-in (the Plotter's ``scene`` port): the Graph's
        Rule 3 occupancy check is skipped for this port and evaluation
        hands the node a **list** of upstream payloads, in edge order,
        instead of a single value.  Default False (at most one
        connection).
    doc : str, optional
        A short description shown in the port's hover tooltip
        (``f"{identifier} — {doc}"``, ``views/canvas/node_item.py``
        ``port_tooltip``); blank when unset.  Default "".
    drives : str or None, optional
        The parameter name this port drives while connected (SCHEMA §
        parameter ports) -- set only on an auto-generated drive port
        (:meth:`Node._param_ports`); ``None`` for every ordinary port.
        Implies ``optional=True``; defaults ``shadows`` to ``(drives,)``
        when unset, and requires ``drives`` be a member of ``shadows``
        otherwise; rejected together with ``multi``.
    components : tuple of (str or None), optional
        Per-edge component selection on a ``multi`` port (the
        Plotter's ``scene`` is the sole shipped example): one entry
        per current producer edge, in the same
        order :meth:`~_pva.base.graph.Graph._gather_inputs` hands the
        node its payload list -- ``None`` at an index means that edge
        addresses the whole payload. Maintained by the Graph
        (:meth:`~_pva.base.graph.Graph._notify_input_kinds`) on every
        connect/disconnect/remove_node touching this port; meaningless
        (and left empty) on a non-``multi`` port, whose single
        selection is :attr:`component` instead. Default ``()``.
    label : str, optional
        The pane group title used when this port is catalog-eligible
        (:class:`PortGroup`, ``Node.port_groups``): a blank default
        (the common case) humanizes :attr:`name` instead
        (``name.replace("_", " ").title()``); meaningless on a fixed
        (never-catalog) port. Default "".
    resolves_component : bool, optional
        True when the node reads this port's component selection itself
        (:attr:`component`, a MULTICHOICE ``target`` or a CHOICE
        ``component`` parameter) and must therefore receive the whole
        upstream payload.  On any other non-``multi`` port a component
        edge is extracted by the Graph before the node sees it.  Rejected
        together with ``multi`` (a ``multi`` port's per-edge selection is
        :attr:`components`).  Default False.
    quiet : bool or None, optional
        True when the port stays off the card, the group boundary and
        the pane's connection dots until it is relevant, connected or
        pinned (:meth:`Node.visible_ports`,
        :meth:`~_pva.base.graph.Graph.visible_inputs`).  Presentation
        only: a quiet port is an ordinary member of ``Node.inputs``.
        ``None`` (the default) resolves at construction to
        ``optional and not shadows and drives is None``; pass ``False``
        to keep an optional port always visible.

    Notes
    -----
    At most one connection per port is enforced by the Graph, not here.
    """

    name: str
    accepted: tuple[Kind, ...]
    optional: bool = False
    component: str | None = None
    shadows: tuple[str, ...] = field(default_factory=tuple)
    multi: bool = False
    doc: str = ""
    drives: str | None = None
    components: tuple[str | None, ...] = field(default_factory=tuple)
    label: str = ""
    resolves_component: bool = False
    quiet: bool | None = None

    def __post_init__(self) -> None:
        self.accepted = tuple(self.accepted)
        self.shadows = tuple(self.shadows)
        self.components = tuple(self.components)
        if not self.accepted:
            raise ValidationError(f"port {self.name!r} must accept at least one kind")
        if self.resolves_component and self.multi:
            raise ValidationError(
                f"port {self.name!r}: a multi port cannot resolve components "
                "itself (its per-edge selection is `components`)"
            )
        if self.drives is not None:
            if self.multi:
                raise ValidationError(
                    f"port {self.name!r}: a drive port cannot be multi"
                )
            self.optional = True
            if not self.shadows:
                self.shadows = (self.drives,)
            if self.drives not in self.shadows:
                raise ValidationError(
                    f"port {self.name!r}: drives={self.drives!r} must be a "
                    f"member of shadows {self.shadows!r}"
                )
        if self.quiet is None:
            self.quiet = bool(
                self.optional and not self.shadows and self.drives is None
            )

    def accepts(self, payload_kind: Kind) -> bool:
        """True iff any accepted kind matches ``payload_kind`` (Rule 1)."""
        return any(kind.matches(payload_kind) for kind in self.accepted)

    def admits(self, payload_kind: Kind) -> bool:
        """True iff ``payload_kind`` matches an accepted kind directly or
        after an adaptation (:func:`~_pva.base.adapters.admits`)."""
        from ..adapters import admits

        return admits(self.accepted, payload_kind)


def _param_port_kinds(kind: ParamKind) -> tuple[Kind, ...]:
    """The accepted :class:`Kind`\\ s for a numeric parameter's
    auto-generated drive port (SCHEMA § parameter ports): INT/FLOAT
    accept a bare number, RANGE/INTRANGE/VECTOR a bare array, DATETIME
    a `TimeStamp`.  The port still declares a bare primitive; the
    adapter step (:mod:`~_pva.base.adapters`) is what lets a dataset or
    a one-element array reach it."""
    if kind in (ParamKind.INT, ParamKind.FLOAT):
        return (Kind("primitive", "number"),)
    if kind in (
        ParamKind.RANGE,
        ParamKind.INTRANGE,
        ParamKind.VECTOR,
        ParamKind.INTVECTOR,
    ):
        return (Kind("primitive", "array"),)
    if kind is ParamKind.DATETIME:
        return (Kind("primitive", "time"),)
    raise ValidationError(f"{kind.name} is not a portable parameter kind")


@dataclass(frozen=True, slots=True)
class PortGroup:
    """One catalog port's parameter-pane projection (SCHEMA § parameter
    ports, :meth:`Node.port_groups`): the port name, the subset of this
    node's *declared* parameters it shadows, whether it is currently
    exposed, its display label, and its tooltip doc.

    A single-``params`` group renders as one parameter row with an
    inline ⊕/⊖ button beside it (an auto-generated drive port, or a
    hand-declared port shadowing exactly one parameter); a
    multi-``params`` group (Tracer ``lps`` -> ``n``/``r``, Camera
    ``pos`` -> ``position``, ...) renders as one padded card titled
    ``f"{label} (...)"`` with the button on its header instead
    (``views/panes.py``).

    Attributes
    ----------
    port : str
        The catalog port's name (keys :meth:`Node.port_catalog`).
    params : tuple of str
        ``port``'s ``shadows``, narrowed to names this node actually
        declares (:attr:`~_pva.base.params.ParameterSet.declared`) --
        non-empty for a catalog port (every catalog port has non-empty
        ``shadows``) and empty for a quiet port, which shadows nothing.
    exposed : bool
        True iff ``port`` is currently present in ``Node.inputs``; for
        a quiet port (:meth:`Node.quiet_port_groups`), which is always
        present, True iff it is pinned visible.
    connected : bool
        True iff ``port`` is exposed *and* an edge is actually feeding
        it (SCHEMA § parameter ports, "port"/"linked"
        captions).  Derived Qt-free, with no ``Graph`` reference, from
        what the node already knows: ``exposed and any(not
        params[n].enabled for n in group.params)``.  This is sound
        because ``ParameterSet.disable``/``enable`` are called only by
        ``Graph.connect``/``Graph._release_shadows``/``Node.
        unexpose_port`` to shadow/un-shadow a parameter while its
        catalog port carries a producer, and a catalog port's shadowed
        parameters are exclusively its own (no two ports ever share a
        shadowed parameter) -- so "any shadowed param disabled" can
        only mean "this port has a producer wired to it".  False
        whenever ``exposed`` is False (an unexposed port is never
        connected) or ``params`` is empty (nothing to have been
        disabled).
    label : str
        The group's display title -- ``Port.label`` verbatim, or the
        humanized port name when blank.
    doc : str
        The port's tooltip text (``Port.doc`` verbatim).
    """

    port: str
    params: tuple[str, ...]
    exposed: bool
    connected: bool
    label: str
    doc: str


@dataclass(frozen=True, slots=True)
class EventPort:
    """A named event source on a node's right side (the Plotter's
    ``pick_point`` / ``pick_mesh`` / ``camera``).

    Event ports are sources, not computations (Rule 3): an edge from an
    event port may legally close a visual loop back into the pipeline.
    The Graph stores each firing's payload (:meth:`Node.emit_event`) and
    an event edge's consumer reads it via :meth:`Node.event_payload`
    instead of running the source node's ``evaluate``.

    Parameters
    ----------
    name : str
        The event name (keys :attr:`Node.events` and the ``src_port``
        of edges leaving it).
    kind : Kind
        The kind of payload this event fires — an event edge's Rule 1
        check uses this instead of the owning node's ``output_kind()``.
        For a polymorphic event this stays the broadest kind (port
        coloring, Rule 2 currency checks).
    doc : str, optional
        A short description shown in the event dot's hover tooltip
        (see :class:`Port`'s ``doc``).  Default "".
    kinds : tuple of Kind, optional
        Every payload kind the event may fire, mirroring
        :meth:`Node.output_kinds`: Rule 1 accepts an event edge when
        *any* of them matches the destination port.  Default ``None``
        (the event fires exactly ``kind``).
    """

    name: str
    kind: Kind
    doc: str = ""
    kinds: tuple[Kind, ...] | None = None

    def candidates(self) -> tuple[Kind, ...]:
        """Every kind this event may fire: ``kinds`` when given, else
        ``(kind,)``."""
        return self.kinds or (self.kind,)


# ---------------------------------------------------------------------------
# Node state
# ---------------------------------------------------------------------------


class NodeState(enum.Enum):
    """The badge vocabulary (SCHEMA, "Execution model").

    The base node stores only DIRTY/CLEAN plus an error message; the
    ``'evaluating'`` / ``'pending'`` runtime states are driven
    externally by the evaluation worker (``models/node.py``,
    ``RUNTIME_STATES``) and are not represented here.
    """

    CLEAN = "clean"
    DIRTY = "dirty"
    ERROR = "error"


#: Sentinel distinguishing "no cached payload" from a cached ``None``.
_UNSET: Any = object()


# ---------------------------------------------------------------------------
# Node ABC
# ---------------------------------------------------------------------------


class Node(ABC):
    """The abstract graph node.

    Parameters
    ----------
    title : str, optional
        User-editable display name; defaults to the class ``type_name``.

    Attributes
    ----------
    type_name : str
        Class variable: the node type as it appears in the Nodes menu.
        Defaults to the class name; ``register_node`` may override it.
    title : str
        The editable display title (renaming is display-only and never
        dirties anything).
    inputs : dict of str to Port
        The *fixed* ports -- required, or optional-without-shadows
        (Plot's ``colors``, Read's ``lps``) -- plus whichever catalog
        ports are currently *exposed* (SCHEMA § parameter ports,
        :meth:`expose_port`/:meth:`unexpose_port`); keyed by name, in
        display order (fixed ports first, then exposed catalog ports
        in catalog declaration order).
    params : ParameterSet
        The node's editable state (from :meth:`declare_params`); every
        successful edit fires :attr:`on_changed`.
    on_changed : callable or None
        The single Qt-free hook slot the Graph subscribes to for the
        dirty walk; called as ``on_changed(node, parameter)``.  A params
        change fires the hook but does **not** dirty the node here — the
        Graph decides.

    Notes
    -----
    A new node starts dirty: it has never evaluated.  The cached-payload
    slot is storage only; retention decisions live in ``base/cache.py``.
    """

    __slots__ = (
        "_id",
        "title",
        "inputs",
        "_catalog",
        "_pinned",
        "events",
        "params",
        "_dirty",
        "_error",
        "_cache_policy",
        "_cached",
        "_event_payloads",
        "on_changed",
        "on_event",
        "position",
        "input_side",
        "output_side",
        "port_sides",
    )

    #: The node type as shown in the Nodes menu; set by ``register_node``
    #: or defaulted to the class name by ``__init_subclass__``.
    type_name: ClassVar[str] = "Node"

    #: Whether this node's card supports per-node port-side placement
    #: (the canvas bar's Inputs/Outputs combos, SCHEMA "Node
    #: representation").  ``PlotterNode`` overrides this ``False``: its
    #: circular card keeps fixed 9/3 o'clock ports regardless of
    #: :attr:`input_side` / :attr:`output_side` (which still exist and
    #: default normally -- only the *display* is exempt).
    supports_port_sides: ClassVar[bool] = True

    #: Whether eligible numeric parameters grow an auto-generated drive
    #: **catalog** port (SCHEMA § parameter ports, :meth:`_param_ports`)
    #: -- opt-in, via :meth:`expose_port`, not automatically present in
    #: :attr:`inputs`. :class:`PrimitiveNode` and :class:`PlotterNode`
    #: set this False -- a primitive declares no input ports at all,
    #: and the Plotter's circular card keeps only its fixed ``scene``
    #: port.
    auto_param_ports: ClassVar[bool] = True

    #: Whether a parameter edit dirties this node (and its descendants).
    #: Render-only nodes (Plot) set this False: their edits redraw the
    #: actor and never dirty the graph (SCHEMA, "Invalidation and
    #: evaluation", Non-events).  Honored by the Graph's ``on_changed``
    #: subscription; upstream dirtying is unaffected.
    dirties_on_edit: ClassVar[bool] = True

    #: Subclass override: pins :attr:`cache_policy` to this value
    #: (Snapshot / Accumulator: ``'always'`` -- the payload/entries
    #: *are* the node's identity, not a derived, freely-droppable
    #: cache).  ``None`` (the default) leaves the policy settable.
    cache_policy_pinned: ClassVar[str | None] = None

    #: Template-save policy for a node holding captured state
    #: (``persistent_state()`` is not ``None`` -- ``base/templates.py``
    #: ``template_from_graph``).  ``"refuse"`` (the default, kept by
    #: Snapshot): a template cannot capture this node while it holds
    #: state -- saving the whole selection is refused.  ``"discard"``
    #: (Event holders, Accumulator): the node saves as a fresh,
    #: unfired/empty instance, its captured state silently dropped.
    template_state: ClassVar[str] = "refuse"

    #: Monotonically increasing id source, shared by all node classes.
    _ids: ClassVar[Iterator[int]] = itertools.count()
    #: Highest id issued (or advanced past) so far.
    _last_id: ClassVar[int] = -1

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "type_name" not in cls.__dict__:
            cls.type_name = cls.__name__

    def __init__(self, title: str | None = None) -> None:
        self._id = next(Node._ids)
        Node._last_id = self._id
        self.title = title if title is not None else type(self).type_name
        inputs: dict[str, Port] = {}
        catalog: dict[str, Port] = {}
        for port in self.declare_ports():
            if port.name in inputs or port.name in catalog:
                raise ValidationError(
                    f"{type(self).__name__}: duplicate port name {port.name!r}"
                )
            if port.optional and port.shadows:
                # A hand-declared optional+shadows port (Tracer ``lps``,
                # Camera ``pos``, ...): catalog-eligible, opt-in via
                # ``expose_port`` -- never present in ``inputs`` at
                # construction (SCHEMA § parameter ports).
                if port.multi:
                    raise ValidationError(
                        f"{type(self).__name__}: port {port.name!r} cannot "
                        "be both multi and catalog-eligible (optional+"
                        "shadows)"
                    )
                catalog[port.name] = port
            else:
                inputs[port.name] = port
        self.inputs = inputs
        self._catalog = catalog
        self._pinned: set[str] = set()
        events: dict[str, EventPort] = {}
        for event in self.declare_events():
            if event.name in events:
                raise ValidationError(
                    f"{type(self).__name__}: duplicate event name {event.name!r}"
                )
            events[event.name] = event
        self.events = events
        self._event_payloads: dict[str, Any] = {}
        self.on_event: Callable[[Node, str, Any, frozenset[int] | None], None] | None = (
            None
        )
        self.params = self.declare_params()
        self.params.on_change(self._on_param_change)
        if type(self).auto_param_ports:
            for port in self._param_ports():
                self._catalog[port.name] = port
        self._dirty = True  # a new node has never evaluated
        self._error: str | None = None
        self._cache_policy = "auto"
        self._cached: Any = _UNSET
        self.on_changed: Callable[[Node, Parameter], None] | None = None
        #: Canvas position, display-only; stored in the session file.
        self.position: tuple[float, float] = (0.0, 0.0)
        #: Port placement, display-only; stored in the session file
        #: (:func:`~_pva.base.session.node_recipe`'s ``ports`` key).
        self.input_side: str = "left"
        self.output_side: str = "right"
        #: Per-input side overrides (input port name -> side); an input
        #: not named here sits on :attr:`input_side`.  Stored in the
        #: session file's ``port_sides`` node key.
        self.port_sides: dict[str, str] = {}

    # -- identity ----------------------------------------------------------

    @property
    def id(self) -> int:
        """The immutable unique integer id (referenced by all edge kinds)."""
        return self._id

    def restore_id(self, saved: int) -> None:
        """Replace this node's id with a saved one (session loading only).

        Ids are preserved verbatim across save/load; after restoring,
        the class counter is advanced past ``saved`` so newly created
        nodes never collide.
        """
        self._id = saved
        Node.advance_ids(saved)

    @classmethod
    def advance_ids(cls, past: int) -> None:
        """Advance the id counter so every future id is greater than ``past``.

        For the session loader: after recreating saved nodes with
        preserved ids, bump the counter past the highest loaded id so new
        nodes never collide.  A ``past`` at or below the counter's
        current position is a no-op.

        Parameters
        ----------
        past : int
            The id to advance beyond.
        """
        if past > Node._last_id:
            Node._ids = itertools.count(past + 1)
            Node._last_id = past

    # -- display attributes --------------------------------------------------

    def set_port_sides(self, input_side: str, output_side: str) -> None:
        """Set :attr:`input_side` / :attr:`output_side` (display-only;
        the canvas bar's Inputs/Outputs combos, session/template
        restore, and the GUI add-node default all call this).  Clears
        every per-port override (:attr:`port_sides`).

        Raises
        ------
        ValueError
            If either side is not one of :data:`INPUT_SIDES` /
            :data:`OUTPUT_SIDES`.
        """
        if input_side not in INPUT_SIDES:
            raise ValueError(
                f"input_side must be one of {INPUT_SIDES}; got {input_side!r}"
            )
        if output_side not in OUTPUT_SIDES:
            raise ValueError(
                f"output_side must be one of {OUTPUT_SIDES}; got {output_side!r}"
            )
        self.input_side = input_side
        self.output_side = output_side
        self.port_sides = {}

    def effective_input_side(self, name: str) -> str:
        """The side input ``name`` sits on: its per-port override, else
        :attr:`input_side`."""
        return self.port_sides.get(name, self.input_side)

    def set_port_side(self, name: str, side: str) -> None:
        """Place input ``name`` on ``side`` regardless of
        :attr:`input_side` (display-only).  :meth:`set_port_sides`
        clears every such override.

        Raises
        ------
        ValueError
            If ``side`` is not one of :data:`INPUT_SIDES`, ``name`` is
            neither an input nor a catalog port, or this node type does
            not support port sides (:attr:`supports_port_sides`).
        """
        self.validate_port_side(name, side)
        self.port_sides[name] = side

    def validate_port_side(self, name: str, side: str) -> None:
        """The checks :meth:`set_port_side` applies, without storing
        anything -- so a caller that would otherwise skip a redundant
        request can still refuse a bad one.

        Raises
        ------
        ValueError
            As for :meth:`set_port_side`.
        """
        if not self.supports_port_sides:
            raise ValueError(f"{self.type_name} does not support port sides")
        if side not in INPUT_SIDES:
            raise ValueError(f"side must be one of {INPUT_SIDES}; got {side!r}")
        if name not in self.inputs and name not in self._catalog:
            raise ValueError(f"{self.type_name} has no input port {name!r}")

    # -- declaration hooks -------------------------------------------------

    def declare_ports(self) -> Iterable[Port]:
        """Declare the input ports, in display order.  Default: none."""
        return ()

    def declare_events(self) -> tuple[EventPort, ...]:
        """Declare the event ports, in display order.  Default: none."""
        return ()

    def declare_params(self) -> ParameterSet:
        """Declare the parameter set.  Default: empty."""
        return ParameterSet()

    def legacy_params(self, saved: Mapping[str, Any]) -> dict[str, Any]:
        """Translate the parameter map an older session saved.

        A node's one chance to rename, rewrite, or drop keys and values
        an earlier layout wrote before the session loader checks them
        against the declared parameters; every key returned must be
        declared.  Default: the map unchanged.
        """
        return dict(saved)

    def legacy_port(self, name: str) -> str:
        """Map an input port name an older session wrote onto the
        current one.

        A node's chance to translate a renamed port; the session loader
        applies it to saved edge destinations and ``exposed`` names
        before checking them against the catalog.  Default: ``name``
        unchanged.
        """
        return name

    def visible_params(self) -> tuple[str, ...] | None:
        """The declared parameter names currently shown in the form.

        ``None`` (the default) means "every declared parameter is
        visible" -- the common case.  A node whose relevant parameters
        depend on another parameter's value (Conditionals' ``condition``,
        SCHEMA § Functions) overrides this to return the subset that
        applies right now.

        Visibility is presentation-only: a hidden parameter keeps its
        current value, is still saved/restored by the session, and still
        forwards to ``evaluate`` like any other enabled parameter -- only
        the parameter form's row list changes.  Passthrough ("advanced")
        rows are never affected; this governs the declared layer only.
        """
        return None

    # -- output ------------------------------------------------------------

    @abstractmethod
    def output_kind(self) -> Kind | None:
        """The kind of this node's single output.

        A method, not an attribute: some nodes' output kind depends on
        their parameters (e.g. a Reader routine's ``scales`` option).
        Leaves return ``None`` — they have no output.  Stays the
        *broadest* kind even on a node overriding :meth:`output_kinds`
        (port coloring reads this one).
        """

    def output_kinds(self) -> tuple[Kind, ...]:
        """Every kind this node's output may take (Rule 1, polymorphic
        output).

        Default: a one-element tuple wrapping :meth:`output_kind`, or
        the empty tuple for a Leaf (whose ``output_kind()`` is
        ``None``).  A node whose output kind depends on its *input*
        payload (Unary/Binary/Reducer/Calculus/Replace/Replace Where/
        Apply) overrides this with every kind the evaluated payload
        could take; the Graph's Rule 1 then accepts an edge when *any*
        candidate kind matches the destination port.  Evaluate-time
        type checks remain the precise guard, exactly as before --
        this only widens which edges may be *drawn*.
        """
        kind = self.output_kind()
        return () if kind is None else (kind,)

    # -- state -------------------------------------------------------------

    @property
    def dirty(self) -> bool:
        """True while the node's payload is out of date (or never made)."""
        return self._dirty

    @property
    def error(self) -> str | None:
        """The last evaluation error message, or None."""
        return self._error

    @property
    def state(self) -> NodeState:
        """The badge state derived from stored flags.

        ERROR while an error message is set, else DIRTY/CLEAN from the
        dirty flag.  The worker-driven runtime states (``'evaluating'``,
        ``'pending'``) are never derived here.
        """
        if self._error is not None:
            return NodeState.ERROR
        return NodeState.DIRTY if self._dirty else NodeState.CLEAN

    def mark_dirty(self) -> None:
        """Set the dirty flag, dropping the cache and clearing the error.

        This is the node-local half only — the transitive walk over
        descendants lives in the Graph.
        """
        self._dirty = True
        self.clear_cache()
        self._error = None

    def mark_clean(self) -> None:
        """Clear the dirty flag (and any error) after a successful
        evaluation."""
        self._dirty = False
        self._error = None

    def mark_error(self, message: str) -> None:
        """Record a failed evaluation, and set the dirty flag.

        Error implies dirty (SCHEMA, "Invalidation and evaluation",
        Failure): a node with no valid payload behind it must not read
        as clean, even when it was clean going into the failed
        evaluation.
        """
        self._error = message
        self._dirty = True

    # -- cache storage -----------------------------------------------------

    @property
    def cache_policy(self) -> str:
        """The retention policy: ``'auto'`` | ``'always'`` | ``'never'``.

        Pinned to :attr:`cache_policy_pinned` on a subclass that sets
        it (Snapshot / Accumulator: the payload *is* the node's
        identity, not a freely-droppable cache) -- the getter always
        returns the pinned value and the setter raises on anything
        else.
        """
        pinned = self.cache_policy_pinned
        return pinned if pinned is not None else self._cache_policy

    @cache_policy.setter
    def cache_policy(self, value: str) -> None:
        pinned = self.cache_policy_pinned
        if pinned is not None:
            if value != pinned:
                raise ValidationError(
                    f"{type(self).__name__}'s cache policy is pinned to {pinned!r}"
                )
            return
        if value not in CACHE_POLICIES:
            raise ValidationError(
                f"unknown cache policy {value!r}; expected one of {CACHE_POLICIES}"
            )
        self._cache_policy = value

    @property
    def has_cache(self) -> bool:
        """True while a payload is stored (a cached ``None`` counts)."""
        return self._cached is not _UNSET

    @property
    def cached_payload(self) -> Any:
        """The stored payload, or None when nothing is stored."""
        return None if self._cached is _UNSET else self._cached

    def store_cache(self, payload: Any) -> None:
        """Store a payload.  Storage only — whether to call this is the
        cache policy's decision (``base/cache.py``)."""
        self._cached = payload

    def clear_cache(self) -> None:
        """Drop the stored payload, if any."""
        self._cached = _UNSET

    # -- events --------------------------------------------------------------

    def event_payload(self, name: str) -> Any:
        """The last payload ``name`` fired with, or ``None`` if it has
        never fired.

        Raises
        ------
        ValidationError
            If ``name`` is not one of this node's declared events.
        """
        if name not in self.events:
            raise ValidationError(f"{type(self).__name__}: no event named {name!r}")
        return self._event_payloads.get(name)

    def emit_event(
        self, name: str, payload: Any, *, targets: frozenset[int] | None = None
    ) -> None:
        """Fire event ``name`` with ``payload``.

        Stores the payload (so a later :meth:`event_payload` read — or a
        fresh evaluation pass — sees it, as the informational
        latest-per-name value) and calls the graph's ``on_event`` hook,
        which delivers the payload and dirties the targeted consumers
        (chorded pickers).

        Parameters
        ----------
        targets : frozenset of int, optional
            The consumer node ids this firing should reach
            (:func:`~_pva.base.arming.event_targets`) -- ``None`` (the
            default) delivers to every consumer of this event, exactly
            as before chords existed.

        Raises
        ------
        ValidationError
            If ``name`` is not one of this node's declared events.
        """
        if name not in self.events:
            raise ValidationError(f"{type(self).__name__}: no event named {name!r}")
        self._event_payloads[name] = payload
        if self.on_event is not None:
            self.on_event(self, name, payload, targets)

    # -- actions (BUTTON dispatch) ---------------------------------------

    def handle_action(self, name: str) -> None:
        """Handle a BUTTON press by ``name`` (the parameter pane's press
        routes here, except the Exporter's worker-bound **export**,
        which the app core dispatches to the evaluation worker directly).

        Default: every action is unknown.  A subclass overriding this
        need only mutate its own state (the Accumulator's ``clear``
        empties its entry list) -- it must **not** call ``on_changed``
        or otherwise dirty the graph itself: the caller
        (``PvaCore.request_action``) does that uniformly after a
        successful call, exactly as if a parameter had changed.

        Raises
        ------
        ValidationError
            Always, by default.
        """
        raise ValidationError(
            f"{type(self).__name__} (node {self.id}): no action named {name!r}"
        )

    # -- session state (the generic node-state sidecar) -----------------

    def persistent_state(self) -> Any:
        """Node-specific state to persist alongside the session file.

        ``None`` (the default) means "nothing to save" — most nodes are
        fully described by their params/edges.  A non-``None`` return
        (a Snapshot's captured payload, an Accumulator's entry list) is
        written to an ``.npz`` sidecar (``base/session.py``) and handed
        back to :meth:`restore_state` (via :meth:`from_state`) on load.
        """
        return None

    def restore_state(self, state: Any) -> None:
        """Restore state saved by :meth:`persistent_state`.  Default:
        no-op (paired with the default ``persistent_state`` returning
        ``None``, so this is never called on an unmodified node).

        Optional, not abstract -- the explicit ``return`` says so (B027).
        """
        return None

    @classmethod
    def from_state(cls, state: Any) -> Node:
        """Construct a node and restore its saved state in one step.

        Default: ``cls()`` then :meth:`restore_state`.  A class whose
        constructor requires the state itself (``SnapshotNode``)
        overrides this instead.
        """
        node = cls()
        node.restore_state(state)
        return node

    # -- evaluation --------------------------------------------------------

    @abstractmethod
    def evaluate(self, inputs: dict[str, object]) -> object:
        """Compute this node's payload from its input payloads.

        Parameters
        ----------
        inputs : dict of str to object
            Upstream payloads keyed by port name (absent optional ports
            are omitted).

        Returns
        -------
        object
            The payload at this node's output kind; Leaves return None.

        Raises
        ------
        EvaluationError
            On any failure; the caller records it and skips descendants.
        """

    def coerce_inputs(self, inputs: dict[str, object]) -> dict[str, object]:
        """The implicit mesh-demotion seam (SCHEMA § ``dataset(mesh)``).

        Default: replace every `~_pva.base.mesh.MeshDataset` input (a
        ``multi`` port's list included) with its demoted array-family
        form (:func:`~_pva.base.mesh.from_mesh`) — this is what lets
        every ``Kind("dataset")`` port (Unary, Binary, Reducers,
        Calculus, Conditionals, Structural, Extract, Augmenters, Point
        Generation, ...) accept a mesh wire and evaluate on its array
        form without knowing meshes exist.  Mesh-native nodes (the Mesh
        Filters family, Plot, Exporter) override this to identity — they
        consume the mesh itself; Snapshot has no input ports to coerce
        (a mesh reaches it as the captured payload, admitted directly
        by ``_SNAPSHOT_TYPES``).

        Called exactly once by :meth:`~_pva.base.graph.Graph.evaluate`,
        immediately before the adapter step
        (:func:`~_pva.base.adapters.adapt_inputs`), after which
        ``refresh_domains`` / ``evaluate`` see the same, already-coerced
        and adapted ``inputs``.

        Parameters
        ----------
        inputs : dict of str to object
            The gathered upstream payloads, keyed by port name.

        Returns
        -------
        dict of str to object
            ``inputs`` unchanged when no value is (or contains) a
            `MeshDataset`; otherwise a new dict with every such value
            replaced.
        """

        def _has_mesh(value: object) -> bool:
            if isinstance(value, MeshDataset):
                return True
            if isinstance(value, list):
                return any(isinstance(item, MeshDataset) for item in value)
            return False

        if not any(_has_mesh(value) for value in inputs.values()):
            return inputs

        def _coerce(value: object) -> object:
            if isinstance(value, MeshDataset):
                return from_mesh(value)
            if isinstance(value, list):
                return [
                    from_mesh(item) if isinstance(item, MeshDataset) else item
                    for item in value
                ]
            return value

        return {name: _coerce(value) for name, value in inputs.items()}

    def _param_ports(self) -> Iterator[Port]:
        """Yield one drive :class:`Port` **candidate** per eligible
        declared parameter (SCHEMA § parameter ports): a numeric/
        array-shaped kind (:data:`~_pva.base.params.PORTABLE_KINDS`)
        not opted out via ``port=False``, that no explicit fixed or
        catalog port already shadows.  The caller (:meth:`__init__`)
        adds every yielded port to :attr:`_catalog`, not :attr:`inputs`
        -- a drive port starts opt-out: unexposed until
        :meth:`expose_port` is called.

        Called once, from :meth:`__init__`, only when
        :attr:`auto_param_ports` is True.  A declared parameter whose
        name collides with an explicit fixed port that does *not*
        already shadow it is an unresolved authoring error, not a
        deliberate shadow -- raises ``ValidationError`` (a collision
        with a catalog port name is likewise an error: two catalog
        entries could never coexist under the same key).
        """
        for param in self.params.declared:
            if param.kind not in PORTABLE_KINDS or param.port is False:
                continue
            if any(
                param.name in port.shadows
                for port in itertools.chain(self.inputs.values(), self._catalog.values())
            ):
                continue  # an explicit port already shadows this param
            if param.name in self.inputs:
                raise ValidationError(
                    f"{type(self).__name__}: parameter {param.name!r} "
                    f"collides with an explicit port that does not shadow it"
                )
            if param.name in self._catalog:
                raise ValidationError(
                    f"{type(self).__name__}: parameter {param.name!r} "
                    "collides with a catalog port of the same name"
                )
            yield Port(
                param.name,
                _param_port_kinds(param.kind),
                optional=True,
                shadows=(param.name,),
                doc=f"Drives the {param.label} parameter while connected",
                drives=param.name,
            )

    # -- port catalog / exposure (SCHEMA § parameter ports) -----------------

    def port_catalog(self) -> Mapping[str, Port]:
        """The opt-in ports not necessarily present in :attr:`inputs`
        (SCHEMA § parameter ports): every eligible portable parameter's
        auto-generated drive port, plus the hand-declared
        optional+shadows ports (Tracer ``lps``, Camera ``pos``, Contour
        ``isovalues``, ...), keyed by name, in declaration order.  A
        twin's opted-out counterpart (``<name>_sph`` / its Cartesian
        pair) and any ``port=False`` parameter never appear here.

        A read-only view (:class:`types.MappingProxyType`) over the
        live catalog -- never mutated after construction.
        """
        return MappingProxyType(self._catalog)

    @property
    def exposed_ports(self) -> tuple[str, ...]:
        """The catalog port names currently exposed (present in
        :attr:`inputs`), in catalog declaration order, followed by the
        pinned quiet ports in declaration order."""
        exposed = [name for name in self._catalog if name in self.inputs]
        exposed += [name for name in self.inputs if name in self._pinned]
        return tuple(exposed)

    def is_exposed(self, port: str) -> bool:
        """True iff ``port`` names a catalog port currently present in
        :attr:`inputs`, or a quiet port pinned visible.  False for an
        unknown name and for a fixed (never-catalog, non-quiet) port
        alike."""
        if port in self._pinned:
            return True
        return port in self._catalog and port in self.inputs

    # -- quiet ports -----------------------------------------------------------

    def visible_ports(self) -> tuple[str, ...] | None:
        """The quiet ports that are relevant under the current
        parameter values (``None`` when none is).  A relevant quiet
        port is drawn on the card without being pinned; override in a
        node whose quiet port only matters for some parameter state."""
        return None

    def quiet_ports(self) -> tuple[str, ...]:
        """The names of this node's quiet inputs, in declaration
        order."""
        return tuple(name for name, port in self.inputs.items() if port.quiet)

    def quiet_port_groups(self) -> tuple[PortGroup, ...]:
        """One :class:`PortGroup` per quiet port, in declaration order
        -- the pane's "Optional ports" cards.  ``params`` is empty (a
        quiet port shadows nothing), ``exposed`` means pinned visible,
        and ``connected`` is always False (the node does not know its
        producers)."""
        groups = []
        for name in self.quiet_ports():
            port_obj = self.inputs[name]
            groups.append(
                PortGroup(
                    port=name,
                    params=(),
                    exposed=name in self._pinned,
                    connected=False,
                    label=port_obj.label or name.replace("_", " ").title(),
                    doc=port_obj.doc,
                )
            )
        return tuple(groups)

    def _rebuild_inputs_order(self) -> None:
        """Rebuild :attr:`inputs` in place (``clear()`` + ``update()``
        -- the dict object's identity survives, nothing external caches
        it) as fixed ports first, in their original relative order,
        then exposed catalog ports in catalog declaration order.
        Shared tail of :meth:`expose_port` / :meth:`unexpose_port`."""
        current = dict(self.inputs)
        ordered = [name for name in current if name not in self._catalog]
        ordered += [name for name in self._catalog if name in current]
        self.inputs.clear()
        self.inputs.update((name, current[name]) for name in ordered)

    def expose_port(self, port: str) -> bool:
        """Add catalog port ``port`` to :attr:`inputs` (the ⊕
        affordance, ``views/panes.py``), or pin quiet port ``port``
        visible (it never leaves :attr:`inputs`).

        Idempotent: exposing an already-exposed port is a no-op.

        Returns
        -------
        bool
            True iff this call actually added the port; False when it
            was already exposed.

        Raises
        ------
        ValidationError
            If ``port`` is not a member of :meth:`port_catalog`.
        """
        if port in self.inputs and self.inputs[port].quiet:
            if port in self._pinned:
                return False
            self._pinned.add(port)
            return True
        if port not in self._catalog:
            raise ValidationError(
                f"{type(self).__name__}: unknown port {port!r} "
                f"(catalog: {sorted(self._catalog)})"
            )
        if port in self.inputs:
            return False
        self.inputs[port] = self._catalog[port]
        self._rebuild_inputs_order()
        return True

    def unexpose_port(self, port: str) -> bool:
        """Remove catalog port ``port`` from :attr:`inputs` (the ⊖
        affordance), or unpin quiet port ``port`` (it stays in
        :attr:`inputs`).

        The caller (:class:`~_pva.base.graph.Graph`) must have
        disconnected any edge into ``port`` first -- this touches only
        local port/parameter state: re-enables the parameters ``port``
        shadows, clears a drive port's wired value
        (:meth:`~_pva.base.params.Parameter.clear_wired`), and resets
        ``component``/``components`` to their unconnected defaults.
        Never fires the params change hook -- quiet, like
        :meth:`~_pva.base.params.Parameter.clear_wired` itself (SCHEMA §
        parameter ports).

        Idempotent: un-exposing an already-unexposed port is a no-op.

        Returns
        -------
        bool
            True iff this call actually removed the port; False when it
            was not exposed.

        Raises
        ------
        ValidationError
            If ``port`` is not a member of :meth:`port_catalog`.
        """
        if port in self.inputs and self.inputs[port].quiet:
            if port not in self._pinned:
                return False
            self._pinned.discard(port)
            return True
        if port not in self._catalog:
            raise ValidationError(
                f"{type(self).__name__}: unknown port {port!r} "
                f"(catalog: {sorted(self._catalog)})"
            )
        if port not in self.inputs:
            return False
        port_obj = self._catalog[port]
        del self.inputs[port]
        self._rebuild_inputs_order()
        if port_obj.shadows:
            self.params.enable(port_obj.shadows)
        if port_obj.drives is not None:
            self.params[port_obj.drives].clear_wired()
        port_obj.component = None
        port_obj.components = ()
        return True

    def port_groups(self) -> tuple[PortGroup, ...]:
        """One :class:`PortGroup` per catalog port, in catalog
        declaration order -- the parameter pane's projection for the
        ⊕/⊖ affordance (``views/panes.py``): ``params`` is the port's
        ``shadows`` narrowed to this node's actually-declared parameter
        names (never empty); ``connected`` is derived per-group from
        the current ``enabled`` state of those same parameters (see
        :class:`PortGroup`)."""
        declared = {p.name for p in self.params.declared}
        groups = []
        for name, port_obj in self._catalog.items():
            params = tuple(n for n in port_obj.shadows if n in declared)
            exposed = name in self.inputs
            groups.append(
                PortGroup(
                    port=name,
                    params=params,
                    exposed=exposed,
                    connected=exposed
                    and any(not self.params[n].enabled for n in params),
                    label=port_obj.label or name.replace("_", " ").title(),
                    doc=port_obj.doc,
                )
            )
        return tuple(groups)

    def apply_param_ports(self, inputs: dict[str, object]) -> dict[str, object]:
        """Resolve every drive port against ``inputs``: set or clear
        the wired value on the parameter it drives, then strip the
        drive-port keys so the result is safe to hand straight to
        :meth:`evaluate` (or :meth:`refresh_domains`).

        Called once per node, per pass (:meth:`~_pva.base.graph.Graph.
        evaluate`, :meth:`~_pva.base.graph.Graph.try_refresh_domains`),
        immediately after ``coerce_inputs``.  In :meth:`Graph.evaluate`
        this runs inside the same try that marks the node failed on any
        other evaluate-time error (SCHEMA, "Invalidation and
        evaluation", Failure): a bad drive-port payload fails the node
        exactly like a bad ``evaluate()`` call.

        Parameters
        ----------
        inputs : dict of str to object
            The gathered (already mesh-coerced) upstream payloads,
            keyed by port name; a disconnected drive port is simply
            absent, per the usual optional-port convention.

        Returns
        -------
        dict of str to object
            ``inputs`` with every drive-port key removed -- unchanged
            (the same object) when this node has no drive ports.

        Raises
        ------
        EvaluationError
            If a connected drive port's payload fails conversion
            (:func:`~_pva.base.param_ports.wired_value_for`); the
            message is prefixed with the port name.
        """
        drive_ports = [p for p in self.inputs.values() if p.drives is not None]
        if not drive_ports:
            return inputs
        out = dict(inputs)
        for port in drive_ports:
            param = self.params[port.drives]  # type: ignore[index]
            if port.name not in out:
                param.clear_wired()
                continue
            payload = out.pop(port.name)
            try:
                param.set_wired(wired_value_for(param, payload))
            except ValidationError as exc:
                self._fail(f"port {port.name!r}: {exc}")
        return out

    def refresh_domains(self, inputs: dict[str, object]) -> None:
        """Re-derive parameter domains from upstream payloads.

        Interface refresh (SCHEMA, "Invalidation and evaluation"):
        component CHOICE option lists, slice index ranges, and the like
        derive from upstream payloads and are re-derived lazily — when
        the node next evaluates or its parameter form is shown.  Default:
        no-op.

        Optional, not abstract -- the explicit ``return`` says so (B027).
        """
        return None

    def on_input_kinds(self, port: str, kinds: tuple[Kind, ...] | None) -> None:
        """Connect/disconnect-time hook (SCHEMA § Plot relevance): the
        kinds currently available on ``port`` may have changed.

        Called by the Graph from :meth:`~_pva.base.graph.Graph.connect`
        (before ``mark_dirty``), :meth:`~_pva.base.graph.Graph.
        disconnect`, and :meth:`~_pva.base.graph.Graph.remove_node`
        (once per former consumer edge) -- ``kinds`` is the order-
        preserving union of every one of ``port``'s *remaining*
        producers' kind(s) (an event edge contributes its event kind, a
        data edge its source's ``output_kinds()``), or ``None`` when
        ``port`` has no producer at all.  A node whose declared-row
        relevance depends on an input's kind (:class:`~_pva.base.
        nodes.leaves.PlotNode`) overrides this to cache the result for
        :meth:`visible_params`.  Default: no-op.

        Optional, not abstract -- the explicit ``return`` says so (B027).
        """
        return None

    def dispose(self) -> None:
        """Release held resources (subprocesses, file handles).  Default:
        no-op.

        Optional, not abstract -- the explicit ``return`` says so (B027).
        """
        return None

    # -- internals ---------------------------------------------------------

    def _fail(self, message: str, *, cause: Exception | None = None) -> NoReturn:
        """Raise :class:`EvaluationError` at this node's boundary.

        The shared ``evaluate``-time failure helper (formerly copied
        verbatim across the Shapes / Primitives / Constructors families):
        prefixes ``message`` with ``"<type_name> (node <id>): "`` and
        sets ``node_id=self.id``.

        Parameters
        ----------
        message : str
            The failure description, without the node prefix.
        cause : Exception, optional
            The originating exception, chained via ``raise ... from``.

        Raises
        ------
        EvaluationError
            Always.
        """
        error = EvaluationError(
            f"{self.type_name} (node {self.id}): {message}", node_id=self.id
        )
        raise error from cause

    def run_engine(self, fn: Callable[..., Any], label: str, **kw: Any) -> Any:
        """Run one engine call, wrapping any failure at the node boundary.

        The shared ``evaluate``-time engine-call wrapper (formerly
        copied verbatim across the Reader/Interpolate/Trace
        materializers; now the general node-boundary helper alongside
        :meth:`_fail`, also used by the File primitive's fetch):
        ``fn(**kw)`` runs inside a ``try`` whose non-:class:`EvaluationError`
        exceptions are re-raised as ``EvaluationError(f"{label} failed:
        {exc}", node_id=self.id)``.

        Parameters
        ----------
        fn : callable
            The engine call to run, e.g. ``functools.partial(engine.call,
            routine)``; invoked as ``fn(**kw)``.
        label : str
            Describes the call in a wrapped failure's message (e.g.
            ``f"reader routine {self._ROUTINE!r}"``).
        **kw : object
            Forwarded verbatim to ``fn``.

        Returns
        -------
        object
            Whatever ``fn`` returns.

        Raises
        ------
        EvaluationError
            Re-raised verbatim (already node-scoped); any other
            exception raised by ``fn`` is wrapped.
        """
        try:
            return fn(**kw)
        except EvaluationError:
            raise
        except Exception as exc:  # noqa: BLE001 -- node boundary
            raise EvaluationError(f"{label} failed: {exc}", node_id=self.id) from exc

    def _on_param_change(self, param: Parameter) -> None:
        """Forward a params edit to the ``on_changed`` hook (no
        auto-dirtying — the Graph decides)."""
        if self.on_changed is not None:
            self.on_changed(self, param)

    def __repr__(self) -> str:
        return (
            f"<{type(self).__name__} id={self._id} title={self.title!r} "
            f"state={self.state.value}>"
        )


# ---------------------------------------------------------------------------
# Family ABCs
# ---------------------------------------------------------------------------


class PrimitiveNode(Node):
    """A no-input node: ``[] -> primitive`` (File, Number, Array)."""

    __slots__ = ()

    #: A primitive declares no input ports at all -- a drive port
    #: would violate that on any numeric-parameter primitive (Number,
    #: Array, Range, Vector).
    auto_param_ports: ClassVar[bool] = False

    def __init__(self, title: str | None = None) -> None:
        super().__init__(title)
        if self.inputs or self._catalog:
            raise ValidationError(
                f"{type(self).__name__}: primitive nodes declare no input "
                f"ports (fixed or catalog); got {tuple(self.inputs)} / "
                f"{tuple(self._catalog)}"
            )


class ConstructorNode(Node):
    """A Dataset constructor: merge primitives into a dataset — the only
    path from primitives to a dataset (SCHEMA, Datasets)."""

    __slots__ = ()


class FunctionNode(Node):
    """A vectorized computation on arrays and datasets (SCHEMA,
    Functions): one node type per function -- no dispatch CHOICE, no
    per-category shape."""

    __slots__ = ()


class GeneratorNode(Node):
    """A lazy, evaluate-on-demand producer wrapping an engine.

    A generator's payload is its **engine handle** (``evaluate`` adopts
    the current identity-defining inputs and parameters, then returns
    the engine): data enters the graph only through the downstream
    **Materializer** nodes that consume the handle (SCHEMA,
    Materializers), or through an engine-composing Generator.

    The generator's parameters are its engine configuration (a reader's
    PsiData read kwargs, the tracer's mapfl dict, the spacecraft
    CHOICE).  Editing one dirties the node and every descendant through
    the standard walk (Rule 5) — the downstream materializers rerun on
    the next demand.  An **identity-defining** change (a repointed
    file, a rewired port, a read-configuration edit) additionally
    schedules a lazy engine dispose-and-rebuild
    (:meth:`mark_identity_dirty`): the underlying data object is
    reinitialized before the next materialization.

    The engine is built lazily at first :attr:`engine` access.
    """

    __slots__ = ("_engine", "_identity_dirty")

    def __init__(self, title: str | None = None) -> None:
        super().__init__(title)
        self._engine: Engine | None = None
        self._identity_dirty = False

    @abstractmethod
    def build_engine(self) -> Engine:
        """Construct (but do not build) this generator's engine from the
        current identity-defining inputs and parameters."""

    @property
    def engine(self) -> Engine:
        """The generator's engine, built lazily.

        A pending identity-dirty flag first disposes the old engine;
        then, when no engine is held, a fresh one is constructed via
        :meth:`build_engine` and built.
        """
        if self._identity_dirty:
            self._identity_dirty = False
            if self._engine is not None:
                self._engine.dispose()
                self._engine = None
        if self._engine is None:
            engine = self.build_engine()
            engine.build()
            self._engine = engine
        return self._engine

    @property
    def identity_dirty(self) -> bool:
        """True while an engine rebuild is scheduled."""
        return self._identity_dirty

    def mark_identity_dirty(self) -> None:
        """Schedule a lazy engine rebuild (identity-defining edit).

        The current engine is *not* disposed here — disposal happens at
        the next :attr:`engine` access, immediately before the rebuild.
        Dirtying the node itself (and its descendants) is the Graph's
        job, not this method's.
        """
        self._identity_dirty = True

    def dispose(self) -> None:
        """Dispose the engine (if built); a later access rebuilds it."""
        if self._engine is not None:
            self._engine.dispose()
            self._engine = None


class MaterializerNode(Node):
    """A function node that materializes data from a Generator.

    The only consumers of the ``generator`` currency besides an
    engine-composing Generator (Rule 2): a materializer's input port(s)
    accept generator handles, its ``evaluate`` runs one engine call
    with the node's forwarded parameter dictionary, and its output is
    an ordinary ``dataset`` / ``primitive`` payload.  Reruns follow the
    standard dirty/demand cycle — when the upstream generator changes
    (a repointed file, an edited read configuration), the dirty walk
    reaches every materializer and it recomputes against the rebuilt
    engine on the next pull.

    :meth:`require_engine` is the shared input helper: it validates and
    returns the engine handle delivered on a generator port.
    """

    __slots__ = ()

    def require_engine(
        self,
        inputs: dict[str, object],
        port: str,
        engine_type: type[Engine] | tuple[type[Engine], ...] = Engine,
    ) -> Engine:
        """Return the engine handle on ``port``, validated.

        Parameters
        ----------
        inputs : dict
            The evaluate inputs (port name -> upstream payload).
        port : str
            The generator port to read.
        engine_type : type or tuple of types, optional
            The accepted Engine class(es).

        Raises
        ------
        EvaluationError
            If the port is unconnected or carries a non-engine (or
            wrong-engine) payload.
        """
        payload = inputs.get(port)
        if not isinstance(payload, engine_type):
            wanted = (
                engine_type.__name__
                if isinstance(engine_type, type)
                else " | ".join(t.__name__ for t in engine_type)
            )
            raise EvaluationError(
                f"{self.type_name} requires a {wanted} handle on the "
                f"{port!r} port; got {type(payload).__name__}",
                node_id=self.id,
            )
        return payload


class LeafNode(Node):
    """A no-output node (Exporter): a demand root, not a producer.
    ``evaluate`` returns None.

    Plot and Camera are *not* LeafNodes (SCHEMA, Leaves): they output
    ``render(actor)`` / ``render(camera)`` onto a Plotter's ``scene``
    port and are plain :class:`Node`\\ s.
    """

    __slots__ = ()

    def output_kind(self) -> None:
        return None

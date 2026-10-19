"""Plotter event holder nodes (SCHEMA § Plotter): Pick Point, Pick
Mesh, Track Camera.

A Plotter's interaction events (``pick_point`` / ``pick_mesh`` /
``camera``) are sources, never computations (Rule 3) -- something has
to sit downstream of an event edge to give the pipeline a stable node
to wire from, and to carry the **arming** setting (which pick kind, if
any, is currently live in the viewport).  That something is a holder:
a one-port, one-parameter passthrough addable from Nodes ▸ Plotter ▸
Events or a Plotter's right-click "Add Pick Point/Pick Mesh/Track
Camera" (``controllers/editing.py``'s ``add_event_holder``), or wired
by hand from the Plotter's plain ``events`` output dot -- a
hand-wired connect activates the holder immediately, matching
``add_event_holder``'s own behavior.

``active`` (BOOL) is the arming toggle, read by
:func:`~_pva.base.arming.plotter_chords` to derive the live viewport's
per-chord arming table -- **not** an ordinary edit: ``dirties_on_edit
= False`` on the
whole family, so flipping it never blanks a session-restored payload
(the alternative -- dirtying on every arm/disarm -- would clear the
cache and blank every downstream consumer until the next pick, which
is worse than the render-only convention this deviates from being
applied to a non-render node). ``mark_dirty`` is *not* overridden
(unlike the render-only families, e.g. Plot/Plotter): an event firing
must still dirty the holder in the ordinary way, or its cached payload
would never update.

Cache policy is pinned ``'always'`` and the last-fired payload is the
node's own persisted state (the Snapshot/Accumulator pattern,
``base/session.py``'s ``.npz`` sidecar) -- there is nothing else to
reconstruct it from after a reload, since the source event has already
fired and moved on.

Chorded pickers: Pick Point and Pick Mesh additionally declare
``chord`` (CHOICE ``none``/``1``…``9``, default ``none``) -- the
modifier-digit a right-click must carry to fire that holder (a plain
right-click fires the ``none`` chord; ⌘+digit, Ctrl+digit off macOS,
held during the right-click fires that digit's chord).  ``chord`` is an
arming setting exactly like ``active`` (non-dirtying; an edit re-arms
the live viewport, ``ViewportController``) -- it lives in the same
family-wide ``dirties_on_edit = False`` this module already declares.
Track Camera has no ``chord`` (never exclusive, never chorded).

Target mesh: Pick Point and Pick Mesh additionally declare
``target`` (CHOICE, default ``"any"``) -- which Plot's rendered mesh a
firing must land on to count, when more than one Plot shares the
holder's Plotter(s) via ``scene`` edges.  ``"any"`` never filters.
There is no label/value split on CHOICE, so a live value is the
display string itself, ``f"{title} (#{id})"`` (:func:`~_pva.base.
arming.format_pick_target`), parsed back to the Plot's id by
:func:`~_pva.base.arming.parse_pick_target`; the domain -- ``"any"``
plus one entry per Plot currently wired -- is refreshed controller-side
(:func:`~_pva.base.arming.refresh_pick_targets`, quiet: never dirties
this node or records an undo entry) on every topology change that
could affect it.  ``target`` is an arming setting exactly like
``active``/``chord`` (same family-wide ``dirties_on_edit = False``)
and is excluded from :meth:`EventHolderNode.pick_options` -- filtering
by target happens in the viewport's own pick callback
(``views/viewport.py``'s ``_PickArming``), never as a pyvista
``enable_*_picking`` kwarg.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, ClassVar

from ..params import Parameter, ParameterSet, ParamKind
from ..registries import register_node
from .abc import Kind, Node, Port

__all__ = [
    "EventHolderNode",
    "PickPointHolder",
    "PickMeshHolder",
    "TrackCameraHolder",
    "HOLDER_TYPES",
    "PICKER_CHOICES",
    "MESH_PICKER_CHOICES",
    "CHORD_CHOICES",
    "MESH_EVENT_KIND",
    "MESH_EVENT_KINDS",
]

#: The event payload kind every holder's ``event`` port accepts and
#: passes through -- matches every one of the Plotter's declared events
#: (``base/nodes/plotter.py``).
_EVENT_KIND = Kind("dataset", "stack")

#: Pick Mesh's event/output kind: generic ``dataset``, since a firing
#: is whatever dataset was wired into the picked Plot.
MESH_EVENT_KIND = Kind("dataset")

#: Every kind a Pick Mesh firing may take -- the polymorphic candidate
#: list (Rule 1) so edges into ``dataset(stack)``-only ports still pass.
MESH_EVENT_KINDS: tuple[Kind, ...] = (
    Kind("dataset"),
    Kind("dataset", "stack"),
    Kind("dataset", "grid"),
    Kind("dataset", "surface"),
    Kind("dataset", "mesh"),
)

#: Pick Point's ``picker`` choices -- pyvista's ``enable_point_picking``
#: ``picker=`` values that make sense as a user-facing choice ("point"
#: is pyvista's own default: snap to the nearest mesh vertex; "cell"
#: is an exact surface intersection; "hardware" uses the GPU picker).
PICKER_CHOICES: tuple[str, ...] = ("point", "cell", "hardware")

#: Pick Mesh's ``picker`` choices -- ``enable_mesh_picking`` only ever
#: resolves a cell or a hardware pick (no vertex-snap concept).
MESH_PICKER_CHOICES: tuple[str, ...] = ("cell", "hardware")

#: Pick Point/Pick Mesh's ``chord`` choices: ``"none"`` (a
#: plain right-click) or the digit ``"1"``…``"9"`` a right-click must
#: carry held with ⌘ (Ctrl off macOS) to fire that holder.
CHORD_CHOICES: tuple[str, ...] = ("none", "1", "2", "3", "4", "5", "6", "7", "8", "9")


def _chord_parameter() -> Parameter:
    """The ``chord`` CHOICE param shared by Pick Point/Pick Mesh --
    a small helper since both declare it identically, immediately
    after ``active``."""
    return Parameter(
        "chord", ParamKind.CHOICE, "none", choices=list(CHORD_CHOICES), label="Chord key"
    )


def _target_parameter() -> Parameter:
    """The ``target`` CHOICE param shared by Pick Point/Pick Mesh,
    immediately after ``chord`` -- ``choices`` starts as
    just ``"any"``; ``~_pva.base.arming.refresh_pick_targets`` narrows
    it live as the holder's Plotter(s) gain/lose wired Plots."""
    return Parameter(
        "target", ParamKind.CHOICE, "any", choices=["any"], label="Pick on"
    )


class EventHolderNode(Node):
    """``[event: dataset(stack)] -> dataset(stack)`` -- a passthrough
    for one Plotter event, with an ``active`` arming toggle.  (Pick
    Mesh is the exception: its event and output are the generic
    ``dataset`` of the picked Plot's source.)

    Class attributes
    ----------------
    event_name : str
        The Plotter event this holder kind wires from (``pick_point`` /
        ``pick_mesh`` / ``camera``) -- matches the destination
        ``src_port`` of the auto-wired edge.
    pick_kind : str or None
        ``'point'`` / ``'mesh'`` for the two pick holders, ``None`` for
        Track Camera -- read by :mod:`~_pva.base.arming` to derive the
        viewport's pick mode and by the exclusivity rule (only one pick
        kind may be active per Plotter; Track Camera never conflicts).
    """

    __slots__ = ()

    event_name: ClassVar[str] = ""
    pick_kind: ClassVar[str | None] = None

    #: An ``active`` edit is an arming setting, not a payload edit --
    #: see the module docstring.
    dirties_on_edit: ClassVar[bool] = False
    #: The last-fired payload *is* the node's identity (Snapshot
    #: precedent) -- not a derived, freely-droppable cache.
    cache_policy_pinned: ClassVar[str | None] = "always"
    #: A template may still capture a holder that has fired -- it
    #: saves as a fresh, unfired instance, the captured pick discarded
    #: (SCHEMA § Saved groups).
    template_state: ClassVar[str] = "discard"

    def __init__(self, title: str | None = None) -> None:
        super().__init__(title)
        # A fresh holder has no computable payload yet (nothing has
        # fired) -- start CLEAN, not the base "never evaluated" DIRTY,
        # so the very first ``active`` edit (the context-menu add and a
        # hand-wired connect both activate a holder immediately) reads
        # as an arming edit rather than being indistinguishable from a
        # real dirty, to the dirty-flag-based edit/firing distinction
        # ``ViewportController.on_node_dirtied`` /
        # ``GraphEditingController._on_node_dirtied`` rely on
        # (``mark_dirty`` itself stays the base, un-overridden one --
        # only construction's default state changes).  A later real
        # firing still flips this to DIRTY in the ordinary way.
        self.mark_clean()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "event",
                (_EVENT_KIND,),
                doc="Fired event payload from a Plotter",
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (Parameter("active", ParamKind.BOOL, False, label="Active"),)
        )

    @property
    def chord(self) -> str:
        """This holder's chord: ``"none"`` when the ``chord``
        param is absent (Track Camera, which declares none) or blank
        (a pre-chord session restoring it unset), else the param's own
        string value."""
        if "chord" not in self.params:
            return "none"
        value = self.params["chord"].value
        return "none" if not value else str(value)

    def pick_options(self) -> dict[str, object]:
        """pyvista ``enable_*_picking`` kwargs derived from this
        holder's own params, beyond ``callback`` / ``show_message``
        (:func:`~_pva.base.arming.plotter_chords`).

        Base: ``{}`` (Track Camera never arms a pick).  A subclass
        override omits a blank option so pyvista's own default applies
        (SCHEMA: old sessions restore new params blank, which must read
        as "unset", not as an explicit override).
        """
        return {}

    def output_kind(self) -> Kind:
        return _EVENT_KIND

    def evaluate(self, inputs: dict[str, object]) -> object:
        """Pass the wired event's payload straight through.

        Raises
        ------
        EvaluationError
            If the ``event`` port is unconnected (never wired from a
            Plotter's ``events`` dot).
        """
        if "event" not in inputs:
            self._fail(
                "not wired to a Plotter event -- connect it from the Plotter's "
                "events dot"
            )
        return inputs["event"]

    # -- persistent state (session sidecar, Snapshot/Accumulator pattern) --

    def persistent_state(self) -> Any:
        """The last-fired (cached) payload, or ``None`` while nothing
        has ever fired -- matches ``_node_entry``'s "write only if
        non-None" rule."""
        return self.cached_payload if self.has_cache else None

    def restore_state(self, state: Any) -> None:
        """Restore a previously saved firing: store it and mark clean
        (the Snapshot pattern -- the state *is* an already-computed
        payload, not something to recompute)."""
        if state is not None:
            self.store_cache(state)
            self.mark_clean()


@register_node(
    family="plotter",
    icon="mdi.cursor-default-click",
    menu_path=("Plotter", "Events"),
    name="Pick Point",
)
class PickPointHolder(EventHolderNode):
    """Holds a Plotter's ``pick_point`` firings -- with ``pick_through``
    on, a firing carries every actor's intersection along the pick ray
    (nearest first) instead of just the nearest, distinguished by the
    payload's ``hit`` value array (0 = nearest)."""

    __slots__ = ()

    event_name: ClassVar[str] = "pick_point"
    pick_kind: ClassVar[str | None] = "point"

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter("active", ParamKind.BOOL, False, label="Active"),
                _chord_parameter(),
                _target_parameter(),
                Parameter(
                    "picker",
                    ParamKind.CHOICE,
                    "point",
                    choices=list(PICKER_CHOICES),
                    label="Picker",
                ),
                Parameter("pick_through", ParamKind.BOOL, False, label="Pick through"),
                Parameter(
                    "tolerance",
                    ParamKind.FLOAT,
                    0.025,
                    minimum=0.0,
                    maximum=1.0,
                    step=0.005,
                    label="Tolerance",
                ),
                Parameter("show_point", ParamKind.BOOL, True, label="Show marker"),
                Parameter(
                    "point_size",
                    ParamKind.INT,
                    10,
                    minimum=1,
                    label="Marker size",
                ),
                Parameter("color", ParamKind.COLOR, label="Marker color"),
                Parameter(
                    "pickable_window",
                    ParamKind.BOOL,
                    False,
                    label="Pick empty space",
                ),
                # Not a pick option (never forwarded to pyvista): the
                # app boundary (``controllers/viewport.py``'s pick
                # callback) reads it and writes each firing's picked
                # position to the terminal pane.
                Parameter("log", ParamKind.BOOL, False, label="Log to terminal"),
            )
        )

    def pick_options(self) -> dict[str, object]:
        """``enable_point_picking`` kwargs from this holder's own
        params (beyond ``callback``/``show_message``) -- a blank value
        (``None``/``""``) is omitted so pyvista's own default applies
        (old sessions restore these params blank).  ``pick_through``
        rides along unconditionally (``False`` is neither ``None`` nor
        ``""``) so toggling it re-arms the chord like any other option,
        even though the viewport pops it back out before ever calling
        pyvista -- it is not a pyvista kwarg."""
        options: dict[str, object] = {}
        for name in (
            "picker",
            "pick_through",
            "tolerance",
            "show_point",
            "point_size",
            "color",
            "pickable_window",
        ):
            value = self.params[name].value
            if value not in (None, ""):
                options[name] = value
        return options

    def visible_params(self) -> tuple[str, ...] | None:
        """Hides ``tolerance`` and ``pick_through`` while ``picker`` is
        ``'hardware'`` (``vtkHardwarePicker`` ignores the tolerance and
        has no multi-hit API) and hides ``point_size`` / ``color``
        while ``show_point`` is off -- presentation only."""
        hidden: set[str] = set()
        if self.params["picker"].value == "hardware":
            hidden.update(("tolerance", "pick_through"))
        if not self.params["show_point"].value:
            hidden.update(("point_size", "color"))
        if not hidden:
            return None
        return tuple(p.name for p in self.params.declared if p.name not in hidden)


@register_node(
    family="plotter",
    icon="mdi.vector-triangle",
    menu_path=("Plotter", "Events"),
    name="Pick Mesh",
)
class PickMeshHolder(EventHolderNode):
    """``[event: dataset] -> dataset`` -- holds a Plotter's
    ``pick_mesh`` firings.  A firing is the picked Plot's resolved
    ``in`` dataset, unconverted (pipeline frame, faces and value arrays
    intact), so a downstream Plot draws it as is.  With ``pick_through``
    on, the ray is still walked nearest first and filtered by
    ``target``, but the firing is the nearest surviving Plot's dataset;
    there is no ``hit`` array."""

    __slots__ = ()

    event_name: ClassVar[str] = "pick_mesh"
    pick_kind: ClassVar[str | None] = "mesh"

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "event",
                (MESH_EVENT_KIND,),
                doc="Fired event payload from a Plotter",
            ),
        )

    def output_kind(self) -> Kind:
        return MESH_EVENT_KIND

    def output_kinds(self) -> tuple[Kind, ...]:
        return MESH_EVENT_KINDS

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter("active", ParamKind.BOOL, False, label="Active"),
                _chord_parameter(),
                _target_parameter(),
                Parameter(
                    "picker",
                    ParamKind.CHOICE,
                    "cell",
                    choices=list(MESH_PICKER_CHOICES),
                    label="Picker",
                ),
                Parameter("pick_through", ParamKind.BOOL, False, label="Pick through"),
                Parameter("show", ParamKind.BOOL, False, label="Highlight picked mesh"),
                Parameter("color", ParamKind.COLOR, label="Highlight color"),
            )
        )

    def pick_options(self) -> dict[str, object]:
        """``enable_mesh_picking`` kwargs from this holder's own
        params (beyond ``callback``/``show_message``) -- a blank value
        is omitted so pyvista's own default applies.  ``pick_through``
        rides along unconditionally, same as ``PickPointHolder``'s own
        (it is not a pyvista kwarg -- the viewport pops it back out).
        With pick-through on, the highlight (``show``/``color``) still
        marks only pyvista's own nearest-actor pick -- VTK's
        highlighter has no notion of every crossed mesh."""
        options: dict[str, object] = {}
        for name in ("picker", "pick_through", "show", "color"):
            value = self.params[name].value
            if value not in (None, ""):
                options[name] = value
        return options

    def visible_params(self) -> tuple[str, ...] | None:
        """Hides ``color`` while ``show`` is off and ``pick_through``
        while ``picker`` is ``'hardware'`` (no multi-hit API) --
        presentation only."""
        hidden: set[str] = set()
        if not self.params["show"].value:
            hidden.add("color")
        if self.params["picker"].value == "hardware":
            hidden.add("pick_through")
        if not hidden:
            return None
        return tuple(p.name for p in self.params.declared if p.name not in hidden)


@register_node(
    family="plotter",
    icon="mdi.camera-outline",
    menu_path=("Plotter", "Events"),
    name="Track Camera",
)
class TrackCameraHolder(EventHolderNode):
    """Holds a Plotter's ``camera`` firings (never exclusive with a
    pick holder -- :attr:`EventHolderNode.pick_kind` is ``None``)."""

    __slots__ = ()

    event_name: ClassVar[str] = "camera"
    pick_kind: ClassVar[str | None] = None


#: The Plotter right-click menu's "Add ..." entries, in display order
#: (``views/menus.py``'s ``build_actions_menu``).
HOLDER_TYPES: tuple[str, ...] = ("Pick Point", "Pick Mesh", "Track Camera")

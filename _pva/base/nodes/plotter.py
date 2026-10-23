"""The Plotter node family: a viewport as a graph node.

SCHEMA (Graph Schema, Plotter): each viewport is a circular Plotter node.
Plot and Camera nodes render only when wired into a Plotter's ``scene``
input (``Port.multi`` — unlimited fan-in, one actor per wired node).
Interaction events (pick point, pick mesh, camera moved) leave the
Plotter as **event ports** on its right side and may feed back into the
pipeline: an event edge is a source, not a computation, so it may
legally close a visual loop (Rule 3 is checked over data edges only).

A Plotter is never a demand root and its ``evaluate`` returns ``None`` —
nothing downstream ever consumes a Plotter's own payload; its params are
viewport *settings* (``dirties_on_edit = False``, matching Plot's
render-only contract) applied straight to the live viewport by the
app assembly layer.  ``mark_dirty`` is overridden to a no-op so the node's
badge stays CLEAN forever, but the Graph's dirty walk still fires
``on_dirtied`` for it so a param edit reaches the app layer and the
viewport redraws.  A ``scene`` connect dirties only the Plotter, which
routes to no pass; the viewport controller's edge hook drives the newly
wired Plot instead (a pass request, or a re-commit of a cached spec).

Picking and camera-tracking are armed on the event **holder** nodes
(``base/nodes/holders.py``), not here: the Plotter itself carries no
``pick_mode`` / ``camera_events`` params any more --
:func:`~_pva.base.arming.plotter_chords` derives the live, per-chord
pick arming table and :func:`~_pva.base.arming.plotter_camera` the
camera-tracking state, from whichever holders are wired from this
Plotter's events and currently ``active``.

Which Plotter is the *main* one (fixed in the app's upper splitter,
versus a dockable extra) is a graph-level fact — not a node parameter —
tracked by :attr:`~_pva.base.graph.Graph.main_plotter_id` and the
session's top-level ``plotter`` key; see ``base/session.py`` and
``controllers/session.py``.

:class:`PlotterNode` is an unregistered shared base -- every
``isinstance(..., PlotterNode)``
check across the app keeps working unchanged -- with two registered
leaves sharing its one ``menu_path`` (so they land as sibling actions
in one "Plotter > Plotter" submenu, the same flattening rule the two
Reader kinds already use): :class:`XYZPlotterNode` ("XYZ Plotter",
``frame = "cartesian"``, the historical behavior -- the graph's rtp
convention converts to Cartesian at the viewport boundary) and
:class:`RTPPlotterNode` ("RTP Plotter", ``frame = "spherical"`` --
renders ``(r, t, p)`` as raw ``(x, y, z)``, no transform anywhere: mesh
points, camera application, and pick/camera-event payloads all skip
the rtp -> xyz conversion at every verified transform site
(``views/viewport.py``, ``controllers/viewport.py``,
``controllers/uinput.py``).  LOS/FOV focus modes and Solar-north are
meaningless without real solar-frame Cartesian geometry, so they are
no-ops on a spherical viewport and hidden/disabled in the Camera tab;
:meth:`RTPPlotterNode.declare_params` drops ``show_sun`` and
``show_grid`` outright (the sun glyph and the grid lines are drawn from
real heliocentric geometry pyvisual bakes in).
:attr:`PlotterNode.frame` carries no default on the base -- reading it
off a bare (never-subclassed-with-a-frame) instance raises
``AttributeError`` rather than silently defaulting, so a future leaf
that forgets to set it fails loudly instead of misrendering.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import ClassVar

from ..gridlines import GridLinesSpec, grid_axis_params, read_grid_axes
from ..params import Parameter, ParameterSet, ParamKind
from ..registries import register_node
from .abc import EventPort, Kind, LeafNode, Port
from .holders import MESH_EVENT_KIND, MESH_EVENT_KINDS

__all__ = ["PlotterNode", "XYZPlotterNode", "RTPPlotterNode"]


class PlotterNode(LeafNode):
    """``[scene*: render] -> []``, events: pick_point (dataset(stack)) /
    pick_mesh (dataset, the picked Plot's source) / camera (dataset(stack)).

    The unregistered shared base of the Plotter family (see the module
    docstring) -- never addable from the Nodes menu itself;
    :class:`XYZPlotterNode` and :class:`RTPPlotterNode` are the two
    concrete, registered leaves.  Every ``isinstance(node, PlotterNode)``
    check in the app matches either one.

    One actor-owning viewport as a node: any number of Plot/Camera nodes
    wire into the ``scene`` port (``multi=True``); the app assembly layer
    resolves each wired producer to an actor in *this* Plotter's own
    :class:`~_pva.views.viewport.PlotViewport`.  Interaction events
    fire from the viewport (a pick, a camera gesture) and land on this
    node's event ports -- a point pick or camera gesture as a ``(1,)`` or
    ``(N,)`` stack in (R_sun, rad, rad), a mesh pick as the picked
    Plot's own input dataset, unconverted.  The Cartesian -> spherical
    conversion applies to point picks and camera gestures and happens at
    the viewport boundary (raw, untransformed, on an
    :class:`RTPPlotterNode`'s viewport instead); a mesh pick is fired
    unconverted.

    Params are viewport settings, never forwarded to any ``evaluate`` —
    ``dirties_on_edit = False`` (an edit never dirties the graph; it is
    applied to the live viewport directly): ``background`` (COLOR) overrides
    the theme default (blank = default), ``show_axes`` /
    ``show_sun`` toggle the matching pyvisual helpers, and
    ``show_grid`` draws a structured spherical grid of lines
    (:mod:`~_pva.base.gridlines`) from the ``grid_*`` rows -- an r, θ
    and φ range with their line counts and sample resolutions, a color
    (blank = white) and a line width -- hidden while it is off
    (:meth:`visible_params`; XYZ Plotter only).  Pick mode and
    camera-event tracking are armed on the event holders instead (see
    the module docstring).
    """

    __slots__ = ()

    #: Viewport-setting edits never dirty the graph (render-only,
    #: mirroring PlotNode).
    dirties_on_edit: ClassVar[bool] = False

    #: The viewport coordinate frame this Plotter type renders in --
    #: ``"cartesian"`` (:class:`XYZPlotterNode`) or ``"spherical"``
    #: (:class:`RTPPlotterNode`).  Deliberately carries **no default**
    #: on this shared base: a leaf that forgets to set it raises
    #: ``AttributeError`` on first access rather than silently
    #: misrendering.
    frame: ClassVar[str]

    #: The circular card keeps its fixed 9/3 o'clock ports regardless
    #: of ``input_side``/``output_side`` -- the canvas bar disables its
    #: Inputs/Outputs combos for any selected node where this is False.
    supports_port_sides: ClassVar[bool] = False

    #: The circular card keeps only its fixed ``scene`` port -- no
    #: numeric param of this family is a plausible drive target, and a
    #: drive port would need the per-side layout the card doesn't have.
    auto_param_ports: ClassVar[bool] = False

    def __init__(self, title: str | None = None) -> None:
        super().__init__(title)
        # Never a demand root and never evaluated in the ordinary sense
        # (event edges read event_payload, they never resolve() this
        # node) -- it starts, and stays, CLEAN.
        self.mark_clean()

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "scene",
                (Kind("render"),),
                multi=True,
                doc="Render payloads to draw (any number)",
            ),
        )

    def declare_events(self) -> tuple[EventPort, ...]:
        return (
            EventPort(
                "pick_point",
                Kind("dataset", "stack"),
                doc=(
                    "Fires the picked point as a stack (every hit along "
                    "the ray, nearest first, with Pick through; a `hit` "
                    "index value array)"
                ),
            ),
            EventPort(
                "pick_mesh",
                MESH_EVENT_KIND,
                kinds=MESH_EVENT_KINDS,
                doc="The dataset wired into the picked Plot",
            ),
            EventPort(
                "camera",
                Kind("dataset", "stack"),
                doc=(
                    "Fires the camera position, focal point, and up "
                    "vector when the view changes"
                ),
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter("background", ParamKind.COLOR, ""),
                Parameter("show_axes", ParamKind.BOOL, False),
                Parameter("show_sun", ParamKind.BOOL, False),
                Parameter("show_grid", ParamKind.BOOL, False, label="Grid lines"),
                *grid_axis_params("grid_"),
                Parameter("grid_color", ParamKind.COLOR, "", label="Grid color"),
                Parameter(
                    "grid_line_width",
                    ParamKind.FLOAT,
                    1.0,
                    minimum=0.0,
                    label="Grid line width",
                ),
                *self._common_params(),
            )
        )

    @staticmethod
    def _common_params() -> tuple[Parameter, ...]:
        """The depth-peeling params shared by both Plotter leaves: a
        viewport setting through the idempotence tuple, applied via
        ``ViewportLike.set_depth_peeling``.  ``peels``/
        ``occlusion_ratio`` are hidden (:meth:`visible_params`) unless
        ``depth_peeling`` is on."""
        return (
            Parameter(
                "depth_peeling", ParamKind.BOOL, False, label="Depth peeling"
            ),
            Parameter("peels", ParamKind.INT, 4, minimum=0, label="Peels"),
            Parameter(
                "occlusion_ratio",
                ParamKind.FLOAT,
                0.0,
                minimum=0.0,
                maximum=1.0,
                step=0.01,
                label="Occlusion ratio",
            ),
        )

    def visible_params(self) -> tuple[str, ...] | None:
        """Hide ``peels``/``occlusion_ratio`` unless ``depth_peeling`` is
        on, and the ``grid_*`` rows unless ``show_grid`` is on."""
        hidden: set[str] = set()
        if not bool(self.params["depth_peeling"].value):
            hidden.update({"peels", "occlusion_ratio"})
        if "show_grid" in self.params and not bool(self.params["show_grid"].value):
            hidden.update(
                p.name for p in self.params.declared if p.name.startswith("grid_")
            )
        if not hidden:
            return None
        return tuple(p.name for p in self.params.declared if p.name not in hidden)

    def grid_lines_spec(self) -> GridLinesSpec | None:
        """The grid-lines setting to apply to this Plotter's viewport:
        ``None`` while ``show_grid`` is off or the node has no such row
        (an :class:`RTPPlotterNode`), else the axes converted to R_sun /
        rad plus the color (blank = pyvisual's default) and line width
        (0 = pyvisual's default)."""
        if "show_grid" not in self.params or not bool(
            self.params["show_grid"].value
        ):
            return None
        r, t, p = read_grid_axes(self.params, "grid_")
        return GridLinesSpec(
            r,
            t,
            p,
            color=self.params["grid_color"].value or None,
            line_width=float(self.params["grid_line_width"].value or 0.0) or None,
        )

    def mark_dirty(self) -> None:
        """No-op: a Plotter's badge stays CLEAN forever (SCHEMA,
        Plotter). ``Graph.mark_dirty`` still fires ``on_dirtied`` for
        this node regardless, so a param edit still reaches the app
        layer.  A ``scene`` connect is handled by the viewport
        controller's edge hook, not by this notification."""

    def evaluate(self, inputs: dict[str, object]) -> None:
        """Never actually run (see the class docstring); returns None
        for contract completeness."""
        return None


@register_node(
    family="plotter",
    icon="mdi.monitor-eye",
    menu_path=("Plotter", "Plotter"),
    name="XYZ Plotter",
)
class XYZPlotterNode(PlotterNode):
    """The historical Plotter: renders the graph's rtp convention as
    Cartesian, converting at the viewport boundary (SCHEMA § Plotter).

    ``ensure_main_plotter`` (``controllers/session.py``) creates one of
    these for a fresh session's main viewport."""

    __slots__ = ()

    frame: ClassVar[str] = "cartesian"


@register_node(
    family="plotter",
    icon="mdi.monitor-eye",
    menu_path=("Plotter", "Plotter"),
    name="RTP Plotter",
)
class RTPPlotterNode(PlotterNode):
    """Renders ``(r, t, p)`` as raw ``(x, y, z)`` -- no transform
    anywhere (module docstring): mesh points, camera
    application, and pick/camera-event payloads all skip the rtp -> xyz
    conversion.  ``show_sun`` and ``show_grid`` (with its ``grid_*``
    rows) are dropped from :meth:`declare_params` outright -- the sun
    glyph and the grid lines are real heliocentric-geometry helpers,
    meaningless on a raw viewport; LOS/FOV focus modes and Solar-north
    are similarly meaningless (they need real solar-frame Cartesian
    geometry) and are no-ops, hidden/disabled in the Camera tab rather
    than exposed and silently wrong."""

    __slots__ = ()

    frame: ClassVar[str] = "spherical"

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter("background", ParamKind.COLOR, ""),
                Parameter("show_axes", ParamKind.BOOL, False),
                *self._common_params(),
            )
        )

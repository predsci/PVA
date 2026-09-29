"""UInputController: pick-from-plotter arming (SCHEMA, Rule 4).

Interactive ``uinput`` entry: a pick-from-plotter mode **arms** the
viewport, and the picked value lands in the armed parameter
("Interaction gestures", SCHEMA) -- a one-shot pick writing one
pickable parameter (a Camera position, an Array triple).  Persistent
viewport pick modes (feeding a Plotter's ``pick_point`` / ``pick_mesh``
event ports instead) are armed directly on the viewport by
``ViewportController.apply_plotter_settings``, derived from the wired
event holders' ``active`` state (``base/arming.py``, SCHEMA § Plotter)
-- not through this controller.

A one-shot pick can also feed a plain callback instead of writing a
parameter (:meth:`UInputController.arm_callback` /
:meth:`~UInputController.arm_plotter_pick`) -- the Camera tab's ⌖
buttons (:mod:`~_pva.views.camera_tab`), which fill their Position/
Focus spins from a pick on the *selected combo Plotter's* viewport
rather than unconditionally the main one; :attr:`~UInputController.
armed` stays ``None`` throughout that mode.

The viewport is injected (the app assembly layer supplies the real
QtInteractor wrapper); its contract here:

- ``viewport.arm_pick(callback, options)`` -- one-shot point pick; the
  next pick calls ``callback((r, t, p))`` in the coordinate convention
  (rtp, solar radii / radians).  ``options`` (:func:`one_shot_pick_options`)
  reads the **Picking** Settings tab's ``picking.picker`` /
  ``picking.tolerance`` keys live, at arm time -- the persistent pick
  holders own their own options instead (``base/arming.py``'s
  ``plotter_chords``, applied by
  :meth:`~_pva.controllers.viewport.ViewportController.
  apply_plotter_settings`).
- ``viewport.disarm_pick()`` -- leave pick mode (optional; called when
  present).

Writes run inside the error boundary, so a validation failure lands in
the terminal, never in the viewport.  A pick disarms either way; a STR
parameter receives the canonical ``"r,t,p"`` comma form (``ManualArrayNode.
values``), any other kind (VECTOR: a shape's centerc, a Camera position)
the plain ``(r, t, p)`` tuple.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from pyvisual.core.parsers import cartesian_to_spherical

from ..base.errors import PvaError, ValidationError
from ..base.params import ParamKind
from ..base.settings import Settings, get_settings
from ..models.graph import GraphModel
from ..models.terminal import TerminalModel
from .abc import Controller

if TYPE_CHECKING:
    from ..views.viewport import PlotViewport
    from .history import HistoryController

__all__ = ["UInputController", "PickAdapter", "one_shot_pick_options"]


def one_shot_pick_options(settings: Settings) -> dict[str, object]:
    """The ⌖ one-shot pick's ``enable_point_picking`` options, read
    live from the **Picking** Settings tab (``picking.picker`` /
    ``picking.tolerance``) -- unlike a persistent pick holder's own
    options, the one-shot pick is not tied to any node."""
    return {
        "picker": str(settings.get("picking.picker")),
        "tolerance": float(settings.get("picking.tolerance")),
    }


class UInputController(Controller):
    """Arm the viewport; route the picked value into a parameter.

    Parameters
    ----------
    graph_model : GraphModel
        The observable graph adapter (parameter writes go through the
        wrapped node's ParameterSet, so the standard dirty cycle runs).
    terminal_model : TerminalModel, optional
        Guarded failures land here.
    viewport : object, optional
        The injected viewport handle (``arm_pick`` / ``disarm_pick``).
    """

    def __init__(
        self,
        graph_model: GraphModel,
        terminal_model: TerminalModel | None = None,
        viewport: object | None = None,
    ) -> None:
        super().__init__(graph_model, terminal_model)
        self.viewport = viewport
        self._armed: tuple[int, str] | None = None
        #: The pending callback-mode target (:meth:`arm_callback`),
        #: and the viewport it was armed on -- ``None``/``None`` while
        #: a parameter is armed instead (or nothing is armed).
        self._on_picked: Callable[[tuple[float, float, float]], None] | None = None
        self._armed_viewport: object | None = None
        #: Resolves a Plotter node id to its live viewport
        #: (:meth:`arm_plotter_pick`); the app wires
        #: ``ViewportController.viewport_for_plotter``.
        self.resolve_viewport: Callable[[int], object | None] | None = None
        #: Optional hook: when set, a successful pick write records a
        #: pre-write snapshot, coalesced
        #: per ``("param", node_id, name)``.  ``None`` (default) is a
        #: no-op.
        self.history: HistoryController | None = None

    @property
    def armed(self) -> tuple[int, str] | None:
        """The armed ``(node_id, parameter name)`` target, or None
        (also None while a callback-mode pick, :meth:`arm_callback`,
        is pending)."""
        return self._armed

    def arm(self, node_id: int, param_name: str) -> bool:
        """Arm the pick: the next viewport pick writes this parameter.

        Returns
        -------
        bool
            True when armed; False on a guarded failure (unknown node
            or parameter -- logged to the terminal).
        """

        def _arm() -> None:
            node = self.graph_model.base.node(node_id)
            if param_name not in node.params:
                raise ValidationError(f"node {node_id} has no parameter {param_name!r}")
            self._supersede(self.viewport)
            self._armed = (int(node_id), param_name)
            if self.viewport is not None:
                self.viewport.arm_pick(
                    self._on_pick, one_shot_pick_options(get_settings())
                )

        ok, _ = self.guard(_arm, node_id=node_id, context="uinput arm")
        return ok

    def arm_callback(
        self,
        callback: Callable[[tuple[float, float, float]], None],
        viewport: object | None = None,
    ) -> bool:
        """Arm a pick that delivers the picked ``(r, t, p)`` straight
        to ``callback`` instead of writing a parameter (the Camera
        tab's ⌖ buttons) -- :attr:`armed` stays ``None`` throughout.

        Parameters
        ----------
        callback : callable
            Called with the picked ``(r, t, p)`` triple, inside the
            error boundary (context ``"uinput pick"``) -- a raising
            callback is logged, never raised into the viewport.
        viewport : object, optional
            The ``arm_pick``/``disarm_pick`` target for this pick
            (normally a :class:`PickAdapter`); defaults to
            :attr:`viewport`.

        Returns
        -------
        bool
            True when armed; False on a guarded failure.
        """

        def _arm() -> None:
            target = viewport if viewport is not None else self.viewport
            self._supersede(target)
            self._on_picked = callback
            self._armed_viewport = target
            if target is not None:
                target.arm_pick(self._on_pick, one_shot_pick_options(get_settings()))

        ok, _ = self.guard(_arm, context="uinput arm")
        return ok

    def arm_plotter_pick(
        self,
        plotter_node_id: int,
        callback: Callable[[tuple[float, float, float]], None],
    ) -> bool:
        """Arm a one-shot pick on Plotter ``plotter_node_id``'s own
        live viewport (resolved via :attr:`resolve_viewport`),
        delivering the picked ``(r, t, p)`` to ``callback``
        (:meth:`arm_callback`, wrapped in a :class:`PickAdapter`) --
        the Camera tab's ⌖ buttons, which target the selected combo
        Plotter's viewport rather than unconditionally the main one.

        Returns
        -------
        bool
            True when armed; False on a guarded failure (no resolvable
            viewport for that Plotter -- logged to the terminal).
        """

        def _arm() -> bool:
            viewport = (
                self.resolve_viewport(plotter_node_id)
                if self.resolve_viewport is not None
                else None
            )
            if viewport is None:
                raise ValidationError(
                    f"Plotter {plotter_node_id} has no live viewport"
                )
            return self.arm_callback(callback, PickAdapter(viewport))

        ok, result = self.guard(_arm, node_id=plotter_node_id, context="uinput arm")
        return bool(ok and result)

    def _supersede(self, target: object | None) -> None:
        """Forget any pending pick target so the latest arm wins: a
        parameter pane ⌖ press after a Camera-tab ⌖ press (or the
        reverse) leaves exactly one target armed.  A viewport armed
        for the previous target is disarmed unless it is ``target``
        itself, which is about to be re-armed."""
        previous = self._armed_viewport
        if previous is None and self._armed is not None:
            previous = self.viewport  # a parameter target always arms the main viewport
        self._armed = None
        self._on_picked = None
        self._armed_viewport = None
        if previous is not None and previous is not target:
            self._disarm_viewport(previous)

    def cancel(self) -> None:
        """Disarm the pick target (parameter arm or callback arm)
        without writing anything."""
        viewport = self._armed_viewport if self._armed_viewport is not None else self.viewport
        self._armed = None
        self._on_picked = None
        self._armed_viewport = None
        self._disarm_viewport(viewport)

    # -- the pick callback -------------------------------------------------

    def _on_pick(self, rtp: tuple[float, float, float]) -> None:
        """The viewport's pick callback: write the armed parameter (or
        run the armed callback, :meth:`arm_callback`), then disarm.

        The write/callback runs inside the error boundary -- an
        invalid value for the armed parameter, or a raising callback,
        is logged, never raised into the viewport -- and the
        controller disarms whether or not it succeeded.
        """
        armed = self._armed
        callback = self._on_picked
        viewport = self._armed_viewport if self._armed_viewport is not None else self.viewport
        self._armed = None
        self._on_picked = None
        self._armed_viewport = None
        self._disarm_viewport(viewport)
        if armed is not None:
            node_id, param_name = armed

            def _write() -> bool:
                node = self.graph_model.base.node(node_id)
                param = node.params[param_name]
                triple = [float(v) for v in rtp]
                if len(triple) != 3:
                    raise ValidationError(
                        f"picked value must be an (r, t, p) triple; got {rtp!r}"
                    )
                if self.history is not None:
                    self.history.record("Pick", key=("param", node_id, param_name))
                if param.kind is ParamKind.STR:
                    param.set(",".join(str(v) for v in triple))
                else:
                    param.set(tuple(triple))
                return True

            self.guard(_write, node_id=node_id, context="uinput pick")
            return
        if callback is None:
            return

        def _deliver() -> None:
            # callback is arbitrary UI code (a Camera tab fill
            # method) rather than a base-touching write, so any
            # exception -- not just the declared PvaError hierarchy --
            # must land in the terminal, never raise into the
            # viewport.
            try:
                callback(rtp)
            except PvaError:
                raise
            except Exception as exc:
                raise ValidationError(f"{type(exc).__name__}: {exc}") from exc

        self.guard(_deliver, context="uinput pick")

    def _disarm_viewport(self, viewport: object | None = None) -> None:
        target = viewport if viewport is not None else self.viewport
        disarm = getattr(target, "disarm_pick", None)
        if callable(disarm):
            disarm()


# ---------------------------------------------------------------------------
# The viewport pick adapter (moved from app.py)
# ---------------------------------------------------------------------------


class PickAdapter:
    """xyz → rtp bridge between :class:`~_pva.views.viewport.
    PlotViewport`'s one-shot :meth:`~_pva.views.viewport.
    PlotViewport.arm_pick` and :class:`UInputController` (which expects
    coordinate-convention rtp; the viewport hands over a Cartesian
    plotter-space point -- or, on an :class:`~_pva.base.nodes.plotter.
    RTPPlotterNode`'s viewport (``viewport.frame == "spherical"``), the
    already-untransformed ``(r, t, p)`` triple, passed straight through
    with no conversion, "no transform anywhere").  A pickable
    parameter's ⌖ (:meth:`UInputController.arm`) always wraps the
    **main** viewport this way (SCHEMA § Plotter); the Camera tab's own
    ⌖ buttons (:meth:`UInputController.arm_plotter_pick`) wrap whichever
    Plotter's viewport the combo currently targets instead.  A
    Plotter's own persistent pick mode / camera-event tracking (armed
    from its wired event holders, ``base/arming.py``) is wired directly
    by :meth:`~_pva.controllers.viewport.ViewportController.
    apply_plotter_settings`, per Plotter -- not through this adapter."""

    def __init__(self, viewport: PlotViewport) -> None:
        self._viewport = viewport

    def arm_pick(
        self,
        callback: Callable[[tuple[float, float, float]], None],
        options: dict[str, object] | None = None,
    ) -> None:
        def _to_rtp(xyz: tuple[float, float, float]) -> None:
            if getattr(self._viewport, "frame", "cartesian") == "spherical":
                r, t, p = xyz
            else:
                r, t, p = cartesian_to_spherical(*xyz)
            callback((float(r), float(t), float(p)))

        self._viewport.arm_pick(_to_rtp, options)

    def disarm_pick(self) -> None:
        self._viewport.disarm_pick()

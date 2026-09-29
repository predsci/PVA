"""MacroController: fires session macros (SCHEMA, "Macros").

Macro Mode is a session-scoped toggle (:attr:`MacroController.active`)
gating whether a matched key/wheel gesture does anything at all; the
*scope* gate (a 3D viewport must hold keyboard focus) is enforced one
layer up, by the view-layer's ``MacroKeyFilter``
(``views/macro_keys.py``) before it ever calls :meth:`~MacroController.
fire` -- this controller only ever sees gestures already known to be
in-scope, and just asks "is there a macro bound to these keys, and is
the mode on".

:meth:`fire` is the whole firing path: resolve the macro (``base.
macro_for_keys``), route a ``trigger`` action through the injected
``request_action`` hook (BUTTON parameters never go through
:func:`~_pva.base.macros.apply_macro`, which refuses them), and
otherwise compute the new value with :func:`~_pva.base.macros.
apply_macro` and write it with :meth:`~_pva.base.params.Parameter.set`
under the usual :class:`~.abc.Controller` error boundary -- loud, on
purpose: ``Parameter.set`` fires the same change hook a Parameters-pane
edit would, so the pane re-renders and a pass gets requested exactly
like any other edit.  A write that would land on the parameter's
current effective value is skipped (no spurious dirty/pass).

Key auto-repeat (a physical key held down) is honored only for the
five amount-carrying action categories
(:data:`~_pva.base.macros.REPEATABLE_ACTIONS`) -- a toggle/on/off/
next/previous/trigger macro fires once per physical press; the view
layer still consumes the repeated event either way (the plotter must
never see it), :meth:`fire` just no-ops on it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from ..base.errors import ValidationError
from ..base.macros import REPEATABLE_ACTIONS, apply_macro
from ..models.graph import GraphModel
from ..models.terminal import TerminalModel
from .abc import Controller

if TYPE_CHECKING:
    from .history import HistoryController

__all__ = ["MacroController"]


class MacroController(Controller):
    """Session macros: the Macro Mode toggle and the firing path.

    Parameters
    ----------
    graph_model : GraphModel
        The observable graph adapter (macro definitions and their
        target nodes/parameters live in ``graph_model.base``).
    request_action : callable
        ``request_action(node_id, param_name)`` -- routes a
        ``trigger`` macro (a BUTTON target) exactly like the
        Parameters pane's own action button
        (``GraphEditingController.request_action``).
    terminal_model : TerminalModel, optional
        Guarded failures land here (:class:`~.abc.Controller`'s error
        boundary).

    Attributes
    ----------
    on_active_changed : callable or None
        ``on_active_changed(active)`` -- fires only when :attr:`active`
        actually changes (:meth:`set_active` / :meth:`toggle`); the
        Macros menu's checkable action, the viewport corner hint, and
        one log line all hang off this single hook.
    """

    def __init__(
        self,
        graph_model: GraphModel,
        *,
        request_action: Callable[[int, str], object],
        terminal_model: TerminalModel | None = None,
    ) -> None:
        super().__init__(graph_model, terminal_model)
        self._request_action = request_action
        self._active = False
        self.on_active_changed: Callable[[bool], None] | None = None
        #: Optional hook: when set, a written (non-trigger) macro fire
        #: records a pre-write snapshot, coalesced per
        #: ``("param", node_id, param)`` -- auto-repeat collapses into
        #: one entry.  ``None`` (default) is a no-op.
        self.history: HistoryController | None = None

    # -- Macro Mode toggle -----------------------------------------------------

    @property
    def active(self) -> bool:
        """True while Macro Mode is on."""
        return self._active

    def set_active(self, active: bool) -> None:
        """Set Macro Mode on/off; fires :attr:`on_active_changed` only
        when it actually changed."""
        active = bool(active)
        if active == self._active:
            return
        self._active = active
        if self.on_active_changed is not None:
            self.on_active_changed(active)

    def toggle(self) -> None:
        """Flip Macro Mode (the Macros ▸ Macro Mode action / ``Ctrl+M``)."""
        self.set_active(not self._active)

    # -- firing ------------------------------------------------------------

    def fire(self, keys: str, *, auto_repeat: bool = False) -> bool:
        """Fire the macro bound to ``keys``, if any and if active.

        Returns
        -------
        bool
            ``False`` when inactive or no macro is bound to ``keys`` --
            the caller (``MacroKeyFilter``) then lets the event through
            unconsumed.  ``True`` otherwise (the event is consumed),
            whether or not anything was actually written -- an
            auto-repeat on a non-repeatable action, a guarded failure
            (an unknown node/parameter, a disabled parameter, a
            :class:`~_pva.base.errors.ValidationError` from
            :func:`~_pva.base.macros.apply_macro`), and a no-op write
            (new value equals the current one) all still return
            ``True``.
        """
        if not self._active:
            return False
        graph = self.graph_model.base
        macro = graph.macro_for_keys(keys)
        if macro is None:
            return False
        if auto_repeat and macro.action not in REPEATABLE_ACTIONS:
            return True
        if macro.action == "trigger":
            self._request_action(macro.node_id, macro.param)
            return True

        def _write() -> None:
            if macro.node_id not in graph:
                raise ValidationError(
                    f"macro: node {macro.node_id} no longer exists"
                )
            node = graph.node(macro.node_id)
            if macro.param not in node.params:
                raise ValidationError(
                    f"macro: node {macro.node_id} has no parameter "
                    f"{macro.param!r}"
                )
            param = node.params[macro.param]
            if not param.enabled:
                raise ValidationError(
                    f"macro: parameter {macro.param!r} is disabled "
                    f"(port-shadowed)"
                )
            value = apply_macro(param, macro)
            if value == param.effective:
                return
            if self.history is not None:
                self.history.record(
                    f"Macro: {macro.action}",
                    key=("param", macro.node_id, macro.param),
                )
            param.set(value)

        self.guard(_write, node_id=macro.node_id, context="macro")
        return True

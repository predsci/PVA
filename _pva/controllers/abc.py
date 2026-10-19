"""The controller protocol: shared references, lifecycle, error boundary.

Controllers are the wiring-and-scheduling layer (SCHEMA, "Project
layout"): they hold references to the models (and, where wired, views),
drive base through the models' mutating pass-throughs (GUI edits) or
directly (the evaluation worker), and own the **error boundary** —
errors raise in base, are caught *here*, and are routed to the terminal
pane as :class:`~_pva.models.terminal.LogRecord` entries, never as
blocking dialogs.

The boundary is :meth:`Controller.guard`: run a base-touching callable;
on any :class:`~_pva.base.errors.PvaError` append a
severity-``'error'`` record (node id, title, message) to the terminal
model and return ``(False, None)``.  On success it returns ``(True,
func()'s result)`` -- the explicit ``ok`` flag lets a
caller whose wrapped callable legitimately returns a falsy value (e.g.
``identity_edit``'s ``bool``) distinguish "guarded failure" from "guard
succeeded and the result itself is falsy" without a ``bool(...)``
wrapper.  Non-PvaError exceptions are genuine bugs and propagate — the
boundary catches the application's declared error hierarchy only.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

from ..base.errors import PvaError
from ..models.graph import GraphModel
from ..models.metrics import MetricsModel
from ..models.terminal import LogRecord, TerminalModel

__all__ = ["Controller", "chain_callbacks"]

_T = TypeVar("_T")


def chain_callbacks(
    previous: Callable[..., None] | None,
    handler: Callable[..., None],
) -> Callable[..., None]:
    """Chain ``handler`` after ``previous`` on a single-slot hook.

    The previous callable (when any) fires first; used wherever a
    controller subscribes to a plain-callable hook that another layer
    may already hold (the model-layer convention of ``models/abc.py``).

    Parameters
    ----------
    previous : callable or None
        The callable currently installed on the hook.
    handler : callable
        The new handler to append.

    Returns
    -------
    callable
        The chained callable (or ``handler`` itself when ``previous``
        is None).
    """
    if previous is None:
        return handler

    def chained(*args: Any, **kwargs: Any) -> None:
        previous(*args, **kwargs)
        handler(*args, **kwargs)

    return chained


class Controller:
    """Base controller: model references, lifecycle, the error boundary.

    Parameters
    ----------
    graph_model : GraphModel, optional
        The observable graph adapter (GUI edits go through it).
    terminal_model : TerminalModel, optional
        The terminal pane's log model — the error boundary's sink.
        Without one, guarded errors are swallowed silently (headless
        use); every GUI assembly wires one.
    metrics_model : MetricsModel, optional
        The metrics pane's model, where the subclass feeds it.

    Notes
    -----
    ``attach()`` / ``teardown()`` are the idempotent lifecycle pair:
    subclasses override :meth:`_attach` / :meth:`_teardown` to connect
    and disconnect model signals and hooks.  Construction never
    attaches — the assembling caller decides when a controller goes
    live.
    """

    def __init__(
        self,
        graph_model: GraphModel | None = None,
        terminal_model: TerminalModel | None = None,
        metrics_model: MetricsModel | None = None,
    ) -> None:
        self.graph_model = graph_model
        self.terminal_model = terminal_model
        self.metrics_model = metrics_model
        self._attached = False

    # -- lifecycle ---------------------------------------------------------

    @property
    def attached(self) -> bool:
        """True while the controller's connections are live."""
        return self._attached

    def attach(self) -> None:
        """Connect model signals/hooks (idempotent)."""
        if self._attached:
            return
        self._attached = True
        self._attach()

    def teardown(self) -> None:
        """Disconnect model signals/hooks (idempotent)."""
        if not self._attached:
            return
        self._teardown()
        self._attached = False

    def _attach(self) -> None:
        """Subclass hook: make the connections.  Default: no-op."""

    def _teardown(self) -> None:
        """Subclass hook: undo :meth:`_attach`.  Default: no-op."""

    def rebind_graph(self, graph_model: GraphModel) -> None:
        """Point this controller at a replacement :class:`GraphModel`
        (session load).  Re-attaches when currently attached so signal
        connections follow the new model."""
        was_attached = self._attached
        if was_attached:
            self.teardown()
        self.graph_model = graph_model
        if was_attached:
            self.attach()

    # -- the error boundary ------------------------------------------------

    def guard(
        self,
        func: Callable[[], _T],
        *,
        node_id: int | None = None,
        context: str = "",
    ) -> tuple[bool, _T | None]:
        """Run ``func`` under the controller error boundary.

        Any :class:`PvaError` is caught, routed to the terminal model as
        a severity-``'error'`` :class:`LogRecord` (node id, title,
        message — never a dialog), and ``(False, None)`` is returned.
        Non-PvaError exceptions propagate (they are bugs, not
        user-facing failures).

        Parameters
        ----------
        func : callable
            A zero-argument callable performing the base call(s).
        node_id : int, optional
            The originating node, for the record; when omitted, an
            :class:`~_pva.base.errors.EvaluationError`'s own
            ``node_id`` is used if it carries one.
        context : str, optional
            A short prefix naming the operation (``'connect'``,
            ``'export'``, ...), prepended to the message.

        Returns
        -------
        (bool, object or None)
            ``(True, func()'s result)`` on success, ``(False, None)``
            on a guarded failure.
        """
        try:
            return True, func()
        except PvaError as exc:
            nid = node_id
            if nid is None:
                nid = getattr(exc, "node_id", None)
            message = f"{context}: {exc}" if context else str(exc)
            self.log("error", message, node_id=nid)
            return False, None

    def log(
        self,
        severity: str,
        message: str,
        *,
        node_id: int | None = None,
        title: str | None = None,
    ) -> None:
        """Append one record to the terminal model (no-op without one).

        Parameters
        ----------
        severity : str
            ``'error'``, ``'warning'``, or ``'info'``.
        message : str
            The message text.
        node_id : int, optional
            The originating node's id.
        title : str, optional
            The record title; defaults to the node's current title (when
            the node is still in the wrapped graph) or ``'application'``.
        """
        if self.terminal_model is None:
            return
        if title is None:
            title = "application"
            if (
                node_id is not None
                and self.graph_model is not None
                and node_id in self.graph_model.base
            ):
                title = self.graph_model.base.node(node_id).title
        self.terminal_model.append(LogRecord(severity, node_id, title, message))

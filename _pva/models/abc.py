"""The model-layer adapter contract (SCHEMA, "Project layout").

Models are **thin Qt adapters making base observable**: each
:class:`BaseModel` is a :class:`~PySide6.QtCore.QObject` holding a
reference to one base object and turning that object's plain-callable
hooks into Qt signals.  Models hold no graph logic of their own — every
mutation delegates to base, every derived value is read from base.

Signal naming convention
------------------------
Signals are named in **past-tense camelCase** for events that already
happened on base (``nodeAdded``, ``edgeRemoved``, ``stateChanged``,
``parameterChanged``, ``recordAppended``, ``metricsChanged``): a model
signal always reports a completed base mutation, never an intention.

The ``_emit`` seam
------------------
Every signal emission routes through the single :meth:`BaseModel._emit`
method (``self._emit("nodeAdded", node_id)``), never through
``signal.emit`` directly.  This is deliberate: headless tests replace
``_emit`` on an instance with a recording fake and verify the model's
*logic* without touching real Qt signal machinery (the environment's
dual-Qt clash blocks event-loop runs; plain QObject construction and
signal emission work, but tests stay independent of them).

Subscribe / teardown lifecycle
------------------------------
Base hooks are **single-slot**: ``Node.on_changed``,
``Graph.on_dirtied``, and ``ParameterSet.on_change`` each hold exactly
one callable, and base objects may already carry one (the Graph installs
``Node.on_changed`` for the dirty walk; a Node installs its params'
``on_change``).  :meth:`BaseModel.subscribe` therefore **chains**: the
previous callable is preserved and invoked first, then the model's
handler.  :meth:`BaseModel.teardown` restores every hook to exactly what
it was before ``subscribe``.  Construction never attaches -- the caller
(a controller, or the model that owns this one) decides when the
model goes live.

Threading discipline
--------------------
Models are **GUI-thread objects** under the single-writer discipline of
SCHEMA's Execution model: only the GUI thread constructs models, calls
their mutating pass-throughs, and receives their signals.  The
evaluation worker never touches a model directly — it reports through queued
connections / the controller boundary.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject

__all__ = ["BaseModel"]


class BaseModel(QObject):
    """A thin Qt adapter over one base object.

    Parameters
    ----------
    base : object or None
        The wrapped base object (a ``Graph``, ``Node``,
        ``ParameterSet``, ...).  ``None`` for models with no base
        counterpart (the terminal log).
    parent : QObject, optional
        The usual Qt ownership parent.

    Notes
    -----
    Subclasses declare their signals as class attributes and emit them
    exclusively through :meth:`_emit`; they attach base callbacks by
    overriding :meth:`_attach` and calling :meth:`_chain_hook` /
    :meth:`_chain_attr` there.
    """

    def __init__(self, base: object | None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._base = base
        self._restorers: list[Callable[[], None]] = []
        self._subscribed = False

    # -- base access ---------------------------------------------------------

    @property
    def base(self) -> Any:
        """The wrapped base object (read-only reference)."""
        return self._base

    @property
    def subscribed(self) -> bool:
        """True while base callbacks are attached."""
        return self._subscribed

    # -- the emission seam ---------------------------------------------------

    def _emit(self, name: str, *args: object) -> None:
        """Emit the signal named ``name`` with ``args``.

        The single emission pathway of the model layer: tests replace
        this method on an instance to record emissions without touching
        Qt.  ``name`` must be a declared signal attribute of the class.
        """
        getattr(self, name).emit(*args)

    # -- lifecycle -----------------------------------------------------------

    def subscribe(self) -> None:
        """Attach this model's base callbacks (idempotent).

        Single-slot base hooks are chained, never replaced: any
        previously installed callable keeps firing, first.
        """
        if self._subscribed:
            return
        self._subscribed = True
        self._attach()

    def teardown(self) -> None:
        """Detach base callbacks, restoring every hook to its
        pre-subscribe callable (idempotent)."""
        if not self._subscribed:
            return
        for restore in reversed(self._restorers):
            restore()
        self._restorers.clear()
        self._subscribed = False

    def _attach(self) -> None:
        """Attach base callbacks; called once per :meth:`subscribe`.

        Default: no-op (not every model observes a base hook).
        """

    # -- hook chaining helpers ----------------------------------------------

    def _chain_attr(
        self,
        obj: object,
        attr: str,
        handler: Callable[..., None],
    ) -> None:
        """Chain ``handler`` onto the single-slot hook attribute
        ``obj.<attr>`` (e.g. ``Graph.on_dirtied``, ``Node.on_changed``).

        The previous callable (possibly ``None``) is invoked first;
        teardown restores it verbatim.
        """
        self._chain_hook(
            lambda: getattr(obj, attr),
            lambda cb: setattr(obj, attr, cb),
            handler,
        )

    def _chain_hook(
        self,
        get_current: Callable[[], Callable[..., None] | None],
        install: Callable[[Callable[..., None] | None], None],
        handler: Callable[..., None],
    ) -> None:
        """Chain ``handler`` onto a single-slot hook with explicit
        get/install accessors (for hooks behind a registration method,
        e.g. ``ParameterSet.on_change``)."""
        prev = get_current()

        def chained(*args: object, **kwargs: object) -> None:
            if prev is not None:
                prev(*args, **kwargs)
            handler(*args, **kwargs)

        install(chained)
        self._restorers.append(lambda: install(prev))

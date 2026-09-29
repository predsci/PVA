"""The Engine ABC: the lifecycle contract every engine wrapper meets.

An engine is the stateful producer a Generator node wraps (a psi_io
reader handle, the mapflpy TracerMP subprocess, a remote-archive
client).  Engines are **Qt-free** and may block their calling thread —
all engine work runs on the evaluation worker (SCHEMA, "Execution
model"), never on the GUI thread.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

from ..summary import PayloadSummary

__all__ = ["Engine"]


class Engine(ABC):
    """Abstract engine: build/dispose lifecycle plus the single call entry.

    **Determinism contract (Rule 7).**  An engine must be deterministic:
    identical inputs (files, wired sources) + identical call parameters
    yield identical outputs.  Sessions store only the graph recipe —
    reloading re-runs every engine call and must reproduce the same
    scene from the same files (or, for network engines, from the remote
    archives or their local fetch cache).

    Notes
    -----
    - :meth:`build` acquires the engine's resources; an idempotent guard
      (return early when already built) is acceptable.  Implementations
      set ``self._built``.
    - :meth:`dispose` releases them and must be safe to call twice.
    - :meth:`call` is the single entry the ``Routine.run`` path uses to
      materialize data.
    - ``supports_interrupt`` declares hard-interrupt capability
      (a subprocess kill); the default :meth:`interrupt` raises
      ``NotImplementedError``.
    - ``subtype`` names the generator subtype this engine handle carries
      as a payload (``'reader'``, ``'tracer'``, ...): ``kind_of(engine)``
      maps it to ``generator(<subtype>)`` for Rule 1 matching.
    """

    __slots__ = ("_built",)

    #: True for engines that can be hard-interrupted mid-call.
    supports_interrupt: ClassVar[bool] = False

    #: The generator subtype of this engine handle (Rule 1 refinement).
    subtype: ClassVar[str | None] = None

    def __init__(self) -> None:
        self._built = False

    @property
    def built(self) -> bool:
        """True while the engine's resources are acquired."""
        return self._built

    @abstractmethod
    def build(self) -> None:
        """Acquire the engine's resources (open files, start
        subprocesses).  Idempotent: a second call on a built engine is a
        no-op.  Implementations set ``self._built = True``.

        Raises
        ------
        EngineError
            If the engine cannot be built.
        """

    @abstractmethod
    def dispose(self) -> None:
        """Release the engine's resources.  Safe to call twice (and on a
        never-built engine).  Implementations set ``self._built = False``.
        """

    def interrupt(self) -> None:
        """Hard-interrupt the in-flight call.

        Only meaningful when ``supports_interrupt`` is True; the default
        raises.

        Raises
        ------
        NotImplementedError
            When the engine declares no interrupt support.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support interrupt")

    @abstractmethod
    def call(self, routine_name: str, **kwargs: Any) -> object:
        """Run one materialization call — the single entry the
        ``Routine.run`` path uses.

        Parameters
        ----------
        routine_name : str
            Which materialization to run (``'slice'``, ``'trace_fwd'``,
            ...).
        **kwargs
            The routine's forwarded parameter dictionary.

        Returns
        -------
        object
            The materialized payload.

        Raises
        ------
        EngineError
            If the call fails.
        """

    def summary(self) -> PayloadSummary | None:
        """A cheap, display-ready description of this engine handle, or
        ``None`` when the handle carries nothing worth describing.

        A generator handle is itself a payload wherever it lands on a
        wire (``kind_of`` maps it to ``generator(<subtype>)``), so
        ``models.payload.payload_summary`` delegates straight here
        (``isinstance(payload, Engine) -> payload.summary()``) rather
        than special-casing every concrete engine class.  The default
        returns ``None`` (most engines -- a plain file/table/tracer
        handle -- have no useful per-quantity or per-component
        breakdown to show); :class:`~_pva.base.engines.fileset.
        FileSetEngine` is the one override today (SCHEMA, "directory
        sets": one component dot per quantity on its node card).
        """
        return None

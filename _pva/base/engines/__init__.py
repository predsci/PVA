"""Engine wrappers: the stateful producers a Generator node builds.

Each concrete engine (``reader.ReaderEngine``, ``table.TableEngine``,
``tracer.TracerEngine``, ``spacecraft.SpacecraftEngine``,
``fileset.FileSetEngine``) is reached through its own submodule, not
this package's namespace -- this
package re-exports only the shared :class:`~_pva.base.engines.abc.
Engine` contract every one of them implements.  Engines are Qt-free
and may block their calling
thread; all engine work runs on the evaluation worker (SCHEMA,
"Execution model"), never the GUI thread.
"""

from __future__ import annotations

from .abc import Engine

__all__ = ["Engine"]

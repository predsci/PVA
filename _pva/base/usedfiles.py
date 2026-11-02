"""Files in use: the on-disk files an engine handle reads.

A node that reads from disk reports ``(label, absolute path)`` pairs
through a duck-typed ``used_files()``; this module resolves them from
the engine handle so every consumer (readers, Read, Trace, Tracer,
Vector Field) labels the same file the same way.  Qt-free.
"""

from __future__ import annotations

import os

from .engines.abc import Engine
from .engines.fileset import FileSetEngine
from .engines.geometry_file import GeometryEngine
from .engines.reader import ReaderEngine
from .engines.table import TableEngine
from .engines.tracer import TracerEngine
from .engines.vector_field import VectorFieldEngine

__all__ = ["absolute", "engine_files"]

FileRows = tuple[tuple[str, str], ...]


def absolute(path: object) -> str:
    """``path`` as an absolute, user-expanded string."""
    return os.path.abspath(os.path.expanduser(os.fspath(path)))


def engine_files(
    engine: Engine | None,
    component: str | None = None,
    *,
    sequence: int | None = None,
) -> FileRows:
    """The ``(label, absolute path)`` pairs ``engine`` reads.

    A single-file reader reports ``file``; a directory set reports the
    selected sequence's file for ``component``'s quantity (every
    configured quantity when ``component`` is ``None``) plus its time
    table when set; a Vector Field reports one row per ``r``/``t``/``p``
    member; a Tracer reports ``br``/``bt``/``bp``.  An unbuilt directory
    set or an unknown engine reports nothing.  ``sequence`` names the
    on-disk sequence to report for directory sets (default: each
    member's selected step).
    """
    if isinstance(engine, (ReaderEngine, TableEngine, GeometryEngine)):
        return (("file", absolute(engine.file.path)),)
    if isinstance(engine, FileSetEngine):
        if not engine.built:
            return ()
        spec = engine.spec
        quantities = (
            (engine.resolve_quantity(component),)
            if component is not None
            else spec.quantities
        )
        step = engine.sequence if sequence is None else sequence
        rows = [(q, absolute(engine.path_for(q, step))) for q in quantities]
        if spec.time.table_path:
            rows.append(("time table", absolute(spec.time.table_path)))
        return tuple(rows)
    if isinstance(engine, VectorFieldEngine):
        rows = []
        for slot, member in zip(("r", "t", "p"), engine.members):
            handle = member.handle
            if isinstance(handle, FileSetEngine):
                if not handle.built:
                    continue
                quantity = handle.resolve_quantity(member.component)
                path = handle.path_for(
                    quantity, handle.sequence if sequence is None else sequence
                )
            elif hasattr(handle, "file"):
                path = handle.file.path
            else:
                continue
            rows.append((slot, absolute(path)))
        return tuple(rows)
    if isinstance(engine, TracerEngine):
        return tuple(
            (port, absolute(path)) for port, path in zip(("br", "bt", "bp"), engine.paths)
        )
    return ()

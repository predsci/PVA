"""TerminalModel: the append-only log behind the terminal pane.

The terminal pane is the application's log surface (SCHEMA, "GUI
surfaces"): errors are reported here, never as blocking popups —
evaluation and export failures log the node id, title, and message,
paired with the node's error badge.  This model has **no base
counterpart** (``base`` is ``None``): base never logs (it raises, or
returns a :class:`~_pva.base.graph.PassResult` the controllers
read), so records are appended by the controller boundary.

Retention is a **max-length ring**: the model keeps at most
``max_records`` entries (default 5000) and silently drops the oldest on
overflow — the terminal is a live surface, not an archive.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

from PySide6.QtCore import QObject, Signal

from .abc import BaseModel

__all__ = ["SEVERITIES", "LogRecord", "TerminalModel"]

#: Legal record severities.
SEVERITIES: tuple[str, str, str] = ("error", "warning", "info")


@dataclass(frozen=True)
class LogRecord:
    """One terminal-pane entry.

    Parameters
    ----------
    severity : str
        ``'error'``, ``'warning'``, or ``'info'``.
    node_id : int or None
        The originating node's id, or ``None`` for application-level
        messages.
    title : str
        The originating node's title (or a message source label).
    message : str
        The message text.
    timestamp : float
        Seconds since the epoch; defaults to ``time.time()`` at
        creation.
    """

    severity: str
    node_id: int | None
    title: str
    message: str
    timestamp: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if self.severity not in SEVERITIES:
            raise ValueError(
                f"unknown severity {self.severity!r}; expected one of {SEVERITIES}"
            )


class TerminalModel(BaseModel):
    """The append-only, ring-buffered log model (no base object).

    Parameters
    ----------
    max_records : int, optional
        The ring capacity; the oldest record is dropped on overflow.
        Default 5000.
    parent : QObject, optional
        The usual Qt ownership parent.
    """

    recordAppended = Signal(object)  # LogRecord
    #: Emitted after :meth:`clear` empties the ring.
    cleared = Signal()

    def __init__(self, max_records: int = 5000, parent: QObject | None = None) -> None:
        super().__init__(None, parent)
        if max_records < 1:
            raise ValueError(f"max_records must be >= 1, got {max_records}")
        self._records: deque[LogRecord] = deque(maxlen=max_records)

    @property
    def max_records(self) -> int:
        """The ring capacity."""
        return self._records.maxlen  # type: ignore[return-value]

    def append(self, record: LogRecord) -> None:
        """Append one record (dropping the oldest at capacity) and emit
        ``recordAppended``.

        Raises
        ------
        TypeError
            If ``record`` is not a :class:`LogRecord`.
        """
        if not isinstance(record, LogRecord):
            raise TypeError(f"append takes a LogRecord, got {type(record).__name__}")
        self._records.append(record)
        self._emit("recordAppended", record)

    def records(self) -> tuple[LogRecord, ...]:
        """A snapshot view of the retained records, oldest first."""
        return tuple(self._records)

    def clear(self) -> None:
        """Empty the ring and emit ``cleared``."""
        self._records.clear()
        self._emit("cleared")

    def __len__(self) -> int:
        return len(self._records)

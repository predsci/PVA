"""models — thin Qt adapters making base observable (SCHEMA, "Project
layout").

QObject wrappers emitting signals for node state changes and item models
backing the panes and forms.  Models hold no graph logic of their own:
every mutation delegates to base, every signal reports a completed base
fact.  See ``models/abc.py`` for the adapter contract (signal naming,
the ``_emit`` seam, the subscribe/teardown hook-chaining lifecycle, and
the GUI-thread single-writer discipline).
"""

from .abc import BaseModel
from .graph import GraphModel
from .group import GroupModel
from .metrics import MetricsModel
from .node import NodeModel, RUNTIME_STATES
from .note import NoteModel
from .params import ParameterSetModel, ParamRow
from .payload import ComponentSummary, PayloadSummary, payload_summary, summarize_payload
from .terminal import LogRecord, TerminalModel, SEVERITIES

__all__ = [
    "BaseModel",
    "GraphModel",
    "GroupModel",
    "NoteModel",
    "NodeModel",
    "RUNTIME_STATES",
    "ParameterSetModel",
    "ParamRow",
    "ComponentSummary",
    "PayloadSummary",
    "payload_summary",
    "summarize_payload",
    "TerminalModel",
    "LogRecord",
    "SEVERITIES",
    "MetricsModel",
]

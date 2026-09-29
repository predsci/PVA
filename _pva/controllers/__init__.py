"""controllers — wiring and scheduling (SCHEMA, "Project layout").

The evaluation worker thread (single-flight, node-boundary supersede,
coalescing, per-demand-root commits), graph-edit validation with
terminal-pane rejection reasons, shallow/deep copy, selection
routing, session load/save orchestration, and uinput arming.  Base
defines pass *semantics*; controllers own the thread and the error
boundary — errors raise in base and are caught here, routed to the
terminal pane, never dialogs (``controllers/abc.py``).
"""

from .abc import Controller, chain_callbacks
from .animate import AnimateController
from .dispatch import PassDispatch
from .editing import GraphEditingController
from .feedback import FeedbackRelay
from .history import HistoryController, Snapshot, diff_kind
from .macros import MacroController
from .session import SessionController
from .uinput import UInputController
from .viewport import ViewportController, ViewportLike
from .worker import EvaluationScheduler, EvaluationWorker

__all__ = [
    "AnimateController",
    "Controller",
    "chain_callbacks",
    "diff_kind",
    "EvaluationScheduler",
    "EvaluationWorker",
    "FeedbackRelay",
    "GraphEditingController",
    "HistoryController",
    "MacroController",
    "PassDispatch",
    "Snapshot",
    "UInputController",
    "SessionController",
    "ViewportController",
    "ViewportLike",
]

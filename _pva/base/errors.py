"""Exception hierarchy for base.

Errors raise in base and are caught at the controller boundary, where they
are routed to the terminal pane and node badges -- never blocking dialogs.
"""

from __future__ import annotations


class PvaError(Exception):
    """Root of all application errors."""


class ValidationError(PvaError):
    """A payload, parameter, or edge failed validation."""


class TopologyError(ValidationError):
    """An edge would violate the topology rules (Rules 1-3): kind
    mismatch, occupied input port, or a cycle."""


class AlignmentError(ValidationError):
    """Axis alignment between a target and an operand failed.

    Parameters
    ----------
    message : str
        What failed to align.
    remedy : str, optional
        The suggested in-graph fix (slice / vslice to a common window,
        pair-average the offending axis, or re-materialize with remesh).
    """

    def __init__(self, message: str, remedy: str | None = None) -> None:
        super().__init__(message)
        self.remedy = remedy

    def __str__(self) -> str:  # noqa: D105
        base = super().__str__()
        return f"{base} (remedy: {self.remedy})" if self.remedy else base


class EvaluationError(PvaError):
    """A node's evaluation raised.

    Parameters
    ----------
    message : str
        The failure description.
    node_id : int, optional
        The id of the node whose evaluation failed.
    """

    def __init__(self, message: str, node_id: int | None = None) -> None:
        super().__init__(message)
        self.node_id = node_id


class EvaluationCancelled(EvaluationError):
    """A running node aborted because its pass was superseded."""


class EngineError(EvaluationError):
    """An engine failed to build or a materialization call failed."""


class SessionError(PvaError):
    """A session file could not be read, restored, or written."""

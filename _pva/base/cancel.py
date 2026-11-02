"""Cooperative cancellation seam for long-running node evaluations.

The graph evaluator installs the pass's cancel callable around each node's
``evaluate``; a node running a long loop calls :func:`check_cancelled`
periodically so a superseded pass can abort mid-node.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from .errors import EvaluationCancelled

_CANCEL: ContextVar[Callable[[], bool] | None] = ContextVar("pva_cancel", default=None)


@contextmanager
def evaluation_scope(cancel: Callable[[], bool] | None) -> Iterator[None]:
    """Install ``cancel`` as the active cancel callable for the block.

    Parameters
    ----------
    cancel : callable or None
        Returns True when the pass has been superseded; ``None`` installs
        nothing.
    """
    if cancel is None:
        yield
        return
    token = _CANCEL.set(cancel)
    try:
        yield
    finally:
        _CANCEL.reset(token)


def check_cancelled() -> None:
    """Raise :class:`EvaluationCancelled` when the active pass is superseded.

    A no-op outside an :func:`evaluation_scope`.
    """
    cancel = _CANCEL.get()
    if cancel is not None and cancel():
        raise EvaluationCancelled("evaluation superseded")

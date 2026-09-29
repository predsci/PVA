"""Caching policy decisions (SCHEMA, "Caching policy").

Whether a node *retains* its computed payload between passes is decided
here, from the node's per-node policy plus the auto triggers (fan-out
and evaluation cost).  This module is pure and tiny: the Graph gathers
the trigger inputs (consumer count, last timing, the live
``cache.threshold`` setting) and asks; storage itself lives on the node
(``Node.store_cache`` / ``Node.clear_cache``).
"""

from __future__ import annotations

from .nodes.abc import Node

__all__ = ["should_cache"]


def should_cache(
    node: Node,
    fan_out: int,
    timing: float | None,
    threshold: float,
) -> bool:
    """Decide whether ``node`` should retain its payload between passes.

    Parameters
    ----------
    node : Node
        The node whose ``cache_policy`` applies (``'auto'`` |
        ``'always'`` | ``'never'``; Snapshot nodes are pinned
        ``'always'``).
    fan_out : int
        The node's downstream consumer count (data edges out).
    timing : float or None
        This evaluation's duration in seconds, or None when the node
        was not just timed.
    threshold : float
        The auto-cache timing threshold (live setting
        ``cache.threshold``), in seconds.

    Returns
    -------
    bool
        True iff the payload should be stored: ``'always'`` -> True,
        ``'never'`` -> False, ``'auto'`` -> fan-out above one OR this
        timing above the threshold.
    """
    policy = node.cache_policy
    if policy == "always":
        return True
    if policy == "never":
        return False
    # 'auto': fan-out trigger OR cost trigger.
    return fan_out > 1 or (timing is not None and timing > threshold)

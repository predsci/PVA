"""Comma/space-separated numeric text parsing.

Application-agnostic (like the rest of ``utils/``: nothing here imports
from the package) -- shared by every node that reads a free-form
numeric list from a STR parameter (a manual Array's ``values``, a
shape's position/direction triple, a Camera's ``r,t,p``).  Raises the
stdlib ``ValueError`` on any parse failure; a node's own boundary
(``Node._fail``) is the place that attaches node context and raises
``EvaluationError``.
"""

from __future__ import annotations

import numpy as np

__all__ = ["parse_numbers"]


def parse_numbers(text: str, *, n: int | None = None) -> np.ndarray:
    """Parse a comma/space-separated list of numbers.

    Parameters
    ----------
    text : str
        The raw text, e.g. ``"1, 2, 3"`` or ``"1 2 3"`` -- commas and
        whitespace both separate, and either may repeat or mix freely.
    n : int, optional
        The exact count required (a position/direction triple passes
        ``n=3``); ``None`` (the default) accepts any non-empty count.

    Returns
    -------
    numpy.ndarray
        The parsed values, ``dtype=float64``, shape ``(len(tokens),)``.

    Raises
    ------
    ValueError
        If no numbers are found, the token count does not match ``n``,
        or any token fails to parse as a float.
    """
    tokens = [token for token in text.replace(",", " ").split() if token]
    if not tokens:
        raise ValueError(f"no numbers found in {text!r}")
    if n is not None and len(tokens) != n:
        raise ValueError(
            f"expected {n} number{'s' if n != 1 else ''}, got {len(tokens)} in {text!r}"
        )
    try:
        return np.array([float(token) for token in tokens], dtype=np.float64)
    except ValueError as exc:
        raise ValueError(f"cannot parse {text!r} as numbers: {exc}") from exc

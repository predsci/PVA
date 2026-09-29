"""Shared type aliases and protocols.

Application-agnostic: this module imports nothing from the package.
"""

from __future__ import annotations

import os

type PathLike = str | os.PathLike[str]

#: The plain-data subset every session file and frozen dict is restricted
#: to (scalars, lists, maps -- no anchors, no custom tags).
type PlainData = (
    None | bool | int | float | str | list[PlainData] | dict[str, PlainData]
)

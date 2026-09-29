"""Vendored third-party sources (SCHEMA, "Project layout").

Adapted cuts of external code the engines depend on, kept in-tree so the
app's behavior never shifts under an upstream release:

- ``cohoweb`` -- the spacecraft-archive fetch layer, adapted from
  Predictive Science's `psipytools` (``data/cohoweb.py`` /
  ``data/ephemeris.py`` / ``mas/norm.py``), Apache-2.0.  Provenance and
  the list of adaptations live in the module docstring.

Vendored modules import nothing from the app (no cycles: base imports
*them*) and no Qt.  Failures raise the module's own error type
(``CohowebError``), wrapped in ``EngineError`` at the engine boundary.
"""

from __future__ import annotations

"""Open a file at launch: double-click / argv for ``.pyv`` sessions and
HDF files.

Two things can be dropped on the app -- a Finder/Explorer double-click,
an ``Open With``, or a bare argv path -- and this module is the single
seam both funnel through (:mod:`_pva.run`'s ``PvaApplication`` for the
``QFileOpenEvent``/argv plumbing, this module for what actually happens
to the path):

- a ``.pyv`` session is opened directly (:meth:`~_pva.views.session_ui.
  SessionFiles.open_recent`) -- the usual unsaved-changes prompt applies
  when a session is already open (the Finder case on a running app;
  nothing to prompt on a fresh launch), and the path joins Open Recent.
- an HDF file (``.hdf``/``.h5`` -- ``.hdf5`` is deliberately not
  recognized; the reader engine only knows ``.h5``/``.hdf``) is assumed
  to be a MAS file: a fresh, untitled session is loaded from the stock
  **Data Products / First Axis Slice** template
  (:data:`SEED_TEMPLATE`), and its ``MAS File`` node is repointed at the
  dropped file (``source = "path"``, ``path = <file>``) -- the
  established direct-base pattern (``controllers/macros.py``'s macro
  fire path), followed by one dispatch pass (the template load itself
  already ran one before the patch).
- an unrecognized suffix, or a path that does not exist, logs one
  terminal warning and does nothing else.

Qt-free at import time (module docstring convention shared with
``run.py``): :class:`LaunchOpener` reaches the main window only through
attributes it touches at call time (``open_path``), never at
construction.
"""

from __future__ import annotations

import importlib.resources
from pathlib import Path
from typing import Any, Literal

from ..utils.typing import PathLike

__all__ = ["SEED_TEMPLATE", "classify_launch_path", "LaunchOpener"]

#: The MAS/HDF session-suffix classification (case-insensitive).
_SESSION_SUFFIXES = frozenset({".pyv"})
_HDF_SUFFIXES = frozenset({".hdf", ".h5"})

#: File ▸ New from Template's own project-template path (relative to
#: ``stock_project_templates()``'s root, ``base/stock_templates/``):
#: opening an HDF file at launch seeds this template and repoints its
#: ``MAS File`` node.  One constant, one place --
#: :meth:`LaunchOpener._seed_template_path` is the only reader.
SEED_TEMPLATE = "Data Products/First Axis Slice.pyv"


def classify_launch_path(path: PathLike) -> Literal["session", "hdf"] | None:
    """Classify a launch path by suffix (case-insensitive): ``"session"``
    for ``.pyv``, ``"hdf"`` for ``.hdf``/``.h5``, else ``None`` --
    ``.hdf5`` deliberately included in neither (the reader engine only
    recognizes ``.h5``/``.hdf``)."""
    suffix = Path(path).suffix.lower()
    if suffix in _SESSION_SUFFIXES:
        return "session"
    if suffix in _HDF_SUFFIXES:
        return "hdf"
    return None


class LaunchOpener:
    """Bound to the main window (``PvaApplication.attach_opener``,
    ``_pva/run.py``): :meth:`open_path` is the single entry both a
    ``QFileOpenEvent`` and an argv path funnel through, one path at a
    time, in order.

    Parameters
    ----------
    window : object
        The main window -- reached only through ``window.session_files``
        (:class:`~_pva.views.session_ui.SessionFiles`),
        ``window.core.graph_model.base`` (the live
        :class:`~_pva.base.graph.Graph`), ``window.core.dispatch.
        request_pass``, and ``window._log`` -- all at call time, never
        at construction.
    """

    def __init__(self, window: Any) -> None:
        self._window = window

    def open_path(self, path: PathLike) -> None:
        """Open ``path``: dispatch by :func:`classify_launch_path`, or
        log one terminal warning and no-op for an unrecognized suffix
        or a missing file."""
        path = Path(path)
        kind = classify_launch_path(path)
        if kind is None:
            self._warn(f"cannot open {path}: unrecognized file type")
            return
        if not path.is_file():
            self._warn(f"cannot open {path}: file not found")
            return
        if kind == "session":
            self._window.session_files.open_recent(str(path))
            return
        self._open_hdf(path)

    # -- HDF: seed the First Axis Slice template, then repoint MAS File -----

    def _open_hdf(self, path: Path) -> None:
        seed = str(self._seed_template_path())
        before = self._window.core.graph_model.base
        self._window.session_files.new_from_template(seed)
        graph = self._window.core.graph_model.base
        if graph is before:
            # Canceled at the unsaved-changes prompt, or a guarded load
            # failure -- either way `new_from_template` left the live
            # graph untouched. `current_path` is *not* a load signal
            # here: after any launch-time HDF open the live session is
            # untitled (current_path is already None) with an unsaved
            # MAS File node, so a second HDF open that does not load
            # must not patch that still-live node. `SessionController.
            # _replace_graph` always builds a fresh `Graph` on an actual
            # load (`PvaCore._on_graph_replaced` reassigns `core.
            # graph_model` to it), so identity is the reliable signal.
            return
        node = self._mas_file_node(graph)
        if node is None:
            return
        node.params["source"].set("path")
        node.params["path"].set(str(path))
        self._window.core.dispatch.request_pass()
        self._log(f"Opened {path} with the First Axis Slice template")

    @staticmethod
    def _mas_file_node(graph: Any) -> Any | None:
        for node in graph.nodes():
            if node.type_name == "MAS File":
                return node
        return None

    @staticmethod
    def _seed_template_path() -> Path:
        """:data:`SEED_TEMPLATE` resolved under ``stock_project_
        templates()``'s own root (``base/project_templates.py``'s
        ``importlib.resources.files("_pva.base") / "stock_templates"``,
        one constant, one place)."""
        root = importlib.resources.files("_pva.base") / "stock_templates"
        return Path(str(root)) / SEED_TEMPLATE

    # -- logging --------------------------------------------------------

    def _warn(self, message: str) -> None:
        self._log(message, ok=False)

    def _log(self, message: str, *, ok: bool = True) -> None:
        self._window._log("launch", message, ok=ok)

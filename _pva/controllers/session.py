"""SessionController: save/load orchestration (SCHEMA, "Session file").

Saving stores the graph recipe plus the active Camera id; loading is
**rebuild → re-evaluate** (Rule 7): the
``.pyv`` file is reconstructed into a fresh base Graph, the GraphModel
is replaced, dependent controllers and the scheduler are rebound, and a
full pass is requested — its demand roots are naturally all visible
Plots (and active-Camera ports) of the loaded graph, so the scene
reproduces from the same files.

GraphModel replacement approach (reported per the build contract): the
models API offers no rebind — ``GraphModel.__init__`` builds its
NodeModel registry from the wrapped graph and ``BaseModel.base`` is a
read-only reference — so the controller **constructs a fresh
GraphModel** around the loaded graph, subscribes it, tears the old one
down, rebinds every registered dependent controller
(``Controller.rebind_graph``), and announces the replacement through
:attr:`SessionController.on_graph_replaced` for the assembly (views,
metrics) to rewire.

Worker-side rebind: the scheduler is worker-affine
once the worker thread has started, so rebinding it can never be a
direct GUI-thread call — a pass already queued on the *old* graph would
otherwise start after the swap, resolving ids against the fresh
GraphModel's NodeModels.  :attr:`rebind_trigger` (injected by
``app.build_core`` as :meth:`~_pva.controllers.dispatch.
PassDispatch.rebind`) rebinds through the worker's queued slot instead;
the direct ``scheduler.rebind`` fallback below is for headless/no-
dispatch construction only, where there is no thread to race.

Registry population: loading requires every concrete node type in
``NODE_REGISTRY`` (needed to load 1.6-era / golden-graph sessions), so this
module imports all concrete node modules at import time — assembling an
application (or importing ``_pva.controllers``) populates the registry
as a side effect.

:meth:`new_session` replaces the graph the same way as :meth:`load`
(via the shared :meth:`_replace_graph`), minus the Rule 7 re-evaluation
-- a fresh, empty graph has no demand roots.  Unsaved-changes tracking
is by **fingerprint**, not signal wiring
(``base.session.session_fingerprint``, a stable ``yaml.safe_dump`` of
the graph's session-document shape): :meth:`mark_saved` records the
baseline after every save/load/new-session, and :meth:`is_modified`
compares the live graph against it -- cheap at this application's graph
sizes, and computed only when :attr:`current_path` or a caller actually
needs to know.  :meth:`load` called with ``untitled=True`` (File ▸ New
from Template ▸) instead calls :meth:`mark_unsaved`, an impossible-to-
match baseline that keeps :meth:`is_modified` reporting ``True`` until
the next real save -- the loaded graph is live, but it is not yet
*this session's own file*.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

# Registry population: importing the concrete node modules registers
# every node type NODE_REGISTRY-reconstructible sessions need.
from ..base.nodes import accumulator as _accumulator  # noqa: F401
from ..base.nodes import constructors as _constructors  # noqa: F401
from ..base.nodes import functions as _functions  # noqa: F401
from ..base.nodes import generators as _generators  # noqa: F401
from ..base.nodes import leaves as _leaves  # noqa: F401
from ..base.nodes import plotter as _plotter  # noqa: F401
from ..base.nodes import primitives as _primitives  # noqa: F401
from ..base.graph import Graph
from ..base.nodes.leaves import CameraNode
from ..base.nodes.plotter import XYZPlotterNode
from ..base import custom_colormaps
from ..base.opacity_functions import functions_from_document, library
from ..base.session import (
    ViewportCamera,
    graph_from_document,
    read_session_document,
    save_session,
    session_fingerprint,
    viewports_from_document,
)
from ..models.graph import GraphModel
from ..models.terminal import TerminalModel
from ..utils.typing import PathLike
from .abc import Controller
from .worker import EvaluationScheduler

if TYPE_CHECKING:
    from .history import HistoryController

__all__ = ["SessionController"]

#: :meth:`SessionController.mark_unsaved`'s baseline -- no real
#: ``session_fingerprint`` ever equals the empty string, so
#: :meth:`SessionController.is_modified` reports ``True`` (unsaved)
#: unconditionally until the next :meth:`~SessionController.save`.
_UNSAVED_BASELINE: str = ""


class SessionController(Controller):
    """Save/load orchestration over the live model set.

    Parameters
    ----------
    graph_model : GraphModel
        The current observable graph adapter; replaced on load.
    terminal_model : TerminalModel, optional
        Session failures land here (refuse-newer, malformed files, ...).
    scheduler : EvaluationScheduler, optional
        The fallback (direct, headless-only) rebind target when
        :attr:`rebind_trigger` is not injected.
    dependents : iterable of Controller, optional
        Further controllers (editing, uinput, ...) rebound to the fresh
        GraphModel on load via ``Controller.rebind_graph``.

    Attributes
    ----------
    on_graph_replaced : callable or None
        Plain hook ``(GraphModel)`` fired after a load or new-session
        replaced the model — the assembly rewires views and metrics
        here.
    collect_viewports : callable or None
        Plain hook ``() -> sequence of ViewportCamera`` called by
        :meth:`save` (including ``as_copy``): the per-Plotter viewport
        camera state, read from the live viewports at save time and
        written as the document's ``viewports``.  Unset saves none.
    restore_viewports : callable or None
        Plain hook ``(sequence of ViewportCamera)`` called by
        :meth:`load` after ``on_graph_replaced`` fired and before the
        re-evaluation pass, when the file carries viewport entries.
        Never called by :meth:`new_session` or
        :meth:`replace_graph_for_history`.
    pass_trigger : callable or None
        Optional override for the Rule 7 re-evaluation trigger:
        ``pass_trigger()`` is called instead of
        ``scheduler.request_pass()``.  The assembly injects its
        dispatch (a queued route to the worker thread) so the GUI
        thread never evaluates; without one the scheduler is triggered
        directly (synchronous headless use).
    rebind_trigger : callable or None
        Optional override for the worker-side rebind:
        ``rebind_trigger(graph, graph_model)`` instead of
        ``scheduler.rebind(graph)``.  The assembly injects
        ``PassDispatch.rebind`` (a queued route to the worker thread,
        closing the GUI-thread rebind race); without one the scheduler
        is rebound directly (synchronous headless use, no thread to
        race).
    current_path : pathlib.Path or None
        The file most recently saved to or loaded from; ``None`` for an
        unsaved (or fresh) session.  Set on a successful :meth:`save` /
        :meth:`load`, cleared by :meth:`new_session` and by
        :meth:`load` called with ``untitled=True``.
    history : HistoryController or None
        Optional hook: when set,
        :meth:`new_session` and :meth:`load` clear it -- a freshly
        loaded graph has no history of its own -- but
        :meth:`replace_graph_for_history` (history's own structural
        undo/redo restore) deliberately does not, and is never called
        by anything else.
    """

    def __init__(
        self,
        graph_model: GraphModel,
        terminal_model: TerminalModel | None = None,
        scheduler: EvaluationScheduler | None = None,
        dependents: tuple[Controller, ...] = (),
    ) -> None:
        super().__init__(graph_model, terminal_model)
        self.scheduler = scheduler
        self.dependents = tuple(dependents)
        self.on_graph_replaced: Callable[[GraphModel], None] | None = None
        self.collect_viewports: Callable[[], Sequence[ViewportCamera]] | None = None
        self.restore_viewports: Callable[[Sequence[ViewportCamera]], None] | None = None
        self.pass_trigger: Callable[[], None] | None = None
        self.rebind_trigger: Callable[[Graph, GraphModel], None] | None = None
        self.current_path: Path | None = None
        self.history: HistoryController | None = None
        #: The session-document fingerprint recorded at the last save /
        #: load / new session -- :meth:`is_modified`'s baseline.  ``None``
        #: until the first of those (see :meth:`mark_saved`).
        self._saved_fingerprint: str | None = None

    # -- camera state ------------------------------------------------------

    def active_camera_id(self) -> int | None:
        """The active Camera node's id, or None (SCHEMA: at most one is
        active; enforcement is the toggle's, persistence is ours)."""
        for node in self.graph_model.base.nodes():
            if isinstance(node, CameraNode) and node.active:
                return node.id
        return None

    # -- main plotter (SCHEMA, Plotter: a graph-level fact) -----------------

    def main_plotter_id(self) -> int | None:
        """The main Plotter node's id, or None (a thin accessor over the
        graph-level fact -- ``Graph.main_plotter_id``)."""
        return self.graph_model.base.main_plotter_id

    def ensure_main_plotter(self) -> int:
        """Auto-create the main Plotter if the current graph has none
        (a fresh session, or a loaded one whose ``plotter`` key was
        null/stale) -- at a default canvas position.

        Returns
        -------
        int
            The main Plotter's id (existing or freshly created).
        """
        graph = self.graph_model.base
        pid = graph.main_plotter_id
        if pid is not None and pid in graph:
            return pid
        new_id = self.graph_model.add_node(XYZPlotterNode())
        graph.main_plotter_id = new_id
        return new_id

    # -- save --------------------------------------------------------------

    def save(self, path: PathLike, *, as_copy: bool = False) -> Path | None:
        """Write the session: graph + active camera.

        Parameters
        ----------
        as_copy : bool, optional
            File ▸ Save as Template…: write the file
            without otherwise touching the live session -- neither
            :attr:`current_path`, the unsaved-changes baseline
            (:meth:`is_modified`), nor the window title changes, as if
            this save had never happened.

        Returns
        -------
        pathlib.Path or None
            The written path, or ``None`` on a guarded failure (logged
            to the terminal).
        """

        def _save() -> Path:
            self._sync_active_camera()
            viewports = () if self.collect_viewports is None else self.collect_viewports()
            return save_session(self.graph_model.base, path, viewports=viewports)

        ok, written = self.guard(_save, context="session save")
        if not ok:
            return None
        if as_copy:
            self.log("info", f"template saved: {written}")
            return written
        self.log("info", f"session saved: {written}")
        self.current_path = written
        self.mark_saved()
        return written

    # -- load --------------------------------------------------------------

    def load(
        self, path: PathLike, *, untitled: bool = False
    ) -> tuple[GraphModel, int | None] | None:
        """Load a session: rebuild the graph, replace, re-evaluate.

        On success the controller's ``graph_model`` is the fresh,
        subscribed GraphModel over the loaded graph; the scheduler (via
        the worker-side rebind slot) and every dependent controller
        are rebound; ``on_graph_replaced`` has fired; and one full pass
        has been requested (Rule 7 re-evaluation — its roots are the
        loaded graph's visible Plots and active-Camera ports).

        ``untitled=True`` (File ▸ New from Template ▸): the loaded
        graph becomes the live session, but :attr:`current_path` stays
        ``None`` and the unsaved-changes baseline is cleared
        (:meth:`mark_unsaved`) rather than set to the loaded file's own
        fingerprint -- the window title stays "untitled" and Save
        prompts for a location the same as a brand-new session, even
        though the graph itself came from a file on disk.

        Returns
        -------
        (GraphModel, int or None) or None
            The fresh model and the stored active-Camera id — or
            ``None`` on a guarded failure (nothing is replaced; the
            reason is in the terminal).
        """

        def _load() -> tuple[GraphModel, int | None]:
            doc = read_session_document(path)
            graph = graph_from_document(doc, source=path)
            viewports = viewports_from_document(doc, graph, source=path)
            self._import_opacity_functions(doc, path)
            self._import_colormaps(doc, path)
            camera = graph.active_camera_id
            fresh = self._replace_graph(graph)
            if viewports and self.restore_viewports is not None:
                self.restore_viewports(viewports)
            if self.pass_trigger is not None:
                self.pass_trigger()
            elif self.scheduler is not None:
                self.scheduler.request_pass()
            self.current_path = None if untitled else Path(path)
            if untitled:
                self.mark_unsaved()
            else:
                self.mark_saved()
            self._clear_history()
            return fresh, camera

        ok, loaded = self.guard(_load, context="session load")
        if ok:
            if untitled:
                self.log("info", f"new session from template: {Path(path)}")
            else:
                self.log("info", f"session loaded: {Path(path)}")
            return loaded
        return None

    def _import_opacity_functions(self, doc: dict, path: PathLike) -> None:
        """Add the document's embedded opacity functions the library
        lacks, logging the imported names on one line."""
        added = library().import_missing(
            functions_from_document(doc.get("opacity_functions"), str(path))
        )
        if added:
            self.log("info", "imported opacity functions: " + ", ".join(added))

    def _import_colormaps(self, doc: dict, path: PathLike) -> None:
        """Add the document's embedded custom colormaps the library
        lacks, logging the imported names on one line."""
        added = custom_colormaps.library().import_missing(
            custom_colormaps.colormaps_from_document(doc.get("colormaps"), str(path))
        )
        if added:
            self.log("info", "imported colormaps: " + ", ".join(added))

    # -- new session ---------------------------------------------------------

    def new_session(self) -> GraphModel:
        """Replace the live graph with a fresh, empty one (plus its
        auto-created main Plotter, :meth:`ensure_main_plotter`).

        Clears :attr:`current_path`, records the fresh baseline
        fingerprint (:meth:`mark_saved`), and requests no pass -- an
        empty graph has no demand roots, unlike :meth:`load`'s Rule 7
        re-evaluation.

        Returns
        -------
        GraphModel
            The fresh graph model (also the new :attr:`graph_model`).
        """
        fresh = self._replace_graph(Graph())
        self.current_path = None
        self.mark_saved()
        self._clear_history()
        self.log("info", "new session")
        return fresh

    def replace_graph_for_history(
        self, graph: Graph, selection: tuple[int, ...]
    ) -> GraphModel:
        """Swap in ``graph`` for a structural undo/redo restore
        (:class:`~_pva.controllers.history.HistoryController`).

        Like :meth:`_replace_graph`, minus :meth:`ensure_main_plotter`
        (the restored document already carries its own ``plotter``
        key) -- the fresh model's selection is then restored and a
        Rule 7 re-evaluation pass requested, exactly like :meth:`load`.
        Deliberately never clears :attr:`history` -- the caller *is*
        history itself, mid undo/redo.

        Returns
        -------
        GraphModel
            The fresh graph model (also the new :attr:`graph_model`).
        """
        fresh = self._replace_graph(graph, ensure_plotter=False)
        fresh.select_many(selection)
        if self.pass_trigger is not None:
            self.pass_trigger()
        elif self.scheduler is not None:
            self.scheduler.request_pass()
        return fresh

    def _replace_graph(self, graph: Graph, *, ensure_plotter: bool = True) -> GraphModel:
        """Swap in ``graph`` as the live graph.

        Shared by :meth:`load`, :meth:`new_session`, and
        :meth:`replace_graph_for_history`: construct and subscribe a
        fresh :class:`GraphModel`, tear down the old one, rebind the
        scheduler (:attr:`rebind_trigger`) and every dependent
        controller, ensure a main Plotter exists (unless
        ``ensure_plotter`` is False -- the document already carries its
        own), and fire :attr:`on_graph_replaced`.  Neither this method
        nor its callers request a pass here -- :meth:`load`'s Rule 7
        re-evaluation, :meth:`new_session`'s "no roots, no pass", and
        :meth:`replace_graph_for_history`'s own re-evaluation are each
        the caller's own concern.

        Returns
        -------
        GraphModel
            The fresh graph model (also the new :attr:`graph_model`).
        """
        fresh = GraphModel(graph)
        fresh.subscribe()
        old = self.graph_model
        self.graph_model = fresh
        if old is not None:
            old.teardown()
        if self.rebind_trigger is not None:
            self.rebind_trigger(graph, fresh)
        elif self.scheduler is not None:
            self.scheduler.rebind(graph)
        for controller in self.dependents:
            controller.rebind_graph(fresh)
        if ensure_plotter:
            self.ensure_main_plotter()
        if self.on_graph_replaced is not None:
            self.on_graph_replaced(fresh)
        return fresh

    def _clear_history(self) -> None:
        """Clear :attr:`history`, when attached -- called after
        :meth:`load` and :meth:`new_session` only (never after
        :meth:`replace_graph_for_history`, history's own call)."""
        if self.history is not None:
            self.history.clear()

    # -- unsaved-changes tracking (fingerprint, not signal wiring) ----------

    def mark_saved(self) -> None:
        """Record the live graph's session-document fingerprint as the
        "no unsaved changes" baseline -- called after a successful
        :meth:`save`, :meth:`load`, or :meth:`new_session`."""
        self._sync_active_camera()
        self._saved_fingerprint = session_fingerprint(self.graph_model.base)

    def mark_unsaved(self) -> None:
        """Force :meth:`is_modified` to report ``True`` unconditionally
        -- called after :meth:`load` with ``untitled=True`` (File ▸ New
        from Template ▸): the graph came from a file, but it is not
        *this session's* file, so it must prompt like any other
        never-saved graph on the next New/Open/Open Recent."""
        self._saved_fingerprint = _UNSAVED_BASELINE

    def is_modified(self) -> bool:
        """True when the live graph's session-document fingerprint
        differs from the baseline :meth:`mark_saved` last recorded.

        Positions, params, groups, and edges all count; evaluation-time
        Accumulator entries do not (``session_fingerprint`` omits every
        node's persistent state).  ``False`` when no baseline has ever
        been recorded.
        """
        if self._saved_fingerprint is None:
            return False
        self._sync_active_camera()
        return session_fingerprint(self.graph_model.base) != self._saved_fingerprint

    def _sync_active_camera(self) -> None:
        """Write the live active-Camera id onto the graph before
        fingerprinting -- :meth:`save` is the only other writer of
        ``graph.active_camera_id``, so without this, toggling
        which Camera is active would be invisible to
        :meth:`is_modified` (the fingerprint reads the attribute but
        nothing else keeps it in sync outside a save)."""
        self.graph_model.base.active_camera_id = self.active_camera_id()

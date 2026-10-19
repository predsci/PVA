"""Tests for ``_pva/views/launch.py``: :func:`classify_launch_path` and
:class:`LaunchOpener`.

Offscreen (the ungated ``offscreen_qapp`` fixture) and dialog-free,
modeled on ``test_session_ui.py``'s ``FakeSession``/``window``/
``files`` pattern: a :class:`FakeSession` stands in for
``SessionController``, wired into a real
:class:`~_pva.views.session_ui.SessionFiles` on a plain ``QWidget``
stub carrying the rest of the contract :class:`~_pva.views.launch.
LaunchOpener` reaches (``core.graph_model.base``, ``core.dispatch.
request_pass``, ``_log``) -- never a real ``PvaMainWindow`` (segfaults
headless, memory ``psi-stack-env``).

The HDF path needs a *real* loaded graph (to find its ``MAS File``
node), so unlike ``test_session_ui.py``'s fake, this module's
``FakeSession.load`` actually calls ``load_session`` -- ``_pva.
controllers`` is imported once at module level purely for its node-
registry-population side effect (module docstring, ``base/session.py``
"Registry population"); it is Qt/pyvista-free at import time (every
node module's own pyvista import is lazy, inside a method body).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from PySide6.QtWidgets import QWidget

import _pva.controllers  # noqa: F401 -- registers node types for load_session
from _pva.base.graph import Graph
from _pva.base.recents import load_recents
from _pva.base.session import load_session
from _pva.views import session_ui
from _pva.views.launch import SEED_TEMPLATE, LaunchOpener, classify_launch_path

SEED_PATH = (
    Path(__file__).resolve().parents[1] / "base" / "stock_templates" / SEED_TEMPLATE
)


# ---------------------------------------------------------------------------
# classify_launch_path
# ---------------------------------------------------------------------------


class TestClassifyLaunchPath:
    @pytest.mark.parametrize(
        "name,expected",
        [
            ("scene.pyv", "session"),
            ("SCENE.PYV", "session"),
            ("data.hdf", "hdf"),
            ("data.h5", "hdf"),
            ("data.hdf5", None),
            ("notes.txt", None),
        ],
    )
    def test_classifies_by_suffix(self, name: str, expected: str | None) -> None:
        assert classify_launch_path(Path("/some/dir") / name) == expected


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


class FakeSession:
    """A stand-in for ``SessionController`` -- like ``test_session_ui.
    py``'s, except ``load`` actually rebuilds a real ``Graph`` (via
    ``load_session``) so :class:`LaunchOpener` can find and patch a
    real ``MAS File`` node afterward.

    :attr:`on_graph_replaced`, when set, is called with the fresh
    ``Graph`` after a successful untitled load -- mirrors
    ``SessionController.on_graph_replaced`` /
    ``PvaCore._on_graph_replaced`` reassigning ``core.graph_model`` to
    a *new* object on every real load, so a test comparing
    ``window.core.graph_model.base`` identity before/after exercises
    the same signal :class:`LaunchOpener` relies on, not just a value
    that happens to differ."""

    def __init__(self) -> None:
        self.current_path: Path | None = None
        self._modified = False
        self.graph: Graph = Graph()
        self.loaded_paths: list[Path] = []
        self.loaded_untitled: list[bool] = []
        self.fail_load = False
        self.on_graph_replaced: Callable[[Graph], None] | None = None

    def is_modified(self) -> bool:
        return self._modified

    def save(self, path, *, as_copy=False):
        path = Path(path)
        if not as_copy:
            self.current_path = path
            self._modified = False
        return path

    def load(self, path, *, untitled=False):
        if self.fail_load:
            return None
        path = Path(path)
        self.loaded_paths.append(path)
        self.loaded_untitled.append(untitled)
        if untitled:
            # Only the HDF path (File > New from Template's own seed,
            # always a real, valid .pyv) needs a real graph to patch a
            # MAS File node onto; an ordinary Open Session/Open Recent
            # test file here is just a placeholder path (like test_
            # session_ui.py's FakeSession), never actually parsed.
            self.graph = load_session(path)
            if self.on_graph_replaced is not None:
                self.on_graph_replaced(self.graph)
        if untitled:
            self.current_path = None
            self._modified = True
        else:
            self.current_path = path
            self._modified = False
        return (object(), None)

    def new_session(self):
        self.current_path = None
        self._modified = False
        return object()


class _FakeGraphModel:
    """``window.core.graph_model`` stand-in: a plain wrapper around one
    fixed ``Graph``. A successful load swaps in a *new* instance of
    this (via ``FakeSession.on_graph_replaced``, wired in the
    ``window`` fixture below) rather than mutating ``.base`` in place
    -- matching how the real ``PvaCore`` reassigns ``self.graph_model``
    to a fresh ``GraphModel`` on every load."""

    def __init__(self, graph: Graph) -> None:
        self.base = graph


class _FakeDispatch:
    def __init__(self) -> None:
        self.pass_requests = 0

    def request_pass(self) -> None:
        self.pass_requests += 1


class _FakeCore:
    def __init__(self, graph: Graph) -> None:
        self.graph_model = _FakeGraphModel(graph)
        self.dispatch = _FakeDispatch()


@pytest.fixture()
def session() -> FakeSession:
    return FakeSession()


@pytest.fixture()
def recents_file(tmp_path: Path) -> Path:
    return tmp_path / "recent.yaml"


@pytest.fixture()
def window(offscreen_qapp, session: FakeSession, recents_file: Path) -> QWidget:
    from _pva.views.session_ui import SessionFiles

    win = QWidget()
    win.logs = []

    def _log(source: str, message: str, ok: bool = True) -> None:
        win.logs.append((source, message, ok))

    win._log = _log
    win.core = _FakeCore(session.graph)
    session.on_graph_replaced = lambda graph: setattr(
        win.core, "graph_model", _FakeGraphModel(graph)
    )
    win.session_files = SessionFiles(
        win, session, log=win._log, recents_path=recents_file
    )
    return win


@pytest.fixture()
def opener(window: QWidget) -> LaunchOpener:
    return LaunchOpener(window)


# ---------------------------------------------------------------------------
# session (.pyv)
# ---------------------------------------------------------------------------


class TestOpenSession:
    def test_loads_directly_and_pushes_a_recent(
        self,
        opener: LaunchOpener,
        session: FakeSession,
        recents_file: Path,
        tmp_path: Path,
    ) -> None:
        target = tmp_path / "existing.pyv"
        target.write_text("x")
        opener.open_path(str(target))
        assert session.loaded_paths == [target]
        assert session.loaded_untitled == [False]
        assert str(target) in load_recents(recents_file)

    def test_case_insensitive_suffix(
        self, opener: LaunchOpener, session: FakeSession, tmp_path: Path
    ) -> None:
        target = tmp_path / "existing.PYV"
        target.write_text("x")
        opener.open_path(str(target))
        assert session.loaded_paths == [target]


# ---------------------------------------------------------------------------
# HDF (.hdf / .h5)
# ---------------------------------------------------------------------------


class TestOpenHdf:
    def test_seeds_first_axis_slice_template_and_repoints_mas_file(
        self,
        opener: LaunchOpener,
        session: FakeSession,
        window: QWidget,
        tmp_path: Path,
    ) -> None:
        target = tmp_path / "br002.h5"
        target.write_text("x")

        opener.open_path(str(target))

        assert session.loaded_paths == [SEED_PATH]
        assert session.loaded_untitled == [True]
        assert session.current_path is None

        graph = window.core.graph_model.base
        mas_nodes = [n for n in graph.nodes() if n.type_name == "MAS File"]
        assert len(mas_nodes) == 1
        node = mas_nodes[0]
        assert node.params["source"].value == "path"
        assert node.params["path"].value == str(target)

        assert window.core.dispatch.pass_requests == 1
        assert any(
            source == "launch" and ok and str(target) in message
            and "First Axis Slice" in message
            for source, message, ok in window.logs
        )

    def test_seed_template_is_the_minimal_slice_graph(self) -> None:
        graph = load_session(SEED_PATH)
        mas_nodes = [n for n in graph.nodes() if n.type_name == "MAS File"]
        read_nodes = [n for n in graph.nodes() if n.type_name == "Read"]
        plot_nodes = [n for n in graph.nodes() if n.type_name == "Plot"]
        plotter_nodes = [n for n in graph.nodes() if n.type_name == "XYZ Plotter"]

        assert len(mas_nodes) == 1
        assert len(read_nodes) == 1
        assert len(plot_nodes) == 1
        assert len(plotter_nodes) == 1

        read = read_nodes[0]
        assert read.params["method"].value == "index"
        assert read.params["r_index"].value == (0, 0)
        assert read.params["r_index"].lock is True

        assert len(graph.groups()) == 0

    def test_hdf_uppercase_suffix(
        self, opener: LaunchOpener, session: FakeSession, tmp_path: Path
    ) -> None:
        target = tmp_path / "br002.HDF"
        target.write_text("x")
        opener.open_path(str(target))
        assert session.loaded_paths == [SEED_PATH]


# ---------------------------------------------------------------------------
# HDF: a load that did not actually take must never patch the *live*
# graph (regression: `current_path is None` is true both right after a
# successful untitled load AND on a second HDF open that is canceled
# or guarded-fails -- the live graph from the *first* open is already
# untitled, modified, and carries its own MAS File node in either case,
# so only object identity -- not `current_path` -- tells the two apart)
# ---------------------------------------------------------------------------


class TestOpenHdfWhenTheLoadDoesNotTake:
    def _seed_a_live_graph(self, session: FakeSession, window: QWidget) -> None:
        """Simulate the state right after a first, successful HDF open:
        untitled, modified, and already carrying a real ``MAS File``
        node -- exactly the live graph a second, non-loading HDF open
        must leave untouched."""
        session.graph = load_session(SEED_PATH)
        window.core.graph_model = _FakeGraphModel(session.graph)
        session.current_path = None
        session._modified = True

    def test_cancelled_unsaved_changes_prompt_does_not_repoint_the_live_graph(
        self,
        opener: LaunchOpener,
        session: FakeSession,
        window: QWidget,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self._seed_a_live_graph(session, window)
        monkeypatch.setattr(session_ui, "ask_discard", lambda parent: "cancel")

        node = opener._mas_file_node(session.graph)
        source_before, path_before = node.params["source"].value, node.params["path"].value

        target = tmp_path / "second.h5"
        target.write_text("x")
        opener.open_path(str(target))

        assert session.loaded_paths == []  # the prompt never let load() run
        assert node.params["source"].value == source_before
        assert node.params["path"].value == path_before
        assert window.core.dispatch.pass_requests == 0
        assert not any(ok and "Opened" in message for _source, message, ok in window.logs)

    def test_guarded_load_failure_does_not_repoint_the_live_graph(
        self,
        opener: LaunchOpener,
        session: FakeSession,
        window: QWidget,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        self._seed_a_live_graph(session, window)
        # The live graph is already modified (a prior HDF open), so the
        # unsaved-changes prompt fires first -- stub it to "discard" so
        # the flow reaches session.load() itself, whose guarded failure
        # is what this test actually exercises.
        monkeypatch.setattr(session_ui, "ask_discard", lambda parent: "discard")
        session.fail_load = True

        node = opener._mas_file_node(session.graph)
        source_before, path_before = node.params["source"].value, node.params["path"].value

        target = tmp_path / "second.h5"
        target.write_text("x")
        opener.open_path(str(target))

        assert session.loaded_paths == []
        assert node.params["source"].value == source_before
        assert node.params["path"].value == path_before
        assert window.core.dispatch.pass_requests == 0
        assert not any(ok and "Opened" in message for _source, message, ok in window.logs)


# ---------------------------------------------------------------------------
# unknown suffix / missing file
# ---------------------------------------------------------------------------


class TestNoOpPaths:
    def test_unknown_suffix_does_not_load_and_logs_once(
        self, opener: LaunchOpener, session: FakeSession, window: QWidget, tmp_path: Path
    ) -> None:
        target = tmp_path / "notes.txt"
        target.write_text("x")
        opener.open_path(str(target))
        assert session.loaded_paths == []
        assert len(window.logs) == 1
        source, message, ok = window.logs[0]
        assert source == "launch"
        assert ok is False

    def test_missing_file_does_not_load(
        self, opener: LaunchOpener, session: FakeSession, tmp_path: Path
    ) -> None:
        target = tmp_path / "does-not-exist.pyv"
        opener.open_path(str(target))
        assert session.loaded_paths == []

    def test_missing_hdf_file_does_not_load(
        self, opener: LaunchOpener, session: FakeSession, tmp_path: Path
    ) -> None:
        target = tmp_path / "does-not-exist.h5"
        opener.open_path(str(target))
        assert session.loaded_paths == []


# ---------------------------------------------------------------------------
# defer_launch_opens: the drain runs after the window's first show
# ---------------------------------------------------------------------------


class TestDeferLaunchOpens:
    class _Window:
        def __init__(self) -> None:
            self.on_first_shown: list[Callable[[], None]] = []

    class _App:
        def __init__(self) -> None:
            self.attached: list[object] = []

        def attach_opener(self, opener: object) -> None:
            self.attached.append(opener)

    def test_nothing_is_attached_before_the_first_show(self, offscreen_qapp) -> None:
        from _pva.run import defer_launch_opens

        app, window = self._App(), self._Window()
        defer_launch_opens(app, window)
        assert app.attached == []
        assert len(window.on_first_shown) == 1

    def test_attaches_from_the_event_loop_after_first_shown(self, offscreen_qapp) -> None:
        from PySide6.QtTest import QTest

        from _pva.run import defer_launch_opens

        app, window = self._App(), self._Window()
        defer_launch_opens(app, window)
        for callback in window.on_first_shown:  # showEvent runs these
            callback()
        assert app.attached == []  # deferred out of showEvent itself
        QTest.qWait(30)
        assert len(app.attached) == 1

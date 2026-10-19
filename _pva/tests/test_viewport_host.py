"""``views/viewport_host.py`` -- the right-pane dock host that turns
every extra Plotter into a tab alongside the main viewport.

Pyvista-free (plain ``QWidget`` stand-ins for the main/extra
``PlotViewport``s): this module and everything it wires (``panes.py``,
``dock_polish.py``) are docstring-mentions-only for pyvista, so the
whole file runs under the ungated ``offscreen_qapp`` fixture; never
import ``_pva.app`` or pyvista here."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import shiboken6
from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QDockWidget, QMainWindow, QTabWidget, QWidget

from _pva.views import dock_polish
from _pva.views.viewport_host import ViewportHost


REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_offscreen_script(body: str) -> subprocess.CompletedProcess[str]:
    """Run ``body`` in a fresh offscreen ``QApplication`` subprocess
    (see ``test_run.py`` for the same pattern)."""
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    return subprocess.run(
        [sys.executable, "-c", body],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


#: Float, close, and let the queued return-to-tabs run, three times
#: over, on a native child stand-in for the VTK render widget; the
#: child's ``winId()`` (its platform window) must never change and
#: the dock must hold the same widget again each time.
_NATIVE_CLOSE_SCRIPT = """
import sys
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMainWindow, QWidget
app = QApplication(sys.argv)
from _pva.views.viewport_host import ViewportHost
parent = QMainWindow()
host = ViewportHost(QWidget(), parent)
parent.setCentralWidget(host)
parent.show()
app.processEvents()
widget = QWidget()
widget.setAttribute(Qt.WidgetAttribute.WA_NativeWindow)
widget.setAttribute(Qt.WidgetAttribute.WA_PaintOnScreen)
dock = host.add_extra(1, widget, "Extra")
app.processEvents()
win_id = int(widget.winId())
for _ in range(3):
    dock.setFloating(True)
    app.processEvents()
    dock.close()
    assert widget.testAttribute(Qt.WidgetAttribute.WA_WState_Created)
    assert widget.parent() is host, widget.parent()
    assert dock.content_widget() is widget
    app.processEvents()
    assert int(widget.winId()) == win_id, (int(widget.winId()), win_id)
    assert dock.widget() is widget
    assert dock.content_widget() is widget
    assert dock.isFloating() is False
    assert widget.isVisible()
print("native window kept", flush=True)
# Skip interpreter teardown: the offscreen platform segfaults at exit
# after any ViewportDock holding a native child has floated -- the
# untouched drag-back path included -- so a normal exit would report a
# crash the assertions above have already ruled out.
import os
os._exit(0)
"""


def _build(offscreen_qapp) -> tuple[ViewportHost, QWidget, QWidget]:
    parent = QMainWindow()
    main_viewport = QWidget()
    host = ViewportHost(main_viewport, parent)
    # Shown (offscreen platform): dock-area layout/geometry and tab
    # current-widget visibility are only realized once the whole
    # ancestor chain is actually shown, which several tests below rely
    # on (isVisible()/splitDockWidget()'s bookkeeping).
    parent.setCentralWidget(host)
    parent.show()
    offscreen_qapp.processEvents()
    return host, main_viewport, parent


def _close(host: ViewportHost, parent: QWidget, qapp) -> None:
    """Explicit, deterministic teardown -- mirrors ``test_pane_docks.
    py``'s ``_close``: ``ViewportHost`` installs itself as its own
    event filter (module docstring), so an undeleted host left
    lingering across tests can have Qt deliver a later event to an
    already Python-garbage-collected instance."""
    host.close()
    parent.close()
    host.deleteLater()
    parent.deleteLater()
    qapp.processEvents()


def _drag_tab_out(host: ViewportHost, qapp, text: str) -> None:
    """Drag the tab titled ``text`` out of the host's tab bar and drop
    it well outside the host, with synthesized mouse events on the tab
    bar itself -- the path a real tab drag takes (``GroupedDragging``)."""
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QTabBar

    bar = next(
        b for b in host.findChildren(QTabBar) if b.parent() is host and b.count()
    )
    index = next(i for i in range(bar.count()) if bar.tabText(i) == text)
    # Let the queued tab-bar polish pass (which installs the drag
    # watch on a freshly created tab bar) run first, as it long has
    # by the time a user starts dragging.
    for _ in range(3):
        qapp.processEvents()
    start = bar.tabRect(index).center()
    button = Qt.MouseButton.LeftButton
    modifiers = Qt.KeyboardModifier.NoModifier
    QTest.mousePress(bar, button, modifiers, start)
    qapp.processEvents()
    path = [
        start + QPoint(0, 20),
        start + QPoint(0, 80),
        start + QPoint(-200, 200),
        start + QPoint(-700, 300),
        start + QPoint(-800, 320),
    ]
    for point in path:
        QTest.mouseMove(bar, point)
        qapp.processEvents()
    QTest.mouseRelease(bar, button, modifiers, path[-1])
    for _ in range(8):
        qapp.processEvents()


class TestMainDock:
    def test_main_dock_is_present(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        assert host.main_dock is not None
        _close(host, parent, offscreen_qapp)

    def test_main_dock_starts_in_the_right_area(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        assert (
            host.dockWidgetArea(host.main_dock) == Qt.DockWidgetArea.RightDockWidgetArea
        )
        _close(host, parent, offscreen_qapp)

    def test_main_dock_is_floatable_movable_closable(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        features = host.main_dock.features()
        assert features & QDockWidget.DockWidgetFeature.DockWidgetMovable
        assert features & QDockWidget.DockWidgetFeature.DockWidgetFloatable
        assert features & QDockWidget.DockWidgetFeature.DockWidgetClosable
        _close(host, parent, offscreen_qapp)

    def test_main_dock_widget_is_the_main_viewport(self, offscreen_qapp) -> None:
        host, main_viewport, parent = _build(offscreen_qapp)
        assert host.main_dock.widget() is main_viewport
        _close(host, parent, offscreen_qapp)

    def test_set_main_title_updates_the_main_dock_window_title(
        self, offscreen_qapp
    ) -> None:
        host, _main, parent = _build(offscreen_qapp)
        host.set_main_title("Renamed Plotter")
        assert host.main_dock.windowTitle() == "Renamed Plotter"
        _close(host, parent, offscreen_qapp)


class TestExtraDockFeatures:
    def test_extra_dock_is_floatable_movable_closable(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        dock = host.add_extra(1, QWidget(), "Extra")
        features = dock.features()
        assert features & QDockWidget.DockWidgetFeature.DockWidgetFloatable
        assert features & QDockWidget.DockWidgetFeature.DockWidgetMovable
        assert features & QDockWidget.DockWidgetFeature.DockWidgetClosable
        _close(host, parent, offscreen_qapp)

    def test_extra_dock_object_name(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        dock = host.add_extra(7, QWidget(), "Extra")
        assert dock.objectName() == "plotter_7"
        _close(host, parent, offscreen_qapp)


class TestAddExtra:
    def test_add_extra_tabifies_onto_the_main_dock(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        dock = host.add_extra(1, QWidget(), "Extra")
        assert dock in host.tabifiedDockWidgets(host.main_dock)
        _close(host, parent, offscreen_qapp)

    def test_add_extra_raises_the_new_dock(self, offscreen_qapp) -> None:
        from PySide6.QtWidgets import QTabBar

        host, _main, parent = _build(offscreen_qapp)
        first = host.add_extra(1, QWidget(), "First")
        second = host.add_extra(2, QWidget(), "Second")
        offscreen_qapp.processEvents()
        assert second.isVisible()
        (bar,) = host.findChildren(QTabBar)
        assert bar.tabText(bar.currentIndex()) == "Second"
        assert host.docks == {1: first, 2: second}
        _close(host, parent, offscreen_qapp)

    def test_add_extra_appears_in_docks(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        dock = host.add_extra(3, QWidget(), "Extra")
        assert host.docks == {3: dock}
        _close(host, parent, offscreen_qapp)


class TestRemove:
    def test_remove_deletes_the_dock_and_the_id(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        host.add_extra(1, QWidget(), "Extra")
        host.remove(1)
        assert host.docks == {}
        offscreen_qapp.processEvents()  # let deleteLater run
        _close(host, parent, offscreen_qapp)

    def test_remove_of_an_unknown_id_is_a_noop(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        host.remove(999)  # must not raise
        assert host.docks == {}
        _close(host, parent, offscreen_qapp)


class TestRaisePlotter:
    def test_raise_plotter_none_raises_main(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        host.add_extra(1, QWidget(), "Extra")
        host.raise_plotter(None)  # must not raise; main dock is raised
        _close(host, parent, offscreen_qapp)

    def test_raise_plotter_by_id_raises_that_extra(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        dock = host.add_extra(1, QWidget(), "Extra")
        host.raise_plotter(1)
        assert dock.isVisible()
        _close(host, parent, offscreen_qapp)

    def test_raise_plotter_by_unknown_id_is_a_noop(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        host.raise_plotter(999)  # must not raise
        _close(host, parent, offscreen_qapp)


class TestFloatCloseReturnsToTabs:
    """``ViewportDock.closeEvent`` **accepts** the event immediately
    and *queues* ``host.return_to_tabs`` for the next event-loop turn
    (``QTimer.singleShot(0, ...)``), rather than ``event.ignore()``ing
    it synchronously -- so every assertion here needs a
    ``processEvents()`` spin after ``close()`` to let the queued
    callback run."""

    def test_floating_extra_close_returns_to_tabs(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        dock = host.add_extra(1, QWidget(), "Extra")
        dock.setFloating(True)
        assert dock.isFloating()

        dock.close()
        offscreen_qapp.processEvents()  # run the queued return_to_tabs

        assert dock.isFloating() is False
        assert dock in host.tabifiedDockWidgets(host.main_dock)
        _close(host, parent, offscreen_qapp)

    def test_floating_close_keeps_the_widgets_native_window(self) -> None:
        """An accepted close destroys the floating dock's QWindow and
        every native child under it; the viewport widget is parked on
        the host for that instant, so its native window (VTK's render
        surface in the real app) is the same one after the redock --
        as after a drag back, over repeated cycles.

        A subprocess: once a dock holding a native child window
        (``WA_NativeWindow`` + ``WA_PaintOnScreen``, as pyvista's
        interactor sets) has floated, the offscreen platform segfaults
        at interpreter exit, which in-process would take the whole run
        down; the script exits via ``os._exit`` after its checks."""
        result = _run_offscreen_script(_NATIVE_CLOSE_SCRIPT)
        assert result.returncode == 0, result.stderr[-2000:]
        assert result.stdout.strip().splitlines()[-1] == "native window kept"

    def test_main_dock_floating_close_parks_and_readopts_its_widget(
        self, offscreen_qapp
    ) -> None:
        host, main, parent = _build(offscreen_qapp)
        host.main_dock.setFloating(True)
        offscreen_qapp.processEvents()

        host.main_dock.close()
        assert main.parent() is host
        assert host.main_dock.content_widget() is main
        offscreen_qapp.processEvents()

        assert host.main_dock.widget() is main
        assert host.main_dock.isFloating() is False
        assert main.isVisible()
        _close(host, parent, offscreen_qapp)

    def test_main_dock_floating_close_re_docks_into_its_slot_repeatedly(
        self, offscreen_qapp
    ) -> None:
        """Un-floating restores the main dock to its own dock-area slot
        with the extras still tabified onto it; tabifying it onto
        itself would drop it out of the layout and leave the next
        close with nothing to re-dock into."""
        host, main, parent = _build(offscreen_qapp)
        extra = host.add_extra(1, QWidget(), "Extra")
        offscreen_qapp.processEvents()
        for _ in range(3):
            host.main_dock.setFloating(True)
            offscreen_qapp.processEvents()
            host.main_dock.close()
            offscreen_qapp.processEvents()

            assert host.main_dock.isFloating() is False
            assert (
                host.dockWidgetArea(host.main_dock)
                == Qt.DockWidgetArea.RightDockWidgetArea
            )
            assert extra in host.tabifiedDockWidgets(host.main_dock)
            assert host.main_dock.widget() is main
            assert host.isVisible()
        _close(host, parent, offscreen_qapp)

    def test_docked_close_does_not_detach(self, offscreen_qapp) -> None:
        """Only a floating dock has a window to lose; a docked dock's
        close is a plain hide and its widget stays put."""
        host, _main, parent = _build(offscreen_qapp)
        widget = QWidget()
        dock = host.add_extra(1, widget, "Extra")
        dock.close()
        assert dock.widget() is widget
        assert widget.parent() is dock
        offscreen_qapp.processEvents()
        assert dock.widget() is widget
        _close(host, parent, offscreen_qapp)

    def test_remove_while_parked_deletes_the_widget(self, offscreen_qapp) -> None:
        """Deleting the Plotter node between a floating close and the
        queued redock still tears the parked viewport down with its
        dock."""
        host, _main, parent = _build(offscreen_qapp)
        widget = QWidget()
        dock = host.add_extra(1, widget, "Extra")
        dock.setFloating(True)
        offscreen_qapp.processEvents()
        dock.close()
        assert widget.parent() is host

        host.remove(1)
        offscreen_qapp.processEvents()  # the queued return finds the dock gone: no-op
        # Flush only these two deferred deletes (a global flush would
        # also reap every earlier test's lingering host).
        for obj in (widget, dock):
            offscreen_qapp.sendPostedEvents(obj, QEvent.Type.DeferredDelete.value)

        assert 1 not in host.docks
        assert not shiboken6.isValid(widget)
        assert not shiboken6.isValid(dock)
        assert host.tabifiedDockWidgets(host.main_dock) == []
        _close(host, parent, offscreen_qapp)


class TestTabDragOut:
    """A Plotter tab dragged out of the group: the docks left behind
    keep laying out, and the floated one re-docks at its slot's size."""

    def _build_wide(self, qapp) -> tuple[ViewportHost, QWidget, QWidget]:
        host, _main, parent = _build(qapp)
        parent.resize(1200, 800)
        qapp.processEvents()
        return host, _main, parent

    def test_remaining_dock_follows_a_window_resize(self, offscreen_qapp) -> None:
        host, _main, parent = self._build_wide(offscreen_qapp)
        extra = host.add_extra(1, QWidget(), "Extra")
        offscreen_qapp.processEvents()
        _drag_tab_out(host, offscreen_qapp, "Extra")
        assert extra.isFloating()
        parent.resize(1400, 900)
        for _ in range(3):
            offscreen_qapp.processEvents()
        assert host.main_dock.geometry() == host.rect()
        _close(host, parent, offscreen_qapp)

    def test_floated_tab_redocks_at_its_slot_size_on_close(
        self, offscreen_qapp
    ) -> None:
        host, _main, parent = self._build_wide(offscreen_qapp)
        extra = host.add_extra(1, QWidget(), "Extra")
        offscreen_qapp.processEvents()
        _drag_tab_out(host, offscreen_qapp, "Extra")
        extra.resize(1500, 1000)
        extra.move(50, 50)
        offscreen_qapp.processEvents()
        extra.close()
        for _ in range(10):
            offscreen_qapp.processEvents()
        assert not extra.isFloating()
        assert host.rect().contains(extra.geometry())
        assert extra.width() == host.width()
        assert host.main_dock in host.tabifiedDockWidgets(extra)
        _close(host, parent, offscreen_qapp)

    @pytest.mark.skipif(
        not dock_polish._QT_ARMS_DRAG_STATE,
        reason="the drag-state reset is gated off below Qt 6.10; the remaining dock keeps its mid-drag size there",
    )
    def test_main_tab_dragged_out_and_closed_redocks_in_place(
        self, offscreen_qapp
    ) -> None:
        host, _main, parent = self._build_wide(offscreen_qapp)
        extra = host.add_extra(1, QWidget(), "Extra")
        host.main_dock.raise_()
        offscreen_qapp.processEvents()
        _drag_tab_out(host, offscreen_qapp, "Plotter")
        assert host.main_dock.isFloating()
        assert extra.geometry() == host.rect()
        host.main_dock.resize(1500, 1000)
        host.main_dock.close()
        for _ in range(10):
            offscreen_qapp.processEvents()
        assert not host.main_dock.isFloating()
        assert host.rect().contains(host.main_dock.geometry())
        assert host.main_dock.width() == host.width()
        _close(host, parent, offscreen_qapp)

    def test_tab_bars_carry_the_watch(self, offscreen_qapp) -> None:
        from PySide6.QtWidgets import QTabBar

        host, _main, parent = self._build_wide(offscreen_qapp)
        host.add_extra(1, QWidget(), "Extra")
        host._polish_tab_bars()
        bars = [b for b in host.findChildren(QTabBar) if b.parent() is host]
        assert bars
        assert all(bar.property("pva_tab_drag_watched") for bar in bars)
        _close(host, parent, offscreen_qapp)


class TestRelayoutAfterDrag:
    def test_nothing_floating_is_a_no_op(self, offscreen_qapp, monkeypatch) -> None:
        from _pva.views.dock_polish import relayout_after_drag

        host, _main, parent = _build(offscreen_qapp)
        host.add_extra(1, QWidget(), "Extra")
        calls: list[object] = []
        monkeypatch.setattr(host, "restoreState", lambda *a: calls.append(a))
        assert relayout_after_drag(host, host._all_docks()) is False
        assert calls == []
        _close(host, parent, offscreen_qapp)

    def test_a_floating_dock_reapplies_the_state(
        self, offscreen_qapp, monkeypatch
    ) -> None:
        from _pva.views.dock_polish import relayout_after_drag

        host, _main, parent = _build(offscreen_qapp)
        dock = host.add_extra(1, QWidget(), "Extra")
        dock.setFloating(True)
        calls: list[object] = []
        # The reset is version-gated; restoreState is stubbed here.
        monkeypatch.setattr(dock_polish, "_QT_ARMS_DRAG_STATE", True)
        monkeypatch.setattr(host, "restoreState", lambda *a: calls.append(a))
        assert relayout_after_drag(host, host._all_docks()) is True
        assert len(calls) == 1
        _close(host, parent, offscreen_qapp)

    def test_plain_tab_click_with_a_floating_dock_does_nothing(
        self, offscreen_qapp, monkeypatch
    ) -> None:
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QTabBar

        host, _main, parent = _build(offscreen_qapp)
        host.add_extra(1, QWidget(), "Extra")
        floating = host.add_extra(2, QWidget(), "Floating")
        floating.setFloating(True)
        for _ in range(3):
            offscreen_qapp.processEvents()
        calls: list[object] = []
        monkeypatch.setattr(host, "restoreState", lambda *a: calls.append(a))
        bar = next(
            b for b in host.findChildren(QTabBar) if b.parent() is host and b.count()
        )
        QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=bar.tabRect(0).center())
        for _ in range(5):
            offscreen_qapp.processEvents()
        assert calls == []
        _close(host, parent, offscreen_qapp)

    def test_settle_after_the_window_is_gone_is_clean(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        watch = host._drag_watch
        shiboken6.delete(parent)
        assert not shiboken6.isValid(host)
        watch.settle()  # must not raise
        offscreen_qapp.processEvents()

    def test_settle_waits_for_a_running_drop_animation(
        self, offscreen_qapp, monkeypatch
    ) -> None:
        from PySide6.QtCore import QPropertyAnimation

        from _pva.views.dock_polish import drag_animation_running

        host, _main, parent = _build(offscreen_qapp)
        dock = host.add_extra(1, QWidget(), "Extra")
        dock.setFloating(True)
        anim = QPropertyAnimation(dock, b"geometry", dock)
        anim.setDuration(10_000)
        anim.setEndValue(dock.geometry().adjusted(0, 0, 50, 50))
        anim.start()
        assert drag_animation_running(host._all_docks()) is True
        calls: list[object] = []
        # The reset is version-gated; restoreState is stubbed here.
        monkeypatch.setattr(dock_polish, "_QT_ARMS_DRAG_STATE", True)
        monkeypatch.setattr(host, "restoreState", lambda *a: calls.append(a))
        host._drag_watch.settle()
        assert calls == []
        anim.stop()
        assert drag_animation_running(host._all_docks()) is False
        host._drag_watch.settle()
        assert len(calls) == 1
        _close(host, parent, offscreen_qapp)

    def test_settle_ignores_animations_inside_the_dock_widgets(
        self, offscreen_qapp, monkeypatch
    ) -> None:
        from PySide6.QtCore import QPropertyAnimation

        from _pva.views.dock_polish import drag_animation_running

        host, _main, parent = _build(offscreen_qapp)
        body = QWidget()
        child = QWidget(body)
        dock = host.add_extra(1, body, "Extra")
        dock.setFloating(True)
        anim = QPropertyAnimation(child, b"geometry", child)
        anim.setDuration(10_000)
        anim.setEndValue(child.geometry().adjusted(0, 0, 50, 50))
        anim.start()
        assert anim.state() == QPropertyAnimation.State.Running
        assert drag_animation_running(host._all_docks()) is False
        calls: list[object] = []
        monkeypatch.setattr(dock_polish, "_QT_ARMS_DRAG_STATE", True)
        monkeypatch.setattr(host, "restoreState", lambda *a: calls.append(a))
        host._drag_watch.settle()
        assert len(calls) == 1
        anim.stop()
        _close(host, parent, offscreen_qapp)


class TestOwns:
    """``ViewportHost.owns`` -- the guard a queued return-to-tabs uses
    so a dock removed before the callback fires is not re-added."""

    def test_main_dock_is_always_owned(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        assert host.owns(host.main_dock) is True
        _close(host, parent, offscreen_qapp)

    def test_extra_is_owned_until_removed(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        dock = host.add_extra(1, QWidget(), "Extra")
        assert host.owns(dock) is True
        host.remove(1)
        assert host.owns(dock) is False
        _close(host, parent, offscreen_qapp)

    def test_removed_dock_is_not_re_added_by_a_queued_return(
        self, offscreen_qapp
    ) -> None:
        host, _main, parent = _build(offscreen_qapp)
        dock = host.add_extra(1, QWidget(), "Extra")
        host.remove(1)
        if host.owns(dock):
            host.return_to_tabs(dock)
        assert host.tabifiedDockWidgets(host.main_dock) == []
        _close(host, parent, offscreen_qapp)


class TestCollapse:
    """The host hides itself once every dock (main and extra alike) is
    floating (``ViewportHost._update_collapse``), so the graph canvas
    can take the full top-strip width; it is the parent's central
    widget in ``_build``, so ``host.isVisible()`` is the collapse
    probe."""

    def test_host_hides_when_every_dock_floats(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        host.main_dock.setFloating(True)
        offscreen_qapp.processEvents()

        assert host.isVisible() is False
        assert host.main_dock.isVisible() is True
        _close(host, parent, offscreen_qapp)

    def test_host_returns_when_a_dock_re_docks(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        host.main_dock.setFloating(True)
        offscreen_qapp.processEvents()
        assert host.isVisible() is False

        host.main_dock.setFloating(False)
        offscreen_qapp.processEvents()

        assert host.isVisible() is True
        _close(host, parent, offscreen_qapp)

    def test_host_stays_while_any_dock_is_docked(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        extra = host.add_extra(1, QWidget(), "Extra")
        offscreen_qapp.processEvents()

        host.main_dock.setFloating(True)
        offscreen_qapp.processEvents()
        assert host.isVisible() is True  # the extra is still docked

        extra.setFloating(True)
        offscreen_qapp.processEvents()
        assert host.isVisible() is False  # both docks now float

        host.remove(1)
        offscreen_qapp.processEvents()
        assert host.isVisible() is False  # removing a floating dock changes nothing

        second = host.add_extra(2, QWidget(), "Second")
        offscreen_qapp.processEvents()
        assert host.isVisible() is True  # a new dock lands docked
        assert second.isFloating() is False

        host.remove(2)
        offscreen_qapp.processEvents()
        assert host.isVisible() is False  # only the still-floating main is left
        _close(host, parent, offscreen_qapp)

    def test_add_extra_reveals_a_collapsed_host(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        host.main_dock.setFloating(True)
        offscreen_qapp.processEvents()
        assert host.isVisible() is False

        dock = host.add_extra(1, QWidget(), "Extra")
        offscreen_qapp.processEvents()

        assert host.isVisible() is True
        assert dock.isFloating() is False
        assert dock.isVisible() is True
        _close(host, parent, offscreen_qapp)

    def test_floating_main_close_returns_to_tabs_and_reveals_host(
        self, offscreen_qapp
    ) -> None:
        host, _main, parent = _build(offscreen_qapp)
        host.main_dock.setFloating(True)
        offscreen_qapp.processEvents()
        assert host.isVisible() is False

        host.main_dock.close()
        offscreen_qapp.processEvents()  # run the queued return_to_tabs

        assert host.main_dock.isFloating() is False
        assert host.isVisible() is True
        _close(host, parent, offscreen_qapp)

    def test_return_to_tabs_onto_a_floating_main_docks_the_extra(
        self, offscreen_qapp
    ) -> None:
        host, _main, parent = _build(offscreen_qapp)
        dock = host.add_extra(1, QWidget(), "Extra")
        offscreen_qapp.processEvents()

        host.main_dock.setFloating(True)
        dock.setFloating(True)
        offscreen_qapp.processEvents()
        assert host.isVisible() is False

        host.return_to_tabs(dock)
        offscreen_qapp.processEvents()

        assert dock.isFloating() is False
        assert host.main_dock.isFloating() is True
        assert host.isVisible() is True
        _close(host, parent, offscreen_qapp)


class TestQuitIsNotVetoed:
    """A floating extra used to veto an application quit (an earlier
    ``quitting``-flag design, tried and rejected):
    ``QApplication.closeAllWindows()`` (the sweep a real quit request
    drives) aborts entirely the moment any top-level window's
    ``closeEvent`` calls ``event.ignore()`` (equivalently: the moment
    ``QWidget.close()`` on one returns ``False``).  ``ViewportDock.
    closeEvent`` now always accepts, so the sweep must run to completion
    even with a floating extra present.

    Gotcha (self-caught during full-suite verification): the first pass
    of this test called the real ``QApplication.closeAllWindows()`` /
    posted a real ``QEvent.Quit`` -- both segfaulted the *whole* test
    session (`Segmentation fault: 11`, no traceback) when run as part
    of the full suite, not in isolation. ``offscreen_qapp`` is one
    ``QApplication`` instance shared by the entire process (`QApplication.
    instance() or QApplication([])`), so ``closeAllWindows()`` sweeps
    *every* top-level widget any earlier test in the same session left
    lingering, not just this test's own two -- almost certainly closing
    some already-stale widget from an unrelated, already-finished test
    is what crashed. Fixed by testing the exact same veto contract Qt's
    own ``closeAllWindows()`` relies on internally (``QWidget.close()``
    returns ``False`` iff its ``closeEvent`` ignored) directly against
    only the widgets this test built, instead of invoking the
    process-wide sweep."""

    def test_close_is_not_vetoed_by_a_floating_extra(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        dock = host.add_extra(1, QWidget(), "Extra")
        dock.setFloating(True)
        offscreen_qapp.processEvents()
        assert dock.isFloating()

        # The same contract QApplication.closeAllWindows() checks on
        # every top-level widget before continuing its sweep.
        assert dock.close() is True
        assert parent.close() is True
        offscreen_qapp.processEvents()  # let the queued return_to_tabs run
        _close(host, parent, offscreen_qapp)

    def test_plain_close_of_a_floating_extra_still_returns_to_tabs(
        self, offscreen_qapp
    ) -> None:
        """The other half of the same fix: a plain user close (not a
        quit sweep) must still behave exactly as before -- the dock
        lands back in the tab group, not actually closed."""
        host, _main, parent = _build(offscreen_qapp)
        dock = host.add_extra(1, QWidget(), "Extra")
        dock.setFloating(True)
        offscreen_qapp.processEvents()
        assert dock.isFloating()

        dock.close()
        offscreen_qapp.processEvents()

        assert dock.isFloating() is False
        assert dock in host.tabifiedDockWidgets(host.main_dock)
        assert parent.isVisible() is True
        _close(host, parent, offscreen_qapp)


class TestWindowConfiguration:
    def test_nesting_enabled(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        assert host.isDockNestingEnabled() is True
        _close(host, parent, offscreen_qapp)

    def test_tabbed_docks_allowed(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        assert bool(host.dockOptions() & QMainWindow.DockOption.AllowTabbedDocks)
        _close(host, parent, offscreen_qapp)

    def test_document_mode_on(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        assert host.documentMode() is True
        _close(host, parent, offscreen_qapp)

    def test_tab_position_is_north_on_every_area(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        for area in (
            Qt.DockWidgetArea.LeftDockWidgetArea,
            Qt.DockWidgetArea.RightDockWidgetArea,
            Qt.DockWidgetArea.TopDockWidgetArea,
            Qt.DockWidgetArea.BottomDockWidgetArea,
        ):
            assert host.tabPosition(area) == QTabWidget.TabPosition.North
        _close(host, parent, offscreen_qapp)


class TestPolish:
    def test_tabbed_docks_get_blank_title(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        dock = host.add_extra(1, QWidget(), "Extra")
        host._polish_tab_bars()
        assert host.main_dock.titleBarWidget() is host.main_dock.blank_title
        assert dock.titleBarWidget() is dock.blank_title
        _close(host, parent, offscreen_qapp)

    def test_lone_docked_extra_gets_its_header(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        dock = host.add_extra(1, QWidget(), "Extra")
        # A window that reports no tabified siblings stands in for a dock
        # that is docked but untabbed -- the third of the three title-bar
        # states (a real split reports its tab state a turn late on some Qt
        # versions).
        class _NoTabsWindow:
            def tabifiedDockWidgets(self, _dock):  # noqa: N802 (Qt API)
                return []

        dock.setTitleBarWidget(dock.blank_title)
        assert dock.titleBarWidget() is dock.blank_title
        dock_polish.sync_title_bars(_NoTabsWindow(), host._all_docks())
        assert dock.titleBarWidget() is dock.header
        _close(host, parent, offscreen_qapp)

    def test_queued_polish_after_the_window_is_gone_is_clean(
        self, offscreen_qapp
    ) -> None:
        host, _main, parent = _build(offscreen_qapp)
        dock = host.add_extra(1, QWidget(), "Extra")
        dock.setFloating(True)  # queues a polish pass via topLevelChanged
        shiboken6.delete(parent)
        assert not shiboken6.isValid(host)
        for _ in range(3):
            offscreen_qapp.processEvents()  # must not raise

    def test_floating_dock_gets_no_title_bar_widget(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        dock = host.add_extra(1, QWidget(), "Extra")
        dock.setFloating(True)
        host._polish_tab_bars()
        assert dock.titleBarWidget() is None
        _close(host, parent, offscreen_qapp)


class TestIndependentFloating:
    def test_floating_viewport_dock_is_not_a_tool_window(self, offscreen_qapp) -> None:
        host, _main, parent = _build(offscreen_qapp)
        dock = host.add_extra(1, QWidget(), "Extra")
        dock.setFloating(True)
        host._polish_tab_bars()
        kind = dock.windowFlags() & Qt.WindowType.WindowType_Mask
        assert kind != Qt.WindowType.Tool
        assert dock.isFloating()
        _close(host, parent, offscreen_qapp)

    def test_content_is_parked_around_the_flag_change(self, offscreen_qapp) -> None:
        from _pva.views.dock_polish import free_floating_docks

        host, _main, parent = _build(offscreen_qapp)
        widget = QWidget()
        dock = host.add_extra(1, widget, "Extra")
        dock.setFloating(True)
        # Qt created the dock as a Tool window; put it back so the
        # change runs again with a recording hook around it.
        dock.setWindowFlags(Qt.WindowType.Tool)
        dock.show()
        events: list[str] = []
        real_detach, real_reattach = dock.detach_widget, dock.reattach_widget
        dock.detach_widget = lambda: (events.append("detach"), real_detach())[1]
        dock.reattach_widget = lambda: (events.append("reattach"), real_reattach())[1]
        free_floating_docks(host._all_docks())
        assert events == ["detach", "reattach"]
        assert dock.widget() is widget
        _close(host, parent, offscreen_qapp)

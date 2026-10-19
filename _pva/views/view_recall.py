"""Keyboard recall of saved camera views.

A bare ``1`` to ``9`` pressed while a 3D viewport has the keyboard
focus applies the matching saved view (list order, one-based) to that
viewport's Plotter through the Camera tab
(:meth:`~_pva.views.camera_tab.CameraTab.recall_view`).  A digit past
the end of the list does nothing but is still consumed, so the key never
reaches the plotter or a macro.

:class:`ViewRecallFilter` is the ``QApplication``-level filter doing
this; :func:`install_view_recall` installs the one instance.  Both
injected callables keep this module free of the viewport and window
modules, like :class:`~_pva.views.macro_keys.MacroKeyFilter`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QApplication

__all__ = ["ViewRecallFilter", "install_view_recall"]

_DIGIT_KEYS: dict[int, int] = {
    int(getattr(Qt.Key, f"Key_{digit}")): digit for digit in range(1, 10)
}

_HANDLED = frozenset(
    {QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress, QEvent.Type.KeyRelease}
)


class ViewRecallFilter(QObject):
    """The application-level filter behind bare ``1``-``9`` view recall.

    Parameters
    ----------
    plotter_for_widget : callable
        ``(QObject) -> int | None`` -- the Plotter id whose viewport
        contains the watched object, or ``None`` outside any viewport
        (``ViewportController.plotter_for_widget``).
    recall : callable
        ``(index, plotter_id) -> bool`` -- applies the ``index``-th
        saved view (from 0) to that Plotter (``CameraTab.recall_view``).
    """

    def __init__(
        self,
        plotter_for_widget: Callable[[QObject], int | None],
        recall: Callable[[int, int], bool],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._plotter_for_widget = plotter_for_widget
        self._recall = recall

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        etype = event.type()
        if etype not in _HANDLED:
            return False
        digit = _DIGIT_KEYS.get(int(event.key()))
        if digit is None:
            return False
        if event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier:
            return False
        plotter_id = self._plotter_for_widget(watched)
        if plotter_id is None:
            return False
        if etype == QEvent.Type.ShortcutOverride:
            event.accept()
        elif etype == QEvent.Type.KeyPress and not event.isAutoRepeat():
            self._recall(digit - 1, plotter_id)
        return True


#: The one installed filter (module singleton).
_filter: ViewRecallFilter | None = None


def install_view_recall(window: Any) -> ViewRecallFilter:
    """Install (once) the application-wide :class:`ViewRecallFilter`,
    wired to ``window``'s viewport controller and Camera tab; a later
    call repoints the same filter at that window and returns it.

    Install after the macro key filter: Qt consults the most recently
    installed application filter first, so a bare-digit key is taken
    here and never reaches a macro.
    """
    global _filter
    plotter_for_widget = window.core.viewport_ctrl.plotter_for_widget
    recall = window.camera_tab.recall_view
    if _filter is not None:
        _filter._plotter_for_widget = plotter_for_widget
        _filter._recall = recall
        return _filter
    _filter = ViewRecallFilter(plotter_for_widget, recall)
    app = QApplication.instance()
    if app is not None:
        app.installEventFilter(_filter)
    return _filter

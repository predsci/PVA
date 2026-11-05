"""``ViewMenu``: the View menu.

One raise action per dockable bottom pane (:data:`~_pva.views.
pane_docks.active_pane_keys`, static titles -- the Parameters dock's live
title is not used here), then "Reset pane layout"
(:meth:`~_pva.views.pane_docks.PaneDocks.reset_layout`), then a
separator and the four canvas actions (Zoom In / Zoom Out / Fit Canvas
to Selection / Fit Canvas to Graph): these now
carry the ``view.zoom_in``/``view.zoom_out``/``view.fit_selection``/
``view.fit_all`` shortcuts as ``QAction``s (``apply_shortcut``, window
context) -- the matching ``QShortcut``s are removed from
``views/canvas/scene.py``'s ``install_view_shortcuts`` (a QAction and a
GraphView QShortcut on the same sequence would be ambiguous and neither
fires).  User-visible consequence: those keys now fire with any focus
in the window, not only the canvas.  ``view.reset`` stays on the
GraphView (no menu action -- unbound from any dedicated command here).
Then a separator and the Font Size ▸ submenu (SCHEMA § Global settings,
Style -- Fonts): Larger / Smaller (``view.font_larger`` /
``view.font_smaller``) / Reset step the UI font scale
(:func:`~_pva.views.style.nudge_font_scale`, persisted to the user
stylesheet) and call the injected ``on_font_scale_changed`` so the
caller pushes it into the live window
(:func:`~_pva.views.style_refresh.refresh_style`).

Its own module rather than a class in ``menus.py``: ``pane_docks.py``
already imports ``menus.action_enablement``, so a ``ViewMenu`` living
in ``menus.py`` would make the import circular.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMenu, QWidget

from .keymap import COMMAND_LABELS, apply_shortcut
from .pane_docks import PANE_KEYS, PANE_TITLES
from .style import FONT_SCALE_STEP, nudge_font_scale

if TYPE_CHECKING:
    from .canvas.scene import GraphView
    from .pane_docks import PaneDocks

__all__ = ["ViewMenu"]

#: The four canvas actions, in menu order -- each a ``(command,
#: GraphView method name)`` pair.
_CANVAS_ACTIONS: tuple[tuple[str, str], ...] = (
    ("view.zoom_in", "zoom_in"),
    ("view.zoom_out", "zoom_out"),
    ("view.fit_selection", "fit_selection"),
    ("view.fit_all", "fit_all"),
)

#: The Font Size ▸ submenu, in menu order -- ``(command or None, label,
#: scale delta or None)``: a ``None`` command carries no shortcut, a
#: ``None`` delta resets the scale (:func:`~_pva.views.style.
#: nudge_font_scale`).
_FONT_ACTIONS: tuple[tuple[str | None, str, float | None], ...] = (
    ("view.font_larger", "Larger", FONT_SCALE_STEP),
    ("view.font_smaller", "Smaller", -FONT_SCALE_STEP),
    (None, "Reset", None),
)


class ViewMenu(QMenu):
    """The View menu: one raise action per pane, "Reset pane layout",
    the four canvas actions, then the Font Size ▸ submenu.

    Parameters
    ----------
    on_font_scale_changed : callable, optional
        ``on_font_scale_changed()`` -- called after a Font Size action
        has written the new scale, so the caller can refresh the live
        window; defaults to a no-op (a bare menu in a test).
    """

    def __init__(
        self,
        pane_docks: PaneDocks,
        canvas: GraphView,
        parent: QWidget | None = None,
        *,
        on_font_scale_changed: Callable[[], None] | None = None,
    ) -> None:
        super().__init__("View", parent)
        self._on_font_scale_changed = on_font_scale_changed
        self._pane_docks = pane_docks
        self._pane_actions: dict[str, QAction] = {}
        for key in pane_docks.docks:
            action = self._make_pane_action(key)
            self._pane_actions[key] = action
            self.addAction(action)
        self.addSeparator()
        reset_action = QAction("Reset pane layout", self)
        reset_action.triggered.connect(pane_docks.reset_layout)
        self.addAction(reset_action)
        self.addSeparator()
        for command, method_name in _CANVAS_ACTIONS:
            label = COMMAND_LABELS[command][1]
            action = QAction(label, self)
            apply_shortcut(action, command)
            # A bound method reference, not a lambda closing over
            # `method_name` -- `canvas` is fixed for this menu's whole
            # lifetime (no session-load scene swap to track, unlike
            # `install_view_shortcuts`'s own GraphView-level slots).
            action.triggered.connect(getattr(canvas, method_name))
            self.addAction(action)
        self.addSeparator()
        self.font_menu = QMenu("Font Size", self)
        for command, label, delta in _FONT_ACTIONS:
            action = QAction(label, self.font_menu)
            if command is not None:
                apply_shortcut(action, command)
            action.triggered.connect(partial(self._nudge_font_scale, delta))
            self.font_menu.addAction(action)
        self.addMenu(self.font_menu)

    def _make_pane_action(self, key: str) -> QAction:
        action = QAction(PANE_TITLES[key], self)
        action.triggered.connect(partial(self._pane_docks.raise_pane, key))
        return action

    def set_pane_action(self, key: str, present: bool) -> None:
        """Show or hide pane ``key``'s raise action (an optional pane
        added or removed while the window runs), keeping the actions in
        :data:`~_pva.views.pane_docks.PANE_KEYS` order ahead of the
        first separator.  A request matching the current state does
        nothing."""
        if present == (key in self._pane_actions):
            return
        if not present:
            action = self._pane_actions.pop(key)
            self.removeAction(action)
            action.deleteLater()
            return
        action = self._make_pane_action(key)
        later = PANE_KEYS[PANE_KEYS.index(key) + 1 :]
        before = next(
            (self._pane_actions[k] for k in later if k in self._pane_actions), None
        )
        if before is None:
            before = next(a for a in self.actions() if a.isSeparator())
        self.insertAction(before, action)
        self._pane_actions = {
            k: action if k == key else self._pane_actions[k]
            for k in PANE_KEYS
            if k == key or k in self._pane_actions
        }

    def _nudge_font_scale(self, delta: float | None, *_args: object) -> float:
        """Step (or reset, ``delta=None``) the UI font scale and notify
        the caller; returns the new scale."""
        scale = nudge_font_scale(delta)
        if self._on_font_scale_changed is not None:
            self._on_font_scale_changed()
        return scale

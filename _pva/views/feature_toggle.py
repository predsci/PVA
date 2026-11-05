"""The hidden sonification toggle.

``Ctrl+Shift+F`` (or a click on the canvas bar's note icon) flips the
persisted sonification switch (:mod:`~_pva.base.features`) after a
confirmation, and the window follows at once: the Audio pane is added or
removed, the View and Nodes menus, the quick-add palette and Groups ▸
Stock are rebuilt, and the canvas-bar indicator and title suffix are
updated.  Nodes already on the canvas stay.  The chord is deliberately an
unlisted ``QShortcut``, absent from :data:`~_pva.views.keymap.KEYMAP` and
the Shortcuts page.

A switch held by ``PVA_SONIFICATION`` or the ``--sonification`` flag
cannot be flipped live: the toggle says so instead.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QMessageBox, QWidget

from ..base.features import (
    SONIFICATION,
    forced_reason,
    set_sonification,
    sonification_enabled,
)
from ..base.registries import NODE_REGISTRY
from .menus import refill_add_menu

if TYPE_CHECKING:
    from ..app import PvaMainWindow

__all__ = [
    "FEATURE_TOGGLE_KEYS",
    "apply_sonification",
    "confirm_toggle",
    "install_feature_toggle",
    "notify_forced",
    "request_toggle",
]

#: The unlisted chord that toggles sonification.  It avoids the Option key:
#: Option+Shift combinations change the typed character on macOS keyboards
#: and may not reach Qt's shortcut map.
FEATURE_TOGGLE_KEYS = "Ctrl+Shift+F"


def confirm_toggle(parent: QWidget | None, turning_on: bool) -> bool:
    """Ask whether to turn the sonification features on or off now.

    Returns
    -------
    bool
        True when the user accepted.
    """
    state = "on" if turning_on else "off"
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Question)
    box.setWindowTitle("Sonification")
    box.setText(f"Turn sonification features {state}?")
    if turning_on:
        box.setInformativeText(
            "The Sonification node category and the Audio pane appear now."
        )
    else:
        box.setInformativeText(
            "The Sonification node category and the Audio pane are removed "
            "now; playback stops. Nodes already on the canvas stay."
        )
    accept = box.addButton(
        "Turn On" if turning_on else "Turn Off", QMessageBox.ButtonRole.AcceptRole
    )
    box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
    box.exec()
    return box.clickedButton() is accept


def notify_forced(parent: QWidget | None, reason: str) -> None:
    """Tell the user the switch is held for this launch by ``reason``
    (``PVA_SONIFICATION=<value>`` or ``--sonification``)."""
    state = "on" if sonification_enabled() else "off"
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Information)
    box.setWindowTitle("Sonification")
    box.setText(
        f"Sonification is held {state} by {reason} for this launch and "
        "cannot be toggled here."
    )
    box.addButton("OK", QMessageBox.ButtonRole.AcceptRole)
    box.exec()


def request_toggle(window: PvaMainWindow) -> None:
    """The chord's (and the indicator's) slot: explain a held switch,
    otherwise ask and, when confirmed, flip the feature live."""
    reason = forced_reason(SONIFICATION)
    if reason is not None:
        notify_forced(window, reason)
        return
    turning_on = not sonification_enabled()
    if confirm_toggle(window, turning_on):
        apply_sonification(window, turning_on)


def apply_sonification(window: PvaMainWindow, on: bool) -> None:
    """Persist the switch and bring every surface that was built from it
    in line, in order: Audio pane, View menu, Nodes menu, quick-add
    palette, Groups ▸ Stock, canvas-bar indicator, window title."""
    path = set_sonification(on)
    window.pane_docks.set_pane_enabled("audio", on)
    window.view_menu.set_pane_action("audio", on)
    refill_add_menu(window.add_menu, NODE_REGISTRY, window._on_add_node)
    window.quick_add.refresh_node_entries()
    window.groups_menu.refresh_stock()
    window.pane_docks.canvas_tab.set_sonification_indicator(on)
    window.session_files.update_title()
    window._log(
        "features", f"Sonification features {'on' if on else 'off'} ({path})"
    )


def install_feature_toggle(window: PvaMainWindow) -> QShortcut:
    """Install the toggle chord on ``window`` (kept as
    ``window._feature_shortcut``), point the canvas-bar indicator at it
    and, when the feature is on, show the indicator and note it in the
    terminal."""
    shortcut = QShortcut(QKeySequence(FEATURE_TOGGLE_KEYS), window)
    shortcut.setContext(Qt.ShortcutContext.ApplicationShortcut)
    shortcut.activated.connect(lambda: request_toggle(window))
    window._feature_shortcut = shortcut
    canvas_tab = window.pane_docks.canvas_tab
    chord = QKeySequence(FEATURE_TOGGLE_KEYS).toString(
        QKeySequence.SequenceFormat.NativeText
    )
    canvas_tab.sonification_button.setToolTip(f"Sonification features on ({chord})")
    canvas_tab.sonificationToggleRequested.connect(lambda: request_toggle(window))
    if sonification_enabled():
        canvas_tab.set_sonification_indicator(True)
        window._log("features", "Sonification features enabled")
    return shortcut

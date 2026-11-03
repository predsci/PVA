"""Keyboard bindings: one table, one namespace.

Registries over branching, applied to shortcuts: every binding in the
app lives in :data:`KEYMAP`, a command id -> key sequence(s) table, so
that (a) collisions are caught at import instead of hiding across
thirty-odd registration sites, and (b) app commands and Nodes-menu node
types share a single namespace and can therefore be checked against
each other.

Command ids are dotted names for app commands (``'session.save'``) and
``'add:<TypeName>'`` for the Nodes-menu entries derived from
``NODE_REGISTRY`` (:func:`add_command`).  Only high-traffic node types
are bound: there are not thirty sensible chords, and an unbound entry
is not a defect -- the menu row simply shows no accelerator.

Bindings are **not** a :class:`~_pva.base.registries.NodeSpec`
field.  Unlike the per-type icon, a shortcut is globally unique, has to
share its namespace with commands that are not node types at all, and
is the kind of thing a user eventually wants to rebind; keeping the
table here also keeps key sequences out of the base layer.

Headless constraint: a value may be a
:class:`~PySide6.QtGui.QKeySequence.StandardKey` (Save / Open / Delete
-- the platform-correct choice, and the only way to pick up the several
sequences a platform binds to one command), but resolving one needs
Qt's platform theme and **segfaults without a running
QGuiApplication**.  The table therefore stores the enum member itself
(safe -- plain enum access), and :func:`key_sequences` skips the
StandardKey entries when no application is running rather than taking
the process down with it.  String bindings resolve either way, so the
table is fully inspectable headless.
"""

from __future__ import annotations

from PySide6.QtGui import QAction, QGuiApplication, QKeySequence

from ..base.errors import ValidationError
from ..utils.registry import Registry

__all__ = [
    "Keys",
    "KEYMAP",
    "ADD_PREFIX",
    "add_command",
    "bind",
    "key_sequences",
    "primary",
    "shortcut_text",
    "apply_shortcut",
    "bound_command",
    "COMMAND_LABELS",
    "GESTURES",
    "PLOTTER_BINDINGS",
    "shortcut_rows",
]

#: One binding: a portable key-sequence string (``'Ctrl+Shift+R'`` --
#: Qt maps ``Ctrl`` to Command on macOS) or a platform StandardKey.
type Keys = str | QKeySequence.StandardKey

#: Command-id prefix for the Nodes-menu node types.
ADD_PREFIX = "add:"

#: Command id -> the bound key sequence(s), in priority order.
KEYMAP: Registry[str, tuple[Keys, ...]] = Registry("KEYMAP")

#: Normalized key -> the command that owns it (the collision check).
_BOUND: dict[Keys, str] = {}


def add_command(type_name: str) -> str:
    """The command id for adding node type ``type_name``."""
    return f"{ADD_PREFIX}{type_name}"


def bind(command: str, *keys: Keys) -> tuple[Keys, ...]:
    """Bind ``keys`` to ``command`` in :data:`KEYMAP`.

    Parameters
    ----------
    command : str
        The command id (dotted app command, or ``add:<TypeName>``).
    *keys : str or QKeySequence.StandardKey
        One or more bindings, in priority order.  String sequences are
        normalized through :class:`QKeySequence` (``'ctrl+s'`` and
        ``'Ctrl+S'`` are the same binding).

    Returns
    -------
    tuple
        The stored bindings.

    Raises
    ------
    ValidationError
        On no keys, an unparseable sequence string, or a key already
        bound to another command.
    ValueError
        On a duplicate command id (:class:`Registry` is write-once).

    Notes
    -----
    The collision check compares normalized strings and StandardKey
    identity, which is everything resolvable without a running
    application.  A string that collides with what the platform expands
    a StandardKey to (``'Ctrl+S'`` against ``StandardKey.Save``) is not
    caught here -- resolving a StandardKey's platform sequences needs a
    live ``QGuiApplication`` (the diagnostic ``conflicts()`` that
    would have caught it was dead code, never called, and removed).
    """
    if not keys:
        raise ValidationError(f"keymap {command!r}: no key sequence given")

    normalized: list[Keys] = []
    for key in keys:
        if isinstance(key, QKeySequence.StandardKey):
            token: Keys = key
        elif isinstance(key, str):
            text = QKeySequence(key).toString()
            if not text:
                raise ValidationError(
                    f"keymap {command!r}: unparseable key sequence {key!r}"
                )
            token = text
        else:
            raise ValidationError(
                f"keymap {command!r}: key must be a string or a "
                f"StandardKey; got {key!r}"
            )
        owner = _BOUND.get(token)
        if owner is not None:
            raise ValidationError(
                f"keymap: {key!r} is already bound to {owner!r} "
                f"(requested for {command!r})"
            )
        normalized.append(token)

    bindings = KEYMAP.register(command, tuple(normalized))
    for token in normalized:
        _BOUND[token] = command
    return bindings


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------


def key_sequences(command: str) -> list[QKeySequence]:
    """Every :class:`QKeySequence` bound to ``command``.

    An unbound command id yields an empty list (unbound is normal, not
    an error).  StandardKey bindings expand to the platform's sequences
    for that command -- and are **skipped when no QGuiApplication is
    running**, since resolving one headless crashes the process; string
    bindings resolve regardless.
    """
    if command not in KEYMAP:
        return []
    live = QGuiApplication.instance() is not None
    sequences: list[QKeySequence] = []
    for key in KEYMAP.get(command):
        if isinstance(key, str):
            sequences.append(QKeySequence(key))
        elif live:
            sequences.extend(QKeySequence.keyBindings(key))
    seen: set[str] = set()
    unique: list[QKeySequence] = []
    for sequence in sequences:
        text = sequence.toString()
        if text and text not in seen:
            seen.add(text)
            unique.append(sequence)
    return unique


def primary(command: str) -> QKeySequence:
    """The first sequence bound to ``command``; a null sequence if
    unbound (or if only StandardKey bindings exist, headless)."""
    sequences = key_sequences(command)
    return sequences[0] if sequences else QKeySequence()


def shortcut_text(command: str) -> str:
    """``command``'s primary binding as display text (native form --
    ``⇧⌘R`` on macOS), or ``''`` when unbound.  For tooltips; menu rows
    render their own accelerator from the action."""
    sequence = primary(command)
    if sequence.isEmpty():
        return ""
    return sequence.toString(QKeySequence.SequenceFormat.NativeText)


def apply_shortcut(action: QAction, command: str) -> bool:
    """Set ``command``'s bindings on ``action``.

    Returns
    -------
    bool
        True when the action was given at least one sequence; False for
        an unbound command (the action is left alone).
    """
    sequences = key_sequences(command)
    if not sequences:
        return False
    action.setShortcuts(sequences)
    return True


def bound_command(keys: str) -> str | None:
    """The :data:`KEYMAP` command bound to the normalized key sequence
    ``keys`` (``QKeySequence(keys).toString()``), or ``None`` when
    nothing owns it -- the Macro editor's reserved-key check
    (``views/macro_keys.py``'s ``reserved_macro_keys``) reads
    :data:`_BOUND` through this.

    A :data:`_BOUND` miss falls back to a live scan of every command's
    resolved :func:`key_sequences` (native strings compared, e.g.
    ``"Ctrl+S"`` against ``StandardKey.Save``'s platform expansion) --
    only while a ``QGuiApplication`` is running, since resolving a
    StandardKey headless segfaults (module docstring); headless, a
    StandardKey-only command stays unresolvable here, same as before.
    """
    token = QKeySequence(keys).toString()
    command = _BOUND.get(token)
    if command is not None:
        return command
    if QGuiApplication.instance() is None:
        return None
    for candidate in KEYMAP:
        for sequence in key_sequences(candidate):
            if sequence.toString() == token:
                return candidate
    return None


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------

# -- application commands ---------------------------------------------------

# Undo/Redo: the platform StandardKeys only --
# there is no sensible portable string fallback, and every platform
# binds both (Ctrl+Z / Ctrl+Shift+Z or Ctrl+Y).  The window-wide
# QActions guard against firing while a text-entry widget has focus
# (views/menubar.py), so Qt's own widget-level Ctrl+Z still works there.
bind("edit.undo", QKeySequence.StandardKey.Undo)
bind("edit.redo", QKeySequence.StandardKey.Redo)

bind("session.new", QKeySequence.StandardKey.New)
bind("session.save", QKeySequence.StandardKey.Save)
bind("session.save_as", QKeySequence.StandardKey.SaveAs)
bind("session.load", QKeySequence.StandardKey.Open)
bind("help.docs", QKeySequence.StandardKey.HelpContents)
# Ctrl+, is the conventional Preferences chord (and what macOS moves
# into the app menu via PreferencesRole regardless); given alongside
# the StandardKey so the command resolves headless too (module
# docstring) -- neither expands to a sequence any string binding below
# already claims (Ctrl+K/G/Shift+G/R/Shift+R/T/L/P/Shift+C/Shift+N).
bind("settings.open", QKeySequence.StandardKey.Preferences, "Ctrl+,")
# Delete plus an explicit Backspace: the platform binding does not
# always include it, and it is what a laptop keyboard actually has.
# Safe window-wide: Qt's shortcut override hands text-editing keys to a
# focused line edit before the shortcut system sees them.
bind("graph.delete", QKeySequence.StandardKey.Delete, "Backspace")
bind("palette.open", "Ctrl+K")
# Connect Menu (SCHEMA § "Canvas right-click menu"): opens the
# acceptor menu at the selected node's output dot -- the keyboard
# counterpart of a right-click there. Pairs with the Quick Add
# palette's own Ctrl+K just above.
bind("graph.connect_menu", "Ctrl+Shift+K")
# Evaluate the selection (the shared Actions menu's "Evaluate", app
# _on_graph_action).  Qt spells the main key "Return" and the keypad
# key "Enter"; bind both so either fires.
bind("graph.evaluate", "Ctrl+Return", "Ctrl+Enter")
# Run Graph (the shared Actions menu's "Run Graph" / the Canvas tab's
# Run button, app _on_graph_action) -- an explicit trigger, never
# gated by the Auto execution switch below.
bind("graph.run", "Ctrl+Shift+Return", "Ctrl+Shift+Enter")
# Toggle Auto execution (the Canvas tab's Auto switch).
bind("graph.auto_execute", "Ctrl+E")
# GroupsMenu's own actions only (SCHEMA, "Groups") -- not the context
# menu / pane dropdown copies of the same action key, so a press over
# the canvas never fires both a menubar shortcut and a context action.
bind("graph.group", "Ctrl+G")
bind("graph.ungroup", "Ctrl+Shift+G")
# Stacking order (SCHEMA, "Groups" -- Stacking order): installed as
# QShortcuts on GraphView (views/canvas/scene.py's
# install_view_shortcuts), not on the Actions-menu QActions -- a
# duplicate shortcut on both would make Qt fire neither.
bind("graph.send_backward", "Ctrl+[")
bind("graph.send_forward", "Ctrl+]")
bind("graph.send_to_back", "Ctrl+Shift+[")
bind("graph.send_to_front", "Ctrl+Shift+]")
# Nudge: installed as QShortcuts on GraphView with widget-with-children
# context (canvas focus only, so text fields keep their own Ctrl+arrow
# behavior), never on a menu action.
bind("graph.nudge_left", "Ctrl+Left")
bind("graph.nudge_right", "Ctrl+Right")
bind("graph.nudge_up", "Ctrl+Up")
bind("graph.nudge_down", "Ctrl+Down")
bind("graph.nudge_left_far", "Ctrl+Shift+Left")
bind("graph.nudge_right_far", "Ctrl+Shift+Right")
bind("graph.nudge_up_far", "Ctrl+Shift+Up")
bind("graph.nudge_down_far", "Ctrl+Shift+Down")
# Port side: canvas-focus QShortcuts like the nudges; they act on the
# selected port (the Canvas tab's Port card follows).
bind("graph.port_left", "Alt+Left")
bind("graph.port_right", "Alt+Right")
bind("graph.port_up", "Alt+Up")
bind("graph.port_down", "Alt+Down")
# Export submenu (SCHEMA, "Capture", "Animations"). Never bind a bare
# Ctrl/Cmd+digit app-wide -- these three use a letter.
bind("capture.viewport", "Ctrl+Shift+P")
bind("capture.viewport_as", "Ctrl+Alt+Shift+P")
bind("capture.animate", "Ctrl+Shift+A")
# Copy / Deep Copy / Select All / reset the canvas view:
# installed as QShortcuts on GraphView (views/canvas/scene.py's
# install_view_shortcuts), same rationale as the stacking-order block
# above -- the Actions-menu's own copies carry no shortcut.
bind("graph.copy", "Ctrl+D")
bind("graph.deep_copy", "Ctrl+Shift+D")
bind("graph.select_all", "Ctrl+A")
bind("view.reset", "Ctrl+Shift+H")
# Zoom in/out, "Fit selection", "Fit all" / "Optimize Layout":
# view.zoom_in / view.zoom_out / view.fit_all / view.fit_selection
# are QActions on the View menu (views/view_menu.py's ViewMenu,
# apply_shortcut) -- moved off GraphView QShortcuts (a QAction and a
# QShortcut bound to the same sequence are ambiguous and neither
# fires), so these four fire with any focus in the window, not
# only the canvas. graph.optimize_layout stays a QShortcut on
# GraphView (views/canvas/scene.py's install_view_shortcuts), same
# rationale as the stacking-order block above -- the Canvas tab's own
# zoom-row buttons and the Actions dropdown's/canvas menu's "Optimize
# Layout" carry no shortcut of their own.
# Exactly one key string per physical chord: Qt's possibleKeys()
# matches both spellings of a shifted key ('Ctrl+=' and 'Ctrl++',
# 'Ctrl+Shift+-' and 'Ctrl+Shift+_'), and two QShortcuts matching one
# key press fire activatedAmbiguously instead of either activated --
# i.e. nothing, so only the unshifted-base spelling is bound here.
bind("view.zoom_in", "Ctrl+=")
bind("view.zoom_out", "Ctrl+-")
bind("view.fit_all", "Ctrl+Shift+-")
bind("view.fit_selection", "Ctrl+Shift+=")
# View ▸ Font Size (SCHEMA § Global settings, Style -- Fonts): the canvas
# zoom chords with Alt/Option added; Reset has no chord (menu only).
# One spelling per physical chord, as above.
bind("view.font_larger", "Ctrl+Alt+=")
bind("view.font_smaller", "Ctrl+Alt+-")
bind("graph.optimize_layout", "Ctrl+Shift+L")
# GroupsMenu's own "Save Group…" action only, and the File menu's own
# "Save as Template…" and "Reload Session" -- neither has a context-menu twin.
bind("graph.save_group", "Ctrl+Alt+G")
bind("session.save_template", "Ctrl+Alt+S")
bind("session.reload", "Ctrl+Alt+R")
# Macros menu (SCHEMA, "Macros"): the Macro Mode toggle and the
# non-modal editor window -- two separate commands.
bind("macro.toggle", "Ctrl+M")
bind("macro.edit", "Ctrl+Shift+M")

# -- Nodes-menu node types ----------------------------------------------------
#
# No digits; none collide with the existing set (K, ⇧K, G, ⇧G, R, ⇧R, T, L,
# P, ⇧C, ⇧N, ⇧P, ⌥⇧P, D, ⇧D, A, ⇧H, ⌥G, ⌥S, ⌥R, ⌥=, ⌥-, comma, brackets,
# Return/Enter, Backspace, F, ⇧O, Delete, Preferences, M, ⇧M, the
# ⌘/⇧⌘ arrow nudge chords, the ⌥ arrow port-side chords).
# Z/⇧Z are free too (Undo/Redo, bound above via StandardKey only).

bind(add_command("MAS File"), "Ctrl+R")
bind(add_command("Custom 3D File"), "Ctrl+Shift+R")
bind(add_command("Tracer"), "Ctrl+T")
bind(add_command("Slice"), "Ctrl+L")
bind(add_command("Plot"), "Ctrl+P")
bind(add_command("Camera"), "Ctrl+Shift+C")
bind(add_command("Number"), "Ctrl+Shift+N")
bind(add_command("Trace Domain"), "Ctrl+F")
bind(add_command("Read"), "Ctrl+Shift+O")


# ---------------------------------------------------------------------------
# Shortcuts reference (the Settings window's read-only Shortcuts page,
# views/shortcuts_page.py)
# ---------------------------------------------------------------------------

#: Fixed category display order for :func:`shortcut_rows`.
_CATEGORY_ORDER: tuple[str, ...] = (
    "Edit",
    "Session",
    "Graph",
    "Canvas",
    "Nodes",
    "Export",
    "Macros",
    "3D viewport",
    "Mouse & trackpad",
    "Help",
)

#: Command id -> ``(category, label)`` for every dotted (non-``add:``)
#: command in :data:`KEYMAP` -- the Shortcuts page's row labels.
#: ``add:<TypeName>`` commands derive ``("Nodes", f"Add {TypeName}")``
#: automatically instead (:func:`shortcut_rows`).
COMMAND_LABELS: dict[str, tuple[str, str]] = {
    "edit.undo": ("Edit", "Undo"),
    "edit.redo": ("Edit", "Redo"),
    "session.new": ("Session", "New Session"),
    "session.save": ("Session", "Save Session"),
    "session.save_as": ("Session", "Save Session As…"),
    "session.load": ("Session", "Open Session…"),
    "session.save_template": ("Session", "Save as Template…"),
    "session.reload": ("Session", "Reload Session"),
    "settings.open": ("Session", "Settings…"),
    "help.docs": ("Help", "PyVisual Help"),
    "graph.delete": ("Graph", "Delete Selection"),
    "graph.evaluate": ("Graph", "Evaluate Selection"),
    "graph.run": ("Graph", "Run Graph"),
    "graph.auto_execute": ("Graph", "Toggle Auto Execution"),
    "graph.group": ("Graph", "Group"),
    "graph.ungroup": ("Graph", "Ungroup"),
    "graph.save_group": ("Graph", "Save Group…"),
    "graph.copy": ("Graph", "Copy"),
    "graph.deep_copy": ("Graph", "Deep Copy"),
    "graph.select_all": ("Graph", "Select All"),
    "graph.send_backward": ("Graph", "Send Backward"),
    "graph.send_forward": ("Graph", "Send Forward"),
    "graph.send_to_back": ("Graph", "Send to Back"),
    "graph.send_to_front": ("Graph", "Send to Front"),
    "graph.nudge_left": ("Graph", "Nudge Left"),
    "graph.nudge_right": ("Graph", "Nudge Right"),
    "graph.nudge_up": ("Graph", "Nudge Up"),
    "graph.nudge_down": ("Graph", "Nudge Down"),
    "graph.nudge_left_far": ("Graph", "Nudge Left ×10"),
    "graph.nudge_right_far": ("Graph", "Nudge Right ×10"),
    "graph.nudge_up_far": ("Graph", "Nudge Up ×10"),
    "graph.nudge_down_far": ("Graph", "Nudge Down ×10"),
    "graph.port_left": ("Graph", "Selected Port Left"),
    "graph.port_right": ("Graph", "Selected Port Right"),
    "graph.port_up": ("Graph", "Selected Port Top"),
    "graph.port_down": ("Graph", "Selected Port Bottom"),
    "graph.optimize_layout": ("Graph", "Optimize Layout"),
    "palette.open": ("Canvas", "Quick Add Palette"),
    "graph.connect_menu": ("Canvas", "Connect Menu"),
    "view.reset": ("Canvas", "Reset Canvas View"),
    "view.zoom_in": ("Canvas", "Zoom In"),
    "view.zoom_out": ("Canvas", "Zoom Out"),
    "view.fit_selection": ("Canvas", "Fit Canvas to Selection"),
    "view.fit_all": ("Canvas", "Fit Canvas to Graph"),
    "view.font_larger": ("Canvas", "Larger UI Font"),
    "view.font_smaller": ("Canvas", "Smaller UI Font"),
    "capture.viewport": ("Export", "Screenshot"),
    "capture.viewport_as": ("Export", "Screenshot As…"),
    "capture.animate": ("Export", "Animate…"),
    "macro.toggle": ("Macros", "Macro Mode"),
    "macro.edit": ("Macros", "Edit Macros…"),
}

#: Static ``(category, keys, description)`` rows for interactions that
#: never go through :data:`KEYMAP` (mouse/trackpad gestures, chorded
#: picking, inline-editor keys) -- appended to :func:`shortcut_rows` so
#: the Shortcuts page covers more than the keyboard table alone.
GESTURES: tuple[tuple[str, str, str], ...] = (
    (
        "Canvas",
        "Ctrl+D (palette open)",
        "Toggle favorite on the highlighted palette row",
    ),
    ("Mouse & trackpad", "Right-click", "Pick a port/edge, or open a context menu"),
    (
        "Mouse & trackpad",
        "⌘+1 … ⌘+9 + right-click",
        "Chorded pick (a Plotter's event ports)",
    ),
    (
        "Mouse & trackpad",
        "Two-finger scroll",
        "Pan the canvas (⌘+scroll zooms instead)",
    ),
    ("Mouse & trackpad", "Pinch", "Zoom the canvas about the cursor"),
    ("Mouse & trackpad", "Scroll wheel", "Zoom the canvas"),
    ("Mouse & trackpad", "Middle-drag", "Pan the canvas"),
    ("Mouse & trackpad", "Double-click a title", "Rename it inline"),
    ("Mouse & trackpad", "Return / Escape", "Commit / cancel an inline edit"),
    ("Mouse & trackpad", "Drag from a port", "Connect to a compatible port"),
    (
        "Mouse & trackpad",
        "⌥ + right-drag",
        "Cut every connector the line crosses",
    ),
    (
        "Mouse & trackpad",
        "Drag a link segment",
        "Shift an angled connector",
    ),
    (
        "Mouse & trackpad",
        "Double-click a link",
        "Add or remove a break point",
    ),
    (
        "Mouse & trackpad",
        "Right-click a link",
        "Disconnect / Reset path",
    ),
    (
        "Macros",
        "Macros ▸ Edit Macros…",
        "Session macros (viewport focus, Macro Mode on)",
    ),
)

#: Reserved viewport bindings (SCHEMA, "Macros"): keys/gestures the
#: pyvista/pyvistaqt plotter (a plain ``QtInteractor``, not
#: ``BackgroundPlotter`` -- ``views/viewport.py``'s ``QtPlot3d``) still
#: answers to, built from the **installed** version rather than from
#: memory -- a macro can never bind one of these (``views/macro_keys.py``'s
#: ``reserved_macro_keys``); a Shortcuts-page-only entry uses free
#: descriptive text in the ``keys`` column instead of a real
#: ``QKeySequence`` token (never matched by a macro's normalized keys,
#: so harmless in the same reserved-check table).  Rows, in portable
#: ``normalize_keys`` spelling:
#:
#: - ``pyvista.Plotter.reset_key_events`` (the actual bindings a plain
#:   ``QtInteractor`` carries -- ``BackgroundPlotter``'s extra ``"S"``
#:   screenshot / numbered camera-position slots are never installed
#:   here): ``q`` close, ``b`` left-click point picking, ``v``
#:   isometric view, ``Shift+C`` cell picking, ``Up``/``Down`` zoom,
#:   ``+``/``-`` point size.
#: - VTK's classic ``vtkInteractorStyle::OnChar`` letter set (``e``/``f``/
#:   ``u``/``r``/``w``/``s``/``3``/``p``/``j``/``t``/``c``/``a`` and
#:   their ``Shift+`` variants) is **not** reserved here and never
#:   fires: ``QtPlot3d.__init__`` installs a priority-1.0 ``CharEvent``
#:   observer (``views/viewport.py``'s ``suppress_char_events``, called
#:   once per plotter) that aborts the event before any interactor
#:   style sees it, on every style the plotter ever swaps to -- the
#:   user's call. Those keys are
#:   free for macros -- except ``q``/``Shift+C``, which stay reserved
#:   above (pyvista's own ``KeyPressEvent`` binds -- quit, cell picking
#:   -- still answer to them regardless of the OnChar suppression).
#: - The mouse/wheel gestures pyvista's default interactor style
#:   answers to, for the user's edification (not bindable through a
#:   key/wheel macro anyway): drag rotate/pan/spin/zoom, and --
#:   crucially -- an unmodified wheel notch always zooms (a dolly, or the
#:   view angle when the Camera tab's Scroll wheel switch is on), so a bare
#:   ``Wheel Up``/``Wheel Down`` macro is reserved too; a wheel macro
#:   needs a modifier (``Shift+Wheel Up``, …).
#: - A bare ``1``-``9`` in a viewport recalls the matching saved camera
#:   view (``views/view_recall.py``); ``reserved_macro_keys`` refuses
#:   those digits as macro combos (Shift/Ctrl variants stay free of this
#:   rule).
PLOTTER_BINDINGS: tuple[tuple[str, str], ...] = (
    ("Q", "Close the viewport (pyvista quit)"),
    ("Shift+C", "Enable cell picking (pyvista)"),
    ("B", "Enable left-click point picking (pyvista)"),
    ("V", "Isometric view (pyvista)"),
    ("Up", "Zoom in (pyvista)"),
    ("Down", "Zoom out (pyvista)"),
    ("+", "Increase point size / line width (pyvista)"),
    ("-", "Decrease point size / line width (pyvista)"),
    (
        "Wheel Up",
        "Zoom in (mouse wheel / trackpad): dolly, or view angle when the Camera tab's switch is on",
    ),
    (
        "Wheel Down",
        "Zoom out (mouse wheel / trackpad): dolly, or view angle when the Camera tab's switch is on",
    ),
    ("Left-drag", "Rotate the camera"),
    ("Shift+Left-drag", "Pan the camera"),
    ("Ctrl+Left-drag", "Spin the camera (when no picker is armed)"),
    ("Middle-drag", "Pan the camera"),
    ("Right-drag", "Zoom the camera"),
    ("Right-click", "Pick (this app's own gesture, when armed)"),
    ("Ctrl+Left-click", "Pick (when a picker is armed)"),
    ("⌘+1 … ⌘+9 + right-click", "Chorded pick (a Plotter's event ports)"),
    ("1 … 9", "Recall saved camera view 1-9 (Camera tab)"),
)

assert all(
    command in COMMAND_LABELS for command in KEYMAP if not command.startswith(ADD_PREFIX)
), "keymap: every non-'add:' KEYMAP command needs a COMMAND_LABELS entry"


def shortcut_rows() -> list[tuple[str, str, str]]:
    """Every :data:`KEYMAP` command's ``(category, label, keys)`` row,
    plus the static :data:`GESTURES` rows and the "3D viewport"
    category's :data:`PLOTTER_BINDINGS` rows (behind one leading
    "Built into the pyvista plotter…" row) -- the Shortcuts page's
    read-only reference table.

    Ordered by :data:`_CATEGORY_ORDER`; within a category, bound
    commands come first (:data:`KEYMAP`'s own registration order), then
    any :data:`GESTURES` rows.  ``keys`` is **every** sequence bound to
    the command (:func:`key_sequences`), each rendered as native text
    and joined with ``", "`` -- not just the primary one (a command
    bound to more than one chord, e.g. ``graph.evaluate``'s Return and
    Enter, shows both); ``""`` for a StandardKey-only command resolved
    headless (no live application).
    """
    rows: dict[str, list[tuple[str, str]]] = {category: [] for category in _CATEGORY_ORDER}
    for command in KEYMAP:
        if command.startswith(ADD_PREFIX):
            category, label = "Nodes", f"Add {command[len(ADD_PREFIX):]}"
        else:
            category, label = COMMAND_LABELS[command]
        keys = ", ".join(
            s.toString(QKeySequence.SequenceFormat.NativeText)
            for s in key_sequences(command)
        )
        rows[category].append((label, keys))
    for category, keys, description in GESTURES:
        rows[category].append((description, keys))
    rows["3D viewport"].append(
        ("Built into the pyvista plotter; macros cannot rebind these", "—")
    )
    for keys, description in PLOTTER_BINDINGS:
        rows["3D viewport"].append((description, keys))
    return [
        (category, label, keys)
        for category in _CATEGORY_ORDER
        for label, keys in rows[category]
    ]

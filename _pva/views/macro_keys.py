"""Macro key/wheel plumbing (SCHEMA, "Macros").

Two independent normalized-text vocabularies feed the same macro
lookup: an ordinary key combo (:func:`sequence_text`, the portable
``QKeySequence`` spelling -- ``"Shift+Up"``) and a scroll-wheel gesture
(:func:`wheel_text`, ``"Wheel Up"``/``"Wheel Down"``, optionally
modifier-prefixed the same way -- ``"Shift+Wheel Up"``).
:func:`normalize_keys` folds either shape to its canonical text so a
session-loaded macro (or a builder's fresh combo) always compares
equal regardless of how it was typed/cased.

:func:`reserved_macro_keys` is the Macro editor's builder-time refusal
check: an empty combo, a combo :mod:`.keymap`'s ``KEYMAP`` already
owns, a Ctrl/⌘+digit (reserved for chorded picking, SCHEMA § Plotter),
a bare ``1``-``9`` (saved camera view recall), or a combo the
pyvista/VTK plotter itself already answers to
(:data:`~.keymap.PLOTTER_BINDINGS` -- macros must never shadow the
viewport's own bindings).  :func:`macro_problem` runs the very same
check against an already-*stored* macro's ``keys`` (a session-loaded
record base never refuses, since base treats ``keys`` as opaque) --
the editor list's pure "is this row currently unusable" query, shown
as a trailing ``" (reserved)"`` suffix rather than silently dropping
the record.

:class:`MacroKeyFilter` is the ``QApplication``-level event filter
that turns a live key/wheel gesture into a :meth:`~_pva.controllers.
macros.MacroController.fire` call, but only while Macro Mode is on and
the event's target widget is (or is inside) a 3D viewport -- both
gates are injected callables (``is_active`` / ``owns_widget``) so this
module stays pyvista-free, exactly like ``views/viewport.py``'s own
``_ChordKeyFilter``.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, ClassVar

from PySide6.QtCore import QEvent, QKeyCombination, QObject, Qt
from PySide6.QtGui import QKeySequence

from . import keymap

if TYPE_CHECKING:
    from ..base.macros import Macro

__all__ = [
    "WHEEL_UP",
    "WHEEL_DOWN",
    "sequence_text",
    "wheel_text",
    "normalize_keys",
    "reserved_macro_keys",
    "macro_problem",
    "keycap_labels",
    "MacroKeyFilter",
]

#: The two wheel gesture tokens (:func:`wheel_text` /
#: :func:`normalize_keys`) -- a bare one (no modifier) is reserved
#: (:data:`~.keymap.PLOTTER_BINDINGS`: an unmodified wheel notch always
#: zooms the camera).
WHEEL_UP = "Wheel Up"
WHEEL_DOWN = "Wheel Down"
_WHEEL_DIRECTIONS = (WHEEL_UP, WHEEL_DOWN)

#: Key codes that carry no gesture of their own -- a bare modifier
#: press/release, or an unrecognized key.
_MODIFIER_ONLY_KEYS = frozenset(
    {
        int(Qt.Key.Key_Shift),
        int(Qt.Key.Key_Control),
        int(Qt.Key.Key_Meta),
        int(Qt.Key.Key_Alt),
        int(Qt.Key.Key_AltGr),
        int(Qt.Key.Key_CapsLock),
        int(Qt.Key.Key_unknown),
    }
)


def sequence_text(key: int, modifiers: Qt.KeyboardModifier) -> str | None:
    """The portable ``QKeySequence`` text for one physical key press,
    or ``None`` for a modifier-only key (Shift/Control/Meta/Alt/AltGr/
    CapsLock) or an unrecognized one."""
    if key in _MODIFIER_ONLY_KEYS:
        return None
    combo = QKeyCombination(modifiers, Qt.Key(key))
    text = QKeySequence(combo).toString(QKeySequence.SequenceFormat.PortableText)
    return text or None


def _modifier_prefix(modifiers: Qt.KeyboardModifier) -> str:
    """``modifiers`` alone, as a portable prefix (``"Shift+"``,
    ``"Ctrl+Alt+"``, or ``""``) -- built by normalizing a throwaway
    ``Key_A`` combo and stripping the placeholder key back off, since
    ``QKeySequence`` has no direct "modifiers only" spelling."""
    if not modifiers:
        return ""
    combo = QKeyCombination(modifiers, Qt.Key.Key_A)
    text = QKeySequence(combo).toString(QKeySequence.SequenceFormat.PortableText)
    return text[:-1] if text.endswith("A") else text


def _prefix_from_text(prefix: str) -> str:
    """Normalize a raw modifier-prefix substring (e.g. ``"shift+"``,
    parsed off a wheel token by :func:`normalize_keys`) the same way
    :func:`_modifier_prefix` normalizes live ``Qt.KeyboardModifier``
    flags -- via the same placeholder-key round trip, since
    ``QKeySequence`` cannot parse a bare modifier string."""
    prefix = prefix.strip().rstrip("+").strip()
    if not prefix:
        return ""
    text = QKeySequence(f"{prefix}+A").toString(QKeySequence.SequenceFormat.PortableText)
    return text[:-1] if text.endswith("A") else text


def wheel_text(
    modifiers: Qt.KeyboardModifier, angle_delta_y: int, pixel_delta_y: int = 0
) -> str | None:
    """The wheel gesture token for one ``QWheelEvent`` -- the sign of
    ``angle_delta_y`` (a real mouse wheel notch), falling back to
    ``pixel_delta_y`` for a trackpad's pixel-precision scroll; ``None``
    when both are zero (a purely horizontal scroll)."""
    delta = angle_delta_y if angle_delta_y != 0 else pixel_delta_y
    if delta == 0:
        return None
    direction = WHEEL_UP if delta > 0 else WHEEL_DOWN
    return f"{_modifier_prefix(modifiers)}{direction}"


def _wheel_direction(text: str) -> str | None:
    """The canonical wheel direction ``text`` ends with
    (case-insensitive), or ``None`` when it is not a wheel token."""
    lowered = text.strip().lower()
    for direction in _WHEEL_DIRECTIONS:
        if lowered.endswith(direction.lower()):
            return direction
    return None


def normalize_keys(text: str) -> str:
    """The canonical spelling of ``text`` -- a wheel token's modifier
    prefix normalizes the same way a key combo's does
    (``"shift+wheel up"`` -> ``"Shift+Wheel Up"``); an ordinary combo
    normalizes through plain ``QKeySequence`` round-tripping
    (``"ctrl+s"`` -> ``"Ctrl+S"``, matching :func:`~.keymap.bind`)."""
    direction = _wheel_direction(text)
    if direction is not None:
        stripped = text.strip()
        prefix_raw = stripped[: len(stripped) - len(direction)]
        return f"{_prefix_from_text(prefix_raw)}{direction}"
    return QKeySequence(text).toString(QKeySequence.SequenceFormat.PortableText)


#: The portable modifier words :func:`keycap_labels` peels off the
#: front of ``keys`` on ``"+"`` -- anything else that reaches a ``"+"``
#: (a literal ``+`` key, e.g. ``"Shift++"``) is part of the remainder,
#: never split further.
_MODIFIER_TOKENS: frozenset[str] = frozenset({"Shift", "Ctrl", "Alt", "Meta"})

#: The portable modifier/key words that get a native macOS glyph
#: (:func:`keycap_labels`) -- everything else (letters, digits, ``F5``,
#: wheel tokens, a literal ``+``) renders verbatim on every platform.
_NATIVE_KEYCAPS: dict[str, str] = {
    "Shift": "⇧",
    "Ctrl": "⌘",
    "Alt": "⌥",
    "Meta": "⌃",
    "Up": "↑",
    "Down": "↓",
    "Left": "←",
    "Right": "→",
    "Return": "↩",
    "Enter": "⌤",
    "Backspace": "⌫",
    "Delete": "⌦",
    "Tab": "⇥",
    "Escape": "⎋",
    "Space": "␣",
}


def keycap_labels(keys: str, *, native: bool | None = None) -> tuple[str, ...]:
    """``keys``' portable spelling, split into one label per physical
    keycap (the Macro editor's card body, ``views/macro_ui.py``'s
    ``MacroCard``) -- only the *known* leading modifier tokens
    (:data:`_MODIFIER_TOKENS`) are peeled off the front on ``"+"``, one
    at a time; whatever is left is the key or wheel token, kept
    verbatim and never split again (``"Wheel Up"`` has no ``"+"`` of
    its own, so it stays one cap; ``"Shift++"`` -- Shift held with the
    literal ``+`` key -- is ``("Shift", "+")``, not ``("Shift", "",
    "")``).

    ``native`` defaults to ``sys.platform == "darwin"``: native caps
    render :data:`_NATIVE_KEYCAPS`' macOS glyphs for the tokens it
    knows, verbatim for everything else (letters, digits, ``F5``, wheel
    tokens); non-native caps are always the plain portable words.
    ``""`` -> ``()``.
    """
    if not keys:
        return ()
    if native is None:
        native = sys.platform == "darwin"
    modifiers: list[str] = []
    remainder = keys
    while True:
        prefix, sep, rest = remainder.partition("+")
        if not sep or prefix not in _MODIFIER_TOKENS:
            break
        modifiers.append(prefix)
        remainder = rest
    tokens = (*modifiers, remainder)
    if not native:
        return tokens
    return tuple(_NATIVE_KEYCAPS.get(token, token) for token in tokens)


def _is_reserved_pick_chord(normalized: str) -> bool:
    """True for a Ctrl/⌘+digit combo (portable text always spells the
    platform modifier ``"Ctrl+"``) -- reserved for chorded picking
    (SCHEMA § Plotter), never bindable as a macro."""
    if "Ctrl+" not in normalized:
        return False
    tail = normalized.rsplit("+", 1)[-1]
    return tail.isdigit()


#: The bare digits a viewport reserves for saved camera view recall
#: (``views/view_recall.py``).
_RECALL_DIGITS = frozenset("123456789")


def reserved_macro_keys(text: str) -> str | None:
    """Why ``text`` cannot be bound as a macro combo, or ``None`` when
    it is fine.

    Refuses (in order): an empty/blank combo; one already owned by
    :data:`~.keymap.KEYMAP` (a window shortcut); a Ctrl/⌘+digit
    (chorded picking); a bare ``1``-``9`` (saved camera view recall);
    one the pyvista/VTK plotter itself already
    answers to (:data:`~.keymap.PLOTTER_BINDINGS`) -- this covers a
    bare ``Wheel Up``/``Wheel Down`` too (an unmodified wheel notch
    always zooms), so a wheel macro needs a modifier.
    """
    if not text or not text.strip():
        return "a key combo is required"
    normalized = normalize_keys(text)
    if not normalized:
        return "a key combo is required"
    command = keymap.bound_command(normalized)
    if command is not None:
        _category, label = keymap.COMMAND_LABELS.get(command, ("", command))
        return f"{normalized} is the {label} shortcut"
    if _is_reserved_pick_chord(normalized):
        return "⌘+digits are reserved for chorded picking"
    if normalized in _RECALL_DIGITS:
        return f"{normalized} is reserved: 1-9 recall saved camera views"
    for keys, description in keymap.PLOTTER_BINDINGS:
        if keys == normalized:
            return f"{normalized} is a built-in viewport binding ({description})"
    return None


def macro_problem(macro: Macro) -> str | None:
    """The same refusal :func:`reserved_macro_keys` would have given
    ``macro.keys`` at builder time, or ``None`` when it is fine.

    Base never refuses a stored macro's ``keys`` on this basis (it
    treats the string as opaque), so a session-loaded record can carry
    a now-reserved combo -- the Macro editor's list marks such a row
    ``" (reserved)"`` rather than silently dropping it; the firing
    controller never sees it anyway (the key filter only forwards
    gestures whose normalized text matches a macro, and a reserved
    combo's own window shortcut / plotter binding wins first).
    """
    return reserved_macro_keys(macro.keys)


class MacroKeyFilter(QObject):
    """The ``QApplication``-level filter that turns a live key/wheel
    gesture into a :meth:`~_pva.controllers.macros.MacroController.
    fire` call.

    Installed once (:class:`~.macro_ui.MacrosMenu.for_window`), it acts
    only while ``is_active()`` is true (Macro Mode is on) *and*
    ``owns_widget(watched)`` is true (the event's target widget is, or
    is inside, a 3D viewport, main or docked --
    ``ViewportController.owns_widget``) -- everywhere else, and every
    event this filter does not recognize as a bound macro, passes
    through untouched.

    Parameters
    ----------
    fire : callable
        ``fire(keys, auto_repeat) -> bool`` -- the controller's firing
        entry point (wired ``MacroController.fire``); its own return
        value is ignored here (this filter's ``True``/``False`` is
        about event consumption, not whether anything was written).
    is_active : callable
        ``() -> bool`` -- Macro Mode's live state.
    owns_widget : callable
        ``(QObject) -> bool`` -- true when the watched object is, or is
        a descendant of, a live 3D viewport.
    has_macro : callable
        ``(keys) -> bool`` -- whether a macro is bound to a normalized
        gesture, without firing it (the ``ShortcutOverride``/
        ``KeyRelease`` branches need to know this without writing
        anything).
    """

    def __init__(
        self,
        fire: Callable[[str, bool], bool],
        is_active: Callable[[], bool],
        owns_widget: Callable[[QObject], bool],
        has_macro: Callable[[str], bool],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._fire = fire
        self._is_active = is_active
        self._owns_widget = owns_widget
        self._has_macro = has_macro

    #: The only event types a macro can consume; everything else is
    #: passed through before the (parent-chain) ownership walk runs.
    _HANDLED: ClassVar[frozenset[QEvent.Type]] = frozenset(
        {
            QEvent.Type.Wheel,
            QEvent.Type.ShortcutOverride,
            QEvent.Type.KeyPress,
            QEvent.Type.KeyRelease,
        }
    )

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        etype = event.type()
        if etype not in self._HANDLED:
            return False
        if not (self._is_active() and self._owns_widget(watched)):
            return False
        if etype == QEvent.Type.Wheel:
            text = wheel_text(
                event.modifiers(), event.angleDelta().y(), event.pixelDelta().y()
            )
            if text is not None and self._has_macro(text):
                self._fire(text, False)
                return True
            return False
        if etype == QEvent.Type.ShortcutOverride:
            text = sequence_text(event.key(), event.modifiers())
            if text is not None and self._has_macro(text):
                event.accept()
                return True
            return False
        if etype == QEvent.Type.KeyPress:
            text = sequence_text(event.key(), event.modifiers())
            if text is not None and self._has_macro(text):
                self._fire(text, event.isAutoRepeat())
                return True
            return False
        if etype == QEvent.Type.KeyRelease:
            text = sequence_text(event.key(), event.modifiers())
            return text is not None and self._has_macro(text)
        return False

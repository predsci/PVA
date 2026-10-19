"""Macros: session-scoped key/wheel gestures over node parameters
(SCHEMA, "Macros").

A :class:`Macro` binds one gesture (``keys`` -- a portable
``QKeySequence`` string, or a wheel token, see
``views/macro_keys.py``) to one :class:`~.params.ParamKind`-appropriate
:data:`MacroAction` on one node's declared parameter.  This module is
the pure, Qt-free half: the action vocabulary per kind
(:data:`ACTIONS_BY_KIND` / :func:`actions_for_kind`), construction-time
validation (:func:`validate_macro`), the value math a firing performs
(:func:`apply_macro` -- reads :attr:`~.params.Parameter.effective`,
never writes), and a pure one-line summary composed from
:func:`target_label` + :func:`action_text` (:func:`describe_macro` --
kept for tests/logs; the Macro editor itself renders cards from the
two composed pieces directly, not this string).  Storage, id
bookkeeping, and cascade-on-remove live on :class:`~.graph.Graph`; the
Qt key/wheel plumbing and the firing controller are the view/controller
layers' (``views/macro_keys.py``, ``controllers/macros.py``).

``keys`` is treated as an opaque, non-empty, unique string here --
reserved-binding refusal (window shortcuts, the pyvista/VTK plotter's
own bindings) is a view-layer concern (``views/keymap.py``'s
``PLOTTER_BINDINGS``, ``views/macro_keys.py``'s
``reserved_macro_keys``/``macro_problem``), so a session-loaded macro
whose keys happen to collide with one of those is still a perfectly
valid record here.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal

from .errors import ValidationError
from .nodes.abc import Node
from .params import Parameter, ParamKind

__all__ = [
    "Macro",
    "MacroAction",
    "ACTIONS_BY_KIND",
    "AMOUNT_ACTIONS",
    "REPEATABLE_ACTIONS",
    "actions_for_kind",
    "needs_amount",
    "needs_component",
    "default_amount",
    "validate_macro",
    "apply_macro",
    "target_label",
    "action_text",
    "describe_macro",
]

#: One macro's action -- what it does to the target parameter.
MacroAction = Literal[
    "increment",
    "decrement",
    "toggle",
    "on",
    "off",
    "next",
    "previous",
    "trigger",
    "shift_up",
    "shift_down",
    "widen",
    "narrow",
]

#: The legal actions per :class:`~.params.ParamKind` -- a kind absent
#: here (or mapped to ``()``) has no macro actions (STR / PATH / COLOR
#: / MULTICHOICE).
ACTIONS_BY_KIND: dict[ParamKind, tuple[MacroAction, ...]] = {
    ParamKind.INT: ("increment", "decrement"),
    ParamKind.FLOAT: ("increment", "decrement"),
    ParamKind.NUMCHOICE: ("increment", "decrement", "next", "previous"),
    ParamKind.BOOL: ("toggle", "on", "off"),
    ParamKind.CHOICE: ("next", "previous"),
    ParamKind.BUTTON: ("trigger",),
    ParamKind.RANGE: ("shift_up", "shift_down", "widen", "narrow"),
    ParamKind.INTRANGE: ("shift_up", "shift_down", "widen", "narrow"),
    ParamKind.VECTOR: ("increment", "decrement"),
    ParamKind.INTVECTOR: ("increment", "decrement"),
    ParamKind.DATETIME: ("increment", "decrement"),
}

#: The five numeric action *categories* that carry an ``amount``
#: (increment/decrement, shift, widen, narrow) -- as concrete
#: :data:`MacroAction` members, ``shift_up``/``shift_down`` are both
#: members (one category, two directions), so this set has six
#: entries.  Also the set of actions key auto-repeat is honored for
#: (:data:`REPEATABLE_ACTIONS`, an alias -- toggle/on/off/next/
#: previous/trigger fire once per physical press instead).
AMOUNT_ACTIONS: frozenset[MacroAction] = frozenset(
    {"increment", "decrement", "shift_up", "shift_down", "widen", "narrow"}
)
REPEATABLE_ACTIONS: frozenset[MacroAction] = AMOUNT_ACTIONS


def actions_for_kind(kind: ParamKind) -> tuple[MacroAction, ...]:
    """The legal :data:`MacroAction`\\ s for a parameter of this kind
    (``()`` when the kind has none)."""
    return ACTIONS_BY_KIND.get(kind, ())


def needs_amount(action: MacroAction) -> bool:
    """True when ``action`` requires an ``amount`` (:data:`AMOUNT_ACTIONS`)."""
    return action in AMOUNT_ACTIONS


def needs_component(kind: ParamKind) -> bool:
    """True when a macro targeting this kind requires a ``component``
    (VECTOR / INTVECTOR only)."""
    return kind in (ParamKind.VECTOR, ParamKind.INTVECTOR)


def default_amount(param: Parameter) -> float:
    """The builder's pre-filled amount for ``param``: its own
    :attr:`~.params.Parameter.step` when set, else ``1`` for INT /
    INTRANGE / INTVECTOR, ``3600.0`` (seconds -- one hour) for DATETIME, else
    ``0.1``."""
    if param.step is not None:
        return float(param.step)
    if param.kind in (ParamKind.INT, ParamKind.INTRANGE, ParamKind.INTVECTOR):
        return 1.0
    if param.kind is ParamKind.DATETIME:
        return 3600.0
    return 0.1


# ---------------------------------------------------------------------------
# Construction-time validation
# ---------------------------------------------------------------------------


def validate_macro(
    node: Node,
    *,
    param: str,
    action: MacroAction,
    amount: float | None,
    component: int | None,
) -> None:
    """Validate a macro's target before it is stored (:meth:`~.graph.
    Graph.add_macro` / :meth:`~.graph.Graph.update_macro`).

    Raises
    ------
    ValidationError
        ``param`` does not exist on ``node`` or is not a declared
        parameter; ``action`` is not legal for the parameter's kind;
        ``amount`` is missing where required (or given where not), or
        not integral for an INT/INTRANGE target; ``component`` is
        missing, given where not needed, or out of range for a VECTOR
        target.
    """
    if param not in node.params:
        raise ValidationError(f"macro: node {node.id} has no parameter {param!r}")
    target = node.params[param]
    if target not in node.params.declared:
        raise ValidationError(
            f"macro: parameter {param!r} is not a declared parameter"
        )
    allowed = actions_for_kind(target.kind)
    if action not in allowed:
        raise ValidationError(
            f"macro: parameter {param!r} ({target.kind.name}) has no {action!r} action"
        )
    if needs_amount(action):
        if amount is None:
            raise ValidationError(
                f"macro: parameter {param!r}: {action} needs an amount"
            )
        if target.kind in (
            ParamKind.INT,
            ParamKind.INTRANGE,
            ParamKind.INTVECTOR,
        ) and float(amount) != int(amount):
            raise ValidationError(
                f"macro: parameter {param!r}: amount must be an integer"
            )
    elif amount is not None:
        raise ValidationError(f"macro: parameter {param!r}: {action} takes no amount")
    if needs_component(target.kind):
        if component is None:
            raise ValidationError(
                f"macro: parameter {param!r}: a {target.kind.name} macro needs a component"
            )
        assert target.length is not None
        if not (0 <= component < target.length):
            raise ValidationError(
                f"macro: parameter {param!r}: component {component} out of "
                f"range [0, {target.length})"
            )
    elif component is not None:
        raise ValidationError(
            f"macro: parameter {param!r}: {action} takes no component"
        )


# ---------------------------------------------------------------------------
# The firing math (pure -- never writes)
# ---------------------------------------------------------------------------


def _clamp(
    value: float, minimum: float | None, maximum: float | None
) -> float:
    if minimum is not None and value < minimum:
        value = minimum
    if maximum is not None and value > maximum:
        value = maximum
    return value


def _shift_clamped(
    lo: float, hi: float, minimum: float | None, maximum: float | None
) -> tuple[float, float]:
    """Shift ``(lo, hi)`` back inside ``[minimum, maximum]`` without
    changing its width -- a lo underflow shifts both ends up, a hi
    overflow (checked after) shifts both back down."""
    if minimum is not None and lo < minimum:
        delta = minimum - lo
        lo, hi = lo + delta, hi + delta
    if maximum is not None and hi > maximum:
        delta = maximum - hi
        lo, hi = lo + delta, hi + delta
    return lo, hi


def _numeric_step(param: Parameter, amount: float | None, action: MacroAction) -> Any:
    current = param.effective
    if current is None:
        raise ValidationError(
            f"macro: parameter {param.name!r} has no value to step from"
        )
    assert amount is not None
    delta = amount if action == "increment" else -amount
    new = _clamp(current + delta, param.minimum, param.maximum)
    if param.kind is ParamKind.INT:
        new = int(round(new))
    return new


def _cycle_choice(param: Parameter, action: MacroAction) -> Any:
    choices = param.choices or []
    if not choices:
        raise ValidationError(f"macro: parameter {param.name!r} has no choices")
    current = param.effective
    if current in choices:
        idx = choices.index(current)
        step = 1 if action == "next" else -1
        return choices[(idx + step) % len(choices)]
    return choices[0] if action == "next" else choices[-1]


def _numchoice_step(param: Parameter, macro: Macro) -> Any:
    if macro.action in ("next", "previous"):
        return _cycle_choice(param, macro.action)
    current = param.effective
    if isinstance(current, str):
        raise ValidationError(
            f"macro: parameter {param.name!r} is set to a choice, not a number"
        )
    return _numeric_step(param, macro.amount, macro.action)


def _bool_step(param: Parameter, action: MacroAction) -> bool:
    if action == "toggle":
        return not bool(param.effective)
    return action == "on"


def _range_step(param: Parameter, macro: Macro) -> tuple[float, float]:
    action = macro.action
    amount = macro.amount
    assert amount is not None
    lo, hi = param.effective
    if action in ("shift_up", "shift_down"):
        if param.symmetric:
            raise ValidationError(
                f"macro: parameter {param.name!r}: symmetric range cannot shift"
            )
        delta = amount if action == "shift_up" else -amount
        new_lo, new_hi = _shift_clamped(
            lo + delta, hi + delta, param.minimum, param.maximum
        )
    else:  # widen / narrow
        if param.lock:
            raise ValidationError(
                f"macro: parameter {param.name!r}: locked range keeps its width"
            )
        if param.symmetric:
            # base's symmetric coercion (Parameter.set) mirrors the
            # high endpoint from the low one -- only lo needs stepping.
            sign = 1 if action == "widen" else -1
            new_lo, new_hi = lo - sign * amount, hi
        elif action == "widen":
            # Each end clamps independently to the param's own bounds
            # (mirroring shift's clamp) -- holding widen at the bounds
            # stops silently instead of erroring on every auto-repeat
            # tick.
            new_lo = lo - amount
            new_hi = hi + amount
            if param.minimum is not None and new_lo < param.minimum:
                new_lo = param.minimum
            if param.maximum is not None and new_hi > param.maximum:
                new_hi = param.maximum
        else:  # narrow
            new_lo, new_hi = lo + amount, hi - amount
            if new_lo > new_hi:
                raise ValidationError(
                    f"macro: parameter {param.name!r}: narrow would cross (lo > hi)"
                )
    if param.kind is ParamKind.INTRANGE:
        new_lo, new_hi = int(round(new_lo)), int(round(new_hi))
    return (new_lo, new_hi)


def _datetime_step(param: Parameter, amount: float | None, action: MacroAction) -> str:
    """DATETIME increment/decrement: shift the ISO value by ``amount``
    seconds, then clamp back into ``[minimum, maximum]`` (string
    clamp -- ISO lexicographic order equals chronological order,
    :meth:`Parameter._check_bounds`)."""
    current = param.effective
    if current is None:
        raise ValidationError(
            f"macro: parameter {param.name!r} has no value to step from"
        )
    assert amount is not None
    dt = datetime.fromisoformat(current)
    delta = timedelta(seconds=amount if action == "increment" else -amount)
    iso = (dt + delta).isoformat(timespec="seconds")
    if param.minimum is not None and iso < param.minimum:
        iso = param.minimum
    if param.maximum is not None and iso > param.maximum:
        iso = param.maximum
    return iso


def _vector_step(param: Parameter, macro: Macro) -> tuple[float, ...]:
    amount = macro.amount
    component = macro.component
    assert amount is not None and component is not None
    values = list(param.effective)
    delta = amount if macro.action == "increment" else -amount
    stepped = _clamp(values[component] + delta, param.minimum, param.maximum)
    values[component] = (
        int(round(stepped)) if param.kind is ParamKind.INTVECTOR else stepped
    )
    return tuple(values)


def apply_macro(param: Parameter, macro: Macro) -> Any:
    """The value ``macro``'s action produces from ``param.effective`` --
    pure value math, clamped to ``param``'s bounds where relevant;
    never writes to ``param`` (the caller, :class:`~_pva.controllers.
    macros.MacroController`, does that under the usual error
    boundary).

    Raises
    ------
    ValidationError
        The current value cannot support the action (a blank numeric
        parameter with no derived default, a NUMCHOICE currently set
        to a choice string on increment/decrement, an empty CHOICE
        domain, a symmetric range asked to shift, a locked range asked
        to widen/narrow, a narrow that would cross ``lo > hi``), or the
        parameter's kind has no macro actions at all (BUTTON: routed
        through ``request_action`` by the controller instead, never
        through here).
    """
    kind = param.kind
    action = macro.action
    if kind in (ParamKind.INT, ParamKind.FLOAT):
        return _numeric_step(param, macro.amount, action)
    if kind is ParamKind.NUMCHOICE:
        return _numchoice_step(param, macro)
    if kind is ParamKind.BOOL:
        return _bool_step(param, action)
    if kind is ParamKind.CHOICE:
        return _cycle_choice(param, action)
    if kind in (ParamKind.RANGE, ParamKind.INTRANGE):
        return _range_step(param, macro)
    if kind in (ParamKind.VECTOR, ParamKind.INTVECTOR):
        return _vector_step(param, macro)
    if kind is ParamKind.DATETIME:
        return _datetime_step(param, macro.amount, action)
    raise ValidationError(f"macro: {kind.name} parameters have no macro actions")


# ---------------------------------------------------------------------------
# Description -- a pure composed one-line summary (tests, logs; the
# Macro editor itself renders cards from target_label/action_text
# directly, not this string)
# ---------------------------------------------------------------------------

#: Action -> display verb for the actions that never carry an amount.
_ACTION_TEXT: dict[MacroAction, str] = {
    "toggle": "toggle",
    "on": "on",
    "off": "off",
    "next": "next",
    "previous": "previous",
    "trigger": "trigger",
}

#: Action -> display verb for the amount-carrying actions
#: (:data:`AMOUNT_ACTIONS`), rendered as ``"<verb> by <amount>"``.
_AMOUNT_VERB: dict[MacroAction, str] = {
    "increment": "increment",
    "decrement": "decrement",
    "shift_up": "shift up",
    "shift_down": "shift down",
    "widen": "widen",
    "narrow": "narrow",
}


def target_label(macro: Macro, node: Node) -> str:
    """``macro``'s target parameter label, its VECTOR component's own
    label (or plain index) appended in brackets when the macro carries
    one -- falls back to the raw ``macro.param`` name when ``node`` no
    longer declares that parameter (a stale/loaded record)."""
    label = macro.param
    if macro.param in node.params:
        param = node.params[macro.param]
        label = param.label
        if macro.component is not None:
            if param.component_labels is not None:
                label = f"{label}[{param.component_labels[macro.component]}]"
            else:
                label = f"{label}[{macro.component}]"
    return label


def action_text(macro: Macro) -> str:
    """``macro``'s action as display text, e.g. ``"increment by 0.1"``
    / ``"toggle"``."""
    if macro.action in _ACTION_TEXT:
        return _ACTION_TEXT[macro.action]
    return f"{_AMOUNT_VERB[macro.action]} by {macro.amount}"


def describe_macro(macro: Macro, node: Node) -> str:
    """One composed summary line, e.g. ``"Shift+Up → Plot 3 · Opacity:
    increment by 0.1"`` / ``"… · Solid: toggle"`` / ``"… ·
    Direction[y]: decrement by 0.5"`` -- composes :func:`target_label`
    and :func:`action_text` around ``node.title``.  Retained for tests
    and log lines; the Macro editor renders its cards straight from
    :func:`target_label`/:func:`action_text` (``views/macro_ui.py``'s
    ``MacroCard``), not this string."""
    return f"{macro.keys} → {node.title} · {target_label(macro, node)}: {action_text(macro)}"


# ---------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Macro:
    """One session-scoped macro: a gesture bound to one action on one
    node's parameter.

    Parameters
    ----------
    id : int
        The macro's id, unique within its owning :class:`~.graph.Graph`
        (a separate id space from node/group/note ids).
    node_id : int
        The target node's id.
    param : str
        The target parameter's name (a declared parameter of
        ``node_id``).
    action : MacroAction
        What the macro does -- legal actions depend on the target
        parameter's kind (:func:`actions_for_kind`).
    keys : str
        The bound gesture: a portable ``QKeySequence`` string (e.g.
        ``"Shift+Up"``), or a wheel token (``views/macro_keys.py``'s
        ``WHEEL_UP``/``WHEEL_DOWN``, optionally modifier-prefixed the
        same way).  Base treats this as an opaque, non-empty, unique
        string -- reserved-binding refusal is a view-layer concern.
    amount : float or None, optional
        Required iff :func:`needs_amount` (``action``); an INT/INTRANGE
        target's amount must be integral (:func:`validate_macro`).
    component : int or None, optional
        Required iff :func:`needs_component` (the target's kind) --
        VECTOR only, ``0 <= component < length``.
    """

    id: int
    node_id: int
    param: str
    action: MacroAction
    keys: str
    amount: float | None = None
    component: int | None = None

"""Typed parameters and the two-layer parameter dictionary.

Every node -- and every materialization routine -- declares its editable
state as an ordered list of typed :class:`Parameter` objects held in a
:class:`ParameterSet` (SCHEMA § Parameter dictionaries).  The "dictionary"
handed to an engine call is the ``{name: value}`` projection of that list,
produced by :meth:`ParameterSet.forwarded`; :meth:`ParameterSet.freeze`
converts that projection to the plain-data subset used by session files.

The set has two layers:

1. **declared** -- curated, hand-specified parameters: always shown, always
   forwarded (when enabled and non-blank).
2. **passthrough** -- an open-ended engine dictionary seeded from the
   engine's own defaults (:meth:`ParameterSet.seed_passthrough`), each
   entry's kind inferred from its default's type.  Only entries the user
   has changed are forwarded (sparse override), so upgrading the engine
   never silently pins stale defaults.

This module is Qt-free; the single change hook
(:meth:`ParameterSet.on_change`) is a plain callable, later wired to the
dirty walk.
"""

from __future__ import annotations

import datetime
import enum
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any

import astropy.units as u
import numpy as np

from ..utils.parse import parse_numbers
from ..utils.typing import PlainData
from .errors import ValidationError
from .opacity_functions import CUSTOM_PREFIX
from .patterns import validate_pattern

__all__ = [
    "FRAME_FAMILIES",
    "VECTOR_FRAMES",
    "ParamKind",
    "PORTABLE_KINDS",
    "Parameter",
    "ParameterSet",
    "normalize_color",
]

#: The unit family of each component of a framed position VECTOR, per
#: frame: radius / distance components are lengths, the rest angles.
FRAME_FAMILIES: dict[str, tuple[str, str, str]] = {
    "rtp": ("length", "angle", "angle"),
    "xyz": ("length", "length", "length"),
    "latlon": ("length", "angle", "angle"),
}

#: The frames a framed VECTOR can be displayed in (``rtp`` is the
#: stored native frame and the default).
VECTOR_FRAMES: tuple[str, ...] = tuple(FRAME_FAMILIES)


class ParamKind(enum.Enum):
    """The editor kind of a :class:`Parameter` (SCHEMA § Parameter
    dictionaries)."""

    INT = "int"
    FLOAT = "float"
    BOOL = "bool"
    STR = "str"
    PATH = "path"
    CHOICE = "choice"
    MULTICHOICE = "multichoice"
    RANGE = "range"
    INTRANGE = "intrange"
    VECTOR = "vector"
    INTVECTOR = "intvector"
    BUTTON = "button"
    #: A solid color: a normalized ``"#rrggbb"`` string, or ``None`` /
    #: ``""`` (blank -- like STR/PATH).  See :func:`normalize_color`.
    COLOR = "color"
    #: A float within ``[minimum, maximum]`` *or* one of ``choices``
    #: (a str) -- e.g. Plot's ``opacity`` (a number or a pyvista
    #: opacity-transfer-function name).  ``choices`` is optional
    #: (``None`` means numbers only).
    NUMCHOICE = "numchoice"
    #: A naive-UTC ISO-8601 datetime string (SCHEMA, "UTC everywhere");
    #: blank is ``""``.  Bounds (``minimum``/``maximum``) are ISO
    #: strings too -- lexicographic order equals chronological order.
    DATETIME = "datetime"
    #: A folder path (a bare STR/PATH rule -- see :meth:`Parameter.
    #: _validate`); blank is ``""``.
    DIRECTORY = "directory"
    #: A directory-set filename pattern (:mod:`~_pva.base.patterns`);
    #: blank is ``""``.
    PATTERN = "pattern"
    #: An ordered tuple of non-empty strings (Add/Remove editor,
    #: ``views/editors.py``); blank is ``()``.
    STRLIST = "strlist"
    #: A matplotlib colormap name -- a member of
    #: :func:`~_pva.base.colormaps.colormap_names` or its legacy
    #: ``_r``-suffixed twin (the domain-widening CHOICE session loading
    #: used to admit); blank is ``None``, like CHOICE.  Picked by
    #: ``views/editors.py``'s ``QColormapComboBox`` editor (gradient
    #: swatches, type-to-filter) beside an "Edit..." button that opens
    #: the custom-colormap editor; a custom map is stored as ``@name``.
    COLORMAP = "colormap"
    #: An ordered tuple of per-quantity mappings -- one card per
    #: directory-set quantity (SCHEMA, "directory sets", Stage
    #: "Directory-set Quantities cards"): each entry is a plain dict
    #: ``{"name": str, <field>: str, ...}``, the fields declared on
    #: this parameter's own :attr:`Parameter.fields` (required for this
    #: kind -- CHOICE/STR template Parameters, one per editable
    #: overload).  Entry names are **not** checked against ``choices``
    #: (the scanned quantity names) -- only a field's own value is
    #: validated against its field template; a stale/typo'd name
    #: survives to fail at evaluate (never silently
    #: prune a user's card).  Blank is ``()``.  Picked by
    #: ``views/quantities_editor.py``'s checkable-combo + card editor.
    QUANTITIES = "quantities"


#: Kinds whose value is numeric and may carry a unit.
_NUMERIC_KINDS = frozenset(
    {ParamKind.INT, ParamKind.FLOAT, ParamKind.RANGE, ParamKind.INTRANGE}
)

#: Kinds eligible for an auto-generated drive **catalog** port
#: (``Node._param_ports``, SCHEMA § parameter ports): every numeric or
#: numeric-array kind, plus DATETIME (driven by a ``primitive(time)``
#: handle).  Catalog-eligible only -- the port itself is
#: opt-in (``Node.expose_port``) and never automatically
#: present in ``Node.inputs``.  A :class:`Parameter` with ``port=True``
#: on any other kind raises ``ValidationError``.
PORTABLE_KINDS = frozenset(
    {
        ParamKind.INT,
        ParamKind.FLOAT,
        ParamKind.RANGE,
        ParamKind.INTRANGE,
        ParamKind.VECTOR,
        ParamKind.INTVECTOR,
        ParamKind.DATETIME,
    }
)

#: Sentinel distinguishing "not wired" from any legal wired value
#: (``None`` included -- a wired value is never blank).
_UNWIRED: Any = object()

#: Kinds a width lock applies to (:meth:`Parameter.set_lock`).
_RANGE_KINDS = frozenset({ParamKind.RANGE, ParamKind.INTRANGE})

#: Kinds holding a fixed-length tuple of components.
_VECTOR_KINDS = frozenset({ParamKind.VECTOR, ParamKind.INTVECTOR})

#: Scalar types accepted as integers (bool excluded explicitly).
_INT_TYPES = (int, np.integer)
#: Scalar types accepted as reals (bool excluded explicitly).
_REAL_TYPES = (int, float, np.integer, np.floating)


def _as_python_number(value: Any) -> int | float:
    """Convert a python/numpy scalar to a plain ``int`` or ``float``.

    Integer types stay integers and floating types stay floats -- no
    implicit downcasts.
    """
    if isinstance(value, _INT_TYPES):
        return int(value)
    return float(value)


def _as_pair(value: Any, elem_types: tuple[type, ...]) -> tuple[Any, Any] | None:
    """Return ``value`` as a 2-tuple when it is a well-formed pair whose
    elements are instances of ``elem_types`` (``bool`` always
    rejected); ``None`` otherwise.

    Shared shape/element-type predicate for RANGE/INTRANGE validation
    (:meth:`Parameter._validate_pair`) and the lock-width coercion
    (:meth:`Parameter._lock_coerced`, deliberately lenient: a malformed
    value returns ``None`` so the caller falls through to its own
    precise error).
    """
    if isinstance(value, str) or not isinstance(value, Sequence):
        return None
    pair = tuple(value)
    if len(pair) != 2:
        return None
    for item in pair:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, elem_types):
            return None
    return pair


class Parameter:
    """One typed, mutable parameter entry.

    Parameters
    ----------
    name : str
        The kwarg name, forwarded verbatim to the engine call.
    kind : ParamKind
        The editor kind; shapes and validates ``value``.
    value : object, optional
        Initial value, kind-shaped: RANGE is an inclusive ``(lo, hi)``
        pair, MULTICHOICE a set over ``choices``, BUTTON holds no value.
        ``None`` means blank ("leave the engine default").
    choices : sequence, optional
        Legal values for CHOICE / MULTICHOICE (required for those kinds).
    choice_labels : mapping, optional
        CHOICE only: display text per choice (value -> text).  The
        stored value stays the raw choice; a choice without an entry
        displays ``str(choice)``.  Every key must be one of ``choices``.
    editor : str, optional
        Names a specialized editor the parameter form offers beside the
        generic one (``"opacity_function"`` adds an "Edit..." button to a
        NUMCHOICE; every COLORMAP gets one for the custom-colormap
        editor).  Presentation only.
    minimum, maximum : int, float, or str, optional
        Inclusive bounds for numeric kinds (applied per-endpoint on
        RANGE, per-component on VECTOR); for DATETIME these are ISO
        strings (lexicographic order equals chronological order, so
        the same ``<``/``>`` comparisons in :meth:`_check_bounds` apply
        unchanged).
    fields : sequence of Parameter, optional
        QUANTITIES only (required for it, an empty tuple included -- a
        bare name-only entry): the per-entry editable field templates
        (CHOICE or STR Parameters; none named ``"name"``, names unique)
        -- see :attr:`ParamKind.QUANTITIES`.
    length : int, optional
        VECTOR only (required for it): the fixed component count.
    component_labels : sequence of str, optional
        VECTOR only: one short label per component (must match
        ``length`` when given) -- e.g. ``("r", "θ", "φ")``.
    component_units : sequence of str, optional
        VECTOR only: one display-unit suffix per component (must match
        ``length`` when given), or ``None`` entries for an unlabeled
        component -- display only, unlike a numeric parameter's
        ``unit`` (VECTOR carries no Quantity conversion; the forwarded
        value is the plain tuple).
    framed : bool, optional
        VECTOR only: a position (r, θ, φ) row whose *display* frame
        (``rtp`` / ``xyz`` / ``latlon``, :data:`FRAME_FAMILIES`) and
        per-component display units are switchable
        (:meth:`set_frame`, :meth:`set_display_units`).  Requires
        ``length == 3`` and a non-``None`` ``component_units`` entry per
        component; the stored value and the forwarded tuple always stay
        native ``(R_sun, rad, rad)``.
    step : int or float, optional
        Editor step hint; enforced by the widget, not by :meth:`set`.
    label : str, optional
        Display name; defaults to the title-cased ``name``.
    unit : str, optional
        Current unit string for a numeric or RANGE parameter; the
        forwarded value is then an :class:`astropy.units.Quantity` in this
        unit.  Defaults to the first entry of ``unit_choices`` when those
        are given.
    unit_choices : sequence of str, optional
        The unit CHOICE attached to a numeric or RANGE parameter.
    doc : str, optional
        One-sentence description of the parameter, shown in the node
        reference.  Not saved with a session.  Default ``""``.
    enabled : bool, optional
        Disabled parameters (port shadowing) are excluded from
        forwarding.  Default True.
    pickable : bool, optional
        True marks the parameter as a pick-from-plotter (``uinput``)
        target: the parameter form offers a pick affordance that arms
        the viewport, and the picked (r, t, p) triple is written here
        (an ``"r,t,p"`` string for STR, a plain ``(r, t, p)`` tuple
        otherwise).
        Default False.
    lock : bool, optional
        RANGE / INTRANGE only (``ValidationError`` otherwise): while
        locked, an incoming ``(lo, hi)`` pair whose width differs from
        the current :attr:`effective` width is coerced to
        ``(lo, lo + width)`` (see :meth:`set`).  Default False.
    symmetric : bool, optional
        RANGE / INTRANGE only (``ValidationError`` otherwise): while
        on, an incoming non-blank value is coerced to ``(-|lo|, |lo|)``
        (see :meth:`set`) -- mutually exclusive with ``lock``
        (``ValidationError`` if both are True).  Default False.
    port : bool or None, optional
        Auto drive-**catalog**-port eligibility (``Node._param_ports``,
        SCHEMA § parameter ports).  ``None`` (the default)
        means "auto": a catalog port candidate is generated when this
        parameter's kind is in :data:`PORTABLE_KINDS` and nothing else
        suppresses it (an explicit same-name port, an opt-out
        elsewhere) -- the port stays opt-in, added to ``Node.inputs``
        only via ``Node.expose_port``, never automatically.  ``False``
        opts this parameter out unconditionally -- it never enters the
        catalog at all.  ``True`` forces eligibility and raises
        ``ValidationError`` when ``kind`` is not in :data:`PORTABLE_KINDS`.

    Notes
    -----
    :attr:`derived` -- a kind-shaped presentation default, or None --
    is never passed to the constructor; it is set only through
    :meth:`set_derived` (SCHEMA, derived defaults) and never appears in
    :meth:`ParameterSet.freeze`.

    :attr:`default` is the validated constructor value, captured once
    and never mutated afterward (not touched by :meth:`set` or
    :meth:`set_derived`) -- it is :meth:`ParameterSet.freeze`'s
    reference for whether a blank value is "still the constructor
    default" (omitted) or "a user-blanked, otherwise-non-blank
    default" (saved as an explicit ``null``).
    """

    __slots__ = (
        "name",
        "kind",
        "_value",
        "_wired",
        "port",
        "default",
        "choices",
        "choice_labels",
        "editor",
        "minimum",
        "maximum",
        "step",
        "label",
        "unit",
        "unit_choices",
        "doc",
        "enabled",
        "pickable",
        "lock",
        "symmetric",
        "derived",
        "length",
        "component_labels",
        "component_units",
        "framed",
        "frame",
        "display_units",
        "fields",
        "_notify",
    )

    def __init__(
        self,
        name: str,
        kind: ParamKind,
        value: Any = None,
        *,
        choices: Sequence[Any] | None = None,
        choice_labels: Mapping[Any, str] | None = None,
        editor: str | None = None,
        minimum: int | float | str | None = None,
        maximum: int | float | str | None = None,
        step: int | float | None = None,
        label: str | None = None,
        unit: str | None = None,
        unit_choices: Sequence[str] | None = None,
        doc: str = "",
        enabled: bool = True,
        pickable: bool = False,
        lock: bool = False,
        symmetric: bool = False,
        length: int | None = None,
        component_labels: Sequence[str] | None = None,
        component_units: Sequence[str | None] | None = None,
        framed: bool = False,
        port: bool | None = None,
        fields: Sequence[Parameter] | None = None,
    ) -> None:
        self.name = name
        self.kind = kind
        self.pickable = bool(pickable)
        self.choices = list(choices) if choices is not None else None
        self.choice_labels = (
            dict(choice_labels) if choice_labels is not None else None
        )
        self.editor = editor
        self.minimum = minimum
        self.maximum = maximum
        self.step = step
        self.label = label if label is not None else name.replace("_", " ").title()
        self.unit_choices = list(unit_choices) if unit_choices is not None else None
        self.doc = doc
        self.enabled = enabled
        self._value: Any = None
        self._wired: Any = _UNWIRED
        self.default: Any = None
        self.derived: Any = None
        self._notify: Callable[[Parameter], None] | None = None
        if port is True and kind not in PORTABLE_KINDS:
            raise ValidationError(
                f"parameter {name!r}: port=True requires a portable kind "
                f"({sorted(k.name for k in PORTABLE_KINDS)}); {kind.name} given"
            )
        self.port = port
        if lock and kind not in _RANGE_KINDS:
            raise ValidationError(
                f"parameter {name!r}: lock applies only to RANGE or "
                f"INTRANGE parameters ({kind.name} given)"
            )
        self.lock = bool(lock)
        if symmetric and kind not in _RANGE_KINDS:
            raise ValidationError(
                f"parameter {name!r}: symmetric applies only to RANGE or "
                f"INTRANGE parameters ({kind.name} given)"
            )
        if lock and symmetric:
            raise ValidationError(
                f"parameter {name!r}: lock and symmetric are mutually exclusive"
            )
        self.symmetric = bool(symmetric)

        if kind in (ParamKind.CHOICE, ParamKind.MULTICHOICE) and not self.choices:
            raise ValidationError(f"parameter {name!r}: {kind.name} requires choices")
        if self.choice_labels is not None:
            if kind is not ParamKind.CHOICE:
                raise ValidationError(
                    f"parameter {name!r}: choice_labels requires a CHOICE kind"
                )
            for key in self.choice_labels:
                if key not in self.choices:  # type: ignore[operator]
                    raise ValidationError(
                        f"parameter {name!r}: choice_labels key {key!r} "
                        f"not in choices {self.choices!r}"
                    )
        if kind is ParamKind.BUTTON and value is not None:
            raise ValidationError(f"parameter {name!r}: BUTTON holds no value")

        if kind in _VECTOR_KINDS:
            if length is None or length < 1:
                raise ValidationError(
                    f"parameter {name!r}: {kind.name} requires a positive length"
                )
            if component_labels is not None and len(component_labels) != length:
                raise ValidationError(
                    f"parameter {name!r}: component_labels must have length {length}"
                )
            if component_units is not None and len(component_units) != length:
                raise ValidationError(
                    f"parameter {name!r}: component_units must have length {length}"
                )
            self.length: int | None = length
            self.component_labels: tuple[str, ...] | None = (
                tuple(component_labels) if component_labels is not None else None
            )
            self.component_units: tuple[str | None, ...] | None = (
                tuple(component_units) if component_units is not None else None
            )
        else:
            if (
                length is not None
                or component_labels is not None
                or component_units is not None
            ):
                raise ValidationError(
                    f"parameter {name!r}: length/component_labels/"
                    f"component_units apply only to VECTOR/INTVECTOR parameters "
                    f"({kind.name} given)"
                )
            self.length = None
            self.component_labels = None
            self.component_units = None

        if framed:
            if kind not in _VECTOR_KINDS:
                raise ValidationError(
                    f"parameter {name!r}: framed applies only to VECTOR "
                    f"parameters ({kind.name} given)"
                )
            if (
                length != 3
                or self.component_units is None
                or any(unit is None for unit in self.component_units)
            ):
                raise ValidationError(
                    f"parameter {name!r}: framed requires length 3 and a "
                    "component unit for every component"
                )
        self.framed = bool(framed)
        self.frame: str = "rtp"
        self.display_units: tuple[str | None, ...] | None = None

        if kind is ParamKind.QUANTITIES:
            if fields is None:
                raise ValidationError(
                    f"parameter {name!r}: QUANTITIES requires fields (an "
                    "empty tuple is fine -- a bare name-only entry)"
                )
            seen_field_names: set[str] = set()
            for field in fields:
                if field.kind not in (ParamKind.CHOICE, ParamKind.STR):
                    raise ValidationError(
                        f"parameter {name!r}: field {field.name!r} must be CHOICE "
                        f"or STR ({field.kind.name} given)"
                    )
                if field.name == "name":
                    raise ValidationError(
                        f"parameter {name!r}: a field cannot be named 'name'"
                    )
                if field.name in seen_field_names:
                    raise ValidationError(
                        f"parameter {name!r}: duplicate field name {field.name!r}"
                    )
                seen_field_names.add(field.name)
            self.fields: tuple[Parameter, ...] | None = tuple(fields)
        elif fields is not None:
            raise ValidationError(
                f"parameter {name!r}: fields applies only to QUANTITIES "
                f"parameters ({kind.name} given)"
            )
        else:
            self.fields = None

        if unit is not None or unit_choices is not None:
            if kind not in _NUMERIC_KINDS:
                raise ValidationError(
                    f"parameter {name!r}: unit applies only to numeric or RANGE "
                    f"parameters ({kind.name} given)"
                )
            if unit_choices is not None and not self.unit_choices:
                raise ValidationError(
                    f"parameter {name!r}: unit_choices must be non-empty when given"
                )
            if unit is None:
                unit = self.unit_choices[0]  # type: ignore[index]
            if self.unit_choices is not None and unit not in self.unit_choices:
                raise ValidationError(
                    f"parameter {name!r}: unit {unit!r} not in unit_choices"
                )
            _parse_unit(name, unit)
        self.unit = unit

        if kind is not ParamKind.BUTTON:
            self._value = self._validate(value)
            self.default = self._value

    # -- value access ------------------------------------------------------

    @property
    def value(self) -> Any:
        """The current value; mutate through :meth:`set`.

        Returns the wired value while :attr:`is_wired` is True (SCHEMA §
        parameter ports) -- evaluation and presentation never see the
        stale ``_value`` underneath a connected drive port.  Only
        :meth:`ParameterSet.freeze` / :meth:`copy_values_from` reach past
        this and read ``_value`` directly.
        """
        if self.is_wired:
            return self._wired
        return self._value

    @property
    def effective(self) -> Any:
        """The value shown to the user: :attr:`value` when set, else
        :attr:`derived` (SCHEMA, derived defaults).

        Presentation and width-lock reference only -- evaluation always
        reads :attr:`value` (:meth:`forwarded_value`, :meth:`freeze`).
        """
        return self.derived if self.is_blank else self.value

    @property
    def is_blank(self) -> bool:
        """True when the value means "leave the engine default".

        ``None`` is blank for every kind; for STR / PATH an empty string
        is blank too.  Blank parameters are dropped from the forwarded
        dict.  Always False while :attr:`is_wired` (a connected drive
        port is never "leave the default", even before its first
        payload lands).
        """
        if self.is_wired:
            return False
        if self._value is None:
            return True
        if self.kind in (ParamKind.STRLIST, ParamKind.QUANTITIES):
            return self._value == ()
        return (
            self.kind
            in (
                ParamKind.STR,
                ParamKind.PATH,
                ParamKind.COLOR,
                ParamKind.DATETIME,
                ParamKind.DIRECTORY,
                ParamKind.PATTERN,
            )
            and self._value == ""
        )

    @property
    def is_wired(self) -> bool:
        """True while a drive port is connected and has supplied a
        value (:meth:`set_wired`)."""
        return self._wired is not _UNWIRED

    def set_wired(self, value: Any) -> None:
        """Set the wired value from a drive port's converted payload
        (``base/param_ports.py``'s ``wired_value_for``).

        Validated exactly like :meth:`set` (kind shape, bounds) but
        writes :attr:`_wired`, never :attr:`_value`, and **never** fires
        the change hook: this runs on the evaluation worker thread, one
        conversion per pass, and must not touch the GUI-thread dirty
        walk (SCHEMA, "Nothing recomputes during the dirty walk").  The
        row's on-screen refresh is a deliberate, separate GUI-thread
        step (``ParameterSetModel.refresh_wired``,
        ``GraphEditingController.on_pass_completed``).

        Raises
        ------
        ValidationError
            If ``value`` violates the kind shape or the editor
            constraints; the previous wired value (if any) is left
            untouched.
        """
        if self.kind is ParamKind.BUTTON:
            raise ValidationError(f"parameter {self.name!r}: BUTTON holds no value")
        self._wired = self._validate(value)

    def clear_wired(self) -> None:
        """Clear the wired value (drive port disconnected, its producer
        removed, or blocked upstream never having supplied one).

        Quiet, like :meth:`set_wired`: no change-hook firing.  A no-op
        when not currently wired.
        """
        self._wired = _UNWIRED

    def set(self, value: Any, *, notify: bool = True) -> None:
        """Validate and assign ``value``.

        Parameters
        ----------
        value : object
            The new value; ``None`` blanks the parameter.
        notify : bool, optional
            Fire the change hook (default True).  ``notify=False`` is
            the quiet path routine bookkeeping uses -- most notably
            ``refresh_domains``, which must never dirty the graph
            mid-pass (SCHEMA, "derived defaults"): an out-of-range
            reset there calls ``set(None, notify=False)``.

        Raises
        ------
        ValidationError
            If ``value`` violates the kind shape or the editor
            constraints; the current value is left untouched.
        """
        if self.kind is ParamKind.BUTTON:
            raise ValidationError(f"parameter {self.name!r}: BUTTON holds no value")
        if self.lock and self.kind in _RANGE_KINDS and value is not None:
            value = self._lock_coerced(value)
        if self.symmetric and self.kind in _RANGE_KINDS and value is not None:
            value = self._symmetric_coerced(value)
        self._value = self._validate(value)
        if notify and self._notify is not None:
            self._notify(self)

    def set_bounds(
        self,
        minimum: int | float | str | None,
        maximum: int | float | str | None,
    ) -> None:
        """Set :attr:`minimum` / :attr:`maximum` quietly (no change hook).

        Routine bookkeeping only -- ``refresh_domains`` re-deriving a
        numeric parameter's valid range from upstream data (SCHEMA,
        derived defaults).  Does not re-validate or clamp the current
        :attr:`value`; a caller that needs to drop an out-of-range
        value does so separately with ``set(..., notify=False)``.
        """
        self.minimum = minimum
        self.maximum = maximum

    def choice_label(self, choice: Any) -> str:
        """The display text of ``choice``: its :attr:`choice_labels`
        entry, else ``str(choice)``."""
        if self.choice_labels is not None and choice in self.choice_labels:
            return self.choice_labels[choice]
        return str(choice)

    def narrow_choices(self, choices: Sequence[Any]) -> None:
        """Replace CHOICE/MULTICHOICE :attr:`choices` quietly (no change
        hook).

        Routine bookkeeping only -- ``refresh_domains`` re-deriving a
        component domain from upstream data.  The current :attr:`value`
        is left as-is, even when it is no longer a member of
        ``choices``; a caller that needs to drop an invalidated value
        does so separately with ``set(..., notify=False)``.
        """
        self.choices = list(choices)

    def _lock_coerced(self, value: Any) -> Any:
        """Preserve the current :attr:`effective` width on an incoming
        RANGE/INTRANGE pair while :attr:`lock` is on.

        A malformed ``value`` (wrong shape, non-numeric endpoints) is
        returned unchanged so :meth:`_validate` raises its normal,
        precise error -- coercion only ever touches a well-formed pair.
        A ``hi`` beyond :attr:`maximum` after widening clamps ``lo``
        down instead.
        """
        pair = _as_pair(value, _REAL_TYPES)
        if pair is None:
            return value
        lo, hi = pair
        reference = self.effective
        if reference is None:
            return value
        width = reference[1] - reference[0]
        lo_n, hi_n = _as_python_number(lo), _as_python_number(hi)
        if hi_n - lo_n == width:
            return value
        new_lo, new_hi = lo_n, lo_n + width
        if self.maximum is not None and new_hi > self.maximum:
            new_hi = self.maximum
            new_lo = new_hi - width
        return (new_lo, new_hi)

    def _symmetric_coerced(self, value: Any) -> Any:
        """Mirror an incoming RANGE/INTRANGE pair's low endpoint to
        ``(-|lo|, |lo|)`` while :attr:`symmetric` is on -- the low field
        drives, the high field is ignored.

        A malformed ``value`` (wrong shape, non-numeric endpoints) is
        returned unchanged so :meth:`_validate` raises its normal,
        precise error -- coercion only ever touches a well-formed pair.
        No clamping: a mirrored pair outside :attr:`minimum`/
        :attr:`maximum` fails validation normally.
        """
        pair = _as_pair(value, _REAL_TYPES)
        if pair is None:
            return value
        lo, _hi = pair
        lo_n = _as_python_number(lo)
        return (-abs(lo_n), abs(lo_n))

    def set_lock(self, flag: bool) -> None:
        """Toggle the width lock, firing the change hook unconditionally
        (same-value-fires convention, matching :meth:`set_unit`) --
        turning it on clears :attr:`symmetric` (the two are mutually
        exclusive).

        Raises
        ------
        ValidationError
            If this parameter's kind is not RANGE or INTRANGE.
        """
        if self.kind not in _RANGE_KINDS:
            raise ValidationError(
                f"parameter {self.name!r}: lock applies only to RANGE or "
                f"INTRANGE parameters ({self.kind.name} given)"
            )
        self.lock = bool(flag)
        if self.lock:
            self.symmetric = False
        if self._notify is not None:
            self._notify(self)

    def set_symmetric(self, flag: bool) -> None:
        """Toggle "symmetric about zero", firing the change hook
        unconditionally (same convention as :meth:`set_lock`) --
        turning it on clears :attr:`lock`.

        Raises
        ------
        ValidationError
            If this parameter's kind is not RANGE or INTRANGE.
        """
        if self.kind not in _RANGE_KINDS:
            raise ValidationError(
                f"parameter {self.name!r}: symmetric applies only to RANGE or "
                f"INTRANGE parameters ({self.kind.name} given)"
            )
        self.symmetric = bool(flag)
        if self.symmetric:
            self.lock = False
        if self._notify is not None:
            self._notify(self)

    def set_derived(self, value: Any) -> None:
        """Set the presentation-only derived default, quietly.

        Validated exactly like :meth:`set` but writes :attr:`derived`,
        never :attr:`value`, and **never** fires the change hook
        (quiet parameter updates): ``refresh_domains`` -- the only
        caller -- runs inside the dirty walk / evaluation pass and
        selection-time interface refresh, where routing back through
        ``on_changed`` would dirty the node (and its descendants) mid-
        pass or on a mere click (SCHEMA, "Nothing recomputes during the
        dirty walk"; "Selection is never a demand").  Never forwarded
        and never included in :meth:`ParameterSet.freeze`.

        Raises
        ------
        ValidationError
            If ``value`` violates the kind shape or the editor
            constraints (BUTTON has no derived default).
        """
        if self.kind is ParamKind.BUTTON:
            raise ValidationError(f"parameter {self.name!r}: BUTTON holds no value")
        self.derived = self._validate(value)

    def set_unit(self, unit: str | None) -> None:
        """Change the current unit (a member of ``unit_choices`` when those
        are declared), firing the change hook."""
        if unit is not None:
            if self.kind not in _NUMERIC_KINDS:
                raise ValidationError(
                    f"parameter {self.name!r}: unit applies only to numeric or "
                    f"RANGE parameters"
                )
            if self.unit_choices is not None and unit not in self.unit_choices:
                raise ValidationError(
                    f"parameter {self.name!r}: unit {unit!r} not in unit_choices"
                )
            _parse_unit(self.name, unit)
        self.unit = unit
        if self._notify is not None:
            self._notify(self)

    def set_frame(self, frame: str) -> None:
        """Choose the display frame of a framed VECTOR (one of
        :data:`VECTOR_FRAMES`), clearing the per-component display-unit
        overrides (they belong to the previous frame).

        Display state only: unlike :meth:`set_unit`, the change hook
        does *not* fire -- a frame switch never dirties the node or
        re-runs anything downstream.

        Raises
        ------
        ValidationError
            If the parameter is not framed or ``frame`` is unknown.
        """
        if not self.framed:
            raise ValidationError(f"parameter {self.name!r}: not a framed VECTOR")
        if frame not in FRAME_FAMILIES:
            raise ValidationError(
                f"parameter {self.name!r}: unknown frame {frame!r} "
                f"(expected one of {list(FRAME_FAMILIES)})"
            )
        self.frame = frame
        self.display_units = None

    def set_display_units(self, units: Sequence[str | None] | None) -> None:
        """Override the display unit of individual components of a
        framed VECTOR (``None`` entries keep the frame default);
        ``None`` or all-``None`` clears the overrides.  Each override
        must belong to the component's unit family in the current
        frame.  Display state only -- the change hook does not fire.

        Raises
        ------
        ValidationError
            If the parameter is not framed, ``units`` is not length 3,
            or an entry is not a unit of the component's family.
        """
        if not self.framed:
            raise ValidationError(f"parameter {self.name!r}: not a framed VECTOR")
        if units is None or all(unit is None for unit in units):
            self.display_units = None
            return
        if len(units) != 3:
            raise ValidationError(
                f"parameter {self.name!r}: display_units must have length 3"
            )
        families = FRAME_FAMILIES[self.frame]
        checked: list[str | None] = []
        for unit, family in zip(units, families):
            if unit is None:
                checked.append(None)
                continue
            if not isinstance(unit, str):
                raise ValidationError(
                    f"parameter {self.name!r}: display unit {unit!r} must be "
                    "a string or null"
                )
            physical = str(_parse_unit(self.name, unit).physical_type)
            if physical != ("length" if family == "length" else "angle"):
                raise ValidationError(
                    f"parameter {self.name!r}: display unit {unit!r} is not "
                    f"a {family} unit"
                )
            checked.append(unit)
        self.display_units = tuple(checked)

    def forwarded_value(self) -> Any:
        """The value as forwarded to the engine call.

        Returns
        -------
        object
            The plain value -- or, when ``unit`` is set and the value is
            not blank, an :class:`astropy.units.Quantity` in the chosen
            unit (a length-2 Quantity array for RANGE).
        """
        if self.kind is ParamKind.BUTTON:
            raise ValidationError(
                f"parameter {self.name!r}: BUTTON has no forwarded value"
            )
        value = self.value
        if self.unit is not None and value is not None:
            if self.kind in (ParamKind.RANGE, ParamKind.INTRANGE):
                return u.Quantity(list(value), self.unit)
            return u.Quantity(value, self.unit)
        return value

    # -- validation --------------------------------------------------------

    def _validate(self, value: Any) -> Any:
        """Return the normalized value or raise :class:`ValidationError`."""
        if value is None:
            return None
        kind = self.kind
        name = self.name
        if kind is ParamKind.BOOL:
            if not isinstance(value, (bool, np.bool_)):
                raise ValidationError(
                    f"parameter {name!r}: expected bool, got {type(value).__name__}"
                )
            return bool(value)
        if kind is ParamKind.INT:
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, _INT_TYPES):
                raise ValidationError(
                    f"parameter {name!r}: expected int, got {value!r}"
                )
            out = int(value)
            self._check_bounds(out)
            return out
        if kind is ParamKind.FLOAT:
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, _REAL_TYPES
            ):
                raise ValidationError(
                    f"parameter {name!r}: expected float, got {value!r}"
                )
            out = float(value)
            self._check_bounds(out)
            return out
        if kind in (ParamKind.STR, ParamKind.PATH, ParamKind.DIRECTORY):
            if not isinstance(value, str):
                raise ValidationError(
                    f"parameter {name!r}: expected str, got {type(value).__name__}"
                )
            return value
        if kind is ParamKind.PATTERN:
            if not isinstance(value, str):
                raise ValidationError(
                    f"parameter {name!r}: expected str, got {type(value).__name__}"
                )
            if value != "":
                try:
                    validate_pattern(value)
                except ValidationError as exc:
                    raise ValidationError(f"parameter {name!r}: {exc}") from exc
            return value
        if kind is ParamKind.DATETIME:
            return self._validate_datetime(value)
        if kind is ParamKind.STRLIST:
            return self._validate_strlist(value)
        if kind is ParamKind.CHOICE:
            if value not in self.choices:  # type: ignore[operator]
                raise ValidationError(
                    f"parameter {name!r}: {value!r} not in choices {self.choices!r}"
                )
            return value
        if kind is ParamKind.MULTICHOICE:
            if isinstance(value, str) or not isinstance(value, Iterable):
                raise ValidationError(
                    f"parameter {name!r}: expected a set over choices, got {value!r}"
                )
            out = set(value)
            bad = [item for item in out if item not in self.choices]  # type: ignore[operator]
            if bad:
                raise ValidationError(
                    f"parameter {name!r}: {bad!r} not in choices {self.choices!r}"
                )
            return out
        if kind is ParamKind.RANGE:
            return self._validate_pair(value, _REAL_TYPES, _as_python_number, "RANGE")
        if kind is ParamKind.INTRANGE:
            return self._validate_pair(value, _INT_TYPES, int, "INTRANGE")
        if kind is ParamKind.VECTOR:
            return self._validate_vector(value, _REAL_TYPES, float)
        if kind is ParamKind.INTVECTOR:
            return self._validate_vector(value, _INT_TYPES, int)
        if kind is ParamKind.COLOR:
            return self._validate_color(value)
        if kind is ParamKind.NUMCHOICE:
            return self._validate_numchoice(value)
        if kind is ParamKind.COLORMAP:
            return self._validate_colormap(value)
        if kind is ParamKind.QUANTITIES:
            return self._validate_quantities(value)
        raise ValidationError(f"parameter {name!r}: unknown kind {kind!r}")

    def _validate_colormap(self, value: Any) -> str:
        """COLORMAP validator: a str member of :func:`~_pva.base.
        colormaps.colormap_names` or its legacy ``_r``-suffixed twin
        (the same domain-widening CHOICE session loading used to
        admit), or a custom ``@name`` kept verbatim (its existence is
        checked when the node evaluates) -- blank (``None``) passes
        through untouched via :meth:`_validate`'s own top-of-method
        check, exactly like CHOICE.  ``colormap_names`` is imported lazily,
        here, so this module never pays the sunpy catalog-build cost at
        import time."""
        from .colormaps import colormap_names
        from .custom_colormaps import custom_name, is_custom

        name = self.name
        if not isinstance(value, str):
            raise ValidationError(
                f"parameter {name!r}: expected str, got {type(value).__name__}"
            )
        if is_custom(value):
            if not custom_name(value).strip():
                raise ValidationError(
                    f"parameter {name!r}: a custom colormap needs a name after '@'"
                )
            return value
        names = colormap_names()
        base = value[:-2] if value not in names and value.endswith("_r") else value
        if base not in names:
            raise ValidationError(
                f"parameter {name!r}: {value!r} is not a known colormap"
            )
        return value

    def _validate_color(self, value: Any) -> str:
        """COLOR validator: a str, stripped; blank (``""``) passes
        through untouched (:attr:`is_blank` treats it like STR/PATH),
        anything else is normalized via :func:`normalize_color`."""
        name = self.name
        if not isinstance(value, str):
            raise ValidationError(
                f"parameter {name!r}: expected str, got {type(value).__name__}"
            )
        stripped = value.strip()
        if stripped == "":
            return ""
        try:
            return normalize_color(stripped)
        except ValidationError:
            raise ValidationError(
                f"parameter {name!r}: not a color: {value!r}"
            ) from None

    def _validate_datetime(self, value: Any) -> str:
        """DATETIME validator: a ``datetime.datetime`` or an ISO-8601
        string (date-only accepted; ``Z``/an explicit offset is
        converted to UTC then made naive) -- normalized to a naive-UTC
        ``isoformat(timespec="seconds")`` string (UTC everywhere,
        module docstring / SCHEMA); blank (``""`` or ``None``) passes
        straight through."""
        name = self.name
        if isinstance(value, str):
            text = value.strip()
            if text == "":
                return ""
            candidate = text[:-1] + "+00:00" if text.endswith("Z") else text
            try:
                dt = datetime.datetime.fromisoformat(candidate)
            except ValueError as exc:
                raise ValidationError(
                    f"parameter {name!r}: not a valid ISO-8601 datetime: {value!r}"
                ) from exc
        elif isinstance(value, datetime.datetime):
            dt = value
        else:
            raise ValidationError(
                f"parameter {name!r}: expected a datetime or ISO-8601 string, "
                f"got {type(value).__name__}"
            )
        if dt.tzinfo is not None:
            dt = dt.astimezone(datetime.UTC).replace(tzinfo=None)
        iso = dt.isoformat(timespec="seconds")
        self._check_bounds(iso)
        return iso

    def _validate_strlist(self, value: Any) -> tuple[str, ...]:
        """STRLIST validator: a list/tuple of str, or a comma-separated
        string, coerced to a tuple of stripped, non-empty entries."""
        name = self.name
        if isinstance(value, str):
            parts: Iterable[Any] = value.split(",")
        elif isinstance(value, (list, tuple)):
            parts = value
        else:
            raise ValidationError(
                f"parameter {name!r}: expected a list/tuple of str or a "
                f"comma-separated string, got {value!r}"
            )
        out: list[str] = []
        for item in parts:
            if not isinstance(item, str):
                raise ValidationError(
                    f"parameter {name!r}: expected str entries, got {item!r}"
                )
            stripped = item.strip()
            if stripped:
                out.append(stripped)
        return tuple(out)

    def _validate_quantities(self, value: Any) -> tuple[dict[str, str], ...]:
        """QUANTITIES validator: a list/tuple of per-quantity mappings
        (:attr:`ParamKind.QUANTITIES`) -- each a non-empty str
        ``"name"`` plus this parameter's declared :attr:`fields`
        (missing -> ``""``; an extra key rejected); a CHOICE field's
        value must be a member of that field's own ``choices`` (blank
        legal only when the field's ``choices`` themselves include
        ``""`` -- every per-reader field template does), a STR field's
        value must be a str; duplicate names rejected.  A bare str
        entry (the pre-QUANTITIES STRLIST shape a stale ``.pyv`` would
        carry) is rejected outright, never silently reinterpreted.
        Entry names are **not** checked against this parameter's own
        ``choices`` (the scanned names) -- see :attr:`ParamKind.
        QUANTITIES`.  Normalizes to a tuple of dicts with every field
        key present, in the given order."""
        name = self.name
        assert self.fields is not None  # constructor guarantees this
        if isinstance(value, str) or not isinstance(value, (list, tuple)):
            raise ValidationError(
                f"parameter {name!r}: expected a list/tuple of quantity "
                f"mappings, got {value!r}"
            )
        field_by_name = {f.name: f for f in self.fields}
        seen: set[str] = set()
        out: list[dict[str, str]] = []
        for entry in value:
            if not isinstance(entry, dict):
                raise ValidationError(
                    f"parameter {name!r}: expected a mapping per quantity, "
                    f"got {entry!r}"
                )
            entry_name = entry.get("name")
            if not isinstance(entry_name, str) or not entry_name:
                raise ValidationError(
                    f"parameter {name!r}: each quantity entry needs a "
                    "non-empty str 'name'"
                )
            if entry_name in seen:
                raise ValidationError(
                    f"parameter {name!r}: duplicate quantity name {entry_name!r}"
                )
            seen.add(entry_name)
            extra = set(entry) - {"name", *field_by_name}
            if extra:
                raise ValidationError(
                    f"parameter {name!r}: quantity {entry_name!r}: unknown "
                    f"field(s) {sorted(extra)!r}"
                )
            out_entry = {"name": entry_name}
            for field_name, field in field_by_name.items():
                field_value = entry.get(field_name, "")
                if not isinstance(field_value, str):
                    raise ValidationError(
                        f"parameter {name!r}: quantity {entry_name!r}: field "
                        f"{field_name!r} must be a str, got {field_value!r}"
                    )
                if field.kind is ParamKind.CHOICE and field_value not in (
                    field.choices or ()
                ):
                    raise ValidationError(
                        f"parameter {name!r}: quantity {entry_name!r}: field "
                        f"{field_name!r} value {field_value!r} not in choices "
                        f"{field.choices!r}"
                    )
                out_entry[field_name] = field_value
            out.append(out_entry)
        return tuple(out)

    def _validate_numchoice(self, value: Any) -> float | str | None:
        """NUMCHOICE validator: a real number within bounds, or a str --
        either a member of :attr:`choices` (kept verbatim), a numeric
        literal (bounds-checked), or an ``@name`` custom-opacity
        reference (kept verbatim, resolved when the node evaluates); an
        empty/whitespace str blanks the parameter (returns ``None``, not
        ``""`` -- unlike STR/PATH/COLOR, NUMCHOICE has no separate
        blank-string state)."""
        name = self.name
        if isinstance(value, (bool, np.bool_)):
            raise ValidationError(
                f"parameter {name!r}: expected a number or str, got {value!r}"
            )
        if isinstance(value, _REAL_TYPES):
            out = float(value)
            self._check_bounds(out)
            return out
        if isinstance(value, str):
            stripped = value.strip()
            if stripped == "":
                return None
            if self.choices is not None and stripped in self.choices:
                return stripped
            if stripped.startswith(CUSTOM_PREFIX) and len(stripped) > 1:
                return stripped
            try:
                out = float(stripped)
            except ValueError:
                suffix = f" or one of {self.choices!r}" if self.choices else ""
                raise ValidationError(
                    f"parameter {name!r}: {stripped!r} is not a number{suffix}"
                ) from None
            self._check_bounds(out)
            return out
        raise ValidationError(
            f"parameter {name!r}: expected a number or str, got {value!r}"
        )

    def _validate_vector(
        self,
        value: Any,
        elem_types: tuple[type, ...],
        convert: Callable[[Any], int | float],
    ) -> tuple[int | float, ...]:
        """VECTOR/INTVECTOR validator: str legacy parse
        (comma/space-separated "r,t,p"), else any non-string sequence
        (ndarray included), each coerced to a plain ``float`` (VECTOR) or
        ``int`` (INTVECTOR) -- shape ``(length,)``, non-bool components
        of ``elem_types`` only (a parsed string component must be
        integral for INTVECTOR), per-component bounds via
        :meth:`_check_bounds`."""
        name = self.name
        assert self.length is not None  # VECTOR always carries a length
        if isinstance(value, str):
            try:
                seq: Sequence[Any] = parse_numbers(value, n=self.length)
            except ValueError as exc:
                raise ValidationError(f"parameter {name!r}: {exc}") from exc
        elif isinstance(value, (Sequence, np.ndarray)):
            seq = list(value)
        else:
            raise ValidationError(
                f"parameter {name!r}: expected a {self.length}-element "
                f"sequence or a comma/space-separated string, got {value!r}"
            )
        if len(seq) != self.length:
            raise ValidationError(
                f"parameter {name!r}: expected {self.length} component"
                f"{'s' if self.length != 1 else ''}, got {len(seq)}"
            )
        integer = elem_types is _INT_TYPES
        out: list[int | float] = []
        for item in seq:
            if (
                integer
                and isinstance(value, str)
                and isinstance(item, float)
                and item.is_integer()
            ):
                item = int(item)
            if isinstance(item, (bool, np.bool_)) or not isinstance(item, elem_types):
                raise ValidationError(
                    f"parameter {name!r}: components must be "
                    f"{'integers' if integer else 'real numbers'}, got {item!r}"
                )
            num = convert(item)
            self._check_bounds(num)
            out.append(num)
        return tuple(out)

    def _validate_pair(
        self,
        value: Any,
        elem_types: tuple[type, ...],
        convert: Callable[[Any], int | float],
        label: str,
    ) -> tuple[int | float, int | float]:
        """Shared RANGE/INTRANGE validator: shape, element type,
        ordering, and per-endpoint bounds.

        Parameters
        ----------
        value : object
            The candidate ``(lo, hi)`` pair.
        elem_types : tuple of type
            The accepted endpoint scalar types (``_REAL_TYPES`` for
            RANGE, ``_INT_TYPES`` for INTRANGE); ``bool`` is always
            rejected.
        convert : callable
            Normalizes one endpoint to its stored type
            (:func:`_as_python_number` for RANGE, ``int`` for
            INTRANGE).
        label : str
            The kind name for error messages.
        """
        name = self.name
        pair = _as_pair(value, elem_types)
        if pair is None:
            raise ValidationError(
                f"parameter {name!r}: expected an inclusive (lo, hi) pair "
                f"of {label} endpoints, got {value!r}"
            )
        lo, hi = (convert(item) for item in pair)
        if lo > hi:
            raise ValidationError(
                f"parameter {name!r}: {label} requires lo <= hi, got ({lo!r}, {hi!r})"
            )
        self._check_bounds(lo)
        self._check_bounds(hi)
        return (lo, hi)

    def _check_bounds(self, value: int | float | str) -> None:
        if self.minimum is not None and value < self.minimum:
            raise ValidationError(
                f"parameter {self.name!r}: {value!r} < minimum {self.minimum!r}"
            )
        if self.maximum is not None and value > self.maximum:
            raise ValidationError(
                f"parameter {self.name!r}: {value!r} > maximum {self.maximum!r}"
            )

    def __repr__(self) -> str:
        return (
            f"Parameter({self.name!r}, {self.kind.name}, value={self._value!r}, "
            f"unit={self.unit!r}, enabled={self.enabled})"
        )


def normalize_color(text: str) -> str:
    """Normalize a color string to lowercase ``"#rrggbb"``.

    Accepts ``#rgb`` / ``#rrggbb`` (case-insensitive) and any
    matplotlib-recognized named color; ``matplotlib.colors`` is
    imported lazily, here, so importing this module never pulls in
    matplotlib.  Shared by :meth:`Parameter._validate_color` and the
    COLOR editor (``views/editors.py``), so both agree on the
    normalized form.

    Raises
    ------
    ValidationError
        If ``text`` is not a recognized color.
    """
    import matplotlib.colors as mcolors

    if not mcolors.is_color_like(text):
        raise ValidationError(f"not a color: {text!r}")
    return mcolors.to_hex(text, keep_alpha=False).lower()


def _parse_unit(name: str, unit: str) -> u.UnitBase:
    """Parse a unit string, wrapping failures in :class:`ValidationError`."""
    try:
        return u.Unit(unit)
    except Exception as exc:
        raise ValidationError(
            f"parameter {name!r}: unrecognized unit {unit!r} ({exc})"
        ) from exc


class ParameterSet:
    """An ordered, two-layer collection of :class:`Parameter` objects.

    Parameters
    ----------
    declared : iterable of Parameter, optional
        The curated, hand-specified layer, in display order.

    Notes
    -----
    Iteration yields the declared parameters first, then the passthrough
    parameters, each in insertion order.  Names are unique across both
    layers.
    """

    __slots__ = ("_declared", "_passthrough", "_by_name", "_changed", "_callback")

    def __init__(self, declared: Iterable[Parameter] = ()) -> None:
        self._declared: list[Parameter] = []
        self._passthrough: list[Parameter] = []
        self._by_name: dict[str, Parameter] = {}
        self._changed: dict[str, bool] = {}
        self._callback: Callable[[Parameter], None] | None = None
        for param in declared:
            self._add(param, passthrough=False)

    # -- construction ------------------------------------------------------

    def _add(self, param: Parameter, *, passthrough: bool) -> None:
        if param.name in self._by_name:
            raise ValidationError(f"duplicate parameter name {param.name!r}")
        self._by_name[param.name] = param
        if passthrough:
            self._passthrough.append(param)
            self._changed[param.name] = False
        else:
            self._declared.append(param)
        param._notify = self._make_notify(passthrough)

    def _make_notify(self, passthrough: bool) -> Callable[[Parameter], None]:
        def _notify(param: Parameter) -> None:
            if passthrough:
                self._changed[param.name] = True
            if self._callback is not None:
                self._callback(param)

        return _notify

    def seed_passthrough(self, engine_defaults: Mapping[str, Any]) -> None:
        """Seed the passthrough layer from an engine's own defaults.

        Each entry's kind is inferred from its default's type -- bool
        (checked before int, as ``bool`` subclasses ``int``) -> BOOL,
        int -> INT, float -> FLOAT, str -> STR -- and its value is set to
        the default.  Entries start unchanged: until the user edits one it
        is *not* forwarded (sparse override -- the engine keeps its own
        defaults).

        Parameters
        ----------
        engine_defaults : mapping
            ``{name: default}`` as published by the engine.

        Raises
        ------
        ValidationError
            On a name collision or a default whose type maps to no kind.
        """
        for name, default in engine_defaults.items():
            self._add(
                Parameter(name, _infer_kind(name, default), default),
                passthrough=True,
            )

    def add_passthrough(self, param: Parameter) -> None:
        """Add one hand-built :class:`Parameter` straight to the
        passthrough layer.

        For an entry whose shape :meth:`seed_passthrough`'s type
        inference cannot express -- a RANGE with no scalar engine
        default (the Plot node's ``clim``) -- constructed and added
        directly, blank until the user sets it.  Starts unchanged, like
        any passthrough entry (sparse override).

        Raises
        ------
        ValidationError
            On a name collision with an existing parameter.
        """
        self._add(param, passthrough=True)

    # -- mapping surface ---------------------------------------------------

    def __getitem__(self, name: str) -> Parameter:
        try:
            return self._by_name[name]
        except KeyError:
            raise KeyError(f"no parameter named {name!r}") from None

    def __contains__(self, name: object) -> bool:
        return name in self._by_name

    def __iter__(self) -> Iterator[Parameter]:
        yield from self._declared
        yield from self._passthrough

    def __len__(self) -> int:
        return len(self._by_name)

    @property
    def declared(self) -> tuple[Parameter, ...]:
        """The declared layer, in order."""
        return tuple(self._declared)

    @property
    def passthrough(self) -> tuple[Parameter, ...]:
        """The passthrough ("advanced") layer, in order."""
        return tuple(self._passthrough)

    def is_changed(self, name: str) -> bool:
        """True when passthrough entry ``name`` was changed by the user."""
        if name not in self._changed:
            raise KeyError(f"no passthrough parameter named {name!r}")
        return self._changed[name]

    def wired_names(self) -> tuple[str, ...]:
        """Names of parameters currently wired to a connected drive port
        (:attr:`Parameter.is_wired`; declared layer only -- passthrough
        entries never grow drive ports)."""
        return tuple(param.name for param in self._declared if param.is_wired)

    # -- editing -----------------------------------------------------------

    def set(self, name: str, value: Any) -> None:
        """Set parameter ``name`` to ``value`` (see :meth:`Parameter.set`).

        A successful set on a passthrough entry marks it changed by the
        user, adding it to the forwarded dict from then on.
        """
        self[name].set(value)

    def disable(self, names: Iterable[str]) -> None:
        """Disable parameters (port shadowing): excluded from forwarding.

        ``names`` is an iterable of parameter names (a tuple or list --
        not a bare string).
        """
        for name in names:
            self[name].enabled = False

    def enable(self, names: Iterable[str]) -> None:
        """Re-enable previously disabled parameters.

        ``names`` is an iterable of parameter names (a tuple or list --
        not a bare string).
        """
        for name in names:
            self[name].enabled = True

    def copy_values_from(self, other: ParameterSet) -> None:
        """Adopt ``other``'s editable state (the shallow-copy pathway).

        For every same-named parameter: the unit is adopted, the value
        is copied (shallow — values are plain scalars, pairs, or sets),
        and the enabled flag follows (port-shadowed rows re-enable when
        the copy's ports differ).  A RANGE/INTRANGE parameter's
        ``lock`` and ``symmetric`` flags are copied too (a framed VECTOR's
        display ``frame`` and ``display_units`` likewise), and so is
        ``default`` (the clone path must not leave a stale
        constructor default behind — ``derived`` is presentation-only
        and never copied).  Passthrough entries copy **only when
        user-changed** on ``other``, so the sparse-override contract
        survives the copy.  BUTTON entries and names ``other`` lacks
        are skipped.  The change hook fires per copied entry, exactly
        like manual edits.
        """
        for param in self._declared:
            if param.kind is ParamKind.BUTTON or param.name not in other:
                continue
            source = other[param.name]
            param.default = source.default
            if source.unit != param.unit:
                param.set_unit(source.unit)
            value = source._value
            if isinstance(value, set):
                value = set(value)
            is_range = param.kind in _RANGE_KINDS
            if is_range:
                # Copy the raw value against an unlocked, non-symmetric
                # destination first -- setting either flag before the
                # value risks coercing it against a stale reference
                # width/sign left over from this destination's own
                # prior state.
                param.lock = False
                param.symmetric = False
            if (
                param.kind is ParamKind.CHOICE
                and value is not None
                and param.choices is not None
                and value not in param.choices
            ):
                # A payload-derived CHOICE domain (a reader's target
                # dataset list) may be narrower on this fresh copy than
                # on `other` -- admit the value, the same way the
                # session loader does (`session._restore_param_set`).
                param.narrow_choices([*param.choices, value])
            param.set(value)
            param.enabled = source.enabled
            if is_range and source.lock != param.lock:
                param.set_lock(source.lock)
            if is_range and source.symmetric != param.symmetric:
                param.set_symmetric(source.symmetric)
            if param.framed and source.framed:
                param.set_frame(source.frame)
                param.set_display_units(source.display_units)
        for param in self._passthrough:
            if param.name not in other:
                continue
            try:
                changed = other.is_changed(param.name)
            except KeyError:
                changed = True  # declared on other: treat as explicit
            if not changed:
                continue
            source = other[param.name]
            if source.unit != param.unit:
                param.set_unit(source.unit)
            param.set(source._value)
            param.enabled = source.enabled

    def on_change(self, callback: Callable[[Parameter], None] | None) -> None:
        """Register the single Qt-free change hook.

        ``callback`` fires with the edited :class:`Parameter` on every
        successful :meth:`Parameter.set` (and unit change) of any member,
        whichever pathway performed the edit; later wired to the dirty
        walk.  Passing ``None`` clears the hook.
        """
        self._callback = callback

    # -- projection --------------------------------------------------------

    def forwarded(self) -> dict[str, Any]:
        """The ``{name: value}`` dict forwarded to the engine call.

        Includes every enabled, non-blank, non-BUTTON declared parameter
        plus only the user-changed passthrough entries (sparse override).
        Unit-bearing values forward as Quantities
        (:meth:`Parameter.forwarded_value`).
        """
        return {
            param.name: param.forwarded_value() for param in self._forwarded_params()
        }

    def _forwarded_params(self) -> Iterator[Parameter]:
        for param in self._declared:
            if param.kind is ParamKind.BUTTON:
                continue
            # A wired (disabled) param must still be admitted, else a
            # materializer loses the kwarg while its drive port is
            # connected (SCHEMA § parameter ports).
            if (param.enabled or param.is_wired) and not param.is_blank:
                yield param
        for param in self._passthrough:
            if not self._changed[param.name]:
                continue
            if param.enabled and not param.is_blank:
                yield param

    def freeze(self) -> dict[str, PlainData]:
        """The saved dict, as plain data (scalars, lists, maps).

        The plain-data projection stored in session files: sufficient
        to reconstruct the parameter set, serializable by
        ``yaml.safe_dump``.  A unit-bearing value serializes to
        ``{"value": v, "unit": "<unit string>"}``; RANGE pairs and
        MULTICHOICE sets become lists (the latter ordered by
        ``choices``).

        Unlike :meth:`forwarded`, a **disabled** (port-shadowed) value
        is still saved: it is the user's own prior entry, not
        a derived default, and would otherwise be lost across a
        save/load that never reconnects the shadowing port.  BUTTON and
        default-blank are the only exclusions: a param left at its
        (blank) constructor default is omitted, but a user-blanked
        parameter whose constructor default is *not* blank is saved as
        an explicit ``null`` (unit-bearing: ``{"value": null, "unit":
        u}``) so the blanking survives a save/load round trip.
        """
        return {param.name: _freeze_value(param) for param in self._frozen_params()}

    def _frozen_params(self) -> Iterator[Parameter]:
        # Reads `_value` throughout, never the wired-aware `is_blank` /
        # `value` -- freeze persists the user's own stored value, not
        # whatever a connected drive port is currently supplying
        # (SCHEMA § parameter ports; a save/load that never reconnects
        # the port must not silently lose it).
        for param in self._declared:
            if param.kind is ParamKind.BUTTON:
                continue
            if _value_is_blank(param.kind, param._value) and _value_is_blank(
                param.kind, param.default
            ):
                continue
            yield param
        for param in self._passthrough:
            if not self._changed[param.name]:
                continue
            if _value_is_blank(param.kind, param._value) and _value_is_blank(
                param.kind, param.default
            ):
                continue
            yield param


def _infer_kind(name: str, default: Any) -> ParamKind:
    """Infer a passthrough entry's kind from its default's type."""
    if isinstance(default, (bool, np.bool_)):  # before int: bool subclasses int
        return ParamKind.BOOL
    if isinstance(default, _INT_TYPES):
        return ParamKind.INT
    if isinstance(default, (float, np.floating)):
        return ParamKind.FLOAT
    if isinstance(default, str):
        return ParamKind.STR
    raise ValidationError(
        f"passthrough {name!r}: cannot infer a kind from default {default!r} "
        f"({type(default).__name__})"
    )


def _value_is_blank(kind: ParamKind, value: Any) -> bool:
    """Whether ``value`` (of parameter kind ``kind``) is blank.

    Mirrors :attr:`Parameter.is_blank` but takes a bare value -- used to
    test a parameter's :attr:`~Parameter.default` (never wrapped in a
    ``Parameter``) as well as its current value.
    """
    if value is None:
        return True
    if kind in (ParamKind.STRLIST, ParamKind.QUANTITIES):
        return value == ()
    return (
        kind
        in (
            ParamKind.STR,
            ParamKind.PATH,
            ParamKind.COLOR,
            ParamKind.DATETIME,
            ParamKind.DIRECTORY,
            ParamKind.PATTERN,
        )
        and value == ""
    )


def _freeze_value(param: Parameter) -> PlainData:
    """One parameter's saved value as plain data.

    Not "forwarded value": :meth:`ParameterSet.freeze` and
    :meth:`ParameterSet.forwarded` deliberately diverge --
    freeze also saves a disabled (port-shadowed) parameter's value,
    which forwarded excludes.

    A blank parameter (only reachable here when its :attr:`~Parameter.default`
    is non-blank -- see :meth:`ParameterSet._frozen_params`) freezes to
    ``None``, or ``{"value": None, "unit": u}`` when unit-bearing.
    """
    if _value_is_blank(param.kind, param._value):
        if param.unit is not None:
            return {"value": None, "unit": param.unit}
        return None
    value = param._value
    if param.kind is ParamKind.MULTICHOICE:
        assert param.choices is not None
        return [choice for choice in param.choices if choice in value]
    if param.kind in (
        ParamKind.RANGE,
        ParamKind.INTRANGE,
        ParamKind.VECTOR,
        ParamKind.INTVECTOR,
        ParamKind.STRLIST,
    ):
        plain: PlainData = list(value)
    elif param.kind is ParamKind.QUANTITIES:
        plain = [dict(entry) for entry in value]
    else:
        plain = value
    if param.unit is not None:
        return {"value": plain, "unit": param.unit}
    return plain

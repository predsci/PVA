"""ParameterSetModel: the parameter pane's backing model.

Wraps the selected node's
:class:`~_pva.base.params.ParameterSet` and projects it into plain
row descriptors (:class:`ParamRow`) that the generic parameter form
renders — declared entries first, then the passthrough ("advanced")
layer, each row carrying everything a kind-appropriate editor widget
needs.  The model holds no parameter logic: edits delegate to
``ParameterSet.set`` / ``Parameter.set_unit`` and base validation errors
propagate unchanged (the view catches and displays them; the current
value is left untouched by base).

Relevance / ``structureChanged``
---------------------------------
The model is constructed with the owning node's
:meth:`~_pva.base.nodes.abc.Node.visible_params` hook (or ``None``
for a base object with no owning node — the model then shows every
declared row, as before).  :meth:`rows` filters the declared layer
through the hook's current result (the passthrough layer is never
filtered); the last visible-name set is cached, and every
``parameterChanged`` recomputes it, emitting ``structureChanged`` when
it differs — the pane's cue to rebuild the form (SCHEMA § Functions:
Conditionals' ``condition`` repopulates the visible rows).

Hook chaining
-------------
``ParameterSet.on_change`` is a **single-slot** hook and the owning Node
installs its own callable there at construction (the pathway that
reaches ``Node.on_changed`` and, through the Graph, the dirty walk).
:meth:`BaseModel.subscribe` therefore chains: the node's wiring keeps
firing first — a model-driven edit still dirties the graph exactly like
any other edit — then the model emits ``parameterChanged(name)``.
Teardown restores the node's original hook verbatim.  The previous
callable is read from the set's private ``_callback`` slot (base
exposes registration but no getter); this is a deliberate, documented
reach into a sibling layer's storage, done nowhere else.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QObject, Signal

from ..base.errors import ValidationError
from ..base.nodes.abc import PortGroup
from ..base.params import Parameter, ParameterSet, ParamKind
from .abc import BaseModel

__all__ = ["FieldSpec", "ParamRow", "ParameterSetModel"]


@dataclass(frozen=True)
class FieldSpec:
    """One QUANTITIES entry field's plain row descriptor -- the model
    projection of a per-quantity card field template
    (:attr:`~_pva.base.params.Parameter.fields`), mirroring
    :class:`ParamRow`'s own scope: name, kind, label, and (CHOICE only)
    choices, for ``views/quantities_editor.py`` to build one editor per
    field without reaching back into base.
    """

    name: str
    kind: str
    label: str
    choices: tuple[Any, ...] | None


@dataclass(frozen=True)
class ParamRow:
    """One plain row descriptor for the generic parameter form.

    Attributes
    ----------
    name : str
        The parameter (kwarg) name.
    kind : str
        The :class:`ParamKind` name (``'INT'``, ``'CHOICE'``, ...).
    value : object
        The current value (containers copied; MULTICHOICE as a
        choices-ordered list, RANGE as a ``(lo, hi)`` tuple).
    choices : tuple or None
        Legal values for CHOICE / MULTICHOICE.
    choice_labels : tuple of (value, text) pairs or None
        CHOICE display text per choice (from :attr:`~_pva.base.params.
        Parameter.choice_labels`); ``None`` when unset.
    minimum, maximum, step : int or float or None
        Editor constraints for numeric kinds.
    label : str
        The display name.
    unit : str or None
        The current unit string, when one applies.
    unit_choices : tuple of str or None
        The attached unit CHOICE.
    enabled : bool
        False while port-shadowed — the editor renders disabled.
    wired : bool
        True while a drive port is connected and has supplied a value
        (SCHEMA § parameter ports): the editor renders disabled.  The
        row's caption no longer reads off this flag directly -- it is
        derived from the owning
        ``PortGroup.connected``/``exposed`` instead (``linked``/
        ``port``/``auto``/none, ``views/panes.py``'s ``_caption_for``),
        since a port-driven row can be "linked" the instant an edge
        connects, before the next evaluation pass actually supplies a
        wired value.  The reset ("↺") button hides on ``wired`` **or**
        the same early "linked" state (``views/panes.py``'s
        ``_row_linked``) -- it must not flash visible in the gap
        between connecting an edge and the first evaluation completing.
    pickable : bool
        True for a pick-from-plotter (``uinput``) target — the form
        offers a pick affordance next to the editor.
    lock : bool
        RANGE / INTRANGE only: True while the width lock is on (always
        False for other kinds).
    symmetric : bool
        RANGE / INTRANGE only: True while "symmetric about zero" is on
        (always False for other kinds); mutually exclusive with
        ``lock``.
    derived : object or None
        The presentation-only derived default (SCHEMA, derived
        defaults), kind-shaped like ``value``; None when no default has
        been derived.  For a QUANTITIES row it is a tuple of per-card
        dicts (``name`` plus the card's fields) parallel to ``value``.
    is_auto : bool
        True while ``value`` is blank and ``derived`` is not None —
        the editor shows ``derived`` with an "auto" caption.
    is_declared : bool
        True for the declared layer, False for passthrough
        ("advanced", rendered collapsed).
    changed : bool
        Passthrough only: True once the user edited the entry (it is
        then forwarded — sparse override).  Always False for declared.
    length : int or None
        VECTOR only: the fixed component count.
    component_labels : tuple of str or None
        VECTOR only: one short label per component, when declared.
    component_units : tuple of str or None
        VECTOR only: one display-unit suffix per component, when
        declared (entries may themselves be None).
    framed : bool
        VECTOR only: True for a position row whose display frame is
        switchable (:attr:`~_pva.base.params.Parameter.framed`).
    frame : str
        The display frame of a framed row (``"rtp"`` / ``"xyz"`` /
        ``"latlon"``); ``"rtp"`` otherwise.
    display_units : tuple of str or None, or None
        A framed row's per-component display-unit overrides (``None``
        entries keep the frame default), or ``None`` when there are none.
    fields : tuple of FieldSpec or None
        QUANTITIES only: the per-entry card field templates (from
        :attr:`~_pva.base.params.Parameter.fields`); ``None`` for every
        other kind.
    editor : str or None
        The specialized editor the form offers beside the generic one
        (:attr:`~_pva.base.params.Parameter.editor`).
    default : object or None
        The parameter's declared default
        (:attr:`~_pva.base.params.Parameter.default`), for an editor's
        reset gesture.
    """

    name: str
    kind: str
    value: Any
    choices: tuple[Any, ...] | None
    choice_labels: tuple[tuple[Any, str], ...] | None
    minimum: int | float | None
    maximum: int | float | None
    step: int | float | None
    label: str
    unit: str | None
    unit_choices: tuple[str, ...] | None
    enabled: bool
    wired: bool
    pickable: bool
    lock: bool
    symmetric: bool
    derived: Any
    is_auto: bool
    is_declared: bool
    changed: bool
    length: int | None
    component_labels: tuple[str, ...] | None
    component_units: tuple[str | None, ...] | None
    framed: bool
    frame: str
    display_units: tuple[str | None, ...] | None
    fields: tuple[FieldSpec, ...] | None
    editor: str | None = None
    default: Any = None


class ParameterSetModel(BaseModel):
    """Thin observable adapter over one :class:`ParameterSet`.

    Parameters
    ----------
    params : ParameterSet
        The wrapped set (typically the selected node's ``params``).
    visible_params : callable, optional
        The owning node's
        :meth:`~_pva.base.nodes.abc.Node.visible_params` bound
        method (or an equivalent zero-arg callable); ``None`` (default)
        shows every declared row, unfiltered.
    port_groups : callable, optional
        The owning node's :meth:`~_pva.base.nodes.abc.Node.port_groups`
        bound method (or an equivalent zero-arg callable); ``None``
        (default, a base object with no owning node) means no ⊕/⊖
        affordance -- :meth:`port_groups` then returns ``()``.
    quiet_port_groups : callable, optional
        The owning node's
        :meth:`~_pva.base.nodes.abc.Node.quiet_port_groups` bound
        method; ``None`` (default) means no "Optional ports" cards.
    parent : QObject, optional
        The usual Qt ownership parent.
    """

    #: Emitted with the parameter's name after any successful edit,
    #: whichever pathway performed it (model, controller).
    parameterChanged = Signal(str)

    #: Emitted when the visible-row set or the port-groups tuple
    #: changes (a relevance-driven dropdown, e.g. Conditionals'
    #: ``condition``, or a ⊕/⊖ exposure toggle on the selected node) --
    #: the pane's cue to rebuild the form.
    structureChanged = Signal()

    def __init__(
        self,
        params: ParameterSet,
        visible_params: Callable[[], tuple[str, ...] | None] | None = None,
        port_groups: Callable[[], tuple[PortGroup, ...]] | None = None,
        parent: QObject | None = None,
        *,
        quiet_port_groups: Callable[[], tuple[PortGroup, ...]] | None = None,
    ) -> None:
        super().__init__(params, parent)
        self._visible_params_hook = visible_params
        self._port_groups_hook = port_groups
        self._quiet_groups_hook = quiet_port_groups
        self._last_visible = self._visible_set()
        self._last_enabled = self._enabled_set()
        self._last_groups = (self.port_groups(), self.quiet_port_groups())
        #: The last row descriptor emitted for each parameter --
        #: :meth:`_emit_changed_rows`'s per-row change detector.
        self._last_rows: dict[str, ParamRow] = {
            param.name: self.row(param.name)
            for param in (*self.base.declared, *self.base.passthrough)
        }
        #: Optional hook, ``on_before_edit(name)`` -- called at the top
        #: of every editing method below, before the base call runs:
        #: the editing controller injects a ``HistoryController.record``
        #: call here, coalesced per ``("param", node_id, name)``, so a
        #: pre-edit snapshot is captured whichever pathway (pane,
        #: controller, macro, pick) performs the edit.  ``None``
        #: (default) is a no-op.
        self.on_before_edit: Callable[[str], None] | None = None
        #: Optional hook, ``on_edit_failed()`` -- called when the base
        #: call a preceding :attr:`on_before_edit` guarded raises
        #: :class:`~_pva.base.errors.ValidationError`: the editing
        #: controller injects ``HistoryController.discard_last``, so a
        #: rejected edit never leaves a spurious "Undo Set <name>" entry
        #: that would restore an already-current value.  ``None``
        #: (default) is a no-op.
        self.on_edit_failed: Callable[[], None] | None = None

    # -- relevance -------------------------------------------------------------

    def _visible_set(self) -> frozenset[str] | None:
        """The current visible-name set, or ``None`` for "everything"."""
        if self._visible_params_hook is None:
            return None
        result = self._visible_params_hook()
        return None if result is None else frozenset(result)

    def _enabled_set(self) -> frozenset[str]:
        """The names currently enabled (not port-shadowed)."""
        return frozenset(p.name for p in self.base.declared if p.enabled)

    def port_groups(self) -> tuple[PortGroup, ...]:
        """The owning node's current :class:`PortGroup` tuple (the ⊕/⊖
        affordance's source data), or ``()`` when this model has no
        ``port_groups`` hook."""
        if self._port_groups_hook is None:
            return ()
        return self._port_groups_hook()

    def quiet_port_groups(self) -> tuple[PortGroup, ...]:
        """The owning node's quiet-port groups (the pane's "Optional
        ports" cards), or ``()`` when this model has no
        ``quiet_port_groups`` hook."""
        if self._quiet_groups_hook is None:
            return ()
        return self._quiet_groups_hook()

    # -- projection ----------------------------------------------------------

    def rows(self) -> list[ParamRow]:
        """The ordered row descriptors: declared first (filtered through
        the relevance hook), then passthrough, each in declaration
        order."""
        visible = self._visible_set()
        out = [
            self._row(param, is_declared=True, changed=False)
            for param in self.base.declared
            if visible is None or param.name in visible
        ]
        out.extend(
            self._row(
                param,
                is_declared=False,
                changed=self.base.is_changed(param.name),
            )
            for param in self.base.passthrough
        )
        return out

    def row(self, name: str) -> ParamRow:
        """The row descriptor for parameter ``name``.

        Raises
        ------
        KeyError
            If no such parameter exists (from base lookup).
        """
        param = self.base[name]
        is_declared = param in self.base.declared
        changed = False if is_declared else self.base.is_changed(name)
        return self._row(param, is_declared=is_declared, changed=changed)

    @staticmethod
    def _row(param: Parameter, *, is_declared: bool, changed: bool) -> ParamRow:
        value = param.value
        derived = param.derived
        if param.kind is ParamKind.MULTICHOICE and value is not None:
            # Choices-ordered plain list (sets are unordered and mutable).
            value = [c for c in param.choices if c in value]
        elif param.kind in (
            ParamKind.RANGE,
            ParamKind.INTRANGE,
            ParamKind.VECTOR,
            ParamKind.INTVECTOR,
        ):
            if value is not None:
                value = tuple(value)
            if derived is not None:
                derived = tuple(derived)
        elif param.kind is ParamKind.QUANTITIES and value is not None:
            # Copied, not shared -- the row must not alias the base
            # Parameter's own stored dicts.
            value = tuple(dict(entry) for entry in value)
        if param.kind is ParamKind.QUANTITIES and derived is not None:
            derived = tuple(dict(entry) for entry in derived)
        fields = (
            tuple(
                FieldSpec(
                    name=f.name,
                    kind=f.kind.name,
                    label=f.label,
                    choices=tuple(f.choices) if f.choices is not None else None,
                )
                for f in param.fields
            )
            if param.fields is not None
            else None
        )
        return ParamRow(
            name=param.name,
            kind=param.kind.name,
            value=value,
            choices=tuple(param.choices) if param.choices is not None else None,
            choice_labels=(
                tuple(param.choice_labels.items())
                if param.choice_labels is not None
                else None
            ),
            minimum=param.minimum,
            maximum=param.maximum,
            step=param.step,
            label=param.label,
            unit=param.unit,
            unit_choices=(
                tuple(param.unit_choices) if param.unit_choices is not None else None
            ),
            enabled=param.enabled,
            wired=param.is_wired,
            pickable=param.pickable,
            lock=param.lock,
            symmetric=param.symmetric,
            derived=derived,
            is_auto=param.is_blank and derived is not None,
            is_declared=is_declared,
            changed=changed,
            length=param.length,
            component_labels=param.component_labels,
            component_units=param.component_units,
            framed=param.framed,
            frame=param.frame,
            display_units=param.display_units,
            fields=fields,
            editor=param.editor,
            default=param.default,
        )

    # -- editing (delegation only) --------------------------------------------

    def set_value(self, name: str, value: Any) -> None:
        """Set parameter ``name`` to ``value`` via base.

        Base :class:`~_pva.base.errors.ValidationError` propagates —
        the view catches and displays it; nothing is emitted and the
        current value is untouched.  A rejection also discards
        :attr:`on_before_edit`'s pre-edit history entry
        (:attr:`on_edit_failed`) -- the current value being untouched
        means there is nothing to undo.
        """
        self._before_edit(name)
        try:
            self.base.set(name, value)
        except ValidationError:
            self._after_failed_edit()
            raise

    def set_unit(self, name: str, unit: str | None) -> None:
        """Change parameter ``name``'s unit via base (same error
        contract as :meth:`set_value`)."""
        self._before_edit(name)
        try:
            self.base[name].set_unit(unit)
        except ValidationError:
            self._after_failed_edit()
            raise

    def set_frame(self, name: str, frame: str) -> None:
        """Change a framed VECTOR's display frame via base (same error
        contract as :meth:`set_value`).  The base setter does not fire
        the node's change hook (display state only), so the row is
        re-announced here for the editor."""
        self._before_edit(name)
        try:
            self.base[name].set_frame(frame)
        except ValidationError:
            self._after_failed_edit()
            raise
        self.refresh_structure(always=(name,))

    def set_display_units(
        self, name: str, units: Sequence[str | None] | None
    ) -> None:
        """Change a framed VECTOR's per-component display units via
        base (same contract as :meth:`set_frame`)."""
        self._before_edit(name)
        try:
            self.base[name].set_display_units(units)
        except ValidationError:
            self._after_failed_edit()
            raise
        self.refresh_structure(always=(name,))

    def set_lock(self, name: str, flag: bool) -> None:
        """Toggle parameter ``name``'s width lock via base (same error
        contract as :meth:`set_value` — chains to the owning node's
        hook, exactly like any other edit)."""
        self._before_edit(name)
        try:
            self.base[name].set_lock(flag)
        except ValidationError:
            self._after_failed_edit()
            raise

    def set_symmetric(self, name: str, flag: bool) -> None:
        """Toggle parameter ``name``'s "symmetric about zero" flag via
        base (same error contract as :meth:`set_value` — chains to the
        owning node's hook, exactly like any other edit)."""
        self._before_edit(name)
        try:
            self.base[name].set_symmetric(flag)
        except ValidationError:
            self._after_failed_edit()
            raise

    def reset_auto(self, name: str) -> None:
        """Commit ``None`` on parameter ``name`` (the "↺ auto" button):
        the value reverts to blank, showing its derived default again."""
        self._before_edit(name)
        try:
            self.base.set(name, None)
        except ValidationError:
            self._after_failed_edit()
            raise

    def _before_edit(self, name: str) -> None:
        if self.on_before_edit is not None:
            self.on_before_edit(name)

    def _after_failed_edit(self) -> None:
        if self.on_edit_failed is not None:
            self.on_edit_failed()

    def refresh_structure(self, always: Iterable[str] = ()) -> None:
        """Recompute the visible-name set, the enabled-name set, and
        the port-groups tuple, emitting ``structureChanged`` when any
        of the three differs from the last render, then re-announce
        every row whose descriptor changed, plus every name in
        ``always`` unconditionally (:meth:`_emit_changed_rows`).

        The visible/enabled/groups triple can change with no parameter
        edit of their own -- a connect/disconnect on the selected node
        changes the input kind a ``visible_params`` override reads
        (SCHEMA § Plot relevance) and, on a ``shadows`` port,
        disables/re-enables the shadowed params (which gray their rows
        out, label and unit combo included -- hence a rebuild rather
        than a per-row update); a ⊕/⊖ exposure toggle changes the
        ``exposed`` flag on the affected
        :class:`~_pva.base.nodes.abc.PortGroup` (SCHEMA § parameter
        ports).  The row re-announce reaches domain refreshes too -- a
        selection-time or pass-time bounds/derived/choices update that
        touched no row's visibility (SCHEMA, "Interface refresh") still
        needs its editors refilled; when ``structureChanged`` also
        fires, the pane rebuilds the whole form anyway and the extra
        row emits are harmless (each row's updater simply refills with
        signals blocked).  ``always`` is ``_on_param_edit``'s edited
        row, or ``refresh_wired``'s wired-name tuple -- folded in here
        rather than announced by a separate direct call, so an edit or
        a wired refresh scans every row exactly once.
        ``GraphEditingController`` calls this (with no ``always``)
        after a connect/disconnect/exposure change on the currently
        selected node.
        """
        visible = self._visible_set()
        enabled = self._enabled_set()
        groups = (self.port_groups(), self.quiet_port_groups())
        if (
            visible != self._last_visible
            or enabled != self._last_enabled
            or groups != self._last_groups
        ):
            self._last_visible = visible
            self._last_enabled = enabled
            self._last_groups = groups
            self._emit("structureChanged")
        self._emit_changed_rows(always=always)

    def refresh_wired(self) -> None:
        """Re-announce every currently wired parameter's row after a
        completed evaluation pass (SCHEMA § parameter ports).

        ``Parameter.set_wired`` deliberately never fires the change
        hook (it runs on the evaluation worker thread) -- this is the
        separate, GUI-thread step that shows the freshly wired value
        (``GraphEditingController.on_pass_completed`` is the caller):
        :meth:`refresh_structure` with every wired name as ``always``
        re-announces each of those rows unconditionally (a connect/
        disconnect already refreshes the enabled-name set on its own,
        but a value-only change on an already-wired row needs this
        too), and any other row a pass-time domain refresh touched
        rides along with it.
        """
        self.refresh_structure(always=self.base.wired_names())

    def _emit_changed_rows(self, always: Iterable[str] = ()) -> None:
        """Emit ``parameterChanged`` for every row whose descriptor
        changed since the last announce, plus every name in ``always``
        unconditionally, updating the cached descriptor as it goes.

        A row can change with no edit of its own -- an edit's own
        ``_on_param_change`` hook narrowing a sibling's choices, a
        selection-time or pass-time domain refresh moving bounds or a
        derived default, or a pass wiring/unwiring a drive port -- and
        every one of those pathways ends up here so the pane's editors
        refill.  ``ParamRow`` is a frozen dataclass, so ``!=`` cheaply
        compares every rendered field (choices, value, bounds, derived,
        enabled, ...).
        """
        always_set = frozenset(always)
        for param in (*self.base.declared, *self.base.passthrough):
            row = self.row(param.name)
            if param.name in always_set or row != self._last_rows.get(param.name):
                self._last_rows[param.name] = row
                self._emit("parameterChanged", param.name)

    # -- base hook attachment --------------------------------------------------

    def _attach(self) -> None:
        """Chain onto ``ParameterSet.on_change``, preserving the node's
        own wiring (see module docstring)."""
        self._chain_hook(
            lambda: self.base._callback,  # noqa: SLF001 -- no public getter
            self.base.on_change,
            self._on_param_edit,
        )

    def _on_param_edit(self, param: Parameter) -> None:
        self.refresh_structure(always=(param.name,))

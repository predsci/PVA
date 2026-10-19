"""The Accumulator node: a bounded FIFO of pushed payloads.

SCHEMA (Datasets, Accumulator): a small stateful sink that collects up
to ``size`` distinct payloads pushed onto its ``x`` port and outputs
their concatenation.  Its canonical use is downstream of a Plotter's
``pick_point`` event port: each pick is a fresh
``dataset(stack)`` payload, and the Accumulator turns a stream of
one-at-a-time picks into a growing launch-point set for a Tracer.

:meth:`evaluate` always caches the current ``x`` payload (family-
checked against any held entries) in ``_last_input``, regardless of
the ``auto_push`` BOOL.  With ``auto_push`` on (the default), a
demand pull is *also* a push, exactly as before: if the cached
payload differs from the last stored entry it is appended (dropping
the oldest on overflow) -- this is what lets an event-edge feed (which
has no notion of "new value arrived", only "the payload changed")
accumulate correctly under the ordinary demand-driven pull instead of
needing a push-side hook into the Graph.  With ``auto_push`` off, the
held entries are left untouched by ``evaluate`` apart from the
capacity trim (which always runs, first, regardless of ``auto_push``);
the **Push** BUTTON
(:meth:`AccumulatorNode.handle_action`) appends the cached
``_last_input`` explicitly (duplicates allowed), and **Pop** drops the
newest entry.  A Pop also remembers the payload it dropped: the button
press dirties the node, and the re-evaluation that follows still sees
that same payload on the ``x`` edge -- without the memory, ``auto_push``
would append it straight back and Pop would be a no-op.  The
auto-push branch skips a payload value-equal to the popped one; the
memory clears as soon as a different payload arrives (or on Push /
Clear), so the next genuinely new pick accumulates as usual.

Entries are the node's identity (there are no ports to reconstruct them
from), so they persist with the session via the generic
:meth:`~_pva.base.nodes.abc.Node.persistent_state` sidecar hook,
exactly like a Snapshot's payload.  ``_last_input`` is *not* persisted
(it is a plain runtime cache, not identity) -- after a session load,
pressing Push before any evaluate raises; one evaluation (even one
that only re-caches, with ``auto_push`` off) populates it again.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, ClassVar

import numpy as np
from astropy import units as u

from .. import stacktime
from ..dataset import StackDataset, SurfaceDataset
from ..errors import EvaluationError, ValidationError
from ..mesh import MeshDataset
from ..params import Parameter, ParameterSet, ParamKind
from ..primitives import Array, Number
from ..quantity import to_unit
from ..registries import register_node
from .abc import Kind, Node, Port

__all__ = ["AccumulatorNode"]


def _arrays_equal(a: object, b: object) -> bool:
    """``np.array_equal`` that treats NaN as equal to NaN, so a
    NaN-padded line stack equals itself; non-numeric dtypes (where
    ``isnan`` is undefined) fall back to the plain comparison."""
    try:
        return bool(np.array_equal(a, b, equal_nan=True))
    except TypeError:
        return bool(np.array_equal(a, b))


def payload_equal(a: object, b: object) -> bool:
    """True iff ``a`` and ``b`` are value-equal accumulator entries.

    Same type, same units, and NaN-equal array equality
    (:func:`_arrays_equal`) on the underlying arrays (points / values
    for a stack, faces too for a surface; the bare array for an Array;
    the scalar for a Number; point count, cell count, points, and every
    point array for a `MeshDataset`) -- NaN-equal so a NaN-padded line
    stack equals itself. Used to decide whether a freshly pulled
    payload is genuinely new (SCHEMA, Accumulator: pushing dedupes
    against the *last* entry only).
    """
    if type(a) is not type(b):
        return False
    if isinstance(a, MeshDataset):
        if a.n_points != b.n_points or a.n_cells != b.n_cells:
            return False
        if dict(a.units) != dict(b.units):
            return False
        if not _arrays_equal(np.asarray(a.mesh.points), np.asarray(b.mesh.points)):
            return False
        if set(a.mesh.point_data) != set(b.mesh.point_data):
            return False
        return all(
            _arrays_equal(
                np.asarray(a.mesh.point_data[name]),
                np.asarray(b.mesh.point_data[name]),
            )
            for name in a.mesh.point_data
        )
    if isinstance(a, StackDataset):
        if a.r.unit != b.r.unit or a.t.unit != b.t.unit or a.p.unit != b.p.unit:
            return False
        if not (
            _arrays_equal(a.r.value, b.r.value)
            and _arrays_equal(a.t.value, b.t.value)
            and _arrays_equal(a.p.value, b.p.value)
        ):
            return False
        if set(a.values) != set(b.values):
            return False
        for name, qa in a.values.items():
            qb = b.values[name]
            if qa.unit != qb.unit or not _arrays_equal(qa.value, qb.value):
                return False
        if (a.time is None) != (b.time is None):
            return False
        if a.time is not None and not _arrays_equal(a.time.value, b.time.value):
            return False
        return not isinstance(a, SurfaceDataset) or _arrays_equal(a.faces, b.faces)
    if isinstance(a, Array):
        return a.quantity.unit == b.quantity.unit and _arrays_equal(
            a.quantity.value, b.quantity.value
        )
    if isinstance(a, Number):
        return (
            a.quantity.unit == b.quantity.unit and a.quantity.value == b.quantity.value
        )
    return False


def _concat_stacks(entries: list[StackDataset]) -> StackDataset:
    """Concatenate stack-family entries into a plain ``StackDataset``,
    flattening each entry's point and value arrays first (SCHEMA §
    Accumulator: stacks concatenate "by points") -- this is what lets a
    ragged ``FieldLines`` (differing line/point counts) or a ``(k,)``
    pick stack concatenate alongside an ``(M, N)`` FieldLines entry.
    Surfaces concatenate as plain stacks too (faces do not survive a
    point-count change, SCHEMA § Datasets).

    Raises
    ------
    EvaluationError
        If the entries carry different value-array names.  Bare, with
        no node id (a free function, matching :func:`launch_points_from`'s
        pattern) -- the caller wraps it via ``self._fail``.
    """
    first = entries[0]
    names = set(first.values)
    for entry in entries[1:]:
        if set(entry.values) != names:
            raise EvaluationError(
                "entries carry mismatched value arrays; "
                f"{sorted(names)} vs {sorted(entry.values)}"
            )
    order, time = stacktime.concat_with_time(entries)
    r_unit, t_unit, p_unit = first.r.unit, first.t.unit, first.p.unit
    r = np.concatenate(
        [to_unit(e.r, r_unit).value.reshape(-1) for e in entries], axis=0
    )[order]
    t = np.concatenate(
        [to_unit(e.t, t_unit).value.reshape(-1) for e in entries], axis=0
    )[order]
    p = np.concatenate(
        [to_unit(e.p, p_unit).value.reshape(-1) for e in entries], axis=0
    )[order]
    values: dict[str, u.Quantity] = {}
    for name in first.values:
        unit = first.values[name].unit
        concatenated = np.concatenate(
            [to_unit(e.values[name], unit).value.reshape(-1) for e in entries],
            axis=0,
        )
        values[name] = u.Quantity(concatenated[order], unit)
    return StackDataset(
        u.Quantity(r, r_unit),
        u.Quantity(t, t_unit),
        u.Quantity(p, p_unit),
        values,
        time=time,
    )


def _concat_arrays(entries: list[Array]) -> Array:
    """Concatenate Array entries along axis 0, converting each to the
    first entry's unit."""
    unit = entries[0].quantity.unit
    data = np.concatenate([to_unit(e.quantity, unit).value for e in entries], axis=0)
    return Array(u.Quantity(data, unit))


def _concat_numbers(entries: list[Number]) -> Array:
    """Numbers become a 1-D Array, one entry per pushed value."""
    unit = entries[0].quantity.unit
    data = np.array([to_unit(e.quantity, unit).value for e in entries])
    return Array(u.Quantity(data, unit))


def _family(payload: object) -> str:
    """The push family bucket ``payload`` belongs to.

    Entries must share one family across a session -- an ``x`` rewire
    to a different family (a stack source swapped for an Array source,
    say) is a clear error, not a silent corruption of the held entries
    (:meth:`AccumulatorNode.evaluate`).
    """
    if isinstance(payload, StackDataset):
        return "dataset(stack)"
    if isinstance(payload, Array):
        return "primitive(array)"
    if isinstance(payload, Number):
        return "primitive(number)"
    return type(payload).__name__


@register_node(
    family="datasets",
    icon="mdi6.tray-arrow-down",
    menu_path=("Datasets", "Accumulator"),
    name="Accumulator",
)
class AccumulatorNode(Node):
    """``[x: dataset(stack) | dataset(surface) | primitive] -> same`` --
    a bounded FIFO of pushed payloads, concatenated on output.

    Params: ``size`` (INT, default 5, minimum 1 -- the ring capacity;
    blank also defaults to 5), ``auto_push`` (BOOL, default True --
    whether a demand pull also pushes, the historical behavior), and
    three BUTTONs -- ``push``, ``pop``, ``clear`` -- via
    :meth:`handle_action`.  Cache policy is pinned ``'always'``
    (Snapshot precedent: the entries *are* the node's identity, not a
    derived, freely-droppable cache).
    """

    __slots__ = ("_entries", "_last_input", "_popped")

    #: Pinned cache policy (Snapshot precedent): the entries *are* the
    #: node's identity, not a derived, freely-droppable cache.
    cache_policy_pinned: ClassVar[str | None] = "always"
    #: A template may still capture an Accumulator with held entries --
    #: it saves as a fresh, empty instance, the entries discarded
    #: (SCHEMA § Saved groups).
    template_state: ClassVar[str] = "discard"

    def __init__(self, title: str | None = None) -> None:
        self._entries: list[Any] = []
        #: The last payload seen on ``x`` (family-checked), cached by
        #: every :meth:`evaluate` call regardless of ``auto_push`` --
        #: what the **Push** BUTTON appends.  ``None`` while nothing
        #: has been evaluated yet (not persisted -- see the module
        #: docstring).
        self._last_input: Any = None
        #: The payload the most recent **Pop** dropped, which the
        #: auto-push branch refuses to re-append while it is still the
        #: payload on ``x`` (see the module docstring).  ``None`` when
        #: no pop is pending.
        self._popped: Any = None
        super().__init__(title)

    def declare_ports(self) -> Iterable[Port]:
        return (
            Port(
                "x",
                (
                    Kind("dataset", "stack"),
                    Kind("dataset", "surface"),
                    Kind("primitive", "array"),
                    Kind("primitive", "number"),
                ),
                doc="Value to append on each arrival",
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter("size", ParamKind.INT, 5, minimum=1, label="Capacity"),
                Parameter("auto_push", ParamKind.BOOL, True, label="Auto push"),
                Parameter("push", ParamKind.BUTTON, label="Push"),
                Parameter("pop", ParamKind.BUTTON, label="Pop"),
                Parameter("clear", ParamKind.BUTTON, label="Clear"),
            )
        )

    @property
    def capacity(self) -> int:
        """The ring capacity (the ``size`` parameter; blank defaults to
        5, mirroring the declared default)."""
        value = self.params["size"].value
        return 5 if value is None else int(value)

    @property
    def entries(self) -> tuple[Any, ...]:
        """The currently held entries, oldest first."""
        return tuple(self._entries)

    def output_kind(self) -> Kind:
        """Mirrors the first held entry's family: ``dataset(stack)``
        while empty or holding stacks/surfaces (concatenation always
        drops faces -- SCHEMA § Datasets), ``primitive(array)`` for
        arrays and numbers (a Number's concatenation is a 1-D array)."""
        if not self._entries:
            return Kind("dataset", "stack")
        first = self._entries[0]
        if isinstance(first, StackDataset):
            return Kind("dataset", "stack")
        return Kind("primitive", "array")

    def evaluate(self, inputs: dict[str, object]) -> object:
        """Cache the current ``x`` payload, push it if ``auto_push`` is
        on and it is new, then return the concatenation of every held
        entry.

        Trims to :attr:`capacity` unconditionally before considering
        the incoming payload, so lowering ``size`` takes effect on the
        very next demand rather than only on the next push.
        The incoming payload is always family-checked and cached into
        ``_last_input`` -- even with ``auto_push`` off -- so a
        subsequent **Push** action appends a value that is guaranteed
        compatible with any held entries.  A payload value-equal to the
        one a **Pop** just dropped is never auto-pushed (that would undo
        the pop on the very next demand); any other payload clears that
        memory.

        Raises
        ------
        EvaluationError
            If no entry has ever been pushed ("accumulator is empty"),
            the held stack entries disagree in value-array names, or
            the incoming payload's family differs from the held
            entries'.
        """
        cap = self.capacity
        if len(self._entries) > cap:
            del self._entries[: len(self._entries) - cap]
        if "x" in inputs:
            payload = inputs["x"]
            if self._entries and _family(payload) != _family(self._entries[-1]):
                self._fail(
                    "the 'x' port now carries "
                    f"{_family(payload)} entries but the accumulator holds "
                    f"{_family(self._entries[-1])} ones -- clear before "
                    "switching families"
                )
            self._last_input = payload
            if self._popped is not None and not payload_equal(payload, self._popped):
                self._popped = None
            if (
                self.params["auto_push"].value
                and self._popped is None
                and (not self._entries or not payload_equal(payload, self._entries[-1]))
            ):
                self._entries.append(payload)
                overflow = len(self._entries) - cap
                if overflow > 0:
                    del self._entries[:overflow]
        if not self._entries:
            self._fail(
                "accumulator is empty -- push a payload onto 'x' first, "
                "or press Push"
            )
        first = self._entries[0]
        if isinstance(first, StackDataset):
            try:
                return _concat_stacks(self._entries)
            except EvaluationError as exc:
                self._fail(str(exc), cause=exc)
        if isinstance(first, Array):
            return _concat_arrays(self._entries)
        if isinstance(first, Number):
            return _concat_numbers(self._entries)
        self._fail(  # pragma: no cover -- unreachable via the port
            f"cannot accumulate {type(first).__name__}"
        )

    # -- actions -------------------------------------------------------

    def handle_action(self, name: str) -> None:
        """Dispatch a BUTTON press: **push**, **pop**, or **clear**.

        Raises
        ------
        ValidationError
            For any other action name (delegated to the base class),
            for **push** with nothing cached yet, or for **pop** on an
            empty accumulator.
        """
        actions = {
            "push": self._do_push,
            "pop": self._do_pop,
            "clear": self._do_clear,
        }
        method = actions.get(name)
        if method is None:
            super().handle_action(name)
            return
        method()

    def _do_push(self) -> None:
        """Append ``_last_input`` (duplicates allowed), trimming to
        :attr:`capacity` on overflow."""
        if self._last_input is None:
            raise ValidationError("nothing to push -- evaluate first")
        self._popped = None
        self._entries.append(self._last_input)
        overflow = len(self._entries) - self.capacity
        if overflow > 0:
            del self._entries[:overflow]

    def _do_pop(self) -> None:
        """Drop the newest held entry, remembering it so the follow-up
        re-evaluation does not auto-push it straight back."""
        if not self._entries:
            raise ValidationError("accumulator is empty")
        self._popped = self._entries.pop()

    def _do_clear(self) -> None:
        """Drop every held entry."""
        self._popped = None
        self._entries.clear()

    # -- persistent state (session sidecar) -----------------------------

    def persistent_state(self) -> Any:
        """The held entries, or ``None`` while empty (nothing to
        persist -- matches ``_node_entry``'s "write only if non-None"
        rule, ``base/session.py``)."""
        return list(self._entries) if self._entries else None

    def restore_state(self, state: Any) -> None:
        """Restore a previously saved entry list, or clear to empty
        when ``state`` is ``None`` (:meth:`persistent_state`'s
        "nothing held" encoding -- a session load never calls this
        with ``None`` since a missing ``_state`` key just skips the
        call entirely, but an in-place Undo/Redo restore after a
        **Clear** does, comparing directly against the live
        :meth:`persistent_state`)."""
        self._entries = list(state) if state is not None else []

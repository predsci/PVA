"""The Vector Field engine: three scalar reader handles promoted to one
canonical vector grid (SCHEMA, Generators > Vector Field).

:class:`VectorFieldEngine` wraps exactly three member reader handles --
one each for the r, theta, and phi components (a plain
:class:`~_pva.base.engines.reader.ReaderEngine`, or a
:class:`~_pva.base.engines.fileset.FileSetEngine` resolved to one
quantity) -- sharing one physical grid: it validates that every member
reports the same rank and elementwise-close axis domains (its own
``rtol`` -- Vector Field never consults the global ``align.rtol``
live setting; see :class:`~_pva.base.nodes.generators.VectorFieldNode`'s
own ``tolerance`` param), then merges their value arrays into one
:class:`~_pva.base.dataset.GridDataset` on every materialization call
-- scales come from the ``r`` member, values from every member, always
under the canonical :data:`~_pva.base.dataset.VECTOR_COMPONENTS` keys:
port order alone defines which member becomes which component, with no
name-suffix heuristics.

Same currency/subtype as a single-file reader (``generator(reader)``,
``subtype = "reader"``): a Vector Field handle is a drop-in alternative
wherever a Read node's ``reader`` port already accepts one -- windows
forward to every member, ``remesh`` is always forced True (per-member
mesh staggering is meaningless once the three members are merged onto
one grid), and a shared :class:`~_pva.base.timeaxis.TimeAxis` (when any
member is a directory set) selects which sequence each fileset member
reads.

Memory note: the merge references each member's own materialized
arrays directly (no copies), so the working set at any one merge is
three member slices plus the merged result.
:meth:`VectorFieldEngine.dispose` drops only its own references;
member engines are owned by their upstream generator nodes and are
never disposed here.

Tolerance: against a real MAS
triplet (three separately-staggered field components of one model run)
the remeshed grids agree in shape and in lo/hi, but psi_io's own remesh
puts each staggered variable on its own independently-averaged mesh --
observed elementwise differences up to ~2e-4 relative on r, ~2e-3 on
theta, well past the shipped ``align.rtol`` (1e-5) global default.
Rather than loosen that global setting (used everywhere else for
genuine misalignment detection), Vector Field owns its own ``rtol``
(:class:`~_pva.base.nodes.generators.VectorFieldNode`'s ``tolerance``
param, default 1e-2), applied to both the build-time per-axis domain
check and the merge-time per-call scale cross-check.
"""

from __future__ import annotations

import os
from typing import Any, ClassVar, NamedTuple

import numpy as np
from astropy import units as u

from ..align import scales_close
from ..dataset import VECTOR_COMPONENTS, GridDataset
from ..errors import EngineError, ValidationError
from ..primitives import Array
from ..quantity import to_unit
from ..registries import register_engine
from ..summary import ComponentSummary, PayloadSummary
from ..timeaxis import TimeAxis
from .abc import Engine
from .fileset import FileSetEngine
from .reader import AxisDomain, ReaderEngine
from .table import TableEngine

__all__ = ["Member", "VectorFieldEngine"]

#: The three port slots, in canonical order -- parallel to
#: :data:`~_pva.base.dataset.VECTOR_COMPONENTS`.
_SLOTS: tuple[str, str, str] = ("r", "t", "p")


class Member(NamedTuple):
    """One wired member of a Vector Field: an upstream engine handle
    plus its port edge's own component selection (a fileset quantity
    drag, or ``None`` for a plain reader)."""

    handle: Engine
    component: str | None


def _member_value_name(handle: Engine, component: str | None) -> str:
    """The one value name ``handle`` contributes: a
    :class:`~_pva.base.engines.fileset.FileSetEngine`'s resolved
    quantity name, or a plain reader's own single
    :attr:`~_pva.base.engines.reader.ReaderEngine.value_names` entry.

    Raises
    ------
    EngineError
        If ``handle`` is a fileset with no ``value_names`` (should not
        happen -- callers already probe grid-only), or a plain reader
        reporting anything but exactly one value name.
    """
    if isinstance(handle, FileSetEngine):
        return handle.resolve_quantity(component)
    names = tuple(getattr(handle, "value_names", ()))
    if len(names) != 1:
        raise EngineError(
            f"vector field: a plain reader/fileset member must contribute "
            f"exactly one value name; got {len(names)}"
        )
    return names[0]


def _member_label(handle: Engine, component: str | None) -> str:
    """A cheap (no I/O), human-readable label for one member -- the
    :class:`~_pva.base.summary.ComponentSummary` caption
    (:meth:`VectorFieldEngine.summary`) and error messages naming a
    member."""
    if isinstance(handle, ReaderEngine):
        return os.path.basename(str(handle.file.path))
    if isinstance(handle, FileSetEngine):
        quantities = handle.spec.quantities
        quantity = component or (quantities[0] if len(quantities) == 1 else "?")
        return handle.spec.pattern.replace("{var}", quantity)
    return type(handle).__name__


def _member_domains(handle: Engine, component: str | None) -> tuple[AxisDomain, ...]:
    """One member's remeshed axis domains, resolved against its own
    ``component`` -- a :class:`~_pva.base.engines.fileset.
    FileSetEngine`'s bare ``axis_domains()`` always answers for its
    *first configured* quantity (its own "undetermined quantity"
    interface-refresh convenience), which is wrong here whenever the
    member's actually-resolved quantity is a different one."""
    if isinstance(handle, FileSetEngine):
        quantity = handle.resolve_quantity(component)
        return handle.sub(quantity).axis_domains(remesh=True)
    return handle.axis_domains(remesh=True)


#: VectorFieldEngine's own default relative tolerance -- deliberately
#: looser than ``align.DEFAULT_RTOL``
#: (1e-5): a real MAS triplet's independently-remeshed member grids
#: legitimately differ by ~1e-3 elementwise (module docstring).
_DEFAULT_RTOL: float = 1e-2

#: The fileset-member time-axis agreement check's own, fixed, tight
#: tolerance -- deliberately independent of the configurable ``rtol``
#: above (scoped to spatial mesh comparisons only): a
#: genuinely different time origin/spacing must still be caught even
#: after ``rtol`` has been raised to accommodate mesh staggering.
_TIME_AXIS_RTOL: float = 1e-9


@register_engine("vector_field")
class VectorFieldEngine(Engine):
    """Three scalar reader handles promoted to one canonical vector
    grid (module docstring).

    Parameters
    ----------
    r, t, p : Member
        The three wired ports' own members, one scalar reader each --
        a plain reader, or a directory set resolved to one quantity.
        Each must contribute exactly one value name; a
        :class:`VectorFieldEngine` member is refused outright (a
        Vector Field cannot itself feed another Vector Field).
    rtol : float, optional
        The relative tolerance for both the build-time per-axis domain
        check and the merge-time per-call scale cross-check (module
        docstring, "Tolerance") -- Vector Field's own setting, never
        the global ``align.rtol`` live policy. Default
        :data:`_DEFAULT_RTOL` (1e-2).

    Raises
    ------
    EngineError
        At :meth:`build`: an unsupported/table/nested-Vector-Field
        member, a rank or axis-domain mismatch, or a fileset
        time-axis mismatch.
    """

    __slots__ = (
        "_members",
        "_rtol",
        "_member_names",
        "_time_axis",
        "_mode",
    )

    subtype: ClassVar[str] = "reader"

    def __init__(
        self,
        r: Member,
        t: Member,
        p: Member,
        *,
        rtol: float = _DEFAULT_RTOL,
    ) -> None:
        super().__init__()
        self._members: tuple[Member, Member, Member] = (r, t, p)
        self._rtol = float(rtol)
        #: Each member's own resolved value name, parallel to
        #: ``_members``/``_SLOTS``.
        self._member_names: tuple[str, str, str] = ("", "", "")
        self._time_axis: TimeAxis | None = None
        self._mode: str = "raw"

    # -- lifecycle -------------------------------------------------------

    def build(self) -> None:
        if self._built:
            return
        members = self._members

        by_slot: dict[str, Member] = dict(zip(_SLOTS, members))
        member_names: list[str] = []
        domains_list: list[tuple[AxisDomain, ...]] = []
        modes: list[str] = []
        time_axes: list[tuple[str, TimeAxis]] = []
        for slot, member in zip(_SLOTS, members):
            handle = member.handle
            label = _member_label(handle, member.component)
            if isinstance(handle, VectorFieldEngine):
                raise EngineError(
                    f"vector field: port {slot!r} is itself a vector field; "
                    "wire a scalar reader"
                )
            if isinstance(handle, TableEngine):
                raise EngineError(
                    f"vector field: port {slot!r} ({label}) is a table "
                    "reader; tables carry no windowing and cannot merge into "
                    "a vector field"
                )
            if isinstance(handle, FileSetEngine) and not isinstance(
                handle.probe(member.component), ReaderEngine
            ):
                raise EngineError(
                    f"vector field: port {slot!r} ({label}): vector field "
                    "supports grid readers only; got a table/geometry file "
                    "set"
                )
            # A plain reader-shaped member takes no component -- only
            # a FileSetEngine's quantity dot does.
            if not isinstance(handle, FileSetEngine) and member.component is not None:
                raise EngineError(
                    f"vector field: port {slot!r} ({label}) is a plain "
                    "reader; it takes no component"
                )
            member_names.append(_member_value_name(handle, member.component))
            domains_list.append(_member_domains(handle, member.component))
            modes.append(handle.mode)
            axis = getattr(handle, "time_axis", None)
            if axis is not None:
                time_axes.append((slot, axis))

        ranks = {len(d) for d in domains_list}
        if len(ranks) != 1:
            raise EngineError(
                f"vector field: members disagree in rank: "
                f"{[len(d) for d in domains_list]}"
            )
        rtol = self._rtol
        ref_domains = domains_list[0]
        ref_label = _member_label(members[0].handle, members[0].component)
        for slot, member, domains in zip(_SLOTS[1:], members[1:], domains_list[1:]):
            label = _member_label(member.handle, member.component)
            for ref_d, d in zip(ref_domains, domains):
                if not _domains_close(ref_d, d, rtol):
                    raise EngineError(
                        f"vector field: port {slot!r} ({label}) axis "
                        f"{ref_d.name} has {d.size} points; port 'r' "
                        f"({ref_label}) has {ref_d.size} -- enable matching "
                        "remesh/resolution"
                    )

        if time_axes:
            first_slot, first_axis = time_axes[0]
            first_member = by_slot[first_slot]
            first_label = _member_label(first_member.handle, first_member.component)
            for slot, axis in time_axes[1:]:
                member = by_slot[slot]
                label = _member_label(member.handle, member.component)
                # Deliberately not `rtol` (the spatial mesh tolerance,
                # scoped to the axis-domain and merge-time scale
                # checks only): two members' time axes
                # either share the same on-disk sequence->time mapping
                # or they don't -- a member genuinely offset by, say, a
                # different `t0` must still be caught even after
                # `rtol` has been raised to accommodate mesh
                # staggering.
                same = axis.sequences == first_axis.sequences and np.allclose(
                    axis.mjd, first_axis.mjd, rtol=_TIME_AXIS_RTOL, atol=0.0
                )
                if not same:
                    raise EngineError(
                        f"vector field: port {slot!r} ({label}) time axis "
                        f"does not match port {first_slot!r} ({first_label})"
                    )
            self._time_axis = first_axis
        else:
            self._time_axis = None

        self._member_names = tuple(member_names)  # type: ignore[assignment]
        self._mode = "mas" if modes and all(m == "mas" for m in modes) else "raw"
        self._built = True

    def dispose(self) -> None:
        """Drop this handle's own built-state references. Member
        engines are owned by their upstream generator nodes and are
        never disposed here (module docstring); safe to call twice."""
        self._member_names = ("", "", "")
        self._time_axis = None
        self._mode = "raw"
        self._built = False

    # -- structure -------------------------------------------------------

    @property
    def members(self) -> tuple[Member, Member, Member]:
        """The wired ``(r, t, p)`` members."""
        return self._members

    @property
    def value_names(self) -> tuple[str, str, str]:
        """Always :data:`~_pva.base.dataset.VECTOR_COMPONENTS`."""
        if not self._built:
            self.build()
        return VECTOR_COMPONENTS

    @property
    def rtol(self) -> float:
        """The relative tolerance this handle validates/merges member
        scales at (module docstring, "Tolerance")."""
        return self._rtol

    @property
    def mode(self) -> str:
        """``'mas'`` iff every member is mas-mode; ``'raw'`` otherwise."""
        if not self._built:
            self.build()
        return self._mode

    @property
    def model(self) -> str:
        """The ``r`` member's own PsiData model."""
        if not self._built:
            self.build()
        return self._members[0].handle.model

    @property
    def rank(self) -> int:
        """The shared (validated) axis rank."""
        return len(self.axis_domains())

    @property
    def time_axis(self) -> TimeAxis | None:
        """The shared fileset time axis, or ``None`` when every member
        is a plain (static) reader."""
        if not self._built:
            self.build()
        return self._time_axis

    @property
    def sequences(self) -> tuple[int, ...] | None:
        """:attr:`time_axis`'s on-disk sequence numbers, or ``None``."""
        axis = self.time_axis
        return axis.sequences if axis is not None else None

    @property
    def n_sequences(self) -> int:
        """The number of shared sequences (0 when untimed)."""
        axis = self.time_axis
        return axis.n if axis is not None else 0

    def axis_domains(
        self, target: str | None = None, *, remesh: bool = True
    ) -> tuple[AxisDomain, ...]:
        """The ``r`` member's own remeshed axis domains (``remesh`` is
        accepted for interface symmetry with :class:`~_pva.base.
        engines.reader.ReaderEngine` but ignored -- Vector Field always
        remeshes every member, module docstring)."""
        if not self._built:
            self.build()
        first = self._members[0]
        return _member_domains(first.handle, first.component)

    # -- materialization ---------------------------------------------------

    def call(
        self,
        routine_name: str,
        *,
        sequence: int | None = None,
        members: tuple[str, ...] | None = None,
        **kwargs: Any,
    ) -> GridDataset | Array:
        """Run one materialization, merged across every (or a selected
        subset of) the three canonical components.

        Parameters
        ----------
        routine_name : {'readall', 'slice', 'vslice', 'interpolate'}
        sequence : int, optional
            The shared on-disk sequence to read from every fileset
            member (required whenever :attr:`time_axis` is not
            ``None``); ignored by plain/static members.
        members : sequence of str, optional
            Restrict the output to these canonical names (default:
            every name, :attr:`value_names`).
        **kwargs
            Forwarded windowing kwargs (``r``/``t``/``p``, ``scales``
            for windowed routines; ``points`` for ``interpolate``).

        Raises
        ------
        EngineError
            Unknown routine/member name, a fileset member with no
            ``sequence`` given, a scale mismatch after merge, or a
            mixed-unit ``scales=False``/``interpolate`` merge.
        """
        if not self._built:
            self.build()
        if routine_name == "interpolate":
            return self._call_interpolate(kwargs, members, sequence)
        if routine_name not in ("readall", "slice", "vslice"):
            raise EngineError(f"vector_field has no routine {routine_name!r}")
        selected = tuple(members) if members is not None else VECTOR_COMPONENTS
        if not selected:
            raise EngineError("vector field: 'members' selects no value name")
        unknown = [n for n in selected if n not in VECTOR_COMPONENTS]
        if unknown:
            raise EngineError(
                f"vector field: unknown member name(s) {unknown}; expected "
                f"one of {VECTOR_COMPONENTS}"
            )
        want_scales = bool(kwargs.pop("scales", True))
        windowed_kwargs = dict(kwargs)
        windowed_kwargs["remesh"] = True
        windowed_kwargs["scales"] = True  # always fetched internally, merged below

        rtol = self._rtol  # hoisted out of the per-member/per-axis loop below
        merged_values: dict[str, u.Quantity] = {}
        ref_scales: tuple[u.Quantity, u.Quantity, u.Quantity] | None = None
        ref_label = ""
        for slot, canonical, member, local_name in zip(
            _SLOTS, VECTOR_COMPONENTS, self._members, self._member_names
        ):
            if canonical not in selected:
                continue
            label = _member_label(member.handle, member.component)
            result = self._materialize_member(
                slot, member, routine_name, sequence, windowed_kwargs
            )
            if not isinstance(result, GridDataset):
                raise EngineError(
                    f"vector field: port {slot!r} ({label}) did not return "
                    "a grid"
                )
            if ref_scales is None:
                ref_scales = result.scales
                ref_label = label
            else:
                for axis_name, ra, rb in zip(("r", "t", "p"), ref_scales, result.scales):
                    if not scales_close(ra, rb, rtol=rtol):
                        raise EngineError(
                            f"vector field: port {slot!r} ({label}) axis "
                            f"{axis_name} scale does not match port 'r' "
                            f"({ref_label}) after merge -- raise the Vector "
                            "Field's Scale tolerance or match the members' "
                            "meshes"
                        )
            merged_values[canonical] = result.values[local_name]

        assert ref_scales is not None  # `selected` is non-empty by construction
        grid = GridDataset(ref_scales[0], ref_scales[1], ref_scales[2], merged_values)
        if want_scales:
            return grid
        unit0 = next(iter(grid.values.values())).unit
        try:
            stacked = np.stack(
                [to_unit(q, unit0).value for q in grid.values.values()]
            )
        except ValidationError as exc:
            raise EngineError(
                f"vector field: scales=False requires every value to share "
                f"one unit: {exc}"
            ) from exc
        return Array(u.Quantity(stacked, unit0))

    def _materialize_member(
        self,
        slot: str,
        member: Member,
        routine_name: str,
        sequence: int | None,
        kwargs: dict[str, Any],
    ) -> Any:
        """One member's windowed read, keying the ``sequence``
        forwarding on its own engine kind (only a fileset consumes
        ``sequence``)."""
        handle = member.handle
        label = _member_label(handle, member.component)
        if isinstance(handle, FileSetEngine):
            if sequence is None:
                raise EngineError(
                    f"vector field: time step required (port {slot!r} "
                    f"({label!r}) is a directory set)"
                )
            quantity = handle.resolve_quantity(member.component)
            return handle.call(routine_name, quantity=quantity, sequence=sequence, **kwargs)
        return handle.call(routine_name, **kwargs)

    def _call_interpolate(
        self,
        kwargs: dict[str, Any],
        members: tuple[str, ...] | None,
        sequence: int | None,
    ) -> Array:
        """``points`` interpolation, merged into one ``(N, npts)``
        Array -- every selected member must share one unit."""
        selected = tuple(members) if members is not None else VECTOR_COMPONENTS
        unknown = [n for n in selected if n not in VECTOR_COMPONENTS]
        if unknown:
            raise EngineError(
                f"vector field: unknown member name(s) {unknown}; expected "
                f"one of {VECTOR_COMPONENTS}"
            )
        rows: list[u.Quantity] = []
        unit0: u.UnitBase | None = None
        for slot, canonical, member in zip(_SLOTS, VECTOR_COMPONENTS, self._members):
            if canonical not in selected:
                continue
            result = self._materialize_member(
                slot, member, "interpolate", sequence, dict(kwargs)
            )
            arr = result.quantity if isinstance(result, Array) else result
            if unit0 is None:
                unit0 = arr.unit
            else:
                try:
                    arr = to_unit(arr, unit0)
                except ValidationError as exc:
                    raise EngineError(
                        f"vector field: interpolate requires every value to "
                        f"share one unit: {exc}"
                    ) from exc
            rows.append(arr)
        if not rows:
            raise EngineError("vector field: no member selected for interpolate")
        stacked = np.stack([r.value for r in rows])
        assert unit0 is not None
        return Array(u.Quantity(stacked, unit0))

    # -- description -------------------------------------------------------

    def summary(self) -> PayloadSummary | None:
        """One ``value`` component per canonical name; ``None``
        before :meth:`build`."""
        if not self._built:
            return None
        caption = "vector field · vector"
        if self._time_axis is not None:
            caption += f" · {self.n_sequences} steps"
        domains = self.axis_domains()
        shape = tuple(d.size for d in domains)
        components: list[ComponentSummary] = []
        for canonical, member in zip(VECTOR_COMPONENTS, self._members):
            label = _member_label(member.handle, member.component)
            components.append(
                ComponentSummary(
                    name=canonical,
                    role="value",
                    shape=shape,
                    dtype="",
                    unit="",
                    caption=label,
                )
            )
        return PayloadSummary(
            kind="vector_field", caption=caption, components=tuple(components)
        )


def _isclose(a: float, b: float, rtol: float) -> bool:
    return abs(a - b) <= rtol * max(abs(a), abs(b), 1e-300)


def _domains_close(ref: AxisDomain, other: AxisDomain, rtol: float) -> bool:
    """Whether two members' same-axis domains agree: equal size,
    and (unit-converted, when both carry a unit) elementwise-close
    lo/hi -- ``True`` when either side carries no value range at all
    (nothing to compare, e.g. a raw-mode axis with no scale)."""
    if ref.size != other.size:
        return False
    if ref.lo is None or other.lo is None:
        return True
    lo, hi = other.lo, other.hi
    if ref.unit is not None and other.unit is not None:
        try:
            lo = float(u.Quantity(lo, other.unit).to_value(ref.unit))
            hi = float(u.Quantity(hi, other.unit).to_value(ref.unit))
        except u.UnitConversionError:
            return False
    return _isclose(ref.lo, lo, rtol) and _isclose(ref.hi, hi, rtol)

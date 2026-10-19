"""Generator nodes: the Tracer, the Spacecraft, and Vector Field.

SCHEMA (Generators): a generator wraps an engine and yields exactly one
payload — its **engine handle**.  Data enters the graph only through
the downstream Materializer nodes (``base/nodes/materializers.py``)
that consume the handle, or through an engine-composing Generator.  A
generator's parameters are its **engine configuration**; editing one
dirties every descendant (the materializers rerun on the next demand),
and identity-defining edits additionally rebuild the engine.

The Reader family (MAS File / POT3D File / Custom 3D File / Map File /
LongLat File / HDF 1D File / Table HDF / Table CSV / Table DAT) lives
in ``base/nodes/readers.py`` instead — each one now holds its own
file path directly (the
former ``FileNode`` primitive's whole surface, folded in via
``readers.py``'s ``_FileSourceMixin``) rather than requiring an
upstream File primitive wired into a ``file`` port.

Tracer (``[br, bt, bp: generator(reader)] -> generator(tracer)``)
    Wraps the persistent mapfl subprocess
    (:class:`~_pva.base.engines.tracer.TracerEngine`); each port
    accepts a MAS reader handle (:class:`~_pva.base.engines.reader.
    ReaderEngine` with ``model == 'mas'`` -- the only mode/model
    combination mapfl can trace) and adopts its underlying file path
    (never data) for the subprocess.  The Tracer's parameter section is
    the **mapfl params dict** (the ``DEFAULT_PARAMS`` passthrough
    layer, sparse overrides only): ``evaluate`` pushes the current
    overrides onto the engine (no subprocess restart), so an edit
    dirties downstream and the next trace runs with the new values.

Spacecraft (``[] -> generator(spacecraft)``)
    The one **root generator** (SCHEMA) besides the Reader family: no
    ports, no primitives — its identity is the ``spacecraft`` CHOICE
    (resolved through the vendored ``SCKEYS`` registry) plus a *time
    definition* (``sampling`` -- SCHEMA: ``all`` / ``linspace`` /
    ``geomspace`` / ``explicit``, a `~_pva.base.timeaxis.SampleSpec`)
    and, when the spacecraft has an in-situ archive, a ``quantities``
    MULTICHOICE.  Trajectories enter the graph through the
    ``base/nodes/materializers.py`` **Spacecraft Read** node, one drag
    per addressable dot (the ``ephemeris`` dot, or one quantity dot).
    The former per-purpose Fetch Ephemeris / Fetch In
    Situ Data materializers were merged into that single Read node -- the *time
    definition* now lives on the generator (selecting which already-
    fetched hourly rows exist at all, shared by every dot), and Read's
    own ``time_mode`` only narrows *within* that already-selected set.

Vector Field (``[r, t, p: generator(reader)] -> generator(reader)``)
    Wraps :class:`~_pva.base.engines.vector_field.VectorFieldEngine`:
    three scalar reader handles (each a plain reader, or a directory
    set resolved to one quantity) merged onto one shared grid, always
    under the canonical ``VECTOR_COMPONENTS`` keys -- port order alone
    defines which member becomes which component, with no name-suffix
    heuristics.  Reuses Read (SCHEMA) rather than a dedicated
    materializer: ``subtype = "reader"``, same as a single-file reader
    or a fileset, so Vector Field's handle flows into the same Read
    node (``materializers.ReadNode``) -- windows and ``remesh`` all
    forward exactly as they do for those.

Engine identity
    A generator's engine is built from its identity-defining inputs and
    parameters.  ``evaluate`` (and ``refresh_domains``) adopt the
    current port payloads and schedule an engine rebuild when one
    changed; the Graph/controller must additionally call
    ``Graph.identity_dirty(generator_id)`` on a repointed or rewired
    generator port so the dirty walk reaches the descendants (SCHEMA,
    Invalidation and evaluation).  Identity *parameters* need no
    controller involvement: the node's own change hook marks the
    engine identity-dirty, and the Graph's standard subscription runs
    the walk.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, ClassVar

from ...vendor.cohoweb import INPUT_DATE_FORMAT, QUANTITY_CHOICES, SCID_CHOICES, SCKEYS
from ..engines.fileset import FileSetEngine
from ..engines.reader import ReaderEngine, main_mesh_axes
from ..engines.spacecraft import SpacecraftEngine
from ..engines.tracer import MAPFL_DEFAULTS, TracerEngine
from ..engines.vector_field import _DEFAULT_RTOL, Member, VectorFieldEngine
from ..errors import EngineError, ValidationError
from ..params import ParamKind, Parameter, ParameterSet
from ..primitives import FileRef
from ..registries import register_node
from ..timeaxis import SampleSpec
from ..usedfiles import absolute, engine_files
from .abc import GeneratorNode, Kind, Port

__all__ = [
    "SpacecraftNode",
    "TracerNode",
    "VectorFieldNode",
]


# ---------------------------------------------------------------------------
# Tracer
# ---------------------------------------------------------------------------


@register_node(
    family="generators",
    icon="mdi.chart-bell-curve",
    menu_path=("Generators", "Tracer"),
    name="Tracer",
)
class TracerNode(GeneratorNode):
    """The mapfl field-line tracer generator.

    ``[br, bt, bp: generator(reader)] -> generator(tracer)`` — each
    port accepts a MAS reader handle (a plain
    :class:`~_pva.base.engines.reader.ReaderEngine`, or -- for a
    directory set -- a :class:`~_pva.base.engines.fileset.
    FileSetEngine`, resolved to one quantity via the port's
    ``Port.component`` exactly like Read) and adopts its file path
    (never data) for the persistent ``TracerMP`` subprocess.
    ``evaluate`` returns the engine handle; field lines enter the graph
    through the Trace materializers.  The parameter section is the
    mapfl params dict (the ``DEFAULT_PARAMS`` passthrough layer),
    pushed onto the engine once per evaluation — sparse overrides only,
    applied without a subprocess restart.  ``build_engine`` constructs
    with an empty base (the single push happens in :meth:`evaluate`,
    right after; a build-time ``mapfl_params=`` kwarg would just be an
    immediately-superseded second push).

    Time: a Tracer has no time rows.  A port wired to a directory set
    adopts the sequence that set's reader selected (the reader owns
    the step rows), so a Tracer follows its readers' selected
    sequences.  A **same-source** step change (the resolved file changes
    but the identity key -- ``("file", path)`` for a plain reader,
    ``("fileset", directory, pattern, quantity)`` for a directory set --
    does not) swaps the live subprocess's field paths via
    :meth:`~_pva.base.engines.tracer.TracerEngine.set_paths`, **without
    a restart**; a genuine identity change (a rewired/reconfigured
    port, or a different quantity) still schedules the usual
    dispose-and-rebuild (:meth:`~_pva.base.nodes.abc.GeneratorNode.
    mark_identity_dirty`).
    """

    __slots__ = ("_files", "_source_keys")

    _PORTS: ClassVar[tuple[str, str, str]] = ("br", "bt", "bp")

    #: Port docs, parallel to ``_PORTS``.
    _PORT_DOCS: ClassVar[dict[str, str]] = {
        "br": "Radial magnetic field reader (Br, MAS)",
        "bt": "Theta magnetic field reader (Bt, MAS)",
        "bp": "Phi magnetic field reader (Bp, MAS)",
    }

    def __init__(self, title: str | None = None) -> None:
        super().__init__(title)
        self._files: dict[str, FileRef] = {}
        #: Per-port source identity key -- ``("file", path)`` or
        #: ``("fileset", directory, pattern, quantity)`` -- the class
        #: docstring's same-source/genuine-change distinction.
        self._source_keys: dict[str, tuple[Any, ...]] = {}

    # -- declaration -------------------------------------------------------

    def declare_ports(self) -> Iterable[Port]:
        return tuple(
            Port(
                name,
                (Kind("generator", "reader"),),
                doc=self._PORT_DOCS.get(name, ""),
            )
            for name in self._PORTS
        )

    def declare_params(self) -> ParameterSet:
        params = ParameterSet(())
        params.seed_passthrough(MAPFL_DEFAULTS)
        return params

    def visible_params(self) -> tuple[str, ...]:
        return ()

    # -- domains ---------------------------------------------------------

    def refresh_domains(self, inputs: dict[str, object]) -> None:
        """Record the field mesh's radial extent on the engine."""
        engine = self._engine
        if engine is not None:
            self._push_mesh_radii(engine, inputs)  # type: ignore[arg-type]

    def _push_mesh_radii(self, engine: TracerEngine, inputs: dict[str, object]) -> None:
        """Record the field mesh's main-mesh radial extent (PSI_rsun,
        the file's own coordinate) on the engine, for its default
        polarity-boundary radii.  Any
        probe failure clears it -- never raises."""
        try:
            engine.set_mesh_radii(*self._radial_extent(inputs))
        except Exception:  # noqa: BLE001 -- fall back to the mapfl domain
            engine.set_mesh_radii(None)

    def _field_reader(self, inputs: dict[str, object], name: str) -> object:
        """The ``name`` port's reader-shaped payload (a fileset resolved
        through its probe), or ``None`` when unwired/unprobeable."""
        payload = inputs.get(name)
        if isinstance(payload, FileSetEngine):
            try:
                return payload.probe(self.inputs[name].component)
            except Exception:  # noqa: BLE001 -- treated as unknown
                return None
        return payload

    def _radial_extent(self, inputs: dict[str, object]) -> tuple[float, float]:
        """``(lo, hi)`` of the field mesh's radial scale (PSI_rsun): the
        **actual** main-mesh scale (raw, unremeshed) of the first
        ``br``/``bt``/``bp`` reader that is on the main mesh in r
        (``bt``/``bp`` for a MAS B triplet), falling back to the ``br``
        reader's remeshed (averaged half-mesh) extent when no member
        reports a main r mesh."""
        readers = [self._field_reader(inputs, name) for name in self._PORTS]
        for reader in readers:
            flags = main_mesh_axes(reader)
            if flags and flags[0]:
                return self._r_extent(reader, remesh=False)
        return self._r_extent(readers[0], remesh=True)

    @staticmethod
    def _r_extent(payload: object, *, remesh: bool) -> tuple[float, float]:
        """``(lo, hi)`` of ``payload``'s radial scale, in the file's own
        radial coordinate (``PSI_rsun`` for a MAS file) -- never
        converted: mapfl traces in the file's coordinates, so its
        boundaries must be the raw scale endpoints (astropy's ``R_sun``
        differs from PSI's by 0.043%, which would shift an exact 1.0 /
        30.0 mesh to 1.0004 / 30.0129)."""
        axis_domains = getattr(payload, "axis_domains", None)
        if axis_domains is None:
            raise EngineError("br payload carries no radial scale")
        for domain in axis_domains(remesh=remesh):
            if domain.name != "r":
                continue
            if domain.lo is None or domain.hi is None:
                break
            return float(domain.lo), float(domain.hi)
        raise EngineError("br payload has no radial scale")

    # -- engine ------------------------------------------------------------

    def build_engine(self) -> TracerEngine:
        """Construct the tracer engine from the adopted br/bt/bp paths.

        The FileRefs are adopted by ``evaluate``; the Graph/controller
        must call ``identity_dirty`` on this node when a field port is
        repointed or rewired (downstream traces then rerun against the
        rebuilt engine).
        """
        missing = [name for name in self._PORTS if name not in self._files]
        if missing:
            raise EngineError(
                f"{self.type_name} (node {self.id}): no file adopted for "
                f"port(s) {missing} — connect br, bt, bp and evaluate"
            )
        return TracerEngine(self._files["br"], self._files["bt"], self._files["bp"])

    def _resolve_port(self, name: str, payload: object) -> tuple[FileRef, tuple[Any, ...]]:
        """Resolve one port's payload to its adopted `FileRef` plus its
        source identity key (class docstring).

        Raises
        ------
        EvaluationError
            If the payload is not a MAS reader handle (a plain
            non-MAS/non-mas-mode reader, or a directory set whose
            resolved quantity is not).
        """
        if isinstance(payload, FileSetEngine):
            quantity = payload.resolve_quantity(self.inputs[name].component)
            probe = payload.reader(quantity, payload.sequences[0])
            # `getattr(..., None)`, not a bare attribute access: a
            # table/geometry directory set's per-file engine carries
            # neither `mode` nor `model` at all, and must fail here
            # cleanly rather than raising a raw AttributeError.
            if getattr(probe, "mode", None) != "mas" or getattr(probe, "model", None) != "mas":
                self._fail(
                    f"port {name!r} requires a MAS reader handle; got a "
                    "non-MAS directory-set quantity"
                )
            file_ref = payload.reader(quantity).file
            return file_ref, ("fileset", payload.spec.directory, payload.spec.pattern, quantity)
        # mapfl needs a genuine MAS-format read: model == "mas" alone
        # cannot tell (a raw-mode engine also reports model == "mas"
        # -- its own unused constructor default), so mode is checked
        # too.
        if (
            not isinstance(payload, ReaderEngine)
            or payload.mode != "mas"
            or payload.model != "mas"
        ):
            self._fail(
                f"port {name!r} requires a MAS reader handle; got "
                f"{'a non-MAS reader' if isinstance(payload, ReaderEngine) else type(payload).__name__}"
            )
        return payload.file, ("file", payload.file.path)

    def _adopt_files(self, inputs: dict[str, object]) -> bool:
        """Adopt each port's current file, marking identity-dirty on a
        genuine source change (class docstring).

        Returns
        -------
        bool
            True iff at least one port's file changed while its source
            identity did not, and no port triggered an identity change
            this call -- the same-source time-step swap
            :meth:`evaluate` pushes via ``TracerEngine.set_paths``
            instead of a full rebuild.
        """
        swapped = False
        for name in self._PORTS:
            file_ref, key = self._resolve_port(name, inputs.get(name))
            old_key = self._source_keys.get(name)
            if old_key is not None and old_key != key:
                self.mark_identity_dirty()
            elif name in self._files and file_ref != self._files[name]:
                swapped = True
            self._source_keys[name] = key
            self._files[name] = file_ref
        return swapped and not self.identity_dirty

    # -- node contract -----------------------------------------------------

    def output_kind(self) -> Kind:
        return Kind("generator", "tracer")

    def evaluate(self, inputs: dict[str, object]) -> TracerEngine:
        """Adopt the field files, push the current mapfl overrides onto
        the engine, and return the handle.

        The handle is the payload every consumer receives — the Trace
        materializers and the Trace Multi Domain node's ``cor`` /
        ``hel`` ports.
        """
        swap = self._adopt_files(inputs)
        engine = self.engine
        self._push_mesh_radii(engine, inputs)  # type: ignore[arg-type]
        if swap:
            engine.set_paths(  # type: ignore[attr-defined]
                self._files["br"], self._files["bt"], self._files["bp"]
            )
        engine.set_base_params(self.params.forwarded())  # type: ignore[attr-defined]
        return engine  # type: ignore[return-value]

    def used_files(self) -> tuple[tuple[str, str], ...]:
        """The ``(port, absolute path)`` pairs of the adopted field files."""
        return tuple(
            (name, absolute(self._files[name].path))
            for name in self._PORTS
            if name in self._files
        )


# ---------------------------------------------------------------------------
# Vector Field
# ---------------------------------------------------------------------------


@register_node(
    family="generators",
    icon="mdi.vector-combine",
    menu_path=("Generators", "Vector Field"),
    name="Vector Field",
)
class VectorFieldNode(GeneratorNode):
    """``[r, t, p: generator(reader)] -> generator(reader)`` -- three
    scalar reader handles promoted to one canonical vector grid
    (module docstring).

    Each of the three ports takes exactly one scalar reader (a plain
    reader, or a directory set resolved to one quantity via the port's
    ``Port.component`` -- the dot drag, same as Read); port order
    alone defines which member becomes which
    :data:`~_pva.base.dataset.VECTOR_COMPONENTS` key -- no name-suffix
    heuristics. ``tolerance`` is Vector Field's own relative scale
    tolerance -- forwarded as
    :class:`~_pva.base.engines.vector_field.VectorFieldEngine`'s
    ``rtol``, consulted at both build (per-axis domain agreement) and
    merge (per-call scale cross-check) time; the global ``align.rtol``
    live setting is never consulted here (a real MAS triplet's
    independently-remeshed member grids can legitimately differ well
    past that setting's default).
    """

    __slots__ = ("_members",)

    #: The one param (FLOAT) is not in `PORTABLE_KINDS` anyway;
    #: explicit for the class docstring's "zero drive ports".
    auto_param_ports: ClassVar[bool] = False

    _PORTS: ClassVar[tuple[str, str, str]] = ("r", "t", "p")

    #: Port docs, parallel to ``_PORTS``.
    _PORT_DOCS: ClassVar[dict[str, str]] = {
        "r": "Radial component reader (scalar)",
        "t": "Theta component reader (scalar)",
        "p": "Phi component reader (scalar)",
    }

    def __init__(self, title: str | None = None) -> None:
        super().__init__(title)
        #: The last successful :meth:`evaluate`'s adopted members, in
        #: ``(r, t, p)`` order -- what :meth:`build_engine` constructs
        #: from; ``None`` while any port is unwired.
        self._members: tuple[Member, Member, Member] | None = None

    def declare_ports(self) -> Iterable[Port]:
        return tuple(
            Port(
                name,
                (Kind("generator", "reader"),),
                doc=self._PORT_DOCS.get(name, ""),
            )
            for name in self._PORTS
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "tolerance",
                    ParamKind.FLOAT,
                    1e-2,
                    minimum=0.0,
                    label="Scale tolerance (relative)",
                ),
            )
        )

    def output_kind(self) -> Kind:
        return Kind("generator", "reader")

    # -- members -----------------------------------------------------------

    def _resolve_member(self, name: str, payload: object) -> Member:
        """One wired port's payload resolved into a ``Member``.

        Raises
        ------
        EvaluationError
            ``payload`` is a :class:`VectorFieldEngine` (a Vector Field
            cannot feed another Vector Field), or is not a
            Reader/FileSet handle.
        """
        if isinstance(payload, VectorFieldEngine):
            self._fail(
                f"port {name!r}: a Vector Field handle cannot feed another "
                "Vector Field; wire a scalar reader"
            )
        if not isinstance(payload, (ReaderEngine, FileSetEngine)):
            self._fail(
                f"port {name!r}: expected a Reader or FileSet handle; got "
                f"{type(payload).__name__}"
            )
        # Stale-component tolerance: `Port.component` is never reset on
        # disconnect (same rule as Tracer), so it is only trusted for a
        # FileSetEngine payload, which actually consumes it.
        component = self.inputs[name].component if isinstance(payload, FileSetEngine) else None
        return Member(payload, component)

    def _current_members(
        self, inputs: dict[str, object]
    ) -> tuple[Member, Member, Member]:
        """Resolve all three ports' current payloads into ``(r, t,
        p)`` members.

        Raises
        ------
        EvaluationError
            One or more ports are unwired (names each), or a wired
            payload fails :meth:`_resolve_member`.
        """
        missing = [name for name in self._PORTS if name not in inputs]
        if missing:
            self._fail(
                f"port(s) {missing} not connected -- wire a scalar reader "
                "into each of 'r', 't', 'p'"
            )
        return tuple(  # type: ignore[return-value]
            self._resolve_member(name, inputs[name]) for name in self._PORTS
        )

    # -- domains ---------------------------------------------------------

    def on_input_kinds(self, port: str, kinds: tuple[Kind, ...] | None) -> None:
        if port in self._PORTS and kinds is None:
            self._members = None

    def _on_param_change(self, param: Parameter) -> None:
        """``tolerance`` is this generator's identity: any edit
        schedules an engine rebuild."""
        self.mark_identity_dirty()
        super()._on_param_change(param)

    # -- evaluation --------------------------------------------------------

    def evaluate(self, inputs: dict[str, object]) -> VectorFieldEngine:
        members = self._current_members(inputs)
        if members != self._members:
            self.mark_identity_dirty()
        self._members = members
        return self.engine  # type: ignore[return-value]

    def used_files(self) -> tuple[tuple[str, str], ...]:
        """The ``(r|t|p, absolute path)`` pairs of the member files
        (``()`` before the engine exists)."""
        return engine_files(self._engine)

    def build_engine(self) -> VectorFieldEngine:
        if self._members is None:
            raise EngineError(
                f"{self.type_name} (node {self.id}): no readers adopted -- "
                "connect r, t, p and evaluate"
            )
        tolerance = self.params["tolerance"].effective
        return VectorFieldEngine(
            *self._members,
            rtol=_DEFAULT_RTOL if tolerance is None else float(tolerance),
        )


# ---------------------------------------------------------------------------
# Spacecraft
# ---------------------------------------------------------------------------


@register_node(
    family="generators",
    icon="mdi.satellite-uplink",
    menu_path=("Generators", "Spacecraft"),
    name="Spacecraft",
)
class SpacecraftNode(GeneratorNode):
    """The remote-archive spacecraft generator (module
    docstring): the ``spacecraft`` CHOICE plus a *time definition*
    (``sampling``/``t0``/``t1``/``n``/``times``, a
    `~_pva.base.timeaxis.SampleSpec`) and a ``quantities`` MULTICHOICE.

    ``[] -> generator(spacecraft)`` — the one root generator: no ports
    (``auto_param_ports = False``: every declared param, including the
    DATETIME/INT ones, is identity-defining and none is user-drivable).
    ``evaluate`` returns the engine handle; trajectories enter the graph
    through the **Spacecraft Read** materializer, one drag per
    addressable dot.  Adopts the Reader identity pattern: every
    param's own change hook marks the engine identity-dirty, exactly
    like a Reader parameter edit, rather than diffing the value against
    a remembered one at evaluate time.  Reproducibility caveat (Rule
    7): a reloaded fetch reruns, which needs the remote archives (or
    the local fetch cache) to be reachable.
    """

    __slots__ = ()

    #: Port-less by design (class docstring) -- without this, the
    #: DATETIME ``t0``/``t1`` and INT ``n`` params would each grow an
    #: auto drive port (SCHEMA § parameter ports), which this root
    #: generator must never carry.
    auto_param_ports: ClassVar[bool] = False

    # -- declaration -------------------------------------------------------

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "spacecraft",
                    ParamKind.CHOICE,
                    "psp",
                    choices=sorted(SCID_CHOICES),
                    label="Spacecraft",
                ),
                Parameter(
                    "sampling",
                    ParamKind.CHOICE,
                    "all",
                    choices=["all", "linspace", "geomspace", "explicit"],
                    label="Sampling",
                ),
                Parameter("t0", ParamKind.DATETIME, None, label="Start (t0)"),
                Parameter("t1", ParamKind.DATETIME, None, label="End (t1)"),
                Parameter(
                    "n",
                    ParamKind.INT,
                    24,
                    minimum=2,
                    step=1,
                    label="Points (n)",
                ),
                Parameter("times", ParamKind.STRLIST, (), label="Times"),
                Parameter(
                    "quantities",
                    ParamKind.MULTICHOICE,
                    None,
                    choices=sorted(QUANTITY_CHOICES),
                    label="In-situ quantities",
                ),
            )
        )

    def visible_params(self) -> tuple[str, ...]:
        sampling = self.params["sampling"].value
        names = ["spacecraft", "sampling"]
        if sampling != "explicit":
            names += ["t0", "t1"]
        if sampling in ("linspace", "geomspace"):
            names.append("n")
        if sampling == "explicit":
            names.append("times")
        sc = self.params["spacecraft"].value
        if sc and SCKEYS[str(sc)].hapi is not None:
            names.append("quantities")
        return tuple(names)

    def _on_param_change(self, param: Parameter) -> None:
        """Every declared param is this generator's identity (class
        docstring): any edit schedules an engine rebuild.  A
        ``spacecraft`` change additionally re-derives ``t0``/``t1``'s
        derived defaults (mirrors :meth:`refresh_domains`)."""
        if param.name == "spacecraft":
            self._derive_window()
        self.mark_identity_dirty()
        super()._on_param_change(param)

    def refresh_domains(self, inputs: dict[str, object]) -> None:
        """Derive ``t0``/``t1``'s derived defaults from the chosen
        spacecraft's Horizons availability window (SCHEMA, derived
        defaults); a body with no known window (e.g. a planet) leaves
        them unset."""
        self._derive_window()

    def _derive_window(self) -> None:
        sc = self.params["spacecraft"].value
        keys = SCKEYS.get(str(sc)) if sc else None
        if keys is None or keys.jplt0 is None or keys.jplt1 is None:
            self.params["t0"].set_derived(None)
            self.params["t1"].set_derived(None)
            return
        self.params["t0"].set_derived(keys.jplt0.strftime(INPUT_DATE_FORMAT))
        self.params["t1"].set_derived(keys.jplt1.strftime(INPUT_DATE_FORMAT))

    # -- engine ------------------------------------------------------------

    def build_engine(self) -> SpacecraftEngine:
        """Construct the archive engine for the chosen spacecraft, time
        definition, and quantities.

        Reads every param directly (identity is parameters, not ports).

        Raises
        ------
        EngineError
            If ``spacecraft`` is blank, ``sampling='explicit'`` has no
            ``times``, or a ``times`` entry is not a valid ISO-8601
            datetime (:class:`~_pva.base.timeaxis.SampleSpec`).
        """
        sc = self.params["spacecraft"].value
        if not sc:
            raise EngineError(f"Spacecraft (node {self.id}): choose a spacecraft")
        sampling = self.params["sampling"].value
        try:
            if sampling == "explicit":
                spec = SampleSpec(
                    t0=None,
                    t1=None,
                    sampling=sampling,
                    times=tuple(self.params["times"].effective or ()),
                )
            else:
                spec = SampleSpec(
                    t0=self.params["t0"].effective,
                    t1=self.params["t1"].effective,
                    sampling=sampling,
                    n=(
                        self.params["n"].effective
                        if sampling in ("linspace", "geomspace")
                        else None
                    ),
                )
        except ValidationError as exc:
            self._fail(str(exc), cause=exc)
        quantities: tuple[str, ...] = ()
        if SCKEYS[str(sc)].hapi is not None:
            selected = self.params["quantities"].effective
            if selected:
                quantities = tuple(sorted(selected))
        return SpacecraftEngine(str(sc), spec=spec, quantities=quantities)

    # -- node contract -----------------------------------------------------

    def output_kind(self) -> Kind:
        return Kind("generator", "spacecraft")

    def evaluate(self, inputs: dict[str, object]) -> SpacecraftEngine:
        """Return the engine handle.

        The handle is the payload every consumer receives — the
        Spacecraft Read materializer.

        Raises
        ------
        EvaluationError
            See :meth:`build_engine`.
        """
        return self.engine  # type: ignore[return-value]

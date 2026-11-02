"""Shared test doubles and payload factories for ``_pva/tests``.

Every class/function here used to be copy-pasted (sometimes verbatim,
sometimes as a near-identical variant) across two or more test
modules.  This module is the one canonical home; test
files import from it instead of redefining.  A few name-alike helpers
that turned out to have genuinely different signatures/behavior per
module (``_grid``, ``_xyz``, ``_array_node``, the ``StubPlot``/
``ArraySource`` *bodies* used by ``test_controllers.py``'s ``Rig``, and
``test_leaves.py``'s own ``ArraySource`` -- constructed from an
explicit injected ``payload: Array``, not this module's fixed
``p``-scaled triple) stay local to their file or become thin
subclasses here -- see each test file's own comment for why.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import psi_io
from astropy import units as u
from mapflpy.tracer import DEFAULT_BUFFER_SIZE, Traces

from _pva.base import Array, GridDataset, StackDataset, SurfaceDataset
from _pva.base.dataset import VECTOR_COMPONENTS
from _pva.base.engines.abc import Engine
from _pva.base.nodes.abc import GeneratorNode, Kind, Port, PrimitiveNode
from _pva.base.nodes.leaves import PlotNode, RenderSpec
from _pva.base.observer import fov_to_los, los_aspect
from _pva.base.params import Parameter, ParameterSet, ParamKind
from _pva.base.registries import register_node

# ---------------------------------------------------------------------------
# Payload factories
# ---------------------------------------------------------------------------

#: Half-mesh r (MAS br stagger 0b100), main-mesh t / p -- the grid every
#: synthetic MAS-br fixture shares.  Values are strictly positive so a
#: Log() transform downstream stays finite.  Used by conftest.py's
#: ``synthetic_mas_br`` fixture (test_reader.py / test_golden_graph.py).
MAS_R = np.linspace(1.0, 2.0, 6)
MAS_T = np.linspace(0.0, np.pi, 4)
MAS_P = np.linspace(0.0, 2.0 * np.pi, 5)
MAS_F = np.arange(1, 121, dtype=np.float64).reshape(6, 4, 5)


def write_mas_file(path, *, scale: float = 1.0) -> None:
    """Write a tiny, name-parseable synthetic MAS field file at
    ``path`` -- for tests that only
    need a MAS reader *engine* to build successfully (Tracer wiring,
    reader-generator smoke tests) and never touch real field data.
    ``path``'s stem must be MAS-name-parseable (e.g. ``br002001.h5``,
    matching :func:`conftest.synthetic_mas_br`'s own convention).

    ``scale`` multiplies :data:`MAS_F` (default 1.0, unchanged) -- a
    directory-set fixture writes one sequence per distinct
    ``scale`` so a blended read has something to actually blend.
    """
    psi_io.wrhdf_3d(
        str(path),
        MAS_R,
        MAS_T,
        MAS_P,
        np.ascontiguousarray(np.transpose(MAS_F * scale)),
    )


#: The main meshes a :func:`write_mas_triplet` set shares.
TRIPLET_R = np.linspace(1.0, 2.0, 5)
TRIPLET_T = np.linspace(0.0, np.pi, 4)
TRIPLET_P = np.linspace(0.0, 2.0 * np.pi, 5)


def half_mesh(
    main: np.ndarray, *, jitter: float = 1e-3, shift_ends: bool = False
) -> np.ndarray:
    """A MAS-style half mesh for ``main`` (one more point: the
    midpoints plus a ghost point past each end), with the interior
    points shifted by ``jitter`` cell widths so adjacent averaging does
    *not* reproduce ``main`` exactly -- a test can then tell an actual
    main-mesh scale from an averaged half mesh.  By default the two
    ghost points are shifted the other way so the averaged scale keeps
    ``main``'s exact endpoints (Vector Field's build-time lo/hi check
    passes); ``shift_ends`` shifts everything the same way instead, so
    even the averaged extent differs from ``main``'s."""
    d = main[1] - main[0]
    mids = (main[:-1] + main[1:]) / 2
    end = jitter * d if shift_ends else -jitter * d
    return np.concatenate(
        [[main[0] - d / 2 + end], mids + jitter * d, [main[-1] + d / 2 + end]]
    )


def write_mas_triplet(
    directory, *, sequence: int = 2001, shift_ends: bool = False
) -> dict[str, Path]:
    """Write a genuinely staggered synthetic MAS ``br``/``bt``/``bp``
    triplet (``HMM``/``MHM``/``MMH``, half meshes from
    :func:`half_mesh`, ``shift_ends`` forwarded) under ``directory``
    and return the three paths keyed by name.  Values are constant
    1/2/3 per file."""
    directory = Path(directory)
    stagger = {
        "br": (half_mesh(TRIPLET_R, shift_ends=shift_ends), TRIPLET_T, TRIPLET_P),
        "bt": (TRIPLET_R, half_mesh(TRIPLET_T, shift_ends=shift_ends), TRIPLET_P),
        "bp": (TRIPLET_R, TRIPLET_T, half_mesh(TRIPLET_P, shift_ends=shift_ends)),
    }
    out: dict[str, Path] = {}
    for value, (name, (r, t, p)) in enumerate(stagger.items(), start=1):
        path = directory / f"{name}{sequence:06d}.h5"
        field = np.full((r.size, t.size, p.size), float(value))
        psi_io.wrhdf_3d(str(path), r, t, p, np.ascontiguousarray(np.transpose(field)))
        out[name] = path
    return out


#: Which axes (r, t, p) each MAS velocity component stores on its half
#: mesh (``psi_io``'s per-quantity stagger).
_VECTOR_HALF_AXES = {
    "vr": (False, True, True),
    "vt": (True, False, True),
    "vp": (True, True, False),
}


def write_mas_vectors(
    directory,
    *,
    names: tuple[str, str, str] = ("vr", "vt", "vp"),
    values: tuple[float, float, float] = (0.0, 0.0, 0.0),
    sequence: int = 2001,
) -> dict[str, Path]:
    """Write a genuinely staggered synthetic MAS velocity triplet under
    ``directory`` (each file on the mesh its quantity lives on, half
    meshes from :func:`half_mesh`), constant per file, and return the
    paths keyed by name.  ``values`` are in MAS_v (1 MAS_v is about 2.49
    PSI_rsun per hour)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for name, value in zip(names, values):
        half = _VECTOR_HALF_AXES[name]
        axes = [
            half_mesh(main) if is_half else main
            for main, is_half in zip((TRIPLET_R, TRIPLET_T, TRIPLET_P), half)
        ]
        path = directory / f"{name}{sequence:06d}.h5"
        field = np.full(tuple(a.size for a in axes), float(value))
        psi_io.wrhdf_3d(str(path), *axes, np.ascontiguousarray(np.transpose(field)))
        out[name] = path
    return out


def mas_reader_node(path):
    """A ready-to-evaluate ``MASFileNode`` over ``path`` (``source =
    'path'``) -- the replacement for wiring a ``FileNode``
    into a reader's ``file`` port (readers now hold their own path)."""
    from _pva.base.nodes.readers import MASFileNode

    node = MASFileNode()
    node.params.set("path", str(path))
    return node


def make_grid(nr=4, nt=3, nphi=2, nvals=1, names=None, dtype=np.float64):
    r = np.linspace(1.0, 2.0, nr) * u.R_sun
    t = np.linspace(0.1, 3.0, nt) * u.rad
    p = np.linspace(0.0, 6.0, nphi) * u.rad
    if names is None:
        # nvals=3's default names are the canonical VECTOR_COMPONENTS
        # (a grid is 'vector' iff its value-array key set is
        # exactly those three names) -- every other nvals keeps the
        # plain v0/v1/... naming.
        names = list(VECTOR_COMPONENTS) if nvals == 3 else [f"v{i}" for i in range(nvals)]
    vals = {
        name: np.arange(nr * nt * nphi, dtype=dtype).reshape(nr, nt, nphi)
        * (i + 1)
        * u.G
        for i, name in enumerate(names)
    }
    return GridDataset(r, t, p, vals)


def make_stack(shape=(5,), nvals=1, time=None):
    n = int(np.prod(shape))
    r = (np.linspace(1, 2, n).reshape(shape)) * u.R_sun
    t = (np.linspace(0, 3, n).reshape(shape)) * u.R_sun
    p = (np.linspace(0, 6, n).reshape(shape)) * u.R_sun
    vals = {
        name: np.arange(n, dtype=float).reshape(shape) * u.s
        for name in [f"v{i}" for i in range(nvals)]
    }
    return StackDataset(r, t, p, vals, time=time)


def make_surface(n=4, faces=None, nvals=0, time=None):
    r = np.linspace(1.0, 2.0, n) * u.R_sun
    t = np.linspace(0.0, 3.0, n) * u.rad
    p = np.linspace(0.0, 6.0, n) * u.rad
    if faces is None:
        faces = np.array([3, 0, 1, 2, 3, 0, 2, 3])
    vals = {
        name: np.arange(n, dtype=float) * u.s
        for name in [f"v{i}" for i in range(nvals)]
    }
    return SurfaceDataset(r, t, p, vals, faces=faces, time=time)


def point_stack(r: float, t: float = 0.0, p: float = 0.0) -> StackDataset:
    """A one-point ``StackDataset`` at spherical ``(r, t, p)``."""
    return StackDataset(
        u.Quantity([r], u.R_sun), u.Quantity([t], u.rad), u.Quantity([p], u.rad)
    )


def all_actions(tree) -> list[str]:
    """Every action name in a ``menu_tree`` result, recursively --
    shared by ``test_menus.py``, ``test_keymap.py``, and
    ``test_palette.py`` (all three check names against the Nodes-menu
    tree)."""
    names = list(tree["actions"])
    for subtree in tree["submenus"].values():
        names.extend(all_actions(subtree))
    return names


# ---------------------------------------------------------------------------
# Engine stubs
# ---------------------------------------------------------------------------


class StubEngine(Engine):
    """A plain engine handle: build/dispose flip ``_built``, ``call``
    echoes its kwargs.  No bookkeeping -- use :class:`CountingStubEngine`
    where a test asserts on lifecycle call counts."""

    subtype = "tracer"

    def build(self) -> None:
        self._built = True

    def dispose(self) -> None:
        self._built = False

    def call(self, routine_name: str, **kwargs: object) -> object:
        return kwargs


class CountingStubEngine(StubEngine):
    """Counting engine: records build/dispose/call activity."""

    subtype = "reader"

    def __init__(self) -> None:
        super().__init__()
        self.build_calls = 0
        self.dispose_calls = 0
        self.calls: list[tuple[str, dict]] = []

    def build(self) -> None:
        if self._built:
            return
        self.build_calls += 1
        self._built = True

    def dispose(self) -> None:
        if self._built:
            self.dispose_calls += 1
        self._built = False

    def call(self, routine_name: str, **kwargs: object) -> object:
        self.calls.append((routine_name, kwargs))
        return kwargs


class StubGenerator(GeneratorNode):
    """A minimal generator (engine-handle payload)."""

    def build_engine(self) -> Engine:
        return StubEngine()

    def output_kind(self) -> Kind:
        return Kind("generator", "tracer")

    def evaluate(self, inputs: dict[str, object]) -> Engine:
        return self.engine


# ---------------------------------------------------------------------------
# Node stubs
# ---------------------------------------------------------------------------


class ArraySource(PrimitiveNode):
    """``[] -> primitive(array)``: three floats scaled by ``p``."""

    def declare_params(self) -> ParameterSet:
        return ParameterSet((Parameter("p", ParamKind.FLOAT, 1.0),))

    def output_kind(self) -> Kind:
        return Kind("primitive", "array")

    def evaluate(self, inputs: dict[str, object]) -> Array:
        return Array(np.array([1.0, 2.0, 3.0]) * float(self.params["p"].value))


class DatasetSource(PrimitiveNode):
    """``[] -> dataset(grid)`` by declared kind (wiring tests only)."""

    def output_kind(self) -> Kind:
        return Kind("dataset", "grid")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return None


@register_node(
    family="primitives",
    icon="mdi.test-tube",
    menu_path=("Test",),
    name="Test Path Source",
)
class PathSource(PrimitiveNode):
    """``[] -> primitive(file)``: a bare ``path`` STR param, evaluating
    to a plain string (never a real payload type -- test-local stand-in
    for the retired File primitive).
    Session/graph-mechanics tests that only need *some* simple,
    zero-arg node with an editable path-shaped param and a
    ``primitive(file)``-kind output use this instead of a real
    registered reader (which now requires an actual readable file to
    evaluate) -- registered (like ``StubGeneratorNode16``,
    ``test_session.py``) so session save/load round trips accept it."""

    def declare_params(self) -> ParameterSet:
        return ParameterSet((Parameter("path", ParamKind.PATH, ""),))

    def output_kind(self) -> Kind:
        return Kind("primitive", "file")

    def evaluate(self, inputs: dict[str, object]) -> str:
        return self.params["path"].value


class StubPlot(PlotNode):
    """A PlotNode over primitives whose spec reflects live params."""

    def declare_ports(self):
        return (Port("in", (Kind("primitive"), Kind("dataset"))),)

    def evaluate(self, inputs: dict[str, object]) -> RenderSpec:
        return RenderSpec(
            node_id=self.id,
            call="add_2d_slice",
            data=inputs.get("in"),
            args={"dataid": self.params["dataid"].value},
            visible=self.visible,
        )


# ---------------------------------------------------------------------------
# Viewport fakes (ViewportLike -- no getattr/callable probing
# survives in ViewportController, so a test double must implement the
# full duck)
# ---------------------------------------------------------------------------


class RecordingViewport:
    """Records every viewport call the core commit path makes."""

    def __init__(self) -> None:
        self.executed: list[RenderSpec] = []
        self.cameras: list[object] = []
        self.removed: list[int] = []
        self.pending: list[tuple[int, bool]] = []
        self.dropped: list[int] = []
        self.cleared = 0
        self.pick_chords: dict[
            str, tuple[str, object, dict[str, object], int | None]
        ] = {}
        self.pick_mode: tuple[str, object] | None = None
        self.pick_options: dict[str, object] = {}
        self.camera_events: object | None = None
        self.background: str | None = None
        self.show_axes = False
        self.show_sun = False
        self.grid_lines: list[object] = []
        self.depth_peeling: list[tuple[bool, int, float]] = []
        self.mode_hints: list[str | None] = []
        self.letterbox: list[float | None] = []
        self.frame = "cartesian"
        self.set_frame_calls: list[str] = []
        self.theme_applies = 0
        #: node id -> fake actor, for the scene-measurement hooks.
        self.actors: dict[int, object] = {}

    def actor_for(self, node_id: int) -> object | None:
        return self.actors.get(node_id)

    def actor_ids(self) -> tuple[int, ...]:
        return tuple(self.actors)

    def set_frame(self, frame: str) -> None:
        self.set_frame_calls.append(frame)
        self.frame = frame

    def execute_spec(self, spec: RenderSpec) -> None:
        self.executed.append(spec)

    def apply_camera(self, spec: object) -> None:
        """Record the spec and, mirroring ``_PickArming.apply_camera``'s
        letterbox arming (``views/viewport.py``), also
        record the aspect a real viewport would letterbox to -- ``None``
        for ``"explicit"``, else :func:`~_pva.base.observer.los_aspect`
        of the focus source's LOS view -- so a controller-level test can
        assert ``on_commit`` reaches :meth:`set_letterbox` without
        reimplementing the camera math this fake otherwise never
        touches."""
        self.cameras.append(spec)
        focus_mode = getattr(spec, "focus_mode", "explicit")
        if focus_mode == "explicit":
            self.set_letterbox(None)
            return
        if focus_mode == "los":
            los = spec.los_view
        else:
            # spec.position is (r, t, p) -- its r *is* the Cartesian
            # norm of the observer position, so this equals
            # ``_PickArming.apply_camera``'s own
            # ``norm(camera.position)`` only because of that rtp
            # convention, not by coincidence.
            d_obs = spec.position[0] if spec.position is not None else 1.0
            los = fov_to_los(spec.fov_rmin, d_obs)
        self.set_letterbox(los_aspect(los))

    def set_letterbox(self, aspect: float | None) -> None:
        self.letterbox.append(aspect)

    def remove_actor(self, node_id: int) -> None:
        self.removed.append(node_id)

    def set_pending(self, node_id: int, pending: bool) -> None:
        self.pending.append((node_id, bool(pending)))

    def drop_node(self, node_id: int) -> None:
        self.dropped.append(node_id)

    def clear_scene(self) -> None:
        self.cleared += 1

    def set_pick_chords(self, chords) -> None:
        """Store the whole per-chord table and derive the
        legacy ``pick_mode``/``pick_options`` sentinels from the
        ``"none"`` chord -- ``("none", None)`` / ``{}`` when absent --
        so pre-chord assertions against those two attributes keep
        holding unchanged."""
        self.pick_chords = {
            chord: (mode, callback, dict(options or {}), target)
            for chord, (mode, callback, options, target) in chords.items()
        }
        mode, callback, options, _target = self.pick_chords.get(
            "none", ("none", None, {}, None)
        )
        self.pick_mode = (mode, callback)
        self.pick_options = dict(options)

    def enable_camera_events(self, callback) -> None:
        self.camera_events = callback

    def disable_camera_events(self) -> None:
        self.camera_events = None

    def set_background(self, color) -> None:
        self.background = color

    def set_show_axes(self, show: bool) -> None:
        self.show_axes = bool(show)

    def set_show_sun(self, show: bool) -> None:
        self.show_sun = bool(show)

    def set_grid_lines(self, spec) -> None:
        self.grid_lines.append(spec)

    def set_depth_peeling(self, enabled, peels, occlusion_ratio) -> None:
        self.depth_peeling.append((bool(enabled), int(peels), float(occlusion_ratio)))

    def set_mode_hint(self, text) -> None:
        self.mode_hints.append(text)

    def apply_theme(self) -> None:
        self.theme_applies += 1


class PickViewport:
    """A ``ViewportLike`` fake exposing only the pick-arm surface
    :class:`~_pva.controllers.uinput.UInputController` drives."""

    def __init__(self) -> None:
        self.callback = None
        self.mode: str | None = None
        self.disarms = 0
        self.options: dict[str, object] = {}

    def arm_pick(self, callback, options=None) -> None:
        self.callback = callback
        self.mode = "one-shot"
        self.options = dict(options or {})

    def disarm_pick(self) -> None:
        self.disarms += 1


# ---------------------------------------------------------------------------
# FakeTracerMP: the mapflpy TracerMP double (moved out of test_tracer.py,
# which was the canonical copy; test_accumulator.py, test_controllers.py
# and test_golden_graph.py imported it from there)
# ---------------------------------------------------------------------------

#: Fake buffer length (points per line) the synthetic traces below use.
N_POINTS = 5


class FakeProcess:
    def __init__(self) -> None:
        self.killed = False
        self.terminated = False
        self.raise_on_kill = False

    def kill(self) -> None:
        if self.raise_on_kill:
            raise RuntimeError("kill failed")
        self.killed = True

    def terminate(self) -> None:
        self.terminated = True


class FakeChildConn:
    """The parent-held child pipe end; records the build-time close."""

    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class FakeTracerMP:
    """Records everything the engine does; returns synthetic traces.

    Geometry uses mapflpy's native ``(points, 3, lines)`` layout with a
    per-line ``integral`` of length ``lines``.
    """

    instances: list[FakeTracerMP] = []

    def __init__(self, br=None, bt=None, bp=None, timeout=30, **mapfl_params) -> None:
        self.br, self.bt, self.bp = br, bt, bp
        self._timeout = timeout
        self.params = dict(mapfl_params)
        self.connected = False
        self.disconnect_calls = 0
        self.calls: list[tuple[str, np.ndarray, int, dict]] = []
        #: ``_timeout`` as seen at each trace -- pins that the engine's
        #: per-call refresh lands *before* the trace is issued.
        self.trace_timeouts: list[float] = []
        self.fail_next = False
        self._process = FakeProcess()
        self._child = FakeChildConn()
        #: Every ``load_fields`` call's (br, bt, bp) argument tuple, in
        #: order -- pins that a same-source time-step swap
        #: (``TracerEngine.set_paths``) reaches the live handle without
        #: a subprocess restart.
        self.load_calls: list[tuple[str, str, str]] = []
        #: Mirrors the real ``TracerMP``'s ``state_modifier``-set
        #: ``_stale`` flag (public here for tests): True once
        #: ``load_fields`` has run since the last trace.
        self.stale = False
        FakeTracerMP.instances.append(self)

    def load_fields(self, br, bt, bp) -> None:
        self.br, self.bt, self.bp = br, bt, bp
        self.load_calls.append((br, bt, bp))
        self.stale = True

    def connect(self) -> FakeTracerMP:
        self.connected = True
        return self

    def disconnect(self) -> None:
        self.disconnect_calls += 1
        self.connected = False

    def __setitem__(self, key, value) -> None:
        self.params[key] = value

    def trace_fwd(self, launch_points, buffer_size=DEFAULT_BUFFER_SIZE):
        return self._trace("f", launch_points, buffer_size)

    def trace_bwd(self, launch_points, buffer_size=DEFAULT_BUFFER_SIZE):
        return self._trace("b", launch_points, buffer_size)

    def trace_fbwd(self, launch_points, buffer_size=DEFAULT_BUFFER_SIZE):
        return self._trace("fb", launch_points, buffer_size)

    def _trace(self, direction, launch_points, buffer_size):
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("fortran says no")
        lps = np.asarray(launch_points, dtype=np.float64)
        self.calls.append((direction, lps, buffer_size, dict(self.params)))
        self.trace_timeouts.append(self._timeout)
        n_lines = lps.shape[1]
        offset = {"f": 0.0, "b": 1000.0, "fb": 2000.0}[direction]
        # (points, 3, lines): geometry[i, c, ln] = i + 10 c + 100 ln + offset
        i, c, ln = np.meshgrid(
            np.arange(N_POINTS),
            np.arange(3),
            np.arange(n_lines),
            indexing="ij",
        )
        geometry = (i + 10.0 * c + 100.0 * ln + offset).astype(np.float64)
        integral = np.arange(n_lines, dtype=np.float64) + offset
        return Traces(
            geometry=geometry,
            start_pos=np.zeros((n_lines, 3)),
            end_pos=np.zeros((n_lines, 3)),
            traced_to_boundary=np.ones(n_lines, dtype=bool),
            integral=integral,
        )

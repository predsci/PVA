"""Tests for base/engines/vector_field.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy import units as u

from _pva.base.dataset import VECTOR_COMPONENTS, GridDataset
from _pva.base.engines.abc import Engine
from _pva.base.engines.fileset import DirectorySpec, FileSetEngine
from _pva.base.engines.reader import AxisDomain, ReaderEngine, ReaderMetadata
from _pva.base.engines.table import TableEngine
from _pva.base.engines.vector_field import Member, VectorFieldEngine
from _pva.base.errors import EngineError
from _pva.base.nodes.abc import Kind, kind_of
from _pva.base.primitives import Array, FileRef
from _pva.base.registries import ENGINE_REGISTRY
from _pva.base.timeaxis import TimeSpec
from _pva.tests.helpers import (
    TRIPLET_P,
    TRIPLET_R,
    TRIPLET_T,
    half_mesh,
    write_mas_file,
    write_mas_triplet,
)

R = np.linspace(1.0, 2.0, 3)
T = np.linspace(0.1, 3.0, 2)
P = np.linspace(0.0, 5.0, 4)
SHAPE = (3, 2, 4)


# ---------------------------------------------------------------------------
# FakeReader: a minimal, duck-typed reader-shaped Engine double
# ---------------------------------------------------------------------------


class FakeReader(Engine):
    """A plain reader-shaped test double (subtype 'reader'): each call
    materializes a fresh grid from ``value`` under ``name``, sharing the
    module-level (R, T, P) scales unless overridden."""

    subtype = "reader"

    def __init__(
        self,
        name: str,
        value: float,
        *,
        unit: u.UnitBase = u.G,
        mode: str = "raw",
        model: str = "mas",
        r=R,
        t=T,
        p=P,
        call_r=None,
        mesh: str | None = None,
    ) -> None:
        super().__init__()
        self._name = name
        #: The staggering ``resolved_metadata()`` reports (``"HMM"``),
        #: or None for "unknown" (the default: no main-mesh source).
        self._mesh = mesh
        self._value = value
        self._unit = unit
        self._mode = mode
        self._model = model
        self._r, self._t, self._p = r, t, p
        # `axis_domains()` (build-time) always reports `self._r`'s own
        # lo/hi; `call_r`, when given, is a *different* array `_grid()`
        # (merge-time) actually returns its data on -- same endpoints,
        # a perturbed interior point -- simulating a real MAS member
        # whose remeshed lo/hi agrees but whose full elementwise scale
        # does not (build passes, the merge-time cross-check must not).
        self._call_r = self._r if call_r is None else call_r
        self.dispose_calls = 0
        #: The most recent payload this double returned from `call()`
        #: (a fresh `GridDataset` is only ever constructed there) --
        #: lets a test assert the merge references it *by identity*,
        #: not just by value (no-copy proof).
        self.last: GridDataset | Array | None = None

    def build(self) -> None:
        self._built = True

    def dispose(self) -> None:
        self.dispose_calls += 1
        self._built = False

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def model(self) -> str:
        return self._model

    @property
    def value_names(self) -> tuple[str, ...]:
        return (self._name,)

    def resolved_metadata(self) -> ReaderMetadata:
        return ReaderMetadata(self._name, str(self._unit), self._mesh)

    def axis_domains(self, target=None, *, remesh: bool = False) -> tuple[AxisDomain, ...]:
        return (
            AxisDomain("r", self._r.size, float(self._r.min()), float(self._r.max()), u.R_sun),
            AxisDomain("t", self._t.size, float(self._t.min()), float(self._t.max()), u.rad),
            AxisDomain("p", self._p.size, float(self._p.min()), float(self._p.max()), u.rad),
        )

    def _grid(self) -> GridDataset:
        shape = (self._call_r.size, self._t.size, self._p.size)
        return GridDataset(
            u.Quantity(self._call_r, u.R_sun),
            u.Quantity(self._t, u.rad),
            u.Quantity(self._p, u.rad),
            {self._name: u.Quantity(np.full(shape, self._value), self._unit)},
        )

    def call(self, routine_name: str, **kwargs) -> object:
        if routine_name == "interpolate":
            points = kwargs["points"]
            npts = np.asarray(points).shape[1]
            out = Array(u.Quantity(np.full(npts, self._value), self._unit))
            self.last = out
            return out
        want_scales = bool(kwargs.get("scales", True))
        grid = self._grid()
        self.last = grid
        if not want_scales:
            (v,) = grid.values.values()
            out = Array(v)
            self.last = out
            return out
        return grid


def _member(name: str, value: float, **kwargs) -> Member:
    return Member(FakeReader(name, value, **kwargs), None)


def _rtp(r: float, t: float, p: float) -> VectorFieldEngine:
    """A built engine over three ``FakeReader`` members at fixed
    ``r``/``t``/``p`` values -- names never matter (Vector Field always
    outputs the canonical keys, port order alone defines the mapping)."""
    engine = VectorFieldEngine(_member("r", r), _member("t", t), _member("p", p))
    engine.build()
    return engine


# ---------------------------------------------------------------------------
# VectorFieldEngine.build
# ---------------------------------------------------------------------------


class TestVectorFieldBuild:
    def test_build_adopts_r_scales_and_canonical_names(self):
        m_r, m_t, m_p = FakeReader("br", 1.0), FakeReader("bt", 2.0), FakeReader("bp", 3.0)
        engine = VectorFieldEngine(Member(m_r, None), Member(m_t, None), Member(m_p, None))
        engine.build()
        assert engine.value_names == VECTOR_COMPONENTS
        grid = engine.call("readall")
        assert isinstance(grid, GridDataset)
        assert grid.is_vector
        assert set(grid.values) == set(VECTOR_COMPONENTS)
        # No copies: the merge references each member's own last-
        # returned grid *by identity* -- not merely an equal value.
        assert grid.values["values_r"] is m_r.last.values["br"]
        assert grid.values["values_theta"] is m_t.last.values["bt"]
        assert grid.values["values_phi"] is m_p.last.values["bp"]
        # Scales come from the 'r' member, adopted on (object
        # identity, not just value equality).
        assert grid.r is m_r.last.r
        assert grid.t is m_r.last.t
        assert grid.p is m_r.last.p

    def test_port_order_defines_components(self):
        """Wiring bp into 'r', br into 't', bt into 'p' puts bp's value
        under values_r -- no suffix heuristics, port order alone."""
        engine = VectorFieldEngine(
            _member("bp", 3.0), _member("br", 1.0), _member("bt", 2.0)
        )
        engine.build()
        grid = engine.call("readall")
        assert grid.component("values_r").value.flat[0] == pytest.approx(3.0)
        assert grid.component("values_theta").value.flat[0] == pytest.approx(1.0)
        assert grid.component("values_phi").value.flat[0] == pytest.approx(2.0)

    def test_rejects_nested_vector_field(self):
        inner = _rtp(1.0, 2.0, 3.0)
        engine = VectorFieldEngine(
            Member(inner, None), _member("t", 2.0), _member("p", 3.0)
        )
        with pytest.raises(EngineError, match="port 'r'"):
            engine.build()

    def test_rejects_multi_value_plain_reader(self):
        class TwoValueReader(FakeReader):
            @property
            def value_names(self) -> tuple[str, ...]:
                return ("a", "b")

        engine = VectorFieldEngine(
            Member(TwoValueReader("a", 1.0), None),
            _member("t", 2.0),
            _member("p", 3.0),
        )
        with pytest.raises(EngineError):
            engine.build()

    def test_rejects_table_member(self, tmp_path: Path):
        table = TableEngine(tmp_path / "nope.csv", format="csv")
        engine = VectorFieldEngine(
            Member(table, None), _member("t", 2.0), _member("p", 3.0)
        )
        with pytest.raises(EngineError, match="table"):
            engine.build()

    def test_rejects_table_fileset(self, tmp_path: Path):
        (tmp_path / "pos000001.csv").write_text("r,t,p,val\n1.0,0.1,0.2,10.0\n")
        spec = DirectorySpec(
            directory=str(tmp_path),
            pattern="{var}{seq:06d}.csv",
            quantities=("pos",),
            time=_time_spec(),
        )
        fs = FileSetEngine(
            spec,
            reader_factory=lambda file_ref, quantity: TableEngine(
                Path(file_ref.path), format="csv"
            ),
        )
        engine = VectorFieldEngine(
            Member(fs, "pos"), _member("t", 2.0), _member("p", 3.0)
        )
        with pytest.raises(EngineError, match="grid readers only"):
            engine.build()

    def test_plain_reader_with_component_rejected(self):
        engine = VectorFieldEngine(
            Member(FakeReader("r", 1.0), "br"), _member("t", 2.0), _member("p", 3.0)
        )
        with pytest.raises(EngineError, match="plain reader"):
            engine.build()

    def test_domain_mismatch_names_port_and_axis(self):
        m_r = FakeReader("r", 1.0)
        m_t = FakeReader("t", 2.0, r=np.linspace(1.0, 2.0, 5))
        engine = VectorFieldEngine(
            Member(m_r, None), Member(m_t, None), _member("p", 3.0)
        )
        with pytest.raises(EngineError, match=r"port 't'.*axis r"):
            engine.build()

    def test_domain_endpoint_round_off_next_to_zero_is_close(self):
        # A remeshed half-mesh axis can start a round-off away from the
        # main mesh's exact zero; that is closeness relative to one grid
        # spacing, not a mismatch against zero -- build and merge pass.
        p_round_off = P.copy()
        p_round_off[0] = 1e-9
        m_r = FakeReader("r", 1.0)
        m_t = FakeReader("t", 2.0)
        m_p = FakeReader("p", 3.0, p=p_round_off)
        engine = VectorFieldEngine(Member(m_r, None), Member(m_t, None), Member(m_p, None))
        engine.build()
        engine.call("readall")

    def test_domain_offset_relative_to_span_names_the_ranges(self):
        # Same point count, but an endpoint shifted by a third of a
        # cell is a genuine mismatch, reported as ranges rather than as
        # a point-count difference.
        p_shifted = P.copy()
        p_shifted[0] = 0.5  # cell = 5/3; shift = 0.3 cell >> rtol * cell
        m_r = FakeReader("r", 1.0)
        m_t = FakeReader("t", 2.0)
        m_p = FakeReader("p", 3.0, p=p_shifted)
        engine = VectorFieldEngine(Member(m_r, None), Member(m_t, None), Member(m_p, None))
        with pytest.raises(EngineError, match=r"port 'p'.*axis p spans \[0\.5, 5\].*port 'r'.*spans \[0, 5\]"):
            engine.build()

    def test_scale_cross_check_uses_rtol(self):
        m_r = FakeReader("r", 1.0)
        drifted_r = R.copy()
        drifted_r[1] *= 1.05  # same endpoints, interior point +5%
        m_t = FakeReader("t", 2.0, call_r=drifted_r)
        m_p = FakeReader("p", 3.0)

        loose = VectorFieldEngine(Member(m_r, None), Member(m_t, None), Member(m_p, None), rtol=0.1)
        loose.build()
        loose.call("readall")  # 5% drift < 10% tolerance -- passes

        tight = VectorFieldEngine(
            Member(FakeReader("r", 1.0), None),
            Member(FakeReader("t", 2.0, call_r=drifted_r), None),
            Member(FakeReader("p", 3.0), None),
        )  # default tolerance (1e-2) is tighter than the 5% drift
        tight.build()  # domains agree -- no error here
        with pytest.raises(EngineError, match=r"port 't'.*axis r.*Scale tolerance"):
            tight.call("readall")

    def test_dispose_does_not_dispose_members(self):
        m_r, m_t, m_p = FakeReader("r", 1.0), FakeReader("t", 2.0), FakeReader("p", 3.0)
        engine = VectorFieldEngine(Member(m_r, None), Member(m_t, None), Member(m_p, None))
        engine.build()
        engine.dispose()
        assert m_r.dispose_calls == 0
        assert m_t.dispose_calls == 0
        assert m_p.dispose_calls == 0
        assert not engine.built

    def test_kind_of_is_generator_reader(self):
        engine = _rtp(1.0, 2.0, 3.0)
        assert kind_of(engine) == Kind("generator", "reader")

    def test_summary_three_canonical_components_variant_vector(self):
        engine = _rtp(1.0, 2.0, 3.0)
        summary = engine.summary()
        assert summary is not None
        assert summary.kind == "vector_field"
        assert "vector" in summary.caption
        assert tuple(c.name for c in summary.components) == VECTOR_COMPONENTS

    def test_summary_none_before_build(self):
        engine = VectorFieldEngine(_member("r", 1.0), _member("t", 2.0), _member("p", 3.0))
        assert engine.summary() is None

    def test_registered_under_vector_field(self):
        assert ENGINE_REGISTRY.get("vector_field") is VectorFieldEngine


# ---------------------------------------------------------------------------
# VectorFieldEngine.call
# ---------------------------------------------------------------------------


class TestVectorFieldCall:
    def test_members_subset_returns_scalar_grid(self):
        engine = _rtp(1.0, 2.0, 3.0)
        grid = engine.call("readall", members=("values_theta",))
        assert set(grid.values) == {"values_theta"}

    def test_scales_false_stacks_3_rows(self):
        engine = _rtp(1.0, 2.0, 3.0)
        out = engine.call("readall", scales=False)
        assert isinstance(out, Array)
        assert out.shape[0] == 3

    def test_interpolate_stacks_3_rows(self):
        engine = _rtp(1.0, 2.0, 3.0)
        points = np.zeros((3, 5))
        out = engine.call("interpolate", points=points)
        assert isinstance(out, Array)
        assert out.shape == (3, 5)

    def test_unknown_member_name_raises(self):
        engine = _rtp(1.0, 2.0, 3.0)
        with pytest.raises(EngineError, match="unknown"):
            engine.call("readall", members=("nope",))

    def test_unknown_routine_raises(self):
        engine = _rtp(1.0, 2.0, 3.0)
        with pytest.raises(EngineError):
            engine.call("bogus")


# ---------------------------------------------------------------------------
# Main-mesh scales (module docstring, "Scales")
# ---------------------------------------------------------------------------


def _averaged(main: np.ndarray) -> np.ndarray:
    """What psi_io's remesh makes of :func:`half_mesh`(main): adjacent
    averages -- the same size as ``main`` but shifted by the jitter."""
    h = half_mesh(main)
    return (h[:-1] + h[1:]) / 2


def _staggered_fakes() -> tuple[FakeReader, FakeReader, FakeReader]:
    """Three fakes mimicking a remeshed MAS B triplet: each member's
    *half* axis comes back averaged (shifted), its main axes exact."""
    r_avg, t_avg, p_avg = _averaged(TRIPLET_R), _averaged(TRIPLET_T), _averaged(TRIPLET_P)
    br = FakeReader("br", 1.0, r=r_avg, t=TRIPLET_T, p=TRIPLET_P, mesh="HMM")
    bt = FakeReader("bt", 2.0, r=TRIPLET_R, t=t_avg, p=TRIPLET_P, mesh="MHM")
    bp = FakeReader("bp", 3.0, r=TRIPLET_R, t=TRIPLET_T, p=p_avg, mesh="MMH")
    return br, bt, bp


class TestMainMeshScales:
    def test_scale_sources_follow_the_staggering(self):
        br, bt, bp = _staggered_fakes()
        engine = VectorFieldEngine(Member(br, None), Member(bt, None), Member(bp, None))
        engine.build()
        # r: first main-r member is bt (index 1); t and p: br (index 0).
        assert engine.scale_sources == (1, 0, 0)

    def test_merge_adopts_each_axis_actual_main_mesh(self):
        br, bt, bp = _staggered_fakes()
        engine = VectorFieldEngine(Member(br, None), Member(bt, None), Member(bp, None))
        grid = engine.call("readall")
        np.testing.assert_array_equal(grid.scales[0].value, TRIPLET_R)
        np.testing.assert_array_equal(grid.scales[1].value, TRIPLET_T)
        np.testing.assert_array_equal(grid.scales[2].value, TRIPLET_P)
        # and not the r member's averaged r (which the old merge adopted)
        assert not np.array_equal(grid.scales[0].value, _averaged(TRIPLET_R))
        # values are still every member's own (remeshed) arrays
        assert float(grid.values["values_r"][0, 0, 0].value) == 1.0
        assert float(grid.values["values_theta"][0, 0, 0].value) == 2.0

    def test_axis_domains_report_the_main_mesh_member(self):
        # Give the main-r member (bt) a visibly different r extent
        # (still within rtol) so the composed domain is attributable.
        br, bt, bp = _staggered_fakes()
        bt._r = TRIPLET_R + 1e-3
        engine = VectorFieldEngine(Member(br, None), Member(bt, None), Member(bp, None))
        r_dom, t_dom, p_dom = engine.axis_domains()
        assert (r_dom.lo, r_dom.hi) == (TRIPLET_R[0] + 1e-3, TRIPLET_R[-1] + 1e-3)
        assert (t_dom.lo, t_dom.hi) == (TRIPLET_T[0], TRIPLET_T[-1])
        assert (p_dom.lo, p_dom.hi) == (TRIPLET_P[0], TRIPLET_P[-1])

    def test_component_subset_still_lands_on_the_main_mesh(self):
        # Selecting only values_r must not change the grid: the main-r
        # member (bt) is read for its scale even though unselected.
        br, bt, bp = _staggered_fakes()
        engine = VectorFieldEngine(Member(br, None), Member(bt, None), Member(bp, None))
        grid = engine.call("readall", members=("values_r",))
        assert set(grid.values) == {"values_r"}
        np.testing.assert_array_equal(grid.scales[0].value, TRIPLET_R)
        assert bt.last is not None  # read for its scales
        assert bp.last is None  # neither selected nor a scale source

    def test_unknown_staggering_falls_back_to_the_first_member(self):
        r_avg = _averaged(TRIPLET_R)
        br = FakeReader("br", 1.0, r=r_avg, t=TRIPLET_T, p=TRIPLET_P)  # mesh None
        bt = FakeReader("bt", 2.0, r=TRIPLET_R, t=TRIPLET_T, p=TRIPLET_P)
        bp = FakeReader("bp", 3.0, r=TRIPLET_R, t=TRIPLET_T, p=TRIPLET_P)
        engine = VectorFieldEngine(Member(br, None), Member(bt, None), Member(bp, None))
        assert engine.scale_sources == (None, None, None)
        grid = engine.call("readall")
        np.testing.assert_array_equal(grid.scales[0].value, r_avg)

    def test_half_everywhere_axis_falls_back_to_averaging(self):
        # No member is main in r (a MAS velocity-like "HMM"/"HHM"/"HMH"
        # set): r averages, t/p still come from a main member.
        r_avg = _averaged(TRIPLET_R)
        a = FakeReader("a", 1.0, r=r_avg, t=TRIPLET_T, p=TRIPLET_P, mesh="HMM")
        b = FakeReader("b", 2.0, r=r_avg, t=_averaged(TRIPLET_T), p=TRIPLET_P, mesh="HHM")
        c = FakeReader("c", 3.0, r=r_avg, t=TRIPLET_T, p=_averaged(TRIPLET_P), mesh="HMH")
        engine = VectorFieldEngine(Member(a, None), Member(b, None), Member(c, None))
        assert engine.scale_sources == (None, 0, 0)
        grid = engine.call("readall")
        np.testing.assert_array_equal(grid.scales[0].value, r_avg)
        np.testing.assert_array_equal(grid.scales[1].value, TRIPLET_T)

    def test_synthetic_mas_triplet_through_psi_io(self, tmp_path: Path):
        # End to end over real ReaderEngines: psi_io infers HMM/MHM/MMH
        # from the file names and remeshes each; the merge must still
        # land on the files' actual main meshes.
        paths = write_mas_triplet(tmp_path)
        members = tuple(
            Member(ReaderEngine(FileRef(paths[n]), mode="mas", model="mas", name=n), None)
            for n in ("br", "bt", "bp")
        )
        engine = VectorFieldEngine(*members)
        assert engine.scale_sources == (1, 0, 0)
        grid = engine.call("readall")
        np.testing.assert_allclose(grid.scales[0].value, TRIPLET_R, rtol=0, atol=1e-12)
        np.testing.assert_allclose(grid.scales[1].value, TRIPLET_T, rtol=0, atol=1e-12)
        np.testing.assert_allclose(grid.scales[2].value, TRIPLET_P, rtol=0, atol=1e-12)
        assert grid.values["values_r"].shape == (5, 4, 5)


# ---------------------------------------------------------------------------
# FileSetEngine members (time axis handling)
# ---------------------------------------------------------------------------


def _mas_reader_factory(file_ref: FileRef, quantity: str) -> ReaderEngine:
    return ReaderEngine(file_ref, mode="mas", model="mas", name=quantity)


def _mas_scalar_reader_factory(file_ref: FileRef, quantity: str) -> ReaderEngine:
    """A ``mode='mas'`` factory over the *unstaggered* main-mesh MAS
    scalars (``rho``/``p``/``t``, none of which carry a component
    stagger, unlike ``br``/``bt``/``bp``) -- three distinct quantity
    names sharing the same underlying synthetic grid remesh
    identically (the realdata-only :class:`TestRealMasTriplet` case
    below covers the genuine, differently-staggered br/bt/bp case)."""
    return ReaderEngine(file_ref, mode="mas", model="mas", name=quantity)


def _time_spec(t0: str | None = "2024-01-01T00:00:00") -> TimeSpec:
    return TimeSpec(
        t0=t0,
        scale="linear",
        dt=u.Quantity(1.0, "h"),
        ratio=1.0,
        deltas=(),
        table_path="",
        default_unit=u.h,
    )


def _fileset(
    directory: Path,
    quantities: tuple[str, ...],
    *,
    t0: str | None = "2024-01-01T00:00:00",
) -> FileSetEngine:
    spec = DirectorySpec(
        directory=str(directory),
        pattern="{var}{seq:06d}.h5",
        quantities=quantities,
        time=_time_spec(t0),
    )
    return FileSetEngine(spec, reader_factory=_mas_scalar_reader_factory)


class TestVectorFieldFileSet:
    def test_fileset_members_share_time_axis(self, tmp_path: Path):
        # Three quantities of one directory set -- one FileSetEngine
        # instance (a single shared time axis; "rho"/"p"/"t" are all
        # unstaggered main-mesh MAS scalars, so they remesh identically
        # off the same synthetic grid), wired via component (r, t, p)
        # into the three ports.
        for q in ("rho", "p", "t"):
            write_mas_file(tmp_path / f"{q}000001.h5", scale=1.0)
        fs = _fileset(tmp_path, ("rho", "p", "t"))
        engine = VectorFieldEngine(Member(fs, "rho"), Member(fs, "p"), Member(fs, "t"))
        engine.build()
        assert engine.time_axis is not None
        grid = engine.call("readall", sequence=1)
        assert isinstance(grid, GridDataset)
        assert set(grid.values) == set(VECTOR_COMPONENTS)

    def test_fileset_time_axis_mismatch_rejected(self, tmp_path: Path):
        dir_a, dir_b = tmp_path / "a", tmp_path / "b"
        dir_a.mkdir()
        dir_b.mkdir()
        write_mas_file(dir_a / "rho000001.h5", scale=1.0)
        write_mas_file(dir_b / "rho000001.h5", scale=2.0)
        fs_a = _fileset(dir_a, ("rho",))
        fs_b = _fileset(dir_b, ("rho",), t0="2025-01-01T00:00:00")  # different origin
        engine = VectorFieldEngine(
            Member(fs_b, "rho"), Member(fs_a, "rho"), Member(fs_a, "rho")
        )
        with pytest.raises(EngineError, match="time axis"):
            engine.build()

    def test_blank_t0_members_share_an_elapsed_time_axis(self, tmp_path: Path):
        dir_a, dir_b = tmp_path / "a", tmp_path / "b"
        dir_a.mkdir()
        dir_b.mkdir()
        write_mas_file(dir_a / "rho000001.h5", scale=1.0)
        write_mas_file(dir_b / "rho000001.h5", scale=2.0)
        fs_a = _fileset(dir_a, ("rho",), t0=None)
        fs_b = _fileset(dir_b, ("rho",), t0=None)
        engine = VectorFieldEngine(
            Member(fs_b, "rho"), Member(fs_a, "rho"), Member(fs_a, "rho")
        )
        engine.build()
        assert engine.time_axis is not None
        assert engine.time_axis.absolute is False

    def test_blank_t0_member_against_an_anchored_one_is_rejected(
        self, tmp_path: Path
    ):
        dir_a, dir_b = tmp_path / "a", tmp_path / "b"
        dir_a.mkdir()
        dir_b.mkdir()
        write_mas_file(dir_a / "rho000001.h5", scale=1.0)
        write_mas_file(dir_b / "rho000001.h5", scale=2.0)
        fs_a = _fileset(dir_a, ("rho",))
        fs_b = _fileset(dir_b, ("rho",), t0=None)
        engine = VectorFieldEngine(
            Member(fs_b, "rho"), Member(fs_a, "rho"), Member(fs_a, "rho")
        )
        with pytest.raises(EngineError, match="time axis"):
            engine.build()

    def test_call_defaults_to_the_filesets_selected_sequence(self, tmp_path: Path):
        for seq, scale in ((1, 1.0), (2, 2.0)):
            for q in ("rho", "p", "t"):
                write_mas_file(tmp_path / f"{q}{seq:06d}.h5", scale=scale)
        fs = _fileset(tmp_path, ("rho", "p", "t"))
        engine = VectorFieldEngine(Member(fs, "rho"), Member(fs, "p"), Member(fs, "t"))
        engine.build()
        assert engine.sequence == 1
        first = engine.call("readall")
        fs.select(2)
        assert engine.sequence == 2
        second = engine.call("readall")
        key = next(iter(first.values))
        assert second.values[key].value[0, 0, 0] == pytest.approx(
            2.0 * first.values[key].value[0, 0, 0]
        )

# ---------------------------------------------------------------------------
# Real data (marker: realdata) -- the psi-pinned acceptance case
# ---------------------------------------------------------------------------


@pytest.mark.realdata
class TestRealMasTriplet:
    def test_three_mas_files_default_to_canonical_vector(self, real_mas_triplet):
        """Three real MAS br/bt/bp field files -> VectorFieldEngine
        (default tolerance) merges into a canonical vector GridDataset
        -- the real triplet's independently-remeshed member grids agree
        in shape/lo-hi but drift elementwise well past ``align.rtol``
        (Vector Field's own default ``tolerance``, 1e-2, is what
        actually lets this succeed)."""
        m_r = ReaderEngine(FileRef(real_mas_triplet["br"]), mode="mas", model="mas", name="br")
        m_t = ReaderEngine(FileRef(real_mas_triplet["bt"]), mode="mas", model="mas", name="bt")
        m_p = ReaderEngine(FileRef(real_mas_triplet["bp"]), mode="mas", model="mas", name="bp")
        engine = VectorFieldEngine(Member(m_r, None), Member(m_t, None), Member(m_p, None))
        engine.build()
        grid = engine.call("readall")
        assert grid.is_vector
        assert set(grid.values) == set(VECTOR_COMPONENTS)

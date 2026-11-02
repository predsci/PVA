"""Tests for the Tracer engine, TracerNode, and the Trace materializers.

The mapfl subprocess is never started: a ``FakeTracerMP`` is
monkeypatched into the engine module, recording construction arguments,
dict-like mapfl overrides, launch points, and buffer sizes, and
returning a deterministic synthetic trace.  An opt-in integration test
at the bottom drives the real ``TracerMP`` only when real br/bt/bp
field files are discoverable.
"""

from __future__ import annotations

from pathlib import Path

import astropy.units as u
import mapflpy.utils as mapflpy_utils
import numpy as np
import pytest
from mapflpy.tracer import DEFAULT_BUFFER_SIZE, TracerMP, Traces
from mapflpy.utils import fetch_default_launch_points

from _pva.base import FieldLines, Graph
from _pva.base.engines import tracer as tracer_mod
from _pva.base.engines.reader import AxisDomain, ReaderEngine
from _pva.base.engines.tracer import (
    MAPFL_DEFAULTS,
    ROUTINES,
    TraceBundle,
    TracerEngine,
    bundle_lengths,
    fieldline_polarity,
    trace_multi_domain,
)
from _pva.base import EngineError, EvaluationError
from _pva.base.nodes.abc import Kind, PrimitiveNode, kind_of
from _pva.base.nodes.generators import TracerNode
from _pva.base.nodes.materializers import (
    _POLARITY_ATOL,
    TraceDomainNode,
    _compact_lines,
    TraceMultiDomainNode,
)
from _pva.base.nodes.readers import MASFileNode
from _pva.base import Array
from _pva.base import NODE_REGISTRY
from _pva.base import get_settings
from _pva.base.units import is_length_unit
from _pva.base.primitives import FileRef
from _pva.tests.helpers import N_POINTS, TRIPLET_R, half_mesh, write_mas_triplet


class _ArraySource(PrimitiveNode):
    """A minimal Array-producing source (a shadowing-test probe)."""

    __slots__ = ("payload",)

    def __init__(self, payload: Array, title: str | None = None) -> None:
        self.payload = payload
        super().__init__(title)

    def output_kind(self) -> Kind:
        return Kind("primitive", "array")

    def evaluate(self, inputs: dict[str, object]) -> Array:
        return self.payload


@pytest.fixture()
def paths(tmp_path: Path) -> dict[str, Path]:
    out = {}
    for name in ("br", "bt", "bp"):
        path = tmp_path / f"{name}002001.h5"
        path.write_bytes(b"")
        out[name] = path
    return out


def _engine(paths, **kwargs) -> TracerEngine:
    return TracerEngine(paths["br"], paths["bt"], paths["bp"], **kwargs)


@pytest.fixture()
def restore_tracer_timeout():
    """Snapshot and restore the live ``tracer.timeout`` setting -- the
    :class:`~_pva.base.settings.Settings` singleton is process-wide, so
    a test that changes it must put it back."""
    settings = get_settings()
    original = settings.get("tracer.timeout")
    try:
        yield settings
    finally:
        settings.set("tracer.timeout", original)


def test_tracer_mp_private_attrs_exist():
    # The engine relies on TracerMP._child (pipe-EOF fix at build)
    # and TracerMP._process (kill on interrupt) via getattr(default=
    # None) so a silent upstream rename wouldn't error — this construct-
    # without-connecting check makes such a rename loud instead.
    tracer = TracerMP()
    assert hasattr(tracer, "_child")
    assert hasattr(tracer, "_process")
    assert hasattr(tracer, "_timeout")
    assert TracerMP(timeout=7)._timeout == 7


# ---------------------------------------------------------------------------
# Engine: lifecycle
# ---------------------------------------------------------------------------


class TestEngineLifecycle:
    def test_build_constructs_and_connects(self, fake_tracer, paths):
        engine = _engine(paths, mapfl_params={"cubic_": True})
        assert not engine.built
        engine.build()
        assert engine.built
        (inst,) = fake_tracer.instances
        assert inst.br == str(paths["br"])
        assert inst.bp == str(paths["bp"])
        assert inst.params == {"cubic_": True}
        assert inst.connected
        engine.build()  # idempotent
        assert len(fake_tracer.instances) == 1

    def test_build_closes_parent_child_pipe_end(self, fake_tracer, paths):
        # With the parent's copy of the child pipe end open, a killed
        # subprocess never EOFs the pipe and an in-flight trace wait
        # sleeps out mapflpy's full timeout; build closes it so a kill
        # fails the wait immediately.
        engine = _engine(paths)
        engine.build()
        (inst,) = fake_tracer.instances
        assert inst._child.closed is True

    def test_bad_base_override_raises(self, paths):
        with pytest.raises(EngineError, match="unknown mapfl"):
            TracerEngine(
                paths["br"],
                paths["bt"],
                paths["bp"],
                mapfl_params={"bogus_key": 1},
            )

    def test_dispose_disconnects_and_is_idempotent(self, fake_tracer, paths):
        engine = _engine(paths)
        engine.build()
        (inst,) = fake_tracer.instances
        engine.dispose()
        assert not engine.built
        assert inst.disconnect_calls == 1
        engine.dispose()
        assert inst.disconnect_calls == 1  # tracer already released

    def test_dispose_never_built(self, fake_tracer, paths):
        _engine(paths).dispose()  # no error

    def test_interrupt_kills_only_dispose_deferred(self, fake_tracer, paths):
        # interrupt() is kill-only and safe from any thread — no
        # disconnect()/join() happens on the calling thread; cleanup
        # (dispose + rebuild) is deferred to the worker's next build.
        engine = _engine(paths)
        engine.build()
        (inst,) = fake_tracer.instances
        assert engine.supports_interrupt
        engine.interrupt()
        assert inst._process.killed
        assert inst.disconnect_calls == 0
        assert engine.built  # cleanup deferred, not immediate
        # The next call disposes the killed subprocess and rebuilds fresh.
        engine.call("trace_fwd", n=4)
        assert inst.disconnect_calls == 1
        assert len(fake_tracer.instances) == 2

    def test_interrupt_kill_failure_falls_back_to_terminate(self, fake_tracer, paths):
        engine = _engine(paths)
        engine.build()
        (inst,) = fake_tracer.instances
        inst._process.raise_on_kill = True
        engine.interrupt()
        assert inst._process.terminated

    def test_call_autobuilds(self, fake_tracer, paths):
        engine = _engine(paths)
        bundle = engine.call("trace_fwd", n=4)
        assert engine.built
        assert isinstance(bundle, TraceBundle)

    def test_tracer_property_exposes_the_subprocess(self, fake_tracer, paths):
        engine = _engine(paths)
        assert engine.tracer is None  # not built yet
        engine.build()
        assert engine.tracer is fake_tracer.instances[0]

    def test_default_timeout_matches_the_shipped_setting(self, fake_tracer, paths):
        from _pva.base.settings import Settings

        engine = _engine(paths)
        engine.build()
        (inst,) = fake_tracer.instances
        assert inst._timeout == Settings.DEFAULTS["tracer.timeout"] == 60.0

    def test_build_passes_timeout_setting(
        self, fake_tracer, paths, restore_tracer_timeout
    ):
        restore_tracer_timeout.set("tracer.timeout", 45.0)
        engine = _engine(paths)
        engine.build()
        (inst,) = fake_tracer.instances
        assert inst._timeout == 45.0

    def test_call_refreshes_timeout_without_rebuild(
        self, fake_tracer, paths, restore_tracer_timeout
    ):
        engine = _engine(paths)
        engine.call("trace_fwd", n=4)
        handle = engine.tracer
        restore_tracer_timeout.set("tracer.timeout", 90.0)
        engine.call("trace_fwd", n=4)
        assert engine.tracer is handle
        assert handle._timeout == 90.0
        assert handle.trace_timeouts == [60.0, 90.0]  # refreshed before the trace
        assert len(fake_tracer.instances) == 1

    def test_timeout_property(self, fake_tracer, paths, restore_tracer_timeout):
        restore_tracer_timeout.set("tracer.timeout", 75.0)
        engine = _engine(paths)
        assert engine.timeout is None
        engine.build()
        assert engine.timeout == 75.0


# ---------------------------------------------------------------------------
# Engine: call semantics
# ---------------------------------------------------------------------------


class TestEngineCall:
    def test_launch_points_from_n_r(self, fake_tracer, paths):
        engine = _engine(paths)
        engine.call("trace_fwd", n=8, r=1.05, buffer_size=500)
        (inst,) = fake_tracer.instances
        direction, lps, buffer, _ = inst.calls[0]
        assert direction == "f"
        assert buffer == 500
        np.testing.assert_allclose(lps, fetch_default_launch_points(n=8, r=1.05))

    def test_r_quantity_converted(self, fake_tracer, paths):
        engine = _engine(paths)
        engine.call("trace_fwd", n=8, r=u.Quantity(1.05, u.R_sun))
        (inst,) = fake_tracer.instances
        np.testing.assert_allclose(
            inst.calls[0][1], fetch_default_launch_points(n=8, r=1.05)
        )
        with pytest.raises(EngineError, match="length"):
            engine.call("trace_fwd", n=8, r=u.Quantity(1.0, u.s))

    def test_default_buffer_size(self, fake_tracer, paths):
        engine = _engine(paths)
        engine.call("trace_fwd", n=4)
        (inst,) = fake_tracer.instances
        assert inst.calls[0][2] == DEFAULT_BUFFER_SIZE

    def test_explicit_launch_points_win(self, fake_tracer, paths):
        engine = _engine(paths)
        lps = np.arange(12, dtype=np.float64).reshape(3, 4)
        engine.call("trace_fwd", launch_points=lps, n=99, r=5.0)
        (inst,) = fake_tracer.instances
        np.testing.assert_array_equal(inst.calls[0][1], lps)

    def test_bad_launch_points_raise(self, fake_tracer, paths):
        engine = _engine(paths)
        with pytest.raises(EngineError, match=r"\(3, N\)"):
            engine.call("trace_fwd", launch_points=np.zeros((4, 2)))

    def test_directions_route(self, fake_tracer, paths):
        engine = _engine(paths)
        engine.call("trace_fwd", n=4)
        engine.call("trace_bwd", n=4)
        engine.call("trace_fbwd", n=4)
        (inst,) = fake_tracer.instances
        assert [c[0] for c in inst.calls] == ["f", "b", "fb"]
        assert ROUTINES == ("trace_fwd", "trace_bwd", "trace_fbwd")

    def test_unknown_routine_raises(self, fake_tracer, paths):
        with pytest.raises(EngineError, match="no routine"):
            _engine(paths).call("trace_sideways")

    def test_sparse_overrides_applied_and_reset(self, fake_tracer, paths):
        engine = _engine(paths)
        engine.call("trace_fwd", n=4, cubic_=True, debug_level_=2)
        engine.call("trace_fwd", n=4)
        (inst,) = fake_tracer.instances
        first, second = inst.calls[0][3], inst.calls[1][3]
        assert first["cubic_"] is True
        assert first["debug_level_"] == 2
        assert second["cubic_"] is MAPFL_DEFAULTS["cubic_"]
        assert second["debug_level_"] == MAPFL_DEFAULTS["debug_level_"]

    def test_reset_respects_base_overrides(self, fake_tracer, paths):
        engine = _engine(paths, mapfl_params={"cubic_": True})
        engine.call("trace_fwd", n=4, cubic_=False)
        engine.call("trace_fwd", n=4)
        (inst,) = fake_tracer.instances
        assert inst.calls[0][3]["cubic_"] is False
        assert inst.calls[1][3]["cubic_"] is True  # back to the base value

    def test_unknown_override_raises(self, fake_tracer, paths):
        with pytest.raises(EngineError, match="unknown mapfl"):
            _engine(paths).call("trace_fwd", n=4, bogus_=1)

    def test_trace_failure_wrapped(self, fake_tracer, paths):
        engine = _engine(paths)
        engine.build()
        fake_tracer.instances[0].fail_next = True
        with pytest.raises(EngineError, match="fortran says no"):
            engine.call("trace_fwd", n=4)


# ---------------------------------------------------------------------------
# Engine: set_base_params (the Tracer node's mapfl dict pathway)
# ---------------------------------------------------------------------------


class TestSetBaseParams:
    def test_validates_keys(self, fake_tracer, paths):
        engine = _engine(paths)
        with pytest.raises(EngineError, match="unknown mapfl"):
            engine.set_base_params({"bogus_key": 1})

    def test_applies_to_the_live_subprocess(self, fake_tracer, paths):
        engine = _engine(paths)
        engine.build()
        (inst,) = fake_tracer.instances
        engine.set_base_params({"cubic_": True})
        assert inst.params["cubic_"] is True
        assert len(fake_tracer.instances) == 1  # no restart

    def test_dropped_base_key_resets_to_default(self, fake_tracer, paths):
        engine = _engine(paths, mapfl_params={"cubic_": True})
        engine.build()
        (inst,) = fake_tracer.instances
        engine.set_base_params({})
        assert inst.params["cubic_"] is MAPFL_DEFAULTS["cubic_"]

    def test_calls_run_defaults_base_call(self, fake_tracer, paths):
        engine = _engine(paths)
        engine.set_base_params({"cubic_": True})
        engine.call("trace_fwd", n=4)
        engine.call("trace_fwd", n=4, cubic_=False)
        engine.call("trace_fwd", n=4)
        (inst,) = fake_tracer.instances
        assert inst.calls[0][3]["cubic_"] is True  # base
        assert inst.calls[1][3]["cubic_"] is False  # call override
        assert inst.calls[2][3]["cubic_"] is True  # back to base

    def test_unchanged_base_is_a_no_op(self, fake_tracer, paths):
        engine = _engine(paths, mapfl_params={"cubic_": True})
        engine.build()
        (inst,) = fake_tracer.instances
        inst.params.clear()  # sentinel: any push would repopulate
        engine.set_base_params({"cubic_": True})
        assert inst.params == {}


# ---------------------------------------------------------------------------
# Engine: set_paths (Tracer ``time`` swaps files, no restart)
# ---------------------------------------------------------------------------


class TestSetPaths:
    def test_no_op_when_unchanged(self, fake_tracer, paths):
        engine = _engine(paths)
        engine.build()
        engine.set_paths(paths["br"], paths["bt"], paths["bp"])
        (inst,) = fake_tracer.instances
        assert inst.load_calls == []

    def test_before_build_only_updates_paths(self, fake_tracer, paths, tmp_path):
        engine = _engine(paths)
        new_br = tmp_path / "br002002.h5"
        new_br.write_bytes(b"")
        engine.set_paths(new_br, paths["bt"], paths["bp"])
        assert engine.paths[0] == str(new_br)
        assert fake_tracer.instances == []  # no subprocess started

    def test_built_engine_pushes_via_load_fields_without_restart(
        self, fake_tracer, paths, tmp_path
    ):
        engine = _engine(paths)
        engine.build()
        (inst,) = fake_tracer.instances
        new_br = tmp_path / "br002002.h5"
        new_br.write_bytes(b"")
        engine.set_paths(new_br, paths["bt"], paths["bp"])
        assert len(fake_tracer.instances) == 1  # no restart
        assert inst.load_calls == [(str(new_br), str(paths["bt"]), str(paths["bp"]))]
        assert inst.stale is True
        assert engine.paths == (str(new_br), str(paths["bt"]), str(paths["bp"]))

    def test_load_fields_failure_wrapped_in_engine_error(
        self, fake_tracer, paths, tmp_path, monkeypatch
    ):
        engine = _engine(paths)
        engine.build()
        (inst,) = fake_tracer.instances

        def _raise(*_args, **_kwargs):
            raise FileNotFoundError("gone")

        monkeypatch.setattr(inst, "load_fields", _raise)
        new_br = tmp_path / "br002002.h5"
        with pytest.raises(EngineError):
            engine.set_paths(new_br, paths["bt"], paths["bp"])


# ---------------------------------------------------------------------------
# Engine: bundle normalization
# ---------------------------------------------------------------------------


class TestBundle:
    def test_bundle_shape_and_values(self, fake_tracer, paths):
        engine = _engine(paths)
        bundle = engine.call("trace_fwd", n=4)
        assert bundle.bundle.shape == (4, 3, N_POINTS)  # (M, 3, N)
        assert bundle.n_lines == 4
        assert bundle.n_points == N_POINTS
        # geometry[i, c, l] = i + 10 c + 100 l -> bundle[l, c, i]
        assert bundle.bundle[2, 1, 3] == pytest.approx(3 + 10.0 + 200.0)
        assert set(bundle.values) == {"integral"}
        integral = bundle.values["integral"]
        assert integral.shape == (4, N_POINTS)
        np.testing.assert_allclose(integral[:, 0], np.arange(4.0))
        np.testing.assert_allclose(integral[:, -1], np.arange(4.0))

    def test_alt_layout_normalized(self, fake_tracer, paths):
        engine = _engine(paths)
        engine.build()
        geometry = np.arange(4 * N_POINTS * 3, dtype=np.float64).reshape(4, N_POINTS, 3)
        traces = Traces(
            geometry=geometry,
            start_pos=np.zeros((4, 3)),
            end_pos=np.zeros((4, 3)),
            traced_to_boundary=np.ones(4, dtype=bool),
            integral=np.arange(4.0),
        )
        bundle = engine._as_bundle(traces)
        assert bundle.bundle.shape == (4, 3, N_POINTS)
        np.testing.assert_array_equal(bundle.bundle, np.transpose(geometry, (0, 2, 1)))

    def test_bad_geometry_raises(self, fake_tracer, paths):
        engine = _engine(paths)
        engine.build()
        traces = Traces(
            geometry=np.zeros((4, 5, 6)),
            start_pos=None,
            end_pos=None,
            traced_to_boundary=None,
            integral=None,
        )
        with pytest.raises(EngineError, match="size 3"):
            engine._as_bundle(traces)

    def test_deterministic(self, fake_tracer, paths):
        engine = _engine(paths)
        a = engine.call("trace_fwd", n=4, r=1.05)
        b = engine.call("trace_fwd", n=4, r=1.05)
        np.testing.assert_array_equal(a.bundle, b.bundle)


# ---------------------------------------------------------------------------
# Engine: inter-domain tracing
# ---------------------------------------------------------------------------


class TestTraceMultiDomain:
    @pytest.fixture()
    def fake_inter(self, monkeypatch):
        calls: list[dict] = []

        def _inter(cor_tracer, hel_tracer, launch_points=None, **kwargs):
            calls.append(
                {
                    "cor": cor_tracer,
                    "hel": hel_tracer,
                    "launch_points": np.asarray(launch_points),
                    **kwargs,
                }
            )
            traces = [
                np.arange(6, dtype=float).reshape(3, 2),
                np.arange(9, dtype=float).reshape(3, 3),
            ]
            return (
                traces,
                np.array([True, False]),
                np.array([False, True]),
            )

        # _inter_domain_tracing is imported at module level, so
        # patch tracer_mod's own reference, not mapflpy.scripts'.
        monkeypatch.setattr(tracer_mod, "_inter_domain_tracing", _inter)
        return calls

    def test_bundle_nan_padded_with_flag_values(self, fake_tracer, paths, fake_inter):
        cor, hel = _engine(paths), _engine(paths)
        bundle = trace_multi_domain(cor, hel, n=4)
        assert cor.built and hel.built
        assert bundle.bundle.shape == (2, 3, 3)  # padded to the longest
        np.testing.assert_array_equal(bundle.bundle[1], np.arange(9.0).reshape(3, 3))
        np.testing.assert_array_equal(
            bundle.bundle[0, :, :2], np.arange(6.0).reshape(3, 2)
        )
        assert np.all(np.isnan(bundle.bundle[0, :, 2]))
        assert set(bundle.values) == {"to_boundary", "recross"}
        np.testing.assert_array_equal(bundle.values["to_boundary"][:, 0], [True, False])
        assert bundle.values["to_boundary"].shape == (2, 3)
        # The engines' subprocesses were the ones handed over.
        (call,) = fake_inter
        assert call["cor"] is cor.tracer
        assert call["hel"] is hel.tracer

    def test_multi_domain_refreshes_both_timeouts(
        self, fake_tracer, paths, fake_inter, restore_tracer_timeout
    ):
        cor, hel = _engine(paths), _engine(paths)
        cor.build()
        hel.build()
        restore_tracer_timeout.set("tracer.timeout", 90.0)
        trace_multi_domain(cor, hel, n=4)
        assert cor.tracer._timeout == 90.0
        assert hel.tracer._timeout == 90.0

    def test_coordination_params_forwarded_and_converted(
        self, fake_tracer, paths, fake_inter
    ):
        cor, hel = _engine(paths), _engine(paths)
        trace_multi_domain(
            cor,
            hel,
            n=4,
            r=u.Quantity(1.05, u.R_sun),
            buffer_size=500,
            maxiter=7,
            r_interface=u.Quantity(25.0, u.R_sun),
            helio_shift=u.Quantity(0.5, u.rad),
            rtol=1e-4,
        )
        (call,) = fake_inter
        assert call["buffer_size"] == 500
        assert call["maxiter"] == 7
        assert call["r_interface"] == pytest.approx(25.0)
        assert call["helio_shift"] == pytest.approx(0.5)
        assert call["rtol"] == pytest.approx(1e-4)
        np.testing.assert_allclose(
            call["launch_points"], fetch_default_launch_points(n=4, r=1.05)
        )

    def test_bad_coordination_units_raise_engine_error(
        self, fake_tracer, paths, fake_inter
    ):
        # The shared _to_float helper converts a wrong unit to
        # EngineError up front, not a bare UnitConversionError.
        cor, hel = _engine(paths), _engine(paths)
        with pytest.raises(EngineError, match="length"):
            trace_multi_domain(cor, hel, n=4, r_interface=u.Quantity(1.0, u.s))
        with pytest.raises(EngineError, match="angle"):
            trace_multi_domain(cor, hel, n=4, helio_shift=u.Quantity(1.0, u.s))

    def test_explicit_launch_points_win(self, fake_tracer, paths, fake_inter):
        cor, hel = _engine(paths), _engine(paths)
        lps = np.arange(12, dtype=np.float64).reshape(3, 4)
        trace_multi_domain(cor, hel, launch_points=lps, n=99)
        (call,) = fake_inter
        np.testing.assert_array_equal(call["launch_points"], lps)

    def test_failure_wrapped(self, fake_tracer, paths, monkeypatch):
        def boom(*args, **kwargs):
            raise RuntimeError("interface says no")

        monkeypatch.setattr(tracer_mod, "_inter_domain_tracing", boom)
        with pytest.raises(EngineError, match="interface says no"):
            trace_multi_domain(_engine(paths), _engine(paths), n=4)


# ---------------------------------------------------------------------------
# TracerNode
# ---------------------------------------------------------------------------


def _inputs(paths) -> dict[str, ReaderEngine]:
    # The Tracer's ports now accept MAS reader handles, not
    # bare FileRefs -- the engine is never built here (TracerNode only
    # reads its ``.model``/``.file`` properties), so the (deliberately
    # empty) fixture files stay valid stand-ins.
    return {name: ReaderEngine(path, mode="mas") for name, path in paths.items()}


class TestTracerNode:
    def test_registered(self):
        spec = NODE_REGISTRY.get("Tracer")
        assert spec.cls is TracerNode
        assert spec.family == "generators"

    def test_ports(self):
        node = TracerNode()
        # br/bt/bp are the only ports; a Tracer has no time rows and
        # so no drive-port catalog.
        assert list(node.inputs) == ["br", "bt", "bp"]
        assert dict(node.port_catalog()) == {}
        for name in ("br", "bt", "bp"):
            port = node.inputs[name]
            assert port.accepts(Kind("generator", "reader"))
            assert not port.accepts(Kind("dataset", "grid"))

    def test_params_are_the_mapfl_dict(self):
        node = TracerNode()
        # The parameter section is exactly the mapfl passthrough layer:
        # all 84 mapfl defaults, none changed (sparse).
        assert [p.name for p in node.params.declared] == []
        assert len(node.params.passthrough) == len(MAPFL_DEFAULTS)
        assert "cubic_" in node.params
        assert node.params.forwarded() == {}
        assert node.visible_params() == ()

    def test_mapfl_edit_fires_on_changed(self):
        node = TracerNode()
        seen = []
        node.on_changed = lambda n, p: seen.append(p.name)
        node.params.set("cubic_", True)
        assert seen == ["cubic_"]  # node params dirty the graph normally

    def test_output_kind_and_evaluate_returns_engine(self, fake_tracer, paths):
        node = TracerNode()
        assert node.output_kind() == Kind("generator", "tracer")
        engine = node.evaluate(_inputs(paths))
        assert isinstance(engine, TracerEngine)
        assert kind_of(engine) == Kind("generator", "tracer")

    def test_evaluate_pushes_mapfl_overrides(self, fake_tracer, paths):
        node = TracerNode()
        node.params.set("cubic_", True)
        engine = node.evaluate(_inputs(paths))
        engine.call("trace_fwd", n=4)
        (inst,) = fake_tracer.instances
        assert inst.calls[0][3]["cubic_"] is True
        # A later edit reaches the same engine at the next evaluate.
        node.params.set("cubic_", False)
        node.evaluate(_inputs(paths))
        engine.call("trace_fwd", n=4)
        assert inst.calls[1][3]["cubic_"] is False
        assert len(fake_tracer.instances) == 1  # never restarted

    def test_evaluate_missing_port_raises(self, fake_tracer, paths):
        node = TracerNode()
        with pytest.raises(EvaluationError, match="'bp'"):
            node.evaluate(
                {
                    "br": ReaderEngine(paths["br"], mode="mas"),
                    "bt": ReaderEngine(paths["bt"], mode="mas"),
                }
            )

    def test_evaluate_non_mas_reader_raises(self, fake_tracer, paths):
        node = TracerNode()
        inputs = _inputs(paths)
        inputs["br"] = ReaderEngine(paths["br"], mode="raw")
        with pytest.raises(EvaluationError, match="'br'"):
            node.evaluate(inputs)

    def test_evaluate_non_reader_payload_raises(self, fake_tracer, paths):
        node = TracerNode()
        inputs = _inputs(paths)
        inputs["br"] = Array(np.zeros(3))
        with pytest.raises(EvaluationError, match="'br'"):
            node.evaluate(inputs)

    def test_identity_rebuild_on_new_path(self, fake_tracer, paths, tmp_path):
        node = TracerNode()
        node.evaluate(_inputs(paths))
        first = node.engine
        other = dict(paths)
        new_br = tmp_path / "sub"
        new_br.mkdir()
        (new_br / "br.h5").write_bytes(b"")
        other["br"] = new_br / "br.h5"
        node.evaluate(_inputs(other))
        assert node.engine is not first

    def test_dispose_shuts_engine_down(self, fake_tracer, paths):
        node = TracerNode()
        node.evaluate(_inputs(paths))
        node.dispose()
        assert fake_tracer.instances[-1].disconnect_calls == 1

    def test_mapfl_pushed_once_via_set_base_params(
        self, fake_tracer, paths, monkeypatch
    ):
        # build_engine constructs the TracerEngine with an empty base
        # and does not pass mapfl_params= to the constructor (evaluate
        # always calls set_base_params right after build, so a
        # constructor push would be immediately superseded).  The
        # single push happens in evaluate.
        captured: dict[str, object] = {}
        orig_init = TracerEngine.__init__

        def spy_init(self, br, bt, bp, mapfl_params=None):
            captured["mapfl_params"] = mapfl_params
            orig_init(self, br, bt, bp, mapfl_params=mapfl_params)

        monkeypatch.setattr(TracerEngine, "__init__", spy_init)
        node = TracerNode()
        node.params.set("cubic_", True)
        engine = node.evaluate(_inputs(paths))
        assert not captured["mapfl_params"]
        engine.call("trace_fwd", n=4)
        assert fake_tracer.instances[0].calls[0][3]["cubic_"] is True


# ---------------------------------------------------------------------------
# Trace materializers
# ---------------------------------------------------------------------------


def _tracer_engine(paths) -> TracerEngine:
    node = TracerNode()
    return node.evaluate(_inputs(paths))


def _forward_node() -> TraceDomainNode:
    node = TraceDomainNode()
    node.params.set("direction", "forward")
    return node


class TestTraceMaterializers:
    def test_registered(self):
        spec = NODE_REGISTRY.get("Trace Domain")
        assert spec.cls is TraceDomainNode
        assert spec.family == "materializers"
        for old in ("Trace Forward", "Trace Backward", "Trace Forward & Backward"):
            assert old not in NODE_REGISTRY

    def test_ports_and_lps_shadowing(self):
        node = _forward_node()
        # "tracer" is the only fixed port; lps/r0/r1/buffer_size/atol
        # are all catalog-eligible now (SCHEMA § parameter ports) --
        # n/r are shadowed by "lps" so they grow none of their own.
        assert list(node.inputs) == ["tracer"]
        catalog = node.port_catalog()
        assert set(catalog) == {"lps", "r0", "r1", "buffer_size", "atol"}
        assert node.inputs["tracer"].accepts(Kind("generator", "tracer"))
        assert not node.inputs["tracer"].accepts(Kind("generator", "reader"))
        lps = catalog["lps"]
        assert lps.optional
        assert lps.shadows == ("n", "r")
        assert lps.accepts(Kind("primitive", "array"))
        assert lps.accepts(Kind("dataset", "stack"))
        assert lps.accepts(Kind("dataset", "grid"))
        assert not lps.accepts(Kind("dataset", "bogus"))

    def test_params_seeded_from_settings(self):
        node = _forward_node()
        settings = get_settings()
        assert node.params["n"].value == settings.get("tracer.n")
        assert node.params["r"].value == settings.get("tracer.r")
        assert node.params["r"].unit == "R_sun"
        # The polarity boundaries are in the field file's own radial
        # coordinate (mapfl's), never display-converted.
        for name in ("r0", "r1", "atol"):
            assert node.params[name].unit == "PSI_rsun"
            assert not is_length_unit(node.params[name].unit)
        assert node.params["buffer_size"].value == settings.get("tracer.buffer_size")
        assert node.output_kind() == Kind("dataset", "stack")

    def test_evaluate_traces_and_wraps_fieldlines(self, fake_tracer, paths):
        engine = _tracer_engine(paths)
        node = _forward_node()
        node.params.set("n", 4)
        node.params.set("buffer_size", 500)
        payload = node.evaluate({"tracer": engine})
        assert isinstance(payload, FieldLines)
        assert payload.n_lines == 4
        assert payload.n_points == N_POINTS
        # values="none" (the default): the payload carries no value
        # array at all -- integral/to_boundary/recross are engine-
        # internal, never forwarded onto the node's own output.
        assert payload.values == {}
        direction, lps, buffer, _ = fake_tracer.instances[0].calls[0]
        assert (direction, buffer) == ("f", 500)
        assert lps.shape == (3, 4)

    def test_default_direction_is_both(self):
        node = TraceDomainNode()
        assert node.params["direction"].value == "both"
        assert tuple(node.params["direction"].choices) == (
            "forward",
            "backward",
            "both",
        )

    @pytest.mark.parametrize(
        ("direction", "routine"),
        [("forward", "f"), ("backward", "b"), ("both", "fb")],
    )
    def test_direction_routes(self, fake_tracer, paths, direction, routine):
        engine = _tracer_engine(paths)
        node = TraceDomainNode()
        node.params.set("direction", direction)
        node.params.set("n", 4)
        node.evaluate({"tracer": engine})
        calls = fake_tracer.instances[0].calls
        assert [c[0] for c in calls] == [routine]
        assert "direction" not in calls[0][3]

    def test_lps_payload_overrides_the_lattice(self, fake_tracer, paths):
        engine = _tracer_engine(paths)
        node = _forward_node()
        node.params.set("n", 99)  # would be shadowed by the port
        pts = np.arange(12, dtype=np.float64).reshape(3, 4)
        node.evaluate({"tracer": engine, "lps": Array(pts)})
        np.testing.assert_array_equal(fake_tracer.instances[0].calls[0][1], pts)

    def test_nan_launch_point_gives_an_all_nan_line(self, fake_tracer, paths):
        engine = _tracer_engine(paths)
        node = _forward_node()
        node.params.set("values", "length")
        pts = np.array([[1.5, np.nan, 1.6, 1.7], [1.0, np.nan, 1.1, 1.2], [2.0, np.nan, 2.1, 2.2]])
        out = node.evaluate({"tracer": engine, "lps": Array(pts)})
        # Only the finite launch points reach the engine ...
        assert fake_tracer.instances[0].calls[0][1].shape == (3, 3)
        # ... and the NaN one comes back as a NaN row, others traced.
        assert out.n_lines == 4
        assert np.isnan(out.r.value[1]).all()
        assert np.isnan(out.t.value[1]).all()
        assert np.isnan(out.p.value[1]).all()
        assert np.isnan(out.values["length"].value[1]).all()
        for row in (0, 2, 3):
            assert np.isfinite(out.r.value[row]).any()

    @staticmethod
    def _padded_both_bundle():
        nan = np.nan
        r = np.array(
            [
                [nan, nan, 1.0, 2.0, 3.0, 4.0, nan, nan],
                [nan, 1.0, 2.0, 3.0, nan, nan, nan, nan],
                [nan, nan, nan, nan, 5.0, 6.0, 7.0, nan],
            ]
        )
        bundle = np.stack([r, np.where(np.isnan(r), nan, 0.5), r * 0.1], axis=1)
        values = {"w": np.where(np.isnan(r), nan, r + 100.0)}
        return TraceBundle(bundle, values)

    def test_compact_left_aligns_and_trims_to_the_longest_run(self):
        out = _compact_lines(self._padded_both_bundle())
        assert out.bundle.shape == (3, 3, 4)
        np.testing.assert_array_equal(out.bundle[0, 0], [1.0, 2.0, 3.0, 4.0])
        np.testing.assert_array_equal(out.bundle[1, 0, :3], [1.0, 2.0, 3.0])
        assert np.isnan(out.bundle[1, 0, 3])
        np.testing.assert_array_equal(out.bundle[2, 0, :3], [5.0, 6.0, 7.0])
        np.testing.assert_allclose(out.bundle[2, 2, :3], [0.5, 0.6, 0.7])
        np.testing.assert_array_equal(out.values["w"][0], [101.0, 102.0, 103.0, 104.0])
        assert np.isnan(out.values["w"][1, 3])

    def test_compact_leaves_a_left_aligned_bundle_but_trims_the_tail(self):
        nan = np.nan
        r = np.array([[1.0, 2.0, nan, nan, nan], [1.0, 2.0, 3.0, nan, nan]])
        bundle = np.stack([r, r, r], axis=1)
        out = _compact_lines(TraceBundle(bundle, {}))
        assert out.bundle.shape == (2, 3, 3)
        np.testing.assert_array_equal(out.bundle, bundle[:, :, :3])

    def test_endpoints_of_a_compacted_both_bundle_are_the_two_ends(self):
        from _pva.base.nodes.functions import LineEndpointsNode

        out = _compact_lines(self._padded_both_bundle())
        fl = FieldLines.from_bundle(out.bundle, {})
        start = LineEndpointsNode()
        start.params.set("end", "start")
        end = LineEndpointsNode()
        end.params.set("end", "end")
        np.testing.assert_allclose(start.evaluate({"x": fl}).r.value, [1.0, 1.0, 5.0])
        np.testing.assert_allclose(end.evaluate({"x": fl}).r.value, [4.0, 3.0, 7.0])

    def test_flow_along_lines_accepts_a_compacted_both_bundle(self, tmp_path):
        from _pva.tests.test_flow_along_lines import _steady_engine, _timing

        out = _compact_lines(self._padded_both_bundle())
        fl = FieldLines.from_bundle(out.bundle, {})
        node = _timing(duration=1.0, samples=3)
        node.params["duration"].set_unit("h")
        res = node.evaluate({"lines": fl, "field": _steady_engine(tmp_path, 0.02)})
        assert res.n_lines == 3
        assert np.isfinite(res.r.value[:, 0]).all()

    def test_tracer_base_params_reach_the_trace(self, fake_tracer, paths):
        tracer = TracerNode()
        tracer.params.set("cubic_", True)
        engine = tracer.evaluate(_inputs(paths))
        node = _forward_node()
        node.params.set("n", 4)
        node.evaluate({"tracer": engine})
        assert fake_tracer.instances[0].calls[0][3]["cubic_"] is True

    def test_failure_wrapped_as_evaluation_error(self, fake_tracer, paths):
        engine = _tracer_engine(paths)
        fake_tracer.instances[0].fail_next = True
        node = _forward_node()
        node.params.set("n", 4)
        with pytest.raises(EvaluationError, match="fortran says no"):
            node.evaluate({"tracer": engine})

    def test_missing_engine_raises(self, fake_tracer):
        node = _forward_node()
        with pytest.raises(EvaluationError, match="TracerEngine"):
            node.evaluate({})

    def test_deterministic_rerun(self, fake_tracer, paths):
        engine = _tracer_engine(paths)
        node = _forward_node()
        node.params.set("n", 4)
        a = node.evaluate({"tracer": engine})
        b = node.evaluate({"tracer": engine})
        np.testing.assert_array_equal(
            a.component("points").value, b.component("points").value
        )

    def test_lps_wired_excludes_n_r_from_forwarded(self, fake_tracer, paths):
        # A connected lps port already shadows (disables) n/r
        # via Port.shadows, honored generically by the Graph -- the
        # trace mixin's _launch_kwargs relies on forwarded() excluding
        # them on its own, with no manual kwargs.pop.  A connect/
        # disconnect through a real Graph is what actually disables
        # the shadowed params (evaluate() alone does not).
        graph = Graph()
        tracer = TracerNode()
        node = _forward_node()
        graph.add_node(tracer)
        graph.add_node(node)
        for name, path in paths.items():
            reader = MASFileNode()
            reader.params.set("path", str(path))
            graph.add_node(reader)
            graph.connect(reader.id, tracer.id, name)
        lps_source = _ArraySource(Array(np.arange(12.0).reshape(3, 4)))
        graph.add_node(lps_source)
        graph.expose_port(node.id, "lps")  # catalog-eligible
        graph.connect(lps_source.id, node.id, "lps")
        assert node.params["n"].enabled is False
        assert node.params["r"].enabled is False
        forwarded = node.params.forwarded()
        assert "n" not in forwarded
        assert "r" not in forwarded

    def test_lps_array_with_unit_rejected(self, fake_tracer, paths):
        # A bare Array lps carries no per-axis unit metadata,
        # so it must already be dimensionless (PSI-convention numbers);
        # a unit-bearing Array is rejected with a clear error.
        engine = _tracer_engine(paths)
        node = _forward_node()
        pts = np.arange(12, dtype=np.float64).reshape(3, 4) * u.km
        with pytest.raises(EvaluationError, match="dimensionless"):
            node.evaluate({"tracer": engine, "lps": Array(pts)})


class TestTraceMultiDomainNode:
    def test_registered_and_declared(self):
        spec = NODE_REGISTRY.get("Trace Multi Domain")
        assert spec.cls is TraceMultiDomainNode
        assert spec.family == "materializers"
        node = TraceMultiDomainNode()
        # "cor"/"hel" are the only fixed ports; every other numeric
        # param (r0/r1/r_interface/helio_shift/buffer_size/atol/rtol/
        # maxiter) is catalog-eligible now (SCHEMA § parameter ports)
        # -- n/r are shadowed by "lps" so they grow none of their own.
        assert list(node.inputs) == ["cor", "hel"]
        catalog = node.port_catalog()
        assert set(catalog) == {
            "lps",
            "r0",
            "r1",
            "r_interface",
            "helio_shift",
            "buffer_size",
            "atol",
            "rtol",
            "maxiter",
        }
        for port in ("cor", "hel"):
            assert node.inputs[port].accepts(Kind("generator", "tracer"))
        assert catalog["lps"].shadows == ("n", "r")
        for name in ("maxiter", "r_interface", "helio_shift", "rtol"):
            assert name in node.params
        assert node.params["r_interface"].unit == "R_sun"
        assert node.output_kind() == Kind("dataset", "stack")

    def test_evaluate_joins_domains(self, fake_tracer, paths, monkeypatch):
        calls: list[dict] = []

        def _inter(cor_tracer, hel_tracer, launch_points=None, **kwargs):
            calls.append({"cor": cor_tracer, "hel": hel_tracer, **kwargs})
            traces = [np.arange(6, dtype=float).reshape(3, 2)] * 3
            flags = np.array([True, True, False])
            return traces, flags, ~flags

        monkeypatch.setattr(tracer_mod, "_inter_domain_tracing", _inter)
        cor = TracerNode().evaluate(_inputs(paths))
        hel = TracerNode().evaluate(_inputs(paths))
        node = TraceMultiDomainNode()
        node.params.set("n", 4)
        node.params.set("r_interface", 25.0)
        payload = node.evaluate({"cor": cor, "hel": hel})
        assert isinstance(payload, FieldLines)
        assert payload.n_lines == 3
        # values="none" (the default): to_boundary/recross stay
        # engine-internal, never forwarded onto the node's output.
        assert payload.values == {}
        (call,) = calls
        assert call["cor"] is cor.tracer
        assert call["hel"] is hel.tracer
        assert call["r_interface"] == pytest.approx(25.0)
        assert call["maxiter"] == 10  # the declared default forwarded
        # The line-values params configure the node's own output, not
        # the trace_multi_domain call -- _launch_kwargs excludes them.
        for name in ("values", "r0", "r1", "atol"):
            assert name not in call

    def test_lines_are_compacted_to_start_at_index_zero(
        self, fake_tracer, paths, monkeypatch
    ):
        nan = np.nan
        padded = np.array(
            [[nan, nan, 1.0, 2.0, 3.0], [nan, nan, 0.1, 0.2, 0.3], [nan, nan, 0.5, 0.6, 0.7]]
        )
        short = np.array([[1.0, 2.0, nan, nan, nan]] * 3)

        def _inter(cor_tracer, hel_tracer, launch_points=None, **kwargs):
            flags = np.array([True, False])
            return [padded, short], flags, ~flags

        monkeypatch.setattr(tracer_mod, "_inter_domain_tracing", _inter)
        cor = TracerNode().evaluate(_inputs(paths))
        hel = TracerNode().evaluate(_inputs(paths))
        node = TraceMultiDomainNode()
        node.params.set("n", 4)
        payload = node.evaluate({"cor": cor, "hel": hel})
        assert payload.n_lines == 2
        assert payload.r.shape[1] == 3  # trimmed to the longest line
        np.testing.assert_array_equal(payload.r.value[0], [1.0, 2.0, 3.0])
        np.testing.assert_array_equal(payload.r.value[1, :2], [1.0, 2.0])
        assert np.isnan(payload.r.value[1, 2])

    def test_missing_domain_raises(self, fake_tracer, paths):
        cor = TracerNode().evaluate(_inputs(paths))
        node = TraceMultiDomainNode()
        with pytest.raises(EvaluationError, match="'hel'"):
            node.evaluate({"cor": cor})


# ---------------------------------------------------------------------------
# Trace line values (values / r0 / r1 / atol)
# ---------------------------------------------------------------------------


class TestTraceLineValues:
    _NODE_CLASSES = (
        TraceDomainNode,
        TraceMultiDomainNode,
    )

    def test_every_node_declares_values_params(self):
        for cls in self._NODE_CLASSES:
            node = cls()
            for name in ("values", "r0", "r1", "atol"):
                assert name in node.params, (cls, name)
            values_param = node.params["values"]
            assert values_param.value == "none"
            assert tuple(values_param.choices) == ("none", "polarity", "length")

    def test_visible_params_hides_boundary_params_unless_polarity(self):
        for cls in self._NODE_CLASSES:
            node = cls()
            for choice in ("none", "length"):
                node.params.set("values", choice)
                visible = node.visible_params()
                assert "r0" not in visible
                assert "r1" not in visible
                assert "atol" not in visible
            node.params.set("values", "polarity")
            visible = node.visible_params()
            assert "r0" in visible
            assert "r1" in visible
            assert "atol" in visible

    def test_boundary_radii_without_mesh_is_domain_radii(self, fake_tracer, paths):
        engine = _tracer_engine(paths)
        assert engine.mesh_radii() is None
        assert engine.boundary_radii() == pytest.approx((1.0, 300.0))

    def test_boundary_radii_clamps_to_mesh(self, fake_tracer, paths):
        engine = _tracer_engine(paths)
        engine.set_mesh_radii(1.0, 30.0)
        assert engine.boundary_radii() == pytest.approx((1.0, 30.0))
        engine.set_mesh_radii(0.9, 400.0)
        assert engine.boundary_radii() == pytest.approx((1.0, 300.0))
        engine.set_mesh_radii(1.5, 30.0)
        assert engine.boundary_radii() == pytest.approx((1.5, 30.0))
        engine.set_mesh_radii(None)
        assert engine.boundary_radii() == pytest.approx((1.0, 300.0))
        # mapfl's own domain is untouched by the mesh extent
        engine.set_mesh_radii(1.5, 30.0)
        assert engine.domain_radii() == pytest.approx((1.0, 300.0))

    def test_refresh_domains_derives_boundary_radii(self, fake_tracer, paths):
        engine = _tracer_engine(paths)
        node = _forward_node()
        node.refresh_domains({"tracer": engine})
        assert node.params["r0"].derived == pytest.approx(1.0)
        assert node.params["r1"].derived == pytest.approx(300.0)
        engine.set_mesh_radii(1.2, 30.0)
        node.refresh_domains({"tracer": engine})
        assert node.params["r0"].derived == pytest.approx(1.2)
        assert node.params["r1"].derived == pytest.approx(30.0)
        engine.set_base_params({"domain_r_max_": 20})
        node.refresh_domains({"tracer": engine})
        assert node.params["r1"].derived == pytest.approx(20.0)

    def test_multi_domain_refresh_domains_inner_outer_split(self, fake_tracer, paths):
        cor_node = TracerNode()
        cor_node.params.set("domain_r_min_", 2)
        cor_engine = cor_node.evaluate(_inputs(paths))
        cor_engine.set_mesh_radii(2.5, 30.0)
        hel_node = TracerNode()
        hel_node.params.set("domain_r_max_", 250)
        hel_engine = hel_node.evaluate(_inputs(paths))
        hel_engine.set_mesh_radii(25.0, 200.0)
        node = TraceMultiDomainNode()
        node.refresh_domains({"cor": cor_engine, "hel": hel_engine})
        assert node.params["r0"].derived == pytest.approx(2.5)
        assert node.params["r1"].derived == pytest.approx(200.0)

    def test_tracer_node_pushes_mesh_radii_from_br_reader(self, fake_tracer, paths):
        class _Reader(ReaderEngine):
            def __init__(self, path, domains=None):
                super().__init__(path, mode="mas")
                self._fake_domains = domains

            def axis_domains(self, target=None, *, remesh=False):
                assert remesh is True
                if self._fake_domains is None:
                    raise RuntimeError("probe failed")
                return self._fake_domains

        domains = (
            AxisDomain("r", 10, 1.0, 30.0, u.Unit("PSI_rsun")),
            AxisDomain("t", 10, 0.0, np.pi, u.rad),
            AxisDomain("p", 10, 0.0, 2 * np.pi, u.rad),
        )
        node = TracerNode()
        inputs = _inputs(paths)
        inputs["br"] = _Reader(paths["br"], domains)
        engine = node.evaluate(inputs)
        # Exact: a MAS mesh's 1.0 / 30.0 PSI_rsun must not become
        # 1.0004 / 30.0129 through astropy's (smaller) R_sun.
        assert engine.mesh_radii() == (1.0, 30.0)
        # No unit conversion at all -- the raw scale endpoints are the
        # boundaries whatever unit the domain declares (mapfl traces in
        # the file's own coordinates).
        inputs["br"] = _Reader(
            paths["br"], (AxisDomain("r", 10, 2.0, 40.0, u.km),) + domains[1:]
        )
        engine = node.evaluate(inputs)
        assert engine.mesh_radii() == (2.0, 40.0)
        inputs["br"] = _Reader(
            paths["br"], (AxisDomain("r", 10, 1.5, 25.0, None),) + domains[1:]
        )
        engine = node.evaluate(inputs)
        assert engine.mesh_radii() == (1.5, 25.0)
        # a failing probe falls back
        inputs["br"] = _Reader(paths["br"], None)
        engine = node.evaluate(inputs)
        assert engine.mesh_radii() is None

    def test_tracer_node_prefers_the_actual_main_r_mesh(self, fake_tracer, tmp_path):
        # A staggered MAS triplet: br is half in r (its remeshed r is an
        # averaged, shifted scale); bt/bp carry the actual main r mesh.
        # The polarity boundary radii must be the real main-mesh
        # extent, not br's averaged one.
        triplet = write_mas_triplet(tmp_path, shift_ends=True)
        inputs = {
            name: ReaderEngine(FileRef(triplet[name]), mode="mas", model="mas", name=name)
            for name in ("br", "bt", "bp")
        }
        engine = TracerNode().evaluate(inputs)
        lo, hi = engine.mesh_radii()
        assert inputs["bt"].axis_domains()[0].unit == u.Unit("PSI_rsun")
        # The raw main-mesh endpoints, unconverted (PSI_rsun).
        assert (lo, hi) == pytest.approx(
            (float(TRIPLET_R[0]), float(TRIPLET_R[-1])), rel=0, abs=1e-12
        )
        averaged = half_mesh(TRIPLET_R, shift_ends=True)
        averaged = (averaged[:-1] + averaged[1:]) / 2
        assert lo != pytest.approx(float(averaged[0]), abs=1e-9)

    def test_tracer_node_falls_back_to_br_remesh_when_no_main_r(self, fake_tracer, tmp_path):
        # Only br wired as a real file (half in r) and bt/bp unreadable
        # -> no member reports a main r mesh -> br's remeshed extent.
        triplet = write_mas_triplet(tmp_path, shift_ends=True)
        br = ReaderEngine(FileRef(triplet["br"]), mode="mas", model="mas", name="br")
        empty = {}
        for name in ("bt", "bp"):
            path = tmp_path / "empty" / f"{name}002001.h5"
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"")
            empty[name] = ReaderEngine(path, mode="mas")
        engine = TracerNode().evaluate({"br": br, **empty})
        r_dom = br.axis_domains(remesh=True)[0]
        expect = (float(r_dom.lo), float(r_dom.hi))
        assert engine.mesh_radii() == pytest.approx(expect, rel=0, abs=1e-12)

    def test_values_length_single_domain(self, fake_tracer, paths):
        engine = _tracer_engine(paths)
        node = _forward_node()
        node.params.set("n", 4)
        node.params.set("values", "length")
        payload = node.evaluate({"tracer": engine})
        assert set(payload.values) == {"length"}
        length = payload.values["length"]
        assert length.shape == (4, N_POINTS)
        expected = np.repeat(np.arange(4.0)[:, None], N_POINTS, axis=1)
        np.testing.assert_allclose(length.value, expected)

    def test_values_length_multi_domain_uses_bundle_lengths(
        self, fake_tracer, paths, monkeypatch
    ):
        def _inter(cor_tracer, hel_tracer, launch_points=None, **kwargs):
            traces = [np.arange(6, dtype=float).reshape(3, 2)] * 3
            flags = np.array([True, True, False])
            return traces, flags, ~flags

        monkeypatch.setattr(tracer_mod, "_inter_domain_tracing", _inter)
        cor = TracerNode().evaluate(_inputs(paths))
        hel = TracerNode().evaluate(_inputs(paths))
        node = TraceMultiDomainNode()
        node.params.set("n", 4)
        node.params.set("values", "length")
        payload = node.evaluate({"cor": cor, "hel": hel})
        assert set(payload.values) == {"length"}
        length = payload.values["length"].value
        # The joined bundle: every line's geometry is the same
        # arange(6).reshape(3, 2), NaN-padded to (3, 3) -- reconstruct
        # it the same way trace_multi_domain does to get the expected
        # per-line lengths.
        bundle = np.full((3, 3, 3), np.nan)
        for i in range(3):
            bundle[i, :, :2] = np.arange(6.0).reshape(3, 2)
        expected = bundle_lengths(bundle)
        np.testing.assert_allclose(length[:, 0], expected)

    def test_values_polarity(self, fake_tracer, paths, monkeypatch):
        calls: list[tuple] = []

        def fake_polarity(r0, r1, br_path, geometry, **kwargs):
            calls.append((r0, r1, br_path, geometry, kwargs))
            return np.array([2, -2, 0, 1], dtype=np.int64)

        monkeypatch.setattr(mapflpy_utils, "get_fieldline_polarity", fake_polarity)
        engine = _tracer_engine(paths)
        node = _forward_node()
        node.params.set("n", 4)
        node.params.set("values", "polarity")
        node.refresh_domains({"tracer": engine})
        payload = node.evaluate({"tracer": engine})
        assert list(payload.values) == ["polarity"]  # the only (first) array
        polarity = payload.values["polarity"]
        assert polarity.value.dtype == np.int8
        expected = np.repeat(
            np.array([2, -2, 0, 1], dtype=np.int8)[:, None], N_POINTS, axis=1
        )
        np.testing.assert_array_equal(polarity.value, expected)
        (r0, r1, br_path, geometry, kwargs) = calls[0]
        assert r0 == pytest.approx(1.0)
        assert r1 == pytest.approx(300.0)
        assert br_path == str(paths["br"])
        assert geometry.shape == (N_POINTS, 3, 4)  # (points, 3, lines)
        assert kwargs["atol"] == pytest.approx(1e-2)

    def test_values_polarity_cleared_atol_falls_back_to_default(
        self, fake_tracer, paths, monkeypatch
    ):
        # An OptionalSpinBox commits None on a cleared field even for a
        # param with a numeric default (params.py: blank means "leave
        # the engine default") -- evaluation must not crash trying to
        # float(None); it falls back to _POLARITY_ATOL instead.
        calls: list[tuple] = []

        def fake_polarity(r0, r1, br_path, geometry, **kwargs):
            calls.append((r0, r1, br_path, geometry, kwargs))
            return np.array([2, -2, 0, 1], dtype=np.int64)

        monkeypatch.setattr(mapflpy_utils, "get_fieldline_polarity", fake_polarity)
        engine = _tracer_engine(paths)
        node = _forward_node()
        node.params.set("n", 4)
        node.params.set("values", "polarity")
        node.refresh_domains({"tracer": engine})
        node.params.set("atol", None)
        payload = node.evaluate({"tracer": engine})
        assert list(payload.values) == ["polarity"]
        (_, _, _, _, kwargs) = calls[0]
        assert kwargs["atol"] == pytest.approx(_POLARITY_ATOL)

    def test_values_polarity_unresolved_boundaries_raises(self, fake_tracer, paths):
        engine = _tracer_engine(paths)
        node = _forward_node()
        node.params.set("n", 4)
        node.params.set("values", "polarity")
        # No refresh_domains call: r0/r1 stay blank, no derived default.
        with pytest.raises(EvaluationError, match="boundary radii"):
            node.evaluate({"tracer": engine})


class TestBundleLengths:
    def test_two_segment_line_matches_analytic_length(self):
        # A quarter-circle arc at r=1, t=pi/2 (equatorial), p stepping
        # 0 -> pi/4 -> pi/2 -- two equal chords of a unit circle.
        bundle = np.array(
            [
                [
                    [1.0, 1.0, 1.0],
                    [np.pi / 2, np.pi / 2, np.pi / 2],
                    [0.0, np.pi / 4, np.pi / 2],
                ]
            ]
        )
        lengths = bundle_lengths(bundle)
        chord = 2.0 * np.sin(np.pi / 8.0)
        assert lengths[0] == pytest.approx(2 * chord)

    def test_nan_tail_ignored(self):
        bundle = np.array(
            [
                [
                    [1.0, 1.0, np.nan],
                    [np.pi / 2, np.pi / 2, np.nan],
                    [0.0, np.pi / 4, np.nan],
                ]
            ]
        )
        lengths = bundle_lengths(bundle)
        chord = 2.0 * np.sin(np.pi / 8.0)
        assert lengths[0] == pytest.approx(chord)


class TestFieldlinePolarityHelper:
    def test_wraps_mapflpy_failure_in_engine_error(self, monkeypatch):
        def boom(*args, **kwargs):
            raise RuntimeError("mapfl says no")

        monkeypatch.setattr(mapflpy_utils, "get_fieldline_polarity", boom)
        bundle = np.zeros((2, 3, 4))
        with pytest.raises(EngineError, match="mapfl says no"):
            fieldline_polarity("br.h5", bundle, 1.0, 300.0, atol=1e-2)


# ---------------------------------------------------------------------------
# Opt-in integration: real tracer over real MAS fields
# ---------------------------------------------------------------------------


@pytest.mark.realdata
def test_integration_real_trace(real_mas_triplet):
    engine = TracerEngine(
        real_mas_triplet["br"], real_mas_triplet["bt"], real_mas_triplet["bp"]
    )
    try:
        bundle = engine.call("trace_fwd", n=10, r=1.05, buffer_size=300)
        assert bundle.bundle.shape[0] == 10
        assert bundle.bundle.shape[1] == 3
        lines = FieldLines.from_bundle(bundle.bundle, bundle.values)
        assert lines.n_lines == 10
    finally:
        engine.dispose()


class TestAtexitDisconnect:
    """A built engine is tracked in
    ``tracer_mod._LIVE_ENGINES`` and the module's ``atexit`` hook
    (``_disconnect_live_tracers``) disposes whatever is still connected
    at interpreter exit -- the fix for a headless script hanging in
    ``multiprocessing``'s own exit join."""

    @pytest.fixture(autouse=True)
    def _clean_registry(self):
        tracer_mod._LIVE_ENGINES.clear()
        yield
        tracer_mod._LIVE_ENGINES.clear()

    def test_build_registers_and_dispose_deregisters(self, fake_tracer, paths):
        engine = _engine(paths)
        assert id(engine) not in tracer_mod._LIVE_ENGINES
        engine.build()
        assert tracer_mod._LIVE_ENGINES[id(engine)] is engine
        engine.dispose()
        assert id(engine) not in tracer_mod._LIVE_ENGINES

    def test_hook_disconnects_every_live_engine_once(self, fake_tracer, paths):
        first, second = _engine(paths), _engine(paths)
        first.build()
        second.build()
        tracer_mod._disconnect_live_tracers()
        assert [inst.disconnect_calls for inst in fake_tracer.instances] == [1, 1]
        assert not first.built and not second.built
        assert tracer_mod._LIVE_ENGINES == {}
        tracer_mod._disconnect_live_tracers()  # idempotent
        assert [inst.disconnect_calls for inst in fake_tracer.instances] == [1, 1]

    def test_engine_dropped_without_dispose_is_still_disconnected(self, fake_tracer, paths):
        engine = _engine(paths)
        engine.build()
        del engine  # the registry keeps it reachable until exit
        tracer_mod._disconnect_live_tracers()
        (inst,) = fake_tracer.instances
        assert inst.disconnect_calls == 1

    def test_hook_is_best_effort(self, fake_tracer, paths, monkeypatch):
        bad, good = _engine(paths), _engine(paths)
        bad.build()
        good.build()
        bad_inst, good_inst = fake_tracer.instances

        def explode() -> None:
            raise RuntimeError("pipe already gone")

        monkeypatch.setattr(bad_inst, "disconnect", explode)
        tracer_mod._disconnect_live_tracers()  # no exception escapes
        assert good_inst.disconnect_calls == 1

    def test_hook_runs_before_multiprocessing_join(self):
        # atexit is LIFO: the hook must be registered *after*
        # multiprocessing.util's own _exit_function, which the module
        # guarantees by importing multiprocessing.util first.
        import multiprocessing.util as mp_util
        import sys

        assert "multiprocessing.util" in sys.modules
        assert hasattr(mp_util, "_exit_function")
        assert callable(tracer_mod._disconnect_live_tracers)

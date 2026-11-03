"""Tests for base/nodes/flow_along_lines.py (Flow Along Lines)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy import units as u

from _pva.base import NODE_REGISTRY, Array, FieldLines, Graph, StackDataset
from _pva.base.errors import EvaluationError
from _pva.base.nodes.generators import VectorFieldNode
from _pva.base.nodes.flow_along_lines import FlowAlongLinesNode
from _pva.base.geometry import rtp_to_xyz
from _pva.tests.helpers import mas_reader_node, write_mas_vectors
from _pva.views import menu_tree

#: One MAS_v in PSI_rsun per hour.
V_H = (1.0 * u.Unit("MAS_v")).to(u.Unit("PSI_rsun") / u.h).value
V_DAY = V_H * 24.0


def _steady_engine(tmp_path: Path, c: float):
    directory = tmp_path / "steady"
    paths = write_mas_vectors(directory, values=(c, 0.0, 0.0), sequence=2001)
    graph = Graph()
    vf = VectorFieldNode()
    graph.add_node(vf)
    for port, name in zip("rtp", ("vr", "vt", "vp")):
        node = mas_reader_node(paths[name])
        graph.add_node(node)
        graph.connect(node.id, vf.id, port)
    result = graph.evaluate([vf.id])
    assert vf.id not in result.failed
    return result.root_payloads[vf.id]


class TestRegistration:
    def test_registered_as_materializer(self):
        assert "Flow Along Lines" in NODE_REGISTRY
        assert NODE_REGISTRY.get("Flow Along Lines").family == "materializers"

    def test_menu_under_generators_tracer(self):
        gens = menu_tree(NODE_REGISTRY)["submenus"]["Generators"]
        assert "Flow Along Lines" in gens["submenus"]["Tracer"]["actions"]
        assert "Particles" not in gens["submenus"]

    def test_class_name_avoids_trace(self):
        assert "Trace" not in FlowAlongLinesNode.__name__

    def test_legacy_type_loads_as_flow_along_lines(self, tmp_path):
        import yaml

        from _pva.base.session import CURRENT_VERSION, load_session

        doc = {
            "version": CURRENT_VERSION,
            "nodes": [
                {
                    "id": 0,
                    "type": "Time Along Lines",
                    "title": "Time Along Lines",
                    "position": [0.0, 0.0],
                    "params": {"samples": 7},
                }
            ],
            "edges": [],
            "groups": [],
            "notes": [],
            "camera": None,
        }
        target = tmp_path / "legacy.pyv"
        target.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        node = load_session(target).node(0)
        assert isinstance(node, FlowAlongLinesNode)
        assert node.params["samples"].value == 7


def _lines(r_rows, t=1.0, p=1.0, values=None, time=None):
    r = np.asarray(r_rows, dtype=float)
    t_arr = np.where(np.isnan(r), np.nan, t)
    p_arr = np.where(np.isnan(r), np.nan, p)
    return FieldLines(
        r * u.R_sun, t_arr * u.rad, p_arr * u.rad, values or {}, time=time
    )


def _timing(duration=None, samples=5, **params):
    node = FlowAlongLinesNode()
    node.params.set("samples", samples)
    if duration is not None:
        node.params.set("duration", duration)
    for name, value in params.items():
        node.params.set(name, value)
    return node


class TestFlowAlongLines:
    def test_uniform_outflow_spacing_and_elapsed(self, tmp_path):
        c = 0.02
        engine = _steady_engine(tmp_path, c)
        lines = _lines([[1.1, 1.3, 1.5, 1.7, 1.9]])
        node = _timing(duration=2.0, samples=5, values="elapsed")
        node.params["duration"].set_unit("h")
        out = node.evaluate({"lines": lines, "field": engine})
        assert isinstance(out, FieldLines)
        dr = c * V_H * 2.0 / 4
        np.testing.assert_allclose(
            out.r.value[0], 1.1 + dr * np.arange(5), rtol=1e-5
        )
        np.testing.assert_allclose(
            out.values["elapsed"].value[0], np.linspace(0, 2.0, 5), atol=1e-12
        )
        assert out.values["elapsed"].unit == u.h
        assert node.used_files()

    def test_input_values_pass_through(self, tmp_path):
        engine = _steady_engine(tmp_path, 0.02)
        lines = _lines(
            [[1.1, 1.3, 1.5, 1.7, 1.9]],
            values={"polarity": np.full((1, 5), -1.0) * u.dimensionless_unscaled},
            time=np.array([5.0]) * u.day,
        )
        node = _timing(duration=1.0, samples=4)
        out = node.evaluate({"lines": lines, "field": engine})
        np.testing.assert_array_equal(out.values["polarity"].value, -1.0)
        assert out.time.value[0] == 5.0

    def test_with_flow_keeps_an_outward_line(self, tmp_path):
        c = 0.02
        engine = _steady_engine(tmp_path, c)
        lines = _lines([[1.1, 1.3, 1.5, 1.7, 1.9]])
        node = _timing(duration=2.0, samples=5, flow="with")
        node.params["duration"].set_unit("h")
        out = node.evaluate({"lines": lines, "field": engine})
        dr = c * V_H * 2.0 / 4
        np.testing.assert_allclose(
            out.r.value[0], 1.1 + dr * np.arange(5), rtol=1e-5
        )

    def test_with_flow_reverses_an_inward_line(self, tmp_path):
        c = 0.02
        engine = _steady_engine(tmp_path, c)
        lines = _lines(
            [[1.9, 1.7, 1.5, 1.3, 1.1]],
            values={
                "w": np.array([[5.0, 4.0, 3.0, 2.0, 1.0]]) * u.dimensionless_unscaled
            },
            time=np.array([5.0]) * u.day,
        )
        node = _timing(duration=1.0, samples=4, flow="with")
        out = node.evaluate({"lines": lines, "field": engine})
        dr = c * V_H * 1.0 / 3
        np.testing.assert_allclose(
            out.r.value[0], 1.1 + dr * np.arange(4), rtol=1e-5
        )
        w = out.values["w"].value[0]
        assert w[0] == pytest.approx(1.0)
        assert (np.diff(w) > 0).all()
        assert out.time.value[0] == 5.0
        elapsed = _timing(duration=1.0, samples=4, flow="with", values="elapsed")
        elapsed.params["duration"].set_unit("h")
        out = elapsed.evaluate({"lines": lines, "field": engine})
        np.testing.assert_allclose(
            out.values["elapsed"].value[0], np.linspace(0, 1.0, 4), atol=1e-12
        )

    def test_with_flow_reverses_an_inward_line_with_a_repeated_point(self, tmp_path):
        engine = _steady_engine(tmp_path, 0.02)
        lines = _lines([[1.7, 1.5, 1.3, 1.3, 1.1]])
        node = _timing(duration=1.0, samples=4, flow="with")
        out = node.evaluate({"lines": lines, "field": engine})
        r = out.r.value[0]
        assert r[0] == pytest.approx(1.1)
        assert np.isfinite(r).all()
        assert (np.diff(r) > 0).all()

    def test_against_flow_starts_downstream(self, tmp_path):
        c = 0.02
        engine = _steady_engine(tmp_path, c)
        lines = _lines([[1.1, 1.3, 1.5, 1.7, 1.9]])
        node = _timing(duration=1.0, samples=4, flow="against")
        node.params["duration"].set_unit("h")
        out = node.evaluate({"lines": lines, "field": engine})
        dr = c * V_H * 1.0 / 3
        np.testing.assert_allclose(
            out.r.value[0], 1.9 - dr * np.arange(4), rtol=1e-5
        )
        assert np.isfinite(out.r.value).all()
        elapsed = _timing(duration=1.0, samples=4, flow="against", values="elapsed")
        elapsed.params["duration"].set_unit("h")
        out = elapsed.evaluate({"lines": lines, "field": engine})
        np.testing.assert_allclose(
            out.values["elapsed"].value[0], np.linspace(0, 1.0, 4), atol=1e-12
        )
        speed = _timing(duration=1.0, samples=4, flow="against", values="speed")
        out = speed.evaluate({"lines": lines, "field": engine})
        sp = out.values["speed"]
        assert np.isfinite(sp.value).all()
        np.testing.assert_allclose(
            sp.to(u.Unit("MAS_v")).value, c, rtol=1e-5
        )

    def test_against_flow_on_an_inward_line(self, tmp_path):
        c = 0.02
        engine = _steady_engine(tmp_path, c)
        lines = _lines([[1.9, 1.7, 1.5, 1.3, 1.1]])
        node = _timing(duration=1.0, samples=4, flow="against")
        out = node.evaluate({"lines": lines, "field": engine})
        dr = c * V_H * 1.0 / 3
        np.testing.assert_allclose(
            out.r.value[0], 1.9 - dr * np.arange(4), rtol=1e-5
        )

    def test_orientation_uses_length_weighted_mean(self, tmp_path):
        engine = _steady_engine(tmp_path, 0.02)
        outer = _lines([[1.1, 1.3, 1.5, 1.7, 1.9, 1.75, 1.6]])
        node = _timing(duration=40.0, samples=5, flow="with", stall=0.0)
        node.params["duration"].set_unit("h")
        out = node.evaluate({"lines": outer, "field": engine})
        r = out.r.value[0]
        assert r[0] == pytest.approx(1.1)
        assert r[1] > 1.1
        assert np.isnan(r[2:]).all()
        mirrored = _lines([[1.6, 1.75, 1.9, 1.7, 1.5, 1.3, 1.1]])
        out2 = node.evaluate({"lines": mirrored, "field": engine})
        np.testing.assert_allclose(out2.r.value, out.r.value, rtol=1e-6)

    def test_zero_net_flow_keeps_stored_order(self, tmp_path):
        engine = _steady_engine(tmp_path, 0.02)
        lines = _lines([[1.1, 1.5, 1.9, 1.5, 1.1]])
        node = _timing(duration=40.0, samples=5, flow="with", stall=0.0)
        node.params["duration"].set_unit("h")
        out = node.evaluate({"lines": lines, "field": engine})
        r = out.r.value[0]
        assert r[0] == pytest.approx(1.1)
        assert r[1] > 1.1
        assert np.isnan(r[2:]).all()

    def test_legacy_flow_values_load(self, tmp_path):
        import yaml

        from _pva.base.session import CURRENT_VERSION, load_session

        for saved, expected in (
            ("along", "with"),
            ("auto", "with"),
            ("against", "against"),
        ):
            doc = {
                "version": CURRENT_VERSION,
                "nodes": [
                    {
                        "id": 0,
                        "type": "Flow Along Lines",
                        "title": "Flow Along Lines",
                        "position": [0.0, 0.0],
                        "params": {"flow": saved},
                    }
                ],
                "edges": [],
                "groups": [],
                "notes": [],
                "camera": None,
            }
            target = tmp_path / f"flow-{saved}.pyv"
            target.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
            node = load_session(target).node(0)
            assert node.params["flow"].value == expected

    def test_one_d_stack_is_one_line(self, tmp_path):
        engine = _steady_engine(tmp_path, 0.02)
        stack = StackDataset(
            np.array([1.1, 1.4, 1.7]) * u.R_sun,
            np.full(3, 1.0) * u.rad,
            np.full(3, 1.0) * u.rad,
        )
        node = _timing(duration=1.0, samples=3)
        out = node.evaluate({"lines": stack, "field": engine})
        assert isinstance(out, FieldLines)
        assert out.shape == (1, 3)

    def test_blank_duration_is_longest_travel_time(self, tmp_path):
        c = 0.02
        engine = _steady_engine(tmp_path, c)
        lines = _lines(
            [[1.1, 1.3, 1.5, 1.7, 1.9], [1.1, 1.3, np.nan, np.nan, np.nan]]
        )
        node = _timing(samples=5, values="elapsed")
        node.params["duration"].set_unit("d")
        out = node.evaluate({"lines": lines, "field": engine})
        total_days = (1.9 - 1.1) / (c * V_DAY)
        assert out.values["elapsed"].value[0, -1] == pytest.approx(total_days, rel=1e-5)
        assert np.isfinite(out.r.value[0]).all()
        assert np.isfinite(out.r.value[1, 0])
        assert np.isnan(out.r.value[1, -1])

    def test_all_stalled_blank_duration_fails(self, tmp_path):
        engine = _steady_engine(tmp_path, 0.02)
        lines = _lines([[1.1, 1.3, 1.5]])
        node = _timing(samples=4, stall=1.0e6)
        with pytest.raises(EvaluationError, match="stalls"):
            node.evaluate({"lines": lines, "field": engine})

    def test_seam_crossing_line(self, tmp_path):
        engine = _steady_engine(tmp_path, 0.02)
        p = np.array([2 * np.pi - 0.04, 2 * np.pi - 0.02, 0.0, 0.02, 0.04])
        r = np.linspace(1.2, 1.6, 5)
        lines = FieldLines(
            r[None, :] * u.R_sun,
            np.full((1, 5), 1.2) * u.rad,
            p[None, :] * u.rad,
        )
        node = _timing(samples=5)
        out = node.evaluate({"lines": lines, "field": engine})
        assert np.isfinite(out.r.value).all()
        np.testing.assert_allclose(out.r.value[0, 0], 1.2)
        np.testing.assert_allclose(out.r.value[0, -1], 1.6, rtol=1e-6)
        ends = rtp_to_xyz(np.array([out.r.value[0], out.t.value[0], out.p.value[0]]))
        assert np.isfinite(ends).all()

    def test_repeated_point(self, tmp_path):
        engine = _steady_engine(tmp_path, 0.02)
        lines = _lines([[1.1, 1.3, 1.3, 1.5, 1.7]])
        node = _timing(samples=4)
        out = node.evaluate({"lines": lines, "field": engine})
        assert np.isfinite(out.r.value).all()
        np.testing.assert_allclose(out.r.value[0, -1], 1.7, rtol=1e-6)

    def test_non_stack_fails(self, tmp_path):
        engine = _steady_engine(tmp_path, 0.02)
        with pytest.raises(EvaluationError, match="lines"):
            _timing(duration=1.0).evaluate({"lines": Array(np.ones(3)), "field": engine})

"""Tests for base/nodes/fields.py: the Poloidal Field / Toroidal
Field analytic generator nodes."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import EvaluationError, Graph, NODE_REGISTRY
from _pva.base.dataset import VECTOR_COMPONENTS
from _pva.base.nodes.fields import PoloidalFieldNode, ToroidalFieldNode
from _pva.base.session import load_session, save_session


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


class TestRegistration:
    def test_both_generators_share_the_fields_menu_path(self):
        # test_registries.py::test_fields_menu_group_count covers the
        # exact menu group membership; this checks the per-node spec.
        for name in ("Poloidal Field", "Toroidal Field"):
            spec = NODE_REGISTRY.get(name)
            assert spec.menu_path == ("Datasets", "Fields")
            assert spec.family == "datasets"


# ---------------------------------------------------------------------------
# Poloidal Field
# ---------------------------------------------------------------------------


def _rt_grids(out):
    r = out.r.to(u.R_sun).value[:, None, None]
    t = out.t.to(u.rad).value[None, :, None]
    p = out.p.to(u.rad).value[None, None, :]
    return r, t, p


class TestPoloidalField:
    def test_default_grid_is_the_l1_dipole(self):
        out = PoloidalFieldNode().evaluate({})
        assert out.variant == "vector"
        assert set(out.values) == set(VECTOR_COMPONENTS)
        assert out.shape == (50, 91, 181)
        assert out.r.unit == u.R_sun
        assert out.t.unit == u.rad
        assert out.p.unit == u.rad
        for name in VECTOR_COMPONENTS:
            assert out.values[name].unit == u.G

        r, t, _p = _rt_grids(out)
        br = out.component("values_r").value
        bt = out.component("values_theta").value
        bp = out.component("values_phi").value
        moment = 1.0
        expected_br = np.broadcast_to(2.0 * moment * np.cos(t) / r**3, br.shape)
        expected_bt = np.broadcast_to(moment * np.sin(t) / r**3, bt.shape)
        np.testing.assert_allclose(br, expected_br, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(bt, expected_bt, atol=1e-12, rtol=1e-12)
        assert np.all(bp == 0.0)

    def test_l2_matches_the_quadrupole_closed_form(self):
        node = PoloidalFieldNode()
        node.params["degree"].set(2)
        out = node.evaluate({})
        r, t, _p = _rt_grids(out)
        moment = 1.0
        br = out.component("values_r").value
        bt = out.component("values_theta").value
        expected_br = np.broadcast_to(
            3.0 * moment * (3.0 * np.cos(t) ** 2 - 1.0) / (2.0 * r**4), br.shape
        )
        expected_bt = np.broadcast_to(
            3.0 * moment * np.sin(t) * np.cos(t) / r**4, bt.shape
        )
        np.testing.assert_allclose(br, expected_br, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(bt, expected_bt, rtol=1e-10, atol=1e-12)

    def test_uniform_field_along_z_with_zero_moment(self):
        node = PoloidalFieldNode()
        node.params["moment"].set(0.0)
        node.params["uniform"].set(0.5)
        node.params["uniform_direction"].set((0.0, 0.0, 1.0))
        out = node.evaluate({})
        _r, t, _p = _rt_grids(out)
        b0 = 0.5
        br = out.component("values_r").value
        bt = out.component("values_theta").value
        bp = out.component("values_phi").value
        np.testing.assert_allclose(
            br, np.broadcast_to(b0 * np.cos(t), br.shape), rtol=1e-10, atol=1e-12
        )
        np.testing.assert_allclose(
            bt, np.broadcast_to(-b0 * np.sin(t), bt.shape), rtol=1e-10, atol=1e-12
        )
        assert np.all(bp == 0.0)

    def test_uniform_field_along_x_with_zero_moment(self):
        node = PoloidalFieldNode()
        node.params["moment"].set(0.0)
        node.params["uniform"].set(0.5)
        node.params["uniform_direction"].set((1.0, 0.0, 0.0))
        out = node.evaluate({})
        _r, _t, p = _rt_grids(out)
        b0 = 0.5
        bp = out.component("values_phi").value
        expected = np.broadcast_to(-b0 * np.sin(p), bp.shape)
        np.testing.assert_allclose(bp, expected, rtol=1e-10, atol=1e-12)

    def test_theta_range_in_radians_matches_degrees(self):
        deg_node = PoloidalFieldNode()
        deg_out = deg_node.evaluate({})

        rad_node = PoloidalFieldNode()
        rad_node.params["theta"].set_unit("rad")
        rad_node.params["theta"].set((0.0, np.pi))
        rad_out = rad_node.evaluate({})

        np.testing.assert_allclose(
            deg_out.t.to(u.rad).value, rad_out.t.to(u.rad).value
        )

    def test_phi_range_in_radians_matches_degrees(self):
        deg_node = PoloidalFieldNode()
        deg_out = deg_node.evaluate({})

        rad_node = PoloidalFieldNode()
        rad_node.params["phi"].set_unit("rad")
        rad_node.params["phi"].set((0.0, 2.0 * np.pi))
        rad_out = rad_node.evaluate({})

        np.testing.assert_allclose(
            deg_out.p.to(u.rad).value, rad_out.p.to(u.rad).value
        )

    def test_blank_r_raises_with_blank(self):
        node = PoloidalFieldNode()
        node.params["r"].set(None)
        with pytest.raises(EvaluationError, match="blank"):
            node.evaluate({})

    def test_non_increasing_r_raises_with_increasing(self):
        # RANGE's own validation already refuses lo > hi at set() time
        # (ValidationError, "RANGE requires lo <= hi"), so a decreasing
        # pair can never reach evaluate(). The reachable non-increasing
        # case is the equal-bounds one (lo == hi passes Parameter
        # validation but fails the node's own "must be increasing"
        # check).
        node = PoloidalFieldNode()
        node.params["r"].set((1.5, 1.5))
        with pytest.raises(EvaluationError, match="increasing"):
            node.evaluate({})

    def test_zero_uniform_direction_with_nonzero_uniform_raises(self):
        node = PoloidalFieldNode()
        node.params["uniform"].set(0.5)
        node.params["uniform_direction"].set((0.0, 0.0, 0.0))
        with pytest.raises(EvaluationError):
            node.evaluate({})

    def test_session_round_trip_preserves_params(self, tmp_path):
        graph = Graph()
        node = PoloidalFieldNode()
        node.params["degree"].set(2)
        node.params["moment"].set(3.0)
        node.params["uniform"].set(0.25)
        node.params["uniform_direction"].set((0.0, 1.0, 0.0))
        graph.add_node(node)

        target = save_session(graph, tmp_path / "case")
        loaded = load_session(target)
        (restored,) = loaded.nodes()
        assert restored.params.freeze() == node.params.freeze()


# ---------------------------------------------------------------------------
# Toroidal Field
# ---------------------------------------------------------------------------


class TestToroidalField:
    def test_l1_n2_matches_closed_form(self):
        node = ToroidalFieldNode()
        node.params["radial_power"].set(2)
        out = node.evaluate({})
        r, t, _p = _rt_grids(out)
        amplitude = 1.0
        br = out.component("values_r").value
        bt = out.component("values_theta").value
        bp = out.component("values_phi").value
        assert np.all(br == 0.0)
        assert np.all(bt == 0.0)
        expected = np.broadcast_to(amplitude * np.sin(t) / r**2, bp.shape)
        np.testing.assert_allclose(bp, expected, rtol=1e-10, atol=1e-12)

    def test_l2_matches_closed_form(self):
        node = ToroidalFieldNode()
        node.params["degree"].set(2)
        out = node.evaluate({})
        r, t, _p = _rt_grids(out)
        amplitude = 1.0
        n = node.params["radial_power"].value
        bp = out.component("values_phi").value
        expected = np.broadcast_to(3.0 * amplitude * np.sin(t) * np.cos(t) / r**n, bp.shape)
        np.testing.assert_allclose(bp, expected, rtol=1e-10, atol=1e-12)

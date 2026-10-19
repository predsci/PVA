"""Tests for the Volume Patch node (``_pva/base/nodes/functions/volume.py``):
registration, geometry, analytic interpolation accuracy, out-of-domain
NaN, phi periodicity, decreasing-scale/native-unit equivalence, and
``refresh_domains`` (SCHEMA § Functions > Dataset, § ``dataset(volume)``).

Module-level grid helpers mirror ``test_mesh_filters.py``'s
``scalar_grid``-style local fixtures -- no Qt needed.
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import NODE_REGISTRY, GridDataset
from _pva.base.dataset import StackDataset, VolumeDataset
from _pva.base.errors import EvaluationError
from _pva.base.geometry import rtp_to_xyz
from _pva.base.mesh import to_mesh
from _pva.base.nodes.abc import Kind
from _pva.base.nodes.functions.volume import VolumePatchNode
from _pva.base.primitives import Array


def _grid(
    nr=30,
    nt=25,
    nphi=40,
    r_lo=1.0,
    r_hi=5.0,
    t_lo=0.05,
    t_hi=np.pi - 0.05,
    p_lo=0.0,
    p_hi=2 * np.pi,
    decreasing_t=False,
    r_unit=u.R_sun,
    names=("rad",),
    scales=(1.0,),
) -> GridDataset:
    """A grid whose r/t/p scales are plain linspaces; every named value
    array is ``r * scale`` broadcast across (t, p) -- the analytic
    field :func:`_analytic` cross-checks the interpolated patch
    against, since a field that is exactly linear in ``r`` alone
    interpolates without approximation error."""
    r = np.linspace(r_lo, r_hi, nr)
    t = np.linspace(t_lo, t_hi, nt)
    if decreasing_t:
        t = t[::-1]
    p = np.linspace(p_lo, p_hi, nphi)
    rr, _tt, _pp = np.meshgrid(r, t, p, indexing="ij")
    values = {name: (rr * scale) * u.G for name, scale in zip(names, scales)}
    return GridDataset(
        u.Quantity(r, r_unit), u.Quantity(t, u.rad), u.Quantity(p, u.rad), values
    )


def _analytic(xyz: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """The true field value at Cartesian ``xyz`` (..., 3) for a grid
    built by :func:`_grid` -- ``r * scale``, i.e. ``|xyz| * scale``."""
    return np.linalg.norm(xyz, axis=-1) * scale


class TestRegistration:
    def test_registered_under_functions_dataset(self):
        spec = NODE_REGISTRY.get("Volume Patch")
        assert spec is not None
        assert spec.menu_path == ("Functions", "Dataset")
        assert spec.cls is VolumePatchNode

    def test_zero_arg_constructible(self):
        node = VolumePatchNode()
        assert node.output_kind().subtype == "volume"

    def test_ports_have_docs(self):
        node = VolumePatchNode()
        assert node.inputs["x"].doc
        catalog = node.port_catalog()
        assert "pos" in catalog
        assert catalog["pos"].doc
        assert catalog["pos"].optional
        assert catalog["pos"].shadows == ("pos",)


class TestGenericDatasetPort:
    """``x`` declares the generic ``Kind("dataset")`` (not
    ``dataset(grid)`` specifically) so a Function node's own
    (data-dependent, always-generic) output kind wires into it; the
    runtime grid check inside ``evaluate`` is what actually enforces a
    grid payload (module docstring)."""

    def test_x_port_accepts_the_generic_dataset_kind(self):
        node = VolumePatchNode()
        assert node.inputs["x"].accepted == (Kind("dataset"),)

    def test_stack_payload_on_x_fails_with_the_grid_message(self):
        node = VolumePatchNode()
        node.params.set("pos", (1.5, 1.0, 1.0))
        node.params.set("size", 0.1)
        node.params.set("resolution", 4)
        stack = StackDataset(
            u.Quantity([1.5], u.R_sun),
            u.Quantity([1.0], u.rad),
            u.Quantity([1.0], u.rad),
        )
        with pytest.raises(EvaluationError, match="grid dataset"):
            node.evaluate({"x": stack})

    def test_mesh_of_a_grid_evaluates_identically_after_demotion(self):
        grid = _grid()
        mesh_ds = to_mesh(grid)

        node_mesh = VolumePatchNode()
        node_mesh.params.set("pos", (3.0, np.pi / 2, np.pi))
        node_mesh.params.set("size", 0.3)
        node_mesh.params.set("resolution", 6)
        coerced = node_mesh.coerce_inputs({"x": mesh_ds})
        assert isinstance(coerced["x"], GridDataset)
        out_mesh = node_mesh.evaluate(coerced)

        node_grid = VolumePatchNode()
        node_grid.params.set("pos", (3.0, np.pi / 2, np.pi))
        node_grid.params.set("size", 0.3)
        node_grid.params.set("resolution", 6)
        out_grid = node_grid.evaluate({"x": grid})

        np.testing.assert_allclose(
            out_mesh.values["rad"].value, out_grid.values["rad"].value, rtol=1e-6
        )


class TestAnalyticAccuracy:
    def test_patch_fully_inside_matches_cartesian_radius(self):
        grid = _grid(names=("rad", "double_rad"), scales=(1.0, 2.0))
        node = VolumePatchNode()
        node.params.set("pos", (3.0, np.pi / 2, np.pi))
        node.params.set("size", 0.3)
        node.params.set("resolution", 9)
        out = node.evaluate({"x": grid})
        assert isinstance(out, VolumeDataset)
        assert set(out.values) == {"rad", "double_rad"}

        n = 9
        xs = out.origin.to_value(u.R_sun)[0] + out.spacing.to_value(u.R_sun)[
            0
        ] * np.arange(n)
        ys = out.origin.to_value(u.R_sun)[1] + out.spacing.to_value(u.R_sun)[
            1
        ] * np.arange(n)
        zs = out.origin.to_value(u.R_sun)[2] + out.spacing.to_value(u.R_sun)[
            2
        ] * np.arange(n)
        xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
        expected = _analytic(np.stack([xx, yy, zz], axis=-1))
        np.testing.assert_allclose(
            out.values["rad"].to_value(u.G), expected, rtol=1e-3
        )
        np.testing.assert_allclose(
            out.values["double_rad"].to_value(u.G), 2.0 * expected, rtol=1e-3
        )


class TestGeometry:
    def test_dimensions_spacing_origin(self):
        grid = _grid()
        node = VolumePatchNode()
        node.params.set("pos", (3.0, np.pi / 2, np.pi))
        node.params.set("size", 0.4)
        node.params.set("resolution", 6)
        out = node.evaluate({"x": grid})
        assert out.dimensions == (6, 6, 6)
        expected_spacing = 0.4 / 5
        np.testing.assert_allclose(
            out.spacing.to_value(u.R_sun), [expected_spacing] * 3
        )
        center = rtp_to_xyz(np.array([3.0, np.pi / 2, np.pi]))
        expected_origin = center - 0.4 / 2.0
        np.testing.assert_allclose(
            out.origin.to_value(u.R_sun), expected_origin, atol=1e-9
        )

    def test_array_pos_port_overrides_param(self):
        grid = _grid()
        node = VolumePatchNode()
        node.params.set("pos", (3.0, np.pi / 2, np.pi))
        node.params.set("size", 0.2)
        node.params.set("resolution", 4)
        port_rtp = np.array([2.0, 1.0, 0.5])
        out = node.evaluate({"x": grid, "pos": Array(u.Quantity(port_rtp, u.one))})
        expected_center = rtp_to_xyz(port_rtp)
        expected_origin = expected_center - 0.2 / 2.0
        np.testing.assert_allclose(
            out.origin.to_value(u.R_sun), expected_origin, atol=1e-9
        )

    def test_stack_pos_port_overrides_param(self):
        from _pva.base.dataset import StackDataset

        grid = _grid()
        node = VolumePatchNode()
        node.params.set("pos", (3.0, np.pi / 2, np.pi))
        node.params.set("size", 0.2)
        node.params.set("resolution", 4)
        stack = StackDataset(
            u.Quantity([2.5], u.R_sun),
            u.Quantity([1.2], u.rad),
            u.Quantity([0.3], u.rad),
        )
        out = node.evaluate({"x": grid, "pos": stack})
        expected_center = rtp_to_xyz(np.array([2.5, 1.2, 0.3]))
        expected_origin = expected_center - 0.2 / 2.0
        np.testing.assert_allclose(
            out.origin.to_value(u.R_sun), expected_origin, atol=1e-9
        )


class TestOutOfDomain:
    def test_patch_straddling_r_min_has_partial_nan(self):
        grid = _grid(r_lo=1.0, r_hi=5.0)
        node = VolumePatchNode()
        # Center near r_min so the patch straddles the inner boundary.
        node.params.set("pos", (1.0, np.pi / 2, 0.0))
        node.params.set("size", 0.6)
        node.params.set("resolution", 9)
        out = node.evaluate({"x": grid})
        arr = out.values["rad"].value
        assert np.isnan(arr).any()
        assert np.isfinite(arr).any()

    def test_patch_entirely_outside_is_all_nan_no_error(self):
        grid = _grid(r_lo=1.0, r_hi=5.0)
        node = VolumePatchNode()
        node.params.set("pos", (50.0, np.pi / 2, 0.0))
        node.params.set("size", 0.2)
        node.params.set("resolution", 4)
        out = node.evaluate({"x": grid})
        assert np.isnan(out.values["rad"].value).all()


class TestPhiHandling:
    def test_mas_style_overlap_no_nan_near_seam(self):
        # p spans [0, 2*pi] inclusive -- the MAS convention's
        # overlapping seam sample.
        grid = _grid(p_lo=0.0, p_hi=2 * np.pi, nphi=40)
        node = VolumePatchNode()
        node.params.set("pos", (3.0, np.pi / 2, 0.0))
        node.params.set("size", 0.3)
        node.params.set("resolution", 7)
        out = node.evaluate({"x": grid})
        assert not np.isnan(out.values["rad"].value).any()

    def test_shifted_seam_wraps_queries_below_start(self):
        # p spans [pi/2, pi/2 + 2*pi] -- same full-turn overlap, shifted
        # so phi = 0 (arithmetically below p[0]) must fold through the
        # wrap to land inside the grid's own domain.
        grid = _grid(p_lo=np.pi / 2, p_hi=np.pi / 2 + 2 * np.pi, nphi=40)
        node = VolumePatchNode()
        node.params.set("pos", (3.0, np.pi / 2, 0.0))
        node.params.set("size", 0.3)
        node.params.set("resolution", 7)
        out = node.evaluate({"x": grid})
        arr = out.values["rad"].value
        assert not np.isnan(arr).any()
        n = 7
        xs = out.origin.to_value(u.R_sun)[0] + out.spacing.to_value(u.R_sun)[
            0
        ] * np.arange(n)
        ys = out.origin.to_value(u.R_sun)[1] + out.spacing.to_value(u.R_sun)[
            1
        ] * np.arange(n)
        zs = out.origin.to_value(u.R_sun)[2] + out.spacing.to_value(u.R_sun)[
            2
        ] * np.arange(n)
        xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
        expected = _analytic(np.stack([xx, yy, zz], axis=-1))
        np.testing.assert_allclose(arr, expected, rtol=1e-3)


class TestDecreasingScaleAndNativeUnits:
    def test_decreasing_theta_matches_increasing(self):
        grid_inc = _grid(decreasing_t=False)
        grid_dec = _grid(decreasing_t=True)
        node_inc = VolumePatchNode()
        node_inc.params.set("pos", (3.0, np.pi / 2, np.pi))
        node_inc.params.set("size", 0.3)
        node_inc.params.set("resolution", 6)
        out_inc = node_inc.evaluate({"x": grid_inc})

        node_dec = VolumePatchNode()
        node_dec.params.set("pos", (3.0, np.pi / 2, np.pi))
        node_dec.params.set("size", 0.3)
        node_dec.params.set("resolution", 6)
        out_dec = node_dec.evaluate({"x": grid_dec})

        np.testing.assert_allclose(
            out_inc.values["rad"].value, out_dec.values["rad"].value, rtol=1e-6
        )

    def test_psi_rsun_matches_r_sun(self):
        import psi_io

        grid_rsun = _grid(r_unit=u.R_sun)
        grid_psi = _grid(r_unit=psi_io.PSI_rsun)

        node_a = VolumePatchNode()
        node_a.params.set("pos", (3.0, np.pi / 2, np.pi))
        node_a.params.set("size", 0.3)
        node_a.params.set("resolution", 6)
        out_a = node_a.evaluate({"x": grid_rsun})

        node_b = VolumePatchNode()
        node_b.params.set("pos", (3.0, np.pi / 2, np.pi))
        node_b.params.set("size", 0.3)
        node_b.params.set("resolution", 6)
        out_b = node_b.evaluate({"x": grid_psi})

        np.testing.assert_allclose(
            out_a.values["rad"].value, out_b.values["rad"].value, rtol=1e-3
        )


class TestRequireFailures:
    def test_collapsed_axis_fails(self):
        grid = _grid(nr=1, r_lo=2.0, r_hi=2.0)
        node = VolumePatchNode()
        node.params.set("pos", (2.0, np.pi / 2, 0.0))
        node.params.set("size", 0.1)
        node.params.set("resolution", 4)
        with pytest.raises(EvaluationError):
            node.evaluate({"x": grid})

    def test_no_value_array_fails(self):
        r = np.linspace(1.0, 2.0, 4)
        t = np.linspace(0.1, 3.0, 4)
        p = np.linspace(0.0, 5.0, 4)
        grid = GridDataset(
            u.Quantity(r, u.R_sun), u.Quantity(t, u.rad), u.Quantity(p, u.rad)
        )
        node = VolumePatchNode()
        node.params.set("pos", (1.5, 1.0, 1.0))
        node.params.set("size", 0.1)
        node.params.set("resolution", 4)
        with pytest.raises(EvaluationError):
            node.evaluate({"x": grid})

    def test_blank_pos_with_no_port_fails(self):
        grid = _grid()
        node = VolumePatchNode()
        node.params.set("size", 0.1)
        node.params.set("resolution", 4)
        with pytest.raises(EvaluationError):
            node.evaluate({"x": grid})


class TestRefreshDomains:
    def test_derives_pos_to_domain_midpoint(self):
        grid = _grid(r_lo=1.0, r_hi=5.0, t_lo=0.0, t_hi=np.pi, p_lo=0.0, p_hi=2 * np.pi)
        node = VolumePatchNode()
        node.refresh_domains({"x": grid})
        derived = node.params["pos"].derived
        assert derived == pytest.approx((3.0, np.pi / 2, np.pi), abs=1e-6)

    def test_user_set_pos_is_not_overwritten(self):
        grid = _grid()
        node = VolumePatchNode()
        node.params.set("pos", (1.5, 0.5, 0.5))
        node.refresh_domains({"x": grid})
        assert node.params["pos"].value == pytest.approx((1.5, 0.5, 0.5))


def test_query_on_the_polar_axis_of_a_remeshed_theta_is_interpolated():
    # A remeshed theta starts a round-off above 0; a patch point exactly
    # on the polar axis (theta = 0) must snap onto that end, not fill
    # with NaN.
    grid = _grid(t_lo=9.3e-10, t_hi=np.pi - 9.3e-10)
    node = VolumePatchNode()
    node.params.set("pos", (3.0, 0.0, 0.0))  # on the polar axis
    node.params.set("size", 0.5)
    node.params.set("resolution", 5)  # odd: the center column lies on the axis
    out = node.evaluate({"x": grid})
    assert isinstance(out, VolumeDataset)
    values = next(iter(out.values.values())).value
    assert np.isfinite(values).all()


"""Tests for base/nodes/functions/structural.py (rewritten
for the unified range-parameter convention)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import FieldLines, GridDataset, StackDataset
from _pva.base import EvaluationError, ValidationError
from _pva.base.nodes.functions import SliceNode, VSliceNode


def scalar_grid() -> GridDataset:
    return GridDataset(
        u.Quantity([1.0, 1.5, 2.0, 2.5], u.R_sun),
        u.Quantity([0.5, 1.0, 1.5], u.rad),
        u.Quantity([0.0, 1.0, 2.0, 3.0], u.rad),
        {"br": u.Quantity(np.arange(48.0).reshape(4, 3, 4), u.G)},
    )


def fieldlines() -> FieldLines:
    pts = u.Quantity(np.arange(12.0).reshape(3, 4), u.R_sun)
    return FieldLines(pts, pts, pts, {"integral": u.Quantity(pts.value, u.s)})


# -- Slice on grids ---------------------------------------------------------


def test_pin_axis_keeps_dims():
    n = SliceNode()
    n.params.set("r", (2, 2))
    out = n.evaluate({"x": scalar_grid()})
    assert out.shape == (1, 3, 4)  # size 1, never rank-drop
    np.testing.assert_allclose(out.r.value, [2.0])  # the pinned coordinate
    np.testing.assert_allclose(
        out.component("values").value, scalar_grid().component("values").value[2:3]
    )


def test_range_window_inclusive():
    n = SliceNode()
    n.params.set("theta", (0, 1))
    out = n.evaluate({"x": scalar_grid()})
    assert out.shape == (4, 2, 4)
    np.testing.assert_allclose(out.t.value, [0.5, 1.0])


def test_negative_index_pin():
    n = SliceNode()
    n.params.set("phi", (-1, -1))
    out = n.evaluate({"x": scalar_grid()})
    assert out.shape == (4, 3, 1)
    np.testing.assert_allclose(out.p.value, [3.0])


def test_blank_axis_is_full_extent():
    out = SliceNode().evaluate({"x": scalar_grid()})
    assert out.shape == (4, 3, 4)


def test_out_of_range_errors():
    n = SliceNode()
    n.params.set("r", (9, 9))
    with pytest.raises(EvaluationError, match="out of range"):
        n.evaluate({"x": scalar_grid()})


def test_intrange_rejects_lo_greater_than_hi():
    n = SliceNode()
    with pytest.raises(ValidationError):
        n.params.set("r", (3, 1))


# -- VSlice on grids ----------------------------------------------------


def test_vslice_window():
    n = VSliceNode()
    n.params.set("r", (1.4, 2.1))
    out = n.evaluate({"x": scalar_grid()})
    assert out.shape == (2, 3, 4)
    np.testing.assert_allclose(out.r.value, [1.5, 2.0])


def test_vslice_pin_snaps_nearest():
    n = VSliceNode()
    n.params.set("r", (1.6, 1.6))
    out = n.evaluate({"x": scalar_grid()})
    assert out.shape == (1, 3, 4)
    np.testing.assert_allclose(out.r.value, [1.5])


def test_vslice_empty_window_errors():
    n = VSliceNode()
    n.params.set("r", (5.0, 6.0))
    with pytest.raises(EvaluationError, match="no scale points"):
        n.evaluate({"x": scalar_grid()})


def test_vslice_blank_axis_is_full_extent():
    out = VSliceNode().evaluate({"x": scalar_grid()})
    assert out.shape == (4, 3, 4)


def test_vslice_rejects_stacks():
    n = VSliceNode()
    with pytest.raises(EvaluationError, match="grids"):
        n.evaluate({"x": fieldlines()})


def dimensionless_grid() -> GridDataset:
    """A raw-HDF-path grid: scales carry no unit
    metadata, unlike the MAS path's ``scalar_grid()``."""
    dimensionless = u.dimensionless_unscaled
    return GridDataset(
        u.Quantity([1.0, 1.5, 2.0, 2.5], dimensionless),
        u.Quantity([0.5, 1.0, 1.5], dimensionless),
        u.Quantity([0.0, 1.0, 2.0, 3.0], dimensionless),
        {"br": u.Quantity(np.arange(48.0).reshape(4, 3, 4), u.G)},
    )


def test_vslice_dimensionless_scale_compares_bare_numbers():
    # A dimensionless scale (the raw path) has nothing for the
    # window's R_sun-default unit to convert onto -- compare bare
    # numbers instead of raising a UnitConversionError.
    n = VSliceNode()
    n.params.set("r", (1.4, 2.1))
    out = n.evaluate({"x": dimensionless_grid()})
    assert out.shape == (2, 3, 4)
    np.testing.assert_allclose(out.r.value, [1.5, 2.0])


def test_vslice_refresh_domains_on_dimensionless_scale():
    # refresh_domains must not raise trying to convert the native
    # dimensionless span into the param's R_sun unit either.
    n = VSliceNode()
    n.refresh_domains({"x": dimensionless_grid()})
    r_param = n.params["r"]
    assert r_param.minimum == pytest.approx(1.0, abs=1e-4)
    assert r_param.maximum == pytest.approx(2.5, abs=1e-4)


def test_vslice_does_not_declare_stack_only_params():
    # VSlice structurally rejects stack input, so it drops the
    # stack-only line/point window params Slice keeps.
    n = VSliceNode()
    for name in ("line", "point"):
        assert name not in n.params


def test_slice_still_declares_stack_only_params():
    n = SliceNode()
    for name in ("line", "point"):
        assert name in n.params


def test_old_per_axis_flag_params_are_gone():
    n = SliceNode()
    for axis in ("r", "theta", "phi"):
        for suffix in ("_enabled", "_lo", "_hi"):
            assert f"{axis}{suffix}" not in n.params
    for name in ("line_lo", "line_hi", "point_lo", "point_hi"):
        assert name not in n.params


# -- Slice on stacks ----------------------------------------------------


def test_stack_line_window():
    n = SliceNode()
    n.params.set("line", (1, 2))
    out = n.evaluate({"x": fieldlines()})
    assert isinstance(out, FieldLines)
    assert out.shape == (2, 4)
    np.testing.assert_allclose(out.r.value, fieldlines().r.value[1:3])


def test_stack_point_pin():
    n = SliceNode()
    n.params.set("line", (2, 2))
    n.params.set("point", (3, 3))  # point i of line j
    out = n.evaluate({"x": fieldlines()})
    assert out.shape == (1, 1)
    np.testing.assert_allclose(out.r.value, [[11.0]])
    np.testing.assert_allclose(out.component("integral").value, [[11.0]])


def test_stack_line_window_carries_time():
    fl = FieldLines(
        *(fieldlines().r, fieldlines().t, fieldlines().p),
        fieldlines().values,
        time=u.Quantity([0.0, 1.0, 2.0], u.day),
    )
    n = SliceNode()
    n.params.set("line", (1, 2))
    out = n.evaluate({"x": fl})
    assert out.time is not None
    np.testing.assert_allclose(out.time.value, [1.0, 2.0])


def test_1d_stack_point_window_carries_time():
    pts = u.Quantity(np.arange(5.0), u.R_sun)
    stack = StackDataset(pts, pts, pts, time=u.Quantity(np.arange(5.0), u.day))
    n = SliceNode()
    n.params.set("point", (1, 3))
    out = n.evaluate({"x": stack})
    np.testing.assert_allclose(out.time.value, [1.0, 2.0, 3.0])


def test_1d_stack_point_window():
    pts = u.Quantity(np.arange(5.0), u.R_sun)
    stack = StackDataset(pts, pts, pts)
    n = SliceNode()
    n.params.set("point", (1, 3))
    out = n.evaluate({"x": stack})
    assert out.shape == (3,)
    np.testing.assert_allclose(out.r.value, [1.0, 2.0, 3.0])


def test_1d_stack_rejects_line_window():
    pts = u.Quantity(np.arange(5.0), u.R_sun)
    stack = StackDataset(pts, pts, pts)
    n = SliceNode()
    n.params.set("line", (0, 0))
    with pytest.raises(EvaluationError, match="no line axis"):
        n.evaluate({"x": stack})


def test_no_windows_is_identity():
    out = SliceNode().evaluate({"x": scalar_grid()})
    assert out.shape == (4, 3, 4)


# -- refresh_domains (SCHEMA, derived defaults) --------------------------


class TestSliceRefreshDomains:
    def test_grid_derives_index_extent_per_axis(self):
        n = SliceNode()
        n.refresh_domains({"x": scalar_grid()})
        assert n.params["r"].derived == (0, 3)
        assert n.params["theta"].derived == (0, 2)
        assert n.params["phi"].derived == (0, 3)

    def test_grid_derive_does_not_bound_negative_indices(self):
        # Structural index windows accept negative indices (SCHEMA):
        # refresh_domains must not clamp `minimum`, or a negative pin
        # would be rejected before evaluation ever sees it.
        n = SliceNode()
        n.refresh_domains({"x": scalar_grid()})
        assert n.params["r"].minimum is None
        n.params.set("r", (-1, -1))  # still legal after the refresh
        out = n.evaluate({"x": scalar_grid()})
        assert out.shape == (1, 3, 4)

    def test_1d_stack_derives_point_extent_only(self):
        pts = u.Quantity(np.arange(5.0), u.R_sun)
        n = SliceNode()
        n.refresh_domains({"x": StackDataset(pts, pts, pts)})
        assert n.params["point"].derived == (0, 4)
        assert n.params["line"].derived is None

    def test_2d_stack_derives_line_and_point_extent(self):
        n = SliceNode()
        n.refresh_domains({"x": fieldlines()})
        assert n.params["line"].derived == (0, 2)
        assert n.params["point"].derived == (0, 3)

    def test_unconnected_input_leaves_domains_untouched(self):
        n = SliceNode()
        n.refresh_domains({})
        assert n.params["r"].derived is None


class TestVSliceRefreshDomains:
    def test_angle_windows_default_to_degrees(self):
        """Degrees are the app-wide angle default -- the
        VSlice theta/phi value windows open in degrees, ``r`` in R_sun
        (Slice's windows are unit-less index ranges)."""
        node = VSliceNode()
        assert node.params["r"].unit == "R_sun"
        for name in ("theta", "phi"):
            assert node.params[name].unit == "deg"
            assert node.params[name].unit_choices == ["deg", "rad"]

    def test_derives_bounds_and_derived_in_native_unit(self):
        n = VSliceNode()
        n.refresh_domains({"x": scalar_grid()})
        r_param = n.params["r"]
        assert r_param.minimum == pytest.approx(1.0, abs=1e-4)
        assert r_param.maximum == pytest.approx(2.5, abs=1e-4)
        assert r_param.derived == (pytest.approx(1.0), pytest.approx(2.5))

    def test_derives_in_the_parameter_current_unit(self):
        n = VSliceNode()
        n.params["theta"].set_unit("deg")
        n.refresh_domains({"x": scalar_grid()})
        theta = n.params["theta"]
        assert theta.minimum == pytest.approx(np.degrees(0.5), abs=1e-3)
        assert theta.maximum == pytest.approx(np.degrees(1.5), abs=1e-3)
        assert theta.derived == (
            pytest.approx(np.degrees(0.5)),
            pytest.approx(np.degrees(1.5)),
        )

    def test_stack_input_is_a_no_op(self):
        n = VSliceNode()
        n.refresh_domains({"x": fieldlines()})
        assert n.params["r"].derived is None


# -- VSlice: window endpoints are in the parameter's own unit ------------


def test_vslice_deg_window_on_rad_scale():
    n = VSliceNode()
    n.params["theta"].set_unit("deg")
    lo_deg = float(np.degrees(0.5))
    hi_deg = float(np.degrees(1.0))
    n.params.set("theta", (lo_deg, hi_deg))
    out = n.evaluate({"x": scalar_grid()})
    np.testing.assert_allclose(out.t.value, [0.5, 1.0])


def test_vslice_au_window_on_r_sun_scale():
    n = VSliceNode()
    n.params["r"].set_unit("AU")
    # Well clear of the 1.0/2.0 R_sun scale points themselves -- a
    # double round-trip through AU can land an exact-boundary endpoint
    # a hair outside its own scale point.
    lo_au = float(u.Quantity(0.9, u.R_sun).to(u.AU).value)
    hi_au = float(u.Quantity(2.2, u.R_sun).to(u.AU).value)
    n.params.set("r", (lo_au, hi_au))
    out = n.evaluate({"x": scalar_grid()})
    np.testing.assert_allclose(out.r.value, [1.0, 1.5, 2.0])


def test_vslice_empty_window_error_reports_param_unit():
    n = VSliceNode()
    n.params["theta"].set_unit("deg")
    n.params.set("theta", (400.0, 500.0))  # nothing there, in degrees
    with pytest.raises(EvaluationError, match=r"\(deg\)"):
        n.evaluate({"x": scalar_grid()})


# -- VSlice: a live unit change re-derives bounds/derived -----------------


def test_vslice_unit_change_rederives_bounds_and_accepts_new_value():
    n = VSliceNode()
    n.refresh_domains({"x": scalar_grid()})
    r_param = n.params["r"]
    assert r_param.minimum == pytest.approx(1.0, abs=1e-4)  # native R_sun bounds
    assert r_param.maximum == pytest.approx(2.5, abs=1e-4)

    r_param.set_unit("AU")
    expected_lo = float(u.Quantity(1.0, u.R_sun).to(u.AU).value)
    expected_hi = float(u.Quantity(2.5, u.R_sun).to(u.AU).value)
    assert r_param.minimum == pytest.approx(expected_lo, abs=1e-4)
    assert r_param.maximum == pytest.approx(expected_hi, abs=1e-4)
    assert r_param.derived == (pytest.approx(expected_lo), pytest.approx(expected_hi))

    # A value valid under the new (AU) bounds is accepted -- it would
    # have been rejected against the stale R_sun-scaled bounds.
    r_param.set((expected_lo, expected_hi))
    assert r_param.value == (pytest.approx(expected_lo), pytest.approx(expected_hi))


def _surface():
    from _pva.base import SurfaceDataset

    n = 4
    r = np.linspace(1.0, 2.0, n) * u.R_sun
    t = np.linspace(0.0, 3.0, n) * u.rad
    p = np.linspace(0.0, 6.0, n) * u.rad
    faces = np.array([3, 0, 1, 2, 3, 0, 2, 3])
    return SurfaceDataset(r, t, p, {}, faces=faces)


def test_surface_point_window_drops_faces():
    """A point window that changes the point count returns a plain stack
    (SCHEMA § Datasets faces rule, via ``rebuild_stack``)."""
    from _pva.base import SurfaceDataset

    n = SliceNode()
    n.params.set("point", (1, 2))
    out = n.evaluate({"x": _surface()})
    assert type(out) is StackDataset
    assert not isinstance(out, SurfaceDataset)
    assert out.shape == (2,)


def test_surface_full_point_window_keeps_faces():
    """A window spanning every point keeps the surface and its faces."""
    from _pva.base import SurfaceDataset

    n = SliceNode()
    n.params.set("point", (0, 3))
    out = n.evaluate({"x": _surface()})
    assert isinstance(out, SurfaceDataset)
    assert out.n_faces == 2


def _grid_with_remeshed_phi() -> GridDataset:
    return GridDataset(
        u.Quantity([1.0, 1.5, 2.0, 2.5], u.R_sun),
        u.Quantity([0.5, 1.0, 1.5], u.rad),
        u.Quantity([9.3e-10, 1.0, 2.0, 3.0], u.rad),
        {"br": u.Quantity(np.arange(48.0).reshape(4, 3, 4), u.G)},
    )


def test_vslice_window_typed_at_exact_zero_keeps_a_round_off_first_point():
    n = VSliceNode()
    n.params["phi"].set_unit("rad")
    n.params.set("phi", (0.0, 1.5))
    out = n.evaluate({"x": _grid_with_remeshed_phi()})
    assert out.shape == (4, 3, 2)
    np.testing.assert_allclose(out.p.value, [9.3e-10, 1.0])


def test_vslice_bounds_admit_a_window_typed_at_exact_zero():
    n = VSliceNode()
    n.refresh_domains({"x": _grid_with_remeshed_phi()})
    param = n.params["phi"]
    param.set_unit("rad")
    assert param.minimum < 0.0 < 9.3e-10  # the bound sits one tolerance below the data
    assert param.derived == (pytest.approx(9.3e-10, abs=1e-12), pytest.approx(3.0))
    param.set((0.0, 1.5))  # accepted, not rejected by a hard minimum of 9e-10

"""Tests for base/geometry.py.

``points_from_payload`` moved here from
``base/nodes/materializers.py`` (where it was ``launch_points_from``,
still exported as an alias for backward compatibility) so the shared
launch/position-payload coercion is tested at its new home -- shared by
the Tracer/Interpolate materializers and the Shapes constructors'
position ports (``nodes/shapes.py``).
"""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest

from _pva.base import FieldLines, GridDataset, StackDataset
from _pva.base.errors import EvaluationError
from _pva.base.geometry import (
    point_from_payload,
    points_from_payload,
    rtp_to_xyz,
    spherical_basis_to_xyz,
    spherical_basis_to_xyz_many,
)
from _pva.base.primitives import Array


# ---------------------------------------------------------------------------
# points_from_payload (the shared lps-payload convention)
# ---------------------------------------------------------------------------


class TestPointsFromPayload:
    def test_bare_array(self):
        pts = np.arange(12, dtype=np.float64).reshape(3, 4)
        np.testing.assert_array_equal(points_from_payload(Array(pts)), pts)

    def test_bad_array_shape_raises(self):
        with pytest.raises(EvaluationError, match=r"\(3, N\)"):
            points_from_payload(Array(np.zeros((4, 2))))

    def test_flat_triple_is_one_launch_point(self):
        # A picked point / manual Array entry: a 1-D (r, t, p) triple.
        lps = points_from_payload(Array(np.array([2.5, 1.2, 0.4])))
        assert lps.shape == (3, 1)
        np.testing.assert_allclose(lps[:, 0], [2.5, 1.2, 0.4])

    def test_stack_converts_units_and_flattens(self):
        stack = StackDataset(
            np.array([1.0, 2.0]) * u.R_sun,
            np.array([90.0, 45.0]) * u.deg,
            np.array([0.0, 180.0]) * u.deg,
        )
        lps = points_from_payload(stack)
        np.testing.assert_allclose(lps[0], [1.0, 2.0])
        np.testing.assert_allclose(lps[1], [np.pi / 2, np.pi / 4])
        np.testing.assert_allclose(lps[2], [0.0, np.pi])

    def test_incompatible_unit_raises(self):
        stack = StackDataset(
            np.array([1.0]) * u.s,  # not a length
            np.array([1.0]) * u.rad,
            np.array([1.0]) * u.rad,
        )
        with pytest.raises(EvaluationError, match="does not convert"):
            points_from_payload(stack)

    def test_fieldlines_nan_padding_dropped(self):
        pts = np.array([[1.0, 1.5, np.nan], [2.0, 2.5, 3.0]])
        lines = FieldLines(pts * u.one, pts * u.one, pts * u.one)
        lps = points_from_payload(lines)
        assert lps.shape == (3, 5)  # six points, one NaN column dropped
        np.testing.assert_allclose(lps[0], [1.0, 1.5, 2.0, 2.5, 3.0])

    def test_all_nan_raises(self):
        arr = np.full((3, 2), np.nan)
        with pytest.raises(EvaluationError, match="no finite"):
            points_from_payload(Array(arr))

    def test_unsupported_payload_raises(self):
        with pytest.raises(EvaluationError, match="point stack"):
            points_from_payload(object())

    def test_grid_meshgrids_and_ravels(self):
        grid = GridDataset(
            np.array([1.0, 2.0]) * u.R_sun,
            np.array([90.0]) * u.deg,
            np.array([0.0, 180.0, 270.0]) * u.deg,
        )
        lps = points_from_payload(grid)
        assert lps.shape == (3, 6)  # 2 * 1 * 3 grid points, C order
        np.testing.assert_allclose(lps[0], [1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
        np.testing.assert_allclose(lps[1], np.full(6, np.pi / 2))
        np.testing.assert_allclose(lps[2], np.tile([0.0, np.pi, 1.5 * np.pi], 2))

    def test_grid_incompatible_unit_raises(self):
        grid = GridDataset(
            np.array([1.0, 2.0]) * u.s,  # not a length
            np.array([1.0]) * u.rad,
            np.array([1.0]) * u.rad,
        )
        with pytest.raises(EvaluationError, match="does not convert"):
            points_from_payload(grid)


# ---------------------------------------------------------------------------
# point_from_payload (the Camera node's ``pos``-port convention)
# ---------------------------------------------------------------------------


class TestPointFromPayload:
    @pytest.mark.parametrize("shape", [(3,), (3, 1), (1, 3)])
    def test_array_shapes_read_by_raw_value(self, shape):
        # Regardless of unit (unlike points_from_payload's Array rule).
        arr = np.array([2.5, 1.2, 0.4]).reshape(shape)
        point = point_from_payload(Array(arr * u.G))
        assert point.shape == (3,)
        np.testing.assert_allclose(point, [2.5, 1.2, 0.4])

    def test_bad_array_size_raises(self):
        with pytest.raises(EvaluationError, match="3 elements"):
            point_from_payload(Array(np.zeros(4)))

    def test_stack_takes_first_finite_point(self):
        stack = StackDataset(
            np.array([1.0, 2.0]) * u.R_sun,
            np.array([90.0, 45.0]) * u.deg,
            np.array([0.0, 180.0]) * u.deg,
        )
        point = point_from_payload(stack)
        assert point.shape == (3,)
        np.testing.assert_allclose(point, [1.0, np.pi / 2, 0.0])

    def test_grid_takes_first_point(self):
        grid = GridDataset(
            np.array([1.0, 2.0]) * u.R_sun,
            np.array([90.0]) * u.deg,
            np.array([0.0, 180.0, 270.0]) * u.deg,
        )
        point = point_from_payload(grid)
        np.testing.assert_allclose(point, [1.0, np.pi / 2, 0.0])

    def test_unsupported_payload_raises(self):
        with pytest.raises(EvaluationError, match="Array or a dataset"):
            point_from_payload(object())


# ---------------------------------------------------------------------------
# spherical_basis_to_xyz / _many (spherical directions)
# ---------------------------------------------------------------------------


class TestSphericalBasisToXyz:
    def test_spherical_basis_to_xyz_radial_is_position_direction(self):
        # e_r at (t, p) always points along the same unit vector as the
        # position (r=1, t, p) itself -- pyvisual's inverted-name
        # cartesian_to_spherical_vec rotates the local basis into
        # Cartesian, pinned here against our own rtp_to_xyz.
        for t, p in [(0.3, 0.0), (1.2, 2.1), (np.pi / 2, np.pi), (2.5, 5.0)]:
            vx, vy, vz = spherical_basis_to_xyz((1.0, 0.0, 0.0), t, p)
            expected = rtp_to_xyz(np.array([1.0, t, p]))
            np.testing.assert_allclose([vx, vy, vz], expected, atol=1e-12)

    def test_spherical_basis_to_xyz_theta_at_equator_points_minus_z(self):
        for p in (0.0, 1.0, 3.5):
            v = spherical_basis_to_xyz((0.0, 1.0, 0.0), np.pi / 2, p)
            np.testing.assert_allclose(v, [0.0, 0.0, -1.0], atol=1e-12)

    def test_spherical_basis_to_xyz_phi_at_p0_points_plus_y(self):
        v = spherical_basis_to_xyz((0.0, 0.0, 1.0), np.pi / 2, 0.0)
        np.testing.assert_allclose(v, [0.0, 1.0, 0.0], atol=1e-12)

    def test_spherical_basis_to_xyz_many_matches_scalar_rowwise(self):
        rng = np.random.default_rng(0)
        t = rng.uniform(0.1, np.pi - 0.1, size=6)
        p = rng.uniform(0.0, 2.0 * np.pi, size=6)
        v_rtp = (0.4, -0.7, 1.1)
        many = spherical_basis_to_xyz_many(v_rtp, t, p)
        assert many.shape == (6, 3)
        for i in range(6):
            expected = spherical_basis_to_xyz(v_rtp, t[i], p[i])
            np.testing.assert_allclose(many[i], expected, atol=1e-12)


# ---------------------------------------------------------------------------
# Backward-compatible alias
# ---------------------------------------------------------------------------


class TestLaunchPointsFromAlias:
    def test_launch_points_from_alias(self):
        from _pva.base.nodes import materializers

        assert materializers.launch_points_from is points_from_payload

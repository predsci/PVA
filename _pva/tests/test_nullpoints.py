"""Tests for base/nullpoints.py (numerics) and the Null Points node
(base/nodes/functions/calculus.py)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import EvaluationError
from _pva.base.dataset import VECTOR_COMPONENTS, GridDataset
from _pva.base.mesh import from_mesh
from _pva.base.nodes.fields import PoloidalFieldNode
from _pva.base.nodes.functions.calculus import NullPointsNode
from _pva.base import nullpoints as npz


def _linear_field(J: np.ndarray, p0: np.ndarray, coords: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample ``B(p) = J (p - p0)`` on the full meshgrid of ``coords``
    along every axis (used to build exact-linear test fields whose
    only null is at ``p0``)."""
    r, t, p = np.meshgrid(coords, coords, coords, indexing="ij")
    pts = np.stack([r.ravel(), t.ravel(), p.ravel()], axis=1) - p0
    b = pts @ J.T
    shape = r.shape
    return b[:, 0].reshape(shape), b[:, 1].reshape(shape), b[:, 2].reshape(shape)


# ---------------------------------------------------------------------------
# Stage 1 -- candidate_cells
# ---------------------------------------------------------------------------


class TestCandidateCells:
    _J = np.array([[1.0, 0.2, 0.0], [0.0, -2.0, 0.1], [0.3, 0.0, 1.5]])

    def test_null_at_grid_point_gives_every_touching_cell(self):
        # A null exactly at the center grid point of a 3x3x3 field
        # touches all eight surrounding cells.
        fr, ft, fp = _linear_field(self._J, np.array([1.0, 1.0, 1.0]), np.arange(3.0))
        cells = npz.candidate_cells(fr, ft, fp)
        assert sorted(map(tuple, cells)) == [
            (a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)
        ]

    def test_offset_null_gives_the_single_containing_cell(self):
        fr, ft, fp = _linear_field(self._J, np.array([1.3, 1.4, 1.2]), np.arange(3.0))
        cells = npz.candidate_cells(fr, ft, fp)
        assert cells.tolist() == [[1, 1, 1]]

    def test_nan_corner_excludes_every_touching_cell(self):
        fr, ft, fp = _linear_field(self._J, np.array([1.0, 1.0, 1.0]), np.arange(3.0))
        fr = fr.copy()
        fr[1, 1, 1] = np.nan
        cells = npz.candidate_cells(fr, ft, fp)
        assert cells.shape[0] == 0


# ---------------------------------------------------------------------------
# Stage 2 -- face_crossings / cell_has_null
# ---------------------------------------------------------------------------


class TestFaceCrossings:
    def test_solve_face_pair_two_known_intersections(self):
        # fi = s*t - 0.2, fj = s + t - 0.9: the zero curves genuinely
        # cross twice, at (0.4, 0.5) and (0.5, 0.4).
        fi = npz._bilinear_coeffs(np.array([[-0.2, -0.2], [-0.2, 0.8]]))
        fj = npz._bilinear_coeffs(np.array([[-0.9, 0.1], [0.1, 1.1]]))
        fk = npz._bilinear_coeffs(np.array([[1.0, 1.0], [1.0, 1.0]]))
        out = npz._solve_face_pair(fi, fj, fk)
        assert len(out) == 2
        roots = sorted((round(s, 6), round(t, 6)) for s, t, _ in out)
        assert roots == [(0.4, 0.5), (0.5, 0.4)]

    def test_solve_face_pair_degenerate_linear_case(self):
        # fi = s (a line), fj = t - 0.5 (a line): a2 == 0 (no d terms)
        # but a1 != 0 -- the "linear" branch, one root.
        fi = npz._bilinear_coeffs(np.array([[0.0, 0.0], [1.0, 1.0]]))
        fj = npz._bilinear_coeffs(np.array([[-0.5, 0.5], [-0.5, 0.5]]))
        fk = npz._bilinear_coeffs(np.array([[2.0, 2.0], [2.0, 2.0]]))
        out = npz._solve_face_pair(fi, fj, fk)
        assert len(out) == 1
        s, t, fk_val = out[0]
        assert s == pytest.approx(0.0)
        assert t == pytest.approx(0.5)

    def test_solve_face_pair_parallel_lines_no_intersection(self):
        # fi = s - 0.3, fj = s - 0.7: parallel vertical lines never
        # cross -- both the quadratic and linear coefficients vanish.
        fi = npz._bilinear_coeffs(np.array([[-0.3, -0.3], [0.7, 0.7]]))
        fj = npz._bilinear_coeffs(np.array([[-0.7, -0.7], [0.3, 0.3]]))
        fk = npz._bilinear_coeffs(np.array([[1.0, 1.0], [1.0, 1.0]]))
        assert npz._solve_face_pair(fi, fj, fk) == []

    def test_hand_built_separable_cube(self):
        # f_r = x - 0.5, f_theta = y - 0.5, f_phi = z - 0.5: a single
        # null at the cube center, found via all three pairings.
        c1 = np.zeros((2, 2, 2))
        c2 = np.zeros((2, 2, 2))
        c3 = np.zeros((2, 2, 2))
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    c1[a, b, c] = a - 0.5
                    c2[a, b, c] = b - 0.5
                    c3[a, b, c] = c - 0.5
        assert npz.cell_has_null(c1, c2, c3)
        p_pos, p_neg = npz.face_crossings(c1, c2, c3)
        # The two opposite-sign points sit on the x=1 and x=0 faces
        # (the r-pairing k=0, evaluated first, wins the tie -- every
        # pairing is equally separated on this fully separable field),
        # both at cube center on the other two axes.
        np.testing.assert_allclose(p_pos, [1.0, 0.5, 0.5])
        np.testing.assert_allclose(p_neg, [0.0, 0.5, 0.5])


class TestCellHasNull:
    def test_true_when_the_null_is_inside(self):
        J = np.array([[1.0, 0.2, 0.0], [0.0, -2.0, 0.1], [0.3, 0.0, 1.5]])
        fr, ft, fp = _linear_field(J, np.array([0.5, 0.5, 0.3]), np.array([0.0, 1.0]))
        assert npz.cell_has_null(fr, ft, fp)

    def test_false_for_stage1_false_positive(self):
        # A cell where every component individually spans zero across
        # its corners (stage 1 flags it a candidate) but the field's
        # one true null lies outside the cell -- the classic false
        # positive the bilinear face test exists to reject.
        j = np.array(
            [
                [-0.2990855, 0.48085381, 1.98038602],
                [1.7957747, -0.15981944, 1.03091538],
                [-0.01030922, 0.11724864, 1.1431428],
            ]
        )
        p0 = np.array([0.20188577, 2.77295247, 0.49947907])
        fr, ft, fp = _linear_field(j, p0, np.array([0.0, 1.0]))
        assert npz.candidate_cells(fr, ft, fp).shape[0] == 1
        assert not npz.cell_has_null(fr, ft, fp)


# ---------------------------------------------------------------------------
# Stage 3 -- newton_trilinear
# ---------------------------------------------------------------------------


class TestNewtonTrilinear:
    _J = np.array([[1.0, 0.2, 0.0], [0.0, -2.0, 0.1], [0.3, 0.0, 1.5]])

    def test_converges_to_the_exact_null_of_a_linear_field(self):
        p0 = np.array([0.5, 0.5, 0.3])
        fr, ft, fp = _linear_field(self._J, p0, np.array([0.0, 1.0]))
        xi, converged = npz.newton_trilinear(fr, ft, fp, np.array([0.5, 0.5, 0.5]))
        assert converged
        np.testing.assert_allclose(xi, p0, atol=1e-10)

    def test_not_converged_when_the_root_escapes_the_cell(self):
        p0 = np.array([10.0, 10.0, 10.0])
        fr, ft, fp = _linear_field(self._J, p0, np.array([0.0, 1.0]))
        xi, converged = npz.newton_trilinear(fr, ft, fp, np.array([0.5, 0.5, 0.5]))
        assert not converged

    def test_a_root_that_converges_just_outside_the_cell_is_a_failed_start(self):
        # A converged xi outside [-1e-9, 1 + 1e-9]**3 is not this
        # cell's null -- it must be reported as not converged (so the
        # caller falls through to the next start) rather than accepted
        # and clamped into the cell.
        p0 = np.array([1.1, 0.5, 0.5])
        fr, ft, fp = _linear_field(np.eye(3), p0, np.array([0.0, 1.0]))
        xi, converged = npz.newton_trilinear(fr, ft, fp, np.array([0.5, 0.5, 0.5]))
        assert not converged
        np.testing.assert_allclose(xi, p0, atol=1e-10)


# ---------------------------------------------------------------------------
# classify
# ---------------------------------------------------------------------------


class TestClassify:
    def test_positive_type_nonspiral(self):
        j = np.diag([-2.0, 1.0, 3.0])  # det = -6 < 0 -> type +1
        type_, spiral, det, spine, fan = npz.classify(j)
        assert type_ == 1
        assert spiral == 0
        assert det == pytest.approx(-6.0)
        np.testing.assert_allclose(np.abs(spine), [1.0, 0.0, 0.0], atol=1e-12)
        assert abs(np.dot(fan, [0.0, 1.0, 0.0])) < 1e-9
        assert abs(np.dot(fan, [0.0, 0.0, 1.0])) < 1e-9

    def test_negative_type_nonspiral(self):
        j = np.diag([2.0, -1.0, -3.0])  # det = 6 > 0 -> type -1
        type_, spiral, det, spine, fan = npz.classify(j)
        assert type_ == -1
        assert spiral == 0
        assert det == pytest.approx(6.0)
        np.testing.assert_allclose(np.abs(spine), [1.0, 0.0, 0.0], atol=1e-12)
        assert abs(np.dot(fan, [0.0, 1.0, 0.0])) < 1e-9
        assert abs(np.dot(fan, [0.0, 0.0, 1.0])) < 1e-9

    def test_spiral_positive(self):
        # Real eigenvalue -1 plus complex pair 0.5 +/- 2j; det = -1 *
        # (0.5**2 + 2**2) = -4.25 < 0 -> type +1.
        j = np.array([[-1.0, 0.0, 0.0], [0.0, 0.5, -2.0], [0.0, 2.0, 0.5]])
        type_, spiral, det, spine, fan = npz.classify(j)
        assert type_ == 1
        assert spiral == 1
        assert det == pytest.approx(-4.25)
        np.testing.assert_allclose(np.abs(spine), [1.0, 0.0, 0.0], atol=1e-9)
        self._assert_fan_orthogonal_to_complex_pair(j, fan)

    def test_spiral_negative(self):
        # Same complex pair, real eigenvalue +1; det = 4.25 > 0 -> -1.
        j = np.array([[1.0, 0.0, 0.0], [0.0, 0.5, -2.0], [0.0, 2.0, 0.5]])
        type_, spiral, det, spine, fan = npz.classify(j)
        assert type_ == -1
        assert spiral == 1
        assert det == pytest.approx(4.25)
        np.testing.assert_allclose(np.abs(spine), [1.0, 0.0, 0.0], atol=1e-9)
        self._assert_fan_orthogonal_to_complex_pair(j, fan)

    @staticmethod
    def _assert_fan_orthogonal_to_complex_pair(j: np.ndarray, fan: np.ndarray) -> None:
        # Biorthogonality: fan_normal (a left eigenvector of J for the
        # spine eigenvalue) is orthogonal, in the complex sense, to
        # every right eigenvector of a *different* eigenvalue -- real
        # and imaginary parts separately, since fan_normal is real.
        w, v = np.linalg.eig(j)
        for idx in range(3):
            if abs(w[idx].imag) < 1e-9:
                continue
            vec = v[:, idx]
            assert abs(np.dot(fan, vec.real)) < 1e-9
            assert abs(np.dot(fan, vec.imag)) < 1e-9


# ---------------------------------------------------------------------------
# find_nulls -- dedup + end-to-end
# ---------------------------------------------------------------------------


class TestFindNulls:
    def test_dedups_a_null_shared_by_touching_cells(self):
        J = np.array([[1.0, 0.2, 0.0], [0.0, -2.0, 0.1], [0.3, 0.0, 1.5]])
        fr, ft, fp = _linear_field(J, np.array([1.0, 1.0, 1.0]), np.arange(3.0))
        found = npz.find_nulls(fr, ft, fp)
        assert found.cells.shape[0] == 1
        assert found.residual[0] < 1e-6


def _dipole_uniform_grid(
    moment: float = 1.0, b0: float = 0.5
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The module's own analytic dipole + perpendicular uniform field,
    sampled on a grid whose phi scale keeps phi=0 and phi=pi strictly
    interior to a cell (never exactly on a cell boundary)."""
    r = np.linspace(1.0, 2.5, 40)
    t = np.linspace(0.05, np.pi - 0.05, 60)
    p = (np.arange(80) - 0.5) * (2.0 * np.pi / 80.0)
    rr, tt, pp = np.meshgrid(r, t, p, indexing="ij")
    br = 2.0 * moment * np.cos(tt) / rr**3 + b0 * np.sin(tt) * np.cos(pp)
    bt = moment * np.sin(tt) / rr**3 + b0 * np.cos(tt) * np.cos(pp)
    bp = -b0 * np.sin(pp)
    return r, t, p, br, bt, bp


class TestDipoleUniformClosedForm:
    """End-to-end check against Haynes & Parnell's own textbook case:
    a dipole plus a perpendicular uniform field has exactly two
    off-axis nulls (module docstring, PoloidalFieldNode docstring)."""

    _M = 1.0
    _B0 = 0.5

    def _expected(self) -> tuple[float, float, float]:
        r_expected = (np.sqrt(2.0) * self._M / self._B0) ** (1.0 / 3.0)
        theta_at_phi0 = np.pi - np.arctan(np.sqrt(2.0))
        theta_at_phi_pi = np.arctan(np.sqrt(2.0))
        return r_expected, theta_at_phi0, theta_at_phi_pi

    def test_module_level_find_nulls(self):
        r, t, p, br, bt, bp = _dipole_uniform_grid(self._M, self._B0)
        found = npz.find_nulls(br, bt, bp)
        assert found.cells.shape[0] == 2

        r_expected, theta_at_phi0, theta_at_phi_pi = self._expected()
        positions = []
        for cell, xi in zip(found.cells, found.xi):
            i, j, k = cell
            r0 = r[i] + xi[0] * (r[i + 1] - r[i])
            t0 = t[j] + xi[1] * (t[j + 1] - t[j])
            p0 = p[k] + xi[2] * (p[k + 1] - p[k])
            positions.append((r0, t0, p0))
        positions.sort(key=lambda pos: pos[2])  # phi ascending: 0, then pi

        r0, t0, p0 = positions[0]
        assert abs(r0 - r_expected) < 1e-3
        assert abs(t0 - theta_at_phi0) < 1e-3
        assert abs(p0 - 0.0) < 1e-3

        r1, t1, p1 = positions[1]
        assert abs(r1 - r_expected) < 1e-3
        assert abs(t1 - theta_at_phi_pi) < 1e-3
        assert abs(p1 - np.pi) < 1e-3

        assert np.all(found.residual < 1e-6)

    def _assert_node_output_matches_closed_form(self, out) -> None:
        """Both nulls' full (r, theta, phi) position within 1e-3 of the
        closed form, residual < 1e-6, and type tied to position: the
        null at phi ~ pi / theta = arctan(sqrt(2)) is type +1, the one
        at phi ~ 0 / theta = pi - arctan(sqrt(2)) is type -1."""
        assert out.n_points == 2
        r_expected, theta_at_phi0, theta_at_phi_pi = self._expected()
        residual = np.asarray(out.mesh.point_data["residual"])
        assert np.all(residual < 1e-6)

        points = np.asarray(out.mesh.points)
        types = np.asarray(out.mesh.point_data["type"])
        order = np.argsort(points[:, 2])  # phi ascending: 0, then pi
        points = points[order]
        types = types[order]

        r0, t0, p0 = points[0]
        assert abs(r0 - r_expected) < 1e-3
        assert abs(t0 - theta_at_phi0) < 1e-3
        assert abs(p0 - 0.0) < 1e-3
        assert types[0] == -1

        r1, t1, p1 = points[1]
        assert abs(r1 - r_expected) < 1e-3
        assert abs(t1 - theta_at_phi_pi) < 1e-3
        assert abs(p1 - np.pi) < 1e-3
        assert types[1] == 1

    def test_node_end_to_end_matches_module_level(self):
        r, t, p, br, bt, bp = _dipole_uniform_grid(self._M, self._B0)
        v = GridDataset(
            u.Quantity(r, u.R_sun),
            u.Quantity(t, u.rad),
            u.Quantity(p, u.rad),
            {
                VECTOR_COMPONENTS[0]: u.Quantity(br, u.G),
                VECTOR_COMPONENTS[1]: u.Quantity(bt, u.G),
                VECTOR_COMPONENTS[2]: u.Quantity(bp, u.G),
            },
        )
        out = NullPointsNode().evaluate({"v": v})
        self._assert_node_output_matches_closed_form(out)

    def test_generator_wired_into_null_points_reproduces_closed_form(self):
        # The Poloidal Field generator, wired directly into Null
        # Points, reproduces the same two nulls end to end.
        node = PoloidalFieldNode()
        node.params["r"].set((1.0, 2.5))
        node.params["nr"].set(40)
        node.params["nt"].set(60)
        node.params["nphi"].set(80)
        node.params["moment"].set(self._M)
        node.params["uniform"].set(self._B0)
        node.params["uniform_direction"].set((1.0, 0.0, 0.0))
        grid = node.evaluate({})

        out = NullPointsNode().evaluate({"v": grid})
        self._assert_node_output_matches_closed_form(out)


# ---------------------------------------------------------------------------
# NullPointsNode
# ---------------------------------------------------------------------------


def _uniform_field_grid() -> GridDataset:
    """A never-vanishing uniform field -- zero nulls."""
    r = np.linspace(1.0, 2.0, 4)
    t = np.linspace(0.5, 2.0, 4)
    p = np.linspace(0.0, 1.0, 4)
    shape = (4, 4, 4)
    return GridDataset(
        u.Quantity(r, u.R_sun),
        u.Quantity(t, u.rad),
        u.Quantity(p, u.rad),
        {
            VECTOR_COMPONENTS[0]: u.Quantity(np.ones(shape), u.G),
            VECTOR_COMPONENTS[1]: u.Quantity(np.zeros(shape), u.G),
            VECTOR_COMPONENTS[2]: u.Quantity(np.zeros(shape), u.G),
        },
    )


class TestNullPointsNode:
    def test_rejects_scalar_variant_input(self):
        r = np.linspace(1.0, 2.0, 3)
        t = np.linspace(0.5, 1.0, 3)
        p = np.linspace(0.0, 1.0, 3)
        scalar = GridDataset(
            u.Quantity(r, u.R_sun),
            u.Quantity(t, u.rad),
            u.Quantity(p, u.rad),
            {"br": u.Quantity(np.ones((3, 3, 3)), u.G)},
        )
        with pytest.raises(EvaluationError, match="vector-variant"):
            NullPointsNode().evaluate({"v": scalar})

    def test_rejects_an_axis_of_length_one(self):
        r = np.linspace(1.0, 2.0, 3)
        t = np.linspace(0.5, 1.0, 1)
        p = np.linspace(0.0, 1.0, 3)
        shape = (3, 1, 3)
        v = GridDataset(
            u.Quantity(r, u.R_sun),
            u.Quantity(t, u.rad),
            u.Quantity(p, u.rad),
            {
                VECTOR_COMPONENTS[0]: u.Quantity(np.ones(shape), u.G),
                VECTOR_COMPONENTS[1]: u.Quantity(np.zeros(shape), u.G),
                VECTOR_COMPONENTS[2]: u.Quantity(np.zeros(shape), u.G),
            },
        )
        with pytest.raises(EvaluationError, match="at least 2"):
            NullPointsNode().evaluate({"v": v})

    def test_zero_null_field_returns_an_empty_mesh_with_every_array(self):
        out = NullPointsNode().evaluate({"v": _uniform_field_grid()})
        assert out.n_points == 0
        for name in ("type", "spiral", "det", "residual", "spine", "fan_normal"):
            assert name in out.mesh.point_data
            assert len(np.asarray(out.mesh.point_data[name])) == 0

    def test_output_demotes_to_a_stack_with_split_vector_arrays(self):
        r, t, p, br, bt, bp = _dipole_uniform_grid()
        v = GridDataset(
            u.Quantity(r, u.R_sun),
            u.Quantity(t, u.rad),
            u.Quantity(p, u.rad),
            {
                VECTOR_COMPONENTS[0]: u.Quantity(br, u.G),
                VECTOR_COMPONENTS[1]: u.Quantity(bt, u.G),
                VECTOR_COMPONENTS[2]: u.Quantity(bp, u.G),
            },
        )
        out = NullPointsNode().evaluate({"v": v})
        stack = from_mesh(out)
        for name in (
            "type",
            "spiral",
            "det",
            "residual",
            "spine_r",
            "spine_t",
            "spine_p",
            "fan_normal_r",
            "fan_normal_t",
            "fan_normal_p",
        ):
            assert name in stack.values

    def test_seam_duplicate_at_phi_0_and_phi_2pi_is_merged_to_one(self):
        # A field whose values_r / values_theta depend only on (r,
        # theta) -- a null line at r=2.3, theta=1.2 for every phi --
        # crossed with a values_phi that is zero only at the phi=0 and
        # phi=2*pi edges (forced bit-identical by copying the phi=0
        # slice onto the phi=2*pi slice, not relying on sin(2*pi)
        # happening to equal sin(0) in floating point) and one
        # constant nonzero sign everywhere else. This isolates the
        # null to the two cells touching each edge of the (unwrapped)
        # phi seam -- both report the same physical point, at index
        # positions far apart, so nullpoints.find_nulls' own
        # index-space dedupe cannot merge them; the node's physical
        # seam dedupe must.
        r = np.array([1.0, 2.0, 3.0])
        t = np.array([0.5, 1.0, 1.5])
        p = np.linspace(0.0, 2.0 * np.pi, 5)
        rr, tt, _pp = np.meshgrid(r, t, p, indexing="ij")
        vr = rr - 2.3
        vt = tt - 1.2
        vp_by_phi = np.array([0.0, 1.0, 1.0, 1.0, 1.0])
        vp = np.broadcast_to(vp_by_phi[None, None, :], vr.shape).copy()
        vp[:, :, -1] = vp[:, :, 0]  # force the seam bit-identical

        # Sanity: both edge cells are genuine, distinct index-space
        # candidates before the node's physical dedupe runs.
        found = npz.find_nulls(vr, vt, vp)
        assert found.cells.shape[0] == 2

        v = GridDataset(
            u.Quantity(r, u.R_sun),
            u.Quantity(t, u.rad),
            u.Quantity(p, u.rad),
            {
                VECTOR_COMPONENTS[0]: u.Quantity(vr, u.G),
                VECTOR_COMPONENTS[1]: u.Quantity(vt, u.G),
                VECTOR_COMPONENTS[2]: u.Quantity(vp, u.G),
            },
        )
        out = NullPointsNode().evaluate({"v": v})
        assert out.n_points == 1
        r0, t0, p0 = np.asarray(out.mesh.points)[0]
        assert r0 == pytest.approx(2.3)
        assert t0 == pytest.approx(1.2)
        assert p0 == pytest.approx(0.0, abs=1e-9)


def test_docs_cite_plasmapy_method_reference():
    from _pva.base import nullpoints
    from _pva.base.nodes.functions.calculus import NullPointsNode

    assert "PlasmaPy" in nullpoints.__doc__
    assert "PlasmaPy" in NullPointsNode.__doc__

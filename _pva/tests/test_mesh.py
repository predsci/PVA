"""Tests for base/mesh.py: MeshDataset, promotion/demotion,
the frame round trip, and the seams -- kind_of,
payload_summary, payload_equal, Snapshot save/load.
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import GridDataset, StackDataset, SurfaceDataset, FieldLines
from _pva.base import ValidationError
from _pva.base.dataset import VECTOR_COMPONENTS
from _pva.base import stacktime
from _pva.base.mesh import (
    MeshDataset,
    expand_array_name,
    from_mesh,
    to_cartesian,
    to_mesh,
    to_spherical,
    vector_groups,
)
from _pva.base.nodes.abc import Kind, kind_of
from _pva.base.nodes.accumulator import payload_equal
from _pva.base.nodes.snapshot import load_payload, save_payload
from _pva.models.payload import payload_summary
from _pva.tests.helpers import make_surface


# ---------------------------------------------------------------------------
# payload builders
# ---------------------------------------------------------------------------


def scalar_grid(nr=4, nt=3, nphi=5, name="br", unit=u.G, dtype=np.float64):
    r = np.linspace(1.0, 2.0, nr) * u.R_sun
    t = np.linspace(0.1, 3.0, nt) * u.rad
    p = np.linspace(0.0, 6.0, nphi) * u.rad
    values = {
        name: (np.arange(nr * nt * nphi, dtype=dtype).reshape(nr, nt, nphi)) * unit
    }
    return GridDataset(r, t, p, values)


def vector_grid(nr=3, nt=2, nphi=4):
    r = np.linspace(1.0, 2.0, nr) * u.R_sun
    t = np.linspace(0.3, 2.5, nt) * u.rad
    p = np.linspace(0.0, 5.0, nphi) * u.rad
    shape = (nr, nt, nphi)
    # 'vector' is a strict canonical-key check -- these three
    # values are the literal VECTOR_COMPONENTS names, not br/bt/bp.
    values = {
        VECTOR_COMPONENTS[0]: np.full(shape, 1.0) * u.km / u.s,
        VECTOR_COMPONENTS[1]: np.full(shape, 2.0) * u.km / u.s,
        VECTOR_COMPONENTS[2]: np.full(shape, 3.0) * u.km / u.s,
    }
    return GridDataset(r, t, p, values)


def multi_grid(nr=3, nt=2, nphi=4):
    """A three-value grid under non-canonical names ('multi', not
    'vector') -- promotes to three separate mesh point arrays instead
    of one combined 3-component array."""
    r = np.linspace(1.0, 2.0, nr) * u.R_sun
    t = np.linspace(0.3, 2.5, nt) * u.rad
    p = np.linspace(0.0, 5.0, nphi) * u.rad
    shape = (nr, nt, nphi)
    values = {
        "vr": np.full(shape, 1.0) * u.km / u.s,
        "vt": np.full(shape, 2.0) * u.km / u.s,
        "vp": np.full(shape, 3.0) * u.km / u.s,
    }
    return GridDataset(r, t, p, values)


def fieldlines_with_padding(n_lines=3, n_points=6, n_finite=4):
    r = np.full((n_lines, n_points), np.nan)
    t = np.full((n_lines, n_points), np.nan)
    p = np.full((n_lines, n_points), np.nan)
    integral = np.full((n_lines, n_points), np.nan)
    for i in range(n_lines):
        r[i, :n_finite] = np.linspace(1.0, 2.0, n_finite)
        t[i, :n_finite] = 0.4 + 0.1 * i
        p[i, :n_finite] = 0.2 + 0.1 * i
        integral[i, :n_finite] = np.arange(n_finite) + i * 10.0
    return FieldLines(r * u.R_sun, t * u.rad, p * u.rad, {"integral": integral * u.s})


# ---------------------------------------------------------------------------
# Round trips
# ---------------------------------------------------------------------------


class TestGridRoundTrip:
    def test_scalar_round_trip_lossless_asymmetric(self):
        # asymmetric shape pins F-order: a C-order bug would corrupt values.
        grid = scalar_grid(nr=4, nt=3, nphi=5)
        ds = to_mesh(grid)
        back = from_mesh(ds)
        assert isinstance(back, GridDataset)
        assert back.variant == "scalar"
        assert back.shape == grid.shape
        np.testing.assert_allclose(back.r.value, grid.r.value)
        np.testing.assert_allclose(back.t.value, grid.t.value)
        np.testing.assert_allclose(back.p.value, grid.p.value)
        assert set(back.values) == {"br"}
        assert back.values["br"].unit == u.G
        np.testing.assert_allclose(back.values["br"].value, grid.values["br"].value)

    def test_vector_round_trip_one_array_splits_to_rtp(self):
        grid = vector_grid()
        ds = to_mesh(grid)
        assert list(ds.mesh.point_data.keys()) == ["vector"]
        assert ds.mesh.point_data["vector"].shape[1] == 3

        back = from_mesh(ds)
        assert isinstance(back, GridDataset)
        assert back.variant == "vector"
        assert set(back.values) == set(VECTOR_COMPONENTS)
        np.testing.assert_allclose(back.values[VECTOR_COMPONENTS[0]].value, 1.0)
        np.testing.assert_allclose(back.values[VECTOR_COMPONENTS[1]].value, 2.0)
        np.testing.assert_allclose(back.values[VECTOR_COMPONENTS[2]].value, 3.0)

    def test_multi_round_trip_splits_to_three_scalar_arrays(self):
        """Three values under non-canonical names promote to three
        separate mesh point arrays (not one combined 'vector' array)
        and demote back to a multi-variant grid under their own names."""
        grid = multi_grid()
        ds = to_mesh(grid)
        assert set(ds.mesh.point_data.keys()) == {"vr", "vt", "vp"}

        back = from_mesh(ds)
        assert isinstance(back, GridDataset)
        assert back.variant == "multi"
        assert set(back.values) == {"vr", "vt", "vp"}
        np.testing.assert_allclose(back.values["vr"].value, 1.0)
        np.testing.assert_allclose(back.values["vt"].value, 2.0)
        np.testing.assert_allclose(back.values["vp"].value, 3.0)

    def test_vector_with_extra_scalar_promotes_to_vector_plus_scalar(self):
        """The canonical components plus an attached value set (a multi
        grid) promote to one combined ``vector`` array beside the extra
        scalar, and demote back under the canonical keys plus the
        scalar, so the vector survives a second promotion."""
        grid = vector_grid()
        shape = grid.values[VECTOR_COMPONENTS[0]].shape
        values = dict(grid.values)
        values["density"] = np.full(shape, 7.0) * u.g / u.cm**3
        multi = GridDataset(grid.r, grid.t, grid.p, values)
        assert multi.variant == "multi"

        ds = to_mesh(multi)
        assert set(ds.mesh.point_data.keys()) == {"vector", "density"}
        assert ds.mesh.point_data["vector"].shape[1] == 3
        assert ds.units["vector"] == u.km / u.s
        assert ds.units["density"] == u.g / u.cm**3

        back = from_mesh(ds)
        assert isinstance(back, GridDataset)
        assert set(back.values) == {*VECTOR_COMPONENTS, "density"}
        np.testing.assert_allclose(back.values[VECTOR_COMPONENTS[1]].value, 2.0)
        np.testing.assert_allclose(back.values["density"].value, 7.0)
        assert set(to_mesh(back).mesh.point_data.keys()) == {"vector", "density"}

    def test_vector_promotion_rejects_incompatible_units(self):
        r = np.linspace(1.0, 2.0, 2) * u.R_sun
        t = np.linspace(0.1, 1.0, 2) * u.rad
        p = np.linspace(0.0, 1.0, 2) * u.rad
        shape = (2, 2, 2)
        values = {
            VECTOR_COMPONENTS[0]: np.ones(shape) * u.G,
            VECTOR_COMPONENTS[1]: np.ones(shape) * u.s,
            VECTOR_COMPONENTS[2]: np.ones(shape) * u.G,
        }
        grid = GridDataset(r, t, p, values)
        with pytest.raises(ValidationError):
            to_mesh(grid)

    def test_two_scalars_demote_to_multi_grid(self):
        grid = scalar_grid(name="a")
        ds = to_mesh(grid)
        ds.mesh.point_data["b"] = np.arange(ds.n_points, dtype=float)
        ds2 = MeshDataset(ds.mesh, {**ds.units, "b": u.s})
        back = from_mesh(ds2)
        assert isinstance(back, GridDataset)
        assert back.variant == "multi"
        assert back.shape == grid.shape
        assert set(back.values) == {"a", "b"}


class TestSurfaceAndStackRoundTrip:
    def test_surface_round_trip_keeps_faces(self):
        surf = make_surface(n=6, nvals=1)
        ds = to_mesh(surf)
        back = from_mesh(ds)
        assert isinstance(back, SurfaceDataset)
        np.testing.assert_array_equal(back.faces, surf.faces)
        assert set(back.values) == set(surf.values)

    def test_one_d_stack_round_trip(self):
        n = 7
        stack = StackDataset(
            np.linspace(1.0, 2.0, n) * u.R_sun,
            np.linspace(0.1, 1.0, n) * u.rad,
            np.linspace(0.0, 2.0, n) * u.rad,
            {
                "v0": np.arange(n, dtype=float) * u.s,
                "v1": np.arange(n, dtype=float) * u.G,
            },
        )
        ds = to_mesh(stack)
        back = from_mesh(ds)
        assert isinstance(back, StackDataset) and not isinstance(back, SurfaceDataset)
        assert back.shape == stack.shape
        assert set(back.values) == set(stack.values)

    def test_fieldlines_with_nan_padding_round_trip(self):
        fl = fieldlines_with_padding(n_lines=3, n_points=6, n_finite=4)
        ds = to_mesh(fl)
        assert ds.mesh.n_lines == 3
        assert ds.mesh.n_points == 3 * 4  # padding dropped

        back = from_mesh(ds)
        assert isinstance(back, FieldLines)
        assert back.n_lines == 3
        assert back.n_points == 4  # collapsed to the finite points

    def test_ragged_polylines_demote_to_nan_padded_fieldlines(self):
        pv = pytest.importorskip("pyvista")
        lengths = [5, 4, 3]
        pts = np.arange(12 * 3, dtype=float).reshape(12, 3)
        conn = []
        start = 0
        for n in lengths:
            conn += [n, *range(start, start + n)]
            start += n
        mesh = pv.PolyData(pts, lines=np.array(conn))
        mesh.point_data["s"] = np.arange(12, dtype=float)
        mesh.point_data["v"] = np.arange(36, dtype=float).reshape(12, 3)
        back = from_mesh(MeshDataset(mesh))
        assert isinstance(back, FieldLines)
        assert back.shape == (3, 5)
        r = back.r.value
        for row, n in enumerate(lengths):
            assert np.isfinite(r[row, :n]).all()
            assert np.isnan(r[row, n:]).all()
        np.testing.assert_allclose(r[1, :4], pts[5:9, 0])
        np.testing.assert_allclose(back.t.value[2, :3], pts[9:12, 1])
        assert set(back.values) >= {"s"}
        assert len(back.values) == 1 + 3
        for arr in back.values.values():
            assert arr.shape == (3, 5)
            for row, n in enumerate(lengths):
                assert np.isfinite(arr.value[row, :n]).all()
                assert np.isnan(arr.value[row, n:]).all()
        np.testing.assert_allclose(back.values["s"].value[0], np.arange(5.0))

    def test_zero_length_polyline_is_an_all_nan_row(self):
        pv = pytest.importorskip("pyvista")
        pts = np.arange(9, dtype=float).reshape(3, 3)
        mesh = pv.PolyData(pts)
        mesh.lines = np.array([3, 0, 1, 2, 0], dtype=np.int64)
        mesh.point_data["i"] = np.arange(3)  # integer array is padded as float
        back = from_mesh(MeshDataset(mesh))
        assert isinstance(back, FieldLines)
        assert back.shape == (2, 3)
        assert np.isnan(back.r.value[1]).all()
        assert np.isnan(back.values["i"].value[1]).all()
        assert np.isfinite(back.r.value[0]).all()

    def test_three_d_stack_round_trip_via_structured_grid(self):
        shape = (2, 3, 4)
        R, T, P = np.meshgrid(
            np.linspace(1.0, 2.0, 2),
            np.linspace(0.2, 1.5, 3),
            np.linspace(0.0, 2.0, 4),
            indexing="ij",
        )
        stack = StackDataset(
            R * u.R_sun,
            T * u.rad,
            P * u.rad,
            {"q": np.arange(24.0).reshape(shape) * u.G},
        )
        ds = to_mesh(stack)
        assert ds.mesh.dimensions == shape

        back = from_mesh(ds)
        assert isinstance(back, StackDataset)
        assert back.shape == shape
        np.testing.assert_allclose(back.values["q"].value, stack.values["q"].value)


class TestStackTimePointData:
    """StackDataset.time -> point_data["time"] on to_mesh, and
    the documented lossy from_mesh round trip (a value array, not a
    scale)."""

    def test_one_d_stack_time_matches_the_scale(self):
        n = 5
        stack = StackDataset(
            np.linspace(1.0, 2.0, n) * u.R_sun,
            np.linspace(0.1, 1.0, n) * u.rad,
            np.linspace(0.0, 2.0, n) * u.rad,
            time=u.Quantity(np.arange(n, dtype=float), u.day),
        )
        ds = to_mesh(stack)
        np.testing.assert_allclose(ds.mesh.point_data["time"], stack.time.value)
        assert ds.units["time"] == u.day

    def test_polylines_time_repeats_per_line_over_finite_points(self):
        # Line 0 (time=10) has one NaN-padded point (2 finite survive);
        # line 1 (time=11) is fully finite (3 survive) -- the per-line
        # stamp is broadcast then filtered by the same finite mask the
        # geometry/values use, in that same concatenation order.
        r = np.array([[1.0, 2.0, np.nan], [4.0, 5.0, 6.0]])
        t = np.zeros((2, 3))
        p = np.zeros((2, 3))
        fl = FieldLines(
            r * u.R_sun, t * u.rad, p * u.rad, time=u.Quantity([10.0, 11.0], u.day)
        )
        ds = to_mesh(fl)
        np.testing.assert_allclose(
            ds.mesh.point_data["time"], [10.0, 10.0, 11.0, 11.0, 11.0]
        )
        assert ds.units["time"] == u.day

    def test_structured_time_ravels_fortran_order(self):
        R, T, P = np.meshgrid(
            np.linspace(1.0, 2.0, 2),
            np.linspace(0.2, 1.5, 3),
            np.linspace(0.0, 2.0, 4),
            indexing="ij",
        )
        stack = StackDataset(
            R * u.R_sun, T * u.rad, P * u.rad, time=u.Quantity([0.0, 1.0], u.day)
        )
        ds = to_mesh(stack)
        expected = stacktime.broadcast_time(stack).ravel(order="F")
        np.testing.assert_allclose(ds.mesh.point_data["time"], expected)
        assert ds.units["time"] == u.day

    def test_surface_time_per_point(self):
        surf = make_surface(n=4, nvals=0)
        surf = SurfaceDataset(
            surf.r,
            surf.t,
            surf.p,
            {},
            faces=surf.faces,
            time=u.Quantity(np.arange(4.0), u.day),
        )
        ds = to_mesh(surf)
        np.testing.assert_allclose(ds.mesh.point_data["time"], surf.time.value)
        assert ds.units["time"] == u.day

    def test_from_mesh_yields_a_time_value_array_documented_lossy(self):
        stack = StackDataset(
            np.linspace(1.0, 2.0, 3) * u.R_sun,
            np.linspace(0.1, 0.3, 3) * u.rad,
            np.linspace(0.0, 0.2, 3) * u.rad,
            time=u.Quantity([0.0, 1.0, 2.0], u.day),
        )
        ds = to_mesh(stack)
        back = from_mesh(ds)
        assert back.time is None
        assert "time" in back.values
        np.testing.assert_allclose(back.values["time"].value, [0.0, 1.0, 2.0])


class TestDemotionRules:
    def test_unstructured_grid_demotes_to_1d_stack(self):
        grid = scalar_grid()
        ds = to_mesh(grid)
        ugrid = ds.mesh.cast_to_unstructured_grid()
        ds2 = MeshDataset(ugrid, ds.units)
        back = from_mesh(ds2)
        assert isinstance(back, StackDataset) and not isinstance(back, SurfaceDataset)
        assert back.r.ndim == 1
        assert back.r.size == ds2.n_points

    def test_cell_data_is_dropped_on_demotion(self):
        grid = scalar_grid()
        ds = to_mesh(grid)
        ds.mesh.cell_data["cell_scalar"] = np.arange(ds.n_cells, dtype=float)
        back = from_mesh(ds)
        assert "cell_scalar" not in back.values

    def test_multiblock_combined_at_construction(self):
        import pyvista as pv

        grid = scalar_grid()
        ds = to_mesh(grid)
        block = pv.MultiBlock([ds.mesh])
        combined = MeshDataset(block, ds.units)
        assert not isinstance(combined.mesh, pv.MultiBlock)

    def test_wrong_mesh_frame_raises(self):
        grid = scalar_grid()
        ds = to_mesh(grid)
        ds.mesh.user_dict["MESH_FRAME"] = "cartesian"
        with pytest.raises(ValidationError):
            MeshDataset(ds.mesh, ds.units)


# ---------------------------------------------------------------------------
# Frame round trip
# ---------------------------------------------------------------------------


class TestFrameRoundTrip:
    def test_points_round_trip_with_phi_wrap(self):
        # phi values straddling the wrap boundary on both sides: a
        # negative phi and a phi past 2*pi (built directly as a
        # MeshDataset -- GridDataset's monotonic-scale rule would
        # reject an out-of-[0, 2*pi) scale, but a mesh's points are
        # plain floats).
        import pyvista as pv

        r = np.array([1.0, 1.2, 1.5])
        t = np.array([0.5, 1.0, 1.5])
        p = np.array([-0.1, 2 * np.pi - 0.05, 2 * np.pi + 0.2])
        mesh = pv.PolyData(np.column_stack([r, t, p]))
        ds = MeshDataset(mesh)

        cart = to_cartesian(ds)
        assert cart.user_dict["MESH_FRAME"] == "cartesian"
        back = to_spherical(cart, ds.units)
        assert back.mesh.user_dict["MESH_FRAME"] == "spherical"

        out = np.asarray(back.mesh.points)
        p_out = out[:, 2]
        assert np.all(p_out >= 0.0) and np.all(p_out < 2 * np.pi)
        np.testing.assert_allclose(
            np.mod(p_out, 2 * np.pi), np.mod(p, 2 * np.pi), atol=1e-8
        )
        np.testing.assert_allclose(out[:, 0], r, atol=1e-8)
        np.testing.assert_allclose(out[:, 1], t, atol=1e-8)

    def test_empty_mesh_does_not_mutate_the_payload(self):
        # apply_mesh_transform returns the SAME object, uncopied, when
        # mesh.is_empty -- to_cartesian/to_spherical must copy before
        # stamping/rotating, or the caller's cached payload mutates.
        import pyvista as pv

        ds = MeshDataset(pv.PolyData())
        cart = to_cartesian(ds)
        assert cart is not ds.mesh
        assert ds.mesh.user_dict["MESH_FRAME"] == "spherical"

        back = to_spherical(cart, ds.units)
        assert back.mesh.user_dict["MESH_FRAME"] == "spherical"
        assert ds.mesh.user_dict["MESH_FRAME"] == "spherical"

        # re-wrapping the original payload mesh must still succeed --
        # it would raise ValidationError if to_cartesian had stamped
        # "cartesian" onto it in place.
        MeshDataset(ds.mesh, ds.units)

    def test_radial_unit_vector_field_round_trips(self):
        # A vector array equal to (1, 0, 0) at every point (in the rtp
        # basis, i.e. purely radial) must come back unchanged.
        grid = vector_grid()
        # Make it purely radial: vr=1, vt=0, vp=0.
        ds = to_mesh(grid)
        n = ds.n_points
        ds.mesh.point_data["vector"] = np.column_stack(
            [np.ones(n), np.zeros(n), np.zeros(n)]
        )
        cart = to_cartesian(ds)
        back = to_spherical(cart, ds.units)
        np.testing.assert_allclose(
            np.asarray(back.mesh.point_data["vector"]),
            np.asarray(ds.mesh.point_data["vector"]),
            atol=1e-8,
        )


# ---------------------------------------------------------------------------
# Seams
# ---------------------------------------------------------------------------


class TestSeams:
    def test_kind_of_mesh(self):
        ds = to_mesh(scalar_grid())
        assert kind_of(ds) == Kind("dataset", "mesh")

    def test_payload_summary_vocabulary_matches_from_mesh_components(self):
        ds = to_mesh(scalar_grid(name="br"))
        summary = payload_summary(ds)
        assert summary is not None
        assert summary.kind == "mesh"
        value_names = {c.name for c in summary.components if c.role == "value"}
        assert value_names == {"br"}
        demoted = from_mesh(ds)
        # A scalar grid's value key names round-trip verbatim, so the
        # mesh's own value vocabulary is exactly the demoted dataset's
        # value component names here (unlike the vector variant, whose
        # canonical addressing -- values_r/theta/phi -- is positional,
        # not name-based).
        assert value_names == set(demoted.values)
        assert isinstance(summary.nbytes, int)

    def test_payload_equal(self):
        ds1 = to_mesh(scalar_grid())
        ds2 = to_mesh(scalar_grid())
        ds3 = to_mesh(scalar_grid(nphi=6))
        assert payload_equal(ds1, ds2)
        assert not payload_equal(ds1, ds3)

    def test_snapshot_save_load_round_trip(self, tmp_path):
        ds = to_mesh(scalar_grid())
        path = save_payload(tmp_path / "mesh.npz", ds)
        assert (tmp_path / "mesh.vtk").exists()
        out = load_payload(path)
        assert isinstance(out, MeshDataset)
        assert out.n_points == ds.n_points
        assert dict(out.units) == dict(ds.units)
        np.testing.assert_allclose(
            np.asarray(out.mesh.point_data["br"]),
            np.asarray(ds.mesh.point_data["br"]),
        )

    def test_snapshot_save_load_inside_a_list(self, tmp_path):
        ds = to_mesh(scalar_grid())
        entries = [ds, ds]
        path = save_payload(tmp_path / "entries.npz", entries)
        assert (tmp_path / "entries_e0.vtk").exists()
        assert (tmp_path / "entries_e1.vtk").exists()
        out = load_payload(path)
        assert isinstance(out, list) and len(out) == 2
        for item in out:
            assert isinstance(item, MeshDataset)
            assert item.n_points == ds.n_points


class TestVectorGroups:
    def test_round_trip_with_expand_array_name(self):
        names = (
            *expand_array_name("spine", 3),
            "type",
            *expand_array_name("fan_normal", 3),
        )
        assert vector_groups(names) == ("spine", "fan_normal")

    def test_partial_triples_excluded(self):
        assert vector_groups(("b_r", "b_t", "c_r", "c_p", "d_t", "d_p")) == ()

    def test_first_appearance_order_and_scalars_ignored(self):
        names = ("q_p", "scalar", "z_r", "q_r", "z_t", "q_t", "z_p")
        assert vector_groups(names) == ("q", "z")

    def test_other_component_counts_are_not_groups(self):
        assert vector_groups(expand_array_name("w", 4)) == ()

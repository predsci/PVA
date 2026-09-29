"""Tests for the payload types: quantity helpers,
primitives, and datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy import units as u

from _pva.base import (
    FieldLines,
    GridDataset,
    StackDataset,
    SurfaceDataset,
)
from _pva.base import ValidationError
from _pva.base import Array, FileRef, Number
from _pva.base.dataset import VECTOR_COMPONENTS, rebuild_stack
from _pva.base.nodes.abc import Kind, kind_of
from _pva.base.nodes.snapshot import load_payload, save_payload
from _pva.base.quantity import as_quantity, is_dimensionless, to_unit
from _pva.tests.helpers import make_grid, make_stack, make_surface


# ---------------------------------------------------------------------------
# quantity helpers
# ---------------------------------------------------------------------------


class TestQuantityHelpers:
    def test_as_quantity_attaches_unit(self):
        q = as_quantity([1.0, 2.0], u.km)
        assert isinstance(q, u.Quantity)
        assert q.unit == u.km

    def test_as_quantity_plain_defaults_dimensionless(self):
        q = as_quantity(3.0)
        assert q.unit == u.dimensionless_unscaled

    def test_as_quantity_converts_existing_quantity(self):
        q = as_quantity(1.0 * u.km, u.m)
        assert q.value == pytest.approx(1000.0)

    def test_as_quantity_preserves_int_dtype(self):
        assert as_quantity(np.array([1, 2, 3]), u.m).dtype == np.int64

    def test_as_quantity_preserves_bool_dtype(self):
        assert as_quantity(np.array([True, False])).dtype == np.bool_

    def test_to_unit_incompatible_raises(self):
        with pytest.raises(ValidationError):
            to_unit(1.0 * u.km, u.s)

    def test_to_unit_bad_unit_raises(self):
        with pytest.raises(ValidationError):
            to_unit(1.0 * u.km, "not-a-unit")

    def test_is_dimensionless(self):
        assert is_dimensionless(1.0 * u.dimensionless_unscaled)
        assert is_dimensionless(as_quantity(2.0))
        assert not is_dimensionless(1.0 * u.km)
        # Angles are dimensioned under the default equivalencies.
        assert not is_dimensionless(1.0 * u.rad)


# ---------------------------------------------------------------------------
# FileRef
# ---------------------------------------------------------------------------


class TestFileRef:
    def test_identity_is_the_path(self):
        a = FileRef("/data/run/br002.h5")
        b = FileRef("/data/run/br002.h5")
        c = FileRef("/data/run/bt002.h5")
        assert a == b
        assert hash(a) == hash(b)
        assert a != c

    def test_pathlike_normalized_to_str(self):
        a = FileRef(Path("/data/run/br002.h5"))
        assert a.path == "/data/run/br002.h5"
        assert a == FileRef("/data/run/br002.h5")

    def test_exists(self, tmp_path):
        present = tmp_path / "x.h5"
        present.write_bytes(b"")
        assert FileRef(present).exists
        assert not FileRef(tmp_path / "missing.h5").exists

    def test_nothing_read_at_construction(self):
        # A nonexistent path constructs fine.
        ref = FileRef("/no/such/file.h5")
        assert not ref.exists


# ---------------------------------------------------------------------------
# Number
# ---------------------------------------------------------------------------


class TestNumber:
    def test_scalar_quantity(self):
        n = Number(3.5 * u.km)
        assert n.value == 3.5
        assert n.unit == u.km
        assert n.quantity.ndim == 0
        assert n.nbytes == n.quantity.nbytes

    def test_plain_scalar_is_dimensionless(self):
        assert Number(2).unit == u.dimensionless_unscaled

    def test_non_scalar_rejected(self):
        with pytest.raises(ValidationError):
            Number(np.arange(3.0) * u.km)


# ---------------------------------------------------------------------------
# Array
# ---------------------------------------------------------------------------


class TestArray:
    def test_basic_properties(self):
        a = Array(np.arange(6.0).reshape(2, 3) * u.G)
        assert a.shape == (2, 3)
        assert a.ndim == 2
        assert a.dtype == np.float64
        assert a.nbytes == 48

    def test_boolean_dtype_preserved(self):
        # No separate mask variant: a boolean-dtype Array is just data.
        m = Array(np.array([True, False, True]))
        assert m.dtype == np.bool_

    def test_dtype_preserved_no_downcast(self):
        assert Array(np.array([1, 2], dtype=np.int32)).dtype == np.int32
        assert Array(np.array([1.5], dtype=np.float32) * u.km).dtype == np.float32

    def test_scalar_rejected(self):
        with pytest.raises(ValidationError):
            Array(3.0)


# ---------------------------------------------------------------------------
# GridDataset
# ---------------------------------------------------------------------------


class TestGridDatasetValidation:
    def test_non_monotonic_scale_rejected(self):
        with pytest.raises(ValidationError, match="monotonic"):
            GridDataset(
                np.array([1.0, 3.0, 2.0]) * u.R_sun,
                np.array([0.0, 1.0]) * u.rad,
                np.array([0.0, 1.0]) * u.rad,
            )

    def test_repeated_value_rejected(self):
        with pytest.raises(ValidationError, match="monotonic"):
            GridDataset(
                np.array([1.0, 1.0, 2.0]) * u.R_sun,
                np.array([0.0, 1.0]) * u.rad,
                np.array([0.0, 1.0]) * u.rad,
            )

    def test_decreasing_scale_accepted(self):
        g = GridDataset(
            np.array([2.0, 1.5, 1.0]) * u.R_sun,
            np.array([0.0, 1.0]) * u.rad,
            np.array([0.0, 1.0]) * u.rad,
        )
        assert g.shape == (3, 2, 2)

    def test_2d_scale_rejected(self):
        with pytest.raises(ValidationError, match="1-D"):
            GridDataset(
                np.ones((2, 2)) * u.R_sun,
                np.array([0.0, 1.0]) * u.rad,
                np.array([0.0, 1.0]) * u.rad,
            )

    def test_wrong_shape_value_array_rejected(self):
        r = np.linspace(1, 2, 4) * u.R_sun
        t = np.linspace(0, 1, 3) * u.rad
        p = np.linspace(0, 1, 2) * u.rad
        with pytest.raises(ValidationError, match="shape"):
            GridDataset(r, t, p, {"v": np.zeros((4, 2, 3)) * u.G})

    def test_two_value_arrays_are_multi(self):
        r = np.linspace(1, 2, 2) * u.R_sun
        t = np.linspace(0, 1, 2) * u.rad
        p = np.linspace(0, 1, 2) * u.rad
        v = np.zeros((2, 2, 2)) * u.G
        g = GridDataset(r, t, p, {"a": v, "b": v})
        assert g.variant == "multi"
        assert g.components() == ("a", "b", "scale_r", "scale_theta", "scale_phi")


class TestGridDatasetStructure:
    def test_variants(self):
        assert make_grid(nvals=0).variant == "mesh"
        assert make_grid(nvals=1).variant == "scalar"
        assert make_grid(nvals=3).variant == "vector"
        assert make_grid(nvals=2).variant == "multi"
        assert make_grid(nvals=5).variant == "multi"

    def test_three_non_canonical_names_are_multi(self):
        """A grid is 'vector' iff its value-array key set is
        exactly the three canonical VECTOR_COMPONENTS names -- three
        arrays under any other names (e.g. a raw br/bt/bp split) is
        'multi', never 'vector' (no positional heuristics)."""
        g = make_grid(nvals=3, names=["br", "bt", "bp"])
        assert g.variant == "multi"
        assert not g.is_vector
        assert g.components() == (
            "br",
            "bt",
            "bp",
            "scale_r",
            "scale_theta",
            "scale_phi",
        )

    def test_is_vector_independent_of_insertion_order(self):
        """The canonical triple is vector regardless of the order the
        three arrays were inserted in."""
        r = np.linspace(1, 2, 2) * u.R_sun
        t = np.linspace(0, 1, 2) * u.rad
        p = np.linspace(0, 1, 2) * u.rad
        v = np.zeros((2, 2, 2)) * u.G
        g = GridDataset(
            r, t, p, {"values_phi": v, "values_r": v, "values_theta": v}
        )
        assert g.is_vector
        assert g.variant == "vector"
        # components() always reports canonical order, independent of
        # the dict's own (here: phi, r, theta) insertion order.
        assert g.components()[:3] == VECTOR_COMPONENTS

    def test_multi_construct_and_component_access(self):
        """N=2 and N=5 multi grids construct; components/component/
        replace_component address by literal key; a shape mismatch
        still raises."""
        g2 = make_grid(nvals=2, names=["a", "b"])
        assert g2.variant == "multi"
        assert g2.components() == ("a", "b", "scale_r", "scale_theta", "scale_phi")
        assert np.all(g2.component("a") == g2.values["a"])
        replaced = g2.replace_component("b", g2.values["a"] * 2)
        assert np.all(replaced.component("b") == g2.values["a"] * 2)

        names5 = ["a", "b", "c", "d", "e"]
        g5 = make_grid(nvals=5, names=names5)
        assert g5.variant == "multi"
        assert g5.components() == (*names5, "scale_r", "scale_theta", "scale_phi")
        for name in names5:
            assert np.all(g5.component(name) == g5.values[name])

        with pytest.raises(ValidationError, match="shape"):
            make_grid(4, 3, 2, nvals=1).replace_component(
                "values", np.zeros((1, 1)) * u.G
            )

    def test_scalar_addressable_as_values_and_its_key(self):
        g = make_grid(nvals=1, names=["custom"])
        assert g.component("values") is g.component("custom")
        assert np.all(g.component("values") == g.values["custom"])

    def test_free_axes_all(self):
        assert make_grid(4, 3, 2).free_axes == ("r", "theta", "phi")

    def test_free_axes_with_pinned_axis(self):
        assert make_grid(4, 1, 2).free_axes == ("r", "phi")
        assert make_grid(1, 1, 5).free_axes == ("phi",)
        assert make_grid(1, 1, 1).free_axes == ()

    def test_rank_never_drops(self):
        g = make_grid(4, 1, 2)
        assert g.component("values").ndim == 3
        assert g.shape == (4, 1, 2)

    def test_components_scalar(self):
        assert make_grid().components() == (
            "values",
            "scale_r",
            "scale_theta",
            "scale_phi",
        )

    def test_components_vector(self):
        assert make_grid(nvals=3).components() == (
            "values_r",
            "values_theta",
            "values_phi",
            "scale_r",
            "scale_theta",
            "scale_phi",
        )

    def test_component_orientation_shapes(self):
        g = make_grid(4, 3, 2)
        assert g.component("scale_r").shape == (4, 1, 1)
        assert g.component("scale_theta").shape == (1, 3, 1)
        assert g.component("scale_phi").shape == (1, 1, 2)
        assert g.component("values").shape == (4, 3, 2)

    def test_vector_component_order(self):
        """The canonical default names (make_grid's nvals=3 default)
        address by literal key -- values_theta really is the theta
        array, in canonical order."""
        g = make_grid(nvals=3)
        assert np.all(g.component("values_theta") == g.values["values_theta"])
        assert g.components()[:3] == VECTOR_COMPONENTS

    def test_unknown_component_rejected(self):
        with pytest.raises(ValidationError, match="component"):
            make_grid().component("values_r")  # scalar grid has no vector parts

    def test_values_normalized_c_order(self):
        r = np.linspace(1, 2, 4) * u.R_sun
        t = np.linspace(0, 1, 3) * u.rad
        p = np.linspace(0, 1, 2) * u.rad
        f_order = np.asfortranarray(np.arange(24.0).reshape(4, 3, 2)) * u.G
        g = GridDataset(r, t, p, {"v": f_order})
        assert g.component("values").flags["C_CONTIGUOUS"]
        assert np.all(g.component("values") == f_order)

    def test_value_dtype_preserved(self):
        r = np.linspace(1, 2, 2) * u.R_sun
        t = np.linspace(0, 1, 2) * u.rad
        p = np.linspace(0, 1, 2) * u.rad
        g = GridDataset(r, t, p, {"v": np.ones((2, 2, 2), dtype=np.float32) * u.G})
        assert g.component("values").dtype == np.float32

    def test_nbytes(self):
        g = make_grid(4, 3, 2, nvals=1)
        expected = (
            g.r.nbytes
            + g.t.nbytes
            + g.p.nbytes
            + sum(v.nbytes for v in g.values.values())
        )
        assert g.nbytes == expected


class TestGridReplaceComponent:
    def test_replace_value_array(self):
        g = make_grid()
        new = g.component("values") * 2
        g2 = g.replace_component("values", new)
        assert np.all(g2.component("values") == new)
        assert np.all(g2.r == g.r)
        assert list(g2.values) == list(g.values)  # name preserved

    def test_replace_scale_changes_grid(self):
        g = make_grid(4, 3, 2)
        new_r = np.linspace(10.0, 20.0, 4) * u.R_sun
        g2 = g.replace_component("scale_r", new_r)
        assert np.all(g2.r == new_r)
        assert np.all(g2.component("values") == g.component("values"))

    def test_replace_scale_accepts_oriented_form(self):
        g = make_grid(4, 3, 2)
        oriented = (np.linspace(5.0, 6.0, 3) * u.rad).reshape(1, 3, 1)
        g2 = g.replace_component("scale_theta", oriented)
        assert g2.t.shape == (3,)
        assert np.all(g2.t.value == np.linspace(5.0, 6.0, 3))

    def test_replace_scale_revalidates_monotonicity(self):
        g = make_grid(4, 3, 2)
        with pytest.raises(ValidationError, match="monotonic"):
            g.replace_component("scale_r", np.array([1.0, 3.0, 2.0, 4.0]) * u.R_sun)

    def test_replace_scale_wrong_length_revalidates_shape(self):
        g = make_grid(4, 3, 2)
        with pytest.raises(ValidationError, match="shape"):
            g.replace_component("scale_r", np.linspace(1, 2, 5) * u.R_sun)

    def test_replace_value_array_wrong_shape_rejected(self):
        g = make_grid(4, 3, 2)
        with pytest.raises(ValidationError, match="shape"):
            g.replace_component("values", np.zeros((4, 3, 3)) * u.G)

    def test_original_unchanged(self):
        g = make_grid()
        g.replace_component("values", g.component("values") * 0)
        assert g.component("values").max() > 0 * u.G


# ---------------------------------------------------------------------------
# StackDataset
# ---------------------------------------------------------------------------


class TestStackDataset:
    def test_shape_agreement_enforced(self):
        with pytest.raises(ValidationError, match="shape"):
            StackDataset(
                np.zeros(5) * u.R_sun,
                np.zeros(4) * u.R_sun,
                np.zeros(5) * u.R_sun,
            )

    def test_value_shape_enforced(self):
        with pytest.raises(ValidationError, match="shape"):
            StackDataset(
                np.zeros(5) * u.R_sun,
                np.zeros(5) * u.R_sun,
                np.zeros(5) * u.R_sun,
                {"time": np.zeros(4) * u.s},
            )

    def test_components(self):
        s = make_stack(nvals=2)
        assert s.components() == (
            "points",
            "points_r",
            "points_t",
            "points_p",
            "v0",
            "v1",
        )

    def test_points_bundle_shape_and_units(self):
        s = make_stack((5,))
        pts = s.component("points")
        assert pts.shape == (3, 5)
        assert pts.unit == u.R_sun

    def test_points_bundle_unit_conversion(self):
        s = StackDataset(
            np.ones(3) * u.km,
            np.ones(3) * u.m,
            np.ones(3) * u.km,
        )
        pts = s.component("points")
        assert pts.unit == u.km
        assert pts[1, 0].value == pytest.approx(0.001)

    def test_points_bundle_incompatible_units_rejected(self):
        s = StackDataset(
            np.ones(3) * u.R_sun,
            np.ones(3) * u.rad,
            np.ones(3) * u.rad,
        )
        with pytest.raises(ValidationError, match="units"):
            s.component("points")

    def test_individual_point_components(self):
        s = make_stack()
        assert np.all(s.component("points_r") == s.r)
        assert np.all(s.component("points_t") == s.t)

    def test_replace_value_array(self):
        s = make_stack(nvals=1)
        s2 = s.replace_component("v0", s.component("v0") * 2)
        assert np.all(s2.component("v0") == s.component("v0") * 2)

    def test_replace_points_bundle(self):
        s = make_stack((5,))
        bundle = s.component("points") * 2
        s2 = s.replace_component("points", bundle)
        assert np.all(s2.r == s.r * 2)
        assert np.all(s2.p == s.p * 2)

    def test_replace_unknown_rejected(self):
        with pytest.raises(ValidationError, match="component"):
            make_stack().replace_component("nope", np.zeros(5) * u.s)

    def test_nbytes(self):
        s = make_stack((5,), nvals=2)
        expected = (
            s.r.nbytes
            + s.t.nbytes
            + s.p.nbytes
            + sum(v.nbytes for v in s.values.values())
        )
        assert s.nbytes == expected


# ---------------------------------------------------------------------------
# The stack time scale
# ---------------------------------------------------------------------------


class TestStackTime:
    def test_day_accepted_stored_as_day(self):
        s = make_stack((3,), time=u.Quantity([0.0, 1.0, 2.0], u.day))
        assert s.time.unit == u.day
        np.testing.assert_allclose(s.time.value, [0.0, 1.0, 2.0])

    def test_hour_accepted_converted_to_day(self):
        s = make_stack((3,), time=u.Quantity([0.0, 24.0, 48.0], u.hour))
        assert s.time.unit == u.day
        np.testing.assert_allclose(s.time.value, [0.0, 1.0, 2.0])

    def test_dimensionless_rejected(self):
        with pytest.raises(ValidationError, match="time unit"):
            make_stack((3,), time=u.Quantity([0.0, 1.0, 2.0]))

    def test_2d_rejected(self):
        with pytest.raises(ValidationError, match="1-D"):
            make_stack((3,), time=u.Quantity([[0.0, 1.0, 2.0]], u.day))

    def test_wrong_length_rejected(self):
        with pytest.raises(ValidationError, match="entries"):
            make_stack((3,), time=u.Quantity([0.0, 1.0], u.day))

    def test_non_increasing_rejected(self):
        with pytest.raises(ValidationError, match="increasing"):
            make_stack((3,), time=u.Quantity([0.0, 2.0, 1.0], u.day))

    def test_equal_stamps_rejected(self):
        with pytest.raises(ValidationError, match="increasing"):
            make_stack((3,), time=u.Quantity([0.0, 1.0, 1.0], u.day))

    def test_nan_rejected(self):
        with pytest.raises(ValidationError, match="finite"):
            make_stack((3,), time=u.Quantity([0.0, np.nan, 2.0], u.day))

    def test_time_range(self):
        s = make_stack((3,), time=u.Quantity([0.0, 1.0, 2.0], u.day))
        assert s.time_range == (0.0, 2.0)

    def test_time_range_none_without_a_scale(self):
        assert make_stack((3,)).time_range is None

    def test_components_ends_with_time(self):
        s = make_stack((3,), nvals=2, time=u.Quantity([0.0, 1.0, 2.0], u.day))
        assert s.components()[-1] == "time"
        assert s.components() == (
            "points",
            "points_r",
            "points_t",
            "points_p",
            "v0",
            "v1",
            "time",
        )

    def test_components_omits_time_without_a_scale(self):
        s = make_stack((3,))
        assert "time" not in s.components()

    def test_component_time_shape_1d(self):
        s = make_stack((3,), time=u.Quantity([0.0, 1.0, 2.0], u.day))
        assert s.component("time").shape == (3,)

    def test_component_time_shape_2d(self):
        bundle = np.random.default_rng(0).random((4, 3, 7)) * u.R_sun
        fl = FieldLines.from_bundle(bundle, time=u.Quantity(np.arange(4.0), u.day))
        assert fl.component("time").shape == (4, 1)

    def test_value_named_time_allowed_with_no_scale(self):
        s = StackDataset(
            np.zeros(3) * u.R_sun,
            np.zeros(3) * u.R_sun,
            np.zeros(3) * u.R_sun,
            {"time": np.arange(3.0) * u.s},
        )
        assert s.time is None
        assert "time" in s.values

    def test_value_named_time_rejected_with_a_scale(self):
        with pytest.raises(ValidationError, match="time scale"):
            StackDataset(
                np.zeros(3) * u.R_sun,
                np.zeros(3) * u.R_sun,
                np.zeros(3) * u.R_sun,
                {"time": np.arange(3.0) * u.s},
                time=u.Quantity([0.0, 1.0, 2.0], u.day),
            )

    def test_replace_component_time_revalidates(self):
        s = make_stack((3,), time=u.Quantity([0.0, 1.0, 2.0], u.day))
        s2 = s.replace_component("time", u.Quantity([0.0, 1.0, 2.0], u.hour))
        np.testing.assert_allclose(s2.time.value, [0.0, 1.0 / 24, 2.0 / 24])
        with pytest.raises(ValidationError, match="increasing"):
            s.replace_component("time", u.Quantity([2.0, 1.0, 0.0], u.day))

    def test_replace_component_time_requires_an_existing_scale(self):
        s = make_stack((3,))
        with pytest.raises(ValidationError, match="Set Time"):
            s.replace_component("time", u.Quantity([0.0, 1.0, 2.0], u.day))

    def test_replace_component_time_preserves_fieldlines(self):
        bundle = np.random.default_rng(0).random((4, 3, 7)) * u.R_sun
        fl = FieldLines.from_bundle(bundle, time=u.Quantity(np.arange(4.0), u.day))
        out = fl.replace_component("time", u.Quantity(np.arange(4.0) + 10, u.day))
        assert isinstance(out, FieldLines)
        np.testing.assert_allclose(out.time.value, np.arange(4.0) + 10)

    def test_replace_component_time_preserves_surface_faces(self):
        s = make_surface(time=u.Quantity([0.0, 1.0, 2.0, 3.0], u.day))
        out = s.replace_component("time", u.Quantity([10.0, 11.0, 12.0, 13.0], u.day))
        assert isinstance(out, SurfaceDataset)
        assert np.array_equal(out.faces, s.faces)

    def test_other_replacements_carry_time(self):
        s = make_stack((3,), time=u.Quantity([0.0, 1.0, 2.0], u.day))
        out = s.replace_component("v0", s.component("v0") * 2)
        assert out.time is not None
        np.testing.assert_allclose(out.time.value, s.time.value)

    def test_rebuild_stack_time_on_plain_stack(self):
        s = make_stack((3,))
        out = rebuild_stack(
            s, s.r, s.t, s.p, dict(s.values), time=u.Quantity([0.0, 1.0, 2.0], u.day)
        )
        assert type(out) is StackDataset
        assert out.time is not None

    def test_rebuild_stack_time_on_fieldlines(self):
        bundle = np.random.default_rng(0).random((4, 3, 7)) * u.R_sun
        fl = FieldLines.from_bundle(bundle)
        out = rebuild_stack(
            fl, fl.r, fl.t, fl.p, dict(fl.values), time=u.Quantity(np.arange(4.0), u.day)
        )
        assert type(out) is FieldLines
        assert out.time is not None

    def test_rebuild_stack_time_on_surface_same_count(self):
        s = make_surface()
        out = rebuild_stack(
            s, s.r, s.t, s.p, {}, time=u.Quantity(np.arange(4.0), u.day)
        )
        assert isinstance(out, SurfaceDataset)
        assert out.time is not None

    def test_rebuild_stack_time_dropped_when_surface_point_count_changes(self):
        s = make_surface(n=4)
        out = rebuild_stack(
            s, s.r[:2], s.t[:2], s.p[:2], {}, time=u.Quantity([0.0, 1.0], u.day)
        )
        assert type(out) is StackDataset
        assert out.time is not None

    def test_nbytes_includes_time(self):
        s = make_stack((3,))
        with_time = make_stack((3,), time=u.Quantity([0.0, 1.0, 2.0], u.day))
        assert with_time.nbytes == s.nbytes + with_time.time.nbytes

    def test_from_bundle_time(self):
        bundle = np.random.default_rng(0).random((4, 3, 7)) * u.R_sun
        fl = FieldLines.from_bundle(bundle, time=u.Quantity(np.arange(4.0), u.day))
        assert fl.time is not None
        np.testing.assert_allclose(fl.time.value, np.arange(4.0))


# ---------------------------------------------------------------------------
# FieldLines
# ---------------------------------------------------------------------------


class TestFieldLines:
    def make_bundle(self, m=4, n=7):
        rng = np.random.default_rng(0)
        return rng.random((m, 3, n)) * u.R_sun

    def test_bundle_round_trip(self):
        bundle = self.make_bundle()
        fl = FieldLines.from_bundle(bundle)
        assert fl.n_lines == 4
        assert fl.n_points == 7
        assert fl.r.shape == (4, 7)
        out = fl.component("points")
        assert out.shape == (4, 3, 7)
        assert np.allclose(out.value, bundle.value)
        assert out.unit == bundle.unit

    def test_points_component_uses_m3n_convention(self):
        fl = FieldLines.from_bundle(self.make_bundle())
        assert fl.component("points").shape == (4, 3, 7)

    def test_bad_bundle_shape_rejected(self):
        with pytest.raises(ValidationError, match=r"\(M, 3, N\)"):
            FieldLines.from_bundle(np.zeros((4, 2, 7)) * u.R_sun)
        with pytest.raises(ValidationError, match=r"\(M, 3, N\)"):
            FieldLines.from_bundle(np.zeros((4, 3)) * u.R_sun)

    def test_point_arrays_must_be_2d(self):
        with pytest.raises(ValidationError, match="2-D"):
            FieldLines(
                np.zeros(5) * u.R_sun,
                np.zeros(5) * u.R_sun,
                np.zeros(5) * u.R_sun,
            )

    def test_values_carried(self):
        bundle = self.make_bundle()
        integral = np.ones((4, 7)) * u.G
        fl = FieldLines.from_bundle(bundle, {"integral": integral})
        assert fl.components() == (
            "points",
            "points_r",
            "points_t",
            "points_p",
            "integral",
        )
        assert np.all(fl.component("integral") == integral)

    def test_value_shape_checked_against_points(self):
        with pytest.raises(ValidationError, match="shape"):
            FieldLines.from_bundle(
                self.make_bundle(), {"integral": np.ones((4, 6)) * u.G}
            )

    def test_replace_component_returns_fieldlines(self):
        fl = FieldLines.from_bundle(self.make_bundle())
        fl2 = fl.replace_component("points", fl.component("points") * 2)
        assert isinstance(fl2, FieldLines)
        assert np.allclose(fl2.r.value, fl.r.value * 2)


# ---------------------------------------------------------------------------
# SurfaceDataset
# ---------------------------------------------------------------------------


class TestSurfaceDataset:
    def test_valid_construction(self):
        s = make_surface()
        assert isinstance(s, StackDataset)
        assert s.n_faces == 2

    def test_points_must_be_1d(self):
        with pytest.raises(ValidationError, match="1-D"):
            SurfaceDataset(
                np.zeros((2, 2)) * u.R_sun,
                np.zeros((2, 2)) * u.R_sun,
                np.zeros((2, 2)) * u.R_sun,
                {},
                faces=np.array([3, 0, 1, 2]),
            )

    def test_faces_required(self):
        # faces is a required kw-only field: omitting it is
        # a TypeError from the generated __init__, not a domain
        # ValidationError.
        with pytest.raises(TypeError):
            SurfaceDataset(
                np.zeros(4) * u.R_sun,
                np.zeros(4) * u.R_sun,
                np.zeros(4) * u.R_sun,
            )

    def test_faces_out_of_bounds_rejected(self):
        with pytest.raises(ValidationError, match="bounds"):
            make_surface(n=4, faces=np.array([3, 0, 1, 10]))

    def test_faces_truncated_block_rejected(self):
        with pytest.raises(ValidationError, match="truncated"):
            make_surface(n=4, faces=np.array([3, 0, 1]))

    def test_faces_degenerate_block_rejected(self):
        with pytest.raises(ValidationError, match="vertices"):
            make_surface(n=4, faces=np.array([2, 0, 1]))

    def test_faces_must_be_1d(self):
        with pytest.raises(ValidationError, match="1-D"):
            make_surface(n=4, faces=np.array([[3, 0, 1, 2]]))

    def test_empty_faces_is_valid(self):
        s = make_surface(n=2, faces=np.array([], dtype=np.int64))
        assert s.n_faces == 0

    def test_nbytes_includes_faces(self):
        s = make_surface()
        stack_bytes = (
            s.r.nbytes
            + s.t.nbytes
            + s.p.nbytes
            + sum(v.nbytes for v in s.values.values())
        )
        assert s.nbytes == stack_bytes + s.faces.nbytes

    def test_replace_component_keeps_faces(self):
        s = make_surface(nvals=1)
        s2 = s.replace_component("v0", s.component("v0") * 2)
        assert isinstance(s2, SurfaceDataset)
        assert np.array_equal(s2.faces, s.faces)
        assert np.all(s2.component("v0") == s.component("v0") * 2)

    def test_replace_points_component_keeps_faces(self):
        s = make_surface()
        s2 = s.replace_component("points_r", s.r * 2)
        assert isinstance(s2, SurfaceDataset)
        assert np.array_equal(s2.faces, s.faces)
        assert np.all(s2.r == s.r * 2)

    def test_kind_of_is_dataset_surface(self):
        assert kind_of(make_surface()) == Kind("dataset", "surface")

    def test_faces_is_keyword_only(self):
        # A positional 5th argument is a TypeError, not a
        # ValidationError -- faces must be passed as faces=.
        with pytest.raises(TypeError):
            SurfaceDataset(
                np.zeros(4) * u.R_sun,
                np.zeros(4) * u.R_sun,
                np.zeros(4) * u.R_sun,
                {},
                np.array([3, 0, 1, 2]),
            )

    def test_n_faces_is_cached(self):
        # n_faces is computed once in __post_init__ (returned
        # directly by _validate_faces -- length // stride on the
        # uniform-arity fast path, no per-polygon walk) and never
        # recomputed on repeated access.
        from unittest import mock

        from _pva.base import dataset as dataset_mod

        with mock.patch.object(
            dataset_mod, "_validate_faces", wraps=dataset_mod._validate_faces
        ) as spy:
            s = make_surface()
            assert spy.call_count == 1
            assert s.n_faces == 2
            assert s.n_faces == 2  # repeated access: no further validation
            assert spy.call_count == 1

    def test_faces_validation_is_fast_on_a_large_uniform_mesh(self):
        # The 200k-triangle fast path is vectorized (one
        # reshape + two whole-array reductions), not a per-polygon
        # Python loop over every vertex.
        import time

        n_faces = 200_000
        n_points = n_faces + 2  # enough headroom for valid indices
        rng = np.random.default_rng(0)
        heads = np.full(n_faces, 3, dtype=np.int64)
        verts = rng.integers(0, n_points, size=(n_faces, 3), dtype=np.int64)
        faces = np.empty(n_faces * 4, dtype=np.int64)
        faces[0::4] = heads
        faces[1::4] = verts[:, 0]
        faces[2::4] = verts[:, 1]
        faces[3::4] = verts[:, 2]
        pts = np.zeros(n_points)
        start = time.perf_counter()
        s = SurfaceDataset(
            u.Quantity(pts, u.R_sun),
            u.Quantity(pts, u.rad),
            u.Quantity(pts, u.rad),
            {},
            faces=faces,
        )
        elapsed = time.perf_counter() - start
        assert s.n_faces == n_faces
        assert elapsed < 0.05


# ---------------------------------------------------------------------------
# rebuild_stack
# ---------------------------------------------------------------------------


class TestRebuildStack:
    def test_plain_stack_preserves_type(self):
        s = make_stack((5,))
        out = rebuild_stack(s, s.r, s.t, s.p, dict(s.values))
        assert type(out) is StackDataset

    def test_fieldlines_preserves_type(self):
        bundle = np.random.default_rng(0).random((4, 3, 7)) * u.R_sun
        fl = FieldLines.from_bundle(bundle)
        out = rebuild_stack(fl, fl.r, fl.t, fl.p, dict(fl.values))
        assert type(out) is FieldLines

    def test_surface_same_point_count_keeps_faces(self):
        s = make_surface()
        out = rebuild_stack(s, s.r * 2, s.t, s.p, {})
        assert isinstance(out, SurfaceDataset)
        assert np.array_equal(out.faces, s.faces)
        assert np.all(out.r == s.r * 2)

    def test_surface_changed_point_count_falls_back_to_plain_stack(self):
        s = make_surface(n=4)
        out = rebuild_stack(s, s.r[:2], s.t[:2], s.p[:2], {})
        assert type(out) is StackDataset
        assert not isinstance(out, SurfaceDataset)


# ---------------------------------------------------------------------------
# Snapshot persistence: SurfaceDataset round-trip
# ---------------------------------------------------------------------------


class TestSurfaceDatasetSnapshot:
    def test_round_trip_keeps_faces(self, tmp_path):
        s = make_surface(nvals=1)
        path = save_payload(tmp_path / "surface.npz", s)
        out = load_payload(path)
        assert isinstance(out, SurfaceDataset)
        assert np.array_equal(out.faces, s.faces)
        assert np.allclose(out.r.value, s.r.value)
        assert out.r.unit == s.r.unit
        assert set(out.values) == set(s.values)

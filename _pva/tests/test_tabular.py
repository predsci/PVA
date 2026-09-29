"""Tests for base/tabular.py: the dataset value table projection
(SCHEMA, "Node representation (graphical)" -- the table icon's pop-out
values window)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base.dataset import FieldLines
from _pva.base.errors import ValidationError
from _pva.base.mesh import MeshDataset
from _pva.base.primitives import Array, Number, iso_from_mjd
from _pva.base.summary import ComponentSummary, PayloadSummary
from _pva.base.tabular import (
    Axis,
    LongTable,
    SlabTable,
    component_info,
    format_cell,
    slab_axes,
    table_for,
    tsv,
)
from _pva.tests.helpers import make_grid, make_stack, make_surface


# ---------------------------------------------------------------------------
# slab_axes
# ---------------------------------------------------------------------------


class TestSlabAxes:
    def test_three_free_pins_r_rows_theta_cols_phi(self):
        row, col, pinned = slab_axes((4, 3, 2))
        assert row == Axis("theta", 3, None, "")
        assert col == Axis("phi", 2, None, "")
        assert pinned == (Axis("r", 4, None, ""),)

    def test_two_free_pins_nothing(self):
        row, col, pinned = slab_axes((1, 3, 2))
        assert row.name == "theta"
        assert col.name == "phi"
        assert pinned == ()

    def test_single_free_axis(self):
        row, col, pinned = slab_axes((4, 1, 1))
        assert row.name == "r"
        assert pinned == ()

    def test_zero_free_axes(self):
        row, col, pinned = slab_axes((1, 1, 1))
        assert row.size == 1
        assert col.size == 1
        assert pinned == ()


# ---------------------------------------------------------------------------
# format_cell
# ---------------------------------------------------------------------------


class TestFormatCell:
    def test_float_rounds_to_six_significant_digits(self):
        assert format_cell(1.0) == "1"

    def test_small_float(self):
        assert format_cell(1e-7) == "1e-07"

    def test_nan(self):
        assert format_cell(float("nan")) == "nan"

    def test_int(self):
        assert format_cell(3) == "3"

    def test_bool(self):
        assert format_cell(True) == "True"
        assert format_cell(np.bool_(False)) == "False"

    def test_numpy_scalar(self):
        assert format_cell(np.float64(2.5)) == "2.5"
        assert format_cell(np.int32(7)) == "7"

    def test_string_passthrough(self):
        assert format_cell("2024-01-01T00:00:00") == "2024-01-01T00:00:00"


# ---------------------------------------------------------------------------
# GridDataset
# ---------------------------------------------------------------------------


class TestGridTable:
    def test_scalar_default_slab_is_theta_by_phi(self):
        ds = make_grid(4, 3, 2, nvals=1)
        table = table_for(ds, "values")
        assert isinstance(table, SlabTable)
        assert table.n_rows == 3
        assert len(table.columns) == 2
        assert table.row_labels == tuple(format_cell(v) for v in ds.t.value)
        assert [c.name for c in table.columns] == [format_cell(v) for v in ds.p.value]
        raw_full = ds.values["v0"].value
        for i in range(3):
            for j in range(2):
                assert table.cell(i, j) == format_cell(raw_full[0, i, j])

    def test_pins_select_the_r_index(self):
        ds = make_grid(4, 3, 2, nvals=1)
        table = table_for(ds, "values", pins={"r": 2})
        assert isinstance(table, SlabTable)
        raw_full = ds.values["v0"].value
        for i in range(3):
            for j in range(2):
                assert table.cell(i, j) == format_cell(raw_full[2, i, j])

    def test_scale_component_is_a_long_table(self):
        ds = make_grid(4, 3, 2, nvals=1)
        table = table_for(ds, "scale_r")
        assert isinstance(table, LongTable)
        assert table.n_rows == 4
        assert [c.name for c in table.columns] == ["index", "scale_r"]
        assert table.columns[1].unit == "solRad"
        for i in range(4):
            assert table.cell(i, 1) == format_cell(ds.r.value[i])

    def test_single_free_axis_is_a_long_table(self):
        ds = make_grid(4, 1, 1, nvals=1)
        table = table_for(ds, "values")
        assert isinstance(table, LongTable)
        assert table.n_rows == 4
        assert [c.name for c in table.columns] == ["index", "r", "values"]
        raw = ds.values["v0"].value.reshape(-1)
        for i in range(4):
            assert table.cell(i, 2) == format_cell(raw[i])

    def test_zero_free_axes_is_a_one_by_one_slab(self):
        ds = make_grid(1, 1, 1, nvals=1)
        table = table_for(ds, "values")
        assert isinstance(table, SlabTable)
        assert table.n_rows == 1
        assert len(table.columns) == 1

    def test_radial_slice_reduces_the_size_one_axis(self):
        # A slice grid keeps its reduced axis at size 1; that axis is
        # neither row nor column, so it must still be indexed out.
        ds = make_grid(1, 3, 2, nvals=1)
        table = table_for(ds, "values")
        assert isinstance(table, SlabTable)
        assert table.pinned == ()
        assert table.n_rows == 3
        assert len(table.columns) == 2
        raw_full = ds.values["v0"].value
        for i in range(3):
            for j in range(2):
                assert table.cell(i, j) == format_cell(raw_full[0, i, j])

    def test_middle_size_one_axis_reduces_and_orders_r_by_phi(self):
        ds = make_grid(4, 1, 2, nvals=1)
        table = table_for(ds, "values")
        assert isinstance(table, SlabTable)
        assert table.n_rows == 4
        assert len(table.columns) == 2
        assert table.row_labels == tuple(format_cell(v) for v in ds.r.value)
        raw_full = ds.values["v0"].value
        for i in range(4):
            for j in range(2):
                assert table.cell(i, j) == format_cell(raw_full[i, 0, j])


# ---------------------------------------------------------------------------
# Stack family
# ---------------------------------------------------------------------------


class TestStackTable:
    def test_columns_and_time_iso(self):
        ds = make_stack((5,), nvals=1, time=u.Quantity(np.linspace(0, 4, 5), u.day))
        table = table_for(ds, "v0")
        assert isinstance(table, LongTable)
        assert table.n_rows == 5
        names = [c.name for c in table.columns]
        assert names == ["index", "points_r", "points_t", "points_p", "time", "v0"]
        assert table.cell(0, names.index("time")) == iso_from_mjd(0.0)
        assert table.raw(0, names.index("v0")) == pytest.approx(0.0)

    def test_no_time_scale_omits_the_time_column(self):
        ds = make_stack((4,), nvals=1)
        table = table_for(ds, "v0")
        assert "time" not in [c.name for c in table.columns]

    def test_points_component_adds_no_extra_column(self):
        ds = make_stack((3,), nvals=1)
        table = table_for(ds, "points_r")
        names = [c.name for c in table.columns]
        assert names.count("points_r") == 1

    def test_fieldlines_line_and_point_index_columns_c_order(self):
        r = u.Quantity(np.arange(6, dtype=float).reshape(2, 3), u.R_sun)
        t = u.Quantity(np.zeros((2, 3)), u.rad)
        p = u.Quantity(np.zeros((2, 3)), u.rad)
        lines = FieldLines(r, t, p)
        table = table_for(lines, "points_r")
        assert table.n_rows == 6
        names = [c.name for c in table.columns]
        assert names[:2] == ["line", "point"]
        line_col = names.index("line")
        point_col = names.index("point")
        expected_line = [0, 0, 0, 1, 1, 1]
        expected_point = [0, 1, 2, 0, 1, 2]
        for i in range(6):
            assert table.raw(i, line_col) == expected_line[i]
            assert table.raw(i, point_col) == expected_point[i]

    def test_surface_matches_stack_shape(self):
        ds = make_surface(4, nvals=1)
        table = table_for(ds, "v0")
        assert isinstance(table, LongTable)
        assert table.n_rows == 4
        assert "v0" in [c.name for c in table.columns]


# ---------------------------------------------------------------------------
# MeshDataset
# ---------------------------------------------------------------------------


class TestMeshTable:
    def test_points_and_selected_expanded_component(self):
        import pyvista as pv

        mesh = pv.PolyData(
            np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
        )
        mesh.point_data["X"] = np.arange(9, dtype=float).reshape(3, 3)
        ds = MeshDataset(mesh, units={"X": u.G})
        table = table_for(ds, "X_t")
        assert isinstance(table, LongTable)
        assert table.n_rows == 3
        names = [c.name for c in table.columns]
        assert names == ["index", "points_r", "points_t", "points_p", "X_t"]
        assert table.columns[names.index("X_t")].unit == "G"
        expected = mesh.point_data["X"][:, 1]
        for i in range(3):
            assert table.raw(i, names.index("X_t")) == pytest.approx(expected[i])


# ---------------------------------------------------------------------------
# Array / Number
# ---------------------------------------------------------------------------


class TestArrayTable:
    def test_rank1_is_a_long_table(self):
        a = Array(u.Quantity([1.0, 2.0, 3.0], u.G))
        table = table_for(a)
        assert isinstance(table, LongTable)
        assert table.n_rows == 3
        assert table.cell(1, 1) == format_cell(2.0)

    def test_rank2_is_a_bare_slab(self):
        a = Array(u.Quantity(np.arange(6.0).reshape(2, 3)))
        table = table_for(a)
        assert isinstance(table, SlabTable)
        assert table.n_rows == 2
        assert len(table.columns) == 3
        assert table.row_labels is None

    def test_rank3_pins_the_leading_axis(self):
        a = Array(u.Quantity(np.arange(24.0).reshape(2, 3, 4)))
        table = table_for(a)
        assert isinstance(table, SlabTable)
        assert table.pinned[0].size == 2
        assert table.n_rows == 3
        assert len(table.columns) == 4
        for i in range(3):
            for j in range(4):
                assert table.raw(i, j) == pytest.approx(a.quantity.value[0, i, j])

        table2 = table_for(a, pins={"axis0": 1})
        for i in range(3):
            for j in range(4):
                assert table2.raw(i, j) == pytest.approx(a.quantity.value[1, i, j])


class TestNumberTable:
    def test_number_is_one_by_one(self):
        n = Number(u.Quantity(4.0, u.G))
        table = table_for(n)
        assert isinstance(table, LongTable)
        assert table.n_rows == 1
        assert table.cell(0, 1) == format_cell(4.0)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class TestTableForErrors:
    def test_none_raises(self):
        with pytest.raises(ValidationError, match="no tabular view"):
            table_for(None)

    def test_render_spec_raises(self):
        from _pva.base.render import RenderSpec

        spec = RenderSpec(node_id=1, call="add_2d_slice", data=None)
        with pytest.raises(ValidationError, match="no tabular view"):
            table_for(spec)


# ---------------------------------------------------------------------------
# tsv
# ---------------------------------------------------------------------------


class TestTsv:
    def test_header_and_rows(self):
        ds = make_stack((3,), nvals=1)
        table = table_for(ds, "v0")
        names = [c.name for c in table.columns]
        cols = [names.index("index"), names.index("v0")]
        text = tsv(table, [0, 1], cols)
        lines = text.splitlines()
        assert lines[0] == "index\tv0 [s]"
        assert lines[1] == f"0\t{format_cell(0.0)}"
        assert lines[2] == f"1\t{format_cell(1.0)}"


# ---------------------------------------------------------------------------
# component_info
# ---------------------------------------------------------------------------


class TestComponentInfo:
    def test_component_row_from_summary(self):
        summary = PayloadSummary(
            kind="grid",
            caption="grid · scalar",
            components=(
                ComponentSummary("values", "value", (4, 3, 2), "float64", "G"),
            ),
        )
        rows = component_info(summary, "values")
        assert ("Payload", "grid · scalar") in rows
        assert ("Component", "values") in rows
        assert ("Role", "value") in rows
        assert ("Shape", "(4, 3, 2)") in rows
        assert ("Dtype", "float64") in rows
        assert ("Unit", "G") in rows

    def test_blank_component_uses_summary_own_fields(self):
        summary = PayloadSummary(
            kind="array", caption="array", shape=(3,), dtype="float64", unit=""
        )
        rows = component_info(summary, "")
        assert ("Shape", "(3,)") in rows
        assert ("Unit", "—") in rows

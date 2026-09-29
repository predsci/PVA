"""Tests for base/nodes/functions/dataset_edit.py (Set Scale / Set Values)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import EvaluationError, GridDataset, StackDataset, SurfaceDataset
from _pva.base import Array, Number
from _pva.base import NODE_REGISTRY
from _pva.base.dataset import FieldLines
from _pva.base.mesh import from_mesh, to_mesh
from _pva.base.nodes.abc import Kind
from _pva.base.nodes.functions import SetScaleNode, SetValuesNode
from _pva.tests.helpers import make_grid, make_surface


def _grid(r=(0.0,), t=(0.1, 1.0, 2.0), p=(0.0, 3.0)) -> GridDataset:
    r_q = u.Quantity(list(r), u.R_sun)
    t_q = u.Quantity(list(t), u.rad)
    p_q = u.Quantity(list(p), u.rad)
    shape = (len(r), len(t), len(p))
    values = np.arange(1.0, 1.0 + np.prod(shape)).reshape(shape)
    return GridDataset(r_q, t_q, p_q, {"values": u.Quantity(values, u.G)})


def _stack(shape=(5,), key="a") -> StackDataset:
    n = int(np.prod(shape))
    r = np.linspace(1.0, 2.0, n).reshape(shape) * u.R_sun
    t = np.linspace(0.0, 1.0, n).reshape(shape) * u.R_sun
    p = np.linspace(0.0, 2.0, n).reshape(shape) * u.R_sun
    return StackDataset(r, t, p, {key: np.arange(n, dtype=float).reshape(shape) * u.s})


# ---------------------------------------------------------------------------
# Set Scale
# ---------------------------------------------------------------------------


class TestSetScaleRegistration:
    def test_registered(self):
        spec = NODE_REGISTRY.get("Set Scale")
        assert spec.cls is SetScaleNode
        assert spec.family == "functions"
        assert spec.menu_path == ("Functions", "Dataset")
        assert SetScaleNode.type_name == "Set Scale"


class TestSetScale:
    def test_singleton_axis_value_param(self):
        x = _grid()
        node = SetScaleNode()
        node.params.set("axis", "r")
        node.params.set("value", 1.5)
        out = node.evaluate({"x": x})
        assert isinstance(out, GridDataset)
        np.testing.assert_allclose(out.r.value, [1.5])
        assert out.r.unit == u.R_sun
        np.testing.assert_allclose(
            out.component("values").value, x.component("values").value
        )
        assert out.component("values").unit == x.component("values").unit

    def test_non_singleton_axis_value_param_raises(self):
        x = _grid()  # t has 3 points
        node = SetScaleNode()
        node.params.set("axis", "t")
        node.params.set("value", 2.0)
        with pytest.raises(EvaluationError, match="3 points"):
            node.evaluate({"x": x})

    def test_array_port_replaces_matching_length(self):
        x = _grid()  # p has 2 points
        node = SetScaleNode()
        node.params.set("axis", "p")
        out = node.evaluate({"x": x, "scale": Array(u.Quantity([10.0, 20.0], u.R_sun))})
        np.testing.assert_allclose(out.p.value, [10.0, 20.0])
        assert out.p.unit == u.R_sun

    def test_array_port_wrong_length_raises(self):
        x = _grid()  # p has 2 points
        node = SetScaleNode()
        node.params.set("axis", "p")
        with pytest.raises(EvaluationError, match="2 points"):
            node.evaluate({"x": x, "scale": Array(u.Quantity([1.0, 2.0, 3.0]))})

    def test_array_port_non_monotonic_raises(self):
        x = _grid()  # t has 3 points
        node = SetScaleNode()
        node.params.set("axis", "t")
        with pytest.raises(EvaluationError):
            node.evaluate({"x": x, "scale": Array(u.Quantity([1.0, 3.0, 2.0]))})

    def test_visible_params_hides_value_when_scale_connected(self):
        node = SetScaleNode()
        assert node.visible_params() == ("axis", "value")
        node.on_input_kinds("scale", (Kind("primitive", "array"),))
        assert node.visible_params() == ("axis",)
        node.on_input_kinds("scale", None)
        assert node.visible_params() == ("axis", "value")


def _fieldlines(m=2, n=3) -> FieldLines:
    size = m * n
    r = np.linspace(1.0, 2.0, size).reshape(m, n) * u.R_sun
    t = np.linspace(0.0, 1.0, size).reshape(m, n) * u.rad
    p = np.linspace(0.0, 2.0, size).reshape(m, n) * u.rad
    values = {"integral": np.arange(size, dtype=float).reshape(m, n) * u.s}
    return FieldLines(r, t, p, values)


class TestSetScaleStack:
    def test_number_port_fills_every_point_and_adopts_unit(self):
        x = _stack(shape=(5,), key="a")
        node = SetScaleNode()
        node.params.set("axis", "r")
        out = node.evaluate({"x": x, "scale": Number(u.Quantity(1.5))})
        assert isinstance(out, StackDataset)
        np.testing.assert_allclose(out.r.value, [1.5] * 5)
        assert out.r.unit == u.R_sun
        np.testing.assert_allclose(out.t.value, x.t.value)
        np.testing.assert_allclose(out.p.value, x.p.value)
        np.testing.assert_allclose(out.values["a"].value, x.values["a"].value)

    def test_value_param_fills_every_point(self):
        x = _stack(shape=(5,), key="a")
        node = SetScaleNode()
        node.params.set("axis", "t")
        node.params.set("value", 2.0)
        out = node.evaluate({"x": x})
        np.testing.assert_allclose(out.t.value, [2.0] * 5)
        assert out.t.unit == x.t.unit

    def test_array_port_replaces_matching_shape(self):
        x = _stack(shape=(5,), key="a")
        node = SetScaleNode()
        node.params.set("axis", "p")
        new_p = u.Quantity(np.linspace(0.0, 3.0, 5), u.rad)
        out = node.evaluate({"x": x, "scale": Array(new_p)})
        np.testing.assert_allclose(out.p.value, new_p.value)
        assert out.p.unit == u.rad

    def test_array_port_flat_reshapes_onto_fieldlines(self):
        fl = _fieldlines(m=2, n=3)
        node = SetScaleNode()
        node.params.set("axis", "r")
        flat = u.Quantity(np.arange(6.0), u.R_sun)
        out = node.evaluate({"x": fl, "scale": Array(flat)})
        assert isinstance(out, FieldLines)
        np.testing.assert_allclose(out.r.value, flat.value.reshape(2, 3))

    def test_array_port_per_line_broadcasts_onto_fieldlines(self):
        fl = _fieldlines(m=2, n=3)
        node = SetScaleNode()
        node.params.set("axis", "r")
        per_line = u.Quantity([1.0, 2.0], u.R_sun)
        out = node.evaluate({"x": fl, "scale": Array(per_line)})
        assert isinstance(out, FieldLines)
        np.testing.assert_allclose(out.r.value[0], [1.0] * 3)
        np.testing.assert_allclose(out.r.value[1], [2.0] * 3)

    def test_array_port_wrong_length_raises(self):
        x = _stack(shape=(5,), key="a")
        node = SetScaleNode()
        node.params.set("axis", "p")
        with pytest.raises(EvaluationError, match="5 points"):
            node.evaluate({"x": x, "scale": Array(u.Quantity(np.arange(3.0)))})

    def test_unit_bearing_array_keeps_its_unit(self):
        x = _stack(shape=(5,), key="a")
        node = SetScaleNode()
        node.params.set("axis", "r")
        new_r = u.Quantity(np.arange(5.0) + 1.0, u.km)
        out = node.evaluate({"x": x, "scale": Array(new_r)})
        assert out.r.unit == u.km
        np.testing.assert_allclose(out.r.value, new_r.value)

    def test_surface_preserves_faces_values_and_type(self):
        x = make_surface(n=4, nvals=1)
        node = SetScaleNode()
        node.params.set("axis", "t")
        new_t = u.Quantity(np.arange(4.0), u.rad)
        out = node.evaluate({"x": x, "scale": Array(new_t)})
        assert isinstance(out, SurfaceDataset)
        np.testing.assert_array_equal(out.faces, x.faces)
        np.testing.assert_allclose(out.t.value, new_t.value)
        assert list(out.values) == list(x.values)
        np.testing.assert_allclose(out.values["v0"].value, x.values["v0"].value)

    def test_stack_carries_time(self):
        x = _stack(shape=(5,), key="a")
        x = StackDataset(
            x.r, x.t, x.p, dict(x.values), time=u.Quantity(np.arange(5.0), u.day)
        )
        node = SetScaleNode()
        node.params.set("axis", "r")
        out = node.evaluate({"x": x, "scale": Number(u.Quantity(1.5))})
        assert out.time is not None
        np.testing.assert_allclose(out.time.value, np.arange(5.0))

    def test_output_kinds_mirror_input_subtypes(self):
        node = SetScaleNode()
        assert node.output_kinds() == (
            Kind("dataset", "grid"),
            Kind("dataset", "stack"),
            Kind("dataset", "surface"),
        )
        assert node.output_kind() == Kind("dataset")

    def test_non_dataset_x_raises(self):
        node = SetScaleNode()
        node.params.set("axis", "r")
        with pytest.raises(EvaluationError, match="requires a dataset"):
            node.evaluate({"x": Array(u.Quantity(np.arange(5.0)))})


# ---------------------------------------------------------------------------
# Set Values
# ---------------------------------------------------------------------------


class TestSetValuesRegistration:
    def test_registered(self):
        spec = NODE_REGISTRY.get("Set Values")
        assert spec.cls is SetValuesNode
        assert spec.family == "functions"
        assert spec.menu_path == ("Functions", "Dataset")
        assert SetValuesNode.type_name == "Set Values"


class TestSetValues:
    def test_number_fills_grid(self):
        x = make_grid(nr=2, nt=2, nphi=2, nvals=0)
        node = SetValuesNode()
        out = node.evaluate({"x": x, "values": Number(u.Quantity(3.0, u.G))})
        assert isinstance(out, GridDataset)
        assert list(out.values) == ["values"]
        np.testing.assert_allclose(
            out.component("values").value, np.full((2, 2, 2), 3.0)
        )
        assert out.component("values").unit == u.G

    def test_stack_array_replace_and_add_order(self):
        x = _stack(shape=(5,), key="a")
        replaced = SetValuesNode().evaluate(
            {"x": x, "values": Array(u.Quantity(np.arange(5.0), u.G))}
        )
        assert isinstance(replaced, StackDataset)
        assert list(replaced.values) == ["values"]

        add_node = SetValuesNode()
        add_node.params.set("mode", "add")
        added = add_node.evaluate(
            {"x": x, "values": Array(u.Quantity(np.arange(5.0), u.G))}
        )
        assert list(added.values) == ["values", "a"]

    def test_fieldlines_per_line_broadcast(self):
        m, n = 3, 4
        one_line = np.arange(n, dtype=float)
        bundle = np.stack([np.tile(one_line, (m, 1))] * 3, axis=1) * u.R_sun
        fl = FieldLines.from_bundle(bundle)
        node = SetValuesNode()
        out = node.evaluate(
            {"x": fl, "values": Array(u.Quantity([1.0, 2.0, 3.0], u.G))}
        )
        assert isinstance(out, FieldLines)
        assert out.values["values"].shape == (m, n)
        np.testing.assert_allclose(out.values["values"].value[:, 0], [1.0, 2.0, 3.0])
        np.testing.assert_allclose(out.values["values"].value[0], [1.0] * n)

    def test_grid_add_mode_appends_or_replaces_same_name(self):
        """A grid carries any number of named value arrays -- 'add'
        appends a new name (becoming multi) or replaces an existing one
        in place, exactly like a stack."""
        x = make_grid(nr=2, nt=2, nphi=2, nvals=1, names=["existing"])

        add_node = SetValuesNode()
        add_node.params.set("mode", "add")
        add_node.params.set("name", "new")
        added = add_node.evaluate(
            {"x": x, "values": Number(u.Quantity(1.0, u.G))}
        )
        assert isinstance(added, GridDataset)
        assert list(added.values) == ["new", "existing"]
        assert added.variant == "multi"

        replace_node = SetValuesNode()
        replace_node.params.set("mode", "add")
        replace_node.params.set("name", "existing")
        replaced = replace_node.evaluate(
            {"x": x, "values": Number(u.Quantity(2.0, u.G))}
        )
        assert list(replaced.values) == ["existing"]
        np.testing.assert_allclose(
            replaced.component("existing").value, np.full((2, 2, 2), 2.0)
        )

    def test_wrong_shape_array_raises(self):
        x = make_grid(nr=2, nt=2, nphi=2, nvals=0)
        node = SetValuesNode()
        with pytest.raises(EvaluationError):
            node.evaluate({"x": x, "values": Array(u.Quantity(np.arange(5.0)))})

    def test_surface_dataset_preserves_faces(self):
        x = make_surface(n=4, nvals=0)
        node = SetValuesNode()
        out = node.evaluate({"x": x, "values": Number(u.Quantity(2.0, u.G))})
        assert isinstance(out, SurfaceDataset)
        np.testing.assert_array_equal(out.faces, x.faces)
        assert list(out.values) == ["values"]
        np.testing.assert_allclose(out.component("values").value, np.full(4, 2.0))

    def test_dataset_operand_uses_first_array(self):
        x = make_grid(nr=2, nt=2, nphi=2, nvals=0)
        operand = make_grid(nr=2, nt=2, nphi=2, nvals=1, names=["src"])
        node = SetValuesNode()
        out = node.evaluate({"x": x, "values": operand})
        np.testing.assert_allclose(
            out.component("values").value, operand.component("values").value
        )

    def test_stack_carries_time(self):
        x = _stack(shape=(5,), key="a")
        x = StackDataset(x.r, x.t, x.p, dict(x.values), time=u.Quantity(np.arange(5.0), u.day))
        out = SetValuesNode().evaluate(
            {"x": x, "values": Array(u.Quantity(np.arange(5.0), u.G))}
        )
        assert out.time is not None
        np.testing.assert_allclose(out.time.value, np.arange(5.0))


# ---------------------------------------------------------------------------
# Set Time
# ---------------------------------------------------------------------------


class TestSetTimeRegistration:
    def test_registered(self):
        from _pva.base.nodes.functions import SetTimeNode

        spec = NODE_REGISTRY.get("Set Time")
        assert spec.cls is SetTimeNode
        assert spec.family == "functions"
        assert spec.menu_path == ("Functions", "Dataset")
        assert SetTimeNode.type_name == "Set Time"


class TestSetTime:
    def _node(self):
        from _pva.base.nodes.functions import SetTimeNode

        return SetTimeNode()

    def test_attaches_a_scale(self):
        x = _stack(shape=(5,), key="a")
        out = self._node().evaluate(
            {"x": x, "time": Array(u.Quantity(np.arange(5.0), u.day))}
        )
        assert isinstance(out, StackDataset)
        assert out.time is not None
        np.testing.assert_allclose(out.time.value, np.arange(5.0))
        # every other component carries through unchanged
        assert list(out.values) == ["a"]

    def test_dimensionless_taken_as_mjd_days(self):
        x = _stack(shape=(3,), key="a")
        out = self._node().evaluate(
            {"x": x, "time": Array(u.Quantity([0.0, 1.0, 2.0]))}
        )
        assert out.time.unit == u.day
        np.testing.assert_allclose(out.time.value, [0.0, 1.0, 2.0])

    def test_replaces_an_existing_scale(self):
        x = _stack(shape=(3,), key="a")
        x = StackDataset(
            x.r, x.t, x.p, dict(x.values), time=u.Quantity([0.0, 1.0, 2.0], u.day)
        )
        out = self._node().evaluate(
            {"x": x, "time": Array(u.Quantity([10.0, 11.0, 12.0], u.day))}
        )
        np.testing.assert_allclose(out.time.value, [10.0, 11.0, 12.0])

    def test_wrong_length_raises(self):
        x = _stack(shape=(5,), key="a")
        with pytest.raises(EvaluationError):
            self._node().evaluate(
                {"x": x, "time": Array(u.Quantity(np.arange(3.0), u.day))}
            )

    def test_non_time_unit_raises(self):
        x = _stack(shape=(3,), key="a")
        with pytest.raises(EvaluationError, match="time unit"):
            self._node().evaluate(
                {"x": x, "time": Array(u.Quantity(np.arange(3.0), u.G))}
            )

    def test_surface_keeps_faces(self):
        x = make_surface(n=4, nvals=0)
        out = self._node().evaluate(
            {"x": x, "time": Array(u.Quantity(np.arange(4.0), u.day))}
        )
        assert isinstance(out, SurfaceDataset)
        np.testing.assert_array_equal(out.faces, x.faces)
        assert out.time is not None

    def test_non_stack_input_rejected(self):
        with pytest.raises(EvaluationError, match="dataset\\(stack\\)"):
            self._node().evaluate(
                {
                    "x": make_grid(nr=2, nt=2, nphi=2, nvals=1),
                    "time": Array(u.Quantity([0.0], u.day)),
                }
            )

    def test_drops_a_colliding_time_value_array_from_a_mesh_round_trip(self):
        # from_mesh demotes a promoted stack's time scale back to an
        # ordinary "time" value array (the reserved name would
        # otherwise collide) -- Set Time is the documented recovery
        # path and must drop it itself rather than erroring.
        x = StackDataset(
            u.Quantity([1.0, 1.5, 2.0], u.R_sun),
            u.Quantity([0.1, 0.2, 0.3], u.rad),
            u.Quantity([0.0, 0.1, 0.2], u.rad),
            time=u.Quantity([0.0, 1.0, 2.0], u.day),
        )
        demoted = from_mesh(to_mesh(x))
        assert "time" in demoted.values
        assert demoted.time is None

        out = self._node().evaluate(
            {"x": demoted, "time": Array(demoted.values["time"])}
        )
        assert out.time is not None
        np.testing.assert_allclose(out.time.value, [0.0, 1.0, 2.0])
        assert "time" not in out.values

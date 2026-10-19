"""Tests for base/adapters.py (Qt-free)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import Array, EvaluationError, Number, StackDataset
from _pva.base.adapters import (
    COERCIONS,
    adapt_inputs,
    adapt_payload,
    admits,
    component_array,
    default_array,
)
from _pva.base.mesh import MeshDataset, from_mesh
from _pva.base.nodes.abc import Kind, Port

from .helpers import make_grid, make_stack

NUMBER = Kind("primitive", "number")
ARRAY = Kind("primitive", "array")


def number_port() -> Port:
    return Port("n", (NUMBER,))


def array_port() -> Port:
    return Port("a", (ARRAY,))


def rtp_stack(n: int = 3, values: dict | None = None) -> StackDataset:
    return StackDataset(
        np.linspace(1.0, 2.0, n) * u.R_sun,
        np.linspace(0.1, 1.0, n) * u.rad,
        np.linspace(0.0, 2.0, n) * u.rad,
        values or {},
    )


class TestCoercions:
    def test_table(self):
        assert COERCIONS[NUMBER] == (ARRAY,)
        assert COERCIONS[ARRAY] == (NUMBER,)
        for sub in ("grid", "stack", "surface", "mesh"):
            assert COERCIONS[Kind("dataset", sub)] == (ARRAY, NUMBER)
        for kind in (
            Kind("dataset", "volume"),
            Kind("primitive", "time"),
            Kind("generator", "reader"),
            Kind("render", "actor"),
        ):
            assert kind not in COERCIONS

    def test_admits_adaptable(self):
        assert admits((NUMBER,), ARRAY)
        assert admits((ARRAY,), NUMBER)
        assert admits((ARRAY,), Kind("dataset", "stack"))
        assert admits((NUMBER,), Kind("dataset", "mesh"))

    def test_admits_refuses_the_rest(self):
        assert not admits((ARRAY,), Kind("primitive", "time"))
        assert not admits((ARRAY,), Kind("dataset", "volume"))
        assert not admits((ARRAY,), Kind("generator", "reader"))


class TestAdaptPayload:
    def test_accepted_payload_is_same_object(self):
        payload = Array(u.Quantity([1.0, 2.0]))
        assert adapt_payload(array_port(), payload) is payload

    def test_single_array_becomes_number_keeping_unit(self):
        out = adapt_payload(number_port(), Array(u.Quantity([2.5], u.R_sun)))
        assert isinstance(out, Number)
        assert out.quantity == 2.5 * u.R_sun

    def test_nested_singleton_array_becomes_number(self):
        out = adapt_payload(number_port(), Array(u.Quantity(np.ones((1, 1, 1)))))
        assert isinstance(out, Number)

    def test_number_becomes_array(self):
        out = adapt_payload(array_port(), Number(u.Quantity(3.0, u.G)))
        assert isinstance(out, Array)
        assert out.shape == (1,)
        assert out.quantity.unit == u.G

    def test_multi_element_array_into_number_port_fails(self):
        with pytest.raises(EvaluationError, match=r"port 'n'.*\(5,\)"):
            adapt_payload(number_port(), Array(u.Quantity(np.arange(5.0))))

    def test_scalar_grid_gives_values(self):
        grid = make_grid()
        out = adapt_payload(array_port(), grid)
        np.testing.assert_array_equal(
            out.quantity.value, grid.component("values").value
        )

    def test_vector_grid_lists_components(self):
        with pytest.raises(EvaluationError, match=r"port 'a'.*components"):
            adapt_payload(array_port(), make_grid(nvals=3))

    def test_stack_with_one_value_array(self):
        stack = make_stack(nvals=1)
        out = adapt_payload(array_port(), stack)
        np.testing.assert_array_equal(out.quantity.value, stack.values["v0"].value)

    def test_stack_without_values_gives_points(self):
        out = adapt_payload(array_port(), rtp_stack(4))
        assert out.shape == (3, 4)
        assert out.quantity.unit == u.dimensionless_unscaled

    def test_one_point_stack_gives_flat_triple(self):
        out = adapt_payload(array_port(), rtp_stack(1))
        assert out.shape == (3,)

    def test_stack_with_two_values_fails(self):
        with pytest.raises(EvaluationError, match="several value arrays"):
            adapt_payload(array_port(), make_stack(nvals=2))

    def test_one_element_stack_value_into_number_port(self):
        stack = make_stack(shape=(1,), nvals=1)
        out = adapt_payload(number_port(), stack)
        assert isinstance(out, Number)

    def test_multi_port_untouched(self):
        port = Port("xs", (ARRAY,), multi=True)
        payload = Number(u.Quantity(1.0))
        assert adapt_payload(port, payload) is payload

    def test_adapt_inputs_identity_when_unchanged(self):
        class _Node:
            inputs = {"a": array_port()}

        inputs = {"a": Array(u.Quantity([1.0]))}
        assert adapt_inputs(_Node(), inputs) is inputs  # type: ignore[arg-type]

    def test_adapt_inputs_replaces_changed(self):
        class _Node:
            inputs = {"n": number_port(), "a": array_port()}

        arr = Array(u.Quantity([1.0]))
        out = adapt_inputs(_Node(), {"n": arr, "a": arr})  # type: ignore[arg-type]
        assert isinstance(out["n"], Number)
        assert out["a"] is arr


class TestComponentArray:
    def test_grid_values(self):
        grid = make_grid()
        out = component_array(grid, "values")
        np.testing.assert_array_equal(out.quantity.value, grid.component("values").value)
        assert out.quantity.unit == u.G

    def test_grid_scale_keeps_orientation(self):
        out = component_array(make_grid(nr=4), "scale_r")
        assert out.shape == (4, 1, 1)
        assert out.quantity.unit == u.R_sun

    def test_stack_value(self):
        stack = make_stack(nvals=2)
        out = component_array(stack, "v1")
        np.testing.assert_array_equal(out.quantity.value, stack.values["v1"].value)

    def test_stack_points_are_dimensionless_rtp_native(self):
        out = component_array(rtp_stack(4), "points")
        assert out.shape == (3, 4)
        assert out.quantity.unit == u.dimensionless_unscaled
        np.testing.assert_allclose(out.quantity.value[0], np.linspace(1.0, 2.0, 4))

    def test_mesh_goes_through_from_mesh(self):
        import pyvista as pv

        mesh = MeshDataset(pv.Sphere())
        expected = from_mesh(mesh)
        out = component_array(mesh, "points_r")
        np.testing.assert_array_equal(
            out.quantity.value, expected.component("points_r").value
        )

    def test_unknown_name_lists_components(self):
        with pytest.raises(EvaluationError, match=r"'nope'.*components"):
            component_array(make_grid(), "nope")

    def test_number_payload_errors(self):
        with pytest.raises(EvaluationError, match="expected a dataset"):
            component_array(Number(u.Quantity(1.0)), "values")


class TestDefaultArray:
    def test_scalar_grid(self):
        grid = make_grid()
        assert default_array(grid).shape == grid.shape

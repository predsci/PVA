"""Tests for base/nodes/constructors.py."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import GridDataset, StackDataset
from _pva.base import EvaluationError
from _pva.base.nodes.abc import Kind
from _pva.base.nodes.constructors import (
    GridMeshNode,
    GridScalarNode,
    GridVectorNode,
    StackMeshNode,
    StackScalarNode,
    StackVectorNode,
)
from _pva.base import Array, Number
from _pva.base import NODE_REGISTRY

# -- fixtures ---------------------------------------------------------------

NR, NT, NP = 3, 2, 4


def arr(values, unit=None) -> Array:
    return Array(u.Quantity(np.asarray(values), unit or u.dimensionless_unscaled))


@pytest.fixture
def grid_inputs():
    return {
        "r": arr([1.0, 1.5, 2.0], u.R_sun),
        "t": arr([0.5, 1.0], u.rad),
        "p": arr([0.0, 1.0, 2.0, 3.0], u.rad),
    }


@pytest.fixture
def grid_values():
    return arr(np.arange(NR * NT * NP, dtype=float).reshape(NR, NT, NP), u.G)


@pytest.fixture
def stack_inputs():
    shape = (5,)
    return {
        "r": arr(np.linspace(1.0, 2.0, 5), u.R_sun),
        "t": arr(np.linspace(0.1, 0.5, 5), u.rad),
        "p": arr(np.linspace(0.0, 3.0, 5), u.rad),
    }, shape


# ---------------------------------------------------------------------------
# Grid variants
# ---------------------------------------------------------------------------


class TestGridMesh:
    def test_builds_mesh_variant(self, grid_inputs):
        out = GridMeshNode().evaluate(grid_inputs)
        assert isinstance(out, GridDataset)
        assert out.variant == "mesh"
        assert len(out.values) == 0
        assert out.shape == (NR, NT, NP)
        assert out.r.unit == u.R_sun

    def test_output_kind(self):
        assert GridMeshNode().output_kind() == Kind("dataset", "grid")

    def test_non_monotonic_scale_raises(self, grid_inputs):
        node = GridMeshNode()
        grid_inputs["r"] = arr([1.0, 3.0, 2.0], u.R_sun)
        with pytest.raises(EvaluationError, match="monotonic") as info:
            node.evaluate(grid_inputs)
        assert info.value.node_id == node.id

    def test_missing_input_raises(self, grid_inputs):
        del grid_inputs["p"]
        with pytest.raises(EvaluationError, match="'p'"):
            GridMeshNode().evaluate(grid_inputs)

    def test_non_array_payload_raises(self, grid_inputs):
        grid_inputs["t"] = Number(1.0 * u.rad)
        with pytest.raises(EvaluationError, match="Number"):
            GridMeshNode().evaluate(grid_inputs)


class TestGridScalar:
    def test_builds_scalar_variant_default_name(self, grid_inputs, grid_values):
        out = GridScalarNode().evaluate({**grid_inputs, "values": grid_values})
        assert out.variant == "scalar"
        assert tuple(out.values) == ("values",)
        assert out.values["values"].unit == u.G

    def test_name_parameter(self, grid_inputs, grid_values):
        node = GridScalarNode()
        node.params.set("name", "br")
        out = node.evaluate({**grid_inputs, "values": grid_values})
        assert tuple(out.values) == ("br",)
        # component addressing stays role-based; the name is metadata
        assert "values" in out.components()
        assert out.component("values").unit == u.G

    def test_blank_name_falls_back(self, grid_inputs, grid_values):
        node = GridScalarNode()
        node.params.set("name", "")
        out = node.evaluate({**grid_inputs, "values": grid_values})
        assert tuple(out.values) == ("values",)

    def test_shape_mismatch_raises(self, grid_inputs):
        node = GridScalarNode()
        bad = arr(np.zeros((NR, NT, NP + 1)))
        with pytest.raises(EvaluationError, match="shape") as info:
            node.evaluate({**grid_inputs, "values": bad})
        assert info.value.node_id == node.id

    def test_output_kind(self):
        assert GridScalarNode().output_kind() == Kind("dataset", "grid")


class TestGridVector:
    def _components(self):
        return {
            "values_r": arr(np.ones((NR, NT, NP)), u.G),
            "values_theta": arr(np.zeros((NR, NT, NP)), u.G),
            "values_phi": arr(np.full((NR, NT, NP), 2.0), u.G),
        }

    def test_builds_vector_variant_default_names(self, grid_inputs):
        out = GridVectorNode().evaluate({**grid_inputs, **self._components()})
        assert out.variant == "vector"
        assert tuple(out.values) == ("values_r", "values_theta", "values_phi")

    def test_name_parameters(self, grid_inputs):
        node = GridVectorNode()
        node.params.set("values_r_name", "br")
        node.params.set("values_theta_name", "bt")
        node.params.set("values_phi_name", "bp")
        out = node.evaluate({**grid_inputs, **self._components()})
        assert tuple(out.values) == ("br", "bt", "bp")

    def test_duplicate_names_raise(self, grid_inputs):
        node = GridVectorNode()
        node.params.set("values_r_name", "b")
        node.params.set("values_theta_name", "b")
        with pytest.raises(EvaluationError, match="distinct"):
            node.evaluate({**grid_inputs, **self._components()})

    def test_component_shape_mismatch_raises(self, grid_inputs):
        components = self._components()
        components["values_phi"] = arr(np.zeros((NR, NT, 1)))
        with pytest.raises(EvaluationError, match="shape"):
            GridVectorNode().evaluate({**grid_inputs, **components})


# ---------------------------------------------------------------------------
# Stack variants
# ---------------------------------------------------------------------------


class TestStackMesh:
    def test_builds_mesh_variant(self, stack_inputs):
        inputs, shape = stack_inputs
        out = StackMeshNode().evaluate(inputs)
        assert isinstance(out, StackDataset)
        assert not isinstance(out, GridDataset)
        assert out.shape == shape
        assert len(out.values) == 0

    def test_point_shape_mismatch_raises(self, stack_inputs):
        inputs, _ = stack_inputs
        inputs["t"] = arr(np.zeros(4), u.rad)
        node = StackMeshNode()
        with pytest.raises(EvaluationError, match="shape") as info:
            node.evaluate(inputs)
        assert info.value.node_id == node.id

    def test_output_kind(self):
        assert StackMeshNode().output_kind() == Kind("dataset", "stack")


class TestStackScalar:
    def test_builds_scalar_with_named_value(self, stack_inputs):
        inputs, shape = stack_inputs
        node = StackScalarNode()
        node.params.set("name", "flow_speed")
        out = node.evaluate(
            {**inputs, "values": arr(np.linspace(300, 400, 5), u.km / u.s)}
        )
        assert tuple(out.values) == ("flow_speed",)
        assert out.values["flow_speed"].unit == u.km / u.s
        assert out.shape == shape

    def test_default_name(self, stack_inputs):
        inputs, _ = stack_inputs
        out = StackScalarNode().evaluate({**inputs, "values": arr(np.zeros(5))})
        assert tuple(out.values) == ("values",)

    def test_value_shape_mismatch_raises(self, stack_inputs):
        inputs, _ = stack_inputs
        with pytest.raises(EvaluationError, match="shape"):
            StackScalarNode().evaluate({**inputs, "values": arr(np.zeros(6))})

    def test_output_kind(self):
        assert StackScalarNode().output_kind() == Kind("dataset", "stack")


class TestStackVector:
    def test_builds_vector_variant(self, stack_inputs):
        inputs, _ = stack_inputs
        node = StackVectorNode()
        node.params.set("values_r_name", "vr")
        node.params.set("values_theta_name", "vt")
        node.params.set("values_phi_name", "vp")
        out = node.evaluate(
            {
                **inputs,
                "values_r": arr(np.ones(5), u.km / u.s),
                "values_theta": arr(np.zeros(5), u.km / u.s),
                "values_phi": arr(np.zeros(5), u.km / u.s),
            }
        )
        assert tuple(out.values) == ("vr", "vt", "vp")

    def test_missing_component_raises(self, stack_inputs):
        inputs, _ = stack_inputs
        with pytest.raises(EvaluationError, match="values_phi"):
            StackVectorNode().evaluate(
                {
                    **inputs,
                    "values_r": arr(np.ones(5)),
                    "values_theta": arr(np.zeros(5)),
                }
            )


# ---------------------------------------------------------------------------
# Ports and registration
# ---------------------------------------------------------------------------


class TestPortsAndRegistration:
    ARITIES = {
        GridMeshNode: ("r", "t", "p"),
        GridScalarNode: ("r", "t", "p", "values"),
        GridVectorNode: (
            "r",
            "t",
            "p",
            "values_r",
            "values_theta",
            "values_phi",
        ),
        StackMeshNode: ("r", "t", "p"),
        StackScalarNode: ("r", "t", "p", "values"),
        StackVectorNode: (
            "r",
            "t",
            "p",
            "values_r",
            "values_theta",
            "values_phi",
        ),
    }

    @pytest.mark.parametrize("cls", list(ARITIES))
    def test_ports(self, cls):
        node = cls()
        assert tuple(node.inputs) == self.ARITIES[cls]
        for port in node.inputs.values():
            assert port.accepts(Kind("primitive", "array"))
            assert not port.accepts(Kind("primitive", "number"))
            assert not port.optional

    @pytest.mark.parametrize(
        "type_name, cls, menu_path",
        [
            ("GridMesh", GridMeshNode, ("Datasets", "Grid", "Mesh")),
            ("GridScalar", GridScalarNode, ("Datasets", "Grid", "Scalar")),
            ("GridVector", GridVectorNode, ("Datasets", "Grid", "Vector")),
            ("StackMesh", StackMeshNode, ("Datasets", "Stack", "Mesh")),
            ("StackScalar", StackScalarNode, ("Datasets", "Stack", "Scalar")),
            ("StackVector", StackVectorNode, ("Datasets", "Stack", "Vector")),
        ],
    )
    def test_registered(self, type_name, cls, menu_path):
        spec = NODE_REGISTRY.get(type_name)
        assert spec.cls is cls
        assert spec.family == "datasets"
        assert spec.menu_path == menu_path
        assert cls.type_name == type_name
        assert spec.icon

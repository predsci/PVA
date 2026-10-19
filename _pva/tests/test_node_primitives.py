"""Tests for base/nodes/primitives.py (per-constructor Array
types)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import EvaluationError, ValidationError
from _pva.base.nodes.abc import Kind, kind_of
from _pva.base.nodes.primitives import (
    CONSTANTS,
    ArrayNode,
    ConstantNode,
    EyeNode,
    FullNode,
    IntegerNode,
    IntegerRangeNode,
    IntegerVectorNode,
    ManualArrayNode,
    NumberNode,
    RandomNode,
    RangeNode,
    VectorNode,
)
from _pva.base.params import ParamKind, Parameter
from _pva.base import Array, Number
from _pva.base import NODE_REGISTRY

#: constructor name -> its registered Nodes-menu type name.
_ARRAY_TYPE_NAMES: dict[str, str] = {
    "manual": "Array",
    "arange": "Arange",
    "linspace": "Linspace",
    "logspace": "Logspace",
    "geomspace": "Geomspace",
    "zeros": "Zeros",
    "ones": "Ones",
    "empty": "Empty",
    "full": "Full",
    "eye": "Eye",
    "identity": "Identity",
}

#: The constructor CHOICE domain is retired -- this tuple is now
#: purely test-internal (was ``primitives.ARRAY_CONSTRUCTORS``).
ARRAY_CONSTRUCTORS: tuple[str, ...] = tuple(_ARRAY_TYPE_NAMES)


# ---------------------------------------------------------------------------
# NumberNode
# ---------------------------------------------------------------------------


class TestNumberNode:
    def test_default_is_zero_dimensionless(self):
        out = NumberNode().evaluate({})
        assert isinstance(out, Number)
        assert out.value == 0.0
        assert out.unit == u.dimensionless_unscaled

    def test_value_and_unit(self):
        node = NumberNode()
        node.params.set("value", 2.5)
        node.params["value"].set_unit("km")
        out = node.evaluate({})
        assert out.quantity == 2.5 * u.km
        assert out.unit == u.km

    def test_unit_left_open(self):
        """No unit_choices constraint: any astropy unit attaches."""
        node = NumberNode()
        assert node.params["value"].unit_choices is None
        node.params["value"].set_unit("erg / (cm2 s)")
        node.params.set("value", 1.0)
        assert node.evaluate({}).unit == u.Unit("erg / (cm2 s)")

    def test_blank_value_raises(self):
        node = NumberNode()
        node.params.set("value", None)
        with pytest.raises(EvaluationError) as info:
            node.evaluate({})
        assert info.value.node_id == node.id

    def test_output_kind(self):
        node = NumberNode()
        assert node.output_kind() == Kind("primitive", "number")
        assert kind_of(node.evaluate({})) == Kind("primitive", "number")

    def test_unit_string_fallback_applies_when_value_unit_unset(self):
        """The free ``unit`` STR param
        attaches a unit only while ``value.unit is None``."""
        node = NumberNode()
        node.params.set("value", 2.5)
        node.params.set("unit", "km")
        out = node.evaluate({})
        assert out.quantity == 2.5 * u.km

    def test_unit_string_fallback_ignored_once_value_unit_is_set(self):
        node = NumberNode()
        node.params.set("value", 2.5)
        node.params["value"].set_unit("m")
        node.params.set("unit", "km")  # ignored: value.unit wins
        out = node.evaluate({})
        assert out.quantity == 2.5 * u.m

    def test_bad_unit_string_raises(self):
        node = NumberNode()
        node.params.set("unit", "not-a-unit")
        with pytest.raises(EvaluationError):
            node.evaluate({})


# ---------------------------------------------------------------------------
# ConstantNode
# ---------------------------------------------------------------------------


class TestConstantNode:
    def test_pi_dimensionless(self):
        node = ConstantNode()
        node.params.set("constant", "pi")
        out = node.evaluate({})
        assert isinstance(out, Number)
        assert out.unit == u.dimensionless_unscaled
        assert out.value == pytest.approx(np.pi)

    def test_c_in_speed_units(self):
        node = ConstantNode()
        node.params.set("constant", "c")
        out = node.evaluate({})
        assert out.unit.is_equivalent(u.m / u.s)

    def test_r_sun_in_length_units(self):
        node = ConstantNode()
        node.params.set("constant", "R_sun")
        assert node.evaluate({}).unit.is_equivalent(u.m)

    @pytest.mark.parametrize("name", sorted(CONSTANTS))
    def test_every_entry_yields_a_number(self, name):
        node = ConstantNode()
        node.params.set("constant", name)
        out = node.evaluate({})
        assert isinstance(out, Number)
        assert np.isfinite(out.value)

    def test_choices_track_the_table(self):
        node = ConstantNode()
        assert tuple(node.params["constant"].choices) == tuple(CONSTANTS)

    def test_unit_physicality_spot_checks(self):
        assert CONSTANTS["G"].unit.is_equivalent(u.m**3 / (u.kg * u.s**2))
        assert CONSTANTS["M_sun"].unit.is_equivalent(u.kg)
        assert CONSTANTS["au"].unit.is_equivalent(u.m)
        assert CONSTANTS["k_B"].unit.is_equivalent(u.J / u.K)
        assert CONSTANTS["e"].unit == u.dimensionless_unscaled
        assert CONSTANTS["euler_gamma"].unit == u.dimensionless_unscaled
        assert CONSTANTS["sidereal_rotation_rate"].unit.is_equivalent(u.deg / u.d)

    def test_output_kind(self):
        assert ConstantNode().output_kind() == Kind("primitive", "number")


# ---------------------------------------------------------------------------
# VectorNode / RangeNode (controller primitives)
# ---------------------------------------------------------------------------


class TestVectorNode:
    def test_zero_arg_constructible(self):
        VectorNode()  # must not raise

    def test_default_dimensionless(self):
        out = VectorNode().evaluate({})
        assert isinstance(out, Array)
        np.testing.assert_allclose(out.quantity.value, [0.0, 0.0, 0.0])
        assert out.quantity.unit == u.dimensionless_unscaled
        assert out.shape == (3,)

    def test_value_and_unit(self):
        node = VectorNode()
        node.params.set("value", (1.0, 2.0, 3.0))
        node.params.set("unit", "R_sun")
        out = node.evaluate({})
        np.testing.assert_allclose(out.quantity.value, [1.0, 2.0, 3.0])
        assert out.quantity.unit == u.R_sun

    def test_blank_value_raises(self):
        node = VectorNode()
        node.params.set("value", None)
        with pytest.raises(EvaluationError) as info:
            node.evaluate({})
        assert info.value.node_id == node.id

    def test_bad_unit_raises(self):
        node = VectorNode()
        node.params.set("unit", "not-a-unit")
        with pytest.raises(EvaluationError):
            node.evaluate({})

    def test_output_kind(self):
        node = VectorNode()
        assert node.output_kind() == Kind("primitive", "array")
        assert kind_of(node.evaluate({})) == Kind("primitive", "array")

    def test_no_input_ports(self):
        assert VectorNode().inputs == {}


class TestRangeNode:
    def test_zero_arg_constructible(self):
        RangeNode()  # must not raise

    def test_default_dimensionless(self):
        out = RangeNode().evaluate({})
        assert isinstance(out, Array)
        np.testing.assert_allclose(out.quantity.value, [0.0, 1.0])
        assert out.quantity.unit == u.dimensionless_unscaled
        assert out.shape == (2,)

    def test_value_and_unit(self):
        node = RangeNode()
        node.params.set("value", (2.0, 5.0))
        node.params.set("unit", "R_sun")
        out = node.evaluate({})
        np.testing.assert_allclose(out.quantity.value, [2.0, 5.0])
        assert out.quantity.unit == u.R_sun

    def test_blank_value_raises(self):
        node = RangeNode()
        node.params.set("value", None)
        with pytest.raises(EvaluationError) as info:
            node.evaluate({})
        assert info.value.node_id == node.id

    def test_bad_unit_raises(self):
        node = RangeNode()
        node.params.set("unit", "not-a-unit")
        with pytest.raises(EvaluationError):
            node.evaluate({})

    def test_output_kind(self):
        node = RangeNode()
        assert node.output_kind() == Kind("primitive", "array")
        assert kind_of(node.evaluate({})) == Kind("primitive", "array")

    def test_no_input_ports(self):
        assert RangeNode().inputs == {}


# ---------------------------------------------------------------------------
# Integer twins
# ---------------------------------------------------------------------------


class TestIntegerNode:
    def test_default_is_int64_zero(self):
        out = IntegerNode().evaluate({})
        assert isinstance(out, Number)
        assert out.quantity.dtype == np.int64
        assert out.value == 0
        assert out.unit == u.dimensionless_unscaled

    def test_unit_string(self):
        node = IntegerNode()
        node.params.set("value", 7)
        node.params.set("unit", "km")
        out = node.evaluate({})
        assert out.quantity.dtype == np.int64
        assert out.quantity.unit == u.km
        assert out.value == 7

    def test_set_unit(self):
        node = IntegerNode()
        node.params.set("value", 7)
        node.params["value"].set_unit("m")
        node.params.set("unit", "km")  # ignored: value.unit wins
        out = node.evaluate({})
        assert out.quantity.dtype == np.int64
        assert out.quantity.unit == u.m

    def test_value_kind_is_int(self):
        assert IntegerNode().params["value"].kind is ParamKind.INT

    def test_blank_value_raises(self):
        node = IntegerNode()
        node.params.set("value", None)
        with pytest.raises(EvaluationError) as info:
            node.evaluate({})
        assert info.value.node_id == node.id

    def test_output_kind(self):
        node = IntegerNode()
        assert node.output_kind() == Kind("primitive", "number")
        assert kind_of(node.evaluate({})) == Kind("primitive", "number")

    def test_float_number_node_stays_float64(self):
        assert NumberNode().evaluate({}).quantity.dtype == np.float64


class TestIntegerRangeNode:
    def test_default_is_int64_pair(self):
        out = IntegerRangeNode().evaluate({})
        assert isinstance(out, Array)
        assert out.quantity.dtype == np.int64
        np.testing.assert_array_equal(out.quantity.value, [0, 1])
        assert out.shape == (2,)

    def test_unit_string(self):
        node = IntegerRangeNode()
        node.params.set("value", (2, 5))
        node.params.set("unit", "R_sun")
        out = node.evaluate({})
        assert out.quantity.dtype == np.int64
        assert out.quantity.unit == u.R_sun

    def test_value_kind_is_intrange(self):
        assert IntegerRangeNode().params["value"].kind is ParamKind.INTRANGE

    def test_blank_value_raises(self):
        node = IntegerRangeNode()
        node.params.set("value", None)
        with pytest.raises(EvaluationError):
            node.evaluate({})

    def test_output_kind(self):
        node = IntegerRangeNode()
        assert node.output_kind() == Kind("primitive", "array")
        assert kind_of(node.evaluate({})) == Kind("primitive", "array")

    def test_float_range_node_stays_float64(self):
        assert RangeNode().evaluate({}).quantity.dtype == np.float64


class TestIntegerVectorNode:
    def test_default_is_int64_triple(self):
        out = IntegerVectorNode().evaluate({})
        assert isinstance(out, Array)
        assert out.quantity.dtype == np.int64
        np.testing.assert_array_equal(out.quantity.value, [0, 0, 0])
        assert out.shape == (3,)

    def test_component_labels_are_ijk(self):
        param = IntegerVectorNode().params["value"]
        assert param.kind is ParamKind.INTVECTOR
        assert param.component_labels == ("i", "j", "k")
        assert param.length == 3

    def test_unit_string(self):
        node = IntegerVectorNode()
        node.params.set("value", (1, 2, 3))
        node.params.set("unit", "R_sun")
        out = node.evaluate({})
        assert out.quantity.dtype == np.int64
        assert out.quantity.unit == u.R_sun
        np.testing.assert_array_equal(out.quantity.value, [1, 2, 3])

    def test_blank_value_raises(self):
        node = IntegerVectorNode()
        node.params.set("value", None)
        with pytest.raises(EvaluationError):
            node.evaluate({})

    def test_output_kind(self):
        node = IntegerVectorNode()
        assert node.output_kind() == Kind("primitive", "array")
        assert kind_of(node.evaluate({})) == Kind("primitive", "array")

    def test_float_vector_node_stays_float64(self):
        assert VectorNode().evaluate({}).quantity.dtype == np.float64

    def test_drives_a_vector_port(self):
        from _pva.base.param_ports import wired_value_for

        node = IntegerVectorNode()
        node.params.set("value", (1, 2, 3))
        target = Parameter(
            "up", ParamKind.VECTOR, (0.0, 0.0, 0.0), length=3,
            component_labels=("x", "y", "z"),
        )
        assert wired_value_for(target, node.evaluate({})) == (1.0, 2.0, 3.0)


class TestControllerPrimitivesEndToEnd:
    """Range/Vector wired straight into a real drive port, through a
    real :class:`~_pva.base.graph.Graph` pass (parameter
    ports)."""

    def test_range_drives_read_value_r(self):
        from _pva.base import Graph
        from _pva.base.nodes.materializers import ReadNode

        graph = Graph()
        range_node = RangeNode()
        read_node = ReadNode()
        range_id = graph.add_node(range_node)
        read_id = graph.add_node(read_node)
        range_node.params.set("value", (1.5, 3.5))
        range_node.params.set("unit", "R_sun")
        graph.expose_port(read_id, "r")  # catalog-eligible
        graph.connect(range_id, read_id, "r")
        assert not read_node.params["r"].enabled  # shadowed while connected

        result = graph.evaluate([read_id])

        # "reader" is left unconnected -- evaluate() itself fails -- but
        # apply_param_ports runs first, so the wired value still lands.
        assert read_id in result.failed
        assert read_node.params["r"].is_wired
        assert read_node.params["r"].value == (1.5, 3.5)

    def test_vector_drives_camera_focal(self):
        from _pva.base import Graph
        from _pva.base.nodes.leaves import CameraNode

        graph = Graph()
        vector_node = VectorNode()
        camera_node = CameraNode()
        vector_id = graph.add_node(vector_node)
        camera_id = graph.add_node(camera_node)
        vector_node.params.set("value", (0.0, 1.0, 0.0))
        graph.expose_port(camera_id, "focal")  # catalog-eligible
        graph.connect(vector_id, camera_id, "focal")

        result = graph.evaluate([camera_id])

        assert camera_id not in result.failed
        assert camera_node.params["focal"].is_wired
        spec = result.root_payloads[camera_id]
        assert spec.focal == (0.0, 1.0, 0.0)


# ---------------------------------------------------------------------------
# ArrayNode
# ---------------------------------------------------------------------------


def _array_node(constructor: str, **values) -> ArrayNode:
    """The registered per-constructor node instance for ``constructor``
    (the Nodes-menu entry *is* the constructor; no CHOICE any more)."""
    node = NODE_REGISTRY.get(_ARRAY_TYPE_NAMES[constructor]).cls()
    for name, value in values.items():
        node.params.set(name, value)
    return node


class TestArrayNodeManual:
    def test_comma_and_space_separated(self):
        out = _array_node("manual", values="1, 2.5 3,4").evaluate({})
        assert isinstance(out, Array)
        np.testing.assert_allclose(out.quantity.value, [1.0, 2.5, 3.0, 4.0])
        assert out.quantity.unit == u.dimensionless_unscaled

    def test_scientific_notation(self):
        out = _array_node("manual", values="1e3 -2E-2").evaluate({})
        np.testing.assert_allclose(out.quantity.value, [1000.0, -0.02])

    def test_blank_values_raises(self):
        node = _array_node("manual")
        with pytest.raises(EvaluationError) as info:
            node.evaluate({})
        assert info.value.node_id == node.id

    def test_bad_token_raises_with_precise_message(self):
        node = _array_node("manual", values="1, spam, 3")
        with pytest.raises(EvaluationError, match=r"'spam'"):
            node.evaluate({})


class TestArrayNodeConstructors:
    def test_arange_of_ints_stays_int(self):
        out = _array_node("arange", stop=5.0).evaluate({})
        assert np.issubdtype(out.dtype, np.integer)
        np.testing.assert_array_equal(out.quantity.value, [0, 1, 2, 3, 4])

    def test_arange_fractional_is_float(self):
        out = _array_node("arange", start=0.5, stop=2.0, step=0.5).evaluate({})
        assert np.issubdtype(out.dtype, np.floating)
        np.testing.assert_allclose(out.quantity.value, [0.5, 1.0, 1.5])

    def test_arange_requires_stop(self):
        with pytest.raises(EvaluationError, match="stop"):
            _array_node("arange").evaluate({})

    def test_linspace(self):
        out = _array_node("linspace", start=0.0, stop=1.0, num=5).evaluate({})
        np.testing.assert_allclose(out.quantity.value, [0.0, 0.25, 0.5, 0.75, 1.0])

    def test_linspace_num_defaults_to_50(self):
        out = _array_node("linspace", start=0.0, stop=1.0).evaluate({})
        assert out.shape == (50,)

    def test_logspace(self):
        out = _array_node("logspace", start=0.0, stop=2.0, num=3).evaluate({})
        np.testing.assert_allclose(out.quantity.value, [1.0, 10.0, 100.0])

    def test_geomspace(self):
        out = _array_node("geomspace", start=1.0, stop=8.0, num=4).evaluate({})
        np.testing.assert_allclose(out.quantity.value, [1.0, 2.0, 4.0, 8.0])

    def test_geomspace_zero_start_raises(self):
        with pytest.raises(EvaluationError, match="Geomspace"):
            _array_node("geomspace", start=0.0, stop=8.0, num=4).evaluate({})

    def test_zeros_ones_empty(self):
        for constructor in ("zeros", "ones", "empty"):
            out = _array_node(constructor, num=4).evaluate({})
            assert out.shape == (4,)
        np.testing.assert_array_equal(
            _array_node("ones", num=3).evaluate({}).quantity.value,
            [1.0, 1.0, 1.0],
        )

    def test_full(self):
        out = _array_node("full", num=3, fill_value=7.5).evaluate({})
        np.testing.assert_allclose(out.quantity.value, [7.5, 7.5, 7.5])

    def test_full_requires_fill_value(self):
        with pytest.raises(EvaluationError, match="fill_value"):
            _array_node("full", num=3).evaluate({})

    def test_eye_and_identity(self):
        out = _array_node("eye", n=3).evaluate({})
        np.testing.assert_array_equal(out.quantity.value, np.eye(3))
        out = _array_node("identity", n=2).evaluate({})
        assert out.shape == (2, 2)

    def test_eye_requires_positive_n(self):
        with pytest.raises(EvaluationError, match="n >= 1"):
            _array_node("eye", n=0).evaluate({})
        with pytest.raises(EvaluationError, match="'n'"):
            _array_node("eye").evaluate({})

    def test_num_nonpositive_raises(self):
        with pytest.raises(EvaluationError, match="> 0"):
            _array_node("linspace", start=0.0, stop=1.0, num=0).evaluate({})
        with pytest.raises(EvaluationError, match="> 0"):
            _array_node("zeros", num=0).evaluate({})
        with pytest.raises(EvaluationError, match="> 0"):
            _array_node("ones", num=-2).evaluate({})

    def test_num_is_int_kind(self):
        # 'num' is INT: a fractional value is rejected at set-time by
        # base validation, never reaching evaluate() (SCHEMA, "Numeric
        # conventions" -- integer-valued parameters render and store as
        # integers).
        node = _array_node("linspace", start=0.0, stop=1.0)
        with pytest.raises(ValidationError):
            node.params.set("num", 2.5)

    @pytest.mark.parametrize(
        "constructor",
        ["linspace", "logspace", "geomspace", "zeros", "ones", "empty", "full"],
    )
    def test_num_is_int_on_span_and_count_constructors(self, constructor):
        node = _array_node(constructor)
        assert node.params["num"].kind is ParamKind.INT

    def test_irrelevant_params_are_not_even_declared(self):
        # A stronger guarantee than the pre-split "ignored": Zeros
        # simply has no 'values' or 'n' parameter to set.
        node = _array_node("zeros", num=2)
        assert "values" not in node.params
        assert "n" not in node.params
        out = node.evaluate({})
        np.testing.assert_array_equal(out.quantity.value, [0.0, 0.0])


class TestArrayNodeUnits:
    def test_unit_applied(self):
        out = _array_node("manual", values="1 2", unit="km").evaluate({})
        assert out.quantity.unit == u.km
        np.testing.assert_allclose(out.quantity.value, [1.0, 2.0])

    def test_unit_preserves_int_dtype(self):
        out = _array_node("arange", stop=3.0, unit="R_sun").evaluate({})
        assert np.issubdtype(out.dtype, np.integer)
        assert out.quantity.unit == u.R_sun

    def test_blank_unit_is_dimensionless(self):
        out = _array_node("manual", values="1").evaluate({})
        assert out.quantity.unit == u.dimensionless_unscaled

    def test_bad_unit_raises(self):
        node = _array_node("manual", values="1 2", unit="not-a-unit")
        with pytest.raises(EvaluationError) as info:
            node.evaluate({})
        assert info.value.node_id == node.id

    def test_output_kind(self):
        node = ManualArrayNode()
        assert node.output_kind() == Kind("primitive", "array")
        node.params.set("values", "1 2 3")
        assert kind_of(node.evaluate({})) == Kind("primitive", "array")


# ---------------------------------------------------------------------------
# RandomNode
# ---------------------------------------------------------------------------


class TestRandomNode:
    def test_registered_under_array_menu(self):
        spec = NODE_REGISTRY.get("Random")
        assert spec.cls is RandomNode
        assert spec.family == "primitives"
        assert spec.menu_path == ("Primitives", "Array")

    def test_params_present(self):
        node = RandomNode()
        names = [p.name for p in node.params]
        assert names == [
            "unit",
            "num",
            "distribution",
            "low",
            "high",
            "mean",
            "std",
            "seed",
        ]

    def test_visible_params_switches_with_distribution(self):
        node = RandomNode()
        assert node.params["distribution"].value == "uniform"
        visible = node.visible_params()
        assert "low" in visible and "high" in visible
        assert "mean" not in visible and "std" not in visible

        node.params.set("distribution", "normal")
        visible = node.visible_params()
        assert "mean" in visible and "std" in visible
        assert "low" not in visible and "high" not in visible

    def test_seeded_uniform_reproducible_and_in_range(self):
        def _run():
            node = RandomNode()
            node.params.set("num", 20)
            node.params.set("seed", 42)
            node.params.set("low", -1.0)
            node.params.set("high", 3.0)
            return node.evaluate({})

        out1 = _run()
        out2 = _run()
        assert isinstance(out1, Array)
        assert out1.shape == (20,)
        np.testing.assert_array_equal(out1.quantity.value, out2.quantity.value)
        assert np.all(out1.quantity.value >= -1.0)
        assert np.all(out1.quantity.value < 3.0)

    def test_seeded_normal_mean_within_tolerance(self):
        node = RandomNode()
        node.params.set("distribution", "normal")
        node.params.set("num", 10_000)
        node.params.set("seed", 7)
        node.params.set("mean", 5.0)
        node.params.set("std", 2.0)
        out = node.evaluate({})
        assert out.shape == (10_000,)
        assert out.quantity.value.mean() == pytest.approx(5.0, abs=0.2)

    def test_high_le_low_raises(self):
        node = RandomNode()
        node.params.set("num", 5)
        node.params.set("low", 2.0)
        node.params.set("high", 2.0)
        with pytest.raises(EvaluationError, match="high"):
            node.evaluate({})


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


class TestRegistration:
    @pytest.mark.parametrize(
        "type_name, cls, leaf",
        [
            ("Number", NumberNode, "Number"),
            ("Constant", ConstantNode, "Constant"),
            ("Integer", IntegerNode, "Integer"),
            ("Vector", VectorNode, "Vector"),
            ("Integer Vector", IntegerVectorNode, "Integer Vector"),
            ("Range", RangeNode, "Range"),
            ("Integer Range", IntegerRangeNode, "Integer Range"),
            ("Array", ManualArrayNode, "Array"),
        ],
    )
    def test_registered(self, type_name, cls, leaf):
        spec = NODE_REGISTRY.get(type_name)
        assert spec.cls is cls
        assert spec.family == "primitives"
        assert spec.menu_path == ("Primitives", leaf)
        assert cls.type_name == type_name
        assert spec.icon


class TestArrayNodeRegistration:
    """The per-constructor split: every ARRAY_CONSTRUCTORS entry
    has its own registered, zero-arg-constructible type."""

    @pytest.mark.parametrize("constructor", ARRAY_CONSTRUCTORS)
    def test_every_constructor_has_a_registered_type(self, constructor):
        # No more _CONSTRUCTOR classvar / getattr dispatch -- each
        # subclass implements its own _build().
        type_name = _ARRAY_TYPE_NAMES[constructor]
        spec = NODE_REGISTRY.get(type_name)
        assert issubclass(spec.cls, ArrayNode)
        assert spec.cls.type_name == type_name
        assert spec.menu_path == ("Primitives", "Array")
        assert spec.cls._build is not ArrayNode._build

    def test_full_fill_value(self):
        out = _array_node("full", num=3, fill_value=2.5).evaluate({})
        np.testing.assert_allclose(out.quantity.value, [2.5, 2.5, 2.5])
        assert isinstance(NODE_REGISTRY.get("Full").cls(), FullNode)

    def test_eye_n(self):
        out = _array_node("eye", n=4).evaluate({})
        assert out.shape == (4, 4)
        assert isinstance(NODE_REGISTRY.get("Eye").cls(), EyeNode)

    def test_manual_array_values_parsing(self):
        out = _array_node("manual", values="1, 2.5 3,4").evaluate({})
        np.testing.assert_allclose(out.quantity.value, [1.0, 2.5, 3.0, 4.0])
        assert isinstance(NODE_REGISTRY.get("Array").cls(), ManualArrayNode)

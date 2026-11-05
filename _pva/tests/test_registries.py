"""Tests for base/registries.py."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base.engines.abc import Engine
from _pva.base import ValidationError
from _pva.base.nodes.abc import FunctionNode, Kind
from _pva.base import NODE_REGISTRY
from _pva.base.registries import (
    ENGINE_REGISTRY,
    FAMILIES,
    FUNC_REGISTRY,
    FuncSpec,
    NodeSpec,
    angle_to_dimensionless,
    derive_divide,
    derive_multiply,
    derive_power,
    derive_sqrt,
    dimensionless,
    hidden_types,
    preserve,
    reciprocal,
    register_engine,
    register_node,
)

# ---------------------------------------------------------------------------
# Throwaway classes
# ---------------------------------------------------------------------------


def _make_node_class() -> type[FunctionNode]:
    class Throwaway(FunctionNode):
        __slots__ = ()

        def output_kind(self) -> Kind:
            return Kind("dataset")

        def evaluate(self, inputs: dict[str, object]) -> object:
            return None

    return Throwaway


def _make_engine_class() -> type[Engine]:
    class ThrowawayEngine(Engine):
        __slots__ = ()

        def build(self) -> None:
            self._built = True

        def dispose(self) -> None:
            self._built = False

        def call(self, routine_name: str, **kwargs) -> object:
            return None

    return ThrowawayEngine


# ---------------------------------------------------------------------------
# Node registry
# ---------------------------------------------------------------------------


class TestNodeRegistry:
    def test_register_node_sets_type_name_and_registers(self):
        cls = _make_node_class()
        decorated = register_node(
            family="functions",
            icon="mdi.math-log",
            menu_path=("Functions", "Unary Functions"),
            name="LogTest_14",
        )(cls)
        assert decorated is cls
        assert cls.type_name == "LogTest_14"
        spec = NODE_REGISTRY.get("LogTest_14")
        assert spec.cls is cls
        assert spec.family == "functions"
        assert spec.icon == "mdi.math-log"
        assert spec.menu_path == ("Functions", "Unary Functions")

    def test_name_defaults_to_class_name(self):
        cls = _make_node_class()
        register_node(family="functions", icon="mdi.plus", menu_path=("Functions",))(
            cls
        )
        assert cls.type_name == "Throwaway"
        assert NODE_REGISTRY.get("Throwaway").cls is cls

    def test_duplicate_registration_rejected(self):
        register_node(
            family="leaves",
            icon="mdi.eye",
            menu_path=("Leaves",),
            name="PlotTest_14",
        )(_make_node_class())
        with pytest.raises(ValueError):
            register_node(
                family="leaves",
                icon="mdi.eye",
                menu_path=("Leaves",),
                name="PlotTest_14",
            )(_make_node_class())

    def test_unknown_family_rejected(self):
        with pytest.raises(ValidationError):
            register_node(
                family="widgets",
                icon="mdi.plus",
                menu_path=("X",),
                name="BadFamily_14",
            )(_make_node_class())

    def test_non_node_class_rejected(self):
        with pytest.raises(ValidationError):
            register_node(
                family="functions",
                icon="mdi.plus",
                menu_path=("X",),
                name="NotANode_14",
            )(object)  # type: ignore[arg-type]

    def test_families(self):
        assert FAMILIES == (
            "primitives",
            "datasets",
            "generators",
            "materializers",
            "functions",
            "leaves",
            "plotter",
        )

    def test_animator_types_absent_from_registry(self):
        # "Range" is now a real registered type (parameter
        # ports, Primitives > Range) -- "Sequence" remains an
        # unregistered placeholder for a never-built Animator feature.
        assert "Sequence" not in NODE_REGISTRY

    def test_shapes_menu_group_count(self):
        # Datasets > Shapes (SCHEMA): ten pyvista primitives plus the
        # Thomson Sphere, Curtain and Grid Lines, all sharing one menu_path so they group under
        # one submenu (the single-entry flattening gotcha).
        names = [
            name
            for name in NODE_REGISTRY
            if NODE_REGISTRY.get(name).menu_path[:2] == ("Datasets", "Shapes")
        ]
        assert sorted(names) == [
            "Arrow",
            "Circle",
            "Cone",
            "Cube",
            "Curtain",
            "Cylinder",
            "Disc",
            "Grid Lines",
            "Line",
            "Plane",
            "Rectangle",
            "Sphere",
            "Thomson Sphere",
        ]
        for name in names:
            assert NODE_REGISTRY.get(name).family == "datasets"

    def test_fields_menu_group_count(self):
        # Datasets > Fields (SCHEMA): the two analytic field generators
        # share one menu_path so they group under one submenu.
        names = [
            name
            for name in NODE_REGISTRY
            if NODE_REGISTRY.get(name).menu_path[:2] == ("Datasets", "Fields")
        ]
        assert sorted(names) == ["Poloidal Field", "Toroidal Field"]
        for name in names:
            assert NODE_REGISTRY.get(name).family == "datasets"

    def test_point_generation_menu_group_count(self):
        # Datasets > Point Generation (SCHEMA): Fibonacci Sphere,
        # Cartesian Grid, and Spherical Wedge share one menu_path so
        # they group under one submenu, moved from Functions alongside
        # Fields.
        names = [
            name
            for name in NODE_REGISTRY
            if NODE_REGISTRY.get(name).menu_path[:2] == ("Datasets", "Point Generation")
        ]
        assert sorted(names) == [
            "Cartesian Grid",
            "Fibonacci Sphere",
            "Spherical Wedge",
        ]
        for name in names:
            assert NODE_REGISTRY.get(name).family == "datasets"

    def test_feature_defaults_to_none(self):
        spec = NodeSpec(_make_node_class(), "functions", "mdi.plus", ["A"])
        assert spec.feature is None

    def test_register_node_passes_the_feature_through(self, monkeypatch):
        from _pva.base import registries
        from _pva.utils.registry import Registry

        scratch = Registry("scratch")
        monkeypatch.setattr(registries, "NODE_REGISTRY", scratch)
        cls = _make_node_class()
        register_node(
            family="functions",
            icon="mdi.plus",
            menu_path=("Gated",),
            name="GatedTest_feature",
            feature="sonification",
        )(cls)
        assert scratch.get("GatedTest_feature").feature == "sonification"

    def test_only_the_sonification_types_are_gated(self):
        gated = {n for n, s in NODE_REGISTRY.items() if s.feature is not None}
        assert gated == {
            "Pitch Map", "Level Map", "Harmonize", "Voices", "Audify",
            "Oscillator", "Notes", "Mix", "Fade", "Stereo", "Speaker",
            "Audio Exporter",
        }
        assert {NODE_REGISTRY.get(n).feature for n in gated} == {"sonification"}

    def test_nodespec_frozen_and_menu_path_tuple(self):
        spec = NodeSpec(_make_node_class(), "functions", "mdi.plus", ["A", "B"])
        assert spec.menu_path == ("A", "B")
        with pytest.raises(AttributeError):
            spec.icon = "mdi.minus"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Function registry
# ---------------------------------------------------------------------------


class TestFuncRegistry:
    def test_throwaway_spec_registration(self):
        spec = FuncSpec(
            name="add_test_14",
            func=np.add,
            arity=2,
            unit_policy=preserve,
        )
        FUNC_REGISTRY.register("add_test_14", spec)
        assert FUNC_REGISTRY.get("add_test_14") is spec
        assert spec.nan_variant is None

    def test_nan_variant(self):
        spec = FuncSpec(
            name="sum_test_14",
            func=np.sum,
            arity=1,
            unit_policy=preserve,
            nan_variant=np.nansum,
        )
        assert spec.nan_variant is np.nansum

    def test_arity_must_be_1_or_2(self):
        with pytest.raises(ValidationError):
            FuncSpec("bad", np.add, 3, preserve)
        with pytest.raises(ValidationError):
            FuncSpec("bad", np.add, 0, preserve)

    def test_callables_validated(self):
        with pytest.raises(ValidationError):
            FuncSpec("bad", "np.add", 2, preserve)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            FuncSpec("bad", np.add, 2, "preserve")  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            FuncSpec("bad", np.add, 2, preserve, nan_variant="nan")  # type: ignore[arg-type]

    def test_frozen(self):
        spec = FuncSpec("frozen_test_14", np.log, 1, dimensionless)
        with pytest.raises(AttributeError):
            spec.arity = 2  # type: ignore[misc]

    def test_duplicate_rejected(self):
        spec = FuncSpec("dup_test_14", np.abs, 1, preserve)
        FUNC_REGISTRY.register("dup_test_14", spec)
        with pytest.raises(ValueError):
            FUNC_REGISTRY.register("dup_test_14", spec)


# ---------------------------------------------------------------------------
# Unit policies
# ---------------------------------------------------------------------------


class TestUnitPolicies:
    def test_preserve(self):
        assert preserve((u.m, u.s)) == u.m
        assert preserve((u.G,)) == u.G

    def test_dimensionless(self):
        assert dimensionless((u.m,)) == u.dimensionless_unscaled

    def test_angle_to_dimensionless(self):
        assert angle_to_dimensionless((u.deg,)) == u.dimensionless_unscaled
        assert angle_to_dimensionless((u.rad,)) == u.dimensionless_unscaled

    def test_derive_multiply(self):
        assert derive_multiply((u.m, u.s)) == u.m * u.s

    def test_derive_divide(self):
        assert derive_divide((u.m, u.s)) == u.m / u.s
        assert derive_divide((u.km, u.km)) == u.dimensionless_unscaled

    def test_derive_power(self):
        assert derive_power((u.m, 2)) == u.m**2
        assert derive_power((u.m, -1)) == 1 / u.m

    def test_derive_sqrt(self):
        assert derive_sqrt((u.m**2,)) == u.m
        assert derive_sqrt((u.m,)) == u.m**0.5

    def test_reciprocal(self):
        assert reciprocal((u.s,)) == 1 / u.s

    def test_string_units_accepted(self):
        # Policies resolve unit-likes, so plain strings work too.
        assert derive_multiply(("m", "s")) == u.m * u.s
        assert preserve(("G",)) == u.G


# ---------------------------------------------------------------------------
# Engine registry
# ---------------------------------------------------------------------------


class TestEngineRegistry:
    def test_register_engine_decorator(self):
        cls = _make_engine_class()
        decorated = register_engine("throwaway_engine_14")(cls)
        assert decorated is cls
        assert ENGINE_REGISTRY.get("throwaway_engine_14") is cls

    def test_name_defaults_to_class_name(self):
        cls = _make_engine_class()
        register_engine()(cls)
        assert ENGINE_REGISTRY.get("ThrowawayEngine") is cls

    def test_non_engine_rejected(self):
        with pytest.raises(ValidationError):
            register_engine("not_an_engine_14")(object)  # type: ignore[arg-type]

    def test_duplicate_rejected(self):
        register_engine("dup_engine_14")(_make_engine_class())
        with pytest.raises(ValueError):
            register_engine("dup_engine_14")(_make_engine_class())


class TestHiddenTypes:
    def test_default_hides_gated_type(self):
        assert hidden_types(["Read", "Speaker"]) == ("Speaker",)

    def test_feature_on_hides_nothing(self, sonification):
        assert hidden_types(["Read", "Speaker"]) == ()

    def test_unknown_names_ignored(self):
        assert hidden_types(["No Such Type 14", "Read"]) == ()

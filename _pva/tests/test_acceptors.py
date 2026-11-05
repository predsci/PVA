"""Tests for base/acceptors.py (Qt-free)."""

from __future__ import annotations

import numpy as np
from astropy import units as u

from _pva.base.acceptors import (
    FLAT_CAP,
    acceptors_for,
    input_port_table,
    source_kinds,
    split_for_menu,
)
from _pva.base.features import (
    SONIFICATION,
    SONIFICATION_ENV,
    feature_enabled,
    reset_feature_cache,
)
from _pva.base.nodes import constructors, functions, generators, materializers  # noqa: F401
from _pva.base.nodes.abc import Kind
from _pva.base.nodes.constructors import GridScalarNode
from _pva.base.primitives import Array
from _pva.base.registries import NODE_REGISTRY


_SONIFICATION_TYPES = {
    name for name, spec in NODE_REGISTRY.items() if spec.feature == SONIFICATION
}


class TestInputPortTable:
    def test_table_excludes_snapshot_and_holders(self):
        table = input_port_table(NODE_REGISTRY)
        assert "Snapshot" not in table
        for holder in ("Pick Point", "Pick Mesh", "Track Camera"):
            assert holder not in table

    def test_table_covers_every_addable_type(self):
        table = input_port_table(NODE_REGISTRY)
        from _pva.base.nodes.holders import EventHolderNode

        expected = {
            name
            for name, spec in NODE_REGISTRY.items()
            if spec.menu_path
            and feature_enabled(spec.feature)
            and not issubclass(spec.cls, EventHolderNode)
        }
        assert set(table) == expected

    def test_table_omits_sonification_by_default(self):
        table = input_port_table(NODE_REGISTRY)
        assert not set(table) & _SONIFICATION_TYPES

    def test_table_has_sonification_with_the_feature(self, sonification):
        table = input_port_table(NODE_REGISTRY)
        assert _SONIFICATION_TYPES <= set(table)

    def test_cache_distinguishes_the_two_states(self, monkeypatch):
        off = input_port_table(NODE_REGISTRY)
        monkeypatch.setenv(SONIFICATION_ENV, "1")
        reset_feature_cache()
        on = input_port_table(NODE_REGISTRY)
        assert on is not off
        assert set(on) - set(off) == _SONIFICATION_TYPES
        reset_feature_cache()
        monkeypatch.delenv(SONIFICATION_ENV)
        assert input_port_table(NODE_REGISTRY) is off


class TestAcceptorsFor:
    def test_grid_dataset_matches_extract_on_x(self):
        matches = acceptors_for((Kind("dataset", "grid"),), NODE_REGISTRY)
        names = dict(matches)
        assert "Extract" in names
        assert names["Extract"] == "x"

    def test_first_declared_port_wins(self):
        matches = acceptors_for((Kind("dataset", "grid"),), NODE_REGISTRY)
        names_seen = [name for name, _ in matches]
        assert names_seen.count("Add") == 1
        assert dict(matches)["Add"] == "a"

    def test_generator_kind_only_generators_and_materializers(self):
        matches = acceptors_for((Kind("generator", "reader"),), NODE_REGISTRY)
        names = dict(matches)
        assert "Tracer" in names
        assert "Read" in names
        assert "Extract" not in names

    def test_render_kind_only_plotters(self):
        matches = acceptors_for((Kind("render", "actor"),), NODE_REGISTRY)
        names = dict(matches)
        assert names  # at least one Plotter type
        for type_name in names:
            spec = NODE_REGISTRY.get(type_name)
            from _pva.base.nodes.plotter import PlotterNode

            assert issubclass(spec.cls, PlotterNode)

    def test_primitive_array_excludes_dataset_only_ports(self):
        matches = acceptors_for((Kind("primitive", "array"),), NODE_REGISTRY)
        names = dict(matches)
        assert "Extract" not in names

    def test_empty_kinds_yield_nothing(self):
        assert acceptors_for((), NODE_REGISTRY) == []


class TestSourceKinds:
    def test_source_kinds_prefers_cached_payload(self):
        node = GridScalarNode()
        assert node.output_kind() == Kind("dataset", "grid")
        cached = Array(u.Quantity(np.array([1.0, 2.0]), u.G))
        node.store_cache(cached)
        assert source_kinds(node) == (Kind("primitive", "array"),)

    def test_source_kinds_leaf_is_empty(self):
        class _Leaf:
            def output_kind(self):
                return None

        assert source_kinds(_Leaf()) == ()

    def test_source_kinds_falls_back_to_output_kinds_without_cache(self):
        node = GridScalarNode()
        assert not node.has_cache
        assert source_kinds(node) == node.output_kinds()


class TestSplitForMenu:
    def test_split_priority_order_then_registry_order(self):
        matches = [
            ("Zeta", "x"),
            ("Read", "reader"),
            ("Alpha", "x"),
            ("Plot", "in"),
        ]
        flat, rest = split_for_menu(matches, cap=10)
        flat_names = [n for n, _ in flat]
        assert flat_names[:2] == ["Plot", "Read"]  # PRIORITY order first
        flat_set = {n for n, _ in flat}
        rest_set = {n for n, _ in rest}
        assert flat_set | rest_set == {"Zeta", "Read", "Alpha", "Plot"}
        assert not (flat_set & rest_set)

    def test_split_under_cap_has_empty_rest(self):
        matches = [("Read", "reader"), ("Plot", "in")]
        flat, rest = split_for_menu(matches, cap=FLAT_CAP)
        assert rest == []
        assert len(flat) == 2

    def test_split_caps_flat_section(self):
        matches = [(f"Type{i}", "x") for i in range(15)]
        flat, rest = split_for_menu(matches, cap=5)
        assert len(flat) == 5
        assert len(rest) == 10
        assert not ({n for n, _ in flat} & {n for n, _ in rest})


class TestAdaptation:
    def test_grid_source_with_component_is_an_array(self):
        node = GridScalarNode()
        assert source_kinds(node, component="values") == (Kind("primitive", "array"),)

    def test_array_source_component_kind_is_unchanged(self):
        node = GridScalarNode()
        assert source_kinds(node) != (Kind("primitive", "array"),)

    def test_array_reaches_a_number_only_port(self):
        from _pva.base.acceptors import _first_accepting_port

        array = Kind("primitive", "array")
        ports = (("n", (Kind("primitive", "number"),)),)
        assert _first_accepting_port(ports, (array,)) == ("n", array)

    def test_time_reaches_no_array_port(self):
        from _pva.base.acceptors import _first_accepting_port

        ports = (("a", (Kind("primitive", "array"),)),)
        assert _first_accepting_port(ports, (Kind("primitive", "time"),)) is None

    def test_array_kind_still_lists_registered_acceptors(self):
        matches = acceptors_for((Kind("primitive", "array"),), NODE_REGISTRY)
        assert matches

"""Tests for base/nodes/abc.py and base/engines/abc.py."""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import FieldLines, GridDataset, StackDataset
from _pva.base.engines.abc import Engine
from _pva.base import EvaluationError, ValidationError
from _pva.base.nodes.abc import (
    ConstructorNode,
    EventPort,
    FunctionNode,
    GeneratorNode,
    Kind,
    LeafNode,
    MaterializerNode,
    Node,
    NodeState,
    Port,
    PrimitiveNode,
    kind_of,
)
from _pva.base.nodes.snapshot import SnapshotNode
from _pva.base.params import ParamKind, Parameter, ParameterSet
from _pva.base import Array, FileRef, Number
from _pva.tests.helpers import CountingStubEngine as StubEngine


# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------


class Source(PrimitiveNode):
    __slots__ = ()

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return Number(1.0 * u.G)


class Unary(FunctionNode):
    """A one-port, one-param function stub."""

    __slots__ = ()

    def declare_ports(self):
        return (Port("x", (Kind("dataset"), Kind("primitive", "array"))),)

    def declare_params(self) -> ParameterSet:
        return ParameterSet([Parameter("factor", ParamKind.FLOAT, 1.0)])

    def output_kind(self) -> Kind:
        return Kind("dataset")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return inputs["x"]


class DuplicatePorts(FunctionNode):
    __slots__ = ()

    def declare_ports(self):
        return (
            Port("x", (Kind("dataset"),)),
            Port("x", (Kind("dataset"),)),
        )

    def output_kind(self) -> Kind:
        return Kind("dataset")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return None


class BadPrimitive(PrimitiveNode):
    """A primitive that (illegally) declares an input port."""

    __slots__ = ()

    def declare_ports(self):
        return (Port("x", (Kind("dataset"),)),)

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return None


# ---------------------------------------------------------------------------
# Parameter ports
# ---------------------------------------------------------------------------


class ManyParams(FunctionNode):
    """A stub node with one declared parameter per portable
    ``ParamKind`` (INT/FLOAT/RANGE/INTRANGE/VECTOR), one non-portable
    STR, and one explicit ``port=False`` opt-out."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            [
                Parameter("i", ParamKind.INT, 1),
                Parameter("f", ParamKind.FLOAT, 1.0),
                Parameter("rng", ParamKind.RANGE, (0.0, 1.0)),
                Parameter("ir", ParamKind.INTRANGE, (0, 1)),
                Parameter(
                    "vec",
                    ParamKind.VECTOR,
                    (0.0, 0.0, 0.0),
                    length=3,
                    component_labels=("x", "y", "z"),
                ),
                Parameter("label", ParamKind.STR, ""),
                Parameter("opt_out", ParamKind.FLOAT, 1.0, port=False),
            ]
        )

    def output_kind(self) -> Kind:
        return Kind("dataset")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return inputs.get("x")


class ShadowedVector(FunctionNode):
    """A VECTOR param already shadowed by a same-named explicit port
    (the Shapes ``center`` idiom) -- gets no auto drive port."""

    __slots__ = ()

    def declare_ports(self):
        return (
            Port(
                "vec",
                (Kind("primitive", "array"),),
                optional=True,
                shadows=("vec",),
            ),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            [
                Parameter(
                    "vec",
                    ParamKind.VECTOR,
                    (0.0, 0.0, 0.0),
                    length=3,
                    component_labels=("x", "y", "z"),
                ),
            ]
        )

    def output_kind(self) -> Kind:
        return Kind("dataset")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return None


class CollidingParam(FunctionNode):
    """An explicit port that shares a numeric param's name but does
    *not* shadow it -- an unresolved collision."""

    __slots__ = ()

    def declare_ports(self):
        return (Port("n", (Kind("dataset"),)),)

    def declare_params(self) -> ParameterSet:
        return ParameterSet([Parameter("n", ParamKind.INT, 1)])

    def output_kind(self) -> Kind:
        return Kind("dataset")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return None


class NumericPrimitive(PrimitiveNode):
    """A PrimitiveNode with a numeric (portable-kind) param --
    ``auto_param_ports=False`` must keep it port-free."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet([Parameter("value", ParamKind.FLOAT, 1.0)])

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return Number(self.params["value"].value * u.dimensionless_unscaled)


class StubGen(GeneratorNode):
    __slots__ = ("created",)

    def __init__(self, title: str | None = None) -> None:
        self.created: list[StubEngine] = []
        super().__init__(title)

    def build_engine(self) -> StubEngine:
        engine = StubEngine()
        self.created.append(engine)
        return engine

    def output_kind(self) -> Kind:
        return Kind("generator", "reader")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return self.engine


class StubMat(MaterializerNode):
    """A one-generator-port materializer running one engine call."""

    __slots__ = ()

    def declare_ports(self):
        return (Port("gen", (Kind("generator", "reader"),)),)

    def output_kind(self) -> Kind:
        return Kind("dataset", "grid")

    def evaluate(self, inputs: dict[str, object]) -> object:
        engine = self.require_engine(inputs, "gen", StubEngine)
        return engine.call("slice", **self.params.forwarded())


class StubLeaf(LeafNode):
    __slots__ = ()

    def declare_ports(self):
        return (Port("in", (Kind("dataset"),)),)

    def evaluate(self, inputs: dict[str, object]) -> None:
        return None


# ---------------------------------------------------------------------------
# Kind
# ---------------------------------------------------------------------------


class TestKind:
    def test_bad_currency_rejected(self):
        with pytest.raises(ValidationError):
            Kind("scalar")

    def test_bad_subtype_rejected(self):
        with pytest.raises(ValidationError):
            Kind("dataset", 3)  # type: ignore[arg-type]

    def test_matches_same_currency_and_subtype(self):
        assert Kind("dataset", "grid").matches(Kind("dataset", "grid"))

    def test_matches_currency_mismatch(self):
        assert not Kind("dataset", "grid").matches(Kind("primitive", "grid"))

    def test_matches_subtype_mismatch(self):
        assert not Kind("dataset", "grid").matches(Kind("dataset", "stack"))

    def test_accepted_none_subtype_admits_any(self):
        accepted = Kind("primitive")
        assert accepted.matches(Kind("primitive", "file"))
        assert accepted.matches(Kind("primitive", "array"))
        assert accepted.matches(Kind("primitive"))

    def test_refinement_is_directional(self):
        # A subtyped accepted kind does not admit an unsubtyped payload.
        assert not Kind("dataset", "grid").matches(Kind("dataset"))
        assert Kind("dataset").matches(Kind("dataset", "grid"))

    def test_str(self):
        assert str(Kind("primitive", "file")) == "primitive(file)"
        assert str(Kind("generator")) == "generator"

    def test_frozen_and_hashable(self):
        kind = Kind("dataset", "grid")
        with pytest.raises(AttributeError):
            kind.subtype = "stack"  # type: ignore[misc]
        assert kind in {Kind("dataset", "grid")}


class TestKindOf:
    def test_fileref_is_not_a_payload(self):
        # A FileRef is
        # the Reader engines' internal path identity only -- it never
        # flows on a wire, so kind_of raises for it now (the former
        # primitive(file) currency no longer exists).
        with pytest.raises(ValidationError):
            kind_of(FileRef("/tmp/a.h5"))

    def test_number(self):
        assert kind_of(Number(3.0 * u.km)) == Kind("primitive", "number")

    def test_array(self):
        arr = Array(np.arange(3.0) * u.G)
        assert kind_of(arr) == Kind("primitive", "array")

    def test_boolean_array_is_just_an_array(self):
        # No separate mask kind: a boolean-dtype Array is primitive(array).
        boolean = Array(np.array([True, False]))
        assert kind_of(boolean) == Kind("primitive", "array")

    def test_grid(self):
        grid = _grid()
        assert kind_of(grid) == Kind("dataset", "grid")

    def test_boolean_grid_is_just_a_grid(self):
        # No separate mask kind: a boolean-dtype grid is dataset(grid).
        grid = _grid(np.ones((2, 2, 2), dtype=bool))
        assert kind_of(grid) == Kind("dataset", "grid")

    def test_stack(self):
        pts = np.arange(4.0) * u.R_sun
        stack = StackDataset(pts, np.zeros(4) * u.rad, np.zeros(4) * u.rad)
        assert kind_of(stack) == Kind("dataset", "stack")

    def test_fieldlines(self):
        lines = FieldLines(
            np.ones((2, 3)) * u.R_sun,
            np.zeros((2, 3)) * u.rad,
            np.zeros((2, 3)) * u.rad,
        )
        assert kind_of(lines) == Kind("dataset", "stack")

    def test_engine_handle(self):
        assert kind_of(StubEngine()) == Kind("generator", "reader")

    def test_unknown_payload(self):
        with pytest.raises(ValidationError):
            kind_of(object())

    def test_render_spec_is_render_actor(self):
        from _pva.base.nodes.leaves import RenderSpec

        spec = RenderSpec(node_id=0, call="add_points", data=None)
        assert kind_of(spec) == Kind("render", "actor")

    def test_camera_spec_is_render_camera(self):
        from _pva.base.nodes.leaves import CameraSpec

        spec = CameraSpec(
            node_id=0,
            position=None,
            focal=None,
            active=False,
        )
        assert kind_of(spec) == Kind("render", "camera")


def _grid(values: np.ndarray | None = None) -> GridDataset:
    if values is None:
        values = np.ones((2, 2, 2))
    return GridDataset(
        np.array([1.0, 2.0]) * u.R_sun,
        np.array([0.0, 1.0]) * u.rad,
        np.array([0.0, 1.0]) * u.rad,
        {"br": values * u.dimensionless_unscaled if values.dtype != bool else values},
    )


# ---------------------------------------------------------------------------
# Port
# ---------------------------------------------------------------------------


class TestPort:
    def test_defaults(self):
        port = Port("x", (Kind("dataset"),))
        assert port.optional is False
        assert port.component is None

    def test_empty_accepted_rejected(self):
        with pytest.raises(ValidationError):
            Port("x", ())

    def test_accepts_over_the_accepted_set(self):
        port = Port("x", (Kind("dataset", "grid"), Kind("primitive", "array")))
        assert port.accepts(Kind("dataset", "grid"))
        assert port.accepts(Kind("primitive", "array"))
        assert not port.accepts(Kind("dataset", "stack"))
        assert not port.accepts(Kind("generator", "reader"))

    def test_component_is_mutable_state(self):
        port = Port("a", (Kind("dataset"),))
        port.component = "scale_r"
        assert port.component == "scale_r"

    def test_shadows_default_empty(self):
        assert Port("x", (Kind("dataset"),)).shadows == ()

    def test_shadows_tuplified(self):
        port = Port(
            "lps",
            (Kind("primitive", "array"),),
            optional=True,
            shadows=["n", "r"],
        )
        assert port.shadows == ("n", "r")

    def test_multi_defaults_false(self):
        assert Port("x", (Kind("dataset"),)).multi is False

    def test_multi_settable(self):
        port = Port("scene", (Kind("render"),), multi=True)
        assert port.multi is True

    def test_doc_defaults_blank(self):
        assert Port("x", (Kind("dataset"),)).doc == ""

    def test_doc_settable(self):
        port = Port("x", (Kind("dataset"),), doc="The dataset to render")
        assert port.doc == "The dataset to render"

    def test_drives_defaults_none(self):
        assert Port("x", (Kind("dataset"),)).drives is None

    def test_drives_implies_optional(self):
        port = Port("r", (Kind("primitive", "number"),), drives="r")
        assert port.optional is True

    def test_drives_defaults_shadows_to_itself(self):
        port = Port("r", (Kind("primitive", "number"),), drives="r")
        assert port.shadows == ("r",)

    def test_drives_must_be_a_member_of_explicit_shadows(self):
        with pytest.raises(ValidationError):
            Port(
                "r",
                (Kind("primitive", "number"),),
                drives="r",
                shadows=("other",),
            )

    def test_drives_with_explicit_shadows_containing_it_ok(self):
        port = Port(
            "r",
            (Kind("primitive", "number"),),
            drives="r",
            shadows=("r", "extra"),
        )
        assert port.shadows == ("r", "extra")

    def test_drives_rejects_multi(self):
        with pytest.raises(ValidationError):
            Port(
                "r",
                (Kind("primitive", "number"),),
                drives="r",
                multi=True,
            )


# ---------------------------------------------------------------------------
# Node basics
# ---------------------------------------------------------------------------


class TestNodeIdentity:
    def test_ids_unique_and_monotonic(self):
        nodes = [Source() for _ in range(5)]
        ids = [node.id for node in nodes]
        assert len(set(ids)) == 5
        assert ids == sorted(ids)

    def test_id_immutable(self):
        node = Source()
        with pytest.raises(AttributeError):
            node.id = 99  # type: ignore[misc]

    def test_advance_ids(self):
        node = Source()
        target = node.id + 100
        Node.advance_ids(target)
        successor = Source()
        assert successor.id == target + 1

    def test_advance_ids_backwards_is_noop(self):
        node = Source()
        Node.advance_ids(0)
        successor = Source()
        assert successor.id == node.id + 1

    def test_title_defaults_to_type_name(self):
        assert Source.type_name == "Source"
        assert Source().title == "Source"

    def test_explicit_title(self):
        assert Source(title="Br source").title == "Br source"

    def test_title_follows_overridden_type_name(self):
        class Renamed(Source):
            __slots__ = ()
            type_name = "Fancy"

        assert Renamed().title == "Fancy"


class TestNodePorts:
    def test_inputs_built_from_declare_ports(self):
        # "factor" (a FLOAT param) is catalog-eligible but starts
        # unexposed (SCHEMA § parameter ports) -- only the
        # fixed "x" port is in ``inputs`` at construction.
        node = Unary()
        assert set(node.inputs) == {"x"}
        assert node.inputs["x"].accepts(Kind("dataset", "grid"))
        assert set(node.port_catalog()) == {"factor"}

    def test_no_ports_by_default(self):
        assert Source().inputs == {}
        assert dict(Source().port_catalog()) == {}

    def test_duplicate_port_names_rejected(self):
        with pytest.raises(ValidationError):
            DuplicatePorts()

    def test_primitive_nodes_declare_no_inputs(self):
        with pytest.raises(ValidationError):
            BadPrimitive()

    def test_multi_catalog_candidate_rejected(self):
        # A hand-declared optional+shadows port cannot also be `multi`
        # (SCHEMA § parameter ports): shadow semantics assume
        # a single connection, and a multi port's per-edge `components`
        # bookkeeping has no meaning for a catalog entry.
        class _MultiShadow(FunctionNode):
            __slots__ = ()

            def declare_ports(self):
                return (
                    Port(
                        "x",
                        (Kind("primitive", "array"),),
                        optional=True,
                        shadows=("x",),
                        multi=True,
                    ),
                )

            def declare_params(self) -> ParameterSet:
                return ParameterSet([Parameter("x", ParamKind.FLOAT, 1.0)])

            def output_kind(self) -> Kind:
                return Kind("primitive", "number")

            def evaluate(self, inputs: dict[str, object]) -> None:
                return None

        with pytest.raises(ValidationError, match="cannot be both multi"):
            _MultiShadow()


class TestParamPorts:
    """``Node._param_ports`` / catalog / exposure (SCHEMA § parameter
    ports)."""

    def test_five_drive_ports_one_per_portable_kind(self):
        node = ManyParams()
        assert set(node.port_catalog()) == {"i", "f", "rng", "ir", "vec"}
        assert node.inputs == {}  # none exposed yet

    def test_drive_ports_are_optional_shadowing_and_documented(self):
        node = ManyParams()
        catalog = node.port_catalog()
        for name in ("i", "f", "rng", "ir", "vec"):
            port = catalog[name]
            assert port.optional is True
            assert port.shadows == (name,)
            assert port.drives == name
            assert port.doc  # non-blank (test_port_docs.py's own rule)

    def test_drive_port_kinds(self):
        catalog = ManyParams().port_catalog()
        assert catalog["i"].accepted == (Kind("primitive", "number"),)
        assert catalog["f"].accepted == (Kind("primitive", "number"),)
        assert catalog["rng"].accepted == (Kind("primitive", "array"),)
        assert catalog["ir"].accepted == (Kind("primitive", "array"),)
        assert catalog["vec"].accepted == (Kind("primitive", "array"),)

    def test_exposing_a_drive_port_appends_after_fixed_ports(self):
        node = Unary()
        assert node.expose_port("factor") is True
        assert list(node.inputs) == ["x", "factor"]
        # Idempotent: exposing again is a no-op, order unchanged.
        assert node.expose_port("factor") is False
        assert list(node.inputs) == ["x", "factor"]

    def test_str_param_gets_no_port(self):
        assert "label" not in ManyParams().port_catalog()

    def test_port_false_opt_out(self):
        assert "opt_out" not in ManyParams().port_catalog()

    def test_explicit_shadow_suppresses_auto_port(self):
        node = ShadowedVector()
        # Only the hand-declared "vec" port is catalog-eligible; no
        # second, auto-generated drive port under the same name.
        assert set(node.port_catalog()) == {"vec"}
        assert node.port_catalog()["vec"].drives is None
        assert node.inputs == {}  # unexposed by default

    def test_non_shadowed_collision_raises(self):
        with pytest.raises(ValidationError):
            CollidingParam()

    def test_primitive_node_with_numeric_params_constructs(self):
        node = NumericPrimitive()  # must not raise
        assert node.inputs == {}
        assert dict(node.port_catalog()) == {}


class TestPortExposure:
    """``Node.expose_port`` / ``unexpose_port`` / ``is_exposed`` /
    ``exposed_ports`` (SCHEMA § parameter ports)."""

    def test_unknown_port_raises(self):
        node = ManyParams()
        with pytest.raises(ValidationError):
            node.expose_port("nope")
        with pytest.raises(ValidationError):
            node.unexpose_port("nope")

    def test_unexpose_reenables_shadow_and_clears_wired(self):
        # Exposing alone never shadows (only an actual connect does,
        # via Graph.connect's params.disable) -- unexpose_port's own
        # params.enable() call is a harmless no-op here; the wired
        # value clear is the behavior under test.
        node = ManyParams()
        node.expose_port("f")
        node.params["f"].set_wired(9.0)
        assert node.params["f"].is_wired
        # A live component selection (the Plotter scene's multi-port
        # idiom applied to an ordinary catalog port too) must reset to
        # its unconnected defaults on unexpose, same as shadow/wired.
        port_obj = node.port_catalog()["f"]
        port_obj.component = "br"
        port_obj.components = ("br", "bt")
        assert node.unexpose_port("f") is True
        assert "f" not in node.inputs
        assert node.params["f"].enabled is True
        assert not node.params["f"].is_wired
        assert port_obj.component is None
        assert port_obj.components == ()

    def test_unexpose_idempotent(self):
        node = ManyParams()
        assert node.unexpose_port("f") is False

    def test_exposed_ports_reflects_catalog_order(self):
        node = ManyParams()
        node.expose_port("vec")
        node.expose_port("i")
        # Catalog declaration order, not exposure call order.
        assert node.exposed_ports == ("i", "vec")
        assert node.is_exposed("i") is True
        assert node.is_exposed("f") is False
        assert node.is_exposed("nope") is False

    def test_port_groups_order_exposed_flips_and_blank_label_humanised(self):
        node = ManyParams()
        # Catalog declaration order (ManyParams.declare_params' own
        # order), not exposure order -- matches port_catalog().
        assert [g.port for g in node.port_groups()] == ["i", "f", "rng", "ir", "vec"]

        by_port = {g.port: g for g in node.port_groups()}
        assert by_port["f"].exposed is False
        assert by_port["f"].label == "F"  # blank Port.label -> humanized name
        assert by_port["f"].params == ("f",)

        node.expose_port("f")
        assert {g.port: g.exposed for g in node.port_groups()}["f"] is True

        node.unexpose_port("f")
        assert {g.port: g.exposed for g in node.port_groups()}["f"] is False

    def test_port_groups_declared_label_and_params_narrowed_to_declared(self):
        class _LabeledGroupStub(FunctionNode):
            __slots__ = ()

            def declare_ports(self):
                return (
                    Port(
                        "grp",
                        (Kind("primitive", "array"),),
                        optional=True,
                        shadows=("a", "ghost"),  # "ghost" is never declared
                        label="Custom Label",
                    ),
                )

            def declare_params(self) -> ParameterSet:
                return ParameterSet([Parameter("a", ParamKind.FLOAT, 1.0)])

            def output_kind(self) -> Kind:
                return Kind("primitive", "number")

            def evaluate(self, inputs: dict[str, object]) -> None:
                return None

        node = _LabeledGroupStub()
        (group,) = node.port_groups()
        assert group.label == "Custom Label"  # a declared Port.label wins
        assert group.params == ("a",)  # narrowed to declared names only


class _QuietStub(FunctionNode):
    """A required port plus a quiet optional one, a hand-opted-out
    optional one, and a relevance hook keyed on ``mode``."""

    __slots__ = ()

    def declare_ports(self):
        return (
            Port("x", (Kind("dataset"),)),
            Port("extra", (Kind("dataset"),), optional=True, doc="Extra data"),
            Port("loud", (Kind("dataset"),), optional=True, quiet=False),
        )

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            [Parameter("mode", ParamKind.CHOICE, "a", choices=["a", "b"])]
        )

    def visible_ports(self):
        return ("extra",) if self.params["mode"].value == "b" else None

    def output_kind(self) -> Kind:
        return Kind("dataset")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return inputs["x"]


class TestQuietPorts:
    """``Port.quiet`` resolution and the pin/unpin API (presentation
    only: a quiet port never leaves ``Node.inputs``)."""

    def test_resolves_to_optional_without_shadows_or_drives(self):
        assert Port("p", (Kind("dataset"),), optional=True).quiet is True
        assert Port("p", (Kind("dataset"),)).quiet is False
        assert (
            Port("p", (Kind("dataset"),), optional=True, shadows=("n",)).quiet is False
        )
        assert Port("p", (Kind("primitive", "number"),), drives="n").quiet is False

    def test_explicit_false_overrides_the_default(self):
        assert Port("p", (Kind("dataset"),), optional=True, quiet=False).quiet is False

    def test_quiet_ports_stay_in_inputs_in_declaration_order(self):
        node = _QuietStub()
        assert list(node.inputs) == ["x", "extra", "loud"]
        assert node.quiet_ports() == ("extra",)

    def test_default_visible_ports_hook_is_none(self):
        assert Unary().visible_ports() is None

    def test_visible_ports_follows_the_hook(self):
        node = _QuietStub()
        assert node.visible_ports() is None
        node.params.set("mode", "b")
        assert node.visible_ports() == ("extra",)

    def test_expose_and_unexpose_pin_without_touching_inputs(self):
        node = _QuietStub()
        assert node.is_exposed("extra") is False
        assert node.expose_port("extra") is True
        assert node.expose_port("extra") is False
        assert node.is_exposed("extra") is True
        assert list(node.inputs) == ["x", "extra", "loud"]
        assert node.unexpose_port("extra") is True
        assert node.unexpose_port("extra") is False
        assert node.is_exposed("extra") is False
        assert "extra" in node.inputs

    def test_exposed_ports_include_pinned_quiet_ports(self):
        node = _QuietStub()
        assert node.exposed_ports == ()
        node.expose_port("extra")
        assert node.exposed_ports == ("extra",)

    def test_a_non_quiet_fixed_port_still_cannot_be_exposed(self):
        node = _QuietStub()
        with pytest.raises(ValidationError):
            node.expose_port("loud")

    def test_quiet_port_groups(self):
        node = _QuietStub()
        (group,) = node.quiet_port_groups()
        assert group.port == "extra"
        assert group.params == ()
        assert group.exposed is False
        assert group.connected is False
        assert group.label == "Extra"
        assert group.doc == "Extra data"
        node.expose_port("extra")
        assert node.quiet_port_groups()[0].exposed is True

    def test_port_groups_stay_catalog_only(self):
        node = _QuietStub()
        assert all(g.port != "extra" for g in node.port_groups())


class TestApplyParamPorts:
    """``Node.apply_param_ports`` (SCHEMA § parameter ports)."""

    def test_noop_without_drive_ports(self):
        # StubLeaf declares no params at all -> no drive ports.
        inputs = {"in": Array(u.Quantity([1.0, 2.0]))}
        out = StubLeaf().apply_param_ports(dict(inputs))
        assert out == inputs

    def test_ignores_unexposed_ports(self):
        # "f" is catalog-eligible but never exposed -- its key passes
        # through untouched, and the parameter stays unwired.
        node = ManyParams()
        payload = Number(u.Quantity(2.5))
        out = node.apply_param_ports({"f": payload})
        assert out["f"] is payload
        assert not node.params["f"].is_wired

    def test_connected_port_sets_wired_and_strips_key(self):
        node = ManyParams()
        node.expose_port("f")
        node.expose_port("vec")
        inputs = {
            "f": Number(u.Quantity(2.5)),
            "vec": Array(u.Quantity([1.0, 2.0, 3.0])),
        }
        out = node.apply_param_ports(dict(inputs))
        assert "f" not in out and "vec" not in out
        assert node.params["f"].is_wired
        assert node.params["f"].value == 2.5
        assert node.params["vec"].is_wired
        assert node.params["vec"].value == (1.0, 2.0, 3.0)

    def test_unconnected_port_clears_wired(self):
        node = ManyParams()
        node.expose_port("f")
        node.params["f"].set_wired(9.0)
        out = node.apply_param_ports({})
        assert not node.params["f"].is_wired
        assert out == {}

    def test_conversion_error_raises_evaluation_error_with_port_name(self):
        node = ManyParams()
        node.expose_port("i")
        with pytest.raises(EvaluationError, match="port 'i'") as info:
            node.apply_param_ports({"i": Number(u.Quantity(4.5))})  # not integral
        assert info.value.node_id == node.id

    def test_returns_new_dict_leaving_original_untouched(self):
        node = ManyParams()
        node.expose_port("f")
        inputs = {"f": Number(u.Quantity(2.5))}
        out = node.apply_param_ports(inputs)
        assert out is not inputs
        assert "f" in inputs  # original untouched


class TestNodeParams:
    def test_params_from_declare_params(self):
        node = Unary()
        assert node.params["factor"].value == 1.0

    def test_param_change_fires_on_changed(self):
        node = Unary()
        events: list[tuple[Node, str]] = []
        node.on_changed = lambda n, p: events.append((n, p.name))
        node.params.set("factor", 2.5)
        assert events == [(node, "factor")]

    def test_param_change_does_not_auto_dirty(self):
        # The Graph decides dirtiness; the hook only reports.
        node = Unary()
        node.mark_clean()
        node.on_changed = lambda n, p: None
        node.params.set("factor", 3.0)
        assert node.dirty is False
        assert node.state is NodeState.CLEAN

    def test_no_hook_is_fine(self):
        node = Unary()
        node.params.set("factor", 4.0)  # must not raise
        assert node.params["factor"].value == 4.0


class TestNodeState:
    def test_new_node_is_dirty(self):
        node = Source()
        assert node.dirty is True
        assert node.error is None
        assert node.state is NodeState.DIRTY

    def test_mark_clean(self):
        node = Source()
        node.mark_clean()
        assert node.state is NodeState.CLEAN

    def test_error_wins(self):
        node = Source()
        node.mark_error("boom")
        assert node.error == "boom"
        assert node.state is NodeState.ERROR
        # Failure keeps the dirty flag (SCHEMA failure semantics).
        assert node.dirty is True

    def test_mark_dirty_clears_cache_and_error(self):
        node = Source()
        node.store_cache(Number(2.0 * u.G))
        node.mark_error("boom")
        node.mark_dirty()
        assert node.dirty is True
        assert node.error is None
        assert node.has_cache is False
        assert node.state is NodeState.DIRTY

    def test_badge_vocabulary_complete(self):
        assert {state.name for state in NodeState} == {
            "CLEAN",
            "DIRTY",
            "ERROR",
        }

    def test_mark_error_sets_dirty_on_a_clean_node(self):
        # A clean, cached node that fails must not report itself clean
        # with no valid payload behind it (error implies dirty).
        node = Source()
        node.mark_clean()
        assert node.dirty is False
        node.mark_error("boom")
        assert node.dirty is True
        assert node.state is NodeState.ERROR


class TestNodeCacheStorage:
    def test_store_and_clear(self):
        node = Source()
        assert node.has_cache is False
        assert node.cached_payload is None
        payload = Number(5.0 * u.G)
        node.store_cache(payload)
        assert node.has_cache is True
        assert node.cached_payload is payload
        node.clear_cache()
        assert node.has_cache is False

    def test_cached_none_counts_as_cached(self):
        node = StubLeaf()
        node.store_cache(None)
        assert node.has_cache is True
        assert node.cached_payload is None

    def test_cache_policy_default_and_validation(self):
        node = Source()
        assert node.cache_policy == "auto"
        node.cache_policy = "never"
        assert node.cache_policy == "never"
        with pytest.raises(ValidationError):
            node.cache_policy = "sometimes"


class TestNodeDefaults:
    def test_dispose_default_noop(self):
        Source().dispose()

    def test_refresh_domains_default_noop(self):
        Unary().refresh_domains({"x": _grid()})

    def test_visible_params_default_is_none(self):
        # None means "every declared parameter is visible" -- the
        # common case; only a relevance-driven node overrides this.
        assert Unary().visible_params() is None

    def test_node_is_abstract(self):
        with pytest.raises(TypeError):
            Node()  # type: ignore[abstract]

    def test_family_abcs_are_abstract_and_slotted(self):
        for cls in (ConstructorNode, FunctionNode, LeafNode):
            assert cls.__slots__ == ()
            with pytest.raises(TypeError):
                cls()  # abstract: evaluate (and/or output_kind) undefined

    def test_slotted_nodes_have_no_instance_dict(self):
        assert not hasattr(Source(), "__dict__")


# ---------------------------------------------------------------------------
# GeneratorNode
# ---------------------------------------------------------------------------


class TestGeneratorNode:
    def test_engine_built_lazily_and_once(self):
        gen = StubGen()
        assert gen.created == []  # nothing built at construction
        engine = gen.engine
        assert engine.built is True
        assert engine.build_calls == 1
        assert gen.engine is engine
        assert len(gen.created) == 1
        assert engine.build_calls == 1

    def test_identity_dirty_disposes_lazily_and_rebuilds(self):
        gen = StubGen()
        first = gen.engine
        gen.mark_identity_dirty()
        assert gen.identity_dirty is True
        assert first.dispose_calls == 0  # not disposed until next access
        second = gen.engine
        assert first.dispose_calls == 1
        assert second is not first
        assert second.built is True
        assert gen.identity_dirty is False
        assert len(gen.created) == 2

    def test_identity_dirty_before_first_build(self):
        gen = StubGen()
        gen.mark_identity_dirty()
        engine = gen.engine  # nothing to dispose; builds fresh
        assert engine.built is True
        assert len(gen.created) == 1

    def test_dispose_disposes_engine(self):
        gen = StubGen()
        engine = gen.engine
        gen.dispose()
        assert engine.dispose_calls == 1
        assert engine.built is False
        # A later access rebuilds.
        rebuilt = gen.engine
        assert rebuilt is not engine
        assert rebuilt.built is True

    def test_dispose_without_engine_is_safe(self):
        StubGen().dispose()


# ---------------------------------------------------------------------------
# MaterializerNode
# ---------------------------------------------------------------------------


class TestMaterializerNode:
    def test_generator_port_accepts_handle_kind(self):
        node = StubMat()
        assert set(node.inputs) == {"gen"}
        assert node.inputs["gen"].accepts(Kind("generator", "reader"))
        assert not node.inputs["gen"].accepts(Kind("dataset", "grid"))

    def test_evaluate_runs_engine_call(self):
        gen = StubGen()
        node = StubMat()
        payload = node.evaluate({"gen": gen.engine})
        assert gen.engine.calls == [("slice", {})]
        assert payload == {}

    def test_require_engine_returns_handle(self):
        engine = StubEngine()
        node = StubMat()
        assert node.require_engine({"gen": engine}, "gen") is engine
        assert node.require_engine({"gen": engine}, "gen", StubEngine) is engine

    def test_require_engine_missing_port(self):
        node = StubMat()
        with pytest.raises(EvaluationError) as excinfo:
            node.require_engine({}, "gen", StubEngine)
        assert excinfo.value.node_id == node.id

    def test_require_engine_wrong_payload(self):
        node = StubMat()
        with pytest.raises(EvaluationError):
            node.require_engine({"gen": _grid()}, "gen", StubEngine)

    def test_require_engine_wrong_engine_class(self):
        class OtherEngine(StubEngine):
            __slots__ = ()
            subtype = "tracer"

        node = StubMat()
        with pytest.raises(EvaluationError):
            node.require_engine({"gen": StubEngine()}, "gen", OtherEngine)
        # A tuple of accepted classes admits either member.
        other = OtherEngine()
        got = node.require_engine({"gen": other}, "gen", (StubEngine, OtherEngine))
        assert got is other

    def test_evaluate_uses_rebuilt_engine_payload(self):
        # Reruns receive whatever handle the current pass delivers: the
        # rebuilt engine simply arrives as the new input payload.
        gen = StubGen()
        node = StubMat()
        node.evaluate({"gen": gen.engine})
        first = gen.created[-1]
        gen.mark_identity_dirty()
        node.evaluate({"gen": gen.engine})
        second = gen.created[-1]
        assert second is not first
        assert second.calls == [("slice", {})]


# ---------------------------------------------------------------------------
# SnapshotNode
# ---------------------------------------------------------------------------


class TestSnapshotNode:
    def test_holds_payload_clean_and_cached(self):
        payload = _grid()
        node = SnapshotNode(payload)
        assert node.payload is payload
        assert node.dirty is False
        assert node.has_cache is True
        assert node.cached_payload is payload

    def test_no_ports_no_params(self):
        node = SnapshotNode(Array(np.arange(3.0) * u.G))
        assert node.inputs == {}
        assert len(node.params) == 0

    def test_output_kind_follows_payload(self):
        assert SnapshotNode(_grid()).output_kind() == Kind("dataset", "grid")
        assert SnapshotNode(Number(2.0 * u.km)).output_kind() == Kind(
            "primitive", "number"
        )

    def test_evaluate_returns_payload(self):
        payload = Array(np.arange(4.0))
        node = SnapshotNode(payload)
        assert node.evaluate({}) is payload

    def test_cache_policy_pinned_always(self):
        node = SnapshotNode(_grid())
        assert node.cache_policy == "always"
        node.cache_policy = "always"  # idempotent set allowed
        with pytest.raises(ValidationError):
            node.cache_policy = "auto"

    def test_rejects_non_data_payloads(self):
        with pytest.raises(ValidationError):
            SnapshotNode(FileRef("/tmp/a.h5"))
        with pytest.raises(ValidationError):
            SnapshotNode(StubEngine())

    def test_title_defaults_to_type_name(self):
        assert SnapshotNode(_grid()).title == "Snapshot"


# ---------------------------------------------------------------------------
# Leaves
# ---------------------------------------------------------------------------


class TestLeafNode:
    def test_output_kind_none(self):
        assert StubLeaf().output_kind() is None

    def test_evaluate_returns_none(self):
        assert StubLeaf().evaluate({"in": _grid()}) is None


# ---------------------------------------------------------------------------
# Events (SCHEMA § Plotter): EventPort, declare_events, emit_event,
# event_payload
# ---------------------------------------------------------------------------


class Emitter(Source):
    """A primitive source that also declares two events."""

    __slots__ = ()

    def declare_events(self):
        return (
            EventPort("fired", Kind("dataset", "stack")),
            EventPort("other", Kind("dataset", "stack")),
        )


class TestEventPort:
    def test_default_declares_no_events(self):
        assert Source().events == {}

    def test_declare_events_populates_events(self):
        node = Emitter()
        assert set(node.events) == {"fired", "other"}
        assert node.events["fired"].kind == Kind("dataset", "stack")

    def test_doc_defaults_blank(self):
        assert EventPort("x", Kind("dataset", "stack")).doc == ""

    def test_doc_settable(self):
        event = EventPort("x", Kind("dataset", "stack"), doc="Fires x")
        assert event.doc == "Fires x"

    def test_duplicate_event_names_rejected(self):
        class Dup(Source):
            __slots__ = ()

            def declare_events(self):
                return (
                    EventPort("x", Kind("dataset", "stack")),
                    EventPort("x", Kind("dataset", "stack")),
                )

        with pytest.raises(ValidationError):
            Dup()

    def test_event_payload_starts_none(self):
        node = Emitter()
        assert node.event_payload("fired") is None

    def test_event_payload_unknown_name_rejected(self):
        with pytest.raises(ValidationError):
            Emitter().event_payload("nope")

    def test_emit_event_stores_payload(self):
        node = Emitter()
        node.emit_event("fired", "payload-1")
        assert node.event_payload("fired") == "payload-1"
        assert node.event_payload("other") is None

    def test_emit_event_unknown_name_rejected(self):
        with pytest.raises(ValidationError):
            Emitter().emit_event("nope", 1)

    def test_emit_event_calls_on_event_hook(self):
        node = Emitter()
        seen: list[tuple[object, str, object, object]] = []
        node.on_event = lambda n, name, payload, targets: seen.append(
            (n, name, payload, targets)
        )
        node.emit_event("fired", 42)
        assert seen == [(node, "fired", 42, None)]

    def test_emit_event_passes_targets_to_hook(self):
        """``emit_event``'s ``targets`` kwarg reaches the hook
        as the 4th positional argument, untouched."""
        node = Emitter()
        seen: list[tuple[object, str, object, object]] = []
        node.on_event = lambda n, name, payload, targets: seen.append(
            (n, name, payload, targets)
        )
        targets = frozenset({1, 2})
        node.emit_event("fired", 42, targets=targets)
        assert seen == [(node, "fired", 42, targets)]

    def test_emit_event_without_hook_is_fine(self):
        node = Emitter()
        node.emit_event("fired", 1)  # no on_event installed; must not raise


# ---------------------------------------------------------------------------
# Actions (BUTTON dispatch) and persistent state (session sidecar)
# ---------------------------------------------------------------------------


class TestHandleAction:
    def test_default_raises_validation_error(self):
        with pytest.raises(ValidationError):
            Source().handle_action("clear")


class TestPersistentState:
    def test_default_persistent_state_is_none(self):
        assert Source().persistent_state() is None

    def test_default_restore_state_is_a_noop(self):
        Source().restore_state("whatever")  # must not raise

    def test_default_from_state_constructs_and_restores(self):
        node = Source.from_state(None)
        assert isinstance(node, Source)


# ---------------------------------------------------------------------------
# Engine ABC
# ---------------------------------------------------------------------------


class TestEngine:
    def test_abstract(self):
        with pytest.raises(TypeError):
            Engine()  # type: ignore[abstract]

    def test_lifecycle(self):
        engine = StubEngine()
        assert engine.built is False
        engine.build()
        assert engine.built is True
        engine.build()  # idempotent
        assert engine.build_calls == 1
        engine.dispose()
        assert engine.built is False
        engine.dispose()  # safe to call twice
        assert engine.dispose_calls == 1

    def test_supports_interrupt_default(self):
        assert Engine.supports_interrupt is False
        assert StubEngine.supports_interrupt is False

    def test_interrupt_default_raises(self):
        with pytest.raises(NotImplementedError):
            StubEngine().interrupt()

    def test_call_entry(self):
        engine = StubEngine()
        result = engine.call("slice", i0=1, i1=5)
        assert result == {"i0": 1, "i1": 5}
        assert engine.calls == [("slice", {"i0": 1, "i1": 5})]

    def test_subtype_default_none(self):
        assert Engine.subtype is None


# ---------------------------------------------------------------------------
# Port.resolves_component / Port.admits
# ---------------------------------------------------------------------------


class TestPortAdaptationFlags:
    def test_resolves_component_defaults_false(self):
        assert Port("x", (Kind("dataset"),)).resolves_component is False

    def test_resolves_component_rejected_with_multi(self):
        with pytest.raises(ValidationError, match="multi"):
            Port("xs", (Kind("dataset"),), multi=True, resolves_component=True)

    def test_admits_is_permissive_accepts_is_strict(self):
        port = Port("n", (Kind("primitive", "number"),))
        array = Kind("primitive", "array")
        assert not port.accepts(array)
        assert port.admits(array)
        assert port.admits(Kind("dataset", "grid"))
        assert not port.admits(Kind("primitive", "time"))
        assert not port.admits(Kind("generator", "reader"))


class TestResolvesComponentRegistry:
    """Every registered node that interprets a component selection
    itself flags its dataset-accepting ports."""

    @staticmethod
    def _nodes():
        from _pva.base.nodes import (  # noqa: F401
            constructors,
            functions,
            generators,
            materializers,
        )
        from _pva.base.nodes.holders import EventHolderNode
        from _pva.base.registries import NODE_REGISTRY

        for type_name, spec in NODE_REGISTRY.items():
            if not spec.menu_path or issubclass(spec.cls, EventHolderNode):
                continue
            yield type_name, spec.cls()

    def test_selecting_nodes_flag_dataset_ports(self):
        checked = 0
        for type_name, node in self._nodes():
            selects = False
            for name in ("target", "component"):
                if name in node.params:
                    param = node.params[name]
                    selects |= param.kind in (
                        ParamKind.MULTICHOICE,
                        ParamKind.CHOICE,
                    )
            if not selects:
                continue
            for port in node.inputs.values():
                if port.multi:
                    continue
                if any(k.currency == "dataset" for k in port.accepted):
                    checked += 1
                    assert port.resolves_component, (type_name, port.name)
        assert checked

    def test_no_port_is_multi_and_resolving(self):
        for type_name, node in self._nodes():
            for port in node.inputs.values():
                assert not (port.multi and port.resolves_component), (
                    type_name,
                    port.name,
                )

    def test_binary_and_conditional_ports_flagged(self):
        from _pva.base.registries import NODE_REGISTRY

        for type_name, node in self._nodes():
            family = NODE_REGISTRY.get(type_name).family
            if family != "functions":
                continue
            menu = NODE_REGISTRY.get(type_name).menu_path
            if "Conditionals" in menu:
                names = ("x", "operand", "replacement")
            elif "Binary" in type_name or "Binary" in menu:
                names = ("a", "b")
            else:
                continue
            for name in names:
                port = node.inputs.get(name)
                if port is not None and any(
                    k.currency == "dataset" for k in port.accepted
                ):
                    assert port.resolves_component, (type_name, name)

    def test_resolving_ports_accept_a_dataset_kind(self):
        for type_name, node in self._nodes():
            for port in node.inputs.values():
                if port.resolves_component:
                    assert any(k.currency == "dataset" for k in port.accepted), (
                        type_name,
                        port.name,
                    )

"""Registry-wide parameter-port catalog invariants (SCHEMA § parameter
ports): every portable, non-opted-out parameter is catalog-eligible
(opt-in via ``Node.expose_port``), so there is no drive-port budget to
enforce (formerly ``test_param_port_budget.py``'s ≤5 limit).
"""

from __future__ import annotations

import pytest
from astropy import units as u

import _pva.base  # noqa: F401 -- populates NODE_REGISTRY
from _pva.base import NODE_REGISTRY, Number
from _pva.base.params import PORTABLE_KINDS


def _instantiate(type_name: str):
    cls = NODE_REGISTRY.get(type_name).cls
    if type_name == "Snapshot":
        # A Snapshot's constructor requires a captured payload.
        return cls(Number(1.0 * u.G))
    return cls()


@pytest.mark.parametrize("type_name", sorted(NODE_REGISTRY))
def test_fixed_inputs_and_catalog_never_overlap(type_name: str) -> None:
    node = _instantiate(type_name)
    assert set(node.inputs).isdisjoint(node.port_catalog())


@pytest.mark.parametrize("type_name", sorted(NODE_REGISTRY))
def test_no_direction_twin_is_catalog_eligible(type_name: str) -> None:
    """A direction/normal VECTOR row's local-basis twin (``<name>_sph``)
    and its Cartesian counterpart (``<name>``, the twin's name minus
    the ``_sph`` suffix) are never *drive* ports, in any family: a
    hidden twin's drive port would be unusable (only one of the pair is
    ever visible/forwarded, SCHEMA § Shapes' two-rows-one-shown idiom),
    and two same-label dots would confuse the card either way -- which
    is why the twins keep their explicit ``port=False``.  The wire-in
    path is the one explicit frame-following port named after the
    Cartesian row, shadowing both twins; the ``<name>_sph`` name itself
    never appears in the catalog."""
    node = _instantiate(type_name)
    catalog = node.port_catalog()
    declared = {p.name for p in node.params.declared}
    for sph_name in {n for n in declared if n.endswith("_sph")}:
        assert sph_name not in catalog, (
            f"{type_name}: {sph_name!r} is a direction twin but is catalog-eligible"
        )
        cartesian_name = sph_name[: -len("_sph")]
        if cartesian_name in declared and cartesian_name in catalog:
            port = catalog[cartesian_name]
            assert port.drives is None and port.shadows == (
                cartesian_name,
                sph_name,
            ), (
                f"{type_name}: {cartesian_name!r} is a direction twin's "
                "Cartesian counterpart but is a drive port"
            )


@pytest.mark.parametrize("type_name", sorted(NODE_REGISTRY))
def test_catalog_covers_every_portable_param(type_name: str) -> None:
    """Every declared parameter of a portable kind that is not opted
    out (``port is not False``) is either already shadowed by some
    fixed or catalog port, or is itself a catalog port name -- the
    invariant ``Node.__init__``/``_param_ports`` enforce structurally
    (a gap would have raised ``ValidationError`` at construction), spot
    -checked registry-wide so a future regression there fails loudly
    here too, not just on the one node type that happens to trip it.

    A class-level ``auto_param_ports = False`` opt-out (PrimitiveNode,
    readers, Spacecraft, Vector Field, Plotter) keeps an empty catalog by
    design -- their declared params (a primitive's own value, a
    reader's identity-defining read kwargs) are never linkable, so the
    coverage invariant does not apply to them at all."""
    node = _instantiate(type_name)
    if not type(node).auto_param_ports:
        pytest.skip(f"{type_name}: auto_param_ports=False, catalog stays empty")
    catalog = node.port_catalog()
    all_ports = {**node.inputs, **catalog}
    shadowed = {name for port in all_ports.values() for name in port.shadows}
    for param in node.params.declared:
        if param.kind not in PORTABLE_KINDS or param.port is False:
            continue
        assert param.name in shadowed or param.name in catalog, (
            f"{type_name}: portable parameter {param.name!r} is neither "
            "shadowed nor catalog-eligible"
        )


@pytest.mark.parametrize("type_name", sorted(NODE_REGISTRY))
def test_auto_param_ports_false_keeps_an_empty_catalog(type_name: str) -> None:
    """PrimitiveNode / readers / Spacecraft / Vector Field / Plotter: a
    class-level ``auto_param_ports = False`` opt-out (SCHEMA §
    parameter ports) keeps only the hand-declared optional+shadows
    ports in the catalog -- none for a primitive, Spacecraft, Vector
    Field or Plotter; a directory-capable reader's three step ports
    (``time_index``, ``time``, ``time_value``)."""
    node = _instantiate(type_name)
    if type(node).auto_param_ports:
        pytest.skip(f"{type_name}: auto_param_ports=True")
    declared = {
        port.name for port in node.declare_ports() if port.optional and port.shadows
    }
    assert set(node.port_catalog()) == declared
    if getattr(node, "_DIRECTORY_SOURCE", False):
        assert declared == {"time_index", "time", "time_value"}


@pytest.mark.parametrize("type_name", sorted(NODE_REGISTRY))
def test_unexposed_catalog_ports_never_in_inputs(type_name: str) -> None:
    """A freshly constructed node exposes nothing (SCHEMA § parameter
    ports: opt-in, never automatic) -- ``inputs`` holds only
    fixed ports."""
    node = _instantiate(type_name)
    assert set(node.inputs).isdisjoint(node.port_catalog())
    assert node.exposed_ports == ()


def test_read_has_exactly_six_catalog_ports() -> None:
    node = NODE_REGISTRY.get("Read").cls()
    assert set(node.port_catalog()) == {
        "r_index",
        "t_index",
        "p_index",
        "r",
        "t",
        "p",
    }


@pytest.mark.parametrize(
    ("type_name", "param_name"),
    [("Power", "exponent"), ("Mod", "divisor"), ("Floor Divide", "divisor")],
)
def test_param_bearing_binary_fixed_operand_is_a_catalog_port(
    type_name: str, param_name: str
) -> None:
    """Power's ``exponent`` and Mod / Floor Divide's ``divisor`` are
    ordinary portable FLOAT params under a name distinct from the fixed
    ``b`` port, so they become opt-in catalog ports automatically --
    the same mechanism as Clip's ``clip_lo``."""
    node = _instantiate(type_name)
    assert param_name in node.port_catalog()
    assert param_name not in node.inputs


class TestPortGroupConnected:
    """``PortGroup.connected`` (SCHEMA § parameter ports,
    "port"/"linked" captions): True only once an *exposed* catalog port
    actually has a producer wired to it -- derived Qt-free from
    ``ParameterSet.enable``/``disable``, with no ``Graph`` reference
    needed by the pane."""

    @staticmethod
    def _group(node, port: str):
        return next(g for g in node.port_groups() if g.port == port)

    def test_connected_lifecycle(self) -> None:
        from _pva.base import Graph

        graph = Graph()
        num = _instantiate("Number")
        clip = _instantiate("Clip")
        graph.add_node(num)
        graph.add_node(clip)

        assert self._group(clip, "clip_lo").connected is False  # unexposed

        graph.expose_port(clip.id, "clip_lo")
        assert self._group(clip, "clip_lo").connected is False  # exposed, unwired

        graph.connect(num.id, clip.id, "clip_lo")
        assert self._group(clip, "clip_lo").connected is True

        graph.disconnect(clip.id, "clip_lo")
        assert self._group(clip, "clip_lo").connected is False  # edge removed

        graph.unexpose_port(clip.id, "clip_lo")
        assert self._group(clip, "clip_lo").connected is False  # unexposed again

    def test_power_exponent_connected_lifecycle(self) -> None:
        """Power's ``exponent`` catalog port follows the same
        expose/connect/disconnect/unexpose lifecycle as Clip's
        ``clip_lo``."""
        from _pva.base import Graph

        graph = Graph()
        num = _instantiate("Number")
        power = _instantiate("Power")
        graph.add_node(num)
        graph.add_node(power)

        assert self._group(power, "exponent").connected is False  # unexposed

        graph.expose_port(power.id, "exponent")
        assert self._group(power, "exponent").connected is False  # exposed, unwired

        graph.connect(num.id, power.id, "exponent")
        assert self._group(power, "exponent").connected is True

        graph.disconnect(power.id, "exponent")
        assert self._group(power, "exponent").connected is False  # edge removed

        graph.unexpose_port(power.id, "exponent")
        assert self._group(power, "exponent").connected is False  # unexposed again

    def test_unexpose_while_still_connected_clears_connected_and_reenables_param(
        self,
    ) -> None:
        """``Node.unexpose_port`` touches only local port/parameter
        state (SCHEMA § parameter ports: "The caller [Graph] must have
        disconnected any edge into port first -- this touches only
        local port/parameter state"): calling it directly while an
        edge is still wired -- bypassing ``Graph.unexpose_port``'s own
        topology guard, covered separately by ``test_graph.py``'s
        ``TestParamPortsEndToEnd.
        test_unexpose_refused_while_connected_then_succeeds_after_disconnect``
        -- still clears ``connected`` and re-enables the shadowed
        parameter; the Graph is what enforces "disconnect first", not
        the node itself."""
        from _pva.base import Graph

        graph = Graph()
        num = _instantiate("Number")
        clip = _instantiate("Clip")
        graph.add_node(num)
        graph.add_node(clip)
        graph.expose_port(clip.id, "clip_lo")
        graph.connect(num.id, clip.id, "clip_lo")
        assert self._group(clip, "clip_lo").connected is True
        assert clip.params["clip_lo"].enabled is False

        clip.unexpose_port("clip_lo")

        assert self._group(clip, "clip_lo").connected is False
        assert clip.params["clip_lo"].enabled is True


class TestShadowedParamsHaveNoOwnDrivePort:
    """A param an explicit port already shadows never grows a
    duplicate, auto-generated catalog entry of its own (the
    auto-generation rule) -- spot-checked on the representative
    shadowed params the plan calls out."""

    def test_camera_position(self):
        from _pva.base.nodes.leaves import CameraNode

        node = CameraNode()
        catalog = node.port_catalog()
        assert "position" not in catalog
        assert catalog["pos"].shadows == ("position",)

    def test_shapes_positions(self):
        """A position param (``center``, ``start``, ``observer``) is
        catalog-eligible only once, through its hand-declared
        same-named shadowing port (``drives is None``) -- never a
        *second*, auto-generated drive-port entry too.  Every other
        numeric param a Shape declares (radius, height, ...) is
        catalog-eligible via a plain auto-generated drive port (SCHEMA
        § parameter ports design: only resolutions/counts and
        Arrow's tip/shaft radii still opt out via ``port=False``)."""
        from _pva.base.nodes.shapes import (
            ArrowNode,
            CylinderNode,
            SphereNode,
            ThomsonSphereNode,
        )

        sphere = SphereNode()
        assert sphere.port_catalog()["center"].drives is None
        assert sphere.port_catalog()["radius"].drives == "radius"

        cylinder = CylinderNode()
        assert cylinder.port_catalog()["center"].drives is None
        assert "radius" in cylinder.port_catalog()
        assert "height" in cylinder.port_catalog()

        arrow = ArrowNode()
        assert arrow.port_catalog()["start"].drives is None
        assert "tip_length" in arrow.port_catalog()
        assert "scale" in arrow.port_catalog()
        # Arrow's tip/shaft-radius params carry no port=False opt-out
        # -- both are catalog-eligible, like every other
        # non-position/non-resolution numeric param a Shape declares.
        assert "tip_radius" in arrow.port_catalog()
        assert "shaft_radius" in arrow.port_catalog()

        thomson = ThomsonSphereNode()
        assert thomson.port_catalog()["observer"].drives is None
        # Its two resolution INTs are catalog-eligible too (no
        # port=False opt-out on them).
        assert set(thomson.port_catalog()) == {
            "observer",
            "theta_resolution",
            "phi_resolution",
        }

    def test_disc_positions_and_sizes(self):
        from _pva.base.nodes.shapes import DiscNode

        disc = DiscNode()
        assert disc.port_catalog()["center"].drives is None
        assert "inner" in disc.port_catalog()
        assert "outer" in disc.port_catalog()

    def test_contour(self):
        spec = NODE_REGISTRY.get("Contour")
        node = spec.cls()
        assert set(node.port_catalog()) == {"isovalues"}

    def test_set_scale_value(self):
        spec = NODE_REGISTRY.get("Set Scale")
        node = spec.cls()
        assert "value" not in node.port_catalog()
        assert "scale" in node.port_catalog()

    def test_tracer_n_and_r(self):
        from _pva.base.nodes.materializers import TraceForwardNode

        node = TraceForwardNode()
        catalog = node.port_catalog()
        assert "n" not in catalog
        assert "r" not in catalog
        assert catalog["lps"].shadows == ("n", "r")

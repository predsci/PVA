"""Tests for controllers/macros.py: MacroController (SCHEMA, "Macros").

Headless by construction (no Qt widget needed -- ``GraphModel`` is a
plain ``QObject`` subclass, same as ``test_models.py``); these tests
never construct a viewport, so they stay in the default (non-``gui``)
suite.
"""

from __future__ import annotations

from _pva.base import Graph
from _pva.base.nodes.abc import FunctionNode, Kind
from _pva.base.nodes.primitives import NumberNode
from _pva.base.params import ParamKind, Parameter, ParameterSet
from _pva.controllers.macros import MacroController
from _pva.models.graph import GraphModel
from _pva.models.terminal import TerminalModel


class Widget(FunctionNode):
    """A fixture node with a plain INT, a BOOL, a disabled INT
    (port-shadowed), a BUTTON, and a symmetric RANGE (for a clean
    ``ValidationError`` -- shift is refused on a symmetric range)."""

    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            [
                Parameter("n", ParamKind.INT, 5, minimum=0, maximum=10),
                Parameter("flag", ParamKind.BOOL, True),
                Parameter("shadowed", ParamKind.INT, 1, enabled=False),
                Parameter("go", ParamKind.BUTTON),
                Parameter(
                    "window",
                    ParamKind.RANGE,
                    (2.0, 8.0),
                    minimum=0.0,
                    maximum=10.0,
                    symmetric=True,
                ),
            ]
        )

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs):
        return 1.0


def _setup():
    graph = Graph()
    model = GraphModel(graph)
    model.subscribe()
    terminal = TerminalModel()
    node = Widget()
    graph.add_node(node)
    return graph, model, terminal, node


def _controller(model, terminal, *, request_action=None):
    calls: list[tuple[int, str]] = []

    def _default(node_id: int, name: str) -> None:
        calls.append((node_id, name))

    controller = MacroController(
        model,
        request_action=request_action if request_action is not None else _default,
        terminal_model=terminal,
    )
    controller.request_action_calls = calls  # type: ignore[attr-defined]
    return controller


class TestMacroControllerFire:
    def test_inactive_returns_false(self) -> None:
        graph, model, terminal, node = _setup()
        graph.add_macro(node.id, "n", "increment", "K", amount=1)
        controller = _controller(model, terminal)
        assert controller.fire("K") is False

    def test_unknown_keys_returns_false(self) -> None:
        _graph, model, terminal, _node = _setup()
        controller = _controller(model, terminal)
        controller.set_active(True)
        assert controller.fire("Nope") is False

    def test_increment_writes_and_fires_the_pane_facing_change_hook(self) -> None:
        graph, model, terminal, node = _setup()
        graph.add_macro(node.id, "n", "increment", "K", amount=1)
        controller = _controller(model, terminal)
        controller.set_active(True)
        changed: list[str] = []
        node.params.on_change(lambda p: changed.append(p.name))
        assert controller.fire("K") is True
        assert node.params["n"].value == 6
        assert changed == ["n"]

    def test_equal_value_skips_the_write(self) -> None:
        graph, model, terminal, node = _setup()
        node.params.set("n", 10)  # already at the increment's clamp ceiling
        graph.add_macro(node.id, "n", "increment", "K", amount=1)
        controller = _controller(model, terminal)
        controller.set_active(True)
        changed: list[str] = []
        node.params.on_change(lambda p: changed.append(p.name))
        assert controller.fire("K") is True
        assert node.params["n"].value == 10
        assert changed == []

    def test_button_routes_to_request_action(self) -> None:
        graph, model, terminal, node = _setup()
        graph.add_macro(node.id, "go", "trigger", "K")
        controller = _controller(model, terminal)
        controller.set_active(True)
        assert controller.fire("K") is True
        assert controller.request_action_calls == [(node.id, "go")]  # type: ignore[attr-defined]

    def test_auto_repeat_ignored_for_toggle_but_honoured_for_increment(self) -> None:
        graph, model, terminal, node = _setup()
        graph.add_macro(node.id, "flag", "toggle", "T")
        graph.add_macro(node.id, "n", "increment", "K", amount=1)
        controller = _controller(model, terminal)
        controller.set_active(True)

        assert controller.fire("T", auto_repeat=True) is True
        assert node.params["flag"].value is True  # unchanged -- not repeatable

        assert controller.fire("K", auto_repeat=True) is True
        assert node.params["n"].value == 6  # increment is repeatable

    def test_disabled_param_logs_an_error_and_does_not_write(self) -> None:
        graph, model, terminal, node = _setup()
        graph.add_macro(node.id, "shadowed", "increment", "K", amount=1)
        controller = _controller(model, terminal)
        controller.set_active(True)
        assert controller.fire("K") is True
        assert node.params["shadowed"].value == 1
        errors = [r for r in terminal.records() if r.severity == "error"]
        assert len(errors) == 1

    def test_wired_param_is_refused_like_any_disabled_param(self) -> None:
        """SCHEMA § parameter ports: "n" grows its own
        auto drive port (a plain, unshadowed INT); once connected (and
        wired), it is disabled exactly like the shadowed-param case
        above, so the macro is refused the same way -- no special
        casing needed in ``MacroController.fire``."""
        graph, model, terminal, node = _setup()
        num = NumberNode()
        graph.add_node(num)
        graph.expose_port(node.id, "n")  # catalog-eligible, opt-in
        graph.connect(num.id, node.id, "n")
        node.params["n"].set_wired(7)  # simulate a completed pass's wiring
        assert not node.params["n"].enabled
        assert node.params["n"].is_wired

        graph.add_macro(node.id, "n", "increment", "K", amount=1)
        controller = _controller(model, terminal)
        controller.set_active(True)
        assert controller.fire("K") is True  # consumed even though refused
        assert node.params["n"].is_wired
        assert node.params["n"].value == 7  # untouched
        errors = [r for r in terminal.records() if r.severity == "error"]
        assert len(errors) == 1

    def test_validation_error_is_guarded_not_raised(self) -> None:
        graph, model, terminal, node = _setup()
        graph.add_macro(node.id, "window", "shift_up", "K", amount=1.0)
        controller = _controller(model, terminal)
        controller.set_active(True)
        assert controller.fire("K") is True  # consumed even though guarded
        errors = [r for r in terminal.records() if r.severity == "error"]
        assert len(errors) == 1
        assert node.params["window"].value == (2.0, 8.0)  # left untouched


class TestMacroControllerActive:
    def test_set_active_fires_the_hook_only_on_change(self) -> None:
        _graph, model, terminal, _node = _setup()
        controller = _controller(model, terminal)
        seen: list[bool] = []
        controller.on_active_changed = seen.append
        controller.set_active(True)
        controller.set_active(True)  # no-op: no new event
        assert seen == [True]
        assert controller.active is True

    def test_toggle_flips_and_fires(self) -> None:
        _graph, model, terminal, _node = _setup()
        controller = _controller(model, terminal)
        seen: list[bool] = []
        controller.on_active_changed = seen.append
        controller.toggle()
        controller.toggle()
        assert seen == [True, False]
        assert controller.active is False

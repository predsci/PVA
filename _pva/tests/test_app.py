"""Tests for the assembly — headless-safe.

Widget construction segfaults without a ``QApplication`` in this
environment, so these tests exercise the widget-free
half of the assembly: :func:`_pva.app.build_core` wires models,
scheduler/worker/dispatch, and controllers exactly as the window does,
with the viewport injected as a recorder.  Before the worker thread is
started, every ``PassDispatch`` trigger signal resolves to a direct
(synchronous) connection, so passes run inline and their commits are
observable immediately.  The full-window smoke test runs only under a
live ``QApplication`` and is expected to skip headless.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from _pva.app import PassDispatch, PvaCore, build_core
from _pva.base import Array, Graph, PassResult
from _pva.base.nodes.leaves import RenderSpec
from _pva.base.nodes.plotter import PlotterNode, XYZPlotterNode
from _pva.base import NODE_REGISTRY
from _pva.base.settings import Settings
from _pva.models import PayloadSummary
from _pva.models.payload import pass_payload_feed
from _pva.views.docks import ViewportManager
from _pva.views.settings import apply_setting
from _pva.tests.helpers import ArraySource, DatasetSource, RecordingViewport, StubPlot


@pytest.fixture()
def core() -> PvaCore:
    return build_core()


def errors(core: PvaCore) -> list[str]:
    return [r.message for r in core.terminal_model.records() if r.severity == "error"]


# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------


class TestImports:
    def test_app_module(self) -> None:
        import _pva.app as app

        assert callable(app.build_core)
        assert callable(app.build_app)
        assert app.PvaMainWindow is not None

    def test_run_module(self) -> None:
        import _pva.run as run

        assert callable(run.main)

    def test_new_module_smoke(self) -> None:
        """Import smoke of the controllers/views modules."""
        import _pva.controllers.dispatch
        import _pva.controllers.feedback
        import _pva.controllers.viewport
        import _pva.views.capture_ui
        import _pva.views.docks
        import _pva.views.session_ui
        import _pva.views.settings

        assert callable(_pva.controllers.dispatch.PassDispatch)
        assert callable(_pva.controllers.viewport.ViewportController)
        assert callable(_pva.views.docks.ViewportManager)
        assert callable(_pva.views.settings.SettingsDialog)
        assert callable(_pva.views.session_ui.SessionFiles)
        assert callable(_pva.controllers.feedback.FeedbackRelay)
        assert callable(_pva.views.capture_ui.ExportMenu)

    def test_dataset_table_module_smoke(self) -> None:
        """Import smoke of the dataset value table modules (SCHEMA §
        Node representation -- the table icon pop-out)."""
        import _pva.base.tabular
        import _pva.views.table_view

        assert callable(_pva.base.tabular.table_for)
        assert callable(_pva.views.table_view.install_dataset_tables)
        assert callable(_pva.views.table_view.DatasetTables)

    def test_macro_module_smoke(self) -> None:
        """Import smoke of the Macro Mode modules (SCHEMA, "Macros")."""
        import _pva.base.macros
        import _pva.controllers.macros
        import _pva.views.macro_keys
        import _pva.views.macro_ui
        import _pva.views.menubar

        assert callable(_pva.base.macros.apply_macro)
        assert callable(_pva.controllers.macros.MacroController)
        assert callable(_pva.views.macro_keys.MacroKeyFilter)
        assert callable(_pva.views.macro_ui.MacrosMenu)
        assert callable(_pva.views.macro_ui.MacroEditor)
        assert callable(_pva.views.menubar.build_menus)

    def test_app_line_count_stays_under_budget(self) -> None:
        """Guards the ``app.py`` extraction: ``app.py`` is
        ``build_core`` + ``PvaMainWindow`` layout/wiring only, normally
        formatted (``ruff format --line-length 88``), staying under a
        710-line budget."""
        import _pva.app as app

        path = Path(app.__file__)
        line_count = sum(1 for _ in path.open())
        assert line_count < 710


class TestApplySetting:
    """``views.settings.apply_setting`` -- the plain, Qt-free half of
    the Settings window's per-field commit (validating and persisting a
    value); the widget itself needs a live ``QApplication``."""

    def test_valid_value_persists_and_reports_success(self, tmp_path) -> None:
        settings = Settings(tmp_path / "settings.yaml")
        ok, message = apply_setting(settings, "cache.threshold", 0.5)
        assert ok is True
        assert "cache.threshold" in message
        assert settings.get("cache.threshold") == 0.5
        assert (tmp_path / "settings.yaml").exists()

    def test_bad_type_is_refused(self, tmp_path) -> None:
        settings = Settings(tmp_path / "settings.yaml")
        ok, message = apply_setting(settings, "cache.threshold", "not a number")
        assert ok is False
        assert "cache.threshold" in message
        assert settings.get("cache.threshold") != "not a number"

    def test_out_of_bounds_is_refused(self, tmp_path) -> None:
        settings = Settings(tmp_path / "settings.yaml")
        ok, message = apply_setting(settings, "tracer.n", 0)  # below minimum 1
        assert ok is False
        assert "tracer.n" in message
        assert settings.get("tracer.n") == Settings.DEFAULTS["tracer.n"]


# ---------------------------------------------------------------------------
# build_core: settings loaded at startup, reported to the terminal on failure
# ---------------------------------------------------------------------------


class TestBuildCoreSettings:
    def test_bad_settings_file_reported_and_defaults_kept(self, pva_home) -> None:
        import yaml

        import _pva.base.settings as settings_mod
        from _pva.base.settings import get_settings

        cfg = pva_home / "user-settings" / "settings.yaml"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(yaml.safe_dump({"tracer.n": -1}))
        settings_mod._SettingsSingleton.instance = None
        try:
            fresh_core = build_core()
            errors = [
                r.message
                for r in fresh_core.terminal_model.records()
                if r.severity == "error"
            ]
            assert any("settings.yaml" in m for m in errors)
            assert get_settings().get("tracer.n") == Settings.DEFAULTS["tracer.n"]
        finally:
            settings_mod._SettingsSingleton.instance = None

    def test_missing_settings_file_is_silent(self, pva_home) -> None:
        import _pva.base.settings as settings_mod

        settings_mod._SettingsSingleton.instance = None
        try:
            fresh_core = build_core()
            errors = [
                r.message
                for r in fresh_core.terminal_model.records()
                if r.severity == "error" and "settings" in r.message
            ]
            assert errors == []
        finally:
            settings_mod._SettingsSingleton.instance = None

    def test_invalid_yaml_settings_file_logs_and_does_not_raise(self, pva_home) -> None:
        # yaml.safe_load raises yaml.YAMLError (not a PvaError) for
        # unparseable text; build_core -> load_user_settings must not
        # let that escape uncaught.
        import _pva.base.settings as settings_mod

        cfg = pva_home / "user-settings" / "settings.yaml"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text("tracer.n: [unclosed")
        settings_mod._SettingsSingleton.instance = None
        try:
            fresh_core = build_core()  # must not raise
            errors = [
                r.message
                for r in fresh_core.terminal_model.records()
                if r.severity == "error"
            ]
            assert any("settings.yaml" in m for m in errors)
        finally:
            settings_mod._SettingsSingleton.instance = None


# ---------------------------------------------------------------------------
# build_core: the plotter theme loaded at startup, reported on failure
# ---------------------------------------------------------------------------


class TestBuildCorePlotterTheme:
    def test_bad_plotter_theme_file_reported_and_build_core_still_builds(
        self, pva_home, restore_plotter_theme
    ) -> None:
        cfg = pva_home / "user-settings" / "plotter.toml"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text("not valid toml [[[")

        fresh_core = build_core()  # must not raise

        error_messages = [
            r.message
            for r in fresh_core.terminal_model.records()
            if r.severity == "error"
        ]
        assert any("plotter.toml" in m for m in error_messages)

    def test_missing_plotter_theme_file_is_silent(
        self, pva_home, restore_plotter_theme
    ) -> None:
        fresh_core = build_core()
        error_messages = [
            r.message
            for r in fresh_core.terminal_model.records()
            if r.severity == "error" and "plotter" in r.message
        ]
        assert error_messages == []

    def test_type_mismatch_key_reported_and_build_core_still_builds(
        self, pva_home, restore_plotter_theme
    ) -> None:
        cfg = pva_home / "user-settings" / "plotter.toml"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text('[theme]\n"font.size" = "big"\n')

        fresh_core = build_core()  # must not raise

        error_messages = [
            r.message
            for r in fresh_core.terminal_model.records()
            if r.severity == "error"
        ]
        assert len(error_messages) == 1
        assert "font.size" in error_messages[0]


# ---------------------------------------------------------------------------
# new_session through the core (SessionController.new_session, app.py's
# graph-replacement wiring)
# ---------------------------------------------------------------------------


class TestCoreNewSession:
    def test_rebinds_metrics_and_fires_replaced(self, core: PvaCore) -> None:
        replaced: list[object] = []
        core.on_graph_replaced = replaced.append
        old_metrics = core.metrics_model
        old_model = core.graph_model

        fresh = core.session.new_session()

        assert fresh is not old_model
        assert core.graph_model is fresh
        assert core.metrics_model is not old_metrics
        assert core.metrics_model.base is fresh.base
        assert core.dispatch.metrics_model is core.metrics_model
        assert core.editing.metrics_model is core.metrics_model
        assert replaced == [fresh]


# ---------------------------------------------------------------------------
# Core assembly
# ---------------------------------------------------------------------------


class TestBuildCore:
    def test_registry_populated(self, core: PvaCore) -> None:
        """Importing the assembly populates NODE_REGISTRY (via the
        session controller's concrete-node imports)."""
        for name in (
            "Read",
            "MAS File",
            "Tracer",
            "Plot",
            "Log",
            "Add",
            "CSV Exporter",
            "HDF Exporter",
            "Text Exporter",
            "Camera",
        ):
            assert name in NODE_REGISTRY

    def test_bindings(self, core: PvaCore) -> None:
        assert isinstance(core.graph_model.base, Graph)
        assert core.scheduler.graph is core.graph_model.base
        assert core.worker.scheduler is core.scheduler
        assert isinstance(core.dispatch, PassDispatch)
        # A session load routes through the Auto execution gate, not
        # straight to dispatch (SCHEMA, "Auto execution").
        assert core.session.pass_trigger == core.viewport_ctrl.request_auto_pass
        assert core.editing.attached
        assert core.metrics_model.base is core.graph_model.base
        assert (
            core.viewport_ctrl.auto_evaluate is False
        )  # tests drive passes explicitly
        # SCHEMA, "Notes": the editing controller's note API.
        assert callable(core.editing.add_note)
        assert callable(core.editing.delete_notes)

    def test_validator_verdicts(self, core: PvaCore) -> None:
        reader_id = core.editing.add_node("MAS File")
        read_id = core.editing.add_node("Read")
        ok, reason = core.editing.validate_connect(reader_id, read_id, "reader")
        assert ok and reason == ""
        transformer_id = core.editing.add_node("Log")
        ok, reason = core.editing.validate_connect(reader_id, transformer_id, "x")
        assert not ok
        assert "not accepted" in reason  # Rule 1 kind mismatch, with reason

    def test_request_pass_supersedes_first(
        self, core: PvaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Standing issue (a): every edit/scrub trigger calls
        worker.supersede() directly before the (queued) pass request."""
        calls: list[str] = []
        monkeypatch.setattr(core.worker, "supersede", lambda: calls.append("supersede"))
        monkeypatch.setattr(
            core.worker, "requestPass", lambda generation=None: calls.append("pass")
        )
        core.dispatch.request_pass()
        assert calls == ["supersede", "pass"]
        calls.clear()
        monkeypatch.setattr(
            core.worker, "evaluateNow", lambda nid: calls.append(f"now:{nid}")
        )
        core.dispatch.evaluate_now(7)
        assert calls == ["supersede", "now:7"]

    def test_selection_exposes_the_mapfl_params(self, core: PvaCore) -> None:
        """Selecting a Tracer exposes its parameter model — the mapfl
        passthrough dict (rendered by the one generic form; no routine
        sections exist any more)."""
        tracer_id = core.editing.add_node("Tracer")
        core.graph_model.select(tracer_id)
        model = core.editing.current_params
        assert model is not None
        rows = model.rows()
        assert any(row.name == "cubic_" for row in rows)
        assert all(not row.is_declared for row in rows)  # pure passthrough
        assert not hasattr(core.editing, "current_routine_params")
        core.graph_model.deselect()
        assert core.editing.current_params is None

    def test_evaluate_now_materializes_unplotted_chain(self, core: PvaCore) -> None:
        """Evaluate-now is a one-shot demand root: a chain with no Plot
        evaluates and clears its dirty flags."""
        array_id = core.editing.add_node("Array")
        graph = core.graph_model.base
        graph.node(array_id).params.set("values", "1.0, 2.0, 3.0")
        log_id = core.editing.add_node("Log")
        assert core.editing.request_connect(array_id, log_id, "x") is not None
        core.dispatch.evaluate_now(log_id)
        assert not graph.node(log_id).dirty
        assert graph.last_timing(log_id) is not None
        assert not errors(core)


# ---------------------------------------------------------------------------
# Render-only redraw + pending sync
# ---------------------------------------------------------------------------


class TestRenderOnlyRedraw:
    def _chain(self, core: PvaCore) -> tuple[int, int]:
        fake = RecordingViewport()
        core.viewport_ctrl.viewport = fake
        plotter_id = core.session.main_plotter_id()
        src, plot = ArraySource(), StubPlot()
        src_id = core.graph_model.add_node(src)
        plot_id = core.graph_model.add_node(plot)
        core.graph_model.connect(src_id, plot_id, "in")
        core.graph_model.connect(plot_id, plotter_id, "scene")
        return src_id, plot_id

    def test_render_only_edit_recommits_from_live_params(self, core: PvaCore) -> None:
        """With auto_evaluate on (the window's mode)."""
        core.viewport_ctrl.auto_evaluate = True
        src_id, plot_id = self._chain(core)
        fake: RecordingViewport = core.viewport_ctrl.viewport
        # Wiring the Plot into the Plotter already rendered it.
        assert len(fake.executed) == 1
        assert fake.executed[0].visible

        plot = core.graph_model.base.node(plot_id)
        plot.params.set("dataid", "zap")  # render-only: never dirties
        assert not plot.dirty
        assert len(fake.executed) == 2  # redraw committed automatically
        assert fake.executed[1].args["dataid"] == "zap"
        assert not errors(core)

    def test_hide_commits_invisible_spec(self, core: PvaCore) -> None:
        """With auto_evaluate on (the window's mode)."""
        core.viewport_ctrl.auto_evaluate = True
        _, plot_id = self._chain(core)
        fake: RecordingViewport = core.viewport_ctrl.viewport
        plot = core.graph_model.base.node(plot_id)
        plot.params.set("show", False)
        assert len(fake.executed) == 2
        assert fake.executed[1].visible is False  # execute_spec removes

    def test_plot_pending_mirrors_to_viewport(self, core: PvaCore) -> None:
        src_id, plot_id = self._chain(core)
        fake: RecordingViewport = core.viewport_ctrl.viewport
        core.dispatch.request_pass()
        marks = [flag for nid, flag in fake.pending if nid == plot_id]
        assert True in marks  # marked pending at pass start
        assert marks[-1] is False  # cleared as the pass applied

    def test_upstream_edit_reevaluates_when_auto(
        self, core: PvaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With auto_evaluate on (the window's mode), a dirtying edit
        triggers a superseding pass request."""
        src_id, _ = self._chain(core)
        core.dispatch.request_pass()
        requested: list[str] = []
        # ViewportController captures the injected ``request_pass``
        # callable at construction (dependency injection, not a live
        # ``dispatch`` reference) -- patch the callable it actually
        # holds, not ``core.dispatch.request_pass`` itself.
        monkeypatch.setattr(
            core.viewport_ctrl, "request_pass", lambda: requested.append("edit")
        )
        core.viewport_ctrl.auto_evaluate = True
        core.graph_model.base.node(src_id).params.set("p", 2.0)
        assert requested  # the dirty walk triggered a pass request


# ---------------------------------------------------------------------------
# Component-drag coupling
# ---------------------------------------------------------------------------


class TestComponentCoupling:
    def test_transformer_multichoice_target(self, core: PvaCore) -> None:
        src_id = core.graph_model.add_node(ArraySource())
        transformer = NODE_REGISTRY.get("Log").cls()
        t_id = core.graph_model.add_node(transformer)
        edge = core.editing.connect_with_component(src_id, t_id, "x", "scale_r")
        assert edge is not None
        assert "scale_r" in (transformer.params["target"].value or ())

    def test_combiner_port_component(self, core: PvaCore) -> None:
        src_id = core.graph_model.add_node(ArraySource())
        combiner = NODE_REGISTRY.get("Add").cls()
        c_id = core.graph_model.add_node(combiner)
        edge = core.editing.connect_with_component(src_id, c_id, "a", "values")
        assert edge is not None
        assert combiner.inputs["a"].component == "values"

    def test_extract_choice_component(self, core: PvaCore) -> None:
        src_id = core.graph_model.add_node(DatasetSource())
        extract = NODE_REGISTRY.get("Extract").cls()
        e_id = core.graph_model.add_node(extract)
        edge = core.editing.connect_with_component(src_id, e_id, "x", "scale_theta")
        assert edge is not None
        assert extract.params["component"].value == "scale_theta"

    def test_novel_component_extends_the_domain(self, core: PvaCore) -> None:
        """A stack value-array name outside the static vocabulary is
        admitted; the next interface refresh re-derives the domain."""
        src_id = core.graph_model.add_node(ArraySource())
        transformer = NODE_REGISTRY.get("Log").cls()
        t_id = core.graph_model.add_node(transformer)
        core.editing.connect_with_component(src_id, t_id, "x", "integral")
        assert "integral" in transformer.params["target"].choices
        assert "integral" in (transformer.params["target"].value or ())

    def test_plain_connect_sets_nothing(self, core: PvaCore) -> None:
        src_id = core.graph_model.add_node(ArraySource())
        combiner = NODE_REGISTRY.get("Add").cls()
        c_id = core.graph_model.add_node(combiner)
        assert core.editing.connect_with_component(src_id, c_id, "a", None) is not None
        assert combiner.inputs["a"].component is None


# ---------------------------------------------------------------------------
# BUTTON routing
# ---------------------------------------------------------------------------


class TestButtonRouting:
    def test_only_the_exporter_export_routes(
        self, core: PvaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        exporter_id = core.editing.add_node("CSV Exporter")
        tracer_id = core.editing.add_node("Tracer")
        routed: list[tuple[str, object]] = []
        # GraphEditingController captures the injected ``run_export``
        # hook at construction (dependency injection) -- patch the
        # callable it actually holds, not ``core.dispatch.run_export``.
        monkeypatch.setattr(
            core.editing, "_run_export", lambda nid: routed.append(("export", nid))
        )
        core.editing.request_action(exporter_id, "export")
        core.editing.request_action(tracer_id, "trace_fwd")  # no-op: not a BUTTON
        core.editing.request_action(99999, "anything")  # unknown id: silent no-op
        assert routed == [("export", exporter_id)]
        # The ACTION spawn surface is gone from the dispatch entirely.
        assert not hasattr(core.dispatch, "run_action")
        assert not hasattr(core.dispatch, "on_result_spawned")


# ---------------------------------------------------------------------------
# Copy routing (the pane's Copy / Deep Copy buttons)
# ---------------------------------------------------------------------------


class TestCopyRouting:
    def test_shallow_copy_via_editing(self, core: PvaCore) -> None:
        src_id = core.graph_model.add_node(ArraySource())
        copy_id = core.editing.duplicate_shallow(src_id)
        assert copy_id is not None and copy_id != src_id
        graph = core.graph_model.base
        assert type(graph.node(copy_id)) is ArraySource

    def test_deep_copy_via_editing(self, core: PvaCore) -> None:
        from _pva.base.nodes.snapshot import SnapshotNode

        src_id = core.graph_model.add_node(ArraySource())
        graph = core.graph_model.base
        graph.node(src_id).cache_policy = "always"
        graph.evaluate([src_id])
        snap_id = core.editing.duplicate_deep(src_id)
        assert snap_id is not None
        assert isinstance(graph.node(snap_id), SnapshotNode)


# ---------------------------------------------------------------------------
# Graph action routing (the shared Actions menu: pane dropdown + node
# context menu; ``PvaMainWindow._on_graph_action`` itself needs a
# QApplication, so this exercises the controller-level routing it
# performs -- one ``dispatch.evaluate_now`` per selected id).
# ---------------------------------------------------------------------------


class TestGraphActionRouting:
    def test_group_evaluate_queues_one_one_shot_per_id(
        self, core: PvaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The Actions menu's "evaluate" routes through
        ``dispatch.evaluate_many`` -- one call, N one-shot roots, not
        one ``evaluate_now`` per selected id."""
        a = core.graph_model.add_node(ArraySource())
        b = core.graph_model.add_node(ArraySource())
        core.graph_model.select_many([a, b])
        # A no-op request_pass freezes the one-shot queue before the
        # (synchronous, headless) pass would run and clear it.
        monkeypatch.setattr(
            core.scheduler, "request_pass", lambda generation=None: None
        )
        core.dispatch.evaluate_many(core.graph_model.selection)
        assert core.scheduler._one_shots == [a, b]

    def test_group_copy_and_deep_copy_and_delete_route_through_editing(
        self, core: PvaCore
    ) -> None:
        from _pva.base.nodes.snapshot import SnapshotNode

        a = core.graph_model.add_node(ArraySource())
        b = core.graph_model.add_node(ArraySource())
        graph = core.graph_model.base
        graph.node(a).cache_policy = "always"
        graph.node(b).cache_policy = "always"
        graph.evaluate([a, b])
        core.graph_model.select_many([a, b])

        copies = core.editing.duplicate_shallow_selection()
        assert copies is not None and len(copies) == 2

        snaps = core.editing.duplicate_deep_selection()
        assert snaps is not None and len(snaps) == 2
        assert all(isinstance(graph.node(sid), SnapshotNode) for sid in snaps)

        removed = core.editing.delete_selection()
        assert removed is not None and set(removed) == {a, b}
        assert a not in graph and b not in graph

    def test_group_and_ungroup_route_through_editing(self, core: PvaCore) -> None:
        """SCHEMA "Groups": the Groups menu / shared Actions menu route
        ``"group"`` / ``"ungroup"`` to ``GraphEditingController.
        group_selection`` / ``ungroup_selection`` (``PvaMainWindow.
        _on_graph_action`` itself needs a QApplication -- this exercises
        the controller-level routing it performs)."""
        a = core.graph_model.add_node(ArraySource())
        b = core.graph_model.add_node(ArraySource())
        core.graph_model.select_many([a, b])

        gid = core.editing.group_selection()
        assert gid is not None
        assert core.graph_model.base.group(gid).members == frozenset({a, b})

        ungrouped = core.editing.ungroup_selection()
        assert ungrouped == [gid]
        assert not core.graph_model.base.has_group(gid)

    def test_save_group_routes_the_prompted_name_to_editing(
        self, core: PvaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``PvaMainWindow._on_graph_action("save_group")`` prompts
        (``ask_group_name``) and, given a name, routes it to
        ``GraphEditingController.save_selection_as_template`` -- the
        same controller call the Groups menu's own "Save Group…"
        makes.  ``_on_graph_action`` needs no QApplication for this
        branch beyond the ``self`` it hands ``ask_group_name`` as a
        dialog parent, so it is called unbound on a bare stand-in
        (mirrors the sibling tests' "controller-level routing" note
        above)."""
        import types

        import _pva.app as app_module

        a = core.graph_model.add_node(ArraySource())
        core.graph_model.select_many([a])
        calls: list[str] = []
        monkeypatch.setattr(
            app_module, "ask_group_name", lambda parent: "Prompted Name"
        )
        monkeypatch.setattr(core.editing, "save_selection_as_template", calls.append)
        fake_window = types.SimpleNamespace(core=core)
        app_module.PvaMainWindow._on_graph_action(fake_window, "save_group")
        assert calls == ["Prompted Name"]

    def test_save_group_declines_when_the_prompt_is_cancelled(
        self, core: PvaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import types

        import _pva.app as app_module

        a = core.graph_model.add_node(ArraySource())
        core.graph_model.select_many([a])
        calls: list[str] = []
        monkeypatch.setattr(app_module, "ask_group_name", lambda parent: None)
        monkeypatch.setattr(core.editing, "save_selection_as_template", calls.append)
        fake_window = types.SimpleNamespace(core=core)
        app_module.PvaMainWindow._on_graph_action(fake_window, "save_group")
        assert calls == []

    def test_scene_nudge_reaches_editing_move_selection(
        self, core: PvaCore, qapp
    ) -> None:
        """``PvaMainWindow._make_scene`` connects ``nudgeRequested`` to
        ``editing.move_selection`` -- called unbound on a bare
        stand-in so no full window is built."""
        from unittest.mock import MagicMock

        import _pva.app as app_module

        fake_window = MagicMock()
        fake_window.core = core
        scene = app_module.PvaMainWindow._make_scene(fake_window, core.graph_model)
        node_id = core.graph_model.add_node(ArraySource())
        core.graph_model.node_model(node_id).set_position(0.0, 0.0)
        core.graph_model.select_many([node_id])
        scene.nudgeRequested.emit(1.0, -10.0)
        assert core.graph_model.node_model(node_id).position == (1.0, -10.0)

    def test_scene_port_side_reaches_editing_place_port(
        self, core: PvaCore, qapp, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``_make_scene`` connects ``portSideRequested`` to
        ``editing.place_port``."""
        from unittest.mock import MagicMock

        import _pva.app as app_module

        calls: list[tuple] = []
        monkeypatch.setattr(
            core.editing, "place_port", lambda *args: calls.append(args) or True
        )
        fake_window = MagicMock()
        fake_window.core = core
        scene = app_module.PvaMainWindow._make_scene(fake_window, core.graph_model)
        scene.portSideRequested.emit(7, "input", "x", "top")
        assert calls == [(7, "input", "x", "top")]

    def test_order_action_routes_to_scene_restack(
        self, core: PvaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """SCHEMA, "Groups" -- Stacking order: any of the four
        ``ORDER_ACTIONS`` keys routes straight to ``GraphScene.restack``
        -- ``_on_graph_action`` needs no QApplication for this branch,
        so it is called unbound on a bare stand-in (mirrors the
        "Save Group…" tests above)."""
        import types

        import _pva.app as app_module

        calls: list[str] = []
        fake_scene = types.SimpleNamespace(restack=calls.append)
        fake_window = types.SimpleNamespace(core=core, scene=fake_scene)
        app_module.PvaMainWindow._on_graph_action(fake_window, "send_to_front")
        assert calls == ["send_to_front"]

    def test_run_action_calls_dispatch_request_pass_regardless_of_switch(
        self, core: PvaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """"Run Graph" is explicit (SCHEMA "Auto execution"): it calls
        ``dispatch.request_pass`` directly, whether Auto execution is
        on or off -- ``_on_graph_action`` needs no QApplication for
        this branch, so it is called unbound on a bare stand-in
        (mirrors the "Save Group…" tests above)."""
        import types

        import _pva.app as app_module

        calls: list[str] = []
        monkeypatch.setattr(
            core.dispatch, "request_pass", lambda: calls.append("pass")
        )
        fake_window = types.SimpleNamespace(core=core)
        core.viewport_ctrl.auto_evaluate = False
        app_module.PvaMainWindow._on_graph_action(fake_window, "run")
        assert calls == ["pass"]
        core.viewport_ctrl.auto_evaluate = True
        app_module.PvaMainWindow._on_graph_action(fake_window, "run")
        assert calls == ["pass", "pass"]


# ---------------------------------------------------------------------------
# pass_payload_feed (the vanishing nested-payload-box fix; graph-only,
# no core/scene needed)
# ---------------------------------------------------------------------------


class TestPassPayloadFeed:
    def _summary(self) -> PayloadSummary:
        return PayloadSummary(kind="array", caption="array")

    def test_evaluated_with_summary_is_fed(self) -> None:
        graph = Graph()
        src = ArraySource()
        graph.add_node(src)
        summary = self._summary()
        result = PassResult(evaluated=[src.id], summaries={src.id: summary})
        feed = pass_payload_feed(result, graph)
        assert feed[src.id] is summary

    def test_evaluated_none_summary_clears(self) -> None:
        graph = Graph()
        src = ArraySource()
        graph.add_node(src)
        result = PassResult(evaluated=[src.id], summaries={src.id: None})
        feed = pass_payload_feed(result, graph)
        assert src.id in feed
        assert feed[src.id] is None

    def test_evaluated_absent_everywhere_is_skipped(self) -> None:
        # No summaries entry (override seam fed none), no root payload,
        # and the node has no cache: absent from the feed -- never fed
        # None for missing information.
        graph = Graph()
        src = ArraySource()
        graph.add_node(src)
        assert not src.has_cache
        result = PassResult(evaluated=[src.id])
        feed = pass_payload_feed(result, graph)
        assert src.id not in feed

    def test_evaluated_absent_from_summaries_falls_back_to_root_payload(
        self,
    ) -> None:
        graph = Graph()
        src = ArraySource()
        graph.add_node(src)
        payload = Array(np.array([1.0, 2.0, 3.0]))
        result = PassResult(evaluated=[src.id], root_payloads={src.id: payload})
        feed = pass_payload_feed(result, graph)
        assert feed[src.id].kind == "array"

    def test_cache_hit_root_is_summarized(self) -> None:
        graph = Graph()
        src = ArraySource()
        graph.add_node(src)
        payload = Array(np.array([1.0, 2.0, 3.0]))
        result = PassResult(root_payloads={src.id: payload})  # not evaluated
        feed = pass_payload_feed(result, graph)
        assert feed[src.id].kind == "array"

    def test_node_not_in_graph_is_dropped_by_the_caller(self) -> None:
        # pass_payload_feed itself does not filter a summaries-sourced
        # entry by graph membership -- that filtering is the caller's
        # job (``_refresh_component_boxes``: ``if nid in graph: ...``).
        graph = Graph()
        summary = self._summary()
        result = PassResult(evaluated=[999], summaries={999: summary})
        feed = pass_payload_feed(result, graph)
        assert 999 in feed
        filtered = {nid: s for nid, s in feed.items() if nid in graph}
        assert 999 not in filtered


# ---------------------------------------------------------------------------
# Session round trip through the assembled core
# ---------------------------------------------------------------------------


class TestSessionRoundTrip:
    def test_save_load_rebinds_everything(self, core: PvaCore, tmp_path) -> None:
        graph = core.graph_model.base
        reader_id = core.editing.add_node("MAS File")
        graph.node(reader_id).params.set("path", "/tmp/nonexistent_rho002.h5")
        read_id = core.editing.add_node("Read")
        plot_id = core.editing.add_node("Plot")
        assert core.editing.request_connect(reader_id, read_id, "reader")
        assert core.editing.request_connect(read_id, plot_id, "in")
        # Hidden plot: the load-time Rule 7 pass then has no demand
        # roots, so no evaluation of the (nonexistent) file is attempted.
        graph.node(plot_id).params.set("show", False)
        old_ids = {n.id for n in graph.nodes()}
        old_edge_count = len(graph.data_edges())

        replaced: list[object] = []
        core.on_graph_replaced = replaced.append

        path = core.session.save(tmp_path / "roundtrip.pyv")
        assert path is not None

        loaded = core.session.load(path)
        assert loaded is not None
        fresh = loaded[0]

        # Everything rebound to the fresh model / graph.
        assert core.graph_model is fresh
        assert core.session.graph_model is fresh
        assert core.editing.graph_model is fresh
        assert core.uinput.graph_model is fresh
        assert core.scheduler.graph is fresh.base
        assert core.metrics_model.base is fresh.base  # fresh MetricsModel
        assert core.dispatch.metrics_model is core.metrics_model
        assert replaced == [fresh]

        # The recipe reproduced: ids verbatim, edges intact, params kept.
        assert {n.id for n in fresh.base.nodes()} == old_ids
        assert len(fresh.base.data_edges()) == old_edge_count
        assert (
            fresh.base.node(reader_id).params["path"].value
            == "/tmp/nonexistent_rho002.h5"
        )

    def test_viewport_hooks_round_trip_through_save_and_load(
        self, core: PvaCore, tmp_path
    ) -> None:
        from _pva.base.session import ViewportCamera

        pid = core.session.ensure_main_plotter()
        vc = ViewportCamera(
            pid,
            {
                "position": [1.0, 2.0, 3.0],
                "focal": [0.0, 0.0, 0.0],
                "up": [0.0, 0.0, 1.0],
                "view_angle": 30.0,
                "parallel": False,
            },
            "los",
            True,
            None,
        )
        core.session.collect_viewports = lambda: [vc]
        restored: list[tuple] = []
        core.session.restore_viewports = lambda entries: restored.append(tuple(entries))
        path = core.session.save(tmp_path / "views.pyv")
        assert path is not None
        assert core.session.load(path) is not None
        assert restored == [(vc,)]

    def test_edits_on_the_loaded_graph_reach_the_dispatch(
        self, core: PvaCore, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Scene-less listeners (the core's nodeDirtied handler) follow
        the replacement: an edit on the loaded graph still triggers."""
        reader_id = core.editing.add_node("MAS File")
        path = core.session.save(tmp_path / "listeners.pyv")
        loaded = core.session.load(path)
        assert loaded is not None
        requested: list[str] = []
        monkeypatch.setattr(
            core.viewport_ctrl, "request_pass", lambda: requested.append("edit")
        )
        core.viewport_ctrl.auto_evaluate = True
        core.graph_model.base.node(reader_id).params.set("path", "/tmp/new.h5")
        assert requested

    def test_load_pass_trigger_gated_by_auto_execution(
        self, core: PvaCore, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``build_core`` wires ``session.pass_trigger`` to
        ``viewport_ctrl.request_auto_pass``, not straight to
        ``dispatch.request_pass`` (SCHEMA, "Auto execution"): a session
        load requests no pass while the switch is off, and one while
        it is on."""
        path = core.session.save(tmp_path / "gated.pyv")
        assert path is not None
        requested: list[str] = []
        monkeypatch.setattr(
            core.viewport_ctrl, "request_pass", lambda: requested.append("pass")
        )
        core.viewport_ctrl.auto_evaluate = False
        assert core.session.load(path) is not None
        assert requested == []
        core.viewport_ctrl.auto_evaluate = True
        requested.clear()  # discard the turning-on catch-up pass
        assert core.session.load(path) is not None
        assert requested == ["pass"]


# ---------------------------------------------------------------------------
# Viewport node cleanup on delete / session-load graph replacement
# ---------------------------------------------------------------------------


class TestViewportNodeCleanup:
    def test_delete_drops_the_actor(self, core: PvaCore) -> None:
        """``GraphModel.remove_node`` fires ``nodeRemoved``, wired (in
        ``build_core``) to ``PvaCore._on_node_removed`` -> the
        viewport's ``drop_node`` (SCHEMA Rule 6: delete drops the
        actor)."""
        fake = RecordingViewport()
        core.viewport_ctrl.viewport = fake
        src_id = core.graph_model.add_node(ArraySource())
        core.graph_model.remove_node(src_id)
        assert fake.dropped == [src_id]

    def test_graph_replacement_clears_scene_and_rewires_removal(
        self, core: PvaCore, tmp_path
    ) -> None:
        """A session load replaces the graph: ``_on_graph_replaced``
        clears the old scene's actors and re-connects ``nodeRemoved``
        on the fresh model, exactly as it already re-connects
        ``nodeDirtied``."""
        fake = RecordingViewport()
        core.viewport_ctrl.viewport = fake
        core.editing.add_node("Array")
        path = core.session.save(tmp_path / "cleanup.pyv")
        assert path is not None

        loaded = core.session.load(path)
        assert loaded is not None
        assert fake.cleared == 1  # the old scene's actors were dropped

        fresh_id = core.editing.add_node("Array")
        core.graph_model.remove_node(fresh_id)
        assert fake.dropped == [fresh_id]  # re-wired on the fresh model

    def test_edge_added_rewired_on_graph_replacement(
        self, core: PvaCore, tmp_path
    ) -> None:
        """``edgeAdded`` is connected to the viewport controller's
        ``on_edge_added`` after a session load too, exactly like
        ``nodeDirtied``/``nodeRemoved``/``edgeRemoved`` above -- an
        event holder wired to the *fresh* graph's Plotter must still
        re-arm its viewport."""
        from _pva.base.nodes.holders import PickPointHolder

        fake = RecordingViewport()
        core.viewport_ctrl.viewport = fake
        path = core.session.save(tmp_path / "rewire.pyv")
        assert path is not None
        loaded = core.session.load(path)
        assert loaded is not None

        main_id = core.graph_model.base.main_plotter_id
        holder_id = core.graph_model.add_node(PickPointHolder())
        core.graph_model.connect(main_id, holder_id, "event", src_port="pick_point")
        core.graph_model.base.node(holder_id).params.set("active", True)
        assert fake.pick_mode is not None
        assert fake.pick_mode[0] == "point"

    def test_stale_commit_for_a_deleted_root_is_dropped(self, core: PvaCore) -> None:
        """A root deleted while its pass was in flight commits nothing:
        without the in-graph guard the stale RenderSpec would resurrect
        an actor ``drop_node`` already removed, with nothing left to
        ever remove it."""
        fake = RecordingViewport()
        core.viewport_ctrl.viewport = fake
        src_id = core.graph_model.add_node(ArraySource())
        core.graph_model.remove_node(src_id)
        spec = RenderSpec(node_id=src_id, call="add_points", data=None)
        core.viewport_ctrl.on_commit(src_id, spec)
        assert fake.executed == []  # guarded: never reaches the viewport


# ---------------------------------------------------------------------------
# The Plotter: main-Plotter lifecycle, per-Plotter viewport routing,
# demand-root wiring requirement, and interaction events
# (SCHEMA § Plotter)
# ---------------------------------------------------------------------------


class TestMainPlotterLifecycle:
    def test_a_fresh_session_auto_creates_the_main_plotter(self, core: PvaCore) -> None:
        graph = core.graph_model.base
        pid = core.session.main_plotter_id()
        assert pid is not None
        assert isinstance(graph.node(pid), PlotterNode)

    def test_load_auto_creates_a_main_plotter_when_the_file_has_none(
        self, core: PvaCore, tmp_path
    ) -> None:
        from _pva.base.session import save_session

        # A bare graph (no Plotter at all) saved directly through base,
        # bypassing the app layer's auto-create.
        bare = Graph()
        path = save_session(bare, tmp_path / "no_plotter.pyv")

        loaded = core.session.load(path)
        assert loaded is not None
        pid = core.session.main_plotter_id()
        assert pid is not None
        assert isinstance(core.graph_model.base.node(pid), PlotterNode)

    def test_deleting_the_main_plotter_is_refused(self, core: PvaCore) -> None:
        pid = core.session.main_plotter_id()
        removed = core.editing.confirm_delete(pid)
        assert removed is None
        assert pid in core.graph_model.base
        assert errors(core)

    def test_deleting_an_extra_plotter_is_allowed(self, core: PvaCore) -> None:
        extra_id = core.graph_model.add_node(XYZPlotterNode())
        removed = core.editing.confirm_delete(extra_id)
        assert removed == [extra_id]
        assert extra_id not in core.graph_model.base


class _StubViewportHost:
    """The minimal ``ViewportHost`` surface ``ViewportManager`` touches --
    the constructor takes a host instead of driving ``QMainWindow``
    dock-area methods on the top-level window directly."""

    def __init__(self) -> None:
        self.docks: dict[int, object] = {}


class TestViewportManagerAttributePath:
    def test_viewport_controller_has_every_attribute_the_manager_touches(
        self, core: PvaCore
    ) -> None:
        """Regression guard: ``ViewportManager._add`` / ``_drop``
        read ``viewport_ctrl.graph_model`` / ``.viewports`` and call
        ``.apply_plotter_settings`` -- construct it with the real
        controller ``build_core`` wires and assert every attribute path
        it uses actually exists (the bug: it used to reach for
        ``core.viewports`` / ``core.apply_plotter_settings``, neither of
        which exist on ``PvaCore`` any more)."""
        manager = ViewportManager(None, core.viewport_ctrl, _StubViewportHost())
        vc = core.viewport_ctrl
        assert hasattr(vc, "graph_model")
        assert hasattr(vc.graph_model, "base")
        assert hasattr(vc.graph_model, "node_model")
        assert hasattr(vc, "viewports")
        assert isinstance(vc.viewports, dict)
        assert hasattr(vc, "apply_plotter_settings")
        assert callable(vc.apply_plotter_settings)
        assert manager.docks == {}  # constructs cleanly, no dock yet


@pytest.mark.gui
class TestViewportManagerDockFrame:
    """``ViewportManager._add`` passes the extra Plotter node's own
    ``frame`` to a freshly constructed dock viewport -- ``docks.py``'s
    ``PlotViewport(window, frame=node.frame)`` call.  The real
    ``PlotViewport`` cannot be constructed headless (it builds a live
    ``QtPlot3d``, which segfaults even under an offscreen
    ``QApplication``), so this monkeypatches ``views.docks.PlotViewport``
    with a pyvista-free ``QWidget`` recorder -- everything else (the real
    ``ViewportHost``, ``ViewportManager``/``ViewportController``) stays
    production code.

    Docks live in a real ``ViewportHost`` (a nested ``QMainWindow``)
    rather than directly in the top-level ``QMainWindow`` --
    ``manager.docks`` == ``host.docks``, and a synced extra is tabified
    with the host's permanent main dock."""

    @staticmethod
    def _fake_plot_viewport(monkeypatch) -> list[str]:
        import _pva.views.docks as docks_mod
        from PySide6.QtWidgets import QWidget

        frames: list[str] = []

        class _FakeViewport(QWidget):
            def __init__(self, parent=None, *, frame: str = "cartesian") -> None:
                super().__init__(parent)
                self.frame = frame
                frames.append(frame)

            def set_mode_hint(self, text) -> None:
                pass

            def set_pick_chords(self, chords) -> None:
                pass

            def enable_camera_events(self, callback) -> None:
                pass

            def disable_camera_events(self) -> None:
                pass

            def set_background(self, color) -> None:
                pass

            def set_show_axes(self, show: bool) -> None:
                pass

            def set_show_sun(self, show: bool) -> None:
                pass

            def set_grid_lines(self, spec) -> None:
                pass

            def set_depth_peeling(self, enabled, peels, occlusion_ratio) -> None:
                pass

            def set_frame(self, frame: str) -> None:
                self.frame = frame

        monkeypatch.setattr(docks_mod, "PlotViewport", _FakeViewport)
        return frames

    @staticmethod
    def _build_host(window):
        from PySide6.QtWidgets import QWidget

        from _pva.views.viewport_host import ViewportHost

        return ViewportHost(QWidget(), window)

    @staticmethod
    def _close(window, qapp) -> None:
        """Explicit, deterministic teardown -- mirrors ``test_pane_docks.
        py``'s ``_close``: ``ViewportHost`` installs itself as its own
        event filter and schedules tab-bar polish via ``QTimer.
        singleShot(0, ...)`` on every dock add/remove, so a window left
        merely ``close()``d (not destroyed) can leave a pending polish
        callback that fires later, against an already-deleted host, in
        an entirely unrelated test (probed: crashed ``test_canvas.py``
        with a stale callback from this class's own tests before this
        fix)."""
        window.close()
        window.deleteLater()
        qapp.processEvents()

    def test_extra_rtp_plotter_docks_with_spherical_frame(
        self, core: PvaCore, qapp, monkeypatch
    ) -> None:
        from PySide6.QtWidgets import QMainWindow

        from _pva.base.nodes.plotter import RTPPlotterNode

        frames = self._fake_plot_viewport(monkeypatch)
        window = QMainWindow()
        host = self._build_host(window)
        try:
            manager = ViewportManager(window, core.viewport_ctrl, host)
            extra_id = core.graph_model.add_node(RTPPlotterNode())
            manager.sync()
            assert frames == ["spherical"]
            assert core.viewport_ctrl.viewports[extra_id].frame == "spherical"
        finally:
            self._close(window, qapp)

    def test_extra_xyz_plotter_docks_with_cartesian_frame(
        self, core: PvaCore, qapp, monkeypatch
    ) -> None:
        from PySide6.QtWidgets import QMainWindow

        frames = self._fake_plot_viewport(monkeypatch)
        window = QMainWindow()
        host = self._build_host(window)
        try:
            manager = ViewportManager(window, core.viewport_ctrl, host)
            extra_id = core.graph_model.add_node(XYZPlotterNode())
            manager.sync()
            assert frames == ["cartesian"]
            assert core.viewport_ctrl.viewports[extra_id].frame == "cartesian"
        finally:
            self._close(window, qapp)

    def test_extra_plotter_dock_has_an_object_name(
        self, core: PvaCore, qapp, monkeypatch
    ) -> None:
        # QMainWindow.saveState (PaneDocks.save_layout on quit) warns
        # "'objectName' not set for QDockWidget" for every unnamed dock --
        # the extra Plotter docks were the only unnamed ones.
        from PySide6.QtWidgets import QMainWindow

        self._fake_plot_viewport(monkeypatch)
        window = QMainWindow()
        host = self._build_host(window)
        try:
            manager = ViewportManager(window, core.viewport_ctrl, host)
            extra_id = core.graph_model.add_node(XYZPlotterNode())
            manager.sync()
            assert manager.docks[extra_id].objectName() == f"plotter_{extra_id}"
        finally:
            self._close(window, qapp)

    def test_extra_plotter_dock_is_found_in_the_host_tabified_with_main(
        self, core: PvaCore, qapp, monkeypatch
    ) -> None:
        from PySide6.QtWidgets import QMainWindow

        self._fake_plot_viewport(monkeypatch)
        window = QMainWindow()
        host = self._build_host(window)
        try:
            manager = ViewportManager(window, core.viewport_ctrl, host)
            extra_id = core.graph_model.add_node(XYZPlotterNode())
            manager.sync()
            dock = host.docks[extra_id]
            assert dock is manager.docks[extra_id]
            assert dock in host.tabifiedDockWidgets(host.main_dock)
        finally:
            self._close(window, qapp)


class TestPerPlotterViewportRouting:
    def _wired_plot(self, core: PvaCore, plotter_id: int) -> tuple[int, int]:
        src_id = core.graph_model.add_node(ArraySource())
        plot_id = core.graph_model.add_node(StubPlot())
        core.graph_model.connect(src_id, plot_id, "in")
        core.graph_model.connect(plot_id, plotter_id, "scene")
        return src_id, plot_id

    def test_demand_root_requires_plotter_wiring(self, core: PvaCore) -> None:
        fake = RecordingViewport()
        core.viewport_ctrl.viewport = fake
        src_id = core.graph_model.add_node(ArraySource())
        plot_id = core.graph_model.add_node(StubPlot())
        core.graph_model.connect(src_id, plot_id, "in")  # never wired to a Plotter
        core.dispatch.request_pass()
        assert fake.executed == []

    def test_commits_route_to_the_right_viewport_per_plotter(
        self, core: PvaCore
    ) -> None:
        main_fake = RecordingViewport()
        core.viewport_ctrl.viewport = main_fake
        main_id = core.session.main_plotter_id()
        extra_id = core.graph_model.add_node(XYZPlotterNode())
        extra_fake = RecordingViewport()
        core.viewport_ctrl.viewports[extra_id] = extra_fake

        self._wired_plot(core, main_id)
        self._wired_plot(core, extra_id)
        core.dispatch.request_pass()

        assert len(main_fake.executed) == 1
        assert len(extra_fake.executed) == 1

    def test_extra_plotter_with_no_registered_viewport_commits_nothing(
        self, core: PvaCore
    ) -> None:
        core.viewport_ctrl.viewport = RecordingViewport()
        extra_id = core.graph_model.add_node(XYZPlotterNode())
        self._wired_plot(core, extra_id)  # no core.viewport_ctrl.viewports[extra_id]
        core.dispatch.request_pass()  # must not raise

    def test_disconnecting_a_plot_drops_its_actor(self, core: PvaCore) -> None:
        fake = RecordingViewport()
        core.viewport_ctrl.viewport = fake
        main_id = core.session.main_plotter_id()
        _, plot_id = self._wired_plot(core, main_id)
        core.dispatch.request_pass()
        assert len(fake.executed) == 1

        core.editing.request_disconnect(main_id, "scene", src=plot_id)
        assert fake.dropped == [plot_id]


class TestEmitPlotterEvent:
    def test_emit_plotter_event_reaches_an_accumulator(self, core: PvaCore) -> None:
        from _pva.base.nodes.accumulator import AccumulatorNode
        from astropy import units as u

        from _pva.base import StackDataset

        main_id = core.session.main_plotter_id()
        accumulator_id = core.graph_model.add_node(AccumulatorNode())
        core.graph_model.connect(main_id, accumulator_id, "x", src_port="pick_point")
        stack = StackDataset(
            u.Quantity([1.0], u.R_sun),
            u.Quantity([0.0], u.rad),
            u.Quantity([0.0], u.rad),
        )
        core.viewport_ctrl.emit_plotter_event(main_id, "pick_point", stack)
        node = core.graph_model.base.node(main_id)
        assert node.event_payload("pick_point") is stack
        assert core.graph_model.base.node(accumulator_id).dirty

    def test_emit_plotter_event_requests_a_pass_when_auto_evaluate(
        self, core: PvaCore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        core.viewport_ctrl.auto_evaluate = True
        calls: list[str] = []
        monkeypatch.setattr(
            core.viewport_ctrl, "request_pass", lambda: calls.append("event")
        )
        main_id = core.session.main_plotter_id()
        core.viewport_ctrl.emit_plotter_event(main_id, "pick_point", object())
        assert calls == ["event"]

    def test_emit_plotter_event_on_unknown_id_is_a_noop(self, core: PvaCore) -> None:
        core.viewport_ctrl.emit_plotter_event(
            999999, "pick_point", object()
        )  # must not raise


class TestInitialGeometry:
    """``PvaMainWindow._apply_initial_geometry`` -- the deferred resize
    and layout restore; the window itself cannot be built offscreen, so
    the method is called unbound on a stand-in and the constructor is
    checked at source level."""

    def test_resizes_then_restores_layout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from unittest.mock import MagicMock

        import _pva.app as app_module

        monkeypatch.setattr(app_module.shiboken6, "isValid", lambda obj: True)
        window = MagicMock()
        app_module.PvaMainWindow._apply_initial_geometry(window)
        assert window.mock_calls[0] == (
            "resize",
            (
                int(app_module.APP["window_width"]),
                int(app_module.APP["window_height"]),
            ),
            {},
        )
        assert window.mock_calls[1:] == [("pane_docks.restore_layout", (), {})]
        window.pane_docks.restore_layout.assert_called_once_with()

    def test_constructor_defers_the_geometry_step(self) -> None:
        import inspect

        import _pva.app as app_module

        source = inspect.getsource(app_module.PvaMainWindow.__init__)
        assert "QTimer.singleShot(0, self._apply_initial_geometry)" in source
        assert "self.pane_docks.restore_layout()" not in source
        assert "self.resize(" not in source

    def test_invalid_window_is_left_untouched(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from unittest.mock import MagicMock

        import _pva.app as app_module

        monkeypatch.setattr(app_module.shiboken6, "isValid", lambda obj: False)
        window = MagicMock()
        app_module.PvaMainWindow._apply_initial_geometry(window)
        assert window.mock_calls == []


# ---------------------------------------------------------------------------
# Full-window smoke (QApplication-gated; expected to skip headless)
# ---------------------------------------------------------------------------


@pytest.mark.gui
class TestWindowSmoke:
    def test_window_constructs_under_qapplication(self, qapp) -> None:
        from _pva.app import build_app

        window, core = build_app(show=False)
        try:
            assert window.scene is not None
            assert window.graph_view.scene() is window.scene
            assert core.viewport_ctrl.viewport is window.viewport
            assert window.parameter_pane is not None
            assert window.terminal_pane is not None
            assert window.metrics_pane is not None
            assert core.viewport_ctrl.auto_evaluate is True
        finally:
            window.close()

    def test_first_show_starts_the_worker_then_runs_the_callbacks(self, qapp) -> None:
        from _pva.app import build_app

        window, core = build_app(show=False)
        seen: list[bool] = []
        window.on_first_shown.append(lambda: seen.append(window._worker_started))
        try:
            window.show()
            window.hide()
            window.show()  # callbacks run on the first show only
            assert seen == [True]
        finally:
            window.close()

    def test_auto_switch_starts_on_and_toggles_through_the_hook(self, qapp) -> None:
        """The Canvas tab's Auto switch starts checked (Auto execution
        is on at every launch); toggling it flips ``viewport_ctrl.
        auto_evaluate``, and setting the controller's switch directly
        back-syncs the widget through ``on_auto_evaluate_changed``."""
        from _pva.app import build_app

        window, core = build_app(show=False)
        try:
            assert window.canvas_tab.auto_switch.isChecked() is True
            window.canvas_tab.auto_switch.setChecked(False)
            assert core.viewport_ctrl.auto_evaluate is False
            assert window.canvas_tab.auto_switch.isChecked() is False
            core.viewport_ctrl.set_auto_evaluate(True)
            assert window.canvas_tab.auto_switch.isChecked() is True
        finally:
            window.close()

    def test_pane_docks_default_arrangement(self, qapp) -> None:
        """The five panes are real ``QDockWidget``s in the bottom dock
        area -- Parameters | Terminal | one tab group (Metrics / Canvas /
        Camera, Metrics current) -- ``PaneDocks`` (``views/pane_docks.py``)."""
        from PySide6.QtCore import Qt

        from _pva.app import build_app
        from _pva.views.pane_docks import active_pane_keys

        window, _core = build_app(show=False)
        try:
            docks = window.pane_docks.docks
            assert tuple(docks) == active_pane_keys()
            assert len(docks) == 5
            for dock in docks.values():
                assert (
                    window.dockWidgetArea(dock)
                    == Qt.DockWidgetArea.BottomDockWidgetArea
                )
            metrics, canvas, camera = docks["metrics"], docks["canvas"], docks["camera"]
            assert set(window.tabifiedDockWidgets(metrics)) == {canvas, camera}
            assert window.tabifiedDockWidgets(docks["parameters"]) == []

            assert docks["parameters"].widget() is window.parameter_pane
            assert docks["terminal"].widget() is window.terminal_pane
            assert docks["metrics"].widget() is window.metrics_pane
            assert docks["canvas"].widget() is window.canvas_tab
            assert docks["camera"].widget() is window.camera_tab
        finally:
            window.close()

    def test_upper_splitter_is_the_central_widget(self, qapp) -> None:
        """The lower strip has no ``QSplitter`` -- ``upper_splitter``
        (canvas | viewport host) is the whole central widget, with no
        wrapping ``main_splitter``.

        The splitter's second widget is ``window.viewport_host`` (the
        ``ViewportHost``), not the fixed ``PlotViewport`` directly --
        the main viewport lives inside it as the host's permanent main
        dock's widget."""
        from _pva.app import build_app

        window, _core = build_app(show=False)
        try:
            assert window.centralWidget() is window.upper_splitter
            assert window.upper_splitter.widget(1) is window.viewport_host
            assert window.viewport_host.main_dock.widget() is window.viewport
            assert not hasattr(window, "main_splitter")
            assert not hasattr(window, "canvas_bar")
        finally:
            window.close()

    def test_help_menu_opens_docs_and_logs(self, qapp, monkeypatch) -> None:
        """Help is the last menu; PyVisual Help opens ``DOCS_URL``, Report
        an Issue… opens ``FEEDBACK_URL`` and File ▸ Browse Templates… opens
        ``TEMPLATES_URL`` through the ``open_external_url`` seam, logging a
        ``help`` line."""
        from _pva.app import build_app
        from _pva.views import menus
        from _pva.views.branding import DOCS_URL, FEEDBACK_URL, TEMPLATES_URL

        opened: list[str] = []
        monkeypatch.setattr(menus, "open_external_url", lambda url: opened.append(url) or True)
        window, core = build_app(show=False)
        try:
            assert window.menuBar().actions()[-1].menu() is window.help_menu
            help_actions = [a for a in window.help_menu.actions() if not a.isSeparator()]
            assert [a.text() for a in help_actions] == ["PyVisual Help", "Report an Issue…"]
            help_actions[0].trigger()
            help_actions[1].trigger()
            browse = next(
                a for a in window.file_menu.actions() if a.text() == "Browse Templates…"
            )
            browse.trigger()
            assert opened == [DOCS_URL, FEEDBACK_URL, TEMPLATES_URL]
            records = list(core.terminal_model.records())
            assert any(
                r.source == "help" and r.message == f"opened {DOCS_URL}" for r in records
            )
            assert any(
                r.source == "help" and r.message == f"opened {FEEDBACK_URL}" for r in records
            )
        finally:
            window.close()

    def test_six_panes_with_the_sonification_feature(self, qapp, sonification) -> None:
        """With the feature on the Audio pane joins the Metrics tab group
        and the startup terminal line notes the feature."""
        from _pva.app import build_app
        from _pva.views.pane_docks import PANE_KEYS

        window, core = build_app(show=False)
        try:
            docks = window.pane_docks.docks
            assert tuple(docks) == PANE_KEYS
            assert window.pane_docks.audio_pane is not None
            assert docks["audio"] in window.tabifiedDockWidgets(docks["metrics"])
            assert any(
                r.source == "features" and r.message == "Sonification features enabled"
                for r in core.terminal_model.records()
            )
        finally:
            window.close()

    def test_no_audio_pane_by_default(self, qapp) -> None:
        from _pva.app import build_app

        window, core = build_app(show=False)
        try:
            assert window.pane_docks.audio_pane is None
            assert not any(r.source == "features" for r in core.terminal_model.records())
        finally:
            window.close()

    def test_feature_toggle_shortcut_flips_the_features_file(
        self, qapp, monkeypatch
    ) -> None:
        """The hidden chord, once confirmed, writes ``features.yaml`` and
        applies the change to the running window."""
        from _pva import app as app_module
        from _pva.base.features import SONIFICATION, load_features
        from _pva.views import feature_toggle

        asked: list[bool] = []
        monkeypatch.setattr(
            feature_toggle,
            "confirm_toggle",
            lambda _parent, turning_on: (asked.append(turning_on), True)[1],
        )
        window, core = app_module.build_app(show=False)
        try:
            assert load_features() == {}
            window._feature_shortcut.activated.emit()
            assert load_features() == {SONIFICATION: True}
            assert asked == [True]
            assert "audio" in window.pane_docks.docks
            assert any(
                r.source == "features" and r.message.startswith("Sonification features on")
                for r in core.terminal_model.records()
            )
            window._feature_shortcut.activated.emit()
            assert load_features() == {SONIFICATION: False}
            assert asked == [True, False]
            assert "audio" not in window.pane_docks.docks
        finally:
            window.close()

    def test_view_menu_present(self, qapp) -> None:
        """The Favorites menu follows Groups and the View menu sits
        between Favorites and Macros in the menu bar."""
        from _pva.app import build_app

        window, _core = build_app(show=False)
        try:
            titles = [action.text() for action in window.menuBar().actions()]
            assert titles == [
                "File",
                "Edit",
                "Nodes",
                "Groups",
                "Favorites",
                "View",
                "Macros",
                "Help",
            ]
            assert window.view_menu.title() == "View"
            assert window.favorites_menu.title() == "Favorites"
            assert window.favorites is window.quick_add._favorites
        finally:
            window.close()

    def test_saved_camera_views_are_shared(self, qapp, pva_home) -> None:
        """One ``CameraViews`` store reaches the Camera tab, the Animate
        controller, and the Export submenu; the tab's → Node button is the
        editing controller's ``add_camera_node``."""
        from _pva.app import build_app
        from _pva.base.camera_views import CameraViews

        window, core = build_app(show=False)
        try:
            assert isinstance(window.camera_views, CameraViews)
            assert window.camera_tab._camera_views is window.camera_views
            assert core.animate._camera_views is window.camera_views
            assert window.export_menu._camera_views is window.camera_views
            assert window.camera_tab._make_camera_node == core.editing.add_camera_node
        finally:
            window.close()

    def test_canvas_tab_follows_selection_after_session_load(
        self, qapp, tmp_path
    ) -> None:
        """``PaneDocks.rebind`` fixes a latent bug -- the
        predecessor ``CanvasBar`` was never rebound on a session load,
        so its ``selectionChanged`` wiring stayed pointed at the stale
        ``GraphModel``.  After a load, the Canvas tab must react to the
        *fresh* model's selection."""
        from _pva.app import build_app

        window, core = build_app(show=False)
        try:
            array_id = core.editing.add_node("Array")
            path = core.session.save(tmp_path / "canvas_tab_rebind.pyv")
            assert path is not None
            loaded = core.session.load(path)
            assert loaded is not None
            fresh = loaded[0]
            assert window.core.graph_model is fresh

            fresh.node_model(array_id).set_position(42.0, 7.0)
            fresh.select(array_id)
            assert window.canvas_tab.x_spin.value() == 42.0
            assert window.canvas_tab.y_spin.value() == 7.0
        finally:
            window.close()

    def test_stage_hook_called_at_every_construction_stage(self, qapp) -> None:
        """``build_app``'s ``stage_hook`` (``PvaSplash.tick`` in the
        real startup path) fires after every major construction stage
        -- ``build_core``, canvas/viewport, the lower strip, layout,
        menus, core wiring, and the initial viewport sync."""
        from _pva.app import build_app

        calls: list[None] = []
        window, _core = build_app(show=False, stage_hook=lambda: calls.append(None))
        try:
            assert len(calls) >= 6
        finally:
            window.close()


class TestLiveSonificationToggle:
    """The sonification switch applied to a running window (needs a real
    ``build_app``)."""

    def test_pass_forwarder_reaches_a_pane_added_later(self, qapp, monkeypatch) -> None:
        from _pva.app import build_app
        from _pva.views.audio_pane import AudioPane

        window, _core = build_app(show=False)
        seen: list[tuple] = []
        monkeypatch.setattr(
            AudioPane, "pass_completed", lambda self, result, roots: seen.append((result, roots))
        )
        try:
            docks = window.pane_docks
            assert docks.audio_pane is None
            docks.audio_pass_completed("r0", ())  # absent pane: a no-op
            assert seen == []
            docks.set_pane_enabled("audio", True)
            docks.audio_pass_completed("r1", (1,))
            assert seen == [("r1", (1,))]
            docks.set_pane_enabled("audio", False)
            docks.audio_pass_completed("r2", ())
            assert seen == [("r1", (1,))]
        finally:
            window.close()

    def test_apply_sonification_follows_the_whole_window(self, qapp) -> None:
        from _pva.app import build_app
        from _pva.base.features import sonification_enabled
        from _pva.views.feature_toggle import apply_sonification

        window, _core = build_app(show=False)
        try:
            assert sonification_enabled() is False
            assert "audio" not in window.pane_docks.docks
            apply_sonification(window, True)
            assert sonification_enabled() is True
            assert "audio" in window.pane_docks.docks
            assert "Audio" in [a.text() for a in window.view_menu.actions()]
            assert "Sonification" in {
                a.text() for a in window.add_menu.actions() if a.menu() is not None
            }
            assert window.canvas_tab.sonification_button.isVisibleTo(window.canvas_tab)
            assert window.windowTitle().endswith(" · Sonification")
            apply_sonification(window, False)
            assert "audio" not in window.pane_docks.docks
            assert "Audio" not in [a.text() for a in window.view_menu.actions()]
            assert not window.canvas_tab.sonification_button.isVisibleTo(
                window.canvas_tab
            )
            assert not window.windowTitle().endswith(" · Sonification")
        finally:
            window.close()

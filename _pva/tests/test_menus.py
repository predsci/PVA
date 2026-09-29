"""Tests for _pva/views/menus.py: the Nodes-menu tree builder, the
Groups menu (replacing Quick Add), and the Actions menu.
"""

from __future__ import annotations

import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QAction

from _pva.base.nodes import (  # noqa: F401 -- populate NODE_REGISTRY
    constructors,
    functions,
    generators,
    materializers,
    primitives,
    snapshot,
)
from _pva.base import NODE_REGISTRY
from _pva.base.templates import Template, TemplateNode, TemplateTree, save_template
from _pva.views import menu_tree
from _pva.views import ACTION_SPECS, ORDER_ACTIONS, ORDER_SPECS, action_enablement
from _pva.views import groups_menu_spec, GroupsMenu
from _pva.views import ask_group_name, ask_name, load_template_or_report, groups_snapshot
from _pva.views import FileMenu, recent_entries
from _pva.views import build_add_menu
from _pva.tests.helpers import all_actions


class TestMenuTree:
    def test_families_present(self):
        tree = menu_tree(NODE_REGISTRY)
        for family in (
            "Primitives",
            "Datasets",
            "Generators",
            "Functions",
            "Export",
            "Plotter",
        ):
            assert family in tree["submenus"], family
        assert "Leaves" not in tree["submenus"]

    def test_materializers_top_level_menu_absent(self):
        # The materializers move into their generator's submenu; there
        # is no top-level "Materializers" menu.
        tree = menu_tree(NODE_REGISTRY)
        assert "Materializers" not in tree["submenus"]

    def test_animators_family_absent(self):
        tree = menu_tree(NODE_REGISTRY)
        assert "Animators" not in tree["submenus"]

    def test_snapshot_excluded(self):
        # Snapshot is registered (for session reload) but has an empty
        # menu path: it is created by Deep Copy, never Nodes-menu created.
        assert "Snapshot" in NODE_REGISTRY
        assert "Snapshot" not in all_actions(menu_tree(NODE_REGISTRY))

    def test_materializers_join_their_generators_submenu(self):
        # Each generator's materializers move into its own submenu,
        # alongside the generator type(s) themselves.  Read (the sole
        # reader materializer), HDF 1D File, and Geometry File share
        # the plain "Reader" path; the other eight reader types sit
        # one level deeper by shape (HDF 3D / HDF 2D / Table).
        tree = menu_tree(NODE_REGISTRY)
        gens = tree["submenus"]["Generators"]["submenus"]
        reader = gens["Reader"]
        assert set(reader["actions"]) >= {"HDF 1D File", "Geometry File", "Read"}
        assert set(reader["submenus"]["HDF 3D"]["actions"]) >= {
            "MAS File",
            "POT3D File",
            "Custom 3D File",
        }
        assert set(reader["submenus"]["HDF 2D"]["actions"]) >= {
            "Map File",
            "LongLat File",
        }
        assert set(reader["submenus"]["Table"]["actions"]) >= {
            "Table HDF",
            "Table CSV",
            "Table DAT",
        }
        assert set(gens["Tracer"]["actions"]) >= {
            "Tracer",
            "Trace Forward",
            "Trace Backward",
            "Trace Forward & Backward",
            "Trace Multi Domain",
        }
        assert set(gens["Spacecraft"]["actions"]) >= {
            "Spacecraft",
            "Spacecraft Read",
        }
        # Vector Field: one type at its own menu_path flattens to a
        # single Generators action, no one-entry "Vector Field" submenu.
        assert "Vector Field" in tree["submenus"]["Generators"]["actions"]
        assert "Vector Field" not in gens

    def test_shared_path_becomes_submenu_of_siblings(self):
        tree = menu_tree(NODE_REGISTRY)
        reader = tree["submenus"]["Generators"]["submenus"]["Reader"]
        assert set(reader["submenus"]["HDF 3D"]["actions"]) >= {
            "MAS File",
            "POT3D File",
        }

    def test_single_type_path_flattens_to_action(self):
        tree = menu_tree(NODE_REGISTRY)
        plotter_menu = tree["submenus"]["Plotter"]
        assert "Plot" in plotter_menu["actions"]
        assert "Plot" not in plotter_menu["submenus"]

    def test_every_action_is_registered(self):
        for name in all_actions(menu_tree(NODE_REGISTRY)):
            assert name in NODE_REGISTRY

    def test_unary_grouped_into_sub_submenus(self):
        # The per-function split groups Unary into named
        # sub-submenus mirroring UNARY_FUNCTIONS' own comment groups;
        # Convert sits at the "Functions" > "Unary" top level.
        tree = menu_tree(NODE_REGISTRY)
        unary = tree["submenus"]["Functions"]["submenus"]["Unary"]
        assert set(unary["submenus"]) == {
            "Trig",
            "Hyperbolic",
            "Exp & Log",
            "Powers",
            "Rounding",
            "Misc",
        }
        assert "Sin" in unary["submenus"]["Trig"]["actions"]
        assert "Sinh" in unary["submenus"]["Hyperbolic"]["actions"]
        assert "Log" in unary["submenus"]["Exp & Log"]["actions"]
        assert "Exp" in unary["submenus"]["Exp & Log"]["actions"]
        assert "Sqrt" in unary["submenus"]["Powers"]["actions"]
        assert "Root" in unary["submenus"]["Powers"]["actions"]
        assert "Round" in unary["submenus"]["Rounding"]["actions"]
        assert "Clip" in unary["submenus"]["Misc"]["actions"]
        assert "Scale" in unary["submenus"]["Misc"]["actions"]
        assert "Offset" in unary["submenus"]["Misc"]["actions"]
        assert "Convert" in unary["actions"]
        assert "Convert" not in unary["submenus"]

    def test_binary_reducers_calculus_augmenters_per_function_entries(self):
        tree = menu_tree(NODE_REGISTRY)
        function_menus = tree["submenus"]["Functions"]["submenus"]
        assert "Add" in function_menus["Binary"]["actions"]
        assert "Arctan2" in function_menus["Binary"]["actions"]
        assert "Sum" in function_menus["Reducers"]["actions"]
        assert "Percentile" in function_menus["Reducers"]["actions"]
        assert "Gradient" in function_menus["Calculus"]["actions"]
        assert "Smooth" in function_menus["Calculus"]["actions"]
        assert "Cross" in function_menus["Calculus"]["actions"]  # unaffected
        assert "Magnitude" in function_menus["Calculus"]["actions"]
        assert "Null Points" in function_menus["Calculus"]["actions"]
        assert "Concatenate" in function_menus["Augmenters"]["actions"]
        assert "Move Axis" in function_menus["Augmenters"]["actions"]

    def test_point_generation_moved_to_datasets(self):
        # Point Generation lives under Datasets now (alongside Fields),
        # not Functions.
        tree = menu_tree(NODE_REGISTRY)
        datasets = tree["submenus"]["Datasets"]["submenus"]
        assert set(datasets["Point Generation"]["actions"]) == {
            "Fibonacci Sphere",
            "Cartesian Grid",
            "Spherical Grid",
        }
        function_menus = tree["submenus"]["Functions"]["submenus"]
        assert "Point Generation" not in function_menus

    def test_functions_dataset_lists_resample_and_volume_patch(self):
        tree = menu_tree(NODE_REGISTRY)
        dataset_menu = tree["submenus"]["Functions"]["submenus"]["Dataset"]
        actions = dataset_menu["actions"]
        assert "Downsample" in actions
        assert "Upsample" in actions
        assert "Volume Patch" in actions

    def test_mesh_filters_submenu_shape(self):
        tree = menu_tree(NODE_REGISTRY)
        mesh_menu = tree["submenus"]["Functions"]["submenus"]["Mesh Filters"]
        groups = mesh_menu["submenus"]
        assert set(groups) == {
            "Convert",
            "Geometry",
            "Scalars",
            "Vectors",
            "Queries",
        }
        assert "To Mesh" in groups["Convert"]["actions"]
        assert "From Mesh" in groups["Convert"]["actions"]
        assert "Clip Plane" in groups["Geometry"]["actions"]
        assert "Threshold" in groups["Scalars"]["actions"]
        assert "Glyph" in groups["Vectors"]["actions"]
        assert "Line Intersection" in groups["Queries"]["actions"]
        assert "Collision" in groups["Queries"]["actions"]

    def test_holders_under_plotter_events_submenu(self):
        # Pick Point/Pick Mesh/Track Camera are addable from
        # Nodes > Plotter > Events (no longer hidden like Snapshot).
        tree = menu_tree(NODE_REGISTRY)
        events = tree["submenus"]["Plotter"]["submenus"]["Events"]
        assert set(events["actions"]) == {"Pick Point", "Pick Mesh", "Track Camera"}

    def test_plot_and_camera_are_plotter_actions(self):
        # Plot and Camera live under Plotter, alongside the Plotter
        # submenu itself and the Events submenu.
        tree = menu_tree(NODE_REGISTRY)
        plotter_menu = tree["submenus"]["Plotter"]
        for name in ("Plot", "Camera"):
            assert name in plotter_menu["actions"]
        assert "Events" in plotter_menu["submenus"]
        # No top-level Leaves key at all any more -- Plot/Camera exist
        # nowhere under it.
        assert "Leaves" not in tree["submenus"]

    def test_xyz_and_rtp_plotter_share_a_nested_plotter_submenu(self):
        # The two Plotter leaves share one menu_path, so -- like the
        # two Reader kinds -- they land as sibling actions in their own
        # "Plotter" submenu nested under the top-level "Plotter" menu,
        # rather than flattening to a single "Plotter" action.
        tree = menu_tree(NODE_REGISTRY)
        plotter_menu = tree["submenus"]["Plotter"]
        assert "Plotter" not in plotter_menu["actions"]
        nested = plotter_menu["submenus"]["Plotter"]
        assert set(nested["actions"]) == {"XYZ Plotter", "RTP Plotter"}

    def test_export_menu_lists_three_exporters(self):
        # One exporter node per file format, under a top-level Export
        # menu (no submenus, three sibling actions).
        tree = menu_tree(NODE_REGISTRY)
        export_menu = tree["submenus"]["Export"]
        assert set(export_menu["actions"]) == {
            "CSV Exporter",
            "HDF Exporter",
            "Text Exporter",
        }
        assert export_menu["submenus"] == {}

    def test_array_constructors_grouped_under_primitives_array(self):
        tree = menu_tree(NODE_REGISTRY)
        array_menu = tree["submenus"]["Primitives"]["submenus"]["Array"]
        for name in (
            "Array",
            "Arange",
            "Linspace",
            "Logspace",
            "Geomspace",
            "Zeros",
            "Ones",
            "Empty",
            "Full",
            "Eye",
            "Identity",
        ):
            assert name in array_menu["actions"]


# -----------------------------------------------------------------------------
# build_add_menu's click tracker (menu-click detection for
# keyboard-add cursor placement -- activePopupWidget() cannot see a
# menu click by the time QAction.triggered fires, since Qt hides the menu
# first).
# -----------------------------------------------------------------------------


class TestMenuClickTracker:
    def test_recently_hid_false_initially(self):
        from _pva.views.menus import _MenuClickTracker

        tracker = _MenuClickTracker()
        assert tracker.recently_hid() is False

    def test_recently_hid_true_right_after_mark(self):
        from _pva.views.menus import _MenuClickTracker

        tracker = _MenuClickTracker()
        tracker.mark()
        assert tracker.recently_hid() is True

    def test_recently_hid_false_after_the_window_elapses(self, monkeypatch):
        from _pva.views import menus as menus_mod

        tracker = menus_mod._MenuClickTracker()
        tracker.mark()
        assert tracker.recently_hid() is True
        real_monotonic = menus_mod.time.monotonic
        monkeypatch.setattr(
            menus_mod.time, "monotonic", lambda: real_monotonic() + 1.0
        )
        assert tracker.recently_hid() is False


class TestBuildAddMenuClickTracking:
    def test_about_to_hide_marks_the_tracker(self, offscreen_qapp):
        menu = build_add_menu(NODE_REGISTRY, lambda *a, **kw: None)
        assert menu.click_tracker.recently_hid() is False
        menu.aboutToHide.emit()
        assert menu.click_tracker.recently_hid() is True

    def test_no_menu_action_carries_an_icon(self, offscreen_qapp):
        # A QMenu reserves an icon column for every row once any action
        # has one, indenting the whole menu -- every entry stays
        # left-justified under the same item padding instead.
        from PySide6.QtWidgets import QMenu
        from _pva.views import build_acceptor_menu, build_actions_menu

        menus = [build_add_menu(NODE_REGISTRY, lambda *a, **kw: None)]
        menus += menus[0].findChildren(QMenu)
        menus.append(
            build_acceptor_menu([("Tracer", "r")], NODE_REGISTRY, lambda t, p: None)
        )
        menus.append(
            build_actions_menu(
                action_enablement(1, False),
                lambda key: None,
                holder_types=("Pick Point",),
                on_holder=lambda t: None,
            )
        )
        for menu in menus:
            for action in menu.actions():
                assert action.icon().isNull(), (menu.title(), action.text())

    def test_submenu_about_to_hide_marks_the_tracker(self, offscreen_qapp):
        from PySide6.QtWidgets import QMenu

        menu = build_add_menu(NODE_REGISTRY, lambda *a, **kw: None)
        submenu = next(iter(menu.findChildren(QMenu)))
        assert menu.click_tracker.recently_hid() is False
        submenu.aboutToHide.emit()
        assert menu.click_tracker.recently_hid() is True

    def _leaf_action(self, menu):
        for action in menu.actions():
            if action.menu() is None:
                return action
            found = self._leaf_action(action.menu())
            if found is not None:
                return found
        return None

    def test_trigger_after_a_hide_passes_cascade_true(self, offscreen_qapp):
        calls: list[tuple] = []
        menu = build_add_menu(NODE_REGISTRY, lambda *a, **kw: calls.append((a, kw)))
        menu.aboutToHide.emit()
        action = self._leaf_action(menu)
        action.trigger()
        assert len(calls) == 1
        args, kwargs = calls[0]
        assert args[1] is None  # position
        assert kwargs == {"cascade": True}

    def test_trigger_without_a_hide_passes_cascade_false(self, offscreen_qapp):
        calls: list[tuple] = []
        menu = build_add_menu(NODE_REGISTRY, lambda *a, **kw: calls.append((a, kw)))
        action = self._leaf_action(menu)
        action.trigger()
        assert len(calls) == 1
        args, kwargs = calls[0]
        assert args[1] is None
        assert kwargs == {"cascade": False}


# -----------------------------------------------------------------------------
# Actions menu enablement (Evaluate/Copy/Deep Copy/Delete/Group/Ungroup)
# -----------------------------------------------------------------------------


class TestActionsMenu:
    def test_action_specs_labels(self):
        assert dict(ACTION_SPECS) == {
            "evaluate": "Evaluate",
            "run": "Run Graph",
            "copy": "Copy",
            "deep_copy": "Deep Copy",
            "delete": "Delete",
            "group": "Group",
            "ungroup": "Ungroup",
            "save_group": "Save Group…",
            "set_main_plotter": "Set as Main Plotter",
            "optimize_layout": "Optimize Layout",
        }
        assert "Evaluate now" not in [label for _, label in ACTION_SPECS]

    def test_zero_selected_disables_everything_except_optimize_layout(self):
        # "Optimize Layout" and "Run Graph" apply to the whole canvas
        # too, so they alone survive a zero selection.
        enablement = action_enablement(0, True)
        assert enablement == {
            "evaluate": False,
            "run": True,
            "copy": False,
            "deep_copy": False,
            "delete": False,
            "group": False,
            "ungroup": False,
            "save_group": False,
            "set_main_plotter": False,
            "optimize_layout": True,
            "send_to_back": False,
            "send_backward": False,
            "send_forward": False,
            "send_to_front": False,
        }

    def test_one_selected_ineligible_disables_only_deep_copy(self):
        enablement = action_enablement(1, False)
        assert enablement == {
            "evaluate": True,
            "run": True,
            "copy": True,
            "deep_copy": False,
            "delete": True,
            "group": True,
            "ungroup": False,
            "save_group": True,
            "set_main_plotter": False,
            "optimize_layout": True,
            "send_to_back": True,
            "send_backward": True,
            "send_forward": True,
            "send_to_front": True,
        }

    def test_run_graph_action_present_and_always_enabled(self):
        # Run Graph is explicit (Auto execution): it applies to the
        # whole canvas, not the selection, so it stays enabled at
        # every selection size.
        assert ("run", "Run Graph") in ACTION_SPECS
        for n_selected in (0, 1, 3):
            assert action_enablement(n_selected, True)["run"] is True

    def test_multi_selected_with_any_eligible_enables_deep_copy(self):
        enablement = action_enablement(3, True)
        assert enablement == {
            "evaluate": True,
            "run": True,
            "copy": True,
            "deep_copy": True,
            "delete": True,
            "group": True,
            "ungroup": False,
            "save_group": True,
            "set_main_plotter": False,
            "optimize_layout": True,
            "send_to_back": True,
            "send_backward": True,
            "send_forward": True,
            "send_to_front": True,
        }

    def test_main_plotter_candidate_true_enables_set_main_plotter(self):
        # A single non-main Plotter selection is the only case that
        # enables this key.
        enablement = action_enablement(1, False, main_plotter_candidate=True)
        assert enablement["set_main_plotter"] is True

    def test_current_main_is_not_a_candidate(self):
        # The caller (describe_selection) never passes True for the
        # current main -- confirm the default (False) disables it, the
        # exact shape a "selected node is the current main" call sends.
        enablement = action_enablement(1, False, main_plotter_candidate=False)
        assert enablement["set_main_plotter"] is False

    def test_two_plotters_selected_is_not_a_candidate(self):
        # Two selected nodes is never "single" -- the caller passes no
        # main_plotter_candidate override for a multi selection either.
        enablement = action_enablement(2, False)
        assert enablement["set_main_plotter"] is False

    def test_non_plotter_single_selection_is_not_a_candidate(self):
        # The caller only passes True when the one selected node is a
        # PlotterNode -- the default covers every other single-node
        # selection (a File node, say).
        enablement = action_enablement(1, False)
        assert enablement["set_main_plotter"] is False

    def test_zero_selected_disables_order_actions(self):
        enablement = action_enablement(0, True)
        assert all(not enablement[key] for key in ORDER_ACTIONS)

    def test_order_specs_labels_and_actions(self):
        assert dict(ORDER_SPECS) == {
            "send_to_back": "Send to Back",
            "send_backward": "Backward",
            "send_forward": "Forward",
            "send_to_front": "Send to Front",
        }
        assert (
            frozenset(
                {"send_to_back", "send_backward", "send_forward", "send_to_front"}
            )
            == ORDER_ACTIONS
        )

    def test_actions_menu_has_separator_before_order_block(self, offscreen_qapp):
        from _pva.views import build_actions_menu

        menu = build_actions_menu(action_enablement(1, False), lambda key: None, None)
        actions = menu.actions()
        labels = [a.text() for a in actions]
        back_index = labels.index("Send to Back")
        assert actions[back_index - 1].isSeparator()
        # No live shortcut on the menu copy -- only the GraphView
        # QShortcuts are live (SCHEMA, "Groups" -- Stacking order).
        assert actions[back_index].shortcut().isEmpty()

    def test_grouped_selection_enables_both_group_and_ungroup(self):
        """Nesting means an already-grouped selection may still
        legally group further -- ``group`` stays enabled alongside
        ``ungroup`` (the controller refuses only a straddling
        selection)."""
        enablement = action_enablement(2, True, any_grouped=True)
        assert enablement["group"] is True
        assert enablement["ungroup"] is True

    def test_actions_menu_prepends_holder_adds_when_given(self, offscreen_qapp):
        """A Plotter's context menu prepends one "Add <type>"
        action per ``holder_types`` entry, a separator, then the
        ordinary Actions entries."""
        from _pva.views import build_actions_menu

        picked: list[str] = []
        enablement = action_enablement(1, False)
        menu = build_actions_menu(
            enablement,
            lambda key: None,
            None,
            holder_types=("Pick Point", "Pick Mesh", "Track Camera"),
            on_holder=picked.append,
        )
        actions = menu.actions()
        labels = [a.text() for a in actions if not a.isSeparator()]
        assert labels[:3] == ["Add Pick Point", "Add Pick Mesh", "Add Track Camera"]
        assert any(a.isSeparator() for a in actions[:4])
        assert "Evaluate" in labels
        actions[0].trigger()
        assert picked == ["Pick Point"]

    def test_actions_menu_without_holder_types_has_no_add_actions(self, offscreen_qapp):
        from _pva.views import build_actions_menu

        menu = build_actions_menu(action_enablement(1, False), lambda key: None, None)
        labels = [a.text() for a in menu.actions()]
        assert not any(label.startswith("Add ") for label in labels)

    def test_actions_menu_without_on_note_has_no_add_note_entry(self, offscreen_qapp):
        """SCHEMA, "Notes": the parameter pane's Actions dropdown omits
        ``on_note``, so it never offers "Add Note"."""
        from _pva.views import build_actions_menu

        menu = build_actions_menu(action_enablement(1, False), lambda key: None, None)
        labels = [a.text() for a in menu.actions()]
        assert "Add Note" not in labels

    def test_actions_menu_with_on_note_appends_entry(self, offscreen_qapp):
        """A node's own context menu passes ``on_note`` -- a separator
        and "Add Note" are appended after the ordinary entries."""
        from _pva.views import build_actions_menu

        picked: list[None] = []
        menu = build_actions_menu(
            action_enablement(1, False),
            lambda key: None,
            None,
            on_note=lambda: picked.append(None),
        )
        actions = menu.actions()
        labels = [a.text() for a in actions if not a.isSeparator()]
        assert labels[-1] == "Add Note"
        assert actions[-2].isSeparator()
        actions[-1].trigger()
        assert picked == [None]

    def test_actions_menu_note_present_shows_delete_note(self, offscreen_qapp):
        """SCHEMA, "Notes": ``note_present=True`` labels the entry
        "Delete Note" instead of "Add Note"."""
        from _pva.views import build_actions_menu

        menu = build_actions_menu(
            action_enablement(1, False),
            lambda key: None,
            None,
            on_note=lambda: None,
            note_present=True,
        )
        labels = [a.text() for a in menu.actions()]
        assert labels[-1] == "Delete Note"


# -----------------------------------------------------------------------------
# Groups menu: pure half (groups_menu_spec)
# -----------------------------------------------------------------------------


class TestGroupsMenuSpec:
    def test_nothing_selected_disables_both(self):
        assert groups_menu_spec(0, False) == {"group": False, "ungroup": False}

    def test_ungrouped_selection_enables_group_only(self):
        assert groups_menu_spec(2, False) == {"group": True, "ungroup": False}

    def test_grouped_selection_enables_both(self):
        """Nesting -- see
        ``TestActionsMenu.test_grouped_selection_enables_both_group_and_ungroup``."""
        assert groups_menu_spec(2, True) == {"group": True, "ungroup": True}


# -----------------------------------------------------------------------------
# load_template_or_report / groups_snapshot (pure/headless halves)
# -----------------------------------------------------------------------------


def _saved_template(directory, name: str = "T") -> Template:
    tmpl = Template(
        name=name,
        nodes=(TemplateNode(type="File", title="File", position=(0.0, 0.0)),),
        edges=(),
    )
    save_template(tmpl, directory)
    return tmpl


class TestLoadTemplateOrReport:
    def test_loads_a_valid_file(self, tmp_path):
        _saved_template(tmp_path, "Good")
        path = next(tmp_path.glob("*.pyvt"))
        tmpl = load_template_or_report(path, None)
        assert tmpl is not None and tmpl.name == "Good"

    def test_malformed_file_reports_and_returns_none(self, tmp_path):
        bad = tmp_path / "bad.pyvt"
        bad.write_text("version: 99\nname: X\nnodes: []\n", encoding="utf-8")
        errors = []
        result = load_template_or_report(bad, errors.append)
        assert result is None
        assert len(errors) == 1 and "got 99" in errors[0]

    def test_no_on_error_callable_does_not_raise(self, tmp_path):
        bad = tmp_path / "bad.pyvt"
        bad.write_text("version: 99\nname: X\nnodes: []\n", encoding="utf-8")
        assert load_template_or_report(bad, None) is None


class TestGroupsSnapshot:
    def test_returns_stock_and_user(self, tmp_path, monkeypatch):
        from _pva.views import menus as menus_mod

        _saved_template(tmp_path, "Mine")
        mine_tree = TemplateTree(entries=(("Mine", tmp_path),))
        monkeypatch.setattr(menus_mod, "user_groups", lambda: mine_tree)
        stock, user = groups_snapshot(None)
        assert isinstance(stock, TemplateTree)
        assert user == mine_tree

    def test_failure_reports_and_yields_empty_both_sides(self, monkeypatch):
        from _pva.base import SessionError
        from _pva.views import menus as menus_mod

        def _boom():
            raise SessionError("broken saved group")

        monkeypatch.setattr(menus_mod, "user_groups", _boom)
        errors = []
        stock, user = groups_snapshot(errors.append)
        assert stock == TemplateTree() and user == TemplateTree()
        assert errors == ["broken saved group"]


class TestAskGroupName:
    """``ask_group_name`` -- a plain ``QInputDialog`` wrapper,
    tested via monkeypatch (no real modal shown)."""

    def test_confirmed_name_is_stripped(self, offscreen_qapp, monkeypatch) -> None:
        from PySide6.QtWidgets import QInputDialog

        monkeypatch.setattr(
            QInputDialog,
            "getText",
            staticmethod(lambda *a, **kw: ("  My Group  ", True)),
        )
        assert ask_group_name(None) == "My Group"

    def test_cancelled_is_none(self, offscreen_qapp, monkeypatch) -> None:
        from PySide6.QtWidgets import QInputDialog

        monkeypatch.setattr(
            QInputDialog, "getText", staticmethod(lambda *a, **kw: ("My Group", False))
        )
        assert ask_group_name(None) is None

    def test_blank_confirmed_name_is_none(self, offscreen_qapp, monkeypatch) -> None:
        from PySide6.QtWidgets import QInputDialog

        monkeypatch.setattr(
            QInputDialog, "getText", staticmethod(lambda *a, **kw: ("   ", True))
        )
        assert ask_group_name(None) is None


class TestAskName:
    """``ask_group_name`` is a one-line wrapper over the
    generic ``ask_name`` (File ▸ Save as Template… reuses it too)."""

    def test_confirmed_name_is_stripped(self, offscreen_qapp, monkeypatch) -> None:
        from PySide6.QtWidgets import QInputDialog

        captured: dict[str, object] = {}

        def fake_get_text(parent, title, label):
            captured["title"] = title
            captured["label"] = label
            return "  My Template  ", True

        monkeypatch.setattr(QInputDialog, "getText", staticmethod(fake_get_text))
        assert ask_name(None, "Save as Template") == "My Template"
        assert captured == {"title": "Save as Template", "label": "Name:"}

    def test_cancelled_is_none(self, offscreen_qapp, monkeypatch) -> None:
        from PySide6.QtWidgets import QInputDialog

        monkeypatch.setattr(
            QInputDialog, "getText", staticmethod(lambda *a, **kw: ("Name", False))
        )
        assert ask_name(None, "Title") is None

    def test_blank_confirmed_is_none(self, offscreen_qapp, monkeypatch) -> None:
        from PySide6.QtWidgets import QInputDialog

        monkeypatch.setattr(
            QInputDialog, "getText", staticmethod(lambda *a, **kw: ("   ", True))
        )
        assert ask_name(None, "Title") is None

    def test_ask_group_name_delegates(self, offscreen_qapp, monkeypatch) -> None:
        from PySide6.QtWidgets import QInputDialog

        captured: dict[str, object] = {}

        def fake_get_text(parent, title, label):
            captured["title"] = title
            return "Group", True

        monkeypatch.setattr(QInputDialog, "getText", staticmethod(fake_get_text))
        assert ask_group_name(None) == "Group"
        assert captured["title"] == "Save Group"


# -----------------------------------------------------------------------------
# GroupsMenu (needs a QApplication)
# -----------------------------------------------------------------------------


@pytest.mark.gui
class TestGroupsMenu:
    def test_stock_menu_built_once(self, qapp) -> None:
        menu = GroupsMenu()
        assert menu._stock_menu.actions()  # at least the shipped stock templates

    def test_stock_menu_nests_readers(self, qapp) -> None:
        from PySide6.QtWidgets import QMenu

        menu = GroupsMenu()
        submenus = {m.title(): m for m in menu._stock_menu.findChildren(QMenu)}
        assert "Readers" in submenus
        reader_labels = {a.text() for a in submenus["Readers"].actions()}
        assert reader_labels == {
            "Custom Reader",
            "Geometry File Reader",
            "HDF 1D Reader",
            "MAS Reader",
            "POT3D Reader",
            "Table DAT Reader",
        }
        top_level = [a.text() for a in menu._stock_menu.actions() if a.menu() is None]
        assert top_level == []

    def test_titles_say_saved_and_save_group(self, qapp) -> None:
        """"Templates" and "groups" are the same thing to the user --
        the menu says "Saved" and "Save Group…"."""
        menu = GroupsMenu()
        assert menu._templates_menu.title() == "Saved"
        action_labels = [a.text() for a in menu.actions() if not a.menu()]
        assert "Save Group…" in action_labels
        assert not any("Template" in label for label in action_labels)

    def test_save_group_carries_shortcut(self, qapp) -> None:
        menu = GroupsMenu()
        action = next(
            a for a in menu.actions() if not a.menu() and a.text() == "Save Group…"
        )
        assert action.shortcut().toString()

    def test_templates_menu_shows_none_placeholder_when_empty(
        self, qapp, tmp_path, monkeypatch
    ) -> None:
        from _pva.views import menus as menus_mod

        monkeypatch.setattr(menus_mod, "user_groups", TemplateTree)
        menu = GroupsMenu()
        menu._rebuild_templates_menu()
        actions = menu._templates_menu.actions()
        assert len(actions) == 1
        assert actions[0].text() == "(none)"
        assert not actions[0].isEnabled()

    def test_templates_menu_rebuilds_from_user_groups(
        self, qapp, tmp_path, monkeypatch
    ) -> None:
        from _pva.views import menus as menus_mod

        _saved_template(tmp_path, "My Recipe")
        monkeypatch.setattr(
            menus_mod,
            "user_groups",
            lambda: TemplateTree(entries=(("My Recipe", tmp_path),)),
        )
        menu = GroupsMenu()
        menu._rebuild_templates_menu()
        labels = [a.text() for a in menu._templates_menu.actions()]
        assert labels == ["My Recipe"]

    def test_templates_menu_rebuilds_nested_folders(
        self, qapp, tmp_path, monkeypatch
    ) -> None:
        from PySide6.QtWidgets import QMenu

        from _pva.views import menus as menus_mod

        nested_path = tmp_path / "nested.pyvt"
        tree = TemplateTree(
            folders=(("Cool Group", TemplateTree(entries=(("Nested", nested_path),))),),
        )
        monkeypatch.setattr(menus_mod, "user_groups", lambda: tree)
        menu = GroupsMenu()
        menu._rebuild_templates_menu()
        submenus = {m.title(): m for m in menu._templates_menu.findChildren(QMenu)}
        assert "Cool Group" in submenus
        assert [a.text() for a in submenus["Cool Group"].actions()] == ["Nested"]

    def test_templates_menu_survives_a_malformed_pyvt(self, qapp, pva_home) -> None:
        """A malformed group file under PVA_HOME/groups must not raise
        out of the aboutToShow slot -- SessionError from
        ``user_groups()`` is routed to ``on_error`` and the menu falls
        through to the "(none)" placeholder.  A file dropped under
        PVA_HOME/templates (now the project-templates directory) is a
        different tree and must be ignored by the Groups menu."""
        groups_dir = pva_home / "groups"
        groups_dir.mkdir(parents=True, exist_ok=True)
        (groups_dir / "broken.pyvt").write_text(
            "version: 99\nname: X\nnodes: []\n", encoding="utf-8"
        )
        templates_root = pva_home / "templates"
        templates_root.mkdir(parents=True, exist_ok=True)
        (templates_root / "also_broken.pyvt").write_text(
            "not: [valid", encoding="utf-8"
        )
        menu = GroupsMenu()
        errors = []
        menu.on_error = errors.append
        menu._rebuild_templates_menu()  # must not raise
        actions = menu._templates_menu.actions()
        assert len(actions) == 1
        assert actions[0].text() == "(none)"
        # Only the groups-dir failure is seen -- the templates-dir file
        # never enters the Groups menu's scan at all.
        assert len(errors) == 1
        assert "got 99" in errors[0]

    def test_set_selection_state_toggles_actions(self, qapp) -> None:
        menu = GroupsMenu()
        menu.set_selection_state(2, False)
        assert menu._group_action.isEnabled()
        assert not menu._ungroup_action.isEnabled()
        menu.set_selection_state(2, True)
        # Nesting -- Group stays enabled alongside Ungroup.
        assert menu._group_action.isEnabled()
        assert menu._ungroup_action.isEnabled()

    def test_picking_a_template_emits_the_loaded_template(self, qapp, tmp_path) -> None:
        path = save_template(
            Template(
                name="Pick Me",
                nodes=(TemplateNode(type="File", title="File", position=(0.0, 0.0)),),
                edges=(),
            ),
            tmp_path,
        )
        menu = GroupsMenu()
        seen = []
        menu.templateRequested.connect(seen.append)
        menu._on_template_picked(path)
        assert len(seen) == 1
        assert seen[0].name == "Pick Me"

    def test_picking_a_malformed_template_calls_on_error(self, qapp, tmp_path) -> None:
        bad = tmp_path / "bad.pyvt"
        bad.write_text("not: [valid", encoding="utf-8")
        menu = GroupsMenu()
        errors = []
        menu.on_error = errors.append
        menu._on_template_picked(bad)
        assert len(errors) == 1


# -----------------------------------------------------------------------------
# build_canvas_menu: the same Stock ▸ / Saved ▸ nesting, canvas side
# -----------------------------------------------------------------------------


@pytest.mark.gui
class TestBuildCanvasMenu:
    def test_renders_the_same_nesting_and_picks_nested_entry(self, qapp) -> None:
        from PySide6.QtWidgets import QMenu

        from _pva.base.templates import stock_groups
        from _pva.views.menus import build_canvas_menu

        stock = stock_groups()
        picked: list = []
        menu = build_canvas_menu(
            NODE_REGISTRY, lambda t: None, picked.append, stock, TemplateTree()
        )
        submenus = {m.title(): m for m in menu.findChildren(QMenu)}
        assert "Stock" in submenus and "Saved" in submenus
        stock_submenus = {m.title(): m for m in submenus["Stock"].findChildren(QMenu)}
        assert "Readers" in stock_submenus
        mas_action = next(
            a for a in stock_submenus["Readers"].actions() if a.text() == "MAS Reader"
        )
        mas_action.trigger()
        assert picked == [stock.flat()["Readers / MAS Reader"]]

    def test_canvas_menu_add_note_entry_calls_back(self, qapp) -> None:
        """SCHEMA, "Notes": the empty-canvas menu's "Add Note" entry,
        appended after Stock ▸ / Saved ▸."""
        from _pva.views.menus import build_canvas_menu

        picked: list[None] = []
        menu = build_canvas_menu(
            NODE_REGISTRY,
            lambda t: None,
            lambda p: None,
            TemplateTree(),
            TemplateTree(),
            on_note=lambda: picked.append(None),
        )
        note_action = next(a for a in menu.actions() if a.text() == "Add Note")
        note_action.trigger()
        assert picked == [None]

    def test_canvas_menu_optimize_layout_entry_calls_back(self, qapp) -> None:
        """Commit-history #83: the empty-canvas menu's "Optimize
        Layout" entry, appended last."""
        from _pva.views.menus import build_canvas_menu

        picked: list[None] = []
        menu = build_canvas_menu(
            NODE_REGISTRY,
            lambda t: None,
            lambda p: None,
            TemplateTree(),
            TemplateTree(),
            on_layout=lambda: picked.append(None),
        )
        layout_action = next(a for a in menu.actions() if a.text() == "Optimize Layout")
        layout_action.trigger()
        assert picked == [None]

    def test_canvas_menu_omits_optimize_layout_without_callback(self, qapp) -> None:
        from _pva.views.menus import build_canvas_menu

        menu = build_canvas_menu(
            NODE_REGISTRY, lambda t: None, lambda p: None, TemplateTree(), TemplateTree()
        )
        assert "Optimize Layout" not in [a.text() for a in menu.actions()]


# -----------------------------------------------------------------------------
# build_note_menu: a note's own right-click menu (SCHEMA, "Notes")
# -----------------------------------------------------------------------------


class TestBuildNoteMenu:
    def test_build_note_menu_entries(self, offscreen_qapp) -> None:
        from _pva.views.menus import build_note_menu

        deleted: list[None] = []
        menu = build_note_menu(lambda: deleted.append(None))
        labels = [a.text() for a in menu.actions()]
        assert labels == ["Delete Note"]
        menu.actions()[0].trigger()
        assert deleted == [None]


# -----------------------------------------------------------------------------
# recent_entries (pure) and FileMenu (offscreen; ungated -- see
# conftest.py's offscreen_qapp)
# -----------------------------------------------------------------------------


class TestRecentEntries:
    def test_labels_are_file_names(self):
        entries = recent_entries(["/a/b/one.pyv", "/a/two.pyv"])
        assert entries == (
            ("one.pyv", "/a/b/one.pyv"),
            ("two.pyv", "/a/two.pyv"),
        )

    def test_empty(self):
        assert recent_entries([]) == ()

    def test_preserves_given_order(self):
        entries = recent_entries(["/z.pyv", "/a.pyv"])
        assert [label for label, _ in entries] == ["z.pyv", "a.pyv"]


def _find_action(menu, text):
    return next(a for a in menu.actions() if a.text() == text)


def _open_recent_menu(menu):
    return _find_action(menu, "Open Recent").menu()


class TestFileMenu:
    def test_title_and_action_order(self, offscreen_qapp):
        menu = FileMenu()
        assert menu.title() == "File"
        texts = [a.text() for a in menu.actions() if not a.isSeparator()]
        assert texts == [
            "New Session",
            "New from Template",
            "Open Session…",
            "Open Recent",
            "Save Session",
            "Save Session As…",
            "Save as Template…",
            "Settings…",
        ]

    def test_settings_has_preferences_role(self, offscreen_qapp):
        menu = FileMenu()
        action = _find_action(menu, "Settings…")
        assert action.menuRole() == QAction.MenuRole.PreferencesRole

    def test_save_as_template_carries_shortcut_and_emits(self, offscreen_qapp):
        menu = FileMenu()
        action = _find_action(menu, "Save as Template…")
        assert action.shortcut().toString()
        seen: list[bool] = []
        menu.saveTemplateRequested.connect(lambda: seen.append(True))
        action.trigger()
        assert seen == [True]

    def test_empty_recents_placeholder_and_disabled_clear(self, offscreen_qapp):
        menu = FileMenu()
        recent_menu = _open_recent_menu(menu)
        actions = recent_menu.actions()
        assert actions[0].text() == "(none)"
        assert not actions[0].isEnabled()
        assert actions[-1].text() == "Clear Recent"
        assert not actions[-1].isEnabled()

    def test_set_recents_rebuilds_the_submenu(self, offscreen_qapp):
        menu = FileMenu()
        menu.set_recents((("one.pyv", "/a/one.pyv"), ("two.pyv", "/a/two.pyv")))
        recent_menu = _open_recent_menu(menu)
        labels = [a.text() for a in recent_menu.actions() if not a.isSeparator()]
        assert labels == ["one.pyv", "two.pyv", "Clear Recent"]
        assert recent_menu.actions()[-1].isEnabled()

    def test_provider_rebuilds_on_about_to_show(self, offscreen_qapp):
        menu = FileMenu()
        menu.recents_provider = lambda: ["/a/one.pyv"]
        recent_menu = _open_recent_menu(menu)
        recent_menu.aboutToShow.emit()
        labels = [a.text() for a in recent_menu.actions() if not a.isSeparator()]
        assert labels == ["one.pyv", "Clear Recent"]

    def test_open_recent_requested_emits_the_path(self, offscreen_qapp):
        menu = FileMenu()
        menu.set_recents((("one.pyv", "/a/one.pyv"),))
        recent_menu = _open_recent_menu(menu)
        picked = []
        menu.openRecentRequested.connect(picked.append)
        _find_action(recent_menu, "one.pyv").trigger()
        assert picked == ["/a/one.pyv"]

    def test_each_top_level_action_emits_its_signal(self, offscreen_qapp):
        menu = FileMenu()
        seen = []
        menu.newRequested.connect(lambda: seen.append("new"))
        menu.openRequested.connect(lambda: seen.append("open"))
        menu.saveRequested.connect(lambda: seen.append("save"))
        menu.saveAsRequested.connect(lambda: seen.append("save_as"))
        menu.settingsRequested.connect(lambda: seen.append("settings"))
        for text, _key in (
            ("New Session", "new"),
            ("Open Session…", "open"),
            ("Save Session", "save"),
            ("Save Session As…", "save_as"),
            ("Settings…", "settings"),
        ):
            _find_action(menu, text).trigger()
        assert seen == ["new", "open", "save", "save_as", "settings"]

    def test_new_from_template_submenus_and_none_placeholder(self, offscreen_qapp):
        from PySide6.QtWidgets import QMenu

        menu = FileMenu()
        template_menu = _find_action(menu, "New from Template").menu()
        submenus = {m.title(): m for m in template_menu.findChildren(QMenu)}
        assert "Stock" in submenus and "Saved" in submenus
        for name in ("Stock", "Saved"):
            actions = submenus[name].actions()
            assert len(actions) == 1
            assert actions[0].text() == "(none)"
            assert not actions[0].isEnabled()

    def test_new_from_template_nested_entry_emits_path(
        self, offscreen_qapp, tmp_path
    ):
        from PySide6.QtWidgets import QMenu

        menu = FileMenu()
        nested_path = tmp_path / "nested.pyv"
        tree = TemplateTree(
            folders=(
                ("Examples", TemplateTree(entries=(("empty-session", nested_path),))),
            ),
        )
        menu.set_project_templates(tree, TemplateTree())
        template_menu = _find_action(menu, "New from Template").menu()
        stock_menu = {m.title(): m for m in template_menu.findChildren(QMenu)}["Stock"]
        submenus = {m.title(): m for m in stock_menu.findChildren(QMenu)}
        assert "Examples" in submenus
        picked = []
        menu.newFromTemplateRequested.connect(picked.append)
        _find_action(submenus["Examples"], "empty-session").trigger()
        assert picked == [str(nested_path)]

    def test_new_from_template_rebuilds_on_about_to_show(
        self, offscreen_qapp, monkeypatch, tmp_path
    ) -> None:
        from PySide6.QtWidgets import QMenu

        from _pva.views import menus as menus_mod

        stock_tree = TemplateTree(entries=(("Mine", tmp_path / "mine.pyv"),))
        monkeypatch.setattr(menus_mod, "stock_project_templates", lambda: stock_tree)
        monkeypatch.setattr(menus_mod, "user_project_templates", TemplateTree)
        menu = FileMenu()
        template_menu = _find_action(menu, "New from Template").menu()
        template_menu.aboutToShow.emit()
        stock_menu = {m.title(): m for m in template_menu.findChildren(QMenu)}["Stock"]
        labels = [a.text() for a in stock_menu.actions()]
        assert labels == ["Mine"]

    def test_clear_recent_emits_its_signal(self, offscreen_qapp):
        menu = FileMenu()
        menu.set_recents((("one.pyv", "/a/one.pyv"),))
        recent_menu = _open_recent_menu(menu)
        seen = []
        menu.clearRecentRequested.connect(lambda: seen.append("clear"))
        _find_action(recent_menu, "Clear Recent").trigger()
        assert seen == ["clear"]


# ---------------------------------------------------------------------------
# EditMenu
# ---------------------------------------------------------------------------


class _FakeHistory(QObject):
    """A duck-typed stand-in for ``HistoryController`` (this file stays
    import-free of ``_pva.controllers``, mirroring ``canvas_tab``'s own
    test-file convention) -- a real Qt ``Signal`` needs a real
    ``QObject``."""

    historyChanged = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.can_undo = False
        self.can_redo = False
        self.undo_label: str | None = None
        self.redo_label: str | None = None
        self.undo_calls = 0
        self.redo_calls = 0

    def undo(self) -> None:
        self.undo_calls += 1

    def redo(self) -> None:
        self.redo_calls += 1


@pytest.mark.gui
class TestEditMenu:
    def test_initial_state_is_disabled_with_plain_labels(self, qapp) -> None:
        from _pva.views import EditMenu

        menu = EditMenu(_FakeHistory())
        assert not menu.undo_action.isEnabled()
        assert not menu.redo_action.isEnabled()
        assert menu.undo_action.text() == "Undo"
        assert menu.redo_action.text() == "Redo"

    def test_enablement_and_labels_follow_history_changed(self, qapp) -> None:
        from _pva.views import EditMenu

        history = _FakeHistory()
        menu = EditMenu(history)

        history.can_undo = True
        history.undo_label = "Connect"
        history.historyChanged.emit()
        assert menu.undo_action.isEnabled()
        assert menu.undo_action.text() == "Undo Connect"
        assert not menu.redo_action.isEnabled()

        history.can_redo = True
        history.redo_label = "Add Node"
        history.historyChanged.emit()
        assert menu.redo_action.isEnabled()
        assert menu.redo_action.text() == "Redo Add Node"

        history.can_undo = False
        history.historyChanged.emit()
        assert not menu.undo_action.isEnabled()
        assert menu.undo_action.text() == "Undo"

    def test_actions_call_history_undo_and_redo(self, qapp) -> None:
        from _pva.views import EditMenu

        history = _FakeHistory()
        history.can_undo = True
        history.can_redo = True
        menu = EditMenu(history)
        menu.undo_action.trigger()
        assert history.undo_calls == 1
        menu.redo_action.trigger()
        assert history.redo_calls == 1

    def test_focused_line_edit_suppresses_the_trigger(self, qapp) -> None:
        from PySide6.QtWidgets import QLineEdit

        from _pva.views import EditMenu

        history = _FakeHistory()
        history.can_undo = True
        menu = EditMenu(history)
        line_edit = QLineEdit()
        line_edit.show()
        line_edit.setFocus()
        qapp.processEvents()
        try:
            assert qapp.focusWidget() is line_edit  # sanity: focus really moved
            menu.undo_action.trigger()
        finally:
            line_edit.deleteLater()
        assert history.undo_calls == 0


# ---------------------------------------------------------------------------
# Acceptor menu / holder menu (SCHEMA, "Canvas right-click menu")
# ---------------------------------------------------------------------------


class TestAcceptorMenu:
    def test_acceptor_menu_flat_then_separator_then_more(self, offscreen_qapp):
        from _pva.views import build_acceptor_menu

        # 6 PRIORITY-order matches, capped to the first 4 -- "Read"
        # sits after Trace Forward/Backward in PRIORITY, so it (and
        # they) land in "More" once the cap is reached.
        matches = [
            ("MAS File", "path"),
            ("Custom 3D File", "path"),
            ("Tracer", "r"),
            ("Read", "reader"),
            ("Trace Forward", "tracer"),
            ("Trace Backward", "tracer"),
        ]
        menu = build_acceptor_menu(matches, NODE_REGISTRY, lambda t, p: None, cap=4)
        actions = menu.actions()
        labels = [a.text() for a in actions]
        assert labels[:4] == ["MAS File", "Custom 3D File", "Tracer", "Trace Forward"]
        assert actions[4].isSeparator()
        assert labels[5] == "More"
        assert actions[5].menu() is not None

    def test_acceptor_menu_more_groups_by_menu_path(self, offscreen_qapp):
        from _pva.views import build_acceptor_menu

        matches = [
            ("MAS File", "path"),
            ("Trace Forward", "tracer"),
            ("Trace Backward", "tracer"),
        ]
        menu = build_acceptor_menu(matches, NODE_REGISTRY, lambda t, p: None, cap=1)
        # Keep every intermediate QAction/QMenu bound to a named local
        # -- PySide6 has been observed to garbage-collect a submenu
        # early when only a throwaway generator expression's `.menu()`
        # result is kept (the QAction pairing the two is what actually
        # owns it).
        more_action = None
        for action in menu.actions():
            if action.text() == "More":
                more_action = action
        more = more_action.menu()
        gens_action = None
        for action in more.actions():
            if action.text() == "Generators":
                gens_action = action
        gens = gens_action.menu()
        tracer_action = None
        for action in gens.actions():
            if action.text() == "Tracer":
                tracer_action = action
        tracer_submenu = tracer_action.menu()
        labels = [a.text() for a in tracer_submenu.actions()]
        assert set(labels) == {"Trace Forward", "Trace Backward"}

    def test_acceptor_menu_without_rest_has_no_more(self, offscreen_qapp):
        from _pva.views import build_acceptor_menu

        matches = [("MAS File", "path"), ("Read", "reader")]
        menu = build_acceptor_menu(matches, NODE_REGISTRY, lambda t, p: None, cap=10)
        labels = [a.text() for a in menu.actions()]
        assert "More" not in labels
        assert not any(a.isSeparator() for a in menu.actions())

    def test_acceptor_menu_pick_passes_port(self, offscreen_qapp):
        from _pva.views import build_acceptor_menu

        picked: list[tuple[str, str]] = []
        matches = [("MAS File", "path"), ("Read", "reader")]
        menu = build_acceptor_menu(
            matches, NODE_REGISTRY, lambda t, p: picked.append((t, p)), cap=10
        )
        actions = menu.actions()
        actions[1].trigger()
        assert picked == [("Read", "reader")]

    def test_acceptor_menu_empty_shows_disabled_placeholder(self, offscreen_qapp):
        from _pva.views import build_acceptor_menu

        menu = build_acceptor_menu([], NODE_REGISTRY, lambda t, p: None)
        actions = menu.actions()
        assert len(actions) == 1
        assert actions[0].text() == "No compatible node types"
        assert not actions[0].isEnabled()


class TestHolderMenu:
    def test_holder_menu_lists_holder_types_in_order(self, offscreen_qapp):
        from _pva.base.nodes.holders import HOLDER_TYPES
        from _pva.views import build_holder_menu

        picked: list[str] = []
        menu = build_holder_menu(HOLDER_TYPES, picked.append)
        labels = [a.text() for a in menu.actions()]
        assert labels == [f"Add {name}" for name in HOLDER_TYPES]
        menu.actions()[0].trigger()
        assert picked == [HOLDER_TYPES[0]]

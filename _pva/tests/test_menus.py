"""Tests for _pva/views/menus.py: the Nodes-menu tree builder, the
Groups menu (replacing Quick Add), and the Actions menu.
"""

from __future__ import annotations

import pytest
from PySide6.QtCore import QEvent, QObject, Signal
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
from _pva.views import (
    ACTION_SPECS,
    ORDER_ACTIONS,
    ORDER_SPECS,
    SELECT_ACTIONS,
    SELECT_SPECS,
    action_enablement,
)
from _pva.views import groups_menu_spec, GroupsMenu
from _pva.views import ask_group_name, ask_name, ask_save_name, load_template_or_report, groups_snapshot
from _pva.views import FileMenu, recent_entries
from _pva.views import build_add_menu, clear_menu_tree, refill_add_menu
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

    def test_sonification_menu_hidden_by_default(self):
        assert "Sonification" in {s.menu_path[0] for s in NODE_REGISTRY.values() if s.menu_path}
        assert "Sonification" not in menu_tree(NODE_REGISTRY)["submenus"]
        assert "Speaker" not in all_actions(menu_tree(NODE_REGISTRY))

    def test_sonification_menu_present_with_the_feature(self, sonification):
        tree = menu_tree(NODE_REGISTRY)
        assert "Sonification" in tree["submenus"]
        assert "Speaker" in all_actions(tree)
        assert "Snapshot" not in all_actions(tree)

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
            "Trace Domain",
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

    def test_tracer_submenu_and_vector_field_stay_distinct(self):
        gens = menu_tree(NODE_REGISTRY)["submenus"]["Generators"]
        assert set(gens["submenus"]["Tracer"]["actions"]) == {
            "Tracer",
            "Trace Domain",
            "Trace Multi Domain",
            "Flow Along Lines",
        }
        assert "Vector Field" in gens["actions"]
        assert "Vector Field" not in gens["submenus"]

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
            "Spherical Wedge",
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

    def test_integer_primitives_follow_their_float_twins(self):
        tree = menu_tree(NODE_REGISTRY)
        actions = list(tree["submenus"]["Primitives"]["actions"])
        order = [
            name
            for name in actions
            if name
            in {
                "Number",
                "Integer",
                "DateTime",
                "Constant",
                "Vector",
                "Integer Vector",
                "Range",
                "Integer Range",
            }
        ]
        assert order == [
            "Number",
            "Integer",
            "DateTime",
            "Constant",
            "Vector",
            "Integer Vector",
            "Range",
            "Integer Range",
        ]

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
        from _pva.base.favorites import Favorites
        from _pva.views import build_canvas_menu
        from _pva.views.favorites_ui import FavoritesMenu

        menus.append(
            build_actions_menu(
                action_enablement(1, False),
                lambda key: None,
                on_favorite=lambda: None,
            )
        )
        favorites_menu = FavoritesMenu(
            Favorites([("node", "Slice")], autosave=False),
            NODE_REGISTRY,
            lambda *a, **kw: None,
        )
        menus.append(favorites_menu)
        canvas_menu = build_canvas_menu(
            NODE_REGISTRY,
            lambda t: None,
            lambda p: None,
            TemplateTree(),
            TemplateTree(),
            favorite_nodes=["Slice"],
            favorites_shown=True,
        )
        menus.append(canvas_menu)
        menus += canvas_menu.findChildren(QMenu)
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


def _submenu_count(tree) -> int:
    return len(tree["submenus"]) + sum(
        _submenu_count(sub) for sub in tree["submenus"].values()
    )


class TestRefillAddMenu:
    @staticmethod
    def _top_titles(menu) -> set[str]:
        return {a.text() for a in menu.actions() if a.menu() is not None}

    def test_refill_follows_the_feature_switch(self, offscreen_qapp, sonification):
        from PySide6.QtWidgets import QMenu
        from _pva.base.features import set_sonification

        menu = build_add_menu(NODE_REGISTRY, lambda *a, **kw: None)
        assert "Sonification" in self._top_titles(menu)

        # The fixture's environment override pins the switch; drop it to
        # drive the persisted one.
        import os

        os.environ.pop("PVA_SONIFICATION")
        set_sonification(False)
        refill_add_menu(menu, NODE_REGISTRY, lambda *a, **kw: None)
        assert "Sonification" not in self._top_titles(menu)
        assert "Speaker" not in {a.text() for a in all_menu_actions(menu)}

        set_sonification(True)
        refill_add_menu(menu, NODE_REGISTRY, lambda *a, **kw: None)
        assert "Sonification" in self._top_titles(menu)
        assert "Speaker" in {a.text() for a in all_menu_actions(menu)}

    def test_no_leftover_submenus(self, offscreen_qapp, sonification):
        from PySide6.QtWidgets import QMenu

        menu = build_add_menu(NODE_REGISTRY, lambda *a, **kw: None)
        for _ in range(2):
            refill_add_menu(menu, NODE_REGISTRY, lambda *a, **kw: None)
        offscreen_qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        assert len(menu.findChildren(QMenu)) == _submenu_count(menu_tree(NODE_REGISTRY))

    def test_shortcuts_survive_a_refill(self, offscreen_qapp):
        menu = build_add_menu(NODE_REGISTRY, lambda *a, **kw: None)
        refill_add_menu(menu, NODE_REGISTRY, lambda *a, **kw: None)
        plot = [a for a in all_menu_actions(menu) if a.text() == "Plot"]
        assert plot and plot[0].shortcut().toString()

    def test_clear_menu_tree_empties_the_menu(self, offscreen_qapp):
        menu = build_add_menu(NODE_REGISTRY, lambda *a, **kw: None)
        clear_menu_tree(menu)
        assert menu.actions() == []


def all_menu_actions(menu):
    for action in menu.actions():
        if action.menu() is not None:
            yield from all_menu_actions(action.menu())
        else:
            yield action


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
            "select_stale": True,
            "select_cached": True,
            "select_evaluating": True,
            "select_errors": True,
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
            "select_stale": True,
            "select_cached": True,
            "select_evaluating": True,
            "select_errors": True,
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
            "select_stale": True,
            "select_cached": True,
            "select_evaluating": True,
            "select_errors": True,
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

    def test_select_specs_labels_and_actions(self):
        assert dict(SELECT_SPECS) == {
            "select_stale": "Select Stale",
            "select_cached": "Select Cached",
            "select_evaluating": "Select Evaluating",
            "select_errors": "Select Errors",
        }
        assert SELECT_ACTIONS == frozenset(dict(SELECT_SPECS))

    def test_select_actions_enabled_without_a_selection(self):
        for n_selected in (0, 1, 3):
            enablement = action_enablement(n_selected, False)
            assert all(enablement[key] for key in SELECT_ACTIONS)

    def test_actions_menu_has_select_block_after_order_block(self, offscreen_qapp):
        from _pva.views import build_actions_menu

        for with_note in (False, True):
            kwargs = {"on_note": lambda: None} if with_note else {}
            menu = build_actions_menu(
                action_enablement(0, False), lambda key: None, None, **kwargs
            )
            actions = menu.actions()
            labels = [a.text() for a in actions]
            assert labels.index("Select Stale") > labels.index("Send to Front")
            first = labels.index("Select Stale")
            assert actions[first - 1].isSeparator()
            assert all(
                actions[labels.index(label)].isEnabled()
                for _, label in SELECT_SPECS
            )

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

    def test_actions_menu_without_on_favorite_unchanged(self, offscreen_qapp):
        from _pva.views import build_actions_menu

        menu = build_actions_menu(action_enablement(1, False), lambda key: None, None)
        labels = [a.text() for a in menu.actions()]
        assert not any("Favorites" in label for label in labels)

    def test_actions_menu_with_on_favorite_appends_labeled_entry(self, offscreen_qapp):
        from _pva.views import build_actions_menu

        picked: list[None] = []
        menu = build_actions_menu(
            action_enablement(1, False),
            lambda key: None,
            None,
            on_favorite=lambda: picked.append(None),
            favorite_label="Remove from Favorites",
        )
        actions = menu.actions()
        assert actions[-1].text() == "Remove from Favorites"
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

        def fake_get_text(parent, title, label, text=""):
            captured["title"] = title
            captured["label"] = label
            captured["text"] = text
            return "  My Template  ", True

        monkeypatch.setattr(QInputDialog, "getText", staticmethod(fake_get_text))
        assert ask_name(None, "Save as Template") == "My Template"
        assert captured == {"title": "Save as Template", "label": "Name:", "text": ""}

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

        def fake_get_text(parent, title, label, text=""):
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
    def test_refresh_stock_follows_the_feature_switch(self, qapp, sonification) -> None:
        import os

        from PySide6.QtWidgets import QMenu
        from _pva.base.features import set_sonification

        def folders(menu) -> set[str]:
            return {a.text() for a in menu._stock_menu.actions() if a.menu() is not None}

        menu = GroupsMenu()
        assert "Sonification" in folders(menu)
        os.environ.pop("PVA_SONIFICATION")
        set_sonification(False)
        menu.refresh_stock()
        assert "Sonification" not in folders(menu)
        set_sonification(True)
        menu.refresh_stock()
        assert "Sonification" in folders(menu)
        # The rebuilt Stock menu still holds its folder submenus.
        assert menu._stock_menu.findChildren(QMenu)

    def test_stock_menu_built_once(self, qapp) -> None:
        menu = GroupsMenu()
        assert menu._stock_menu.actions()  # at least the shipped stock templates

    def test_stock_menu_nests_folders(self, qapp) -> None:
        from PySide6.QtWidgets import QMenu

        menu = GroupsMenu()
        submenus = {m.title(): m for m in menu._stock_menu.findChildren(QMenu)}
        assert "Fields" in submenus
        assert "Readers" not in submenus
        field_labels = {a.text() for a in submenus["Fields"].actions()}
        assert field_labels == {
            "B Vector Field",
            "J Vector Field",
            "J over B",
            "Null Points",
            "V Vector Field",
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
        assert "Slices" in stock_submenus
        mas_action = next(
            a for a in stock_submenus["Slices"].actions() if a.text() == "Radial Slice"
        )
        mas_action.trigger()
        assert picked == [stock.flat()["Slices / Radial Slice"]]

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

    def test_canvas_menu_favorites_submenu_lists_nodes_then_groups(self, qapp) -> None:
        from pathlib import Path

        from PySide6.QtWidgets import QMenu

        from _pva.views.menus import build_canvas_menu

        added: list[str] = []
        templates: list[Path] = []
        path = Path("/tmp/radial-slice.pyvt")
        menu = build_canvas_menu(
            NODE_REGISTRY,
            added.append,
            templates.append,
            TemplateTree(),
            TemplateTree(),
            favorite_nodes=["Slice"],
            favorite_groups=[("Slices / Radial Slice", path)],
            favorites_shown=True,
        )
        favorites = next(m for m in menu.findChildren(QMenu) if m.title() == "Favorites")
        actions = favorites.actions()
        assert [a.text() for a in actions if not a.isSeparator()] == [
            "Slice",
            "Slices / Radial Slice",
        ]
        assert actions[1].isSeparator()
        actions[0].trigger()
        actions[2].trigger()
        assert added == ["Slice"]
        assert templates == [path]

    def test_canvas_menu_favorites_absent_unless_shown(self, qapp) -> None:
        from PySide6.QtWidgets import QMenu

        from _pva.views.menus import build_canvas_menu

        menu = build_canvas_menu(
            NODE_REGISTRY, lambda t: None, lambda p: None, TemplateTree(), TemplateTree()
        )
        assert "Favorites" not in [m.title() for m in menu.findChildren(QMenu)]

    def test_canvas_menu_omits_optimize_layout_without_callback(self, qapp) -> None:
        from _pva.views.menus import build_canvas_menu

        menu = build_canvas_menu(
            NODE_REGISTRY, lambda t: None, lambda p: None, TemplateTree(), TemplateTree()
        )
        assert "Optimize Layout" not in [a.text() for a in menu.actions()]


# -----------------------------------------------------------------------------
# Favorites menu and helpers
# -----------------------------------------------------------------------------


class TestFavoritesMenu:
    @staticmethod
    def _menu(favorites=None, calls=None, groups_provider=None):
        from _pva.base.favorites import Favorites
        from _pva.views.favorites_ui import FavoritesMenu

        calls = calls if calls is not None else []
        return FavoritesMenu(
            favorites if favorites is not None else Favorites(autosave=False),
            NODE_REGISTRY,
            lambda *a, **kw: calls.append((a, kw)),
            groups_provider=groups_provider,
        )

    @staticmethod
    def _mas_row():
        from _pva.base.templates import stock_groups_dir

        path = stock_groups_dir() / "Slices" / "radial-slice.pyvt"
        return ("stock:Slices/radial-slice", "Slices / Radial Slice", path)

    def test_title_and_none_placeholder(self, offscreen_qapp):
        menu = self._menu()
        assert menu.title() == "Favorites"
        assert [a.text() for a in menu.actions() if not a.isSeparator()] == [
            "(none)",
            "Clear Favorites",
        ]
        assert not menu.actions()[0].isEnabled()
        assert not menu.actions()[-1].isEnabled()

    def test_rows_nodes_separator_groups(self, offscreen_qapp):
        menu = self._menu()
        menu.set_rows(["Slice", "Tracer"], [self._mas_row()])
        actions = menu.actions()
        assert [a.text() for a in actions if not a.isSeparator()] == [
            "Slice",
            "Tracer",
            "Slices / Radial Slice",
            "Clear Favorites",
        ]
        assert actions[2].isSeparator()
        assert actions[-2].isSeparator()

    def test_node_pick_cascades_after_hide(self, offscreen_qapp):
        calls: list = []
        menu = self._menu(calls=calls)
        menu.set_rows(["Slice"], [])
        menu.aboutToHide.emit()
        menu.actions()[0].trigger()
        assert calls == [(("Slice", None), {"cascade": True})]

    def test_group_pick_emits_template(self, offscreen_qapp):
        menu = self._menu()
        menu.set_rows([], [self._mas_row()])
        got: list = []
        menu.templateRequested.connect(got.append)
        menu.actions()[0].trigger()
        assert [t.name for t in got] == ["Radial Slice"]

    def test_bad_group_reports_error(self, offscreen_qapp, tmp_path):
        menu = self._menu()
        errors: list[str] = []
        menu.on_error = errors.append
        menu.set_rows([], [("user:gone", "Gone", tmp_path / "gone.pyvt")])
        got: list = []
        menu.templateRequested.connect(got.append)
        menu.actions()[0].trigger()
        assert got == []
        assert errors

    def test_about_to_show_rebuild_prunes_missing(self, offscreen_qapp):
        from _pva.base.favorites import Favorites

        favorites = Favorites(
            [("node", "Slice"), ("node", "NoSuchType"), ("group", "user:gone")],
            autosave=False,
        )
        menu = self._menu(favorites, groups_provider=lambda: (TemplateTree(), TemplateTree()))
        menu.aboutToShow.emit()
        assert [a.text() for a in menu.actions() if not a.isSeparator()] == [
            "Slice",
            "Clear Favorites",
        ]

    def test_clear_favorites_empties_store_and_menu(self, offscreen_qapp):
        from _pva.base.favorites import Favorites

        favorites = Favorites([("node", "Slice"), ("group", "user:gone")], autosave=False)
        menu = self._menu(favorites, groups_provider=lambda: (TemplateTree(), TemplateTree()))
        menu.aboutToShow.emit()
        clear = menu.actions()[-1]
        assert clear.text() == "Clear Favorites" and clear.isEnabled()
        clear.trigger()
        assert favorites.entries == []
        menu.aboutToShow.emit()
        assert [a.text() for a in menu.actions() if not a.isSeparator()] == [
            "(none)",
            "Clear Favorites",
        ]
        assert not menu.actions()[-1].isEnabled()

    def test_clear_enabled_for_stale_only_store(self, offscreen_qapp):
        # Every entry prunes at display time, so the rows show "(none)",
        # yet the file still holds entries -- Clear must stay available.
        from _pva.base.favorites import Favorites

        favorites = Favorites([("node", "NoSuchType")], autosave=False)
        menu = self._menu(favorites, groups_provider=lambda: (TemplateTree(), TemplateTree()))
        menu.aboutToShow.emit()
        assert menu.actions()[0].text() == "(none)"
        assert menu.actions()[-1].isEnabled()


class TestFavoriteHelpers:
    def test_node_favorite_label_flips(self):
        from _pva.base.favorites import Favorites
        from _pva.views import node_favorite_label

        favorites = Favorites(autosave=False)
        assert node_favorite_label(favorites, "Slice") == "Add to Favorites"
        favorites.add(("node", "Slice"))
        assert node_favorite_label(favorites, "Slice") == "Remove from Favorites"

    def test_node_favorite_option_toggles(self):
        from _pva.base.favorites import Favorites
        from _pva.views.favorites_ui import node_favorite_option

        favorites = Favorites(autosave=False)
        label, callback = node_favorite_option(favorites, "Slice")
        assert label == "Add to Favorites"
        callback()
        assert ("node", "Slice") in favorites

    def test_favorite_rows_prunes_and_resolves(self):
        from _pva.base.favorites import Favorites
        from _pva.base.templates import stock_groups
        from _pva.views import favorite_rows

        favorites = Favorites(
            [
                ("node", "Slice"),
                ("node", "NoSuchType"),
                ("group", "stock:Slices/radial-slice"),
                ("group", "stock:Slices/missing"),
            ],
            autosave=False,
        )
        nodes, groups = favorite_rows(
            favorites, NODE_REGISTRY, stock_groups(), TemplateTree()
        )
        assert nodes == ["Slice"]
        assert [(k, label) for k, label, _p in groups] == [
            ("stock:Slices/radial-slice", "Slices / Radial Slice")
        ]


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


class TestHelpMenu:
    def test_title_actions_and_shortcut(self, offscreen_qapp):
        from _pva.views.menus import HelpMenu

        menu = HelpMenu()
        assert menu.title() == "Help"
        assert [a.text() for a in menu.actions()] == [
            "PyVisual Help",
            "",
            "Report an Issue…",
        ]
        assert menu.actions()[1].isSeparator()
        assert _find_action(menu, "PyVisual Help").shortcut().toString()

    def test_actions_emit_their_signals(self, offscreen_qapp):
        from _pva.views.menus import HelpMenu

        menu = HelpMenu()
        seen: list[str] = []
        menu.helpRequested.connect(lambda: seen.append("help"))
        _find_action(menu, "PyVisual Help").trigger()
        assert seen == ["help"]
        menu.feedbackRequested.connect(lambda: seen.append("feedback"))
        _find_action(menu, "Report an Issue…").trigger()
        assert seen == ["help", "feedback"]


class TestOpenLink:
    def test_logs_opened_or_error_through_the_seam(self, monkeypatch):
        from _pva.views import menubar, menus
        from _pva.views.branding import DOCS_URL

        lines: list[tuple] = []

        class FakeWindow:
            def _log(self, source, message, ok=True):
                lines.append((source, message, ok))

        opened: list[str] = []
        monkeypatch.setattr(menus, "open_external_url", lambda u: opened.append(u) or True)
        menubar._open_link(FakeWindow(), DOCS_URL)
        monkeypatch.setattr(menus, "open_external_url", lambda u: False)
        menubar._open_link(FakeWindow(), DOCS_URL)
        assert opened == [DOCS_URL]
        assert lines == [
            ("help", f"opened {DOCS_URL}", True),
            ("help", f"could not open {DOCS_URL}", False),
        ]


class TestOpenPvaHome:
    def test_creates_the_folder_opens_it_and_logs(self, monkeypatch, tmp_path):
        from _pva.views import menubar, menus

        home = tmp_path / "pva_home"
        monkeypatch.setenv("PVA_HOME", str(home))
        lines: list[tuple] = []

        class FakeWindow:
            def _log(self, source, message, ok=True):
                lines.append((source, message, ok))

        opened: list[str] = []
        monkeypatch.setattr(menus, "open_external_url", lambda u: opened.append(u) or True)
        menubar._open_pva_home(FakeWindow())
        assert home.is_dir()
        assert opened == [home.as_uri()]
        assert lines == [("file", f"opened {home}", True)]

        monkeypatch.setattr(menus, "open_external_url", lambda u: False)
        menubar._open_pva_home(FakeWindow())
        assert lines[-1] == ("file", f"could not open {home}", False)


class TestFileMenu:
    def test_title_and_action_order(self, offscreen_qapp):
        menu = FileMenu()
        assert menu.title() == "File"
        texts = [a.text() for a in menu.actions() if not a.isSeparator()]
        assert texts == [
            "New Session",
            "New from Template",
            "Browse Templates…",
            "Open Session…",
            "Open Recent",
            "Reload Session",
            "Save Session",
            "Save Session As…",
            "Save as Template…",
            "Export",
            "Download All Assets…",
            "PVA Home",
            "Settings…",
            "About PyVisual Application",
        ]
        actions = menu.actions()

        def before(text: str) -> bool:
            idx = next(i for i, a in enumerate(actions) if a.text() == text)
            return actions[idx - 1].isSeparator()

        assert not before("Browse Templates…")
        assert not before("Open Session…")
        assert before("Save Session")
        assert before("Export")
        assert before("Download All Assets…")
        assert not before("PVA Home")
        assert before("Settings…")
        assert not before("About PyVisual Application")

    def test_about_has_about_role(self, offscreen_qapp):
        from PySide6.QtGui import QAction

        action = _find_action(FileMenu(), "About PyVisual Application")
        assert action.menuRole() == QAction.MenuRole.AboutRole

    def test_about_emits(self, offscreen_qapp):
        menu = FileMenu()
        seen: list[bool] = []
        menu.aboutRequested.connect(lambda: seen.append(True))
        _find_action(menu, "About PyVisual Application").trigger()
        assert seen == [True]

    def test_browse_templates_emits(self, offscreen_qapp):
        menu = FileMenu()
        seen: list[bool] = []
        menu.browseTemplatesRequested.connect(lambda: seen.append(True))
        _find_action(menu, "Browse Templates…").trigger()
        assert seen == [True]

    def test_export_menu_is_inserted_as_submenu(self, offscreen_qapp):
        from PySide6.QtWidgets import QMenu

        export = QMenu("Export")
        menu = FileMenu(export_menu=export)
        action = _find_action(menu, "Export")
        assert action.menu() is export
        assert action.isEnabled()

    def test_export_placeholder_is_disabled(self, offscreen_qapp):
        menu = FileMenu()
        action = _find_action(menu, "Export")
        assert action.menu() is not None
        assert not action.isEnabled()

    def test_download_assets_emits_and_flips_text(self, offscreen_qapp):
        menu = FileMenu()
        action = _find_action(menu, "Download All Assets…")
        seen: list[bool] = []
        menu.downloadAssetsRequested.connect(lambda: seen.append(True))
        action.trigger()
        assert seen == [True]
        menu.set_download_running(True)
        assert action.text() == "Cancel Asset Download"
        menu.set_download_running(False)
        assert action.text() == "Download All Assets…"

    def test_pva_home_emits(self, offscreen_qapp):
        menu = FileMenu()
        seen: list[bool] = []
        menu.pvaHomeRequested.connect(lambda: seen.append(True))
        _find_action(menu, "PVA Home").trigger()
        assert seen == [True]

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

    def test_reload_follows_open_recent_disabled_and_emits(self, offscreen_qapp):
        menu = FileMenu()
        texts = [a.text() for a in menu.actions() if not a.isSeparator()]
        assert texts.index("Reload Session") == texts.index("Open Recent") + 1
        action = menu.reload_action
        assert not action.isEnabled()
        assert action.shortcut().toString()
        seen: list[bool] = []
        menu.reloadRequested.connect(lambda: seen.append(True))
        action.setEnabled(True)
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
        # sits after Trace Domain in PRIORITY, so it (and the matches
        # after it) land in "More" once the cap is reached.
        matches = [
            ("MAS File", "path"),
            ("Custom 3D File", "path"),
            ("Tracer", "r"),
            ("Trace Domain", "tracer"),
            ("Read", "reader"),
            ("Extract", "reader"),
        ]
        menu = build_acceptor_menu(matches, NODE_REGISTRY, lambda t, p: None, cap=4)
        actions = menu.actions()
        labels = [a.text() for a in actions]
        assert labels[:4] == ["MAS File", "Custom 3D File", "Tracer", "Trace Domain"]
        assert actions[4].isSeparator()
        assert labels[5] == "More"
        assert actions[5].menu() is not None

    def test_acceptor_menu_more_groups_by_menu_path(self, offscreen_qapp):
        from _pva.views import build_acceptor_menu

        matches = [
            ("MAS File", "path"),
            ("Trace Domain", "tracer"),
            ("Trace Multi Domain", "tracer"),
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
        assert set(labels) == {"Trace Domain", "Trace Multi Domain"}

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


class TestAskSaveName:
    """``ask_save_name`` -- name prompt plus an overwrite check against
    ``target(name)``; ``confirm_replace`` is a module attribute so it
    is monkeypatched here (never a real modal)."""

    @staticmethod
    def _script(monkeypatch, answers: list[tuple[str, bool]], prefilled: list[str]):
        from PySide6.QtWidgets import QInputDialog

        def fake_get_text(parent, title, label, text=""):
            prefilled.append(text)
            return answers.pop(0)

        monkeypatch.setattr(QInputDialog, "getText", staticmethod(fake_get_text))

    def test_fresh_name_never_confirms(self, offscreen_qapp, monkeypatch, tmp_path) -> None:
        from _pva.views import menus

        self._script(monkeypatch, [("Fresh", True)], [])
        monkeypatch.setattr(
            menus, "confirm_replace", lambda *a: pytest.fail("confirm_replace called")
        )
        assert ask_save_name(None, "T", lambda n: tmp_path / f"{n}.x", "group") == "Fresh"

    def test_existing_target_confirmed_returns_name(
        self, offscreen_qapp, monkeypatch, tmp_path
    ) -> None:
        from _pva.views import menus

        (tmp_path / "Taken.x").write_text("")
        asked: list[tuple[Path, str]] = []

        def fake_confirm(parent, path, what):
            asked.append((path, what))
            return True

        monkeypatch.setattr(menus, "confirm_replace", fake_confirm)
        self._script(monkeypatch, [("Taken", True)], [])
        assert ask_save_name(None, "T", lambda n: tmp_path / f"{n}.x", "template") == "Taken"
        assert asked == [(tmp_path / "Taken.x", "template")]

    def test_declined_replace_reprompts_with_name_prefilled(
        self, offscreen_qapp, monkeypatch, tmp_path
    ) -> None:
        from _pva.views import menus

        (tmp_path / "Taken.x").write_text("")
        monkeypatch.setattr(menus, "confirm_replace", lambda *a: False)
        prefilled: list[str] = []
        self._script(monkeypatch, [("Taken", True), ("Other", True)], prefilled)
        assert ask_save_name(None, "T", lambda n: tmp_path / f"{n}.x", "group") == "Other"
        assert prefilled == ["", "Taken"]

    def test_cancel_after_declined_replace_is_none(
        self, offscreen_qapp, monkeypatch, tmp_path
    ) -> None:
        from _pva.views import menus

        (tmp_path / "Taken.x").write_text("")
        monkeypatch.setattr(menus, "confirm_replace", lambda *a: False)
        self._script(monkeypatch, [("Taken", True), ("Taken", False)], [])
        assert ask_save_name(None, "T", lambda n: tmp_path / f"{n}.x", "group") is None

    def test_group_name_collides_through_slug(self, offscreen_qapp, monkeypatch) -> None:
        # "My Group" and "my-group!" normalize to the same .pyvt -- the
        # second spelling must still trip the overwrite prompt.
        from _pva.base.paths import ensure_dir, groups_dir
        from _pva.base.templates import template_path
        from _pva.views import menus

        existing = template_path(ensure_dir(groups_dir()), "My Group")
        existing.write_text("")
        asked: list[Path] = []

        def fake_confirm(parent, path, what):
            asked.append(path)
            assert what == "group"
            return True

        monkeypatch.setattr(menus, "confirm_replace", fake_confirm)
        self._script(monkeypatch, [("my-group!", True)], [])
        assert ask_group_name(None) == "my-group!"
        assert asked == [existing]

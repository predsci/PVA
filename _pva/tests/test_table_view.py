"""Tests for views/table_view.py: the dataset value table's Qt model,
window, and owner (SCHEMA, "Node representation (graphical)" -- the
table icon's pop-out)."""

from __future__ import annotations

from typing import ClassVar

from astropy import units as u
from PySide6.QtCore import QModelIndex, QObject, Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication, QFormLayout

from _pva.base import Graph
from _pva.base.graph import PassResult
from _pva.base.nodes.abc import Kind, PrimitiveNode
from _pva.base.primitives import Array
from _pva.base.tabular import format_cell, table_for
from _pva.models.graph import GraphModel
from _pva.models.payload import payload_summary
from _pva.tests.helpers import ArraySource, make_grid, make_stack
from _pva.views.style import FONTS
from _pva.views.table_view import DatasetTableModel, DatasetTables, DatasetTableWindow


# ---------------------------------------------------------------------------
# DatasetTableModel
# ---------------------------------------------------------------------------


class TestDatasetTableModel:
    def test_counts_headers_data_flags_are_read_only(self, offscreen_qapp):
        ds = make_stack((3,), nvals=1)
        table = table_for(ds, "v0")
        model = DatasetTableModel()
        model.set_table(table)

        assert model.rowCount() == 3
        assert model.columnCount() == len(table.columns)

        index = model.index(0, 0)
        assert model.flags(index) == (
            Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        )
        assert model.data(index, Qt.ItemDataRole.DisplayRole) == table.cell(0, 0)

        vheader = model.headerData(
            0, Qt.Orientation.Vertical, Qt.ItemDataRole.DisplayRole
        )
        assert vheader == "0"

        col = [c.name for c in table.columns].index("points_r")
        header = model.headerData(
            col, Qt.Orientation.Horizontal, Qt.ItemDataRole.DisplayRole
        )
        assert header == f"points_r [{table.columns[col].unit}]"

        assert model.data(QModelIndex(), Qt.ItemDataRole.DisplayRole) is None
        assert model.rowCount(model.index(0, 0)) == 0

    def test_highlight_column_bolds_only_the_matching_header(self, offscreen_qapp):
        ds = make_stack((3,), nvals=1)
        table = table_for(ds, "v0")
        model = DatasetTableModel()
        model.set_table(table)
        col = [c.name for c in table.columns].index("v0")
        other = 0

        model.highlight_column("v0")
        font = model.headerData(
            col, Qt.Orientation.Horizontal, Qt.ItemDataRole.FontRole
        )
        assert isinstance(font, QFont) and font.bold()
        assert (
            model.headerData(other, Qt.Orientation.Horizontal, Qt.ItemDataRole.FontRole)
            is None
        )

        model.highlight_column(None)
        assert (
            model.headerData(col, Qt.Orientation.Horizontal, Qt.ItemDataRole.FontRole)
            is None
        )


# ---------------------------------------------------------------------------
# DatasetTableWindow
# ---------------------------------------------------------------------------


def _make_window(component: str = "v0", ds=None):
    ds = ds if ds is not None else make_stack((3,), nvals=1)
    summary = payload_summary(ds)
    window = DatasetTableWindow(
        "My Node", "Cartesian Grid", 7, component, ds, summary, parent=None
    )
    window.show()  # isVisible() reflects the ancestor chain too
    return window, ds, summary


class TestDatasetTableWindow:
    def test_window_is_not_a_tool_window(self, offscreen_qapp, applied_chrome):
        window, _ds, _summary = _make_window()
        kind = window.windowFlags() & Qt.WindowType.WindowType_Mask
        assert kind == Qt.WindowType.Window

    def test_title_and_info_rows(self, offscreen_qapp, applied_chrome):
        window, _ds, _summary = _make_window()
        assert window.windowTitle() == "My Node · v0"

        form = window._form
        rows = [
            (
                form.itemAt(i, QFormLayout.ItemRole.LabelRole).widget().text(),
                form.itemAt(i, QFormLayout.ItemRole.FieldRole).widget().text(),
            )
            for i in range(form.rowCount())
        ]
        labels = dict(rows)
        assert labels["Node"] == "My Node · Cartesian Grid · id 7"
        assert labels["Payload"] == _summary.caption
        assert labels["Component"] == "v0"
        assert labels["Role"] == "value"
        assert "Shape" in labels
        assert "Dtype" in labels
        assert "Unit" in labels

    def test_stale_label_hidden_then_visible(self, offscreen_qapp, applied_chrome):
        window, _ds, _summary = _make_window()
        assert window._stale_label.isVisible() is False
        window.set_stale(True)
        assert window._stale_label.isVisible() is True
        window.set_stale(False)
        assert window._stale_label.isVisible() is False

    def test_cell_font_is_monospace(self, offscreen_qapp, applied_chrome):
        window, _ds, _summary = _make_window()
        font = window._view.font()
        expected_family = str(FONTS["terminal_family"])
        assert (
            font.family() == expected_family
            or font.styleHint() == QFont.StyleHint.Monospace
        )

        window.refresh_style()
        font = window._view.font()
        assert (
            font.family() == expected_family
            or font.styleHint() == QFont.StyleHint.Monospace
        )

    def test_slab_spinner_changes_pinned_index_and_contents(
        self, offscreen_qapp, applied_chrome
    ):
        ds = make_grid(4, 3, 2, nvals=1)
        window, _ds, _summary = _make_window(component="values", ds=ds)
        spin = window._axis_widgets["r"]
        assert spin.minimum() == 0
        assert spin.maximum() == 3

        spin.setValue(2)
        raw_full = ds.values["v0"].value
        assert window._model.table.cell(0, 0) == format_cell(raw_full[2, 0, 0])
        assert window._model.table.cell(1, 1) == format_cell(raw_full[2, 1, 1])

    def test_ctrl_c_copies_selection_as_tsv(self, offscreen_qapp, applied_chrome):
        window, _ds, _summary = _make_window()
        window._view.selectRow(0)
        window._copy_selection()
        clipboard = QApplication.clipboard()
        text = clipboard.text()
        lines = text.splitlines()
        names = [c.name for c in window._model.table.columns]
        assert lines[0].split("\t")[0] == "index"
        assert lines[1].split("\t")[names.index("index")] == "0"


# ---------------------------------------------------------------------------
# DatasetTables
# ---------------------------------------------------------------------------


class _PinnedSource(PrimitiveNode):
    """A node whose cache policy is pinned (Snapshot/Accumulator-like) --
    the owner must never call ``set_force_cache`` for it."""

    cache_policy_pinned: ClassVar[str | None] = "always"

    def output_kind(self) -> Kind:
        return Kind("primitive", "array")

    def evaluate(self, inputs: dict[str, object]) -> Array:
        return Array(u.Quantity([1.0]))


class _StackSource(PrimitiveNode):
    """A node producing a stack with one named value component."""

    def output_kind(self) -> Kind:
        return Kind("dataset", "stack")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return make_stack((3,), nvals=1)


def _make_owner():
    gmodel = GraphModel(Graph())
    calls: dict[str, list] = {"set_force_cache": [], "evaluate_now": [], "log": []}

    def set_force_cache(node_id: int, on: bool) -> bool:
        calls["set_force_cache"].append((node_id, on))
        return True

    def evaluate_now(node_id: int) -> None:
        calls["evaluate_now"].append(node_id)

    def log(source: str, message: str, ok: bool) -> None:
        calls["log"].append((source, message, ok))

    owner = DatasetTables(
        None,
        graph_model=lambda: gmodel,
        set_force_cache=set_force_cache,
        evaluate_now=evaluate_now,
        log=log,
    )
    return owner, gmodel, calls


class TestDatasetTablesOpen:
    def test_open_with_cached_payload_opens_one_window(
        self, offscreen_qapp, applied_chrome
    ):
        owner, gmodel, _calls = _make_owner()
        node = ArraySource()
        nid = gmodel.add_node(node)
        gmodel.base.node(nid).store_cache(Array(u.Quantity([1.0, 2.0, 3.0])))

        owner.open(nid, "")
        assert list(owner._windows) == [(nid, "")]
        window = owner._windows[(nid, "")]

        owner.open(nid, "")
        assert owner._windows[(nid, "")] is window
        assert len(owner._windows) == 1

    def test_open_without_cache_pins_and_evaluates(
        self, offscreen_qapp, applied_chrome
    ):
        owner, gmodel, calls = _make_owner()
        node = ArraySource()
        nid = gmodel.add_node(node)

        owner.open(nid, "")
        assert calls["set_force_cache"] == [(nid, True)]
        assert calls["evaluate_now"] == [nid]
        assert (nid, "") in owner._pending
        assert (nid, "") not in owner._windows

    def test_open_skips_set_force_cache_when_pinned(
        self, offscreen_qapp, applied_chrome
    ):
        owner, gmodel, calls = _make_owner()
        node = _PinnedSource()
        nid = gmodel.add_node(node)

        owner.open(nid, "")
        assert calls["set_force_cache"] == []
        assert calls["evaluate_now"] == [nid]


class TestDatasetTablesPassCompleted:
    def test_pending_node_now_cached_opens_the_window(
        self, offscreen_qapp, applied_chrome
    ):
        owner, gmodel, _calls = _make_owner()
        node = ArraySource()
        nid = gmodel.add_node(node)
        owner.open(nid, "")
        assert (nid, "") in owner._pending

        gmodel.base.node(nid).store_cache(Array(u.Quantity([1.0])))
        owner.pass_completed(PassResult(evaluated=[nid]), (nid,))
        assert (nid, "") not in owner._pending
        assert (nid, "") in owner._windows

    def test_failed_node_drops_the_pending(self, offscreen_qapp, applied_chrome):
        owner, gmodel, calls = _make_owner()
        node = ArraySource()
        nid = gmodel.add_node(node)
        owner.open(nid, "")

        owner.pass_completed(PassResult(failed={nid: "boom"}), (nid,))
        assert (nid, "") not in owner._pending
        assert any("boom" in msg for _s, msg, ok in calls["log"] if not ok)

    def test_vanished_component_closes_the_window(self, offscreen_qapp, applied_chrome):
        owner, gmodel, calls = _make_owner()
        node = _StackSource()
        nid = gmodel.add_node(node)
        gmodel.base.node(nid).store_cache(make_stack((3,), nvals=1))
        owner.open(nid, "v0")
        assert (nid, "v0") in owner._windows

        gmodel.base.node(nid).store_cache(make_stack((3,), nvals=0))
        owner.pass_completed(PassResult(evaluated=[nid]), (nid,))
        assert (nid, "v0") not in owner._windows
        assert any("no longer part" in msg for _s, msg, ok in calls["log"] if not ok)

    def test_pending_component_still_missing_does_not_loop(
        self, offscreen_qapp, applied_chrome
    ):
        """A pending request whose node now has a cache, but whose
        cached payload still lacks the requested component, must be
        dropped and logged directly -- never re-enter ``open()``'s
        pin-and-evaluate path, which would re-add the same pending key
        and re-demand an evaluation forever."""
        owner, gmodel, calls = _make_owner()
        node = _StackSource()
        nid = gmodel.add_node(node)

        owner.open(nid, "v0")
        assert calls["evaluate_now"] == [nid]
        assert (nid, "v0") in owner._pending

        gmodel.base.node(nid).store_cache(make_stack((3,), nvals=0))
        for _ in range(3):
            owner.pass_completed(PassResult(evaluated=[nid]), (nid,))

        assert calls["evaluate_now"] == [nid]  # never re-demanded
        assert (nid, "v0") not in owner._pending
        assert (nid, "v0") not in owner._windows
        assert any("no longer part" in msg for _s, msg, ok in calls["log"] if not ok)


class TestDatasetTablesLifecycle:
    def test_node_removed_closes_windows_and_pending(
        self, offscreen_qapp, applied_chrome
    ):
        owner, gmodel, _calls = _make_owner()
        node = ArraySource()
        nid = gmodel.add_node(node)
        gmodel.base.node(nid).store_cache(Array(u.Quantity([1.0])))
        owner.open(nid, "")
        assert (nid, "") in owner._windows

        owner.node_removed(nid)
        assert (nid, "") not in owner._windows
        assert not owner._pending

    def test_rebind_closes_all_and_clears_pending(self, offscreen_qapp, applied_chrome):
        owner, gmodel, _calls = _make_owner()
        node = ArraySource()
        nid = gmodel.add_node(node)
        gmodel.base.node(nid).store_cache(Array(u.Quantity([1.0])))
        owner.open(nid, "")
        assert owner._windows

        fresh = GraphModel(Graph())
        owner.rebind(fresh)
        assert owner._windows == {}
        assert owner._pending == set()


class _SceneStub(QObject):
    """A minimal stand-in for ``GraphScene``: just the one signal
    ``DatasetTables.wire`` connects to."""

    tableRequested = Signal(int, str)


class _WindowStub(QObject):
    """A minimal stand-in for the main window: a mutable ``.scene``
    attribute, as ``DatasetTables.rebind`` reads it (``getattr(self.
    _window, "scene", None)``)."""

    def __init__(self, scene: _SceneStub) -> None:
        super().__init__()
        self.scene = scene


class _SpyDatasetTables(DatasetTables):
    """Records ``open``/``node_dirtied`` calls instead of acting on
    them, so a wiring test can tell which scene/graph model an emitted
    signal actually reached without exercising the rest of the
    owner's behavior."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.opened: list[tuple[int, str]] = []
        self.dirtied: list[int] = []

    def open(self, node_id: int, component: str) -> None:
        self.opened.append((node_id, component))

    def node_dirtied(self, node_id: int) -> None:
        self.dirtied.append(node_id)


class TestDatasetTablesWireRebind:
    def test_wire_then_rebind_reconnects_scene_and_graph_signals(
        self, offscreen_qapp, applied_chrome
    ):
        g1 = GraphModel(Graph())
        scene1 = _SceneStub()
        window = _WindowStub(scene1)
        owner = _SpyDatasetTables(
            window,
            graph_model=lambda: g1,
            set_force_cache=lambda *a: True,
            evaluate_now=lambda *a: None,
            log=lambda *a: None,
        )
        owner.wire(scene1, g1)

        scene1.tableRequested.emit(1, "a")
        g1.nodeDirtied.emit(2)
        assert owner.opened == [(1, "a")]
        assert owner.dirtied == [2]

        scene2 = _SceneStub()
        g2 = GraphModel(Graph())
        window.scene = scene2
        owner.rebind(g2)

        # The old scene/graph model's emissions are ignored now.
        scene1.tableRequested.emit(3, "b")
        g1.nodeDirtied.emit(4)
        assert owner.opened == [(1, "a")]
        assert owner.dirtied == [2]

        # The fresh scene/graph model's emissions are handled exactly
        # once each.
        scene2.tableRequested.emit(5, "c")
        g2.nodeDirtied.emit(6)
        assert owner.opened == [(1, "a"), (5, "c")]
        assert owner.dirtied == [2, 6]

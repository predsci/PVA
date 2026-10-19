"""Dataset value table: the table icon's pop-out read-only values
window (SCHEMA, "Node representation (graphical)").

:class:`DatasetTableModel` is a plain :class:`QAbstractTableModel` over
one :class:`~_pva.base.tabular.Table`; :class:`DatasetTableWindow` is
the non-modal window (info header, an axis bar for a pinned grid
slab, the table itself); :class:`DatasetTables` is the owner -- single
instance per ``(node_id, component)``, modeled on
:class:`~_pva.views.capture_ui.ExportMenu`'s
:meth:`~_pva.views.capture_ui.ExportMenu.open_animate_editor`: when
the node's cache does not currently hold the requested payload, it
pins the cache (unless already pinned), demands one evaluation, and
opens the window once that pass lands it -- reported to the terminal
either way.  :func:`install_dataset_tables` wires one owner to a
``PvaMainWindow``.

Pyvista-free at import time (SCHEMA house rule): every payload/table
computation lives in :mod:`_pva.base.tabular` (whose :mod:`_pva.base.
mesh` dependency imports pyvista only at call time);
:func:`install_dataset_tables` imports :mod:`_pva.controllers` --
which does pull in pyvista transitively -- lazily, inside the function
body, so importing this module stays cheap.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QObject, Qt
from PySide6.QtGui import QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QSpinBox,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from ..base.errors import ValidationError
from ..base.tabular import Axis, SlabTable, Table, component_info, table_for, tsv
from ..models.payload import payload_summary
from .settings import disable_auto_default
from .style import (
    APP,
    apply_form_spacing,
    apply_pane_margins,
    bold_variant,
    monospace_font,
)

if TYPE_CHECKING:
    from ..base.graph import PassResult
    from ..models.graph import GraphModel
    from ..models.payload import PayloadSummary

__all__ = [
    "DatasetTableModel",
    "DatasetTableWindow",
    "DatasetTables",
    "install_dataset_tables",
]


def _component_available(summary: PayloadSummary, component: str) -> bool:
    """Whether ``component`` is still addressable on ``summary`` --
    ``""`` names a primitive's own value (``summary.shape is not
    None``); anything else must match one of ``summary.components``."""
    if component == "":
        return summary.shape is not None
    return any(c.name == component for c in summary.components)


# ---------------------------------------------------------------------------
# The Qt table model
# ---------------------------------------------------------------------------


class DatasetTableModel(QAbstractTableModel):
    """A read-only :class:`QAbstractTableModel` over one
    :class:`~_pva.base.tabular.Table`."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._table: Table | None = None
        self._highlight: str | None = None

    @property
    def table(self) -> Table | None:
        """The currently displayed table, or ``None`` before the first
        :meth:`set_table`."""
        return self._table

    def set_table(self, table: Table) -> None:
        """Replace the displayed table wholesale."""
        self.beginResetModel()
        self._table = table
        self.endResetModel()

    def highlight_column(self, name: str | None) -> None:
        """Bold the header of the column named ``name`` (the selected
        component); ``None`` clears the highlight. A no-op (correctly
        -- no column ever matches) when no column carries that name."""
        if name == self._highlight:
            return
        self._highlight = name
        if self._table is not None and self._table.columns:
            self.headerDataChanged.emit(
                Qt.Orientation.Horizontal, 0, len(self._table.columns) - 1
            )

    def rowCount(self, parent: QModelIndex | None = None) -> int:  # noqa: N802
        if (parent is not None and parent.isValid()) or self._table is None:
            return 0
        return self._table.n_rows

    def columnCount(self, parent: QModelIndex | None = None) -> int:  # noqa: N802
        if (parent is not None and parent.isValid()) or self._table is None:
            return 0
        return len(self._table.columns)

    def data(  # noqa: N802 (Qt API)
        self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole
    ) -> object:
        if self._table is None or not index.isValid():
            return None
        row, col = index.row(), index.column()
        if role == Qt.ItemDataRole.DisplayRole:
            return self._table.cell(row, col)
        if role == Qt.ItemDataRole.TextAlignmentRole:
            if isinstance(self._table.raw(row, col), str):
                return int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
            return int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight)
        if role == Qt.ItemDataRole.ToolTipRole:
            return _header_text(self._table.columns[col])
        return None

    def headerData(  # noqa: N802 (Qt API)
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> object:
        if self._table is None:
            return None
        if orientation == Qt.Orientation.Horizontal:
            if not (0 <= section < len(self._table.columns)):
                return None
            column = self._table.columns[section]
            if role == Qt.ItemDataRole.DisplayRole:
                return _header_text(column)
            if role == Qt.ItemDataRole.FontRole and column.name == self._highlight:
                return bold_variant(QFont())
            return None
        if role == Qt.ItemDataRole.DisplayRole:
            if not (0 <= section < self._table.n_rows):
                return None
            labels = self._table.row_labels
            return labels[section] if labels is not None else str(section)
        return None

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:  # noqa: N802 (Qt API)
        if not index.isValid():
            return Qt.ItemFlag.NoItemFlags
        return Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable


def _header_text(column) -> str:
    return f"{column.name} [{column.unit}]" if column.unit else column.name


# ---------------------------------------------------------------------------
# The table window
# ---------------------------------------------------------------------------


class DatasetTableWindow(QDialog):
    """The read-only values pop-out for one ``(node, component)``.

    Parameters
    ----------
    node_title, type_name : str
        The owning node's title and registered type name (the "Node"
        info row and the window title).
    node_id : int
        The owning node's id (the "Node" info row).
    component : str
        The selected component name, ``""`` for a primitive's own
        value.
    payload, summary : object, PayloadSummary
        The node's current payload and its description -- the initial
        :meth:`rebind`.
    """

    def __init__(
        self,
        node_title: str,
        type_name: str,
        node_id: int,
        component: str,
        payload: object,
        summary: PayloadSummary,
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self._component = component
        self._payload: object = None
        self._pins: dict[str, int] = {}
        self.setWindowTitle(f"{node_title} · {component or 'values'}")
        self.resize(int(APP["table_window_width"]), int(APP["table_window_height"]))
        self.setMinimumSize(
            int(APP["table_window_min_width"]), int(APP["table_window_min_height"])
        )

        root = QVBoxLayout(self)
        apply_pane_margins(root)
        root.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)

        self._form = QFormLayout()
        apply_form_spacing(self._form)
        node_label = QLabel(f"{node_title} · {type_name} · id {node_id}", self)
        node_label.setProperty("role", "table_info")
        self._form.addRow("Node", node_label)
        root.addLayout(self._form)

        self._stale_label = QLabel(
            "Values from the last evaluation; the node has changed since.", self
        )
        self._stale_label.setProperty("role", "table_stale")
        self._stale_label.setVisible(False)
        root.addWidget(self._stale_label)

        self._axis_bar = QHBoxLayout()
        self._axis_widgets: dict[str, QSpinBox] = {}
        self._axis_value_labels: dict[str, QLabel] = {}
        root.addLayout(self._axis_bar)

        self._model = DatasetTableModel(self)
        self._view = QTableView(self)
        self._view.setModel(self._model)
        self._view.setFont(monospace_font())
        self._view.setAlternatingRowColors(False)
        self._view.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self._view.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerItem)
        self._view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
        self._view.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._view.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        root.addWidget(self._view, 1)

        copy_shortcut = QShortcut(
            QKeySequence(QKeySequence.StandardKey.Copy), self._view
        )
        copy_shortcut.activated.connect(self._copy_selection)

        disable_auto_default(self)
        self.rebind(payload, summary, badge="clean")

    # -- content ----------------------------------------------------------

    def rebind(self, payload: object, summary: PayloadSummary, *, badge: str) -> None:
        """Re-run :func:`~_pva.base.tabular.table_for` with the current
        pins (clamped to the fresh payload's axis sizes), refresh the
        info rows, and set the stale line from ``badge``."""
        self._payload = payload
        table = self._build_table(payload)
        self._model.set_table(table)
        self._model.highlight_column(self._component or None)
        self._rebuild_axis_bar(table)
        self._rebuild_info(summary)
        self.set_stale(badge != "clean")

    def _build_table(self, payload: object) -> Table:
        table = table_for(payload, self._component)
        if isinstance(table, SlabTable) and table.pinned:
            sizes = {axis.name: axis.size for axis in table.pinned}
            clamped = {
                name: idx
                for name, idx in self._pins.items()
                if name in sizes and 0 <= idx < sizes[name]
            }
            if clamped != self._pins:
                self._pins = clamped
            if self._pins:
                table = table_for(payload, self._component, pins=self._pins)
        else:
            self._pins = {}
        return table

    def _rebuild_info(self, summary: PayloadSummary) -> None:
        while self._form.rowCount() > 1:
            self._form.removeRow(1)
        for label_text, value_text in component_info(summary, self._component):
            value_label = QLabel(value_text, self)
            value_label.setProperty("role", "table_info")
            self._form.addRow(label_text, value_label)

    def _rebuild_axis_bar(self, table: Table) -> None:
        while self._axis_bar.count():
            item = self._axis_bar.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._axis_widgets.clear()
        self._axis_value_labels.clear()
        pinned = table.pinned if isinstance(table, SlabTable) else ()
        for axis in pinned:
            label = QLabel(f"{axis.name} index", self)
            spin = QSpinBox(self)
            spin.setRange(0, axis.size - 1)
            spin.setValue(self._pins.get(axis.name, 0))
            value_label = QLabel(self)
            value_label.setProperty("role", "table_info")
            self._set_axis_value_text(value_label, axis, spin.value())
            spin.valueChanged.connect(
                partial(self._on_pin_changed, axis.name, value_label, axis)
            )
            self._axis_bar.addWidget(label)
            self._axis_bar.addWidget(spin)
            self._axis_bar.addWidget(value_label)
            self._axis_widgets[axis.name] = spin
            self._axis_value_labels[axis.name] = value_label
        if pinned:
            self._axis_bar.addStretch(1)

    @staticmethod
    def _set_axis_value_text(label: QLabel, axis: Axis, index: int) -> None:
        text = axis.labels[index] if axis.labels is not None else str(index)
        label.setText(f"{text} {axis.unit}" if axis.unit else text)

    def _on_pin_changed(
        self, axis_name: str, value_label: QLabel, axis: Axis, value: int
    ) -> None:
        self._pins[axis_name] = value
        self._set_axis_value_text(value_label, axis, value)
        table = self._build_table(self._payload)
        self._model.set_table(table)
        self._model.highlight_column(self._component or None)

    # -- stale line / style -------------------------------------------------

    def set_stale(self, stale: bool) -> None:
        """Show/hide the "values from the last evaluation" line (the
        node has been dirtied since, or no longer retains its cache)."""
        self._stale_label.setVisible(stale)

    def refresh_style(self) -> None:
        """Re-apply the cell font after a live Style-page edit."""
        self._view.setFont(monospace_font())

    # -- copy ---------------------------------------------------------------

    def _copy_selection(self) -> None:
        table = self._model.table
        if table is None:
            return
        selection = self._view.selectionModel()
        if selection is None:
            return
        indexes = selection.selectedIndexes()
        if not indexes:
            return
        rows = sorted({index.row() for index in indexes})
        cols = sorted({index.column() for index in indexes})
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(tsv(table, rows, cols))


# ---------------------------------------------------------------------------
# The owner
# ---------------------------------------------------------------------------


class DatasetTables(QObject):
    """Owner of every open :class:`DatasetTableWindow`, one instance
    per ``(node_id, component)`` (SCHEMA, "Node representation").

    Parameters
    ----------
    parent : QWidget
        The main window -- the table windows' Qt parent, and (once
        :meth:`wire` has run) the source of the live canvas scene.
    graph_model : callable
        ``() -> GraphModel`` -- read fresh on every call (a session
        load replaces the whole model).
    set_force_cache : callable
        ``(node_id, on) -> bool`` -- ``GraphEditingController.
        set_force_cache``.
    evaluate_now : callable
        ``(node_id) -> None`` -- ``PassDispatch.evaluate_now``.
    log : callable
        ``(source, message, ok) -> None`` -- routed to the terminal
        pane.
    """

    def __init__(
        self,
        parent: QWidget,
        *,
        graph_model: Callable[[], GraphModel],
        set_force_cache: Callable[[int, bool], bool],
        evaluate_now: Callable[[int], None],
        log: Callable[[str, str, bool], None],
    ) -> None:
        super().__init__(parent)
        self._window = parent
        self._graph_model = graph_model
        self._set_force_cache = set_force_cache
        self._evaluate_now = evaluate_now
        self._log = log
        self._windows: dict[tuple[int, str], DatasetTableWindow] = {}
        self._pending: set[tuple[int, str]] = set()
        self._wired_scene: object | None = None
        self._wired_graph_model: GraphModel | None = None

    # -- canvas/graph wiring (survives a session-load replacement) ----------

    def wire(self, scene: object, graph_model: GraphModel) -> None:
        """Connect this owner's slots to one canvas scene's
        ``tableRequested`` and one graph model's
        ``nodeDirtied``/``nodeRemoved`` -- called once at install time
        (:func:`install_dataset_tables`) and again by :meth:`rebind`
        after a session load replaces both."""
        if self._wired_scene is not None:
            with contextlib.suppress(RuntimeError, TypeError):
                self._wired_scene.tableRequested.disconnect(self.open)
        scene.tableRequested.connect(self.open)
        self._wired_scene = scene
        if self._wired_graph_model is not None:
            with contextlib.suppress(RuntimeError, TypeError):
                self._wired_graph_model.nodeDirtied.disconnect(self.node_dirtied)
            with contextlib.suppress(RuntimeError, TypeError):
                self._wired_graph_model.nodeRemoved.disconnect(self.node_removed)
        graph_model.nodeDirtied.connect(self.node_dirtied)
        graph_model.nodeRemoved.connect(self.node_removed)
        self._wired_graph_model = graph_model

    # -- opening --------------------------------------------------------

    def open(self, node_id: int, component: str) -> None:
        """Open (or raise) the values window for ``(node_id,
        component)`` -- pins the node's cache and demands one
        evaluation first when the payload is not currently retained."""
        key = (node_id, component)
        window = self._windows.get(key)
        if window is not None:
            window.raise_()
            window.activateWindow()
            return
        graph_model = self._graph_model()
        graph = graph_model.base
        if node_id not in graph:
            return
        node = graph.node(node_id)
        if node.has_cache:
            summary = payload_summary(node.cached_payload)
            if summary is not None and _component_available(summary, component):
                self._build_window(node_id, component, node.cached_payload, summary)
                return
        model = graph_model.node_model(node_id)
        if not model.cache_pinned:
            self._set_force_cache(node_id, True)
        self._pending.add(key)
        self._evaluate_now(node_id)
        self._log(
            "table",
            f"values not retained — cache pinned, evaluating {model.title}",
            True,
        )

    def _build_window(
        self, node_id: int, component: str, payload: object, summary: PayloadSummary
    ) -> None:
        model = self._graph_model().node_model(node_id)
        type_name = type(model.base).type_name
        try:
            window = DatasetTableWindow(
                model.title,
                type_name,
                node_id,
                component,
                payload,
                summary,
                parent=self._window,
            )
        except ValidationError as exc:
            self._log("table", f"cannot show {component or 'values'}: {exc}", False)
            return
        window.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        key = (node_id, component)
        self._windows[key] = window
        window.destroyed.connect(partial(self._on_window_destroyed, key))
        window.show()
        window.raise_()
        window.activateWindow()

    def _on_window_destroyed(self, key: tuple[int, str], *_args: object) -> None:
        self._windows.pop(key, None)

    def _close_window(self, key: tuple[int, str]) -> None:
        window = self._windows.pop(key, None)
        if window is not None:
            window.close()

    # -- pass completion ------------------------------------------------

    def pass_completed(self, result: PassResult, roots: tuple[int, ...]) -> None:
        """Chained into ``PassDispatch.on_pass_completed``: open every
        pending request whose node now holds a cache, and refresh (or
        close, or mark stale) every already-open window touched by
        this pass."""
        del roots
        for key in list(self._pending):
            node_id, component = key
            if node_id in result.failed:
                self._pending.discard(key)
                self._log(
                    "table", f"evaluation failed: {result.failed[node_id]}", False
                )
                continue
            graph = self._graph_model().base
            if node_id not in graph or not graph.node(node_id).has_cache:
                continue
            self._pending.discard(key)
            # Build directly from the landed payload -- never back into
            # open()'s pin-and-evaluate path, which would re-add this
            # same key and re-demand forever if the component the
            # request wanted still is not available.
            node = graph.node(node_id)
            summary = payload_summary(node.cached_payload)
            if summary is None or not _component_available(summary, component):
                self._log(
                    "table",
                    f"{component or 'values'} is no longer part of this payload",
                    False,
                )
                continue
            self._build_window(node_id, component, node.cached_payload, summary)

        graph = self._graph_model().base
        touched = set(result.evaluated) | set(result.root_payloads)
        for key, window in list(self._windows.items()):
            node_id, component = key
            if node_id not in touched or node_id not in graph:
                continue
            node = graph.node(node_id)
            if not node.has_cache:
                window.set_stale(True)
                continue
            summary = payload_summary(node.cached_payload)
            if summary is None or not _component_available(summary, component):
                self._close_window(key)
                self._log(
                    "table",
                    f"{component or 'values'} is no longer part of this payload",
                    False,
                )
                continue
            model = self._graph_model().node_model(node_id)
            try:
                window.rebind(node.cached_payload, summary, badge=model.badge)
            except ValidationError as exc:
                self._close_window(key)
                self._log("table", f"{component or 'values'}: {exc}", False)

    # -- node lifecycle ---------------------------------------------------

    def node_dirtied(self, node_id: int) -> None:
        """Mark every open window on ``node_id`` stale."""
        for (nid, _component), window in self._windows.items():
            if nid == node_id:
                window.set_stale(True)

    def node_removed(self, node_id: int) -> None:
        """Close every open window on ``node_id`` and drop any pending
        request for it."""
        self._pending = {key for key in self._pending if key[0] != node_id}
        for key in [k for k in self._windows if k[0] == node_id]:
            self._close_window(key)

    def rebind(self, fresh: GraphModel) -> None:
        """Session load: close every open window, drop every pending
        request, and rewire onto the fresh graph/scene (mirrors
        ``Controller.rebind_graph``'s teardown-then-reattach -- the
        previous ``GraphModel``/``GraphScene`` this owner was wired to
        is being torn down right alongside)."""
        self.close_all()
        self._pending.clear()
        scene = getattr(self._window, "scene", None)
        if scene is not None:
            self.wire(scene, fresh)

    # -- style / teardown -------------------------------------------------

    def refresh_style(self) -> None:
        for window in self._windows.values():
            window.refresh_style()

    def close_all(self) -> None:
        for window in list(self._windows.values()):
            window.close()
        self._windows.clear()


def install_dataset_tables(window: QWidget) -> DatasetTables:
    """Build a :class:`DatasetTables` wired to a real
    :class:`~_pva.app.PvaMainWindow`: connects ``window.scene``'s
    ``tableRequested`` and ``window.core.graph_model``'s
    ``nodeDirtied``/``nodeRemoved``, and chains
    ``core.dispatch.on_pass_completed``."""
    from ..controllers import chain_callbacks  # lazy: pulls in pyvista transitively

    core = window.core
    owner = DatasetTables(
        window,
        graph_model=lambda: core.graph_model,
        set_force_cache=core.editing.set_force_cache,
        evaluate_now=core.dispatch.evaluate_now,
        log=window._log,
    )
    owner.wire(window.scene, core.graph_model)
    core.dispatch.on_pass_completed = chain_callbacks(
        core.dispatch.on_pass_completed, owner.pass_completed
    )
    return owner

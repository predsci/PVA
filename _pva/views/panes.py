"""The lower panes: parameter form, terminal, metrics.

- :class:`PaneHeader` -- a pane's title bar; the tabbed right pane
  uses its own tab bar as its title bar instead, so :class:`MetricsPane`
  carries none.  With a ``dock``
  passed in, it *is* that :class:`~PySide6.QtWidgets.QDockWidget`'s
  title bar (``setTitleBarWidget``, :class:`~_pva.views.pane_docks.
  PaneDock`) while the dock stands alone docked (label-only -- a
  tabified dock shows only its tab, a floating dock its
  native window decorations), and the label mirrors the dock's own
  ``windowTitleChanged`` instead of being pushed via :meth:`set_text`
  directly.
- :class:`ParameterPane` -- the **one generic form** (SCHEMA, Parameter
  dictionaries): it renders any ``ParameterSetModel`` row list with a
  kind-appropriate editor per :class:`~_pva.base.params.ParamKind`;
  no node gets bespoke parameter UI.  Declared entries render openly,
  the passthrough layer sits inside a collapsed "Advanced" group,
  port-shadowed rows are disabled, and stale domains show alongside a
  note that ranges and choices are still narrowing, rather than being
  withheld.  Edits delegate to ``set_value`` / ``set_unit``; a base
  ``ValidationError`` surfaces as an inline red hint -- never a dialog.
  The pane owns no header widget of its own: its title
  (:func:`parameter_header_text`) is exposed
  via :attr:`ParameterPane.titleChanged` / :meth:`ParameterPane.title`,
  which :class:`~_pva.views.pane_docks.PaneDocks` mirrors onto its
  dock's ``windowTitle`` -- the node-actions Evaluate / Copy / Deep
  Copy / Delete / Group / Ungroup dropdown lives on the Canvas tab
  (:class:`~_pva.views.canvas_tab.CanvasTab`), not here.  A multi-
  node selection shows only the title -- no parameter form
  (:meth:`ParameterPane.show_selection`).  A selection exactly matching
  a group's member set (collapsed, or more than one member) shows the
  group summary instead -- an editable name and
  :func:`group_summary_text` (:meth:`ParameterPane.show_group`),
  renamed via ``groupRenameRequested``.
- :class:`TerminalPane` -- the application's log surface: severity-
  colored, append-only, auto-scrolling; errors are reported here, never
  as blocking popups.  No header of its own: its "Clear"
  button sits in a slim right-aligned row at the top of the pane body
  instead.
- :class:`MetricsPane` -- live session metrics re-read from
  ``MetricsModel.snapshot()`` on every ``metricsChanged``, including a
  per-node payload section (shape/dtype/unit, per-component for
  datasets) for a single selection; its form scrolls (like
  :class:`ParameterPane`'s) instead of pinning the pane's minimum
  width to its longest text.

The formatting helpers (:func:`format_record`, :func:`format_metrics`,
:func:`human_bytes`) are plain functions so the pane logic tests
headless.
"""

from __future__ import annotations

import contextlib
import html
import time
from collections.abc import Callable, Iterable, Mapping
from functools import partial
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from superqt import QCollapsible

from ..base.errors import ValidationError
from ..base.nodes.abc import PortGroup
from ..base.units import is_angle_unit, is_length_unit, preferred_unit
from ..models.metrics import MetricsModel
from ..models.params import ParameterSetModel, ParamRow
from ..models.terminal import SEVERITIES, LogRecord, TerminalModel
from .editors import make_editor
from .cards import ParamCard
from .style import (
    APP,
    FONTS,
    METRICS,
    SEVERITY_COLORS,
    apply_form_spacing,
    apply_pane_margins,
    canvas_font,
    compact_combo,
    icon_glyph,
    monospace_font,
)

if TYPE_CHECKING:
    from PySide6.QtWidgets import QDockWidget

    from ..controllers.editing import SelectionDisplay

__all__ = [
    "format_record",
    "format_record_html",
    "human_bytes",
    "format_metrics",
    "group_summary_text",
    "parameter_header_text",
    "PaneHeader",
    "ParameterPane",
    "TerminalPane",
    "MetricsPane",
]


# ---------------------------------------------------------------------------
# Pure formatting helpers (headless-testable)
# ---------------------------------------------------------------------------


def format_record(record: LogRecord) -> str:
    """One terminal line: ``[HH:MM:SS] LEVEL source: message``."""
    stamp = time.strftime("%H:%M:%S", time.localtime(record.timestamp))
    source = record.title
    if record.node_id is not None:
        source = f"{record.title} (node {record.node_id})"
    return f"[{stamp}] {record.severity.upper():7s} {source}: {record.message}"


def format_record_html(record: LogRecord) -> str:
    """The severity-colored HTML form of :func:`format_record`."""
    color = SEVERITY_COLORS.get(record.severity, SEVERITY_COLORS["info"])
    return (
        f'<span style="color:{color};white-space:pre">'
        f"{html.escape(format_record(record))}</span>"
    )


def human_bytes(nbytes: int) -> str:
    """A compact byte count (``0 B`` / ``12.3 KB`` / ``4.0 MB`` ...)."""
    size = float(nbytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            if unit == "B":
                return f"{int(size)} {unit}"
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{int(nbytes)} B"  # pragma: no cover -- unreachable


def group_summary_text(count: int, collapsed: bool) -> str:
    """The parameter pane's group-summary line (SCHEMA, "Groups"): the
    editable name field's caption, shown below it in
    :meth:`ParameterPane.show_group`.

    Collapsed reads as an invitation to open it up; an expanded,
    whole-group selection (``len(selection) > 1``, per
    ``GraphEditingController.describe_selection``) just states the
    count, matching :meth:`ParameterPane.show_selection`'s wording.
    """
    plural = "node" if count == 1 else "nodes"
    if collapsed:
        return f"{count} {plural} — expand to edit"
    return f"{count} {plural} selected"


def parameter_header_text(kind: str, title: str | None = None, count: int = 0) -> str:
    """The Parameters pane's one-row title: ``"Parameters"``
    (``kind == "empty"``), ``"Parameters
    — <node title>"`` (``"node"``), ``"Parameters — <count> nodes"``
    (``"multi"``), or ``"Parameters — <group name>"`` (``"group"``,
    ``title`` is the group's display name)."""
    if kind == "empty":
        return "Parameters"
    if kind == "multi":
        plural = "node" if count == 1 else "nodes"
        return f"Parameters — {count} {plural}"
    return f"Parameters — {title}"


# ---------------------------------------------------------------------------
# The shared pane title bar
# ---------------------------------------------------------------------------


class PaneHeader(QWidget):
    """A pane's title bar -- mirrors ``QDockWidget::title``
    (``chrome.qss``): a bold label over a raised surface, with a
    bottom border separating it from the pane's content.  The tabbed
    (Metrics/Canvas/Camera) tab group's own tab bar acts as its title
    bar instead.

    A plain ``QWidget`` ignores QSS ``padding`` (no box model), so the
    text inset comes from the layout margins
    (``METRICS["pane_header_pad"]``, the tab rule's padding) and the
    bar's height is pinned to the main-window tab bar's own height
    (:meth:`set_bar_height`, ``views/pane_docks.py``'s ``PaneDocks.
    sync_header_heights``) -- every pane title bar lines up with it.

    With a ``dock`` passed in, this *is* that
    :class:`~PySide6.QtWidgets.QDockWidget`'s own title
    bar (``setTitleBarWidget``, :class:`~_pva.views.pane_docks.
    PaneDock`) while the dock is docked stand-alone, and the label
    mirrors the dock's own ``windowTitleChanged`` instead of being
    driven by :meth:`set_text` alone.

    The float and close glyph buttons are gone -- a docked pane floats
    by dragging or double-clicking this bar, a tabbed pane floats by
    dragging its tab out (``GroupedDragging``), and a floating dock
    gets Qt's native window decorations instead
    (``PaneDocks._sync_title_bars`` installs ``None`` as the title-bar
    widget once a dock floats), whose system close button already
    routes through ``PaneDock.closeEvent`` back to the tab group.  This
    widget is now purely a label; no mouse-event overrides here: a drag
    must reach the ``QDockWidget`` underneath for Qt's own float/move
    handling to work.

    ``views/pane_docks.py``'s ``PaneDocks._sync_title_bars`` swaps
    this widget out for the dock's blank ``blank_title``
    placeholder while its dock is
    tabified -- the dock area's own tab strip already names it, so
    drawing this bar too repeated the title, and merely hiding it left
    ``QDockWidgetLayout``'s title-bar reservation in place (it sizes
    off the installed widget's ``sizeHint()`` regardless of
    visibility). This widget is swapped back in once the dock stands
    alone docked; ``set_bar_height`` keeps pinning its height
    regardless of whether it is currently installed, since it may be
    swapped back in at any polish pass."""

    def __init__(
        self,
        text: str = "",
        parent: QWidget | None = None,
        *,
        dock: QDockWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setProperty("role", "pane_header")
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self._label = QLabel(text, self)
        self._label.setFont(canvas_font("header"))
        pad = int(METRICS["pane_header_pad"])
        layout = QHBoxLayout(self)
        layout.setContentsMargins(pad, 0, pad, 0)
        layout.addWidget(self._label)
        layout.addStretch(1)
        #: One count badge per terminal severity (see :meth:`set_badges`),
        #: hidden at zero: a circle ``unread_badge_diameter`` across
        #: (fixed height, minimum width), growing sideways into a pill
        #: once the count needs more than one digit.
        self._badges: dict[str, QLabel] = {}
        diameter = int(METRICS["unread_badge_diameter"])
        for severity in SEVERITIES:
            badge = QLabel("0", self)
            badge.setProperty("role", "badge")
            badge.setProperty("severity", severity)
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setFixedHeight(diameter)
            badge.setMinimumWidth(diameter)
            badge.hide()
            layout.addWidget(badge)
            self._badges[severity] = badge

        #: The height last pinned by :meth:`set_bar_height`, or
        #: ``None`` before the first polish pass -- mirrored into
        #: :meth:`sizeHint`/:meth:`minimumSizeHint` (see
        #: their docstrings for why).
        self._bar_height: int | None = None

        if dock is not None:
            dock.windowTitleChanged.connect(self.set_text)

    def set_badges(self, counts: Mapping[str, int]) -> None:
        """Show one badge per terminal severity carrying its count
        (``counts`` maps severity -> int); a zero or absent count hides
        its badge.  The badges sit inside the pinned bar height."""
        for severity, badge in self._badges.items():
            count = int(counts.get(severity, 0))
            badge.setText(str(count))
            badge.setVisible(count > 0)

    def set_bar_height(self, height: int) -> None:
        """Pin the bar to ``height`` px (the main-window tab bar's
        height, so every pane title bar matches)."""
        self._bar_height = height
        self.setFixedHeight(height)

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        """The label's natural width, but ``_bar_height`` for the
        height once :meth:`set_bar_height` has pinned one.

        ``QDockWidgetLayout`` reserves its title-bar area from
        ``titleBarWidget().sizeHint()`` directly -- ``setFixedHeight``
        alone does not change what ``sizeHint()`` reports (that only
        clamps how a *parent layout* would size this widget as a
        child item, and this widget is installed via
        ``setTitleBarWidget``, not a layout). Before the float/close
        glyph buttons were removed, resizing them via ``set_bar_height``
        happened to stretch this widget's own internal ``QHBoxLayout``
        sizeHint to match the pinned height as a side effect; with a
        label-only bar nothing inside the layout grows any more, so
        the label's natural (shorter) height leaked through and the
        header visually overlapped the pane's content by the
        difference. This override is what keeps the reservation
        correct now that there are no children left to do it
        incidentally."""
        hint = super().sizeHint()
        if self._bar_height is not None:
            hint = QSize(hint.width(), self._bar_height)
        return hint

    def minimumSizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        """Same substitution as :meth:`sizeHint`, for callers (Qt's
        own layout code included) that ask for the minimum instead."""
        hint = super().minimumSizeHint()
        if self._bar_height is not None:
            hint = QSize(hint.width(), self._bar_height)
        return hint

    def set_text(self, text: str) -> None:
        self._label.setText(text)

    def text(self) -> str:
        return self._label.text()

    def refresh_style(self) -> None:
        """Re-apply the header font (``canvas_font('header')``) and
        inset (``METRICS['pane_header_pad']``) after a live Style-page
        edit (``views/style_refresh.py``)."""
        self._label.setFont(canvas_font("header"))
        pad = int(METRICS["pane_header_pad"])
        self.layout().setContentsMargins(pad, 0, pad, 0)


def _payload_rows(payload: Any, source: str | None = None) -> list[tuple[str, str]]:
    """The selected node's payload section (after the fixed rows):
    ``Payload`` (caption, or the dirty placeholder), ``Shape`` /
    ``Dtype`` / ``Units`` for a primitive, and one indented row per
    dataset component (SCHEMA, "Node representation").  A payload whose
    ``source`` is ``"last pass"`` (the node's cache is gone, only the
    last pass's summary survives) labels the caption row to say so."""
    if isinstance(payload, str):  # the "dirty" sentinel
        return [("Payload", "not evaluated — Evaluate")]
    if payload is None:
        return [("Payload", "—")]
    label = "Payload (last pass, not cached)" if source == "last pass" else "Payload"
    rows = [(label, payload.caption)]
    if payload.shape is not None:
        rows.append(("Shape", str(payload.shape)))
        rows.append(("Dtype", str(payload.dtype)))
        rows.append(("Units", payload.unit or "—"))
    for comp in payload.components:
        rows.append(
            (f"  {comp.name}", f"{comp.shape} · {comp.dtype} · {comp.unit or '—'}")
        )
    return rows


def _file_rows(files: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    """The Metrics pane's files-in-use rows: ``File`` for a node's one
    plain file, ``File <label>`` for a labeled one (``Time table`` for
    a directory set's time table); a repeated label gets a `` (2)``,
    `` (3)`` suffix so every row label stays unique."""
    rows: list[tuple[str, str]] = []
    seen: dict[str, int] = {}
    for label, path in files:
        if label == "file":
            name = "File"
        elif label == "time table":
            name = "Time table"
        else:
            name = f"File {label}"
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            name = f"{name} ({seen[name]})"
        rows.append((name, path))
    return rows


def format_metrics(snapshot: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Project a ``MetricsModel.snapshot()`` dict into the pane's
    ``(label, value text)`` rows."""
    if snapshot.get("selected_id") is None:
        selected = "—"
    else:
        selected = f"{snapshot['selected_id']} ({snapshot['selected_type']})"
    duration = snapshot.get("last_pass_duration")
    pass_text = "—" if duration is None else f"{duration * 1e3:.1f} ms"
    cache_hits = snapshot.get("cache_hits") or {}
    scene_rows = (
        [("Scene memory", human_bytes(int(snapshot["scene_memory"])))]
        if "scene_memory" in snapshot
        else []
    )
    rows = [
        ("Nodes", str(snapshot.get("node_count", 0))),
        ("Selected", selected),
        ("Payload memory", human_bytes(int(snapshot.get("memory_total", 0)))),
        *scene_rows,
        ("Last pass", pass_text),
        (
            "Failed / skipped",
            f"{snapshot.get('failed', 0)} / {snapshot.get('skipped', 0)}",
        ),
        ("Cache hits", str(sum(cache_hits.values()))),
    ]
    if "selected_payload" in snapshot:
        rows.extend(
            _payload_rows(
                snapshot["selected_payload"], snapshot.get("selected_payload_source")
            )
        )
    rows.extend(_file_rows(snapshot.get("selected_files") or ()))
    for entry in snapshot.get("scene_entries") or ():
        rows.append(
            (
                f"In Plotter {entry.plotter_id}",
                f"{entry.n_points} pts · {entry.n_cells} cells · "
                f"{len(entry.arrays)} arrays · {human_bytes(entry.nbytes)}",
            )
        )
    return rows


# ---------------------------------------------------------------------------
# The parameter pane
# ---------------------------------------------------------------------------

#: Kinds whose editor shows the effective value (``value`` if not
#: blank, else ``derived`` -- SCHEMA, derived defaults) with an "auto"
#: caption and a "↺" reset button (tooltip "Reset to auto").
_AUTO_CAPTION_KINDS = frozenset(
    {
        "INT",
        "FLOAT",
        "RANGE",
        "INTRANGE",
        "VECTOR",
        "INTVECTOR",
        "BOOL",
        "DATETIME",
        "STRLIST",
        "STR",
        "CHOICE",
    }
)


def _row_linked(row: ParamRow, group: PortGroup | None) -> bool:
    """Whether ``row``'s value is arriving live from a connected drive
    port -- there is nothing to reset to either way, so the "↺" reset
    button hides (SCHEMA § parameter ports: "linked row ...
    hiding the ↺ reset" covers both). True on the classic
    ``row.wired`` (a value has actually been supplied by a completed
    pass) *or* ``group.connected`` (an edge is feeding the port right
    now, even before the next pass supplies anything) -- the reset
    button must not flash visible in the gap between connecting an edge
    and the first evaluation completing."""
    return row.wired or (group is not None and group.connected)


def _row_value_is_blank(row: ParamRow) -> bool:
    """Whether ``row.value`` means "nothing to reset" -- ``None`` for
    every ``_AUTO_CAPTION_KINDS`` member except DATETIME, whose blank
    is ``""``, STR, whose blank is also ``""``, and STRLIST, whose blank
    is an empty list/tuple (SCHEMA § Parameter dictionaries; mirrors ``base/params.py``'s
    ``Parameter.is_blank``)."""
    if row.value is None:
        return True
    if row.kind in ("DATETIME", "STR"):
        return row.value == ""
    if row.kind == "STRLIST":
        return len(row.value) == 0
    return False


def _group_caption(group: PortGroup | None) -> str:
    """The catalog-port half of a caption (SCHEMA § parameter ports,
    "port"/"linked" captions): ``"linked"`` while
    ``group.connected`` (an edge is actually feeding the port); else
    ``"port"`` while ``group.exposed`` (added, not yet wired); else
    blank.  ``group=None`` (no catalog port shadows this row/group)
    also blanks.  Shared by :func:`_caption_for` (a row's inline
    caption) and :meth:`ParameterPane._add_group_card` (a multi-param
    group card's header caption) so the two can never drift."""
    if group is not None:
        if group.connected:
            return "linked"
        if group.exposed:
            return "port"
    return ""


def _caption_for(row: ParamRow, group: PortGroup | None) -> str:
    """The value caption shown beside a portable editor (SCHEMA §
    parameter ports, "port"/"linked" captions -- supersedes
    the ``"wired"`` caption, which only appeared after the
    next evaluation pass actually supplied a value): :func:`_group_caption`
    first (a connected/exposed catalog port takes precedence -- a
    connected row is never blank so ``is_auto`` would read False
    anyway, but the precedence is made explicit here); else ``"auto"``
    while blank-and-derived; else blank (no caption)."""
    caption = _group_caption(group)
    if caption:
        return caption
    if row.is_auto:
        return "auto"
    return ""


#: The Parameter pane's row card -- shared with the Canvas and Camera
#: panes through :mod:`~_pva.views.cards`.
_ParamCard = ParamCard


class ParameterPane(QWidget):
    """The generic parameter form for the selected node.

    Signals
    -------
    actionRequested(int, str)
        A BUTTON row press: ``(node id, parameter name)`` — the
        Exporter's ``export`` trigger.
    pickRequested(int, str)
        A pickable row's **⌖** button: ``(node id, parameter name)`` —
        arms the viewport pick that writes this parameter
        (``UInputController.arm``).
    groupRenameRequested(int, str)
        The group-summary name field was edited: ``(group id, new
        name)`` — routed by the app to ``GraphEditingController.
        rename_group`` (SCHEMA, "Groups").
    editEnded(str)
        A row's editor lost focus or committed (``editingFinished`` on
        its line edit / spin box) -- the parameter name.  The app
        connects this to ``HistoryController.end_coalesce`` so a
        param-edit coalesce closes when the user
        moves on, not just when a *different* parameter is edited.
    portToggleRequested(int, str)
        A catalog port's ⊕/⊖ button was pressed: ``(node id, port
        name)`` -- routed by the app to ``GraphEditingController.
        toggle_port_exposed`` (SCHEMA § parameter ports).
    titleChanged(str)
        The pane's title line (:func:`parameter_header_text`) changed
        -- the pane owns no header widget of its own;
        :class:`~_pva.views.pane_docks.PaneDocks`
        mirrors this onto its dock's ``windowTitle`` instead (which the
        dock's own :class:`PaneHeader` title bar, and a tabified tab's
        tab text, both read from).
    """

    actionRequested = Signal(int, str)
    pickRequested = Signal(int, str)
    groupRenameRequested = Signal(int, str)
    editEnded = Signal(str)
    portToggleRequested = Signal(int, str)
    titleChanged = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._node_id: int | None = None
        self._group_id: int | None = None
        self._model: ParameterSetModel | None = None
        self._updaters: dict[str, Callable[[ParamRow], None]] = {}
        self._error_labels: dict[str, QLabel] = {}
        #: The last ``show_node`` call's arguments, replayed by
        #: :meth:`_on_structure_changed` to rebuild the form.
        self._show_args: (
            tuple[int, str, ParameterSetModel | None, str | None] | None
        ) = None
        self._title = parameter_header_text("empty")

        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._content: QWidget | None = None

        body = QWidget(self)
        body_layout = QVBoxLayout(body)
        apply_pane_margins(body_layout)
        body_layout.addWidget(self._scroll, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(body, 1)

    # -- public API ----------------------------------------------------------

    def title(self) -> str:
        """The pane's current title line (:func:`parameter_header_text`)."""
        return self._title

    def _set_title(self, kind: str, title: str | None = None, count: int = 0) -> None:
        text = parameter_header_text(kind, title, count)
        self._title = text
        self.titleChanged.emit(text)

    def clear(self) -> None:
        """Empty the pane (no selection)."""
        self._detach_model()
        self._node_id = None
        self._group_id = None
        self._show_args = None
        self._set_title("empty")
        self._set_content(QWidget(self))

    def show_node(
        self,
        node_id: int,
        title: str,
        model: ParameterSetModel | None,
        *,
        note: str | None = None,
    ) -> None:
        """Render the form for one node.

        Parameters
        ----------
        node_id : int
            The selected node's id.
        title : str
            Its display title (shown in the header).
        model : ParameterSetModel or None
            The node's parameter model; ``None`` renders no editors
            (e.g. a Snapshot node, which has none).
        note : str, optional
            A read-only informational line rendered above the form
            (e.g. a Snapshot's captured-payload description, or that
            ranges and choices are still narrowing while an
            unevaluated upstream leaves domains stale, SCHEMA,
            "Interface refresh").  The form itself always renders
            alongside it, editors and all.
        """
        self._detach_model()
        self._node_id = int(node_id)
        self._group_id = None
        self._show_args = (int(node_id), title, model, note)
        self._set_title("node", title)
        self._updaters = {}
        self._error_labels = {}

        content = QWidget(self)
        outer = QVBoxLayout(content)
        outer.setContentsMargins(0, 0, 0, 0)

        if note:
            caption = QLabel(note, content)
            cap_font = QFont()
            cap_font.setItalic(bool(FONTS["note_italic"]))
            caption.setFont(cap_font)
            caption.setWordWrap(True)
            outer.addWidget(caption)
        if model is not None:
            self._add_section(content, outer, model)
            # _model is stored only here, paired with the connects, so
            # _detach_model never disconnects a connection that was
            # not made.
            self._model = model
            model.parameterChanged.connect(self._on_parameter_changed)
            model.structureChanged.connect(self._on_structure_changed)

        outer.addStretch(1)
        self._set_content(content)

    def show_selection(self, count: int) -> None:
        """Render the multi-node selection state: title only, **no**
        parameter form and no model attached (the pane never pairs
        with a ParameterSetModel for a multi-selection -- preserving
        the disconnect-pairing invariant :meth:`show_node` documents).

        Parameters
        ----------
        count : int
            Number of selected nodes.
        """
        self._detach_model()
        self._node_id = None
        self._group_id = None
        self._show_args = None
        self._set_title("multi", count=count)
        self._set_content(QWidget(self))

    def show_group(
        self,
        group_id: int,
        name: str,
        count: int,
        *,
        collapsed: bool,
    ) -> None:
        """Render a group summary: an editable name field and
        :func:`group_summary_text`.

        Shown whenever the selection exactly matches a group's member
        set and (the group is collapsed, or it has more than one
        member) -- see ``GraphEditingController.describe_selection``.
        Renaming the field emits :attr:`groupRenameRequested`.

        Parameters
        ----------
        group_id : int
            The group's id.
        name : str
            Its current display name (the field's starting text).
        count : int
            Member count.
        collapsed : bool
            The group's collapsed/expanded state (selects
            :func:`group_summary_text`'s wording).
        """
        self._detach_model()
        self._node_id = None
        self._group_id = int(group_id)
        self._show_args = None
        self._set_title("group", name)
        self._updaters = {}
        self._error_labels = {}

        content = QWidget(self)
        outer = QVBoxLayout(content)
        outer.setContentsMargins(0, 0, 0, 0)

        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("Name", content))
        name_edit = QLineEdit(name, content)
        name_edit.editingFinished.connect(partial(self._on_group_rename, name_edit))
        name_row.addWidget(name_edit, 1)
        outer.addLayout(name_row)

        summary = QLabel(group_summary_text(count, collapsed), content)
        summary.setWordWrap(True)
        outer.addWidget(summary)
        outer.addStretch(1)
        self._set_content(content)

    def render(
        self, display: SelectionDisplay, model: ParameterSetModel | None
    ) -> None:
        """Dispatch to :meth:`show_group` / :meth:`show_selection` /
        :meth:`clear` / :meth:`show_node` per a ``GraphEditingController.
        describe_selection`` result -- moved out of ``PvaMainWindow.
        _on_current_params`` for the app.py line budget."""
        if display.kind == "group":
            self.show_group(
                display.group_id,
                display.title,
                display.count,
                collapsed=display.group_collapsed,
            )
        elif display.kind == "multi":
            self.show_selection(display.count)
        elif display.kind == "empty" or model is None:
            self.clear()
        else:
            self.show_node(
                display.node_id,
                display.title,
                model,
                note=display.note,
            )

    def refresh_style(self) -> None:
        """Pick up a live Style-page edit (``views/style_refresh.py``):
        rebuild the rendered form (``param_card_pad``/``param_card_gap``
        -- and every other METRICS-derived card size -- are read only
        at construction, so a plain repaint would not pick up a
        changed value) -- a no-op for the group-summary / multi-
        selection / empty states, which carry no cards.  The pane's own
        title bar (now the owning dock's) is refreshed separately by
        :class:`~_pva.views.pane_docks.PaneDocks`, which also calls
        this same rebuild from ``on_setting_applied`` after a live
        Angle unit / Length unit edit (``base/units.py``), so an open
        fixed-unit row shows the new preferred unit immediately."""
        if self._show_args is not None:
            node_id, title, model, note = self._show_args
            scroll_value = self._scroll.verticalScrollBar().value()
            self.show_node(node_id, title, model, note=note)
            self._scroll.verticalScrollBar().setValue(scroll_value)

    # -- internals -----------------------------------------------------------

    def _on_group_rename(self, name_edit: QLineEdit) -> None:
        if self._group_id is not None:
            self.groupRenameRequested.emit(self._group_id, name_edit.text())

    def _add_section(
        self,
        content: QWidget,
        outer: QVBoxLayout,
        model: ParameterSetModel,
    ) -> None:
        """One declared card stack + collapsed Advanced card stack for
        ``model`` (SCHEMA § parameter ports: a vertical
        stack of :class:`_ParamCard`\\ s replaces the former two-column
        form).

        A declared row that a catalog port shadows
        (``model.port_groups()``) never renders as a plain card --
        exactly one param, currently visible -> :meth:`_add_row` with
        an inline ⊕/⊖ button beside the field; more than one, or the
        single param currently hidden by ``visible_params`` (e.g. a
        connected Set Scale/Contour/Ray Trace) -> one
        :meth:`_add_group_card` titled with every shadowed param's
        label, button on the header, its currently visible member rows
        (if any -- possibly none) stacked inside.  Grouping and
        ordering walk *every* declared parameter
        (``model.base.declared``), not just the currently visible
        ones: a group whose sole member is hidden must still render
        its card (header + button, zero rows) so the port can be
        removed -- iterating the pre-filtered visible row list alone
        would never discover it.  A group with zero visible rows whose
        port is NOT exposed renders nothing at all (a mode dropdown such
        as Read's ``method`` hides the irrelevant set entirely).
        """
        rows = model.rows()
        declared = [r for r in rows if r.is_declared]
        passthrough = [r for r in rows if not r.is_declared]
        visible_by_name = {row.name: row for row in declared}
        group_by_param: dict[str, PortGroup] = {
            name: group for group in model.port_groups() for name in group.params
        }
        cards = QVBoxLayout()
        cards.setSpacing(int(METRICS["param_card_gap"]))
        rendered_groups: set[str] = set()
        for param in model.base.declared:
            group = group_by_param.get(param.name)
            if group is None:
                row = visible_by_name.get(param.name)
                if row is not None:
                    cards.addWidget(self._add_row(row, model))
                continue
            if group.port in rendered_groups:
                continue
            rendered_groups.add(group.port)
            member_rows = [
                visible_by_name[name] for name in group.params if name in visible_by_name
            ]
            if not member_rows and not group.exposed:
                # Every shadowed param is hidden by relevance (e.g. Read's
                # value windows under method = index) and the port is not
                # added: nothing to show, nothing to remove.
                continue
            if len(group.params) == 1 and member_rows:
                cards.addWidget(self._add_row(member_rows[0], model, group=group))
            else:
                cards.addWidget(self._add_group_card(group, member_rows, model))
        outer.addLayout(cards)
        quiet_groups = model.quiet_port_groups()
        if quiet_groups:
            heading = QLabel("Optional ports", content)
            heading.setProperty("role", "muted")
            heading.setFont(canvas_font("caption"))
            outer.addWidget(heading)
            quiet_cards = QVBoxLayout()
            quiet_cards.setSpacing(int(METRICS["param_card_gap"]))
            for group in quiet_groups:
                quiet_cards.addWidget(self._add_group_card(group, [], model))
            outer.addLayout(quiet_cards)
        if passthrough:
            advanced = QCollapsible("Advanced", content)
            advanced.setDuration(int(APP["collapsible_ms"]))
            adv_container = QWidget(advanced)
            adv_cards = QVBoxLayout(adv_container)
            adv_cards.setSpacing(int(METRICS["param_card_gap"]))
            for row in passthrough:
                adv_cards.addWidget(self._add_row(row, model))
            advanced.setContent(adv_container)
            outer.addWidget(advanced)

    def _set_content(self, widget: QWidget) -> None:
        old = self._scroll.takeWidget()
        if old is not None:
            old.deleteLater()
        self._content = widget
        self._scroll.setWidget(widget)

    def _detach_model(self) -> None:
        if self._model is not None:
            with contextlib.suppress(RuntimeError, TypeError):
                self._model.parameterChanged.disconnect(self._on_parameter_changed)
            with contextlib.suppress(RuntimeError, TypeError):
                self._model.structureChanged.disconnect(self._on_structure_changed)
        self._model = None

    def _on_pick(self, name: str) -> None:
        if self._node_id is not None:
            self.pickRequested.emit(self._node_id, name)

    def _on_button_action(self, name: str) -> None:
        """A BUTTON row's press (the Exporter's ``export`` trigger) --
        the editor callback :func:`~_pva.views.editors.make_editor`'s
        ``on_action`` hook."""
        self.actionRequested.emit(
            self._node_id if self._node_id is not None else -1, name
        )

    def _on_parameter_changed(self, name: str) -> None:
        """Refresh one editor after any successful edit (whatever
        pathway performed it -- form, controller)."""
        if self._model is None:
            return
        updater = self._updaters.get(name)
        if updater is None:
            return
        try:
            row = self._model.row(name)
        except KeyError:
            return
        updater(row)

    def _on_structure_changed(self) -> None:
        """Rebuild the form after a relevance-driven visibility change
        (SCHEMA § Functions: Conditionals' ``condition`` repopulates the
        visible rows) -- simplest correct version: re-run ``show_node``
        with the stored arguments, preserving the header and restoring
        the scroll position."""
        if self._show_args is None:
            return
        node_id, title, model, note = self._show_args
        scroll_value = self._scroll.verticalScrollBar().value()
        self.show_node(
            node_id,
            title,
            model,
            note=note,
        )
        self._scroll.verticalScrollBar().setValue(scroll_value)

    def _toggle_button(self, group: PortGroup) -> QToolButton:
        """The ⊕/⊖ button for catalog port ``group.port`` (SCHEMA §
        parameter ports): glyph and tooltip follow
        ``group.exposed``; the click emits :attr:`portToggleRequested`
        with the pane's current node id (a no-op click while nothing is
        selected, which should not happen -- the button only ever
        renders inside a node's own form)."""
        button = QToolButton(self)
        quiet = not group.params
        if group.exposed:
            button.setText(icon_glyph("unexpose"))
            verb = "Hide" if quiet else "Remove"
            button.setToolTip(
                f"{verb} input port {group.port!r} (disconnects its edge)"
            )
        else:
            button.setText(icon_glyph("expose"))
            verb = "Show" if quiet else "Add"
            button.setToolTip(f"{verb} input port {group.port!r}: {group.doc}")
        button.setProperty("role", "glyph")
        button.setFixedWidth(int(METRICS["pick_button_width"]))
        button.clicked.connect(partial(self._on_port_toggle, group.port))
        return button

    def _on_port_toggle(self, port: str, *_args: object) -> None:
        if self._node_id is not None:
            self.portToggleRequested.emit(self._node_id, port)

    def _add_group_card(
        self,
        group: PortGroup,
        member_rows: list[ParamRow],
        model: ParameterSetModel,
    ) -> _ParamCard:
        """One catalog port's group card (SCHEMA § parameter ports):
        a header (every shadowed param's label, a
        ``linked``/``port`` caption, and the ⊕/⊖ button) followed by
        ``member_rows`` (already filtered to the currently visible ones
        -- possibly empty, e.g. a connected Set Scale/Contour/Ray Trace
        hiding every shadowed row, which still needs the header + ⊖ to
        remove the port).  The card only takes the stronger
        ``param_port_card`` border while the port is actually exposed
        -- an unexposed group (nothing to disconnect yet) stays a plain
        ``param_card``."""
        card = _ParamCard(self)
        card.setProperty("role", "param_port_card" if group.exposed else "param_card")
        labels = ", ".join(model.base[name].label for name in group.params)
        header = QHBoxLayout()
        title = QLabel(f"{group.label} ({labels})" if labels else group.label, card)
        title.setProperty("role", "param_card_title")
        title.setFont(canvas_font("param_label"))
        header.addWidget(title, 1)
        caption_text = _group_caption(group)
        caption = QLabel(caption_text, card)
        caption.setFont(canvas_font("caption"))
        caption.setProperty("role", "derived")
        caption.setVisible(bool(caption_text))
        header.addWidget(caption)
        header.addWidget(self._toggle_button(group))
        card.body.addLayout(header)
        for row in member_rows:
            card.body.addWidget(self._add_row(row, model))
        return card

    def _add_row(
        self,
        row: ParamRow,
        model: ParameterSetModel,
        *,
        group: PortGroup | None = None,
    ) -> _ParamCard:
        """Build one parameter's card: a title label above the editor
        line (editor + optional unit combo, linked/port/derived-default
        caption/reset, pick button, and -- for a single-param catalog
        port group, SCHEMA § parameter ports -- the inline
        ⊕/⊖ button) + inline error hint (SCHEMA § parameter ports).
        ``group`` exposed
        (single-param catalog port) upgrades the card to the stronger
        ``param_port_card`` border."""
        key = row.name
        editor, base_updater = make_editor(
            row,
            model,
            on_error=partial(self._show_error, key),
            on_action=partial(self._on_button_action, key),
        )
        self._wire_edit_ended(key, editor)

        card = _ParamCard(self)
        if group is not None and group.exposed:
            card.setProperty("role", "param_port_card")
        title = QLabel(row.label, card)
        title.setProperty("role", "param_card_title")
        title.setFont(canvas_font("param_label"))
        title.setEnabled(row.enabled)
        card.body.addWidget(title)

        line = QHBoxLayout()
        line.addWidget(editor, 1)
        # A two-line editor (a framed VECTOR) hosts the trailing
        # widgets on its own second line instead of the card's line.
        trailing = getattr(editor, "trailing_line", None)
        if trailing is None:
            trailing = line

        auto_label: QLabel | None = None
        reset_button: QToolButton | None = None
        #: The fixed-unit muted label (below), assigned after this
        #: function's ``updater`` closure is defined -- read as a free
        #: variable (not a default argument) so its current value at
        #: *call* time is always seen, whichever it ends up being.
        unit_label: QLabel | None = None
        if row.kind in _AUTO_CAPTION_KINDS or group is not None:
            caption_text = _caption_for(row, group)
            auto_label = QLabel(caption_text, card)
            auto_label.setFont(canvas_font("caption"))
            auto_label.setProperty("role", "derived")
            auto_label.setVisible(bool(caption_text))
            trailing.addWidget(auto_label)
            reset_button = QToolButton(card)
            reset_button.setText(icon_glyph("reset"))
            reset_button.setProperty("role", "glyph")
            reset_button.setToolTip("Reset to auto")
            reset_button.setVisible(
                not _row_linked(row, group)
                and not _row_value_is_blank(row)
                and row.derived is not None
            )
            reset_button.clicked.connect(
                lambda *_args, name=row.name, m=model: m.reset_auto(name)
            )
            trailing.addWidget(reset_button)

        def updater(
            r: ParamRow, u=base_updater, lbl=auto_label, btn=reset_button, grp=group
        ) -> None:
            u(r)
            if lbl is not None:
                text = _caption_for(r, grp)
                lbl.setText(text)
                lbl.setVisible(bool(text))
            if btn is not None:
                btn.setVisible(
                    not _row_linked(r, grp)
                    and not _row_value_is_blank(r)
                    and r.derived is not None
                )
            if unit_label is not None:
                unit_label.setText(preferred_unit(r.unit))

        self._updaters[key] = updater

        if row.unit_choices:
            unit = QComboBox(card)
            compact_combo(unit)
            unit.addItems([str(u) for u in row.unit_choices])
            if row.unit is not None:
                index = unit.findText(str(row.unit))
                if index >= 0:
                    unit.setCurrentIndex(index)
            unit.setEnabled(row.enabled)
            unit.currentTextChanged.connect(
                lambda text, name=row.name, m=model, k=key: self._commit_unit(
                    m, k, name, text
                )
            )
            line.addWidget(unit)
        elif (
            row.kind in ("FLOAT", "RANGE")
            and row.unit is not None
            and (is_angle_unit(row.unit) or is_length_unit(row.unit))
        ):
            # A fixed-unit numeric row (no combo to switch it) still
            # names its shown unit -- the preferred spelling, refreshed
            # by `updater` above on every later call so a live
            # Angle/Length unit setting change shows after a rebuild.
            unit_label = QLabel(preferred_unit(row.unit), card)
            unit_label.setProperty("role", "muted")
            line.addWidget(unit_label)
        if row.pickable:
            pick = QPushButton(icon_glyph("pick"), card)
            pick.setFixedWidth(int(METRICS["pick_button_width"]))
            pick.setProperty("role", "glyph")
            pick.setToolTip("Pick from the 3-D view")
            pick.setEnabled(row.enabled)
            pick.clicked.connect(lambda *_args, name=row.name: self._on_pick(name))
            trailing.addWidget(pick)
        if group is not None:
            trailing.addWidget(self._toggle_button(group))
        card.body.addLayout(line)

        error = QLabel("", card)
        error.setProperty("role", "error")
        error.setWordWrap(True)
        error.setVisible(False)
        self._error_labels[key] = error
        card.body.addWidget(error)

        editor.setEnabled(row.enabled)  # port-shadowed (incl. wired) rows gray out
        return card

    def _wire_edit_ended(self, name: str, editor: QWidget) -> None:
        """Emit :attr:`editEnded` from every line-edit / spin-box
        descendant of ``editor``'s own ``editingFinished``: covers a
        plain INT/FLOAT/STR/PATH editor (the
        widget itself) and a RANGE/INTRANGE editor's ``lo``/``hi``
        spins (children of the returned container) alike, with no
        per-kind special casing here.

        A spin box's own internal ``QLineEdit`` (``lineEdit()``) is
        excluded from the plain-line-edit pass -- both would otherwise
        connect, firing ``editEnded`` twice per commit."""
        spins: list[QAbstractSpinBox] = []
        if isinstance(editor, QAbstractSpinBox):
            spins.append(editor)
        spins.extend(editor.findChildren(QAbstractSpinBox))
        internal = {spin.lineEdit() for spin in spins if spin.lineEdit() is not None}

        line_edits: list[QLineEdit] = []
        if isinstance(editor, QLineEdit) and editor not in internal:
            line_edits.append(editor)
        line_edits.extend(
            widget
            for widget in editor.findChildren(QLineEdit)
            if widget not in internal
        )

        for widget in (*spins, *line_edits):
            widget.editingFinished.connect(lambda n=name: self.editEnded.emit(n))

    def _commit_unit(
        self, model: ParameterSetModel, key: str, name: str, unit: str
    ) -> None:
        try:
            model.set_unit(name, unit or None)
        except ValidationError as exc:
            self._show_error(key, str(exc))
        else:
            self._show_error(key, None)

    def _show_error(self, name: str, message: str | None) -> None:
        label = self._error_labels.get(name)
        if label is None:
            return
        label.setText(message or "")
        label.setVisible(message is not None)


# ---------------------------------------------------------------------------
# The terminal pane
# ---------------------------------------------------------------------------


def _terminal_font() -> QFont:
    """The terminal pane's font -- shared by :class:`TerminalPane`'s
    constructor and its :meth:`~TerminalPane.refresh_style` (a one-line
    delegate to :func:`~_pva.views.style.monospace_font`, which the
    dataset value table's cell font also shares)."""
    return monospace_font()


class TerminalPane(QWidget):
    """Read-only, severity-colored log surface over a
    :class:`TerminalModel` (append on ``recordAppended``, full re-read
    on ``cleared``; auto-scrolls to the newest record).  No header of
    its own (the owning :class:`~_pva.views.pane_docks.PaneDock`
    carries the title bar instead): the flat "Clear" button that
    empties the model
    (:meth:`clear`) instead sits in :attr:`clear_row`, a slim right-
    aligned row at the top of the pane body -- the surface refreshes
    through the same ``cleared`` path as any other clear.

    The pane also counts the records that arrived since it was last
    marked read, per severity (:attr:`unread`, :meth:`mark_read`,
    :attr:`unreadChanged`).  The counts are GUI-side view state: they
    never enter the model, and a model ``cleared`` resets them.  An
    optional focus probe (:meth:`set_focus_probe`) reports whether the
    pane is being looked at; a record that arrives while it returns
    true is already read and is not counted."""

    #: The per-severity unread counts changed: a ``{severity: count}``
    #: dict over :data:`~_pva.models.terminal.SEVERITIES`.
    unreadChanged = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._model: TerminalModel | None = None
        self._unread: dict[str, int] = dict.fromkeys(SEVERITIES, 0)
        self._is_read: Callable[[], bool] | None = None
        self.clear_button = QToolButton()
        self.clear_button.setText("Clear")
        self.clear_button.setAutoRaise(True)
        self.clear_button.setToolTip("Clear the terminal")
        self.clear_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.clear_button.clicked.connect(self.clear)
        self._text = QPlainTextEdit(self)
        self._text.setReadOnly(True)
        self._text.setProperty("role", "terminal")
        self._text.setFont(_terminal_font())

        body = QWidget(self)
        body_layout = QVBoxLayout(body)
        apply_pane_margins(body_layout)
        self.clear_row = QHBoxLayout()
        self.clear_row.addStretch(1)
        self.clear_row.addWidget(self.clear_button)
        body_layout.addLayout(self.clear_row)
        body_layout.addWidget(self._text)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(body, 1)

    def set_model(self, model: TerminalModel) -> None:
        """Attach the terminal model and render its current records."""
        if self._model is not None:
            with contextlib.suppress(RuntimeError, TypeError):
                self._model.recordAppended.disconnect(self._on_record)
                self._model.cleared.disconnect(self._reload)
        self._model = model
        model.recordAppended.connect(self._on_record)
        model.cleared.connect(self._reload)
        self._reload()

    def refresh_style(self) -> None:
        """Rebuild the log font from the live ``FONTS`` table
        (``views/style_refresh.py``)."""
        self._text.setFont(_terminal_font())

    def clear(self) -> None:
        """Empty the attached model (and so the surface); a no-op with
        no model attached."""
        if self._model is not None:
            self._model.clear()

    def set_focus_probe(self, is_read: Callable[[], bool] | None) -> None:
        """Install (or clear) the zero-argument probe consulted for each
        new record: true means the pane has focus, so the record is
        already read."""
        self._is_read = is_read

    @property
    def unread(self) -> dict[str, int]:
        """A copy of the per-severity unread counts."""
        return dict(self._unread)

    def mark_read(self) -> None:
        """Zero the unread counts, emitting :attr:`unreadChanged` only
        when any was non-zero."""
        if any(self._unread.values()):
            self._unread = dict.fromkeys(SEVERITIES, 0)
            self.unreadChanged.emit(self.unread)

    def _on_record(self, record: LogRecord) -> None:
        self._text.appendHtml(format_record_html(record))
        bar = self._text.verticalScrollBar()
        bar.setValue(bar.maximum())
        if self._is_read is not None and self._is_read():
            return
        self._unread[record.severity] += 1
        self.unreadChanged.emit(self.unread)

    def _reload(self) -> None:
        self._text.clear()
        self.mark_read()
        if self._model is None:
            return
        for record in self._model.records():
            self._text.appendHtml(format_record_html(record))
        bar = self._text.verticalScrollBar()
        bar.setValue(bar.maximum())


# ---------------------------------------------------------------------------
# The metrics pane
# ---------------------------------------------------------------------------


class MetricsPane(QWidget):
    """Live session metrics over a :class:`MetricsModel`: a form of
    :meth:`~_pva.models.metrics.MetricsModel.snapshot` fields,
    refreshed on every ``metricsChanged``."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._model: MetricsModel | None = None
        content = QWidget(self)
        self._form = QFormLayout(content)
        apply_form_spacing(self._form)
        self._values: dict[str, QLabel] = {}
        #: The label sequence of the last render, in order -- rebuild
        #: is skipped (cheap ``setText`` path) whenever a fresh
        #: snapshot's labels match this exactly.
        self._labels: list[str] = []

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)

        layout = QVBoxLayout(self)
        apply_pane_margins(layout)
        layout.addWidget(scroll)

    def set_model(self, model: MetricsModel) -> None:
        """Attach the metrics model and render its current snapshot."""
        if self._model is not None:
            with contextlib.suppress(RuntimeError, TypeError):
                self._model.metricsChanged.disconnect(self.refresh)
        self._model = model
        model.metricsChanged.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        """Re-read the snapshot and update the form rows.

        The payload section is variable-length (a dataset's component
        rows, present only for a single selection): whenever the
        ordered label list differs from the last render, the form is
        rebuilt from scratch -- this also drops any stale row a
        shrunk section left behind. When the labels match, only
        ``QLabel.setText`` runs (the original cheap path)."""
        if self._model is None:
            return
        rows = format_metrics(self._model.snapshot())
        labels = [label for label, _text in rows]
        if labels == self._labels:
            for label, text in rows:
                self._values[label].setText(text)
                self._values[label].setToolTip(text)
            return
        while self._form.rowCount():
            self._form.removeRow(0)
        self._values = {}
        for label, text in rows:
            value = QLabel(text, self)
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            value.setToolTip(text)
            self._values[label] = value
            self._form.addRow(QLabel(label, self), value)
        self._labels = labels

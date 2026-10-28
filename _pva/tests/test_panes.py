"""Tests for _pva/views/panes.py: the pure formatting helpers and the
ParameterPane/MetricsPane widgets.
"""

from __future__ import annotations

import math

import pytest

from _pva.base.nodes import (  # noqa: F401 -- populate NODE_REGISTRY
    constructors,
    functions,
    generators,
    materializers,
    primitives,
    snapshot,
)
from _pva.base.nodes.abc import Kind
from _pva.models.payload import ComponentSummary, PayloadSummary
from _pva.models.terminal import LogRecord
from _pva.views import style
from _pva.views import (
    format_metrics,
    format_record,
    format_record_html,
    group_summary_text,
    human_bytes,
)


class TestPaneFormatting:
    def test_format_record_error_with_node(self):
        rec = LogRecord("error", 5, "Tracer", "boom")
        text = format_record(rec)
        assert "ERROR" in text
        assert "Tracer (node 5)" in text
        assert text.endswith("boom")

    def test_format_record_info_without_node(self):
        rec = LogRecord("info", None, "session", "loaded")
        text = format_record(rec)
        assert "INFO" in text
        assert "(node" not in text

    def test_format_record_pads_the_level_to_seven_columns(self):
        warning = format_record(LogRecord("warning", None, "app", "slow"))
        info = format_record(LogRecord("info", None, "app", "ok"))
        error = format_record(LogRecord("error", None, "app", "bad"))
        assert "] WARNING app:" in warning
        assert "] INFO    app:" in info
        assert "] ERROR   app:" in error

    def test_format_record_html_uses_the_warning_color(self):
        html_text = format_record_html(LogRecord("warning", 1, "Trace", "slow"))
        assert style.SEVERITY_COLORS["warning"] in html_text

    def test_format_record_html_is_severity_colored_and_escaped(self):
        rec = LogRecord("error", 1, "Log", "<bad & worse>")
        html_text = format_record_html(rec)
        assert style.SEVERITY_COLORS["error"] in html_text
        assert "&lt;bad &amp; worse&gt;" in html_text

    def test_human_bytes(self):
        assert human_bytes(0) == "0 B"
        assert human_bytes(999) == "999 B"
        assert human_bytes(2048) == "2.0 KB"
        assert human_bytes(5 * 1024**2) == "5.0 MB"
        assert human_bytes(3 * 1024**3) == "3.0 GB"

    def test_format_metrics_rows(self):
        metrics_snapshot = {
            "node_count": 4,
            "selected_id": 2,
            "selected_type": "Tracer",
            "memory_total": 2048,
            "memory_per_node": {2: 2048},
            "last_pass_duration": 0.0421,
            "timings": {2: 0.04},
            "failed": 1,
            "skipped": 2,
            "cache_hits": {2: 3, 4: 1},
        }
        rows = dict(format_metrics(metrics_snapshot))
        assert rows["Nodes"] == "4"
        assert rows["Selected"] == "2 (Tracer)"
        assert rows["Payload memory"] == "2.0 KB"
        assert rows["Last pass"] == "42.1 ms"
        assert rows["Failed / skipped"] == "1 / 2"
        assert rows["Cache hits"] == "4"

    def test_format_metrics_last_pass_payload_label_and_scene_rows(self):
        from _pva.models.metrics import SceneEntry

        summary = PayloadSummary(
            kind="grid",
            caption="grid · scalar",
            variant="scalar",
            free_axes=("r", "theta", "phi"),
            nbytes=128,
        )
        base = {
            "node_count": 1,
            "selected_id": 5,
            "selected_type": "Plot",
            "memory_total": 0,
            "last_pass_duration": None,
            "failed": 0,
            "skipped": 0,
            "cache_hits": {},
            "selected_payload": summary,
            "scene_memory": 3 * 1024,
            "scene_entries": (SceneEntry(2, 100, 40, ("a", "b"), 2048),),
        }
        cached = dict(format_metrics({**base, "selected_payload_source": "cached"}))
        assert cached["Payload"] == "grid · scalar"
        assert cached["Scene memory"] == "3.0 KB"
        assert cached["In Plotter 2"] == "100 pts · 40 cells · 2 arrays · 2.0 KB"
        stale = dict(format_metrics({**base, "selected_payload_source": "last pass"}))
        assert stale["Payload (last pass, not cached)"] == "grid · scalar"
        assert "Payload" not in stale
        labels = [label for label, _ in format_metrics(base)]
        assert labels.index("Scene memory") == labels.index("Payload memory") + 1

    def test_format_metrics_file_rows(self):
        from _pva.models.metrics import SceneEntry

        summary = PayloadSummary(
            kind="grid",
            caption="grid · scalar",
            variant="scalar",
            free_axes=("r", "theta", "phi"),
            nbytes=128,
        )
        base = {
            "node_count": 1,
            "selected_id": 5,
            "selected_type": "Tracer",
            "memory_total": 0,
            "last_pass_duration": None,
            "failed": 0,
            "skipped": 0,
            "cache_hits": {},
            "selected_payload": summary,
            "selected_payload_source": "cached",
            "scene_entries": (SceneEntry(2, 100, 40, ("a",), 2048),),
        }
        files = (
            ("file", "/d/a.h5"),
            ("br", "/d/br1.h5"),
            ("time table", "/d/times.txt"),
            ("br", "/d/br2.h5"),
            ("br", "/d/br3.h5"),
        )
        rows = format_metrics({**base, "selected_files": files})
        labels = [label for label, _ in rows]
        assert [r for r in rows if r[0].startswith(("File", "Time"))] == [
            ("File", "/d/a.h5"),
            ("File br", "/d/br1.h5"),
            ("Time table", "/d/times.txt"),
            ("File br (2)", "/d/br2.h5"),
            ("File br (3)", "/d/br3.h5"),
        ]
        assert len(set(labels)) == len(labels)
        assert labels.index("Payload") < labels.index("File")
        assert labels.index("File br (3)") < labels.index("In Plotter 2")
        assert not any(l.startswith("File") for l in
                       [label for label, _ in format_metrics(base)])

    def test_format_metrics_empty_selection_and_no_pass(self):
        rows = dict(
            format_metrics(
                {
                    "node_count": 0,
                    "selected_id": None,
                    "selected_type": None,
                    "memory_total": 0,
                    "last_pass_duration": None,
                    "failed": 0,
                    "skipped": 0,
                    "cache_hits": {},
                }
            )
        )
        assert rows["Selected"] == "—"
        assert rows["Last pass"] == "—"

    def test_format_metrics_no_selection_has_no_payload_row(self):
        # Pinned: unchanged from the pre-payload-section output when
        # "selected_payload" is absent (no/multi selection).
        rows = dict(
            format_metrics(
                {
                    "node_count": 0,
                    "selected_id": None,
                    "selected_type": None,
                    "memory_total": 0,
                    "last_pass_duration": None,
                    "failed": 0,
                    "skipped": 0,
                    "cache_hits": {},
                }
            )
        )
        assert "Payload" not in rows

    def test_format_metrics_payload_section_for_a_dataset(self):
        summary = PayloadSummary(
            kind="grid",
            caption="grid · scalar",
            variant="scalar",
            free_axes=("r", "theta", "phi"),
            nbytes=128,
            components=(
                ComponentSummary("values", "value", (4, 3, 2), "float64", "G"),
                ComponentSummary("scale_r", "scale", (4,), "float64", ""),
            ),
        )
        rows = dict(
            format_metrics(
                {
                    "node_count": 1,
                    "selected_id": 1,
                    "selected_type": "GridScalar",
                    "memory_total": 128,
                    "last_pass_duration": None,
                    "failed": 0,
                    "skipped": 0,
                    "cache_hits": {},
                    "selected_payload": summary,
                }
            )
        )
        assert rows["Payload"] == "grid · scalar"
        assert "Shape" not in rows  # datasets carry per-component shape
        assert rows["  values"] == "(4, 3, 2) · float64 · G"
        assert rows["  scale_r"] == "(4,) · float64 · —"

    def test_format_metrics_payload_section_for_a_primitive(self):
        summary = PayloadSummary(
            kind="array",
            caption="array",
            shape=(6,),
            dtype="float64",
            unit="G",
            nbytes=48,
        )
        rows = dict(
            format_metrics(
                {
                    "node_count": 1,
                    "selected_id": 1,
                    "selected_type": "ArraySource",
                    "memory_total": 48,
                    "last_pass_duration": None,
                    "failed": 0,
                    "skipped": 0,
                    "cache_hits": {},
                    "selected_payload": summary,
                }
            )
        )
        assert rows["Payload"] == "array"
        assert rows["Shape"] == "(6,)"
        assert rows["Dtype"] == "float64"
        assert rows["Units"] == "G"
        assert not any(label.startswith("  ") for label in rows)  # no components

    def test_format_metrics_payload_dirty_sentinel(self):
        rows = dict(
            format_metrics(
                {
                    "node_count": 1,
                    "selected_id": 1,
                    "selected_type": "Tracer",
                    "memory_total": 0,
                    "last_pass_duration": None,
                    "failed": 0,
                    "skipped": 0,
                    "cache_hits": {},
                    "selected_payload": "dirty",
                }
            )
        )
        assert rows["Payload"] == "not evaluated — Evaluate"
        assert "Shape" not in rows


class TestGroupSummaryText:
    def test_collapsed_singular(self):
        assert group_summary_text(1, collapsed=True) == "1 node — expand to edit"

    def test_collapsed_plural(self):
        assert group_summary_text(3, collapsed=True) == "3 nodes — expand to edit"

    def test_expanded_singular(self):
        assert group_summary_text(1, collapsed=False) == "1 node selected"

    def test_expanded_plural(self):
        assert group_summary_text(3, collapsed=False) == "3 nodes selected"


# -----------------------------------------------------------------------------
# Parameter pane: relevance mechanism (needs a QApplication)
# -----------------------------------------------------------------------------


@pytest.mark.gui
class TestParameterPaneRelevance:
    def test_form_rebuilds_on_condition_change(self, qapp) -> None:
        from _pva.base.nodes.functions.conditionals import FilterNode
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        node = FilterNode()
        model = ParameterSetModel(node.params, node.visible_params)
        model.subscribe()
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)
        before = set(pane._updaters)
        assert "threshold" not in before  # blank condition hides it
        assert {"condition", "invert"} <= before

        node.params.set("condition", "greater")
        after = set(pane._updaters)
        assert "threshold" in after  # the row appeared -- form rebuilt
        assert after != before

        node.params.set("condition", "isnan")
        predicate_rows = set(pane._updaters)
        assert "threshold" not in predicate_rows  # hidden again

    def test_note_shows_above_connected_editors(self, qapp) -> None:
        """A note (a Snapshot's captured-payload description, or that
        ranges and choices are still narrowing while upstream domains
        are stale) renders above the form -- the form itself always
        builds and connects to the model, never withheld behind a
        placeholder."""
        from PySide6.QtWidgets import QLabel

        from _pva.base.nodes.functions.conditionals import FilterNode
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        node = FilterNode()
        model = ParameterSetModel(node.params, node.visible_params)
        pane = ParameterPane()
        pane.show_node(
            node.id,
            node.title,
            model,
            note="Ranges and choices narrow after upstream evaluates.",
        )
        assert pane._model is model  # connected, not withheld
        assert {"condition", "invert"} <= set(pane._updaters)
        labels = [w.text() for w in pane._content.findChildren(QLabel)]
        assert any("narrow after upstream evaluates" in text for text in labels)
        pane.clear()  # detach must not warn (connection was really made)

    def test_choice_editor_commits_correctly_after_repopulation(self, qapp) -> None:
        """The stale-closure fix: after a CHOICE editor's items are
        repopulated with a *different* (shorter) list, selecting a row
        must commit the value that row now shows -- not whatever the
        original, longer list held at that index."""
        from dataclasses import replace

        from _pva.base.nodes.functions.conditionals import FilterNode
        from _pva.models.params import ParameterSetModel
        from _pva.views.editors import make_editor

        node = FilterNode()
        model = ParameterSetModel(node.params, node.visible_params)
        row = model.row("condition")
        combo, updater = make_editor(row, model, on_error=lambda *_args: None)

        shrunk = replace(row, choices=("isnan", "isfinite"), value=None)
        updater(shrunk)

        combo.setCurrentIndex(1)
        assert node.params["condition"].value == "isfinite"

    def test_multichoice_editor_commits_correctly_after_repopulation(
        self,
        qapp,
    ) -> None:
        from dataclasses import replace

        from PySide6.QtCore import Qt as _Qt

        from _pva.base.nodes.abc import FunctionNode, Kind
        from _pva.base.params import Parameter, ParameterSet, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.editors import make_editor

        class _MultiChoiceStub(FunctionNode):
            __slots__ = ()

            def declare_params(self) -> ParameterSet:
                return ParameterSet(
                    (
                        Parameter(
                            "target",
                            ParamKind.MULTICHOICE,
                            choices=[
                                "values",
                                "scale_r",
                                "scale_theta",
                                "scale_phi",
                            ],
                        ),
                    )
                )

            def output_kind(self) -> Kind:
                return Kind("dataset")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        node = _MultiChoiceStub()
        model = ParameterSetModel(node.params)
        row = model.row("target")
        listw, updater = make_editor(row, model, on_error=lambda *_args: None)

        shrunk = replace(row, choices=("values", "scale_r"), value=[])
        updater(shrunk)

        listw.item(1).setCheckState(_Qt.CheckState.Checked)
        assert node.params["target"].value == {"scale_r"}


@pytest.mark.gui
class TestColormapEditor:
    """A COLORMAP row
    renders a ``QColormapComboBox`` (gradient swatches, type-to-
    filter, flat catalog order -- the grouped picker is gone) --
    ``fill_colormap_combo`` sets every entry's ``CMAP_ROLE`` to a
    resolved ``cmap.Colormap`` and its ``Qt.UserRole`` to **our** base
    name; commits read the latter, never cmap's own (possibly
    namespaced) ``Colormap.name``."""

    @staticmethod
    def _row(qapp):
        from _pva.base.nodes.abc import FunctionNode, Kind
        from _pva.base.params import Parameter, ParameterSet, ParamKind
        from _pva.models.params import ParameterSetModel

        class _ColormapStub(FunctionNode):
            __slots__ = ()

            def declare_params(self) -> ParameterSet:
                return ParameterSet(
                    (Parameter("cmap", ParamKind.COLORMAP, "viridis"),)
                )

            def output_kind(self) -> Kind:
                return Kind("dataset")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        node = _ColormapStub()
        model = ParameterSetModel(node.params)
        return node, model, model.row("cmap")

    @staticmethod
    def _combo(row, model):
        """The row's editor container's combo and updater (the combo
        sits beside the custom-colormap "Edit..." button)."""
        from superqt.cmap import QColormapComboBox

        from _pva.views.editors import make_editor

        widget, updater = make_editor(row, model, on_error=lambda *_args: None)
        return widget.findChild(QColormapComboBox), updater

    def test_renders_a_colormap_combo(self, qapp) -> None:
        from superqt.cmap import QColormapComboBox

        from _pva.views.editors import make_editor

        _node, model, row = self._row(qapp)
        widget, _updater = make_editor(row, model, on_error=lambda *_args: None)
        assert isinstance(widget.findChild(QColormapComboBox), QColormapComboBox)

    def test_closed_field_is_a_full_width_swatch(self, qapp) -> None:
        """The closed field's swatch fills
        the whole line edit (``new_colormap_combo``), matching the
        dropdown's own full-width gradient rows -- superqt's own
        default is a ~35 %-wide swatch. The line edit is a
        ``ColormapField`` (full width alone hides the name
        entirely, since superqt's own paint order draws the swatch over
        the text)."""
        from _pva.views.editors import ColormapField

        _node, model, row = self._row(qapp)
        combo, _updater = self._combo(row, model)
        assert isinstance(combo.lineEdit(), ColormapField)
        assert combo.lineEdit().fractionalColormapWidth() == 1.0

    def test_closed_field_paints_the_name_over_the_swatch(self, qapp) -> None:
        """``ColormapField.paintEvent`` repaints the name on top of the
        swatch. The control must be identical to the real field except
        for that one repaint -- a bare, non-combo ``QColormapLineEdit``
        (an earlier version of this test) differs from a combo's own
        line edit by frame/geometry alone, so it stays "different"
        even if the repaint itself is mutated away; a mutation test
        (rebinding ``ColormapField.paintEvent`` to plain
        ``QColormapLineEdit.paintEvent``) confirmed that earlier version
        kept passing. Here the control is a second combo built exactly
        like the real one (:func:`~_pva.views.editors.new_colormap_combo`),
        with only its line edit class swapped for one that reverts to
        superqt's own (label-hiding) paint."""
        from superqt.cmap import QColormapComboBox, QColormapLineEdit

        from _pva.views.editors import ColormapField, compact_combo, fill_colormap_combo

        class _NoLabel(ColormapField):
            def paintEvent(self, event) -> None:  # noqa: N802 -- Qt override
                QColormapLineEdit.paintEvent(self, event)

        combo = QColormapComboBox(filterable=True)
        combo.setLineEdit(ColormapField(combo))
        combo.setFilterable(True)
        compact_combo(combo)
        fill_colormap_combo(combo, ["viridis"], "viridis")
        field = combo.lineEdit()
        field.resize(160, 28)

        no_label_combo = QColormapComboBox(filterable=True)
        no_label_combo.setLineEdit(_NoLabel(no_label_combo))
        no_label_combo.setFilterable(True)
        compact_combo(no_label_combo)
        fill_colormap_combo(no_label_combo, ["viridis"], "viridis")
        no_label_field = no_label_combo.lineEdit()
        no_label_field.resize(160, 28)

        field_image = field.grab().toImage()
        no_label_image = no_label_field.grab().toImage()
        y = field_image.height() // 2
        assert any(
            field_image.pixelColor(x, y) != no_label_image.pixelColor(x, y)
            for x in range(field_image.width())
        )

    def test_every_entry_has_a_colormap_and_our_base_name(self, qapp) -> None:
        from cmap import Colormap
        from PySide6.QtCore import Qt as _Qt
        from superqt.cmap._cmap_combo import CMAP_ROLE

        from _pva.base.colormaps import colormap_names

        _node, model, row = self._row(qapp)
        combo, _updater = self._combo(row, model)
        names = set(colormap_names())
        assert combo.count() == len(names)
        for i in range(combo.count()):
            base = combo.itemData(i, _Qt.ItemDataRole.UserRole)
            colormap_obj = combo.itemData(i, CMAP_ROLE)
            assert base in names
            assert isinstance(colormap_obj, Colormap)

    def test_selecting_a_value_commits_our_base_name(self, qapp) -> None:
        from PySide6.QtCore import Qt as _Qt

        node, model, row = self._row(qapp)
        combo, _updater = self._combo(row, model)
        target = combo.findData("plasma", _Qt.ItemDataRole.UserRole)
        assert target >= 0
        combo.setCurrentIndex(target)
        assert node.params["cmap"].value == "plasma"

    def test_update_with_none_leaves_index_negative_one(self, qapp) -> None:
        from dataclasses import replace

        _node, model, row = self._row(qapp)
        combo, updater = self._combo(row, model)
        assert combo.currentIndex() >= 0
        updater(replace(row, value=None))
        assert combo.currentIndex() == -1

    def test_a_sunpy_name_is_present_with_a_colormap_object(self, qapp) -> None:
        pytest.importorskip("sunpy")
        from cmap import Colormap
        from PySide6.QtCore import Qt as _Qt
        from superqt.cmap._cmap_combo import CMAP_ROLE

        from _pva.base.colormaps import colormap_catalog

        _node, model, row = self._row(qapp)
        combo, _updater = self._combo(row, model)
        sunpy_names = next(
            names
            for header, names in colormap_catalog()
            if header == "SunPy instruments"
        )
        target = combo.findData(sunpy_names[0], _Qt.ItemDataRole.UserRole)
        assert target >= 0
        assert isinstance(combo.itemData(target, CMAP_ROLE), Colormap)

    def test_update_to_a_sunpy_name_repaints_the_line_edit_swatch(self, qapp) -> None:
        """A SunPy instrument map is one ``cmap`` itself cannot parse
        (``_resolved_colormap``'s matplotlib-sample fallback) -- the
        ``update`` path runs with signals blocked (so a domain refresh
        never re-fires a spurious commit), which also silences
        ``QColormapComboBox``'s own internal handler that would
        otherwise repaint the closed field's swatch.  Without the
        explicit ``lineEdit().setColormap(...)`` sync, the field would
        keep showing the previous row's swatch instead."""
        pytest.importorskip("sunpy")
        from dataclasses import replace

        from _pva.base.colormaps import colormap_catalog

        _node, model, row = self._row(qapp)
        combo, updater = self._combo(row, model)
        sunpy_names = next(
            names
            for header, names in colormap_catalog()
            if header == "SunPy instruments"
        )
        updater(replace(row, value=sunpy_names[0]))
        assert combo.lineEdit().colormap() is not None


@pytest.mark.gui
class TestMakeSwitchEditor:
    """The shared
    BOOL editor every ``QCheckBox`` builder collapsed into -- a
    ``superqt.QToggleSwitch`` whose returned ``setter`` re-syncs the
    switch without re-firing ``commit`` (the Settings/Style pages'
    staged-edit rollback depends on this)."""

    def test_setter_does_not_refire_commit(self, qapp) -> None:
        from superqt import QToggleSwitch

        from _pva.views.editors import make_switch_editor

        commits: list[bool] = []
        switch, setter = make_switch_editor(False, commits.append)
        assert isinstance(switch, QToggleSwitch)
        assert switch.isChecked() is False

        setter(True)
        assert switch.isChecked() is True
        assert commits == []  # the setter alone must not fire commit

        switch.setChecked(False)  # a real user toggle still commits
        assert commits == [False]


@pytest.mark.gui
class TestSearchableEditors:
    """A flat CHOICE
    row with ``APP["searchable_choice_min"]`` choices or more renders a
    ``superqt.QSearchableComboBox`` -- fewer, a plain ``QComboBox`` --
    either way commits still deliver item data; MULTICHOICE/STRLIST
    expose a ``superqt.QSearchableListWidget`` whose filter hides non-
    matching rows and whose check/edit commits still work."""

    @staticmethod
    def _choice_row(n: int):
        from _pva.base.nodes.abc import FunctionNode, Kind
        from _pva.base.params import Parameter, ParameterSet, ParamKind
        from _pva.models.params import ParameterSetModel

        choices = [f"choice_{i}" for i in range(n)]

        class _ChoiceStub(FunctionNode):
            __slots__ = ()

            def declare_params(self) -> ParameterSet:
                return ParameterSet(
                    (Parameter("mode", ParamKind.CHOICE, choices[0], choices=choices),)
                )

            def output_kind(self) -> Kind:
                return Kind("dataset")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        node = _ChoiceStub()
        model = ParameterSetModel(node.params)
        return node, model, model.row("mode"), choices

    def test_choice_at_or_above_threshold_is_searchable(self, qapp) -> None:
        from superqt import QSearchableComboBox

        from _pva.views.editors import make_editor
        from _pva.views.style import APP

        threshold = int(APP["searchable_choice_min"])
        node, model, row, choices = self._choice_row(threshold)
        combo, _updater = make_editor(row, model, on_error=lambda *_args: None)
        assert isinstance(combo, QSearchableComboBox)
        target = combo.findData(choices[1])
        assert target >= 0
        combo.setCurrentIndex(target)
        assert node.params["mode"].value == choices[1]

    def test_choice_labels_show_as_text_and_commit_the_raw_value(self, qapp) -> None:
        from dataclasses import replace

        from _pva.views.editors import make_editor

        node, model, row, choices = self._choice_row(3)
        labeled = replace(
            row, choice_labels=((choices[0], "First"), (choices[2], "Third"))
        )
        combo, updater = make_editor(labeled, model, on_error=lambda *_args: None)
        assert [combo.itemText(i) for i in range(combo.count())] == [
            "First",
            choices[1],
            "Third",
        ]
        assert [combo.itemData(i) for i in range(combo.count())] == choices
        combo.setCurrentIndex(2)
        assert node.params["mode"].value == choices[2]
        # A repopulation keeps the labels.
        updater(labeled)
        assert combo.itemText(0) == "First"

    def test_choice_without_labels_is_unchanged(self, qapp) -> None:
        from _pva.views.editors import make_editor

        node, model, row, choices = self._choice_row(3)
        assert row.choice_labels is None
        combo, _updater = make_editor(row, model, on_error=lambda *_args: None)
        assert [combo.itemText(i) for i in range(combo.count())] == choices

    def test_choice_below_threshold_is_plain_combo(self, qapp) -> None:
        from PySide6.QtWidgets import QComboBox
        from superqt import QSearchableComboBox

        from _pva.views.editors import make_editor
        from _pva.views.style import APP

        threshold = int(APP["searchable_choice_min"])
        node, model, row, choices = self._choice_row(threshold - 1)
        combo, _updater = make_editor(row, model, on_error=lambda *_args: None)
        assert isinstance(combo, QComboBox)
        assert not isinstance(combo, QSearchableComboBox)
        target = combo.findData(choices[1])
        assert target >= 0
        combo.setCurrentIndex(target)
        assert node.params["mode"].value == choices[1]

    def test_multichoice_filter_hides_non_matching_rows_and_check_still_commits(
        self, qapp
    ) -> None:
        from PySide6.QtCore import Qt as _Qt

        from _pva.base.nodes.abc import FunctionNode, Kind
        from _pva.base.params import Parameter, ParameterSet, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.editors import make_editor

        class _MultiStub(FunctionNode):
            __slots__ = ()

            def declare_params(self) -> ParameterSet:
                return ParameterSet(
                    (
                        Parameter(
                            "target",
                            ParamKind.MULTICHOICE,
                            choices=["alpha", "beta", "gamma"],
                        ),
                    )
                )

            def output_kind(self) -> Kind:
                return Kind("dataset")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        node = _MultiStub()
        model = ParameterSetModel(node.params)
        row = model.row("target")
        listw, _updater = make_editor(row, model, on_error=lambda *_args: None)

        listw.filter_widget.setText("al")
        hidden = {
            listw.list_widget.item(i).text(): listw.list_widget.item(i).isHidden()
            for i in range(listw.list_widget.count())
        }
        assert hidden == {"alpha": False, "beta": True, "gamma": True}

        listw.list_widget.item(0).setCheckState(_Qt.CheckState.Checked)
        assert node.params["target"].value == {"alpha"}

    def test_strlist_filter_hides_non_matching_rows_and_edit_still_commits(
        self, qapp
    ) -> None:
        from superqt import QSearchableListWidget

        from _pva.base.nodes.abc import FunctionNode, Kind
        from _pva.base.params import Parameter, ParameterSet, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.editors import make_editor

        class _StrlistStub(FunctionNode):
            __slots__ = ()

            def declare_params(self) -> ParameterSet:
                return ParameterSet(
                    (Parameter("q", ParamKind.STRLIST, ("br", "bt", "bp")),)
                )

            def output_kind(self) -> Kind:
                return Kind("dataset")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        node = _StrlistStub()
        model = ParameterSetModel(node.params)
        row = model.row("q")
        container, _updater = make_editor(row, model, on_error=lambda *_args: None)

        wrapper = container.findChild(QSearchableListWidget)
        wrapper.filter_widget.setText("bt")
        hidden = {
            wrapper.list_widget.item(i).text(): wrapper.list_widget.item(i).isHidden()
            for i in range(wrapper.list_widget.count())
        }
        assert hidden == {"br": True, "bt": False, "bp": True}

        wrapper.list_widget.item(1).setText("bt2")
        assert node.params["q"].value == ("br", "bt2", "bp")

    def test_strlist_list_has_minimum_and_maximum_height(self, qapp) -> None:
        """The STRLIST editor's inner list reserves at least
        ``card_list_min_rows`` rows of height, even empty, and keeps
        its existing ``multichoice_max_h`` cap."""
        from superqt import QSearchableListWidget

        from _pva.base.nodes.abc import FunctionNode, Kind
        from _pva.base.params import Parameter, ParameterSet, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.editors import make_editor
        from _pva.views.style import METRICS, list_min_height

        class _StrlistHeightStub(FunctionNode):
            __slots__ = ()

            def declare_params(self) -> ParameterSet:
                return ParameterSet((Parameter("q", ParamKind.STRLIST, ()),))

            def output_kind(self) -> Kind:
                return Kind("dataset")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        node = _StrlistHeightStub()
        model = ParameterSetModel(node.params)
        row = model.row("q")
        container, _updater = make_editor(row, model, on_error=lambda *_args: None)

        wrapper = container.findChild(QSearchableListWidget)
        expected_min = list_min_height(wrapper.list_widget.fontMetrics())
        assert wrapper.list_widget.minimumHeight() == expected_min
        assert wrapper.list_widget.maximumHeight() == max(
            expected_min, int(METRICS["multichoice_max_h"])
        )

    @staticmethod
    def _make_multichoice_node(choices: list[str]):
        from _pva.base.nodes.abc import FunctionNode, Kind
        from _pva.base.params import Parameter, ParameterSet, ParamKind

        class _HeightStub(FunctionNode):
            __slots__ = ()

            def declare_params(self) -> ParameterSet:
                return ParameterSet(
                    (
                        Parameter(
                            "target",
                            ParamKind.MULTICHOICE,
                            choices=list(choices),
                        ),
                    )
                )

            def output_kind(self) -> Kind:
                return Kind("dataset")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        return _HeightStub()

    def test_multichoice_list_fits_all_choices_up_to_cap(self, qapp) -> None:
        """The MULTICHOICE editor's inner list grows to show every
        choice -- no scrolling, no margins reappearing on the wrapper."""
        from _pva.models.params import ParameterSetModel
        from _pva.views.editors import make_editor
        from _pva.views.style import list_fit_height

        choices = [f"quantity_{i}" for i in range(9)]
        node = self._make_multichoice_node(choices)
        model = ParameterSetModel(node.params)
        row = model.row("target")
        listw, _updater = make_editor(row, model, on_error=lambda *_a: None)
        expected = list_fit_height(listw.list_widget, 9)
        assert listw.list_widget.maximumHeight() == expected
        assert listw.list_widget.minimumHeight() == expected
        assert listw.layout().contentsMargins().left() == 0
        assert listw.layout().contentsMargins().top() == 0

        listw.show()
        qapp.processEvents()
        assert listw.list_widget.verticalScrollBar().maximum() == 0

    def test_multichoice_list_height_clamped_at_max_rows(self, qapp) -> None:
        """More choices than ``multichoice_max_rows`` still cap the
        list at that many rows' worth of height."""
        from _pva.models.params import ParameterSetModel
        from _pva.views.editors import make_editor
        from _pva.views.style import METRICS, list_fit_height

        choices = [f"quantity_{i}" for i in range(30)]
        node = self._make_multichoice_node(choices)
        model = ParameterSetModel(node.params)
        row = model.row("target")
        listw, _updater = make_editor(row, model, on_error=lambda *_a: None)
        expected = list_fit_height(
            listw.list_widget, int(METRICS["multichoice_max_rows"])
        )
        assert listw.list_widget.maximumHeight() == expected
        assert listw.list_widget.minimumHeight() == expected

    def test_multichoice_list_min_rows_when_few_choices(self, qapp) -> None:
        """Fewer choices than ``card_list_min_rows`` still reserve that
        many rows' worth of height."""
        from _pva.models.params import ParameterSetModel
        from _pva.views.editors import make_editor
        from _pva.views.style import METRICS, list_fit_height

        node = self._make_multichoice_node(["alpha"])
        model = ParameterSetModel(node.params)
        row = model.row("target")
        listw, _updater = make_editor(row, model, on_error=lambda *_a: None)
        expected = list_fit_height(
            listw.list_widget, int(METRICS["card_list_min_rows"])
        )
        assert listw.list_widget.maximumHeight() == expected
        assert listw.list_widget.minimumHeight() == expected

    def test_multichoice_list_resizes_on_choices_refresh(self, qapp) -> None:
        """A choices refresh (e.g. a reader's placeholder ``values``
        list being replaced by real columns) re-sizes the list to the
        new item count."""
        from _pva.models.params import ParameterSetModel
        from _pva.views.editors import make_editor
        from _pva.views.style import list_fit_height

        node = self._make_multichoice_node(["alpha", "beta"])
        model = ParameterSetModel(node.params)
        row = model.row("target")
        listw, updater = make_editor(row, model, on_error=lambda *_a: None)

        node.params["target"].narrow_choices(
            ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]
        )
        updater(model.row("target"))
        expected = list_fit_height(listw.list_widget, 8)
        assert listw.list_widget.maximumHeight() == expected
        assert listw.list_widget.minimumHeight() == expected

    def test_spacecraft_quantities_list_shows_all_nine(self, qapp) -> None:
        """Integration: the Spacecraft node's "In-situ quantities"
        editor shows all nine quantities without scrolling."""
        from _pva.base.nodes.generators import SpacecraftNode
        from _pva.models.params import ParameterSetModel
        from _pva.views.editors import make_editor
        from _pva.views.style import list_fit_height

        node = SpacecraftNode()
        model = ParameterSetModel(node.params)
        row = model.row("quantities")
        listw, _updater = make_editor(row, model, on_error=lambda *_a: None)
        assert listw.list_widget.count() == 9
        assert listw.list_widget.maximumHeight() == list_fit_height(
            listw.list_widget, 9
        )


@pytest.mark.gui
class TestFramedVectorEditor:
    """The framed position VECTOR editor: frame combo, per-component
    unit buttons, native storage underneath."""

    @staticmethod
    def _row(*, value=(1.0, math.pi / 2, math.pi)):
        from _pva.base.nodes.abc import FunctionNode, Kind
        from _pva.base.params import Parameter, ParameterSet, ParamKind
        from _pva.models.params import ParameterSetModel

        class _FramedStub(FunctionNode):
            __slots__ = ()

            def declare_params(self) -> ParameterSet:
                return ParameterSet(
                    (
                        Parameter(
                            "center",
                            ParamKind.VECTOR,
                            value,
                            length=3,
                            component_labels=("r", "θ", "φ"),
                            component_units=("R_sun", "rad", "rad"),
                            framed=True,
                        ),
                    )
                )

            def output_kind(self) -> Kind:
                return Kind("dataset")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        node = _FramedStub()
        model = ParameterSetModel(node.params)
        model.subscribe()
        return node, model

    @classmethod
    def _editor(cls, qapp, **kwargs):
        from _pva.views.editors import make_editor

        node, model = cls._row(**kwargs)
        container, updater = make_editor(
            model.row("center"), model, on_error=lambda *_args: None
        )
        # Mirror the pane: re-announced rows refill the editor.
        model.parameterChanged.connect(lambda _n: updater(model.row("center")))
        return node, model, container

    @staticmethod
    def _parts(container):
        from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QLabel, QToolButton

        spins = container.findChildren(QDoubleSpinBox)
        labels = [
            lbl for lbl in container.findChildren(QLabel) if lbl.property("role") != "muted"
        ]
        buttons = [
            b for b in container.findChildren(QToolButton) if b.property("role") == "unit"
        ]
        combo = container.findChildren(QComboBox)[0]
        return spins, labels, buttons, combo

    def test_rtp_default_shows_radians_regardless_of_angle_setting(
        self, qapp, settings
    ) -> None:
        from PySide6.QtWidgets import QLabel

        settings.set("units.angle", "deg")
        _node, _model, container = self._editor(qapp)
        spins, labels, buttons, combo = self._parts(container)
        assert [round(float(s.value()), 4) for s in spins] == [
            1.0,
            round(math.pi / 2, 4),
            round(math.pi, 4),
        ]
        assert [lbl.text() for lbl in labels] == ["r", "θ", "φ"]
        assert [b.text() for b in buttons] == ["R_sun", "rad", "rad"]
        assert combo.currentData() == "rtp"
        assert not [
            lbl for lbl in container.findChildren(QLabel) if lbl.property("role") == "muted"
        ]

    def test_length_setting_governs_default_length_unit(self, qapp, settings) -> None:
        settings.set("units.length", "km")
        _node, _model, container = self._editor(qapp)
        spins, _labels, buttons, _combo = self._parts(container)
        assert float(spins[0].value()) == pytest.approx(695700, rel=1e-3)
        assert buttons[0].text() == "km"

    def test_unit_buttons_offer_their_family(self, qapp, settings) -> None:
        _node, _model, container = self._editor(qapp)
        _spins, _labels, buttons, _combo = self._parts(container)
        length = [(a.text(), a.isChecked()) for a in buttons[0].menu().actions()]
        assert length == [("R_sun", True), ("AU", False), ("km", False)]
        angle = [(a.text(), a.isChecked()) for a in buttons[1].menu().actions()]
        assert angle == [("deg", False), ("rad", True)]

    def test_picking_a_unit_overrides_only_that_component(self, qapp, settings) -> None:
        node, _model, container = self._editor(qapp)
        _spins, _labels, buttons, _combo = self._parts(container)
        buttons[1].menu().actions()[0].trigger()  # deg
        spins, _labels, buttons, _combo = self._parts(container)
        assert node.params["center"].display_units == (None, "deg", None)
        assert float(spins[1].value()) == pytest.approx(90.0, abs=1e-3)
        assert node.params["center"].value == pytest.approx((1.0, math.pi / 2, math.pi))
        assert [b.text() for b in buttons] == ["R_sun", "deg", "rad"]

    def test_frame_combo_items_read_cartesian_spherical_longitude_latitude(
        self, qapp, settings
    ) -> None:
        node, _model, container = self._editor(qapp, value=(2.0, math.pi / 2, 0.0))
        _spins, _labels, _buttons, combo = self._parts(container)
        assert [combo.itemText(i) for i in range(combo.count())] == [
            "Cartesian Coordinates",
            "Spherical Coordinates",
            "Longitude-Latitude",
        ]
        assert [combo.itemData(i) for i in range(combo.count())] == [
            "xyz",
            "rtp",
            "latlon",
        ]
        assert combo.currentData() == "rtp"

    def test_frame_combo_to_xyz_relabels_and_converts(self, qapp, settings) -> None:
        node, _model, container = self._editor(qapp, value=(2.0, math.pi / 2, 0.0))
        _spins, _labels, _buttons, combo = self._parts(container)
        combo.setCurrentIndex(combo.findData("xyz"))
        spins, labels, buttons, _combo = self._parts(container)
        assert node.params["center"].frame == "xyz"
        assert [lbl.text() for lbl in labels] == ["x", "y", "z"]
        assert [b.text() for b in buttons] == ["R_sun"] * 3
        assert [round(float(s.value()), 4) for s in spins] == [2.0, 0.0, 0.0]

    def test_frame_change_clears_overrides(self, qapp, settings) -> None:
        node, _model, container = self._editor(qapp)
        _spins, _labels, buttons, combo = self._parts(container)
        buttons[1].menu().actions()[0].trigger()
        assert node.params["center"].display_units is not None
        combo.setCurrentIndex(combo.findData("latlon"))
        assert node.params["center"].display_units is None

    def test_commit_in_xyz_writes_native_rtp(self, qapp, settings) -> None:
        node, _model, container = self._editor(qapp, value=(1.0, 1.0, 1.0))
        _spins, _labels, _buttons, combo = self._parts(container)
        combo.setCurrentIndex(combo.findData("xyz"))
        spins, *_ = self._parts(container)
        for spin, value in zip(spins, (2.0, 0.0, 0.0)):
            spin.setValue(value)
        assert node.params["center"].value == pytest.approx(
            (2.0, math.pi / 2, 0.0), abs=1e-9
        )

    def test_latlon_frame_labels_and_commit(self, qapp, settings) -> None:
        node, _model, container = self._editor(qapp, value=(1.0, math.pi / 2, math.pi))
        _spins, _labels, _buttons, combo = self._parts(container)
        combo.setCurrentIndex(combo.findData("latlon"))
        spins, labels, _buttons, _combo = self._parts(container)
        assert [lbl.text() for lbl in labels] == ["r", "lat", "lon"]
        assert [round(float(s.value()), 4) for s in spins] == [1.0, 0.0, 180.0]
        spins[1].setValue(45.0)
        assert node.params["center"].value[1] == pytest.approx(math.pi / 4)

    def test_xyz_partial_blank_fills_from_derived(self, qapp, settings) -> None:
        node, model, container = self._editor(qapp, value=(2.0, math.pi / 2, 0.0))
        node.params["center"].set_derived((2.0, math.pi / 2, 0.0))
        _spins, _labels, _buttons, combo = self._parts(container)
        combo.setCurrentIndex(combo.findData("xyz"))
        spins, *_ = self._parts(container)
        spins[0].set_optional_value(None)
        spins[1].setValue(1.0)
        # x blank -> filled from the derived x (2.0); y typed
        assert node.params["center"].value == pytest.approx(
            (math.hypot(2.0, 1.0), math.pi / 2, math.atan2(1.0, 2.0)), abs=1e-9
        )

    def test_external_set_frame_relabels_through_parameter_changed(
        self, qapp, settings
    ) -> None:
        from PySide6.QtWidgets import QLabel

        from _pva.views.panes import ParameterPane

        node, model = self._row()
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)
        model.set_frame("center", "xyz")
        texts = {lbl.text() for lbl in pane.findChildren(QLabel)}
        assert {"x", "y", "z"} <= texts

    def test_each_spin_has_layout_stretch_one(self, qapp, settings) -> None:
        _node, _model, container = self._editor(qapp)
        spins, labels, buttons, combo = self._parts(container)
        box = container.layout().itemAt(0).layout()
        for spin in spins:
            assert box.stretch(box.indexOf(spin)) == 1
        for widget in (*labels, *buttons):
            assert box.stretch(box.indexOf(widget)) == 0
        assert box.indexOf(combo) == -1  # the combo sits on the second line

    def test_framed_row_trailing_line_holds_combo_then_pick(
        self, qapp, settings
    ) -> None:
        from PySide6.QtWidgets import QComboBox, QPushButton, QWidget

        from _pva.base.nodes.shapes import SphereNode
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        node = SphereNode()
        model = ParameterSetModel(node.params)
        model.subscribe()
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)
        editor = next(
            w
            for w in pane.findChildren(QWidget)
            if getattr(w, "trailing_line", None) is not None
        )
        line = editor.trailing_line
        assert isinstance(line.itemAt(0).widget(), QComboBox)
        assert line.itemAt(1).spacerItem() is not None
        trailing_widgets = [line.itemAt(i).widget() for i in range(2, line.count())]
        assert any(
            isinstance(w, QPushButton) and w.toolTip() == "Pick from the 3-D view"
            for w in trailing_widgets
        )
        # the card's own line holds only the editor
        card_layout = editor.parentWidget().layout()
        card_lines = [
            card_layout.itemAt(k).layout()
            for k in range(card_layout.count())
            if card_layout.itemAt(k).layout() is not None
            and card_layout.itemAt(k).layout().indexOf(editor) >= 0
        ]
        assert len(card_lines) == 1
        assert card_lines[0].count() == 1

    def test_non_framed_rows_have_no_trailing_line(self, qapp, settings) -> None:
        from _pva.views.editors import make_editor

        _node, model, row = TestVectorEditor._row(qapp)
        container, _updater = make_editor(row, model, on_error=lambda *_args: None)
        assert getattr(container, "trailing_line", None) is None

    def test_non_framed_vector_rows_have_no_combo_or_unit_buttons(
        self, qapp, settings
    ) -> None:
        from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QToolButton

        from _pva.views.editors import make_editor

        _node, model, row = TestVectorEditor._row(qapp)
        container, _updater = make_editor(row, model, on_error=lambda *_args: None)
        assert container.findChildren(QComboBox) == []
        assert container.findChildren(QToolButton) == []
        box = container.layout()
        for spin in container.findChildren(QDoubleSpinBox):
            assert box.stretch(box.indexOf(spin)) == 1


class TestVectorEditor:
    """C2: the VECTOR editor -- one spin box per component, prefixed
    with its label and suffixed with its unit, committing the whole
    tuple; and it rides the "auto" caption machinery."""

    @staticmethod
    def _row(qapp, *, value=(1.0, math.pi / 2, math.pi)):
        from _pva.base.nodes.abc import FunctionNode, Kind
        from _pva.base.params import Parameter, ParameterSet, ParamKind
        from _pva.models.params import ParameterSetModel

        class _VectorStub(FunctionNode):
            __slots__ = ()

            def declare_params(self) -> ParameterSet:
                return ParameterSet(
                    (
                        Parameter(
                            "center",
                            ParamKind.VECTOR,
                            value,
                            length=3,
                            component_labels=("r", "θ", "φ"),
                            component_units=("R_sun", "rad", "rad"),
                        ),
                    )
                )

            def output_kind(self) -> Kind:
                return Kind("dataset")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        node = _VectorStub()
        model = ParameterSetModel(node.params)
        return node, model, model.row("center")

    def test_builds_n_spins_with_prefixes_and_suffixes(self, qapp, settings) -> None:
        from PySide6.QtWidgets import QDoubleSpinBox, QLabel

        from _pva.views.editors import make_editor

        _node, model, row = self._row(qapp)
        container, _updater = make_editor(row, model, on_error=lambda *_args: None)
        spins = container.findChildren(QDoubleSpinBox)
        labels = container.findChildren(QLabel)
        assert len(spins) == 3
        # Under the defaults (Angle unit deg, Length unit R_sun): r
        # stays R_sun (already preferred), theta/phi convert their
        # stored radians to degrees.
        assert [round(float(s.value()), 4) for s in spins] == [1.0, 90.0, 180.0]
        # Component labels ("r"/"θ"/"φ") precede each spin; units are
        # trailing muted QLabels, not spin-box suffixes -- Qt's own
        # line-edit validator re-inserts a suffix on every edit, which
        # would defeat the blank/placeholder state (a suffixed spin
        # can never show empty text).
        label_texts = [lbl.text() for lbl in labels]
        assert label_texts == ["r", "R_sun", "θ", "deg", "φ", "deg"]
        unit_labels = [lbl for lbl in labels if lbl.property("role") == "muted"]
        assert [lbl.text() for lbl in unit_labels] == ["R_sun", "deg", "deg"]
        for spin in spins:
            assert spin.suffix() == ""

    def test_units_angle_rad_shows_raw_radians(self, qapp, settings) -> None:
        from PySide6.QtWidgets import QDoubleSpinBox, QLabel

        from _pva.views.editors import make_editor

        settings.set("units.angle", "rad")
        _node, model, row = self._row(qapp)
        container, _updater = make_editor(row, model, on_error=lambda *_args: None)
        spins = container.findChildren(QDoubleSpinBox)
        unit_labels = [
            lbl
            for lbl in container.findChildren(QLabel)
            if lbl.property("role") == "muted"
        ]
        assert [round(float(s.value()), 4) for s in spins] == [
            1.0,
            round(math.pi / 2, 4),
            round(math.pi, 4),
        ]
        assert [lbl.text() for lbl in unit_labels] == ["R_sun", "rad", "rad"]

    def test_units_length_km_converts_r_component(self, qapp, settings) -> None:
        from PySide6.QtWidgets import QDoubleSpinBox, QLabel

        from _pva.views.editors import make_editor

        settings.set("units.length", "km")
        _node, model, row = self._row(qapp)
        container, _updater = make_editor(row, model, on_error=lambda *_args: None)
        spins = container.findChildren(QDoubleSpinBox)
        unit_labels = [
            lbl
            for lbl in container.findChildren(QLabel)
            if lbl.property("role") == "muted"
        ]
        assert round(float(spins[0].value())) == 695700
        assert unit_labels[0].text() == "km"

    def test_editing_one_spin_commits_the_whole_tuple(self, qapp, settings) -> None:
        from PySide6.QtWidgets import QDoubleSpinBox

        from _pva.views.editors import make_editor

        node, model, row = self._row(qapp)
        container, _updater = make_editor(row, model, on_error=lambda *_args: None)
        spins = container.findChildren(QDoubleSpinBox)
        spins[1].setValue(45.0)  # theta, shown in degrees under the defaults
        value = node.params["center"].value
        assert value[0] == pytest.approx(1.0)
        assert value[1] == pytest.approx(math.pi / 4)
        assert value[2] == pytest.approx(math.pi)

    def test_update_resyncs_all_spins(self, qapp, settings) -> None:
        from PySide6.QtWidgets import QDoubleSpinBox

        from _pva.views.editors import make_editor

        _node, model, row = self._row(qapp)
        container, updater = make_editor(row, model, on_error=lambda *_args: None)
        _node2, _model2, new_row = self._row(
            qapp, value=(4.0, math.pi / 3, math.pi / 6)
        )
        updater(new_row)
        spins = container.findChildren(QDoubleSpinBox)
        assert [round(float(s.value()), 4) for s in spins] == [4.0, 60.0, 30.0]

    def test_auto_caption_shown_for_blank_vector_with_derived(self, qapp) -> None:
        from PySide6.QtWidgets import QLabel

        from _pva.base.nodes.abc import FunctionNode, Kind
        from _pva.base.params import Parameter, ParameterSet, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        class _VectorStub(FunctionNode):
            __slots__ = ()

            def declare_params(self) -> ParameterSet:
                return ParameterSet(
                    (Parameter("center", ParamKind.VECTOR, None, length=3),)
                )

            def output_kind(self) -> Kind:
                return Kind("dataset")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        node = _VectorStub()
        node.params["center"].set_derived((1.0, 2.0, 3.0))
        model = ParameterSetModel(node.params)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)
        captions = [
            label
            for label in pane._content.findChildren(QLabel)
            if label.text() == "auto"
        ]
        assert captions


@pytest.mark.gui
class TestFixedUnitDisplay:
    """A fixed-unit FLOAT/RANGE row (no ``unit_choices`` combo)
    converts to the preferred display unit at the editor boundary and
    grows a muted unit label; a row carrying its own ``unit_choices``
    is untouched."""

    @staticmethod
    def _stub(qapp):
        from _pva.base.nodes.abc import FunctionNode, Kind
        from _pva.base.params import Parameter, ParameterSet, ParamKind
        from _pva.models.params import ParameterSetModel

        class _FixedUnitStub(FunctionNode):
            __slots__ = ()

            def declare_params(self) -> ParameterSet:
                return ParameterSet(
                    (
                        Parameter(
                            "radius", ParamKind.FLOAT, 2.0, minimum=1.0, unit="R_sun"
                        ),
                        Parameter(
                            "dt", ParamKind.FLOAT, 5.0, unit_choices=("deg", "rad")
                        ),
                        Parameter("span", ParamKind.RANGE, (10.0, 20.0), unit="deg"),
                    )
                )

            def output_kind(self) -> Kind:
                return Kind("dataset")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        node = _FixedUnitStub()
        model = ParameterSetModel(node.params)
        return node, model

    def test_fixed_unit_float_converts_and_shows_muted_label(
        self, qapp, settings
    ) -> None:
        import astropy.units as u
        from PySide6.QtWidgets import QLabel

        from _pva.views.panes import ParameterPane
        from _pva.views.spinboxes import OptionalDoubleSpinBox

        settings.set("units.length", "AU")
        node, model = self._stub(qapp)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)
        spins = pane._content.findChildren(OptionalDoubleSpinBox)
        radius_spin = spins[0]
        # The spin box rounds a set value to METRICS["float_decimals"]
        # (6), so the round trip below needs an absolute, not relative,
        # tolerance against the un-rounded astropy conversion.
        expected = (2.0 * u.Unit("R_sun")).to(u.Unit("AU")).value
        expected_min = (1.0 * u.Unit("R_sun")).to(u.Unit("AU")).value
        assert radius_spin.value() == pytest.approx(expected, abs=1e-6)
        assert radius_spin.minimum() == pytest.approx(expected_min, abs=1e-6)
        labels = [
            lbl
            for lbl in pane._content.findChildren(QLabel)
            if lbl.property("role") == "muted"
        ]
        assert any(lbl.text() == "AU" for lbl in labels)

        radius_spin.setValue(expected * 2)
        assert node.params["radius"].value == pytest.approx(4.0, abs=1e-4)

    def test_unit_choices_row_is_not_converted(self, qapp, settings) -> None:
        from PySide6.QtWidgets import QComboBox

        from _pva.views.panes import ParameterPane
        from _pva.views.spinboxes import OptionalDoubleSpinBox

        settings.set("units.angle", "rad")
        node, model = self._stub(qapp)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)
        spins = pane._content.findChildren(OptionalDoubleSpinBox)
        dt_spin = spins[1]
        assert dt_spin.value() == pytest.approx(5.0)
        combo = pane._content.findChildren(QComboBox)[0]
        assert combo.currentText() == "deg"

    def test_range_fixed_unit_converts_both_endpoints(self, qapp, settings) -> None:
        from PySide6.QtWidgets import QDoubleSpinBox

        from _pva.views.panes import ParameterPane

        settings.set("units.angle", "rad")
        node, model = self._stub(qapp)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)
        spins = pane._content.findChildren(QDoubleSpinBox)
        # Declaration order is radius (1 spin), dt (1), span (lo, hi).
        lo, hi = spins[-2], spins[-1]
        assert lo.optional_value() == pytest.approx(math.radians(10.0))
        assert hi.optional_value() == pytest.approx(math.radians(20.0))


@pytest.mark.gui
class TestDerivedTextEditors:
    """STR and CHOICE rows show their derived default as a placeholder
    with an "auto" caption and a reset button once typed."""

    @staticmethod
    def _pane(qapp, *, choices=("br", "bt"), labels=None):
        from _pva.base.nodes.abc import FunctionNode, Kind
        from _pva.base.params import Parameter, ParameterSet, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        class _Stub(FunctionNode):
            __slots__ = ()

            def declare_params(self) -> ParameterSet:
                return ParameterSet(
                    (
                        Parameter("text", ParamKind.STR, None, label="Text"),
                        Parameter(
                            "pick",
                            ParamKind.CHOICE,
                            None,
                            choices=list(choices),
                            choice_labels=labels,
                            label="Pick",
                        ),
                    )
                )

            def output_kind(self) -> Kind:
                return Kind("dataset")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        node = _Stub()
        node.params["text"].set_derived("MAS_b")
        node.params["pick"].set_derived(choices[0])
        model = ParameterSetModel(node.params)
        model.subscribe()  # updaters refresh via parameterChanged
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)
        return node, model, pane

    @staticmethod
    def _card(pane, label):
        from PySide6.QtWidgets import QLabel

        for card in pane._content.findChildren(QLabel):
            if card.text() == label and card.property("role") == "param_card_title":
                widget = card
                while widget is not None and widget.property("role") not in (
                    "param_card",
                    "param_port_card",
                ):
                    widget = widget.parentWidget()
                return widget
        raise AssertionError(label)

    @staticmethod
    def _caption(card):
        from PySide6.QtWidgets import QLabel

        return next(
            w for w in card.findChildren(QLabel) if w.property("role") == "derived"
        )

    @staticmethod
    def _reset(card):
        from PySide6.QtWidgets import QToolButton

        return next(
            b for b in card.findChildren(QToolButton) if b.toolTip() == "Reset to auto"
        )

    def test_str_blank_shows_placeholder_auto_caption_no_reset(self, qapp) -> None:
        from PySide6.QtWidgets import QLineEdit

        node, model, pane = self._pane(qapp)
        card = self._card(pane, "Text")
        assert card.findChild(QLineEdit).placeholderText() == "MAS_b"
        assert self._caption(card).text() == "auto"
        assert self._reset(card).isHidden()

    def test_str_typed_shows_reset_and_click_restores_placeholder(self, qapp) -> None:
        from PySide6.QtWidgets import QLineEdit

        node, model, pane = self._pane(qapp)
        card = self._card(pane, "Text")
        edit = card.findChild(QLineEdit)
        edit.setText("G")
        edit.editingFinished.emit()
        assert node.params["text"].value == "G"
        assert not self._reset(card).isHidden()
        assert edit.placeholderText() == ""
        self._reset(card).click()
        assert node.params["text"].value is None
        assert edit.text() == ""
        assert edit.placeholderText() == "MAS_b"

    def test_str_empty_string_counts_as_blank(self, qapp) -> None:
        node, model, pane = self._pane(qapp)
        card = self._card(pane, "Text")
        node.params["text"].set("")
        model.refresh_structure()
        assert self._reset(card).isHidden()

    def test_choice_blank_shows_placeholder_and_caption(self, qapp) -> None:
        from PySide6.QtWidgets import QComboBox

        node, model, pane = self._pane(qapp)
        card = self._card(pane, "Pick")
        combo = card.findChild(QComboBox)
        assert combo.currentIndex() == -1
        assert combo.placeholderText() == "br"
        assert self._caption(card).text() == "auto"

    def test_choice_select_clears_placeholder_and_reset_returns_blank(
        self, qapp
    ) -> None:
        from PySide6.QtWidgets import QComboBox

        node, model, pane = self._pane(qapp)
        card = self._card(pane, "Pick")
        combo = card.findChild(QComboBox)
        combo.setCurrentIndex(combo.findData("bt"))
        assert node.params["pick"].value == "bt"
        assert combo.placeholderText() == ""
        assert not self._reset(card).isHidden()
        model.reset_auto("pick")
        assert combo.currentIndex() == -1
        assert combo.placeholderText() == "br"

    def test_searchable_choice_placeholder_on_line_edit(self, qapp) -> None:
        from superqt import QSearchableComboBox

        choices = tuple(f"c{i}" for i in range(40))
        node, model, pane = self._pane(qapp, choices=choices)
        card = self._card(pane, "Pick")
        combo = card.findChild(QSearchableComboBox)
        assert combo.lineEdit().placeholderText() == "c0"

    def test_choice_labels_used_for_placeholder(self, qapp) -> None:
        from PySide6.QtWidgets import QComboBox

        node, model, pane = self._pane(qapp, labels={"br": "Radial B"})
        card = self._card(pane, "Pick")
        assert card.findChild(QComboBox).placeholderText() == "Radial B"


@pytest.mark.gui
class TestReaderSourcePane:
    """A Reader node's mutually exclusive ``source`` panes (replacing
    the removed Download BUTTON; folded from the removed File
    primitive into ``_FileSourceMixin``): the ``path`` row shows for
    ``source == "path"``; the Dataset/File picker pair
    (base/datafiles.py's catalog) shows for
    ``source == "psi-data-utils"`` instead -- never both
    (``_FileSourceMixin._file_source_visible``)."""

    def test_reader_pane_shows_path_or_picker_rows_by_source(self, qapp) -> None:
        from PySide6.QtWidgets import QComboBox

        from _pva.base import datafiles
        from _pva.base.nodes.readers import MASFileNode
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        datafiles.reset_catalog()
        try:
            # The File primitive is gone -- every Reader folds in the
            # same source/path/dataset/file surface (_FileSourceMixin)
            # plus its own target/variable/unit/mesh rows.
            node = MASFileNode()
            model = ParameterSetModel(node.params, node.visible_params)
            model.subscribe()
            pane = ParameterPane()
            pane.show_node(node.id, node.title, model)

            # Default source == "path": the path row is present, no
            # Dataset/File picker pair.
            assert [r.name for r in model.rows()] == [
                "source",
                "path",
                "target",
                "variable",
                "unit",
                "mesh",
            ]
            combos = pane._content.findChildren(QComboBox)
            assert len(combos) == 3  # Source, Target, Variable

            # Switching source rebuilds the form via structureChanged:
            # the picker pair replaces the path row.
            node.params.set("source", "psi-data-utils")
            assert [r.name for r in model.rows()] == [
                "source",
                "dataset",
                "file",
                "target",
                "variable",
                "unit",
                "mesh",
            ]
            combos = pane._content.findChildren(QComboBox)
            assert len(combos) == 5  # Source, Dataset, File, Target, Variable
        finally:
            datafiles.reset_catalog()

    def test_dataset_change_refills_file_combo(self, qapp, monkeypatch) -> None:
        """A ``dataset`` edit narrows ``file``'s choices from the
        node's own change hook (``readers.py``'s ``_narrow_files``,
        quiet setters) -- the model re-scans every row on any edit
        (``ParameterSetModel._emit_changed_rows``), not only the row
        directly edited, so the File combo refills immediately with no
        extra user action."""
        from PySide6.QtWidgets import QComboBox

        from _pva.base import datafiles
        from _pva.base.nodes.readers import MASFileNode
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        monkeypatch.setattr(
            datafiles,
            "registry_keys",
            lambda: ("run/cor/mhd/br002.h5", "run/cor/mhd/bp002.h5"),
        )
        datafiles.reset_catalog()
        try:
            node = MASFileNode()
            node.params.set("source", "psi-data-utils")
            model = ParameterSetModel(node.params, node.visible_params)
            model.subscribe()
            pane = ParameterPane()
            pane.show_node(node.id, node.title, model)
            assert [r.name for r in model.rows()][:3] == ["source", "dataset", "file"]
            assert "file" in pane._updaters

            model.set_value("dataset", "MAS corona")

            assert list(node.params["file"].choices) == ["br002", "bp002"]
            combos = pane._content.findChildren(QComboBox)
            file_combo = combos[2]  # Source, Dataset, File, Target, Variable
            assert [file_combo.itemText(i) for i in range(file_combo.count())] == [
                "br002",
                "bp002",
            ]
            assert file_combo.currentText() == "br002"
        finally:
            datafiles.reset_catalog()


@pytest.mark.gui
class TestParameterPaneRangeLock:
    @staticmethod
    def _stub_node(param):
        from _pva.base.nodes.abc import FunctionNode, Kind

        class _Stub(FunctionNode):
            __slots__ = ()

            def declare_params(self):
                from _pva.base.params import ParameterSet

                return ParameterSet((param,))

            def output_kind(self) -> Kind:
                return Kind("dataset")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        return _Stub()

    def test_intrange_editor_still_commits_ints(self, qapp) -> None:
        from PySide6.QtWidgets import QSpinBox

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.editors import make_editor

        node = self._stub_node(Parameter("w", ParamKind.INTRANGE, (0, 10)))
        model = ParameterSetModel(node.params)
        row = model.row("w")
        container, _updater = make_editor(row, model, on_error=lambda *_args: None)
        spins = container.findChildren(QSpinBox)
        assert len(spins) == 2
        spins[0].setValue(3)
        value = node.params["w"].value
        assert value == (3, 10)
        assert type(value[0]) is int and type(value[1]) is int

    def test_lock_toggle_disables_hi(self, qapp) -> None:
        from PySide6.QtWidgets import QDoubleSpinBox, QToolButton

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        node = self._stub_node(
            Parameter("w", ParamKind.RANGE, (0.0, 10.0), maximum=100.0)
        )
        model = ParameterSetModel(node.params)
        model.subscribe()  # the lock's own updater refreshes via parameterChanged
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)
        lock_button = next(
            b for b in pane._content.findChildren(QToolButton) if b.isCheckable()
        )
        hi = pane._content.findChildren(QDoubleSpinBox)[1]
        assert hi.isEnabled()
        lock_button.setChecked(True)
        assert node.params["w"].lock is True
        assert not hi.isEnabled()

    def test_auto_caption_shown_for_blank_with_derived(self, qapp) -> None:
        from PySide6.QtWidgets import QLabel

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        node = self._stub_node(Parameter("value", ParamKind.FLOAT))
        node.params["value"].set_derived(3.5)
        model = ParameterSetModel(node.params)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)
        captions = [
            label
            for label in pane._content.findChildren(QLabel)
            if label.text() == "auto"
        ]
        assert captions

    def test_strlist_editor_derived_shows_auto_caption_and_hides_reset(
        self, qapp
    ) -> None:
        from PySide6.QtWidgets import QLabel, QToolButton

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        node = self._stub_node(Parameter("names", ParamKind.STRLIST, ()))
        node.params["names"].set_derived(("br", "bt", "bp"))
        model = ParameterSetModel(node.params)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)

        auto_labels = [
            label
            for label in pane._content.findChildren(QLabel)
            if label.text() == "auto"
        ]
        reset_buttons = [
            b
            for b in pane._content.findChildren(QToolButton)
            if b.toolTip() == "Reset to auto"
        ]
        assert auto_labels and not auto_labels[0].isHidden()
        assert reset_buttons and reset_buttons[0].isHidden()

    def test_strlist_editor_reset_restores_the_derived_list(self, qapp) -> None:
        from PySide6.QtWidgets import QLabel, QListWidget, QToolButton

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        node = self._stub_node(Parameter("names", ParamKind.STRLIST, ("br", "xt", "bp")))
        node.params["names"].set_derived(("br", "bt", "bp"))
        model = ParameterSetModel(node.params)
        model.subscribe()  # updaters refresh via parameterChanged, like the BOOL test
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)

        # The caption label starts as "" (a non-blank explicit value),
        # not "auto" -- find it by its "derived" role instead of by
        # text, unlike the blank-at-start test above.
        auto_labels = [
            label
            for label in pane._content.findChildren(QLabel)
            if label.property("role") == "derived"
        ]
        reset_buttons = [
            b
            for b in pane._content.findChildren(QToolButton)
            if b.toolTip() == "Reset to auto"
        ]
        listw = pane._content.findChild(QListWidget)
        assert auto_labels and auto_labels[0].isHidden()
        assert reset_buttons and not reset_buttons[0].isHidden()
        assert [listw.item(i).text() for i in range(listw.count())] == [
            "br",
            "xt",
            "bp",
        ]

        reset_buttons[0].click()
        assert node.params["names"].value is None
        assert not auto_labels[0].isHidden()
        assert reset_buttons[0].isHidden()
        assert [listw.item(i).text() for i in range(listw.count())] == [
            "br",
            "bt",
            "bp",
        ]

    def test_bool_editor_derived_shows_checked_and_auto_caption(self, qapp) -> None:
        # A derived-True BOOL row (e.g. Plot's
        # `fieldlines` checkbox) must not render unchecked just because
        # the value itself is blank -- the checkbox shows the derived
        # state, with the same "auto" caption / reset-to-auto affordance
        # every other derived kind already gets (_AUTO_CAPTION_KINDS).
        from PySide6.QtWidgets import QLabel, QToolButton
        from superqt import QToggleSwitch

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        node = self._stub_node(Parameter("flag", ParamKind.BOOL))
        node.params["flag"].set_derived(True)
        model = ParameterSetModel(node.params)
        model.subscribe()  # updaters refresh via parameterChanged, like the lock test
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)

        check = pane._content.findChildren(QToggleSwitch)[0]
        auto_labels = [
            label
            for label in pane._content.findChildren(QLabel)
            if label.text() == "auto"
        ]
        reset_buttons = [
            b for b in pane._content.findChildren(QToolButton) if not b.isCheckable()
        ]
        assert check.isChecked() is True
        assert auto_labels and not auto_labels[0].isHidden()
        assert reset_buttons and reset_buttons[0].isHidden()

        check.setChecked(False)
        assert node.params["flag"].value is False
        assert not reset_buttons[0].isHidden()
        assert auto_labels[0].isHidden()

        model.reset_auto("flag")
        assert node.params["flag"].value is None
        assert check.isChecked() is True
        assert reset_buttons[0].isHidden()
        assert not auto_labels[0].isHidden()

    def test_reset_button_uses_style_icon_glyph(self, qapp) -> None:
        from PySide6.QtWidgets import QToolButton

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views import style
        from _pva.views.panes import ParameterPane

        node = self._stub_node(Parameter("value", ParamKind.FLOAT, 2.0))
        node.params["value"].set_derived(3.5)  # explicit + derived: reset shows
        model = ParameterSetModel(node.params)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)
        buttons = [
            b for b in pane._content.findChildren(QToolButton) if not b.isCheckable()
        ]
        assert buttons
        assert all(b.text() == style.icon_glyph("reset") for b in buttons)


@pytest.mark.gui
class TestParameterPaneWired:
    """SCHEMA § parameter ports (captions -- "port"/"linked" read off
    ``PortGroup.connected``/``exposed`` instead of
    ``ParamRow.wired``): a connected row's
    editor is disabled with a "linked" caption, and the reset-to-auto
    button hides even though the row is non-blank and carries a
    derived default."""

    def test_connected_row_shows_linked_caption_disables_editor_hides_reset(
        self, qapp
    ) -> None:
        from PySide6.QtWidgets import QLabel, QToolButton

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        node = TestParameterPaneRangeLock._stub_node(
            Parameter("value", ParamKind.FLOAT, 2.0)
        )
        node.params["value"].set_derived(3.5)  # would show "auto"/reset if unlinked
        node.expose_port("value")  # the auto-generated drive port
        node.params["value"].set_wired(9.0)
        # A real drive port disables its param via the Graph's generic
        # shadow mechanism (Port.shadows) -- simulated directly here
        # since this test builds no graph/port at all.
        node.params.disable(["value"])
        model = ParameterSetModel(node.params, node.visible_params, node.port_groups)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)

        linked_labels = [
            label
            for label in pane._content.findChildren(QLabel)
            if label.text() == "linked"
        ]
        assert linked_labels and not linked_labels[0].isHidden()

        reset_buttons = [
            b
            for b in pane._content.findChildren(QToolButton)
            if b.toolTip() == "Reset to auto"
        ]
        assert reset_buttons and reset_buttons[0].isHidden()

        # The editor itself is disabled (port-shadowed while connected,
        # SCHEMA's generic shadow mechanism) -- checked via the row's
        # own enabled flag, which the editor's setEnabled call mirrors.
        assert model.row("value").enabled is False

    def test_connected_row_refreshes_via_refresh_wired(self, qapp) -> None:
        from PySide6.QtWidgets import QLabel

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        node = TestParameterPaneRangeLock._stub_node(
            Parameter("value", ParamKind.FLOAT, 2.0)
        )
        node.expose_port("value")
        node.params["value"].set_wired(9.0)
        node.params.disable(["value"])
        model = ParameterSetModel(node.params, node.visible_params, node.port_groups)
        model.subscribe()
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)

        node.params["value"].set_wired(11.0)  # simulate a completed pass, no notify
        model.refresh_wired()

        linked_labels = [
            label
            for label in pane._content.findChildren(QLabel)
            if label.text() == "linked"
        ]
        assert linked_labels and not linked_labels[0].isHidden()


class TestParameterPanePortCaptions:
    """SCHEMA § parameter ports, "port"/"linked" captions:
    the card border, header caption, and caption-label text a catalog
    port's row/group card carries through its unexposed -> exposed ->
    connected lifecycle."""

    @staticmethod
    def _card_for_toggle(pane, port_name):
        """The ``_ParamCard`` hosting the ⊕/⊖ button for ``port_name``
        -- walks up from the button to the nearest ``param_card``/
        ``param_port_card``-roled ancestor."""
        from PySide6.QtWidgets import QToolButton

        for button in pane._content.findChildren(QToolButton):
            if f"'{port_name}'" in button.toolTip():
                widget = button
                while widget is not None and widget.property("role") not in (
                    "param_card",
                    "param_port_card",
                ):
                    widget = widget.parentWidget()
                return widget
        raise AssertionError(f"no toggle button found for port {port_name!r}")

    @staticmethod
    def _caption_label(card):
        from PySide6.QtWidgets import QLabel

        return next(
            label
            for label in card.findChildren(QLabel)
            if label.property("role") == "derived"
        )

    def test_single_param_port_exposed_unconnected(self, qapp) -> None:
        from _pva.base.nodes.shapes import SphereNode
        from _pva.models.params import ParameterSetModel
        from _pva.views import style
        from _pva.views.panes import ParameterPane

        node = SphereNode()
        node.expose_port("radius")
        model = ParameterSetModel(node.params, node.visible_params, node.port_groups)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)

        card = self._card_for_toggle(pane, "radius")
        assert card.property("role") == "param_port_card"
        caption = self._caption_label(card)
        assert caption.text() == "port"
        assert not caption.isHidden()
        from PySide6.QtWidgets import QToolButton

        button = next(
            b
            for b in pane._content.findChildren(QToolButton)
            if "'radius'" in b.toolTip()
        )
        assert button.text() == style.icon_glyph("unexpose")

    def test_single_param_port_unexposed(self, qapp) -> None:
        from _pva.base.nodes.shapes import SphereNode
        from _pva.models.params import ParameterSetModel
        from _pva.views import style
        from _pva.views.panes import ParameterPane

        node = SphereNode()
        model = ParameterSetModel(node.params, node.visible_params, node.port_groups)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)

        card = self._card_for_toggle(pane, "radius")
        assert card.property("role") == "param_card"
        caption = self._caption_label(card)
        assert caption.text() == ""
        assert caption.isHidden()
        from PySide6.QtWidgets import QToolButton

        button = next(
            b
            for b in pane._content.findChildren(QToolButton)
            if "'radius'" in b.toolTip()
        )
        assert button.text() == style.icon_glyph("expose")

    def test_single_param_port_connected_disables_editor_before_evaluation(
        self, qapp
    ) -> None:
        from _pva.base import Graph
        from _pva.base.nodes.primitives import NumberNode
        from _pva.base.nodes.shapes import SphereNode
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        graph = Graph()
        num = NumberNode()
        sphere = SphereNode()
        graph.add_node(num)
        graph.add_node(sphere)
        graph.expose_port(sphere.id, "radius")
        graph.connect(num.id, sphere.id, "radius")

        model = ParameterSetModel(
            sphere.params, sphere.visible_params, sphere.port_groups
        )
        pane = ParameterPane()
        pane.show_node(sphere.id, sphere.title, model)

        card = self._card_for_toggle(pane, "radius")
        assert card.property("role") == "param_port_card"
        caption = self._caption_label(card)
        assert caption.text() == "linked"
        assert not caption.isHidden()
        # No evaluation pass has run -- the caption/disabled state come
        # straight off the edge, not off a supplied wired value.
        assert model.row("radius").enabled is False

    def test_single_param_port_connected_hides_reset_before_evaluation(
        self, qapp
    ) -> None:
        """The "↺" reset button must hide on
        ANY linked row, not only once ``ParamRow.wired`` flips True
        after a completed evaluation pass -- ``PortGroup.connected``
        suppresses it immediately on connect, and it reappears once the
        port is disconnected again."""
        from PySide6.QtWidgets import QToolButton

        from _pva.base import Graph
        from _pva.base.nodes.primitives import NumberNode
        from _pva.base.nodes.shapes import SphereNode
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        graph = Graph()
        num = NumberNode()
        sphere = SphereNode()
        graph.add_node(num)
        graph.add_node(sphere)
        sphere.params["radius"].set_derived(9.0)  # would show the reset if unlinked
        graph.expose_port(sphere.id, "radius")
        graph.connect(num.id, sphere.id, "radius")

        model = ParameterSetModel(
            sphere.params, sphere.visible_params, sphere.port_groups
        )
        pane = ParameterPane()
        pane.show_node(sphere.id, sphere.title, model)

        card = self._card_for_toggle(pane, "radius")
        reset_button = next(
            b for b in card.findChildren(QToolButton) if b.toolTip() == "Reset to auto"
        )
        assert reset_button.isHidden()

        graph.disconnect(sphere.id, "radius")
        model = ParameterSetModel(
            sphere.params, sphere.visible_params, sphere.port_groups
        )
        pane.show_node(sphere.id, sphere.title, model)

        card = self._card_for_toggle(pane, "radius")
        reset_button = next(
            b for b in card.findChildren(QToolButton) if b.toolTip() == "Reset to auto"
        )
        assert not reset_button.isHidden()

    def test_multi_param_group_card_caption_follows_exposure_and_connection(
        self, qapp
    ) -> None:
        from PySide6.QtWidgets import QLabel

        from _pva.base import Graph
        from _pva.base.nodes.materializers import TraceDomainNode
        from _pva.base.nodes.primitives import LinspaceNode
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        graph = Graph()
        src = LinspaceNode()
        trace = TraceDomainNode()
        graph.add_node(src)
        graph.add_node(trace)

        def render():
            model = ParameterSetModel(
                trace.params, trace.visible_params, trace.port_groups
            )
            pane = ParameterPane()
            pane.show_node(trace.id, trace.title, model)
            title = next(
                label
                for label in pane._content.findChildren(QLabel)
                if label.property("role") == "param_card_title"
                and label.text().startswith("Launch points (")
            )
            card = title.parentWidget()
            header = card.body.itemAt(0).layout()
            caption = header.itemAt(1).widget()
            return card, caption

        card, caption = render()
        assert card.property("role") == "param_card"
        assert caption.text() == ""
        assert caption.isHidden()

        graph.expose_port(trace.id, "lps")
        card, caption = render()
        assert card.property("role") == "param_port_card"
        assert caption.text() == "port"
        assert not caption.isHidden()

        graph.connect(src.id, trace.id, "lps")
        card, caption = render()
        assert card.property("role") == "param_port_card"
        assert caption.text() == "linked"
        assert not caption.isHidden()


@pytest.mark.gui
class TestParameterPanePortToggle:
    """SCHEMA § parameter ports: the ⊕/⊖ catalog-port affordance -- one
    QToolButton per catalog port, single-param groups inline on the
    row, multi-param groups on a card header."""

    @staticmethod
    def _toggle_buttons(pane):
        from PySide6.QtWidgets import QToolButton

        return [
            b
            for b in pane._content.findChildren(QToolButton)
            if b.toolTip().startswith(("Add input port", "Remove input port"))
        ]

    def test_sphere_radius_and_theta_resolution_get_a_toggle(self, qapp) -> None:
        from _pva.base.nodes.shapes import SphereNode
        from _pva.models.params import ParameterSetModel
        from _pva.views import style
        from _pva.views.panes import ParameterPane

        node = SphereNode()
        model = ParameterSetModel(node.params, node.visible_params, node.port_groups)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)

        buttons = self._toggle_buttons(pane)
        tooltips = {b.toolTip() for b in buttons}
        assert any(t.startswith("Add input port 'radius'") for t in tooltips)
        assert any(t.startswith("Add input port 'theta_resolution'") for t in tooltips)
        assert all(b.text() == style.icon_glyph("expose") for b in buttons)

    def test_no_toggle_beside_a_str_row(self, qapp) -> None:
        from _pva.base.nodes.abc import FunctionNode, Kind
        from _pva.base.params import Parameter, ParameterSet, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        class _StrStub(FunctionNode):
            def declare_params(self) -> ParameterSet:
                return ParameterSet([Parameter("label", ParamKind.STR, "")])

            def output_kind(self) -> Kind:
                return Kind("dataset")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        node = _StrStub()
        model = ParameterSetModel(node.params, node.visible_params, node.port_groups)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)

        assert self._toggle_buttons(pane) == []

    def test_no_toggle_beside_a_direction_twin_row(self, qapp) -> None:
        from _pva.base.nodes.shapes import PlaneNode
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        node = PlaneNode()
        model = ParameterSetModel(node.params, node.visible_params, node.port_groups)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)

        tooltips = {b.toolTip() for b in self._toggle_buttons(pane)}
        assert not any("direction" in t or "normal" in t for t in tooltips)

    def test_trace_forward_backward_renders_one_group_card_with_one_toggle(
        self, qapp
    ) -> None:
        from PySide6.QtWidgets import QLabel

        from _pva.base.nodes.materializers import TraceDomainNode
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        node = TraceDomainNode()
        model = ParameterSetModel(node.params, node.visible_params, node.port_groups)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)

        lps_buttons = [
            b for b in self._toggle_buttons(pane) if "'lps'" in b.toolTip()
        ]
        assert len(lps_buttons) == 1  # ONE card, ONE button -- not one per param
        assert "n" in pane._updaters and "r" in pane._updaters  # both editors present

        seen: list[tuple[int, str]] = []
        pane.portToggleRequested.connect(lambda nid, port: seen.append((nid, port)))
        lps_buttons[0].click()
        assert seen == [(node.id, "lps")]

        card_titles = {
            label.text()
            for label in pane._content.findChildren(QLabel)
            if label.property("role") == "param_card_title"
        }
        assert any(t.startswith("Launch points (") for t in card_titles)

    @staticmethod
    def _plot_pane(pin: bool = False):
        from _pva.base.nodes.leaves import PlotNode
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        node = PlotNode()
        if pin:
            node.expose_port("colors")
        model = ParameterSetModel(
            node.params,
            node.visible_params,
            node.port_groups,
            quiet_port_groups=node.quiet_port_groups,
        )
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)
        return node, model, pane

    def test_optional_ports_section_lists_one_card_per_quiet_port(self, qapp) -> None:
        from PySide6.QtWidgets import QLabel

        _node, _model, pane = self._plot_pane()
        texts = [label.text() for label in pane._content.findChildren(QLabel)]
        assert "Optional ports" in texts
        assert "Colors" in texts  # zero rows: the title carries no "(...)"
        buttons = [
            b for b in self._quiet_buttons(pane) if "'colors'" in b.toolTip()
        ]
        assert len(buttons) == 1

    def test_quiet_toggle_tooltip_and_signal(self, qapp) -> None:
        from _pva.views import style

        node, _model, pane = self._plot_pane()
        (button,) = [b for b in self._quiet_buttons(pane) if "'colors'" in b.toolTip()]
        assert button.text() == style.icon_glyph("expose")
        assert button.toolTip().startswith("Show input port 'colors': ")
        assert "RGB" in button.toolTip()  # the port doc follows
        seen: list[tuple[int, str]] = []
        pane.portToggleRequested.connect(lambda nid, port: seen.append((nid, port)))
        button.click()
        assert seen == [(node.id, "colors")]

    def test_pinned_quiet_port_reads_unpin(self, qapp) -> None:
        from _pva.views import style

        _node, _model, pane = self._plot_pane(pin=True)
        (button,) = [b for b in self._quiet_buttons(pane) if "'colors'" in b.toolTip()]
        assert button.text() == style.icon_glyph("unexpose")
        assert button.toolTip().startswith("Hide input port 'colors'")

    def test_node_without_quiet_ports_has_no_section(self, qapp) -> None:
        from PySide6.QtWidgets import QLabel

        from _pva.base.nodes.shapes import SphereNode
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        node = SphereNode()
        model = ParameterSetModel(
            node.params,
            node.visible_params,
            node.port_groups,
            quiet_port_groups=node.quiet_port_groups,
        )
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)
        texts = [label.text() for label in pane._content.findChildren(QLabel)]
        assert "Optional ports" not in texts

    def test_pinning_restructures_the_model(self, qapp) -> None:
        node, model, _pane = self._plot_pane()
        seen: list[int] = []
        model.structureChanged.connect(lambda: seen.append(1))
        node.expose_port("colors")
        model.refresh_structure()
        assert len(seen) == 1

    @staticmethod
    def _quiet_buttons(pane):
        from PySide6.QtWidgets import QToolButton

        return [
            b
            for b in pane._content.findChildren(QToolButton)
            if b.toolTip().startswith(("Show input port", "Hide input port"))
        ]

    def test_button_reads_unexpose_once_added(self, qapp) -> None:
        from _pva.base.nodes.shapes import SphereNode
        from _pva.models.params import ParameterSetModel
        from _pva.views import style
        from _pva.views.panes import ParameterPane

        node = SphereNode()
        node.expose_port("radius")
        model = ParameterSetModel(node.params, node.visible_params, node.port_groups)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)

        radius_buttons = [
            b for b in self._toggle_buttons(pane) if "'radius'" in b.toolTip()
        ]
        assert len(radius_buttons) == 1
        assert radius_buttons[0].text() == style.icon_glyph("unexpose")
        assert radius_buttons[0].toolTip().startswith("Remove input port 'radius'")

    def test_set_scale_connected_renders_header_and_unexpose_with_zero_rows(
        self, qapp
    ) -> None:
        from _pva.base.nodes.functions.dataset_edit import SetScaleNode
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        node = SetScaleNode()
        node.expose_port("scale")
        node.on_input_kinds("scale", ())  # simulate a live connection
        model = ParameterSetModel(node.params, node.visible_params, node.port_groups)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)

        scale_buttons = [
            b for b in self._toggle_buttons(pane) if "'scale'" in b.toolTip()
        ]
        assert len(scale_buttons) == 1  # the header's button survives
        assert "value" not in pane._updaters  # the shadowed row is hidden

    def test_mode_hidden_unexposed_params_render_no_card(self, qapp) -> None:
        """A catalog group whose every param is
        hidden by relevance (Read's value windows under ``method =
        index``) and whose port is NOT added renders nothing -- no
        empty header-only card, no ⊕."""
        from PySide6.QtWidgets import QWidget

        from _pva.base.nodes.materializers import ReadNode
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        node = ReadNode()
        node.params.set("method", "index")
        model = ParameterSetModel(node.params, node.visible_params, node.port_groups)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)

        ports = {b.toolTip().split("'")[1] for b in self._toggle_buttons(pane)}
        assert {"r_index", "t_index", "p_index"} <= ports
        assert ports.isdisjoint({"r", "t", "p"})
        cards = [
            w
            for w in pane._content.findChildren(QWidget)
            if w.property("role") == "param_port_card"
        ]
        assert cards == []

        # The added-but-hidden case keeps its header + ⊖ (Set Scale test above).
        node.expose_port("r")
        model = ParameterSetModel(node.params, node.visible_params, node.port_groups)
        pane.show_node(node.id, node.title, model)
        ports = {b.toolTip().split("'")[1] for b in self._toggle_buttons(pane)}
        assert "r" in ports


@pytest.mark.gui
class TestParameterPaneEditEnded:
    """``ParameterPane.editEnded`` fires the
    row's parameter name from a plain scalar editor's own
    ``editingFinished`` and from a RANGE editor's ``lo``/``hi`` spins
    alike (children of the row's container widget)."""

    @staticmethod
    def _stub_node(*params):
        from _pva.base.nodes.abc import FunctionNode, Kind
        from _pva.base.params import ParameterSet

        class _Stub(FunctionNode):
            __slots__ = ()

            def declare_params(self) -> ParameterSet:
                return ParameterSet(params)

            def output_kind(self) -> Kind:
                return Kind("dataset")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        return _Stub()

    def test_scalar_editor_editing_finished_emits_the_name(self, qapp) -> None:
        from PySide6.QtWidgets import QAbstractSpinBox

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        node = self._stub_node(Parameter("value", ParamKind.FLOAT, 1.0))
        model = ParameterSetModel(node.params)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)
        ended: list[str] = []
        pane.editEnded.connect(ended.append)
        spin = pane._content.findChildren(QAbstractSpinBox)[0]
        spin.editingFinished.emit()
        assert ended == ["value"]

    def test_range_editor_lo_and_hi_both_emit_the_name(self, qapp) -> None:
        from PySide6.QtWidgets import QDoubleSpinBox

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        node = self._stub_node(Parameter("w", ParamKind.RANGE, (0.0, 10.0)))
        model = ParameterSetModel(node.params)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)
        ended: list[str] = []
        pane.editEnded.connect(ended.append)
        lo, hi = pane._content.findChildren(QDoubleSpinBox)
        lo.editingFinished.emit()
        hi.editingFinished.emit()
        assert ended == ["w", "w"]

    def test_a_spin_boxs_internal_line_edit_is_not_separately_wired(
        self, qapp
    ) -> None:
        """A spin box's own internal
        ``QLineEdit`` must not be *also* connected -- a real commit
        (Enter / focus-out) fires both the spin box's own
        ``editingFinished`` and (Qt's own forwarding) its internal line
        edit's, which would otherwise double ``editEnded`` per commit."""
        from PySide6.QtWidgets import QAbstractSpinBox

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        node = self._stub_node(Parameter("value", ParamKind.FLOAT, 1.0))
        model = ParameterSetModel(node.params)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)
        ended: list[str] = []
        pane.editEnded.connect(ended.append)
        spin = pane._content.findChildren(QAbstractSpinBox)[0]

        spin.lineEdit().editingFinished.emit()  # the internal line edit alone
        assert ended == []  # not wired

        spin.editingFinished.emit()  # the spin box's own signal
        assert ended == ["value"]  # fires exactly once


@pytest.mark.gui
class TestSymmetricRangeEditor:
    """The range editor's "symmetric about zero" toggle
    (SCHEMA, symmetric ranges) -- mirrors ``TestParameterPaneRangeLock``
    for the lock toggle."""

    def test_symmetric_toggle_disables_hi(self, qapp) -> None:
        from PySide6.QtWidgets import QDoubleSpinBox, QToolButton

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane
        from _pva.views.style import icon_glyph

        node = TestParameterPaneRangeLock._stub_node(
            Parameter("w", ParamKind.RANGE, (0.0, 10.0), maximum=100.0)
        )
        model = ParameterSetModel(node.params)
        model.subscribe()  # the toggle's own updater refreshes via parameterChanged
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)
        sym_button = next(
            b
            for b in pane._content.findChildren(QToolButton)
            if b.isCheckable() and b.text() == icon_glyph("symmetric")
        )
        hi = pane._content.findChildren(QDoubleSpinBox)[1]
        assert hi.isEnabled()
        sym_button.setChecked(True)
        assert node.params["w"].symmetric is True
        assert not hi.isEnabled()

    def test_lo_edit_with_hi_blank_commits_the_mirrored_pair(self, qapp) -> None:
        from PySide6.QtWidgets import QDoubleSpinBox

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.editors import make_editor

        node = TestParameterPaneRangeLock._stub_node(
            Parameter("w", ParamKind.RANGE, (1.0, 5.0), maximum=100.0, symmetric=True)
        )
        model = ParameterSetModel(node.params)
        row = model.row("w")
        container, _updater = make_editor(row, model, on_error=lambda *_args: None)
        lo, hi = container.findChildren(QDoubleSpinBox)
        hi.set_optional_value(None)
        lo.set_optional_value(3.0)
        lo.edited.emit(3.0)
        assert node.params["w"].value == (-3.0, 3.0)

    def test_button_hidden_for_intrange_with_minimum_zero(self, qapp) -> None:
        from PySide6.QtWidgets import QToolButton

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.editors import make_editor
        from _pva.views.style import icon_glyph

        node = TestParameterPaneRangeLock._stub_node(
            Parameter("w", ParamKind.INTRANGE, (0, 10), minimum=0)
        )
        model = ParameterSetModel(node.params)
        row = model.row("w")
        container, _updater = make_editor(row, model, on_error=lambda *_args: None)
        sym_button = next(
            b
            for b in container.findChildren(QToolButton)
            if b.text() == icon_glyph("symmetric")
        )
        assert sym_button.isHidden() is True

    def test_button_shown_when_negatives_are_legal(self, qapp) -> None:
        from PySide6.QtWidgets import QToolButton

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.editors import make_editor
        from _pva.views.style import icon_glyph

        node = TestParameterPaneRangeLock._stub_node(
            Parameter("w", ParamKind.RANGE, (0.0, 10.0))
        )
        model = ParameterSetModel(node.params)
        row = model.row("w")
        container, _updater = make_editor(row, model, on_error=lambda *_args: None)
        sym_button = next(
            b
            for b in container.findChildren(QToolButton)
            if b.text() == icon_glyph("symmetric")
        )
        assert sym_button.isHidden() is False

    def test_symmetric_button_has_the_glyph_role(self, qapp) -> None:
        from PySide6.QtWidgets import QToolButton

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane
        from _pva.views.style import icon_glyph

        node = TestParameterPaneRangeLock._stub_node(
            Parameter("w", ParamKind.RANGE, (0.0, 10.0))
        )
        model = ParameterSetModel(node.params)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)
        sym_buttons = [
            b
            for b in pane._content.findChildren(QToolButton)
            if b.text() == icon_glyph("symmetric")
        ]
        assert sym_buttons
        assert all(b.property("role") == "glyph" for b in sym_buttons)

    def test_checking_symmetric_unchecks_lock_in_the_ui(self, qapp) -> None:
        from PySide6.QtWidgets import QToolButton

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane
        from _pva.views.style import icon_glyph

        node = TestParameterPaneRangeLock._stub_node(
            Parameter("w", ParamKind.RANGE, (0.0, 10.0), lock=True)
        )
        model = ParameterSetModel(node.params)
        model.subscribe()
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)
        buttons = [
            b for b in pane._content.findChildren(QToolButton) if b.isCheckable()
        ]
        lock_button = next(b for b in buttons if b.text() == icon_glyph("lock"))
        sym_button = next(b for b in buttons if b.text() == icon_glyph("symmetric"))
        assert lock_button.isChecked() is True
        sym_button.setChecked(True)
        assert node.params["w"].symmetric is True
        assert node.params["w"].lock is False
        assert lock_button.isChecked() is False


@pytest.mark.gui
class TestOptionalScalarEditorBlankSemantics:
    """The optional-spin FLOAT/RANGE/VECTOR editors: empty text for a
    blank value (never a misleading 0), a derived default as gray
    placeholder text, and the RANGE/VECTOR partial-blank rules."""

    @staticmethod
    def _stub_node(*params):
        from _pva.base.nodes.abc import FunctionNode, Kind
        from _pva.base.params import ParameterSet

        class _Stub(FunctionNode):
            __slots__ = ()

            def declare_params(self) -> ParameterSet:
                return ParameterSet(params)

            def output_kind(self) -> Kind:
                return Kind("dataset")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        return _Stub()

    def test_float_editor_blank_shows_empty_not_zero(self, qapp) -> None:
        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.editors import make_editor

        node = self._stub_node(Parameter("x", ParamKind.FLOAT))
        model = ParameterSetModel(node.params)
        row = model.row("x")
        spin, _updater = make_editor(row, model, on_error=lambda *_args: None)
        assert spin.lineEdit().text() == ""
        assert spin.optional_value() is None

    def test_float_editor_clear_commits_none(self, qapp) -> None:
        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.editors import make_editor

        node = self._stub_node(Parameter("x", ParamKind.FLOAT, 2.0))
        model = ParameterSetModel(node.params)
        row = model.row("x")
        spin, _updater = make_editor(row, model, on_error=lambda *_args: None)
        spin.lineEdit().selectAll()
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        QTest.keyClick(spin.lineEdit(), Qt.Key.Key_Backspace)
        QTest.keyClick(spin, Qt.Key.Key_Return)
        assert node.params["x"].value is None

    def test_float_editor_derived_shows_as_placeholder_and_auto_caption(
        self, qapp
    ) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QLabel, QToolButton

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        node = self._stub_node(Parameter("x", ParamKind.FLOAT))
        node.params["x"].set_derived(2.5)
        model = ParameterSetModel(node.params)
        model.subscribe()  # the reset glyph's own updater refreshes via parameterChanged
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)
        pane.show()  # isVisible() below needs a shown window chain
        from _pva.views.spinboxes import OptionalDoubleSpinBox

        spin = pane._content.findChild(OptionalDoubleSpinBox)
        assert spin.lineEdit().text() == ""
        assert spin.lineEdit().placeholderText() == "2.5"
        auto_labels = [
            lbl for lbl in pane._content.findChildren(QLabel) if lbl.text() == "auto"
        ]
        assert auto_labels

        QTest.keyClicks(spin.lineEdit(), "1.0")
        QTest.keyClick(spin, Qt.Key.Key_Return)
        assert node.params["x"].value == 1.0
        reset_buttons = [
            b for b in pane._content.findChildren(QToolButton) if not b.isCheckable()
        ]
        assert any(b.isVisible() for b in reset_buttons)

        model.reset_auto("x")
        assert spin.lineEdit().text() == ""

    def test_range_both_blank_commits_none(self, qapp) -> None:
        from PySide6.QtWidgets import QDoubleSpinBox

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.editors import make_editor

        node = self._stub_node(Parameter("w", ParamKind.RANGE, (0.0, 10.0)))
        model = ParameterSetModel(node.params)
        row = model.row("w")
        container, _updater = make_editor(row, model, on_error=lambda *_args: None)
        lo, hi = container.findChildren(QDoubleSpinBox)
        lo.set_optional_value(None)
        hi.set_optional_value(None)
        # Both now blank -- the next edit signal commits None.
        hi.edited.emit(None)
        assert node.params["w"].value is None

    def test_range_one_blank_fills_from_derived(self, qapp) -> None:
        from PySide6.QtWidgets import QDoubleSpinBox

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.editors import make_editor

        node = self._stub_node(Parameter("w", ParamKind.RANGE, (1.0, 2.0)))
        node.params["w"].set_derived((0.5, 4.0))
        model = ParameterSetModel(node.params)
        row = model.row("w")
        container, _updater = make_editor(row, model, on_error=lambda *_args: None)
        lo, hi = container.findChildren(QDoubleSpinBox)
        lo.set_optional_value(None)
        lo.edited.emit(None)
        assert node.params["w"].value == (0.5, 2.0)

    def test_range_one_blank_without_derived_shows_hint_and_keeps_value(
        self, qapp
    ) -> None:
        from PySide6.QtWidgets import QDoubleSpinBox

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.editors import make_editor

        node = self._stub_node(Parameter("w", ParamKind.RANGE, (1.0, 2.0)))
        model = ParameterSetModel(node.params)
        row = model.row("w")
        errors: list[str | None] = []
        container, _updater = make_editor(row, model, on_error=errors.append)
        lo, hi = container.findChildren(QDoubleSpinBox)
        lo.set_optional_value(None)
        lo.edited.emit(None)
        assert node.params["w"].value == (1.0, 2.0)  # untouched
        assert errors and errors[-1] == "Enter every field, or clear all for auto"

    def test_range_lock_with_blank_hi_commits_lo_lo(self, qapp) -> None:
        """Locked with ``lo`` set and ``hi`` blank commits ``(lo, lo)``
        -- base's own lock coercion (``Parameter._lock_coerced``) then
        restores the pre-edit width from ``lo`` (mirrors the pre-
        optional-spin "stale hi" path)."""
        from PySide6.QtWidgets import QDoubleSpinBox

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.editors import make_editor

        node = self._stub_node(
            Parameter("w", ParamKind.RANGE, (1.0, 5.0), maximum=100.0, lock=True)
        )
        model = ParameterSetModel(node.params)
        row = model.row("w")
        container, _updater = make_editor(row, model, on_error=lambda *_args: None)
        lo, hi = container.findChildren(QDoubleSpinBox)
        hi.set_optional_value(None)
        lo.set_optional_value(3.0)
        lo.edited.emit(3.0)
        # width (4.0) restored from the new lo, not left at (3.0, 3.0).
        assert node.params["w"].value == (3.0, 7.0)

    def test_vector_all_blank_commits_none(self, qapp) -> None:
        from PySide6.QtWidgets import QDoubleSpinBox

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.editors import make_editor

        node = self._stub_node(
            Parameter("v", ParamKind.VECTOR, (1.0, 2.0, 3.0), length=3)
        )
        model = ParameterSetModel(node.params)
        row = model.row("v")
        container, _updater = make_editor(row, model, on_error=lambda *_args: None)
        spins = container.findChildren(QDoubleSpinBox)
        for spin in spins:
            spin.set_optional_value(None)
        spins[-1].edited.emit(None)
        assert node.params["v"].value is None

    def test_vector_one_blank_fills_from_derived(self, qapp) -> None:
        from PySide6.QtWidgets import QDoubleSpinBox

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.editors import make_editor

        node = self._stub_node(
            Parameter("v", ParamKind.VECTOR, (1.0, 2.0, 3.0), length=3)
        )
        node.params["v"].set_derived((9.0, 9.0, 9.0))
        model = ParameterSetModel(node.params)
        row = model.row("v")
        container, _updater = make_editor(row, model, on_error=lambda *_args: None)
        spins = container.findChildren(QDoubleSpinBox)
        spins[1].set_optional_value(None)
        spins[1].edited.emit(None)
        assert node.params["v"].value == (1.0, 9.0, 3.0)

    def test_vector_one_blank_without_derived_shows_hint_and_keeps_value(
        self, qapp
    ) -> None:
        from PySide6.QtWidgets import QDoubleSpinBox

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.editors import make_editor

        node = self._stub_node(
            Parameter("v", ParamKind.VECTOR, (1.0, 2.0, 3.0), length=3)
        )
        model = ParameterSetModel(node.params)
        row = model.row("v")
        errors: list[str | None] = []
        container, _updater = make_editor(row, model, on_error=errors.append)
        spins = container.findChildren(QDoubleSpinBox)
        spins[1].set_optional_value(None)
        spins[1].edited.emit(None)
        assert node.params["v"].value == (1.0, 2.0, 3.0)  # untouched
        assert errors and errors[-1] == "Enter every field, or clear all for auto"


@pytest.mark.gui
class TestNumChoiceEditor:
    @staticmethod
    def _row(qapp):
        from _pva.base.nodes.abc import FunctionNode, Kind
        from _pva.base.params import Parameter, ParameterSet, ParamKind
        from _pva.models.params import ParameterSetModel

        class _NumChoiceStub(FunctionNode):
            __slots__ = ()

            def declare_params(self) -> ParameterSet:
                return ParameterSet(
                    (
                        Parameter(
                            "opacity",
                            ParamKind.NUMCHOICE,
                            1.0,
                            minimum=0.0,
                            maximum=1.0,
                            choices=["sigmoid", "linear"],
                        ),
                    )
                )

            def output_kind(self) -> Kind:
                return Kind("dataset")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        node = _NumChoiceStub()
        model = ParameterSetModel(node.params)
        return node, model, model.row("opacity")

    def test_numchoice_editor_commits_float_name_and_none(self, qapp) -> None:
        from PySide6.QtWidgets import QLineEdit

        from _pva.views.editors import make_editor

        node, model, row = self._row(qapp)
        errors: list[str | None] = []
        widget, _updater = make_editor(row, model, on_error=errors.append)
        assert isinstance(widget, QLineEdit)
        assert widget.completer() is not None

        widget.setText("0.25")
        widget.editingFinished.emit()
        assert node.params["opacity"].value == 0.25

        widget.setText("sigmoid")
        widget.editingFinished.emit()
        assert node.params["opacity"].value == "sigmoid"

        widget.setText("")
        widget.editingFinished.emit()
        assert node.params["opacity"].value is None

        errors.clear()
        widget.setText("bogus")
        widget.editingFinished.emit()
        assert node.params["opacity"].value is None  # untouched
        assert errors and errors[-1] is not None


@pytest.mark.gui
class TestColorEditor:
    @staticmethod
    def _row(qapp):
        from _pva.base.nodes.abc import FunctionNode, Kind
        from _pva.base.params import Parameter, ParameterSet, ParamKind
        from _pva.models.params import ParameterSetModel

        class _ColorStub(FunctionNode):
            __slots__ = ()

            def declare_params(self) -> ParameterSet:
                return ParameterSet((Parameter("color", ParamKind.COLOR),))

            def output_kind(self) -> Kind:
                return Kind("dataset")

            def evaluate(self, inputs: dict[str, object]) -> object:
                return None

        node = _ColorStub()
        model = ParameterSetModel(node.params)
        return node, model, model.row("color")

    def test_color_editor_commits_hex_from_line_edit(self, qapp) -> None:
        from PySide6.QtWidgets import QLineEdit

        from _pva.views.editors import make_editor

        node, model, row = self._row(qapp)
        errors: list[str | None] = []
        container, _updater = make_editor(row, model, on_error=errors.append)
        line_edit = container.findChild(QLineEdit)

        line_edit.setText("#FFAA00")
        line_edit.editingFinished.emit()
        assert node.params["color"].value == "#ffaa00"

        line_edit.setText("red")
        line_edit.editingFinished.emit()
        assert node.params["color"].value == "#ff0000"

        line_edit.setText("")
        line_edit.editingFinished.emit()
        assert node.params["color"].is_blank

        errors.clear()
        line_edit.setText("zzz")
        line_edit.editingFinished.emit()
        assert errors and errors[-1] is not None

    def test_color_editor_swatch_has_role_and_metrics_size(self, qapp) -> None:
        from PySide6.QtWidgets import QToolButton

        from _pva.views import style
        from _pva.views.editors import make_editor

        _node, model, row = self._row(qapp)
        container, updater = make_editor(row, model, on_error=lambda *_args: None)
        swatch = container.findChild(QToolButton)
        assert swatch.property("role") == "swatch"
        assert swatch.width() == int(style.METRICS["swatch_size"])
        assert not swatch.icon().isNull()

        from dataclasses import replace

        icon_size = swatch.iconSize()
        blank_image = swatch.icon().pixmap(icon_size).toImage()
        updater(replace(row, value="#123456"))
        colored_image = swatch.icon().pixmap(icon_size).toImage()
        assert colored_image != blank_image

        # Clearing back to blank (COLOR's "" is blank, like a bare
        # None) must render the same "empty" glyph as the initial
        # blank icon -- `not hex_color`, not `hex_color is None`.
        updater(replace(row, value=""))
        cleared_image = swatch.icon().pixmap(icon_size).toImage()
        assert cleared_image == blank_image


@pytest.mark.gui
class TestParameterPaneChromeRoles:
    """The role dynamic properties every QSS
    selector in the rule inventory keys off, plus the METRICS-driven
    form spacing / auto-raise disclosure button."""

    def test_declared_rows_are_param_cards_with_titles(self, qapp) -> None:
        """The former two-column ``QFormLayout`` row is now a
        ``_ParamCard`` per parameter, with the label rendered as a
        title above the field."""
        from PySide6.QtWidgets import QLabel, QVBoxLayout

        from _pva.base.nodes.functions.conditionals import FilterNode
        from _pva.models.params import ParameterSetModel
        from _pva.views import style
        from _pva.views.panes import ParameterPane, _ParamCard

        node = FilterNode()
        model = ParameterSetModel(node.params, node.visible_params)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)

        cards = pane._content.findChildren(_ParamCard)
        assert cards
        rows_by_name = {row.name: row for row in model.rows()}
        for card in cards:
            assert card.property("role") == "param_card"
            title_labels = [
                lbl
                for lbl in card.findChildren(QLabel)
                if lbl.property("role") == "param_card_title"
            ]
            assert len(title_labels) == 1
            assert title_labels[0].text() in {r.label for r in rows_by_name.values()}

        # The card-list layout (not a card's own internal body layout)
        # uses METRICS["param_card_gap"] spacing.
        card_list_layouts = [
            v
            for v in pane._content.findChildren(QVBoxLayout)
            if any(
                v.itemAt(i).widget() in cards for i in range(v.count())
            )
        ]
        assert card_list_layouts
        for layout in card_list_layouts:
            assert layout.spacing() == int(style.METRICS["param_card_gap"])

    def test_param_card_body_has_zero_layout_margins(self, qapp) -> None:
        """``_ParamCard.body``'s layout margins are zeroed so the QSS
        ``param_card_pad`` token is the card's sole inset --
        Fusion's default ``QVBoxLayout`` margin was otherwise
        doubling the visible padding."""
        from _pva.base.nodes.functions.conditionals import FilterNode
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane, _ParamCard

        node = FilterNode()
        model = ParameterSetModel(node.params, node.visible_params)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)

        cards = pane._content.findChildren(_ParamCard)
        assert cards
        for card in cards:
            margins = card.body.contentsMargins()
            assert (
                margins.left(),
                margins.top(),
                margins.right(),
                margins.bottom(),
            ) == (0, 0, 0, 0)

    def test_collapsible_starts_collapsed_and_expands_on_click(self, qapp) -> None:
        """The Advanced group is a ``superqt.QCollapsible`` now --
        built off the Tracer pane (the one remaining passthrough user, like
        ``test_plot_form_has_no_advanced_group`` below) so this
        actually exercises ``ParameterPane._add_section``'s own
        ``QCollapsible`` construction, not a bare instance that would
        pass even if ``panes.py`` never built one: starts collapsed,
        expands when its own toggle button is clicked, and animates at
        ``APP["collapsible_ms"]``."""
        from superqt import QCollapsible

        from _pva.base.nodes.generators import TracerNode
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane
        from _pva.views.style import APP

        tracer = TracerNode()
        model = ParameterSetModel(tracer.params)
        pane = ParameterPane()
        pane.show_node(tracer.id, tracer.title, model)

        collapsible = pane._content.findChildren(QCollapsible)[0]
        assert not collapsible.isExpanded()
        collapsible.toggleButton().click()
        assert collapsible.isExpanded()
        assert collapsible._animation.duration() == int(APP["collapsible_ms"])

    def test_plot_form_has_no_advanced_group(self, qapp) -> None:
        """C1: Plot's former passthrough keywords are now declared rows
        -- its form builds no ``QCollapsible`` at all.  Tracer (the
        only remaining passthrough user) still gets one."""
        from superqt import QCollapsible

        from _pva.base.nodes.generators import TracerNode
        from _pva.base.nodes.leaves import PlotNode
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        plot = PlotNode()
        model = ParameterSetModel(plot.params, plot.visible_params)
        pane = ParameterPane()
        pane.show_node(plot.id, plot.title, model)
        assert not pane._content.findChildren(QCollapsible)

        tracer = TracerNode()
        tracer_model = ParameterSetModel(tracer.params)
        pane.show_node(tracer.id, tracer.title, tracer_model)
        assert pane._content.findChildren(QCollapsible)

    def test_error_label_has_the_error_role(self, qapp) -> None:
        from _pva.base.nodes.functions.conditionals import FilterNode
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        node = FilterNode()
        model = ParameterSetModel(node.params, node.visible_params)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)
        assert pane._error_labels
        for label in pane._error_labels.values():
            assert label.property("role") == "error"

    def test_auto_caption_has_the_derived_role(self, qapp) -> None:
        from PySide6.QtWidgets import QLabel

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        node = TestParameterPaneRangeLock._stub_node(
            Parameter("value", ParamKind.FLOAT)
        )
        node.params["value"].set_derived(3.5)
        model = ParameterSetModel(node.params)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)
        captions = [
            label
            for label in pane._content.findChildren(QLabel)
            if label.text() == "auto"
        ]
        assert captions
        assert all(label.property("role") == "derived" for label in captions)

    def test_reset_button_has_the_glyph_role(self, qapp) -> None:
        from PySide6.QtWidgets import QToolButton

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        node = TestParameterPaneRangeLock._stub_node(
            Parameter("value", ParamKind.FLOAT, 2.0)
        )
        node.params["value"].set_derived(3.5)  # explicit + derived: reset shows
        model = ParameterSetModel(node.params)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)
        buttons = [
            b for b in pane._content.findChildren(QToolButton) if not b.isCheckable()
        ]
        assert buttons
        assert all(b.property("role") == "glyph" for b in buttons)

    def test_pick_button_has_the_glyph_role(self, qapp) -> None:
        from PySide6.QtWidgets import QPushButton

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        node = TestParameterPaneRangeLock._stub_node(
            Parameter("value", ParamKind.FLOAT, pickable=True)
        )
        model = ParameterSetModel(node.params)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)
        picks = [b for b in pane._content.findChildren(QPushButton) if b.text() == "⌖"]
        assert picks
        assert all(b.property("role") == "glyph" for b in picks)

    def test_range_lock_button_has_the_glyph_role(self, qapp) -> None:
        from PySide6.QtWidgets import QToolButton

        from _pva.base.params import Parameter, ParamKind
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane

        node = TestParameterPaneRangeLock._stub_node(
            Parameter("w", ParamKind.RANGE, (0.0, 10.0))
        )
        model = ParameterSetModel(node.params)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)
        lock_buttons = [
            b for b in pane._content.findChildren(QToolButton) if b.isCheckable()
        ]
        assert lock_buttons
        assert all(b.property("role") == "glyph" for b in lock_buttons)


class TestCompactFieldsBudget:
    """Unbounded spin boxes and editor combos no longer
    size the Plot form (the worst offender) past the ~500px lower-strip
    pane -- verified under :func:`applied_chrome` (chrome-QSS field
    padding is part of the width budget) rather than the gated
    ``qapp``: building a node + :class:`ParameterPane` needs no live
    viewport/pyvista Qt widget, so it is safe under the plain offscreen
    ``QApplication``."""

    def test_plot_form_width_is_within_budget(self, applied_chrome) -> None:
        from _pva.base.nodes.leaves import PlotNode
        from _pva.models.params import ParameterSetModel
        from _pva.views import style
        from _pva.views.panes import ParameterPane

        plot = PlotNode()
        model = ParameterSetModel(plot.params, plot.visible_params)
        pane = ParameterPane()
        pane.show_node(plot.id, plot.title, model)
        budget = style.APP["window_width"] / 3 - 4 * style.METRICS["pane_margin"]
        assert pane._content.minimumSizeHint().width() <= budget

    def test_plot_form_combos_are_compact(self, applied_chrome) -> None:
        from PySide6.QtWidgets import QComboBox

        from _pva.base.nodes.leaves import PlotNode
        from _pva.models.params import ParameterSetModel
        from _pva.views import style
        from _pva.views.panes import ParameterPane

        plot = PlotNode()
        model = ParameterSetModel(plot.params, plot.visible_params)
        pane = ParameterPane()
        pane.show_node(plot.id, plot.title, model)
        combos = pane._content.findChildren(QComboBox)
        assert combos
        for combo in combos:
            assert (
                combo.sizeAdjustPolicy()
                == QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            assert combo.minimumContentsLength() == int(style.METRICS["combo_chars"])


class TestMetricsPaneNoLongerTextBound:
    """``MetricsPane`` wraps its form in a
    ``QScrollArea`` like ``ParameterPane`` -- its minimum width no
    longer pins to its longest rendered value string."""

    def test_long_value_does_not_widen_the_pane(self, offscreen_qapp) -> None:
        from _pva.base import Graph
        from _pva.models.metrics import MetricsModel
        from _pva.views import style
        from _pva.views.panes import MetricsPane, format_metrics

        metrics = MetricsModel(Graph())
        pane = MetricsPane()
        pane.set_model(metrics)

        base_snapshot = metrics.snapshot
        long_caption = "x" * 80
        summary = PayloadSummary(
            kind="array",
            caption=long_caption,
            shape=(4,),
            dtype="float64",
            unit="G",
            nbytes=32,
        )
        metrics.snapshot = lambda: {**base_snapshot(), "selected_payload": summary}
        pane.refresh()

        budget = (
            3 * style.METRICS["pane_margin"] + style.METRICS["scrollbar_size"] + 100
        )
        assert pane.minimumSizeHint().width() <= budget
        expected_rows = len(format_metrics(metrics.snapshot()))
        assert pane._form.rowCount() == expected_rows

    def test_long_file_path_is_selectable_with_a_tooltip(self, offscreen_qapp) -> None:
        from PySide6.QtCore import Qt

        from _pva.base import Graph
        from _pva.models.metrics import MetricsModel
        from _pva.views import style
        from _pva.views.panes import MetricsPane

        metrics = MetricsModel(Graph())
        pane = MetricsPane()
        pane.set_model(metrics)

        base_snapshot = metrics.snapshot
        path = "/very/long/" + "directory/" * 12 + "br000001.h5"
        summary = PayloadSummary(
            kind="array",
            caption="x",
            shape=(4,),
            dtype="float64",
            unit="G",
            nbytes=32,
        )
        metrics.snapshot = lambda: {
            **base_snapshot(),
            "selected_payload": summary,
            "selected_files": (("file", path),),
        }
        pane.refresh()

        budget = (
            3 * style.METRICS["pane_margin"] + style.METRICS["scrollbar_size"] + 100
        )
        assert pane.minimumSizeHint().width() <= budget
        value = pane._values["File"]
        assert value.text() == path
        assert value.toolTip() == path
        assert value.textInteractionFlags() & Qt.TextInteractionFlag.TextSelectableByMouse


@pytest.mark.gui
class TestPaneHeaderWidget:
    """The shared lower-strip pane title bar."""

    def test_role_and_styled_background(self, qapp) -> None:
        from PySide6.QtCore import Qt

        from _pva.views.panes import PaneHeader

        header = PaneHeader("Terminal")
        assert header.property("role") == "pane_header"
        assert header.testAttribute(Qt.WidgetAttribute.WA_StyledBackground)

    def test_label_uses_the_header_font_role(self, qapp) -> None:
        """The title text takes ``canvas_font("header")`` --
        ``FONTS["header_size"]`` / ``FONTS["header_bold"]``."""
        from _pva.views import style
        from _pva.views.panes import PaneHeader

        header = PaneHeader("Terminal")
        font = header._label.font()
        assert font.bold() == bool(style.FONTS["header_bold"])
        assert font.pointSizeF() == float(style.FONTS["header_size"])

    def test_text_inset_and_pinned_height(self, qapp) -> None:
        """QSS ``padding`` is inert on a plain ``QWidget``: the inset is
        the layout's horizontal margins (``pane_header_pad``) and the
        height is whatever the strip pins (``set_bar_height``)."""
        from _pva.views import style
        from _pva.views.panes import PaneHeader

        header = PaneHeader("Terminal")
        margins = header.layout().contentsMargins()
        pad = int(style.METRICS["pane_header_pad"])
        assert (margins.left(), margins.right()) == (pad, pad)
        assert (margins.top(), margins.bottom()) == (0, 0)
        header.set_bar_height(41)
        assert header.minimumHeight() == header.maximumHeight() == 41

    def test_size_hints_report_the_pinned_height(self, qapp) -> None:
        """``QDockWidgetLayout`` sizes its title-bar reservation off
        ``sizeHint()`` directly, which ``setFixedHeight`` alone does not
        change -- ``set_bar_height`` must also be reflected in
        ``sizeHint()``/``minimumSizeHint()`` or a pinned header
        overlaps the pane's own content."""
        from _pva.views.panes import PaneHeader

        header = PaneHeader("Terminal")
        header.set_bar_height(41)
        assert header.sizeHint().height() == 41
        assert header.minimumSizeHint().height() == 41

    def test_set_text_and_text_round_trip(self, qapp) -> None:
        from _pva.views.panes import PaneHeader

        header = PaneHeader("Parameters")
        assert header.text() == "Parameters"
        header.set_text("Parameters — Reader")
        assert header.text() == "Parameters — Reader"

    def test_header_has_no_tool_buttons(self, qapp) -> None:
        """The float/close glyph buttons are gone, with or without a
        ``dock`` -- the bar is label-only."""
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QDockWidget, QMainWindow, QToolButton

        from _pva.views.panes import PaneHeader

        header = PaneHeader("Terminal")
        assert header.findChildren(QToolButton) == []

        window = QMainWindow()
        dock = QDockWidget("Parameters", window)
        window.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        docked_header = PaneHeader("Parameters", dock=dock)
        dock.setTitleBarWidget(docked_header)
        assert docked_header.findChildren(QToolButton) == []

    def test_with_dock_mirrors_window_title(self, qapp) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QDockWidget, QMainWindow

        from _pva.views.panes import PaneHeader

        window = QMainWindow()
        dock = QDockWidget("Parameters", window)
        window.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        header = PaneHeader("Parameters", dock=dock)
        dock.setTitleBarWidget(header)

        dock.setWindowTitle("Parameters — Sphere")
        assert header.text() == "Parameters — Sphere"


class TestParameterHeaderText:
    def test_empty(self):
        from _pva.views.panes import parameter_header_text

        assert parameter_header_text("empty") == "Parameters"

    def test_node(self):
        from _pva.views.panes import parameter_header_text

        assert parameter_header_text("node", "Reader") == "Parameters — Reader"

    def test_multi(self):
        from _pva.views.panes import parameter_header_text

        assert parameter_header_text("multi", count=3) == "Parameters — 3 nodes"

    def test_group(self):
        from _pva.views.panes import parameter_header_text

        assert parameter_header_text("group", "G") == "Parameters — G"


class TestParameterPaneTitle:
    """The Actions dropdown moved to the Canvas tab -- the Parameters
    pane's title carries only the selection's title. The pane owns no
    header widget of its own any more -- the title is exposed via
    ``titleChanged`` / ``title()`` instead, mirrored onto the owning
    dock by ``PaneDocks``."""

    def test_no_actions_button_or_signal(self, qapp) -> None:
        from _pva.views.panes import ParameterPane

        pane = ParameterPane()
        assert not hasattr(pane, "_actions_button")
        assert not hasattr(pane, "graphActionRequested")

    def test_no_header_attribute(self, qapp) -> None:
        from _pva.views.panes import ParameterPane

        pane = ParameterPane()
        assert not hasattr(pane, "header")

    def test_clear_emits_title_changed_and_updates_title(self, qapp) -> None:
        from _pva.views.panes import ParameterPane, parameter_header_text

        pane = ParameterPane()
        seen: list[str] = []
        pane.titleChanged.connect(seen.append)
        pane.clear()
        assert seen == [parameter_header_text("empty")]
        assert pane.title() == parameter_header_text("empty")

    def test_show_node_emits_title_changed_and_updates_title(self, qapp) -> None:
        from _pva.views.panes import ParameterPane, parameter_header_text

        pane = ParameterPane()
        seen: list[str] = []
        pane.titleChanged.connect(seen.append)
        pane.show_node(1, "Reader", None)
        assert seen == [parameter_header_text("node", "Reader")]
        assert pane.title() == parameter_header_text("node", "Reader")

    def test_show_selection_emits_title_changed_and_updates_title(self, qapp) -> None:
        from _pva.views.panes import ParameterPane, parameter_header_text

        pane = ParameterPane()
        seen: list[str] = []
        pane.titleChanged.connect(seen.append)
        pane.show_selection(3)
        assert seen == [parameter_header_text("multi", count=3)]
        assert pane.title() == parameter_header_text("multi", count=3)

    def test_show_group_emits_title_changed_and_updates_title(self, qapp) -> None:
        from _pva.views.panes import ParameterPane, parameter_header_text

        pane = ParameterPane()
        seen: list[str] = []
        pane.titleChanged.connect(seen.append)
        pane.show_group(7, "My Group", 3, collapsed=True)
        assert seen == [parameter_header_text("group", "My Group")]
        assert pane.title() == parameter_header_text("group", "My Group")


@pytest.mark.gui
class TestParameterPaneRefreshStyle:
    """SCHEMA § parameter ports: ``ParameterPane.
    refresh_style`` rebuilds the rendered form (the only way to pick
    up a changed ``param_card_pad``/``param_card_gap``) -- title-bar
    refresh is a separate concern now (``PaneDocks.refresh_style``,
    ``test_pane_docks.py``)."""

    def test_noop_states_do_not_raise(self, qapp) -> None:
        from _pva.views.panes import ParameterPane

        pane = ParameterPane()
        pane.refresh_style()  # empty state: no-op
        pane.show_selection(2)
        pane.refresh_style()  # multi state: still no _show_args

    def test_rebuilds_the_node_form_with_new_cards(self, qapp) -> None:
        from _pva.base.nodes.functions.conditionals import FilterNode
        from _pva.models.params import ParameterSetModel
        from _pva.views.panes import ParameterPane, _ParamCard

        node = FilterNode()
        model = ParameterSetModel(node.params, node.visible_params)
        pane = ParameterPane()
        pane.show_node(node.id, node.title, model)
        old_content = pane._content

        pane.refresh_style()

        assert pane._content is not old_content
        assert pane._content.findChildren(_ParamCard)

    def test_show_node_shows_node_title(self, qapp) -> None:
        from _pva.views.panes import ParameterPane, parameter_header_text

        pane = ParameterPane()
        pane.show_node(1, "Reader", None)
        assert pane.title() == parameter_header_text("node", "Reader")

    def test_show_selection_shows_count(self, qapp) -> None:
        from _pva.views.panes import ParameterPane, parameter_header_text

        pane = ParameterPane()
        pane.show_selection(3)
        assert pane.title() == parameter_header_text("multi", count=3)
        assert pane._model is None
        assert pane._node_id is None

    def test_show_group_shows_group_name_and_summary(self, qapp) -> None:
        from PySide6.QtWidgets import QLineEdit

        from _pva.views.panes import ParameterPane, parameter_header_text

        pane = ParameterPane()
        pane.show_group(7, "My Group", 3, collapsed=True)
        assert pane.title() == parameter_header_text("group", "My Group")
        assert pane._group_id == 7
        assert pane._node_id is None
        edits = pane._content.findChildren(QLineEdit)
        assert len(edits) == 1
        assert edits[0].text() == "My Group"

    def test_show_group_rename_emits_signal(self, qapp) -> None:
        from PySide6.QtWidgets import QLineEdit

        from _pva.views.panes import ParameterPane

        pane = ParameterPane()
        pane.show_group(7, "My Group", 1, collapsed=False)
        seen = []
        pane.groupRenameRequested.connect(lambda gid, name: seen.append((gid, name)))
        (edit,) = pane._content.findChildren(QLineEdit)
        edit.setText("Renamed")
        edit.editingFinished.emit()
        assert seen == [(7, "Renamed")]


@pytest.mark.gui
class TestTerminalPaneClearRow:
    """``TerminalPane`` owns no
    header widget any more (the owning ``PaneDock`` carries the title
    bar instead) -- the "Clear" button moved into ``clear_row``, a
    slim right-aligned row at the top of the pane body."""

    def test_no_header_attribute(self, qapp) -> None:
        from _pva.views.panes import TerminalPane

        pane = TerminalPane()
        assert not hasattr(pane, "header")

    def test_clear_button_empties_the_model_and_surface(self, qapp) -> None:
        from _pva.models.terminal import TerminalModel
        from _pva.views.panes import TerminalPane

        model = TerminalModel()
        pane = TerminalPane()
        pane.set_model(model)
        model.append(LogRecord("info", None, "app", "hello"))
        model.append(LogRecord("error", 3, "Reader", "boom"))
        assert len(model) == 2
        assert "boom" in pane._text.toPlainText()

        cleared: list[bool] = []
        model.cleared.connect(lambda: cleared.append(True))
        pane.clear_button.click()
        assert cleared == [True]
        assert len(model) == 0
        assert pane._text.toPlainText() == ""

    def test_clear_row_puts_the_button_behind_a_spacer(self, qapp) -> None:
        from _pva.views.panes import TerminalPane

        pane = TerminalPane()
        assert pane.clear_row.indexOf(pane.clear_button) == 1
        assert pane.clear_button.text() == "Clear"
        assert pane.clear_button.autoRaise()

    def test_clear_row_sits_at_the_top_of_the_body(self, qapp) -> None:
        from _pva.views.panes import TerminalPane

        pane = TerminalPane()
        body_layout = pane._text.parent().layout()
        assert body_layout.indexOf(pane.clear_row) == 0

    def test_clear_without_a_model_is_a_no_op(self, qapp) -> None:
        from _pva.views.panes import TerminalPane

        pane = TerminalPane()
        pane.clear_button.click()  # must not raise


@pytest.mark.gui
class TestTerminalPaneUnread:
    def _pane(self):
        from _pva.models.terminal import TerminalModel
        from _pva.views.panes import TerminalPane

        model = TerminalModel()
        pane = TerminalPane()
        pane.set_model(model)
        return model, pane

    def test_records_increment_per_severity_and_emit(self, qapp) -> None:
        model, pane = self._pane()
        seen: list[dict] = []
        pane.unreadChanged.connect(seen.append)
        model.append(LogRecord("error", 1, "Reader", "boom"))
        model.append(LogRecord("warning", 2, "Trace", "slow"))
        model.append(LogRecord("info", None, "app", "hi"))
        model.append(LogRecord("info", None, "app", "again"))
        assert pane.unread == {"error": 1, "warning": 1, "info": 2}
        assert seen[-1] == {"error": 1, "warning": 1, "info": 2}
        assert len(seen) == 4

    def test_record_while_the_probe_reports_focus_is_not_counted(self, qapp) -> None:
        model, pane = self._pane()
        focused = [True]
        pane.set_focus_probe(lambda: focused[0])
        model.append(LogRecord("error", 1, "Reader", "boom"))
        assert not any(pane.unread.values())
        focused[0] = False
        model.append(LogRecord("error", 1, "Reader", "boom"))
        assert pane.unread["error"] == 1
        assert "boom" in pane._text.toPlainText()

    def test_unread_returns_a_copy(self, qapp) -> None:
        model, pane = self._pane()
        model.append(LogRecord("info", None, "app", "hi"))
        pane.unread["info"] = 99
        assert pane.unread["info"] == 1

    def test_mark_read_zeroes_and_emits_once(self, qapp) -> None:
        model, pane = self._pane()
        model.append(LogRecord("error", 1, "Reader", "boom"))
        seen: list[dict] = []
        pane.unreadChanged.connect(seen.append)
        pane.mark_read()
        assert pane.unread == {"error": 0, "warning": 0, "info": 0}
        assert seen == [{"error": 0, "warning": 0, "info": 0}]
        pane.mark_read()  # nothing to clear: silent
        assert len(seen) == 1

    def test_model_cleared_zeroes_the_counts(self, qapp) -> None:
        model, pane = self._pane()
        model.append(LogRecord("warning", 2, "Trace", "slow"))
        model.clear()
        assert pane.unread == {"error": 0, "warning": 0, "info": 0}

    def test_attaching_a_model_with_records_starts_read(self, qapp) -> None:
        from _pva.models.terminal import TerminalModel
        from _pva.views.panes import TerminalPane

        model = TerminalModel()
        model.append(LogRecord("error", 1, "Reader", "boom"))
        pane = TerminalPane()
        pane.set_model(model)
        assert not any(pane.unread.values())


@pytest.mark.gui
class TestPaneHeaderBadges:
    def test_badges_show_only_nonzero_counts(self, qapp) -> None:
        from _pva.views.panes import PaneHeader

        header = PaneHeader("Terminal")
        header.show()
        header.set_badges({"error": 2, "warning": 0, "info": 3})
        badges = header._badges
        assert not badges["error"].isHidden() and badges["error"].text() == "2"
        assert badges["warning"].isHidden()
        assert not badges["info"].isHidden() and badges["info"].text() == "3"
        diameter = int(style.METRICS["unread_badge_diameter"])
        for severity, badge in badges.items():
            assert badge.property("role") == "badge"
            assert badge.property("severity") == severity
            # A circle: fixed height, at least as wide as it is tall.
            assert badge.minimumHeight() == badge.maximumHeight() == diameter
            assert badge.minimumWidth() == diameter

    def test_badges_hide_again_at_zero(self, qapp) -> None:
        from _pva.views.panes import PaneHeader

        header = PaneHeader("Terminal")
        header.show()
        header.set_badges({"warning": 1})
        assert not header._badges["warning"].isHidden()
        header.set_badges({"warning": 0})
        assert all(b.isHidden() for b in header._badges.values())

    def test_badges_keep_the_pinned_bar_height(self, qapp) -> None:
        from _pva.views.panes import PaneHeader

        header = PaneHeader("Terminal")
        header.set_bar_height(28)
        header.set_badges({"error": 1, "warning": 1, "info": 1})
        assert header.height() <= 28
        assert header.sizeHint().height() == 28


@pytest.mark.gui
class TestMetricsPaneRefresh:
    def test_refresh_swaps_label_sets_without_stale_rows(self, qapp) -> None:
        from _pva.base import Graph
        from _pva.models.metrics import MetricsModel
        from _pva.views.panes import MetricsPane

        metrics = MetricsModel(Graph())
        pane = MetricsPane()
        pane.set_model(metrics)
        assert "Payload" not in pane._values

        # A snapshot with a payload section -- swaps in the extra rows.
        summary = PayloadSummary(
            kind="array",
            caption="array",
            shape=(4,),
            dtype="float64",
            unit="G",
            nbytes=32,
        )
        base_snapshot = metrics.snapshot
        metrics.snapshot = lambda: {**base_snapshot(), "selected_payload": summary}
        pane.refresh()
        assert pane._values["Payload"].text() == "array"
        assert pane._values["Shape"].text() == "(4,)"

        # Back to a snapshot without one -- the payload rows must not
        # linger.
        metrics.snapshot = base_snapshot
        pane.refresh()
        assert "Payload" not in pane._values
        assert "Shape" not in pane._values
        assert "Nodes" in pane._values  # the fixed rows survive the rebuild

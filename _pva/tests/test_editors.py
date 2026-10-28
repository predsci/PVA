"""Tests for the "Edit..." buttons of the NUMCHOICE (opacity function)
and COLORMAP (custom colormap) editors in ``views/editors.py``."""

from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLineEdit, QPushButton
from superqt.cmap import QColormapComboBox

from _pva.base import custom_colormaps
from _pva.base.nodes.abc import FunctionNode, Kind
from _pva.base.opacity_functions import OpacityFunctions, library, set_library
from _pva.base.params import Parameter, ParameterSet, ParamKind
from _pva.models.params import ParameterSetModel
from _pva.views import editors
from _pva.views.editors import make_editor


class _Stub(FunctionNode):
    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "opacity",
                    ParamKind.NUMCHOICE,
                    0.5,
                    minimum=0.0,
                    maximum=1.0,
                    choices=["linear"],
                    editor="opacity_function",
                ),
                Parameter("plain", ParamKind.NUMCHOICE, 0.5, choices=["linear"]),
                Parameter("cmap", ParamKind.STR, "viridis"),
                Parameter("colormap", ParamKind.COLORMAP, "viridis"),
                Parameter("named", ParamKind.STR, "", editor="suffix:.h5"),
                Parameter("reverse", ParamKind.BOOL, False),
                Parameter("clim", ParamKind.STR),
            )
        )

    def output_kind(self) -> Kind:
        return Kind("dataset")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return None


def _build(name: str):
    node = _Stub()
    model = ParameterSetModel(node.params)
    errors: list[str] = []
    widget, update = make_editor(model.row(name), model, on_error=errors.append)
    return node, model, widget, update


@pytest.mark.gui
class TestOpacityEditorButton:
    def test_button_only_for_the_opacity_editor(self, qapp) -> None:
        _n, _m, widget, _u = _build("opacity")
        assert widget.findChildren(QPushButton)
        assert widget.findChild(QLineEdit) is not None
        _n, _m, plain, _u = _build("plain")
        assert isinstance(plain, QLineEdit)
        assert not plain.findChildren(QPushButton)

    def test_chosen_value_is_set_and_committed(self, qapp, monkeypatch) -> None:
        set_library(OpacityFunctions([], autosave=False))
        seen: dict[str, object] = {}

        def fake_open(parent, current, store, cmap, clim):
            seen.update(current=current, store=store, cmap=cmap, clim=clim)
            return "@ramp"

        monkeypatch.setattr(editors, "open_opacity_editor", fake_open)
        node, _model, widget, _u = _build("opacity")
        widget.findChild(QPushButton).click()
        assert node.params["opacity"].value == "@ramp"
        assert widget.findChild(QLineEdit).text() == "@ramp"
        assert seen["store"] is library()
        assert seen["cmap"] == "viridis"
        assert seen["clim"] is None

    def test_cancel_changes_nothing(self, qapp, monkeypatch) -> None:
        monkeypatch.setattr(editors, "open_opacity_editor", lambda *a: None)
        node, _model, widget, _u = _build("opacity")
        widget.findChild(QPushButton).click()
        assert node.params["opacity"].value == 0.5

    def test_updater_refreshes_the_line_edit(self, qapp) -> None:
        node, model, widget, update = _build("opacity")
        node.params["opacity"].set("@x")
        update(model.row("opacity"))
        assert widget.findChild(QLineEdit).text() == "@x"


@pytest.mark.gui
class TestSuffixEditor:
    def test_shows_a_muted_suffix_label_and_commits_the_bare_text(self, qapp) -> None:
        from PySide6.QtWidgets import QLabel

        node, _model, widget, _u = _build("named")
        label = widget.findChild(QLabel)
        assert label.text() == ".h5"
        assert label.property("role") == "muted"
        edit = widget.findChild(QLineEdit)
        edit.setText("run")
        edit.editingFinished.emit()
        assert node.params["named"].value == "run"

    def test_plain_str_has_no_suffix_label(self, qapp) -> None:
        from PySide6.QtWidgets import QLabel

        _n, _m, plain, _u = _build("cmap")
        assert isinstance(plain, QLineEdit)
        assert not plain.findChildren(QLabel)


class _VectorStub(FunctionNode):
    __slots__ = ()

    def declare_params(self) -> ParameterSet:
        return ParameterSet(
            (
                Parameter(
                    "vec", ParamKind.VECTOR, (0.0, 0.0, 0.0), length=3,
                    component_labels=("x", "y", "z"),
                ),
                Parameter(
                    "ivec", ParamKind.INTVECTOR, (1, 2, 3), length=3,
                    component_labels=("i", "j", "k"),
                ),
            )
        )

    def output_kind(self) -> Kind:
        return Kind("dataset")

    def evaluate(self, inputs: dict[str, object]) -> object:
        return None


class TestVectorEditorSpins:
    def _build(self, name: str):
        node = _VectorStub()
        model = ParameterSetModel(node.params)
        errors: list[str] = []
        widget, update = make_editor(model.row(name), model, on_error=errors.append)
        return node, model, widget, update

    def test_intvector_builds_integer_spins(self, offscreen_qapp) -> None:
        from _pva.views.spinboxes import OptionalDoubleSpinBox, OptionalSpinBox

        _node, _model, widget, _u = self._build("ivec")
        spins = widget.findChildren(OptionalSpinBox)
        assert len(spins) == 3
        assert not widget.findChildren(OptionalDoubleSpinBox)

    def test_vector_builds_double_spins(self, offscreen_qapp) -> None:
        from _pva.views.spinboxes import OptionalDoubleSpinBox

        _node, _model, widget, _u = self._build("vec")
        assert len(widget.findChildren(OptionalDoubleSpinBox)) == 3

    def test_intvector_commits_ints(self, offscreen_qapp) -> None:
        from _pva.views.spinboxes import OptionalSpinBox

        node, model, widget, update = self._build("ivec")
        spins = widget.findChildren(OptionalSpinBox)
        assert [s.optional_value() for s in spins] == [1, 2, 3]
        spins[1].set_optional_value(7)
        spins[1].edited.emit(7)
        assert node.params["ivec"].value == (1, 7, 3)
        assert all(type(v) is int for v in node.params["ivec"].value)
        node.params["ivec"].set((4, 5, 6))
        update(model.row("ivec"))
        assert [s.optional_value() for s in spins] == [4, 5, 6]


@pytest.mark.gui
class TestColormapEditorButton:
    @staticmethod
    def _names(combo: QColormapComboBox) -> list[str]:
        return [
            combo.itemData(i, Qt.ItemDataRole.UserRole) for i in range(combo.count())
        ]

    def test_button_on_every_colormap_row(self, qapp) -> None:
        _n, _m, widget, _u = _build("colormap")
        assert widget.findChild(QColormapComboBox) is not None
        assert len(widget.findChildren(QPushButton)) == 1
        assert widget.findChild(QPushButton).text() == "Edit…"

    def test_chosen_value_is_committed(self, qapp, monkeypatch) -> None:
        custom_colormaps.set_library(
            custom_colormaps.CustomColormaps(
                [
                    custom_colormaps.CustomColormap(
                        "ember", ((0.0, "#000000"), (1.0, "#ff8000"))
                    )
                ],
                autosave=False,
            )
        )
        seen: dict[str, object] = {}

        def fake_open(parent, current, store):
            seen.update(current=current, store=store)
            return "@ember"

        monkeypatch.setattr(editors, "open_colormap_editor", fake_open)
        node, _model, widget, _u = _build("colormap")
        widget.findChild(QPushButton).click()
        assert node.params["colormap"].value == "@ember"
        combo = widget.findChild(QColormapComboBox)
        assert combo.currentData(Qt.ItemDataRole.UserRole) == "@ember"
        assert seen["store"] is custom_colormaps.library()
        assert seen["current"] == "viridis"

    def test_cancel_changes_nothing(self, qapp, monkeypatch) -> None:
        monkeypatch.setattr(editors, "open_colormap_editor", lambda *a: None)
        node, _model, widget, _u = _build("colormap")
        widget.findChild(QPushButton).click()
        assert node.params["colormap"].value == "viridis"

    def test_cancel_after_delete_drops_the_name(self, qapp, monkeypatch) -> None:
        store = custom_colormaps.CustomColormaps(
            [
                custom_colormaps.CustomColormap(
                    "ember", ((0.0, "#000000"), (1.0, "#ff8000"))
                )
            ],
            autosave=False,
        )
        custom_colormaps.set_library(store)
        node, _model, widget, _u = _build("colormap")
        combo = widget.findChild(QColormapComboBox)
        assert "@ember" in self._names(combo)

        def delete_then_cancel(parent, current, store):
            store.remove("ember")
            return None

        monkeypatch.setattr(editors, "open_colormap_editor", delete_then_cancel)
        widget.findChild(QPushButton).click()
        assert node.params["colormap"].value == "viridis"
        assert "@ember" not in self._names(combo)
        assert combo.currentData(Qt.ItemDataRole.UserRole) == "viridis"

    def test_custom_names_follow_the_stock_ones(self, qapp) -> None:
        from _pva.base.colormaps import colormap_names

        custom_colormaps.register_overlay(
            [
                custom_colormaps.CustomColormap(
                    "ember", ((0.0, "#000000"), (1.0, "#ff8000"))
                )
            ]
        )
        _n, _m, widget, _u = _build("colormap")
        names = self._names(widget.findChild(QColormapComboBox))
        assert names == [*colormap_names(), "@ember"]

    def test_updater_lists_a_newly_added_map(self, qapp) -> None:
        node, model, widget, update = _build("colormap")
        combo = widget.findChild(QColormapComboBox)
        assert "@fresh" not in self._names(combo)
        custom_colormaps.register_overlay(
            [custom_colormaps.CustomColormap("fresh", ((0.0, "red"), (1.0, "blue")))]
        )
        node.params["colormap"].set("@fresh")
        update(model.row("colormap"))
        assert combo.currentData(Qt.ItemDataRole.UserRole) == "@fresh"

    def test_swatch_reflects_an_edited_map(self, qapp) -> None:
        def table():
            return editors.resolved_colormap("@ember").lut(256)

        store = custom_colormaps.CustomColormaps(
            [
                custom_colormaps.CustomColormap(
                    "ember", ((0.0, "#000000"), (1.0, "#ff0000"))
                )
            ],
            autosave=False,
        )
        custom_colormaps.set_library(store)
        before = table()[-1].copy()
        store.replace(
            custom_colormaps.CustomColormap(
                "ember", ((0.0, "#000000"), (1.0, "#0000ff"))
            )
        )
        after = table()[-1]
        assert tuple(before[:3]) != tuple(after[:3])
        assert tuple(after[:3]) == pytest.approx((0.0, 0.0, 1.0))

    def test_resolved_colormap_reverse_twin_and_unknown(self, qapp) -> None:
        custom_colormaps.register_overlay(
            [custom_colormaps.CustomColormap("ember", ((0.0, "#000000"), (1.0, "#ff0000")))]
        )
        forward = editors.resolved_colormap("@ember").lut(256)
        reverse = editors.resolved_colormap("@ember_r").lut(256)
        assert tuple(reverse[0][:3]) == pytest.approx(tuple(forward[-1][:3]))
        with pytest.raises(KeyError):
            editors.resolved_colormap("@nope")
        assert editors.resolved_colormap("viridis") is editors.resolved_colormap("viridis")

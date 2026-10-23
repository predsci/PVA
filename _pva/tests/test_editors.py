"""Tests for the opacity-function "Edit..." button of the NUMCHOICE
editor in ``views/editors.py``."""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QLineEdit, QPushButton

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

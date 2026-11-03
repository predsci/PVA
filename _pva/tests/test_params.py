"""Headless tests for base/params.py."""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pytest

from _pva.base import ValidationError
from _pva.base.params import PORTABLE_KINDS, ParamKind, Parameter, ParameterSet


# ---------------------------------------------------------------------------
# Parameter: kind validation and constraint enforcement
# ---------------------------------------------------------------------------


class TestKindValidation:
    def test_int_accepts_int(self):
        p = Parameter("n", ParamKind.INT, 5)
        assert p.value == 5

    def test_int_accepts_numpy_integer(self):
        p = Parameter("n", ParamKind.INT, np.int64(7))
        assert p.value == 7
        assert type(p.value) is int

    @pytest.mark.parametrize("bad", [1.5, "5", True, np.bool_(True), [1]])
    def test_int_rejects_non_int(self, bad):
        p = Parameter("n", ParamKind.INT)
        with pytest.raises(ValidationError):
            p.set(bad)

    def test_float_accepts_int_and_float(self):
        p = Parameter("x", ParamKind.FLOAT)
        p.set(2)
        assert p.value == 2.0 and type(p.value) is float
        p.set(np.float64(3.5))
        assert p.value == 3.5 and type(p.value) is float

    @pytest.mark.parametrize("bad", ["1.0", True, [1.0]])
    def test_float_rejects_non_number(self, bad):
        p = Parameter("x", ParamKind.FLOAT)
        with pytest.raises(ValidationError):
            p.set(bad)

    def test_bool_accepts_only_bool(self):
        p = Parameter("flag", ParamKind.BOOL, True)
        assert p.value is True
        p.set(np.bool_(False))
        assert p.value is False and type(p.value) is bool
        with pytest.raises(ValidationError):
            p.set(1)

    def test_str_accepts_only_str(self):
        p = Parameter("s", ParamKind.STR, "abc")
        assert p.value == "abc"
        with pytest.raises(ValidationError):
            p.set(3)

    def test_choice_enforces_membership(self):
        p = Parameter("c", ParamKind.CHOICE, "a", choices=["a", "b"])
        p.set("b")
        assert p.value == "b"
        with pytest.raises(ValidationError):
            p.set("z")

    def test_choice_requires_choices(self):
        with pytest.raises(ValidationError):
            Parameter("c", ParamKind.CHOICE, "a")

    def test_failed_set_leaves_value_untouched(self):
        p = Parameter("n", ParamKind.INT, 3, minimum=0, maximum=10)
        with pytest.raises(ValidationError):
            p.set(99)
        assert p.value == 3

    def test_min_max_enforced(self):
        p = Parameter("n", ParamKind.INT, minimum=0, maximum=10)
        p.set(0)
        p.set(10)
        with pytest.raises(ValidationError):
            p.set(-1)
        with pytest.raises(ValidationError):
            p.set(11)

    def test_float_bounds(self):
        p = Parameter("x", ParamKind.FLOAT, minimum=0.0, maximum=1.0)
        with pytest.raises(ValidationError):
            p.set(1.5)

    def test_step_is_a_hint_not_enforced(self):
        p = Parameter("x", ParamKind.FLOAT, step=0.5)
        p.set(0.3)  # widget-enforced only
        assert p.value == 0.3

    def test_label_defaults_to_titlecased_name(self):
        assert Parameter("buffer_size", ParamKind.INT).label == "Buffer Size"
        assert Parameter("n", ParamKind.INT, label="N pts").label == "N pts"

    def test_pickable_defaults_off(self):
        assert Parameter("x", ParamKind.STR).pickable is False
        assert Parameter("x", ParamKind.STR, pickable=True).pickable is True


# ---------------------------------------------------------------------------
# RANGE / MULTICHOICE shapes
# ---------------------------------------------------------------------------


class TestDoc:
    def test_doc_defaults_to_empty(self):
        assert Parameter("n", ParamKind.INT, 5).doc == ""

    def test_doc_round_trips_the_kwarg(self):
        p = Parameter("n", ParamKind.INT, 5, doc="How many.")
        assert p.doc == "How many."


class TestRangeShape:
    def test_range_is_inclusive_pair(self):
        p = Parameter("window", ParamKind.RANGE, (1, 5))
        assert p.value == (1, 5)
        assert isinstance(p.value, tuple)

    def test_range_accepts_list_and_normalizes_to_tuple(self):
        p = Parameter("window", ParamKind.RANGE, [1.0, 2.5])
        assert p.value == (1.0, 2.5)

    def test_range_rejects_wrong_length(self):
        with pytest.raises(ValidationError):
            Parameter("w", ParamKind.RANGE, (1, 2, 3))

    def test_range_rejects_lo_gt_hi(self):
        with pytest.raises(ValidationError):
            Parameter("w", ParamKind.RANGE, (5, 1))

    def test_range_rejects_non_numeric_endpoints(self):
        with pytest.raises(ValidationError):
            Parameter("w", ParamKind.RANGE, ("a", "b"))
        with pytest.raises(ValidationError):
            Parameter("w", ParamKind.RANGE, (True, False))

    def test_range_bounds_apply_per_endpoint(self):
        p = Parameter("w", ParamKind.RANGE, minimum=0, maximum=10)
        p.set((0, 10))
        with pytest.raises(ValidationError):
            p.set((-1, 5))
        with pytest.raises(ValidationError):
            p.set((0, 11))

    def test_range_preserves_int_endpoints(self):
        p = Parameter("w", ParamKind.RANGE, (np.int64(2), np.int64(9)))
        lo, hi = p.value
        assert type(lo) is int and type(hi) is int


class TestIntrangeShape:
    def test_intrange_is_inclusive_int_pair(self):
        p = Parameter("window", ParamKind.INTRANGE, (1, 5))
        assert p.value == (1, 5)
        assert isinstance(p.value, tuple)
        assert all(type(v) is int for v in p.value)

    def test_intrange_rejects_floats(self):
        with pytest.raises(ValidationError):
            Parameter("w", ParamKind.INTRANGE, (1.0, 5.0))

    def test_intrange_keeps_numpy_ints_as_int(self):
        p = Parameter("w", ParamKind.INTRANGE, (np.int64(2), np.int64(9)))
        lo, hi = p.value
        assert type(lo) is int and type(hi) is int

    def test_intrange_rejects_bool_endpoints(self):
        with pytest.raises(ValidationError):
            Parameter("w", ParamKind.INTRANGE, (True, False))

    def test_intrange_rejects_wrong_length(self):
        with pytest.raises(ValidationError):
            Parameter("w", ParamKind.INTRANGE, (1, 2, 3))

    def test_intrange_rejects_lo_gt_hi(self):
        with pytest.raises(ValidationError):
            Parameter("w", ParamKind.INTRANGE, (5, 1))

    def test_intrange_bounds_apply_per_endpoint(self):
        p = Parameter("w", ParamKind.INTRANGE, minimum=0, maximum=10)
        p.set((0, 10))
        with pytest.raises(ValidationError):
            p.set((-1, 5))
        with pytest.raises(ValidationError):
            p.set((0, 11))

    def test_intrange_freeze(self):
        ps = ParameterSet([Parameter("w", ParamKind.INTRANGE, (1, 5), unit="R_sun")])
        frozen = ps.freeze()
        assert frozen == {"w": {"value": [1, 5], "unit": "R_sun"}}

    def test_intrange_is_blank_when_none(self):
        assert Parameter("w", ParamKind.INTRANGE).is_blank


class TestIntvectorShape:
    def _p(self, value=(1, 2, 3), **kw):
        return Parameter(
            "idx", ParamKind.INTVECTOR, value, length=3,
            component_labels=("i", "j", "k"), **kw,
        )

    def test_accepts_int_and_numpy_int_components(self):
        p = self._p((np.int64(4), 5, np.int32(6)))
        assert p.value == (4, 5, 6)
        assert all(type(v) is int for v in p.value)

    def test_rejects_bool_float_and_wrong_length(self):
        with pytest.raises(ValidationError):
            self._p((True, 2, 3))
        with pytest.raises(ValidationError):
            self._p((1.0, 2, 3))
        with pytest.raises(ValidationError):
            self._p((1, 2))

    def test_string_parse(self):
        p = self._p()
        p.set("1, 2, 3")
        assert p.value == (1, 2, 3)
        assert all(type(v) is int for v in p.value)
        with pytest.raises(ValidationError):
            p.set("1.5, 2, 3")

    def test_length_required(self):
        with pytest.raises(ValidationError, match="positive length"):
            Parameter("idx", ParamKind.INTVECTOR, (1, 2, 3))

    def test_component_labels_length_checked(self):
        with pytest.raises(ValidationError):
            Parameter(
                "idx", ParamKind.INTVECTOR, (1, 2, 3), length=3,
                component_labels=("i", "j"),
            )

    def test_length_rejected_on_other_kinds(self):
        with pytest.raises(ValidationError):
            Parameter("n", ParamKind.INT, 1, length=3)

    def test_bounds_apply_per_component(self):
        p = self._p(minimum=0, maximum=5)
        with pytest.raises(ValidationError):
            p.set((0, 6, 0))

    def test_to_plain_is_a_list(self):
        frozen = ParameterSet([self._p((4, 5, 6))]).freeze()
        assert frozen == {"idx": [4, 5, 6]}

    def test_is_portable(self):
        assert ParamKind.INTVECTOR in PORTABLE_KINDS


class TestMultichoiceShape:
    def test_value_is_a_set_over_choices(self):
        p = Parameter(
            "target",
            ParamKind.MULTICHOICE,
            {"values"},
            choices=["values", "scale_r", "scale_theta"],
        )
        assert p.value == {"values"}
        assert isinstance(p.value, set)

    def test_accepts_any_iterable(self):
        p = Parameter("t", ParamKind.MULTICHOICE, choices=["a", "b", "c"])
        p.set(["a", "c"])
        assert p.value == {"a", "c"}

    def test_rejects_non_members(self):
        p = Parameter("t", ParamKind.MULTICHOICE, choices=["a", "b"])
        with pytest.raises(ValidationError):
            p.set({"a", "z"})

    def test_rejects_bare_string(self):
        p = Parameter("t", ParamKind.MULTICHOICE, choices=["a", "b"])
        with pytest.raises(ValidationError):
            p.set("a")

    def test_empty_set_is_legal_and_not_blank(self):
        p = Parameter("t", ParamKind.MULTICHOICE, set(), choices=["a"])
        assert p.value == set()
        assert not p.is_blank


# ---------------------------------------------------------------------------
# COLORMAP kind (replaces the CHOICE + choice_groups grouped-picker
# encoding)
# ---------------------------------------------------------------------------


class TestColormapKind:
    def test_accepts_a_known_name(self):
        p = Parameter("cmap", ParamKind.COLORMAP, "viridis")
        assert p.value == "viridis"

    def test_accepts_the_legacy_r_suffixed_twin(self):
        p = Parameter("cmap", ParamKind.COLORMAP, "viridis")
        p.set("viridis_r")
        assert p.value == "viridis_r"

    def test_rejects_an_unknown_name(self):
        with pytest.raises(ValidationError):
            Parameter("cmap", ParamKind.COLORMAP, "not-a-real-colormap")

    def test_rejects_non_str(self):
        with pytest.raises(ValidationError):
            Parameter("cmap", ParamKind.COLORMAP, 3)

    def test_accepts_a_custom_name_verbatim(self):
        p = Parameter("cmap", ParamKind.COLORMAP, "viridis")
        p.set("@my map")
        assert p.value == "@my map"
        p.set("@missing_from_every_library")
        assert p.value == "@missing_from_every_library"

    @pytest.mark.parametrize("bad", ["@", "@  "])
    def test_rejects_a_bare_prefix(self, bad):
        with pytest.raises(ValidationError):
            Parameter("cmap", ParamKind.COLORMAP, bad)

    def test_stock_behavior_is_unchanged(self):
        p = Parameter("cmap", ParamKind.COLORMAP, "plasma")
        with pytest.raises(ValidationError):
            p.set("viridis_r_r_nope")

    def test_none_is_blank(self):
        p = Parameter("cmap", ParamKind.COLORMAP)
        assert p.value is None
        assert p.is_blank


# ---------------------------------------------------------------------------
# VECTOR shape
# ---------------------------------------------------------------------------


class TestVectorShape:
    def test_accepts_a_tuple(self):
        p = Parameter("v", ParamKind.VECTOR, (1.0, 2.0, 3.0), length=3)
        assert p.value == (1.0, 2.0, 3.0)
        assert isinstance(p.value, tuple)

    def test_accepts_a_list_and_normalizes_to_tuple(self):
        p = Parameter("v", ParamKind.VECTOR, [1, 2, 3], length=3)
        assert p.value == (1.0, 2.0, 3.0)

    def test_accepts_an_ndarray(self):
        p = Parameter("v", ParamKind.VECTOR, np.array([1.0, 2.0, 3.0]), length=3)
        assert p.value == (1.0, 2.0, 3.0)

    def test_parses_a_legacy_comma_separated_string(self):
        p = Parameter("v", ParamKind.VECTOR, "1, 2, 3", length=3)
        assert p.value == (1.0, 2.0, 3.0)

    def test_parses_a_space_separated_string(self):
        p = Parameter("v", ParamKind.VECTOR, "1 2 3", length=3)
        assert p.value == (1.0, 2.0, 3.0)

    def test_malformed_string_raises(self):
        with pytest.raises(ValidationError):
            Parameter("v", ParamKind.VECTOR, "1,2", length=3)

    def test_wrong_length_sequence_raises(self):
        with pytest.raises(ValidationError):
            Parameter("v", ParamKind.VECTOR, (1.0, 2.0), length=3)

    def test_non_numeric_component_raises(self):
        with pytest.raises(ValidationError):
            Parameter("v", ParamKind.VECTOR, (1.0, "x", 3.0), length=3)

    def test_bool_component_rejected(self):
        with pytest.raises(ValidationError):
            Parameter("v", ParamKind.VECTOR, (1.0, True, 3.0), length=3)

    def test_non_sequence_value_raises(self):
        with pytest.raises(ValidationError):
            Parameter("v", ParamKind.VECTOR, 3.0, length=3)

    def test_scalar_bounds_apply_per_component(self):
        p = Parameter("v", ParamKind.VECTOR, length=3, minimum=0.0, maximum=10.0)
        p.set((0.0, 5.0, 10.0))
        with pytest.raises(ValidationError):
            p.set((-1.0, 0.0, 0.0))
        with pytest.raises(ValidationError):
            p.set((0.0, 0.0, 11.0))

    def test_freeze_is_a_plain_list(self):
        ps = ParameterSet([Parameter("v", ParamKind.VECTOR, (1.0, 2.0, 3.0), length=3)])
        assert ps.freeze() == {"v": [1.0, 2.0, 3.0]}

    def test_unit_rejected(self):
        with pytest.raises(ValidationError):
            Parameter("v", ParamKind.VECTOR, length=3, unit="R_sun")

    def test_length_required(self):
        with pytest.raises(ValidationError):
            Parameter("v", ParamKind.VECTOR, (1.0, 2.0, 3.0))

    def test_length_must_be_positive(self):
        with pytest.raises(ValidationError):
            Parameter("v", ParamKind.VECTOR, length=0)

    def test_length_rejected_on_non_vector_kind(self):
        with pytest.raises(ValidationError):
            Parameter("n", ParamKind.INT, 1, length=3)

    def test_component_labels_must_match_length(self):
        with pytest.raises(ValidationError):
            Parameter("v", ParamKind.VECTOR, length=3, component_labels=("x", "y"))

    def test_component_units_must_match_length(self):
        with pytest.raises(ValidationError):
            Parameter(
                "v",
                ParamKind.VECTOR,
                length=3,
                component_units=("R_sun", "rad"),
            )

    def test_blank_is_none(self):
        p = Parameter("v", ParamKind.VECTOR, length=3)
        assert p.is_blank
        assert p.value is None

    def test_forwarded_value_is_the_plain_tuple(self):
        p = Parameter("v", ParamKind.VECTOR, (1.0, 2.0, 3.0), length=3)
        assert p.forwarded_value() == (1.0, 2.0, 3.0)

    def test_lock_rejected_on_vector(self):
        with pytest.raises(ValidationError):
            Parameter("v", ParamKind.VECTOR, length=3, lock=True)


# ---------------------------------------------------------------------------
# Blank semantics
# ---------------------------------------------------------------------------


class TestBlankSemantics:
    def test_none_is_blank_for_every_kind(self):
        for kind in (
            ParamKind.INT,
            ParamKind.FLOAT,
            ParamKind.BOOL,
            ParamKind.STR,
            ParamKind.PATH,
            ParamKind.RANGE,
        ):
            assert Parameter("p", kind).is_blank

    def test_empty_str_is_blank(self):
        p = Parameter("s", ParamKind.STR, "")
        assert p.is_blank
        p.set("x")
        assert not p.is_blank

    def test_path_behaves_like_str(self):
        p = Parameter("f", ParamKind.PATH, "")
        assert p.is_blank
        p.set("/data/rho002.hdf")
        assert not p.is_blank
        assert p.value == "/data/rho002.hdf"
        with pytest.raises(ValidationError):
            p.set(3)

    def test_set_none_blanks(self):
        p = Parameter("n", ParamKind.INT, 5)
        p.set(None)
        assert p.is_blank

    def test_blank_dropped_from_forwarded(self):
        ps = ParameterSet(
            [
                Parameter("kept", ParamKind.INT, 1),
                Parameter("blank_int", ParamKind.INT),
                Parameter("blank_str", ParamKind.STR, ""),
            ]
        )
        assert ps.forwarded() == {"kept": 1}


# ---------------------------------------------------------------------------
# Wired values (SCHEMA § parameter ports)
# ---------------------------------------------------------------------------


class TestWiredValues:
    def test_set_wired_makes_value_and_effective_return_it(self):
        p = Parameter("r", ParamKind.FLOAT, 30.0)
        p.set_wired(7.5)
        assert p.is_wired
        assert p.value == 7.5
        assert p.effective == 7.5
        assert p._value == 30.0  # the stored value is untouched

    def test_is_blank_false_while_wired(self):
        p = Parameter("r", ParamKind.FLOAT)  # blank _value
        assert p.is_blank
        p.set_wired(1.0)
        assert not p.is_blank

    def test_clear_wired_reverts_to_value(self):
        p = Parameter("r", ParamKind.FLOAT, 30.0)
        p.set_wired(7.5)
        p.clear_wired()
        assert not p.is_wired
        assert p.value == 30.0

    def test_clear_wired_is_a_no_op_when_unwired(self):
        p = Parameter("r", ParamKind.FLOAT, 30.0)
        p.clear_wired()  # must not raise
        assert not p.is_wired

    def test_set_wired_validates_bounds(self):
        p = Parameter("r", ParamKind.FLOAT, 1.0, minimum=0.0, maximum=10.0)
        with pytest.raises(ValidationError):
            p.set_wired(20.0)
        assert not p.is_wired

    def test_set_wired_never_fires_the_change_hook(self):
        seen = []
        ps = ParameterSet([Parameter("r", ParamKind.FLOAT, 1.0)])
        ps.on_change(lambda param: seen.append(param.name))
        ps["r"].set_wired(5.0)
        assert seen == []

    def test_set_wired_rejects_button(self):
        p = Parameter("export", ParamKind.BUTTON)
        with pytest.raises(ValidationError):
            p.set_wired(1)

    def test_forwarded_value_reflects_wired(self):
        p = Parameter("r", ParamKind.FLOAT, 1.0, unit="R_sun")
        p.set_wired(7.5)
        q = p.forwarded_value()
        assert isinstance(q, u.Quantity)
        assert q.unit == u.R_sun
        assert q.value == 7.5

    def test_forwarded_admits_wired_disabled_param(self):
        """A wired (disabled) declared param is still forwarded --
        else a materializer would lose the kwarg while its drive port
        is connected."""
        ps = ParameterSet([Parameter("r", ParamKind.FLOAT, 1.0)])
        ps.disable(["r"])
        ps["r"].set_wired(9.0)
        assert ps.forwarded() == {"r": 9.0}

    def test_forwarded_excludes_disabled_unwired_param(self):
        ps = ParameterSet([Parameter("r", ParamKind.FLOAT, 1.0)])
        ps.disable(["r"])
        assert ps.forwarded() == {}

    def test_wired_names(self):
        ps = ParameterSet(
            [Parameter("r", ParamKind.FLOAT, 1.0), Parameter("n", ParamKind.INT, 1)]
        )
        ps["r"].set_wired(2.0)
        assert ps.wired_names() == ("r",)

    def test_port_true_on_non_portable_kind_raises(self):
        with pytest.raises(ValidationError):
            Parameter("s", ParamKind.STR, "x", port=True)

    def test_port_true_on_portable_kind_ok(self):
        p = Parameter("r", ParamKind.FLOAT, 1.0, port=True)
        assert p.port is True

    def test_port_defaults_to_none(self):
        p = Parameter("r", ParamKind.FLOAT, 1.0)
        assert p.port is None

    def test_port_false_allowed_on_any_kind(self):
        p = Parameter("s", ParamKind.STR, "x", port=False)
        assert p.port is False


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------


class TestUnits:
    def test_forwarded_value_is_quantity_in_chosen_unit(self):
        p = Parameter("r", ParamKind.FLOAT, 30.0, unit="R_sun")
        q = p.forwarded_value()
        assert isinstance(q, u.Quantity)
        assert q.unit == u.R_sun
        assert q.value == 30.0

    def test_range_forwards_as_quantity_pair(self):
        p = Parameter("window", ParamKind.RANGE, (1.0, 30.0), unit="R_sun")
        q = p.forwarded_value()
        assert isinstance(q, u.Quantity)
        assert q.unit == u.R_sun
        assert list(q.value) == [1.0, 30.0]

    def test_no_unit_forwards_plain(self):
        p = Parameter("n", ParamKind.INT, 4)
        assert p.forwarded_value() == 4

    def test_unit_defaults_to_first_unit_choice(self):
        p = Parameter("r", ParamKind.FLOAT, 1.0, unit_choices=["R_sun", "km"])
        assert p.unit == "R_sun"

    def test_set_unit_validates_against_unit_choices(self):
        p = Parameter("r", ParamKind.FLOAT, 1.0, unit_choices=["R_sun", "km"])
        p.set_unit("km")
        assert p.forwarded_value().unit == u.km
        with pytest.raises(ValidationError):
            p.set_unit("deg")

    def test_unit_must_parse(self):
        with pytest.raises(ValidationError):
            Parameter("r", ParamKind.FLOAT, 1.0, unit="not_a_unit")

    def test_unit_rejected_on_non_numeric_kinds(self):
        with pytest.raises(ValidationError):
            Parameter("s", ParamKind.STR, "x", unit="km")


# ---------------------------------------------------------------------------
# BUTTON
# ---------------------------------------------------------------------------


class TestButton:
    def test_button_holds_no_value(self):
        p = Parameter("export", ParamKind.BUTTON)
        assert p.value is None
        with pytest.raises(ValidationError):
            p.set(1)

    def test_button_rejects_initial_value(self):
        with pytest.raises(ValidationError):
            Parameter("export", ParamKind.BUTTON, 1)

    def test_button_excluded_from_forwarded_and_freeze(self):
        ps = ParameterSet(
            [
                Parameter("n", ParamKind.INT, 3),
                Parameter("export", ParamKind.BUTTON),
            ]
        )
        assert ps.forwarded() == {"n": 3}
        assert ps.freeze() == {"n": 3}

    def test_button_forwarded_value_raises(self):
        p = Parameter("export", ParamKind.BUTTON)
        with pytest.raises(ValidationError):
            p.forwarded_value()


# ---------------------------------------------------------------------------
# ParameterSet: layers, passthrough inference, sparse override
# ---------------------------------------------------------------------------


class TestPassthrough:
    ENGINE_DEFAULTS = {
        "cubic_": True,
        "maxiter": 100,
        "ds_min_": 0.001,
        "mode": "fast",
    }

    def make(self) -> ParameterSet:
        ps = ParameterSet([Parameter("n", ParamKind.INT, 10)])
        ps.seed_passthrough(dict(self.ENGINE_DEFAULTS))
        return ps

    def test_kind_inference(self):
        ps = self.make()
        assert ps["cubic_"].kind is ParamKind.BOOL  # bool BEFORE int
        assert ps["maxiter"].kind is ParamKind.INT
        assert ps["ds_min_"].kind is ParamKind.FLOAT
        assert ps["mode"].kind is ParamKind.STR

    def test_numpy_scalar_defaults_infer(self):
        ps = ParameterSet()
        ps.seed_passthrough(
            {"b": np.bool_(True), "i": np.int32(2), "f": np.float64(0.5)}
        )
        assert ps["b"].kind is ParamKind.BOOL
        assert ps["i"].kind is ParamKind.INT
        assert ps["f"].kind is ParamKind.FLOAT

    def test_uninferable_default_raises(self):
        ps = ParameterSet()
        with pytest.raises(ValidationError):
            ps.seed_passthrough({"bad": [1, 2]})

    def test_seeded_values_match_defaults(self):
        ps = self.make()
        assert ps["maxiter"].value == 100
        assert ps["cubic_"].value is True

    def test_unchanged_entries_not_forwarded(self):
        ps = self.make()
        assert ps.forwarded() == {"n": 10}

    def test_changed_entry_forwarded_sparse(self):
        ps = self.make()
        ps.set("maxiter", 500)
        assert ps.forwarded() == {"n": 10, "maxiter": 500}

    def test_direct_parameter_set_also_marks_changed(self):
        ps = self.make()
        ps["ds_min_"].set(0.01)
        assert ps.is_changed("ds_min_")
        assert ps.forwarded() == {"n": 10, "ds_min_": 0.01}

    def test_setting_to_same_value_still_counts_as_changed(self):
        ps = self.make()
        ps.set("maxiter", 100)  # user touched it: pinned from now on
        assert "maxiter" in ps.forwarded()

    def test_name_collision_raises(self):
        ps = self.make()
        with pytest.raises(ValidationError):
            ps.seed_passthrough({"n": 1})

    def test_layers_and_iteration_order(self):
        ps = self.make()
        assert [p.name for p in ps.declared] == ["n"]
        assert [p.name for p in ps.passthrough] == list(self.ENGINE_DEFAULTS)
        assert [p.name for p in ps] == ["n"] + list(self.ENGINE_DEFAULTS)

    def test_mapping_surface(self):
        ps = self.make()
        assert "maxiter" in ps
        assert "nope" not in ps
        assert len(ps) == 5
        with pytest.raises(KeyError):
            ps["nope"]

    def test_duplicate_declared_name_raises(self):
        with pytest.raises(ValidationError):
            ParameterSet(
                [
                    Parameter("n", ParamKind.INT, 1),
                    Parameter("n", ParamKind.INT, 2),
                ]
            )


# ---------------------------------------------------------------------------
# disable / enable (port shadowing)
# ---------------------------------------------------------------------------


class TestPortShadowing:
    def make(self) -> ParameterSet:
        return ParameterSet(
            [
                Parameter("n", ParamKind.INT, 100),
                Parameter("r", ParamKind.FLOAT, 1.05),
                Parameter("buffer_size", ParamKind.INT, 10000),
            ]
        )

    def test_disabled_excluded_from_forwarded(self):
        ps = self.make()
        ps.disable(["n", "r"])  # lps port connected
        assert ps.forwarded() == {"buffer_size": 10000}
        assert not ps["n"].enabled

    def test_enable_restores(self):
        ps = self.make()
        ps.disable(["n", "r"])
        ps.enable(["n", "r"])
        assert ps.forwarded() == {"n": 100, "r": 1.05, "buffer_size": 10000}

    def test_single_name_tuple_accepted(self):
        ps = self.make()
        ps.disable(("n",))
        assert "n" not in ps.forwarded()

    def test_disabled_still_included_in_freeze(self):
        # A port-shadowed value is the user's own prior entry
        # -- it survives save/load even while its port stays wired.
        ps = self.make()
        ps.disable(["n"])
        assert ps.freeze()["n"] == 100

    def test_disabled_passthrough_excluded(self):
        ps = self.make()
        ps.seed_passthrough({"ds_": 0.1})
        ps.set("ds_", 0.2)
        ps.disable(["ds_"])
        assert "ds_" not in ps.forwarded()

    def test_unknown_name_raises(self):
        ps = self.make()
        with pytest.raises(KeyError):
            ps.disable(["nope"])


# ---------------------------------------------------------------------------
# freeze
# ---------------------------------------------------------------------------


class TestFreeze:
    def make(self) -> ParameterSet:
        ps = ParameterSet(
            [
                Parameter("n", ParamKind.INT, 50),
                Parameter("r", ParamKind.FLOAT, 30.0, unit="R_sun"),
                Parameter("window", ParamKind.RANGE, (1.0, 2.5), unit="R_sun"),
                Parameter(
                    "target",
                    ParamKind.MULTICHOICE,
                    {"scale_r", "values"},
                    choices=["values", "scale_r", "scale_theta"],
                ),
                Parameter("mode", ParamKind.CHOICE, "fast", choices=["fast", "slow"]),
                Parameter("note", ParamKind.STR),  # blank
                Parameter("go", ParamKind.BUTTON),
            ]
        )
        ps.seed_passthrough({"cubic_": True, "ds_min_": 0.001})
        ps.set("ds_min_", 0.01)
        return ps

    def test_freeze_is_plain_data(self):
        frozen = self.make().freeze()
        assert frozen == {
            "n": 50,
            "r": {"value": 30.0, "unit": "R_sun"},
            "window": {"value": [1.0, 2.5], "unit": "R_sun"},
            "target": ["values", "scale_r"],  # ordered by choices
            "mode": "fast",
            "ds_min_": 0.01,
        }

    def test_freeze_yaml_round_trip(self):
        import yaml

        frozen = self.make().freeze()
        assert yaml.safe_load(yaml.safe_dump(frozen)) == frozen

    def test_freeze_writes_null_for_a_blanked_non_blank_default(self):
        p = Parameter("n", ParamKind.INT, 50)
        p.set(None)
        ps = ParameterSet([p])
        assert ps.freeze() == {"n": None}

    def test_freeze_writes_unit_bearing_null_for_a_blanked_non_blank_default(self):
        p = Parameter("r", ParamKind.FLOAT, 30.0, unit="R_sun")
        p.set(None)
        ps = ParameterSet([p])
        assert ps.freeze() == {"r": {"value": None, "unit": "R_sun"}}

    def test_freeze_omits_a_blank_param_whose_default_is_also_blank(self):
        p = Parameter("note", ParamKind.STR)  # default "", already blank
        ps = ParameterSet([p])
        assert ps.freeze() == {}

    def test_freeze_excludes_wired_value(self):
        """A wired param's *stored* value freezes, never the live
        wired one (SCHEMA § parameter ports)."""
        p = Parameter("r", ParamKind.FLOAT, 30.0)
        p.set_wired(999.0)
        ps = ParameterSet([p])
        assert ps.freeze() == {"r": 30.0}

    def test_freeze_omits_blank_default_even_while_wired(self):
        """A never-set (constructor-default-blank) param stays omitted
        from freeze while wired -- the wired value is presentation/
        evaluation only, never the persisted identity."""
        p = Parameter("r", ParamKind.FLOAT)  # blank default
        p.set_wired(999.0)
        ps = ParameterSet([p])
        assert ps.freeze() == {}

    def test_fresh_file_node_freeze_is_unchanged(self):
        """A fresh node's freeze carries every non-blank declared
        value, default or not (freeze is round-trip fidelity, not a
        diff against the constructor).  The File primitive is gone --
        any Reader node exercises the same ``_FileSourceMixin``
        surface.  Directory sets adds the directory group's own
        non-blank defaults (``pattern``/
        ``sequence_scale``/``dt``/``ratio``/``time_mode``) to every HDF-backed
        reader's freeze, whether or not ``source == "directory"``."""
        from _pva.base.nodes.readers import MASFileNode

        node = MASFileNode()
        # "variable" is a blank CHOICE (default None) -- omitted.
        assert node.params.freeze() == {
            "source": "path",
            "pattern": "{var}{seq:03d}.h5",
            "sequence_scale": "linear",
            "dt": {"value": 1.0, "unit": "FNORMT"},
            "ratio": 2.0,
            "time_mode": "index",
        }


class TestParameterDefault:
    """:attr:`Parameter.default` -- the validated constructor value,
    captured once and never mutated."""

    def test_default_equals_constructor_value(self):
        p = Parameter("r", ParamKind.FLOAT, 30.0, unit="R_sun")
        assert p.default == 30.0

    def test_default_survives_set(self):
        p = Parameter("n", ParamKind.INT, 50)
        p.set(75)
        assert p.value == 75
        assert p.default == 50

    def test_default_survives_blanking(self):
        p = Parameter("n", ParamKind.INT, 50)
        p.set(None)
        assert p.value is None
        assert p.default == 50

    def test_default_is_blank_for_a_blank_constructor_value(self):
        p = Parameter("note", ParamKind.STR)
        assert p.default is None

    def test_default_not_touched_by_set_derived(self):
        p = Parameter("n", ParamKind.INT, 50)
        p.set_derived(999)
        assert p.default == 50
        assert p.derived == 999


# ---------------------------------------------------------------------------
# copy_values_from (the shallow-copy pathway)
# ---------------------------------------------------------------------------


class TestCopyValuesFrom:
    def make_pair(self) -> tuple[ParameterSet, ParameterSet]:
        def build() -> ParameterSet:
            ps = ParameterSet(
                [
                    Parameter("n", ParamKind.INT, 10),
                    Parameter("r", ParamKind.FLOAT, 1.0, unit_choices=["R_sun", "km"]),
                    Parameter(
                        "target",
                        ParamKind.MULTICHOICE,
                        {"values"},
                        choices=["values", "scale_r"],
                    ),
                    Parameter("go", ParamKind.BUTTON),
                ]
            )
            ps.seed_passthrough({"cubic_": True, "ds_min_": 0.001})
            return ps

        return build(), build()

    def test_declared_values_units_enabled_copied(self):
        src, dst = self.make_pair()
        src.set("n", 42)
        src["r"].set_unit("km")
        src.set("r", 7.5)
        src.disable(["n"])
        dst.copy_values_from(src)
        assert dst["n"].value == 42 and not dst["n"].enabled
        assert dst["r"].value == 7.5 and dst["r"].unit == "km"

    def test_multichoice_copies_a_fresh_set(self):
        src, dst = self.make_pair()
        src.set("target", {"values", "scale_r"})
        dst.copy_values_from(src)
        assert dst["target"].value == {"values", "scale_r"}
        assert dst["target"].value is not src["target"].value

    def test_passthrough_copies_only_user_changed(self):
        src, dst = self.make_pair()
        src.set("ds_min_", 0.5)
        dst.copy_values_from(src)
        assert dst.is_changed("ds_min_") and dst["ds_min_"].value == 0.5
        assert not dst.is_changed("cubic_")
        assert dst.forwarded()["ds_min_"] == 0.5
        assert "cubic_" not in dst.forwarded()

    def test_button_entries_skipped(self):
        src, dst = self.make_pair()
        dst.copy_values_from(src)  # must not raise on the BUTTON entry
        assert dst["go"].value is None

    def test_missing_names_on_source_skipped(self):
        _src, dst = self.make_pair()
        bare = ParameterSet([Parameter("n", ParamKind.INT, 3)])
        dst.copy_values_from(bare)
        assert dst["n"].value == 3
        assert dst["r"].value == 1.0  # untouched

    def test_default_copied(self):
        """The clone path must not leave a stale constructor
        default behind -- ``copy_values_from`` overwrites the
        destination's ``default`` with the source's."""
        src, dst = self.make_pair()
        dst["n"].default = -999  # simulate a stale/mismatched default
        dst.copy_values_from(src)
        assert dst["n"].default == src["n"].default == 10

    def test_copy_values_from_copies_stored_value_not_wired(self):
        """``copy_values_from`` reads ``_value``, not the wired-aware
        ``value`` -- a wired source's clone gets its stored value, not
        whatever is live on the drive port."""
        src, dst = self.make_pair()
        src["n"].set(42)
        src["n"].set_wired(999)
        dst.copy_values_from(src)
        assert dst["n"].value == 42
        assert not dst["n"].is_wired


# ---------------------------------------------------------------------------
# Change hook
# ---------------------------------------------------------------------------


class TestChangeHook:
    def test_hook_fires_on_set(self):
        seen = []
        ps = ParameterSet([Parameter("n", ParamKind.INT, 1)])
        ps.on_change(seen.append)
        ps.set("n", 2)
        assert [p.name for p in seen] == ["n"]
        assert seen[0].value == 2

    def test_hook_fires_on_direct_parameter_set(self):
        seen = []
        ps = ParameterSet([Parameter("n", ParamKind.INT, 1)])
        ps.on_change(seen.append)
        ps["n"].set(3)
        assert len(seen) == 1

    def test_hook_fires_on_passthrough_and_unit_change(self):
        seen = []
        ps = ParameterSet(
            [Parameter("r", ParamKind.FLOAT, 1.0, unit_choices=["R_sun", "km"])]
        )
        ps.seed_passthrough({"ds_": 0.1})
        ps.on_change(seen.append)
        ps.set("ds_", 0.2)
        ps["r"].set_unit("km")
        assert [p.name for p in seen] == ["ds_", "r"]

    def test_hook_not_fired_on_failed_set(self):
        seen = []
        ps = ParameterSet([Parameter("n", ParamKind.INT, 1, maximum=5)])
        ps.on_change(seen.append)
        with pytest.raises(ValidationError):
            ps.set("n", 99)
        assert seen == []

    def test_hook_is_single_and_clearable(self):
        first, second = [], []
        ps = ParameterSet([Parameter("n", ParamKind.INT, 1)])
        ps.on_change(first.append)
        ps.on_change(second.append)  # replaces
        ps.set("n", 2)
        assert first == [] and len(second) == 1
        ps.on_change(None)
        ps.set("n", 3)
        assert len(second) == 1


# ---------------------------------------------------------------------------
# Width lock (RANGE / INTRANGE)
# ---------------------------------------------------------------------------


class TestLock:
    def test_lock_defaults_off(self):
        assert Parameter("w", ParamKind.RANGE, (0, 10)).lock is False

    def test_lock_rejected_at_construction_on_non_range_kind(self):
        with pytest.raises(ValidationError):
            Parameter("n", ParamKind.INT, 3, lock=True)

    def test_lock_construction_accepted_on_range_kinds(self):
        assert Parameter("w", ParamKind.RANGE, (0, 10), lock=True).lock
        assert Parameter("w", ParamKind.INTRANGE, (0, 10), lock=True).lock

    def test_set_lock_rejected_on_non_range_kind(self):
        p = Parameter("n", ParamKind.INT, 3)
        with pytest.raises(ValidationError):
            p.set_lock(True)

    def test_set_lock_fires_hook_unconditionally(self):
        seen = []
        p = Parameter("w", ParamKind.RANGE, (0, 10))
        p._notify = seen.append
        p.set_lock(True)
        p.set_lock(True)  # same value: still fires
        assert len(seen) == 2

    def test_lock_keeps_width_on_set(self):
        p = Parameter("w", ParamKind.RANGE, (0.0, 10.0), maximum=100.0)
        p.set_lock(True)
        p.set((5.0, 5.0))  # only lo moved (a UI drags lo, hi unmoved)
        assert p.value == (5.0, 15.0)

    def test_lock_keeps_width_on_intrange(self):
        p = Parameter("w", ParamKind.INTRANGE, (0, 10), maximum=100)
        p.set_lock(True)
        p.set((5, 5))
        assert p.value == (5, 15)

    def test_lock_clamps_lo_when_hi_exceeds_maximum(self):
        p = Parameter("w", ParamKind.RANGE, (0.0, 10.0), maximum=12.0)
        p.set_lock(True)
        p.set((8.0, 8.0))  # width 10 -> hi would be 18, beyond maximum
        assert p.value == (2.0, 12.0)

    def test_lock_no_op_when_width_matches(self):
        p = Parameter("w", ParamKind.RANGE, (0.0, 10.0))
        p.set_lock(True)
        p.set((2.0, 12.0))  # already width 10
        assert p.value == (2.0, 12.0)

    def test_lock_ignored_while_off(self):
        p = Parameter("w", ParamKind.RANGE, (0.0, 10.0))
        p.set((2.0, 3.0))  # unlocked: no width coercion
        assert p.value == (2.0, 3.0)

    def test_lock_no_reference_when_blank(self):
        p = Parameter("w", ParamKind.RANGE)
        p.set_lock(True)
        p.set((3.0, 9.0))  # nothing to preserve -- accepted as-is
        assert p.value == (3.0, 9.0)

    def test_copy_values_from_copies_lock(self):
        src = ParameterSet([Parameter("w", ParamKind.RANGE, (0.0, 10.0))])
        src["w"].set_lock(True)
        dst = ParameterSet([Parameter("w", ParamKind.RANGE, (0.0, 1.0))])
        dst.copy_values_from(src)
        assert dst["w"].lock is True
        assert dst["w"].value == (0.0, 10.0)


# ---------------------------------------------------------------------------
# Symmetric ranges (RANGE / INTRANGE)
# ---------------------------------------------------------------------------


class TestSymmetric:
    def test_symmetric_defaults_off(self):
        assert Parameter("w", ParamKind.RANGE, (0, 10)).symmetric is False

    def test_symmetric_rejected_at_construction_on_non_range_kind(self):
        with pytest.raises(ValidationError):
            Parameter("n", ParamKind.INT, 3, symmetric=True)

    def test_symmetric_construction_accepted_on_range_kinds(self):
        assert Parameter("w", ParamKind.RANGE, (0, 10), symmetric=True).symmetric
        assert Parameter("w", ParamKind.INTRANGE, (0, 10), symmetric=True).symmetric

    def test_both_lock_and_symmetric_construction_rejected(self):
        with pytest.raises(ValidationError):
            Parameter("w", ParamKind.RANGE, (0, 10), lock=True, symmetric=True)

    def test_set_symmetric_rejected_on_non_range_kind(self):
        p = Parameter("n", ParamKind.INT, 3)
        with pytest.raises(ValidationError):
            p.set_symmetric(True)

    def test_set_symmetric_fires_hook_unconditionally(self):
        seen = []
        p = Parameter("w", ParamKind.RANGE, (0, 10))
        p._notify = seen.append
        p.set_symmetric(True)
        p.set_symmetric(True)  # same value: still fires
        assert len(seen) == 2

    def test_set_mirrors_low_endpoint_on_range(self):
        p = Parameter("w", ParamKind.RANGE)
        p.set_symmetric(True)
        p.set((3.0, 9.0))
        assert p.value == (-3.0, 3.0)

    def test_set_mirrors_low_endpoint_on_intrange(self):
        p = Parameter("w", ParamKind.INTRANGE)
        p.set_symmetric(True)
        p.set((-4, 1))
        assert p.value == (-4, 4)

    def test_ignored_while_off(self):
        p = Parameter("w", ParamKind.RANGE)
        p.set((3.0, 9.0))  # unsymmetric: no mirroring
        assert p.value == (3.0, 9.0)

    def test_turning_symmetric_on_clears_lock(self):
        p = Parameter("w", ParamKind.RANGE, (0.0, 10.0), lock=True)
        p.set_symmetric(True)
        assert p.symmetric is True
        assert p.lock is False

    def test_turning_lock_on_clears_symmetric(self):
        p = Parameter("w", ParamKind.RANGE, (0.0, 10.0), symmetric=True)
        p.set_lock(True)
        assert p.lock is True
        assert p.symmetric is False

    def test_out_of_bounds_mirrored_pair_raises(self):
        p = Parameter("w", ParamKind.RANGE, minimum=-5.0, maximum=5.0)
        p.set_symmetric(True)
        with pytest.raises(ValidationError):
            p.set((8.0, 0.0))  # mirrors to (-8, 8): outside [-5, 5]

    def test_copy_values_from_copies_symmetric(self):
        src = ParameterSet([Parameter("w", ParamKind.RANGE, (0.0, 10.0))])
        src["w"].set_symmetric(True)
        src["w"].set((4.0, 0.0))  # mirrored to (-4.0, 4.0)
        dst = ParameterSet([Parameter("w", ParamKind.RANGE, (0.0, 1.0))])
        dst.copy_values_from(src)
        assert dst["w"].symmetric is True
        assert dst["w"].value == (-4.0, 4.0)


# ---------------------------------------------------------------------------
# Derived defaults / effective
# ---------------------------------------------------------------------------


class TestDerivedEffective:
    def test_effective_is_value_when_not_blank(self):
        p = Parameter("n", ParamKind.INT, 5)
        p.set_derived(9)
        assert p.effective == 5

    def test_effective_falls_back_to_derived_when_blank(self):
        p = Parameter("n", ParamKind.INT)
        assert p.effective is None
        p.set_derived(9)
        assert p.effective == 9

    def test_explicit_value_wins_over_derived(self):
        p = Parameter("n", ParamKind.INT)
        p.set_derived(9)
        p.set(3)
        assert p.effective == 3

    def test_set_derived_validates_like_set(self):
        p = Parameter("n", ParamKind.INT, minimum=0, maximum=10)
        with pytest.raises(ValidationError):
            p.set_derived(99)
        assert p.derived is None

    def test_set_derived_choice_requires_member(self):
        p = Parameter("c", ParamKind.CHOICE, None, choices=["a", "b"])
        with pytest.raises(ValidationError):
            p.set_derived("zzz")
        p.set_derived("a")
        assert p.derived == "a"

    def test_set_derived_quantities_shape(self):
        fields = (
            Parameter("quantity", ParamKind.CHOICE, "", choices=("", "br")),
            Parameter("unit", ParamKind.STR, ""),
        )
        p = Parameter("q", ParamKind.QUANTITIES, (), fields=fields)
        p.set_derived([{"name": "br", "quantity": "br", "unit": "MAS_b"}])
        assert p.derived == ({"name": "br", "quantity": "br", "unit": "MAS_b"},)
        with pytest.raises(ValidationError):
            p.set_derived([{"name": "br", "quantity": "nope"}])
        with pytest.raises(ValidationError):
            p.set_derived("br")

    def test_set_derived_rejects_button(self):
        p = Parameter("go", ParamKind.BUTTON)
        with pytest.raises(ValidationError):
            p.set_derived(1)

    def test_set_derived_never_notifies(self):
        # Quiet parameter updates: set_derived must never fire the
        # change hook -- refresh_domains runs inside the dirty walk /
        # evaluation pass and the selection-time interface refresh,
        # where notifying would dirty the node mid-pass or on a click.
        seen = []
        p = Parameter("n", ParamKind.INT, 1)
        p._notify = seen.append
        p.set_derived(2)
        p.set_derived(2)  # same value: still quiet
        assert seen == []

    def test_derived_never_appears_in_freeze(self):
        ps = ParameterSet([Parameter("n", ParamKind.INT)])
        ps["n"].set_derived(9)
        assert ps.freeze() == {}  # still blank -- not forwarded at all
        ps.set("n", 3)
        assert ps.freeze() == {"n": 3}  # value only, never the derived


# ---------------------------------------------------------------------------
# Quiet setters: set(notify=False), set_bounds, narrow_choices
# ---------------------------------------------------------------------------


class TestQuietSetters:
    def test_set_notify_false_is_quiet(self):
        seen = []
        p = Parameter("n", ParamKind.INT, 1)
        p._notify = seen.append
        p.set(2, notify=False)
        assert p.value == 2
        assert seen == []

    def test_set_default_still_notifies(self):
        seen = []
        p = Parameter("n", ParamKind.INT, 1)
        p._notify = seen.append
        p.set(2)
        assert seen == [p]

    def test_set_bounds_is_quiet_and_sets_both(self):
        seen = []
        p = Parameter("n", ParamKind.INT, 5)
        p._notify = seen.append
        p.set_bounds(0, 10)
        assert (p.minimum, p.maximum) == (0, 10)
        assert seen == []

    def test_narrow_choices_is_quiet(self):
        seen = []
        p = Parameter("c", ParamKind.CHOICE, "a", choices=["a", "b"])
        p._notify = seen.append
        p.narrow_choices(["a", "c"])
        assert p.choices == ["a", "c"]
        assert seen == []
        assert p.value == "a"  # untouched, even though still valid


class TestChoiceLabels:
    def test_stores_mapping_and_labels_choices(self):
        p = Parameter(
            "c",
            ParamKind.CHOICE,
            "a",
            choices=["a", "b"],
            choice_labels={"a": "Alpha"},
        )
        assert p.choice_labels == {"a": "Alpha"}
        assert p.choice_label("a") == "Alpha"
        assert p.choice_label("b") == "b"  # unmapped: str(choice)

    def test_unset_is_none_and_labels_with_str(self):
        p = Parameter("c", ParamKind.CHOICE, "a", choices=["a", "b"])
        assert p.choice_labels is None
        assert p.choice_label("a") == "a"

    def test_non_choice_kind_rejected(self):
        with pytest.raises(ValidationError, match="choice_labels"):
            Parameter("m", ParamKind.MULTICHOICE, choices=["a"], choice_labels={"a": "A"})
        with pytest.raises(ValidationError, match="choice_labels"):
            Parameter("n", ParamKind.INT, 1, choice_labels={"a": "A"})

    def test_stray_key_rejected(self):
        with pytest.raises(ValidationError, match="'z'"):
            Parameter(
                "c", ParamKind.CHOICE, "a", choices=["a", "b"], choice_labels={"z": "Z"}
            )

    def test_narrow_choices_keeps_labels(self):
        p = Parameter(
            "c", ParamKind.CHOICE, "a", choices=["a", "b"], choice_labels={"a": "Alpha"}
        )
        p.narrow_choices(["a", "c"])
        assert p.choice_labels == {"a": "Alpha"}


# ---------------------------------------------------------------------------
# unit_choices=[] is invalid
# ---------------------------------------------------------------------------


def test_empty_unit_choices_raises():
    with pytest.raises(ValidationError):
        Parameter("r", ParamKind.FLOAT, 1.0, unit_choices=[])


# ---------------------------------------------------------------------------
# copy_values_from admits an out-of-domain CHOICE, like the session loader
# ---------------------------------------------------------------------------


def test_copy_values_from_admits_out_of_domain_choice():
    src = ParameterSet(
        [Parameter("target", ParamKind.CHOICE, "br", choices=["br", "bt", "bp"])]
    )
    # A fresh copy's CHOICE domain may be narrower (e.g. a payload-
    # derived Reader target list re-derives lazily) -- the value must
    # still be admitted, mirroring the session loader's own leniency.
    dst = ParameterSet([Parameter("target", ParamKind.CHOICE, "bt", choices=["bt"])])
    dst.copy_values_from(src)
    assert dst["target"].value == "br"
    assert "br" in dst["target"].choices


# ---------------------------------------------------------------------------
# COLOR and NUMCHOICE (plot render options)
# ---------------------------------------------------------------------------


class TestColorKind:
    def test_color_accepts_hex_and_normalizes(self):
        p = Parameter("c", ParamKind.COLOR)
        p.set("#FFAA00")
        assert p.value == "#ffaa00"
        p.set("#fa0")
        assert p.value == "#ffaa00"

    def test_color_accepts_named_colors(self):
        p = Parameter("c", ParamKind.COLOR)
        p.set("red")
        assert p.value == "#ff0000"

    def test_color_rejects_garbage(self):
        p = Parameter("c", ParamKind.COLOR)
        for bad in ("#12", "notacolor"):
            with pytest.raises(ValidationError):
                p.set(bad)
        with pytest.raises(ValidationError):
            p.set(3)

    def test_color_empty_string_is_blank(self):
        p = Parameter("c", ParamKind.COLOR, "red")
        p.set("")
        assert p.is_blank
        ps = ParameterSet([p])
        assert "c" not in ps.forwarded()
        # "red" (the constructor default) is non-blank, so the blanked
        # value freezes to an explicit null rather than being omitted.
        assert ps.freeze() == {"c": None}


class TestNumChoiceKind:
    def test_numchoice_number_within_bounds(self):
        p = Parameter("op", ParamKind.NUMCHOICE, minimum=0.0, maximum=1.0)
        p.set(0.5)
        assert p.value == 0.5
        with pytest.raises(ValidationError):
            p.set(1.5)
        with pytest.raises(ValidationError):
            p.set(True)

    def test_numchoice_numeric_string_becomes_float(self):
        p = Parameter("op", ParamKind.NUMCHOICE, minimum=0.0, maximum=1.0)
        p.set("0.25")
        assert p.value == 0.25
        assert isinstance(p.value, float)

    def test_numchoice_name_in_choices_stays_str(self):
        p = Parameter(
            "op",
            ParamKind.NUMCHOICE,
            minimum=0.0,
            maximum=1.0,
            choices=["sigmoid_3", "linear"],
        )
        p.set("sigmoid_3")
        assert p.value == "sigmoid_3"

    def test_numchoice_unknown_string_rejected(self):
        p = Parameter(
            "op",
            ParamKind.NUMCHOICE,
            minimum=0.0,
            maximum=1.0,
            choices=["sigmoid_3", "linear"],
        )
        with pytest.raises(ValidationError, match="sigmoid_3"):
            p.set("bogus")

    def test_numchoice_empty_string_blanks(self):
        p = Parameter("op", ParamKind.NUMCHOICE, 0.5, minimum=0.0, maximum=1.0)
        p.set("")
        assert p.is_blank
        assert p.value is None

    def test_numchoice_and_color_freeze_roundtrip(self):
        ps = ParameterSet(
            [
                Parameter(
                    "op",
                    ParamKind.NUMCHOICE,
                    minimum=0.0,
                    maximum=1.0,
                    choices=["sigmoid_3"],
                ),
                Parameter("c", ParamKind.COLOR),
            ]
        )
        ps.set("op", "sigmoid_3")
        ps.set("c", "red")
        frozen = ps.freeze()
        restored = ParameterSet(
            [
                Parameter(
                    "op",
                    ParamKind.NUMCHOICE,
                    minimum=0.0,
                    maximum=1.0,
                    choices=["sigmoid_3"],
                ),
                Parameter("c", ParamKind.COLOR),
            ]
        )
        for name, value in frozen.items():
            restored.set(name, value)
        assert restored["op"].value == ps["op"].value
        assert restored["c"].value == ps["c"].value


# ---------------------------------------------------------------------------
# DATETIME / DIRECTORY / PATTERN / STRLIST (directory sets)
# ---------------------------------------------------------------------------


class TestDatetimeKind:
    def test_accepts_full_iso_string(self):
        p = Parameter("t", ParamKind.DATETIME, "2024-01-02T03:04:05")
        assert p.value == "2024-01-02T03:04:05"

    def test_date_only_normalizes_to_midnight(self):
        p = Parameter("t", ParamKind.DATETIME, "2024-01-02")
        assert p.value == "2024-01-02T00:00:00"

    def test_z_suffix_converts_to_naive_utc(self):
        p = Parameter("t", ParamKind.DATETIME, "2024-01-02T03:04:05Z")
        assert p.value == "2024-01-02T03:04:05"

    def test_explicit_offset_converts_to_utc(self):
        p = Parameter("t", ParamKind.DATETIME, "2024-01-02T05:04:05+02:00")
        assert p.value == "2024-01-02T03:04:05"

    def test_blank_string_is_blank(self):
        p = Parameter("t", ParamKind.DATETIME, "")
        assert p.is_blank
        p.set("2024-01-01T00:00:00")
        assert not p.is_blank
        p.set("")
        assert p.is_blank

    def test_none_default_is_blank(self):
        p = Parameter("t", ParamKind.DATETIME)
        assert p.is_blank

    def test_invalid_string_raises(self):
        with pytest.raises(ValidationError):
            Parameter("t", ParamKind.DATETIME, "not a date")

    def test_wrong_type_raises(self):
        with pytest.raises(ValidationError):
            Parameter("t", ParamKind.DATETIME, 12345)

    def test_string_bounds_are_lexicographic(self):
        p = Parameter(
            "t",
            ParamKind.DATETIME,
            "2024-01-05T00:00:00",
            minimum="2024-01-01T00:00:00",
            maximum="2024-01-10T00:00:00",
        )
        with pytest.raises(ValidationError):
            p.set("2024-01-20T00:00:00")
        with pytest.raises(ValidationError):
            p.set("2023-12-31T00:00:00")
        p.set("2024-01-07T00:00:00")
        assert p.value == "2024-01-07T00:00:00"

    def test_is_portable_kind(self):
        from _pva.base.params import PORTABLE_KINDS

        assert ParamKind.DATETIME in PORTABLE_KINDS


class TestDirectoryKind:
    def test_bare_str_rule(self):
        p = Parameter("d", ParamKind.DIRECTORY, "/tmp/data")
        assert p.value == "/tmp/data"

    def test_blank_is_blank(self):
        p = Parameter("d", ParamKind.DIRECTORY, "")
        assert p.is_blank

    def test_wrong_type_raises(self):
        with pytest.raises(ValidationError):
            Parameter("d", ParamKind.DIRECTORY, 5)


class TestPatternKind:
    def test_valid_pattern_accepted(self):
        p = Parameter("pattern", ParamKind.PATTERN, "{var}{seq:03d}.h5")
        assert p.value == "{var}{seq:03d}.h5"

    def test_blank_is_blank(self):
        p = Parameter("pattern", ParamKind.PATTERN, "")
        assert p.is_blank

    def test_invalid_pattern_raises(self):
        with pytest.raises(ValidationError):
            Parameter("pattern", ParamKind.PATTERN, "no tokens")


class TestStrlistKind:
    def test_default_blank_tuple(self):
        p = Parameter("q", ParamKind.STRLIST, ())
        assert p.is_blank
        assert p.value == ()

    def test_list_of_str(self):
        p = Parameter("q", ParamKind.STRLIST, ["br", "bt", "bp"])
        assert p.value == ("br", "bt", "bp")

    def test_comma_string_strips_and_drops_empty(self):
        p = Parameter("q", ParamKind.STRLIST, "br, bt ,, bp")
        assert p.value == ("br", "bt", "bp")

    def test_empty_list_is_blank(self):
        p = Parameter("q", ParamKind.STRLIST, [])
        assert p.is_blank

    def test_freeze_yields_a_list(self):
        ps = ParameterSet([Parameter("q", ParamKind.STRLIST, ("br", "bt"))])
        frozen = ps.freeze()
        assert frozen["q"] == ["br", "bt"]

    def test_wrong_type_raises(self):
        with pytest.raises(ValidationError):
            Parameter("q", ParamKind.STRLIST, 5)


class TestQuantitiesKind:
    """QUANTITIES: one structured param, not N dynamic ones -- each
    entry a plain ``{"name": str, <field>: str, ...}`` dict, the
    fields declared on this parameter's own ``fields`` (CHOICE/STR
    template Parameters)."""

    @staticmethod
    def _fields() -> tuple[Parameter, ...]:
        return (
            Parameter("quantity", ParamKind.CHOICE, "", choices=("", "br", "bt")),
            Parameter("unit", ParamKind.STR, ""),
        )

    def test_requires_fields(self):
        with pytest.raises(ValidationError, match="fields"):
            Parameter("q", ParamKind.QUANTITIES, ())

    def test_empty_fields_allowed_bare_name_entry(self):
        # A directory-set reader with no per-quantity override (the
        # Table/Geometry readers): an empty `fields` tuple is legal --
        # each entry is a bare quantity name, no extra columns.
        param = Parameter("q", ParamKind.QUANTITIES, (), fields=())
        assert param.fields == ()
        param.set([{"name": "pos"}])
        assert param.value == ({"name": "pos"},)

    def test_fields_rejected_on_other_kinds(self):
        with pytest.raises(ValidationError, match="fields"):
            Parameter("q", ParamKind.STR, "", fields=self._fields())

    def test_field_named_name_rejected(self):
        with pytest.raises(ValidationError, match="'name'"):
            Parameter(
                "q",
                ParamKind.QUANTITIES,
                (),
                fields=(Parameter("name", ParamKind.STR, ""),),
            )

    def test_non_choice_or_str_field_rejected(self):
        with pytest.raises(ValidationError, match="CHOICE or STR"):
            Parameter(
                "q",
                ParamKind.QUANTITIES,
                (),
                fields=(Parameter("count", ParamKind.INT, 0),),
            )

    def test_duplicate_field_name_rejected(self):
        with pytest.raises(ValidationError, match="duplicate"):
            Parameter(
                "q",
                ParamKind.QUANTITIES,
                (),
                fields=(
                    Parameter("unit", ParamKind.STR, ""),
                    Parameter("unit", ParamKind.STR, ""),
                ),
            )

    def test_default_blank_tuple(self):
        p = Parameter("q", ParamKind.QUANTITIES, (), fields=self._fields())
        assert p.is_blank
        assert p.value == ()

    def test_missing_field_defaults_to_blank(self):
        p = Parameter("q", ParamKind.QUANTITIES, (), fields=self._fields())
        p.set([{"name": "br"}])
        assert p.value == ({"name": "br", "quantity": "", "unit": ""},)

    def test_extra_key_rejected(self):
        p = Parameter("q", ParamKind.QUANTITIES, (), fields=self._fields())
        with pytest.raises(ValidationError, match="unknown"):
            p.set([{"name": "br", "bogus": "x"}])

    def test_bad_choice_member_rejected(self):
        p = Parameter("q", ParamKind.QUANTITIES, (), fields=self._fields())
        with pytest.raises(ValidationError, match="not in choices"):
            p.set([{"name": "br", "quantity": "not-a-real-quantity"}])

    def test_duplicate_name_rejected(self):
        p = Parameter("q", ParamKind.QUANTITIES, (), fields=self._fields())
        with pytest.raises(ValidationError, match="duplicate"):
            p.set([{"name": "br"}, {"name": "br"}])

    def test_bare_str_entry_rejected(self):
        p = Parameter("q", ParamKind.QUANTITIES, (), fields=self._fields())
        with pytest.raises(ValidationError, match="mapping"):
            p.set(["br"])

    def test_names_need_not_be_in_choices(self):
        p = Parameter(
            "q", ParamKind.QUANTITIES, (), choices=["known"], fields=self._fields()
        )
        p.set([{"name": "unlisted"}])
        assert p.value == ({"name": "unlisted", "quantity": "", "unit": ""},)

    def test_narrow_choices_with_empty_list_works(self):
        p = Parameter(
            "q", ParamKind.QUANTITIES, (), choices=["br", "bt"], fields=self._fields()
        )
        p.narrow_choices([])
        assert p.choices == []

    def test_freeze_yields_list_of_dicts(self):
        ps = ParameterSet(
            [
                Parameter(
                    "q",
                    ParamKind.QUANTITIES,
                    [{"name": "br", "unit": "G"}],
                    fields=self._fields(),
                )
            ]
        )
        frozen = ps.freeze()
        assert frozen["q"] == [{"name": "br", "quantity": "", "unit": "G"}]

    def test_restore_params_round_trip(self):
        from _pva.base.session import restore_params

        class _NodeStub:
            def __init__(self, params: ParameterSet) -> None:
                self.params = params

            def legacy_params(self, saved):
                return dict(saved)

        original = ParameterSet(
            [
                Parameter(
                    "q",
                    ParamKind.QUANTITIES,
                    [{"name": "br", "quantity": "bt", "unit": "G"}],
                    fields=self._fields(),
                )
            ]
        )
        frozen = original.freeze()

        restored = ParameterSet([Parameter("q", ParamKind.QUANTITIES, (), fields=self._fields())])
        restore_params(_NodeStub(restored), frozen, node_id=0)
        assert restored["q"].value == original["q"].value


# ---------------------------------------------------------------------------
# Framed position VECTORs
# ---------------------------------------------------------------------------


def _framed(**kwargs):
    return Parameter(
        "center",
        ParamKind.VECTOR,
        (2.0, 1.0, 0.5),
        length=3,
        component_labels=("r", "θ", "φ"),
        component_units=("R_sun", "rad", "rad"),
        framed=True,
        **kwargs,
    )


class TestFramedVector:
    def test_framed_requires_length_three_with_full_component_units(self):
        with pytest.raises(ValidationError):
            Parameter("x", ParamKind.FLOAT, framed=True)
        with pytest.raises(ValidationError):
            Parameter(
                "x",
                ParamKind.VECTOR,
                length=4,
                component_units=("R_sun",) * 4,
                framed=True,
            )
        with pytest.raises(ValidationError):
            Parameter("x", ParamKind.VECTOR, length=3, framed=True)
        with pytest.raises(ValidationError):
            Parameter(
                "x",
                ParamKind.VECTOR,
                length=3,
                component_units=("R_sun", None, "rad"),
                framed=True,
            )

    def test_framed_defaults(self):
        p = _framed()
        assert p.framed is True
        assert p.frame == "rtp"
        assert p.display_units is None
        plain = Parameter("v", ParamKind.VECTOR, length=3)
        assert plain.framed is False
        assert plain.frame == "rtp"
        assert plain.display_units is None

    def test_set_frame_validates_and_clears_overrides(self):
        p = _framed()
        p.set_display_units(("km", "deg", None))
        p.set_frame("xyz")
        assert p.frame == "xyz"
        assert p.display_units is None
        with pytest.raises(ValidationError):
            p.set_frame("polar")
        assert p.frame == "xyz"
        with pytest.raises(ValidationError):
            Parameter("v", ParamKind.VECTOR, length=3).set_frame("xyz")

    def test_set_display_units_checks_family_per_frame(self):
        p = _framed()
        p.set_display_units(("km", "deg", None))
        assert p.display_units == ("km", "deg", None)
        with pytest.raises(ValidationError):
            p.set_display_units(("deg", None, None))
        p.set_frame("xyz")
        with pytest.raises(ValidationError):
            p.set_display_units((None, "deg", None))
        p.set_display_units((None, "AU", None))
        assert p.display_units == (None, "AU", None)
        p.set_frame("latlon")
        p.set_display_units((None, "rad", "deg"))
        assert p.display_units == (None, "rad", "deg")
        with pytest.raises(ValidationError):
            p.set_display_units(("km", "deg"))
        p.set_display_units((None, None, None))
        assert p.display_units is None

    def test_frame_setters_do_not_fire_change_hook(self):
        ps = ParameterSet((_framed(),))
        seen = []
        ps.on_change(seen.append)
        ps["center"].set_frame("xyz")
        ps["center"].set_display_units(("km", None, None))
        assert seen == []

    def test_copy_values_from_copies_frame_and_display_units(self):
        src = ParameterSet((_framed(),))
        src["center"].set_frame("latlon")
        src["center"].set_display_units((None, "rad", None))
        dst = ParameterSet((_framed(),))
        dst.copy_values_from(src)
        assert dst["center"].frame == "latlon"
        assert dst["center"].display_units == (None, "rad", None)

    def test_freeze_omits_frame_state(self):
        ps = ParameterSet((_framed(),))
        ps["center"].set_frame("xyz")
        ps["center"].set_display_units(("km", None, None))
        assert ps.freeze() == {"center": [2.0, 1.0, 0.5]}

    def test_position_param_is_framed_and_direction_is_not(self):
        from _pva.base.nodes._vectors import (
            _DIRECTION_SPH_VECTOR,
            _DIRECTION_VECTOR,
            _POSITION_VECTOR,
        )

        assert Parameter("c", ParamKind.VECTOR, **_POSITION_VECTOR).framed is True
        assert Parameter("d", ParamKind.VECTOR, **_DIRECTION_VECTOR).framed is False
        assert (
            Parameter("s", ParamKind.VECTOR, **_DIRECTION_SPH_VECTOR).framed is False
        )


class TestCustomOpacityValue:
    def test_at_name_is_accepted_verbatim(self):
        p = Parameter(
            "op",
            ParamKind.NUMCHOICE,
            0.5,
            minimum=0.0,
            maximum=1.0,
            choices=["linear"],
        )
        p.set("@my ramp")
        assert p.value == "@my ramp"
        p.set("  @other ")
        assert p.value == "@other"

    def test_bare_prefix_and_other_strings_are_still_refused(self):
        p = Parameter("op", ParamKind.NUMCHOICE, 0.5, minimum=0.0, maximum=1.0)
        with pytest.raises(ValidationError):
            p.set("@")
        with pytest.raises(ValidationError):
            p.set("nope")

    def test_editor_field_defaults_to_none(self):
        assert Parameter("x", ParamKind.INT, 1).editor is None
        p = Parameter("op", ParamKind.NUMCHOICE, 0.5, editor="opacity_function")
        assert p.editor == "opacity_function"

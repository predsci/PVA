"""Tests for _pva/base/units.py: the display-unit policy (SCHEMA §
Global settings, ``units.angle``/``units.length``).
"""

from __future__ import annotations

import math

import pytest

from _pva.base.params import Parameter, ParameterSet, ParamKind
from _pva.base.units import (
    display_factor,
    from_display,
    preferred_unit,
    seed_units,
    to_display,
)


class TestPreferredUnit:
    def test_angle_unit_follows_the_setting(self, settings) -> None:
        settings.set("units.angle", "rad")
        assert preferred_unit("deg") == "rad"
        assert preferred_unit("rad") == "rad"

    def test_length_unit_follows_the_setting(self, settings) -> None:
        settings.set("units.length", "km")
        assert preferred_unit("R_sun") == "km"
        assert preferred_unit("AU") == "km"

    def test_other_unit_passes_through(self, settings) -> None:
        assert preferred_unit("s") == "s"

    def test_none_passes_through(self, settings) -> None:
        assert preferred_unit(None) is None


class TestDisplayFactor:
    def test_deg_to_rad(self, settings) -> None:
        settings.set("units.angle", "rad")
        assert display_factor("deg") == pytest.approx(math.pi / 180)

    def test_rsun_to_km(self, settings) -> None:
        settings.set("units.length", "km")
        assert display_factor("R_sun") == pytest.approx(695700, rel=1e-3)

    def test_identity_when_preferred_equals_stored(self, settings) -> None:
        assert display_factor("deg") == 1.0
        assert display_factor("R_sun") == 1.0


class TestToFromDisplayRoundTrip:
    def test_round_trip_converting_unit(self, settings) -> None:
        settings.set("units.angle", "rad")
        native = 90.0  # a value stored in "deg"
        displayed = to_display(native, "deg")
        assert displayed == pytest.approx(math.pi / 2)
        assert from_display(displayed, "deg") == pytest.approx(native)

    def test_round_trip_identity(self, settings) -> None:
        native = 2.0  # stored "R_sun", preferred "R_sun" under the default
        displayed = to_display(native, "R_sun")
        assert displayed == pytest.approx(native)
        assert from_display(displayed, "R_sun") == pytest.approx(native)

    def test_none_passes_through(self, settings) -> None:
        assert to_display(None, "deg") is None
        assert from_display(None, "deg") is None


class TestSeedUnits:
    def test_sets_preferred_angle_unit(self, settings) -> None:
        settings.set("units.angle", "rad")
        params = ParameterSet(
            (Parameter("t", ParamKind.FLOAT, None, unit_choices=("deg", "rad")),)
        )
        seed_units(params)
        assert params["t"].unit == "rad"

    def test_sets_preferred_length_unit(self, settings) -> None:
        settings.set("units.length", "km")
        params = ParameterSet(
            (Parameter("r", ParamKind.RANGE, None, unit_choices=("R_sun", "AU", "km")),)
        )
        seed_units(params)
        assert params["r"].unit == "km"

    def test_converts_a_non_blank_float_value_into_the_new_unit(self, settings) -> None:
        settings.set("units.angle", "rad")
        params = ParameterSet(
            (Parameter("dt", ParamKind.FLOAT, 5.0, unit_choices=("deg", "rad")),)
        )
        seed_units(params)
        assert params["dt"].unit == "rad"
        assert params["dt"].value == pytest.approx(0.08727, rel=1e-3)

    def test_converts_both_range_endpoints_into_the_new_unit(self, settings) -> None:
        settings.set("units.angle", "rad")
        params = ParameterSet(
            (Parameter("w", ParamKind.RANGE, (0.0, 90.0), unit_choices=("deg", "rad")),)
        )
        seed_units(params)
        assert params["w"].unit == "rad"
        assert params["w"].value == pytest.approx((0.0, math.pi / 2))

    def test_blank_value_stays_blank(self, settings) -> None:
        settings.set("units.angle", "rad")
        params = ParameterSet(
            (Parameter("t", ParamKind.FLOAT, None, unit_choices=("deg", "rad")),)
        )
        seed_units(params)
        assert params["t"].unit == "rad"
        assert params["t"].value is None

    def test_leaves_parameter_alone_when_preferred_not_in_choices(
        self, settings
    ) -> None:
        # units.length is set to "km", but this parameter's own choices
        # don't include "km" -- the membership guard must leave it
        # alone (dropping the ``preferred not in choices`` check would
        # instead reach ``Parameter.set_unit("km")``, which raises
        # ValidationError since "km" is not in its own unit_choices).
        settings.set("units.length", "km")
        params = ParameterSet(
            (Parameter("r", ParamKind.FLOAT, 2.0, unit_choices=("R_sun", "AU")),)
        )
        seed_units(params)
        assert params["r"].unit == "R_sun"
        assert params["r"].value == 2.0

    def test_leaves_parameters_without_choices_alone(self, settings) -> None:
        settings.set("units.angle", "rad")
        params = ParameterSet(
            (Parameter("radius", ParamKind.FLOAT, 1.0, unit="R_sun"),)
        )
        seed_units(params)
        assert params["radius"].unit == "R_sun"

    def test_already_current_is_a_no_op(self, settings) -> None:
        settings.set("units.angle", "deg")
        params = ParameterSet(
            (Parameter("t", ParamKind.FLOAT, None, unit_choices=("deg", "rad")),)
        )
        seed_units(params)
        assert params["t"].unit == "deg"

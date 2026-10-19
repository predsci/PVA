"""Tests for ``base/frames.py``: the display-frame conversions of a
framed position VECTOR (Qt-free)."""

from __future__ import annotations

import math

import pytest

from _pva.base.frames import (
    FRAME_LABELS,
    FRAME_ORDER,
    FRAMES,
    NATIVE_UNITS,
    effective_display_units,
    frame_component_labels,
    frame_default_units,
    frame_unit_family,
    from_frame,
    to_frame,
)
from _pva.base.units import ANGLE_UNITS, LENGTH_UNITS

_KM = 695700.0


def test_frames_labels_and_component_labels():
    assert FRAMES == ("rtp", "xyz", "latlon")
    assert FRAME_ORDER == ("xyz", "rtp", "latlon")
    assert FRAME_LABELS == {
        "xyz": "Cartesian Coordinates",
        "rtp": "Spherical Coordinates",
        "latlon": "Longitude-Latitude",
    }
    assert NATIVE_UNITS == ("R_sun", "rad", "rad")
    assert frame_component_labels("rtp") == ("r", "θ", "φ")
    assert frame_component_labels("xyz") == ("x", "y", "z")
    assert frame_component_labels("latlon") == ("r", "lat", "lon")


def test_default_units_follow_length_setting_only(settings):
    settings.set("units.length", "km")
    settings.set("units.angle", "deg")
    assert frame_default_units("rtp") == ("km", "rad", "rad")
    assert frame_default_units("xyz") == ("km",) * 3
    assert frame_default_units("latlon") == ("km", "deg", "deg")


def test_frame_unit_family():
    assert frame_unit_family("rtp", 0) == LENGTH_UNITS
    assert frame_unit_family("rtp", 1) == ANGLE_UNITS
    assert frame_unit_family("xyz", 2) == LENGTH_UNITS
    assert frame_unit_family("latlon", 2) == ANGLE_UNITS


def test_effective_display_units_override_per_component(settings):
    assert effective_display_units("rtp", None) == ("R_sun", "rad", "rad")
    assert effective_display_units("rtp", (None, "deg", None)) == (
        "R_sun",
        "deg",
        "rad",
    )
    assert effective_display_units("xyz", ("km", None, "AU")) == ("km", "R_sun", "AU")


def test_rtp_converts_per_component_and_passes_none():
    units = ("km", "deg", "deg")
    shown = to_frame((1.0, math.pi / 2, None), "rtp", units)
    assert shown[0] == pytest.approx(_KM, rel=1e-4)
    assert shown[1] == pytest.approx(90.0)
    assert shown[2] is None
    back = from_frame(shown, "rtp", units)
    assert back[0] == pytest.approx(1.0)
    assert back[1] == pytest.approx(math.pi / 2)
    assert back[2] is None


def test_latlon_round_trip():
    shown = to_frame((2.0, math.pi / 3, math.pi / 2), "latlon", ("R_sun", "deg", "deg"))
    assert shown == pytest.approx((2.0, 30.0, 90.0))
    assert from_frame(shown, "latlon", ("R_sun", "deg", "deg")) == pytest.approx(
        (2.0, math.pi / 3, math.pi / 2)
    )
    mixed = to_frame((2.0, math.pi / 3, math.pi / 2), "latlon", ("R_sun", "rad", "deg"))
    assert mixed[1] == pytest.approx(math.pi / 6)


def test_xyz_round_trip_in_km():
    units = ("km", "km", "km")
    shown = to_frame((2.0, math.pi / 2, 0.0), "xyz", units)
    assert shown == pytest.approx((2.0 * _KM, 0.0, 0.0), abs=1e-6)
    assert from_frame(shown, "xyz", units) == pytest.approx(
        (2.0, math.pi / 2, 0.0), abs=1e-9
    )


def test_xyz_any_none_is_all_none():
    units = ("R_sun",) * 3
    assert to_frame((1.0, None, 0.0), "xyz", units) == (None, None, None)
    assert from_frame((1.0, None, 0.0), "xyz", units) == (None, None, None)


def test_whole_none_passes_through():
    for frame in FRAMES:
        units = frame_default_units(frame)
        assert to_frame(None, frame, units) is None
        assert from_frame(None, frame, units) is None


def test_xyz_origin_and_pole_edge_cases():
    units = ("R_sun",) * 3
    assert to_frame((0.0, 0.0, 0.0), "xyz", units) == pytest.approx((0.0, 0.0, 0.0))
    assert from_frame((0.0, 0.0, 0.0), "xyz", units) == pytest.approx((0.0, 0.0, 0.0))
    assert from_frame((0.0, 0.0, 1.0), "xyz", units) == pytest.approx((1.0, 0.0, 0.0))
    wrapped = from_frame(
        to_frame((1.0, math.pi / 2, -math.pi / 2), "xyz", units), "xyz", units
    )
    assert wrapped == pytest.approx((1.0, math.pi / 2, 3 * math.pi / 2))


def test_unknown_frame_raises():
    with pytest.raises(ValueError):
        frame_component_labels("polar")
    with pytest.raises(ValueError):
        frame_default_units("polar")
    with pytest.raises(ValueError):
        frame_unit_family("polar", 0)
    with pytest.raises(ValueError):
        to_frame((1.0, 1.0, 1.0), "polar", ("R_sun",) * 3)
    with pytest.raises(ValueError):
        from_frame((1.0, 1.0, 1.0), "polar", ("R_sun",) * 3)

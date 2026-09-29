"""Tests for the shared payload-description vocabulary
(:mod:`_pva.models.payload`, step "Payload introspection").

Headless by construction (plain dataclasses and payload objects, no Qt
involved) -- these tests build real base payloads (`GridDataset`,
`StackDataset`, `FieldLines`, `Array`, `Number`) the same way
``test_payloads.py`` does, and check what :func:`payload_summary`
projects from them.
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import (
    Array,
    FieldLines,
    GridDataset,
    Number,
    StackDataset,
)
from _pva.base.nodes.leaves import RenderSpec
from _pva.base.primitives import TimeStamp, iso_from_mjd
from _pva.models.payload import (
    ComponentSummary,
    PayloadSummary,
    payload_summary,
    summarize_payload,
)
from _pva.tests.helpers import StubEngine, make_grid, make_stack, make_surface


# ---------------------------------------------------------------------------
# Grid datasets
# ---------------------------------------------------------------------------


class TestPayloadSummaryGrid:
    def test_scalar_grid(self):
        ds = make_grid(nr=4, nt=3, nphi=2, nvals=1, names=["temperature"])
        summary = payload_summary(ds)
        assert summary.kind == "grid"
        assert summary.variant == "scalar"
        assert summary.caption == "grid · scalar"
        assert summary.free_axes == ("r", "theta", "phi")
        assert summary.nbytes == ds.nbytes
        assert summary.shape is None  # datasets carry per-component shape
        names = [c.name for c in summary.components]
        assert names == ["values", "scale_r", "scale_theta", "scale_phi"]
        values = summary.components[0]
        assert values.role == "value"
        assert values.shape == (4, 3, 2)
        assert values.dtype == "float64"
        assert values.unit == "G"
        scale_r = summary.components[1]
        assert scale_r.role == "scale"
        assert scale_r.shape == (4,)
        assert scale_r.unit == "solRad"

    def test_vector_grid(self):
        ds = make_grid(nr=4, nt=3, nphi=2, nvals=3)
        summary = payload_summary(ds)
        assert summary.variant == "vector"
        names = [c.name for c in summary.components]
        assert names == [
            "values_r",
            "values_theta",
            "values_phi",
            "scale_r",
            "scale_theta",
            "scale_phi",
        ]
        assert all(c.role == "value" for c in summary.components[:3])
        assert all(c.role == "scale" for c in summary.components[3:])

    def test_mesh_grid_has_no_value_components(self):
        ds = make_grid(nr=4, nt=3, nphi=2, nvals=0)
        summary = payload_summary(ds)
        assert summary.variant == "mesh"
        names = [c.name for c in summary.components]
        assert names == ["scale_r", "scale_theta", "scale_phi"]

    def test_free_axes_reflect_singular_axes(self):
        ds = make_grid(nr=1, nt=1, nphi=5, nvals=1)
        summary = payload_summary(ds)
        assert summary.free_axes == ("phi",)

    def test_dimensionless_scale_unit_is_empty_string(self):
        ds = GridDataset(
            np.array([1.0, 2.0]) * u.dimensionless_unscaled,
            np.array([0.0, 1.0]) * u.rad,
            np.array([0.0, 1.0]) * u.rad,
        )
        summary = payload_summary(ds)
        scale_r = next(c for c in summary.components if c.name == "scale_r")
        assert scale_r.unit == ""


# ---------------------------------------------------------------------------
# Stack datasets
# ---------------------------------------------------------------------------


class TestPayloadSummaryStack:
    def test_stack_with_values(self):
        s = make_stack(shape=(5,), nvals=2)
        summary = payload_summary(s)
        assert summary.kind == "stack"
        assert summary.nbytes == s.nbytes
        assert summary.shape is None
        names = [c.name for c in summary.components]
        assert names == [
            "points",
            "points_r",
            "points_t",
            "points_p",
            "v0",
            "v1",
        ]
        points = summary.components[0]
        assert points.role == "points"
        assert points.shape == (3, 5)  # _BUNDLE_AXIS = 0 for StackDataset
        assert points.unit == "solRad"
        points_r = summary.components[1]
        assert points_r.role == "points"
        assert points_r.shape == (5,)
        assert points_r.unit == "solRad"
        v0 = summary.components[4]
        assert v0.role == "value"
        assert v0.shape == (5,)
        assert v0.unit == "s"

    def test_mixed_unit_points_reports_mixed_and_does_not_raise(self):
        s = StackDataset(
            np.ones(4) * u.km,
            np.ones(4) * u.s,  # incompatible dimension -- not convertible
            np.ones(4) * u.km,
        )
        summary = payload_summary(s)
        assert summary is not None
        points = next(c for c in summary.components if c.name == "points")
        assert points.unit == "mixed"

    def test_compatible_but_different_units_are_not_mixed(self):
        s = StackDataset(
            np.ones(3) * u.km,
            np.ones(3) * u.m,
            np.ones(3) * u.km,
        )
        summary = payload_summary(s)
        points = next(c for c in summary.components if c.name == "points")
        assert points.unit != "mixed"

    def test_point_singles_carry_own_real_units_even_when_bundle_is_mixed(self):
        s = StackDataset(
            np.ones(4) * u.R_sun,
            np.ones(4) * u.rad,
            np.ones(4) * u.rad,
        )
        summary = payload_summary(s)
        points = next(c for c in summary.components if c.name == "points")
        assert points.unit == "mixed"
        points_r = next(c for c in summary.components if c.name == "points_r")
        points_t = next(c for c in summary.components if c.name == "points_t")
        points_p = next(c for c in summary.components if c.name == "points_p")
        for comp, unit in (
            (points_r, "solRad"),
            (points_t, "rad"),
            (points_p, "rad"),
        ):
            assert comp.role == "points"
            assert comp.shape == (4,)
            assert comp.unit == unit


class TestPayloadSummaryStackTime:
    """The time-scale component + caption suffix, shared by
    stack/fieldlines/surface summaries (_time_suffix, models/payload.py)."""

    def test_stack_caption_carries_the_iso_range_suffix(self):
        s = make_stack(shape=(3,), time=u.Quantity([0.0, 1.0, 2.0], u.day))
        summary = payload_summary(s)
        lo_iso, hi_iso = iso_from_mjd(0.0), iso_from_mjd(2.0)
        assert summary.caption == f"stack · {lo_iso} → {hi_iso}"

    def test_stack_without_time_has_no_suffix(self):
        s = make_stack(shape=(3,))
        summary = payload_summary(s)
        assert summary.caption == "stack"

    def test_time_component_is_last_scale_role_unit_d(self):
        s = make_stack(shape=(3,), nvals=1, time=u.Quantity([0.0, 1.0, 2.0], u.day))
        summary = payload_summary(s)
        time_comp = summary.components[-1]
        assert time_comp.name == "time"
        assert time_comp.role == "scale"
        assert time_comp.shape == (3,)
        assert time_comp.unit == "d"
        assert time_comp.caption == f"{iso_from_mjd(0.0)} → {iso_from_mjd(2.0)}"

    def test_fieldlines_caption_carries_the_suffix(self):
        bundle = np.random.default_rng(0).random((4, 3, 7)) * u.R_sun
        fl = FieldLines.from_bundle(bundle, time=u.Quantity(np.arange(4.0), u.day))
        summary = payload_summary(fl)
        assert summary.kind == "fieldlines"
        assert summary.caption.endswith(f"{iso_from_mjd(0.0)} → {iso_from_mjd(3.0)}")

    def test_surface_caption_carries_the_suffix(self):
        s = make_surface(n=4, nvals=0, time=u.Quantity(np.arange(4.0), u.day))
        summary = payload_summary(s)
        assert summary.kind == "surface"
        assert summary.caption.endswith(f"{iso_from_mjd(0.0)} → {iso_from_mjd(3.0)}")

    def test_never_raises_on_a_broken_time_scale(self):
        # A fully valid stack whose 'time' attribute is corrupted after
        # construction (bypassing StackDataset's own validation) --
        # exercises payload_summary's outer try/except guard, same
        # precedent as TestPayloadSummaryNonData's broken-GridDataset
        # case, but targeted at the time branch specifically.
        s = make_stack(shape=(3,), time=u.Quantity([0.0, 1.0, 2.0], u.day))
        object.__setattr__(s, "time", "not-a-quantity")
        assert payload_summary(s) is None


# ---------------------------------------------------------------------------
# FieldLines
# ---------------------------------------------------------------------------


class TestPayloadSummaryFieldLines:
    def make_bundle(self, m=4, n=7):
        rng = np.random.default_rng(0)
        return rng.random((m, 3, n)) * u.R_sun

    def test_caption_carries_line_and_point_counts(self):
        fl = FieldLines.from_bundle(self.make_bundle(m=12, n=200))
        summary = payload_summary(fl)
        assert summary.kind == "fieldlines"
        assert "12" in summary.caption
        assert "200" in summary.caption

    def test_points_bundle_axis_is_m3n(self):
        fl = FieldLines.from_bundle(self.make_bundle(m=4, n=7))
        summary = payload_summary(fl)
        points = next(c for c in summary.components if c.name == "points")
        assert points.shape == (4, 3, 7)  # _BUNDLE_AXIS = 1 for FieldLines

    def test_values_carried_as_components(self):
        bundle = self.make_bundle()
        fl = FieldLines.from_bundle(bundle, {"integral": np.ones((4, 7)) * u.G})
        summary = payload_summary(fl)
        names = [c.name for c in summary.components]
        assert names == [
            "points",
            "points_r",
            "points_t",
            "points_p",
            "integral",
        ]


# ---------------------------------------------------------------------------
# SurfaceDataset
# ---------------------------------------------------------------------------


class TestPayloadSummarySurface:
    def test_kind_and_caption(self):
        s = make_surface(n=4, nvals=0)
        summary = payload_summary(s)
        assert summary.kind == "surface"
        assert summary.caption == "surface · 4 pts · 2 faces"

    def test_nbytes_matches_dataset(self):
        s = make_surface()
        summary = payload_summary(s)
        assert summary.nbytes == s.nbytes

    def test_components_mirror_the_stack_summary(self):
        s = make_surface(nvals=2)
        summary = payload_summary(s)
        names = [c.name for c in summary.components]
        assert names == [
            "points",
            "points_r",
            "points_t",
            "points_p",
            "v0",
            "v1",
        ]


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------


class TestPayloadSummaryPrimitives:
    def test_array(self):
        a = Array(np.arange(6.0).reshape(2, 3) * u.G)
        summary = payload_summary(a)
        assert summary.kind == "array"
        assert summary.shape == (2, 3)
        assert summary.dtype == "float64"
        assert summary.unit == "G"
        assert summary.nbytes == a.nbytes
        assert summary.components == ()

    def test_number(self):
        n = Number(3.5 * u.km)
        summary = payload_summary(n)
        assert summary.kind == "number"
        assert summary.unit == "km"
        assert summary.components == ()

    def test_dimensionless_number_unit_is_empty_string(self):
        summary = payload_summary(Number(2))
        assert summary.unit == ""


class TestPayloadSummaryTimeStamp:
    def test_with_index(self):
        stamp = TimeStamp(index=3, mjd=60000.0)
        summary = payload_summary(stamp)
        assert summary.kind == "time"
        assert summary.caption == f"#3 · {stamp.iso}"
        assert summary.nbytes == stamp.nbytes

    def test_without_index(self):
        stamp = TimeStamp(index=None, mjd=60000.0)
        summary = payload_summary(stamp)
        assert summary.kind == "time"
        assert summary.caption == stamp.iso


# ---------------------------------------------------------------------------
# Non-data payloads -> None, never raises
# ---------------------------------------------------------------------------


class TestPayloadSummaryNonData:
    def test_none(self):
        assert payload_summary(None) is None

    def test_engine_handle(self):
        assert payload_summary(StubEngine()) is None

    def test_render_spec(self):
        spec = RenderSpec(node_id=1, call="add_2d_slice", data=None)
        assert payload_summary(spec) is None

    def test_unrecognized_object(self):
        assert payload_summary(object()) is None

    def test_never_raises_on_a_broken_recognized_type(self):
        # A *recognized* type whose attribute access blows up: the
        # isinstance checks pass, so this exercises the summary
        # builder's own try/except guard (an unrecognized hostile
        # object would short-circuit before ever touching attributes).
        broken = object.__new__(GridDataset)  # no fields set
        assert payload_summary(broken) is None

    def test_summarize_payload_propagates_the_same_failure(self):
        # summarize_payload is the raising form payload_summary wraps
        # -- a caller that needs to tell "no components" apart from
        # "the description itself is broken" gets the exception here
        # instead of a swallowed None.
        broken = object.__new__(GridDataset)  # no fields set
        with pytest.raises(AttributeError):
            summarize_payload(broken)


# ---------------------------------------------------------------------------
# Dataclass shape sanity
# ---------------------------------------------------------------------------


def test_component_summary_is_frozen():
    comp = ComponentSummary("values", "value", (1,), "float64", "G")
    with pytest.raises(AttributeError):
        comp.name = "other"  # type: ignore[misc]


def test_payload_summary_is_frozen():
    summary = PayloadSummary(kind="array", caption="array")
    with pytest.raises(AttributeError):
        summary.caption = "other"  # type: ignore[misc]

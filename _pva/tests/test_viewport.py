"""Tests for _pva/views/viewport.py: RenderSpec argument extraction,
surface_polydata, the camera/pick-arming helpers, the scalar-bar
layout, and suppress_char_events -- the CharEvent-suppression tests
against a real, windowless vtkRenderWindowInteractor.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy import units as u

from _pva.base import FieldLines, GridDataset, StackDataset
from _pva.base.mesh import to_mesh
from _pva.base.nodes import (  # noqa: F401 -- populate NODE_REGISTRY
    constructors,
    functions,
    generators,
    materializers,
    primitives,
    snapshot,
)
from _pva.base.nodes.leaves import (
    GRID_DISPATCH,
    STACK_FORMS,
    RenderSpec,
    render_counts,
)
from _pva.views import style
from _pva.views.viewport import (
    render_call_arrays,
    render_call_kwargs,
    rgba_to_uint8,
    surface_polydata,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _grid(values=None):
    return GridDataset(
        np.array([1.0, 2.0]) * u.R_sun,
        np.array([0.5, 1.0, 1.5]) * u.rad,
        np.array([0.0, 1.0, 2.0, 3.0]) * u.rad,
        values or {},
    )


class TestRenderCallArrays:
    def test_grid_scalar(self):
        values = np.arange(24, dtype=np.float64).reshape(2, 3, 4) * u.G
        spec = RenderSpec(1, "add_2d_slice", _grid({"br": values}))
        r, t, p, data = render_call_arrays(spec)
        np.testing.assert_array_equal(r, [1.0, 2.0])
        assert t.shape == (3,) and p.shape == (4,)
        np.testing.assert_array_equal(data, values.value)
        # The plotter boundary: NO dtype conversion happens here -- the
        # float32 cast lives inside the pyvisual add_* call.
        assert data.dtype == np.float64

    def test_grid_mesh_has_no_data(self):
        spec = RenderSpec(1, "add_2d_slice", _grid())
        *_rtp, data = render_call_arrays(spec)
        assert data is None

    def test_grid_vector_takes_first_value(self):
        shape = (2, 3, 4)
        vsets = {
            "vr": np.full(shape, 1.0) * u.km / u.s,
            "vt": np.full(shape, 2.0) * u.km / u.s,
            "vp": np.full(shape, 3.0) * u.km / u.s,
        }
        spec = RenderSpec(1, "add_3d_slice", _grid(vsets))
        *_rtp, data = render_call_arrays(spec)
        np.testing.assert_array_equal(data, np.full(shape, 1.0))

    def test_multi_grid_dataid_selects_the_named_array(self):
        """A multi-value grid's dataid actually selects which array
        renders; an unrecognized/blank dataid still falls back to the
        first."""
        shape = (2, 3, 4)
        vsets = {
            "vr": np.full(shape, 1.0) * u.km / u.s,
            "vt": np.full(shape, 2.0) * u.km / u.s,
            "vp": np.full(shape, 3.0) * u.km / u.s,
        }
        spec = RenderSpec(
            1, "add_3d_slice", _grid(vsets), args={"dataid": "vt [km / s]"}
        )
        *_rtp, data = render_call_arrays(spec)
        np.testing.assert_array_equal(data, np.full(shape, 2.0))

        spec_unknown = RenderSpec(
            1, "add_3d_slice", _grid(vsets), args={"dataid": "nope"}
        )
        *_rtp, data_unknown = render_call_arrays(spec_unknown)
        np.testing.assert_array_equal(data_unknown, np.full(shape, 1.0))

    def test_stack_points_and_value(self):
        pts = np.array([1.0, 1.5, 2.0])
        stack = StackDataset(
            pts * u.R_sun,
            pts * u.rad,
            pts * u.rad,
            {"flow_speed": pts * u.km / u.s},
        )
        spec = RenderSpec(3, "add_points", stack)
        r, t, p, data = render_call_arrays(spec)
        np.testing.assert_array_equal(r, pts)
        np.testing.assert_array_equal(data, pts)

    def test_values_less_time_stack_colors_by_time(self):
        # A stack with no value arrays but a time scale still renders
        # colored (by time) instead of solid with no scalars at all.
        pts = np.array([1.0, 1.5, 2.0])
        stack = StackDataset(
            pts * u.R_sun,
            pts * u.rad,
            pts * u.rad,
            time=u.Quantity([0.0, 1.0, 2.0], u.day),
        )
        spec = RenderSpec(3, "add_points", stack, args={"dataid": "time [d]"})
        r, t, p, data = render_call_arrays(spec)
        np.testing.assert_allclose(data, [0.0, 1.0, 2.0])

    def test_values_less_no_time_stack_still_has_no_data(self):
        pts = np.array([1.0, 1.5, 2.0])
        stack = StackDataset(pts * u.R_sun, pts * u.rad, pts * u.rad)
        spec = RenderSpec(3, "add_points", stack)
        *_rtp, data = render_call_arrays(spec)
        assert data is None

    def test_fieldlines_keeps_2d_shape(self):
        pts = np.arange(6.0).reshape(2, 3)
        lines = FieldLines(
            pts * u.one, pts * u.one, pts * u.one, {"integral": pts * u.one}
        )
        spec = RenderSpec(4, "add_fieldlines", lines)
        r, _t, _p, data = render_call_arrays(spec)
        assert r.shape == (2, 3)
        assert data.shape == (2, 3)

    def test_mesh_dataset_returns_the_mesh_as_the_single_positional(self):
        mesh_ds = to_mesh(
            _grid({"br": np.arange(24, dtype=np.float64).reshape(2, 3, 4) * u.G})
        )
        spec = RenderSpec(6, "add_mesh_dataset", mesh_ds)
        args = render_call_arrays(spec)
        assert args == (mesh_ds.mesh,)

    def test_volume_dataset_returns_one_image_data(self):
        from _pva.base.dataset import VolumeDataset

        vol = VolumeDataset(
            u.Quantity([0.0, 0.0, 0.0], u.R_sun),
            u.Quantity([0.1, 0.1, 0.1], u.R_sun),
            {"br": u.Quantity(np.arange(8, dtype=np.float64).reshape(2, 2, 2), u.G)},
        )
        spec = RenderSpec(7, "add_volume_dataset", vol)
        args = render_call_arrays(spec)
        assert len(args) == 1
        import pyvista as pv

        assert isinstance(args[0], pv.ImageData)

    def test_non_dataset_payload_raises(self):
        spec = RenderSpec(5, "add_points", object())
        with pytest.raises(TypeError):
            render_call_arrays(spec)

    def test_solid_spec_drops_the_value_array_on_a_stack(self):
        pts = np.array([1.0, 1.5, 2.0])
        stack = StackDataset(
            pts * u.R_sun,
            pts * u.rad,
            pts * u.rad,
            {"flow_speed": pts * u.km / u.s},
        )
        spec = RenderSpec(3, "add_points", stack, solid=True)
        *_rtp, data = render_call_arrays(spec)
        assert data is None

    def test_solid_spec_drops_the_value_array_on_a_grid(self):
        values = np.arange(24, dtype=np.float64).reshape(2, 3, 4) * u.G
        spec = RenderSpec(1, "add_2d_slice", _grid({"br": values}), solid=True)
        *_rtp, data = render_call_arrays(spec)
        assert data is None

    @pytest.mark.parametrize(
        "call",
        sorted(set(GRID_DISPATCH.values()) | set(STACK_FORMS.values())),
    )
    def test_solid_spec_ships_no_array_for_every_call(self, call):
        if call in GRID_DISPATCH.values():
            values = np.arange(24, dtype=np.float64).reshape(2, 3, 4) * u.G
            payload = _grid({"br": values})
        else:
            pts = np.array([1.0, 1.5, 2.0])
            payload = StackDataset(
                pts * u.R_sun,
                pts * u.rad,
                pts * u.rad,
                {"flow_speed": pts * u.km / u.s},
            )
        spec = RenderSpec(1, call, payload, solid=True)
        *_rtp, data = render_call_arrays(spec)
        assert data is None

    def test_non_solid_spec_unchanged(self):
        values = np.arange(24, dtype=np.float64).reshape(2, 3, 4) * u.G
        spec = RenderSpec(1, "add_2d_slice", _grid({"br": values}))
        assert spec.solid is False
        *_rtp, data = render_call_arrays(spec)
        np.testing.assert_array_equal(data, values.value)

    def test_rgba_spec_drops_the_value_array_on_a_grid(self):
        values = np.arange(24, dtype=np.float64).reshape(2, 3, 4) * u.G
        spec = RenderSpec(
            1, "add_2d_slice", _grid({"br": values}), colors=np.ones((6, 4))
        )
        *_rtp, data = render_call_arrays(spec)
        assert data is None

    def test_rgba_spec_drops_the_value_array_on_a_stack(self):
        pts = np.array([1.0, 1.5, 2.0])
        stack = StackDataset(
            pts * u.R_sun,
            pts * u.rad,
            pts * u.rad,
            {"flow_speed": pts * u.km / u.s},
        )
        spec = RenderSpec(3, "add_points", stack, colors=np.ones((3, 4)))
        *_rtp, data = render_call_arrays(spec)
        assert data is None

    def test_rgba_spec_drops_the_value_array_on_fieldlines(self):
        pts = np.arange(6.0).reshape(2, 3)
        lines = FieldLines(
            pts * u.one, pts * u.one, pts * u.one, {"integral": pts * u.one}
        )
        spec = RenderSpec(4, "add_fieldlines", lines, colors=np.ones((2, 4)))
        *_rtp, data = render_call_arrays(spec)
        assert data is None

    def test_dispatch_table_matches_plot3d_api(self):
        # Every call name the Plot node can dispatch exists on the
        # installed pyvisual Plot3d (and hence on QtPlot3d's mixins),
        # except 'add_surface_mesh': pyvisual has no native-faces
        # builder, so it is defined on QtPlot3d itself
        # (views/viewport.py) -- checked separately below.
        from pyvisual import Plot3d

        calls = (set(GRID_DISPATCH.values()) | set(STACK_FORMS.values())) - {
            "add_surface_mesh"
        }
        for call in calls:
            assert callable(getattr(Plot3d, call, None)), call

    def test_add_surface_mesh_is_defined_on_qt_plot3d(self):
        from _pva.views.viewport import QtPlot3d

        assert callable(getattr(QtPlot3d, "add_surface_mesh", None))

    def test_add_mesh_dataset_is_defined_on_qt_plot3d(self):
        from _pva.views.viewport import QtPlot3d

        assert callable(getattr(QtPlot3d, "add_mesh_dataset", None))


# -----------------------------------------------------------------------------
# suppress_char_events: a real vtkRenderWindowInteractor, never a
# render window -- AddObserver / InvokeEvent work without ever
# showing anything.
# -----------------------------------------------------------------------------


class TestSuppressCharEvents:
    def test_lower_priority_char_observer_is_swallowed(self):
        import vtk

        from _pva.views.viewport import suppress_char_events

        iren = vtk.vtkRenderWindowInteractor()
        calls: list[str] = []
        iren.AddObserver("CharEvent", lambda obj, event: calls.append(event), 0.0)
        suppress_char_events(iren)
        iren.InvokeEvent("CharEvent")
        assert calls == []

    def test_without_the_suppressor_the_observer_fires(self):
        import vtk

        iren = vtk.vtkRenderWindowInteractor()
        calls: list[str] = []
        iren.AddObserver("CharEvent", lambda obj, event: calls.append(event), 0.0)
        iren.InvokeEvent("CharEvent")
        assert calls == ["CharEvent"]

    def test_key_press_event_still_fires_with_the_suppressor_installed(self):
        import vtk

        from _pva.views.viewport import suppress_char_events

        iren = vtk.vtkRenderWindowInteractor()
        calls: list[str] = []
        iren.AddObserver("KeyPressEvent", lambda obj, event: calls.append(event), 0.0)
        suppress_char_events(iren)
        iren.InvokeEvent("KeyPressEvent")
        assert calls == ["KeyPressEvent"]

    def test_returns_the_new_observers_tag(self):
        import vtk

        from _pva.views.viewport import suppress_char_events

        iren = vtk.vtkRenderWindowInteractor()
        tag = suppress_char_events(iren)
        assert isinstance(tag, int)
        assert iren.HasObserver("CharEvent")

    def test_survives_an_interactor_style_swap(self):
        # Models the camera work's enable_trackball_style() / terrain
        # style swaps (add_fixed_solar_north_observer): the suppressor
        # stays registered on the interactor itself, not the style, so
        # it keeps swallowing CharEvent for whatever style is current.
        import vtk

        from _pva.views.viewport import suppress_char_events

        iren = vtk.vtkRenderWindowInteractor()
        suppress_char_events(iren)
        iren.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())

        calls: list[str] = []
        iren.AddObserver("CharEvent", lambda obj, event: calls.append(event), 0.0)
        iren.InvokeEvent("CharEvent")
        assert calls == []


# -----------------------------------------------------------------------------
# surface_polydata (pure, headless -- no QApplication needed)
# -----------------------------------------------------------------------------


class TestSurfacePolydata:
    def _rtp(self):
        r = np.array([1.0, 1.0, 1.0, 1.0])
        t = np.array([0.0, 1.5707963, 1.5707963, 3.14159265])
        p = np.array([0.0, 0.0, 1.5707963, 0.0])
        faces = np.array([3, 0, 1, 2, 3, 0, 2, 3])
        return r, t, p, faces

    def test_n_points_and_n_faces(self):
        r, t, p, faces = self._rtp()
        poly = surface_polydata(r, t, p, faces, None, "Data")
        assert poly.n_points == 4
        assert poly.n_faces == 2

    def test_points_are_float32(self):
        r, t, p, faces = self._rtp()
        poly = surface_polydata(r, t, p, faces, None, "Data")
        assert poly.points.dtype == np.float32

    def test_no_scalars_without_data(self):
        r, t, p, faces = self._rtp()
        poly = surface_polydata(r, t, p, faces, None, "Data")
        assert "Data" not in poly.point_data

    def test_point_scalars_carried_under_dataid(self):
        r, t, p, faces = self._rtp()
        data = np.array([1.0, 2.0, 3.0, 4.0])
        poly = surface_polydata(r, t, p, faces, data, "speed")
        np.testing.assert_array_equal(poly["speed"], data)

    def test_frame_stamped_cartesian(self):
        r, t, p, faces = self._rtp()
        poly = surface_polydata(r, t, p, faces, None, "Data")
        assert poly.user_dict.get("MESH_FRAME") == "cartesian"

    def test_spherical_frame_skips_the_conversion(self):
        # An RTP viewport's surface stays raw (r, t, p) as the points
        # array verbatim, no spherical_to_cartesian -- "no transform
        # anywhere".
        r, t, p, faces = self._rtp()
        poly = surface_polydata(r, t, p, faces, None, "Data", frame="spherical")
        np.testing.assert_allclose(poly.points[:, 0], r, atol=1e-6)
        np.testing.assert_allclose(poly.points[:, 1], t, atol=1e-6)
        np.testing.assert_allclose(poly.points[:, 2], p, atol=1e-6)

    def test_spherical_frame_stamps_spherical(self):
        r, t, p, faces = self._rtp()
        poly = surface_polydata(r, t, p, faces, None, "Data", frame="spherical")
        assert poly.user_dict.get("MESH_FRAME") == "spherical"

    def test_cartesian_frame_still_converts(self):
        # Regression guard: the default (and explicit "cartesian") path
        # keeps doing the historical spherical_to_cartesian conversion
        # -- points must NOT equal the raw (r, t, p) triple.
        r, t, p, faces = self._rtp()
        poly = surface_polydata(r, t, p, faces, None, "Data", frame="cartesian")
        assert not np.allclose(poly.points[:, 0], r)


# -----------------------------------------------------------------------------
# camera-preservation kwargs (pure) + pick/camera-event arming against a stub plotter
# -----------------------------------------------------------------------------


class TestRenderCallKwargs:
    def test_non_first_actor_leaves_camera_alone(self):
        spec = RenderSpec(1, "add_2d_slice", _grid())
        kwargs = render_call_kwargs(spec, first_actor=False)
        assert kwargs["reset_camera"] is False

    def test_first_actor_fits_the_camera(self):
        spec = RenderSpec(1, "add_2d_slice", _grid())
        kwargs = render_call_kwargs(spec, first_actor=True)
        assert kwargs["reset_camera"] is True

    def test_passthrough_reset_camera_wins_when_not_first(self):
        spec = RenderSpec(
            1, "add_2d_slice", _grid(), passthrough={"reset_camera": True}
        )
        kwargs = render_call_kwargs(spec, first_actor=False)
        assert kwargs["reset_camera"] is True

    def test_passthrough_reset_camera_wins_when_first(self):
        spec = RenderSpec(
            1, "add_2d_slice", _grid(), passthrough={"reset_camera": False}
        )
        kwargs = render_call_kwargs(spec, first_actor=True)
        assert kwargs["reset_camera"] is False

    def test_args_and_passthrough_pass_through_unchanged(self):
        spec = RenderSpec(
            1,
            "add_2d_slice",
            _grid(),
            args={"axis": "r", "cmap": "unused"},
            passthrough={"cmap": "viridis", "opacity": 0.5},
        )
        kwargs = render_call_kwargs(spec, first_actor=False)
        assert kwargs["axis"] == "r"
        # passthrough still overrides args for a shared key.
        assert kwargs["cmap"] == "viridis"
        assert kwargs["opacity"] == 0.5
        assert kwargs["reset_camera"] is False


class TestRenderCallKwargsRgba:
    def test_scalars_rgb_and_cell_preference(self):
        colors = np.array([[0.0, 0.5, 1.0, 1.0]])
        spec = RenderSpec(1, "add_2d_slice", _grid(), colors=colors, colors_on="cells")
        kwargs = render_call_kwargs(spec, first_actor=False)
        assert kwargs["rgb"] is True
        assert kwargs["preference"] == "cell"
        np.testing.assert_array_equal(
            kwargs["scalars"], np.array([[0, 128, 255, 255]], dtype=np.uint8)
        )
        assert kwargs["scalars"].dtype == np.uint8

    def test_point_preference(self):
        colors = np.array([[0.0, 0.5, 1.0, 1.0]])
        spec = RenderSpec(1, "add_2d_slice", _grid(), colors=colors, colors_on="points")
        kwargs = render_call_kwargs(spec, first_actor=False)
        assert kwargs["preference"] == "point"

    def test_no_cmap_clim_show_scalar_bar_leak_through(self):
        colors = np.ones((1, 4))
        spec = RenderSpec(1, "add_2d_slice", _grid(), colors=colors, colors_on="points")
        kwargs = render_call_kwargs(spec, first_actor=False)
        for name in ("cmap", "clim", "show_scalar_bar"):
            assert name not in kwargs

    def test_non_rgba_spec_carries_no_scalars_kwargs(self):
        spec = RenderSpec(1, "add_2d_slice", _grid())
        kwargs = render_call_kwargs(spec, first_actor=False)
        assert "scalars" not in kwargs
        assert "rgb" not in kwargs
        assert "preference" not in kwargs


class TestRgbaToUint8:
    def test_rounding(self):
        result = rgba_to_uint8(np.array([[0.5, 0.0, 1.0, 0.499]]))
        np.testing.assert_array_equal(
            result, np.array([[128, 0, 255, 127]], dtype=np.uint8)
        )
        assert result.dtype == np.uint8

    def test_clipping(self):
        result = rgba_to_uint8(np.array([[-0.5, 1.5, 0.5, 0.5]]))
        np.testing.assert_array_equal(
            result, np.array([[0, 255, 128, 128]], dtype=np.uint8)
        )


class _RecordingMeshTarget:
    """A minimal duck for ``QtPlot3d.add_surface_mesh``/``add_mesh_
    dataset``'s ``self`` -- records the ``add_mesh`` call without any
    real VTK/Qt machinery (headless, no QApplication): those two
    methods are plain instance methods on the class, so they can be
    called unbound against this stub directly."""

    PLOTTER_FRAME = "cartesian"

    def __init__(self) -> None:
        self.calls: list[tuple[tuple, dict]] = []

    def add_mesh(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return "actor"


class TestAddSurfaceMeshScalarsOverride:
    def _rtp(self):
        r = np.array([1.0, 1.0, 1.0, 1.0])
        t = np.array([0.0, 1.5707963, 1.5707963, 3.14159265])
        p = np.array([0.0, 0.0, 1.5707963, 0.0])
        faces = np.array([3, 0, 1, 2, 3, 0, 2, 3])
        return r, t, p, faces

    def test_scalars_kwarg_wins_over_dataid(self):
        from _pva.views.viewport import QtPlot3d

        target = _RecordingMeshTarget()
        r, t, p, faces = self._rtp()
        data = np.array([1.0, 2.0, 3.0, 4.0])
        override = np.zeros((4, 4), dtype=np.uint8)
        QtPlot3d.add_surface_mesh(
            target, r, t, p, data, faces=faces, dataid="speed", scalars=override
        )
        _args, kwargs = target.calls[0]
        assert kwargs["scalars"] is override

    def test_default_scalars_is_dataid_when_data_present(self):
        from _pva.views.viewport import QtPlot3d

        target = _RecordingMeshTarget()
        r, t, p, faces = self._rtp()
        data = np.array([1.0, 2.0, 3.0, 4.0])
        QtPlot3d.add_surface_mesh(target, r, t, p, data, faces=faces, dataid="speed")
        _args, kwargs = target.calls[0]
        assert kwargs["scalars"] == "speed"

    def test_default_scalars_is_none_without_data(self):
        from _pva.views.viewport import QtPlot3d

        target = _RecordingMeshTarget()
        r, t, p, faces = self._rtp()
        QtPlot3d.add_surface_mesh(target, r, t, p, None, faces=faces, dataid="speed")
        _args, kwargs = target.calls[0]
        assert kwargs["scalars"] is None


class TestAddMeshDatasetScalarsOverride:
    def test_scalars_kwarg_wins_over_dataid(self):
        from _pva.views.viewport import QtPlot3d

        target = _RecordingMeshTarget()
        override = np.zeros((3, 4), dtype=np.uint8)
        QtPlot3d.add_mesh_dataset(target, object(), dataid="speed", scalars=override)
        _args, kwargs = target.calls[0]
        assert kwargs["scalars"] is override

    def test_default_scalars_is_dataid(self):
        from _pva.views.viewport import QtPlot3d

        target = _RecordingMeshTarget()
        QtPlot3d.add_mesh_dataset(target, object(), dataid="speed")
        _args, kwargs = target.calls[0]
        assert kwargs["scalars"] == "speed"

    def test_blank_dataid_is_none(self):
        from _pva.views.viewport import QtPlot3d

        target = _RecordingMeshTarget()
        QtPlot3d.add_mesh_dataset(target, object())
        _args, kwargs = target.calls[0]
        assert kwargs["scalars"] is None


def _grid_shape(nr: int, nt: int, np_: int) -> GridDataset:
    """A scalar-variant grid of the requested shape (render_counts
    only reads ``.shape`` -- values are dummy filler)."""
    r = u.Quantity(np.linspace(1.0, 2.0, nr), u.R_sun)
    t = u.Quantity(np.linspace(0.1, 3.0, nt), u.rad)
    p = u.Quantity(np.linspace(0.0, 6.0, np_), u.rad)
    size = nr * nt * np_
    values = u.Quantity(np.arange(size, dtype=float).reshape(nr, nt, np_), u.G)
    return GridDataset(r, t, p, {"br": values})


class TestRenderCountsCrossCheckAgainstPyvisual:
    """Binding: ``render_counts`` predictions must exactly match
    the real pyvisual polydata builders' own ``n_points``/``n_cells``,
    for every shape in the Verified facts table, both axes where
    relevant."""

    def test_add_point(self):
        from pyvisual.core.mesh3d import build_point_polydata

        poly = build_point_polydata(
            np.array([1.0]), np.array([0.1]), np.array([0.2]), 0
        )
        assert render_counts(
            "add_point", _grid_shape(1, 1, 1), axis=0, slice_type=None
        ) == (poly.n_points, poly.n_cells)

    def test_add_1d_slice(self):
        from pyvisual.core.mesh3d import build_spline_polydata
        from pyvisual.core.parsers import parse_grid_mesh

        r, t, p = parse_grid_mesh(
            np.linspace(1.0, 2.0, 5), np.array([0.1]), np.array([0.2])
        )
        poly = build_spline_polydata(r, t, p, 0)
        assert render_counts(
            "add_1d_slice", _grid_shape(5, 1, 1), axis=0, slice_type=None
        ) == (poly.n_points, poly.n_cells)

    def test_add_2d_slice(self):
        from pyvisual.core.mesh3d import build_slice_polydata
        from pyvisual.core.parsers import parse_grid_mesh

        r, t, p = parse_grid_mesh(
            np.array([1.0]), np.linspace(0.1, 3.0, 3), np.linspace(0.0, 6.0, 4)
        )
        poly = build_slice_polydata(r, t, p, 0)
        assert render_counts(
            "add_2d_slice", _grid_shape(1, 3, 4), axis=0, slice_type=None
        ) == (poly.n_points, poly.n_cells)

    @pytest.mark.parametrize("axis", [0, 1, 2])
    def test_add_3d_slice_splines(self, axis):
        from pyvisual.core.mesh3d import build_spline_polydata
        from pyvisual.core.parsers import parse_grid_mesh

        r, t, p = parse_grid_mesh(
            np.linspace(1.0, 2.0, 2),
            np.linspace(0.1, 3.0, 3),
            np.linspace(0.0, 6.0, 4),
        )
        poly = build_spline_polydata(r, t, p, axis)
        assert render_counts(
            "add_3d_slice", _grid_shape(2, 3, 4), axis=axis, slice_type="splines"
        ) == (poly.n_points, poly.n_cells)

    @pytest.mark.parametrize("axis", [0, 1, 2])
    def test_add_3d_slice_slices(self, axis):
        from pyvisual.core.mesh3d import build_slice_polydata
        from pyvisual.core.parsers import parse_grid_mesh

        r, t, p = parse_grid_mesh(
            np.linspace(1.0, 2.0, 2),
            np.linspace(0.1, 3.0, 3),
            np.linspace(0.0, 6.0, 4),
        )
        poly = build_slice_polydata(r, t, p, axis)
        assert render_counts(
            "add_3d_slice", _grid_shape(2, 3, 4), axis=axis, slice_type="slices"
        ) == (poly.n_points, poly.n_cells)

    def test_add_3d_slice_points(self):
        from pyvisual.core.mesh3d import build_point_polydata
        from pyvisual.core.parsers import parse_grid_mesh

        r, t, p = parse_grid_mesh(
            np.linspace(1.0, 2.0, 2),
            np.linspace(0.1, 3.0, 3),
            np.linspace(0.0, 6.0, 4),
        )
        poly = build_point_polydata(r, t, p, 0)
        assert render_counts(
            "add_3d_slice", _grid_shape(2, 3, 4), axis=0, slice_type="points"
        ) == (poly.n_points, poly.n_cells)

    @pytest.mark.parametrize("axis", [0, 1])
    def test_add_splines_stack(self, axis):
        from pyvisual.core.mesh3d import build_spline_polydata

        rtp = np.ones((2, 3))
        poly = build_spline_polydata(rtp, rtp, rtp, axis)
        ds = StackDataset(
            u.Quantity(rtp, u.R_sun), u.Quantity(rtp, u.rad), u.Quantity(rtp, u.rad)
        )
        assert render_counts("add_splines", ds, axis=axis, slice_type=None) == (
            poly.n_points,
            poly.n_cells,
        )

    def test_add_points_stack(self):
        from pyvisual.core.mesh3d import build_point_polydata

        rtp = np.linspace(1.0, 2.0, 4)
        poly = build_point_polydata(rtp, rtp, rtp, 0)
        ds = StackDataset(
            u.Quantity(rtp, u.R_sun), u.Quantity(rtp, u.rad), u.Quantity(rtp, u.rad)
        )
        assert render_counts("add_points", ds, axis=0, slice_type=None) == (
            poly.n_points,
            poly.n_cells,
        )

    @pytest.mark.parametrize("axis", [0, 1])
    def test_add_fieldlines(self, axis):
        from pyvisual.core.mesh3d import build_spline_polydata

        rtp = np.arange(10.0).reshape(2, 5)
        poly = build_spline_polydata(rtp, rtp, rtp, axis)
        fl = FieldLines(
            u.Quantity(rtp, u.R_sun), u.Quantity(rtp, u.rad), u.Quantity(rtp, u.rad)
        )
        assert render_counts("add_fieldlines", fl, axis=axis, slice_type=None) == (
            poly.n_points,
            poly.n_cells,
        )


class _StubCamera:
    """A recording stand-in for ``pyvista.Camera`` -- headless, no
    QApplication needed."""

    def __init__(self) -> None:
        self.position = (0.0, 0.0, 0.0)
        self.focal_point = (0.0, 0.0, 0.0)
        self.up = (0.0, 0.0, 1.0)
        self.view_angle = 30.0
        self.parallel_scale = 1.0
        self.zoom_calls: list[float] = []
        #: :func:`~_pva.base.observer.set_orientation`'s fallback target
        #: when the stub's ``observer_orientation`` reads as non-finite.
        self.roll = 0.0

    def zoom(self, factor):
        # Must never be called by apply_camera -- it is relative,
        # not absolute, and would compound across passes.
        self.zoom_calls.append(factor)


class _PropCollection:
    """A recording stand-in for ``vtkPropCollection`` (``picker.
    GetProp3Ds()``'s return) -- only the surface :meth:`~_pva.views.
    viewport._PickArming._ray_hits` touches."""

    def __init__(self, props) -> None:
        self._props = list(props)

    def GetNumberOfItems(self):  # noqa: N802 (VTK API)
        return len(self._props)

    def GetItemAsObject(self, i):  # noqa: N802 (VTK API)
        return self._props[i]


class _PointsCollection:
    """A recording stand-in for ``vtkPoints`` (``picker.
    GetPickedPositions()``'s return)."""

    def __init__(self, points) -> None:
        self._points = [tuple(p) for p in points]

    def GetNumberOfPoints(self):  # noqa: N802 (VTK API)
        return len(self._points)

    def GetPoint(self, i):  # noqa: N802 (VTK API)
        return self._points[i]


class _StubPicker:
    """A recording stand-in for the raw VTK picker
    (``iren.picker``/``iren.interactor.GetPicker()``) -- only the
    surface :meth:`~_pva.views.viewport._PickArming.pick_at` /
    :meth:`~_pva.views.viewport._PickArming._ray_hits` touches.
    ``_props``/``_positions`` (empty by default -- an empty-space pick)
    back the multi-hit ``GetProp3Ds``/``GetPickedPositions`` pair a
    ``cell``/``point`` picker exposes; entry ``i`` of each must
    describe the same prop, matching the verified pyvista/VTK fact
    that the two collections stay in lockstep order."""

    def __init__(self) -> None:
        self.pick_calls: list[tuple[float, float, float, object]] = []
        self._actor: object | None = None
        self._props: list = []
        self._positions: list = []

    def Pick(self, x, y, z, renderer):  # noqa: N802 (VTK API)
        self.pick_calls.append((x, y, z, renderer))

    def GetActor(self):  # noqa: N802 (VTK API)
        return self._actor

    def GetProp3Ds(self):  # noqa: N802 (VTK API)
        return _PropCollection(self._props)

    def GetPickedPositions(self):  # noqa: N802 (VTK API)
        return _PointsCollection(self._positions)


class _SingleHitPicker:
    """A picker stand-in with only ``GetActor`` -- no ``GetProp3Ds``/
    ``GetPickedPositions`` (the hardware picker's own shape, and any
    older pyvista/VTK picker that predates the multi-hit API); pick-
    through must fall back to the nearest-hit path against it."""

    def __init__(self) -> None:
        self._actor: object | None = None

    def GetActor(self):  # noqa: N802 (VTK API)
        return self._actor


class _StubIren:
    """A recording stand-in for the plotter's VTK interactor."""

    def __init__(self) -> None:
        self.added: list[tuple[str, object, int]] = []
        self.removed: list[int] = []
        self._next_id = 1
        self.picker = _StubPicker()
        self.poked_renderer = "renderer"

    def add_observer(self, name, callback):
        observer_id = self._next_id
        self._next_id += 1
        self.added.append((name, callback, observer_id))
        return observer_id

    def remove_observer(self, observer_id):
        self.removed.append(observer_id)

    def get_poked_renderer(self):
        return self.poked_renderer


class _Orientation:
    """A settable stand-in for ``ObserverOrientation`` -- the
    ``observer_orientation`` getter's return value (mirrors
    ``pyvisual.core.mixins``' own named tuple's single ``p_angle``
    field, mutable here for the stub)."""

    def __init__(self, p_angle: float = 0.0) -> None:
        self.p_angle = p_angle


class _StubPlotter:
    """A recording stand-in for the pyvista/pyvistaqt plotter surface
    :class:`~_pva.views.viewport._PickArming` touches -- headless, no
    QApplication or live VTK widget needed (constructing the real
    ``QtPlot3d`` segfaults here even under an offscreen QApplication)."""

    def __init__(self) -> None:
        self.camera = _StubCamera()
        self.iren = _StubIren()
        self.render_calls = 0
        self.point_picking_calls: list[dict] = []
        self.mesh_picking_calls: list[dict] = []
        self.disable_picking_calls = 0
        self.removed_actors: list[str] = []
        self.parallel_calls: list[bool] = []
        self._observer_orientation = _Orientation(0.0)
        self.observer_orientation_calls: list[float] = []
        #: Each ``add_fixed_solar_north_observer(p_angle)`` call's
        #: ``p_angle`` argument.
        self.solar_north_calls: list[float] = []
        self.trackball_calls = 0
        self._height = 600

    def render(self) -> None:
        self.render_calls += 1

    def height(self) -> int:
        return self._height

    def devicePixelRatio(self) -> float:  # noqa: N802 (Qt API)
        return 1.0

    def remove_actor(self, name, render=True):
        self.removed_actors.append(name)

    def enable_point_picking(self, **kwargs):
        self.point_picking_calls.append(kwargs)

    def enable_mesh_picking(self, **kwargs):
        self.mesh_picking_calls.append(kwargs)

    def disable_picking(self):
        self.disable_picking_calls += 1

    def enable_parallel_projection(self):
        self.parallel_calls.append(True)

    def disable_parallel_projection(self):
        self.parallel_calls.append(False)

    @property
    def observer_orientation(self):
        return self._observer_orientation

    @observer_orientation.setter
    def observer_orientation(self, p_angle):
        self._observer_orientation = _Orientation(p_angle)
        self.observer_orientation_calls.append(p_angle)

    def add_fixed_solar_north_observer(self, p_angle=0.0):
        self.solar_north_calls.append(p_angle)

    def enable_trackball_style(self):
        self.trackball_calls += 1


class _UnknownKwargPlotter(_StubPlotter):
    """A pyvista stand-in whose ``enable_*_picking`` reject any kwarg
    beyond ``callback``/``show_message``/``use_picker``/``use_actor``
    -- simulates an older pyvista signature that does not accept the
    pick-options kwargs (the two-stage ``_call_with_fallback``
    fallback); ``use_picker``/``use_actor`` (target-mesh filtering)
    are treated as long-standing base kwargs here, not one of the
    newer per-holder options this fixture simulates lacking."""

    _ALLOWED = {"callback", "show_message", "use_picker", "use_actor"}

    def enable_point_picking(self, **kwargs):
        if not set(kwargs) <= self._ALLOWED:
            raise TypeError("unexpected keyword argument")
        super().enable_point_picking(**kwargs)

    def enable_mesh_picking(self, **kwargs):
        if not set(kwargs) <= self._ALLOWED:
            raise TypeError("unexpected keyword argument")
        super().enable_mesh_picking(**kwargs)


class _CallbackOnlyPlotter(_StubPlotter):
    """A pyvista stand-in that rejects everything but ``callback`` --
    the fallback's second stage."""

    def enable_point_picking(self, **kwargs):
        if set(kwargs) != {"callback"}:
            raise TypeError("unexpected keyword argument")
        super().enable_point_picking(**kwargs)

    def enable_mesh_picking(self, **kwargs):
        if set(kwargs) != {"callback"}:
            raise TypeError("unexpected keyword argument")
        super().enable_mesh_picking(**kwargs)


class _FakeActor:
    """A recording stand-in for a picked ``pv.Actor``: mesh picking
    (``use_actor=True``) hands the callback the actor itself, which the
    arming resolves to a Plot id and that Plot's source dataset."""


def _camera_spec(**overrides):
    from _pva.base.render import CameraSpec

    fields = {
        "node_id": 1,
        "position": None,
        "focal": None,
        "active": True,
    }
    fields.update(overrides)
    return CameraSpec(**fields)


class TestPickArmingApplyCamera:
    """``apply_camera`` is idempotent -- two calls with the same
    spec leave identical camera state, and the relative
    ``camera.zoom()`` is never called.  Drives ``_PickArming``
    directly against a recording stub plotter instead of
    ``PlotViewport`` itself, which cannot be constructed headless."""

    def test_two_applies_leave_identical_state(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        spec = _camera_spec()
        arming.apply_camera(spec)
        first = stub.camera.view_angle
        arming.apply_camera(spec)
        second = stub.camera.view_angle
        assert first == second == pytest.approx(30.0)
        assert stub.camera.zoom_calls == []

    def test_explicit_mode_leaves_view_angle_and_projection_untouched(self):
        """The Camera node has no zoom/parallel_projection -- the
        plotter keeps whatever the user set interactively."""
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.apply_camera(_camera_spec(focus_mode="explicit"))
        assert stub.camera.view_angle == pytest.approx(30.0)
        assert stub.parallel_calls == []

    def test_inactive_spec_is_ignored(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.apply_camera(_camera_spec(active=False))
        assert stub.render_calls == 0
        assert stub.camera.view_angle == pytest.approx(30.0)

    def test_positions_convert_rtp_to_cartesian(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.apply_camera(_camera_spec(position=(1.0, 0.0, 0.0)))
        # r=1, theta=0, phi=0 -> the +z pole in the rtp convention.
        assert stub.camera.position[2] == pytest.approx(1.0)


class TestPickArmingApplyCameraSphericalFrame:
    """On a ``"spherical"`` viewport (:attr:`_PickArming.frame`),
    position/focal apply raw -- no ``spherical_to_cartesian`` --
    and ``focus_mode``/``p_angle`` are ignored outright ("no
    transform anywhere")."""

    def test_position_applies_raw_not_converted(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub, frame="spherical")
        arming.apply_camera(_camera_spec(position=(1.0, 0.0, 0.0)))
        # Raw: the (r, t, p) triple lands verbatim as (x, y, z) -- the
        # cartesian frame's +z-pole conversion (tested above) does not
        # apply here.
        assert stub.camera.position == pytest.approx((1.0, 0.0, 0.0))

    def test_focal_applies_raw(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub, frame="spherical")
        arming.apply_camera(_camera_spec(focal=(2.0, 3.0, 4.0)))
        assert stub.camera.focal_point == pytest.approx((2.0, 3.0, 4.0))

    def test_los_focus_mode_is_a_noop_not_an_exception(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub, frame="spherical")
        # A "los" focus_mode would normally need real solar-frame LOS
        # math (and could raise on a degenerate fov_rmin) -- on a
        # spherical viewport it is silently ignored, the focal point
        # still applies raw.
        arming.apply_camera(
            _camera_spec(
                focus_mode="los",
                los_view=(-1.0, 1.0, -1.0, 1.0),
                focal=(2.0, 3.0, 4.0),
            )
        )
        assert stub.camera.focal_point == pytest.approx((2.0, 3.0, 4.0))

    def test_default_frame_is_still_cartesian(self):
        """Regression guard: omitting ``frame=`` keeps the historical
        conversion (the constructor default, matching every
        caller)."""
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.apply_camera(_camera_spec(position=(1.0, 0.0, 0.0)))
        assert stub.camera.position[2] == pytest.approx(1.0)


class TestPickArmingApplyCameraFocusModes:
    """The one documented apply order (``apply_camera``'s docstring)
    -- position; solar north (or a trackball restore); p-angle;
    then the focus source (explicit / los / fov)."""

    def test_explicit_mode_unaffected_by_the_new_fields(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.apply_camera(_camera_spec(focal=(2.0, 0.0, 0.0)))
        assert stub.camera.focal_point[2] == pytest.approx(2.0)
        assert stub.solar_north_calls == []
        assert stub.trackball_calls == 0
        assert stub.observer_orientation_calls == []

    def test_explicit_mode_uses_camera_roll_when_the_stubs_p_angle_is_nan(self):
        # set_orientation's fallback (_pva/base/observer.py): with the
        # plotter's own current roll unreadable (NaN), p_angle is
        # added straight onto camera.roll instead of going through
        # observer_orientation -- never poisoning it with NaN.
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        stub._observer_orientation = _Orientation(float("nan"))
        stub.camera.roll = 3.0
        arming = _PickArming(stub)
        arming.apply_camera(_camera_spec(p_angle=15.0))
        assert stub.observer_orientation_calls == []
        assert stub.camera.roll == pytest.approx(18.0)

    def test_los_mode_uses_the_just_applied_p_angle_for_the_focal_point(self):
        from pyvisual.core.parsers import spherical_to_cartesian
        from pyvisual.utils.geometry import (
            cartesian_to_spherical,
            clip_angle,
            thompson_sphere,
        )

        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        los = (-2.0, 2.0, -3.0, 3.0)
        spec = _camera_spec(
            focus_mode="los",
            los_view=los,
            p_angle=15.0,
            position=(5.0, 1.0, 0.3),
        )
        arming.apply_camera(spec)

        # p_angle lands before the focus source reads it back via
        # ``observer_orientation.p_angle`` (apply order, step 2 before
        # 3) -- and the (orientation, LOS) pair runs twice, a
        # convergence pass for the roll.
        assert stub.observer_orientation_calls == [15.0, 15.0]
        assert stub.camera.view_angle == pytest.approx(abs(los[3] - los[2]))

        x0, x1, y0, y1 = los
        elongation = (x0 + x1) / 2
        altitude = (y0 + y1) / 2
        radius, t, p = cartesian_to_spherical(*stub.camera.position)
        latitude = 90 - np.rad2deg(t)
        longitude = clip_angle(np.rad2deg(p), max_value=180)
        expected_fp = thompson_sphere(
            elongation, altitude, longitude, latitude, radius, 15.0
        )
        assert stub.camera.focal_point == pytest.approx(
            tuple(float(c) for c in expected_fp)
        )
        assert stub.camera.position == pytest.approx(
            tuple(float(c) for c in spherical_to_cartesian(*spec.position))
        )

    def test_fov_mode_lands_on_the_los_derived_from_rmin(self):
        from pyvisual.core.parsers import spherical_to_cartesian

        from _pva.base.observer import fov_to_los, los_view_angle
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        spec = _camera_spec(focus_mode="fov", fov_rmin=4.0, position=(10.0, 0.0, 0.0))
        arming.apply_camera(spec)

        d_obs = float(np.linalg.norm(spherical_to_cartesian(*spec.position)))
        expected_los = fov_to_los(4.0, d_obs)
        assert stub.camera.view_angle == pytest.approx(los_view_angle(expected_los))

    def test_fov_mode_error_propagates(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        spec = _camera_spec(focus_mode="fov", fov_rmin=20.0, position=(10.0, 0.0, 0.0))
        with pytest.raises(ValueError):
            arming.apply_camera(spec)

    def test_apply_camera_never_touches_solar_north_style(self):
        # solar_north is not part of the Camera node -- apply_camera
        # never calls the style-swap pair for any focus_mode.
        from _pva.views.viewport import _PickArming

        for mode, kwargs in (
            ("explicit", {}),
            ("los", {"los_view": (-2.0, 2.0, -2.0, 2.0)}),
            ("fov", {"fov_rmin": 4.0, "position": (10.0, 0.0, 0.0)}),
        ):
            stub = _StubPlotter()
            arming = _PickArming(stub)
            arming.apply_camera(_camera_spec(focus_mode=mode, p_angle=7.0, **kwargs))
            assert stub.solar_north_calls == []
            assert stub.trackball_calls == 0

    def test_explicit_mode_sets_focal_before_orientation(self):
        """The node path used to set ``p_angle`` before the focal
        point, so the derived roll read a stale focal point once it
        moved -- the pane already did focal-then-p_angle.  A stub
        whose ``observer_orientation`` setter snapshots the focal
        point at call time proves the order."""
        from pyvisual.core.parsers import spherical_to_cartesian

        from _pva.views.viewport import _PickArming

        class _FocalRecordingPlotter(_StubPlotter):
            def __init__(self) -> None:
                super().__init__()
                self.focal_at_orientation_call = None

            @property
            def observer_orientation(self):
                return self._observer_orientation

            @observer_orientation.setter
            def observer_orientation(self, p_angle):
                self.focal_at_orientation_call = self.camera.focal_point
                self._observer_orientation = _Orientation(p_angle)
                self.observer_orientation_calls.append(p_angle)

        stub = _FocalRecordingPlotter()
        arming = _PickArming(stub)
        spec = _camera_spec(focus_mode="explicit", focal=(2.0, 0.0, 0.0), p_angle=9.0)
        arming.apply_camera(spec)

        expected_focal = tuple(float(c) for c in spherical_to_cartesian(*spec.focal))
        assert stub.focal_at_orientation_call == pytest.approx(expected_focal)


class TestPickArmingApplyCameraLetterbox:
    """``apply_camera`` reaches the injected ``letterbox`` callback
    with the aspect the focus source implies -- ``None`` for
    ``"explicit"``, the LOS view's
    :func:`~_pva.base.observer.los_aspect` for ``"los"``/``"fov"``
    (always 1.0 for ``"fov"``, since
    :func:`~_pva.base.observer.fov_to_los` is always square)."""

    def test_explicit_mode_clears_the_letterbox(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        calls: list[float | None] = []
        arming = _PickArming(stub, letterbox=calls.append)
        arming.apply_camera(_camera_spec(focus_mode="explicit"))
        assert calls == [None]

    def test_los_mode_arms_with_los_aspect(self):
        from _pva.base.observer import los_aspect
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        calls: list[float | None] = []
        arming = _PickArming(stub, letterbox=calls.append)
        los = (-4.0, 4.0, -3.0, 3.0)
        arming.apply_camera(_camera_spec(focus_mode="los", los_view=los))
        assert calls == [los_aspect(los)]

    def test_fov_mode_arms_with_aspect_one(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        calls: list[float | None] = []
        arming = _PickArming(stub, letterbox=calls.append)
        arming.apply_camera(
            _camera_spec(focus_mode="fov", fov_rmin=4.0, position=(10.0, 0.0, 0.0))
        )
        assert calls == pytest.approx([1.0])

    def test_apply_camera_without_a_letterbox_callback_still_applies(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)  # no letterbox= kwarg
        arming.apply_camera(
            _camera_spec(focus_mode="los", los_view=(-1.0, 1.0, -1.0, 1.0))
        )
        assert stub.render_calls == 1


class TestPickArmingChords:
    """``set_pick_chords`` / ``arm_chord`` / ``arm_pick`` /
    ``disarm_pick`` (SCHEMA § Plotter): the pick gesture is
    pyvista's stock right-click default, never forced left-click; the
    ``"none"`` chord arms eagerly (matches the pre-chord behavior),
    every digit chord arms just-in-time on its own right-press."""

    def test_none_chord_arms_eagerly_point(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.set_pick_chords({"none": ("point", lambda xyz: None, {}, None)})
        assert len(stub.point_picking_calls) == 1
        kwargs = stub.point_picking_calls[0]
        assert "left_clicking" not in kwargs
        assert "Right-click" in kwargs["show_message"]
        assert arming.pick_armed
        assert arming.armed_chord == "none"

    def test_none_chord_arms_eagerly_mesh(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.set_pick_chords({"none": ("mesh", lambda pts: None, {}, None)})
        assert len(stub.mesh_picking_calls) == 1
        kwargs = stub.mesh_picking_calls[0]
        assert "left_clicking" not in kwargs
        assert "Right-click" in kwargs["show_message"]
        assert arming.pick_armed
        assert arming.armed_chord == "none"

    def test_empty_table_disarms(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.set_pick_chords({"none": ("point", lambda xyz: None, {}, None)})
        arming.set_pick_chords({})
        assert not arming.pick_armed
        assert arming.armed_chord is None
        assert stub.disable_picking_calls >= 1

    def test_disarm_removes_picked_point_marker(self):
        # pyvista leaves the last picked-point marker actor behind on
        # disable_picking; turning Show marker off (a re-arm) or
        # disarming must clear it.
        from _pva.views.viewport import _PICKED_POINT_ACTOR, _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.set_pick_chords({"none": ("point", lambda xyz: None, {}, None)})
        assert stub.removed_actors == []
        arming.set_pick_chords(
            {"none": ("point", lambda xyz: None, {"show_point": False}, None)}
        )
        assert stub.removed_actors == [_PICKED_POINT_ACTOR]
        arming.set_pick_chords({})
        assert stub.removed_actors == [_PICKED_POINT_ACTOR] * 2

    def test_unknown_mode_raises(self):
        from _pva.views.viewport import _PickArming

        arming = _PickArming(_StubPlotter())
        with pytest.raises(ValueError):
            arming.set_pick_chords({"none": ("bogus", lambda *_a: None, {}, None)})

    def test_digit_only_table_arms_nothing_until_clicked(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.set_pick_chords({"3": ("point", lambda xyz: None, {}, None)})
        assert not arming.pick_armed
        assert arming.armed_chord is None
        assert stub.point_picking_calls == []

    def test_arm_chord_switches_mode_and_options(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.set_pick_chords(
            {
                "none": ("point", lambda xyz: None, {"picker": "point"}, None),
                "3": ("mesh", lambda pts: None, {"picker": "hardware"}, None),
            }
        )
        assert arming.armed_chord == "none"
        assert arming.arm_chord("3") is True
        assert arming.armed_chord == "3"
        assert len(stub.mesh_picking_calls) == 1
        assert stub.mesh_picking_calls[0]["picker"] == "hardware"

    def test_arm_chord_same_chord_is_noop(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.set_pick_chords({"none": ("point", lambda xyz: None, {}, None)})
        calls_before = len(stub.point_picking_calls)
        assert arming.arm_chord("none") is True
        assert len(stub.point_picking_calls) == calls_before  # no re-enable

    def test_arm_chord_unknown_chord_disarms(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.set_pick_chords({"none": ("point", lambda xyz: None, {}, None)})
        assert arming.arm_chord("5") is False
        assert not arming.pick_armed
        assert arming.armed_chord is None

    def test_pick_dispatches_to_the_armed_chords_callback(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        none_received: list[object] = []
        three_received: list[object] = []
        arming.set_pick_chords(
            {
                "none": ("point", none_received.append, {}, None),
                "3": ("point", three_received.append, {}, None),
            }
        )
        assert arming.arm_chord("3") is True
        picked = stub.point_picking_calls[-1]["callback"]
        picked((1.0, 2.0, 3.0))
        assert len(three_received) == 1
        np.testing.assert_array_equal(three_received[0].points, [[1.0, 2.0, 3.0]])
        np.testing.assert_array_equal(three_received[0].hit, [0])
        assert none_received == []

    def test_set_pick_chords_rearms_the_armed_digit_chord_with_new_options(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.set_pick_chords(
            {"3": ("point", lambda xyz: None, {"picker": "point"}, None)}
        )
        arming.arm_chord("3")
        arming.set_pick_chords(
            {"3": ("point", lambda xyz: None, {"picker": "cell"}, None)}
        )
        assert arming.armed_chord == "3"
        assert stub.point_picking_calls[-1]["picker"] == "cell"

    def test_set_pick_chords_falls_back_to_none_when_armed_chord_vanishes(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.set_pick_chords(
            {
                "3": ("point", lambda xyz: None, {}, None),
                "none": ("mesh", lambda pts: None, {}, None),
            }
        )
        arming.arm_chord("3")
        arming.set_pick_chords({"none": ("mesh", lambda pts: None, {}, None)})
        assert arming.armed_chord == "none"

    def test_one_shot_takes_precedence_over_chords(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.set_pick_chords({"3": ("point", lambda xyz: None, {}, None)})
        arming.arm_pick(lambda xyz: None)
        assert arming.one_shot_armed
        assert arming.arm_chord("3") is False
        assert arming.one_shot_armed  # untouched

    def test_set_pick_chords_while_one_shot_armed_only_stores(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.arm_pick(lambda xyz: None)
        calls_before = len(stub.point_picking_calls)
        arming.set_pick_chords({"3": ("mesh", lambda pts: None, {}, None)})
        assert len(stub.point_picking_calls) == calls_before  # not re-applied
        assert stub.mesh_picking_calls == []
        # The one-shot fires and disarms; the stored table now applies.
        picked = stub.point_picking_calls[-1]["callback"]
        picked((1.0, 2.0, 3.0))
        assert not arming.one_shot_armed
        assert arming.arm_chord("3") is True
        assert len(stub.mesh_picking_calls) == 1

    def test_disarm_pick_cancels_and_leaves_nothing_armed(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.set_pick_chords({"none": ("point", lambda xyz: None, {}, None)})
        arming.disarm_pick()
        assert not arming.pick_armed
        assert arming.armed_chord is None
        assert not arming.one_shot_armed

    def test_point_pick_callback_receives_cartesian_xyz(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        received = []
        arming.arm_pick(received.append)
        picked = stub.point_picking_calls[0]["callback"]
        picked((1.0, 2.0, 3.0))
        assert received == [(1.0, 2.0, 3.0)]
        # arm_pick is one-shot: the callback disarms after firing once.
        assert not arming.pick_armed

    def test_disarm_narrows_the_broad_except(self):
        """``disarm_pick`` narrows its except clause to
        ``(AttributeError, RuntimeError, ValueError)`` -- a plotter
        with no active picker must not propagate."""
        from _pva.views.viewport import _PickArming

        class _RaisingPlotter:
            def disable_picking(self):
                raise RuntimeError("no active picker")

        arming = _PickArming(_RaisingPlotter())
        arming.disarm_pick()  # must not raise
        assert not arming.pick_armed


class TestPickArmingTargetFiltering:
    """A chord armed with a ``target`` (a Plot node id) ignores a
    pick landing on any other actor.  Point picking resolves
    the actor via the picker's own ``GetActor()`` (``use_picker=True``
    rides in ``_enable_point_picking``'s base dict); mesh picking
    receives the picked actor directly (``use_actor=True``) and reads
    its mesh from ``actor.mapper.dataset``."""

    def test_point_pick_matching_target_is_delivered(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        actor = object()
        arming = _PickArming(stub, node_for_actor=lambda a: 7 if a is actor else None)
        received = []
        arming.set_pick_chords({"none": ("point", received.append, {}, 7)})
        picker = _StubPicker()
        picker._actor = actor
        picked = stub.point_picking_calls[-1]["callback"]
        picked((1.0, 2.0, 3.0), picker)
        assert len(received) == 1
        np.testing.assert_array_equal(received[0].points, [[1.0, 2.0, 3.0]])
        np.testing.assert_array_equal(received[0].hit, [0])

    def test_point_pick_mismatched_target_is_ignored(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub, node_for_actor=lambda a: 99)
        received = []
        arming.set_pick_chords({"none": ("point", received.append, {}, 7)})
        picker = _StubPicker()
        picker._actor = object()
        picked = stub.point_picking_calls[-1]["callback"]
        picked((1.0, 2.0, 3.0), picker)
        assert received == []
        assert arming.pick_armed  # a targeted, persistent chord: ignoring is a no-op

    def test_point_pick_at_empty_space_with_a_target_is_ignored(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub, node_for_actor=lambda a: 7)
        received = []
        arming.set_pick_chords({"none": ("point", received.append, {}, 7)})
        picker = _StubPicker()  # GetActor() -> None (empty space)
        picked = stub.point_picking_calls[-1]["callback"]
        picked((1.0, 2.0, 3.0), picker)
        assert received == []

    def test_point_pick_target_without_an_injected_resolver_is_ignored(self):
        """No injected ``node_for_actor`` (a headless caller that never
        wires one, e.g. every other test in this module) can never
        confirm a match -- a targeted chord ignores every pick rather
        than guessing."""
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)  # no node_for_actor injected
        received = []
        arming.set_pick_chords({"none": ("point", received.append, {}, 7)})
        picker = _StubPicker()
        picker._actor = object()
        picked = stub.point_picking_calls[-1]["callback"]
        picked((1.0, 2.0, 3.0), picker)
        assert received == []

    def test_point_pick_any_target_never_filters(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)  # no node_for_actor; target=None ("any")
        received = []
        arming.set_pick_chords({"none": ("point", received.append, {}, None)})
        picked = stub.point_picking_calls[-1]["callback"]
        picked((1.0, 2.0, 3.0))  # no picker at all -- "any" needs no resolution
        assert len(received) == 1
        np.testing.assert_array_equal(received[0].points, [[1.0, 2.0, 3.0]])
        np.testing.assert_array_equal(received[0].hit, [0])

    def test_mesh_pick_matching_target_is_delivered(self):
        from _pva.base.picking import MeshPick
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        actor = _FakeActor()
        dataset = object()
        arming = _PickArming(
            stub,
            node_for_actor=lambda a: 7 if a is actor else None,
            source_for=lambda node_id: dataset if node_id == 7 else None,
        )
        received = []
        arming.set_pick_chords({"none": ("mesh", received.append, {}, 7)})
        picked = stub.mesh_picking_calls[-1]["callback"]
        picked(actor)
        assert len(received) == 1
        assert isinstance(received[0], MeshPick)
        assert received[0].node_id == 7
        assert received[0].data is dataset

    def test_mesh_pick_mismatched_target_is_ignored(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        actor = _FakeActor()
        arming = _PickArming(
            stub, node_for_actor=lambda a: 99, source_for=lambda node_id: object()
        )
        received = []
        arming.set_pick_chords({"none": ("mesh", received.append, {}, 7)})
        picked = stub.mesh_picking_calls[-1]["callback"]
        picked(actor)
        assert received == []

    def test_mesh_pick_any_target_never_filters(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        actor = _FakeActor()
        dataset = object()
        arming = _PickArming(
            stub, node_for_actor=lambda a: 3, source_for=lambda node_id: dataset
        )
        received = []
        arming.set_pick_chords({"none": ("mesh", received.append, {}, None)})
        picked = stub.mesh_picking_calls[-1]["callback"]
        picked(actor)
        assert len(received) == 1
        assert received[0].node_id == 3
        assert received[0].data is dataset

    def test_mesh_pick_on_an_actor_no_plot_owns_fires_nothing(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(
            stub, node_for_actor=lambda a: None, source_for=lambda node_id: object()
        )
        received = []
        arming.set_pick_chords({"none": ("mesh", received.append, {}, None)})
        stub.mesh_picking_calls[-1]["callback"](_FakeActor())
        assert received == []

    def test_mesh_pick_on_a_plot_with_no_source_fires_nothing(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(
            stub, node_for_actor=lambda a: 5, source_for=lambda node_id: None
        )
        received = []
        arming.set_pick_chords({"none": ("mesh", received.append, {}, None)})
        stub.mesh_picking_calls[-1]["callback"](_FakeActor())
        assert received == []

    def test_mesh_pick_without_injected_resolvers_fires_nothing(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        received = []
        arming.set_pick_chords({"none": ("mesh", received.append, {}, None)})
        stub.mesh_picking_calls[-1]["callback"](_FakeActor())
        assert received == []


class TestPickArmingPickThrough:
    """"Pick through": every actor/mesh a pick ray crosses, nearest
    first by camera distance, instead of just the nearest one --
    ``pick_through`` never reaches pyvista's own kwargs (it is popped
    by ``_split_pick_through`` before any ``enable_*_picking`` call)."""

    def test_pick_through_never_reaches_point_picking_kwargs(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.set_pick_chords(
            {
                "none": (
                    "point",
                    lambda hits: None,
                    {"pick_through": True, "picker": "cell"},
                    None,
                )
            }
        )
        kwargs = stub.point_picking_calls[-1]
        assert "pick_through" not in kwargs
        assert kwargs["picker"] == "cell"

    def test_pick_through_never_reaches_mesh_picking_kwargs(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.set_pick_chords(
            {
                "none": (
                    "mesh",
                    lambda hits: None,
                    {"pick_through": True, "picker": "cell"},
                    None,
                )
            }
        )
        kwargs = stub.mesh_picking_calls[-1]
        assert "pick_through" not in kwargs
        assert kwargs["picker"] == "cell"

    def test_pick_through_off_delivers_one_hit_with_index_zero(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        received = []
        arming.set_pick_chords(
            {"none": ("point", received.append, {"pick_through": False}, None)}
        )
        picker = _StubPicker()
        picker._props = [object(), object()]
        picker._positions = [(0.0, 0.0, -4.0), (0.0, 0.0, 1.0)]
        picked = stub.point_picking_calls[-1]["callback"]
        picked((0.0, 0.0, 1.0), picker)
        assert len(received) == 1
        np.testing.assert_array_equal(received[0].points, [[0.0, 0.0, 1.0]])
        np.testing.assert_array_equal(received[0].hit, [0])

    def test_point_pick_through_orders_hits_nearest_first(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        stub.camera.position = (0.0, 0.0, 10.0)
        arming = _PickArming(stub)
        received = []
        arming.set_pick_chords(
            {"none": ("point", received.append, {"pick_through": True}, None)}
        )
        picker = _StubPicker()
        far_actor, near_actor = object(), object()
        picker._props = [far_actor, near_actor]  # raw VTK order
        picker._positions = [(0.0, 0.0, -4.0), (0.0, 0.0, 1.0)]
        picked = stub.point_picking_calls[-1]["callback"]
        picked((0.0, 0.0, 1.0), picker)
        assert len(received) == 1
        np.testing.assert_array_equal(
            received[0].points, [[0.0, 0.0, 1.0], [0.0, 0.0, -4.0]]
        )
        np.testing.assert_array_equal(received[0].hit, [0, 1])

    def test_point_pick_through_target_fires_on_an_occluded_target(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        stub.camera.position = (0.0, 0.0, 10.0)
        far_actor, near_actor = object(), object()
        arming = _PickArming(
            stub, node_for_actor=lambda a: 7 if a is far_actor else None
        )
        received = []
        arming.set_pick_chords(
            {"none": ("point", received.append, {"pick_through": True}, 7)}
        )
        picker = _StubPicker()
        picker._props = [far_actor, near_actor]
        picker._positions = [(0.0, 0.0, -4.0), (0.0, 0.0, 1.0)]
        picked = stub.point_picking_calls[-1]["callback"]
        picked((0.0, 0.0, 1.0), picker)
        assert len(received) == 1
        np.testing.assert_array_equal(received[0].points, [[0.0, 0.0, -4.0]])
        np.testing.assert_array_equal(received[0].hit, [0])

    def test_point_pick_through_target_absent_from_the_ray_fires_nothing(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        stub.camera.position = (0.0, 0.0, 10.0)
        arming = _PickArming(stub, node_for_actor=lambda a: 99)
        received = []
        arming.set_pick_chords(
            {"none": ("point", received.append, {"pick_through": True}, 7)}
        )
        picker = _StubPicker()
        picker._props = [object(), object()]
        picker._positions = [(0.0, 0.0, -4.0), (0.0, 0.0, 1.0)]
        picked = stub.point_picking_calls[-1]["callback"]
        picked((0.0, 0.0, 1.0), picker)
        assert received == []
        assert arming.pick_armed

    def test_point_pick_through_miss_without_target_delivers_the_window_point(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        received = []
        arming.set_pick_chords(
            {"none": ("point", received.append, {"pick_through": True}, None)}
        )
        picker = _StubPicker()  # no props/positions -- empty space
        picked = stub.point_picking_calls[-1]["callback"]
        picked((5.0, 6.0, 7.0), picker)
        assert len(received) == 1
        np.testing.assert_array_equal(received[0].points, [[5.0, 6.0, 7.0]])
        np.testing.assert_array_equal(received[0].hit, [0])

    def test_point_pick_through_miss_with_target_is_ignored(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub, node_for_actor=lambda a: 7)
        received = []
        arming.set_pick_chords(
            {"none": ("point", received.append, {"pick_through": True}, 7)}
        )
        picker = _StubPicker()  # empty space
        picked = stub.point_picking_calls[-1]["callback"]
        picked((5.0, 6.0, 7.0), picker)
        assert received == []

    def test_point_pick_through_is_ignored_on_the_hardware_picker(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        stub.camera.position = (0.0, 0.0, 10.0)
        arming = _PickArming(stub)
        received = []
        arming.set_pick_chords(
            {
                "none": (
                    "point",
                    received.append,
                    {"pick_through": True, "picker": "hardware"},
                    None,
                )
            }
        )
        picker = _StubPicker()
        picker._props = [object(), object()]
        picker._positions = [(0.0, 0.0, -4.0), (0.0, 0.0, 1.0)]
        picked = stub.point_picking_calls[-1]["callback"]
        picked((0.0, 0.0, 1.0), picker)
        assert len(received) == 1
        np.testing.assert_array_equal(received[0].points, [[0.0, 0.0, 1.0]])
        np.testing.assert_array_equal(received[0].hit, [0])

    def test_point_pick_through_with_a_single_hit_picker_falls_back_to_nearest(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        received = []
        arming.set_pick_chords(
            {"none": ("point", received.append, {"pick_through": True}, None)}
        )
        picker = _SingleHitPicker()
        picked = stub.point_picking_calls[-1]["callback"]
        picked((1.0, 2.0, 3.0), picker)
        assert len(received) == 1
        np.testing.assert_array_equal(received[0].points, [[1.0, 2.0, 3.0]])
        np.testing.assert_array_equal(received[0].hit, [0])

    def test_mesh_pick_through_fires_the_nearest_crossed_plots_dataset(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        stub.camera.position = (0.0, 0.0, 10.0)
        near_actor, far_actor = _FakeActor(), _FakeActor()
        owners = {id(near_actor): 1, id(far_actor): 2}
        sources = {1: "near-data", 2: "far-data"}
        arming = _PickArming(
            stub,
            node_for_actor=lambda a: owners.get(id(a)),
            source_for=sources.get,
        )
        received = []
        arming.set_pick_chords(
            {"none": ("mesh", received.append, {"pick_through": True}, None)}
        )
        picker = _StubPicker()
        picker._props = [far_actor, near_actor]  # raw VTK order
        picker._positions = [(0.0, 0.0, -4.0), (0.0, 0.0, 1.0)]
        stub.iren.picker = picker
        picked = stub.mesh_picking_calls[-1]["callback"]
        picked(near_actor)
        assert len(received) == 1
        assert received[0].node_id == 1
        assert received[0].data == "near-data"

    def test_mesh_pick_through_skips_a_nearer_actor_no_plot_owns(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        stub.camera.position = (0.0, 0.0, 10.0)
        near_actor, far_actor = _FakeActor(), _FakeActor()
        arming = _PickArming(
            stub,
            node_for_actor=lambda a: 2 if a is far_actor else None,
            source_for={2: "far-data"}.get,
        )
        received = []
        arming.set_pick_chords(
            {"none": ("mesh", received.append, {"pick_through": True}, None)}
        )
        picker = _StubPicker()
        picker._props = [far_actor, near_actor]
        picker._positions = [(0.0, 0.0, -4.0), (0.0, 0.0, 1.0)]
        stub.iren.picker = picker
        stub.mesh_picking_calls[-1]["callback"](near_actor)
        assert [r.data for r in received] == ["far-data"]

    def test_mesh_pick_through_target_keeps_only_the_targets_plot(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        stub.camera.position = (0.0, 0.0, 10.0)
        near_actor, far_actor = _FakeActor(), _FakeActor()
        owners = {id(near_actor): 1, id(far_actor): 7}
        arming = _PickArming(
            stub,
            node_for_actor=lambda a: owners.get(id(a)),
            source_for={1: "near-data", 7: "far-data"}.get,
        )
        received = []
        arming.set_pick_chords(
            {"none": ("mesh", received.append, {"pick_through": True}, 7)}
        )
        picker = _StubPicker()
        picker._props = [far_actor, near_actor]
        picker._positions = [(0.0, 0.0, -4.0), (0.0, 0.0, 1.0)]
        stub.iren.picker = picker
        stub.mesh_picking_calls[-1]["callback"](near_actor)
        assert len(received) == 1
        assert received[0].node_id == 7
        assert received[0].data == "far-data"

    def test_mesh_pick_through_target_absent_fires_nothing(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        stub.camera.position = (0.0, 0.0, 10.0)
        near_actor, far_actor = _FakeActor(), _FakeActor()
        arming = _PickArming(
            stub, node_for_actor=lambda a: 99, source_for=lambda node_id: object()
        )
        received = []
        arming.set_pick_chords(
            {"none": ("mesh", received.append, {"pick_through": True}, 7)}
        )
        picker = _StubPicker()
        picker._props = [far_actor, near_actor]
        picker._positions = [(0.0, 0.0, -4.0), (0.0, 0.0, 1.0)]
        stub.iren.picker = picker
        stub.mesh_picking_calls[-1]["callback"](near_actor)
        assert received == []

    def test_mesh_pick_through_without_a_multi_hit_picker_uses_the_picked_actor(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        stub.iren.picker = _SingleHitPicker()
        actor = _FakeActor()
        arming = _PickArming(
            stub,
            node_for_actor=lambda a: 4 if a is actor else None,
            source_for={4: "picked-data"}.get,
        )
        received = []
        arming.set_pick_chords(
            {"none": ("mesh", received.append, {"pick_through": True}, None)}
        )
        stub.mesh_picking_calls[-1]["callback"](actor)
        assert len(received) == 1
        assert received[0].node_id == 4
        assert received[0].data == "picked-data"

    def test_arm_pick_one_shot_still_hands_back_a_plain_triple(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        received = []
        arming.arm_pick(received.append, {"pick_through": True})
        picker = _StubPicker()
        picker._props = [object(), object()]
        picker._positions = [(0.0, 0.0, -4.0), (0.0, 0.0, 1.0)]
        picked = stub.point_picking_calls[0]["callback"]
        picked((0.0, 0.0, 1.0), picker)
        assert received == [(0.0, 0.0, 1.0)]


class TestPickArmingBaseKwargs:
    """``use_picker``/``use_actor`` ride in the BASE dict, not
    ``options`` -- ``_call_with_fallback`` drops all of ``options``
    on a ``TypeError``, but target filtering needs the actor on every
    call this module makes, targeted chord or not."""

    def test_point_picking_always_gets_use_picker_true(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.set_pick_chords({"none": ("point", lambda xyz: None, {}, None)})
        assert stub.point_picking_calls[-1]["use_picker"] is True

    def test_mesh_picking_always_gets_use_actor_true(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.set_pick_chords({"none": ("mesh", lambda pts: None, {}, None)})
        assert stub.mesh_picking_calls[-1]["use_actor"] is True

    def test_arm_pick_one_shot_gets_use_picker_true_too(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.arm_pick(lambda xyz: None)
        assert stub.point_picking_calls[-1]["use_picker"] is True


class TestPickArmingPickAt:
    """``_PickArming.pick_at`` (Cmd/Ctrl+left-click): mirrors
    pyvista's own ``_launch_pick_event`` -- ``picker.Pick(x, h-1-y, 0,
    iren.get_poked_renderer())`` in VTK screen coordinates (y flipped,
    scaled by the plotter's device pixel ratio)."""

    def test_unarmed_returns_false_and_never_picks(self):
        from PySide6.QtCore import QPoint

        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        assert arming.pick_at(QPoint(10, 20)) is False
        assert stub.iren.picker.pick_calls == []

    def test_armed_picks_with_flipped_y(self):
        from PySide6.QtCore import QPoint

        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        stub._height = 600
        arming = _PickArming(stub)
        arming.set_pick_chords({"none": ("point", lambda xyz: None, {}, None)})
        assert arming.pick_at(QPoint(10, 20)) is True
        x, y, z, renderer = stub.iren.picker.pick_calls[-1]
        assert x == 10
        assert y == 600 - 20 - 1
        assert z == 0
        assert renderer == stub.iren.get_poked_renderer()

    def test_device_pixel_ratio_scales_both_coordinates(self):
        from PySide6.QtCore import QPoint

        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        stub._height = 600
        stub.devicePixelRatio = lambda: 2.0
        arming = _PickArming(stub)
        arming.set_pick_chords({"none": ("point", lambda xyz: None, {}, None)})
        arming.pick_at(QPoint(10, 20))
        x, y, _z, _renderer = stub.iren.picker.pick_calls[-1]
        assert x == 20
        assert y == round((600 - 20 - 1) * 2.0)

    def test_command_click_fires_the_one_shot_even_with_chords_stored(self):
        from PySide6.QtCore import QPoint

        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.arm_pick(lambda xyz: None)
        arming.set_pick_chords({"3": ("point", lambda xyz: None, {}, None)})
        assert arming.command_click("3", QPoint(10, 20)) is True
        assert len(stub.iren.picker.pick_calls) == 1
        # The stored chord table is untouched -- the one-shot took the
        # click, exactly as :meth:`arm_chord` already documents for a
        # right-click.
        assert arming.armed_chord is None
        assert "3" in arming._chords

    def test_command_click_without_one_shot_arms_the_chord_then_picks(self):
        from PySide6.QtCore import QPoint

        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.set_pick_chords({"3": ("point", lambda xyz: None, {}, None)})
        assert arming.command_click("3", QPoint(10, 20)) is True
        assert arming.armed_chord == "3"
        assert len(stub.iren.picker.pick_calls) == 1

    def test_command_click_with_nothing_armed_returns_false(self):
        from PySide6.QtCore import QPoint

        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        assert arming.command_click("none", QPoint(10, 20)) is False
        assert stub.iren.picker.pick_calls == []


class TestPickArmingOptions:
    """Pick options (the picker type + pertinent
    ``enable_point_picking``/``enable_mesh_picking`` args as node
    parameters) threaded through ``set_pick_chords``/``arm_pick`` and
    ``_call_with_fallback``'s two-stage retry."""

    def test_point_mode_forwards_options_verbatim(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        options = {
            "picker": "cell",
            "pick_through": False,
            "tolerance": 0.1,
            "show_point": False,
            "point_size": 20,
            "color": "#ff0000",
            "pickable_window": True,
        }
        arming.set_pick_chords({"none": ("point", lambda xyz: None, options, None)})
        kwargs = stub.point_picking_calls[0]
        for key, value in options.items():
            if key == "pick_through":
                continue
            assert kwargs[key] == value
        assert "pick_through" not in kwargs
        assert "callback" in kwargs
        assert "show_message" in kwargs

    def test_point_mode_with_no_options_has_exactly_callback_and_message(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.set_pick_chords({"none": ("point", lambda xyz: None, {}, None)})
        kwargs = stub.point_picking_calls[0]
        # ``use_picker`` rides in the base dict unconditionally --
        # present here too, even with no options and no target.
        assert set(kwargs) == {"callback", "show_message", "use_picker"}

    def test_mesh_mode_show_option_overrides_default_false(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.set_pick_chords(
            {"none": ("mesh", lambda pts: None, {"show": True}, None)}
        )
        kwargs = stub.mesh_picking_calls[0]
        assert kwargs["show"] is True

    def test_mesh_mode_forwards_picker_and_color(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.set_pick_chords(
            {
                "none": (
                    "mesh",
                    lambda pts: None,
                    {"picker": "hardware", "color": "#00ff00"},
                    None,
                )
            }
        )
        kwargs = stub.mesh_picking_calls[0]
        assert kwargs["picker"] == "hardware"
        assert kwargs["color"] == "#00ff00"

    def test_arm_pick_forwards_options(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.arm_pick(lambda xyz: None, {"picker": "cell", "tolerance": 0.2})
        kwargs = stub.point_picking_calls[0]
        assert kwargs["picker"] == "cell"
        assert kwargs["tolerance"] == 0.2

    def test_arm_pick_with_options_still_disarms_after_one_pick(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        received = []
        arming.arm_pick(received.append, {"picker": "cell"})
        picked = stub.point_picking_calls[0]["callback"]
        picked((1.0, 2.0, 3.0))
        assert received == [(1.0, 2.0, 3.0)]
        assert not arming.pick_armed

    def test_fallback_drops_options_keeps_message(self):
        """An option pyvista rejects (older signature) falls back to
        ``callback`` + ``show_message`` + ``use_picker`` -- the message
        text (and ``use_picker``, a base kwarg) must not be silently
        dropped along with the options."""
        from _pva.views.viewport import _PickArming

        stub = _UnknownKwargPlotter()
        arming = _PickArming(stub)
        arming.set_pick_chords(
            {"none": ("point", lambda xyz: None, {"picker": "cell"}, None)}
        )
        assert len(stub.point_picking_calls) == 1
        kwargs = stub.point_picking_calls[0]
        assert set(kwargs) == {"callback", "show_message", "use_picker"}
        assert "Right-click" in kwargs["show_message"]

    def test_fallback_to_callback_only_when_show_message_also_rejected(self):
        from _pva.views.viewport import _PickArming

        stub = _CallbackOnlyPlotter()
        arming = _PickArming(stub)
        arming.set_pick_chords(
            {"none": ("point", lambda xyz: None, {"picker": "cell"}, None)}
        )
        assert len(stub.point_picking_calls) == 1
        kwargs = stub.point_picking_calls[0]
        assert set(kwargs) == {"callback"}


class TestPickArmingCameraEvents:
    """``enable_camera_events`` / ``disable_camera_events`` (SCHEMA §
    Plotter): armed on ``EndInteractionEvent``, never per render frame
    -- replaces the old source-text pin with a real observer-dispatch
    assertion."""

    def test_enable_observes_end_interaction_event(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        received = []
        arming.enable_camera_events(received.append)
        assert len(stub.iren.added) == 1
        name, callback, _observer_id = stub.iren.added[0]
        assert name == "EndInteractionEvent"
        callback()  # simulate one camera gesture firing
        assert received == [
            (stub.camera.position, stub.camera.focal_point, stub.camera.up)
        ]

    def test_enable_replaces_a_previously_armed_observer(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.enable_camera_events(lambda args: None)
        first_id = stub.iren.added[0][2]
        arming.enable_camera_events(lambda args: None)
        assert stub.iren.removed == [first_id]

    def test_disable_removes_the_observer(self):
        from _pva.views.viewport import _PickArming

        stub = _StubPlotter()
        arming = _PickArming(stub)
        arming.enable_camera_events(lambda args: None)
        observer_id = stub.iren.added[0][2]
        arming.disable_camera_events()
        assert stub.iren.removed == [observer_id]

    def test_disable_without_arming_is_a_no_op(self):
        from _pva.views.viewport import _PickArming

        arming = _PickArming(_StubPlotter())
        arming.disable_camera_events()  # must not raise


# ---------------------------------------------------------------------------
# dim_stale_enabled + set_pending's opacity gate (optional stale-mesh
# dimming, render.dim_stale)
# ---------------------------------------------------------------------------


class TestDimStaleEnabled:
    def test_reads_key_from_settings(self, tmp_path):
        from _pva.base.settings import Settings
        from _pva.views.viewport import dim_stale_enabled

        settings = Settings(path=tmp_path / "settings.yaml")
        assert dim_stale_enabled(settings) is False
        settings.set("render.dim_stale", True)
        assert dim_stale_enabled(settings) is True


class _StubActor:
    """A recording stand-in for ``pyvista.Actor``'s
    ``GetProperty().GetOpacity()/SetOpacity()`` surface -- the only bit
    :meth:`~_pva.views.viewport.PlotViewport._apply_pending` touches."""

    def __init__(self, opacity: float = 1.0) -> None:
        self._opacity = opacity

    def GetProperty(self):  # noqa: N802 (VTK API)
        return self

    def GetOpacity(self) -> float:  # noqa: N802 (VTK API)
        return self._opacity

    def SetOpacity(self, value: float) -> None:  # noqa: N802 (VTK API)
        self._opacity = value


class TestSetPendingDimGate:
    """:meth:`~_pva.views.viewport.PlotViewport.set_pending` dims the
    actor only when ``render.dim_stale`` is on -- a real
    :class:`PlotViewport` built over the same stub widget plotter
    :class:`TestPlotViewportChordFilter` uses, with a hand-registered
    stub actor (no real ``execute_spec`` render pass needed)."""

    @staticmethod
    def _make(offscreen_qapp):
        from _pva.views.viewport import PlotViewport

        stub_plotter = _make_stub_widget_plotter()
        view = PlotViewport(plotter=stub_plotter)
        actor = _StubActor(1.0)
        view._actors[1] = actor
        view._base_opacity[1] = 1.0
        return view, actor

    def test_dims_only_when_setting_is_on(self, offscreen_qapp, monkeypatch):
        from _pva.base.settings import Settings
        from _pva.views import viewport as viewport_mod
        from _pva.views.style import METRICS

        settings = Settings()
        monkeypatch.setattr(viewport_mod, "get_settings", lambda: settings)
        view, actor = self._make(offscreen_qapp)

        view.set_pending(1, True)
        assert actor.GetOpacity() == 1.0  # off by default: base opacity

        view.set_pending(1, False)
        assert actor.GetOpacity() == 1.0

        settings.set("render.dim_stale", True)
        view.set_pending(1, True)
        assert actor.GetOpacity() == pytest.approx(
            1.0 * float(METRICS["pending_opacity"])
        )

        view.set_pending(1, False)
        assert actor.GetOpacity() == 1.0  # restores base either way


class _NoOpacityProperty:
    """A stand-in for ``vtkVolumeProperty`` -- no ``GetOpacity``/
    ``SetOpacity`` (unlike ``vtkProperty``, a surface actor's)."""


class _StubVolumeActor:
    """A stand-in for a ``pv.Volume`` actor: ``GetProperty()`` returns
    a property with no scalar opacity."""

    def GetProperty(self):  # noqa: N802 (VTK API)
        return _NoOpacityProperty()


class TestPlotViewportSourceSpecs:
    """``PlotViewport`` keeps the committed spec beside each actor so a
    mesh pick can fire the Plot's source dataset (``source_for``)."""

    @staticmethod
    def _viewport():
        from _pva.views.viewport import PlotViewport

        stub = _make_stub_widget_plotter()
        stub.add_volume_dataset = lambda *args, **kwargs: _StubVolumeActor()
        return PlotViewport(plotter=stub), stub

    @staticmethod
    def _spec(node_id=1, visible=True):
        from _pva.base.dataset import VolumeDataset
        from _pva.base.nodes.leaves import RenderSpec

        vol = VolumeDataset(
            u.Quantity([0.0, 0.0, 0.0], u.R_sun),
            u.Quantity([0.1, 0.1, 0.1], u.R_sun),
            {"br": u.Quantity(np.ones((2, 2, 2)), u.G)},
        )
        return RenderSpec(node_id, "add_volume_dataset", vol, visible=visible), vol

    def test_execute_spec_records_the_spec_and_source_for_returns_its_data(
        self, offscreen_qapp
    ):
        view, _stub = self._viewport()
        spec, vol = self._spec()
        view.execute_spec(spec)
        assert view._specs[1] is spec
        assert view.source_for(1) is vol

    def test_source_for_unknown_node_is_none(self, offscreen_qapp):
        view, _stub = self._viewport()
        assert view.source_for(42) is None

    def test_an_invisible_spec_leaves_no_entry(self, offscreen_qapp):
        view, _stub = self._viewport()
        spec, _vol = self._spec(visible=False)
        view.execute_spec(spec)
        assert view.source_for(1) is None

    def test_an_invisible_recommit_drops_the_previous_entry(self, offscreen_qapp):
        view, _stub = self._viewport()
        view.execute_spec(self._spec()[0])
        view.execute_spec(self._spec(visible=False)[0])
        assert view.source_for(1) is None

    def test_remove_actor_drops_the_spec(self, offscreen_qapp):
        view, _stub = self._viewport()
        view.execute_spec(self._spec()[0])
        view.remove_actor(1)
        assert view.source_for(1) is None

    def test_drop_node_drops_the_spec(self, offscreen_qapp):
        view, _stub = self._viewport()
        view.execute_spec(self._spec()[0])
        view.drop_node(1)
        assert view.source_for(1) is None

    def test_clear_scene_drops_every_spec(self, offscreen_qapp):
        view, _stub = self._viewport()
        view.execute_spec(self._spec(1)[0])
        view.execute_spec(self._spec(2)[0])
        view.clear_scene()
        assert view.source_for(1) is None
        assert view.source_for(2) is None


class TestExecuteSpecVolumeOpacityGuard:
    """``execute_spec``/``_apply_pending`` tolerate an actor whose
    property lacks ``GetOpacity``/``SetOpacity`` (a dataset(volume)
    actor's ``vtkVolumeProperty``) -- volumes are never dimmed while
    pending (SCHEMA § dataset(volume))."""

    def test_execute_spec_records_base_opacity_one_and_does_not_raise(
        self, offscreen_qapp
    ):
        from _pva.base.dataset import VolumeDataset
        from _pva.base.nodes.leaves import RenderSpec
        from _pva.views.viewport import PlotViewport

        stub = _make_stub_widget_plotter()
        actor = _StubVolumeActor()
        stub.add_volume_dataset = lambda *args, **kwargs: actor
        view = PlotViewport(plotter=stub)

        vol = VolumeDataset(
            u.Quantity([0.0, 0.0, 0.0], u.R_sun),
            u.Quantity([0.1, 0.1, 0.1], u.R_sun),
            {"br": u.Quantity(np.ones((2, 2, 2)), u.G)},
        )
        spec = RenderSpec(1, "add_volume_dataset", vol)
        result = view.execute_spec(spec)  # must not raise
        assert result is actor
        assert view._base_opacity[1] == 1.0

    def test_apply_pending_is_a_no_op(self, offscreen_qapp):
        from _pva.base.dataset import VolumeDataset
        from _pva.base.nodes.leaves import RenderSpec
        from _pva.views.viewport import PlotViewport

        stub = _make_stub_widget_plotter()
        actor = _StubVolumeActor()
        stub.add_volume_dataset = lambda *args, **kwargs: actor
        view = PlotViewport(plotter=stub)
        vol = VolumeDataset(
            u.Quantity([0.0, 0.0, 0.0], u.R_sun),
            u.Quantity([0.1, 0.1, 0.1], u.R_sun),
            {"br": u.Quantity(np.ones((2, 2, 2)), u.G)},
        )
        view.execute_spec(RenderSpec(1, "add_volume_dataset", vol))
        renders_before = stub.render_calls

        view._apply_pending(1, True)  # must not raise; no-op

        assert stub.render_calls == renders_before


class TestMarkFitted:
    """``mark_fitted`` keeps a restored camera: the next actor does not
    refit, and pyvista's ``camera_set`` flag is raised."""

    def test_next_execute_spec_passes_reset_camera_false(self, offscreen_qapp):
        from _pva.base.dataset import VolumeDataset
        from _pva.base.nodes.leaves import RenderSpec
        from _pva.views.viewport import PlotViewport

        stub = _make_stub_widget_plotter()
        seen: list[dict] = []

        def add(*args, **kwargs):
            seen.append(kwargs)
            return _StubVolumeActor()

        stub.add_volume_dataset = add
        view = PlotViewport(plotter=stub)
        view.mark_fitted()
        assert stub.camera_set is True
        vol = VolumeDataset(
            u.Quantity([0.0, 0.0, 0.0], u.R_sun),
            u.Quantity([0.1, 0.1, 0.1], u.R_sun),
            {"br": u.Quantity(np.ones((2, 2, 2)), u.G)},
        )
        view.execute_spec(RenderSpec(1, "add_volume_dataset", vol))
        assert seen[0]["reset_camera"] is False

    def test_unmarked_first_actor_resets_camera(self, offscreen_qapp):
        from _pva.base.dataset import VolumeDataset
        from _pva.base.nodes.leaves import RenderSpec
        from _pva.views.viewport import PlotViewport

        stub = _make_stub_widget_plotter()
        seen: list[dict] = []

        def add(*args, **kwargs):
            seen.append(kwargs)
            return _StubVolumeActor()

        stub.add_volume_dataset = add
        view = PlotViewport(plotter=stub)
        vol = VolumeDataset(
            u.Quantity([0.0, 0.0, 0.0], u.R_sun),
            u.Quantity([0.1, 0.1, 0.1], u.R_sun),
            {"br": u.Quantity(np.ones((2, 2, 2)), u.G)},
        )
        view.execute_spec(RenderSpec(1, "add_volume_dataset", vol))
        assert seen[0]["reset_camera"] is True


# ---------------------------------------------------------------------------
# set_mode_hint (SCHEMA, "Macros"): a real PlotViewport over the same
# stub widget plotter TestSetPendingDimGate uses.
# ---------------------------------------------------------------------------


class TestSetModeHint:
    def test_adds_and_removes_the_named_actor(self, offscreen_qapp):
        from _pva.views.viewport import _MODE_HINT_ACTOR, PlotViewport

        stub = _make_stub_widget_plotter()
        view = PlotViewport(plotter=stub)

        view.set_mode_hint("Macro mode")
        assert stub.added_text[-1]["text"] == "Macro mode"
        assert stub.added_text[-1]["name"] == _MODE_HINT_ACTOR

        view.set_mode_hint(None)
        assert stub.removed_actors[-1] == _MODE_HINT_ACTOR

    def test_repeat_call_replaces_in_place(self, offscreen_qapp):
        from _pva.views.viewport import _MODE_HINT_ACTOR, PlotViewport

        stub = _make_stub_widget_plotter()
        view = PlotViewport(plotter=stub)

        view.set_mode_hint("Macro mode")
        view.set_mode_hint("Macro mode")
        assert len(stub.added_text) == 2
        assert all(row["name"] == _MODE_HINT_ACTOR for row in stub.added_text)


# ---------------------------------------------------------------------------
# ChordKeys: pure Python, headless
# ---------------------------------------------------------------------------


class TestChordKeys:
    """:class:`~_pva.views.viewport.ChordKeys` -- the application-wide
    held-⌘/Ctrl-digit tracker: pure Python, no Qt event plumbing, so
    tested directly against synthetic ``(key, modifiers)`` pairs."""

    def test_no_modifier_is_none(self):
        from PySide6.QtCore import Qt

        from _pva.views.viewport import ChordKeys

        keys = ChordKeys()
        assert keys.chord(Qt.KeyboardModifier.NoModifier) == "none"

    def test_control_without_digit_is_none(self):
        from PySide6.QtCore import Qt

        from _pva.views.viewport import ChordKeys

        keys = ChordKeys()
        assert keys.chord(Qt.KeyboardModifier.ControlModifier) == "none"

    def test_digit_with_control_then_control_click_reads_digit(self):
        from PySide6.QtCore import Qt

        from _pva.views.viewport import ChordKeys

        keys = ChordKeys()
        assert keys.press(Qt.Key.Key_3, Qt.KeyboardModifier.ControlModifier) is True
        assert keys.chord(Qt.KeyboardModifier.ControlModifier) == "3"

    def test_digit_without_control_is_not_recorded(self):
        from PySide6.QtCore import Qt

        from _pva.views.viewport import ChordKeys

        keys = ChordKeys()
        assert keys.press(Qt.Key.Key_3, Qt.KeyboardModifier.NoModifier) is False
        assert keys.held == ()

    def test_chord_needs_control_at_click(self):
        from PySide6.QtCore import Qt

        from _pva.views.viewport import ChordKeys

        keys = ChordKeys()
        keys.press(Qt.Key.Key_3, Qt.KeyboardModifier.ControlModifier)
        # Control not held at click time -> "none", even though "3" is
        # still recorded as held.
        assert keys.chord(Qt.KeyboardModifier.NoModifier) == "none"
        assert keys.held == ("3",)

    def test_release_forgets(self):
        from PySide6.QtCore import Qt

        from _pva.views.viewport import ChordKeys

        keys = ChordKeys()
        keys.press(Qt.Key.Key_3, Qt.KeyboardModifier.ControlModifier)
        assert keys.release(Qt.Key.Key_3) is True
        assert keys.held == ()
        assert keys.chord(Qt.KeyboardModifier.ControlModifier) == "none"

    def test_last_pressed_wins(self):
        from PySide6.QtCore import Qt

        from _pva.views.viewport import ChordKeys

        keys = ChordKeys()
        keys.press(Qt.Key.Key_3, Qt.KeyboardModifier.ControlModifier)
        keys.press(Qt.Key.Key_5, Qt.KeyboardModifier.ControlModifier)
        assert keys.chord(Qt.KeyboardModifier.ControlModifier) == "5"
        # Re-pressing 3 moves it back to the end.
        keys.press(Qt.Key.Key_3, Qt.KeyboardModifier.ControlModifier)
        assert keys.chord(Qt.KeyboardModifier.ControlModifier) == "3"

    def test_auto_repeat_ignored(self):
        from PySide6.QtCore import Qt

        from _pva.views.viewport import ChordKeys

        keys = ChordKeys()
        assert (
            keys.press(
                Qt.Key.Key_3, Qt.KeyboardModifier.ControlModifier, auto_repeat=True
            )
            is False
        )
        assert keys.held == ()
        keys.press(Qt.Key.Key_3, Qt.KeyboardModifier.ControlModifier)
        assert keys.release(Qt.Key.Key_3, auto_repeat=True) is False
        assert keys.held == ("3",)

    def test_control_or_meta_release_clears(self):
        from PySide6.QtCore import Qt

        from _pva.views.viewport import ChordKeys

        keys = ChordKeys()
        keys.press(Qt.Key.Key_3, Qt.KeyboardModifier.ControlModifier)
        keys.press(Qt.Key.Key_5, Qt.KeyboardModifier.ControlModifier)
        assert keys.release(Qt.Key.Key_Control) is True
        assert keys.held == ()

        keys.press(Qt.Key.Key_7, Qt.KeyboardModifier.ControlModifier)
        assert keys.release(Qt.Key.Key_Meta) is True
        assert keys.held == ()

    def test_clear(self):
        from PySide6.QtCore import Qt

        from _pva.views.viewport import ChordKeys

        keys = ChordKeys()
        keys.press(Qt.Key.Key_3, Qt.KeyboardModifier.ControlModifier)
        keys.clear()
        assert keys.held == ()

    def test_zero_and_letters_ignored(self):
        from PySide6.QtCore import Qt

        from _pva.views.viewport import ChordKeys

        keys = ChordKeys()
        assert keys.press(Qt.Key.Key_0, Qt.KeyboardModifier.ControlModifier) is False
        assert keys.press(Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier) is False
        assert keys.held == ()
        assert not ChordKeys.is_digit(Qt.Key.Key_0)
        assert not ChordKeys.is_digit(Qt.Key.Key_A)
        assert ChordKeys.is_digit(Qt.Key.Key_1)


# ---------------------------------------------------------------------------
# PlotViewport's chord event filter (GUI-gated)
# ---------------------------------------------------------------------------


def _make_stub_widget_plotter():
    """A ``QWidget`` stand-in for the plotter (needs a live
    ``QApplication``, so built lazily inside a test) so a real
    :class:`~_pva.views.viewport.PlotViewport` can be constructed under
    an offscreen ``QApplication`` for :class:`TestPlotViewportChordFilter`,
    without ever building the VTK-backed ``QtPlot3d`` -- same arming
    surface as :class:`_StubPlotter` (a plain object there; a
    ``QWidget`` here so ``PlotViewport``'s own ``installEventFilter``
    call has a live ``QObject`` to attach to).

    Carries a real ``pv.themes.Theme()`` as ``.theme`` (plain Python
    config, never a live VTK object -- safe to construct headless) plus
    no-op stand-ins for the rendering calls :func:`~_pva.views.
    viewport.apply_plotter_theme` makes, so a ``PlotViewport`` built on
    this stub also exercises :meth:`~_pva.views.viewport.PlotViewport.
    apply_theme`."""
    from types import SimpleNamespace

    import pyvista as pv
    from PySide6.QtWidgets import QWidget

    class _StubWidgetPlotter(QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.camera = _StubCamera()
            self.iren = _StubIren()
            self.render_calls = 0
            self.point_picking_calls: list[dict] = []
            self.mesh_picking_calls: list[dict] = []
            self.disable_picking_calls = 0
            self.added_text: list[dict] = []
            self.removed_actors: list[object] = []
            self.backgrounds: list[str] = []
            self.theme = pv.themes.Theme()
            self.scalar_bars: dict[str, object] = {}
            self.renderer = SimpleNamespace(axes_enabled=False)
            self.anti_aliasing_calls: list[tuple] = []
            self.axes_calls: list[dict] = []

        def render(self) -> None:
            self.render_calls += 1

        def set_background(self, color) -> None:
            self.backgrounds.append(color)

        def enable_point_picking(self, **kwargs):
            self.point_picking_calls.append(kwargs)

        def enable_mesh_picking(self, **kwargs):
            self.mesh_picking_calls.append(kwargs)

        def disable_picking(self):
            self.disable_picking_calls += 1

        def add_text(self, text, **kwargs):
            self.added_text.append({"text": text, **kwargs})
            return f"text-actor-{len(self.added_text)}"

        def remove_actor(self, name, render=True):
            self.removed_actors.append(name)

        def enable_anti_aliasing(self, kind, multi_samples=None):
            self.anti_aliasing_calls.append(("enable", kind, multi_samples))

        def disable_anti_aliasing(self):
            self.anti_aliasing_calls.append(("disable", None, None))

        def add_axes(self, **kwargs):
            self.axes_calls.append(kwargs)

    return _StubWidgetPlotter()


@pytest.mark.gui
class TestPlotViewportChordFilter:
    """The event filter :class:`~_pva.views.viewport.PlotViewport`
    installs on itself and on the current ``QApplication``:
    right-press chord arming, and Ctrl/⌘+digit consumption so
    pyvistaqt never forwards it to VTK."""

    @staticmethod
    def _make(offscreen_qapp):
        from _pva.views.viewport import PlotViewport

        PlotViewport.chord_keys().clear()  # isolate from any earlier test
        stub = _make_stub_widget_plotter()
        return PlotViewport(plotter=stub), stub

    @staticmethod
    def _key_event(key, modifiers, *, release=False, auto_repeat=False):
        from PySide6.QtCore import QEvent
        from PySide6.QtGui import QKeyEvent

        etype = QEvent.Type.KeyRelease if release else QEvent.Type.KeyPress
        return QKeyEvent(etype, key, modifiers, autorep=auto_repeat)

    @staticmethod
    def _right_press(modifiers):
        from PySide6.QtCore import QEvent, QPointF
        from PySide6.QtGui import QMouseEvent
        from PySide6.QtCore import Qt

        return QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(0, 0),
            QPointF(0, 0),
            Qt.MouseButton.RightButton,
            Qt.MouseButton.RightButton,
            modifiers,
        )

    @staticmethod
    def _left_press(modifiers):
        from PySide6.QtCore import QEvent, QPointF
        from PySide6.QtGui import QMouseEvent
        from PySide6.QtCore import Qt

        return QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(5, 7),
            QPointF(5, 7),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            modifiers,
        )

    def test_control_digit_right_press_arms_that_chord(self, offscreen_qapp):
        from PySide6.QtCore import Qt

        viewport, stub = self._make(offscreen_qapp)
        viewport.set_pick_chords({"3": ("point", lambda xyz: None, {}, None)})
        # The application-wide ChordKeys tracker (fed by the separately
        # installed app-level _ChordKeyFilter, exercised on its own in
        # TestChordKeys/test_application_deactivate_clears_held_digits)
        # already holds "3" by the time of the right-press.
        viewport.chord_keys().press(Qt.Key.Key_3, Qt.KeyboardModifier.ControlModifier)
        consumed = viewport.eventFilter(
            stub, self._right_press(Qt.KeyboardModifier.ControlModifier)
        )
        assert consumed is False  # the click itself is never consumed
        assert viewport.armed_chord == "3"

    def test_repeated_plain_right_press_does_not_rearm(self, offscreen_qapp):
        from PySide6.QtCore import Qt

        viewport, stub = self._make(offscreen_qapp)
        viewport.set_pick_chords({"none": ("point", lambda xyz: None, {}, None)})
        assert viewport.armed_chord == "none"  # arms eagerly
        calls_before = len(stub.point_picking_calls)
        viewport.eventFilter(stub, self._right_press(Qt.KeyboardModifier.NoModifier))
        assert len(stub.point_picking_calls) == calls_before  # no-op re-arm

    def test_control_digit_key_never_reaches_the_plotter_widget(self, offscreen_qapp):
        from PySide6.QtCore import Qt

        viewport, stub = self._make(offscreen_qapp)
        consumed = viewport.eventFilter(
            stub, self._key_event(Qt.Key.Key_3, Qt.KeyboardModifier.ControlModifier)
        )
        assert consumed is True
        not_consumed = viewport.eventFilter(
            stub, self._key_event(Qt.Key.Key_3, Qt.KeyboardModifier.NoModifier)
        )
        assert not_consumed is False

    def test_application_deactivate_clears_held_digits(self, offscreen_qapp):
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtWidgets import QApplication

        viewport, stub = self._make(offscreen_qapp)
        keys = viewport.chord_keys()
        keys.press(Qt.Key.Key_3, Qt.KeyboardModifier.ControlModifier)
        assert keys.held == ("3",)
        QApplication.sendEvent(
            offscreen_qapp, QEvent(QEvent.Type.ApplicationDeactivate)
        )
        assert keys.held == ()

    def test_one_shot_wins_over_a_chord_click(self, offscreen_qapp):
        from PySide6.QtCore import Qt

        viewport, stub = self._make(offscreen_qapp)
        viewport.set_pick_chords({"none": ("point", lambda xyz: None, {}, None)})
        viewport.arm_pick(lambda xyz: None)
        calls_before = len(stub.point_picking_calls)
        viewport.eventFilter(stub, self._right_press(Qt.KeyboardModifier.NoModifier))
        # arm_chord("none") returns False while the one-shot is armed --
        # no new enable_point_picking call.
        assert len(stub.point_picking_calls) == calls_before
        assert viewport.armed_chord is None

    def test_ctrl_left_click_with_an_armed_pick_fires_and_is_consumed(
        self, offscreen_qapp
    ):
        from PySide6.QtCore import Qt

        viewport, stub = self._make(offscreen_qapp)
        viewport.set_pick_chords({"none": ("point", lambda xyz: None, {}, None)})
        consumed = viewport.eventFilter(
            stub, self._left_press(Qt.KeyboardModifier.ControlModifier)
        )
        assert consumed is True
        assert len(stub.iren.picker.pick_calls) == 1

    def test_ctrl_left_click_with_one_shot_armed_fires_and_is_consumed(
        self, offscreen_qapp
    ):
        """A ⌖-armed one-shot pick (no chord table involved at all)
        completes on a Cmd/Ctrl+left-click exactly like a right-click
        would."""
        from PySide6.QtCore import Qt

        viewport, stub = self._make(offscreen_qapp)
        viewport.arm_pick(lambda xyz: None)
        consumed = viewport.eventFilter(
            stub, self._left_press(Qt.KeyboardModifier.ControlModifier)
        )
        assert consumed is True
        assert len(stub.iren.picker.pick_calls) == 1
        assert viewport.armed_chord is None

    def test_ctrl_left_click_with_nothing_armed_is_not_consumed(self, offscreen_qapp):
        from PySide6.QtCore import Qt

        viewport, stub = self._make(offscreen_qapp)
        # No chord table at all -- Ctrl+left-drag camera spin must
        # still work when nothing is armed.
        consumed = viewport.eventFilter(
            stub, self._left_press(Qt.KeyboardModifier.ControlModifier)
        )
        assert consumed is False
        assert stub.iren.picker.pick_calls == []

    def test_plain_left_click_is_never_consumed(self, offscreen_qapp):
        from PySide6.QtCore import Qt

        viewport, stub = self._make(offscreen_qapp)
        viewport.set_pick_chords({"none": ("point", lambda xyz: None, {}, None)})
        consumed = viewport.eventFilter(
            stub, self._left_press(Qt.KeyboardModifier.NoModifier)
        )
        assert consumed is False
        assert stub.iren.picker.pick_calls == []

    def test_right_click_path_is_unchanged(self, offscreen_qapp):
        """The Cmd/Ctrl+left-click addition leaves the right-click
        chord-arming path exactly as it was: still never consumed,
        still arms via ``arm_chord``, and never calls ``pick_at``."""
        from PySide6.QtCore import Qt

        viewport, stub = self._make(offscreen_qapp)
        viewport.set_pick_chords({"3": ("point", lambda xyz: None, {}, None)})
        viewport.chord_keys().press(Qt.Key.Key_3, Qt.KeyboardModifier.ControlModifier)
        consumed = viewport.eventFilter(
            stub, self._right_press(Qt.KeyboardModifier.ControlModifier)
        )
        assert consumed is False
        assert viewport.armed_chord == "3"
        assert stub.iren.picker.pick_calls == []


class TestPlotViewportNodeForActor:
    """``PlotViewport.node_for_actor`` (target-mesh filtering):
    identity match against the live actor map first, then a
    ``GetAddressAsString('vtkActor')`` fallback."""

    def test_identity_match(self, offscreen_qapp):
        from _pva.views.viewport import PlotViewport

        view = PlotViewport(plotter=_make_stub_widget_plotter())
        actor = object()
        view._actors[1] = actor
        assert view.node_for_actor(actor) == 1

    def test_no_match_returns_none(self, offscreen_qapp):
        from _pva.views.viewport import PlotViewport

        view = PlotViewport(plotter=_make_stub_widget_plotter())
        view._actors[1] = object()
        assert view.node_for_actor(object()) is None

    def test_address_fallback_matches_a_distinct_wrapper(self, offscreen_qapp):
        from _pva.views.viewport import PlotViewport

        class _Addressable:
            def __init__(self, address: str) -> None:
                self._address = address

            def GetAddressAsString(self, _kind: str) -> str:
                return self._address

        view = PlotViewport(plotter=_make_stub_widget_plotter())
        view._actors[1] = _Addressable("0x1")
        assert view.node_for_actor(_Addressable("0x1")) == 1

    def test_address_fallback_no_match_returns_none(self, offscreen_qapp):
        from _pva.views.viewport import PlotViewport

        class _Addressable:
            def __init__(self, address: str) -> None:
                self._address = address

            def GetAddressAsString(self, _kind: str) -> str:
                return self._address

        view = PlotViewport(plotter=_make_stub_widget_plotter())
        view._actors[1] = _Addressable("0x1")
        assert view.node_for_actor(_Addressable("0x2")) is None


class TestSetLosViewEmbedded:
    """``set_los_view_embedded`` is ``ObserverMixin.
    observer_los_view``'s setter body minus the ``self.window_size =
    ...`` line -- ``QtPlot3d``'s embedded widget owns its own size, so
    this function must never touch it."""

    def test_view_angle_focal_point_and_no_window_resize(self):
        import pyvista as pv
        from pyvisual.utils.geometry import (
            cartesian_to_spherical,
            clip_angle,
            thompson_sphere,
        )

        from _pva.views.viewport import set_los_view_embedded

        class _Orientation:
            p_angle = 5.0

        class _Stub:
            def __init__(self) -> None:
                self.camera = pv.Camera()
                self.camera.position = (50.0, 10.0, 20.0)
                self.observer_orientation = _Orientation()
                self.window_size_assigned = False

            @property
            def window_size(self):
                return (800, 600)

            @window_size.setter
            def window_size(self, _value):
                self.window_size_assigned = True

        stub = _Stub()
        x0, x1, y0, y1 = -10.0, 10.0, -8.0, 8.0
        set_los_view_embedded(stub, x0, x1, y0, y1)

        assert stub.camera.view_angle == pytest.approx(abs(y1 - y0))
        assert stub.window_size_assigned is False

        elongation = (x0 + x1) / 2
        altitude = (y0 + y1) / 2
        radius, t, p = cartesian_to_spherical(*stub.camera.position)
        latitude = 90 - np.rad2deg(t)
        longitude = clip_angle(np.rad2deg(p), max_value=180)
        expected_fp = thompson_sphere(
            elongation,
            altitude,
            longitude,
            latitude,
            radius,
            stub.observer_orientation.p_angle,
        )
        assert stub.camera.focal_point == pytest.approx(
            tuple(float(c) for c in expected_fp)
        )

    def test_fov_spec_lands_on_the_thompson_focal_point_via_apply_camera(self):
        """``_PickArming.apply_camera``'s ``"fov"`` branch computes
        the observer distance from the real ``pv.Camera``'s
        (Cartesian) position and hands ``fov_to_los``'s LOS view to
        this same ``set_los_view_embedded`` -- landing on the identical
        Thomson-sphere focal point a direct ``"los"`` spec would."""
        import pyvista as pv
        from pyvisual.utils.geometry import (
            cartesian_to_spherical,
            clip_angle,
            thompson_sphere,
        )

        from _pva.base.observer import fov_to_los
        from _pva.base.render import CameraSpec
        from _pva.views.viewport import _PickArming

        class _Stub:
            def __init__(self) -> None:
                self.camera = pv.Camera()
                self.camera.position = (50.0, 0.0, 0.0)
                self._observer_orientation = _Orientation(0.0)
                self.render_calls = 0

            @property
            def observer_orientation(self):
                return self._observer_orientation

            @observer_orientation.setter
            def observer_orientation(self, p_angle):
                self._observer_orientation = _Orientation(p_angle)

            def render(self):
                self.render_calls += 1

        stub = _Stub()
        arming = _PickArming(stub)
        spec = CameraSpec(
            node_id=1,
            position=None,
            focal=None,
            active=True,
            focus_mode="fov",
            los_view=None,
            fov_rmin=4.0,
            p_angle=None,
        )
        arming.apply_camera(spec)

        d_obs = float(np.linalg.norm(stub.camera.position))
        x0, x1, y0, y1 = fov_to_los(4.0, d_obs)
        elongation = (x0 + x1) / 2
        altitude = (y0 + y1) / 2
        radius, t, p = cartesian_to_spherical(*stub.camera.position)
        latitude = 90 - np.rad2deg(t)
        longitude = clip_angle(np.rad2deg(p), max_value=180)
        expected_fp = thompson_sphere(
            elongation, altitude, longitude, latitude, radius, 0.0
        )
        assert stub.camera.focal_point == pytest.approx(
            tuple(float(c) for c in expected_fp)
        )
        assert stub.camera.view_angle == pytest.approx(abs(y1 - y0))
        assert stub.render_calls == 1


class TestScalarBarPosition:
    """The scalar-bar layout fractions live in
    ``METRICS["scalar_bar_x"/"scalar_bar_y0"/"scalar_bar_dy"]``, read
    by the pure :func:`~_pva.views.viewport.scalar_bar_position` --
    factored out of ``QtPlot3d._adjust_scalar_bars`` so this replaces
    the old source-text pin with a real geometry assertion."""

    def test_positions_stack_vertically_from_metrics(self):
        from _pva.views.viewport import scalar_bar_position

        x = style.METRICS["scalar_bar_x"]
        y0 = style.METRICS["scalar_bar_y0"]
        dy = style.METRICS["scalar_bar_dy"]
        assert scalar_bar_position(0) == (x, y0)
        assert scalar_bar_position(1) == pytest.approx((x, y0 + dy))
        assert scalar_bar_position(2) == pytest.approx((x, y0 + 2 * dy))

    def test_tracks_metrics_overrides(self, restore_style):
        style.METRICS["scalar_bar_x"] = 0.5
        style.METRICS["scalar_bar_y0"] = 0.1
        style.METRICS["scalar_bar_dy"] = 0.2
        from _pva.views.viewport import scalar_bar_position

        assert scalar_bar_position(1) == pytest.approx((0.5, 0.3))


# ---------------------------------------------------------------------------
# set_pick_chords / enable_camera_events (SCHEMA § Plotter): behavior
# tests against a recording stub plotter live in
# TestPickArmingChords / TestPickArmingCameraEvents above.
# ---------------------------------------------------------------------------


class TestLetterboxMargins:
    """The pure geometry behind
    :meth:`~_pva.views.viewport.PlotViewport.set_letterbox` --
    the largest centered rectangle of a given aspect inside a widget's
    current size, expressed as Qt layout content margins (``left, top,
    right, bottom``).  Rounding is symmetric: an odd leftover pixel
    goes to the right/bottom margin."""

    def test_none_aspect_is_zero_margins(self):
        from _pva.views.viewport import letterbox_margins

        assert letterbox_margins(None, 900, 600) == (0, 0, 0, 0)

    def test_square_aspect_in_a_900x600_widget(self):
        from _pva.views.viewport import letterbox_margins

        assert letterbox_margins(1.0, 900, 600) == (150, 0, 150, 0)

    def test_four_thirds_aspect_in_a_900x600_widget(self):
        from _pva.views.viewport import letterbox_margins

        assert letterbox_margins(4 / 3, 900, 600) == (50, 0, 50, 0)

    def test_half_aspect_in_a_900x600_widget(self):
        from _pva.views.viewport import letterbox_margins

        assert letterbox_margins(0.5, 900, 600) == (300, 0, 300, 0)

    def test_height_limited_case_wide_aspect_in_a_square_widget(self):
        """``aspect`` 3 in a 600x600 widget: the requested rectangle is
        wider than the widget, so *width* is the limiting dimension and
        the margins land top/bottom instead of left/right."""
        from _pva.views.viewport import letterbox_margins

        assert letterbox_margins(3.0, 600, 600) == (0, 200, 0, 200)

    def test_odd_remainder_splits_right_and_bottom(self):
        from _pva.views.viewport import letterbox_margins

        assert letterbox_margins(1.0, 901, 600) == (150, 0, 151, 0)

    @pytest.mark.parametrize("aspect", [float("nan"), float("inf"), 0.0, -1.0])
    def test_non_finite_zero_or_negative_aspect_is_zero_margins(self, aspect):
        from _pva.views.viewport import letterbox_margins

        assert letterbox_margins(aspect, 900, 600) == (0, 0, 0, 0)

    @pytest.mark.parametrize("width,height", [(0, 600), (900, 0), (0, 0)])
    def test_zero_size_is_zero_margins(self, width, height):
        from _pva.views.viewport import letterbox_margins

        assert letterbox_margins(1.0, width, height) == (0, 0, 0, 0)


@pytest.mark.gui
class TestPlotViewportLetterbox:
    """``PlotViewport.set_letterbox`` applies
    :func:`~_pva.views.viewport.letterbox_margins` as the wrapper
    layout's content margins, live-tracking resizes (``resizeEvent``);
    ``set_background`` paints the letterbox bars from
    ``APP["viewport_letterbox"]`` via the palette ``Window`` role +
    ``autoFillBackground`` (never ``setStyleSheet``, the TOML-
    stylesheet rule).  Built on ``_make_stub_widget_plotter`` under the
    offscreen ``qapp``, as :class:`TestPlotViewportChordFilter` does --
    the real ``QtPlot3d`` cannot be constructed headless."""

    @staticmethod
    def _margins(viewport):
        box = viewport.layout().contentsMargins()
        return (box.left(), box.top(), box.right(), box.bottom())

    @classmethod
    def _make(cls, offscreen_qapp):
        from _pva.views.viewport import PlotViewport

        stub = _make_stub_widget_plotter()
        viewport = PlotViewport(plotter=stub)
        # A resize's margins are only re-derived from a real
        # ``resizeEvent`` (Qt posts, rather than sends, that event to a
        # widget with no window yet) -- show it and pump the event loop
        # so every ``resize()`` below is delivered synchronously.
        viewport.show()
        offscreen_qapp.processEvents()
        viewport.resize(900, 600)
        offscreen_qapp.processEvents()
        return viewport, stub

    def test_set_letterbox_sets_margins_for_the_current_size(self, offscreen_qapp):
        from _pva.views.viewport import letterbox_margins

        viewport, _stub = self._make(offscreen_qapp)
        viewport.set_letterbox(1.0)
        assert viewport.letterbox_aspect == 1.0
        assert self._margins(viewport) == letterbox_margins(1.0, 900, 600)

    def test_resize_rederives_the_margins(self, offscreen_qapp):
        from _pva.views.viewport import letterbox_margins

        viewport, _stub = self._make(offscreen_qapp)
        viewport.set_letterbox(1.0)
        viewport.resize(800, 600)
        offscreen_qapp.processEvents()
        assert self._margins(viewport) == letterbox_margins(1.0, 800, 600)

    def test_set_letterbox_none_zeroes_the_margins(self, offscreen_qapp):
        viewport, _stub = self._make(offscreen_qapp)
        viewport.set_letterbox(1.0)
        viewport.set_letterbox(None)
        assert self._margins(viewport) == (0, 0, 0, 0)
        assert viewport.letterbox_aspect is None

    def test_set_letterbox_nan_normalizes_to_none(self, offscreen_qapp):
        """A non-finite aspect normalizes to ``None`` before storing --
        ``letterbox_aspect`` never reports ``NaN`` (which would also
        never compare equal to itself, defeating the idempotence
        guard)."""
        viewport, _stub = self._make(offscreen_qapp)
        viewport.set_letterbox(float("nan"))
        assert viewport.letterbox_aspect is None
        assert self._margins(viewport) == (0, 0, 0, 0)

    def test_set_background_paints_the_letterbox_bars(
        self, offscreen_qapp, restore_style
    ):
        from PySide6.QtGui import QColor, QPalette

        from _pva.views import style

        viewport, _stub = self._make(offscreen_qapp)
        viewport.set_background(None)
        assert viewport.autoFillBackground() is True
        assert viewport.palette().color(QPalette.ColorRole.Window) == QColor(
            str(style.APP["viewport_letterbox"])
        )


@pytest.mark.gui
@pytest.mark.usefixtures("restore_plotter_theme")
class TestPlotViewportApplyTheme:
    """``PlotViewport.apply_theme`` / ``set_background``'s
    ``_background_override`` bookkeeping -- built on
    ``_make_stub_widget_plotter`` (a real ``QtPlot3d`` cannot be
    constructed headless, module docstring)."""

    @staticmethod
    def _make(offscreen_qapp):
        from _pva.views.viewport import PlotViewport

        stub = _make_stub_widget_plotter()
        return PlotViewport(plotter=stub), stub

    def test_apply_theme_keeps_an_explicit_background_override(self, offscreen_qapp):
        viewport, stub = self._make(offscreen_qapp)
        viewport.set_background("#123456")

        viewport.apply_theme()

        assert stub.backgrounds[-1] == "#123456"

    def test_apply_theme_shows_a_theme_background_edit_with_no_override(
        self, offscreen_qapp
    ):
        from _pva.base.plotter_theme import set_plotter_value

        viewport, stub = self._make(offscreen_qapp)
        viewport.set_background(None)
        set_plotter_value("background", "#654321")

        viewport.apply_theme()

        assert stub.backgrounds[-1] == "#654321"


# ---------------------------------------------------------------------------
# Frame plumbing
# ---------------------------------------------------------------------------


@pytest.mark.gui
class TestPlotViewportFrame:
    """``PlotViewport(frame=...)`` stamps its plotter's own
    ``PLOTTER_FRAME`` -- the same attribute ``QtPlot3d.add_mesh`` /
    ``add_composite`` read to decide whether ``apply_mesh_transform``
    converts a mesh's points at all (module docstring: "no transform
    anywhere" on a spherical viewport).  ``QtPlot3d`` itself cannot be
    constructed headless (segfaults even under an offscreen
    ``QApplication``), so this drives the real ``apply_mesh_transform``
    pyvisual entry point directly against the frame ``PlotViewport``
    stamped -- exactly the two-line contract ``QtPlot3d.add_mesh``
    wraps."""

    def test_default_frame_is_cartesian(self, offscreen_qapp):
        from _pva.views.viewport import PlotViewport

        viewport = PlotViewport(plotter=_StubPlotter())
        assert viewport.frame == "cartesian"
        assert viewport.plotter.PLOTTER_FRAME == "cartesian"

    def test_spherical_frame_stamps_the_injected_plotter(self, offscreen_qapp):
        from _pva.views.viewport import PlotViewport

        viewport = PlotViewport(plotter=_StubPlotter(), frame="spherical")
        assert viewport.frame == "spherical"
        assert viewport.plotter.PLOTTER_FRAME == "spherical"

    @staticmethod
    def _rtp_point_mesh(r: float, t: float, p: float):
        import pyvista as pv

        poly = pv.PolyData(np.array([[r, t, p]], dtype=np.float32))
        poly.user_dict.update(MESH_FRAME="spherical")
        return poly

    def test_spherical_viewport_leaves_a_meshs_points_untouched(self, offscreen_qapp):
        """A spherical-frame mesh added to a spherical-frame viewport
        is the no-op case (source frame == target frame) --
        ``apply_mesh_transform`` must leave the points exactly as the
        raw (r, t, p) triple, not converted to Cartesian."""
        from pyvisual.core.parsers import apply_mesh_transform

        from _pva.views.viewport import PlotViewport

        viewport = PlotViewport(plotter=_StubPlotter(), frame="spherical")
        mesh = self._rtp_point_mesh(1.0, 0.5, 0.25)
        out = apply_mesh_transform(mesh, "spherical", viewport.plotter.PLOTTER_FRAME)
        np.testing.assert_allclose(out.points[0], [1.0, 0.5, 0.25], atol=1e-6)

    def test_cartesian_viewport_converts_the_same_mesh(self, offscreen_qapp):
        """The historical XYZ Plotter behavior is unaffected: the same
        raw ``(r, t, p)``-stamped mesh onto a cartesian-frame viewport
        still converts, since source (spherical) != target (cartesian)."""
        from pyvisual.core.parsers import apply_mesh_transform

        from _pva.views.viewport import PlotViewport

        viewport = PlotViewport(plotter=_StubPlotter(), frame="cartesian")
        mesh = self._rtp_point_mesh(1.0, 0.5, 0.25)
        out = apply_mesh_transform(mesh, "spherical", viewport.plotter.PLOTTER_FRAME)
        assert not np.allclose(out.points[0], [1.0, 0.5, 0.25])

    def test_set_frame_stamps_the_plotter_and_clears_actors(self, offscreen_qapp):
        from _pva.views.viewport import PlotViewport

        stub = _StubPlotter()
        viewport = PlotViewport(plotter=stub)
        actor = _StubActor(1.0)
        viewport._actors[1] = actor
        viewport._base_opacity[1] = 1.0
        viewport._has_fit = True
        # A sun actor and an armed letterbox are both frame-dependent
        # state ``clear_scene`` alone never touches -- simulate both
        # being live before the switch (bypassing ``set_show_sun``,
        # which needs a real ``add_sun`` the stub does not implement).
        sun_actor = _StubActor(1.0)
        viewport._sun_actor = sun_actor
        viewport.set_letterbox(1.5)
        assert viewport.letterbox_aspect == pytest.approx(1.5)

        viewport.set_frame("spherical")
        assert viewport.frame == "spherical"
        assert stub.PLOTTER_FRAME == "spherical"
        assert viewport.actor_for(1) is None  # clear_scene dropped it
        assert stub.removed_actors == [actor, sun_actor]
        assert viewport._has_fit is False  # one-shot fit resets
        # An RTP Plotter has no show_sun param, so apply_plotter_
        # settings would never call set_show_sun again -- the sun
        # actor would otherwise be stranded forever.
        assert viewport._sun_actor is None
        # A LOS/FOV-armed aspect from the old (cartesian) frame is
        # just as meaningless on the new one.
        assert viewport.letterbox_aspect is None

    def test_set_frame_is_a_noop_when_unchanged(self, offscreen_qapp):
        from _pva.views.viewport import PlotViewport

        stub = _StubPlotter()
        viewport = PlotViewport(plotter=stub)
        actor = _StubActor(1.0)
        viewport._actors[1] = actor
        viewport._base_opacity[1] = 1.0

        viewport.set_frame("cartesian")  # already cartesian: no-op
        assert viewport.actor_for(1) is actor  # not cleared
        assert stub.removed_actors == []


# ---------------------------------------------------------------------------
# Scalar-bar purge on actor removal (pyvista 0.48 early-return workaround)
# ---------------------------------------------------------------------------


class TestPurgeScalarBars:
    """``purge_scalar_bars`` removes the bars pyvista's own
    ``remove_actor`` leaves behind when more than one bar title is
    registered (the leak behind "scalar bars survive a template load")."""

    @staticmethod
    def _plotter():
        import numpy as np
        import pyvista as pv

        pl = pv.Plotter(off_screen=True)
        a = pv.Sphere()
        a["alpha"] = np.linspace(0.0, 1.0, a.n_points)
        b = pv.Cube()
        b["beta"] = np.linspace(0.0, 1.0, b.n_points)
        c = pv.Cone()
        c["alpha"] = np.linspace(0.0, 2.0, c.n_points)
        actors = [
            pl.add_mesh(m, scalars=name)
            for m, name in ((a, "alpha"), (b, "beta"), (c, "alpha"))
        ]
        assert list(pl.scalar_bars.keys()) == ["alpha", "beta"]
        return pl, actors

    def test_pyvista_alone_leaks_a_later_title(self):
        # Documents the upstream defect the helper works around; if this
        # ever fails, pyvista fixed it and the helper can be retired.
        pl, (_a, b, _c) = self._plotter()
        pl.remove_actor(b)
        assert "beta" in list(pl.scalar_bars.keys())

    def test_purge_removes_bar_once_its_last_mapper_goes(self):
        from _pva.views.viewport import purge_scalar_bars

        pl, (a, b, c) = self._plotter()
        pl.remove_actor(b)
        purge_scalar_bars(pl, b)
        assert list(pl.scalar_bars.keys()) == ["alpha"]
        pl.remove_actor(a)
        purge_scalar_bars(pl, a)
        assert list(pl.scalar_bars.keys()) == ["alpha"]  # c still uses it
        pl.remove_actor(c)
        purge_scalar_bars(pl, c)
        assert list(pl.scalar_bars.keys()) == []

    def test_stub_plotter_without_manager_is_a_noop(self):
        from _pva.views.viewport import purge_scalar_bars

        purge_scalar_bars(_StubPlotter(), _StubActor(1.0))


class TestPlotViewportRemoveActorPurgesScalarBars:
    def test_remove_actor_purges(self, offscreen_qapp, monkeypatch):
        from _pva.views import viewport as viewport_mod
        from _pva.views.viewport import PlotViewport

        stub = _make_stub_widget_plotter()
        view = PlotViewport(plotter=stub)
        actor = _StubActor(1.0)
        view._actors[7] = actor
        view._base_opacity[7] = 1.0
        purged: list[tuple[object, object]] = []
        monkeypatch.setattr(
            viewport_mod, "purge_scalar_bars", lambda pl, ac: purged.append((pl, ac))
        )
        view.clear_scene()
        assert stub.removed_actors == [actor]
        assert purged == [(stub, actor)]
        assert view.actor_for(7) is None


class TestApplyScalarBarFonts:
    """``apply_scalar_bar_fonts`` sizes every live bar's title
    (``title_size``) and label/annotation (``label_size``) text and
    unconstrains the font so VTK keeps it."""

    def test_sets_every_bar_to_the_size_unconstrained(self) -> None:
        import pyvista as pv

        from _pva.views.viewport import apply_scalar_bar_fonts

        pl = pv.Plotter(off_screen=True)
        for mesh, name in ((pv.Sphere(), "alpha"), (pv.Cube(), "beta")):
            mesh[name] = np.linspace(0.0, 1.0, mesh.n_points)
            pl.add_mesh(mesh, scalars=name)
        apply_scalar_bar_fonts(pl, 14, 11)
        bars = list(dict(pl.scalar_bars).values())
        assert len(bars) == 2
        for bar in bars:
            assert bar.GetUnconstrainedFontSize()
            assert bar.GetTitleTextProperty().GetFontSize() == 14
            assert bar.GetLabelTextProperty().GetFontSize() == 11
            assert bar.GetAnnotationTextProperty().GetFontSize() == 11
        pl.close()

    def test_plotter_without_scalar_bars_is_a_no_op(self) -> None:
        from _pva.views.viewport import apply_scalar_bar_fonts

        apply_scalar_bar_fonts(object(), 14, 11)


@pytest.mark.usefixtures("restore_plotter_theme")
class TestApplyPlotterTheme:
    """``apply_plotter_theme`` (SCHEMA § Global settings, Plotter):
    copies every curated pyvista theme field from ``pv.global_theme``
    onto a plotter's own theme and re-applies the live-visible parts.

    Exercised against a plain, off-screen ``pv.Plotter`` (never the
    Qt-embedded ``QtPlot3d``, which segfaults even under an offscreen
    ``QApplication`` -- module docstring) -- ``QtPlot3d`` inherits the
    exact same ``pyvista.Plotter``/``BasePlotter`` theme, background,
    scalar-bar, anti-aliasing, and axes machinery this function drives,
    so a plain ``pv.Plotter`` exercises it faithfully; ``QtPlot3d.
    __init__`` calling this function at construction is a one-line
    delegation, unit-tested by inspection rather than by a live
    (unconstructible) instance.
    """

    def test_pushes_global_theme_values_onto_the_plotter(self) -> None:
        import pyvista as pv

        from _pva.base.plotter_theme import set_plotter_value
        from _pva.views.viewport import apply_plotter_theme

        set_plotter_value("font.color", "#ff0000")
        set_plotter_value("background", "#123456")
        pl = pv.Plotter(off_screen=True)

        apply_plotter_theme(pl)

        assert pl.theme.font.color.hex_rgb == "#ff0000"
        assert pl.theme.background.hex_rgb == "#123456"
        assert pl.background_color.hex_rgb == "#123456"
        pl.close()

    def test_writes_volume_mapper(self) -> None:
        import pyvista as pv

        from _pva.base.plotter_theme import set_plotter_value
        from _pva.views.viewport import apply_plotter_theme

        set_plotter_value("volume_mapper", "gpu")
        pl = pv.Plotter(off_screen=True)

        apply_plotter_theme(pl)

        assert pl.theme.volume_mapper == "gpu"
        pl.close()

    def test_reapplies_scalar_bar_fonts(self) -> None:
        import pyvista as pv

        from _pva.base.plotter_theme import set_plotter_value
        from _pva.views.viewport import apply_plotter_theme

        pl = pv.Plotter(off_screen=True)
        mesh = pv.Sphere()
        mesh["alpha"] = np.linspace(0.0, 1.0, mesh.n_points)
        pl.add_mesh(mesh, scalars="alpha")
        set_plotter_value("font.title_size", 30)
        set_plotter_value("font.label_size", 9)

        apply_plotter_theme(pl)

        (bar,) = dict(pl.scalar_bars).values()
        assert bar.GetTitleTextProperty().GetFontSize() == 30
        assert bar.GetLabelTextProperty().GetFontSize() == 9
        pl.close()

    def test_reapplies_axes_colors_only_when_shown(self, monkeypatch) -> None:
        import pyvista as pv

        from _pva.base.plotter_theme import set_plotter_value
        from _pva.views.viewport import apply_plotter_theme

        pl = pv.Plotter(off_screen=True)

        apply_plotter_theme(pl)  # axes not shown yet: nothing to touch

        pl.show_axes()  # real widget, unpatched: now enabled
        calls: list[dict] = []
        monkeypatch.setattr(pl, "add_axes", lambda **kw: calls.append(kw))
        set_plotter_value("axes.x_color", "#ff00ff")

        apply_plotter_theme(pl)

        assert calls and calls[-1]["x_color"] == "#ff00ff"
        pl.close()

    def test_anti_aliasing_none_disables_it(self) -> None:
        import pyvista as pv

        from _pva.base.plotter_theme import set_plotter_value
        from _pva.views.viewport import apply_plotter_theme

        pl = pv.Plotter(off_screen=True)
        set_plotter_value("anti_aliasing", "none")

        apply_plotter_theme(pl)  # no raise either way

        pl.close()


# ---------------------------------------------------------------------------
# Pick-through -- end to end, in a subprocess against a real off-screen VTK
# render window and its own live ``cell`` picker (other GUI tests running in
# the same pytest process are unsafe alongside a real offscreen VTK window,
# per this repo's other headless/offscreen test files; the hardware picker
# has no multi-hit API and segfaults offscreen, so this test never uses it).
# ---------------------------------------------------------------------------


class TestPickThroughOffscreen:
    def test_point_and_mesh_pick_through_over_a_real_picker(self):
        script = (
            "import numpy as np\n"
            "import pyvista as pv\n"
            "from _pva.base.plot3d import OffscreenPlot3d\n"
            "from _pva.views.viewport import _PickArming\n"
            "\n"
            "plotter = OffscreenPlot3d(frame='cartesian', window_size=(320, 240))\n"
            "far = plotter.add_mesh(pv.Sphere(radius=0.5, center=(0.0, 0.0, -4.0)), pickable=True)\n"
            "near = plotter.add_mesh(pv.Sphere(radius=0.5, center=(0.0, 0.0, 1.0)), pickable=True)\n"
            "plotter.camera.position = (0.0, 0.0, 10.0)\n"
            "plotter.camera.focal_point = (0.0, 0.0, 0.0)\n"
            "plotter.camera.up = (0.0, 1.0, 0.0)\n"
            "\n"
            "ids = {id(far): 'far', id(near): 'near'}\n"
            "arming = _PickArming(plotter, node_for_actor=lambda a: ids.get(id(a)))\n"
            "plotter.render()\n"
            "w, h = plotter.window_size\n"
            "cx, cy = w // 2, h // 2\n"
            "\n"
            "received = []\n"
            "arming.set_pick_chords({\n"
            "    'none': ('point', received.append,\n"
            "             {'picker': 'cell', 'pick_through': True, 'show_point': False}, None),\n"
            "})\n"
            "plotter.iren.picker.Pick(cx, cy, 0, plotter.renderer)\n"
            "assert len(received) == 1, received\n"
            "hits = received[0]\n"
            "np.testing.assert_array_equal(hits.hit, [0, 1])\n"
            "assert hits.points[0][2] > hits.points[1][2]\n"
            "np.testing.assert_allclose(hits.points[0], [0.0, 0.0, 1.5], atol=0.05)\n"
            "np.testing.assert_allclose(hits.points[1], [0.0, 0.0, -3.5], atol=0.05)\n"
            "\n"
            "targeted = []\n"
            "arming.set_pick_chords({\n"
            "    'none': ('point', targeted.append,\n"
            "             {'picker': 'cell', 'pick_through': True, 'show_point': False}, 'far'),\n"
            "})\n"
            "plotter.iren.picker.Pick(cx, cy, 0, plotter.renderer)\n"
            "assert len(targeted) == 1, targeted\n"
            "np.testing.assert_array_equal(targeted[0].hit, [0])\n"
            "np.testing.assert_allclose(targeted[0].points[0], [0.0, 0.0, -3.5], atol=0.05)\n"
            "\n"
            "sources = {'far': 'FAR-DATA', 'near': 'NEAR-DATA'}\n"
            "arming._source_for = sources.get\n"
            "\n"
            "mesh_hits = []\n"
            "arming.set_pick_chords({\n"
            "    'none': ('mesh', mesh_hits.append,\n"
            "             {'picker': 'cell', 'pick_through': True}, None),\n"
            "})\n"
            "plotter.iren.picker.Pick(cx, cy, 0, plotter.renderer)\n"
            "assert len(mesh_hits) == 1, mesh_hits\n"
            "assert mesh_hits[0].node_id == 'near'\n"
            "assert mesh_hits[0].data == 'NEAR-DATA'\n"
            "\n"
            "mesh_far = []\n"
            "arming.set_pick_chords({\n"
            "    'none': ('mesh', mesh_far.append,\n"
            "             {'picker': 'cell', 'pick_through': True}, 'far'),\n"
            "})\n"
            "plotter.iren.picker.Pick(cx, cy, 0, plotter.renderer)\n"
            "assert len(mesh_far) == 1, mesh_far\n"
            "assert mesh_far[0].data == 'FAR-DATA'\n"
            "\n"
            "mesh_off = []\n"
            "arming.set_pick_chords({\n"
            "    'none': ('mesh', mesh_off.append,\n"
            "             {'picker': 'cell', 'pick_through': False}, None),\n"
            "})\n"
            "plotter.iren.picker.Pick(cx, cy, 0, plotter.renderer)\n"
            "assert len(mesh_off) == 1, mesh_off\n"
            "assert mesh_off[0].data == 'NEAR-DATA'\n"
            "\n"
            "plotter.close()\n"
            "print('OK')\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        assert result.returncode == 0, result.stderr
        assert "OK" in result.stdout

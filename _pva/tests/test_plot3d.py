"""Tests for _pva/base/plot3d.py: the moved RenderSpec/CameraSpec
helpers stay importable from both their new home and the views module
that re-exports them, the module itself stays PySide6-free, camera
application and Plotter-params application behave exactly like the
live viewport's own (against the same stub-plotter pattern
``test_viewport.py``'s ``_PickArming`` tests use), the camera-pose
entry round trips, and :class:`~_pva.base.plot3d.OffscreenViewport`
works end to end against a real off-screen VTK render window.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

_MOVED_NAMES = [
    "render_call_arrays",
    "render_call_kwargs",
    "rgba_to_uint8",
    "surface_polydata",
    "scalar_bar_position",
    "apply_scalar_bar_fonts",
    "apply_plotter_theme",
    "purge_scalar_bars",
    "letterbox_margins",
    "set_los_view_embedded",
]


class TestReExports:
    """Every helper moved out of ``views.viewport`` stays importable
    from its new home, and ``views.viewport`` re-exports the exact
    same object (identity, not a copy) so ``test_viewport.py``'s
    existing imports keep working unchanged.  ``__all__`` membership is
    checked only for the names ``views.viewport`` declared before the
    move (``apply_plotter_theme`` was always importable there but never
    listed in ``__all__``, and stays that way)."""

    @pytest.mark.parametrize("name", _MOVED_NAMES)
    def test_importable_from_base_plot3d(self, name):
        import _pva.base.plot3d as plot3d

        assert hasattr(plot3d, name)
        assert name in plot3d.__all__

    @pytest.mark.parametrize("name", _MOVED_NAMES)
    def test_views_viewport_reexports_the_same_object(self, name):
        import _pva.base.plot3d as plot3d
        import _pva.views.viewport as viewport

        assert hasattr(viewport, name)
        assert getattr(viewport, name) is getattr(plot3d, name)
        if name != "apply_plotter_theme":
            assert name in viewport.__all__


def test_import_leaves_pyside6_and_pyvistaqt_out_of_sys_modules():
    """Importing :mod:`_pva.base.plot3d` alone must never pull in Qt --
    a headless CLI process or a ``multiprocessing`` worker imports this
    module without ever touching PySide6/pyvistaqt."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "import _pva.base.plot3d\n"
            "assert 'PySide6' not in sys.modules, sorted(sys.modules)\n"
            "assert 'pyvistaqt' not in sys.modules, sorted(sys.modules)\n",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


# ---------------------------------------------------------------------------
# apply_camera_spec -- against the same stub-plotter pattern
# test_viewport.py's _PickArming tests use
# ---------------------------------------------------------------------------


class _StubCamera:
    """A recording stand-in for ``pyvista.Camera`` -- headless, no
    QApplication needed (mirrors ``test_viewport.py``'s own
    ``_StubCamera``, trimmed to only what :func:`apply_camera_spec`
    touches)."""

    def __init__(self) -> None:
        self.position = (0.0, 0.0, 0.0)
        self.focal_point = (0.0, 0.0, 0.0)
        self.up = (0.0, 0.0, 1.0)
        self.view_angle = 30.0
        self.roll = 0.0
        self.parallel_projection = False


class _Orientation:
    """A settable stand-in for ``ObserverOrientation`` -- the
    ``observer_orientation`` getter's return value."""

    def __init__(self, p_angle: float = 0.0) -> None:
        self.p_angle = p_angle


class _StubPlotter:
    """A recording stand-in for the pyvista/pyvistaqt plotter surface
    :func:`~_pva.base.plot3d.apply_camera_spec` touches."""

    def __init__(self) -> None:
        self.camera = _StubCamera()
        self.render_calls = 0
        self._observer_orientation = _Orientation(0.0)
        self.observer_orientation_calls: list[float] = []

    def render(self) -> None:
        self.render_calls += 1

    @property
    def observer_orientation(self):
        return self._observer_orientation

    @observer_orientation.setter
    def observer_orientation(self, p_angle):
        self._observer_orientation = _Orientation(p_angle)
        self.observer_orientation_calls.append(p_angle)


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


class TestApplyCameraSpec:
    """``apply_camera_spec`` is the extracted body of ``_PickArming.
    apply_camera`` -- these tests exercise it directly, over the same
    kind of recording stub plotter ``test_viewport.py`` uses for the
    (now-delegating) ``_PickArming`` version."""

    def test_inactive_spec_is_ignored(self):
        from _pva.base.plot3d import apply_camera_spec

        stub = _StubPlotter()
        calls: list[float | None] = []
        apply_camera_spec(stub, _camera_spec(active=False), letterbox=calls.append)
        assert stub.render_calls == 0
        assert stub.camera.view_angle == pytest.approx(30.0)
        assert calls == []

    def test_explicit_focus_applies_focal_and_p_angle_then_clears_letterbox(self):
        from _pva.base.plot3d import apply_camera_spec

        stub = _StubPlotter()
        calls: list[float | None] = []
        apply_camera_spec(
            stub,
            _camera_spec(focus_mode="explicit", focal=(1.0, 0.0, 0.0), p_angle=10.0),
            letterbox=calls.append,
        )
        # r=1, theta=0, phi=0 -> the +z pole in the rtp convention.
        assert stub.camera.focal_point[2] == pytest.approx(1.0)
        assert stub.observer_orientation_calls == [10.0]
        assert calls == [None]
        assert stub.render_calls == 1

    def test_los_mode_converges_and_arms_letterbox_with_los_aspect(self):
        from _pva.base.observer import los_aspect
        from _pva.base.plot3d import apply_camera_spec

        stub = _StubPlotter()
        los = (-4.0, 4.0, -3.0, 3.0)
        calls: list[float | None] = []
        apply_camera_spec(
            stub, _camera_spec(focus_mode="los", los_view=los), letterbox=calls.append
        )
        assert stub.camera.view_angle == pytest.approx(6.0)  # |y1 - y0|
        assert calls == [los_aspect(los)]
        assert stub.render_calls == 1

    def test_fov_mode_arms_with_aspect_one(self):
        from _pva.base.plot3d import apply_camera_spec

        stub = _StubPlotter()
        calls: list[float | None] = []
        apply_camera_spec(
            stub,
            _camera_spec(focus_mode="fov", fov_rmin=4.0, position=(10.0, 0.0, 0.0)),
            letterbox=calls.append,
        )
        assert calls == pytest.approx([1.0])
        assert stub.render_calls == 1

    def test_spherical_frame_applies_raw_and_ignores_focus_mode(self):
        from _pva.base.plot3d import apply_camera_spec

        stub = _StubPlotter()
        calls: list[float | None] = []
        apply_camera_spec(
            stub,
            _camera_spec(
                position=(1.0, 0.0, 0.0),
                focal=(2.0, 3.0, 4.0),
                focus_mode="los",
                los_view=(-1.0, 1.0, -1.0, 1.0),
            ),
            frame="spherical",
            letterbox=calls.append,
        )
        # Raw: no spherical_to_cartesian conversion -- the (r, t, p)
        # triples land verbatim.
        assert stub.camera.position == pytest.approx((1.0, 0.0, 0.0))
        assert stub.camera.focal_point == pytest.approx((2.0, 3.0, 4.0))
        assert calls == [None]

    def test_apply_never_writes_camera_up(self):
        from _pva.base.plot3d import apply_camera_spec

        class _RecordingCamera(_StubCamera):
            def __init__(self) -> None:
                self.writes: list[str] = []
                super().__init__()

            def __setattr__(self, name, value):
                if name != "writes" and hasattr(self, "writes"):
                    self.writes.append(name)
                object.__setattr__(self, name, value)

        for frame in ("cartesian", "spherical"):
            stub = _StubPlotter()
            stub.camera = _RecordingCamera()
            stub.camera.writes.clear()
            apply_camera_spec(
                stub,
                _camera_spec(
                    position=(2.0, 0.5, 0.5),
                    focal=(1.0, 0.1, 0.2),
                    p_angle=10.0,
                ),
                frame=frame,
            )
            assert "position" in stub.camera.writes
            assert "up" not in stub.camera.writes

    def test_missing_letterbox_callback_still_applies(self):
        from _pva.base.plot3d import apply_camera_spec

        stub = _StubPlotter()
        apply_camera_spec(
            stub, _camera_spec(focus_mode="los", los_view=(-1.0, 1.0, -1.0, 1.0))
        )
        assert stub.render_calls == 1


# ---------------------------------------------------------------------------
# apply_plotter_params
# ---------------------------------------------------------------------------


class _FakeParam:
    def __init__(self, value) -> None:
        self.value = value


class _RecordingViewport:
    """A recording fake satisfying the duck ``apply_plotter_params``
    calls: ``set_background``/``set_show_axes``/``set_show_sun``/
    ``set_depth_peeling``."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def set_background(self, color):
        self.calls.append(("set_background", color))

    def set_show_axes(self, show):
        self.calls.append(("set_show_axes", show))

    def set_show_sun(self, show):
        self.calls.append(("set_show_sun", show))

    def set_grid_lines(self, spec):
        self.calls.append(("set_grid_lines", spec))

    def set_depth_peeling(self, enabled, peels, occlusion_ratio):
        self.calls.append(("set_depth_peeling", enabled, peels, occlusion_ratio))


def _fake_plotter_node(**param_values):
    from types import SimpleNamespace

    params = {name: _FakeParam(value) for name, value in param_values.items()}
    return SimpleNamespace(params=params)


class TestApplyPlotterParams:
    """``apply_plotter_params`` is the render-only tail of
    ``ViewportController.apply_plotter_settings`` (background, axes,
    sun, depth peeling), factored out over a duck-typed viewport and a
    Plotter node."""

    def test_applies_background_axes_sun_and_depth_peeling(self):
        from _pva.base.plot3d import apply_plotter_params

        viewport = _RecordingViewport()
        node = _fake_plotter_node(
            background="#123456",
            show_axes=True,
            show_sun=True,
            depth_peeling=True,
            peels=4,
            occlusion_ratio=0.25,
        )
        apply_plotter_params(viewport, node)
        assert viewport.calls == [
            ("set_background", "#123456"),
            ("set_show_axes", True),
            ("set_show_sun", True),
            ("set_depth_peeling", True, 4, 0.25),
        ]

    def test_blank_background_normalizes_to_none(self):
        from _pva.base.plot3d import apply_plotter_params

        viewport = _RecordingViewport()
        node = _fake_plotter_node(
            background="",
            show_axes=False,
            show_sun=False,
            depth_peeling=False,
            peels=0,
            occlusion_ratio=0.0,
        )
        apply_plotter_params(viewport, node)
        assert viewport.calls[0] == ("set_background", None)

    def test_applies_grid_lines_spec_when_the_toggle_is_present(self):
        from _pva.base.nodes.plotter import XYZPlotterNode
        from _pva.base.plot3d import apply_plotter_params

        node = XYZPlotterNode()
        viewport = _RecordingViewport()
        apply_plotter_params(viewport, node)
        assert ("set_grid_lines", None) in viewport.calls
        node.params.set("show_grid", True)
        viewport = _RecordingViewport()
        apply_plotter_params(viewport, node)
        spec = node.grid_lines_spec()
        assert spec is not None
        assert ("set_grid_lines", spec) in viewport.calls

    def test_never_applies_grid_lines_for_an_rtp_plotter(self):
        from _pva.base.nodes.plotter import RTPPlotterNode
        from _pva.base.plot3d import apply_plotter_params

        viewport = _RecordingViewport()
        apply_plotter_params(viewport, RTPPlotterNode())
        assert "set_grid_lines" not in [call[0] for call in viewport.calls]

    def test_skips_show_sun_when_the_param_is_absent(self):
        """An ``RTPPlotterNode`` has no ``show_sun`` param at all --
        ``apply_plotter_params`` must not call ``set_show_sun`` for
        it."""
        from _pva.base.plot3d import apply_plotter_params

        viewport = _RecordingViewport()
        node = _fake_plotter_node(
            background="",
            show_axes=False,
            depth_peeling=False,
            peels=0,
            occlusion_ratio=0.0,
        )
        apply_plotter_params(viewport, node)
        assert [call[0] for call in viewport.calls] == [
            "set_background",
            "set_show_axes",
            "set_depth_peeling",
        ]


# ---------------------------------------------------------------------------
# add_volume_dataset (SCHEMA § dataset(volume))
# ---------------------------------------------------------------------------


class _RecordingVolumeMixin:
    """A minimal ``PvaPlotMixin`` host: records every ``add_volume``
    call instead of touching real VTK."""

    def __init__(self, frame: str = "cartesian") -> None:
        self.PLOTTER_FRAME = frame
        self.calls: list[tuple[object, dict]] = []

    def add_volume(self, image, **kwargs):
        self.calls.append((image, kwargs))
        return "volume-actor"


def _volume_image(name: str = "br [G]", with_nan: bool = False):
    import numpy as np
    from astropy import units as u

    from _pva.base.dataset import VolumeDataset

    arr = np.arange(8, dtype=np.float64).reshape(2, 2, 2)
    if with_nan:
        arr[0, 0, 0] = np.nan
    vol = VolumeDataset(
        u.Quantity([0.0, 0.0, 0.0], u.R_sun),
        u.Quantity([0.1, 0.1, 0.1], u.R_sun),
        {name: u.Quantity(arr, u.G)},
    )
    return vol.to_image_data()


class TestAddVolumeDataset:
    def test_resolves_dataid_stripping_the_unit_suffix(self):
        from _pva.base.plot3d import PvaPlotMixin

        class Stub(_RecordingVolumeMixin, PvaPlotMixin):
            pass

        stub = Stub()
        image = _volume_image("br")
        stub.add_volume_dataset(image, dataid="br [G]")
        _img, kwargs = stub.calls[0]
        assert kwargs["scalars"] == "br"
        assert list(_img.point_data.keys()) == ["br"]

    def test_fills_nan_with_the_finite_minimum_by_default(self):
        import numpy as np

        from _pva.base.plot3d import PvaPlotMixin

        class Stub(_RecordingVolumeMixin, PvaPlotMixin):
            pass

        stub = Stub()
        image = _volume_image("br", with_nan=True)
        stub.add_volume_dataset(image, dataid="br")
        filled_image, _kwargs = stub.calls[0]
        filled = np.asarray(filled_image.point_data["br"])
        assert not np.isnan(filled).any()
        finite_min = np.nanmin(np.asarray(image.point_data["br"]))
        assert filled.min() == pytest.approx(finite_min)
        # The original image's own array is untouched.
        assert np.isnan(np.asarray(image.point_data["br"])).any()

    def test_fills_nan_with_clim_zero_when_given(self):
        import numpy as np

        from _pva.base.plot3d import PvaPlotMixin

        class Stub(_RecordingVolumeMixin, PvaPlotMixin):
            pass

        stub = Stub()
        image = _volume_image("br", with_nan=True)
        stub.add_volume_dataset(image, dataid="br", clim=(-5.0, 5.0))
        filled_image, _kwargs = stub.calls[0]
        filled = np.asarray(filled_image.point_data["br"])
        assert filled.min() == pytest.approx(-5.0)

    def test_pickable_defaults_false(self):
        from _pva.base.plot3d import PvaPlotMixin

        class Stub(_RecordingVolumeMixin, PvaPlotMixin):
            pass

        stub = Stub()
        stub.add_volume_dataset(_volume_image("br"), dataid="br")
        _img, kwargs = stub.calls[0]
        assert kwargs["pickable"] is False

    def test_raises_on_spherical_plotter_frame(self):
        from _pva.base.plot3d import PvaPlotMixin

        class Stub(_RecordingVolumeMixin, PvaPlotMixin):
            pass

        stub = Stub(frame="spherical")
        with pytest.raises(ValueError, match="RTP Plotter"):
            stub.add_volume_dataset(_volume_image("br"), dataid="br")

    def test_raises_on_an_all_nan_array(self):
        import numpy as np

        from _pva.base.plot3d import PvaPlotMixin

        class Stub(_RecordingVolumeMixin, PvaPlotMixin):
            pass

        stub = Stub()
        image = _volume_image("br")
        np.asarray(image.point_data["br"])[:] = np.nan
        with pytest.raises(ValueError, match="entirely outside"):
            stub.add_volume_dataset(image, dataid="br")


# ---------------------------------------------------------------------------
# OffscreenViewport.execute_spec dispatching a volume spec
# ---------------------------------------------------------------------------


class TestOffscreenViewportVolumeDispatch:
    def test_execute_spec_dispatches_to_add_volume_dataset(self):
        from _pva.base.dataset import VolumeDataset
        from _pva.base.plot3d import OffscreenViewport
        from _pva.base.render import RenderSpec

        class _StubPlotter:
            def __init__(self) -> None:
                self.calls: list[tuple[object, dict]] = []

            def add_volume_dataset(self, image, **kwargs):
                self.calls.append((image, kwargs))
                return "volume-actor"

        viewport = object.__new__(OffscreenViewport)
        viewport.plotter = _StubPlotter()
        viewport._actors = {}
        viewport._has_fit = False

        import numpy as np
        from astropy import units as u

        vol = VolumeDataset(
            u.Quantity([0.0, 0.0, 0.0], u.R_sun),
            u.Quantity([0.1, 0.1, 0.1], u.R_sun),
            {"br": u.Quantity(np.ones((2, 2, 2)), u.G)},
        )
        spec = RenderSpec(1, "add_volume_dataset", vol, args={"dataid": "br"})
        actor = viewport.execute_spec(spec)
        assert actor == "volume-actor"
        assert viewport.plotter.calls
        image, kwargs = viewport.plotter.calls[0]
        assert kwargs.get("dataid") == "br"


# ---------------------------------------------------------------------------
# CameraPose entry round trip
# ---------------------------------------------------------------------------


class TestCameraPoseEntry:
    def test_pose_to_entry_from_entry_round_trip(self):
        from _pva.base.plot3d import CameraPose, pose_from_entry, pose_to_entry

        pose = CameraPose(
            position=(1.0, 2.0, 3.0),
            focal=(0.5, -0.5, 0.0),
            up=(0.0, 0.0, 1.0),
            view_angle=42.0,
            parallel=True,
        )
        entry = pose_to_entry(pose)
        assert entry["position"] == [1.0, 2.0, 3.0]
        assert entry["parallel"] is True
        assert pose_from_entry(entry) == pose


class TestLetterboxWidth:
    """The letterboxed render width is always even and positive."""

    def test_even_result_is_kept(self):
        from _pva.base.plot3d import letterbox_width

        assert letterbox_width(240, 2.0) == 480

    def test_odd_result_rounds_up_to_even(self):
        from _pva.base.plot3d import letterbox_width

        assert round(240 * (2.0 / 1.8)) == 267
        assert letterbox_width(240, 2.0 / 1.8) == 268

    def test_never_below_two(self):
        from _pva.base.plot3d import letterbox_width

        assert letterbox_width(240, 0.0) == 2
        assert letterbox_width(240, 1e-6) == 2


# ---------------------------------------------------------------------------
# OffscreenViewport -- end to end, in a subprocess (a real off-screen VTK
# render window alongside other GUI tests in the same pytest run may be
# unsafe, per this repo's other headless/offscreen test files)
# ---------------------------------------------------------------------------


def _run_offscreen_viewport_script(body: str) -> subprocess.CompletedProcess[str]:
    script = (
        "import numpy as np\n"
        "from astropy import units as u\n"
        "from _pva.base.dataset import StackDataset\n"
        "from _pva.base.observer import los_aspect\n"
        "from _pva.base.plot3d import (\n"
        "    OffscreenViewport, apply_pose, letterbox_width, read_pose,\n"
        ")\n"
        "from _pva.base.render import CameraSpec, RenderSpec\n"
        f"{body}\n"
    )
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


class TestOffscreenViewportEndToEnd:
    def test_execute_spec_screenshot_pose_and_letterbox(self, tmp_path):
        out_path = tmp_path / "frame.png"
        result = _run_offscreen_viewport_script(
            "from PIL import Image\n"
            "\n"
            "rtp = np.linspace(1.0, 2.0, 4)\n"
            "dataset = StackDataset(\n"
            "    u.Quantity(rtp, u.R_sun), u.Quantity(rtp, u.rad), u.Quantity(rtp, u.rad)\n"
            ")\n"
            "spec = RenderSpec(1, 'add_points', dataset)\n"
            "\n"
            "viewport = OffscreenViewport(frame='cartesian', window_size=(320, 240))\n"
            "actor = viewport.execute_spec(spec)\n"
            "assert actor is not None\n"
            "\n"
            f"out = viewport.screenshot({str(out_path)!r}, scale=1)\n"
            "img = Image.open(out)\n"
            "assert img.size == (320, 240), img.size\n"
            "\n"
            "pose = read_pose(viewport.plotter)\n"
            "apply_pose(viewport.plotter, pose)\n"
            "assert read_pose(viewport.plotter) == pose\n"
            "\n"
            "los = (-1.0, 1.0, -2.0, 1.6)\n"
            "viewport.apply_camera(\n"
            "    CameraSpec(\n"
            "        node_id=1, position=None, focal=None, active=True,\n"
            "        focus_mode='los', los_view=los,\n"
            "    )\n"
            ")\n"
            "assert round(240 * los_aspect(los)) % 2 == 1\n"
            "expected_w = letterbox_width(240, los_aspect(los))\n"
            "assert expected_w % 2 == 0\n"
            "size = tuple(viewport.plotter.window_size)\n"
            "assert size == (expected_w, 240), size\n"
            "\n"
            "viewport.apply_camera(\n"
            "    CameraSpec(\n"
            "        node_id=1, position=None, focal=None, active=True,\n"
            "        focus_mode='explicit',\n"
            "    )\n"
            ")\n"
            "size = tuple(viewport.plotter.window_size)\n"
            "assert size == (320, 240), size\n"
            "\n"
            "viewport.close()\n"
            "print('OK')\n"
        )
        assert result.returncode == 0, result.stderr
        assert "OK" in result.stdout
        assert out_path.exists()

    def test_set_grid_lines_adds_and_removes_one_actor(self):
        result = _run_offscreen_viewport_script(
            "from _pva.base.gridlines import GridLinesSpec\n"
            "\n"
            "viewport = OffscreenViewport(frame='cartesian', window_size=(320, 240))\n"
            "before = len(viewport.plotter.renderer.actors)\n"
            "spec = GridLinesSpec(\n"
            "    (1.0, 2.0, 2, 2), (0.5, 1.0, 3, 4), (0.0, 1.5, 4, 5),\n"
            "    color='red', line_width=2.0,\n"
            ")\n"
            "viewport.set_grid_lines(spec)\n"
            "assert len(viewport.plotter.renderer.actors) == before + 1\n"
            "viewport.set_grid_lines(spec)\n"
            "assert len(viewport.plotter.renderer.actors) == before + 1\n"
            "viewport.set_grid_lines(None)\n"
            "assert len(viewport.plotter.renderer.actors) == before\n"
            "viewport.close()\n"
            "print('OK')\n"
        )
        assert result.returncode == 0, result.stderr
        assert "OK" in result.stdout


# ---------------------------------------------------------------------------
# scene_export -- glTF + sidecar, in a subprocess
# ---------------------------------------------------------------------------


class TestSceneExportEndToEnd:
    def test_lines_carry_vertex_colors_and_volumes_are_skipped(self, tmp_path):
        out_path = tmp_path / "scene.gltf"
        script = (
            "import json\n"
            "import numpy as np\n"
            "import pyvista as pv\n"
            "from pathlib import Path\n"
            "from _pva.base.plot3d import OffscreenPlot3d\n"
            "from _pva.base.scene_export import export_scene\n"
            "\n"
            "pv.OFF_SCREEN = True\n"
            "plotter = OffscreenPlot3d(frame='cartesian', window_size=(320, 240))\n"
            "pts = np.column_stack([np.linspace(0, 1, 20)] * 3)\n"
            "line = pv.lines_from_points(pts)\n"
            "line['s'] = np.linspace(0.0, 1.0, line.n_points)\n"
            "lines_actor = plotter.add_mesh(line, scalars='s', cmap='viridis',\n"
            "                               line_width=3.0, show_scalar_bar=True)\n"
            "image = pv.ImageData(dimensions=(8, 8, 8))\n"
            "image['v'] = np.arange(512, dtype=float)\n"
            "volume_actor = plotter.add_volume(image, scalars='v')\n"
            "plotter.render()\n"
            f"result = export_scene(plotter, Path({str(out_path)!r}),\n"
            "    actors={1: lines_actor, 2: volume_actor}, titles={1: 'Lines', 2: 'Vol'})\n"
            "assert [a['kind'] for a in result.actors] == ['lines'], result.actors\n"
            "assert result.actors[0]['line_width'] == 3.0\n"
            "assert [s['title'] for s in result.skipped] == ['Vol']\n"
            "assert result.skipped[0]['exported'] is False\n"
            "gltf = json.loads(Path(result.gltf).read_text())\n"
            "assert len(gltf['meshes']) == 1, gltf['meshes']\n"
            "assert 'COLOR_0' in gltf['meshes'][0]['primitives'][0]['attributes']\n"
            "side = json.loads(result.sidecar.read_text())\n"
            "assert side['skipped'][0]['kind'] == 'volume'\n"
            "assert len(side['scalar_bars']) == 1\n"
            "assert len(result.actors[0]['colormap']['samples']) == 32\n"
            "assert result.actors[0]['colormap']['name'] == 'viridis'\n"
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


    def test_cell_colors_become_vertex_colors(self, tmp_path):
        out_path = tmp_path / "scene.gltf"
        script = (
            "import json\n"
            "import numpy as np\n"
            "import pyvista as pv\n"
            "from pathlib import Path\n"
            "from _pva.base.plot3d import OffscreenPlot3d\n"
            "from _pva.base.scene_export import export_scene\n"
            "\n"
            "pv.OFF_SCREEN = True\n"
            "plotter = OffscreenPlot3d(frame='cartesian', window_size=(320, 240))\n"
            "a = pv.lines_from_points(np.column_stack([np.linspace(0, 1, 20)] * 3))\n"
            "b = pv.lines_from_points(np.column_stack([np.linspace(1, 2, 20)] * 3))\n"
            "lines = a.merge(b, merge_points=False)\n"
            "assert lines.n_cells == 38 and lines.n_points == 40\n"
            "colors = np.zeros((lines.n_cells, 3), dtype=np.uint8)\n"
            "colors[:19] = (255, 0, 0)\n"
            "colors[19:] = (0, 0, 255)\n"
            "actor = plotter.add_mesh(lines, scalars=colors, rgb=True, preference='cell',\n"
            "                         line_width=2.0)\n"
            "assert actor.mapper.scalar_map_mode == 'cell'\n"
            "plotter.render()\n"
            f"result = export_scene(plotter, Path({str(out_path)!r}),\n"
            "    actors={1: actor}, titles={1: 'Lines'})\n"
            "assert result.actors[0]['kind'] == 'lines'\n"
            "assert result.actors[0]['colormap'] is None\n"
            "gltf = json.loads(Path(result.gltf).read_text())\n"
            "prim = gltf['meshes'][0]['primitives'][0]\n"
            "pos = gltf['accessors'][prim['attributes']['POSITION']]\n"
            "col = gltf['accessors'][prim['attributes']['COLOR_0']]\n"
            "assert col['count'] == pos['count'] == 40, (col, pos)\n"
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

    def test_empty_actor_does_not_consume_an_index(self, tmp_path):
        out_path = tmp_path / "scene.gltf"
        script = (
            "import json\n"
            "import numpy as np\n"
            "import pyvista as pv\n"
            "from pathlib import Path\n"
            "from _pva.base.plot3d import OffscreenPlot3d\n"
            "from _pva.base.scene_export import export_scene\n"
            "\n"
            "pv.OFF_SCREEN = True\n"
            "plotter = OffscreenPlot3d(frame='cartesian', window_size=(320, 240))\n"
            "empty = pv.Actor(mapper=pv.DataSetMapper(dataset=pv.PolyData()))\n"
            "plotter.add_actor(empty, name='empty')\n"
            "pts = np.column_stack([np.linspace(0, 1, 20)] * 3)\n"
            "src = pv.lines_from_points(pts)\n"
            "src['s'] = np.linspace(0.0, 1.0, src.n_points)\n"
            "colored = plotter.add_mesh(src, scalars='s', cmap='magma')\n"
            "from vtkmodules.vtkFiltersCore import vtkCleanPolyData\n"
            "pipe = vtkCleanPolyData()\n"
            "pipe.SetInputData(src)\n"
            "mapper = pv.DataSetMapper()\n"
            "mapper.SetInputConnection(pipe.GetOutputPort())\n"
            "connected = pv.Actor(mapper=mapper)\n"
            "plotter.add_actor(connected, name='connected')\n"
            "plotter.render()\n"
            f"result = export_scene(plotter, Path({str(out_path)!r}),\n"
            "    actors={1: empty, 2: colored, 3: connected},\n"
            "    titles={1: 'Empty', 2: 'Colored', 3: 'Connected'})\n"
            "assert [a['title'] for a in result.actors] == ['Colored', 'Connected']\n"
            "assert [a['index'] for a in result.actors] == [0, 1]\n"
            "assert result.actors[1]['kind'] == 'lines', result.actors[1]\n"
            "assert result.actors[1]['n_cells'] > 0\n"
            "assert [(s['title'], s['kind']) for s in result.skipped] == "
            "[('Empty', 'empty')]\n"
            "gltf = json.loads(Path(result.gltf).read_text())\n"
            "assert len(gltf['meshes']) == 2, gltf['meshes']\n"
            "assert 'COLOR_0' in gltf['meshes'][0]['primitives'][0]['attributes']\n"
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


class TestSolidWithColors:
    def test_solid_spec_with_colors_ships_uint8_rgba(self):
        import numpy as np
        from astropy import units as u

        from _pva.base import GridDataset
        from _pva.base.plot3d import render_call_arrays, render_call_kwargs
        from _pva.base.render import RenderSpec

        r = u.Quantity([1.0], u.R_sun)
        t = u.Quantity([0.1, 0.2, 0.3], u.rad)
        p = u.Quantity([0.1, 0.2], u.rad)
        grid = GridDataset(r, t, p, {"v": u.Quantity(np.ones((1, 3, 2)), u.G)})
        colors = np.tile([1.0, 0.5, 0.0, 0.25], (6, 1))
        spec = RenderSpec(
            1, "add_2d_slice", grid, solid=True, colors=colors, colors_on="points"
        )
        assert render_call_arrays(spec)[3] is None
        kwargs = render_call_kwargs(spec, first_actor=False)
        assert kwargs["scalars"].dtype == np.uint8
        assert kwargs["scalars"].shape == (6, 4)
        assert kwargs["rgb"] is True
        assert kwargs["preference"] == "point"


class _RecordingMeshMixin:
    """A minimal ``PvaPlotMixin`` host: records the mesh every
    ``add_mesh`` / ``add_composite`` call hands pyvista instead of
    touching real VTK."""

    def __init__(self, frame: str = "cartesian") -> None:
        self.PLOTTER_FRAME = frame
        self.added: list[object] = []

    def add_mesh(self, mesh, *args, **kwargs):
        self.added.append(mesh)
        return "actor"

    def add_composite(self, mesh, *args, **kwargs):
        self.added.append(mesh)
        return "actor", "mapper"


def _rtp_polydata():
    import numpy as np
    import pyvista as pv

    poly = pv.PolyData(np.column_stack([np.ones(4), np.linspace(0.2, 1.0, 4), np.linspace(0.5, 2.0, 4)]))
    poly.user_dict.update(MESH_FRAME="spherical")
    return poly


class TestAddSurfaceDropsNonFinitePoints:
    """``add_surface`` strips NaN-padded points (and their value samples)
    before the reconstruction: VTK's Delaunay triangulation never
    returns on NaN coordinates."""

    def _stub(self):
        from pyvisual.core.mixins import StackMeshMixin

        from _pva.base.plot3d import PvaPlotMixin

        class Stub(PvaPlotMixin, StackMeshMixin, _RecordingMeshMixin):
            pass

        return Stub("spherical")

    @staticmethod
    def _padded_lines():
        """Four traces of six points, NaN-padded to unequal lengths,
        in the FieldLines ``(M, N)`` layout (axis = 1)."""
        import numpy as np

        m, n = 4, 6
        t = np.tile(np.linspace(0.4, 2.6, n), (m, 1))
        p = np.tile(np.linspace(0.1, 1.5, m)[:, None], (1, n))
        r = 1.0 + 0.1 * np.arange(m)[:, None] + 0.02 * np.arange(n)
        data = np.arange(m * n, dtype=np.float64).reshape(m, n)
        lengths = (6, 4, 5, 3)
        for i, length in enumerate(lengths):
            r[i, length:] = np.nan
            t[i, length:] = np.nan
            p[i, length:] = np.nan
        return r, t, p, data, sum(lengths)

    def test_only_finite_points_reach_the_reconstruction(self):
        import numpy as np

        r, t, p, data, kept = self._padded_lines()
        stub = self._stub()
        stub.add_surface(r, t, p, data, axis=1, dataid="integral", method="delaunay_2d")
        mesh = stub.added[0]
        assert mesh.n_points == kept
        assert np.isfinite(mesh.points).all()
        assert mesh.n_cells > 0
        # Each kept point still carries its own sample, in the axis-moved
        # order pyvisual itself ravels the stack in.
        expected = np.moveaxis(data, 1, 0).ravel()[np.isfinite(np.moveaxis(r, 1, 0).ravel())]
        assert np.array_equal(np.asarray(mesh["integral"]), expected)

    def test_solid_color_path_has_no_value_array(self):
        r, t, p, _data, kept = self._padded_lines()
        stub = self._stub()
        stub.add_surface(r, t, p, None, axis=1, method="delaunay_2d")
        mesh = stub.added[0]
        assert mesh.n_points == kept
        assert list(mesh.point_data.keys()) == []

    def test_finite_stack_is_unchanged(self):
        import numpy as np

        r, t, p, data, _kept = self._padded_lines()
        r, t, p = (np.nan_to_num(a, nan=1.0) for a in (r, t, p))
        stub = self._stub()
        stub.add_surface(r, t, p, data, axis=1, method="delaunay_2d")
        assert stub.added[0].n_points == r.size

    def test_fewer_than_three_finite_points_is_refused(self):
        import numpy as np
        import pytest

        r = np.full((2, 3), np.nan)
        r[0, :2] = 1.0
        t = np.where(np.isfinite(r), 0.5, np.nan)
        p = np.where(np.isfinite(r), 0.5, np.nan)
        stub = self._stub()
        with pytest.raises(ValueError, match="three finite points"):
            stub.add_surface(r, t, p, None, axis=1)
        assert stub.added == []


class TestAddMeshFrameStamp:
    """A converted copy is re-stamped with the plotter frame, so re-adding
    the rendered dataset (pyvista's picked-mesh highlight) is a no-op
    transform rather than a second rtp -> xyz conversion."""

    def _stub(self, frame="cartesian"):
        from _pva.base.plot3d import PvaPlotMixin

        class Stub(PvaPlotMixin, _RecordingMeshMixin):
            pass

        return Stub(frame)

    def test_converted_copy_is_stamped_with_the_plotter_frame(self):
        import numpy as np

        stub = self._stub()
        source = _rtp_polydata()
        stub.add_mesh(source)
        rendered = stub.added[0]
        assert rendered is not source
        assert rendered.user_dict["MESH_FRAME"] == "cartesian"
        assert source.user_dict["MESH_FRAME"] == "spherical"
        assert not np.allclose(rendered.points, source.points)
        # Re-adding the rendered dataset (the highlight path) leaves it alone.
        stub.add_mesh(rendered)
        assert stub.added[1] is rendered

    def test_no_transform_leaves_the_mesh_untouched(self):
        stub = self._stub("spherical")
        source = _rtp_polydata()
        stub.add_mesh(source)
        assert stub.added[0] is source
        assert source.user_dict["MESH_FRAME"] == "spherical"

    def test_composite_blocks_are_stamped(self):
        import pyvista as pv

        stub = self._stub()
        blocks = pv.MultiBlock([_rtp_polydata(), _rtp_polydata()])
        stub.add_composite(blocks)
        rendered = stub.added[0]
        assert [b.user_dict["MESH_FRAME"] for b in rendered] == ["cartesian", "cartesian"]
        assert [b.user_dict["MESH_FRAME"] for b in blocks] == ["spherical", "spherical"]

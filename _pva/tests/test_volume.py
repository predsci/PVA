"""Tests for the ``dataset(volume)`` payload: `VolumeDataset`
(``_pva/base/dataset.py``) plus its ``kind_of``/``to_mesh``/Snapshot
integration (SCHEMA § ``dataset(volume)``).
"""

from __future__ import annotations

import numpy as np
import pytest
from astropy import units as u

from _pva.base import ValidationError
from _pva.base.dataset import VolumeDataset
from _pva.base.mesh import to_mesh
from _pva.base.nodes.abc import Kind, kind_of
from _pva.base.nodes.snapshot import SnapshotNode, load_payload, save_payload


def _volume(nx=3, ny=4, nz=5, names=("br",)):
    values = {
        name: np.arange(nx * ny * nz, dtype=np.float64).reshape(nx, ny, nz)
        * (i + 1)
        * u.G
        for i, name in enumerate(names)
    }
    return VolumeDataset(
        u.Quantity([1.0, -2.0, 0.5], u.R_sun),
        u.Quantity([0.1, 0.2, 0.3], u.R_sun),
        values,
    )


class TestVolumeDatasetValidation:
    def test_mismatched_array_shapes_raise(self):
        values = {
            "a": np.zeros((2, 2, 2)) * u.G,
            "b": np.zeros((2, 2, 3)) * u.G,
        }
        with pytest.raises(ValidationError):
            VolumeDataset(
                u.Quantity([0.0, 0.0, 0.0], u.R_sun),
                u.Quantity([0.1, 0.1, 0.1], u.R_sun),
                values,
            )

    def test_non_positive_spacing_raises(self):
        values = {"a": np.zeros((2, 2, 2)) * u.G}
        with pytest.raises(ValidationError):
            VolumeDataset(
                u.Quantity([0.0, 0.0, 0.0], u.R_sun),
                u.Quantity([0.1, 0.0, 0.1], u.R_sun),
                values,
            )
        with pytest.raises(ValidationError):
            VolumeDataset(
                u.Quantity([0.0, 0.0, 0.0], u.R_sun),
                u.Quantity([0.1, -0.1, 0.1], u.R_sun),
                values,
            )

    def test_no_value_arrays_raises(self):
        with pytest.raises(ValidationError):
            VolumeDataset(
                u.Quantity([0.0, 0.0, 0.0], u.R_sun),
                u.Quantity([0.1, 0.1, 0.1], u.R_sun),
                {},
            )

    def test_a_collapsed_dimension_raises(self):
        values = {"a": np.zeros((1, 2, 2)) * u.G}
        with pytest.raises(ValidationError):
            VolumeDataset(
                u.Quantity([0.0, 0.0, 0.0], u.R_sun),
                u.Quantity([0.1, 0.1, 0.1], u.R_sun),
                values,
            )

    def test_wrong_origin_or_spacing_shape_raises(self):
        values = {"a": np.zeros((2, 2, 2)) * u.G}
        with pytest.raises(ValidationError):
            VolumeDataset(
                u.Quantity([0.0, 0.0], u.R_sun),
                u.Quantity([0.1, 0.1, 0.1], u.R_sun),
                values,
            )

    def test_properties(self):
        vol = _volume(nx=3, ny=4, nz=5)
        assert vol.shape == (3, 4, 5)
        assert vol.dimensions == (3, 4, 5)
        assert vol.n_points == 3 * 4 * 5
        assert vol.n_cells == 2 * 3 * 4
        expected_center = vol.origin + vol.spacing * (
            np.array([3, 4, 5], dtype=np.float64) - 1
        ) / 2.0
        np.testing.assert_allclose(
            vol.center.to_value(u.R_sun), expected_center.to_value(u.R_sun)
        )
        bounds = vol.bounds
        assert bounds.shape == (3, 2)
        np.testing.assert_allclose(
            bounds.to_value(u.R_sun)[:, 0], vol.origin.to_value(u.R_sun)
        )


class TestToImageData:
    def test_dimensions_origin_spacing_round_trip(self):
        vol = _volume(nx=3, ny=4, nz=5)
        image = vol.to_image_data()
        assert tuple(image.dimensions) == (3, 4, 5)
        np.testing.assert_allclose(image.origin, vol.origin.to_value(u.R_sun))
        np.testing.assert_allclose(image.spacing, vol.spacing.to_value(u.R_sun))

    def test_value_matches_point_at_matching_index(self):
        vol = _volume(nx=3, ny=4, nz=5, names=("br", "bt"))
        image = vol.to_image_data()
        nx, ny, nz = vol.shape
        for i, j, k in ((0, 0, 0), (2, 0, 0), (0, 3, 0), (0, 0, 4), (1, 2, 3)):
            flat = i + j * nx + k * nx * ny
            expected_point = vol.origin.to_value(u.R_sun) + vol.spacing.to_value(
                u.R_sun
            ) * np.array([i, j, k], dtype=np.float64)
            np.testing.assert_allclose(image.points[flat], expected_point)
            for name in ("br", "bt"):
                assert image.point_data[name][flat] == pytest.approx(
                    vol.values[name].value[i, j, k]
                )

    def test_frame_stamp_and_dtype(self):
        vol = _volume()
        image = vol.to_image_data()
        assert image.user_dict["MESH_FRAME"] == "cartesian"
        for name in vol.values:
            assert image.point_data[name].dtype == np.float32

    def test_names_filter(self):
        vol = _volume(names=("br", "bt"))
        image = vol.to_image_data(names=["bt"])
        assert set(image.point_data.keys()) >= {"bt"}
        assert "br" not in image.point_data


class TestKindAndPromotion:
    def test_kind_of_volume(self):
        vol = _volume()
        assert kind_of(vol) == Kind("dataset", "volume")

    def test_to_mesh_raises(self):
        vol = _volume()
        with pytest.raises(ValidationError):
            to_mesh(vol)

    def test_snapshot_accepts_a_volume(self):
        vol = _volume()
        snap = SnapshotNode(vol)
        assert snap.payload is vol
        assert snap.output_kind() == Kind("dataset", "volume")

    def test_snapshot_round_trips_through_save_load(self, tmp_path):
        vol = _volume(names=("br", "bt"))
        path = save_payload(tmp_path / "volume.npz", vol)
        loaded = load_payload(path)
        assert isinstance(loaded, VolumeDataset)
        np.testing.assert_allclose(
            loaded.origin.to_value(u.R_sun), vol.origin.to_value(u.R_sun)
        )
        np.testing.assert_allclose(
            loaded.spacing.to_value(u.R_sun), vol.spacing.to_value(u.R_sun)
        )
        for name in vol.values:
            np.testing.assert_allclose(
                loaded.values[name].value, vol.values[name].value
            )

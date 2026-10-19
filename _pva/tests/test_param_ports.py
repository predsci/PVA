"""Headless tests for base/param_ports.py (SCHEMA § parameter ports):
the drive-port payload -> wired-value conversion rules."""

from __future__ import annotations

import astropy.units as u
import pytest

from _pva.base import ValidationError
from _pva.base.param_ports import wired_value_for
from _pva.base.params import ParamKind, Parameter
from _pva.base.primitives import Array, Number, TimeStamp


# ---------------------------------------------------------------------------
# INT / FLOAT (Number payload)
# ---------------------------------------------------------------------------


class TestNumericFromNumber:
    def test_float_no_unit_accepts_dimensionless(self):
        p = Parameter("r", ParamKind.FLOAT, 1.0)
        out = wired_value_for(p, Number(u.Quantity(2.5)))
        assert out == 2.5

    def test_float_no_unit_rejects_dimensioned(self):
        p = Parameter("r", ParamKind.FLOAT, 1.0)
        with pytest.raises(ValidationError, match="no unit"):
            wired_value_for(p, Number(u.Quantity(2.5, "m")))

    def test_float_with_unit_converts(self):
        p = Parameter("r", ParamKind.FLOAT, 1.0, unit="R_sun")
        out = wired_value_for(p, Number(u.Quantity(1.0, "au")))
        expected = u.Quantity(1.0, "au").to(u.R_sun).value
        assert out == pytest.approx(expected)

    def test_float_with_unit_incompatible_raises(self):
        p = Parameter("r", ParamKind.FLOAT, 1.0, unit="R_sun")
        with pytest.raises(ValidationError):
            wired_value_for(p, Number(u.Quantity(1.0, "s")))

    def test_float_with_unit_dimensionless_adopts_unit(self):
        p = Parameter("r", ParamKind.FLOAT, 1.0, unit="R_sun")
        out = wired_value_for(p, Number(u.Quantity(3.0)))
        assert out == 3.0

    def test_int_requires_integral(self):
        p = Parameter("n", ParamKind.INT, 1)
        out = wired_value_for(p, Number(u.Quantity(4.0)))
        assert out == 4
        assert isinstance(out, int)

    def test_int_rejects_non_integral(self):
        p = Parameter("n", ParamKind.INT, 1)
        with pytest.raises(ValidationError, match="integral"):
            wired_value_for(p, Number(u.Quantity(4.5)))

    def test_wrong_payload_type_names_expected_kind(self):
        p = Parameter("r", ParamKind.FLOAT, 1.0)
        with pytest.raises(ValidationError, match="primitive\\(number\\)"):
            wired_value_for(p, Array(u.Quantity([1.0, 2.0])))

    def test_bounds_enforced(self):
        p = Parameter("r", ParamKind.FLOAT, 1.0, minimum=0.0, maximum=10.0)
        with pytest.raises(ValidationError):
            wired_value_for(p, Number(u.Quantity(20.0)))


# ---------------------------------------------------------------------------
# RANGE / INTRANGE (Array payload, shape (2,))
# ---------------------------------------------------------------------------


class TestPairFromArray:
    def test_range_no_unit(self):
        p = Parameter("window", ParamKind.RANGE, (0.0, 1.0))
        out = wired_value_for(p, Array(u.Quantity([1.0, 2.0])))
        assert out == (1.0, 2.0)

    def test_range_no_unit_rejects_dimensioned(self):
        p = Parameter("window", ParamKind.RANGE, (0.0, 1.0))
        with pytest.raises(ValidationError):
            wired_value_for(p, Array(u.Quantity([1.0, 2.0], "m")))

    def test_range_with_unit_converts(self):
        p = Parameter("window", ParamKind.RANGE, (0.0, 1.0), unit="R_sun")
        out = wired_value_for(p, Array(u.Quantity([1.0, 2.0], "R_sun")))
        assert out == (1.0, 2.0)

    def test_range_with_unit_dimensionless_adopts_unit(self):
        p = Parameter("window", ParamKind.RANGE, (0.0, 1.0), unit="R_sun")
        out = wired_value_for(p, Array(u.Quantity([1.0, 2.0])))
        assert out == (1.0, 2.0)

    def test_range_wrong_shape_raises(self):
        p = Parameter("window", ParamKind.RANGE, (0.0, 1.0))
        with pytest.raises(ValidationError, match="shape \\(2,\\)"):
            wired_value_for(p, Array(u.Quantity([1.0, 2.0, 3.0])))

    def test_range_lo_gt_hi_raises_via_validate(self):
        p = Parameter("window", ParamKind.RANGE, (0.0, 1.0))
        with pytest.raises(ValidationError):
            wired_value_for(p, Array(u.Quantity([5.0, 1.0])))

    def test_intrange_requires_integral_endpoints(self):
        p = Parameter("window", ParamKind.INTRANGE, (0, 1))
        out = wired_value_for(p, Array(u.Quantity([1.0, 4.0])))
        assert out == (1, 4)
        assert all(isinstance(v, int) for v in out)

    def test_intrange_rejects_non_integral_endpoint(self):
        p = Parameter("window", ParamKind.INTRANGE, (0, 1))
        with pytest.raises(ValidationError, match="integral"):
            wired_value_for(p, Array(u.Quantity([1.5, 4.0])))

    def test_wrong_payload_type_names_expected_kind(self):
        p = Parameter("window", ParamKind.RANGE, (0.0, 1.0))
        with pytest.raises(ValidationError, match="primitive\\(array\\)"):
            wired_value_for(p, Number(u.Quantity(1.0)))


# ---------------------------------------------------------------------------
# VECTOR (Array payload, shape (length,), dimensionless only)
# ---------------------------------------------------------------------------


class TestVectorFromArray:
    def test_vector_shape_and_values(self):
        p = Parameter(
            "up", ParamKind.VECTOR, (0.0, 0.0, 0.0), length=3,
            component_labels=("x", "y", "z"),
        )
        out = wired_value_for(p, Array(u.Quantity([1.0, 2.0, 3.0])))
        assert out == (1.0, 2.0, 3.0)

    def test_vector_wrong_shape_raises(self):
        p = Parameter(
            "up", ParamKind.VECTOR, (0.0, 0.0, 0.0), length=3,
            component_labels=("x", "y", "z"),
        )
        with pytest.raises(ValidationError, match="shape \\(3,\\)"):
            wired_value_for(p, Array(u.Quantity([1.0, 2.0])))

    def test_vector_rejects_dimensioned(self):
        p = Parameter(
            "up", ParamKind.VECTOR, (0.0, 0.0, 0.0), length=3,
            component_labels=("x", "y", "z"),
        )
        with pytest.raises(ValidationError, match="dimensionless"):
            wired_value_for(p, Array(u.Quantity([1.0, 2.0, 3.0], "m")))

    def test_wrong_payload_type_names_expected_kind(self):
        p = Parameter(
            "up", ParamKind.VECTOR, (0.0, 0.0, 0.0), length=3,
            component_labels=("x", "y", "z"),
        )
        with pytest.raises(ValidationError, match="primitive\\(array\\)"):
            wired_value_for(p, Number(u.Quantity(1.0)))

    def test_vector_bounds_enforced(self):
        p = Parameter(
            "v", ParamKind.VECTOR, (0.0, 0.0, 0.0), length=3,
            component_labels=("x", "y", "z"), minimum=0.0,
        )
        with pytest.raises(ValidationError):
            wired_value_for(p, Array(u.Quantity([-1.0, 2.0, 3.0])))


# ---------------------------------------------------------------------------
# Unsupported kind
# ---------------------------------------------------------------------------


def test_non_portable_kind_raises():
    p = Parameter("s", ParamKind.STR, "x")
    with pytest.raises(ValidationError):
        wired_value_for(p, Number(u.Quantity(1.0)))


# ---------------------------------------------------------------------------
# DATETIME (TimeStamp payload)
# ---------------------------------------------------------------------------


class TestDatetimeFromTimeStamp:
    def test_accepts_timestamp_iso(self):
        p = Parameter("time", ParamKind.DATETIME, "2000-01-01T00:00:00")
        stamp = TimeStamp(index=3, mjd=60000.5)
        out = wired_value_for(p, stamp)
        assert out == stamp.iso

    def test_non_timestamp_payload_rejected(self):
        p = Parameter("time", ParamKind.DATETIME, "2000-01-01T00:00:00")
        with pytest.raises(ValidationError, match="primitive\\(time\\)"):
            wired_value_for(p, Number(u.Quantity(1.0)))

    def test_bounds_enforced(self):
        p = Parameter(
            "time",
            ParamKind.DATETIME,
            "2024-01-05T00:00:00",
            minimum="2024-01-01T00:00:00",
            maximum="2024-01-10T00:00:00",
        )
        far_future = TimeStamp(index=None, mjd=60676.0)  # 2025-01-01
        with pytest.raises(ValidationError):
            wired_value_for(p, far_future)


class TestAnyShapeArrays:
    def _vector(self):
        return Parameter(
            "up", ParamKind.VECTOR, (0.0, 0.0, 0.0), length=3,
            component_labels=("x", "y", "z"),
        )

    def test_column_and_row_arrays_drive_a_vector(self):
        p = self._vector()
        col = Array(u.Quantity([[1.0], [2.0], [3.0]]))
        row = Array(u.Quantity([[1.0, 2.0, 3.0]]))
        assert wired_value_for(p, col) == (1.0, 2.0, 3.0)
        assert wired_value_for(p, row) == (1.0, 2.0, 3.0)

    def test_two_by_one_array_drives_a_range(self):
        p = Parameter("window", ParamKind.RANGE, (0.0, 1.0))
        out = wired_value_for(p, Array(u.Quantity([[1.0], [2.0]])))
        assert out == (1.0, 2.0)

    def test_two_elements_into_vector_three_names_the_shape(self):
        with pytest.raises(ValidationError, match="shape \\(3,\\)"):
            wired_value_for(self._vector(), Array(u.Quantity([1.0, 2.0])))


class TestIntvectorFromArray:
    def _p(self):
        return Parameter(
            "idx", ParamKind.INTVECTOR, (0, 0, 0), length=3,
            component_labels=("i", "j", "k"),
        )

    def test_int64_array_drives_port(self):
        import numpy as np

        out = wired_value_for(self._p(), Array(u.Quantity(np.array([1, 2, 3]), dtype=None)))
        assert out == (1, 2, 3)
        assert all(type(v) is int for v in out)

    def test_integral_float_array_accepted(self):
        assert wired_value_for(self._p(), Array(u.Quantity([1.0, 2.0, 3.0]))) == (1, 2, 3)

    def test_non_integral_component_raises(self):
        for arr in ([2.5, 1.0, 1.0], [1.0, 2.5, 1.0], [1.0, 1.0, 2.5]):
            with pytest.raises(ValidationError, match="integral"):
                wired_value_for(self._p(), Array(u.Quantity(arr)))

    def test_dimensioned_array_rejected(self):
        with pytest.raises(ValidationError, match="dimensionless"):
            wired_value_for(self._p(), Array(u.Quantity([1.0, 2.0, 3.0], "m")))

    def test_wrong_shape_raises(self):
        with pytest.raises(ValidationError, match="shape"):
            wired_value_for(self._p(), Array(u.Quantity([1.0, 2.0])))

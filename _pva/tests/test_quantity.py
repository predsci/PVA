"""Tests for :mod:`_pva.base.quantity` -- the MAS/POT3D ``FNORMT``
code-time unit alias."""

from __future__ import annotations

import pytest
from astropy import units as u

from _pva.base.quantity import MAS_TIME, enable_mas_time_unit


class TestMasTimeUnit:
    def test_unit_string_parses_and_converts(self):
        assert u.Unit("FNORMT").to(u.s) == pytest.approx(1445.87003080685, rel=1e-9)

    def test_mas_time_constant_is_the_enabled_unit(self):
        assert u.Unit("FNORMT") is MAS_TIME

    def test_enable_is_idempotent(self):
        enable_mas_time_unit()
        enable_mas_time_unit()
        assert u.Unit("FNORMT").to(u.s) == pytest.approx(1445.87003080685, rel=1e-9)

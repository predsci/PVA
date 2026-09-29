"""Tests for utils/parse.py: comma/space-separated numeric parsing."""

from __future__ import annotations

import numpy as np
import pytest

from _pva.utils.parse import parse_numbers


class TestParseNumbers:
    def test_comma_separated(self):
        out = parse_numbers("1,2,3")
        np.testing.assert_array_equal(out, [1.0, 2.0, 3.0])

    def test_space_separated(self):
        out = parse_numbers("1 2 3")
        np.testing.assert_array_equal(out, [1.0, 2.0, 3.0])

    def test_mixed_commas_and_spaces(self):
        out = parse_numbers(" 1.5,  2.5 ,3.5")
        np.testing.assert_array_equal(out, [1.5, 2.5, 3.5])

    def test_dtype_is_float64(self):
        assert parse_numbers("1 2").dtype == np.float64

    def test_single_number(self):
        out = parse_numbers("42")
        np.testing.assert_array_equal(out, [42.0])

    def test_empty_text_raises(self):
        with pytest.raises(ValueError, match="no numbers"):
            parse_numbers("")

    def test_blank_text_raises(self):
        with pytest.raises(ValueError, match="no numbers"):
            parse_numbers("   ,  ")

    def test_non_numeric_token_raises(self):
        with pytest.raises(ValueError, match="cannot parse"):
            parse_numbers("1, x, 3")

    def test_n_enforces_exact_count(self):
        out = parse_numbers("1,2,3", n=3)
        np.testing.assert_array_equal(out, [1.0, 2.0, 3.0])

    def test_n_mismatch_raises(self):
        with pytest.raises(ValueError, match="expected 3"):
            parse_numbers("1,2", n=3)

    def test_n_none_accepts_any_count(self):
        out = parse_numbers("1,2,3,4,5")
        assert out.shape == (5,)

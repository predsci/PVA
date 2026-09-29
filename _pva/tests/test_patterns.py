"""Tests for :mod:`_pva.base.patterns` (directory-set filename
patterns)."""

from __future__ import annotations

import pytest

from _pva.base.errors import ValidationError
from _pva.base.patterns import (
    PatternSpec,
    compose_pattern,
    parse_pattern,
    pattern_regex,
    pattern_var_regex,
    render_filename,
    validate_pattern,
)


class TestValidatePattern:
    def test_default_pattern_is_valid(self):
        validate_pattern("{var}{seq:03d}.h5")

    def test_missing_var_raises(self):
        with pytest.raises(ValidationError, match="var"):
            validate_pattern("{seq:03d}.h5")

    def test_missing_seq_raises(self):
        with pytest.raises(ValidationError, match="seq"):
            validate_pattern("{var}.h5")

    def test_two_var_tokens_raises(self):
        with pytest.raises(ValidationError):
            validate_pattern("{var}_{var}{seq}.h5")

    def test_two_seq_tokens_raises(self):
        with pytest.raises(ValidationError):
            validate_pattern("{var}{seq}{seq:03d}.h5")

    def test_unknown_token_raises(self):
        with pytest.raises(ValidationError):
            validate_pattern("{var}{seq}{unknown}.h5")


class TestParseComposeRoundTrip:
    @pytest.mark.parametrize(
        "pattern",
        [
            "{var}{seq:03d}.h5",
            "{var}{seq}.h5",
            "{seq:06d}_{var}.hdf",
            "prefix_{var}-{seq:04d}",
            "{seq}{var}",
        ],
    )
    def test_round_trip(self, pattern):
        spec = parse_pattern(pattern)
        assert isinstance(spec, PatternSpec)
        assert compose_pattern(spec) == pattern

    def test_parse_reports_order_and_digits(self):
        spec = parse_pattern("{var}{seq:03d}.h5")
        assert spec.order == "var_seq"
        assert spec.digits == 3
        assert spec.separator == ""
        assert spec.prefix == ""
        assert spec.extension == ".h5"

    def test_parse_seq_first(self):
        spec = parse_pattern("br_{seq:06d}_{var}.hdf")
        assert spec.order == "seq_var"
        assert spec.prefix == "br_"
        assert spec.separator == "_"
        assert spec.extension == ".hdf"

    def test_parse_unpadded_seq(self):
        spec = parse_pattern("{var}{seq}.h5")
        assert spec.digits == 0

    def test_parse_invalid_raises(self):
        with pytest.raises(ValidationError):
            parse_pattern("no tokens here")


class TestRenderFilename:
    def test_padded(self):
        assert render_filename("{var}{seq:03d}.h5", "br", 7) == "br007.h5"

    def test_unpadded(self):
        assert render_filename("{var}{seq}.h5", "bt", 12) == "bt12.h5"

    def test_seq_first(self):
        assert render_filename("{seq:06d}_{var}.hdf", "bp", 1) == "000001_bp.hdf"

    def test_missing_seq_token_raises(self):
        with pytest.raises(ValidationError):
            render_filename("{var}.h5", "br", 1)


class TestPatternRegex:
    def test_padded_matches_exact_width(self):
        regex = pattern_regex("{var}{seq:03d}.h5", "br")
        match = regex.match("br007.h5")
        assert match is not None
        assert match.group("seq") == "007"
        assert regex.match("br07.h5") is None
        assert regex.match("br0070.h5") is None

    def test_unpadded_matches_any_digit_count(self):
        regex = pattern_regex("{var}{seq}.h5", "bt")
        assert regex.match("bt1.h5").group("seq") == "1"
        assert regex.match("bt12345.h5").group("seq") == "12345"

    def test_does_not_match_other_quantity(self):
        regex = pattern_regex("{var}{seq:03d}.h5", "br")
        assert regex.match("bt007.h5") is None

    def test_literal_prefix_and_extension_are_escaped(self):
        regex = pattern_regex("f.{var}[{seq:02d}].dat", "x")
        assert regex.match("f.x[01].dat") is not None
        assert regex.match("fxx0101dat") is None

    def test_missing_seq_token_raises(self):
        with pytest.raises(ValidationError):
            pattern_regex("{var}.h5", "br")


class TestPatternVarRegex:
    """:func:`pattern_var_regex` -- the directory-set Quantities scan's
    own seam, matching *any* quantity rather than one already-known
    name."""

    def test_var_before_seq(self):
        regex = pattern_var_regex("{var}_{seq:03d}.h5")
        match = regex.match("br_007.h5")
        assert match is not None
        assert match.group("var") == "br"
        assert match.group("seq") == "007"

    def test_seq_before_var(self):
        regex = pattern_var_regex("{seq:06d}_{var}.hdf")
        match = regex.match("000012_bp.hdf")
        assert match is not None
        assert match.group("var") == "bp"
        assert match.group("seq") == "000012"

    def test_padded_seq_matches_exact_width(self):
        regex = pattern_var_regex("{var}_{seq:03d}.h5")
        assert regex.match("br_07.h5") is None
        assert regex.match("br_0070.h5") is None
        assert regex.match("br_007.h5") is not None

    def test_unpadded_seq_matches_any_digit_count(self):
        regex = pattern_var_regex("{var}_{seq}.h5")
        match = regex.match("br_12345.h5")
        assert match is not None
        assert match.group("seq") == "12345"

    def test_regex_special_literals_are_escaped(self):
        regex = pattern_var_regex("f.{var}[{seq:02d}].dat")
        match = regex.match("f.x[01].dat")
        assert match is not None
        assert match.group("var") == "x"
        assert match.group("seq") == "01"
        assert regex.match("fxx0101dat") is None

    def test_var_adjacent_to_seq_with_no_separator(self):
        regex = pattern_var_regex("{var}{seq:03d}.h5")
        match = regex.match("br001.h5")
        assert match is not None
        assert match.group("var") == "br"
        assert match.group("seq") == "001"

    def test_non_matching_name_rejected(self):
        regex = pattern_var_regex("{var}{seq:03d}.h5")
        assert regex.match("br1.h5") is None
        assert regex.match("br001.hdf") is None
        assert regex.match("not_a_match") is None

    def test_missing_seq_token_raises(self):
        with pytest.raises(ValidationError):
            pattern_var_regex("{var}.h5")

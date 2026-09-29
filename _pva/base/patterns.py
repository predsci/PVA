"""File-name pattern parsing for directory-backed readers (SCHEMA,
"directory sets").

A pattern such as ``"{var}{seq:03d}.h5"`` or ``"br_{seq}_{var}.hdf"``
names one quantity's file for one sequence number: exactly one
``{var}`` token (the quantity name -- ``br`` / ``bt`` / ``bp`` / a
custom variable) and exactly one ``{seq}`` or zero-padded ``{seq:0Nd}``
token, in either order, with fixed literal text everywhere else.

:class:`PatternSpec` decomposes a pattern into the structured fields
the pattern-editor dialog (``views/pattern_dialog.py``) edits directly
(prefix / token order / separator / zero-padding digit count /
extension); :func:`compose_pattern` rebuilds the string from those
fields.  :func:`pattern_regex` is the **one** seam that matches
on-disk filenames against a chosen quantity -- directory scanning
(``base/engines/fileset.py``) never uses psi_io's own filename parsers:
those assume a fixed, known-quantity vocabulary and a strict schema,
and reject anything with a custom prefix or separator that a directory
set's pattern is free to use.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .errors import ValidationError

__all__ = [
    "PatternSpec",
    "compose_pattern",
    "parse_pattern",
    "validate_pattern",
    "render_filename",
    "pattern_regex",
    "pattern_var_regex",
]

#: Matches exactly one ``{seq}`` or ``{seq:0Nd}`` token, capturing the
#: zero-padding digit count (``None`` when unpadded).
_SEQ_TOKEN_RE = re.compile(r"\{seq(?::0(\d+)d)?\}")

#: The literal ``{var}`` token.
_VAR_TOKEN = "{var}"


@dataclass(frozen=True)
class PatternSpec:
    """One pattern, decomposed into the pattern-editor dialog's
    structured fields.

    Parameters
    ----------
    prefix : str
        The fixed literal text before the first token.
    order : {'var_seq', 'seq_var'}
        Whether ``{var}`` or ``{seq}`` appears first.
    separator : str
        The fixed literal text between the two tokens (``""`` when
        they are adjacent).
    digits : int
        The ``{seq:0Nd}`` zero-padding digit count, or ``0`` for a
        plain unpadded ``{seq}``.
    extension : str
        The fixed literal text after the second token (typically a
        file extension with its leading dot, or ``""``).
    """

    prefix: str
    order: str
    separator: str
    digits: int
    extension: str


def compose_pattern(spec: PatternSpec) -> str:
    """Rebuild the pattern string from a :class:`PatternSpec`."""
    seq_token = f"{{seq:0{spec.digits}d}}" if spec.digits > 0 else "{seq}"
    body = (
        f"{_VAR_TOKEN}{spec.separator}{seq_token}"
        if spec.order == "var_seq"
        else f"{seq_token}{spec.separator}{_VAR_TOKEN}"
    )
    return f"{spec.prefix}{body}{spec.extension}"


def validate_pattern(pattern: str) -> None:
    """Raise :class:`ValidationError` unless ``pattern`` contains
    exactly one ``{var}`` token and exactly one ``{seq}``/``{seq:0Nd}``
    token, and nothing else brace-shaped."""
    if pattern.count(_VAR_TOKEN) != 1:
        raise ValidationError(
            f"pattern {pattern!r}: must contain exactly one {{var}} token"
        )
    seq_tokens = _SEQ_TOKEN_RE.findall(pattern)
    if len(seq_tokens) != 1:
        raise ValidationError(
            f"pattern {pattern!r}: must contain exactly one {{seq}} or "
            "{seq:0Nd} token"
        )
    remainder = pattern.replace(_VAR_TOKEN, "", 1)
    remainder = _SEQ_TOKEN_RE.sub("", remainder, count=1)
    if "{" in remainder or "}" in remainder:
        raise ValidationError(
            f"pattern {pattern!r}: only {{var}} and {{seq}}/{{seq:0Nd}} "
            "tokens are allowed"
        )


def parse_pattern(pattern: str) -> PatternSpec:
    """Decompose ``pattern`` into a :class:`PatternSpec`.

    Raises
    ------
    ValidationError
        If ``pattern`` is not decomposable (:func:`validate_pattern`).
    """
    validate_pattern(pattern)
    var_idx = pattern.index(_VAR_TOKEN)
    seq_match = _SEQ_TOKEN_RE.search(pattern)
    assert seq_match is not None  # validate_pattern already guarantees this
    digits = int(seq_match.group(1)) if seq_match.group(1) else 0
    if var_idx < seq_match.start():
        prefix = pattern[:var_idx]
        separator = pattern[var_idx + len(_VAR_TOKEN) : seq_match.start()]
        extension = pattern[seq_match.end() :]
        order = "var_seq"
    else:
        prefix = pattern[: seq_match.start()]
        separator = pattern[seq_match.end() : var_idx]
        extension = pattern[var_idx + len(_VAR_TOKEN) :]
        order = "seq_var"
    return PatternSpec(
        prefix=prefix, order=order, separator=separator, digits=digits, extension=extension
    )


def render_filename(pattern: str, var: str, seq: int) -> str:
    """Render the concrete on-disk filename for ``var`` at sequence
    number ``seq``.

    Raises
    ------
    ValidationError
        If ``pattern`` carries no ``{seq}``/``{seq:0Nd}`` token
        (:func:`validate_pattern` guards every pattern a `Parameter`
        actually stores, but this is a public function in its own
        right -- an `assert`, unlike a raised error, is silently
        compiled away under ``-O``).
    """
    match = _SEQ_TOKEN_RE.search(pattern)
    if match is None:
        raise ValidationError(
            f"pattern {pattern!r}: no {{seq}} or {{seq:0Nd}} token"
        )
    digits = int(match.group(1)) if match.group(1) else 0
    seq_text = f"{seq:0{digits}d}" if digits > 0 else str(seq)
    out = _SEQ_TOKEN_RE.sub(seq_text, pattern, count=1)
    return out.replace(_VAR_TOKEN, var, 1)


def pattern_var_regex(pattern: str) -> re.Pattern[str]:
    """A compiled, fully-anchored regex matching on-disk filenames under
    ``pattern`` for *any* quantity, with named groups ``var`` (the
    quantity name, ``[^/\\\\]+?`` -- no path separators, non-greedy so
    a zero-width-adjacent ``{seq}`` token still hands it the right
    span) and ``seq`` (the sequence number, digit text -- ``\\d{N}``
    zero-padded, ``\\d+`` unpadded, exactly like :func:`pattern_regex`).

    The scan seam :func:`~_pva.base.engines.fileset.scan_quantities`
    uses to discover which quantities exist on disk (module docstring)
    -- the counterpart of :func:`pattern_regex`, which matches one
    already-known quantity's files.  The prefix, separator, and
    extension literal pieces are each regex-escaped separately (same
    rationale as :func:`pattern_regex`'s own prefix/suffix escaping).

    Raises
    ------
    ValidationError
        If ``pattern`` is not decomposable (:func:`validate_pattern`).
    """
    validate_pattern(pattern)
    var_idx = pattern.index(_VAR_TOKEN)
    seq_match = _SEQ_TOKEN_RE.search(pattern)
    assert seq_match is not None  # validate_pattern already guarantees this
    digits = int(seq_match.group(1)) if seq_match.group(1) else 0
    seq_re = rf"\d{{{digits}}}" if digits > 0 else r"\d+"
    var_group = r"(?P<var>[^/\\]+?)"
    seq_group = f"(?P<seq>{seq_re})"
    if var_idx < seq_match.start():
        prefix = pattern[:var_idx]
        separator = pattern[var_idx + len(_VAR_TOKEN) : seq_match.start()]
        extension = pattern[seq_match.end() :]
        body = f"{var_group}{re.escape(separator)}{seq_group}"
    else:
        prefix = pattern[: seq_match.start()]
        separator = pattern[seq_match.end() : var_idx]
        extension = pattern[var_idx + len(_VAR_TOKEN) :]
        body = f"{seq_group}{re.escape(separator)}{var_group}"
    return re.compile(f"^{re.escape(prefix)}{body}{re.escape(extension)}$")


def pattern_regex(pattern: str, var: str) -> re.Pattern[str]:
    """A compiled, fully-anchored regex matching on-disk filenames for
    quantity ``var`` under ``pattern``, with a named group ``seq``
    capturing the sequence number as digit text -- ``\\d{N}`` when the
    pattern zero-pads (``{seq:0Nd}``), ``\\d+`` when it does not.

    The **one** seam :func:`~_pva.base.engines.fileset.scan_directory`
    uses to match filenames (module docstring): ``{var}`` is
    substituted with the literal ``var`` text before the surrounding
    prefix/separator/extension are regex-escaped, so a prefix or
    extension that happens to contain regex-special characters is
    still matched literally.

    Raises
    ------
    ValidationError
        If ``pattern`` carries no ``{seq}``/``{seq:0Nd}`` token (see
        :func:`render_filename`'s own note on why this is a raised
        error, not an `assert`).
    """
    match = _SEQ_TOKEN_RE.search(pattern)
    if match is None:
        raise ValidationError(
            f"pattern {pattern!r}: no {{seq}} or {{seq:0Nd}} token"
        )
    digits = int(match.group(1)) if match.group(1) else 0
    seq_re = rf"\d{{{digits}}}" if digits > 0 else r"\d+"
    prefix = pattern[: match.start()].replace(_VAR_TOKEN, var)
    suffix = pattern[match.end() :].replace(_VAR_TOKEN, var)
    return re.compile(f"^{re.escape(prefix)}(?P<seq>{seq_re}){re.escape(suffix)}$")

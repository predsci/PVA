"""File-format versioning shared by sessions (``.pyv``) and templates
(``.pyvt``).

Both file formats stamp :data:`FORMAT_VERSION`, the file format version
(a plain ``major.minor.patch`` string; the application version,
re-exported here as :data:`APP_VERSION`, moves independently).  Loading
is tolerant: a file written by the same major version and an equal or
older minor loads; new keys are
optional with defaults and unknown keys are ignored.  A file from a newer
minor, from another major, or an older integer-versioned file (the
pre-app-version format) is refused with a clear message.
:func:`check_file_version` is the single gate ``base/session.py`` and
``base/templates.py`` both call on load.
"""

from __future__ import annotations

import re

from .. import __version__ as APP_VERSION
from .errors import SessionError

__all__ = [
    "APP_VERSION",
    "FORMAT_VERSION",
    "parse_version",
    "check_file_version",
    "compatible",
]

#: The file format version written to sessions and templates; the gate
#: compares against it, not the application version.
FORMAT_VERSION: str = "1.11.0"

_VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")


def parse_version(text: str) -> tuple[int, int, int]:
    """Parse a strict ``major.minor.patch`` version string.

    Raises
    ------
    ValueError
        If ``text`` does not match ``^\\d+\\.\\d+\\.\\d+$`` exactly (a
        missing component, a ``v`` prefix, or anything else non-plain).
    """
    match = _VERSION_RE.match(text)
    if match is None:
        raise ValueError(f"not a version string like '1.0.0': {text!r}")
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def compatible(version: str) -> bool:
    """True if ``version`` has :data:`FORMAT_VERSION`'s major and a minor no
    newer than the format's -- for tests/tools;
    :func:`check_file_version` is the loader-facing gate."""
    try:
        major, minor, _ = parse_version(version)
    except ValueError:
        return False
    fmt_major, fmt_minor, _ = parse_version(FORMAT_VERSION)
    return major == fmt_major and minor <= fmt_minor


def check_file_version(version: object, source: str, kind: str) -> None:
    """Refuse ``version`` unless it has :data:`FORMAT_VERSION`'s major and a
    minor no newer than the format's (older files load; new keys
    are optional with defaults; unknown keys are ignored).

    Parameters
    ----------
    version : object
        The saved ``version`` field exactly as read from the document --
        must be a ``str`` (an integer or any other non-string value is
        an older, integer-versioned file format and is refused with a
        dedicated message).
    source : str
        The file path (or other description) named in the error.
    kind : str
        What kind of file this is (``"session file"`` / ``"template"``),
        named in the error.

    Raises
    ------
    SessionError
        If ``version`` is not a ``str``, is not a parsable
        ``major.minor.patch`` string, has a different major than the
        format's, or has a newer minor.
    """
    if (
        isinstance(version, bool)
        or not isinstance(version, str)
        or _VERSION_RE.match(version) is None
    ):
        raise SessionError(
            f"{kind} {source}: 'version' must be a version string like "
            f"{FORMAT_VERSION!r}; got {version!r} -- integer-versioned files (the "
            "older format) are not readable"
        )
    major, minor, _ = parse_version(version)
    fmt_major, fmt_minor, _ = parse_version(FORMAT_VERSION)
    if major != fmt_major or minor > fmt_minor:
        raise SessionError(
            f"{kind} {source} is version {version}; this application "
            f"(file format {FORMAT_VERSION}) reads {fmt_major}.x files up to "
            f"{fmt_major}.{fmt_minor}.x (a newer file needs a newer PVA)"
        )

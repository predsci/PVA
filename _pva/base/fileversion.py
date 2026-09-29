"""File-format versioning shared by sessions (``.pyv``) and templates
(``.pyvt``).

Both file formats stamp the **application version**
(:data:`_pva.__version__`, re-exported here as :data:`APP_VERSION`) as a
plain ``major.minor.patch`` string, compared on **major.minor**: a file
written by any 0.0.y build loads in any other 0.0.z build, and a format
change bumps the app's minor version.  Pre-release, there is no
migration machinery, ever -- a file whose major.minor does not match is
refused outright with a clear message naming both versions, never
migrated; an older, integer-versioned file (the pre-app-version format) is refused with
its own dedicated message.  :func:`check_file_version` is the single
gate ``base/session.py`` and ``base/templates.py`` both call on load.
"""

from __future__ import annotations

import re

from .. import __version__ as APP_VERSION
from .errors import SessionError

__all__ = ["APP_VERSION", "parse_version", "check_file_version", "compatible"]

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
        raise ValueError(f"not a version string like '0.1.0': {text!r}")
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def compatible(version: str) -> bool:
    """True if ``version``'s ``(major, minor)`` matches
    :data:`APP_VERSION`'s -- for tests/tools; :func:`check_file_version`
    is the loader-facing gate."""
    try:
        major, minor, _ = parse_version(version)
    except ValueError:
        return False
    app_major, app_minor, _ = parse_version(APP_VERSION)
    return (major, minor) == (app_major, app_minor)


def check_file_version(version: object, source: str, kind: str) -> None:
    """Refuse ``version`` unless its ``(major, minor)`` matches
    :data:`APP_VERSION`'s (SCHEMA, "Session file": the app-version rule).

    Parameters
    ----------
    version : object
        The saved ``version`` field exactly as read from the document --
        must be a ``str`` (an integer or any other non-string value is
        an older, integer-versioned file format and is refused with a dedicated
        message; there is no migration machinery, ever).
    source : str
        The file path (or other description) named in the error.
    kind : str
        What kind of file this is (``"session file"`` / ``"template"``),
        named in the error.

    Raises
    ------
    SessionError
        If ``version`` is not a ``str``, is not a parsable
        ``major.minor.patch`` string, or its ``(major, minor)`` differs
        from the application's.
    """
    if (
        isinstance(version, bool)
        or not isinstance(version, str)
        or _VERSION_RE.match(version) is None
    ):
        raise SessionError(
            f"{kind} {source}: 'version' must be a version string like "
            f"{APP_VERSION!r}; got {version!r} -- integer-versioned files (the "
            "older format) are not readable (no migrations pre-release)"
        )
    major, minor, _ = parse_version(version)
    app_major, app_minor, _ = parse_version(APP_VERSION)
    if (major, minor) != (app_major, app_minor):
        raise SessionError(
            f"{kind} {source} is version {version}; this application "
            f"({APP_VERSION}) reads {app_major}.{app_minor}.x files only "
            "(no migrations pre-release -- rebuild and save again)"
        )

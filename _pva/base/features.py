"""Feature switches: hidden, opt-in parts of the application.

A gated feature (today only ``"sonification"``) keeps its node classes
registered and loadable from sessions, but its user-facing surfaces --
the Nodes menu entries, the acceptor menu rows, the Audio pane -- are
built only when the feature is enabled.  Pure and Qt-free.

When the feature's environment variable is set to a non-empty value it
decides alone: ``PVA_SONIFICATION`` set to ``1``, ``true``, ``on`` or
``yes`` (case-insensitive) turns the feature on, and any other value
(``0``, say) turns it off, ignoring the flag and the saved file.  When
it is unset (or empty), a feature is enabled when either of these holds,
checked in this order:

1. its command-line flag (``--sonification``) is in ``sys.argv``;
2. ``<PVA_HOME>/user-settings/features.yaml`` maps its name to true.

The answer is read on the first :func:`feature_enabled` call for a
name and cached for the process, so the surfaces built at startup and
the code that later asks agree; :func:`set_sonification` flips the
switch live (it persists the change and clears the cache), and
:func:`reset_feature_cache` clears it on its own.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml

from ..utils.typing import PathLike
from .paths import config_dir

__all__ = [
    "FEATURES_FILENAME",
    "SONIFICATION",
    "SONIFICATION_ENV",
    "SONIFICATION_FLAG",
    "features_path",
    "load_features",
    "save_feature",
    "feature_enabled",
    "env_override",
    "feature_forced",
    "forced_reason",
    "set_sonification",
    "sonification_enabled",
    "reset_feature_cache",
]

#: The features filename, under the PVA home's ``user-settings``.
FEATURES_FILENAME = "features.yaml"

#: The sonification feature's name.
SONIFICATION = "sonification"

#: Environment variable that turns sonification on for one process.
SONIFICATION_ENV = "PVA_SONIFICATION"

#: Command-line flag that turns sonification on for one process.
SONIFICATION_FLAG = "--sonification"

_TRUTHY = frozenset({"1", "true", "on", "yes"})

#: Feature name -> (environment variable, command-line flag).
_SWITCHES: dict[str, tuple[str, str]] = {
    SONIFICATION: (SONIFICATION_ENV, SONIFICATION_FLAG),
}

_CACHE: dict[str, bool] = {}


def features_path() -> Path:
    """Where the persisted switches live -- ``<PVA_HOME>/user-settings/features.yaml``,
    resolved fresh on every call so a test's ``PVA_HOME`` override takes
    effect."""
    return config_dir() / FEATURES_FILENAME


def load_features(path: PathLike | None = None) -> dict[str, bool]:
    """The persisted switches as ``{name: bool}``.

    Tolerant: a missing file, invalid YAML or a non-mapping top level
    returns ``{}``; entries whose value is not a bool are dropped.

    Parameters
    ----------
    path : path-like, optional
        Override :func:`features_path` (used by tests).
    """
    target = Path(path).expanduser() if path is not None else features_path()
    if not target.exists():
        return {}
    try:
        data = yaml.safe_load(target.read_text(encoding="utf-8"))
    except (yaml.YAMLError, OSError, UnicodeDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        str(name): value for name, value in data.items() if isinstance(value, bool)
    }


def save_feature(name: str, on: bool, path: PathLike | None = None) -> Path:
    """Persist one switch, keeping the file's other entries.

    The file is replaced atomically and its parent directory created.

    Returns
    -------
    pathlib.Path
        The file written.
    """
    target = Path(path).expanduser() if path is not None else features_path()
    doc = load_features(target)
    doc[name] = bool(on)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(yaml.safe_dump(doc, sort_keys=True), encoding="utf-8")
    os.replace(tmp, target)
    return target


def env_override(name: str) -> bool | None:
    """The environment variable's decision for feature ``name``.

    Returns
    -------
    bool or None
        True for a truthy value (``1``, ``true``, ``on``, ``yes``,
        case-insensitive), False for any other non-empty value, and
        None when the variable is unset, empty or the feature has none.
        Not cached.
    """
    env_name, _ = _SWITCHES.get(name, (None, None))
    value = os.environ.get(env_name, "").strip().lower() if env_name else ""
    if not value:
        return None
    return value in _TRUTHY


def feature_forced(name: str) -> bool:
    """Whether the environment variable is truthy or the command-line
    flag is present for feature ``name``.  This does not say whether
    the feature is on (a non-truthy variable overrides the flag; see
    :func:`env_override`) and the persisted file is not consulted.  Not
    cached."""
    env_name, flag = _SWITCHES.get(name, (None, None))
    if env_name is None:
        return False
    return env_override(name) is True or flag in sys.argv


def _resolve(name: str) -> bool:
    override = env_override(name)
    if override is not None:
        return override
    return feature_forced(name) or load_features().get(name, False)


def feature_enabled(name: str | None) -> bool:
    """Whether feature ``name`` is on.  ``None`` (an ungated item) is
    always True.  Resolved once per name, then cached for the process."""
    if name is None:
        return True
    cached = _CACHE.get(name)
    if cached is None:
        cached = _CACHE[name] = _resolve(name)
    return cached


def sonification_enabled() -> bool:
    """Whether the sonification feature is on."""
    return feature_enabled(SONIFICATION)


def forced_reason(name: str) -> str | None:
    """What holds feature ``name`` for this launch, if anything.

    Returns
    -------
    str or None
        ``"PVA_SONIFICATION=<value>"`` when the environment variable
        decides, ``"--sonification"`` when the command-line flag holds
        the feature on, and None when only the persisted file (or
        nothing) decides.  Not cached.
    """
    env_name, flag = _SWITCHES.get(name, (None, None))
    if env_name is None:
        return None
    if env_override(name) is not None:
        return f"{env_name}={os.environ.get(env_name, '').strip()}"
    if flag in sys.argv:
        return flag
    return None


def set_sonification(on: bool) -> Path:
    """Persist the sonification switch and drop the cached answer, so
    :func:`sonification_enabled` reflects the change in this process.

    Returns
    -------
    pathlib.Path
        The file written.
    """
    path = save_feature(SONIFICATION, on)
    reset_feature_cache()
    return path


def reset_feature_cache() -> None:
    """Forget every resolved switch so the next call re-reads the
    environment, ``sys.argv`` and the file."""
    _CACHE.clear()

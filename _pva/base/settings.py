"""Global settings: a flat, rc-style mapping of defaults and policies.

SCHEMA § Global settings.  Keys are namespaced strings; the mapping is
edited through the Settings window (File > Settings…, not a node) and
persisted in the user's configuration file, never in the session file.

Two kinds of keys, with different lifetimes:

1. **creation defaults** (:data:`Settings.CREATION_KEYS`) -- consulted
   once, when a node or routine is created, to seed its parameter values;
   changing the setting never retroactively edits existing nodes.
2. **live policies** (:data:`Settings.LIVE_KEYS`) -- consulted at
   evaluation / validation / playback / display time.

Settings tune defaults and performance but never define results: any
value that determines a payload is copied into node parameters at
creation, so reproducibility (Rule 7) is independent of the settings on
the reloading machine.

:data:`SETTING_SPECS` gives every key a label, doc string, editor kind
(:class:`SettingKind` -- this module's own enum, kept separate from
:class:`~_pva.base.params.ParamKind` even where the two vocabularies
overlap and, for COLOR/COLORMAP, share a validator), and the
bounds/choices :meth:`Settings.set` / :meth:`Settings.load` enforce
(:func:`_check_bounds`, a :class:`~_pva.base.errors.ValidationError`);
the Settings window (``views/settings.py``) builds its typed editors
straight from this table, one tab per :data:`NAMESPACE_LABELS` entry.
:func:`load_user_settings` is the application's one production caller
of :meth:`Settings.load`, run once at startup.
"""

from __future__ import annotations

from collections.abc import ItemsView, Iterator, KeysView
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from typing import Any

import yaml

from ..utils.typing import PathLike, PlainData
from .colormaps import is_colormap
from .errors import PvaError, ValidationError
from .params import normalize_color
from .paths import config_dir

__all__ = [
    "Settings",
    "get_settings",
    "SettingKind",
    "SettingSpec",
    "NAMESPACE_LABELS",
    "SETTING_SPECS",
    "check_setting_bounds",
    "check_value_type",
    "load_user_settings",
]


# ---------------------------------------------------------------------------
# Per-key spec table (Settings window editor metadata)
# ---------------------------------------------------------------------------


class SettingKind(Enum):
    """One settings key's editor kind.

    A small, deliberately separate enum from
    :class:`~_pva.base.params.ParamKind` -- kept here rather than
    imported from params so a settings key's editor kind and a
    parameter's kind stay two distinct vocabularies, even where they
    happen to overlap and (for COLOR/COLORMAP) share a validator.
    """

    INT = auto()
    FLOAT = auto()
    STR = auto()
    CHOICE = auto()
    BOOL = auto()
    #: A folder path stored as a plain ``str`` (blank = "use the
    #: default location"): validated exactly like STR, but the Settings
    #: window pairs its line edit with a Browse… button opening the
    #: system folder picker.
    DIRECTORY = auto()
    #: A matplotlib colormap name -- validated against
    #: :func:`~_pva.base.colormaps.is_colormap` (or its legacy ``_r``
    #: twin); the Settings window renders it with the same
    #: ``QColormapComboBox`` picker as a :class:`~_pva.base.params.
    #: Parameter`'s COLORMAP kind -- replaces the former ``CHOICE`` +
    #: ``choice_groups`` grouped picker.
    COLORMAP = auto()
    #: A color string -- validated (and normalized) by
    #: :func:`~_pva.base.params.normalize_color`, the same rule a
    #: :class:`~_pva.base.params.Parameter`'s COLOR kind enforces; the
    #: Settings window renders it as a swatch button opening a color
    #: picker (no key in :data:`SETTING_SPECS` uses it yet -- the
    #: Plotter page's curated pyvista-theme fields
    #: (:mod:`~_pva.base.plotter_theme`) are its first consumer).
    COLOR = auto()


@dataclass(frozen=True, slots=True)
class SettingSpec:
    """One settings key's editor metadata: label, docs, kind, and the
    bounds/choices :func:`_check_bounds` enforces.

    Parameters
    ----------
    key : str
        The dotted settings key (a :data:`Settings.DEFAULTS` key).
    label : str
        Short, human-readable field label (the Settings window's row
        label).
    doc : str
        A one-line description (the row's tooltip).
    kind : SettingKind
        The editor kind :func:`~_pva.views.settings.make_setting_editor`
        dispatches on.
    minimum, maximum, step : float, optional
        Numeric bounds / spin-box increment (INT/FLOAT only); ``None``
        leaves that bound unset.
    choices : tuple of str, optional
        The legal values (CHOICE only).
    unit : str, optional
        A display suffix (e.g. ``"R_sun"``, ``"km/s"``); ``None`` for no
        unit.  Unit names match the codebase's own vocabulary
        (``base.nodes.materializers._AXIS_UNITS``).
    decimals : int, optional
        Spin-box decimal places (FLOAT only); ``None`` defers to the
        view layer's own default.
    """

    key: str
    label: str
    doc: str
    kind: SettingKind
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    choices: tuple[str, ...] | None = None
    unit: str | None = None
    decimals: int | None = None

    @property
    def namespace(self) -> str:
        """The key's namespace -- its ``.``-prefix (e.g. ``"cache"``
        for ``"cache.threshold"``)."""
        return self.key.split(".", 1)[0]


#: Namespace -> Settings-window tab label, in tab order.
NAMESPACE_LABELS: dict[str, str] = {
    "cache": "Cache",
    "align": "Alignment",
    "units": "Units",
    "render": "Render",
    "picking": "Picking",
    "tracer": "Tracer",
    "editing": "Editing",
    "evaluation": "Evaluation",
    "data": "Data",
    "capture": "Capture",
}

#: Every settings key's :class:`SettingSpec`, covering
#: :data:`Settings.DEFAULTS` exactly (asserted below).
SETTING_SPECS: dict[str, SettingSpec] = {
    "cache.threshold": SettingSpec(
        "cache.threshold",
        "Auto-cache threshold",
        "Evaluation-time duration that triggers auto caching.",
        SettingKind.FLOAT,
        minimum=0.0,
        step=0.05,
        unit="s",
    ),
    "align.rtol": SettingSpec(
        "align.rtol",
        "Alignment tolerance",
        "Relative tolerance for scale-alignment comparisons, floored at that fraction of one grid spacing.",
        SettingKind.FLOAT,
        minimum=0.0,
        step=1e-6,
        decimals=8,
    ),
    "units.length": SettingSpec(
        "units.length",
        "Length unit",
        "Preferred display length unit.",
        SettingKind.CHOICE,
        choices=("R_sun", "AU", "km"),
    ),
    "units.angle": SettingSpec(
        "units.angle",
        "Angle unit",
        "Preferred display angle unit.",
        SettingKind.CHOICE,
        choices=("deg", "rad"),
    ),
    "render.colormap": SettingSpec(
        "render.colormap",
        "Colormap",
        "Default colormap seeded into new Plot nodes.",
        SettingKind.COLORMAP,
    ),
    "render.opacity": SettingSpec(
        "render.opacity",
        "Opacity",
        "Default opacity seeded into new Plot nodes.",
        SettingKind.FLOAT,
        minimum=0.0,
        maximum=1.0,
        step=0.05,
    ),
    "render.dim_stale": SettingSpec(
        "render.dim_stale",
        "Dim stale meshes",
        "Lower a Plot's viewport opacity while it awaits re-evaluation.",
        SettingKind.BOOL,
    ),
    "picking.picker": SettingSpec(
        "picking.picker",
        "Picker",
        "Picker used by the ⌖ one-shot parameter pick.",
        SettingKind.CHOICE,
        choices=("point", "cell", "hardware"),
    ),
    "picking.tolerance": SettingSpec(
        "picking.tolerance",
        "Tolerance",
        "Pick tolerance as a fraction of the window diagonal (⌖ pick).",
        SettingKind.FLOAT,
        minimum=0.0,
        maximum=1.0,
        step=0.005,
        decimals=3,
    ),
    "tracer.n": SettingSpec(
        "tracer.n",
        "Launch points",
        "Default launch-point count seeded into new trace nodes.",
        SettingKind.INT,
        minimum=1,
        maximum=100000,
    ),
    "tracer.r": SettingSpec(
        "tracer.r",
        "Launch radius",
        "Default launch radius seeded into new trace nodes.",
        SettingKind.FLOAT,
        minimum=1.0,
        unit="R_sun",
    ),
    "tracer.buffer_size": SettingSpec(
        "tracer.buffer_size",
        "Buffer size",
        "Default trace buffer size seeded into new trace nodes.",
        SettingKind.INT,
        minimum=10,
        step=100,
    ),
    "tracer.timeout": SettingSpec(
        "tracer.timeout",
        "Subprocess timeout",
        "Seconds to wait for the mapfl tracing subprocess to answer before "
        "a trace fails; read live, applies to the next trace.",
        SettingKind.FLOAT,
        minimum=1.0,
        step=5.0,
        unit="s",
        decimals=0,
    ),
    "data.directory": SettingSpec(
        "data.directory",
        "Data folder",
        "Where a Reader node's psi-data-utils source saves fetched sample "
        "files; blank uses psi-data-utils' own cache.",
        SettingKind.DIRECTORY,
    ),
    "data.export_directory": SettingSpec(
        "data.export_directory",
        "Exports folder",
        "Where an Exporter's 'cache' destination writes files; blank "
        "uses the PVA home's cache/exports folder.",
        SettingKind.DIRECTORY,
    ),
    "capture.directory": SettingSpec(
        "capture.directory",
        "Screenshots folder",
        "Where Screenshot saves screenshots; blank uses the PVA "
        "home's screenshots folder.",
        SettingKind.DIRECTORY,
    ),
    "capture.scale": SettingSpec(
        "capture.scale",
        "Scale",
        "Screenshot resolution multiplier over the on-screen viewport size.",
        SettingKind.INT,
        minimum=1,
        maximum=4,
    ),
    "capture.transparent": SettingSpec(
        "capture.transparent",
        "Transparent background",
        "Save the screenshot with a transparent background.",
        SettingKind.CHOICE,
        choices=("no", "yes"),
    ),
    "capture.ffmpeg": SettingSpec(
        "capture.ffmpeg",
        "ffmpeg path",
        "Path to the ffmpeg executable used to assemble animations; blank "
        "uses the ffmpeg shipped inside the app, else imageio-ffmpeg's, "
        "else the one on PATH.",
        SettingKind.STR,
    ),
    "capture.jobs": SettingSpec(
        "capture.jobs",
        "Animation render workers",
        "Worker processes used to render animation frames; 0 uses half "
        "the machine's CPU count. The count is always capped by "
        "available memory measured on the first frame.",
        SettingKind.INT,
        minimum=0,
        maximum=64,
    ),
    "editing.undo_depth": SettingSpec(
        "editing.undo_depth",
        "Undo history depth",
        "Maximum number of undo/redo steps kept per session.",
        SettingKind.INT,
        minimum=1,
        maximum=1000,
    ),
    "editing.confirm_reload": SettingSpec(
        "editing.confirm_reload",
        "Confirm before reloading a session",
        "Ask to save or discard unsaved changes before Reload Session "
        "re-reads the file; off reloads immediately.",
        SettingKind.BOOL,
    ),
    "evaluation.slow_warning": SettingSpec(
        "evaluation.slow_warning",
        "Slow computation warning",
        "Seconds a single node computation may run before the terminal "
        "logs a warning naming it; 0 disables.",
        SettingKind.FLOAT,
        minimum=0.0,
        step=1.0,
        unit="s",
        decimals=0,
    ),
}


def _check_bounds(spec: SettingSpec, value: PlainData) -> None:
    """Enforce ``spec``'s bounds/choices on an already type-checked
    value -- the single validator :meth:`Settings.set` / :meth:`Settings.
    load` share.

    Raises
    ------
    ValidationError
        On a value outside ``spec.choices`` (CHOICE), or a number
        outside ``[spec.minimum, spec.maximum]`` (INT/FLOAT).
    """
    if spec.kind is SettingKind.BOOL:
        return
    if spec.kind is SettingKind.COLOR:
        try:
            normalize_color(str(value))
        except ValidationError as exc:
            raise ValidationError(
                f"settings key {spec.key!r}: {value!r} is not a color"
            ) from exc
        return
    if spec.kind is SettingKind.CHOICE:
        choices = spec.choices or ()
        if choices and value not in choices:
            raise ValidationError(
                f"settings key {spec.key!r}: {value!r} is not one of {choices}"
            )
        return
    if spec.kind is SettingKind.COLORMAP:
        is_reversed_twin = value.endswith("_r") and is_colormap(value[:-2])
        if not (is_colormap(value) or is_reversed_twin):
            raise ValidationError(
                f"settings key {spec.key!r}: {value!r} is not a known colormap"
            )
        return
    if spec.minimum is not None and value < spec.minimum:
        raise ValidationError(
            f"settings key {spec.key!r}: {value!r} is below the minimum "
            f"({spec.minimum!r})"
        )
    if spec.maximum is not None and value > spec.maximum:
        raise ValidationError(
            f"settings key {spec.key!r}: {value!r} is above the maximum "
            f"({spec.maximum!r})"
        )


def check_setting_bounds(spec: SettingSpec, value: PlainData) -> None:
    """Public wrapper around :func:`_check_bounds`, for a validator
    outside this module that builds its own :class:`SettingSpec`\\ s
    against values that are not a :data:`SETTING_SPECS` key (the
    Plotter page's :func:`~_pva.base.plotter_theme.
    validate_plotter_value`) -- so the bounds/choices rule has exactly
    one implementation.

    Raises
    ------
    ValidationError
        See :func:`_check_bounds`.
    """
    _check_bounds(spec, value)


def check_value_type(key: str, value: PlainData, default: PlainData) -> None:
    """Reject a value whose type doesn't match ``default``'s: a bad
    type must fail immediately, at write/load time -- not accepted
    silently and surfaced later, deep inside an evaluation pass, as a
    bare ``ValueError`` / ``TypeError``.  An ``int`` widens to a
    ``float`` default; no other mismatch is tolerated (``bool`` never
    widens, even though it is an ``int`` subclass).

    The public rule :meth:`Settings._check_value_type` wraps for its
    own ``DEFAULTS``-keyed lookup, and a validator outside this module
    that checks a value against its own known-good default (the
    Plotter page's :func:`~_pva.base.plotter_theme.
    validate_plotter_value`, against :func:`~_pva.base.plotter_theme.
    plotter_default`) calls directly -- one implementation either way.

    Raises
    ------
    PvaError
        On a type mismatch.
    """
    expected = type(default)
    if type(value) is expected:
        return
    if expected is float and isinstance(value, int) and not isinstance(value, bool):
        return
    raise PvaError(
        f"settings key {key!r} expects {expected.__name__}; got "
        f"{value!r} ({type(value).__name__})"
    )


class Settings:
    """A flat mapping with namespaced string keys and fixed key set.

    Parameters
    ----------
    path : path-like, optional
        The user-config file backing :meth:`load` / :meth:`save`;
        with no explicit path, :attr:`path` resolves lazily (on every
        access) to ``config_dir()/"settings.yaml"`` -- so a
        ``PVA_HOME`` override set after construction still takes
        effect.

    Notes
    -----
    The legal keys are exactly ``DEFAULTS``' keys; :meth:`get` /
    :meth:`set` raise :class:`KeyError` on anything else.  Values are
    restricted to the plain-data subset so the file stays portable and
    hand-editable.
    """

    #: Every legal key with its default value.
    DEFAULTS: dict[str, PlainData] = {
        # live policies
        "cache.threshold": 0.1,  # seconds; auto-cache timing trigger
        "align.rtol": 1e-5,  # scale-alignment tolerance
        "units.length": "R_sun",  # preferred display units
        "units.angle": "deg",
        "picking.picker": "point",  # ⌖ one-shot pick picker
        "picking.tolerance": 0.025,  # ⌖ one-shot pick tolerance
        # creation defaults (seeded into new nodes' parameter dicts)
        "render.colormap": "viridis",
        "render.opacity": 1.0,
        # live (not creation): stale-mesh dimming toggle, kept beside
        # its render.* siblings for readability.
        "render.dim_stale": False,
        "tracer.n": 100,  # launch-point count
        "tracer.r": 1.05,  # launch radius, R_sun
        "tracer.buffer_size": 2000,
        # live (not creation): the TracerMP pipe-wait timeout, read per
        # trace; kept beside its tracer.* siblings for readability.
        "tracer.timeout": 60.0,  # s
        "data.directory": "",  # blank -> psi-data-utils' own pooch cache
        "data.export_directory": "",  # blank -> <PVA_HOME>/cache/exports
        "capture.directory": "",  # blank -> <PVA_HOME>/screenshots
        "capture.scale": 1,
        "capture.transparent": "no",
        "capture.ffmpeg": "",  # blank -> the app's own ffmpeg, else imageio-ffmpeg, else PATH
        "capture.jobs": 0,  # 0 -> half the machine's CPU count
        "editing.undo_depth": 100,  # HistoryController's per-stack limit
        "editing.confirm_reload": True,
        # live: seconds a single node computation may run before the
        # terminal logs a warning naming it; 0 disables.
        "evaluation.slow_warning": 3.0,  # s
    }

    #: Creation defaults: consulted once, at node/routine creation, to
    #: seed parameter values; never retroactive.
    CREATION_KEYS: frozenset[str] = frozenset(
        {
            "render.colormap",
            "render.opacity",
            "tracer.n",
            "tracer.r",
            "tracer.buffer_size",
        }
    )

    #: Live policies: consulted at evaluation / validation / display time.
    LIVE_KEYS: frozenset[str] = frozenset(
        {
            "cache.threshold",
            "align.rtol",
            "units.length",
            "units.angle",
            "render.dim_stale",
            "picking.picker",
            "picking.tolerance",
            "data.directory",
            "data.export_directory",
            "capture.directory",
            "capture.scale",
            "capture.transparent",
            "capture.ffmpeg",
            "capture.jobs",
            "tracer.timeout",
            "editing.undo_depth",
            "editing.confirm_reload",
            "evaluation.slow_warning",
        }
    )

    __slots__ = ("_path", "_values")

    def __init__(self, path: PathLike | None = None) -> None:
        self._path = Path(path) if path is not None else None
        self._values: dict[str, PlainData] = dict(self.DEFAULTS)

    # -- mapping surface ---------------------------------------------------

    def get(self, key: str) -> Any:
        """Return the current value of ``key``.

        Raises
        ------
        KeyError
            If ``key`` is not a known settings key.
        """
        self._check_key(key)
        return self._values[key]

    def spec(self, key: str) -> SettingSpec:
        """The :class:`SettingSpec` for ``key``.

        Raises
        ------
        KeyError
            If ``key`` is not a known settings key.
        """
        self._check_key(key)
        return SETTING_SPECS[key]

    def set(self, key: str, value: PlainData) -> None:
        """Set ``key`` to ``value``.

        Raises
        ------
        KeyError
            If ``key`` is not a known settings key.
        PvaError
            If ``value``'s type does not match ``DEFAULTS[key]``'s,
            or ``value`` falls outside its
            :class:`SettingSpec` bounds/choices (:class:`ValidationError`).
        """
        self.validate(key, value)
        self._values[key] = value

    def validate(self, key: str, value: PlainData) -> None:
        """Check ``key``/``value`` exactly as :meth:`set` would,
        without mutating -- the Settings window's buffered pending
        model (``views/settings.py``'s :func:`~_pva.views.settings.
        validate_setting`) uses this to check a staged edit before it
        is ever committed.

        Raises
        ------
        KeyError
            If ``key`` is not a known settings key.
        PvaError
            If ``value``'s type does not match ``DEFAULTS[key]``'s,
            or ``value`` falls outside its
            :class:`SettingSpec` bounds/choices (:class:`ValidationError`).
        """
        self._check_key(key)
        self._check_value_type(key, value)
        _check_bounds(SETTING_SPECS[key], value)

    def reset(self, key: str | None = None) -> None:
        """Restore ``key`` (or, with no argument, every key) to its
        default.

        The Settings window's Restore Defaults button (production API).
        """
        if key is None:
            self._values = dict(self.DEFAULTS)
        else:
            self._check_key(key)
            self._values[key] = self.DEFAULTS[key]

    def _check_key(self, key: str) -> None:
        if key not in self.DEFAULTS:
            raise KeyError(f"unknown settings key {key!r}")

    def _check_value_type(self, key: str, value: PlainData) -> None:
        """:func:`check_value_type` against this key's ``DEFAULTS``
        entry -- see that function for the rule and the
        :class:`PvaError` it raises."""
        check_value_type(key, value, self.DEFAULTS[key])

    def __getitem__(self, key: str) -> Any:
        return self.get(key)

    def __setitem__(self, key: str, value: PlainData) -> None:
        self.set(key, value)

    def __contains__(self, key: object) -> bool:
        return key in self._values

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def keys(self) -> KeysView[str]:
        return self._values.keys()

    def items(self) -> ItemsView[str, PlainData]:
        return self._values.items()

    # -- persistence -------------------------------------------------------

    @property
    def path(self) -> Path:
        """The user-config file backing :meth:`load` / :meth:`save`.

        Resolved lazily to ``config_dir()/"settings.yaml"`` when no
        explicit path was given at construction -- never cached, so it
        tracks a ``PVA_HOME`` change made after the instance exists."""
        if self._path is None:
            return config_dir() / "settings.yaml"
        return self._path.expanduser()

    def load(self, path: PathLike | None = None) -> Settings:
        """Load values from the user-config YAML file.

        A missing file is not an error (defaults stand); unknown keys in
        the file are ignored, so configs survive across versions.

        Parameters
        ----------
        path : path-like, optional
            Override the instance's config path (used by tests).

        Returns
        -------
        Settings
            ``self``, for chaining.

        Raises
        ------
        PvaError
            If the file exists but does not hold a flat mapping, a
            known key's value has the wrong type, or a value
            falls outside its :class:`SettingSpec` bounds/choices
            (:class:`ValidationError`).
        """
        target = Path(path).expanduser() if path is not None else self.path
        if not target.exists():
            return self
        data = yaml.safe_load(target.read_text(encoding="utf-8"))
        if data is None:
            return self
        if not isinstance(data, dict):
            raise PvaError(f"settings file {target} does not hold a mapping")
        for key, value in data.items():
            if key in self.DEFAULTS:
                self._check_value_type(key, value)
                _check_bounds(SETTING_SPECS[key], value)
                self._values[key] = value
        return self

    def save(self, path: PathLike | None = None) -> Path:
        """Write the full current mapping to the user-config YAML file.

        Parameters
        ----------
        path : path-like, optional
            Override the instance's config path (used by tests -- never
            write to the real user config in tests).

        Returns
        -------
        pathlib.Path
            The file written.
        """
        target = Path(path).expanduser() if path is not None else self.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            yaml.safe_dump(self._values, sort_keys=True), encoding="utf-8"
        )
        return target


#: Import-time invariant: every key is exactly one of
#: creation-default or live-policy, and every key is covered.
assert Settings.DEFAULTS.keys() == Settings.CREATION_KEYS | Settings.LIVE_KEYS, (
    "Settings: CREATION_KEYS | LIVE_KEYS must cover exactly DEFAULTS' keys"
)
assert not (Settings.CREATION_KEYS & Settings.LIVE_KEYS), (
    "Settings: CREATION_KEYS and LIVE_KEYS must be disjoint"
)

#: Import-time invariants for the Settings-window spec table: every key
#: is specced, every namespace is labeled, and every default itself
#: satisfies its own spec's bounds/choices.
assert SETTING_SPECS.keys() == Settings.DEFAULTS.keys(), (
    "SETTING_SPECS must cover exactly Settings.DEFAULTS' keys"
)
assert {spec.namespace for spec in SETTING_SPECS.values()} == set(NAMESPACE_LABELS), (
    "NAMESPACE_LABELS must cover exactly every SETTING_SPECS namespace"
)
for _key, _spec in SETTING_SPECS.items():
    # A COLORMAP spec's legal values require building the colormap
    # catalog (the sunpy import, ``colormap_names``'s own cost) --
    # skipped here so merely importing this module never pays that
    # cost; Settings.set / Settings.load validate it at their own,
    # later call time.
    if _spec.kind is not SettingKind.COLORMAP:
        _check_bounds(_spec, Settings.DEFAULTS[_key])
del _key, _spec


class _SettingsSingleton:
    """Holds the process-wide :class:`Settings` instance.

    A class attribute rather than a module global + ``global``
    statement (PLW0603) -- :func:`get_settings` mutates
    :attr:`instance` directly; tests reset it the same way for
    isolation (``settings_mod._SettingsSingleton.instance = None``).
    """

    instance: Settings | None = None


def get_settings() -> Settings:
    """Return the process-wide :class:`Settings` singleton.

    Created with defaults on first access; the application calls
    :func:`load_user_settings` explicitly at startup.  Tests should
    construct their own :class:`Settings` with a temporary path instead
    of mutating the singleton.
    """
    if _SettingsSingleton.instance is None:
        _SettingsSingleton.instance = Settings()
    return _SettingsSingleton.instance


def load_user_settings() -> tuple[Settings, str | None]:
    """Load the process-wide :class:`Settings` singleton from the PVA
    home settings file at startup.

    The application's one production caller of :meth:`Settings.load`;
    never raises -- a missing file is silently a no-op (defaults
    stand), and a file that is unreadable, not valid YAML, holds a
    wrong-typed value, or holds an out-of-bounds value all reset the
    singleton to defaults and report why, instead of taking the app
    down (the same tolerance :func:`~_pva.base.recents.load_recents`
    already applies to ``recent.yaml``).

    Returns
    -------
    (Settings, str or None)
        The loaded (or defaulted) singleton, and ``None`` on success or
        a short problem message (for the terminal) when the file could
        not be applied.
    """
    settings = get_settings()
    try:
        settings.load()
    except (PvaError, yaml.YAMLError, OSError, UnicodeDecodeError) as exc:
        settings.reset()
        return settings, f"settings.yaml: {exc}; using defaults"
    return settings, None

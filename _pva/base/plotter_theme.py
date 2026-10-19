"""The Plotter page's model: a curated, user-editable subset of the
pyvista theme pyvisual loads into ``pv.global_theme`` (SCHEMA § Global
settings, Plotter).

pyvisual ships a pyvista theme (``pyvisual/_assets/pyvisual_theme.json``)
and loads it into ``pv.global_theme`` as a side effect of ``import
pyvisual``; every :class:`~_pva.views.viewport.QtPlot3d` starts from a
copy of that global theme.  :data:`PLOTTER_SPECS` names the curated
fields (one :class:`~_pva.base.settings.SettingSpec` per field, reused
verbatim so the Plotter page needs no private kind vocabulary), keyed
by the field's dotted pyvista theme path (``"font.size"``,
``"axes.x_color"``, ``"background"``); :data:`PLOTTER_TABS` /
:data:`PLOTTER_TAB_OF` group them into the Plotter page's tabs.

This module is the one place that reads and writes ``pv.global_theme``
app-side: :func:`set_plotter_value` writes it directly (so every
plotter constructed afterward inherits the edit); ``pyvista`` is
imported lazily, inside each function, so importing this module alone
never pulls it in and ``base/`` stays importable pre-splash.
:func:`plotter_default` returns pyvisual's *shipped* value for a
curated key, captured once (:func:`_capture_defaults`) from
``pv.global_theme`` before any override this module applies could have
touched it -- so a repeated edit-then-save cycle can never mistake an
already-overridden live value for the shipped default.

Persistence (``PVA_HOME/user-settings/plotter.toml``, :func:`save_plotter_theme` /
:func:`load_plotter_theme``) is overrides-only: only keys whose value
differs from :func:`plotter_default` are written, under one
``[theme]`` table with each dotted key quoted (a bare ``font.size``
would parse as TOML's own nested-table dotted-key syntax, not a
literal key containing a dot); a missing file means "every curated
field is pyvisual's default".

The Qt-embedded viewport's own use of these values --
:func:`~_pva.views.viewport.apply_plotter_theme` (copying them onto a
live plotter and re-applying the parts that need it) -- lives in
``views/viewport.py``, not here: this module only exposes the values,
never touches Qt or a live plotter.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from ..utils.typing import PathLike, PlainData
from .errors import PvaError, ValidationError
from .paths import config_dir
from .settings import SettingKind, SettingSpec, check_setting_bounds, check_value_type

__all__ = [
    "PLOTTER_TABS",
    "PLOTTER_SPECS",
    "PLOTTER_TAB_OF",
    "plotter_theme_path",
    "theme_get",
    "theme_set",
    "plotter_default",
    "plotter_value",
    "validate_plotter_value",
    "set_plotter_value",
    "save_plotter_theme",
    "load_plotter_theme",
    "plotter_default_diff",
    "reset_plotter_defaults",
]


#: Fixed tab order for the Plotter page's inner ``QTabWidget``.
PLOTTER_TABS: tuple[str, ...] = ("Colors", "Text", "Rendering", "Axes", "Colorbar")

#: ``(tab, spec)`` pairs, in tab order -- the single source
#: :data:`PLOTTER_SPECS` and :data:`PLOTTER_TAB_OF` are both derived
#: from, so the two can never desync.
_TAB_SPECS: tuple[tuple[str, SettingSpec], ...] = (
    # -- Colors -----------------------------------------------------------
    (
        "Colors",
        SettingSpec(
            "background",
            "Background",
            "The viewport's background color.",
            SettingKind.COLOR,
        ),
    ),
    (
        "Colors",
        SettingSpec(
            "color",
            "Mesh color",
            "Solid fallback mesh color, applied when a Plot's own Solid "
            "color is blank.",
            SettingKind.COLOR,
        ),
    ),
    (
        "Colors",
        SettingSpec(
            "cmap",
            "Colormap",
            "Default colormap, applied when a Plot's own Colormap is blank.",
            SettingKind.COLORMAP,
        ),
    ),
    (
        "Colors",
        SettingSpec(
            "edge_color",
            "Edge color",
            "Mesh edge color.",
            SettingKind.COLOR,
        ),
    ),
    (
        "Colors",
        SettingSpec(
            "outline_color",
            "Outline color",
            "Bounding-box outline color.",
            SettingKind.COLOR,
        ),
    ),
    (
        "Colors",
        SettingSpec(
            "nan_color",
            "NaN color",
            "Color for masked / NaN values.",
            SettingKind.COLOR,
        ),
    ),
    (
        "Colors",
        SettingSpec(
            "above_range_color",
            "Above-range color",
            "Color for values above the color limits.",
            SettingKind.COLOR,
        ),
    ),
    (
        "Colors",
        SettingSpec(
            "below_range_color",
            "Below-range color",
            "Color for values below the color limits.",
            SettingKind.COLOR,
        ),
    ),
    # -- Text ---------------------------------------------------------------
    (
        "Text",
        SettingSpec(
            "font.family",
            "Font family",
            "Scalar-bar and orientation-axes caption font.",
            SettingKind.CHOICE,
            choices=("arial", "courier", "times"),
        ),
    ),
    (
        "Text",
        SettingSpec(
            "font.size",
            "Text size",
            "General viewport text size.",
            SettingKind.INT,
            minimum=4,
            maximum=72,
        ),
    ),
    (
        "Text",
        SettingSpec(
            "font.title_size",
            "Title size",
            "Scalar-bar title text size.",
            SettingKind.INT,
            minimum=4,
            maximum=72,
        ),
    ),
    (
        "Text",
        SettingSpec(
            "font.label_size",
            "Label size",
            "Scalar-bar label text size.",
            SettingKind.INT,
            minimum=4,
            maximum=72,
        ),
    ),
    (
        "Text",
        SettingSpec(
            "font.color",
            "Text color",
            "Viewport text color.",
            SettingKind.COLOR,
        ),
    ),
    # -- Rendering ------------------------------------------------------------
    (
        "Rendering",
        SettingSpec(
            "line_width",
            "Line width",
            "Default line width.",
            SettingKind.FLOAT,
            minimum=0.0,
            decimals=1,
        ),
    ),
    (
        "Rendering",
        SettingSpec(
            "point_size",
            "Point size",
            "Default point size.",
            SettingKind.FLOAT,
            minimum=0.0,
            decimals=1,
        ),
    ),
    (
        "Rendering",
        SettingSpec("lighting", "Lighting", "Scene lighting.", SettingKind.BOOL),
    ),
    (
        "Rendering",
        SettingSpec(
            "smooth_shading",
            "Smooth shading",
            "Smooth (Phong) shading.",
            SettingKind.BOOL,
        ),
    ),
    (
        "Rendering",
        SettingSpec(
            "anti_aliasing",
            "Anti-aliasing",
            "Anti-aliasing mode.",
            SettingKind.CHOICE,
            choices=("none", "ssaa", "msaa", "fxaa"),
        ),
    ),
    (
        "Rendering",
        SettingSpec(
            "multi_samples",
            "Multi-samples",
            "MSAA/SSAA sample count.",
            SettingKind.INT,
            minimum=0,
            maximum=16,
        ),
    ),
    (
        "Rendering",
        SettingSpec(
            "interpolate_before_map",
            "Interpolate before map",
            "Interpolate scalars before mapping to colors.",
            SettingKind.BOOL,
        ),
    ),
    (
        "Rendering",
        SettingSpec(
            "split_sharp_edges",
            "Split sharp edges",
            "Split sharp mesh edges for crisper shading.",
            SettingKind.BOOL,
        ),
    ),
    (
        "Rendering",
        SettingSpec(
            "sharp_edges_feature_angle",
            "Sharp-edge feature angle",
            "The feature angle (degrees) above which an edge is sharp.",
            SettingKind.FLOAT,
            minimum=0.0,
            maximum=180.0,
        ),
    ),
    (
        "Rendering",
        SettingSpec(
            "volume_mapper",
            "Volume mapper",
            "Volume rendering mapper for dataset(volume) actors.",
            SettingKind.CHOICE,
            choices=("smart", "gpu", "fixed_point", "open_gl"),
        ),
    ),
    # -- Axes -----------------------------------------------------------------
    (
        "Axes",
        SettingSpec(
            "axes.show",
            "Show axes",
            "Theme default for new plotters; a Plotter node's own Show "
            "Axes parameter still wins per plotter.",
            SettingKind.BOOL,
        ),
    ),
    (
        "Axes",
        SettingSpec(
            "axes.box",
            "Axes box",
            "Draw the orientation axes as a box.",
            SettingKind.BOOL,
        ),
    ),
    (
        "Axes",
        SettingSpec(
            "axes.x_color",
            "X axis color",
            "Orientation-axes X color.",
            SettingKind.COLOR,
        ),
    ),
    (
        "Axes",
        SettingSpec(
            "axes.y_color",
            "Y axis color",
            "Orientation-axes Y color.",
            SettingKind.COLOR,
        ),
    ),
    (
        "Axes",
        SettingSpec(
            "axes.z_color",
            "Z axis color",
            "Orientation-axes Z color.",
            SettingKind.COLOR,
        ),
    ),
    # -- Colorbar -------------------------------------------------------------
    (
        "Colorbar",
        SettingSpec(
            "colorbar_orientation",
            "Orientation",
            "Default scalar-bar orientation.",
            SettingKind.CHOICE,
            choices=("horizontal", "vertical"),
        ),
    ),
    (
        "Colorbar",
        SettingSpec(
            "colorbar_horizontal.position_x",
            "Horizontal position X",
            "First horizontal scalar bar's x position (viewport fraction).",
            SettingKind.FLOAT,
            minimum=0.0,
            maximum=1.0,
            decimals=2,
        ),
    ),
    (
        "Colorbar",
        SettingSpec(
            "colorbar_horizontal.position_y",
            "Horizontal position Y",
            "First horizontal scalar bar's y position (viewport fraction).",
            SettingKind.FLOAT,
            minimum=0.0,
            maximum=1.0,
            decimals=2,
        ),
    ),
    (
        "Colorbar",
        SettingSpec(
            "colorbar_horizontal.width",
            "Horizontal width",
            "Horizontal scalar bar width (viewport fraction).",
            SettingKind.FLOAT,
            minimum=0.0,
            maximum=1.0,
            decimals=2,
        ),
    ),
    (
        "Colorbar",
        SettingSpec(
            "colorbar_horizontal.height",
            "Horizontal height",
            "Horizontal scalar bar height (viewport fraction).",
            SettingKind.FLOAT,
            minimum=0.0,
            maximum=1.0,
            decimals=2,
        ),
    ),
    (
        "Colorbar",
        SettingSpec(
            "colorbar_vertical.position_x",
            "Vertical position X",
            "First vertical scalar bar's x position (viewport fraction).",
            SettingKind.FLOAT,
            minimum=0.0,
            maximum=1.0,
            decimals=2,
        ),
    ),
    (
        "Colorbar",
        SettingSpec(
            "colorbar_vertical.position_y",
            "Vertical position Y",
            "First vertical scalar bar's y position (viewport fraction).",
            SettingKind.FLOAT,
            minimum=0.0,
            maximum=1.0,
            decimals=2,
        ),
    ),
    (
        "Colorbar",
        SettingSpec(
            "colorbar_vertical.width",
            "Vertical width",
            "Vertical scalar bar width (viewport fraction).",
            SettingKind.FLOAT,
            minimum=0.0,
            maximum=1.0,
            decimals=2,
        ),
    ),
    (
        "Colorbar",
        SettingSpec(
            "colorbar_vertical.height",
            "Vertical height",
            "Vertical scalar bar height (viewport fraction).",
            SettingKind.FLOAT,
            minimum=0.0,
            maximum=1.0,
            decimals=2,
        ),
    ),
)

#: Note on the Colorbar tab: :meth:`~_pva.views.viewport.QtPlot3d.
#: _adjust_scalar_bars` repositions stacked bars from
#: ``METRICS["scalar_bar_*"]``, so a theme position here acts on the
#: first bar only until that adjust runs -- left as is.

#: Every curated field's :class:`~_pva.base.settings.SettingSpec`, in
#: tab order.
PLOTTER_SPECS: tuple[SettingSpec, ...] = tuple(spec for _tab, spec in _TAB_SPECS)

#: Curated key -> :data:`PLOTTER_TABS` entry.
PLOTTER_TAB_OF: dict[str, str] = {spec.key: tab for tab, spec in _TAB_SPECS}

assert len(PLOTTER_SPECS) == len({spec.key for spec in PLOTTER_SPECS}), (
    "plotter_theme: PLOTTER_SPECS has a duplicate key"
)
assert all(tab in PLOTTER_TABS for tab in PLOTTER_TAB_OF.values()), (
    "plotter_theme: PLOTTER_TAB_OF names an unknown tab"
)

_SPEC_BY_KEY: dict[str, SettingSpec] = {spec.key: spec for spec in PLOTTER_SPECS}


def plotter_theme_path() -> Path:
    """The plotter-theme overrides file's default location, beside
    ``settings.yaml`` / ``style.toml`` (``base/paths.py``'s
    ``config_dir()``) -- resolved fresh on every call, like every
    other PVA-home path."""
    return config_dir() / "plotter.toml"


# ---------------------------------------------------------------------------
# Dotted-path theme accessors
# ---------------------------------------------------------------------------


def _resolve(theme: Any, key: str) -> tuple[Any, str]:
    """``(owner, leaf)`` for a dotted ``key`` on ``theme`` -- ``owner``
    is ``theme`` itself for a top-level field, or the named sub-theme
    (``theme.font``, ``theme.axes``, ...) for a nested one."""
    *path, leaf = key.split(".")
    obj = theme
    for part in path:
        obj = getattr(obj, part)
    return obj, leaf


def theme_get(theme: Any, key: str) -> PlainData:
    """``key``'s value on ``theme`` (any pyvista ``Theme``) -- a color
    field (``pyvista.Color``) reads back as lowercase ``"#rrggbb"``
    (``Color.hex_rgb``); ``anti_aliasing`` reads pyvista's ``None`` as
    ``"none"`` (its CHOICE domain has no ``None``); everything else
    (``cmap``, ints, floats, bools) reads back as pyvista already
    stores it.
    """
    owner, leaf = _resolve(theme, key)
    value = getattr(owner, leaf)
    if key == "anti_aliasing":
        return value if value is not None else "none"
    hex_rgb = getattr(value, "hex_rgb", None)
    return value if hex_rgb is None else hex_rgb


def theme_set(theme: Any, key: str, value: PlainData) -> None:
    """Write ``key = value`` onto ``theme`` (any pyvista ``Theme``) --
    the inverse of :func:`theme_get`.  pyvista's own property setters
    accept a plain hex/name string for a color field (wrapping it in a
    ``Color`` themselves), so no color-specific handling is needed here
    beyond the ``anti_aliasing`` ``"none"`` <-> ``None`` mapping."""
    owner, leaf = _resolve(theme, key)
    if key == "anti_aliasing":
        value = None if value == "none" else value
    setattr(owner, leaf, value)


# ---------------------------------------------------------------------------
# Defaults (pyvisual's shipped values, captured once)
# ---------------------------------------------------------------------------


class _DefaultsCache:
    """Mutable holder for the captured defaults (a plain module-level
    ``None`` would need ``global`` to populate from
    :func:`_capture_defaults`, which ruff's PLW0603 flags; mutating
    this instance's attribute needs no ``global``)."""

    values: dict[str, PlainData] | None = None


_defaults = _DefaultsCache()


def _capture_defaults() -> dict[str, PlainData]:
    """Snapshot pyvisual's shipped theme values into the module cache,
    once -- called by every accessor below before it reads or writes
    ``pv.global_theme``, so a later override can never be mistaken for
    the shipped default."""
    if _defaults.values is None:
        import pyvisual  # noqa: F401 -- side effect: seeds pv.global_theme
        import pyvista as pv

        _defaults.values = {
            spec.key: theme_get(pv.global_theme, spec.key) for spec in PLOTTER_SPECS
        }
    return _defaults.values


def plotter_default(key: str) -> PlainData:
    """``key``'s shipped pyvisual default -- the frozen value every
    override is validated and diffed against, never the live
    (possibly already-overridden) one.

    Raises
    ------
    KeyError
        If ``key`` is not a curated key.
    """
    return _capture_defaults()[key]


def plotter_value(key: str) -> PlainData:
    """``key``'s live value on ``pv.global_theme``.

    Raises
    ------
    KeyError
        If ``key`` is not a curated key.
    """
    _capture_defaults()
    if key not in _SPEC_BY_KEY:
        raise KeyError(key)
    import pyvista as pv

    return theme_get(pv.global_theme, key)


# ---------------------------------------------------------------------------
# Validate / set / save / load / diff / reset
# ---------------------------------------------------------------------------


def validate_plotter_value(key: str, value: PlainData) -> None:
    """Check ``key = value`` without writing.

    A bad type (e.g. a string for an INT/FLOAT/BOOL key) is rejected
    before the bounds/choices check, exactly as :meth:`~_pva.base.
    settings.Settings._check_value_type` guards ``Settings.set`` /
    ``load`` -- :func:`~_pva.base.settings.check_value_type` against
    this key's :func:`plotter_default`, an ``int`` widening to a
    ``float`` default, ``bool`` never widening.  This runs before
    :func:`~_pva.base.colormaps.is_colormap` / any other kind check, so
    a non-``str`` COLORMAP value is refused here rather than raising a
    bare ``AttributeError`` from inside
    :func:`~_pva.base.settings.check_setting_bounds`.

    Raises
    ------
    ValidationError
        On an unknown ``key``, a type mismatch against
        :func:`plotter_default`, an invalid COLOR/COLORMAP value, a
        CHOICE value outside the spec's choices, or an INT/FLOAT value
        outside its bounds.
    """
    spec = _SPEC_BY_KEY.get(key)
    if spec is None:
        raise ValidationError(f"plotter theme: unknown key {key!r}")
    try:
        check_value_type(key, value, plotter_default(key))
    except PvaError as exc:
        raise ValidationError(str(exc)) from exc
    check_setting_bounds(spec, value)


def set_plotter_value(key: str, value: PlainData) -> None:
    """Validate (:func:`validate_plotter_value`) and write ``key =
    value`` onto ``pv.global_theme`` -- so every plotter constructed
    afterward inherits it.

    Raises
    ------
    ValidationError
        See :func:`validate_plotter_value`.
    """
    validate_plotter_value(key, value)
    _capture_defaults()
    import pyvista as pv

    theme_set(pv.global_theme, key, value)


def save_plotter_theme(path: PathLike | None = None) -> Path | None:
    """Persist every curated key whose live value differs from
    pyvisual's shipped default to ``path`` (default
    :func:`plotter_theme_path`), under one ``[theme]`` table with each
    dotted key quoted (a bare ``font.size = 14`` would parse as TOML's
    own nested-table dotted-key syntax, not our literal flat key).

    An empty diff still writes the file (header only), so the location
    is discoverable even with nothing overridden.  Best-effort: an
    unwritable location returns ``None`` instead of raising.
    """
    target = Path(path).expanduser() if path is not None else plotter_theme_path()
    diff = plotter_default_diff()
    lines = [
        "# PVA plotter theme overrides -- pyvista fields that differ",
        "# from pyvisual's shipped theme (Settings > Plotter); delete a",
        "# line, or the whole file, to fall back to that key's",
        "# pyvisual default.",
        "",
        "[theme]",
    ]
    lines.extend(
        f'"{key}" = {_toml_scalar(current)}' for key, current, _default in diff
    )
    lines.append("")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines), encoding="utf-8")
    except OSError:
        return None
    return target


def _toml_scalar(value: PlainData) -> str:
    """A TOML-literal rendering of one curated field's value."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return f'"{value}"'
    return str(value)


def load_plotter_theme(path: PathLike | None = None) -> str | None:
    """Apply ``path``'s (default :func:`plotter_theme_path`) overrides
    to ``pv.global_theme``.  Tolerant like
    :func:`~_pva.base.settings.load_user_settings` /
    :func:`~_pva.views.style.load_stylesheet`: never raises.

    Returns
    -------
    str or None
        ``None`` on success (including a missing file, or a file with
        no ``[theme]`` table -- nothing to apply either way), or a
        short problem message for the terminal: unreadable/invalid
        TOML (nothing applied), or an unknown key / failed validation
        (every other, valid key still applies; the message names the
        skipped ones).
    """
    _capture_defaults()
    target = Path(path).expanduser() if path is not None else plotter_theme_path()
    if not target.is_file():
        return None
    try:
        doc = tomllib.loads(target.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, OSError, UnicodeDecodeError) as exc:
        return f"plotter.toml: not readable as TOML ({exc}); ignored"
    table = doc.get("theme")
    if table is None:
        return None
    if not isinstance(table, dict):
        return "plotter.toml: [theme] is not a table; ignored"
    skipped: list[str] = []
    for key, value in table.items():
        try:
            set_plotter_value(key, value)
        except ValidationError:
            skipped.append(str(key))
    if skipped:
        return f"plotter.toml: skipped {', '.join(skipped)}"
    return None


def plotter_default_diff() -> list[tuple[str, PlainData, PlainData]]:
    """Every ``(key, current, default)`` whose live ``pv.global_theme``
    value differs from pyvisual's shipped default, without writing.

    Returns
    -------
    list of (key, current, default)
        One entry per curated key whose live value differs from its
        shipped default -- a key already at its default is not
        reported.
    """
    diff: list[tuple[str, PlainData, PlainData]] = []
    for spec in PLOTTER_SPECS:
        current = plotter_value(spec.key)
        default = plotter_default(spec.key)
        if current != default:
            diff.append((spec.key, current, default))
    return diff


def reset_plotter_defaults() -> list[tuple[str, PlainData, PlainData]]:
    """Restore every curated key to its shipped default (mirrors
    :func:`~_pva.views.style.reset_style_defaults`).

    Returns
    -------
    list of (key, old, new)
        One entry per key whose value actually changed
        (:func:`plotter_default_diff`) -- each applied here through
        :func:`set_plotter_value`.
    """
    changed = plotter_default_diff()
    for key, _old, default in changed:
        set_plotter_value(key, default)
    return changed

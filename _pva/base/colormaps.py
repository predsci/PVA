"""The colormap catalog (SCHEMA § Global settings, § Plot).

Feeds the colormap picker (``views/editors.py``'s ``QColormapComboBox``
editor, ``base/settings.py``'s ``render.colormap`` setting, and the
Plot node's declared ``cmap`` COLORMAP parameter) with one entry per
registered map, grouped into matplotlib's own perceptual categories
plus a "SunPy instruments" group -- the flat, catalog-ordered name list
(:func:`colormap_names`) is what the picker actually renders (the
picker is flat with type-to-filter, not grouped by header any more);
a separate
``reverse`` BOOL (not a second, ``_r``-suffixed catalog entry) flips a
chosen colormap; :func:`compose_cmap` builds the actual passthrough
name.

Pure and headless except for the deliberately **lazy** ``matplotlib``
/ ``sunpy.visualization.colormaps`` imports inside
:func:`colormap_catalog` -- importing this module alone never pulls
in either, so referencing :func:`colormap_names` /
:func:`is_colormap` from a ``ParamKind.COLORMAP`` /
``SettingKind.COLORMAP`` validator (``base/params.py``,
``base/settings.py``) keeps those modules' own import cheap.  The
catalog build costs ~2.3 s the first time (the sunpy import);
:func:`colormap_catalog` caches it (``functools.cache``) so every
later call in the process is free.

PSI palettes: 36 ``.dat`` files bundled verbatim under
``base/psi_palettes/`` (copied from PSI tools'
``color_palettes/rgb/`` -- see that directory's ``README.md``), each
256 rows of ``R G B`` ints whose first and last row are IDL
background/text colors, not part of the map, and so are dropped.
:func:`_psi_category` registers one ``psi_<stem>`` colormap per file
(plus its ``_r`` twin, mirroring :func:`_sunpy_category`) into
matplotlib's registry, lazily, the first time the catalog is built.
"""

from __future__ import annotations

import importlib.resources
import logging
from functools import cache
from pathlib import Path

from .opacity_functions import CUSTOM_PREFIX

__all__ = [
    "colormap_catalog",
    "colormap_names",
    "is_colormap",
    "compose_cmap",
]

_log = logging.getLogger(__name__)

#: header -> ordered map names, in display order; each category is
#: filtered to what matplotlib actually has registered
#: (:func:`colormap_catalog`), so a version difference never crashes
#: the catalog build -- it just quietly drops a name.
_MPL_CATEGORIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Perceptually uniform", ("viridis", "plasma", "inferno", "magma", "cividis")),
    (
        "Sequential",
        (
            "Greys",
            "Purples",
            "Blues",
            "Greens",
            "Oranges",
            "Reds",
            "YlOrBr",
            "YlOrRd",
            "OrRd",
            "PuRd",
            "RdPu",
            "BuPu",
            "GnBu",
            "PuBu",
            "YlGnBu",
            "PuBuGn",
            "BuGn",
            "YlGn",
        ),
    ),
    (
        "Sequential (2)",
        (
            "binary",
            "gist_yarg",
            "gist_gray",
            "gray",
            "bone",
            "pink",
            "spring",
            "summer",
            "autumn",
            "winter",
            "cool",
            "Wistia",
            "hot",
            "afmhot",
            "gist_heat",
            "copper",
        ),
    ),
    (
        "Diverging",
        (
            "PiYG",
            "PRGn",
            "BrBG",
            "PuOr",
            "RdGy",
            "RdBu",
            "RdYlBu",
            "RdYlGn",
            "Spectral",
            "coolwarm",
            "bwr",
            "seismic",
            "berlin",
            "managua",
            "vanimo",
        ),
    ),
    ("Cyclic", ("twilight", "twilight_shifted", "hsv")),
    (
        "Qualitative",
        (
            "Pastel1",
            "Pastel2",
            "Paired",
            "Accent",
            "Dark2",
            "Set1",
            "Set2",
            "Set3",
            "tab10",
            "tab20",
            "tab20b",
            "tab20c",
            "okabe_ito",
        ),
    ),
    (
        "Miscellaneous",
        (
            "flag",
            "prism",
            "ocean",
            "gist_earth",
            "terrain",
            "gist_stern",
            "gnuplot",
            "gnuplot2",
            "CMRmap",
            "cubehelix",
            "brg",
            "gist_rainbow",
            "rainbow",
            "jet",
            "turbo",
            "nipy_spectral",
            "gist_ncar",
        ),
    ),
)

#: Alias names matplotlib registers alongside a canonical entry
#: (British-spelling / capitalization variants of ``gist_gray`` /
#: ``gist_yarg``) -- excluded from the "Other" catch-all so an alias
#: never shows up as a redundant second picker entry.
_ALIASES: frozenset[str] = frozenset({"Grays", "grey", "gist_grey", "gist_yerg"})

#: The catalog's return shape: one ``(header, names)`` entry per
#: category, in display order.
Categories = tuple[tuple[str, tuple[str, ...]], ...]


def _sunpy_category() -> tuple[str, ...]:
    """The "SunPy instruments" names, sorted -- registering every
    missing ``_r`` variant into matplotlib's registry along the way
    (sunpy registers none of its own).  Empty when sunpy is not
    importable."""
    try:
        import matplotlib
        from sunpy.visualization.colormaps import cmlist
    except ImportError:
        return ()
    names = tuple(sorted(cmlist))
    for name in names:
        reversed_name = f"{name}_r"
        if reversed_name not in matplotlib.colormaps:
            matplotlib.colormaps.register(cmlist[name].reversed(), name=reversed_name)
    return names


def _psi_palettes_dir() -> Path:
    """The bundled PSI palette ``.dat`` files' directory
    (``base/psi_palettes/``), located via :mod:`importlib.resources`
    the same way ``templates.py``'s ``stock_groups`` locates its
    directory -- an app run from source resolves it as a plain path,
    a future packaged build the same way.  A separate function so
    tests can monkeypatch it to a tmp directory."""
    return Path(str(importlib.resources.files("_pva.base") / "psi_palettes"))


def _psi_category() -> tuple[str, ...]:
    """The "PSI" names, sorted by filename -- registering each
    bundled PSI tools palette (:func:`_psi_palettes_dir`) into
    matplotlib's registry as ``psi_<stem>`` plus its ``_r`` twin, the
    same way :func:`_sunpy_category` registers SunPy's.  Empty when
    the palette directory is missing.

    Each ``.dat`` file is 256 rows of ``R G B`` ints 0-255; the first
    and last rows are IDL background/text colors, not part of the
    map, and are dropped before building the
    :class:`~matplotlib.colors.LinearSegmentedColormap` (see
    ``base/psi_palettes/README.md``). A malformed file -- unreadable,
    or not parsing to an at-least-3-row, 3-column table -- logs a
    warning and is skipped; the rest still load.
    """
    import matplotlib
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap

    directory = _psi_palettes_dir()
    if not directory.is_dir():
        return ()

    names: list[str] = []
    for dat_file in sorted(directory.glob("*.dat")):
        name = f"psi_{dat_file.stem}"
        if name not in matplotlib.colormaps:
            try:
                rows = np.loadtxt(dat_file)
            except (OSError, ValueError) as exc:
                _log.warning("skipping malformed PSI palette %s: %s", dat_file, exc)
                continue
            if rows.ndim != 2 or rows.shape[0] < 3 or rows.shape[1] != 3:
                _log.warning(
                    "skipping malformed PSI palette %s: expected an Nx3 RGB "
                    "table, got shape %s",
                    dat_file,
                    rows.shape,
                )
                continue
            cmap = LinearSegmentedColormap.from_list(name, rows[1:-1] / 255.0, N=1024)
            matplotlib.colormaps.register(cmap, name=name)
            reversed_name = f"{name}_r"
            if reversed_name not in matplotlib.colormaps:
                matplotlib.colormaps.register(cmap.reversed(), name=reversed_name)
        names.append(name)
    return tuple(names)


@cache
def colormap_catalog() -> Categories:
    """The grouped colormap catalog: one ``(header, names)`` entry per
    category, in display order.

    Categories, in order: the hardcoded matplotlib groups
    (:data:`_MPL_CATEGORIES`, each filtered to what matplotlib
    actually registers), "PSI" (the bundled ``psi_*`` palettes,
    :func:`_psi_category` -- omitted entirely when the bundled
    directory is missing), "SunPy instruments" (every
    ``sunpy.visualization.colormaps.cmlist`` name, sorted -- omitted
    entirely when sunpy is not importable), then "Other" for any
    matplotlib-registered base name (no ``_r`` suffix, no known alias)
    not already listed -- omitted when empty.  Every name is a **base**
    (non-reversed) name; :func:`compose_cmap` builds the ``_r`` variant
    on demand.  Custom ``@name`` colormaps
    (:mod:`~_pva.base.custom_colormaps`) register with matplotlib too
    but never enter this catalog: their set changes as the user edits
    the library, while this catalog is fixed for the process, so
    :func:`~_pva.base.custom_colormaps.custom_colormap_names` lists
    them live instead.

    Cached (:func:`functools.cache`): built once per process -- the
    first call pays the sunpy import cost (~2.3 s), every later call
    is free.
    """
    import matplotlib

    registered = set(matplotlib.colormaps)
    categories: list[tuple[str, tuple[str, ...]]] = [
        (header, tuple(name for name in names if name in registered))
        for header, names in _MPL_CATEGORIES
    ]
    categories = [(header, names) for header, names in categories if names]
    listed = {name for _header, names in categories for name in names}

    psi_names = _psi_category()
    if psi_names:
        categories.append(("PSI", psi_names))
        listed |= set(psi_names)

    sunpy_names = _sunpy_category()
    if sunpy_names:
        categories.append(("SunPy instruments", sunpy_names))
        listed |= set(sunpy_names)

    other = tuple(
        sorted(
            name
            for name in registered
            if not name.endswith("_r")
            and not name.startswith(CUSTOM_PREFIX)
            and name not in listed
            and name not in _ALIASES
        )
    )
    if other:
        categories.append(("Other", other))

    return tuple(categories)


def colormap_names() -> tuple[str, ...]:
    """Every registered base colormap name, in catalog order -- the
    Plot node's ``cmap`` CHOICE / ``render.colormap`` setting's
    ``choices``."""
    return tuple(name for _header, names in colormap_catalog() for name in names)


def is_colormap(name: str) -> bool:
    """True iff ``name`` is one of :func:`colormap_names`."""
    return name in colormap_names()


def compose_cmap(name: str | None, reverse: bool) -> str | None:
    """The passthrough ``cmap`` value: ``name`` with its ``_r`` suffix
    toggled when ``reverse`` is True, blank mapping to ``None``.

    ``reverse`` toggles relative to whatever suffix state ``name``
    already carries -- so a legacy, already-``_r``-suffixed name
    (admitted by the session loader's CHOICE domain widening) still
    composes correctly: ``compose_cmap("viridis_r", True) ==
    "viridis"``, ``compose_cmap("viridis", True) == "viridis_r"``,
    and ``compose_cmap(name, False) == name`` unchanged either way.
    """
    if not name:
        return None
    if not reverse:
        return name
    return name[:-2] if name.endswith("_r") else f"{name}_r"

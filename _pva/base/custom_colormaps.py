"""Custom colormaps: the user-defined colormap library and resolver.

A :class:`CustomColormap` is a named gradient made of color stops
(position 0..1 and a ``#rrggbb`` color) and an interpolation mode.  A
Plot or Colormap node selects one by setting its ``cmap`` to
``@<name>``; the map is registered with matplotlib under that name (and
``@<name>_r`` for the Reverse toggle), so every consumer that resolves a
colormap name as a plain string -- pyvista, the Colormap node, scene
export, headless workers -- finds it without knowing it is custom.

``<PVA_HOME>/user-settings/colormaps.yaml`` holds the library, an
ordered list of entries.  Pure and Qt-free like
:mod:`~_pva.base.opacity_functions`, whose loading policy it shares: a
missing file, invalid YAML or a non-list top level yields an empty
library, malformed entries are dropped and a later duplicate name
loses to the first.  The :class:`CustomColormaps` store never raises.

Names resolve through :func:`resolve`: the process-wide library
(:func:`library`, loaded lazily from disk when the desktop app has not
installed its own store) first, then the session overlay -- the
definitions a loaded ``.pyv`` / ``.pyvt`` embeds, held in memory only
and never written to the library.  :func:`sync_registry` mirrors both
into matplotlib's colormap registry.

matplotlib is imported lazily inside functions, never at module import.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml

from ..utils.typing import PathLike
from .errors import SessionError, ValidationError
from .opacity_functions import CUSTOM_PREFIX, custom_name, is_custom
from .paths import config_dir

__all__ = [
    "CUSTOM_COLORMAPS_FILENAME",
    "CUSTOM_PREFIX",
    "CustomColormap",
    "CustomColormaps",
    "INTERPOLATIONS",
    "clear_overlay",
    "cmap_from_entry",
    "cmap_to_entry",
    "colormap_values",
    "colormaps_from_document",
    "custom_colormap_names",
    "custom_colormaps_path",
    "custom_name",
    "embedded_entries",
    "flip_stops",
    "is_custom",
    "library",
    "lightness",
    "load_custom_colormaps",
    "normalize_stop_color",
    "oklab_to_srgb",
    "register_overlay",
    "resolve",
    "save_custom_colormaps",
    "set_library",
    "srgb_to_oklab",
    "stops_from_colormap",
    "sync_registry",
]

#: The colormap-library filename, under the PVA home's ``user-settings``.
CUSTOM_COLORMAPS_FILENAME = "colormaps.yaml"

#: The interpolation modes, in editor order.
INTERPOLATIONS: tuple[str, ...] = ("linear", "step", "perceptual")

#: Sample count of a registered custom colormap.
SAMPLES = 256

#: Most stops a colormap may carry.
MAX_STOPS = 64

#: Stop count a stock colormap is thinned to by default.
DEFAULT_BASE_STOPS = 9

_ENTRY_KEYS = {"name", "stops", "interp"}

Interp = Literal["linear", "step", "perceptual"]

# -- color helpers -------------------------------------------------------------

# Oklab (Ottosson): linear sRGB -> LMS cone responses, then LMS' -> Lab.
_M1 = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]
)
_M2 = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
)
_M1_INV = np.linalg.inv(_M1)
_M2_INV = np.linalg.inv(_M2)


def _srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0.0, None)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Oklab ``(L, a, b)`` of sRGB rows ``(..., 3)`` within 0..1."""
    lin = _srgb_to_linear(np.asarray(rgb, dtype=float))
    lms = np.cbrt(lin @ _M1.T)
    return lms @ _M2.T


def oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """sRGB rows ``(..., 3)`` of Oklab ``(L, a, b)`` rows (unclipped
    beyond the clamp of negative linear light to zero)."""
    lms = np.asarray(lab, dtype=float) @ _M2_INV.T
    lin = (lms**3) @ _M1_INV.T
    return _linear_to_srgb(lin)


def lightness(rgba: np.ndarray) -> np.ndarray:
    """The Oklab lightness (0..1) of each RGBA row, as an ``(n,)`` array."""
    rgb = np.asarray(rgba, dtype=float)[..., :3]
    return srgb_to_oklab(rgb)[..., 0]


def normalize_stop_color(text: Any) -> str:
    """``text`` (a hex string or a matplotlib color name) as lowercase
    ``#rrggbb``.

    Raises
    ------
    ValidationError
        If ``text`` is not a color.
    """
    from matplotlib.colors import is_color_like, to_hex

    if not isinstance(text, str) or not is_color_like(text.strip()):
        raise ValidationError(f"{text!r} is not a color")
    return to_hex(text.strip(), keep_alpha=False).lower()


def _check_stops(stops: Any) -> tuple[tuple[float, str], ...]:
    """The validated, normalized stops tuple (raises ValidationError)."""
    try:
        pairs = [(float(x), color) for x, color in stops]
    except (TypeError, ValueError):
        raise ValidationError(
            "colormap stops must be (position, color) pairs"
        ) from None
    if len(pairs) < 2:
        raise ValidationError("a colormap needs at least two stops")
    if len(pairs) > MAX_STOPS:
        raise ValidationError(f"a colormap holds at most {MAX_STOPS} stops")
    for x, _ in pairs:
        if not np.isfinite(x):
            raise ValidationError("colormap stop positions must be finite")
    if pairs[0][0] != 0.0 or pairs[-1][0] != 1.0:
        raise ValidationError(
            "the first stop must sit at position 0 and the last at position 1"
        )
    for (x0, _), (x1, _) in zip(pairs, pairs[1:]):
        if not x1 > x0:
            raise ValidationError("colormap stop positions must strictly increase")
    return tuple((x, normalize_stop_color(color)) for x, color in pairs)


def _rgb(colors: Iterable[str]) -> np.ndarray:
    return np.array(
        [[int(c[i : i + 2], 16) / 255.0 for i in (1, 3, 5)] for c in colors]
    )


def _hex(rgb: np.ndarray) -> str:
    r, g, b = (int(round(float(v) * 255)) for v in np.clip(rgb[:3], 0.0, 1.0))
    return f"#{r:02x}{g:02x}{b:02x}"


@dataclass(frozen=True)
class CustomColormap:
    """One named gradient colormap.

    Attributes
    ----------
    name : str
        The unique library name (a Plot refers to it as ``@name``);
        it may not contain ``:``.
    stops : tuple of (float, str)
        Color stops ``(x, "#rrggbb")``: at least two, ``x`` strictly
        increasing from exactly 0.0 to exactly 1.0.
    interp : str
        ``"linear"`` (sRGB blend), ``"step"`` (hold the previous stop)
        or ``"perceptual"`` (Oklab blend).
    """

    name: str
    stops: tuple[tuple[float, str], ...]
    interp: Interp = "linear"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or ":" in self.name:
            raise ValidationError("a colormap name may not contain ':'")
        object.__setattr__(self, "stops", _check_stops(self.stops))
        if self.interp not in INTERPOLATIONS:
            raise ValidationError(
                f"unknown interpolation {self.interp!r}; expected one of "
                f"{INTERPOLATIONS}"
            )

    def sample(self, n: int) -> np.ndarray:
        """The map at ``n`` evenly spaced scalars over 0..1, as an
        ``(n, 4)`` float RGBA array with alpha 1."""
        if n < 1:
            raise ValidationError("sample count must be at least 1")
        xs = np.array([s[0] for s in self.stops])
        rgb = _rgb(s[1] for s in self.stops)
        grid = np.linspace(0.0, 1.0, n)
        if self.interp == "step":
            index = np.clip(np.searchsorted(xs, grid, side="right") - 1, 0, None)
            out = rgb[index]
        elif self.interp == "perceptual":
            lab = srgb_to_oklab(rgb)
            blended = np.stack(
                [np.interp(grid, xs, lab[:, c]) for c in range(3)], axis=1
            )
            out = oklab_to_srgb(blended)
        else:
            out = np.stack([np.interp(grid, xs, rgb[:, c]) for c in range(3)], axis=1)
        out = np.clip(out, 0.0, 1.0)
        return np.concatenate([out, np.ones((n, 1))], axis=1)

    def color_at(self, x: float) -> str:
        """The ``#rrggbb`` color of the gradient at ``x`` (clamped to
        0..1) -- what a stop added there inherits."""
        table = self.sample(SAMPLES)
        index = int(round(min(1.0, max(0.0, float(x))) * (SAMPLES - 1)))
        return _hex(table[index])

    def to_matplotlib(self):
        """The map as a matplotlib ``ListedColormap`` named ``@name``."""
        from matplotlib.colors import ListedColormap

        return ListedColormap(self.sample(SAMPLES), name=f"{CUSTOM_PREFIX}{self.name}")


def flip_stops(
    stops: Iterable[tuple[float, str]], interp: str = "linear"
) -> tuple[tuple[float, str], ...]:
    """``stops`` mirrored left to right across the scalar range.

    Each position becomes ``1 - x`` and the order is reversed, so the
    endpoints stay exactly 0 and 1 and the positions stay strictly
    increasing.  For ``linear`` and ``perceptual`` the colors are simply
    reversed.  A ``step`` map holds the color of the stop at or to the
    left of each scalar, so its mirror takes the colors ``(c[n-2], ...,
    c0, c0)``: each new stop takes the color of the segment that
    followed its source stop.
    """
    pairs = [(float(x), c) for x, c in stops]
    xs = [round(1.0 - x, 12) for x, _ in reversed(pairs)]
    if pairs:
        xs[0], xs[-1] = 0.0, 1.0
    colors = [c for _, c in pairs]
    if interp == "step" and len(colors) > 1:
        colors = [*reversed(colors[:-1]), colors[0]]
    else:
        colors = colors[::-1]
    return tuple(zip(xs, colors))


def stops_from_colormap(
    name: str, count: int = DEFAULT_BASE_STOPS
) -> tuple[tuple[float, str], ...]:
    """``count`` evenly spaced stops sampled from the stock colormap
    ``name`` (``count`` clamps to 2..:data:`MAX_STOPS`).

    Raises
    ------
    KeyError
        If matplotlib has no colormap ``name``.
    """
    import matplotlib
    from matplotlib.colors import to_hex

    from .colormaps import colormap_catalog

    colormap_catalog()  # registers the SunPy / PSI maps as a side effect
    n = min(MAX_STOPS, max(2, int(count)))
    cmap = matplotlib.colormaps[name]
    xs = np.linspace(0.0, 1.0, n)
    xs[-1] = 1.0
    return tuple(
        (float(x), to_hex(cmap(float(x)), keep_alpha=False).lower()) for x in xs
    )


# -- entry codec ---------------------------------------------------------------


def custom_colormaps_path() -> Path:
    """Where the library lives --
    ``<PVA_HOME>/user-settings/colormaps.yaml``, resolved fresh on every
    call so a test's ``PVA_HOME`` override always takes effect."""
    return config_dir() / CUSTOM_COLORMAPS_FILENAME


def cmap_to_entry(cmap: CustomColormap) -> dict[str, Any]:
    """``cmap`` as a plain YAML-safe mapping (the inverse of
    :func:`cmap_from_entry`)."""
    return {
        "name": cmap.name,
        "stops": [[x, color] for x, color in cmap.stops],
        "interp": cmap.interp,
    }


def cmap_from_entry(entry: Any) -> CustomColormap | None:
    """The colormap an entry describes, or None when it is malformed."""
    if not isinstance(entry, dict) or set(entry) != _ENTRY_KEYS:
        return None
    name = entry["name"]
    if not isinstance(name, str) or not name.strip():
        return None
    stops = entry["stops"]
    if not isinstance(stops, (list, tuple)) or any(
        not isinstance(s, (list, tuple))
        or len(s) != 2
        or isinstance(s[0], bool)
        or not isinstance(s[0], (int, float))
        or not isinstance(s[1], str)
        for s in stops
    ):
        return None
    try:
        return CustomColormap(name.strip(), tuple(map(tuple, stops)), entry["interp"])
    except ValidationError:
        return None


def colormaps_from_document(entries: Any, where: str) -> list[CustomColormap]:
    """The colormaps a session / template document embeds.

    ``entries`` of None (the key is absent) is an empty list.

    Raises
    ------
    SessionError
        If ``entries`` is not a list or any entry is malformed.
    """
    if entries is None:
        return []
    if not isinstance(entries, list):
        raise SessionError(f"{where}: 'colormaps' must be a list")
    out: list[CustomColormap] = []
    for index, entry in enumerate(entries):
        cmap = cmap_from_entry(entry)
        if cmap is None:
            raise SessionError(f"{where}: colormaps[{index}] is not a valid colormap")
        out.append(cmap)
    return out


def colormap_values(nodes: Iterable[Any]) -> list[Any]:
    """Every COLORMAP-kind parameter value of ``nodes``, in node order
    (the values a document or template scans for ``@name`` references)."""
    from .params import ParamKind

    return [
        param.value
        for node in nodes
        for param in node.params
        if param.kind is ParamKind.COLORMAP
    ]


def embedded_entries(values: Iterable[Any]) -> list[dict[str, Any]]:
    """Entries for every distinct ``@name`` among ``values`` that
    :func:`resolve` can find; unresolvable names are skipped."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for value in values:
        if not is_custom(value):
            continue
        name = custom_name(value)
        if name in seen:
            continue
        seen.add(name)
        cmap = resolve(name)
        if cmap is not None:
            out.append(cmap_to_entry(cmap))
    return out


# -- file I/O ------------------------------------------------------------------


def load_custom_colormaps(path: PathLike | None = None) -> list[CustomColormap]:
    """The saved colormaps in file order (tolerant; see the module
    docstring)."""
    target = Path(path).expanduser() if path is not None else custom_colormaps_path()
    if not target.exists():
        return []
    try:
        data = yaml.safe_load(target.read_text(encoding="utf-8"))
    except (yaml.YAMLError, OSError, UnicodeDecodeError):
        return []
    if not isinstance(data, list):
        return []
    return _normalize(cmap_from_entry(item) for item in data)


def save_custom_colormaps(
    colormaps: Iterable[CustomColormap], path: PathLike | None = None
) -> Path:
    """Write ``colormaps`` as a YAML list, creating parent directories.

    Returns
    -------
    pathlib.Path
        The file written.
    """
    target = Path(path).expanduser() if path is not None else custom_colormaps_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    doc = [cmap_to_entry(cmap) for cmap in colormaps]
    target.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return target


def _normalize(items: Iterable[CustomColormap | None]) -> list[CustomColormap]:
    """Drop None entries and later duplicate names, keeping order."""
    out: list[CustomColormap] = []
    seen: set[str] = set()
    for item in items:
        if item is None or item.name in seen:
            continue
        seen.add(item.name)
        out.append(item)
    return out


class CustomColormaps:
    """An ordered store of uniquely named :class:`CustomColormap` objects.

    Every real change notifies the subscribers once and, with
    ``autosave``, rewrites the file; a refused or no-op change does
    neither.  When this store is the installed library, a change also
    refreshes matplotlib's registry.  No method raises.

    Parameters
    ----------
    colormaps : iterable of CustomColormap, optional
        The initial contents.
    path : path-like, optional
        Override :func:`custom_colormaps_path`.
    autosave : bool
        Write the file after every change (default True).
    """

    def __init__(
        self,
        colormaps: Iterable[CustomColormap] = (),
        path: PathLike | None = None,
        *,
        autosave: bool = True,
    ) -> None:
        self._colormaps: list[CustomColormap] = _normalize(colormaps)
        self._path = path
        self._autosave = autosave
        self._subscribers: list[Callable[[], None]] = []

    @classmethod
    def load(
        cls, path: PathLike | None = None, *, autosave: bool = True
    ) -> CustomColormaps:
        """A store holding what :func:`load_custom_colormaps` reads."""
        return cls(load_custom_colormaps(path), path, autosave=autosave)

    # -- reading -------------------------------------------------------------

    def colormaps(self) -> tuple[CustomColormap, ...]:
        """Every colormap, in order."""
        return tuple(self._colormaps)

    def names(self) -> list[str]:
        """Every colormap name, in order."""
        return [cmap.name for cmap in self._colormaps]

    def get(self, name: str) -> CustomColormap | None:
        """The colormap called ``name``, or None."""
        for cmap in self._colormaps:
            if cmap.name == name:
                return cmap
        return None

    def __contains__(self, name: object) -> bool:
        return any(cmap.name == name for cmap in self._colormaps)

    def __len__(self) -> int:
        return len(self._colormaps)

    def __iter__(self) -> Iterator[CustomColormap]:
        return iter(list(self._colormaps))

    def unique_name(self, base: str = "Colormap") -> str:
        """The first free ``"<base> N"``, counting from 1."""
        taken = set(self.names())
        n = 1
        while f"{base} {n}" in taken:
            n += 1
        return f"{base} {n}"

    # -- changing ------------------------------------------------------------

    def add(self, cmap: CustomColormap) -> bool:
        """Append ``cmap``; False when its name is blank or taken."""
        if not cmap.name.strip() or cmap.name in self:
            return False
        self._colormaps.append(cmap)
        self._changed()
        return True

    def replace(self, cmap: CustomColormap) -> bool:
        """Overwrite the colormap of the same name in place; False when
        absent or unchanged."""
        old = self.get(cmap.name)
        if old is None or old == cmap:
            return False
        self._colormaps[self._colormaps.index(old)] = cmap
        self._changed()
        return True

    def remove(self, name: str) -> bool:
        """Drop the colormap called ``name``; False when absent."""
        cmap = self.get(name)
        if cmap is None:
            return False
        self._colormaps.remove(cmap)
        self._changed()
        return True

    def rename(self, old: str, new: str) -> bool:
        """Rename ``old`` to ``new`` (stripped) in place; False when
        ``old`` is absent, ``new`` is blank, taken or illegal, or
        nothing changes."""
        new = new.strip()
        cmap = self.get(old)
        if cmap is None or not new or new == old or new in self:
            return False
        try:
            renamed = CustomColormap(new, cmap.stops, cmap.interp)
        except ValidationError:
            return False
        self._colormaps[self._colormaps.index(cmap)] = renamed
        self._changed()
        return True

    def import_missing(self, colormaps: Iterable[CustomColormap]) -> list[str]:
        """Add every colormap whose name is not already present (one
        change notification in all); returns the names added."""
        added: list[str] = []
        for cmap in colormaps:
            if cmap.name.strip() and cmap.name not in self:
                self._colormaps.append(cmap)
                added.append(cmap.name)
        if added:
            self._changed()
        return added

    def subscribe(self, callback: Callable[[], None]) -> None:
        """Call ``callback()`` after every change."""
        self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[], None]) -> None:
        """Stop calling ``callback``; a callback never subscribed is
        ignored."""
        try:
            self._subscribers.remove(callback)
        except ValueError:
            pass

    def _changed(self) -> None:
        if self._autosave:
            try:
                save_custom_colormaps(self._colormaps, self._path)
            except OSError:
                pass
        if _library is self:
            sync_registry()
        for callback in list(self._subscribers):
            callback()


# -- process-wide resolution -----------------------------------------------------

_library: CustomColormaps | None = None

#: Definitions embedded by loaded documents; memory only, never saved.
_overlay: dict[str, CustomColormap] = {}


def set_library(store: CustomColormaps | None) -> None:
    """Install ``store`` as the process-wide library (None reverts to
    the lazy disk load)."""
    global _library
    _library = store
    sync_registry()


def library() -> CustomColormaps:
    """The process-wide library, loaded from disk on first use when no
    store was installed (a headless or animate worker process)."""
    global _library
    if _library is None:
        _library = CustomColormaps.load()
        sync_registry()
    return _library


def register_overlay(colormaps: Iterable[CustomColormap]) -> None:
    """Make ``colormaps`` resolvable for this process without touching
    the library (a loaded document's embedded definitions)."""
    for cmap in colormaps:
        _overlay[cmap.name] = cmap
    sync_registry()


def clear_overlay() -> None:
    """Forget every registered overlay colormap."""
    _overlay.clear()
    sync_registry()


def resolve(name: str) -> CustomColormap | None:
    """The colormap called ``name``: the library first, then the session
    overlay; None when neither knows it."""
    cmap = library().get(name)
    return cmap if cmap is not None else _overlay.get(name)


def _lookup(name: str) -> CustomColormap | None:
    """:func:`resolve` without the lazy library load."""
    cmap = _library.get(name) if _library is not None else None
    return cmap if cmap is not None else _overlay.get(name)


def custom_colormap_names() -> tuple[str, ...]:
    """The ``@``-prefixed name of every resolvable colormap: the
    library's in order, then the overlay-only names sorted."""
    store = library()
    names = store.names()
    extra = sorted(n for n in _overlay if n not in store)
    return tuple(f"{CUSTOM_PREFIX}{n}" for n in (*names, *extra))


def sync_registry() -> None:
    """Mirror the library and overlay into matplotlib's registry: every
    resolvable colormap registers as ``@name`` and its reversed twin as
    ``@name_r``, and registered ``@`` entries that no longer resolve are
    removed.  Does not touch the stock catalog."""
    known: list[str] = []
    if _library is not None:
        known.extend(_library.names())
    known.extend(n for n in _overlay if n not in known)
    if not known and "matplotlib" not in sys.modules:
        return
    import matplotlib

    registry = matplotlib.colormaps
    wanted: set[str] = set()
    for name in known:
        cmap = _lookup(name)
        if cmap is None:
            continue
        mapped = cmap.to_matplotlib()
        key = f"{CUSTOM_PREFIX}{name}"
        for registered, value in ((key, mapped), (f"{key}_r", mapped.reversed())):
            if registered in registry:
                registry.unregister(registered)
            registry.register(value, name=registered)
        wanted.update((key, f"{key}_r"))
    for registered in list(registry):
        if registered.startswith(CUSTOM_PREFIX) and registered not in wanted:
            registry.unregister(registered)

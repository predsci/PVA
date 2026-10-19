"""Custom opacity functions: the Plot ``opacity`` library and resolver.

An :class:`OpacityFunction` is a named transfer curve from the
normalized scalar (0..1) to an opacity (0..1), defined by control
points and an interpolation mode.  A Plot selects one by setting its
``opacity`` to ``@<name>``; the Plot samples it into a plain float
array at evaluation time (:meth:`OpacityFunction.sample`).

``<PVA_HOME>/user-settings/opacity-functions.yaml`` holds the library,
an ordered list of entries.  Pure and Qt-free like
:mod:`~_pva.base.camera_views`, whose loading policy it shares: a
missing file, invalid YAML or a non-list top level yields an empty
library, malformed entries are dropped and a later duplicate name
loses to the first.  The :class:`OpacityFunctions` store never raises.

Names resolve through :func:`resolve`: the process-wide library
(:func:`library`, loaded lazily from disk when the desktop app has not
installed its own store, as in a headless worker) first, then the
session overlay -- the definitions a loaded ``.pyv`` / ``.pyvt``
embeds, which are held in memory only and never written to the
library.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml

from ..utils.typing import PathLike
from .errors import SessionError, ValidationError
from .paths import config_dir

__all__ = [
    "CUSTOM_PREFIX",
    "INTERPOLATIONS",
    "OPACITY_FUNCTIONS_FILENAME",
    "OpacityFunction",
    "OpacityFunctions",
    "clear_overlay",
    "custom_name",
    "embedded_entries",
    "flip_horizontal",
    "flip_vertical",
    "fn_from_entry",
    "fn_to_entry",
    "functions_from_document",
    "is_custom",
    "library",
    "load_opacity_functions",
    "opacity_functions_path",
    "register_overlay",
    "resolve",
    "sample_count",
    "save_opacity_functions",
    "set_library",
]

#: The opacity-library filename, under the PVA home's ``user-settings``.
OPACITY_FUNCTIONS_FILENAME = "opacity-functions.yaml"

#: The prefix that marks a Plot ``opacity`` value as a library name.
CUSTOM_PREFIX = "@"

#: The interpolation modes, in editor order.
INTERPOLATIONS: tuple[str, ...] = ("linear", "step", "smooth")

#: Default sample count of a custom opacity array.
DEFAULT_SAMPLES = 128

#: Sample count under polarity coloring (the fieldline colormap has five
#: colors and pyvista resamples an opacity array of any other length).
POLARITY_SAMPLES = 4

_ENTRY_KEYS = {"name", "points", "interp"}

Interp = Literal["linear", "step", "smooth"]


def _check_points(points: Any) -> tuple[tuple[float, float], ...]:
    """The validated, normalized points tuple (raises ValidationError)."""
    try:
        pts = tuple((float(x), float(y)) for x, y in points)
    except (TypeError, ValueError):
        raise ValidationError(
            "opacity function points must be (x, y) pairs of numbers"
        ) from None
    if len(pts) < 2:
        raise ValidationError("an opacity function needs at least two points")
    for x, y in pts:
        if not (np.isfinite(x) and np.isfinite(y)):
            raise ValidationError("opacity function points must be finite")
        if not 0.0 <= y <= 1.0:
            raise ValidationError(f"opacity {y!r} is outside 0..1")
    if pts[0][0] != 0.0 or pts[-1][0] != 1.0:
        raise ValidationError(
            "the first point must sit at x = 0 and the last at x = 1"
        )
    for (x0, _), (x1, _) in zip(pts, pts[1:]):
        if not x1 > x0:
            raise ValidationError("opacity function x values must strictly increase")
    return pts


@dataclass(frozen=True)
class OpacityFunction:
    """One named opacity transfer function.

    Attributes
    ----------
    name : str
        The unique library name (the Plot refers to it as ``@name``).
    points : tuple of (float, float)
        Control points ``(x, y)``: at least two, ``x`` strictly
        increasing from 0.0 to 1.0, ``y`` within 0..1.
    interp : str
        ``"linear"``, ``"step"`` (hold the previous point) or
        ``"smooth"`` (monotone cubic).
    """

    name: str
    points: tuple[tuple[float, float], ...]
    interp: Interp = "linear"

    def __post_init__(self) -> None:
        object.__setattr__(self, "points", _check_points(self.points))
        if self.interp not in INTERPOLATIONS:
            raise ValidationError(
                f"unknown interpolation {self.interp!r}; expected one of "
                f"{INTERPOLATIONS}"
            )

    def sample(self, n: int) -> np.ndarray:
        """The curve at ``n`` evenly spaced scalars over 0..1, as floats
        within 0..1."""
        if n < 1:
            raise ValidationError("sample count must be at least 1")
        xs = np.array([p[0] for p in self.points])
        ys = np.array([p[1] for p in self.points])
        grid = np.linspace(0.0, 1.0, n)
        if self.interp == "linear":
            out = np.interp(grid, xs, ys)
        elif self.interp == "step":
            index = np.clip(np.searchsorted(xs, grid, side="right") - 1, 0, None)
            out = ys[index]
        else:
            from scipy.interpolate import PchipInterpolator

            out = PchipInterpolator(xs, ys)(grid)
        return np.clip(np.asarray(out, dtype=float), 0.0, 1.0)


def flip_vertical(
    points: Iterable[tuple[float, float]],
) -> tuple[tuple[float, float], ...]:
    """``points`` with every opacity inverted (``y`` becomes ``1 - y``)."""
    return tuple((float(x), float(1.0 - y)) for x, y in points)


def flip_horizontal(
    points: Iterable[tuple[float, float]], interp: str = "linear"
) -> tuple[tuple[float, float], ...]:
    """``points`` mirrored left to right across the scalar range.

    Each ``x`` becomes ``1 - x`` and the order is reversed, so the
    endpoints stay exactly 0 and 1 and the abscissae stay strictly
    increasing.  For ``linear`` and ``smooth`` the opacities are simply
    reversed.  A ``step`` curve holds the value of the point at or to
    the left of each scalar, so its mirror is again a hold-left curve
    only if every new point takes the value of the segment that
    followed its source point: with opacities ``(y0, ..., y[n-1])`` the
    result is ``(y[n-2], ..., y0, y0)``, the last point (at ``x = 1``)
    taking the original value at ``x = 0``.  Flipping a step curve
    twice therefore restores everything but the final point's value,
    which a hold-left curve shows only at ``x = 1`` itself.
    """
    pts = tuple((float(x), float(y)) for x, y in points)
    xs = [round(1.0 - x, 12) for x, _ in reversed(pts)]
    if pts:
        xs[0], xs[-1] = 0.0, 1.0
    ys = [y for _, y in pts]
    if interp == "step" and len(ys) > 1:
        ys = [*reversed(ys[:-1]), ys[0]]
    else:
        ys = ys[::-1]
    return tuple(zip(xs, ys))


def is_custom(value: Any) -> bool:
    """True when ``value`` is an ``@name`` custom-opacity reference."""
    return isinstance(value, str) and value.startswith(CUSTOM_PREFIX)


def custom_name(value: str) -> str:
    """The library name an ``@name`` value refers to."""
    return value[len(CUSTOM_PREFIX) :]


def sample_count(sizes: Iterable[int], *, polarity: bool) -> int:
    """How many samples a custom opacity array should have.

    128 normally and 4 under polarity coloring, reduced while it equals
    the size of any dataset component -- pyvista reads an opacity array
    of exactly that length as per-point opacity rather than a transfer
    function.
    """
    taken = set(sizes)
    n = POLARITY_SAMPLES if polarity else DEFAULT_SAMPLES
    while n in taken and n > 2:
        n -= 1
    return n


# -- entry codec ---------------------------------------------------------------


def opacity_functions_path() -> Path:
    """Where the library lives --
    ``<PVA_HOME>/user-settings/opacity-functions.yaml``, resolved fresh on
    every call so a test's ``PVA_HOME`` override always takes effect."""
    return config_dir() / OPACITY_FUNCTIONS_FILENAME


def fn_to_entry(fn: OpacityFunction) -> dict[str, Any]:
    """``fn`` as a plain YAML-safe mapping (the inverse of
    :func:`fn_from_entry`)."""
    return {
        "name": fn.name,
        "points": [[x, y] for x, y in fn.points],
        "interp": fn.interp,
    }


def fn_from_entry(entry: Any) -> OpacityFunction | None:
    """The function an entry describes, or None when it is malformed."""
    if not isinstance(entry, dict) or set(entry) != _ENTRY_KEYS:
        return None
    name = entry["name"]
    if not isinstance(name, str) or not name.strip():
        return None
    points = entry["points"]
    if not isinstance(points, (list, tuple)) or any(
        not isinstance(p, (list, tuple))
        or len(p) != 2
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in p)
        for p in points
    ):
        return None
    try:
        return OpacityFunction(name.strip(), tuple(map(tuple, points)), entry["interp"])
    except ValidationError:
        return None


def functions_from_document(entries: Any, where: str) -> list[OpacityFunction]:
    """The functions a session / template document embeds.

    ``entries`` of None (the key is absent) is an empty list.

    Raises
    ------
    SessionError
        If ``entries`` is not a list or any entry is malformed.
    """
    if entries is None:
        return []
    if not isinstance(entries, list):
        raise SessionError(f"{where}: 'opacity_functions' must be a list")
    out: list[OpacityFunction] = []
    for index, entry in enumerate(entries):
        fn = fn_from_entry(entry)
        if fn is None:
            raise SessionError(
                f"{where}: opacity_functions[{index}] is not a valid opacity function"
            )
        out.append(fn)
    return out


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
        fn = resolve(name)
        if fn is not None:
            out.append(fn_to_entry(fn))
    return out


# -- file I/O ------------------------------------------------------------------


def load_opacity_functions(path: PathLike | None = None) -> list[OpacityFunction]:
    """The saved functions in file order (tolerant; see the module
    docstring)."""
    target = Path(path).expanduser() if path is not None else opacity_functions_path()
    if not target.exists():
        return []
    try:
        data = yaml.safe_load(target.read_text(encoding="utf-8"))
    except (yaml.YAMLError, OSError, UnicodeDecodeError):
        return []
    if not isinstance(data, list):
        return []
    return _normalize(fn_from_entry(item) for item in data)


def save_opacity_functions(
    functions: Iterable[OpacityFunction], path: PathLike | None = None
) -> Path:
    """Write ``functions`` as a YAML list, creating parent directories.

    Returns
    -------
    pathlib.Path
        The file written.
    """
    target = Path(path).expanduser() if path is not None else opacity_functions_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    doc = [fn_to_entry(fn) for fn in functions]
    target.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return target


def _normalize(items: Iterable[OpacityFunction | None]) -> list[OpacityFunction]:
    """Drop None entries and later duplicate names, keeping order."""
    out: list[OpacityFunction] = []
    seen: set[str] = set()
    for item in items:
        if item is None or item.name in seen:
            continue
        seen.add(item.name)
        out.append(item)
    return out


class OpacityFunctions:
    """An ordered store of uniquely named :class:`OpacityFunction` objects.

    Every real change notifies the subscribers once and, with
    ``autosave``, rewrites the file; a refused or no-op change does
    neither.  No method raises.

    Parameters
    ----------
    functions : iterable of OpacityFunction, optional
        The initial contents.
    path : path-like, optional
        Override :func:`opacity_functions_path`.
    autosave : bool
        Write the file after every change (default True).
    """

    def __init__(
        self,
        functions: Iterable[OpacityFunction] = (),
        path: PathLike | None = None,
        *,
        autosave: bool = True,
    ) -> None:
        self._functions: list[OpacityFunction] = _normalize(functions)
        self._path = path
        self._autosave = autosave
        self._subscribers: list[Callable[[], None]] = []

    @classmethod
    def load(
        cls, path: PathLike | None = None, *, autosave: bool = True
    ) -> OpacityFunctions:
        """A store holding what :func:`load_opacity_functions` reads."""
        return cls(load_opacity_functions(path), path, autosave=autosave)

    # -- reading -------------------------------------------------------------

    def functions(self) -> tuple[OpacityFunction, ...]:
        """Every function, in order."""
        return tuple(self._functions)

    def names(self) -> list[str]:
        """Every function name, in order."""
        return [fn.name for fn in self._functions]

    def get(self, name: str) -> OpacityFunction | None:
        """The function called ``name``, or None."""
        for fn in self._functions:
            if fn.name == name:
                return fn
        return None

    def __contains__(self, name: object) -> bool:
        return any(fn.name == name for fn in self._functions)

    def __len__(self) -> int:
        return len(self._functions)

    def __iter__(self) -> Iterator[OpacityFunction]:
        return iter(list(self._functions))

    def unique_name(self, base: str = "Opacity") -> str:
        """The first free ``"<base> N"``, counting from 1."""
        taken = set(self.names())
        n = 1
        while f"{base} {n}" in taken:
            n += 1
        return f"{base} {n}"

    # -- changing ------------------------------------------------------------

    def add(self, fn: OpacityFunction) -> bool:
        """Append ``fn``; False when its name is blank or taken."""
        if not fn.name.strip() or fn.name in self:
            return False
        self._functions.append(fn)
        self._changed()
        return True

    def replace(self, fn: OpacityFunction) -> bool:
        """Overwrite the function of the same name in place; False when
        absent or unchanged."""
        old = self.get(fn.name)
        if old is None or old == fn:
            return False
        self._functions[self._functions.index(old)] = fn
        self._changed()
        return True

    def remove(self, name: str) -> bool:
        """Drop the function called ``name``; False when absent."""
        fn = self.get(name)
        if fn is None:
            return False
        self._functions.remove(fn)
        self._changed()
        return True

    def rename(self, old: str, new: str) -> bool:
        """Rename ``old`` to ``new`` (stripped) in place; False when
        ``old`` is absent, ``new`` is blank or taken, or nothing
        changes."""
        new = new.strip()
        fn = self.get(old)
        if fn is None or not new or new == old or new in self:
            return False
        self._functions[self._functions.index(fn)] = OpacityFunction(
            new, fn.points, fn.interp
        )
        self._changed()
        return True

    def import_missing(self, functions: Iterable[OpacityFunction]) -> list[str]:
        """Add every function whose name is not already present (one
        change notification in all); returns the names added."""
        added: list[str] = []
        for fn in functions:
            if fn.name.strip() and fn.name not in self:
                self._functions.append(fn)
                added.append(fn.name)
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
                save_opacity_functions(self._functions, self._path)
            except OSError:
                pass
        for callback in list(self._subscribers):
            callback()


# -- process-wide resolution -----------------------------------------------------

_library: OpacityFunctions | None = None

#: Definitions embedded by loaded documents; memory only, never saved.
_overlay: dict[str, OpacityFunction] = {}


def set_library(store: OpacityFunctions | None) -> None:
    """Install ``store`` as the process-wide library (None reverts to
    the lazy disk load)."""
    global _library
    _library = store


def library() -> OpacityFunctions:
    """The process-wide library, loaded from disk on first use when no
    store was installed (a headless or animate worker process)."""
    global _library
    if _library is None:
        _library = OpacityFunctions.load()
    return _library


def register_overlay(functions: Iterable[OpacityFunction]) -> None:
    """Make ``functions`` resolvable for this process without touching
    the library (a loaded document's embedded definitions)."""
    for fn in functions:
        _overlay[fn.name] = fn


def clear_overlay() -> None:
    """Forget every registered overlay function."""
    _overlay.clear()


def resolve(name: str) -> OpacityFunction | None:
    """The function called ``name``: the library first, then the session
    overlay; None when neither knows it."""
    fn = library().get(name)
    return fn if fn is not None else _overlay.get(name)

"""PSI-format HDF export: write grid quantities as an HDF5 file the PSI
readers (and mapfl) consume.

The layout mirrors what ``psi_io.write_hdf_data`` produces for HDF5 --
value datasets carrying three attached coordinate scales and the
dataset attributes the MAS reader consults (``name``, ``unit``,
``order``, ``scales``) -- but a file may hold several value datasets
sharing one set of scale datasets.  Qt-free; ``h5py`` / ``psi_io`` are
imported inside the writer.
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy import units as u

from .errors import EngineError
from .paths import atomic_target, exports_dir
from .settings import Settings

__all__ = [
    "PsiDataset",
    "write_psi_file",
    "validate_psi_datasets",
    "parse_pairs",
    "parse_attribute_text",
    "export_directory",
    "temp_export_directory",
]

#: Attribute keys the writer owns; user attributes may not replace them.
_PSI_KEYS = ("name", "order", "scales", "scalar", "unit", "mesh")

#: Default HDF5 scale dataset names (psi_io's convention).
_DEFAULT_SCALE_NAMES = ("dim1", "dim2", "dim3")


def parse_pairs(entries: Iterable[str], *, what: str) -> dict[str, str]:
    """Parse ``key=value`` entries into a dict.

    Parameters
    ----------
    entries : iterable of str
        The entries; blank ones are dropped.  Only the first ``=`` splits,
        so a value may itself contain ``=``.
    what : str
        The setting's display name, used in error messages.

    Returns
    -------
    dict of str to str
        Keys and values with surrounding whitespace stripped.

    Raises
    ------
    EngineError
        On an entry without ``=`` or with a blank key.
    """
    pairs: dict[str, str] = {}
    for entry in entries:
        text = str(entry).strip()
        if not text:
            continue
        key, sep, value = text.partition("=")
        key = key.strip()
        if not sep or not key:
            raise EngineError(f"{what}: {text!r} is not of the form key=value")
        pairs[key] = value.strip()
    return pairs


def parse_attribute_text(text: str) -> dict[str, str]:
    """Parse ``key=value`` pairs separated by ``;`` into a dict.

    Parameters
    ----------
    text : str
        The pairs, e.g. ``"a=1; b=2"``; blank pieces are dropped.

    Returns
    -------
    dict of str to str
        As :func:`parse_pairs`.

    Raises
    ------
    EngineError
        On a piece without ``=`` or with a blank key.
    """
    return parse_pairs(text.split(";"), what="Attributes")


def export_directory(settings: Settings) -> Path:
    """The exports directory ``settings`` currently names:
    ``data.export_directory`` expanded (``~`` included), or
    :func:`~_pva.base.paths.exports_dir` when it is blank.

    Resolved fresh from ``settings`` so a changed PVA home takes effect.
    """
    raw = str(settings.get("data.export_directory")).strip()
    if not raw:
        return exports_dir()
    return Path(raw).expanduser()


def temp_export_directory() -> Path:
    """The ``pva-exports`` folder under the system temporary directory."""
    return Path(tempfile.gettempdir()) / "pva-exports"


def _to_code_units(scale: u.Quantity) -> np.ndarray:
    """``scale`` as a plain array in PSI code units: ``PSI_rsun`` for a
    length, ``rad`` for an angle, otherwise its raw value."""
    import psi_io  # noqa: F401  (registers PSI_rsun)

    for target in (u.Unit("PSI_rsun"), u.rad):
        if scale.unit.is_equivalent(target):
            return np.asarray(scale.to(target).value)
    return np.asarray(scale.value)


@dataclass(frozen=True)
class PsiDataset:
    """One value dataset of a PSI file.

    Attributes
    ----------
    dataset_id : str
        The HDF5 dataset name.
    name : str
        The variable name (the ``name`` attribute).
    value : astropy.units.Quantity
        The ``(nr, nt, np)`` values; written in their own unit.
    mesh : str or None
        The staggering code stored as the ``mesh`` attribute.
    attributes : mapping of str to str
        Extra string attributes written verbatim.
    """

    dataset_id: str
    name: str
    value: u.Quantity
    mesh: str | None = None
    attributes: Mapping[str, str] = field(default_factory=dict)


def validate_psi_datasets(
    datasets: Sequence[PsiDataset], scale_names: Sequence[str] | None = None
) -> tuple[str, str, str]:
    """Check ``datasets`` and ``scale_names`` as :func:`write_psi_file`
    would, without writing anything.

    Returns
    -------
    tuple of str
        The three scale dataset names (the defaults when blank).

    Raises
    ------
    EngineError
        On no datasets, bad scale names, duplicate dataset names, a
        dataset name equal to a scale name, or a user attribute
        colliding with a PSI key.
    """
    if not datasets:
        raise EngineError("nothing to write: no datasets")
    names = tuple(scale_names) if scale_names else _DEFAULT_SCALE_NAMES
    if len(names) != 3 or len(set(names)) != 3 or not all(names):
        raise EngineError("scale names must be three distinct, non-blank names")
    ids = [d.dataset_id for d in datasets]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise EngineError(f"dataset names must be unique; repeated: {duplicates}")
    clash = sorted(set(ids) & set(names))
    if clash:
        raise EngineError(f"dataset names {clash} are also scale names")
    for dataset in datasets:
        taken = sorted(set(dataset.attributes) & set(_PSI_KEYS))
        if taken:
            raise EngineError(
                f"attributes {taken} are written by the exporter and cannot be replaced"
            )
    return names  # type: ignore[return-value]


def write_psi_file(
    path: Path,
    r: u.Quantity,
    t: u.Quantity,
    p: u.Quantity,
    datasets: Sequence[PsiDataset],
    *,
    order: str = "F",
    scale_names: Sequence[str] | None = None,
) -> Path:
    """Write one or more grid quantities to a PSI-layout ``.h5`` file.

    The file is written beside the target and swapped in, so a reader
    holding the previous file open is not disturbed.

    Parameters
    ----------
    path : Path
        Destination; the suffix must be ``.h5``.
    r, t, p : astropy.units.Quantity
        The 1-D coordinate scales, shared by every dataset; converted to
        ``PSI_rsun`` / ``rad`` when physically compatible and cast to
        the common value dtype (float64 when the dtypes differ).
    datasets : sequence of PsiDataset
        The value datasets to write.
    order : {"F", "C"}
        ``"F"`` stores each as ``(np, nt, nr)`` (the PSI standard),
        ``"C"`` as ``(nr, nt, np)``.
    scale_names : sequence of str, optional
        Names of the three scale datasets; blank uses
        ``dim1, dim2, dim3``.

    Returns
    -------
    Path
        ``path``.

    Raises
    ------
    EngineError
        On a non-``.h5`` suffix, a bad ``order``, no datasets, duplicate
        dataset names, a dataset name equal to a scale name, or a user
        attribute colliding with a PSI key.
    """
    path = Path(path)
    if path.suffix.lower() != ".h5":
        raise EngineError("HDF export writes .h5 files")
    if order not in ("F", "C"):
        raise EngineError(f"array order must be F or C; got {order!r}")
    names = validate_psi_datasets(datasets, scale_names)

    dtype = np.result_type(*(d.value.dtype for d in datasets))
    scales = [_to_code_units(s).astype(dtype) for s in (r, t, p)]

    import h5py  # local: keep base import light

    with atomic_target(path) as tmp:
        with h5py.File(tmp, "w") as handle:
            scale_sets = []
            for scale_name, scale in zip(names, scales):
                scale_set = handle.create_dataset(scale_name, data=scale)
                scale_set.make_scale(scale_name)
                scale_sets.append(scale_set)
            for item in datasets:
                raw = np.asarray(item.value.value)
                data = np.ascontiguousarray(raw.T if order == "F" else raw)
                dataset = handle.create_dataset(item.dataset_id, data=data)
                for axis, (scale_name, scale_set) in enumerate(zip(names, scale_sets)):
                    dataset.dims[axis].attach_scale(scale_set)
                    dataset.dims[axis].label = scale_name
                attrs: dict[str, object] = {
                    "name": item.name,
                    "order": order,
                    "scales": "r,t,p",
                    "scalar": True,
                }
                if item.value.unit != u.dimensionless_unscaled:
                    attrs["unit"] = item.value.unit.to_string()
                if item.mesh:
                    attrs["mesh"] = item.mesh
                attrs.update(item.attributes)
                for key, attr in attrs.items():
                    dataset.attrs[key] = attr
    return path

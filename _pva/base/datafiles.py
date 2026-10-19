"""Sample-data downloads: every Reader node's catalog over psi-data-utils.

Qt-free, like the rest of ``base`` -- but unlike every other module
here, this one also stays free of a hard *runtime* dependency on
``psi_data``/``pooch``: both are imported lazily, inside the functions
that need them, so merely importing this module (and constructing a
Reader node) never requires either package to be installed, and a
frozen build missing ``psi_data``'s bundled registry file fails softly
(:func:`catalog` reports the problem instead of raising).

The catalog (SCHEMA, Primitives, "readers as primitives"; Generators ▸
Reader): ``psi_data._static_assets.FETCHER.registry`` is a flat
``{key: sha256}`` map, one entry per sample file PredSci publishes,
keyed by a full relative path like
``"H5CR2309_hmi_mast_mas_std_0201/cor/mhd/br002.h5"``.  :func:`build_
catalog` groups the ``*.h5`` entries (the ``*.hdf`` twins some
directories also carry are HDF4/legacy and are dropped -- HDF5 only)
by :data:`DATASET_LABELS`'s dir suffix, giving every Reader node's two
CHOICE pickers (Dataset, then File) their domains.

Fetching (:func:`fetch_datafile`) builds its own throwaway
:class:`pooch.Pooch` over that same registry, pointed at the resolved
destination directory (:func:`data_directory`) rather than calling
``psi_data``'s own fetch helpers, which are synchronous, always print
a tqdm progress bar to stderr, and take no destination argument.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..utils.typing import PathLike
from .errors import PvaError, ValidationError
from .patterns import pattern_var_regex

if TYPE_CHECKING:
    from .settings import Settings

__all__ = [
    "DataFilesError",
    "DATASET_LABELS",
    "DataFile",
    "Catalog",
    "build_catalog",
    "registry_keys",
    "catalog",
    "reset_catalog",
    "default_data_directory",
    "data_directory",
    "FetchResult",
    "fetch_datafile",
    "catalog_keys",
    "DOWNLOAD_ALL_SIZE_HINT",
    "FetchAllResult",
    "fetch_all_datafiles",
    "DownloadCanceled",
]


class DataFilesError(PvaError):
    """psi-data-utils is unavailable, or a fetch failed."""


#: Registry directory suffix -> the Dataset CHOICE's display label, in
#: picker order.  A registry key's directory (everything before its
#: filename) matches a dataset when it equals this suffix outright
#: (``"example_datafiles"``) or ends with ``"/" + suffix`` (the MAS/PFSS
#: keys carry a run-identifying prefix directory ahead of it, and both
#: an HDF4 and an HDF5 publish of the same run share one suffix).
DATASET_LABELS: dict[str, str] = {
    "cor/mhd": "MAS corona",
    "hel/mhd": "MAS heliosphere",
    "cor/pfss": "PFSS",
    "cor/quantities_at_r0": "Quantities",
    "example_datafiles": "Examples",
}


@dataclass(frozen=True, slots=True)
class DataFile:
    """One selectable sample file: ``dataset`` (a :data:`DATASET_LABELS`
    label), ``name`` (the filename stem), and ``key`` (its full
    registry key -- what :func:`fetch_datafile` fetches)."""

    dataset: str
    name: str
    key: str


@dataclass(frozen=True, slots=True)
class Catalog:
    """Every Reader node's picker domains.

    Parameters
    ----------
    datasets : tuple of str
        The Dataset CHOICE's domain, in :data:`DATASET_LABELS` order;
        a label with no matching ``*.h5`` registry entries is omitted.
    files : dict of str to tuple of DataFile
        Each dataset label's files, in registry order.
    problem : str, optional
        Set instead of raising when the registry could not be read
        (:func:`catalog`) -- the node still constructs, with empty
        pickers, and :meth:`~_pva.base.nodes.readers._FileSourceMixin.
        download_key` surfaces this text.
    """

    datasets: tuple[str, ...]
    files: dict[str, tuple[DataFile, ...]]
    problem: str | None = None

    def names(self, dataset: str) -> tuple[str, ...]:
        """The file names (stems) under ``dataset``, in registry order;
        empty for an unknown or unpopulated dataset."""
        return tuple(f.name for f in self.files.get(dataset, ()))

    def key(self, dataset: str, name: str) -> str:
        """The registry key for ``(dataset, name)``.

        Raises
        ------
        ValidationError
            If the pair is not in the catalog.
        """
        for entry in self.files.get(dataset, ()):
            if entry.name == name:
                return entry.key
        raise ValidationError(f"no such data file: dataset {dataset!r}, file {name!r}")

    def run_datasets(self, pattern: str) -> tuple[str, ...]:
        """The datasets that are a whole run of one model: every entry's
        filename matches the directory-set ``pattern``
        (:func:`~_pva.base.patterns.pattern_var_regex`), in
        :attr:`datasets` order.  A dataset whose files carry no
        sequence number (PFSS, Quantities, Examples) is excluded."""
        regex = pattern_var_regex(pattern)
        return tuple(
            label
            for label in self.datasets
            if self.files.get(label)
            and all(
                regex.fullmatch(entry.key.rpartition("/")[2])
                for entry in self.files[label]
            )
        )

    def run_directory(self, dataset: str) -> str:
        """The one registry-relative directory (``"<run>/cor/mhd"``)
        holding every key of ``dataset``.

        Raises
        ------
        ValidationError
            If ``dataset`` is unknown or empty, or its keys span more
            than one directory.
        """
        entries = self.files.get(dataset, ())
        directories = {entry.key.rpartition("/")[0] for entry in entries}
        if not directories:
            raise ValidationError(f"no such dataset: {dataset!r}")
        if len(directories) > 1:
            raise ValidationError(
                f"dataset {dataset!r} spans several directories: "
                f"{', '.join(sorted(directories))}"
            )
        return directories.pop()

    def run_variables(self, dataset: str, pattern: str) -> tuple[str, ...]:
        """The sorted ``{var}`` captures of ``dataset``'s filenames under
        ``pattern``; files that do not match are skipped."""
        regex = pattern_var_regex(pattern)
        found = set()
        for entry in self.files.get(dataset, ()):
            match = regex.fullmatch(entry.key.rpartition("/")[2])
            if match:
                found.add(match.group("var"))
        return tuple(sorted(found))

    def run_key(self, dataset: str, var: str, pattern: str) -> str:
        """The registry key of ``var``'s file in ``dataset``.

        Raises
        ------
        ValidationError
            If no file of ``dataset`` carries ``var`` under ``pattern``.
        """
        regex = pattern_var_regex(pattern)
        for entry in self.files.get(dataset, ()):
            match = regex.fullmatch(entry.key.rpartition("/")[2])
            if match and match.group("var") == var:
                return entry.key
        raise ValidationError(f"no such variable in dataset {dataset!r}: {var!r}")


def build_catalog(keys: Iterable[str]) -> Catalog:
    """Group ``*.h5`` registry ``keys`` into a :class:`Catalog`.

    Pure: ``*.hdf`` entries and any directory not matching a
    :data:`DATASET_LABELS` suffix are silently dropped; a label with no
    surviving entries is omitted from :attr:`Catalog.datasets`
    entirely.
    """
    kept = [key for key in keys if key.endswith(".h5")]
    datasets: list[str] = []
    files: dict[str, tuple[DataFile, ...]] = {}
    for suffix, label in DATASET_LABELS.items():
        matched: list[DataFile] = []
        for key in kept:
            directory, _, filename = key.rpartition("/")
            if directory == suffix or directory.endswith("/" + suffix):
                matched.append(DataFile(label, filename[: -len(".h5")], key))
        if matched:
            datasets.append(label)
            files[label] = tuple(matched)
    return Catalog(tuple(datasets), files)


def registry_keys() -> tuple[str, ...]:
    """Every key in psi-data-utils' static-assets registry.

    Raises
    ------
    DataFilesError
        If ``psi_data`` is not installed, or its bundled registry file
        is missing (a frozen build without ``collect_all("psi_data")``).
    """
    try:
        from psi_data import _static_assets
    except (ImportError, FileNotFoundError) as exc:
        raise DataFilesError(f"psi-data-utils registry unavailable: {exc}") from exc
    return tuple(_static_assets.FETCHER.registry)


class _CatalogCache:
    """Holds the process-wide cached :class:`Catalog` (a class
    attribute rather than a module global + ``global`` statement,
    matching :class:`~_pva.base.settings._SettingsSingleton`); tests
    reset it via :func:`reset_catalog`."""

    instance: Catalog | None = None


def catalog() -> Catalog:
    """The process-wide, lazily built and cached :class:`Catalog`.

    Never raises: a :class:`DataFilesError` while reading the registry
    (missing ``psi_data``, missing registry file) is caught and
    reported as an empty catalog with :attr:`Catalog.problem` set,
    so a Reader node still constructs.
    """
    if _CatalogCache.instance is None:
        try:
            keys = registry_keys()
        except DataFilesError as exc:
            _CatalogCache.instance = Catalog((), {}, problem=str(exc))
        else:
            _CatalogCache.instance = build_catalog(keys)
    return _CatalogCache.instance


def reset_catalog() -> None:
    """Drop the cached :class:`Catalog` (tests; a psi_data install
    that only became available mid-process)."""
    _CatalogCache.instance = None


def default_data_directory() -> Path:
    """``$PSI_DATA_CACHE``, or psi-data-utils' own pooch cache
    (``pooch.os_cache("psi")``) when unset."""
    env = os.environ.get("PSI_DATA_CACHE")
    if env:
        return Path(env).expanduser()
    import pooch

    return Path(pooch.os_cache("psi")).expanduser()


def data_directory(settings: Settings) -> Path:
    """The download destination: ``settings["data.directory"]`` when
    non-blank, else :func:`default_data_directory`."""
    value = settings.get("data.directory")
    if isinstance(value, str) and value.strip():
        return Path(value.strip()).expanduser()
    return default_data_directory()


@dataclass(frozen=True, slots=True)
class FetchResult:
    """One :func:`fetch_datafile` outcome: the local ``path`` and
    whether a download actually ran (``False`` on a cache hit)."""

    path: Path
    downloaded: bool


class DownloadCanceled(Exception):
    """A download was stopped by its ``should_cancel`` callable.

    Deliberately not a :class:`DataFilesError`: a cancellation is a
    request being honored, not a failure."""


class _CancelHook:
    """Pooch's progress-object protocol (``total``, ``update``,
    ``reset``, ``close``) used as a cancellation point: the downloader
    calls :meth:`update` once per chunk, which raises
    :class:`DownloadCanceled` as soon as ``should_cancel`` is true."""

    def __init__(self, should_cancel: Callable[[], bool]) -> None:
        self._should_cancel = should_cancel
        self.total: int | None = None
        self.n = 0

    def update(self, n: int) -> None:
        self.n += n
        if self._should_cancel():
            raise DownloadCanceled()

    def reset(self) -> None:
        self.n = 0

    def close(self) -> None:
        pass


def _default_make_pooch(directory: PathLike, base_url: str, registry: dict[str, str]):
    import pooch

    return pooch.create(path=directory, base_url=base_url, registry=registry)


def fetch_datafile(
    key: str,
    *,
    directory: PathLike | None = None,
    make_pooch: Callable[[PathLike, str, dict[str, str]], Any] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> FetchResult:
    """Fetch one sample file by its full registry ``key``.

    Parameters
    ----------
    key : str
        A :meth:`Catalog.key` result.
    directory : path-like, optional
        The destination directory; defaults to
        :func:`default_data_directory`.  Resolving the live settings'
        :func:`data_directory` is the caller's job.
    make_pooch : callable, optional
        ``make_pooch(directory, base_url, registry) -> pooch.Pooch``;
        the test seam replacing :func:`pooch.create`.
    should_cancel : callable, optional
        Checked once per downloaded chunk; a true value aborts the
        download with :class:`DownloadCanceled`.  Pooch downloads into
        a temporary file and moves it into place only after a complete,
        hash-verified download, so an interrupted file leaves nothing
        behind under its real name.

    Returns
    -------
    FetchResult

    Raises
    ------
    ValidationError
        If ``key`` is not a known registry key (checked against
        :func:`catalog`, before ``pooch``/``psi_data`` are touched
        again).
    DataFilesError
        If ``psi_data``/``pooch`` are not installed, or the download
        itself fails.
    DownloadCanceled
        If ``should_cancel`` turned true mid-download.
    """
    cat = catalog()
    if not any(key == entry.key for entries in cat.files.values() for entry in entries):
        raise ValidationError(f"unknown data file key {key!r}")
    try:
        import pooch
        from psi_data import _static_assets
    except (ImportError, FileNotFoundError) as exc:
        raise DataFilesError(f"psi-data-utils is not installed: {exc}") from exc
    registry = dict(_static_assets.FETCHER.registry)
    dest = (
        Path(directory).expanduser()
        if directory is not None
        else default_data_directory()
    )
    builder = make_pooch if make_pooch is not None else _default_make_pooch
    pup = builder(dest, _static_assets.BASE_URL, registry)
    target = dest / key
    try:
        cached = target.is_file() and pooch.file_hash(str(target)) == registry.get(key)
        bar = _CancelHook(should_cancel) if should_cancel is not None else False
        fetched = pup.fetch(key, downloader=pooch.HTTPDownloader(progressbar=bar))
    except (OSError, ValueError) as exc:
        raise DataFilesError(f"download failed for {key}: {exc}") from exc
    return FetchResult(Path(fetched), downloaded=not cached)


def catalog_keys() -> tuple[str, ...]:
    """Every catalog registry key, in catalog order (dataset order,
    then file order within each dataset)."""
    cat = catalog()
    return tuple(
        entry.key for label in cat.datasets for entry in cat.files.get(label, ())
    )


#: Approximate total size of every catalog file.  The registry records
#: no sizes, so the figure was measured from the published files.
DOWNLOAD_ALL_SIZE_HINT = "about 2.1 GB"


@dataclass(frozen=True, slots=True)
class FetchAllResult:
    """One :func:`fetch_all_datafiles` outcome.

    ``downloaded`` and ``cached`` are the keys fetched over the network
    and the keys already present; ``failed`` pairs each failing key
    with its error text; ``canceled`` is set when the run stopped early
    on request; ``total`` is the number of catalog files."""

    downloaded: tuple[str, ...]
    cached: tuple[str, ...]
    failed: tuple[tuple[str, str], ...]
    canceled: bool
    total: int


def fetch_all_datafiles(
    directory: PathLike | None = None,
    *,
    on_file: Callable[[int, int, str, FetchResult | None, str | None], None]
    | None = None,
    should_cancel: Callable[[], bool] | None = None,
    make_pooch: Callable[[PathLike, str, dict[str, str]], Any] | None = None,
) -> FetchAllResult:
    """Fetch every catalog file into ``directory``, one at a time.

    Parameters
    ----------
    directory : path-like, optional
        The destination directory; see :func:`fetch_datafile`.
    on_file : callable, optional
        ``on_file(index, total, key, result, error)`` after every file
        (``index`` is 1-based); exactly one of ``result`` and ``error``
        is not ``None``.
    should_cancel : callable, optional
        Checked before each file and, through :func:`fetch_datafile`,
        at every chunk of the file in flight; a true value stops the
        run.  The interrupted key appears in neither ``downloaded``
        nor ``failed``.
    make_pooch : callable, optional
        Forwarded to :func:`fetch_datafile`.

    Returns
    -------
    FetchAllResult

    Raises
    ------
    DataFilesError
        If the catalog itself is unavailable.  A single failing file
        is recorded in :attr:`FetchAllResult.failed` and the run
        continues.
    """
    problem = catalog().problem
    if problem is not None:
        raise DataFilesError(problem)
    keys = catalog_keys()
    total = len(keys)
    downloaded: list[str] = []
    cached: list[str] = []
    failed: list[tuple[str, str]] = []
    canceled = False
    for index, key in enumerate(keys, start=1):
        if should_cancel is not None and should_cancel():
            canceled = True
            break
        result: FetchResult | None = None
        error: str | None = None
        try:
            result = fetch_datafile(
                key,
                directory=directory,
                make_pooch=make_pooch,
                should_cancel=should_cancel,
            )
        except DownloadCanceled:
            canceled = True
            break
        except DataFilesError as exc:
            error = str(exc)
            failed.append((key, error))
        else:
            (downloaded if result.downloaded else cached).append(key)
        if on_file is not None:
            on_file(index, total, key, result, error)
    return FetchAllResult(
        tuple(downloaded), tuple(cached), tuple(failed), canceled, total
    )

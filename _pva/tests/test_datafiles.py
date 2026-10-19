"""Tests for base/datafiles.py: every Reader node's psi-data-utils
catalog and fetch.

No test touches the network: :func:`~_pva.base.datafiles.registry_
keys` reads ``psi_data``'s bundled registry file, which is local
package data (no network call) -- some tests use the real one, others
replace it with :func:`monkeypatch.setattr` for full control; every
``fetch_datafile`` call injects a fake ``make_pooch`` double, so the
real ``pooch``/network path is never exercised.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

from _pva.base import datafiles
from _pva.base.datafiles import (
    DataFilesError,
    DownloadCanceled,
    build_catalog,
    catalog,
    data_directory,
    default_data_directory,
    catalog_keys,
    fetch_all_datafiles,
    fetch_datafile,
    reset_catalog,
)
from _pva.base.errors import ValidationError
from _pva.base.settings import Settings


@pytest.fixture(autouse=True)
def _fresh_catalog_cache():
    """Every test starts (and leaves) the module-wide catalog cache
    unbuilt, so a preceding test's monkeypatched registry can never
    leak into the next one."""
    reset_catalog()
    yield
    reset_catalog()


# ---------------------------------------------------------------------------
# build_catalog (pure)
# ---------------------------------------------------------------------------


def test_build_catalog_groups_h5_by_dataset_and_ignores_hdf_and_unknown():
    keys = [
        "run1/cor/mhd/br002.h5",
        "run1/cor/mhd/br002.hdf",  # dropped: HDF4 twin, not .h5
        "run2/cor/mhd/bp002.h5",
        "run1/cor/pfss/br.h5",
        "example_datafiles/chmap.h5",
        "some/unknown/dir/thing.h5",  # dropped: no matching dataset suffix
    ]
    cat = build_catalog(keys)
    assert cat.datasets == ("MAS corona", "PFSS", "Examples")
    assert cat.names("MAS corona") == ("br002", "bp002")
    assert cat.names("PFSS") == ("br",)
    assert cat.names("Examples") == ("chmap",)
    assert cat.problem is None
    # An empty input yields an empty catalog, not an error.
    assert build_catalog([]) == type(cat)((), {})


# ---------------------------------------------------------------------------
# Catalog queries
# ---------------------------------------------------------------------------


def test_catalog_names_and_key_round_trip_and_unknown_pair_raises():
    cat = build_catalog(
        ["run/cor/mhd/br002.h5", "run/cor/mhd/bp002.h5", "run/cor/pfss/br.h5"]
    )
    assert cat.names("MAS corona") == ("br002", "bp002")
    assert cat.key("MAS corona", "bp002") == "run/cor/mhd/bp002.h5"
    assert cat.names("no such dataset") == ()  # unknown dataset: empty, not an error
    with pytest.raises(ValidationError):
        cat.key("MAS corona", "no such file")
    with pytest.raises(ValidationError):
        cat.key("no such dataset", "br002")


# ---------------------------------------------------------------------------
# catalog() / reset_catalog()
# ---------------------------------------------------------------------------


def test_catalog_problem_when_registry_unavailable_and_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # sys.modules[name] = None makes `import name` raise ImportError
    # (documented import-system behavior) -- simulates psi_data not
    # being installed, offline and without touching the real package.
    monkeypatch.setitem(sys.modules, "psi_data", None)

    cat = catalog()
    assert cat.problem is not None
    assert cat.datasets == ()
    assert catalog() is cat  # cached: no re-import on a second call

    reset_catalog()
    monkeypatch.undo()  # restore the real psi_data before rebuilding
    rebuilt = catalog()
    assert rebuilt.problem is None
    assert rebuilt.datasets  # the real registry has entries


# ---------------------------------------------------------------------------
# data directory resolution
# ---------------------------------------------------------------------------


def test_default_data_directory_env_and_os_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    custom = tmp_path / "custom-cache"
    monkeypatch.setenv("PSI_DATA_CACHE", str(custom))
    assert default_data_directory() == custom

    monkeypatch.delenv("PSI_DATA_CACHE", raising=False)
    import pooch

    assert default_data_directory() == Path(pooch.os_cache("psi")).expanduser()


def test_data_directory_blank_whitespace_and_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("PSI_DATA_CACHE", raising=False)
    settings = Settings(tmp_path / "settings.yaml")

    assert data_directory(settings) == default_data_directory()

    settings.set("data.directory", "   ")  # whitespace-only counts as blank
    assert data_directory(settings) == default_data_directory()

    override = tmp_path / "override"
    settings.set("data.directory", str(override))
    assert data_directory(settings) == override


# ---------------------------------------------------------------------------
# fetch_datafile
# ---------------------------------------------------------------------------


def test_fetch_datafile_calls_injected_pooch_with_key_and_quiet_downloader(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_key = "example_datafiles/fake_calls.h5"
    monkeypatch.setattr(datafiles, "registry_keys", lambda: (fake_key,))
    reset_catalog()

    calls: dict[str, object] = {}

    class FakePup:
        def fetch(self, key: str, downloader: object = None) -> str:
            calls["key"] = key
            calls["downloader"] = downloader
            return str(tmp_path / key)

    def make_pooch(directory: object, base_url: str, registry: dict) -> FakePup:
        calls["directory"] = directory
        calls["base_url"] = base_url
        return FakePup()

    result = fetch_datafile(fake_key, directory=tmp_path, make_pooch=make_pooch)

    assert calls["key"] == fake_key
    assert calls["directory"] == tmp_path
    assert isinstance(calls["base_url"], str) and calls["base_url"]
    downloader = calls["downloader"]
    assert downloader.progressbar is False  # HTTPDownloader(progressbar=False)
    assert result.path == tmp_path / fake_key
    assert result.downloaded is True  # nothing on disk yet: not a cache hit


def test_fetch_datafile_cache_hit_reports_not_downloaded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from psi_data import _static_assets as sa

    key = "example_datafiles/fake_cache_hit.h5"
    data = b"pva sample content for the cache-hit test"
    digest = hashlib.sha256(data).hexdigest()
    monkeypatch.setitem(sa.FETCHER.registry, key, digest)
    reset_catalog()

    target = tmp_path / key
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)

    class FakePup:
        def fetch(self, k: str, downloader: object = None) -> str:
            return str(target)

    result = fetch_datafile(key, directory=tmp_path, make_pooch=lambda *a: FakePup())
    assert result.downloaded is False
    assert result.path == target


def test_fetch_datafile_errors_map_to_datafiles_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_key = "example_datafiles/fake_errors.h5"
    monkeypatch.setattr(datafiles, "registry_keys", lambda: (fake_key,))
    reset_catalog()

    class FailingPup:
        def fetch(self, key: str, downloader: object = None) -> str:
            raise OSError("network unreachable")

    with pytest.raises(DataFilesError, match="download failed"):
        fetch_datafile(fake_key, directory=tmp_path, make_pooch=lambda *a: FailingPup())


def test_fetch_datafile_unknown_key_raises_before_pooch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        datafiles, "registry_keys", lambda: ("example_datafiles/known.h5",)
    )
    reset_catalog()

    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("make_pooch must not be called for an unknown key")

    with pytest.raises(ValidationError):
        fetch_datafile("not/a/known/key.h5", directory=tmp_path, make_pooch=boom)


# ---------------------------------------------------------------------------
# catalog_keys / fetch_all_datafiles
# ---------------------------------------------------------------------------

_ALL_KEYS = (
    "run1/cor/mhd/br002.h5",
    "run1/cor/mhd/bp002.h5",
    "run1/cor/pfss/br.h5",
    "example_datafiles/chmap.h5",
)


def _install_keys(monkeypatch: pytest.MonkeyPatch, keys=_ALL_KEYS) -> None:
    monkeypatch.setattr(datafiles, "registry_keys", lambda: tuple(keys))
    reset_catalog()


class _AllPup:
    """A fake pooch fetching nothing; ``fail`` keys raise, ``hits`` keys
    look cached via the registry hash check."""

    def __init__(self, root: Path, fail=()) -> None:
        self.root = root
        self.fail = set(fail)

    def fetch(self, key: str, downloader: object = None) -> str:
        if key in self.fail:
            raise OSError("boom")
        return str(self.root / key)


def test_catalog_keys_follow_dataset_then_file_order(monkeypatch):
    _install_keys(monkeypatch)
    assert catalog_keys() == (
        "run1/cor/mhd/br002.h5",
        "run1/cor/mhd/bp002.h5",
        "run1/cor/pfss/br.h5",
        "example_datafiles/chmap.h5",
    )


def test_fetch_all_fetches_every_key_and_reports_each(monkeypatch, tmp_path):
    _install_keys(monkeypatch)
    calls: list[tuple] = []
    result = fetch_all_datafiles(
        tmp_path,
        make_pooch=lambda *a: _AllPup(tmp_path),
        on_file=lambda i, n, key, res, err: calls.append((i, n, key, res is not None, err)),
    )
    assert result.downloaded == catalog_keys()
    assert result.cached == () and result.failed == ()
    assert result.canceled is False and result.total == 4
    assert calls == [
        (1, 4, "run1/cor/mhd/br002.h5", True, None),
        (2, 4, "run1/cor/mhd/bp002.h5", True, None),
        (3, 4, "run1/cor/pfss/br.h5", True, None),
        (4, 4, "example_datafiles/chmap.h5", True, None),
    ]


def test_fetch_all_counts_cache_hits(monkeypatch, tmp_path):
    from psi_data import _static_assets as sa

    key = "example_datafiles/cached_one.h5"
    data = b"cached sample"
    monkeypatch.setitem(sa.FETCHER.registry, key, hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(datafiles, "registry_keys", lambda: (key, "example_datafiles/new.h5"))
    reset_catalog()
    (tmp_path / key).parent.mkdir(parents=True)
    (tmp_path / key).write_bytes(data)
    result = fetch_all_datafiles(tmp_path, make_pooch=lambda *a: _AllPup(tmp_path))
    assert result.cached == (key,)
    assert result.downloaded == ("example_datafiles/new.h5",)


def test_fetch_all_records_failure_and_continues(monkeypatch, tmp_path):
    _install_keys(monkeypatch)
    bad = "run1/cor/mhd/bp002.h5"
    seen: list[str | None] = []
    result = fetch_all_datafiles(
        tmp_path,
        make_pooch=lambda *a: _AllPup(tmp_path, fail=[bad]),
        on_file=lambda i, n, key, res, err: seen.append(err),
    )
    assert len(result.downloaded) == 3
    assert [k for k, _m in result.failed] == [bad]
    assert "download failed" in result.failed[0][1]
    assert seen[1] is not None and seen[0] is None and seen[3] is None


def test_fetch_all_cancel_before_second_file(monkeypatch, tmp_path):
    _install_keys(monkeypatch)
    count = {"n": 0}

    def should_cancel() -> bool:
        count["n"] += 1
        return count["n"] > 1

    result = fetch_all_datafiles(
        tmp_path, should_cancel=should_cancel, make_pooch=lambda *a: _AllPup(tmp_path)
    )
    assert result.canceled is True
    assert result.downloaded == ("run1/cor/mhd/br002.h5",)
    assert result.total == 4


def test_fetch_all_raises_when_catalog_unavailable(monkeypatch, tmp_path):
    def broken():
        raise DataFilesError("registry gone")

    monkeypatch.setattr(datafiles, "registry_keys", broken)
    reset_catalog()
    with pytest.raises(DataFilesError, match="registry gone"):
        fetch_all_datafiles(tmp_path)


class _ChunkPup:
    """A fake pup whose fetch drives the downloader's progress object
    the way pooch's HTTPDownloader does."""

    def __init__(self, root: Path, chunks: int = 5, on_chunk=None) -> None:
        self.root = root
        self.chunks = chunks
        self.on_chunk = on_chunk

    def fetch(self, key: str, downloader: object = None) -> str:
        bar = downloader.progressbar
        bar.total = self.chunks * 10
        for i in range(self.chunks):
            if self.on_chunk is not None:
                self.on_chunk(i)
            bar.update(10)
        return str(self.root / key)


def test_fetch_datafile_cancel_raises_once_flag_flips(monkeypatch, tmp_path):
    key = "example_datafiles/slow.h5"
    monkeypatch.setattr(datafiles, "registry_keys", lambda: (key,))
    reset_catalog()
    flag = {"stop": False}
    pup = _ChunkPup(tmp_path, on_chunk=lambda i: flag.update(stop=(i == 2)))
    with pytest.raises(DownloadCanceled):
        fetch_datafile(
            key,
            directory=tmp_path,
            make_pooch=lambda *a: pup,
            should_cancel=lambda: flag["stop"],
        )


def test_fetch_datafile_cancel_never_flipping_completes(monkeypatch, tmp_path):
    key = "example_datafiles/quick.h5"
    monkeypatch.setattr(datafiles, "registry_keys", lambda: (key,))
    reset_catalog()
    result = fetch_datafile(
        key,
        directory=tmp_path,
        make_pooch=lambda *a: _ChunkPup(tmp_path),
        should_cancel=lambda: False,
    )
    assert result.downloaded is True


def test_fetch_all_mid_file_cancel_leaves_key_in_neither_list(monkeypatch, tmp_path):
    _install_keys(monkeypatch)
    seen = {"files": 0}

    class Pup(_ChunkPup):
        def fetch(self, key, downloader=None):
            seen["files"] += 1
            if seen["files"] == 2:
                self.on_chunk = lambda i: flag.update(stop=(i == 1))
            return super().fetch(key, downloader)

    flag = {"stop": False}
    result = fetch_all_datafiles(
        tmp_path,
        should_cancel=lambda: flag["stop"],
        make_pooch=lambda *a: Pup(tmp_path),
    )
    second = "run1/cor/mhd/bp002.h5"
    assert result.canceled is True
    assert result.downloaded == ("run1/cor/mhd/br002.h5",)
    assert second not in result.downloaded + result.cached
    assert second not in [k for k, _m in result.failed]


# ---------------------------------------------------------------------------
# run helpers
# ---------------------------------------------------------------------------

_RUN_PATTERN = "{var}{seq:03d}.h5"

_RUN_KEYS = (
    "runA/cor/mhd/rho002.h5",
    "runA/cor/mhd/br002.h5",
    "runA/hel/mhd/vr002.h5",
    "runA/cor/pfss/br.h5",
    "runA/cor/quantities_at_r0/q.h5",
    "example_datafiles/chmap.h5",
)


def test_run_datasets_exclude_unsequenced_datasets():
    cat = build_catalog(_RUN_KEYS)
    assert cat.run_datasets(_RUN_PATTERN) == ("MAS corona", "MAS heliosphere")


def test_run_directory_is_unique_or_raises():
    cat = build_catalog(_RUN_KEYS)
    assert cat.run_directory("MAS corona") == "runA/cor/mhd"
    assert cat.run_directory("MAS heliosphere") == "runA/hel/mhd"
    split = build_catalog(("runA/cor/mhd/br002.h5", "runB/cor/mhd/br002.h5"))
    with pytest.raises(ValidationError, match="several directories"):
        split.run_directory("MAS corona")
    with pytest.raises(ValidationError, match="no such dataset"):
        cat.run_directory("Nope")


def test_run_variables_are_sorted_captures():
    cat = build_catalog(_RUN_KEYS)
    assert cat.run_variables("MAS corona", _RUN_PATTERN) == ("br", "rho")
    assert cat.run_variables("MAS heliosphere", _RUN_PATTERN) == ("vr",)
    assert cat.run_variables("Nope", _RUN_PATTERN) == ()


def test_run_key_resolves_a_variable_or_raises():
    cat = build_catalog(_RUN_KEYS)
    assert cat.run_key("MAS corona", "rho", _RUN_PATTERN) == "runA/cor/mhd/rho002.h5"
    with pytest.raises(ValidationError, match="no such variable"):
        cat.run_key("MAS corona", "vr", _RUN_PATTERN)

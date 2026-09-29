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
    build_catalog,
    catalog,
    data_directory,
    default_data_directory,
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

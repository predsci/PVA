"""Shared pytest fixtures for ``_pva/tests``.

Real-data / network discovery fixtures: :func:`real_mas_file`,
:func:`real_mas_triplet`, :func:`network_enabled`.  Each is a thin,
single home for logic that used to be duplicated (as a module-level
``_find_real_...`` helper run at import time) across ``test_reader.py``
/ ``test_tracer.py`` / ``test_spacecraft.py``; every one
``pytest.skip``\\s with a reason instead of leaving the caller to build
its own ``skipif``.

GUI / engine-double fixtures: :func:`offscreen_qapp` (an ungated
offscreen ``QApplication`` for pyvista-free widget modules),
:func:`qapp` (an offscreen ``QApplication``, gated, opt-in --
``_pva.app`` / pyvista-importing tests), :func:`applied_chrome` (the
``chrome_qss()``/``build_palette()``/``Fusion`` chrome applied to
:func:`offscreen_qapp`, restored on teardown), :func:`synthetic_mas_br`
(a synthetic MAS ``br`` field file), :func:`fake_tracer`
(``FakeTracerMP`` monkeypatched into the tracer engine module),
:func:`stub_engine` (a fresh :class:`~_pva.tests.helpers.StubEngine`),
:func:`restore_style` (snapshot/restore the live ``views.style``
tables), :func:`sonification` (the sonification feature switched on;
an autouse fixture resets the feature cache around every test).  The
markers they pair with (``realdata``, ``network``, ``gui``) are declared in ``pyproject.toml``.

Plain (non-fixture) test doubles and payload factories live in
``helpers.py`` alongside this file.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import psi_io
import pytest

from _pva.base import custom_colormaps
from _pva.base.features import SONIFICATION_ENV, reset_feature_cache
from _pva.base.opacity_functions import clear_overlay, set_library
from _pva.tests.helpers import (
    MAS_F,
    MAS_P,
    MAS_R,
    MAS_T,
    FakeTracerMP,
    StubEngine,
    write_mas_file,
)


def pytest_configure(config: pytest.Config) -> None:
    """Isolate the whole session from the caller's PVA home and
    sonification switch before any test module is collected, so
    import-time listings of the stock files (parametrized ids) see the
    default, feature-off world."""
    os.environ["PVA_HOME"] = tempfile.mkdtemp(prefix="pva-test-home-")
    os.environ.pop(SONIFICATION_ENV, None)
    reset_feature_cache()


@pytest.fixture(autouse=True)
def pva_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Point ``PVA_HOME`` at a fresh ``tmp_path`` subdirectory for every
    test (autouse) -- tests must never touch the real PVA home.  The
    process-wide opacity-function and colormap libraries and session
    overlays are reset around each test so none leaks a store loaded
    from another home."""
    home = tmp_path / "pva_home"
    monkeypatch.setenv("PVA_HOME", str(home))
    set_library(None)
    clear_overlay()
    custom_colormaps.set_library(None)
    custom_colormaps.clear_overlay()
    yield home
    set_library(None)
    clear_overlay()
    custom_colormaps.set_library(None)
    custom_colormaps.clear_overlay()


@pytest.fixture(autouse=True)
def _reset_features():
    """Forget the process-wide feature-switch answers around every test
    so one test's environment never leaks into the next."""
    reset_feature_cache()
    yield
    reset_feature_cache()


@pytest.fixture
def sonification(monkeypatch: pytest.MonkeyPatch):
    """Turn the sonification feature on for the test: the Sonification
    menu entries, acceptor rows, Audio pane and Speaker demand root
    exist only while it is on."""
    monkeypatch.setenv(SONIFICATION_ENV, "1")
    reset_feature_cache()
    yield
    reset_feature_cache()


#: Local directories real MAS sample data might live under, in the
#: order they are searched.  ``PVA_MAS_DATA`` (when set) is checked
#: first so a developer/CI machine can point at an arbitrary cache;
#: ``PSI_DATA_CACHE`` (psi-data-utils' own cache override, ``base/
#: datafiles.py``'s ``default_data_directory``) is checked next, then
#: these two defaults -- psi-data-utils' pooch cache is named "psi",
#: not "psi_data".
_CACHE_ROOTS: tuple[str, ...] = (
    "~/Library/Caches/psi",
    "~/.cache/psi",
)


def _candidate_roots() -> list[Path]:
    roots: list[Path] = []
    env = os.environ.get("PVA_MAS_DATA")
    if env:
        roots.append(Path(env))
    cache_env = os.environ.get("PSI_DATA_CACHE")
    if cache_env:
        roots.append(Path(cache_env))
    roots.extend(Path(root).expanduser() for root in _CACHE_ROOTS)
    return roots


@pytest.fixture()
def real_mas_file() -> str:
    """Path to a real MAS ``br`` field file, or skip (marker: realdata).

    Searches ``PVA_MAS_DATA`` (if set), then ``PSI_DATA_CACHE`` (if
    set), then the usual local psi-data-utils cache directories, for a
    ``br002*`` file.
    """
    for root in _candidate_roots():
        if not root.is_dir():
            continue
        for pattern in ("**/*br002*.h5", "**/br*.h5", "**/*br002*.hdf"):
            found = sorted(root.glob(pattern))
            if found:
                return str(found[0])
    pytest.skip(
        "no real MAS data found; set PVA_MAS_DATA to a directory "
        "containing a br002*.h5 file"
    )


@pytest.fixture()
def real_mas_triplet() -> dict[str, str]:
    """Paths to real ``br``/``bt``/``bp`` field files, or skip
    (marker: realdata).

    Same search as :func:`real_mas_file`, requiring all three
    components to be found under one root.
    """
    for root in _candidate_roots():
        if not root.is_dir():
            continue
        found: dict[str, str] = {}
        for name in ("br", "bt", "bp"):
            hits = sorted(root.glob(f"**/{name}002*.h5")) or sorted(
                root.glob(f"**/{name}*.h5")
            )
            if hits:
                found[name] = str(hits[0])
        if len(found) == 3:
            return found
    pytest.skip(
        "no real MAS br/bt/bp field triplet found; set PVA_MAS_DATA to "
        "a directory containing all three"
    )


@pytest.fixture()
def network_enabled() -> None:
    """Gate a test that touches a live network service (marker:
    network); skips unless ``PVA_NETWORK_TESTS=1``."""
    if not os.getenv("PVA_NETWORK_TESTS"):
        pytest.skip("live network test; set PVA_NETWORK_TESTS=1 to run")


@pytest.fixture()
def offscreen_qapp():
    """An ungated, offscreen ``QApplication``.

    Unlike :func:`qapp` below, this is never skipped: safe for modules
    that do not import pyvista (``views/menus.py``, ``views/settings.py``,
    ``views/session_ui.py`` -- *not* ``controllers/*``, which pulls in
    pyvista transitively through the base node modules it imports for
    registry population) -- constructing widgets from a pyvista-free
    module under an offscreen ``QApplication`` does not hit the dual-Qt
    segfault the gated :func:`qapp` fixture guards against.  Hoisted
    from ``test_canvas.py``'s former local ``_offscreen_qapp`` (same
    body) so every such module can share it.  Never import ``_pva.app``
    or pyvista in a test using this fixture.
    """
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture()
def applied_chrome(offscreen_qapp):
    """The Shibui dark chrome (:func:`~_pva.views.style.apply_chrome`)
    applied to :func:`offscreen_qapp`, restored on teardown.

    Snapshots and restores the app's stylesheet, palette, style name,
    and font so a test that runs :func:`~_pva.views.style.apply_chrome`
    (Fusion + the chrome QSS + the chrome palette + the bundled
    app-wide font, :func:`~_pva.views.style.load_app_fonts`) never
    leaks into a test that runs later in the same process -- the whole
    point of an ungated, always-on fixture is that test order must not
    matter.
    """
    from _pva.views.style import apply_chrome

    app = offscreen_qapp
    saved_sheet = app.styleSheet()
    saved_palette = app.palette()
    saved_style_name = app.style().objectName()
    saved_font = app.font()
    apply_chrome(app)
    yield app
    app.setStyleSheet(saved_sheet)
    app.setPalette(saved_palette)
    app.setStyle(saved_style_name)
    app.setFont(saved_font)


@pytest.fixture()
def qapp():
    """An offscreen ``QApplication`` (marker: gui); skips unless
    ``PVA_GUI_TESTS=1``.

    Sets ``QT_QPA_PLATFORM=offscreen`` before constructing the
    application so widget construction does not need a real display.
    Replaces the six copy-pasted ``_skip_unless_qapplication``
    staticmethods and the inline gate in ``test_app.py``.
    """
    if not os.getenv("PVA_GUI_TESTS"):
        pytest.skip("needs a running QApplication (set PVA_GUI_TESTS=1)")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    return app


@pytest.fixture()
def synthetic_mas_br(tmp_path: Path) -> Path:
    """Path to a synthetic MAS ``br`` field file (name-parseable,
    half-mesh r) written under ``tmp_path`` via psi_io -- no real MAS
    data needed."""
    path = tmp_path / "br002001.h5"
    psi_io.wrhdf_3d(
        str(path),
        MAS_R,
        MAS_T,
        MAS_P,
        np.ascontiguousarray(np.transpose(MAS_F)),
    )
    return path


@pytest.fixture()
def synthetic_mas_dir(tmp_path: Path) -> Path:
    """A directory of synthetic MAS ``br`` sequence files (directory
    sets): ``br000001.h5``..``br000003.h5`` under the
    default ``"{var}{seq:06d}.h5"`` pattern, each written via
    :func:`~_pva.tests.helpers.write_mas_file` with a distinct
    ``scale`` (1.0, 2.0, 3.0) so a blended read has something to
    actually blend -- no real MAS data needed."""
    directory = tmp_path / "mas_dir"
    directory.mkdir()
    for seq, scale in enumerate((1.0, 2.0, 3.0), start=1):
        write_mas_file(directory / f"br{seq:06d}.h5", scale=scale)
    return directory


@pytest.fixture()
def fake_tracer(monkeypatch: pytest.MonkeyPatch) -> type[FakeTracerMP]:
    """``FakeTracerMP`` monkeypatched into the tracer engine module."""
    from _pva.base.engines import tracer as tracer_mod

    FakeTracerMP.instances = []
    monkeypatch.setattr(tracer_mod, "TracerMP", FakeTracerMP)
    return FakeTracerMP


@pytest.fixture()
def stub_engine() -> StubEngine:
    """A fresh :class:`~_pva.tests.helpers.StubEngine`."""
    return StubEngine()


@pytest.fixture()
def restore_plotter_theme():
    """Snapshot and restore every curated pyvista theme field
    (``_pva.base.plotter_theme.PLOTTER_SPECS``) on ``pv.global_theme``
    around a test.

    Shared by ``test_plotter_theme.py``, ``test_plotter_page.py``,
    ``test_settings_dialog.py``, and ``test_viewport.py`` -- all of
    which mutate the live ``pv.global_theme`` singleton (through
    :func:`~_pva.base.plotter_theme.set_plotter_value`) and need the
    same teardown, so a test never leaks into one that runs later in
    the same process.
    """
    from _pva.base import plotter_theme as pt

    pt._capture_defaults()  # ensure the shipped-defaults cache exists
    import pyvista as pv

    before = {
        spec.key: pt.theme_get(pv.global_theme, spec.key) for spec in pt.PLOTTER_SPECS
    }
    yield
    for key, value in before.items():
        pt.theme_set(pv.global_theme, key, value)


@pytest.fixture()
def settings():
    """A fresh, isolated process-wide :class:`~_pva.base.settings.
    Settings` singleton around a test: resets ``get_settings``'s module
    singleton to a clean, unsaved instance before yielding it and again
    on teardown, so a key a test sets (``units.angle``/``units.length``,
    e.g.) never leaks into one that runs later in the same process.
    """
    from _pva.base import settings as settings_mod

    settings_mod._SettingsSingleton.instance = None
    try:
        yield settings_mod.get_settings()
    finally:
        settings_mod._SettingsSingleton.instance = None


@pytest.fixture()
def restore_style():
    """Snapshot and restore every mutable style table -- every
    ``style._SCHEMA`` entry (family/currency/badge/severity colors,
    metrics, fonts, canvas colors, edges, feedback, app) plus the
    ``[colors]`` scalars -- around a test.

    Shared by ``test_style.py``, ``test_viewport.py``, and
    ``test_canvas.py`` -- all three mutate the live ``style`` module
    tables and need the same teardown.
    """
    from _pva.views import style

    tables = {name: dict(table) for name, table in style._SCHEMA.items()}
    scalars = {attr: getattr(style, attr) for attr in style._SCALAR_SCHEMA.values()}
    yield
    for name, saved in tables.items():
        table = style._SCHEMA[name]
        table.clear()
        table.update(saved)
    for attr, value in scalars.items():
        setattr(style, attr, value)

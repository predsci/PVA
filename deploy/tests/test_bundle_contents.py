"""Tests that the built bundle actually carries its data payload.

Other bash-behavior and icon-rendering checks would not catch
``collect_data_files('_pva', ...)`` silently returning ``[]`` at build
time -- PyInstaller only *warned* ("skipping data collection for
module '_pva' as it is not a package") rather than failing, and the
resulting bundle launched fine (the stock groups just did not load
from the Groups menu). These tests close that gap: one inspects a
built bundle on disk, the other exercises the spec's data-collection
logic directly, without a build.
"""

from __future__ import annotations

import plistlib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

#: One build per selected --arch/--variant lands at
#: pva-deploy/<arch>-<variant>/dist/PVA.app.
#: Parametrized over whatever has actually been built; skipped (empty
#: parametrize) when none have.
DIST_APPS = sorted(REPO_ROOT.glob("pva-deploy/*/dist/PVA.app"))

#: The stock groups nest (base/stock_groups/Readers/...) -- rglob
#: walks the whole tree, not just its root.
EXPECTED_PYVT_NAMES = {
    p.name for p in (REPO_ROOT / "_pva" / "base" / "stock_groups").rglob("*.pyvt")
}

#: The stock project templates nest too (base/stock_templates/
#: Examples/...) -- same rglob treatment, distinct extension.
EXPECTED_PYV_NAMES = {
    p.name for p in (REPO_ROOT / "_pva" / "base" / "stock_templates").rglob("*.pyv")
}

#: The bundled Roboto Condensed variable TTFs (load_app_fonts()'s
#: asset pair) -- OFL.txt travels alongside them but is a license
#: text, not something the running app loads, so it is not pinned in
#: the built bundle here.
EXPECTED_TTF_NAMES = {
    p.name for p in (REPO_ROOT / "_pva" / "views" / "fonts").glob("*.ttf")
}

#: The bundled PSI color palette .dat files (base/colormaps.py's
#: _psi_category() reads these at catalog-build time) -- flat
#: directory, README.md alongside them is not something the running
#: app loads, so it is not pinned in the built bundle here.
EXPECTED_PSI_PALETTE_NAMES = {
    p.name for p in (REPO_ROOT / "_pva" / "base" / "psi_palettes").glob("*.dat")
}


@pytest.mark.parametrize(
    "dist_app", DIST_APPS, ids=[p.parent.parent.name for p in DIST_APPS]
)
def test_bundle_contains_stock_templates_and_bundle_id(dist_app):
    assert EXPECTED_PYVT_NAMES, "no .pyvt fixtures found under _pva/base/stock_groups"
    assert EXPECTED_PYV_NAMES, "no .pyv fixtures found under _pva/base/stock_templates"

    found_names = {p.name for p in dist_app.rglob("*.pyvt")}
    missing = EXPECTED_PYVT_NAMES - found_names
    assert not missing, (
        f"stock group(s) missing from the bundle: {sorted(missing)} "
        f"(searched all of {dist_app})"
    )

    found_pyv_names = {p.name for p in dist_app.rglob("*.pyv")}
    missing_pyv = EXPECTED_PYV_NAMES - found_pyv_names
    assert not missing_pyv, (
        f"stock project template(s) missing from the bundle: {sorted(missing_pyv)} "
        f"(searched all of {dist_app})"
    )

    # The Audio pane's playback needs Qt's multimedia plugins in the
    # bundle (macOS only; the Linux AppImage test below has its own
    # layout).
    assert list(dist_app.rglob("plugins/multimedia")), (
        f"Qt multimedia plugins missing from the bundle (searched all of {dist_app})"
    )

    assert list(dist_app.rglob("chrome.qss")), (
        f"views/chrome.qss missing from the bundle (searched all of {dist_app})"
    )
    assert list(dist_app.rglob("logo.png")), (
        f"views/logo.png missing from the bundle (searched all of {dist_app})"
    )

    if EXPECTED_TTF_NAMES:
        found_ttf_names = {p.name for p in dist_app.rglob("*.ttf")}
        missing_ttf = EXPECTED_TTF_NAMES - found_ttf_names
        assert not missing_ttf, (
            f"font(s) missing from the bundle: {sorted(missing_ttf)} "
            f"(searched all of {dist_app})"
        )

    assert EXPECTED_PSI_PALETTE_NAMES, "no .dat fixtures found under _pva/base/psi_palettes"
    found_psi_names = {p.name for p in dist_app.rglob("*.dat")}
    missing_psi = EXPECTED_PSI_PALETTE_NAMES - found_psi_names
    assert not missing_psi, (
        f"PSI palette(s) missing from the bundle: {sorted(missing_psi)} "
        f"(searched all of {dist_app})"
    )

    ffmpeg_path = dist_app / "Contents" / "Frameworks" / "ffmpeg"
    assert ffmpeg_path.is_file(), f"bundled ffmpeg missing: {ffmpeg_path}"
    assert list(ffmpeg_path.parent.glob("libavcodec*")), (
        f"ffmpeg's own libav* dependencies missing beside {ffmpeg_path}"
    )

    info_plist_path = dist_app / "Contents" / "Info.plist"
    assert info_plist_path.is_file(), f"missing {info_plist_path}"
    with info_plist_path.open("rb") as f:
        info = plistlib.load(f)
    assert info.get("CFBundleIdentifier") == "com.predsci.pva"
    assert str(info.get("NSHumanReadableCopyright", "")).startswith("©")

    # The plist floor tracks the folder's variant token (<arch>-<variant>).
    variant = dist_app.parent.parent.name.rsplit("-", 1)[-1]
    expected_floor = {"macos12": "12.0", "macos15": "15.0"}.get(variant)
    if expected_floor is not None:
        assert info.get("LSMinimumSystemVersion") == expected_floor

    # File associations: a .pyv opens directly, an .hdf/.h5 seeds the
    # First Axis Slice template (_pva/views/launch.py owns the runtime side).
    doc_types = info.get("CFBundleDocumentTypes") or []
    doc_type_names = {entry.get("CFBundleTypeName") for entry in doc_types}
    assert "PVA Session" in doc_type_names
    assert "HDF Data File" in doc_type_names

    exported_types = info.get("UTExportedTypeDeclarations") or []
    session_type = next(
        (
            entry
            for entry in exported_types
            if entry.get("UTTypeIdentifier") == "com.predsci.pva.session"
        ),
        None,
    )
    assert session_type is not None, (
        f"com.predsci.pva.session missing from UTExportedTypeDeclarations: {exported_types}"
    )
    extensions = session_type.get("UTTypeTagSpecification", {}).get(
        "public.filename-extension", []
    )
    assert "pyv" in extensions


#: Linux twin of the above -- one build.sh run per selected --arch lands
#: at pva-deploy-linux/<arch>/dist/PVA (the onedir COLLECT() output;
#: no Info.plist/bundle id on Linux). Parametrized over whatever has
#: actually been built; skipped (empty parametrize) when none have.
LINUX_DIST_DIRS = sorted(REPO_ROOT.glob("pva-deploy-linux/*/dist/PVA"))


@pytest.mark.parametrize(
    "linux_dist_app", LINUX_DIST_DIRS, ids=[p.parent.parent.name for p in LINUX_DIST_DIRS]
)
def test_linux_bundle_contains_data_payload(linux_dist_app):
    assert EXPECTED_PYVT_NAMES, "no .pyvt fixtures found under _pva/base/stock_groups"
    assert EXPECTED_PYV_NAMES, "no .pyv fixtures found under _pva/base/stock_templates"

    found_names = {p.name for p in linux_dist_app.rglob("*.pyvt")}
    missing = EXPECTED_PYVT_NAMES - found_names
    assert not missing, (
        f"stock group(s) missing from the bundle: {sorted(missing)} "
        f"(searched all of {linux_dist_app})"
    )

    found_pyv_names = {p.name for p in linux_dist_app.rglob("*.pyv")}
    missing_pyv = EXPECTED_PYV_NAMES - found_pyv_names
    assert not missing_pyv, (
        f"stock project template(s) missing from the bundle: {sorted(missing_pyv)} "
        f"(searched all of {linux_dist_app})"
    )

    assert list(linux_dist_app.rglob("chrome.qss")), (
        f"views/chrome.qss missing from the bundle (searched all of {linux_dist_app})"
    )
    assert list(linux_dist_app.rglob("logo.png")), (
        f"views/logo.png missing from the bundle (searched all of {linux_dist_app})"
    )

    if EXPECTED_TTF_NAMES:
        found_ttf_names = {p.name for p in linux_dist_app.rglob("*.ttf")}
        missing_ttf = EXPECTED_TTF_NAMES - found_ttf_names
        assert not missing_ttf, (
            f"font(s) missing from the bundle: {sorted(missing_ttf)} "
            f"(searched all of {linux_dist_app})"
        )

    assert EXPECTED_PSI_PALETTE_NAMES, "no .dat fixtures found under _pva/base/psi_palettes"
    found_psi_names = {p.name for p in linux_dist_app.rglob("*.dat")}
    missing_psi = EXPECTED_PSI_PALETTE_NAMES - found_psi_names
    assert not missing_psi, (
        f"PSI palette(s) missing from the bundle: {sorted(missing_psi)} "
        f"(searched all of {linux_dist_app})"
    )

    ffmpeg_path = linux_dist_app / "_internal" / "ffmpeg"
    assert ffmpeg_path.is_file(), f"bundled ffmpeg missing: {ffmpeg_path}"
    assert list(ffmpeg_path.parent.glob("libavcodec*")), (
        f"ffmpeg's own libav* dependencies missing beside {ffmpeg_path}"
    )


def test_collect_all_packages_includes_psi_data():
    """``psi_data``'s bundled ``registry/registry.txt`` is loaded at
    import time (``base/datafiles.py``'s ``registry_keys``) -- without
    ``collect_all("psi_data")`` a frozen build would ship without it,
    and a Reader node's Download picker would be permanently empty."""
    spec_text = (REPO_ROOT / "deploy" / "pva.spec").read_text()
    assert '"psi_data"' in spec_text


def test_pva_spec_bundles_qt_multimedia():
    """The Audio pane imports ``PySide6.QtMultimedia`` lazily, so the
    spec names it explicitly for PyInstaller's import walk."""
    spec_text = (REPO_ROOT / "deploy" / "pva.spec").read_text()
    hidden = next(
        ln for ln in spec_text.splitlines() if ln.startswith("hiddenimports =")
    )
    assert '"PySide6.QtMultimedia"' in hidden


def test_pva_spec_declares_document_types():
    """Always-on (no built app needed), grep-style twin of
    ``test_pva_entry.py``'s source checks: the file-associations plist
    additions are present in the checked-in spec regardless of whether
    a bundle has actually been built."""
    spec_text = (REPO_ROOT / "deploy" / "pva.spec").read_text()
    assert "CFBundleDocumentTypes" in spec_text
    assert "com.predsci.pva.session" in spec_text
    assert '"pyv"' in spec_text


def test_pva_spec_declares_human_readable_copyright():
    """The bundle's Info.plist carries the copyright line (read from
    ``_pva.__copyright__``, so the spec and the About window agree)."""
    spec_text = (REPO_ROOT / "deploy" / "pva.spec").read_text()
    assert "NSHumanReadableCopyright" in spec_text
    assert "_pva import __copyright__" in spec_text


def test_collect_all_packages_includes_cmap():
    """``cmap``'s ``data/`` catalog (every colormap record the picker,
    ``views/editors.py``'s ``QColormapComboBox`` editor, resolves names
    against) is not ``.py`` either -- same missing-data-file risk as
    ``psi_data`` above."""
    spec_text = (REPO_ROOT / "deploy" / "pva.spec").read_text()
    assert '"cmap"' in spec_text


def test_pva_spec_bundles_the_env_ffmpeg():
    """Grep-style twin of the built-bundle ffmpeg checks above: the
    env's own ffmpeg binary is added to ``binaries`` explicitly, and
    the spec refuses to build against anything but the LGPL package
    build."""
    spec_text = (REPO_ROOT / "deploy" / "pva.spec").read_text()
    assert '"bin", "ffmpeg"' in spec_text
    assert "lgpl_" in spec_text
    assert "binaries.append" in spec_text


def test_env_recipes_pin_lgpl_ffmpeg():
    """Both the dev and deploy conda recipes pin the LGPL ffmpeg build
    -- the deploy recipe is what ``deploy/pva.spec`` actually bundles,
    and the dev recipe keeps the two envs' behavior matched."""
    root_env_text = (REPO_ROOT / "environment.yml").read_text()
    deploy_env_text = (REPO_ROOT / "deploy" / "environment.yml").read_text()
    macos12_env_text = (REPO_ROOT / "deploy" / "environment-macos12.yml").read_text()
    assert "ffmpeg=*=lgpl*" in root_env_text
    assert "ffmpeg=*=lgpl*" in deploy_env_text
    assert "ffmpeg=*=lgpl*" in macos12_env_text


def _recipe_lines(path: Path) -> list[str]:
    """Recipe lines with comments stripped and blank lines dropped."""
    lines = []
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if line.strip():
            lines.append(line)
    return lines


def test_env_recipes_differ_only_in_pyside6_pin():
    """The macos12 recipe is a hand-synced twin of the macos15 one: only
    the env name and the pyside6 pin may differ."""
    current = _recipe_lines(REPO_ROOT / "deploy" / "environment.yml")
    legacy = _recipe_lines(REPO_ROOT / "deploy" / "environment-macos12.yml")
    assert len(current) == len(legacy)
    differing = [(a, b) for a, b in zip(current, legacy) if a != b]
    assert differing == [
        ("name: pyvisual-apps-deploy", "name: pyvisual-apps-deploy-macos12"),
        ("    - pyside6==6.11.1", "    - pyside6==6.9.3"),
    ]


def test_env_recipes_agree_on_pyvista_and_vtk_pins():
    """pyvista and vtk are pinned identically in the dev recipe and both
    deploy recipes, so every env and bundle renders with the same stack."""
    recipes = [
        REPO_ROOT / "environment.yml",
        REPO_ROOT / "deploy" / "environment.yml",
        REPO_ROOT / "deploy" / "environment-macos12.yml",
    ]
    pins = []
    for path in recipes:
        lines = _recipe_lines(path)
        found = sorted(
            line.strip() for line in lines if line.strip().startswith(("- pyvista==", "- vtk=="))
        )
        assert len(found) == 2, f"{path}: expected a pyvista and a vtk pin, got {found}"
        pins.append(found)
    assert pins[0] == pins[1] == pins[2]


def test_spec_reads_min_macos_from_env():
    spec_text = (REPO_ROOT / "deploy" / "pva.spec").read_text()
    assert 'os.environ.get("PVA_MIN_MACOS"' in spec_text
    assert '"LSMinimumSystemVersion": PVA_MIN_MACOS' in spec_text
    assert '"LSMinimumSystemVersion": "1' not in spec_text


try:
    import PyInstaller  # noqa: F401

    _HAS_PYINSTALLER = True
except ImportError:
    _HAS_PYINSTALLER = False


@pytest.mark.skipif(not _HAS_PYINSTALLER, reason="PyInstaller not installed in this env")
def test_collect_data_files_finds_stock_groups(monkeypatch):
    """Exercise deploy/pva.spec's data-collection logic directly.

    Mirrors the spec's own mechanism (module docstring):
    ``collect_data_files`` for the un-nested ``chrome.qss``/``logo.png``/
    ``views/fonts/*``/``base/psi_palettes/*`` (put REPO_ROOT on sys.path
    first -- collect_* resolves packages via sys.path/importlib, not via
    Analysis' pathex; without that insert this returns an empty list
    instead of raising, which is exactly how the missing-groups bug
    slipped past a build in round 1), plus an explicit recursive walk
    for each of the two nested trees (``collect_data_files``'s own
    ``includes=`` glob is not recursive, so it would silently drop
    anything under a subfolder like ``Readers/``): the ``.pyvt`` groups
    under ``base/stock_groups/`` and the ``.pyv`` project templates
    under ``base/stock_templates/``. Every file's destination directory
    must mirror its own position under its respective root.
    """
    from PyInstaller.utils.hooks import collect_data_files

    monkeypatch.syspath_prepend(str(REPO_ROOT))

    datas = collect_data_files(
        "_pva",
        includes=[
            "views/chrome.qss",
            "views/logo.png",
            "views/fonts/*",
            "base/psi_palettes/*",
        ],
    )
    fonts_dir = REPO_ROOT / "_pva" / "views" / "fonts"
    n_font_files = len(list(fonts_dir.glob("*"))) if fonts_dir.is_dir() else 0
    psi_palettes_dir = REPO_ROOT / "_pva" / "base" / "psi_palettes"
    n_psi_palette_files = (
        len(list(psi_palettes_dir.glob("*"))) if psi_palettes_dir.is_dir() else 0
    )
    assert len(datas) == 2 + n_font_files + n_psi_palette_files, (
        "expected chrome.qss, logo.png, views/fonts/*, and "
        f"base/psi_palettes/* only, got {datas}"
    )

    stock_groups_root = REPO_ROOT / "_pva" / "base" / "stock_groups"
    pyvt_files = sorted(stock_groups_root.rglob("*.pyvt"))
    assert pyvt_files, "no .pyvt fixtures found under _pva/base/stock_groups"
    allowed_root = Path("_pva/base/stock_groups")
    for pyvt_file in pyvt_files:
        dest = pyvt_file.parent.relative_to(REPO_ROOT)
        assert dest == allowed_root or allowed_root in dest.parents, (
            f"{pyvt_file}: unexpected destination directory {dest}"
        )
        datas.append((str(pyvt_file), str(dest)))

    stock_templates_root = REPO_ROOT / "_pva" / "base" / "stock_templates"
    pyv_files = sorted(stock_templates_root.rglob("*.pyv"))
    assert pyv_files, "no .pyv fixtures found under _pva/base/stock_templates"
    allowed_pyv_root = Path("_pva/base/stock_templates")
    for pyv_file in pyv_files:
        dest = pyv_file.parent.relative_to(REPO_ROOT)
        assert dest == allowed_pyv_root or allowed_pyv_root in dest.parents, (
            f"{pyv_file}: unexpected destination directory {dest}"
        )
        datas.append((str(pyv_file), str(dest)))

    assert len(datas) == (
        2 + n_font_files + n_psi_palette_files + len(pyvt_files) + len(pyv_files)
    )


def test_pva_spec_plist_version_drops_variant_letter():
    """Info.plist versions stay numeric while file names keep the suffix."""
    import re

    spec_text = (REPO_ROOT / "deploy" / "pva.spec").read_text()
    assert '"CFBundleVersion": PVA_PLIST_VERSION' in spec_text
    assert '"CFBundleShortVersionString": PVA_PLIST_VERSION' in spec_text
    line = next(
        ln for ln in spec_text.splitlines() if ln.startswith("PVA_PLIST_VERSION =")
    )
    ns = {"re": re, "PVA_VERSION": "1.10.1s"}
    exec(line, ns)
    assert ns["PVA_PLIST_VERSION"] == "1.10.1"
    ns["PVA_VERSION"] = "1.10.1"
    exec(line, ns)
    assert ns["PVA_PLIST_VERSION"] == "1.10.1"


def test_pva_spec_signs_with_the_deploy_identity():
    spec_text = (REPO_ROOT / "deploy" / "pva.spec").read_text()
    assert 'os.environ.get("PVA_SIGN_IDENTITY"' in spec_text
    assert "codesign_identity=_SIGN_IDENTITY or None" in spec_text
    assert "entitlements_file=_ENTITLEMENTS" in spec_text
    assert '"entitlements.plist"' in spec_text


def test_collect_all_packages_includes_trame_vtk():
    """``trame_vtk``'s ``tools/static_viewer.html`` is the page
    ``base/html_export.py``'s Save as HTML… embeds a scene into -- not
    ``.py`` either, same missing-data-file risk as ``psi_data``/``cmap``
    above -- and ``trame_client`` is its import-time dependency."""
    spec_text = (REPO_ROOT / "deploy" / "pva.spec").read_text()
    assert '"trame_vtk"' in spec_text
    assert '"trame_client"' in spec_text


def test_env_recipes_pin_trame_vtk():
    """All three recipes carry the trame-vtk / trame-client pins the
    Save as HTML… export needs (``base/html_export.py``)."""
    for path in (
        REPO_ROOT / "environment.yml",
        REPO_ROOT / "deploy" / "environment.yml",
        REPO_ROOT / "deploy" / "environment-macos12.yml",
    ):
        lines = _recipe_lines(path)
        assert any(line.strip().startswith("- trame-vtk==") for line in lines), path
        assert any(line.strip().startswith("- trame-client==") for line in lines), path

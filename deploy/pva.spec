# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for PVA.app.

Built via ``deploy.sh`` (which exports ``PVA_VERSION`` and, for a
Developer ID build, ``PVA_SIGN_IDENTITY`` before invoking
``pyinstaller``), or directly:

    PVA_VERSION=1.2.3 PVA_SIGN_IDENTITY="Developer ID Application: ..." pyinstaller --noconfirm --clean \
        --distpath pva-deploy/dist --workpath pva-deploy/build deploy/pva.spec

Checked in rather than templated -- see deploy/README.md for the
rationale (VTK/pyvista/PySide6 hook coverage is unpredictable enough
that a hand-tuned, version-controlled spec beats regenerating one).
"""

import glob
import os
import re
import sys

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

REPO_ROOT = os.path.dirname(os.path.abspath(SPECPATH))
PVA_VERSION = os.environ.get("PVA_VERSION", "0.0.0")
# Info.plist versions must be numeric: drop the optional trailing variant
# letter (``1.10.1s`` -> ``1.10.1``); file names keep the full string.
PVA_PLIST_VERSION = re.sub(r"(?<=\d)[a-z]$", "", PVA_VERSION)
# Bundle's minimum macOS (LSMinimumSystemVersion); deploy.sh sets it per variant.
PVA_MIN_MACOS = os.environ.get("PVA_MIN_MACOS", "15.0")
# deploy.sh exports the Developer ID identity (never the ad-hoc "-");
# PyInstaller then signs every collected binary and the bundle with it,
# the hardened runtime and a secure timestamp -- what notarization
# requires. Unset/empty/"-" keeps today's ad-hoc signing.
_SIGN_IDENTITY = os.environ.get("PVA_SIGN_IDENTITY", "").strip()
if _SIGN_IDENTITY == "-":
    _SIGN_IDENTITY = ""
_ENTITLEMENTS = os.path.join(REPO_ROOT, "deploy", "entitlements.plist") if _SIGN_IDENTITY else None

# collect_*() resolves packages via sys.path (importlib), not via the
# Analysis()'s pathex -- without this, collect_data_files("_pva", ...)
# below silently returns [] (PyInstaller only warns: "skipping data
# collection for module '_pva' as it is not a package") and the bundle
# ships with no stock .pyvt templates. Must run before any collect_*
# call. (Inspector round 1, 2026-09-03.)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from _pva import __copyright__ as PVA_COPYRIGHT  # noqa: E402

# Packages whose non-.py data (Qt plugins, fonts, compiled extensions,
# .dylibs from delocated wheels) PyInstaller's default import graph
# walk would otherwise miss.
_COLLECT_ALL_PACKAGES = [
    "mapflpy",
    "psi_io",
    # psi_data's registry/registry.txt (the sample-file catalog
    # base/datafiles.py's registry_keys() reads) is loaded at import
    # time; PyInstaller's default import-graph walk does not pick up
    # non-.py package data, so a frozen build without this would raise
    # FileNotFoundError the first time a Reader node builds its
    # catalog (base/datafiles.py's catalog() wraps that into an
    # empty, "problem"-reporting catalog instead of crashing, but
    # the Download picker would then be permanently empty).
    "psi_data",
    "pyhdf",
    "pyvisual",
    "hapiclient",
    "qtawesome",
    "pyvistaqt",
    # astropy.table loads its entry-point I/O plugins at import time,
    # which pulls in asdf_astropy.io -> asdf; asdf's JSON schema data
    # files are not picked up by PyInstaller's default import-graph
    # walk, so the frozen app crashed at startup with a missing-file
    # error the 8s "still alive" smoke heuristic never caught (field
    # failure, 2026-09-03; see the Smoke test phase for the fix to
    # that heuristic).
    "asdf",
    "asdf_standard",
    "asdf_transform_schemas",
    "asdf_coordinates_schemas",
    "asdf_astropy",
    # cmap's data/ directory holds every catalog record.json this app's
    # colormap picker (QColormapComboBox, views/editors.py) resolves
    # names against -- not .py, so the default import-graph walk misses
    # it just like psi_data's registry above (2026-09-20, "adopt
    # superqt").
    "cmap",
    # imageio_ffmpeg is collected only as find_ffmpeg's fallback
    # resolver -- conda-forge's build ships no ffmpeg binary of its
    # own (that binary is the env's separate ffmpeg package, added to
    # binaries below); this collect_all still picks up whatever small
    # non-.py data the package itself carries, same missed-data rule
    # as psi_data/cmap above.
    "imageio_ffmpeg",
    # trame-vtk's bundled tools/static_viewer.html is the vtk.js page
    # base/html_export.py's Save as HTML… embeds a scene into -- not
    # .py, so the default import-graph walk would drop it (the same
    # missed-data rule as psi_data/cmap above); trame_client is
    # trame_vtk's import-time dependency, whose version lookup reads
    # the package metadata collect_all() carries along (2026-10-29).
    "trame_vtk",
    "trame_client",
]

datas = []
binaries = []
# psutil backs the animate render's memory-aware worker-count sizing
# (_pva.headless.frame_footprint_bytes/resolve_jobs); a real top-level
# import already reaches PyInstaller's own import-graph walk, but it
# is listed explicitly for safety. scipy.interpolate backs the smooth
# custom opacity functions (_pva.base.opacity_functions), imported
# inside the sampling method. PySide6.QtMultimedia backs the Audio
# pane's playback (_pva.views.audio_player) and is imported lazily
# there; verify plugins/multimedia is present in the built app.
hiddenimports = ["psutil", "scipy.interpolate", "PySide6.QtMultimedia"]

for _pkg in _COLLECT_ALL_PACKAGES:
    _datas, _binaries, _hiddenimports = collect_all(_pkg)
    datas += _datas
    binaries += _binaries
    hiddenimports += _hiddenimports

# The env's own ffmpeg launcher (deploy/environment.yml pins the LGPL
# build) -- not a Python package, so no collect_all() above reaches
# it. PyInstaller's binaries= dependency walk follows its @rpath-linked
# libav*/libopenh264/libsvtav1/libvpx/... shared libraries into the
# bundle and rewrites their load commands to @loader_path (macOS) / an
# _internal-relative rpath (Linux); the launcher itself lands directly
# under sys._MEIPASS (a macOS .app's Contents/Frameworks, a Linux
# onedir build's _internal), where _pva.base.animation.find_ffmpeg's
# bundled_ffmpeg() resolves it first.
_FFMPEG_EXE = os.path.join(sys.prefix, "bin", "ffmpeg")
if not os.path.isfile(_FFMPEG_EXE):
    raise SystemExit(
        f"deploy/pva.spec: no ffmpeg at {_FFMPEG_EXE}; install the pinned "
        "'ffmpeg=*=lgpl*' build into this env (deploy/environment.yml)"
    )
_FFMPEG_META = glob.glob(
    os.path.join(sys.prefix, "conda-meta", "ffmpeg-*-lgpl_*.json")
)
if not _FFMPEG_META:
    raise SystemExit(
        f"deploy/pva.spec: refusing to bundle a GPL ffmpeg from {sys.prefix}; "
        "the env must have the conda-forge 'ffmpeg=*=lgpl*' build installed"
    )
binaries.append((_FFMPEG_EXE, "."))

hiddenimports += collect_submodules("vtkmodules")

# _pva's non-.py package data: the stock .pyvt groups (nested under
# base/stock_groups/ -- a subfolder is a Stock ▸ submenu, located at
# runtime via importlib.resources / scan_template_tree(), see
# _pva/base/templates.py), the chrome.qss token-template stylesheet
# asset (see _pva/views/style.py's _read_chrome_template()), the
# splash/app-icon logo PNG (see _pva/views/branding.py's logo_path()),
# the bundled Roboto Condensed variable TTFs + OFL.txt license (see
# _pva/views/style.py's load_app_fonts()), and the bundled PSI color
# palette .dat files + README.md (flat directory, base/psi_palettes/,
# located via importlib.resources the same way -- see
# _pva/base/colormaps.py's _psi_palettes_dir(), 2026-09-20,
# commit-history #96).
#
# collect_data_files' includes= glob is NOT recursive -- "base/
# stock_groups/*.pyvt" only matches files directly in that
# directory, silently dropping anything nested under a subfolder like
# Readers/ (this is exactly the round-1 bug: PyInstaller only warns,
# never raises, on an includes= glob that matches nothing). So the
# chrome.qss/logo.png/fonts/psi_palettes assets (never nested) still
# go through collect_data_files, but the .pyvt tree is walked
# explicitly with glob(..., recursive=True) and added as one (file,
# destination-directory) tuple per file, the destination mirroring
# the file's own position under base/stock_groups/ -- matching the
# destination shape collect_data_files itself produces (e.g.
# "_pva/base/stock_groups").
datas += collect_data_files(
    "_pva",
    includes=[
        "views/chrome.qss",
        "views/logo.png",
        "views/fonts/*",
        "base/psi_palettes/*",
    ],
)

_STOCK_GROUPS_ROOT = os.path.join(REPO_ROOT, "_pva", "base", "stock_groups")
for _pyvt_file in glob.glob(
    os.path.join(_STOCK_GROUPS_ROOT, "**", "*.pyvt"), recursive=True
):
    _dest_dir = os.path.relpath(os.path.dirname(_pyvt_file), REPO_ROOT)
    datas.append((_pyvt_file, _dest_dir))

# The stock .pyv project templates (nested under base/stock_templates/
# -- a subfolder is a Stock ▸ submenu under File > New from Template,
# see _pva/base/project_templates.py), walked the same explicit way as
# the .pyvt groups above (collect_data_files' includes= glob is not
# recursive, so a nested subfolder like Examples/ would otherwise be
# silently dropped).
_STOCK_PROJECT_TEMPLATES_ROOT = os.path.join(
    REPO_ROOT, "_pva", "base", "stock_templates"
)
for _pyv_file in glob.glob(
    os.path.join(_STOCK_PROJECT_TEMPLATES_ROOT, "**", "*.pyv"), recursive=True
):
    _dest_dir = os.path.relpath(os.path.dirname(_pyv_file), REPO_ROOT)
    datas.append((_pyv_file, _dest_dir))

excludes = [
    "_pva.tests",
    "pytest",
    "mypy",
    "sphinx",
    "tkinter",
    "IPython",
]
# NOTE: matplotlib is NOT excluded, despite the original plan's
# assumption. _pva itself never imports it, but pyvista.plotting.colors
# imports it unconditionally (colormap support) -- pyvista pulls it in
# as its own transitive pip dependency, so it is already present in the
# deploy env. Excluding it breaks the frozen app at import time
# (ModuleNotFoundError: No module named 'matplotlib'), caught by the
# Smoke test phase.

a = Analysis(
    [os.path.join(REPO_ROOT, "deploy", "pva_entry.py")],
    pathex=[REPO_ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

# PyInstaller 6 dropped bytecode encryption (block_cipher/cipher=); PYZ
# no longer takes one.
pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="PVA",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=_SIGN_IDENTITY or None,
    entitlements_file=_ENTITLEMENTS,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="PVA",
)

# File associations ("open a file at launch"): double-clicking a .pyv opens it directly; an
# .hdf/.h5 seeds the First Axis Slice template
# pointed at that file (_pva/views/launch.py owns the runtime side of
# this -- QFileOpenEvent handling lives in _pva/run.py's
# PvaApplication). Launch Services caches type/handler associations
# per build -- a rebuilt app with changed CFBundleDocumentTypes may
# need `lsregister -f -R -domain local -domain user PVA.app` (or just
# a Finder relaunch / reboot) before Finder picks up the change.
_DOCUMENT_TYPES = [
    {
        "CFBundleTypeName": "PVA Session",
        "LSItemContentTypes": ["com.predsci.pva.session"],
        "CFBundleTypeRole": "Editor",
        "LSHandlerRank": "Owner",
        "CFBundleTypeIconFile": "pva.icns",
    },
    {
        "CFBundleTypeName": "HDF Data File",
        "LSItemContentTypes": ["com.predsci.pva.hdf"],
        "CFBundleTypeRole": "Viewer",
        "LSHandlerRank": "Alternate",
    },
]

_EXPORTED_TYPES = [
    {
        "UTTypeIdentifier": "com.predsci.pva.session",
        "UTTypeConformsTo": ["public.data"],
        "UTTypeDescription": "PVA Session",
        "UTTypeTagSpecification": {"public.filename-extension": ["pyv"]},
    },
]

_IMPORTED_TYPES = [
    {
        "UTTypeIdentifier": "com.predsci.pva.hdf",
        "UTTypeConformsTo": ["public.data"],
        "UTTypeDescription": "HDF Data File",
        "UTTypeTagSpecification": {"public.filename-extension": ["hdf", "h5"]},
    },
]

app = BUNDLE(
    coll,
    name="PVA.app",
    icon=os.path.join(REPO_ROOT, "deploy", "icon", "pva.icns"),
    bundle_identifier="com.predsci.pva",
    info_plist={
        "CFBundleShortVersionString": PVA_PLIST_VERSION,
        "CFBundleVersion": PVA_PLIST_VERSION,
        "NSHumanReadableCopyright": f"{PVA_COPYRIGHT} Apache 2.0 license",
        "NSHighResolutionCapable": True,
        "LSMinimumSystemVersion": PVA_MIN_MACOS,
        "NSRequiresAquaSystemAppearance": False,
        "CFBundleDocumentTypes": _DOCUMENT_TYPES,
        "UTExportedTypeDeclarations": _EXPORTED_TYPES,
        "UTImportedTypeDeclarations": _IMPORTED_TYPES,
    },
)

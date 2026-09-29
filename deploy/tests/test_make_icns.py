"""Tests for ``deploy/icon/make_icns.py``.

Most tests are skipped unless running on macOS with ``iconutil`` on
PATH -- there is no cross-platform way to produce a real ``.icns``.
``render_png()`` and the ``--png`` CLI mode need only PySide6's
offscreen platform plugin, so those run everywhere (the Linux
AppImage build uses ``--png`` in place of ``.icns`` packing; see
``deploy/linux/build.sh``).
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
ICON_DIR = REPO_ROOT / "deploy" / "icon"
SOURCE_PATH = ICON_DIR / "pyvisual-logo.png"
MAKE_ICNS_PATH = ICON_DIR / "make_icns.py"

_needs_iconutil = pytest.mark.skipif(
    sys.platform != "darwin" or shutil.which("iconutil") is None,
    reason="icns packing requires macOS + iconutil",
)


def _load_make_icns():
    spec = importlib.util.spec_from_file_location("pva_make_icns", MAKE_ICNS_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


EXPECTED_ICONSET_SIZES = {
    "icon_16x16.png": 16,
    "icon_16x16@2x.png": 32,
    "icon_32x32.png": 32,
    "icon_32x32@2x.png": 64,
    "icon_128x128.png": 128,
    "icon_128x128@2x.png": 256,
    "icon_256x256.png": 256,
    "icon_256x256@2x.png": 512,
    "icon_512x512.png": 512,
    "icon_512x512@2x.png": 1024,
}


@_needs_iconutil
def test_build_icns_produces_valid_icns(tmp_path):
    make_icns = _load_make_icns()

    out_icns = tmp_path / "pva_test.icns"
    result_path = make_icns.build_icns(SOURCE_PATH, out_icns)

    assert result_path == out_icns
    assert out_icns.is_file()

    file_result = subprocess.run(
        ["file", str(out_icns)], capture_output=True, text=True, check=True
    )
    assert "Mac OS X icon" in file_result.stdout


@_needs_iconutil
def test_render_iconset_has_all_ten_sizes(tmp_path):
    make_icns = _load_make_icns()
    from PySide6.QtGui import QImage

    out_dir = tmp_path / "pva.iconset"
    make_icns.render_iconset(SOURCE_PATH, out_dir)

    produced = {p.name for p in out_dir.iterdir()}
    assert produced == set(EXPECTED_ICONSET_SIZES)

    for name, expected_size in EXPECTED_ICONSET_SIZES.items():
        image = QImage(str(out_dir / name))
        assert image.width() == expected_size
        assert image.height() == expected_size


def test_rendered_logo_is_not_blank(tmp_path):
    make_icns = _load_make_icns()

    image = make_icns.render_png(SOURCE_PATH, 32)
    background = image.pixelColor(0, 0)

    differs = False
    for x in range(image.width()):
        for y in range(image.height()):
            if image.pixelColor(x, y) != background:
                differs = True
                break
        if differs:
            break

    assert differs, "rendered icon is a single flat color -- source likely failed to load"


def test_raster_logo_is_circle_masked():
    """Corners must be fully transparent and the centerc opaque: the Dock
    shows a disc, not the logo's black square background."""
    make_icns = _load_make_icns()

    image = make_icns.render_png(SOURCE_PATH, 256)
    for x, y in ((0, 0), (255, 0), (0, 255), (255, 255)):
        assert image.pixelColor(x, y).alpha() == 0, f"corner {(x, y)} not transparent"
    assert image.pixelColor(128, 128).alpha() == 255
    # Edge midpoints lie on the inscribed circle: still opaque (the ring).
    assert image.pixelColor(128, 2).alpha() == 255


def test_png_mode_writes_requested_size(tmp_path):
    """``--png``/``--size`` renders a flat PNG via render_png() and skips
    iconutil entirely -- the Linux build's icon path."""
    out_png = tmp_path / "pva.png"
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    result = subprocess.run(
        [
            sys.executable,
            str(MAKE_ICNS_PATH),
            "--source",
            str(SOURCE_PATH),
            "--png",
            str(out_png),
            "--size",
            "256",
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert out_png.is_file()

    from PySide6.QtGui import QImage

    image = QImage(str(out_png))
    assert image.width() == 256
    assert image.height() == 256

    for x, y in ((0, 0), (255, 0), (0, 255), (255, 255)):
        assert image.pixelColor(x, y).alpha() == 0, f"corner {(x, y)} not transparent"
    assert image.pixelColor(128, 128).alpha() == 255

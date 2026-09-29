#!/usr/bin/env python
"""Render the PVA logo into a macOS ``.icns`` icon.

The source may be an SVG (rasterized with ``QtSvg``) or a raster image
such as a PNG. Raster sources are scaled to each iconset size and
clipped to the circle inscribed in the square, so the corners become
transparent and the Dock shows a disc rather than a hard square tile.

Usable both as a script::

    python deploy/icon/make_icns.py --source deploy/icon/<logo>.png --out deploy/icon/pva.icns

or, on platforms without ``iconutil`` (e.g. the Linux AppImage build),
to render a single flat PNG instead::

    python deploy/icon/make_icns.py --source deploy/icon/<logo>.png --png /out/pva.png --size 256

and as a library (used by ``deploy/tests/test_make_icns.py``)::

    from deploy.icon.make_icns import render_iconset, build_icns

Uses ``PySide6.QtSvg``/``QtGui`` (already present in every PVA conda env)
to rasterize the logo at the ten standard iconset sizes, then shells out to
the macOS ``iconutil`` tool to pack them into a single ``.icns``. No
extra tooling (e.g. ``rsvg-convert``) required.

``QT_QPA_PLATFORM`` is forced to ``offscreen`` *before* the
``QGuiApplication`` is constructed, so this runs headless in CI or over
SSH with no display attached.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Must happen before any Qt GUI object (QGuiApplication, QImage renderer,
# etc.) is created -- Qt reads the platform plugin name at that point.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QRectF, QSize, Qt  # noqa: E402
from PySide6.QtGui import QGuiApplication, QImage, QPainter, QPainterPath  # noqa: E402
from PySide6.QtSvg import QSvgRenderer  # noqa: E402

#: The committed logo used by ``deploy.sh`` (must match ``ICON_SOURCE`` there).
DEFAULT_SOURCE = "pyvisual-logo.png"

# (base_size, iconset_filename) pairs -- the ten names macOS's `iconutil`
# expects inside a `.iconset` directory. "@2x" entries render at twice
# the pixel size of their base name but keep the same *point* size.
ICONSET_SPECS: tuple[tuple[int, str], ...] = (
    (16, "icon_16x16.png"),
    (32, "icon_16x16@2x.png"),
    (32, "icon_32x32.png"),
    (64, "icon_32x32@2x.png"),
    (128, "icon_128x128.png"),
    (256, "icon_128x128@2x.png"),
    (256, "icon_256x256.png"),
    (512, "icon_256x256@2x.png"),
    (512, "icon_512x512.png"),
    (1024, "icon_512x512@2x.png"),
)

_APP: QGuiApplication | None = None


def _ensure_app() -> QGuiApplication:
    """Return a (module-level, lazily-created) headless ``QGuiApplication``.

    A ``QSvgRenderer``/``QImage`` needs a live ``QGuiApplication`` even for
    purely offscreen rendering; this creates at most one for the process.
    """
    global _APP
    app = QGuiApplication.instance()
    if app is None:
        app = QGuiApplication([sys.argv[0], "-platform", "offscreen"])
    _APP = app
    return app


def _blank(size: int) -> QImage:
    image = QImage(QSize(size, size), QImage.Format.Format_ARGB32)
    image.fill(0)  # transparent
    return image


def _render_svg(svg_path: Path, size: int) -> QImage:
    renderer = QSvgRenderer(str(svg_path))
    if not renderer.isValid():
        raise ValueError(f"Could not parse SVG: {svg_path}")
    image = _blank(size)
    painter = QPainter(image)
    try:
        renderer.render(painter)
    finally:
        painter.end()
    return image


def _render_raster(path: Path, size: int) -> QImage:
    """Scale a raster logo to ``size`` and clip it to the inscribed circle.

    The supplied logo is a square with an opaque background; only the
    disc touching all four edges survives, so the Dock icon has
    transparent corners like every other macOS app icon.
    """
    source = QImage(str(path))
    if source.isNull():
        raise ValueError(f"Could not load image: {path}")
    scaled = source.scaled(
        size,
        size,
        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
        Qt.TransformationMode.SmoothTransformation,
    )
    # CenterC-crop in case the source was not exactly square.
    x_off = (scaled.width() - size) // 2
    y_off = (scaled.height() - size) // 2
    scaled = scaled.copy(x_off, y_off, size, size)

    image = _blank(size)
    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        clip = QPainterPath()
        clip.addEllipse(QRectF(0, 0, size, size))
        painter.setClipPath(clip)
        painter.drawImage(0, 0, scaled)
    finally:
        painter.end()
    return image


def render_png(source_path: Path, size: int) -> QImage:
    """Render ``source_path`` (SVG or raster) into a ``size``x``size``
    ARGB32 ``QImage``. Raster sources are circle-masked."""
    _ensure_app()
    source_path = Path(source_path)
    if source_path.suffix.lower() == ".svg":
        return _render_svg(source_path, size)
    return _render_raster(source_path, size)


def render_iconset(source: Path, out_dir: Path) -> Path:
    """Render all ten standard iconset PNGs from ``source`` into ``out_dir``.

    ``out_dir`` is created (and named ``*.iconset`` is *not* required --
    the caller decides the directory name) if it does not already exist.
    Returns ``out_dir``.
    """
    source = Path(source)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for size, filename in ICONSET_SPECS:
        image = render_png(source, size)
        target = out_dir / filename
        if not image.save(str(target), "PNG"):
            raise OSError(f"Failed to write {target}")

    return out_dir


def build_icns(source: Path, out_icns: Path) -> Path:
    """Render ``source`` to a ``.iconset`` next to ``out_icns`` and pack it
    into ``out_icns`` via ``iconutil``. Returns ``out_icns``.
    """
    if shutil.which("iconutil") is None:
        raise OSError(
            "iconutil not found -- .icns packing requires macOS. "
            "(iconset PNGs can still be rendered with render_iconset().)"
        )

    source = Path(source)
    out_icns = Path(out_icns)
    out_icns.parent.mkdir(parents=True, exist_ok=True)

    iconset_dir = out_icns.with_suffix(".iconset")
    if iconset_dir.exists():
        shutil.rmtree(iconset_dir)
    render_iconset(source, iconset_dir)

    try:
        subprocess.run(
            ["iconutil", "-c", "icns", str(iconset_dir), "-o", str(out_icns)],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        raise OSError(
            f"iconutil failed (exit {exc.returncode}): {exc.stderr}"
        ) from exc
    finally:
        shutil.rmtree(iconset_dir, ignore_errors=True)

    return out_icns


def _parse_args(argv: list[str]) -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        "--svg",  # kept as an alias for older invocations
        dest="source",
        type=Path,
        default=here / DEFAULT_SOURCE,
        help="SVG or raster logo (default: %(default)s)",
    )
    parser.add_argument("--out", type=Path, default=here / "pva.icns")
    parser.add_argument(
        "--png",
        type=Path,
        default=None,
        help=(
            "Render a single flat PNG (via render_png()) instead of "
            "packing a .icns -- for platforms without iconutil (e.g. the "
            "Linux AppImage build). When given, --out is ignored and no "
            "iconutil call is made."
        ),
    )
    parser.add_argument(
        "--size",
        type=int,
        default=256,
        help="Pixel size for --png (default: %(default)s)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    if not args.source.is_file():
        print(f"error: source image not found: {args.source}", file=sys.stderr)
        return 1

    if args.png is not None:
        try:
            image = render_png(args.source, args.size)
            args.png.parent.mkdir(parents=True, exist_ok=True)
            if not image.save(str(args.png), "PNG"):
                raise OSError(f"Failed to write {args.png}")
        except OSError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"wrote {args.png}")
        return 0

    try:
        build_icns(args.source, args.out)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

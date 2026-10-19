#!/usr/bin/env python3
"""Audit a macOS bundle's Mach-O files against its minimum-OS floor.

Every Mach-O in the bundle records the oldest macOS it loads on
(``LC_BUILD_VERSION``'s ``minos`` or ``LC_VERSION_MIN_MACOSX``'s version).
A bundle whose ``Info.plist`` promises ``LSMinimumSystemVersion`` 12.0 but
contains a library stamped 13.0 fails to launch on macOS 12, so deploy.sh
runs this between Build and Sign and refuses to continue on a mismatch.

Standard library only; it runs under whichever python deploy.sh has
active. Usage::

    python deploy/check_min_os.py PATH [--floor X.Y]

``PATH`` is a ``.app`` bundle (every regular file under ``Contents/`` is
scanned, symlinks are not followed) or a single Mach-O file. ``--floor``
defaults to the bundle's ``LSMinimumSystemVersion`` and is required for a
single file. Exit status is 1 when any file is stamped above the floor.
"""

from __future__ import annotations

import argparse
import plistlib
import struct
import sys
from pathlib import Path

MH_MAGIC = 0xFEEDFACE
MH_MAGIC_64 = 0xFEEDFACF
FAT_MAGIC = 0xCAFEBABE
FAT_MAGIC_64 = 0xCAFEBABF

LC_VERSION_MIN_MACOSX = 0x24
LC_BUILD_VERSION = 0x32
PLATFORM_MACOS = 1

# The magic as read in the file's own byte order: (struct prefix, header size).
_THIN_HEADERS = {
    b"\xce\xfa\xed\xfe": ("<", 28),
    b"\xcf\xfa\xed\xfe": ("<", 32),
    b"\xfe\xed\xfa\xce": (">", 28),
    b"\xfe\xed\xfa\xcf": (">", 32),
}
_FAT_MAGICS = {
    b"\xca\xfe\xba\xbe": 20,
    b"\xca\xfe\xba\xbf": 32,
}

Version = tuple[int, ...]


def _decode(word: int) -> str:
    """Unpack an ``xxxx.yy.zz`` version word; the patch part is dropped when zero."""
    major, minor, patch = word >> 16, (word >> 8) & 0xFF, word & 0xFF
    return f"{major}.{minor}.{patch}" if patch else f"{major}.{minor}"


def _version_tuple(text: str) -> Version:
    return tuple(int(part) for part in text.split("."))


def _thin_min_macos(data: bytes, base: int, order: str, header_size: int) -> str | None:
    """Minimum macOS of the thin Mach-O starting at ``data[base:]``."""
    if len(data) < base + header_size:
        return None
    ncmds = struct.unpack_from(f"{order}I", data, base + 16)[0]
    offset = base + header_size
    for _ in range(ncmds):
        if offset + 8 > len(data):
            return None
        cmd, cmdsize = struct.unpack_from(f"{order}II", data, offset)
        if cmdsize < 8:
            return None
        if cmd == LC_BUILD_VERSION and offset + 16 <= len(data):
            platform, minos = struct.unpack_from(f"{order}II", data, offset + 8)
            if platform == PLATFORM_MACOS:
                return _decode(minos)
        elif cmd == LC_VERSION_MIN_MACOSX and offset + 12 <= len(data):
            return _decode(struct.unpack_from(f"{order}I", data, offset + 8)[0])
        offset += cmdsize
    return None


def parse_min_macos(path: str | Path) -> str | None:
    """Stamped minimum macOS of a Mach-O file, or None.

    None means a non-Mach-O file, or a Mach-O with no macOS version
    command. A fat file reports the highest minimum over its slices.
    """
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError:
        return None
    magic = data[:4]
    if magic in _THIN_HEADERS:
        order, header_size = _THIN_HEADERS[magic]
        return _thin_min_macos(data, 0, order, header_size)
    if magic in _FAT_MAGICS:
        arch_size = _FAT_MAGICS[magic]
        if len(data) < 8:
            return None
        count = struct.unpack_from(">I", data, 4)[0]
        found: list[str] = []
        for index in range(count):
            entry = 8 + index * arch_size
            if entry + arch_size > len(data):
                break
            if arch_size == 20:
                slice_offset = struct.unpack_from(">I", data, entry + 8)[0]
            else:
                slice_offset = struct.unpack_from(">Q", data, entry + 8)[0]
            slice_magic = data[slice_offset : slice_offset + 4]
            if slice_magic not in _THIN_HEADERS:
                continue
            order, header_size = _THIN_HEADERS[slice_magic]
            version = _thin_min_macos(data, slice_offset, order, header_size)
            if version is not None:
                found.append(version)
        return max(found, key=_version_tuple) if found else None
    return None


def scan_bundle(app_dir: str | Path) -> list[tuple[Path, str]]:
    """``(path, minimum)`` for every regular file under ``Contents/`` with a stamp."""
    entries: list[tuple[Path, str]] = []
    contents = Path(app_dir) / "Contents"
    for path in sorted(contents.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        version = parse_min_macos(path)
        if version is not None:
            entries.append((path, version))
    return entries


def plist_floor(app_dir: str | Path) -> str:
    """``LSMinimumSystemVersion`` from the bundle's ``Contents/Info.plist``."""
    with (Path(app_dir) / "Contents" / "Info.plist").open("rb") as handle:
        info = plistlib.load(handle)
    return str(info["LSMinimumSystemVersion"])


def offenders(
    entries: list[tuple[Path, str]], floor: str
) -> list[tuple[Path, str]]:
    """Entries stamped above ``floor`` (compared as integer tuples)."""
    limit = _version_tuple(floor)
    return [(path, ver) for path, ver in entries if _version_tuple(ver) > limit]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Fail when any Mach-O file in a macOS bundle is stamped for a newer "
            "macOS than the floor. PATH is a .app bundle (scanned recursively "
            "under Contents/) or a single Mach-O file."
        )
    )
    parser.add_argument("path", help=".app bundle or a single Mach-O file")
    parser.add_argument(
        "--floor",
        help="minimum macOS to enforce (default: the bundle's LSMinimumSystemVersion; "
        "required for a single file)",
    )
    args = parser.parse_args(argv)

    target = Path(args.path)
    if target.is_dir():
        floor = args.floor or plist_floor(target)
        entries = scan_bundle(target)
        root = target
    elif target.is_file():
        if not args.floor:
            parser.error("--floor is required when PATH is a single file")
        floor = args.floor
        version = parse_min_macos(target)
        entries = [(target, version)] if version is not None else []
        root = target.parent
    else:
        parser.error(f"not found: {target}")

    bad = offenders(entries, floor)
    print(f"Scanned {len(entries)} Mach-O file(s); floor {floor}.")
    if entries:
        highest = max(entries, key=lambda entry: _version_tuple(entry[1]))
        print(f"Highest stamped minimum: {highest[1]} ({highest[0].relative_to(root)})")
    else:
        print("No Mach-O files with a macOS version stamp found.")
    if bad:
        print(f"{len(bad)} file(s) require a newer macOS than {floor}:")
        for path, version in bad:
            print(f"  {version}  {path.relative_to(root)}")
        return 1
    print(f"OK: nothing above {floor}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

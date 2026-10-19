"""Tests for ``deploy/check_min_os.py``.

The module is a stdlib-only script, not a package member, so it is loaded
by path. Mach-O fixtures are synthesized with ``struct``.
"""

from __future__ import annotations

import importlib.util
import plistlib
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECK_MIN_OS_PATH = REPO_ROOT / "deploy" / "check_min_os.py"

_spec = importlib.util.spec_from_file_location("pva_check_min_os", CHECK_MIN_OS_PATH)
check = importlib.util.module_from_spec(_spec)
sys.modules["pva_check_min_os"] = check
_spec.loader.exec_module(check)

MH_MAGIC_64 = 0xFEEDFACF
LC_BUILD_VERSION = 0x32
LC_VERSION_MIN_MACOSX = 0x24
LC_UUID = 0x1B


def _word(major: int, minor: int, patch: int = 0) -> int:
    return (major << 16) | (minor << 8) | patch


def _build_version(minos: int, platform: int = 1) -> bytes:
    return struct.pack("<IIIIII", LC_BUILD_VERSION, 24, platform, minos, 0, 0)


def _version_min(version: int) -> bytes:
    return struct.pack("<IIII", LC_VERSION_MIN_MACOSX, 16, version, 0)


def _uuid() -> bytes:
    return struct.pack("<II", LC_UUID, 24) + bytes(16)


def _macho(*commands: bytes) -> bytes:
    body = b"".join(commands)
    header = struct.pack(
        "<IiiIIIII", MH_MAGIC_64, 0x0100000C, 0, 2, len(commands), len(body), 0, 0
    )
    return header + body


def _fat(*slices: bytes) -> bytes:
    header = struct.pack(">II", 0xCAFEBABE, len(slices))
    offset = 8 + 20 * len(slices)
    table = b""
    payload = b""
    for blob in slices:
        offset = (offset + 15) & ~15
        table += struct.pack(">IIIII", 0x0100000C, 0, offset, len(blob), 4)
        pad = offset - (8 + 20 * len(slices) + len(payload))
        payload += bytes(pad) + blob
        offset += len(blob)
    return header + table + payload


@pytest.fixture
def machos(tmp_path):
    files = {
        "build12": _macho(_build_version(_word(12, 0))),
        "build13": _macho(_build_version(_word(13, 0))),
        "build1013": _macho(_build_version(_word(10, 13))),
        "build1304": _macho(_build_version(_word(13, 0, 4))),
        "legacy11": _macho(_version_min(_word(11, 0))),
        "fat": _fat(
            _macho(_build_version(_word(12, 0))), _macho(_build_version(_word(13, 0)))
        ),
        "ios": _macho(_build_version(_word(17, 0), platform=2)),
        "noversion": _macho(_uuid()),
        "text": b"just some text, not a Mach-O\n",
    }
    paths = {}
    for name, data in files.items():
        path = tmp_path / name
        path.write_bytes(data)
        paths[name] = path
    return paths


def test_parse_min_macos_reads_each_command_form(machos):
    assert check.parse_min_macos(machos["build12"]) == "12.0"
    assert check.parse_min_macos(machos["build13"]) == "13.0"
    assert check.parse_min_macos(machos["build1013"]) == "10.13"
    assert check.parse_min_macos(machos["build1304"]) == "13.0.4"
    assert check.parse_min_macos(machos["legacy11"]) == "11.0"


def test_parse_min_macos_fat_returns_highest_slice(machos):
    assert check.parse_min_macos(machos["fat"]) == "13.0"


def test_parse_min_macos_ignores_non_macos_and_non_macho(machos):
    assert check.parse_min_macos(machos["ios"]) is None
    assert check.parse_min_macos(machos["noversion"]) is None
    assert check.parse_min_macos(machos["text"]) is None


def test_offenders_compare_versions_as_tuples(machos):
    entries = [
        (machos[name], check.parse_min_macos(machos[name]))
        for name in ("build12", "build13", "build1013", "legacy11", "fat")
    ]
    flagged = {path.name for path, _ in check.offenders(entries, "12.0")}
    assert flagged == {"build13", "fat"}


def _fake_app(root: Path, floor: str = "12.0") -> Path:
    app = root / "Fake.app"
    (app / "Contents" / "MacOS").mkdir(parents=True)
    (app / "Contents" / "Frameworks").mkdir()
    with (app / "Contents" / "Info.plist").open("wb") as handle:
        plistlib.dump({"LSMinimumSystemVersion": floor}, handle)
    (app / "Contents" / "MacOS" / "Fake").write_bytes(_macho(_build_version(_word(12, 0))))
    (app / "Contents" / "Frameworks" / "libok.dylib").write_bytes(
        _macho(_build_version(_word(11, 0)))
    )
    return app


def test_scan_bundle_and_plist_floor(tmp_path):
    app = _fake_app(tmp_path)
    assert check.plist_floor(app) == "12.0"
    found = {path.name: ver for path, ver in check.scan_bundle(app)}
    assert found == {"Fake": "12.0", "libok.dylib": "11.0"}


def test_scan_bundle_skips_symlinks(tmp_path):
    app = _fake_app(tmp_path)
    outside = tmp_path / "outside"
    outside.write_bytes(_macho(_build_version(_word(14, 0))))
    (app / "Contents" / "Frameworks" / "link.dylib").symlink_to(outside)
    names = {path.name for path, _ in check.scan_bundle(app)}
    assert "link.dylib" not in names


def test_main_exit_status(tmp_path, capsys):
    app = _fake_app(tmp_path)
    assert check.main([str(app)]) == 0

    (app / "Contents" / "Frameworks" / "libnew.dylib").write_bytes(
        _macho(_build_version(_word(13, 0)))
    )
    assert check.main([str(app)]) == 1
    out = capsys.readouterr().out
    assert "libnew.dylib" in out
    assert "13.0" in out

    assert check.main([str(app), "--floor", "13.0"]) == 0


def test_main_accepts_a_single_file(machos, capsys):
    assert check.main([str(machos["build13"]), "--floor", "12.0"]) == 1
    assert check.main([str(machos["build12"]), "--floor", "12.0"]) == 0


@pytest.mark.skipif(
    sys.platform != "darwin" or shutil.which("otool") is None,
    reason="needs macOS and otool",
)
def test_parse_min_macos_matches_otool_on_a_real_binary():
    binary = Path(sys.executable).resolve()
    listing = subprocess.run(
        ["otool", "-l", str(binary)], capture_output=True, text=True
    ).stdout.splitlines()
    expected = []
    pending = None
    for line in listing:
        words = line.split()
        if len(words) == 2 and words[0] == "cmd":
            pending = {"LC_BUILD_VERSION": "minos", "LC_VERSION_MIN_MACOSX": "version"}.get(
                words[1]
            )
        elif pending and len(words) == 2 and words[0] == pending:
            expected.append(words[1])
            pending = None
    if not expected:
        pytest.skip("otool reported no version command for this interpreter")
    parsed = check.parse_min_macos(binary)
    assert parsed is not None
    assert check._version_tuple(parsed) == max(check._version_tuple(v) for v in expected)

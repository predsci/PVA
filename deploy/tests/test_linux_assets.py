"""Tests for the static Linux/AppImage assets under ``deploy/linux/``
and ``deploy/.dockerignore``.

Run explicitly (``pyproject.toml``'s ``testpaths`` is not modified for
this pre-release deploy tooling)::

    conda run -n pyvisual-apps-dev python -m pytest deploy/tests -q
"""

from __future__ import annotations

import configparser
import stat
import struct
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LINUX_DIR = REPO_ROOT / "deploy" / "linux"
DESKTOP_FILE = LINUX_DIR / "pva.desktop"
APPRUN_FILE = LINUX_DIR / "AppRun"
DOCKERFILE = LINUX_DIR / "Dockerfile"
DOCKERIGNORE = REPO_ROOT / "deploy" / ".dockerignore"
MIME_FILE = LINUX_DIR / "pva.xml"
BUILD_SH = LINUX_DIR / "build.sh"
EXTRACT_APPIMAGE_SH = LINUX_DIR / "extract_appimage.sh"


def _read_desktop_entry() -> configparser.SectionProxy:
    # interpolation=None: the desktop-entry spec's %f/%U field codes
    # (Exec=PVA %f) are unrelated to configparser's own %-interpolation
    # syntax and must not be parsed as one.
    parser = configparser.ConfigParser(interpolation=None)
    parser.read(DESKTOP_FILE)
    return parser["Desktop Entry"]


def test_desktop_file_has_required_keys():
    entry = _read_desktop_entry()
    assert entry["Type"] == "Application"
    assert entry["Name"] == "PVA"
    assert entry["Exec"] == "PVA %f"
    assert entry["Icon"] == "pva"
    assert entry["Terminal"] == "false"
    assert entry["Categories"].endswith(";")


def test_desktop_file_declares_pva_session_mime_type():
    """Double-clicking a .pyv (or opening an .hdf/.h5 via Open With) needs
    the desktop entry to advertise the MIME types it handles."""
    entry = _read_desktop_entry()
    assert "application/x-pva-session" in entry["MimeType"]


def test_mime_xml_exists_and_names_pyv_glob():
    assert MIME_FILE.is_file(), f"missing {MIME_FILE}"
    text = MIME_FILE.read_text()
    assert "application/x-pva-session" in text
    assert "*.pyv" in text


def test_build_sh_installs_the_mime_xml():
    text = BUILD_SH.read_text()
    assert "pva.xml" in text
    assert "usr/share/mime/packages" in text


def test_metainfo_names_license_and_developer_and_build_installs_it():
    metainfo = LINUX_DIR / "pva.appdata.xml"
    text = metainfo.read_text()
    assert "<project_license>Apache-2.0</project_license>" in text
    assert "Predictive Science Inc." in text
    build = BUILD_SH.read_text()
    assert "pva.appdata.xml" in build
    assert "usr/share/metainfo" in build


def test_apprun_is_executable_sh_and_execs_bundle():
    mode = APPRUN_FILE.stat().st_mode
    assert mode & stat.S_IXUSR, "AppRun is not executable"

    text = APPRUN_FILE.read_text()
    lines = text.splitlines()
    assert lines[0] == "#!/bin/sh"
    assert 'exec "$APPDIR/usr/bin/PVA/PVA"' in text
    assert "QT_QPA_PLATFORM" in text
    assert 'APPDIR="${APPDIR:-' in text


def test_dockerfile_bakes_env_from_deploy_recipe():
    text = DOCKERFILE.read_text()
    assert "ARG BASE_IMAGE" in text
    assert "COPY environment.yml" in text
    assert "pyvisual-apps-deploy" in text
    assert "appimagetool" in text
    assert "xvfb" in text


def test_dockerignore_excludes_tests():
    text = DOCKERIGNORE.read_text()
    assert "tests/" in text


def test_dockerfile_extracts_appimagetool_and_bakes_runtime():
    text = DOCKERFILE.read_text()
    assert "squashfs-tools" in text
    assert "extract_appimage.sh" in text
    assert "type2-runtime" in text
    assert "/opt/appimagetool/runtime" in text


def test_build_sh_never_executes_appimage_runtime():
    text = BUILD_SH.read_text()
    assert "--runtime-file" in text
    assert "extract_appimage.sh" in text
    assert "--appimage-extract-and-run" not in text


def test_extract_appimage_offset_from_synthetic_elf(tmp_path):
    e_shoff = 12345
    e_shentsize = 64
    e_shnum = 10
    header = bytearray(64)
    header[:4] = b"\x7fELF"
    header[4] = 2  # ELFCLASS64
    header[5] = 1  # little-endian
    struct.pack_into("<Q", header, 0x28, e_shoff)
    struct.pack_into("<H", header, 0x3A, e_shentsize)
    struct.pack_into("<H", header, 0x3C, e_shnum)
    elf_file = tmp_path / "synthetic.elf"
    elf_file.write_bytes(bytes(header))

    result = subprocess.run(
        ["bash", str(EXTRACT_APPIMAGE_SH), "--offset", str(elf_file)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(e_shoff + e_shentsize * e_shnum)


def test_extract_appimage_is_executable():
    mode = EXTRACT_APPIMAGE_SH.stat().st_mode
    assert mode & stat.S_IXUSR, "extract_appimage.sh is not executable"

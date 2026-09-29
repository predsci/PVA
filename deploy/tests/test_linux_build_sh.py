"""Tests for ``deploy/linux/build.sh`` (the in-container build script).

Run directly on the host (not inside Docker) with ``--dry-run`` --
build.sh's Preflight phase skips the container-arch and PATH checks
(pyinstaller/xvfb-run/appimagetool) under ``--dry-run``, so this needs
neither Docker nor the deploy conda env.

Run explicitly (``pyproject.toml``'s ``testpaths`` is not modified for
this pre-release deploy tooling)::

    conda run -n pyvisual-apps-dev python -m pytest deploy/tests -q
"""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILD_SH = REPO_ROOT / "deploy" / "linux" / "build.sh"

PHASE_NAMES = (
    "Preflight",
    "Environment",
    "Icon",
    "Build",
    "Smoke test",
    "AppImage",
    "Summary",
)


def _run(*args: str, env: dict[str, str] | None = None, timeout: float = 60) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(BUILD_SH), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )


def test_bash_syntax_ok():
    result = subprocess.run(
        ["bash", "-n", str(BUILD_SH)], cwd=REPO_ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_help_exits_zero():
    result = _run("--help")
    assert result.returncode == 0, result.stderr
    assert "Usage" in result.stdout


def test_dry_run_reports_phases_and_paths(tmp_path, monkeypatch):
    out_dir = tmp_path / "out"
    env = {
        "PATH": __import__("os").environ.get("PATH", ""),
        "PVA_VERSION": "9.9.9",
        "PVA_ARCH": "x86_64",
        "OUT_DIR": str(out_dir),
        "SRC_DIR": str(REPO_ROOT),
    }
    result = _run("--dry-run", env=env)
    assert result.returncode == 0, result.stderr

    for phase in PHASE_NAMES:
        assert phase in result.stdout, f"missing phase name {phase!r} in output"
    assert "PVA-9.9.9-x86_64.AppImage" in result.stdout
    # A dry run resolves the paths but creates nothing.
    assert not out_dir.exists()


def test_requires_pva_version():
    env = {"PATH": __import__("os").environ.get("PATH", "")}
    result = _run("--dry-run", env=env)
    assert result.returncode != 0
    assert "PVA_VERSION" in (result.stdout + result.stderr)


def test_dry_run_reports_runtime_file(tmp_path):
    out_dir = tmp_path / "out"
    env = {
        "PATH": __import__("os").environ.get("PATH", ""),
        "PVA_VERSION": "9.9.9",
        "PVA_ARCH": "x86_64",
        "OUT_DIR": str(out_dir),
        "SRC_DIR": str(REPO_ROOT),
    }
    result = _run("--dry-run", env=env)
    assert result.returncode == 0, result.stderr
    assert "/opt/appimagetool/runtime" in result.stdout

    env_override = dict(env, APPIMAGE_RUNTIME="/custom/runtime")
    result = _run("--dry-run", env=env_override)
    assert result.returncode == 0, result.stderr
    assert "/custom/runtime" in result.stdout

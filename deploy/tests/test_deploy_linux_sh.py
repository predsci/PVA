"""Tests for the root ``deploy-linux.sh`` script.

Mirrors ``test_deploy_sh.py``. No Docker daemon is needed: ``--dry-run``
does the CLI-presence check only and never calls ``docker info`` or
probes emulation, so every test here runs without Docker running (only
``shutil.which("docker") is None`` gates the couple of tests that need
the CLI itself on PATH).

Run explicitly (``pyproject.toml``'s ``testpaths`` is not modified for
this pre-release deploy tooling)::

    conda run -n pyvisual-apps-dev python -m pytest deploy/tests -q
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DEPLOY_LINUX_SH = REPO_ROOT / "deploy-linux.sh"

PHASE_NAMES = ("Preflight", "Image", "Build", "Summary")

_needs_docker_cli = pytest.mark.skipif(
    shutil.which("docker") is None, reason="docker CLI not on PATH (preflight requires it)"
)


def _run(*args: str, timeout: float = 60) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(DEPLOY_LINUX_SH), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def test_bash_syntax_ok():
    result = subprocess.run(
        ["bash", "-n", str(DEPLOY_LINUX_SH)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_help_exits_zero_and_prints_usage():
    result = _run("--help")
    assert result.returncode == 0, result.stderr
    assert "Usage" in result.stdout


def test_unknown_flag_exits_nonzero_with_message():
    result = _run("--frobnicate")
    assert result.returncode != 0
    assert "Unknown option" in (result.stdout + result.stderr)


def test_arch_rejects_unknown_value():
    result = _run("--arch", "mips")
    assert result.returncode != 0
    message = result.stdout + result.stderr
    assert "x86_64" in message
    assert "aarch64" in message
    assert "all" in message


@_needs_docker_cli
def test_dry_run_default_arch_is_x86_64_and_lists_phases():
    result = _run("--dry-run")
    assert result.returncode == 0, result.stderr
    for phase in PHASE_NAMES:
        assert phase in result.stdout, f"missing phase name {phase!r} in output"
    assert "linux/amd64" in result.stdout
    assert "ubuntu:22.04" in result.stdout
    assert "pva-linux-builder:x86_64" in result.stdout


@_needs_docker_cli
def test_dry_run_arch_all_reports_both_platforms():
    result = _run("--dry-run", "--arch", "all")
    assert result.returncode == 0, result.stderr
    assert "linux/amd64" in result.stdout
    assert "ubuntu:22.04" in result.stdout
    assert "linux/arm64" in result.stdout
    assert "ubuntu:24.04" in result.stdout


@_needs_docker_cli
def test_version_defaults_to_pva_dunder_version():
    import _pva

    result = _run("--dry-run")
    assert result.returncode == 0, result.stderr
    assert f"Version:          {_pva.__version__}" in result.stdout


@_needs_docker_cli
def test_version_override_flag_wins():
    result = _run("--dry-run", "--version", "9.9.9")
    assert result.returncode == 0, result.stderr
    assert "Version:          9.9.9" in result.stdout


@_needs_docker_cli
def test_out_flag_relocates_output(tmp_path):
    out = tmp_path / "somewhere"
    result = _run("--dry-run", "--out", str(out))

    assert result.returncode == 0, result.stderr
    assert str(out / "pva-deploy-linux" / "x86_64" / "build") in result.stdout
    assert str(out / "pva-deploy-linux" / "x86_64" / "dist") in result.stdout
    # A dry run resolves the paths but creates nothing.
    assert not out.exists()


def test_out_requires_value():
    result = _run("--out")
    assert result.returncode != 0
    assert "--out requires a value" in (result.stdout + result.stderr)


@_needs_docker_cli
def test_dry_run_prints_docker_commands_with_ro_source_mount():
    result = _run("--dry-run")
    assert result.returncode == 0, result.stderr
    assert "/src:ro" in result.stdout
    assert "/out" in result.stdout


def test_build_retries_rejects_non_positive_value():
    result = _run("--build-retries", "0")
    assert result.returncode != 0


@_needs_docker_cli
def test_build_retries_default_reported_in_dry_run():
    result = _run("--dry-run")
    assert result.returncode == 0, result.stderr
    assert "Build retries:    2" in result.stdout

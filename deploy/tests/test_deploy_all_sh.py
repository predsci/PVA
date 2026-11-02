"""Tests for the root ``deploy-all.sh`` orchestrator.

Mirrors ``test_deploy_sh.py``/``test_deploy_linux_sh.py``. No conda or
Docker daemon is needed: ``--dry-run`` never contacts either -- it only
checks that ``deploy.sh``/``deploy-linux.sh`` exist on disk.

Run explicitly (``pyproject.toml``'s ``testpaths`` is not modified for
this pre-release deploy tooling)::

    conda run -n pyvisual-apps-dev python -m pytest deploy/tests -q
"""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEPLOY_ALL_SH = REPO_ROOT / "deploy-all.sh"

PHASE_NAMES = ("Preflight", "Targets", "Summary")
TARGET_NAMES = (
    "macos15-arm64",
    "macos12-arm64",
    "macos15-x86_64",
    "macos12-x86_64",
    "linux-aarch64",
    "linux-x86_64",
)


def _run(*args: str, timeout: float = 60) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(DEPLOY_ALL_SH), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def test_bash_syntax_ok():
    result = subprocess.run(
        ["bash", "-n", str(DEPLOY_ALL_SH)],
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


def test_targets_rejects_unknown_value():
    result = _run("--targets", "bogus")
    assert result.returncode != 0
    message = result.stdout + result.stderr
    for name in TARGET_NAMES:
        assert name in message


def test_targets_rejects_empty_value():
    result = _run("--targets", "")
    assert result.returncode != 0
    message = result.stdout + result.stderr
    for name in TARGET_NAMES:
        assert name in message


def test_dry_run_lists_all_six_targets_and_commands(tmp_path):
    out = tmp_path / "somewhere"
    result = _run("--dry-run", "--out", str(out))
    assert result.returncode == 0, result.stderr

    for phase in PHASE_NAMES:
        assert phase in result.stdout, f"missing phase name {phase!r} in output"
    for name in TARGET_NAMES:
        assert name in result.stdout

    assert "deploy.sh --arch arm64 --variant macos15" in result.stdout
    assert "deploy.sh --arch arm64 --variant macos12" in result.stdout
    assert "deploy.sh --arch x86_64 --variant macos15" in result.stdout
    assert "deploy.sh --arch x86_64 --variant macos12" in result.stdout
    assert "deploy-linux.sh --arch aarch64" in result.stdout
    assert "deploy-linux.sh --arch x86_64" in result.stdout

    for name in TARGET_NAMES:
        assert f"{name}.log" in result.stdout

    import _pva

    assert f"Version:          {_pva.__version__}" in result.stdout

    # A dry run resolves the paths but creates nothing.
    assert not out.exists()


def test_targets_subset_and_forwarded_flags():
    result = _run(
        "--dry-run",
        "--targets",
        "macos12-arm64,linux-x86_64",
        "--no-smoke",
        "--skip-env",
        "--out",
        "desktop",
    )
    assert result.returncode == 0, result.stderr

    assert "macos12-arm64" in result.stdout
    assert "linux-x86_64" in result.stdout
    assert "macos15-arm64" not in result.stdout
    assert "macos15-x86_64" not in result.stdout
    assert "macos12-x86_64" not in result.stdout
    assert "linux-aarch64" not in result.stdout

    desktop = str(Path.home() / "Desktop")
    assert desktop in result.stdout

    macos_line = next(
        line for line in result.stdout.splitlines() if line.strip().startswith("macos12-arm64:")
    )
    linux_line = next(
        line for line in result.stdout.splitlines() if line.strip().startswith("linux-x86_64:")
    )
    assert "--variant macos12" in macos_line
    assert "--no-smoke" in macos_line
    assert "--no-smoke" in linux_line
    assert "--skip-env" in macos_line
    assert "--skip-env" not in linux_line


def test_targets_rejects_old_macos_names():
    result = _run("--targets", "macos-arm64")
    assert result.returncode != 0
    message = result.stdout + result.stderr
    for name in TARGET_NAMES:
        assert name in message

    result = _run("--targets", "macos13-arm64")
    assert result.returncode != 0
    message = result.stdout + result.stderr
    for name in TARGET_NAMES:
        assert name in message


def test_prepare_envs_dry_run_lists_env_only_commands():
    result = _run("--dry-run", "--prepare-envs")
    assert result.returncode == 0, result.stderr

    macos_lines = [
        line
        for line in result.stdout.splitlines()
        if line.strip().startswith("macos") and "deploy.sh" in line
    ]
    assert len(macos_lines) == 4, "expected four macOS command lines in --prepare-envs dry run"
    for line in macos_lines:
        assert "--env-only" in line
        assert "--variant macos1" in line

    assert "linux-aarch64: skipped" in result.stdout
    assert "linux-x86_64: skipped" in result.stdout
    commands_section = result.stdout.split("Commands that would run:", 1)[1]
    assert "deploy-linux.sh" not in commands_section


def test_prepare_envs_real_run_reports_skipped_targets_in_summary(tmp_path):
    # A real (non-dry-run) --prepare-envs pass over Linux-only targets never
    # shells out to deploy.sh/deploy-linux.sh or touches Docker -- both
    # targets are skipped before any command is built -- so this is safe
    # and cheap to run for real. A skipped target must still appear in the
    # Summary, with status `skipped` and no log line.
    out = tmp_path / "somewhere"
    result = _run(
        "--targets", "linux-x86_64,linux-aarch64", "--prepare-envs", "--out", str(out)
    )
    assert result.returncode == 0, result.stderr

    assert "linux-x86_64: skipped" in result.stdout
    assert "linux-aarch64: skipped" in result.stdout

    summary_section = result.stdout.rsplit("Summary", 1)[1]
    assert summary_section.count("Target:          linux-x86_64") == 1
    assert summary_section.count("Target:          linux-aarch64") == 1
    assert summary_section.count("  status:        skipped") == 2
    # A skipped target has no log path (RESULT_LOG holds an empty string
    # for it) -- phase_summary must not print a log line for it.
    assert "log:" not in summary_section


def test_identity_and_notarize_forward_to_macos_targets_only():
    identity = "Developer ID Application: Test (ABCDE12345)"
    result = _run(
        "--dry-run",
        "--targets",
        "macos15-arm64,linux-x86_64",
        "--identity",
        identity,
        "--notarize",
        "PVA-notary",
    )
    assert result.returncode == 0, result.stderr

    macos_line = next(
        line for line in result.stdout.splitlines() if line.strip().startswith("macos15-arm64:")
    )
    linux_line = next(
        line for line in result.stdout.splitlines() if line.strip().startswith("linux-x86_64:")
    )
    assert "--identity" in macos_line
    assert identity in macos_line
    assert "--notarize PVA-notary" in macos_line
    assert "--identity" not in linux_line
    assert "--notarize" not in linux_line


def test_identity_and_notarize_require_values():
    result = _run("--identity")
    assert result.returncode != 0
    assert "--identity requires a value" in (result.stdout + result.stderr)

    result = _run("--notarize")
    assert result.returncode != 0
    assert "--notarize requires a value" in (result.stdout + result.stderr)

"""Tests for the root ``deploy.sh`` script.

Run explicitly (``pyproject.toml``'s ``testpaths`` is not modified for
this pre-release deploy tooling)::

    conda run -n pyvisual-apps-dev python -m pytest deploy/tests -q
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DEPLOY_SH = REPO_ROOT / "deploy.sh"
HOST_ARCH = platform.machine()

PHASE_NAMES = (
    "Preflight",
    "Environment",
    "Icon",
    "Build",
    "Audit",
    "Sign",
    "Smoke test",
    "Notarize",
    "DMG",
    "Summary",
)


DEV_ID = "Developer ID Application: Test (ABCDE12345)"


def _run(
    *args: str, timeout: float = 60, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(DEPLOY_SH), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )


def test_bash_syntax_ok():
    result = subprocess.run(
        ["bash", "-n", str(DEPLOY_SH)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_sign_phase_codesigns_the_bundled_ffmpeg():
    """Always-on: the Sign phase must codesign the nested ffmpeg
    executable ahead of the app-level sign, or notarization later
    rejects the unsigned binary inside an otherwise-signed bundle."""
    text = DEPLOY_SH.read_text()
    assert "Contents/Frameworks/ffmpeg" in text
    nested = text[text.index("Codesigning nested executable") :]
    nested = nested[: nested.index('codesign failed for ${ffmpeg_path}')]
    assert '--entitlements "${ENTITLEMENTS_FILE}"' in nested
    assert "--timestamp" in nested

    app_level = text[text.index('echo "✔︎ Codesigning: ${app_path}') :]
    app_level = app_level[: app_level.index('codesign failed for ${app_path}')]
    assert "--timestamp" in app_level


def test_help_exits_zero_and_prints_usage():
    result = _run("--help")
    assert result.returncode == 0, result.stderr
    assert "Usage" in result.stdout


def test_unknown_flag_exits_nonzero_with_message():
    result = _run("--frobnicate")
    assert result.returncode != 0
    assert "Unknown option" in (result.stdout + result.stderr)


@pytest.mark.skipif(
    shutil.which("conda") is None, reason="conda not on PATH (preflight requires it)"
)
def test_dry_run_skip_env_reports_phases_and_config_without_side_effects():
    build_dir = REPO_ROOT / "pva-deploy" / f"{HOST_ARCH}-macos15" / "build"
    dist_dir = REPO_ROOT / "pva-deploy" / f"{HOST_ARCH}-macos15" / "dist"
    build_existed = build_dir.exists()
    dist_existed = dist_dir.exists()
    build_mtime = build_dir.stat().st_mtime if build_existed else None
    dist_mtime = dist_dir.stat().st_mtime if dist_existed else None

    result = _run("--dry-run", "--skip-env")

    assert result.returncode == 0, result.stderr
    for phase in PHASE_NAMES:
        assert phase in result.stdout, f"missing phase name {phase!r} in output"
    assert "PVA" in result.stdout
    assert "com.predsci.pva" in result.stdout

    # No side effects: build/dist untouched (created, or mtimes bumped).
    if build_existed:
        assert build_dir.stat().st_mtime == build_mtime
    else:
        assert not build_dir.exists()
    if dist_existed:
        assert dist_dir.stat().st_mtime == dist_mtime
    else:
        assert not dist_dir.exists()


@pytest.mark.skipif(
    shutil.which("conda") is None, reason="conda not on PATH (preflight requires it)"
)
def test_version_defaults_to_pva_dunder_version():
    """With no ``--version`` override, the resolved version comes
    from ``_pva/__init__.py``'s ``__version__`` (``git describe``/
    ``0.0.0`` are only a last-resort fallback)."""
    import _pva

    result = _run("--dry-run", "--skip-env")
    assert result.returncode == 0, result.stderr
    assert f"Version:          {_pva.__version__}" in result.stdout


@pytest.mark.skipif(
    shutil.which("conda") is None, reason="conda not on PATH (preflight requires it)"
)
def test_version_override_flag_wins():
    result = _run("--dry-run", "--skip-env", "--version", "9.9.9")
    assert result.returncode == 0, result.stderr
    assert "Version:          9.9.9" in result.stdout


@pytest.mark.skipif(
    shutil.which("conda") is None, reason="conda not on PATH (preflight requires it)"
)
def test_out_flag_relocates_build_and_dist(tmp_path):
    out = tmp_path / "somewhere"
    result = _run("--dry-run", "--skip-env", "--out", str(out))

    assert result.returncode == 0, result.stderr
    arch_dir = out / "pva-deploy" / f"{HOST_ARCH}-macos15"
    assert f"Output folder:    {arch_dir}" in result.stdout
    assert f"build dir:      {arch_dir / 'build'}" in result.stdout
    assert f"dist dir:       {arch_dir / 'dist'}" in result.stdout
    # A dry run resolves the paths but creates nothing.
    assert not out.exists()


@pytest.mark.skipif(
    shutil.which("conda") is None, reason="conda not on PATH (preflight requires it)"
)
def test_out_desktop_shorthand():
    result = _run("--dry-run", "--skip-env", "--out", "desktop")
    assert result.returncode == 0, result.stderr
    arch_dir = Path.home() / "Desktop" / "pva-deploy" / f"{HOST_ARCH}-macos15"
    assert f"Output folder:    {arch_dir}" in result.stdout


def test_out_requires_value():
    result = _run("--out")
    assert result.returncode != 0
    assert "--out requires a value" in (result.stdout + result.stderr)


def test_arch_rejects_unknown_value():
    result = _run("--arch", "mips")
    assert result.returncode != 0
    message = result.stdout + result.stderr
    assert "arm64" in message
    assert "x86_64" in message


@pytest.mark.skipif(
    shutil.which("conda") is None, reason="conda not on PATH (preflight requires it)"
)
def test_dry_run_reports_arch_env_subdir_and_dmg():
    result = _run("--dry-run", "--skip-env", "--arch", "x86_64")
    assert result.returncode == 0, result.stderr
    assert "Arch:             x86_64" in result.stdout
    assert "Conda subdir:     osx-64" in result.stdout
    expected_env = "pyvisual-apps-deploy" if HOST_ARCH == "x86_64" else "pyvisual-apps-deploy-x86_64"
    assert f"Conda env:        {expected_env}" in result.stdout
    expected_timeout = "180" if HOST_ARCH == "x86_64" else "900"
    assert f"Smoke timeout:    {expected_timeout}" in result.stdout
    assert str(REPO_ROOT / "pva-deploy" / "x86_64-macos15" / "dist") in result.stdout
    assert f"PVA-{_resolved_version()}-x86_64-macos15.dmg" in result.stdout
    assert "Variant:          macos15" in result.stdout
    assert "Min macOS:        15.0" in result.stdout
    recipe_line = next(
        line for line in result.stdout.splitlines() if line.strip().startswith("Env recipe:")
    )
    assert recipe_line.endswith("environment.yml")


@pytest.mark.skipif(
    shutil.which("conda") is None, reason="conda not on PATH (preflight requires it)"
)
def test_dry_run_host_arch_uses_default_env_and_timeout():
    result = _run("--dry-run", "--skip-env")
    assert result.returncode == 0, result.stderr
    assert f"Arch:             {HOST_ARCH}" in result.stdout
    assert "Conda env:        pyvisual-apps-deploy " in result.stdout
    assert "Smoke timeout:    180" in result.stdout
    assert str(REPO_ROOT / "pva-deploy" / f"{HOST_ARCH}-macos15" / "dist") in result.stdout
    assert f"PVA-{_resolved_version()}-{HOST_ARCH}-macos15.dmg" in result.stdout


@pytest.mark.skipif(
    shutil.which("conda") is None, reason="conda not on PATH (preflight requires it)"
)
def test_dry_run_macos12_variant():
    result = _run("--dry-run", "--skip-env", "--variant", "macos12", "--arch", "x86_64")
    assert result.returncode == 0, result.stderr
    expected_env = (
        "pyvisual-apps-deploy-macos12"
        if HOST_ARCH == "x86_64"
        else "pyvisual-apps-deploy-x86_64-macos12"
    )
    assert f"Conda env:        {expected_env}" in result.stdout
    recipe_line = next(
        line for line in result.stdout.splitlines() if line.strip().startswith("Env recipe:")
    )
    assert recipe_line.endswith("environment-macos12.yml")
    assert "Variant:          macos12" in result.stdout
    assert "Min macOS:        12.0" in result.stdout
    assert str(REPO_ROOT / "pva-deploy" / "x86_64-macos12" / "dist") in result.stdout
    assert "-x86_64-macos12.dmg" in result.stdout


def test_variant_rejects_unknown_value():
    result = _run("--variant", "macos11")
    assert result.returncode != 0
    message = result.stdout + result.stderr
    assert "macos15" in message
    assert "macos12" in message


def test_variant_requires_value():
    result = _run("--variant")
    assert result.returncode != 0
    assert "--variant requires a value" in (result.stdout + result.stderr)


def test_deploy_sh_wires_the_min_os_audit():
    text = DEPLOY_SH.read_text()
    assert "check_min_os.py" in text
    assert "PVA_MIN_MACOS" in text


def test_smoke_timeout_requires_positive_integer():
    result = _run("--smoke-timeout", "abc")
    assert result.returncode != 0

    result = _run("--smoke-timeout", "0")
    assert result.returncode != 0


@pytest.mark.skipif(
    shutil.which("conda") is None, reason="conda not on PATH (preflight requires it)"
)
def test_env_only_reported_in_dry_run():
    result = _run("--dry-run", "--skip-env", "--env-only")
    assert result.returncode == 0, result.stderr
    assert "Env only:         true" in result.stdout


def _resolved_version() -> str:
    import _pva

    return _pva.__version__


def test_notarize_requires_value():
    result = _run("--notarize")
    assert result.returncode != 0
    assert "--notarize requires a value" in (result.stdout + result.stderr)


def test_developer_id_without_notarize_is_rejected():
    result = _run("--dry-run", "--skip-env", "--identity", DEV_ID)
    assert result.returncode != 0
    assert "--notarize" in (result.stdout + result.stderr)


def test_notarize_with_adhoc_identity_is_rejected():
    result = _run("--dry-run", "--skip-env", "--notarize", "PVA-notary")
    assert result.returncode != 0
    assert "Developer ID" in (result.stdout + result.stderr)


@pytest.mark.skipif(
    shutil.which("conda") is None, reason="conda not on PATH (preflight requires it)"
)
def test_dry_run_reports_identity_and_notary_profile():
    result = _run("--dry-run", "--skip-env", "--identity", DEV_ID, "--notarize", "PVA-notary")
    assert result.returncode == 0, result.stderr
    assert f"Signing identity: {DEV_ID}" in result.stdout
    assert "Notary profile:   PVA-notary" in result.stdout
    assert "--dry-run skips the keychain and notarytool checks" in result.stderr


@pytest.mark.skipif(
    shutil.which("conda") is None, reason="conda not on PATH (preflight requires it)"
)
def test_env_vars_default_identity_and_profile():
    env = {**os.environ, "PVA_SIGN_IDENTITY": DEV_ID, "PVA_NOTARY_PROFILE": "PVA-notary"}
    result = _run("--dry-run", "--skip-env", env=env)
    assert result.returncode == 0, result.stderr
    assert f"Signing identity: {DEV_ID}" in result.stdout
    assert "Notary profile:   PVA-notary" in result.stdout
    assert "--dry-run skips the keychain and notarytool checks" in result.stderr


@pytest.mark.skipif(
    shutil.which("conda") is None, reason="conda not on PATH (preflight requires it)"
)
def test_flags_override_env():
    env = {**os.environ, "PVA_SIGN_IDENTITY": DEV_ID, "PVA_NOTARY_PROFILE": "from-env"}
    result = _run("--dry-run", "--skip-env", "--notarize", "other", env=env)
    assert result.returncode == 0, result.stderr
    assert "Notary profile:   other" in result.stdout
    assert "from-env" not in result.stdout


def test_notarize_phase_submits_zip_and_staples_app():
    text = DEPLOY_SH.read_text()
    notarize = text[text.index("phase_notarize() {") :]
    notarize = notarize[: notarize.index("phase_dmg() {")]
    assert "ditto -c -k --keepParent" in notarize
    assert '_notarize_and_staple "${zip}" "${app_path}"' in notarize
    assert "spctl --assess --type execute" in notarize

    helper = text[text.index("_notarize_and_staple() {") :]
    helper = helper[: helper.index("\n}\n")]
    assert "notarytool submit" in helper
    assert "stapler staple" in helper

    dmg = text[text.index("phase_dmg() {") :]
    dmg = dmg[: dmg.index("phase_summary() {")]
    assert "codesign --force --timestamp" in dmg
    assert '_notarize_and_staple "${DMG_PATH}" "${DMG_PATH}"' in dmg
    assert "spctl --assess --type install" in dmg


def test_build_exports_strict_bundle_codesign():
    text = DEPLOY_SH.read_text()
    build = text[text.index("phase_build() {") :]
    build = build[: build.index("phase_audit() {")]
    pyinstaller_line = next(line for line in build.splitlines() if "pyinstaller --noconfirm" in line)
    assert "PYINSTALLER_STRICT_BUNDLE_CODESIGN_ERROR=1" in pyinstaller_line
    assert "PVA_SIGN_IDENTITY" in build

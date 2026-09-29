"""Tests for ``deploy/pva_entry.py``'s smoke-test mode.

These tests guard against a DMG-installed app that fails to launch
with a missing asdf JSON-schema data file while a bare "still alive
after 8s" heuristic reports success anyway (matplotlib's first-run
font-cache build alone can exceed 8s). ``pva_entry.py``'s
``PVA_SMOKE_TEST=1`` mode is the actual pass/fail signal (deploy.sh's
Smoke test phase waits for real exit + the ``PVA_SMOKE_OK`` marker);
these tests exercise that mode directly.

The subprocess test is GUI-gated behind ``PVA_GUI_TESTS=1`` (see
``pyproject.toml``'s ``gui`` marker and ``_pva/tests/conftest.py``):
the *dev* env segfaults on headless GUI runs due to a dual-Qt clash
(memory ``psi-stack-env``), so this only runs where the caller has
explicitly opted in (e.g. the deploy env, with
``QT_QPA_PLATFORM=offscreen``).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PVA_ENTRY = REPO_ROOT / "deploy" / "pva_entry.py"


def test_pva_entry_source_compiles_and_has_smoke_branch():
    """Always-on: no interpreter/env needed, just a syntax + text check."""
    source = PVA_ENTRY.read_text()
    compile(source, str(PVA_ENTRY), "exec")
    assert "PVA_SMOKE_TEST" in source
    assert "PVA_SMOKE_OK" in source


def test_pva_entry_source_checks_the_bundled_ffmpeg():
    """Always-on twin of the above: the smoke test runs the bundled
    ffmpeg's own ``-version`` and refuses a GPL build."""
    source = PVA_ENTRY.read_text()
    assert "-version" in source
    assert "--enable-gpl" in source
    assert "--enable-libopenh264" in source
    assert "PVA_SMOKE_FFMPEG" in source


@pytest.mark.gui
@pytest.mark.skipif(
    not os.environ.get("PVA_GUI_TESTS"),
    reason="needs a running QApplication (set PVA_GUI_TESTS=1); "
    "the dev env segfaults on headless GUI runs (memory psi-stack-env)",
)
def test_pva_entry_smoke_mode_from_source(tmp_path):
    smoke_home = tmp_path / "pva-home"
    smoke_home.mkdir()

    env = dict(os.environ)
    env["PVA_SMOKE_TEST"] = "1"
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    env["PVA_HOME"] = str(smoke_home)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")

    result = subprocess.run(
        [sys.executable, str(PVA_ENTRY)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, (
        f"exit {result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    assert "PVA_SMOKE_OK" in result.stdout

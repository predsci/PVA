"""Guard: the legacy conda env names must not reappear in tracked files."""

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# Built from parts so this file does not match itself.
LEGACY_NEEDLES = (
    "pyvisual-apps" + "-dev",
    "pyvisual-apps" + "-deploy",
)


def test_no_legacy_env_names():
    listing = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    offenders = []
    for rel in filter(None, listing.split("\0")):
        path = REPO_ROOT / rel
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if any(needle in line for needle in LEGACY_NEEDLES):
                offenders.append(f"{rel}:{lineno}")
    assert not offenders, "legacy env names found: " + ", ".join(offenders)

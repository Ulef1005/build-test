"""Guard: no booklet PDFs or booklet folders may be tracked in the repository."""

from __future__ import annotations

import pathlib
import subprocess

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_no_tracked_pdf_or_booklets() -> None:
    try:
        result = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "ls-files"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        pytest.skip("git is unavailable")
    if result.returncode != 0:
        pytest.skip("not a git checkout")
    bad = []
    for line in result.stdout.splitlines():
        name = line.strip()
        if not name:
            continue
        path = pathlib.PurePosixPath(name)
        if name.lower().endswith(".pdf") or "booklets" in [part.lower() for part in path.parts]:
            bad.append(name)
    assert bad == [], f"private files are tracked: {bad}"

"""Regression test for the original 2024 script ``solve.py`` (kept for comparison).

Bug: ``CLEAR = 'cls'`` was hard-coded, so on Linux/macOS every animation frame spawned a shell that
failed with ``sh: cls: not found`` (exit status 127).
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(os.name == "nt", reason="checks the POSIX clear-screen path")
def test_original_script_runs_on_posix_without_cls_errors():
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TERM": "dumb"}
    proc = subprocess.run(
        [sys.executable, "solve.py"],
        cwd=ROOT,
        input="\n",  # answers the "Press Enter" prompt
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "cls: not found" not in proc.stderr
    assert "The solution is verified" in proc.stdout

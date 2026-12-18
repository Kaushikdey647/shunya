"""Ruff + mypy contracts for the code-quality tooling backlog (#41)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCOPE = ["shunya/algorithm", "shunya/time"]


def test_ruff_algorithm_and_time() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "ruff", "check", *SCOPE, "--select", "UP,B,SIM,BLE,PLR0913,C901"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_mypy_strict_algorithm_and_time() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "mypy", "--config-file", str(ROOT / "pyproject.toml"), *SCOPE],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

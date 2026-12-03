"""Entrypoint wrapper for running StrataRoute's benchmark suite."""

from __future__ import annotations

import runpy
from pathlib import Path


def main() -> None:
    script = Path(__file__).resolve().parents[2] / "benchmarks" / "run_benchmarks.py"
    runpy.run_path(str(script), run_name="__main__")

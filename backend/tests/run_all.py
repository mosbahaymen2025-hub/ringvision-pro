"""Run every backend test script and report pass/fail. Usage: python tests/run_all.py (from backend/)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

TESTS = [
    "test_core_modules.py",
    "test_ml_classifier.py",
    "test_multi_round_geometry.py",
    "test_sequence_model.py",
]


def main() -> int:
    here = Path(__file__).resolve().parent
    failed = []
    for name in TESTS:
        print(f"\n===== {name} =====", flush=True)
        proc = subprocess.run([sys.executable, str(here / name)])
        if proc.returncode != 0:
            failed.append(name)
    print("\n===== SUMMARY =====")
    for name in TESTS:
        print(("FAIL " if name in failed else "PASS ") + name)
    print(f"{len(TESTS) - len(failed)}/{len(TESTS)} test files passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

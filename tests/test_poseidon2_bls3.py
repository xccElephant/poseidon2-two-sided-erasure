"""Tests for Poseidon2-256 (t = 3, HorizenLabs BLS12-381, alpha = 5) eigenvector skip & witnesses."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_standalone_verify_poseidon2_bls3_script():
    proc = subprocess.run(
        [sys.executable, "-O", str(ROOT / "verify_poseidon2_bls3.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert "ALL POSEIDON2-256 (t=3, BLS12-381) CHECKS PASSED 100% BIT-FOR-BIT" in proc.stdout

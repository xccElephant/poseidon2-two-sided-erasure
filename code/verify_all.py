#!/usr/bin/env python3
"""
CLI summary runner invoking the unified Poseidon2-64 and Poseidon2-31 verification suite
(pure-Python pytest suite + standalone witness verifier + unified witness table check).

Author: Chucheng Xiang <xcc2020@mail.ustc.edu.cn> (ORCID: 0009-0000-3310-5528)
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    cmds = [
        [sys.executable, "-m", "pytest", "-v"],
        [sys.executable, str(ROOT / "scripts" / "verify_witnesses.py"), str(ROOT / "data" / "witnesses.json")],
        [sys.executable, str(ROOT / "scripts" / "ingest_witnesses.py"), "--check-only"],
        [sys.executable, "-O", str(ROOT / "verify_pqpok_ci.py")],
        [sys.executable, "-O", str(ROOT / "verify_poseidon2_bls3.py")],
    ]
    for cmd in cmds:
        rc = subprocess.call(cmd, cwd=str(ROOT))
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

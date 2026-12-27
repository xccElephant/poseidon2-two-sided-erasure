"""Tests for Track B: PQ-PoK / Fiat-Shamir Correlation Intractability on Plonky3 DuplexChallenger."""

import subprocess
import sys
from pathlib import Path

from poseidon2_erasure.complexity import compute_pqpok_ci_sota

ROOT = Path(__file__).resolve().parent.parent


def test_pqpok_ci_sota_numbers():
    s = compute_pqpok_ci_sota()
    assert s["kb24_rf3_setup_degrees"] == [3, 3, 3, 3, 9, 9, 9, 9]
    assert s["kb24_rf3_setup_bezout"] == 531441
    assert abs(s["kb24_rf3_setup_fglm_281_bits"] - 53.445) < 0.01
    assert abs(s["kb24_rf3_full_di2_bits"] - 123.627) < 0.002
    assert abs(s["target_kb_bits"] - 123.955) < 0.002
    assert s["kb24_rf3_full_di2_bits"] < s["target_kb_bits"]
    assert s["kb24_rf3_full_di2_n4_bits"] > s["target_kb_bits"]

    # Strict sponge vs compression distinction at omega = 2.81
    kb24_sp = s["kb24_strict_sponge_rf3"]["ours"]
    assert kb24_sp["vil_281"][0] == 12  # 20/31 rounds in strict sponge
    assert kb24_sp["gb4_281"][0] == 11
    assert kb24_sp["gb4_237"][0] == 16  # 24/31 rounds at omega = 2.37134
    assert kb24_sp["gb4_200"][0] == 23  # 31/31 idealized D_I^2 threshold

    kb24_cmp = s["kb24_compression_rf4"]["ours"]
    assert kb24_cmp["gb4_281"][0] == 17  # 25/31 rounds in compression mode
    assert kb24_cmp["vil_281"][0] == 16

    # GL-8 strict sponge SumCheck (r_F = 0, Theorem 1A alone -> 25/30 rounds at omega = 2.0)
    gl8 = s["gl8_strict_sponge_sumcheck"]["ours"]
    assert gl8["rf_rem"] == 7
    assert gl8["vil_281"][0] == 13
    assert gl8["gb4_200"][0] == 17


def test_standalone_verify_pqpok_ci_script():
    proc = subprocess.run(
        [sys.executable, "-O", str(ROOT / "verify_pqpok_ci.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert "ALL PQ-PoK / FIAT-SHAMIR CI CHECKS PASSED 100% BIT-FOR-BIT" in proc.stdout

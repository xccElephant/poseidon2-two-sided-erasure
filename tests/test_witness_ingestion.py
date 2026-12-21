"""Tests for scripts/ingest_witnesses.py and scripts/verify_witnesses.py across all 25 concrete witness entries."""

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from poseidon2_erasure.attacks import build_t16_rf2_skip, eval_from_post_E1_sbox
from poseidon2_erasure.linalg import find_roots_fp, poly_sub
from poseidon2_erasure.specs_31 import P_KB, make_plonky3_31

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import ingest_witnesses  # noqa: E402


def test_ingest_all_verified_witnesses_end_to_end(tmp_path):
    """Deterministically verify all 25 concrete witness entries (39 distinct inputs) bit-for-bit."""
    out_tex = tmp_path / "witness_table.tex"
    rc = ingest_witnesses.main(
        [
            "--input",
            str(ROOT / "data" / "witnesses_v1.json"),
            "--input",
            str(ROOT / "data" / "witnesses.json"),
            "--output",
            str(out_tex),
        ]
    )
    assert rc == 0
    tex = out_tex.read_text(encoding="utf-8")
    assert r"\begin{tabular}" in tex
    assert "Plonky3 KB-16" in tex
    assert "Plonky3 KB-24" in tex
    assert "Plonky3 M31-16" in tex
    assert "HorizenLabs GL-8" in tex
    assert "Plonky3 GL-8" in tex
    assert "472{,}176" in tex
    assert "5{,}764{,}801" in tex
    assert "128b proj." in tex
    assert "Full 256b collision" in tex
    assert r"\end{tabular}" in tex


def test_standalone_verify_witnesses_script():
    """Run zero-dependency standalone scripts/verify_witnesses.py against data/witnesses.json."""
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_witnesses.py"), str(ROOT / "data" / "witnesses.json")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert "ALL 16 WITNESS ENTRIES + 4 OFFICIAL KATS VERIFIED BIT-FOR-BIT" in proc.stdout


def test_ingest_poseidon31_concrete_witness_and_tamper_rejection(tmp_path):
    perm = make_plonky3_31("kb", 16, RF=4, RP=0)
    rng = random.Random(202631)
    S0 = [rng.randrange(P_KB) for _ in range(4)]
    _, x_from_X2, post_E1 = build_t16_rf2_skip(perm, S0, pair=(1, 2))
    x_witness = None
    for trial in range(50):
        c2, c3, yv = rng.randrange(P_KB), rng.randrange(P_KB), rng.randrange(P_KB)
        _, up, _ = eval_from_post_E1_sbox(perm, post_E1([[0, 1], [yv], [c2], [c3]]), stop_at_ulast=True)
        roots = find_roots_fp(poly_sub(up[0], up[4], P_KB), P_KB, seed=trial + 1)
        if roots:
            x_witness = x_from_X2([roots[0], yv, c2, c3])
            break
    assert x_witness is not None

    good_json = tmp_path / "p31_good.json"
    good_json.write_text(
        json.dumps(
            {
                "witnesses": [
                    {
                        "id": "p3-kb16-rf4-rp0-lane0",
                        "field": "koalabear",
                        "t": 16,
                        "RF": 4,
                        "RP": 0,
                        "mode": "block_diff_erasure",
                        "erased_lanes": [0],
                        "deg_x": 3,
                        "deg_res": 9,
                        "solver": "Python",
                        "time_sec": 0.02,
                        "x": x_witness,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    out_tex = tmp_path / "p31_table.tex"
    assert ingest_witnesses.main(["--input", str(good_json), "--output", str(out_tex)]) == 0
    assert "Plonky3 KB-16" in out_tex.read_text(encoding="utf-8")

    # Verify 1-bit tamper is rejected immediately
    bad_x = list(x_witness)
    bad_x[0] = (bad_x[0] + 1) % P_KB
    with pytest.raises(AssertionError):
        ingest_witnesses.verify_witness_entry(
            {
                "id": "tampered",
                "field": "koalabear",
                "t": 16,
                "RF": 4,
                "RP": 0,
                "mode": "block_diff_erasure",
                "erased_lanes": [0],
                "x": bad_x,
            }
        )

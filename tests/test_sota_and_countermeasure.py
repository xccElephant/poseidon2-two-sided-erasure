"""Tests for 2026/1905 calibration, full Poseidon2-64/31 SOTA tables, and M_4 (x) P_k countermeasure for t=8..24."""

import math

from poseidon2_erasure.complexity import (
    compute_poseidon31_sota,
    compute_poseidon64_sota,
    log2_M,
    log2_villard_1905,
    rf3_per_lane_solvability_prob,
)
from poseidon2_erasure.countermeasure import audit_countermeasure_width
from poseidon2_erasure.specs_31 import P_KB, P_M31
from poseidon2_erasure.specs_64 import HL_M4, P3_M4


def test_reproduce_2026_1905_tables_2_and_3():
    # All 6 columns of ePrint 2026/1905 Table 2
    t2 = [
        (128, 3, 41, 151, 32),
        (128, 5, 27, 162, 18),
        (128, 7, 22, 169, 13),
        (256, 3, 84, 265, 80),
        (256, 5, 57, 278, 51),
        (256, 7, 50, 300, 40),
    ]
    for sec, d, rp_f, vil_t2, maxrp_t2 in t2:
        est = log2_villard_1905(7, rp_f, d, 2.81)
        assert abs(est - vil_t2) <= 0.9
        maxrp_est = max(r for r in range(rp_f + 1) if log2_villard_1905(7, r, d, 2.81) < sec)
        assert maxrp_est == maxrp_t2

    # All 5 rows of ePrint 2026/1905 Table 3
    t3 = [(4, 27), (5, 31), (6, 34), (7, 37), (8, 39)]
    for rp, vil_t3 in t3:
        assert abs(log2_villard_1905(2, rp, 3, 2.81) - vil_t3) <= 1.05


def test_poseidon64_sota_bounds():
    s = compute_poseidon64_sota()
    # omega = 2.81
    assert s[2.81]["col_rf8_base"][0] == -1 and s[2.81]["col_rf8_ours"][0] == 1
    assert abs(s[2.81]["col_rf8_ours"][1] - 125.9) < 0.1
    assert s[2.81]["col_rf6_base"][0] == 3 and s[2.81]["col_rf6_ours"][0] == 4
    assert s[2.81]["pre_rf8_base"][0] == 13 and s[2.81]["pre_rf8_ours"][0] == 14
    assert abs(s[2.81]["pre_rf8_ours"][1] - 252.2) < 0.1
    assert abs(s[2.81]["cico4_gb_speedup_bits"] - 31.6) < 0.1
    # omega = 2.0
    assert s[2.0]["col_rf8_base"][0] == 0 and s[2.0]["col_rf8_ours"][0] == 2
    assert abs(s[2.0]["col_rf8_ours"][1] - 127.5) < 0.1
    assert s[2.0]["col_rf6_base"][0] == 3 and s[2.0]["col_rf6_ours"][0] == 5
    assert s[2.0]["pre_rf8_base"][0] == 15 and s[2.0]["pre_rf8_ours"][0] == 16


def test_poseidon31_sota_bounds():
    s = compute_poseidon31_sota()

    # Row 1: KB-16 RF=8 248b collision (first RF=8 break)
    assert s[2.81]["kb16_rf8_col_base"][0] == -1 and s[2.81]["kb16_rf8_col_ours"][0] == 0
    assert abs(s[2.81]["kb16_rf8_col_ours"][1] - 123.92) < 0.02
    assert s[2.81]["kb16_rf8_col_ours_exactp"][0] == 0
    assert s[2.0]["kb16_rf8_col_ours"][0] == 0 and abs(s[2.0]["kb16_rf8_col_ours"][1] - 122.78) < 0.02
    assert s[2.81]["kb16_rf8_col_l55"][0] == -1 and s[2.0]["kb16_rf8_col_l55"][0] == -1
    assert s[2.81]["kb16_rf8_col_l55_sponge"][0] == -1 and s[2.0]["kb16_rf8_col_l55_sponge"][0] == -1

    # Row 2 & 3: KB-16 RF=6 (official-RC C_noFF s=3, 2-perm sponge, and generic-RC s=4 L5.5 comparison)
    assert s[2.81]["kb16_rf6_col_vil_base"][0] == 1 and s[2.81]["kb16_rf6_col_vil_ours"][0] == 3
    assert s[2.81]["kb16_rf6_col_l55_official_s3"][0] == 1 and s[2.0]["kb16_rf6_col_l55_official_s3"][0] == 6
    assert abs(s[2.81]["kb16_rf6_col_l55_official_s3"][1] - 121.42) < 0.02
    assert abs(s[2.0]["kb16_rf6_col_l55_official_s3"][1] - 118.12) < 0.02
    assert s[2.81]["kb16_rf6_col_l55_sponge"][0] == -1 and s[2.0]["kb16_rf6_col_l55_sponge"][0] == 3
    assert s[2.81]["kb16_rf6_col_l55_generic"][0] == 3 and s[2.0]["kb16_rf6_col_l55_generic"][0] == 9
    assert s[2.81]["kb16_rf6_col_4gb_base"][0] == -1 and s[2.81]["kb16_rf6_col_4gb_ours"][0] == 1
    assert s[2.0]["kb16_rf6_col_4gb_base"][0] == 3 and s[2.0]["kb16_rf6_col_4gb_ours"][0] == 7

    # Row 4: M31-16 RF=6 (exact 2^{123.95} at omega=2.0, strictly < 2^124)
    assert s[2.81]["m31_rf6_col_vil_base"][0] == -1 and s[2.81]["m31_rf6_col_vil_ours"][0] == 0
    assert s[2.0]["m31_rf6_col_vil_ours"][0] == 1
    assert f"{s[2.0]['m31_rf6_col_vil_ours'][1]:.2f}" == "123.95"
    assert s[2.81]["m31_rf6_col_l55_official_s3"][0] == -1 and s[2.0]["m31_rf6_col_l55_official_s3"][0] == 0
    assert abs(s[2.0]["m31_rf6_col_l55_official_s3"][1] - 120.74) < 0.02
    assert s[2.81]["m31_rf6_col_l55_sponge"][0] == -1 and s[2.0]["m31_rf6_col_l55_sponge"][0] == -1
    assert s[2.81]["m31_rf6_col_l55_generic"][0] == -1 and s[2.0]["m31_rf6_col_l55_generic"][0] == 3

    # Exact per-lane and 4-lane s=4 solvability probabilities
    assert rf3_per_lane_solvability_prob(3) == 0.5
    assert rf3_per_lane_solvability_prob(5) == 0.375
    assert abs(s["rf3_s4_prob_kb"] - 1 / 16) < 1e-12
    assert abs(s["rf3_s4_prob_m31"] - 81 / 4096) < 1e-12

    # Row 5: KB-24 RF=8 (r_F=4, auto r_P=2 -> Vil 3->5, 4vGB -1->3 / 5->9)
    assert s[2.81]["kb24_rf8_col_vil_base"][0] == 3 and s[2.81]["kb24_rf8_col_vil_ours"][0] == 5
    assert s[2.81]["kb24_rf8_col_4gb_base"][0] == -1 and s[2.81]["kb24_rf8_col_4gb_ours"][0] == 3
    assert s[2.0]["kb24_rf8_col_4gb_base"][0] == 5 and s[2.0]["kb24_rf8_col_4gb_ours"][0] == 9
    assert s[2.81]["kb24_rf8_col_l55"][0] == -1 and s[2.0]["kb24_rf8_col_l55"][0] == 5

    # Row 6a vs 6b: clean split of C_noFF 0-preimage (in=0) vs true CICO-8 (in=8)
    assert s[2.81]["kb16_rf8_cnoff_4gb_base"][0] == 3 and s[2.81]["kb16_rf8_cnoff_4gb_ours"][0] == 7
    assert s[2.81]["kb16_rf8_cnoff_vil_base"][0] == 9 and s[2.81]["kb16_rf8_cnoff_vil_ours"][0] == 10
    assert s[2.0]["kb16_rf8_cnoff_4gb_base"][0] == 15 and s[2.0]["kb16_rf8_cnoff_4gb_ours"][0] == 19
    assert s[2.0]["kb16_rf8_cnoff_8gb_base"][0] == 22 and s[2.0]["kb16_rf8_cnoff_8gb_ours"][0] == 26
    # True CICO-8 (in=8, r_F=0)
    assert s[2.81]["kb16_rf8_cico8_vil_base"][0] == 6 and s[2.81]["kb16_rf8_cico8_vil_ours"][0] == 7
    assert s[2.0]["kb16_rf8_cico8_4gb_base"][0] == 7 and s[2.0]["kb16_rf8_cico8_4gb_ours"][0] == 11
    assert s[2.0]["kb16_rf8_cico8_8gb_base"][0] == 14 and s[2.0]["kb16_rf8_cico8_8gb_ours"][0] == 18

    # Row 7: M31-16 RF=8 C_noFF 0-preimage & CICO-8
    assert s[2.81]["m31_rf8_cnoff_vil_base"][0] == 3 and s[2.81]["m31_rf8_cnoff_vil_ours"][0] == 4
    assert s[2.0]["m31_rf8_cnoff_4gb_base"][0] == 2 and s[2.0]["m31_rf8_cnoff_4gb_ours"][0] == 6
    assert s[2.0]["m31_rf8_cnoff_vil_base"][0] == 4 and s[2.0]["m31_rf8_cnoff_vil_ours"][0] == 5
    assert s[2.81]["m31_rf8_cico8_vil_base"][0] == 0 and s[2.81]["m31_rf8_cico8_vil_ours"][0] == 1


def test_countermeasure_m4_kron_pk_all_widths():
    """Verify exact minimum row-space weights for M_4 (x) P_k across t = 8, 12, 16, 20, 24."""
    expected_contig = {8: 3, 12: 3, 16: 3, 20: 4, 24: 4}
    for p in (P_KB, P_M31):
        for M4 in (P3_M4, HL_M4):
            for t, exp_w in expected_contig.items():
                res = audit_countermeasure_width(M4, t, p)
                assert res["contig_min_weight"] == exp_w, f"t={t}: expected contig min_wt={exp_w}, got {res}"
                assert res["strided_min_weight"] == 2, f"t={t}: expected strided min_wt=2, got {res}"
                if t == 24:
                    assert res["strided_indices"] == [0, 6, 12, 18, 1, 7, 13, 19]
                    assert res["literal_t16_mask_min_weight_leq2"] is None

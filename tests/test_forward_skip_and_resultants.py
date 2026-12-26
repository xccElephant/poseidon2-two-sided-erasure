"""Tests for forward (X,-X) skipping, exact resultant degrees, C_FF pair=(2,3), 0/6 r_F=3, KB-24 r_F=4, and witness degrees."""

import random

from poseidon2_erasure.attacks import (
    build_t16_rf2_skip,
    build_t24_rf3_skip,
    check_t16_rf3_all6_pairs,
    eval_from_post_E1_sbox,
    gl8_2d_nullspace_basis,
    sample_t16_rf3_s3_skip,
    solve_t16_cff_pair23_instances,
    trace_t16_rf3_s3_degrees,
)
from poseidon2_erasure.complexity import kb24_rf4_setup_costs
from poseidon2_erasure.linalg import (
    exact_degree_from_values,
    mat_vec,
    poly_add,
    poly_eval,
    poly_internal_matmul,
    poly_mds_light,
    poly_pow,
    poly_resultant_scalar,
    poly_scale,
    poly_sub,
)
from poseidon2_erasure.specs_31 import P_KB, P_M31, make_plonky3_31
from poseidon2_erasure.specs_64 import HL_M4, LAMBDA_GOLD, P3_DIAG8_M_1, P3_M4, P_GOLD


def test_t16_closed_form_rf2_skip_bit_for_bit():
    rng = random.Random(2026)
    for field, rf in [("kb", 6), ("m31", 4)]:
        perm = make_plonky3_31(field, 16, RF=rf, RP=2)
        p = perm.p
        for pair in ((1, 2), (2, 3)):
            S0 = [rng.randrange(p) for _ in range(4)]
            _, x_from_X2, post_E1 = build_t16_rf2_skip(perm, S0, pair=pair)
            c2, c3, yv = rng.randrange(p), rng.randrange(p), rng.randrange(p)
            y_polys, u_polys, _ = eval_from_post_E1_sbox(perm, post_E1([[0, 1], [yv], [c2], [c3]]))
            for _ in range(5):
                xv = rng.randrange(p)
                y_true, u_true = perm.permute_with_trace(x_from_X2([xv, yv, c2, c3]))
                assert y_true == [poly_eval(q, xv, p) for q in y_polys]
                assert u_true == [poly_eval(q, xv, p) for q in u_polys]


def test_t16_exact_resultant_degrees_and_witness_lemma52():
    rng = random.Random(2026)

    # Exact empirical deg_X and deg(Res_X) on unmodified Plonky3 t = 16
    cases = [
        ("kb", 4, 2, 3, 9),
        ("kb", 4, 3, 9, 27),
        ("kb", 4, 4, 27, 81),
        ("kb", 6, 0, 27, 729),
        ("m31", 4, 2, 5, 25),
    ]
    for field, RF, RP, exp_dx, exp_res in cases:
        perm = make_plonky3_31(field, 16, RF=RF, RP=RP)
        p = perm.p
        S0 = [rng.randrange(p) for _ in range(4)]
        _, _, post_E1 = build_t16_rf2_skip(perm, S0, pair=(1, 2))
        c2, c3 = rng.randrange(p), rng.randrange(p)
        _, up, trace = eval_from_post_E1_sbox(perm, post_E1([[0, 1], [rng.randrange(p)], [c2], [c3]]), stop_at_ulast=True)
        r0 = poly_sub(up[0], up[4], p)
        r1 = poly_sub(up[1], up[5], p)
        assert len(r0) - 1 == exp_dx and len(r1) - 1 == exp_dx
        if RF == 4 and RP == 2:
            # Verify I_0 and I_1 auto-skip (in0_deg == 0)
            i_labels = [lbl for lbl, _ in trace if lbl.startswith("after_I")]
            assert i_labels == ["after_I0(in0_deg=0)", "after_I1(in0_deg=0)"]

        # Exact resultant degree via forward differences
        N_pts = exp_res + 5
        vals = []
        for yi in range(N_pts):
            _, up_y, _ = eval_from_post_E1_sbox(perm, post_E1([[0, 1], [yi], [c2], [c3]]), stop_at_ulast=True)
            vals.append(poly_resultant_scalar(poly_sub(up_y[0], up_y[4], p), poly_sub(up_y[1], up_y[5], p), p))
        assert exact_degree_from_values(vals, p) == exp_res

    # Exact Lemma 5.2 witness degrees on KB-16: (8,0)->243, (8,2)->1944, (6,4)->1458
    for RF, RP, exp_dx in [(8, 0, 243), (8, 2, 1944), (6, 4, 1458)]:
        perm = make_plonky3_31("kb", 16, RF=RF, RP=RP)
        p = perm.p
        _, _, post_E1 = build_t16_rf2_skip(perm, [rng.randrange(p) for _ in range(4)], pair=(1, 2))
        _, up, _ = eval_from_post_E1_sbox(
            perm, post_E1([[0, 1], [rng.randrange(p)], [rng.randrange(p)], [rng.randrange(p)]]), stop_at_ulast=True
        )
        assert len(poly_sub(up[0], up[4], p)) - 1 == exp_dx
        assert len(poly_sub(up[1], up[5], p)) - 1 == exp_dx

    # Bonus pair=(2,3) RP=0 degree drop (0, 20, 232 at RF=4, 6, 8)
    for RF, exp_dx in [(4, 0), (6, 20), (8, 232)]:
        perm = make_plonky3_31("kb", 16, RF=RF, RP=0)
        p = perm.p
        _, _, post_E1 = build_t16_rf2_skip(perm, [rng.randrange(p) for _ in range(4)], pair=(2, 3))
        _, up, _ = eval_from_post_E1_sbox(
            perm, post_E1([[0, 1], [rng.randrange(p)], [rng.randrange(p)], [rng.randrange(p)]]), stop_at_ulast=True
        )
        assert len(poly_sub(up[0], up[4], p)) - 1 == exp_dx


def test_t16_cff_pair23_solver():
    """Verify C_FF compatibility on t=16 using pair=(2,3) with det(M_4^{-2}[0:2,2:4]) != 0 and O(1) solver."""
    rng = random.Random(777)
    for field, exp_det in [("kb", 292211168), ("m31", 1362118199)]:
        perm = make_plonky3_31(field, 16, RF=4, RP=2)
        p, d = perm.p, perm.d
        h0 = [rng.randrange(p) for _ in range(4)]
        h1 = [rng.randrange(p) for _ in range(4)]
        det22, sols = solve_t16_cff_pair23_instances(perm, h0, h1, trials=40, seed=777)
        assert det22 == exp_det and det22 != 0
        assert len(sols) >= 10  # ~35%-38% of random trials succeed -> ~0.35 p^4 >= p^3 instances

        # Verify bit-for-bit C_FF block-difference erasure on the first 3 solved instances
        for S0 in sols[:3]:
            U, x_from_X2, _ = build_t16_rf2_skip(perm, S0, pair=(2, 3))
            x = x_from_X2([rng.randrange(p) for _ in range(4)])
            y, u = perm.permute_with_trace(x)
            cff = [(y[i] + x[i]) % p for i in range(8)]
            lhs = [(cff[i] - cff[4 + i] - (h0[i] - h1[i])) % p for i in range(4)]
            inv_lhs = mat_vec(perm.M4_inv, lhs, p)
            for lane in (0, 1):
                assert inv_lhs[lane] == (pow(u[lane], d, p) - pow(u[4 + lane], d, p)) % p


def test_t16_2026_306_rf3_zero_of_six_solutions():
    """Verify full 4-lane (s = 4, IN = 0, nu = 16) r_F = 3 skip has 0/6 solutions on official Plonky3 KB-16 and M31-16."""
    expected_lanes = {
        "kb": {
            (0, 1): [2, 0, 0, 2],
            (0, 2): [0, 2, 0, 0],
            (0, 3): [2, 0, 2, 2],
            (1, 2): [2, 0, 0, 0],
            (1, 3): [2, 2, 0, 2],
            (2, 3): [0, 0, 0, 2],
        },
        "m31": {
            (0, 1): [2, 2, 0, 2],
            (0, 2): [0, 2, 0, 2],
            (0, 3): [2, 0, 0, 0],
            (1, 2): [2, 0, 4, 0],
            (1, 3): [0, 4, 0, 0],
            (2, 3): [2, 0, 0, 0],
        },
    }
    for field in ("kb", "m31"):
        perm = make_plonky3_31(field, 16, RF=6, RP=0)
        res = check_t16_rf3_all6_pairs(perm)
        assert len(res) == 6
        for pair, (lane_counts, total_sols) in res.items():
            assert lane_counts == expected_lanes[field][pair]
            assert total_sols == 0, f"Unexpected full 4-lane r_F=3 solution on {field} pair={pair}"


def test_t16_2026_306_rf3_s3_official_solutions_and_degrees():
    """
    Verify partial 3-lane (s = 3, IN = 0, nu = 16) r_F = 3 skip on official Plonky3 KB-16 and M31-16:
    relaxing E_2 to 3 lanes leaves t = V_2[3] free, yielding multiple distinct verified solutions
    with exact Lemma 3.2 Case 2 (s = 3) in0_degs entering I_0..I_3:
      - KB-16: skipped vars [0, 0, 1, 3], unskipped u_3 [2, 6, 18, 54] ((d-1)*d^2 = 18 after I_1)
      - M31-16: skipped vars [0, 0, 1, 5], unskipped u_3 [4, 20, 100, 500] ((d-1)*d^2 = 100 after I_1)
    """
    for field, exp_skipped, exp_unskipped in [
        ("kb", [0, 0, 1, 3], [2, 6, 18, 54]),
        ("m31", [0, 0, 1, 5], [4, 20, 100, 500]),
    ]:
        perm = make_plonky3_31(field, 16, RF=6, RP=6)
        sols = sample_t16_rf3_s3_skip(perm, pair=(1, 2), max_t=300, num_solutions=2, free_lane=3)
        assert len(sols) == 2
        assert sols[0]["t_val"] != sols[1]["t_val"]
        assert sols[0]["U"] != sols[1]["U"]
        degs = trace_t16_rf3_s3_degrees(perm, sols[0], num_int=4, seed=2026)
        for skipped_var in (0, 1, 2):
            assert degs[skipped_var] == exp_skipped
        assert degs[3] == exp_unskipped


def test_t24_rf3_and_rf4_auto_rp2_and_setup_cost():
    """Verify KB-24 r_F=3 O(1) skip AND r_F=4 auto-skipping r_P=2 with D_setup <= 3^12."""
    rng = random.Random(2424)
    perm6 = make_plonky3_31("kb", 24, RF=6, RP=2)
    p, d = perm6.p, perm6.d
    x_from_X3, post_E2 = build_t24_rf3_skip(perm6)
    c2, c3, yv = rng.randrange(p), rng.randrange(p), rng.randrange(p)
    w_p = post_E2([[0, 1], [yv], [c2], [c3]])
    s = poly_mds_light(w_p, p, perm6.M4)
    in0_degs = []
    for rc0 in perm6.rc_int:
        in0_degs.append(len(s[0]) - 1)
        s[0] = poly_pow(poly_add(s[0], [rc0], p), d, p)
        s = poly_internal_matmul(s, perm6.diag_v, p)
    assert in0_degs == [0, 0]  # Both I_0 and I_1 auto-skip!

    # Check r_F = 4 on KB-24 RF=8 RP=3 auto-skips I_0 and I_1 (r_P = 2) and activates I_2
    perm8 = make_plonky3_31("kb", 24, RF=8, RP=3)
    const_blks = [[rng.randrange(p)] for _ in range(16)]
    X4p = [[0, 1], [rng.randrange(p)], [rng.randrange(p)], [rng.randrange(p)]]
    sp = poly_mds_light(const_blks + X4p + [poly_scale(q, -1, p) for q in X4p], p, perm8.M4)
    rf4_in0 = []
    for rc0 in perm8.rc_int:
        rf4_in0.append(len(sp[0]) - 1)
        sp[0] = poly_pow(poly_add(sp[0], [rc0], p), d, p)
        sp = poly_internal_matmul(sp, perm8.diag_v, p)
    assert rf4_in0 == [0, 0, 1]

    # Verify E_2(b1, b2) exact degree 3 => D_setup <= 3^4 * 9^4 = 3^12, and all setup costs < 2^124
    s_i = rng.randrange(1, p)
    b1, b2 = [0, 1], [1, 2]
    b3 = poly_sub([s_i], poly_add(b1, b2, p), p)
    e2 = poly_add(poly_add(poly_pow(b1, 3, p), poly_pow(b2, 3, p), p), poly_pow(b3, 3, p), p)
    assert len(e2) - 1 == 3

    for w in (2.81, 2.0):
        sc = kb24_rf4_setup_costs(w)
        assert sc["D_setup"] == 531441
        assert sc["villard_p_tuples_bits"] < 124.0
        assert sc["gb4_p2_tuples_bits"] < 124.0


def test_gl8_rf2_rp5_2d_nullspace():
    """Verify GL-8 RF=2, RP=5 2D nullspace skips I_0 & I_1 on both M4_P3 and M4_HL -> deg_T = deg(Res_T) = 343."""
    rng = random.Random(64)
    rc_int = [rng.randrange(P_GOLD) for _ in range(5)]
    rc_ext1 = [rng.randrange(P_GOLD) for _ in range(8)]

    for M4 in (P3_M4, HL_M4):
        v1, v2 = gl8_2d_nullspace_basis(M4, P_GOLD)
        base = [rng.randrange(P_GOLD) for _ in range(4)]
        yv = rng.randrange(P_GOLD)
        w = [[(base[j] + yv * v2[j]) % P_GOLD, v1[j]] for j in range(4)]
        w += [poly_scale(w[j], 128, P_GOLD) for j in range(4)]
        s = poly_mds_light(w, P_GOLD, M4)
        in0_degs = []
        for r in range(5):
            in0_degs.append(len(s[0]) - 1)
            s[0] = poly_pow(poly_add(s[0], [rc_int[r]], P_GOLD), 7, P_GOLD)
            s = poly_internal_matmul(s, P3_DIAG8_M_1, P_GOLD)
        assert in0_degs == [0, 0, 1, 7, 49]
        u_last = [poly_add(s[i], [rc_ext1[i]], P_GOLD) for i in range(8)]
        r0 = poly_sub(u_last[4], poly_scale(u_last[0], LAMBDA_GOLD, P_GOLD), P_GOLD)
        r1 = poly_sub(u_last[5], poly_scale(u_last[1], LAMBDA_GOLD, P_GOLD), P_GOLD)
        assert len(r0) - 1 == 343 and len(r1) - 1 == 343

        # Verify exact deg(Res_T) = 7^{RP - 2} at RP = 3 (deg_T = 7, deg(Res_T) = 7)
        vals = []
        for yi in range(15):
            ww = [[(base[j] + yi * v2[j]) % P_GOLD, v1[j]] for j in range(4)]
            ww += [poly_scale(ww[j], 128, P_GOLD) for j in range(4)]
            ss = poly_mds_light(ww, P_GOLD, M4)
            for r in range(3):
                ss[0] = poly_pow(poly_add(ss[0], [rc_int[r]], P_GOLD), 7, P_GOLD)
                ss = poly_internal_matmul(ss, P3_DIAG8_M_1, P_GOLD)
            ul = [poly_add(ss[i], [rc_ext1[i]], P_GOLD) for i in range(8)]
            e0 = poly_sub(ul[4], poly_scale(ul[0], LAMBDA_GOLD, P_GOLD), P_GOLD)
            e1 = poly_sub(ul[5], poly_scale(ul[1], LAMBDA_GOLD, P_GOLD), P_GOLD)
            vals.append(poly_resultant_scalar(e0, e1, P_GOLD))
        assert exact_degree_from_values(vals, P_GOLD) == 7

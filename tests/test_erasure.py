"""Tests for Theorem 1A (t=8, t=2), Theorem 1B (all t=4k >= 8 block-difference erasure), and Theorem 2."""

import math
import random

from poseidon2_erasure.attacks import build_t8_cff_two_sided
from poseidon2_erasure.linalg import exact_deg_univar, inv_mod, mat_vec, newton_to_monomial, poly_resultant_scalar
from poseidon2_erasure.specs_31 import (
    P_KB,
    P_M31,
    apply_mat4,
    make_plonky3_31,
    mds_light_permutation,
)
from poseidon2_erasure.specs_64 import (
    ALPHA_INV_GOLD,
    HL_M4,
    LAMBDA_GOLD,
    OFFICIAL_RC8_EXT_FINAL,
    OFFICIAL_RC8_EXT_INIT,
    OFFICIAL_RC8_INTERNAL,
    P3_M4,
    P_GOLD,
    Poseidon2Goldilocks8,
    Poseidon2Width2,
    external_linear_t4k,
)


def test_theorem1a_t8_and_t2_erasure():
    assert (pow(LAMBDA_GOLD, 7, P_GOLD) + 2) % P_GOLD == 0
    rng = random.Random(202601)

    for variant in ("hl", "p3"):
        P2 = Poseidon2Goldilocks8(RF=4, RP=1, variant=variant)
        C_last = P2.rc_ext[-1]

        # Tr_4 erasure
        z = [rng.randrange(P_GOLD) for _ in range(8)]
        for i in range(4):
            z[i + 4] = (LAMBDA_GOLD * (z[i] + C_last[i]) - C_last[i + 4]) % P_GOLD
        u = [(z[i] + C_last[i]) % P_GOLD for i in range(8)]
        y = external_linear_t4k([pow(v, 7, P_GOLD) for v in u], variant, P_GOLD)
        assert y[:4] == [0, 0, 0, 0]

        # Standard CICO-4 (Last_4) erasure
        z2 = [rng.randrange(P_GOLD) for _ in range(8)]
        for i in range(4):
            z2[i] = (LAMBDA_GOLD * (z2[i + 4] + C_last[i + 4]) - C_last[i]) % P_GOLD
        u2 = [(z2[i] + C_last[i]) % P_GOLD for i in range(8)]
        y2 = external_linear_t4k([pow(v, 7, P_GOLD) for v in u2], variant, P_GOLD)
        assert y2[4:] == [0, 0, 0, 0]

    # Width-2 Poseidon2 over Goldilocks (RF=4, RP=1): raw 7^5 -> erased 7^4
    rc2_ext = [[row[0], row[1]] for row in OFFICIAL_RC8_EXT_INIT[:2] + OFFICIAL_RC8_EXT_FINAL[2:]]
    rc2_int = OFFICIAL_RC8_INTERNAL[:1]
    P2_w2 = Poseidon2Width2(P_GOLD, 7, RF=4, RP=1, rc_ext=rc2_ext, rc_int=rc2_int)
    x1_fix = rng.randrange(P_GOLD)
    deg_erased = exact_deg_univar(
        lambda t: (lambda u: (u[1] - LAMBDA_GOLD * u[0]) % P_GOLD)(P2_w2.state_before_last_sbox([t, x1_fix])),
        2450,
        P_GOLD,
    )
    assert deg_erased == 7**4


def test_theorem1b_block_difference_erasure_all_block_pairs_and_modes():
    """Verify Theorem 1B across all block pairs on KB-16, M31-16, KB-24, plus generic t in {8,12,16,20,24}."""
    rng = random.Random(20261221)
    perms = [
        make_plonky3_31("kb", 16, RF=8, RP=20),
        make_plonky3_31("m31", 16, RF=8, RP=14),
        make_plonky3_31("kb", 24, RF=8, RP=23),
    ]
    for perm in perms:
        p, d, t = perm.p, perm.d, perm.t
        k = t // 4
        assert math.gcd(d, p - 1) == 1
        # Identity y^(a) - y^(b) == M4(u^(a)^d - u^(b)^d) across all k*(k-1)/2 pairs
        for _ in range(5):
            x = [rng.randrange(p) for _ in range(t)]
            y, u = perm.permute_with_trace(x)
            for a in range(k):
                for b in range(a + 1, k):
                    ya, yb = y[4 * a : 4 * a + 4], y[4 * b : 4 * b + 4]
                    ua, ub = u[4 * a : 4 * a + 4], u[4 * b : 4 * b + 4]
                    diff = [(ya[i] - yb[i]) % p for i in range(4)]
                    expected = apply_mat4([(pow(ua[i], d, p) - pow(ub[i], d, p)) % p for i in range(4)], p, perm.M4)
                    assert diff == expected
                    assert mat_vec(perm.M4_inv, diff, p) == [(pow(ua[i], d, p) - pow(ub[i], d, p)) % p for i in range(4)]

        # Exact equivalence M4^{-1}(y^(a) - y^(b))_i == 0 <=> u^(a)_i == u^(b)_i on TruncatedPermutation,
        # PaddingFreeSponge, and C_FF
        for mask in (0b0011, 0b0101, 0b1111):
            u_test = [rng.randrange(p) for _ in range(t)]
            for i in range(4):
                if (mask >> i) & 1:
                    u_test[4 + i] = u_test[i]
                elif u_test[4 + i] == u_test[i]:
                    u_test[4 + i] = (u_test[i] + 1) % p
            y_test = mds_light_permutation([pow(val, d, p) for val in u_test], p, perm.M4)
            # TruncatedPermutation / PaddingFreeSponge expose y[0:8] = (y^(0), y^(1))
            inv_diff = mat_vec(perm.M4_inv, [(y_test[i] - y_test[4 + i]) % p for i in range(4)], p)
            for i in range(4):
                assert (inv_diff[i] == 0) == bool((mask >> i) & 1)

            # C_FF: when (M4^{-1}(x^(0) - x^(1)))_i == (M4^{-1}(h^(0) - h^(1)))_i on masked lanes
            h = [rng.randrange(p) for _ in range(8)]
            x_test = [rng.randrange(p) for _ in range(t)]
            # Fix x^(0) - x^(1) = h^(0) - h^(1) on all lanes (or subset via M4)
            for i in range(4):
                x_test[i] = (x_test[4 + i] + h[i] - h[4 + i]) % p
            cff = [(y_test[i] + x_test[i]) % p for i in range(8)]
            inv_cff = mat_vec(
                perm.M4_inv, [(cff[i] - cff[4 + i] - (h[i] - h[4 + i])) % p for i in range(4)], p
            )
            for i in range(4):
                assert (inv_cff[i] == 0) == bool((mask >> i) & 1)

    # Also verify identity across all widths t = 8, 12, 16, 20, 24 on both M4_P3 and M4_HL
    for M4 in (P3_M4, HL_M4):
        for t in (8, 12, 16, 20, 24):
            k = t // 4
            u = [rng.randrange(P_KB) for _ in range(t)]
            y = mds_light_permutation([pow(v, 3, P_KB) for v in u], P_KB, M4)
            for a in range(k):
                for b in range(a + 1, k):
                    lhs = [(y[4 * a + i] - y[4 * b + i]) % P_KB for i in range(4)]
                    rhs = apply_mat4([(pow(u[4 * a + i], 3, P_KB) - pow(u[4 * b + i], 3, P_KB)) % P_KB for i in range(4)], P_KB, M4)
                    assert lhs == rhs


def test_theorem2_t8_determinants_and_mode_boundaries():
    # Exact integer determinants & 0/36 singular 2x2 submatrices for 3*M4^2
    for variant, M4, exp_det2, exp_det3 in [("hl", HL_M4, 54, 81216), ("p3", P3_M4, 504, 5454)]:
        M4_sq_Z = [[sum(M4[i][k] * M4[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
        d01_23 = 9 * (M4_sq_Z[0][2] * M4_sq_Z[1][3] - M4_sq_Z[0][3] * M4_sq_Z[1][2])
        assert d01_23 == exp_det2
        pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        singular = sum(
            1
            for r1, r2 in pairs
            for c1, c2 in pairs
            if (9 * (M4_sq_Z[r1][c1] * M4_sq_Z[r2][c2] - M4_sq_Z[r1][c2] * M4_sq_Z[r2][c1])) % P_GOLD == 0
        )
        assert singular == 0
        sub3 = [[3 * M4_sq_Z[r][c] for c in (1, 2, 3)] for r in (0, 1, 2)]
        det3 = (
            sub3[0][0] * (sub3[1][1] * sub3[2][2] - sub3[1][2] * sub3[2][1])
            - sub3[0][1] * (sub3[1][0] * sub3[2][2] - sub3[1][2] * sub3[2][0])
            + sub3[0][2] * (sub3[1][0] * sub3[2][1] - sub3[1][1] * sub3[2][0])
        )
        assert det3 == exp_det3

    # Exact degree check on RF=4, RP=1 arbitrary target h + exact resultant degrees on p=65537
    rng = random.Random(98765)
    for variant in ("hl", "p3"):
        P2 = Poseidon2Goldilocks8(RF=4, RP=1, variant=variant)
        h = [rng.randrange(P_GOLD) for _ in range(4)]
        x_top, _, make_x = build_t8_cff_two_sided(P2, h, rng.randrange(P_GOLD), rng.randrange(P_GOLD))
        w0_0, w1_0 = rng.randrange(P_GOLD), rng.randrange(P_GOLD)
        w0_d, w1_d = rng.randrange(P_GOLD), rng.randrange(P_GOLD)
        deg_r0 = exact_deg_univar(
            lambda t: (lambda u: (u[4] - LAMBDA_GOLD * u[0]) % P_GOLD)(
                P2.state_before_last_sbox(make_x(w0_0 + t * w0_d, w1_0 + t * w1_d))
            ),
            360,
            P_GOLD,
        )
        deg_r1 = exact_deg_univar(
            lambda t: (lambda u: (u[5] - LAMBDA_GOLD * u[1]) % P_GOLD)(
                P2.state_before_last_sbox(make_x(w0_0 + t * w0_d, w1_0 + t * w1_d))
            ),
            360,
            P_GOLD,
        )
        assert deg_r0 == 343 and deg_r1 == 343

        # Non-FF arbitrary h fails equivalence
        u_test = [rng.randrange(P_GOLD) for _ in range(8)]
        u_test[4] = (LAMBDA_GOLD * u_test[0]) % P_GOLD
        u_test[5] = (LAMBDA_GOLD * u_test[1]) % P_GOLD
        y_last = external_linear_t4k([pow(v, 7, P_GOLD) for v in u_test], variant, P_GOLD)
        proj_ff = mat_vec(P2.M4_inv, [(y_last[i] + x_top[i] - h[i]) % P_GOLD for i in range(4)], P_GOLD)
        proj_noff = mat_vec(P2.M4_inv, [(y_last[i] - h[i]) % P_GOLD for i in range(4)], P_GOLD)
        assert proj_ff[:2] == [0, 0] and proj_noff[:2] != [0, 0]

    # Exact bivariate resultant deg(Res_X) over p = 65537 for arbitrary h != h*
    pt = 65537
    lam_t = pow((-2) % pt, pow(7, -1, pt - 1), pt)
    for variant in ("hl", "p3"):
        for RF, RP, exp_dx, exp_di in [(2, 0, 1, 1), (2, 1, 7, 7)]:
            P2t = Poseidon2Goldilocks8(RF=RF, RP=RP, variant=variant, p=pt)
            _, _, make_x = build_t8_cff_two_sided(P2t, [1234, 5678, 9101, 11213], 4242, 9999)
            R_vals = []
            for yv in range(exp_di + 3):
                pvals, qvals = [], []
                for xv in range(exp_dx + 1):
                    u = P2t.state_before_last_sbox(make_x(xv, yv))
                    pvals.append((u[4] - lam_t * u[0]) % pt)
                    qvals.append((u[5] - lam_t * u[1]) % pt)
                R_vals.append(poly_resultant_scalar(newton_to_monomial(pvals, pt), newton_to_monomial(qvals, pt), pt))
            assert len(newton_to_monomial(R_vals, pt)) - 1 == exp_di

    # 1-block vs 2-block sponge mode verification
    P2_sp = Poseidon2Goldilocks8(RF=4, RP=1, variant="p3")
    C0t, C0b = P2_sp.rc_ext[0][:4], P2_sp.rc_ext[0][4:]
    assert all((2 * C0b[i] - C0t[i]) % P_GOLD != 0 for i in range(4))
    inv3 = inv_mod(3, P_GOLD)
    target_M4s = [(inv3 * (C0t[i] - 2 * C0b[i])) % P_GOLD for i in range(2)] + [rng.randrange(P_GOLD), rng.randrange(P_GOLD)]
    s_cap = mat_vec(P2_sp.M4_inv, target_M4s, P_GOLD)
    c0_b2 = [(2 * v + C0b[i]) % P_GOLD for i, v in enumerate(mat_vec(P2_sp.M4, s_cap, P_GOLD))]
    c2_b2, c3_b2 = rng.randrange(P_GOLD), rng.randrange(P_GOLD)

    def make_m2(w0, w1):
        z0 = pow(w0 % P_GOLD, ALPHA_INV_GOLD, P_GOLD)
        z1 = pow(w1 % P_GOLD, ALPHA_INV_GOLD, P_GOLD)
        return mat_vec(P2_sp.M4_inv, [(z0 - c0_b2[0]) % P_GOLD, (z1 - c0_b2[1]) % P_GOLD, c2_b2, c3_b2], P_GOLD)

    w0_0, w1_0, w0_d, w1_d = [rng.randrange(P_GOLD) for _ in range(4)]
    deg_2blk = exact_deg_univar(
        lambda t: (lambda u: (u[4] - LAMBDA_GOLD * u[0]) % P_GOLD)(
            P2_sp.state_before_last_sbox(make_m2(w0_0 + t * w0_d, w1_0 + t * w1_d) + s_cap)
        ),
        360,
        P_GOLD,
    )
    assert deg_2blk == 343

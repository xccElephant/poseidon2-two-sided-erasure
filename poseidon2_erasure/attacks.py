"""
Algebraic attack constructions for Two-Sided Full-Round Erasure on:
  - Poseidon2-64 (t = 8, Goldilocks) and t = 2 (Theorem 1A & Theorem 2)
  - Poseidon2-31 (t = 16 KoalaBear/M31 & t = 24 KoalaBear) (Theorem 1B & forward skips)

Includes:
  - Closed-form O(1) r_F = 2 forward skip on t = 16 for both pair=(1,2) (C_noFF)
    and pair=(2,3) (C_FF with det(M_4^{-2}[0:2,2:4]) != 0 + O(1) univariate solver)
  - Exhaustive 6-pair check of the full 4-lane (s = 4) r_F = 3 forward skip on
    unconstrained t = 16 inputs (IN = 0, nu = 16) plus a constructive s = 3 partial
    E_2 skip sampler on official Plonky3 RCs
  - t = 24 closed-form r_F = 3 skip and r_F = 4 skip (auto r_P = 2, D_setup <= 3^12)
  - Goldilocks t = 8 RF = 2, RP = 1..3 practical solvers and RF = 2, RP = 5 2D nullspace skip

Author: Chucheng Xiang <xcc2020@mail.ustc.edu.cn> (ORCID: 0009-0000-3310-5528)
"""

import itertools
import random

from .linalg import (
    exact_degree_from_values,
    find_roots_fp,
    inv_mod,
    mat_inv,
    mat_mul,
    mat_vec,
    newton_to_monomial,
    poly_add,
    poly_internal_matmul,
    poly_mds_light,
    poly_mul,
    poly_pow,
    poly_resultant_scalar,
    poly_scale,
    poly_sub,
    poly_trim,
    poly_gcd,
)
from .specs_31 import apply_mat4
from .specs_64 import (
    ALPHA_INV_GOLD,
    LAMBDA_GOLD,
    P_GOLD,
    Poseidon2Goldilocks8,
    internal_linear,
)


# ============================================================================
# Poseidon2-64 (t = 8): Theorem 2 Forward+Back Parameterization & RF=2 Solvers
# ============================================================================
def build_t8_cff_two_sided(perm: Poseidon2Goldilocks8, h, c2: int, c3: int):
    """
    Construct the Theorem 2 simultaneous front+back parameterization for arbitrary
    target h in F_p^4 on Poseidon2-64 feed-forward compression C_FF(x) = Tr_4(P(x) + x).
    """
    p = perm.p
    M4, M4_inv = perm.M4, perm.M4_inv
    M4_sq = mat_mul(M4, M4, p)
    C0_top, C0_bot = perm.rc_ext[0][:4], perm.rc_ext[0][4:]

    A2 = [
        [(3 * M4_sq[0][2]) % p, (3 * M4_sq[0][3]) % p],
        [(3 * M4_sq[1][2]) % p, (3 * M4_sq[1][3]) % p],
    ]
    A2_inv = mat_inv(A2, p)
    M4h = mat_vec(M4, h, p)
    rhs = [(-3 * M4h[i] + C0_bot[i] - 2 * C0_top[i]) % p for i in range(4)]
    a2, a3 = mat_vec(A2_inv, [rhs[0], rhs[1]], p)
    delta_x = mat_vec(M4, [0, 0, a2, a3], p)
    x_top = [(h[i] + delta_x[i]) % p for i in range(4)]
    c0_shift = [(2 * v + C0_top[i]) % p for i, v in enumerate(mat_vec(M4, x_top, p))]

    def make_x(w0: int, w1: int):
        z0 = pow(w0 % p, perm.alpha_inv, p)
        z1 = pow(w1 % p, perm.alpha_inv, p)
        x_bot = mat_vec(M4_inv, [(z0 - c0_shift[0]) % p, (z1 - c0_shift[1]) % p, c2 % p, c3 % p], p)
        return x_top + x_bot

    return x_top, (a2, a3), make_x


def gl8_2d_nullspace_basis(M4, p: int = P_GOLD):
    """
    Compute the 2D nullspace of (row0(M_4), col_sums(M_4)) in F_p^4.
    On Goldilocks t = 8 RF = 2, RP = 5, placing (T, Y) in this 2D nullspace
    (C_FF-compatible, w_bot = 128 * w_top) skips BOTH I_0 and I_1 completely,
    yielding deg_T = deg(Res_T) = 7^{RP - 2} (= 343 at RP = 5) on both M4_P3 and M4_HL.
    """
    row0 = [M4[0][j] % p for j in range(4)]
    csum = [sum(M4[r][j] for r in range(4)) % p for j in range(4)]
    A22_inv = mat_inv([[row0[0], row0[1]], [csum[0], csum[1]]], p)
    v1_01 = mat_vec(A22_inv, [(-row0[2]) % p, (-csum[2]) % p], p)
    v2_01 = mat_vec(A22_inv, [(-row0[3]) % p, (-csum[3]) % p], p)
    v1 = [v1_01[0], v1_01[1], 1, 0]
    v2 = [v2_01[0], v2_01[1], 0, 1]
    return v1, v2


def solve_rf2_rp1_hstar(variant: str, final_align: str = "start"):
    P2 = Poseidon2Goldilocks8(RF=2, RP=1, variant=variant, final_align=final_align)
    M4, M4_inv = P2.M4, P2.M4_inv
    C0t, C0b = P2.rc_ext[0][:4], P2.rc_ext[0][4:]
    inv3, inv130 = inv_mod(3, P_GOLD), inv_mod(130, P_GOLD)
    h_s = [(inv3 * v) % P_GOLD for v in mat_vec(M4_inv, [(C0b[i] - 2 * C0t[i]) % P_GOLD for i in range(4)], P_GOLD)]
    c0_sh = [(2 * v + C0t[i]) % P_GOLD for i, v in enumerate(mat_vec(M4, h_s, P_GOLD))]
    rc0 = P2.rc_int[0]

    def lin_res(s0, u0, u1, u2, u3):
        vec = [
            s0, (130 * u1) % P_GOLD, (130 * u2) % P_GOLD, (130 * u3) % P_GOLD,
            (257 * u0) % P_GOLD, (257 * u1) % P_GOLD, (257 * u2) % P_GOLD, (257 * u3) % P_GOLD,
        ]
        st = internal_linear(vec, P2.diag, P_GOLD)
        u = [(st[i] + P2.rc_ext[1][i]) % P_GOLD for i in range(8)]
        return [(u[i + 4] - LAMBDA_GOLD * u[i]) % P_GOLD for i in range(4)]

    b0 = lin_res(0, 0, 0, 0, 0)
    cols = [[(lin_res(*[1 if j == k else 0 for j in range(5)])[i] - b0[i]) % P_GOLD for i in range(4)] for k in range(5)]
    A4_inv = mat_inv([[cols[c][r] for c in (0, 2, 3, 4)] for r in range(4)], P_GOLD)
    cp = mat_vec(A4_inv, [(-x) % P_GOLD for x in b0], P_GOLD)
    up = mat_vec(A4_inv, [(-x) % P_GOLD for x in cols[1]], P_GOLD)
    c1 = (up[0] * inv130) % P_GOLD
    c0 = (cp[0] - c1 * rc0) % P_GOLD
    f = [(-c0) % P_GOLD, (-c1) % P_GOLD, 0, 0, 0, 0, 0, 1]
    xs = []
    for tr in find_roots_fp(f, P_GOLD):
        u0 = ((tr - rc0) * inv130) % P_GOLD
        u1 = (cp[1] + up[1] * u0) % P_GOLD
        u2 = (cp[2] + up[2] * u0) % P_GOLD
        u3 = (cp[3] + up[3] * u0) % P_GOLD
        W = mat_vec(M4_inv, [u0, u1, u2, u3], P_GOLD)
        Z = [pow(w, ALPHA_INV_GOLD, P_GOLD) for w in W]
        xb = mat_vec(M4_inv, [(Z[i] - c0_sh[i]) % P_GOLD for i in range(4)], P_GOLD)
        x = h_s + xb
        assert P2.compress_ff(x) == h_s and P2.compress_no_ff(x) == [0, 0, 0, 0]
        xs.append(x)
    return h_s, xs


def solve_rf2_rp2_hstar(variant: str, final_align: str = "end"):
    P2 = Poseidon2Goldilocks8(RF=2, RP=2, variant=variant, final_align=final_align)
    M4, M4_inv = P2.M4, P2.M4_inv
    C0t, C0b = P2.rc_ext[0][:4], P2.rc_ext[0][4:]
    inv3, inv130 = inv_mod(3, P_GOLD), inv_mod(130, P_GOLD)
    h_s = [(inv3 * v) % P_GOLD for v in mat_vec(M4_inv, [(C0b[i] - 2 * C0t[i]) % P_GOLD for i in range(4)], P_GOLD)]
    c0_sh = [(2 * v + C0t[i]) % P_GOLD for i, v in enumerate(mat_vec(M4, h_s, P_GOLD))]
    rc0, rc1 = P2.rc_int[0], P2.rc_int[1]

    def lin_rp2(s1, s0, u0, u1, u2, u3):
        v0 = [
            s0, (130 * u1) % P_GOLD, (130 * u2) % P_GOLD, (130 * u3) % P_GOLD,
            (257 * u0) % P_GOLD, (257 * u1) % P_GOLD, (257 * u2) % P_GOLD, (257 * u3) % P_GOLD,
        ]
        st1 = internal_linear(v0, P2.diag, P_GOLD)
        y1 = (st1[0] + rc1) % P_GOLD
        st2 = internal_linear([s1] + st1[1:], P2.diag, P_GOLD)
        u = [(st2[i] + P2.rc_ext[1][i]) % P_GOLD for i in range(8)]
        return [y1] + [(u[i + 4] - LAMBDA_GOLD * u[i]) % P_GOLD for i in range(4)]

    b0 = lin_rp2(0, 0, 0, 0, 0, 0)
    cols = [[(lin_rp2(*[1 if j == k else 0 for j in range(6)])[i] - b0[i]) % P_GOLD for i in range(5)] for k in range(6)]
    M5 = [
        [(-1) % P_GOLD, cols[0][0], cols[3][0], cols[4][0], cols[5][0]],
        [0, cols[0][1], cols[3][1], cols[4][1], cols[5][1]],
        [0, cols[0][2], cols[3][2], cols[4][2], cols[5][2]],
        [0, cols[0][3], cols[3][3], cols[4][3], cols[5][3]],
        [0, cols[0][4], cols[3][4], cols[4][4], cols[5][4]],
    ]
    M5_inv = mat_inv(M5, P_GOLD)
    vec_c = mat_vec(M5_inv, [(-b0[r]) % P_GOLD for r in range(5)], P_GOLD)
    vec_s0 = mat_vec(M5_inv, [(-cols[1][r]) % P_GOLD for r in range(5)], P_GOLD)
    vec_u0 = mat_vec(M5_inv, [(-cols[2][r]) % P_GOLD for r in range(5)], P_GOLD)

    y1_poly = [(vec_c[0] - vec_u0[0] * rc0 * inv130) % P_GOLD, (vec_u0[0] * inv130) % P_GOLD, 0, 0, 0, 0, 0, vec_s0[0]]
    s1_poly = [(vec_c[1] - vec_u0[1] * rc0 * inv130) % P_GOLD, (vec_u0[1] * inv130) % P_GOLD, 0, 0, 0, 0, 0, vec_s0[1]]
    f2 = poly_sub(poly_pow(y1_poly, 7, P_GOLD), s1_poly, P_GOLD)
    xs = []
    for tr in find_roots_fp(f2, P_GOLD):
        u0 = ((tr - rc0) * inv130) % P_GOLD
        s0 = pow(tr, 7, P_GOLD)
        u1 = (vec_c[2] + vec_s0[2] * s0 + vec_u0[2] * u0) % P_GOLD
        u2 = (vec_c[3] + vec_s0[3] * s0 + vec_u0[3] * u0) % P_GOLD
        u3 = (vec_c[4] + vec_s0[4] * s0 + vec_u0[4] * u0) % P_GOLD
        W = mat_vec(M4_inv, [u0, u1, u2, u3], P_GOLD)
        Z = [pow(w, ALPHA_INV_GOLD, P_GOLD) for w in W]
        xb = mat_vec(M4_inv, [(Z[i] - c0_sh[i]) % P_GOLD for i in range(4)], P_GOLD)
        x = h_s + xb
        assert P2.compress_ff(x) == h_s and P2.compress_no_ff(x) == [0, 0, 0, 0]
        xs.append(x)
    return h_s, xs


def solve_rf2_rp3_hstar(variant: str, final_align: str = "end"):
    P2 = Poseidon2Goldilocks8(RF=2, RP=3, variant=variant, final_align=final_align)
    M4, M4_inv = P2.M4, P2.M4_inv
    C0t, C0b = P2.rc_ext[0][:4], P2.rc_ext[0][4:]
    inv3, inv130 = inv_mod(3, P_GOLD), inv_mod(130, P_GOLD)
    h_s = [(inv3 * v) % P_GOLD for v in mat_vec(M4_inv, [(C0b[i] - 2 * C0t[i]) % P_GOLD for i in range(4)], P_GOLD)]
    c0_sh = [(2 * v + C0t[i]) % P_GOLD for i, v in enumerate(mat_vec(M4, h_s, P_GOLD))]
    rc0, rc1, rc2 = P2.rc_int[0], P2.rc_int[1], P2.rc_int[2]

    def lin_rp3(s2, s1, s0, u0, u1, u2, u3):
        v0 = [
            s0, (130 * u1) % P_GOLD, (130 * u2) % P_GOLD, (130 * u3) % P_GOLD,
            (257 * u0) % P_GOLD, (257 * u1) % P_GOLD, (257 * u2) % P_GOLD, (257 * u3) % P_GOLD,
        ]
        st1 = internal_linear(v0, P2.diag, P_GOLD)
        y1 = (st1[0] + rc1) % P_GOLD
        st2 = internal_linear([s1] + st1[1:], P2.diag, P_GOLD)
        y2 = (st2[0] + rc2) % P_GOLD
        st3 = internal_linear([s2] + st2[1:], P2.diag, P_GOLD)
        u = [(st3[i] + P2.rc_ext[1][i]) % P_GOLD for i in range(8)]
        return [y1, y2] + [(u[i + 4] - LAMBDA_GOLD * u[i]) % P_GOLD for i in range(4)]

    b0 = lin_rp3(0, 0, 0, 0, 0, 0, 0)
    cols = [[(lin_rp3(*[1 if j == k else 0 for j in range(7)])[i] - b0[i]) % P_GOLD for i in range(6)] for k in range(7)]
    M6 = [
        [0, cols[0][0], cols[1][0], cols[4][0], cols[5][0], cols[6][0]],
        [(-1) % P_GOLD, cols[0][1], cols[1][1], cols[4][1], cols[5][1], cols[6][1]],
        [0, cols[0][2], cols[1][2], cols[4][2], cols[5][2], cols[6][2]],
        [0, cols[0][3], cols[1][3], cols[4][3], cols[5][3], cols[6][3]],
        [0, cols[0][4], cols[1][4], cols[4][4], cols[5][4], cols[6][4]],
        [0, cols[0][5], cols[1][5], cols[4][5], cols[5][5], cols[6][5]],
    ]
    M6_inv = mat_inv(M6, P_GOLD)
    v_c = mat_vec(M6_inv, [(-b0[r]) % P_GOLD for r in range(6)], P_GOLD)
    v_y1 = mat_vec(M6_inv, [1, 0, 0, 0, 0, 0], P_GOLD)
    v_s0 = mat_vec(M6_inv, [(-cols[2][r]) % P_GOLD for r in range(6)], P_GOLD)
    v_u0 = mat_vec(M6_inv, [(-cols[3][r]) % P_GOLD for r in range(6)], P_GOLD)

    def eval_FG(t0_val):
        u0 = ((t0_val - rc0) * inv130) % P_GOLD
        s0 = pow(t0_val, 7, P_GOLD)
        F_y = [(-(v_c[2] + v_s0[2] * s0 + v_u0[2] * u0)) % P_GOLD, (-v_y1[2]) % P_GOLD, 0, 0, 0, 0, 0, 1]
        lin = [(v_c[0] + v_s0[0] * s0 + v_u0[0] * u0) % P_GOLD, v_y1[0]]
        G_y = poly_sub(poly_pow(lin, 7, P_GOLD), [(v_c[1] + v_s0[1] * s0 + v_u0[1] * u0) % P_GOLD, v_y1[1]], P_GOLD)
        return F_y, G_y

    vals = [poly_resultant_scalar(*eval_FG(t0_val), P_GOLD) for t0_val in range(346)]
    R_poly = newton_to_monomial(vals, P_GOLD)
    assert len(R_poly) - 1 == 343
    xs = []
    for tr in find_roots_fp(R_poly, P_GOLD):
        F_y, G_y = eval_FG(tr)
        for y1v in find_roots_fp(poly_gcd(F_y, G_y, P_GOLD), P_GOLD):
            u0 = ((tr - rc0) * inv130) % P_GOLD
            s0 = pow(tr, 7, P_GOLD)
            u1 = (v_c[3] + v_y1[3] * y1v + v_s0[3] * s0 + v_u0[3] * u0) % P_GOLD
            u2 = (v_c[4] + v_y1[4] * y1v + v_s0[4] * s0 + v_u0[4] * u0) % P_GOLD
            u3 = (v_c[5] + v_y1[5] * y1v + v_s0[5] * s0 + v_u0[5] * u0) % P_GOLD
            W = mat_vec(M4_inv, [u0, u1, u2, u3], P_GOLD)
            Z = [pow(w, ALPHA_INV_GOLD, P_GOLD) for w in W]
            xb = mat_vec(M4_inv, [(Z[i] - c0_sh[i]) % P_GOLD for i in range(4)], P_GOLD)
            x = h_s + xb
            assert P2.compress_ff(x) == h_s and P2.compress_no_ff(x) == [0, 0, 0, 0]
            xs.append(x)
    return h_s, xs


# ============================================================================
# Poseidon2-31 (t = 16 & t = 24): Forward Skips + Block-Difference Erasure
# ============================================================================
def build_t16_rf2_skip(perm, S0, pair=(1, 2)):
    """
    Closed-form O(1) r_F = 2 forward (X, -X) skip on t = 16 Poseidon2-31.
    - pair=(1, 2): x = (U_0, U_1 + X, -X, U_3) (for C_noFF)
    - pair=(2, 3): x = (U_0, U_1, U_2 + X, -X) (required for C_FF so x^{(0)}, x^{(1)} are X-free)
    """
    p, d = perm.p, perm.d
    d_inv = pow(d, -1, p - 1)
    M4, M4_inv = perm.M4, perm.M4_inv
    C0 = [perm.rc_ext_init[0][4 * b : 4 * b + 4] for b in range(4)]
    C1 = [perm.rc_ext_init[1][4 * b : 4 * b + 4] for b in range(4)]

    a, b = pair
    o0, o1 = [idx for idx in range(4) if idx not in (a, b)]

    inv2 = inv_mod(2, p)
    neg_c1_sum = [(-(C1[a][i] + C1[b][i]) * inv2) % p for i in range(4)]
    sum_S = mat_vec(M4_inv, neg_c1_sum, p)

    S_o0 = [x % p for x in S0]
    S_o1 = [(sum_S[i] - S_o0[i]) % p for i in range(4)]
    a_o0 = [pow(S_o0[i], d_inv, p) for i in range(4)]
    a_o1 = [pow(S_o1[i], d_inv, p) for i in range(4)]

    r_o0 = [(a_o0[i] - C0[o0][i]) % p for i in range(4)]
    r_a = [(-(C0[a][i] + C0[b][i])) % p for i in range(4)]
    r_o1 = [(a_o1[i] - C0[o1][i]) % p for i in range(4)]

    B_inv = mat_inv([[2, 1, 1], [2, 3, 2], [1, 1, 2]], p)  # det = 5 != 0
    W_o0, W_a, W_o1 = [0] * 4, [0] * 4, [0] * 4
    for i in range(4):
        W_o0[i], W_a[i], W_o1[i] = mat_vec(B_inv, [r_o0[i], r_a[i], r_o1[i]], p)

    U = [[0] * 4 for _ in range(4)]
    U[o0] = mat_vec(M4_inv, W_o0, p)
    U[a] = mat_vec(M4_inv, W_a, p)
    U[o1] = mat_vec(M4_inv, W_o1, p)

    V0 = [(W_o0[i] + W_a[i] + W_o1[i]) % p for i in range(4)]
    a_a = [(W_a[i] + V0[i] + C0[a][i]) % p for i in range(4)]
    V1 = apply_mat4(sum_S, p, M4)
    b_a = [(V1[i] + C1[a][i]) % p for i in range(4)]

    def x_from_X2(X2):
        X1 = mat_vec(M4_inv, [(pow(X2[i] % p, d_inv, p) - b_a[i]) % p for i in range(4)], p)
        X0 = mat_vec(M4_inv, [(pow(X1[i] % p, d_inv, p) - a_a[i]) % p for i in range(4)], p)
        blocks = [list(U[j]) for j in range(4)]
        blocks[a] = [(blocks[a][i] + X0[i]) % p for i in range(4)]
        blocks[b] = [(-X0[i]) % p for i in range(4)]
        return [v for blk in blocks for v in blk]

    def state_after_E1_sbox_polys(X2_polys):
        b_o0 = [(apply_mat4(S_o0, p, M4)[i] + V1[i] + C1[o0][i]) % p for i in range(4)]
        b_o1 = [(apply_mat4(S_o1, p, M4)[i] + V1[i] + C1[o1][i]) % p for i in range(4)]
        w_o0 = [[pow(b_o0[i], d, p)] if pow(b_o0[i], d, p) else [] for i in range(4)]
        w_o1 = [[pow(b_o1[i], d, p)] if pow(b_o1[i], d, p) else [] for i in range(4)]
        w_a = [poly_trim(list(q)) for q in X2_polys]
        w_b = [poly_scale(q, -1, p) for q in w_a]
        blocks = [None] * 4
        blocks[o0] = w_o0
        blocks[o1] = w_o1
        blocks[a] = w_a
        blocks[b] = w_b
        return [q for blk in blocks for q in blk]

    return U, x_from_X2, state_after_E1_sbox_polys


def eval_from_post_E1_sbox(perm, w_post_E1_sbox, stop_at_ulast: bool = False):
    """Symbolic univariate evaluation of Plonky3 Poseidon2-31 starting after E_1's S-box."""
    p, d, t = perm.p, perm.d, perm.t
    s = poly_mds_light(w_post_E1_sbox, p, perm.M4)
    trace = [("after_E1", [len(q) - 1 for q in s])]
    for r in range(2, len(perm.rc_ext_init)):
        rc = perm.rc_ext_init[r]
        s = [poly_pow(poly_add(s[i], [rc[i]] if rc[i] else [], p), d, p) for i in range(t)]
        s = poly_mds_light(s, p, perm.M4)
        trace.append((f"after_E{r}", [len(q) - 1 for q in s]))
    for r, rc0 in enumerate(perm.rc_int):
        deg_in0 = len(s[0]) - 1
        s[0] = poly_pow(poly_add(s[0], [rc0] if rc0 else [], p), d, p)
        s = poly_internal_matmul(s, perm.diag_v, p)
        trace.append((f"after_I{r}(in0_deg={deg_in0})", [len(q) - 1 for q in s]))
    u_last = None
    for idx, rc in enumerate(perm.rc_ext_final):
        u = [poly_add(s[i], [rc[i]] if rc[i] else [], p) for i in range(t)]
        if idx == len(perm.rc_ext_final) - 1:
            u_last = [list(q) for q in u]
            if stop_at_ulast:
                return None, u_last, trace
        s = [poly_pow(u[i], d, p) for i in range(t)]
        s = poly_mds_light(s, p, perm.M4)
        trace.append((f"after_Ef{idx}", [len(q) - 1 for q in s]))
    return s, u_last, trace


def solve_t16_cff_pair23_instances(perm, h0, h1, trials: int = 40, seed: int = 777):
    """
    O(1) univariate cubic/quintic solver for C_FF + r_F = 2 skip on t = 16 using pair=(2, 3)
    (x = (U_0, U_1, U_2 + X, -X)). Fixes 2 lanes of M_4^{-1}(U_0 - U_1) = M_4^{-1}(h_0 - h_1)
    via det(M_4^{-2}[0:2, 2:4]) != 0, yielding ~0.35 p^4 >= p^3 valid instances.
    """
    p, d = perm.p, perm.d
    d_inv = pow(d, -1, p - 1)
    M4_inv = perm.M4_inv
    M4_inv2 = mat_mul(M4_inv, M4_inv, p)
    sub22 = [[M4_inv2[0][2], M4_inv2[0][3]], [M4_inv2[1][2], M4_inv2[1][3]]]
    det22 = (sub22[0][0] * sub22[1][1] - sub22[0][1] * sub22[1][0]) % p
    assert det22 != 0
    sub22_inv = mat_inv(sub22, p)

    t_vec = mat_vec(M4_inv, [(h0[i] - h1[i]) % p for i in range(4)], p)
    t0, t1 = t_vec[0], t_vec[1]

    C0 = [perm.rc_ext_init[0][4 * b : 4 * b + 4] for b in range(4)]
    C1 = [perm.rc_ext_init[1][4 * b : 4 * b + 4] for b in range(4)]
    inv2 = inv_mod(2, p)
    kappa = mat_vec(M4_inv, [(-(C1[2][i] + C1[3][i]) * inv2) % p for i in range(4)], p)
    c_shift = mat_vec(M4_inv2, [(C0[0][i] - C0[1][i]) % p for i in range(4)], p)
    rhs_full = [(t0 + c_shift[0]) % p, (t1 + c_shift[1]) % p]

    rng = random.Random(seed)
    solutions = []
    for _ in range(trials):
        a0_0, a0_1 = rng.randrange(p), rng.randrange(p)
        a1_0 = pow((kappa[0] - pow(a0_0, d, p)) % p, d_inv, p)
        a1_1 = pow((kappa[1] - pow(a0_1, d, p)) % p, d_inv, p)
        diff0, diff1 = (a0_0 - a1_0) % p, (a0_1 - a1_1) % p
        rem = [
            (rhs_full[0] - M4_inv2[0][0] * diff0 - M4_inv2[0][1] * diff1) % p,
            (rhs_full[1] - M4_inv2[1][0] * diff0 - M4_inv2[1][1] * diff1) % p,
        ]
        diff2, diff3 = mat_vec(sub22_inv, rem, p)
        roots_pair = []
        ok = True
        for j, dj in [(2, diff2), (3, diff3)]:
            eq = poly_sub(poly_add(poly_pow([0, 1], d, p), poly_pow([(-dj) % p, 1], d, p), p), [kappa[j]], p)
            rts = find_roots_fp(eq, p, seed=1337)
            if not rts:
                ok = False
                break
            roots_pair.append(rts[0])
        if ok:
            a0_vec = [a0_0, a0_1, roots_pair[0], roots_pair[1]]
            S0 = [pow(v, d, p) for v in a0_vec]
            solutions.append(S0)
    return det22, solutions


def check_t16_rf3_all6_pairs(perm):
    """
    Exhaustively check the FULL 4-lane (s = 4) r_F = 3 forward (X, -X) skip on
    unconstrained t = 16 inputs (IN = 0, nu = 16; 12 free input constants
    U^{(o0)}, U^{(o1)}, U^{(a)}) across all 6 block pairs on official Plonky3 RCs.

    Setting & exact derivation:
      - Unlike CICO-4 (IN = 4, nu = 12, which skips at most r_F = 2 rounds per
        ePrint 2026/306 Table 2), unconstrained inputs (IN = 0, nu = 16, as in
        TruncatedPermutation C_noFF collisions or Table 4 compression mode)
        yield 12 constant degrees of freedom:
          * E_0: 4 linear equations on (U^{(o0)}, U^{(o1)}, U^{(a)}) (det B = 5),
            leaving (S^{(0)}_{o0}, S^{(0)}_{o1}) free in F_p^8.
          * E_1: 4 linear equations V_1 = M_4(S^{(0)}_{o0} + S^{(0)}_{o1})
            = -(C1[a] + C1[b]) / 2, leaving b_{o0} = M_4 S^{(0)}_{o0} + V_1 + C1[o0]
            free in F_p^4 with constant sum
              b_{o0} + b_{o1} = 3 * V_1 + C1[o0] + C1[o1] =: Delta.
          * E_2 (full 4-lane s = 4): fixing all 4 coordinates of
            V_2 = M_4(b_{o0}^d + (Delta - b_{o0})^d) = -(C2[a] + C2[b]) / 2
            decouples via M_4^{-1} into 4 univariate equations
              b_{o0}[i]^d + (Delta[i] - b_{o0}[i])^d = K_2[i],  i in {0, 1, 2, 3}.
      - In ePrint 2026/306 Lemma 3.2, this full 4-lane skip corresponds to
        Case 2 (s = 0, (3, [1]^4)) at R_F = 8 (R_f = 4) and Case 3
        (floor(16/4) = 4 > 3 = R_f, ((3, 6), [alpha]^4)) at R_F = 6 (R_f = 3).
      - This check does NOT rule out partial s < 4 skips in E_2, where 4 - s
        coordinates of V_2 remain free and parametrize K_2 = M_4^{-1} V_2
        (see sample_t16_rf3_s3_skip).

    Returns dict mapping (a, b) -> (lane_root_counts, total_4lane_solutions).
    """
    p, d = perm.p, perm.d
    M4_inv = perm.M4_inv
    inv2 = inv_mod(2, p)
    C1 = [perm.rc_ext_init[1][4 * b : 4 * b + 4] for b in range(4)]
    C2 = [perm.rc_ext_init[2][4 * b : 4 * b + 4] for b in range(4)]
    out = {}
    for a, b in itertools.combinations(range(4), 2):
        o0, o1 = [x for x in range(4) if x not in (a, b)]
        V1 = [(-(C1[a][i] + C1[b][i]) * inv2) % p for i in range(4)]
        Delta = [(3 * V1[i] + C1[o0][i] + C1[o1][i]) % p for i in range(4)]
        V2 = [(-(C2[a][i] + C2[b][i]) * inv2) % p for i in range(4)]
        K2 = mat_vec(M4_inv, V2, p)
        lane_counts = []
        for i in range(4):
            eq = poly_sub(poly_add(poly_pow([0, 1], d, p), poly_pow([Delta[i], (-1) % p], d, p), p), [K2[i]], p)
            lane_counts.append(len(find_roots_fp(eq, p, seed=1337)))
        tot = 1
        for c in lane_counts:
            tot *= c
        out[(a, b)] = (lane_counts, tot)
    return out


def sample_t16_rf3_s3_skip(perm, pair=(1, 2), max_t: int = 300, num_solutions: int = 2, free_lane: int = 3):
    """
    Construct concrete partial 3-lane (s = 3) r_F = 3 forward skips on t = 16
    (IN = 0, nu = 16) for unmodified official Plonky3 constants.

    Imposing only the 3 lanes j != free_lane of V_2 = -(C2[a] + C2[b]) / 2 leaves
    t := V_2[free_lane] in F_p free, parametrizing K_2(t) = M_4^{-1} V_2(t) while
    Delta = 3 * V_1 + C1[o0] + C1[o1] remains constant. For R_F = 6 with 0 not in pair,
    each solution realizes ePrint 2026/306 Lemma 3.2 Case 2 (s = 3), i.e., a
    ((3, 5), [alpha]^3 + [(alpha - 1) * alpha^2]) round skip.

    Returns a list of dicts (up to num_solutions) containing t_val, S_o0, b_o0, U,
    V2_vec, x_from_X2, and state_after_E1_sbox_polys.
    """
    p, d = perm.p, perm.d
    M4_inv = perm.M4_inv
    inv2 = inv_mod(2, p)
    C1 = [perm.rc_ext_init[1][4 * j : 4 * j + 4] for j in range(4)]
    C2 = [perm.rc_ext_init[2][4 * j : 4 * j + 4] for j in range(4)]
    a, b = pair
    o0, o1 = [idx for idx in range(4) if idx not in (a, b)]

    V1 = [(-(C1[a][i] + C1[b][i]) * inv2) % p for i in range(4)]
    Delta = [(3 * V1[i] + C1[o0][i] + C1[o1][i]) % p for i in range(4)]
    V2_tgt = [(-(C2[a][i] + C2[b][i]) * inv2) % p for i in range(4)]

    solutions = []
    for t_val in range(1, max_t + 1):
        V2_vec = list(V2_tgt)
        V2_vec[free_lane] = t_val % p
        K2_t = mat_vec(M4_inv, V2_vec, p)
        b_o0 = []
        ok = True
        for i in range(4):
            eq = poly_sub(poly_add(poly_pow([0, 1], d, p), poly_pow([Delta[i], (-1) % p], d, p), p), [K2_t[i]], p)
            rts = find_roots_fp(eq, p, seed=1337)
            if not rts:
                ok = False
                break
            b_o0.append(rts[0])
        if ok:
            S_o0 = mat_vec(M4_inv, [(b_o0[i] - V1[i] - C1[o0][i]) % p for i in range(4)], p)
            U, x_from_X2, post_E1 = build_t16_rf2_skip(perm, S_o0, pair=pair)
            solutions.append(
                {
                    "t_val": t_val % p,
                    "free_lane": free_lane,
                    "pair": pair,
                    "V1": V1,
                    "Delta": Delta,
                    "V2_vec": V2_vec,
                    "b_o0": b_o0,
                    "S_o0": S_o0,
                    "U": U,
                    "x_from_X2": x_from_X2,
                    "post_E1": post_E1,
                }
            )
            if len(solutions) >= num_solutions:
                break
    return solutions


def trace_t16_rf3_s3_degrees(perm, sol: dict, num_int: int = 4, seed: int = 2026):
    """
    Symbolically verify a concrete s = 3 solution from sample_t16_rf3_s3_skip against
    the full permutation through E_0..E_2 and trace exact univariate in0 degrees
    entering I_0 .. I_{num_int - 1} for all 4 variables (3 skipped, 1 unskipped).
    """
    p, d = perm.p, perm.d
    d_inv = pow(d, -1, p - 1)
    M4, M4_inv = perm.M4, perm.M4_inv
    a, b = sol["pair"]
    o0, o1 = [idx for idx in range(4) if idx not in (a, b)]
    free_lane = sol["free_lane"]
    V2_vec = sol["V2_vec"]
    x_from_X2 = sol["x_from_X2"]
    C2 = [perm.rc_ext_init[2][4 * j : 4 * j + 4] for j in range(4)]

    # Constant blocks o0, o1 right after E_2's S-box
    x_ref = x_from_X2([0, 0, 0, 0])
    s_ref = list(x_ref)
    from .specs_31 import mds_light_permutation

    s_ref = mds_light_permutation(s_ref, p, M4)
    for r in range(3):
        rc = perm.rc_ext_init[r]
        s_ref = [pow((s_ref[i] + rc[i]) % p, d, p) for i in range(16)]
        if r < 2:
            s_ref = mds_light_permutation(s_ref, p, M4)

    rng = random.Random(seed)
    consts = [rng.randrange(p) for _ in range(4)]
    c_a = [(V2_vec[i] + C2[a][i]) % p for i in range(4)]

    in0_by_var = {}
    for var_idx in range(4):
        wa, wb = [], []
        for lane in range(4):
            if lane == free_lane:
                if var_idx == free_lane:
                    pa = poly_pow([(V2_vec[lane] + C2[a][lane]) % p, 1], d, p)
                    pb = poly_pow([(V2_vec[lane] + C2[b][lane]) % p, (-1) % p], d, p)
                else:
                    va = pow((consts[lane] + V2_vec[lane] + C2[a][lane]) % p, d, p)
                    vb = pow((-consts[lane] + V2_vec[lane] + C2[b][lane]) % p, d, p)
                    pa = [va] if va else []
                    pb = [vb] if vb else []
                wa.append(pa)
                wb.append(pb)
            else:
                if lane == var_idx:
                    wa.append([0, 1])
                    wb.append([0, (-1) % p])
                else:
                    wa.append([consts[lane]] if consts[lane] else [])
                    wb.append([(-consts[lane]) % p] if consts[lane] else [])

        blocks = [None] * 4
        blocks[o0] = [[v] if v else [] for v in s_ref[4 * o0 : 4 * o0 + 4]]
        blocks[o1] = [[v] if v else [] for v in s_ref[4 * o1 : 4 * o1 + 4]]
        blocks[a] = wa
        blocks[b] = wb
        s_after_e2 = poly_mds_light([q for blk in blocks for q in blk], p, M4)

        # Bit-for-bit verification of post-E_2 state against raw permutation
        for _ in range(3):
            tv = rng.randrange(p)
            vals = list(consts)
            vals[var_idx] = tv
            u_in = [
                vals[i] if i == free_lane else (pow(vals[i], d_inv, p) - c_a[i]) % p
                for i in range(4)
            ]
            st = mds_light_permutation(x_from_X2(mat_vec(M4_inv, u_in, p)), p, M4)
            for r in range(3):
                rc = perm.rc_ext_init[r]
                st = [pow((st[i] + rc[i]) % p, d, p) for i in range(16)]
                st = mds_light_permutation(st, p, M4)
            from .linalg import poly_eval

            assert st == [poly_eval(q, tv, p) for q in s_after_e2]

        s_cur = [list(q) for q in s_after_e2]
        in0_degs = []
        for r in range(min(num_int, len(perm.rc_int))):
            in0_degs.append(len(s_cur[0]) - 1)
            s_cur[0] = poly_pow(poly_add(s_cur[0], [perm.rc_int[r]], p), d, p)
            s_cur = poly_internal_matmul(s_cur, perm.diag_v, p)
        in0_by_var[var_idx] = in0_degs

    return in0_by_var


def build_t24_rf3_skip(perm, seed: int = 2424):
    """
    Closed-form O(1) r_F = 3 forward (X, -X) skip on t = 24 KoalaBear (d = 3)
    with pair=(4, 5), yielding p^8 (k=4) / p^{10} (k=2) free instances.
    """
    p, d = perm.p, perm.d
    d_inv = pow(d, -1, p - 1)
    M4, M4_inv = perm.M4, perm.M4_inv
    inv2 = inv_mod(2, p)
    C0 = [perm.rc_ext_init[0][4 * b : 4 * b + 4] for b in range(6)]
    C1 = [perm.rc_ext_init[1][4 * b : 4 * b + 4] for b in range(6)]
    C2 = [perm.rc_ext_init[2][4 * b : 4 * b + 4] for b in range(6)]

    V1 = [(-(C1[4][i] + C1[5][i]) * inv2) % p for i in range(4)]
    S_sum1 = mat_vec(M4_inv, V1, p)
    K1 = [(5 * V1[i] + sum(C1[j][i] for j in range(4))) % p for i in range(4)]
    V2 = [(-(C2[4][i] + C2[5][i]) * inv2) % p for i in range(4)]
    K2 = mat_vec(M4_inv, V2, p)

    rng = random.Random(seed)
    found = None
    for _ in range(200):
        b0 = [rng.randrange(p) for _ in range(4)]
        b1 = [rng.randrange(p) for _ in range(4)]
        b2, b3 = [0] * 4, [0] * 4
        ok = True
        for i in range(4):
            si = (K1[i] - b0[i] - b1[i]) % p
            ri = (K2[i] - pow(b0[i], 3, p) - pow(b1[i], 3, p)) % p
            eq = [(pow(si, 3, p) - ri) % p, (-3 * si * si) % p, (3 * si) % p]
            rts = find_roots_fp(eq, p, seed=1337)
            if not rts:
                ok = False
                break
            b2[i] = rts[0]
            b3[i] = (si - b2[i]) % p
        if ok:
            found = (b0, b1, b2, b3)
            break
    if found is None:
        raise RuntimeError("Failed to sample t=24 r_F=3 skip tuple")
    b0, b1, b2, b3 = found

    w1 = [mat_vec(M4_inv, [(bj[i] - V1[i] - C1[j][i]) % p for i in range(4)], p) for j, bj in enumerate([b0, b1, b2, b3])]
    assert [sum(w1[j][i] for j in range(4)) % p for i in range(4)] == S_sum1
    a_const = [[pow(w1[j][i], d_inv, p) for i in range(4)] for j in range(4)]

    B5 = [
        [2, 1, 1, 1, 1],
        [1, 2, 1, 1, 1],
        [1, 1, 2, 1, 1],
        [1, 1, 1, 2, 1],
        [2, 2, 2, 2, 3],
    ]
    B5_inv = mat_inv(B5, p)
    W = [[0] * 4 for _ in range(5)]
    for i in range(4):
        rhs = [(a_const[j][i] - C0[j][i]) % p for j in range(4)] + [(-(C0[4][i] + C0[5][i])) % p]
        sol = mat_vec(B5_inv, rhs, p)
        for j in range(5):
            W[j][i] = sol[j]
    U = [mat_vec(M4_inv, W[j], p) for j in range(5)]

    V0 = [sum(W[j][i] for j in range(5)) % p for i in range(4)]
    a4 = [(W[4][i] + V0[i] + C0[4][i]) % p for i in range(4)]
    b4 = [(V1[i] + C1[4][i]) % p for i in range(4)]
    c4 = [(V2[i] + C2[4][i]) % p for i in range(4)]

    def x_from_X3(X3):
        X2 = mat_vec(M4_inv, [(pow(X3[i] % p, d_inv, p) - c4[i]) % p for i in range(4)], p)
        X1 = mat_vec(M4_inv, [(pow(X2[i] % p, d_inv, p) - b4[i]) % p for i in range(4)], p)
        X0 = mat_vec(M4_inv, [(pow(X1[i] % p, d_inv, p) - a4[i]) % p for i in range(4)], p)
        blocks = [list(U[j]) for j in range(5)] + [[0] * 4]
        blocks[4] = [(blocks[4][i] + X0[i]) % p for i in range(4)]
        blocks[5] = [(-X0[i]) % p for i in range(4)]
        return [v for blk in blocks for v in blk]

    w2 = [[pow(bj[i], 3, p) for i in range(4)] for bj in [b0, b1, b2, b3]]
    c_const = [[(apply_mat4(w2[j], p, M4)[i] + V2[i] + C2[j][i]) % p for i in range(4)] for j in range(4)]
    w3_const = [[[pow(c_const[j][i], 3, p)] if pow(c_const[j][i], 3, p) else [] for i in range(4)] for j in range(4)]

    def state_after_E2_sbox_polys(X3_polys):
        xa = [poly_trim(list(q)) for q in X3_polys]
        xb = [poly_scale(q, -1, p) for q in xa]
        return [q for blk in w3_const for q in blk] + xa + xb

    return x_from_X3, state_after_E2_sbox_polys

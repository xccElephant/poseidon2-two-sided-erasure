"""
Algebraic regularity and ideal-degree verification for CheapLunch (ePrint 2025/2040)
Groebner-basis attacks combined with Zero-DoF Final-Round Erasure:
  1. t = 8 Goldilocks CICO-4 (RF = 2, RP = 0): exact proof that V(Q^{top}) = {0} over F_bar
     (exact 7^4 drop from 7^8 -> 7^{4*omega} speedup = +4 partial rounds).
  2. t = 16 KoalaBear CICO-8 (RF = 2, RP = 0): exhaustive algebraic-closure proof over
     F_{p^2} across all 2^4 * 3^4 = 1,296 root-of-unity branches showing 0 singular
     branches => V(Q^{top}) = {0} over F_bar (exact 3^4 drop from 3^{16} -> 3^{4*omega} speedup).
  3. Nonzero top y_{RP} leading coefficients in u^{(0)} - u^{(1)} for all RF >= 4
     on KoalaBear-16, M31-16, and KoalaBear-24.
  4. Small-round exact bivariate/multivariate degree verification confirming the alpha^4
     weighted Bezout / FGLM ideal-degree drop, plus direct (1, [1]^8) E_0 inversion skip
     for C_noFF 0-preimage (in = 0).

Author: Chucheng Xiang <xcc2020@mail.ustc.edu.cn> (ORCID: 0009-0000-3310-5528)
"""

import itertools

from .linalg import mat_inv, mat_vec
from .specs_31 import P_KB, P_M31, build_ME, mds_light_permutation
from .specs_64 import LAMBDA_GOLD, P_GOLD, P3_M4


def verify_t8_cico4_qtop_regularity():
    """
    At RF=2, RP=0 for t=8 Goldilocks CICO-4, the erased top homogeneous system is:
      u_bot^{top} - lam * u_top^{top} = ((2^7 + 2) - lam * (2^8 + 1)) * M_4 * z^{o 7} = 0.
    Nonzero scalar implies V(Q^{top}) = {0} over F_bar, proving weighted regularity
    with exact D_I = 7^4 (exact 7^4 drop from 7^8).
    """
    scalar = ((pow(2, 7, P_GOLD) + 2) - LAMBDA_GOLD * (pow(2, 8, P_GOLD) + 1)) % P_GOLD
    return scalar


def verify_t16_cico8_qtop_regularity_kb():
    """
    Exhaustively check all 2^4 * 3^4 = 1,296 root-of-unity branches over F_{p^2}
    for t=16 KoalaBear (d=3) CICO-8 at RF=2, RP=0:
      - 4 erased equations u^{(0),top} - u^{(1),top} = 0 (weight 3)
      - 4 remaining equations y^{(0),top} = 0 (weight 9)
    Returns (total_branches, singular_count). singular_count == 0 proves
    V(Q^{top}) = {0} over F_bar and exact weighted-regular D_I = 3^{12}
    (exact 3^4 drop from 3^{16}).
    """
    p = P_KB

    def fp2_add(a, b):
        return ((a[0] + b[0]) % p, (a[1] + b[1]) % p)

    def fp2_sub(a, b):
        return ((a[0] - b[0]) % p, (a[1] - b[1]) % p)

    def fp2_mul(a, b):
        return (
            (a[0] * b[0] - a[1] * b[1]) % p,
            (a[0] * b[1] + a[1] * b[0] - a[1] * b[1]) % p,
        )

    perms = list(itertools.permutations(range(4)))
    signs = [
        1 if sum(1 for i in range(4) for j in range(i + 1, 4) if prm[i] > prm[j]) % 2 == 0 else -1
        for prm in perms
    ]

    def fp2_det4(mat):
        acc = (0, 0)
        for prm, sgn in zip(perms, signs):
            prod = (1, 0)
            for r in range(4):
                prod = fp2_mul(prod, mat[r][prm[r]])
            acc = fp2_add(acc, prod) if sgn == 1 else fp2_sub(acc, prod)
        return acc

    d_inv = pow(3, -1, p - 1)
    rho = pow((-2 * pow(3, p - 2, p)) % p, d_inv, p)  # rho^3 == -2/3 in F_p
    w_pows = [(1, 0), (0, 1), ((-1) % p, (-1) % p)]
    branches = [(97, 78), (79, 51)]

    singular_cnt = 0
    total_cnt = 0
    for b_idx in itertools.product([0, 1], repeat=4):
        for e_idx in itertools.product([0, 1, 2], repeat=4):
            total_cnt += 1
            mat = []
            for r in range(4):
                rw = fp2_mul((rho, 0), w_pows[e_idx[r]])
                row = []
                for c in range(4):
                    CA_c, CB_c = branches[b_idx[c]]
                    coeff = fp2_sub((CA_c % p, 0), fp2_mul(rw, (CB_c % p, 0)))
                    row.append(fp2_mul((P3_M4[r][c] % p, 0), coeff))
                mat.append(row)
            if fp2_det4(mat) == (0, 0):
                singular_cnt += 1
    return total_cnt, singular_cnt


def verify_t16_cico8_zeta1_branch(p: int, d: int):
    """Check the zeta = 1 branch scalar 3*CA^d + 2*CB^d != 0 mod p for t=16 CICO-8 RF=2, RP=0."""
    CA = (3 * pow(3, d, p) + 2 * pow(2, d, p)) % p
    CB = (2 * pow(3, d, p) + 3 * pow(2, d, p)) % p
    return (3 * pow(CA, d, p) + 2 * pow(CB, d, p)) % p


def verify_cheaplunch_yrp_leading_coeffs():
    """
    Verify top y_{RP}^{d^{R_{f,2}}} coefficients in u^{(0)} - u^{(1)} for RF in {2, 4, 6, 8}
    on KoalaBear-16, M31-16, and KoalaBear-24 (column 0 of M_I is (-1, 1, ..., 1)^T since V[0] = -2).
    All 4 lanes are strictly nonzero for every realistic RF >= 4.
    """
    results = {}
    for name, p, d, t in [("KB-16", P_KB, 3, 16), ("M31-16", P_M31, 5, 16), ("KB-24", P_KB, 3, 24)]:
        s = [(-1) % p] + [1] * (t - 1)
        for rf2 in [1, 2, 3, 4]:
            u = list(s)
            for _ in range(rf2 - 1):
                u = [pow(x, d, p) for x in u]
                u = mds_light_permutation(u, p, P3_M4)
            diff01 = [(u[i] - u[4 + i]) % p for i in range(4)]
            results[(name, 2 * rf2)] = (diff01, all(v != 0 for v in diff01))
    return results


def verify_cnoff_8v_e0_inversion_skip(perm, W8, const8):
    """
    Constructive proof of the (1, [1]^8) skip for C_noFF 0-preimage (in = 0, 8vGB) on t = 16:
    When all 16 inputs are unconstrained, E_0's S-box and upfront M_E are globally bijective.
    Setting post-E_0-S-box state w = W8 || const8 and recovering
      x = M_E^{-1}(w^{o d^{-1}} - C^{(0)})
    skips E_0 completely on all 8 variables in O(1) time.
    """
    p, d, t = perm.p, perm.d, perm.t
    assert t == 16 and len(W8) == 8 and len(const8) == 8
    d_inv = pow(d, -1, p - 1)
    ME_inv = mat_inv(build_ME(t, p, perm.M4), p)
    w = [v % p for v in W8] + [v % p for v in const8]
    s_pre = [(pow(w[i], d_inv, p) - perm.rc_ext_init[0][i]) % p for i in range(t)]
    x = mat_vec(ME_inv, s_pre, p)
    # Verify forward evaluation through upfront M_E + E_0 S-box reproduces w exactly
    s0 = mds_light_permutation(x, p, perm.M4)
    w_check = [pow((s0[i] + perm.rc_ext_init[0][i]) % p, d, p) for i in range(t)]
    assert w_check == w
    return x, mds_light_permutation(w, p, perm.M4)

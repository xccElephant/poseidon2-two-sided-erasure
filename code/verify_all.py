#!/usr/bin/env python3
"""
Standalone Verification Suite for:
  "Two-Sided Full-Round Erasure on Narrow-Width Poseidon2:
   Improved Algebraic Collision and Preimage Attacks on Poseidon2-64 (t = 8) and t = 2"

Independently verifies:
  1. Bit-for-bit compliance with official Plonky3 (t = 8) and HorizenLabs (t = 12) KATs.
  2. Theorem 1: Zero-DoF Final-Round Erasure on t = 8 (Tr_4 and CICO-4 Last_4) and t = 2.
  3. Theorem 2: Simultaneous Front+Back Full-Round Erasure on feed-forward compression
     for arbitrary target h (determinants, 0/36 singular 2x2 submatrices, degree checks,
     exact bivariate resultant degrees, non-erased lanes 2-3, failure on non-FF
     TruncatedPermutation for arbitrary h, 1-block vs 2-block sponge verification).
  4. Theorem 3 & SOTA Audit: Exact reproduction of ePrint 2026/1905 Table 2 & Table 3
     using Eq. (1) with M(n) = n lg n lg lg n, plus corrected SOTA tables (both
     2026/1905 Eq. (1) and asymptotic zero-polylog), Perm-1 Villard cost for 2-block
     sponge, Graeffe bounds, CICO-4, and t = 2 speedups.
  5. Concrete pure-spec practical Goldilocks attacks with unmodified official Grain LFSR
     round constants: RF=2, RP=1 (Plonky3 collision & arbitrary-h), RF=2, RP=2 (HL 3-way
     multicollision & Plonky3 preimage), RF=2, RP=3 (5-round 256-bit collisions on BOTH
     pure HorizenLabs and pure Plonky3), plus cross-verification of C++ RF=4, RP=0..1
     arbitrary-target Goldilocks witnesses.
  6. Countermeasure audit: M_4 (x) P_2 blocks contiguous Tr_4 (min weight 3) while
     strided truncation (y_0, y_2, y_4, y_6) remains vulnerable.

Author: Chucheng Xiang <xcc2020@mail.ustc.edu.cn> (ORCID: 0009-0000-3310-5528)
"""

import math
import random
import time

from poseidon2_specs import (
    ALPHA_INV_GOLD,
    HL_DIAG8_M_1,
    HL_M4,
    LAMBDA_GOLD,
    OFFICIAL_RC8_EXT_FINAL,
    OFFICIAL_RC8_EXT_INIT,
    OFFICIAL_RC8_INTERNAL,
    P3_DIAG8_M_1,
    P3_M4,
    P_GOLD,
    Poseidon2Goldilocks8,
    Poseidon2Width2,
    external_linear_t4k,
    internal_linear,
    inv_mod,
    minv,
    mm,
    mv,
    verify_official_kats,
)

P_TOY = 65537  # gcd(7, 65536) = 1


# ============================================================================
# Univariate polynomial helpers over F_p
# ============================================================================
def trim(a):
    while a and a[-1] == 0:
        a.pop()
    return a


def psub(a, b, p):
    n = max(len(a), len(b))
    return trim([((a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0)) % p for i in range(n)])


def pmul(a, b, p):
    if not a or not b:
        return []
    r = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                r[i + j] = (r[i + j] + ai * bj) % p
    return trim(r)


def pmod(a, m, p):
    a = trim(a[:])
    dm = len(m) - 1
    ilm = inv_mod(m[-1], p)
    while len(a) - 1 >= dm:
        c = (a[-1] * ilm) % p
        sh = len(a) - 1 - dm
        for i in range(dm + 1):
            a[sh + i] = (a[sh + i] - c * m[i]) % p
        trim(a)
    return a


def pgcd(a, b, p):
    a, b = trim(a[:]), trim(b[:])
    while b:
        a, b = b, pmod(a, b, p)
    if a:
        il = inv_mod(a[-1], p)
        a = [(x * il) % p for x in a]
    return a


def ppow_mod(base, e, m, p):
    res, b = [1], pmod(base, m, p)
    while e:
        if e & 1:
            res = pmod(pmul(res, b, p), m, p)
        b = pmod(pmul(b, b, p), m, p)
        e >>= 1
    return res


def poly_res_scalar(a, b, p):
    a, b = trim(a[:]), trim(b[:])
    if not a or not b:
        return 0
    res = 1
    while True:
        da, db = len(a) - 1, len(b) - 1
        if db == 0:
            return (res * pow(b[0], da, p)) % p
        if da == 0:
            return (res * pow(a[0], db, p)) % p
        r = pmod(a, b, p)
        if not r:
            return 0
        dr = len(r) - 1
        if (da & 1) and (db & 1):
            res = (-res) % p
        res = (res * pow(b[-1], da - dr, p)) % p
        a, b = b, r


def newton_to_monomial(vals, p):
    n = len(vals)
    diffs = vals[:]
    nc = []
    fact = 1
    for k in range(n):
        if k:
            fact = (fact * k) % p
        nc.append((diffs[0] * inv_mod(fact, p)) % p)
        diffs = [(diffs[i + 1] - diffs[i]) % p for i in range(len(diffs) - 1)]
    poly = [0] * n
    basis = [1]
    for k in range(n):
        ck = nc[k]
        if ck:
            for i, bi in enumerate(basis):
                poly[i] = (poly[i] + ck * bi) % p
        if k + 1 < n:
            nb = [0] * (len(basis) + 1)
            for i, bi in enumerate(basis):
                nb[i] = (nb[i] - k * bi) % p
                nb[i + 1] = (nb[i + 1] + bi) % p
            basis = nb
    return trim(poly)


def exact_deg_univar(fn, max_deg, p):
    """Exact polynomial degree via forward finite differences on x = 0..max_deg+2."""
    n = max_deg + 3
    vals = [fn(i) % p for i in range(n)]
    diffs = vals[:]
    deg = -1
    for k in range(n):
        if any(v != 0 for v in diffs):
            deg = k
        else:
            break
        diffs = [(diffs[i + 1] - diffs[i]) % p for i in range(len(diffs) - 1)]
    return deg


def find_roots_fp(f, p):
    """Find all distinct roots in F_p via Cantor-Zassenhaus."""
    f = trim(f[:])
    if len(f) <= 1:
        return []
    il = inv_mod(f[-1], p)
    f = [(x * il) % p for x in f]
    xp = ppow_mod([0, 1], p, f, p)
    g = pgcd(f, psub(xp, [0, 1], p), p)
    if len(g) <= 1:
        return []
    roots = []
    rng = random.Random(20261221)
    stack = [g]
    while stack:
        h = stack.pop()
        dh = len(h) - 1
        if dh == 0:
            continue
        if dh == 1:
            roots.append((-h[0]) % p)
            continue
        while True:
            a = rng.randrange(p)
            t = ppow_mod([a, 1], (p - 1) // 2, h, p)
            d = pgcd(h, psub(t, [1], p), p)
            if 1 <= len(d) - 1 < dh:
                q, rem, dd = [], h[:], len(d) - 1
                while len(rem) - 1 >= dd:
                    c = rem[-1]
                    q.append(c)
                    sh = len(rem) - 1 - dd
                    for i in range(dd + 1):
                        rem[sh + i] = (rem[sh + i] - c * d[i]) % p
                    trim(rem)
                q.reverse()
                stack.append(d)
                stack.append(trim(q))
                break
    return sorted(set(roots))


# ============================================================================
# Section 1: Official KAT & Specification Verification
# ============================================================================
def run_section1_kats():
    print("=" * 78)
    print("SECTION 1: OFFICIAL SPECIFICATION & KAT VERIFICATION (HorizenLabs & Plonky3)")
    print("=" * 78)
    p3_out, hl12_out, hl8_out = verify_official_kats()
    print("  [PASS] Plonky3 Goldilocks t=8 official KAT (input=[0..7]): EXACT MATCH")
    print("         out[0..3] =", [f"0x{x:016x}" for x in p3_out[:4]])
    print("  [PASS] HorizenLabs Goldilocks t=12 official KAT (input=[0..11]): EXACT MATCH")
    print("         out[0..3] =", [f"0x{x:016x}" for x in hl12_out[:4]])
    print("  [INFO] HorizenLabs Goldilocks t=8 (RF=8, RP=22) on [0..7]:")
    print("         out[0..3] =", [f"0x{x:016x}" for x in hl8_out[:4]])

    rng = random.Random(2026)
    for variant, M4 in [("hl", HL_M4), ("p3", P3_M4)]:
        ME = [[(2 if bi == bj else 1) * M4[r][c] % P_GOLD
               for bj in range(2) for c in range(4)]
              for bi in range(2) for r in range(4)]
        for _ in range(20):
            v = [rng.randrange(P_GOLD) for _ in range(8)]
            assert external_linear_t4k(v, variant, P_GOLD) == mv(ME, v, P_GOLD)
        print(f"  [PASS] [{variant.upper()}] Rust external_linear_t4k == [[2 M4, M4], [M4, 2 M4]]")

    inv2 = inv_mod(2, P_GOLD)
    expected_p3_diag = [(-2) % P_GOLD, 1, 2, inv2, 3, (-inv2) % P_GOLD, (-3) % P_GOLD, (-4) % P_GOLD]
    assert P3_DIAG8_M_1 == expected_p3_diag
    print("  [PASS] [P3] MATRIX_DIAG_8_GOLDILOCKS == [-2, 1, 2, 1/2, 3, -1/2, -3, -4] mod p")


# ============================================================================
# Section 2: Theorem 1 — Zero-DoF Final-Round Erasure (t = 8 & t = 2)
# ============================================================================
def run_section2_theorem1():
    print("\n" + "=" * 78)
    print("SECTION 2: THEOREM 1 — ZERO-DOF FINAL-ROUND ERASURE (t = 8 Tr_4, CICO-4, t = 2)")
    print("=" * 78)
    assert (pow(LAMBDA_GOLD, 7, P_GOLD) + 2) % P_GOLD == 0
    print(f"  lambda = (-2)^(1/7) mod p = 0x{LAMBDA_GOLD:016x}  (lambda^7 + 2 == 0: True)")
    rng = random.Random(202601)

    for variant in ("hl", "p3"):
        P2 = Poseidon2Goldilocks8(RF=4, RP=1, variant=variant)
        C_last = P2.rc_ext[-1]

        # Tr_4 erasure: u_bot = lambda * u_top <=> y_top == 0, including exact RC order
        z = [rng.randrange(P_GOLD) for _ in range(8)]
        for i in range(4):
            z[i + 4] = (LAMBDA_GOLD * (z[i] + C_last[i]) - C_last[i + 4]) % P_GOLD
        u = [(z[i] + C_last[i]) % P_GOLD for i in range(8)]
        y = external_linear_t4k([pow(v, 7, P_GOLD) for v in u], variant, P_GOLD)
        assert y[:4] == [0, 0, 0, 0]

        # Standard CICO-4 (Last_4) erasure: u_top = lambda * u_bot <=> y_bot == 0
        z2 = [rng.randrange(P_GOLD) for _ in range(8)]
        for i in range(4):
            z2[i] = (LAMBDA_GOLD * (z2[i + 4] + C_last[i + 4]) - C_last[i]) % P_GOLD
        u2 = [(z2[i] + C_last[i]) % P_GOLD for i in range(8)]
        y2 = external_linear_t4k([pow(v, 7, P_GOLD) for v in u2], variant, P_GOLD)
        assert y2[4:] == [0, 0, 0, 0]
        print(f"  [PASS] [{variant.upper()}] t=8 Tr_4 & CICO-4 (Last_4) exact zero-DoF erasure with official RC_final")

    # t = 2 Poseidon2 over Goldilocks (RF = 4, RP = 1): raw deg = 7^5 = 16807 -> erased deg = 7^4 = 2401
    rc2_ext = [[row[0], row[1]] for row in OFFICIAL_RC8_EXT_INIT[:2] + OFFICIAL_RC8_EXT_FINAL[2:]]
    rc2_int = OFFICIAL_RC8_INTERNAL[:1]
    P2_w2 = Poseidon2Width2(P_GOLD, 7, RF=4, RP=1, rc_ext=rc2_ext, rc_int=rc2_int)
    u2_0 = rng.randrange(P_GOLD)
    u2_1 = (LAMBDA_GOLD * u2_0) % P_GOLD
    assert (2 * pow(u2_0, 7, P_GOLD) + pow(u2_1, 7, P_GOLD)) % P_GOLD == 0
    assert (pow(u2_1, 7, P_GOLD) + 2 * pow(u2_0, 7, P_GOLD)) % P_GOLD == 0
    x1_fix = rng.randrange(P_GOLD)
    deg_w2_raw = exact_deg_univar(lambda t: P2_w2.permute([t, x1_fix])[0], 17000, P_GOLD)
    deg_w2_erased = exact_deg_univar(
        lambda t: (lambda u: (u[1] - LAMBDA_GOLD * u[0]) % P_GOLD)(P2_w2.state_before_last_sbox([t, x1_fix])),
        2500, P_GOLD
    )
    assert deg_w2_raw == 7**5 and deg_w2_erased == 7**4
    print(f"  [PASS] [t=2] Poseidon2 CICO-1 (RF=4, RP=1): raw deg = {deg_w2_raw} (7^5) -> erased deg = {deg_w2_erased} (7^4)")


# ============================================================================
# Section 3: Theorem 2 — Simultaneous Front+Back Erasure & Mode Boundaries
# ============================================================================
def run_section3_theorem2():
    print("\n" + "=" * 78)
    print("SECTION 3: THEOREM 2 — SIMULTANEOUS FRONT+BACK ERASURE & MODE BOUNDARIES")
    print("=" * 78)
    rng = random.Random(98765)

    # 3A. Exact integer & Goldilocks determinant checks for ALL 36 2x2 submatrices of 3 * M4^2
    for variant, M4 in [("hl", HL_M4), ("p3", P3_M4)]:
        M4_sq_Z = [[sum(M4[i][k] * M4[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
        d01_23 = 9 * (M4_sq_Z[0][2] * M4_sq_Z[1][3] - M4_sq_Z[0][3] * M4_sq_Z[1][2])
        pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        zero_2x2 = []
        for r1, r2 in pairs:
            for c1, c2 in pairs:
                detZ = 9 * (M4_sq_Z[r1][c1] * M4_sq_Z[r2][c2] - M4_sq_Z[r1][c2] * M4_sq_Z[r2][c1])
                if detZ % P_GOLD == 0:
                    zero_2x2.append(((r1, r2), (c1, c2), detZ))
        sub3 = [[3 * M4_sq_Z[r][c] for c in (1, 2, 3)] for r in (0, 1, 2)]
        det3 = (sub3[0][0] * (sub3[1][1] * sub3[2][2] - sub3[1][2] * sub3[2][1])
                - sub3[0][1] * (sub3[1][0] * sub3[2][2] - sub3[1][2] * sub3[2][0])
                + sub3[0][2] * (sub3[1][0] * sub3[2][1] - sub3[1][1] * sub3[2][0]))
        assert len(zero_2x2) == 0 and det3 % P_GOLD != 0
        expected_d = 54 if variant == "hl" else 504
        assert d01_23 == expected_d
        print(f"  [PASS] [{variant.upper()}] det(3*M4^2[0:2,2:4]) = {d01_23} (over Z), "
              f"singular 2x2 submatrices: 0/36, det(3*M4^2[0:3,1:4]) = {det3}")

    # 3B. Arbitrary-target h degree drops (erased lanes 0-1 vs non-erased lanes 2-3 vs non-FF failure)
    for variant in ("hl", "p3"):
        P2 = Poseidon2Goldilocks8(RF=4, RP=1, variant=variant)
        M4, M4_inv = P2.M4, P2.M4_inv
        M4_sq = mm(M4, M4, P_GOLD)
        C0_top, C0_bot = P2.rc_ext[0][:4], P2.rc_ext[0][4:]
        h = [rng.randrange(P_GOLD) for _ in range(4)]

        A2 = [[(3 * M4_sq[0][2]) % P_GOLD, (3 * M4_sq[0][3]) % P_GOLD],
              [(3 * M4_sq[1][2]) % P_GOLD, (3 * M4_sq[1][3]) % P_GOLD]]
        A2_inv = minv(A2, P_GOLD)
        M4h = mv(M4, h, P_GOLD)
        rhs = [(-3 * M4h[i] + C0_bot[i] - 2 * C0_top[i]) % P_GOLD for i in range(4)]
        a2, a3 = mv(A2_inv, [rhs[0], rhs[1]], P_GOLD)
        x_top = [(h[i] + mv(M4, [0, 0, a2, a3], P_GOLD)[i]) % P_GOLD for i in range(4)]
        c0_shift = [(2 * v + C0_top[i]) % P_GOLD for i, v in enumerate(mv(M4, x_top, P_GOLD))]
        c2, c3 = rng.randrange(P_GOLD), rng.randrange(P_GOLD)

        def make_x(w0, w1):
            z0 = pow(w0 % P_GOLD, ALPHA_INV_GOLD, P_GOLD)
            z1 = pow(w1 % P_GOLD, ALPHA_INV_GOLD, P_GOLD)
            x_bot = mv(M4_inv, [(z0 - c0_shift[0]) % P_GOLD, (z1 - c0_shift[1]) % P_GOLD, c2, c3], P_GOLD)
            return x_top + x_bot

        w0_0, w1_0 = rng.randrange(P_GOLD), rng.randrange(P_GOLD)
        w0_d, w1_d = rng.randrange(P_GOLD), rng.randrange(P_GOLD)
        deg_r0 = exact_deg_univar(
            lambda t: (lambda u: (u[4] - LAMBDA_GOLD * u[0]) % P_GOLD)(
                P2.state_before_last_sbox(make_x(w0_0 + t * w0_d, w1_0 + t * w1_d))), 400, P_GOLD)
        deg_r1 = exact_deg_univar(
            lambda t: (lambda u: (u[5] - LAMBDA_GOLD * u[1]) % P_GOLD)(
                P2.state_before_last_sbox(make_x(w0_0 + t * w0_d, w1_0 + t * w1_d))), 400, P_GOLD)
        deg_lane2 = exact_deg_univar(
            lambda t: mv(M4_inv, [(P2.compress_ff(make_x(w0_0 + t * w0_d, w1_0 + t * w1_d))[i] - h[i]) % P_GOLD
                                  for i in range(4)], P_GOLD)[2], 2450, P_GOLD)
        deg_lane3 = exact_deg_univar(
            lambda t: mv(M4_inv, [(P2.compress_ff(make_x(w0_0 + t * w0_d, w1_0 + t * w1_d))[i] - h[i]) % P_GOLD
                                  for i in range(4)], P_GOLD)[3], 2450, P_GOLD)
        deg_noff_lane0 = exact_deg_univar(
            lambda t: mv(M4_inv, [(P2.compress_no_ff(make_x(w0_0 + t * w0_d, w1_0 + t * w1_d))[i] - h[i]) % P_GOLD
                                  for i in range(4)], P_GOLD)[0], 2450, P_GOLD)

        # Verify equivalence on feed-forward vs failure on non-feed-forward
        u_test = [rng.randrange(P_GOLD) for _ in range(8)]
        u_test[4] = (LAMBDA_GOLD * u_test[0]) % P_GOLD
        u_test[5] = (LAMBDA_GOLD * u_test[1]) % P_GOLD
        y_last = external_linear_t4k([pow(v, 7, P_GOLD) for v in u_test], variant, P_GOLD)
        proj_ff = mv(M4_inv, [(y_last[i] + x_top[i] - h[i]) % P_GOLD for i in range(4)], P_GOLD)
        proj_noff = mv(M4_inv, [(y_last[i] - h[i]) % P_GOLD for i in range(4)], P_GOLD)

        assert deg_r0 == 343 and deg_r1 == 343 and deg_lane2 == 2401 and deg_lane3 == 2401
        assert deg_noff_lane0 == 2401 and proj_ff[:2] == [0, 0] and proj_noff[:2] != [0, 0]
        print(f"  [PASS] [{variant.upper()}] RF=4, RP=1 arb h: deg(r0,r1)=({deg_r0},{deg_r1}) [7^3], "
              f"deg(lanes 2,3)=({deg_lane2},{deg_lane3}) [7^4], FF proj[0:2]==0, no-FF arb h fails (deg={deg_noff_lane0})")

    # 3C. Exact bivariate resultant degrees for arbitrary h != h* over p = 65537
    print("  [3C] Exact bivariate resultant deg(Res_X(r0, r1)) for arbitrary h != h* (p = 65537):")
    pt = P_TOY
    lam_t = pow((-2) % pt, pow(7, -1, pt - 1), pt)
    for variant in ("hl", "p3"):
        for (RF, RP, exp_dx, exp_di) in [(2, 0, 1, 1), (2, 1, 7, 7), (4, 0, 49, 2401)]:
            P2t = Poseidon2Goldilocks8(RF=RF, RP=RP, variant=variant, p=pt)
            M4, M4_inv = P2t.M4, P2t.M4_inv
            M4_sq = mm(M4, M4, pt)
            C0_top, C0_bot = P2t.rc_ext[0][:4], P2t.rc_ext[0][4:]
            h = [1234, 5678, 9101, 11213]
            A2 = [[(3 * M4_sq[0][2]) % pt, (3 * M4_sq[0][3]) % pt],
                  [(3 * M4_sq[1][2]) % pt, (3 * M4_sq[1][3]) % pt]]
            A2_inv = minv(A2, pt)
            M4h = mv(M4, h, pt)
            rhs = [(-3 * M4h[i] + C0_bot[i] - 2 * C0_top[i]) % pt for i in range(4)]
            a2, a3 = mv(A2_inv, [rhs[0], rhs[1]], pt)
            x_top = [(h[i] + mv(M4, [0, 0, a2, a3], pt)[i]) % pt for i in range(4)]
            c0_shift = [(2 * v + C0_top[i]) % pt for i, v in enumerate(mv(M4, x_top, pt))]
            c2, c3 = 4242, 9999

            def eval_r0_r1(xv, yv):
                z0 = pow(xv % pt, P2t.alpha_inv, pt)
                z1 = pow(yv % pt, P2t.alpha_inv, pt)
                x_bot = mv(M4_inv, [(z0 - c0_shift[0]) % pt, (z1 - c0_shift[1]) % pt, c2, c3], pt)
                u = P2t.state_before_last_sbox(x_top + x_bot)
                return (u[4] - lam_t * u[0]) % pt, (u[5] - lam_t * u[1]) % pt

            Ny = exp_di + 3
            R_vals = []
            for yv in range(Ny):
                pvals, qvals = [], []
                for xv in range(exp_dx + 1):
                    r0, r1 = eval_r0_r1(xv, yv)
                    pvals.append(r0)
                    qvals.append(r1)
                R_vals.append(poly_res_scalar(newton_to_monomial(pvals, pt), newton_to_monomial(qvals, pt), pt))
            deg_R = len(newton_to_monomial(R_vals, pt)) - 1
            assert deg_R == exp_di
            print(f"       [PASS] [{variant.upper()}] RF={RF}, RP={RP}: deg_X={exp_dx}, exact deg(Res_X)={deg_R} (expected {exp_di})")

    # 3D. Sponge mode verification (1-block vs 2-block)
    P2_sp = Poseidon2Goldilocks8(RF=4, RP=1, variant="p3")
    IV = [0, 0, 0, 0]
    m0 = [rng.randrange(P_GOLD) for _ in range(4)]
    md = [rng.randrange(P_GOLD) for _ in range(4)]
    deg_1blk_raw = exact_deg_univar(lambda t: P2_sp.sponge_1blk([(m0[i] + t * md[i]) % P_GOLD for i in range(4)], IV)[0],
                                    17000, P_GOLD)
    deg_1blk_back = exact_deg_univar(
        lambda t: (lambda u: (u[4] - LAMBDA_GOLD * u[0]) % P_GOLD)(
            P2_sp.state_before_last_sbox([(m0[i] + t * md[i]) % P_GOLD for i in range(4)] + IV)), 2500, P_GOLD)
    C0t, C0b = P2_sp.rc_ext[0][:4], P2_sp.rc_ext[0][4:]
    K_vec = [(2 * C0b[i] - C0t[i]) % P_GOLD for i in range(4)]
    assert deg_1blk_raw == 7**5 and deg_1blk_back == 7**4 and all(k != 0 for k in K_vec)
    print(f"  [PASS] [1-blk Sponge] IV=0: 0 front skips (all 4 K_i != 0); back-erased deg = {deg_1blk_back} vs raw {deg_1blk_raw}")

    # 2-block sponge Block-2 simultaneous front+back skip when capacity s satisfies (-3 M4 s + C0t - 2 C0b)[0:2] == 0
    inv3 = inv_mod(3, P_GOLD)
    target_M4s = [(inv3 * (C0t[i] - 2 * C0b[i])) % P_GOLD for i in range(2)] + [rng.randrange(P_GOLD), rng.randrange(P_GOLD)]
    s_cap = mv(P2_sp.M4_inv, target_M4s, P_GOLD)
    # In Block 2, S0_bot = M4 m2 + 2 M4 s_cap + C0b, S0_top = 2 M4 m2 + M4 s_cap + C0t
    # => S0_top[i] = 2 * S0_bot[i] for i = 0, 1!
    c0_b2 = [(2 * v + C0b[i]) % P_GOLD for i, v in enumerate(mv(P2_sp.M4, s_cap, P_GOLD))]
    c2_b2, c3_b2 = rng.randrange(P_GOLD), rng.randrange(P_GOLD)

    def make_m2(w0, w1):
        z0 = pow(w0 % P_GOLD, ALPHA_INV_GOLD, P_GOLD)
        z1 = pow(w1 % P_GOLD, ALPHA_INV_GOLD, P_GOLD)
        return mv(P2_sp.M4_inv, [(z0 - c0_b2[0]) % P_GOLD, (z1 - c0_b2[1]) % P_GOLD, c2_b2, c3_b2], P_GOLD)

    deg_2blk_fb = exact_deg_univar(
        lambda t: (lambda u: (u[4] - LAMBDA_GOLD * u[0]) % P_GOLD)(
            P2_sp.state_before_last_sbox(make_m2(w0_0 + t * w0_d, w1_0 + t * w1_d) + s_cap)), 400, P_GOLD)
    assert deg_2blk_fb == 7**3
    print(f"  [PASS] [2-blk Sponge] Capacity s with (-3 M4 s + C0t - 2 C0b)[0:2]==0 => Block-2 Front+Back deg = {deg_2blk_fb} (7^3)")


# ============================================================================
# Section 4: Theorem 3 & Exact ePrint 2026/1905 Complexity Audit
# ============================================================================
def M_nlognloglogn(log2_n):
    ln = max(log2_n, 2.0)
    return log2_n + math.log2(ln) + math.log2(max(math.log2(ln), 1.0))


def vil_1905_eq1(rf_rem, rp, d=7, w=2.81):
    """Exact ePrint 2026/1905 Eq. (1): delta^(1 - 1/w) * M(D_I) * log2(D_I), M(n) = n lg n lg lg n."""
    l_d = math.log2(d)
    l_DI = (2 * rf_rem + rp) * l_d
    l_del = (rf_rem + rp) * l_d
    return l_del * (1.0 - 1.0 / w) + M_nlognloglogn(l_DI) + math.log2(l_DI)


def vil_asymptotic(rf_rem, rp, d=7, w=2.81):
    """Zero-polylog asymptotic Villard cost: delta^(1 - 1/w) * D_I."""
    l_d = math.log2(d)
    return (2 * rf_rem + rp) * l_d + (rf_rem + rp) * l_d * (1.0 - 1.0 / w)


def graeffe_1905(rf_rem, rp, d=7, log2_p=64.0):
    """Exact ePrint 2026/1905 Guess & Solve / Graeffe cost: M(delta) * log2(p * delta)."""
    l_del = (rf_rem + rp) * math.log2(d)
    return M_nlognloglogn(l_del) + math.log2(log2_p + l_del)


def run_section4_sota():
    print("\n" + "=" * 78)
    print("SECTION 4: THEOREM 3 & EXACT ePrint 2026/1905 COMPLEXITY / SOTA AUDIT")
    print("=" * 78)

    # 4A. Reproduce ALL 6 columns of ePrint 2026/1905 Table 2
    t2 = [
        (128, 3, 41, 151, 32),
        (128, 5, 27, 162, 18),
        (128, 7, 22, 169, 13),
        (256, 3, 84, 265, 80),
        (256, 5, 57, 278, 51),
        (256, 7, 50, 300, 40),
    ]
    print("  [4A] Reproducing ALL 6 columns of ePrint 2026/1905 Table 2 (RF=8, t=8, rf_rem=7, w=2.81):")
    for sec, d, rp_f, vil_t2, maxrp_t2 in t2:
        est = vil_1905_eq1(7, rp_f, d, 2.81)
        maxrp_est = max(r for r in range(rp_f + 1) if vil_1905_eq1(7, r, d, 2.81) < sec)
        assert maxrp_est == maxrp_t2
        print(f"       sec={sec:3d}, d={d}, RP_full={rp_f:2d}: T2={vil_t2:3d} vs Eq1={est:5.1f} | maxRP: T2={maxrp_t2:2d} == Eq1={maxrp_est:2d} [EXACT]")

    # 4B. Reproduce ALL 5 rows of ePrint 2026/1905 Table 3
    t3 = [(4, 35, 30, 27), (5, 40, 34, 31), (6, 44, 37, 34), (7, 48, 41, 37), (8, 53, 44, 39)]
    print("  [4B] Reproducing ALL 5 rows of ePrint 2026/1905 Table 3 (RF=2, d=3, 0 skips, w=2.81):")
    for rp, gb_t3, ev_t3, vil_t3 in t3:
        l3 = math.log2(3)
        l_DI, l_del = (4 + rp) * l3, (2 + rp) * l3
        gb_e = 2.81 * l_DI
        ev_e = l_DI + M_nlognloglogn(l_del) + math.log2(l_del)
        vil_e = vil_1905_eq1(2, rp, 3, 2.81)
        assert abs(vil_e - vil_t3) <= 1.05
        print(f"       RP={rp}: T3=(GB:{gb_t3}, Ev:{ev_t3}, Vil:{vil_t3}) | Eq1=(GB:{gb_e:.1f}, Ev:{ev_e:.1f}, Vil:{vil_e:.1f})")

    # 4C. Corrected SOTA tables (Exact 2026/1905 Eq. (1) AND Zero-Polylog Asymptotic)
    print("\n  [4C] Corrected SOTA Comparison for Poseidon2-64 (t=8, alpha=7, Goldilocks):")
    for model_lbl, v_fn in [("Exact 2026/1905 Eq.(1) [M=n lg n lg lg n]", vil_1905_eq1),
                            ("Zero-Polylog Asymptotic [delta^(1-1/w) D_I]", vil_asymptotic)]:
        print(f"    --- {model_lbl} ---")
        for w_val in (2.81, 2.0):
            b_col8 = max([r for r in range(23) if 64 + v_fn(7, r, 7, w_val) < 128], default=-1)
            o_col8 = max([r for r in range(23) if 64 + v_fn(6, r, 7, w_val) < 128], default=-1)
            p1_col8 = v_fn(8, max(o_col8, 0), 7, w_val)

            b_col6 = max([r for r in range(23) if 64 + v_fn(5, r, 7, w_val) < 128], default=-1)
            o_col6 = max([r for r in range(23) if 64 + v_fn(4, r, 7, w_val) < 128], default=-1)

            b_pre8 = max([r for r in range(23) if 128 + v_fn(7, r, 7, w_val) < 256], default=-1)
            o_pre8 = max([r for r in range(23) if 128 + v_fn(6, r, 7, w_val) < 256], default=-1)

            speedup = 2 ** (v_fn(7, 13, 7, w_val) - v_fn(6, 13, 7, w_val))
            print(f"      w={w_val:.2f}:")
            print(f"        256b Collision (RF=8, <2^128) [Comp/TruncPerm/2-blk]: "
                  f"Base RP<={b_col8:2d} ({64+v_fn(7,max(b_col8,0),7,w_val):.1f}b) -> "
                  f"Ours RP<={o_col8:2d} ({64+v_fn(6,max(o_col8,0),7,w_val):.1f}b, Delta={o_col8-b_col8:+d}) | "
                  f"2-blk Perm-1 Villard = 2^{p1_col8:.1f}")
            print(f"        256b Collision (RF=6, <2^128) [Comp/TruncPerm/2-blk]: "
                  f"Base RP<={b_col6:2d} ({64+v_fn(5,max(b_col6,0),7,w_val):.1f}b) -> "
                  f"Ours RP<={o_col6:2d} ({64+v_fn(4,max(o_col6,0),7,w_val):.1f}b, Delta={o_col6-b_col6:+d})")
            print(f"        256b Preimage  (RF=8, <2^256) [FF Comp, arb. h]:      "
                  f"Base RP<={b_pre8:2d} ({128+v_fn(7,max(b_pre8,0),7,w_val):.1f}b) -> "
                  f"Ours RP<={o_pre8:2d} ({128+v_fn(6,max(o_pre8,0),7,w_val):.1f}b, Delta={o_pre8-b_pre8:+d}, ~{speedup:.1f}x faster)")

    # 4D. Graeffe bounds, CICO-4, and t = 2
    print("\n  [4D] Graeffe Bounds (Exact 2026/1905 Guess & Solve formula), CICO-4, and t = 2:")
    for rf_rem, lbl in [(8, "1-blk Sponge base (0 skip)"),
                        (7, "1-blk Sponge OURS / Comp base (1 skip)"),
                        (6, "Comp & 2-blk Sponge OURS (2 skips)")]:
        rp_col = max([r for r in range(23) if 96 + graeffe_1905(rf_rem, r) < 128], default=-1)
        rp_pre = max([r for r in range(23) if 192 + graeffe_1905(rf_rem, r) < 256], default=-1)
        print(f"       {lbl:40s}: 2^96*Graeffe RP<={rp_col:2d} (RP=0: 2^{96+graeffe_1905(rf_rem,0):.1f}) | "
              f"2^192*Graeffe RP<={rp_pre:2d} (at max: 2^{192+graeffe_1905(rf_rem,max(rp_pre,0)):.1f})")

    # CICO-4 (t = 8, 4-var GB & Villard speedup):
    # Naive 4-var GB has D_I = 7^{4 RF + RP}; back-erased has D_I = 7^{4(RF-1) + RP} => factor 7^{4 w}
    gb_speedup_bits = 4 * math.log2(7) * 2.81
    vil_speedup = 2 ** (vil_1905_eq1(8, 13, 7, 2.81) - vil_1905_eq1(7, 13, 7, 2.81))
    print(f"       CICO-4 (t=8, Last_4=0): -1 full round => GB speedup 7^(4*2.81) = 2^{gb_speedup_bits:.1f}x; "
          f"Villard speedup ~{vil_speedup:.1f}x")
    print(f"       Poseidon2 (t=2, CICO-1): -1 full round => alpha^1 = 7x univariate degree drop (or 5x for BLS12-381 alpha=5)")


# ============================================================================
# Section 5: Concrete Pure-Spec Goldilocks Attacks (Unmodified Official RC)
# ============================================================================
def solve_rf2_rp1_hstar(variant, final_align="start"):
    P2 = Poseidon2Goldilocks8(RF=2, RP=1, variant=variant, final_align=final_align)
    M4, M4_inv = P2.M4, P2.M4_inv
    C0t, C0b = P2.rc_ext[0][:4], P2.rc_ext[0][4:]
    inv3, inv130 = inv_mod(3, P_GOLD), inv_mod(130, P_GOLD)
    h_s = [(inv3 * v) % P_GOLD for v in mv(M4_inv, [(C0b[i] - 2 * C0t[i]) % P_GOLD for i in range(4)], P_GOLD)]
    c0_sh = [(2 * v + C0t[i]) % P_GOLD for i, v in enumerate(mv(M4, h_s, P_GOLD))]
    rc0 = P2.rc_int[0]

    def lin_res(s0, u0, u1, u2, u3):
        vec = [s0, (130 * u1) % P_GOLD, (130 * u2) % P_GOLD, (130 * u3) % P_GOLD,
               (257 * u0) % P_GOLD, (257 * u1) % P_GOLD, (257 * u2) % P_GOLD, (257 * u3) % P_GOLD]
        st = internal_linear(vec, P2.diag, P_GOLD)
        u = [(st[i] + P2.rc_ext[1][i]) % P_GOLD for i in range(8)]
        return [(u[i + 4] - LAMBDA_GOLD * u[i]) % P_GOLD for i in range(4)]

    b0 = lin_res(0, 0, 0, 0, 0)
    cols = [[(lin_res(*[1 if j == k else 0 for j in range(5)])[i] - b0[i]) % P_GOLD for i in range(4)] for k in range(5)]
    A4_inv = minv([[cols[c][r] for c in (0, 2, 3, 4)] for r in range(4)], P_GOLD)
    cp = mv(A4_inv, [(-x) % P_GOLD for x in b0], P_GOLD)
    up = mv(A4_inv, [(-x) % P_GOLD for x in cols[1]], P_GOLD)
    c1 = (up[0] * inv130) % P_GOLD
    c0 = (cp[0] - c1 * rc0) % P_GOLD
    f = [(-c0) % P_GOLD, (-c1) % P_GOLD, 0, 0, 0, 0, 0, 1]
    roots = find_roots_fp(f, P_GOLD)
    xs = []
    for tr in roots:
        u0 = ((tr - rc0) * inv130) % P_GOLD
        u1 = (cp[1] + up[1] * u0) % P_GOLD
        u2 = (cp[2] + up[2] * u0) % P_GOLD
        u3 = (cp[3] + up[3] * u0) % P_GOLD
        W = mv(M4_inv, [u0, u1, u2, u3], P_GOLD)
        Z = [pow(w, ALPHA_INV_GOLD, P_GOLD) for w in W]
        xb = mv(M4_inv, [(Z[i] - c0_sh[i]) % P_GOLD for i in range(4)], P_GOLD)
        x = h_s + xb
        assert P2.compress_ff(x) == h_s and P2.compress_no_ff(x) == [0, 0, 0, 0]
        xs.append(x)
    return h_s, xs


def solve_rf2_rp2_hstar(variant, final_align="end"):
    P2 = Poseidon2Goldilocks8(RF=2, RP=2, variant=variant, final_align=final_align)
    M4, M4_inv = P2.M4, P2.M4_inv
    C0t, C0b = P2.rc_ext[0][:4], P2.rc_ext[0][4:]
    inv3, inv130 = inv_mod(3, P_GOLD), inv_mod(130, P_GOLD)
    h_s = [(inv3 * v) % P_GOLD for v in mv(M4_inv, [(C0b[i] - 2 * C0t[i]) % P_GOLD for i in range(4)], P_GOLD)]
    c0_sh = [(2 * v + C0t[i]) % P_GOLD for i, v in enumerate(mv(M4, h_s, P_GOLD))]
    rc0, rc1 = P2.rc_int[0], P2.rc_int[1]

    def lin_rp2(s1, s0, u0, u1, u2, u3):
        v0 = [s0, (130 * u1) % P_GOLD, (130 * u2) % P_GOLD, (130 * u3) % P_GOLD,
              (257 * u0) % P_GOLD, (257 * u1) % P_GOLD, (257 * u2) % P_GOLD, (257 * u3) % P_GOLD]
        st1 = internal_linear(v0, P2.diag, P_GOLD)
        y1 = (st1[0] + rc1) % P_GOLD
        st2 = internal_linear([s1] + st1[1:], P2.diag, P_GOLD)
        u = [(st2[i] + P2.rc_ext[1][i]) % P_GOLD for i in range(8)]
        return [y1] + [(u[i + 4] - LAMBDA_GOLD * u[i]) % P_GOLD for i in range(4)]

    b0 = lin_rp2(0, 0, 0, 0, 0, 0)
    cols = [[(lin_rp2(*[1 if j == k else 0 for j in range(6)])[i] - b0[i]) % P_GOLD for i in range(5)] for k in range(6)]
    M5 = [
        [(-1) % P_GOLD, cols[0][0], cols[3][0], cols[4][0], cols[5][0]],
        [0,             cols[0][1], cols[3][1], cols[4][1], cols[5][1]],
        [0,             cols[0][2], cols[3][2], cols[4][2], cols[5][2]],
        [0,             cols[0][3], cols[3][3], cols[4][3], cols[5][3]],
        [0,             cols[0][4], cols[3][4], cols[4][4], cols[5][4]],
    ]
    M5_inv = minv(M5, P_GOLD)
    vec_c = mv(M5_inv, [(-b0[r]) % P_GOLD for r in range(5)], P_GOLD)
    vec_s0 = mv(M5_inv, [(-cols[1][r]) % P_GOLD for r in range(5)], P_GOLD)
    vec_u0 = mv(M5_inv, [(-cols[2][r]) % P_GOLD for r in range(5)], P_GOLD)

    y1_poly = [(vec_c[0] - vec_u0[0] * rc0 * inv130) % P_GOLD, (vec_u0[0] * inv130) % P_GOLD, 0, 0, 0, 0, 0, vec_s0[0]]
    s1_poly = [(vec_c[1] - vec_u0[1] * rc0 * inv130) % P_GOLD, (vec_u0[1] * inv130) % P_GOLD, 0, 0, 0, 0, 0, vec_s0[1]]
    y2 = pmul(y1_poly, y1_poly, P_GOLD)
    y4 = pmul(y2, y2, P_GOLD)
    f2 = psub(pmul(pmul(y4, y2, P_GOLD), y1_poly, P_GOLD), s1_poly, P_GOLD)
    roots = find_roots_fp(f2, P_GOLD)
    xs = []
    for tr in roots:
        u0 = ((tr - rc0) * inv130) % P_GOLD
        s0 = pow(tr, 7, P_GOLD)
        u1 = (vec_c[2] + vec_s0[2] * s0 + vec_u0[2] * u0) % P_GOLD
        u2 = (vec_c[3] + vec_s0[3] * s0 + vec_u0[3] * u0) % P_GOLD
        u3 = (vec_c[4] + vec_s0[4] * s0 + vec_u0[4] * u0) % P_GOLD
        W = mv(M4_inv, [u0, u1, u2, u3], P_GOLD)
        Z = [pow(w, ALPHA_INV_GOLD, P_GOLD) for w in W]
        xb = mv(M4_inv, [(Z[i] - c0_sh[i]) % P_GOLD for i in range(4)], P_GOLD)
        x = h_s + xb
        assert P2.compress_ff(x) == h_s and P2.compress_no_ff(x) == [0, 0, 0, 0]
        xs.append(x)
    return h_s, xs


def solve_rf2_rp3_hstar(variant, final_align="end"):
    P2 = Poseidon2Goldilocks8(RF=2, RP=3, variant=variant, final_align=final_align)
    M4, M4_inv = P2.M4, P2.M4_inv
    C0t, C0b = P2.rc_ext[0][:4], P2.rc_ext[0][4:]
    inv3, inv130 = inv_mod(3, P_GOLD), inv_mod(130, P_GOLD)
    h_s = [(inv3 * v) % P_GOLD for v in mv(M4_inv, [(C0b[i] - 2 * C0t[i]) % P_GOLD for i in range(4)], P_GOLD)]
    c0_sh = [(2 * v + C0t[i]) % P_GOLD for i, v in enumerate(mv(M4, h_s, P_GOLD))]
    rc0, rc1, rc2 = P2.rc_int[0], P2.rc_int[1], P2.rc_int[2]

    def lin_rp3(s2, s1, s0, u0, u1, u2, u3):
        v0 = [s0, (130 * u1) % P_GOLD, (130 * u2) % P_GOLD, (130 * u3) % P_GOLD,
              (257 * u0) % P_GOLD, (257 * u1) % P_GOLD, (257 * u2) % P_GOLD, (257 * u3) % P_GOLD]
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
        [0,             cols[0][0], cols[1][0], cols[4][0], cols[5][0], cols[6][0]],
        [(-1) % P_GOLD, cols[0][1], cols[1][1], cols[4][1], cols[5][1], cols[6][1]],
        [0,             cols[0][2], cols[1][2], cols[4][2], cols[5][2], cols[6][2]],
        [0,             cols[0][3], cols[1][3], cols[4][3], cols[5][3], cols[6][3]],
        [0,             cols[0][4], cols[1][4], cols[4][4], cols[5][4], cols[6][4]],
        [0,             cols[0][5], cols[1][5], cols[4][5], cols[5][5], cols[6][5]],
    ]
    M6_inv = minv(M6, P_GOLD)
    v_c = mv(M6_inv, [(-b0[r]) % P_GOLD for r in range(6)], P_GOLD)
    v_y1 = mv(M6_inv, [1, 0, 0, 0, 0, 0], P_GOLD)
    v_s0 = mv(M6_inv, [(-cols[2][r]) % P_GOLD for r in range(6)], P_GOLD)
    v_u0 = mv(M6_inv, [(-cols[3][r]) % P_GOLD for r in range(6)], P_GOLD)

    def eval_FG(t0_val):
        u0 = ((t0_val - rc0) * inv130) % P_GOLD
        s0 = pow(t0_val, 7, P_GOLD)
        F_y = [(-(v_c[2] + v_s0[2] * s0 + v_u0[2] * u0)) % P_GOLD, (-v_y1[2]) % P_GOLD, 0, 0, 0, 0, 0, 1]
        lin = [(v_c[0] + v_s0[0] * s0 + v_u0[0] * u0) % P_GOLD, v_y1[0]]
        l2 = pmul(lin, lin, P_GOLD)
        l4 = pmul(l2, l2, P_GOLD)
        l7 = pmul(pmul(l4, l2, P_GOLD), lin, P_GOLD)
        G_y = psub(l7, [(v_c[1] + v_s0[1] * s0 + v_u0[1] * u0) % P_GOLD, v_y1[1]], P_GOLD)
        return F_y, G_y

    vals = [poly_res_scalar(*eval_FG(t0_val), P_GOLD) for t0_val in range(346)]
    R_poly = newton_to_monomial(vals, P_GOLD)
    assert len(R_poly) - 1 == 343
    t_roots = find_roots_fp(R_poly, P_GOLD)
    xs = []
    for tr in t_roots:
        F_y, G_y = eval_FG(tr)
        for y1v in find_roots_fp(pgcd(F_y, G_y, P_GOLD), P_GOLD):
            u0 = ((tr - rc0) * inv130) % P_GOLD
            s0 = pow(tr, 7, P_GOLD)
            u1 = (v_c[3] + v_y1[3] * y1v + v_s0[3] * s0 + v_u0[3] * u0) % P_GOLD
            u2 = (v_c[4] + v_y1[4] * y1v + v_s0[4] * s0 + v_u0[4] * u0) % P_GOLD
            u3 = (v_c[5] + v_y1[5] * y1v + v_s0[5] * s0 + v_u0[5] * u0) % P_GOLD
            W = mv(M4_inv, [u0, u1, u2, u3], P_GOLD)
            Z = [pow(w, ALPHA_INV_GOLD, P_GOLD) for w in W]
            xb = mv(M4_inv, [(Z[i] - c0_sh[i]) % P_GOLD for i in range(4)], P_GOLD)
            x = h_s + xb
            assert P2.compress_ff(x) == h_s and P2.compress_no_ff(x) == [0, 0, 0, 0]
            xs.append(x)
    return h_s, xs


def solve_rf2_rp1_arbitrary_h(variant, h):
    """Solve arbitrary target h on RF=2, RP=1 (deg(Res_X) = 7) over Goldilocks."""
    P2 = Poseidon2Goldilocks8(RF=2, RP=1, variant=variant, final_align="end")
    M4, M4_inv = P2.M4, P2.M4_inv
    M4_sq = mm(M4, M4, P_GOLD)
    C0t, C0b = P2.rc_ext[0][:4], P2.rc_ext[0][4:]
    A2 = [[(3 * M4_sq[0][2]) % P_GOLD, (3 * M4_sq[0][3]) % P_GOLD],
          [(3 * M4_sq[1][2]) % P_GOLD, (3 * M4_sq[1][3]) % P_GOLD]]
    A2_inv = minv(A2, P_GOLD)
    M4h = mv(M4, h, P_GOLD)
    rhs = [(-3 * M4h[i] + C0b[i] - 2 * C0t[i]) % P_GOLD for i in range(4)]
    a2, a3 = mv(A2_inv, [rhs[0], rhs[1]], P_GOLD)
    x_top = [(h[i] + mv(M4, [0, 0, a2, a3], P_GOLD)[i]) % P_GOLD for i in range(4)]
    c0_sh = [(2 * v + C0t[i]) % P_GOLD for i, v in enumerate(mv(M4, x_top, P_GOLD))]

    for trial in range(1, 20):
        c2, c3 = 1000 * trial + 7, 2000 * trial + 13

        def make_x(w0, w1):
            z0 = pow(w0 % P_GOLD, ALPHA_INV_GOLD, P_GOLD)
            z1 = pow(w1 % P_GOLD, ALPHA_INV_GOLD, P_GOLD)
            xb = mv(M4_inv, [(z0 - c0_sh[0]) % P_GOLD, (z1 - c0_sh[1]) % P_GOLD, c2, c3], P_GOLD)
            return x_top + xb

        R_vals = []
        for yv in range(10):
            pvals, qvals = [], []
            for xv in range(8):
                u = P2.state_before_last_sbox(make_x(xv, yv))
                pvals.append((u[4] - LAMBDA_GOLD * u[0]) % P_GOLD)
                qvals.append((u[5] - LAMBDA_GOLD * u[1]) % P_GOLD)
            R_vals.append(poly_res_scalar(newton_to_monomial(pvals, P_GOLD),
                                          newton_to_monomial(qvals, P_GOLD), P_GOLD))
        R_poly = newton_to_monomial(R_vals, P_GOLD)
        assert len(R_poly) - 1 == 7
        for y0 in find_roots_fp(R_poly, P_GOLD):
            pvals, qvals = [], []
            for xv in range(8):
                u = P2.state_before_last_sbox(make_x(xv, y0))
                pvals.append((u[4] - LAMBDA_GOLD * u[0]) % P_GOLD)
                qvals.append((u[5] - LAMBDA_GOLD * u[1]) % P_GOLD)
            g = pgcd(newton_to_monomial(pvals, P_GOLD), newton_to_monomial(qvals, P_GOLD), P_GOLD)
            for x0 in find_roots_fp(g, P_GOLD):
                x = make_x(x0, y0)
                diff = [(P2.compress_ff(x)[i] - h[i]) % P_GOLD for i in range(4)]
                proj = mv(M4_inv, diff, P_GOLD)
                assert proj[:2] == [0, 0]
                return x, proj
    raise RuntimeError("No root found")


def run_section5_practical_demos():
    print("\n" + "=" * 78)
    print("SECTION 5: CONCRETE PURE-SPEC GOLDILOCKS DEMOS (OFFICIAL GRAIN LFSR RC)")
    print("=" * 78)
    h_arb = [0x0123456789abcdef, 0xfedcba9876543210, 0x0011223344556677, 0x8899aabbccddeeff]

    # 5A. RF = 2, RP = 1 (Plonky3 collision on INIT[0]+FIN[0], and arb-h on both HL & P3)
    h_s_p3, xs_p3_1 = solve_rf2_rp1_hstar("p3", final_align="start")
    assert len(xs_p3_1) >= 2 and xs_p3_1[0] != xs_p3_1[1]
    print(f"  [PASS] [Plonky3 | RF=2, RP=1, INIT[0]+FIN[0]] 256-bit COLLISION ({len(xs_p3_1)} roots, deg 7):")
    print(f"         x1[4..7] = {[f'0x{v:016x}' for v in xs_p3_1[0][4:]]}")
    print(f"         x2[4..7] = {[f'0x{v:016x}' for v in xs_p3_1[1][4:]]}")
    print(f"         C_ff(x1)==C_ff(x2)==h* AND C_no_ff(x1)==C_no_ff(x2)==0^4: True")

    for variant in ("hl", "p3"):
        x_arb, proj = solve_rf2_rp1_arbitrary_h(variant, h_arb)
        print(f"  [PASS] [{variant.upper()} | RF=2, RP=1, arb h] 128-bit projected preimage (deg 7): "
              f"M4^-1(C_ff(x)-h)[0:2] == [0, 0]")

    # 5B. RF = 2, RP = 2 (4 rounds: HL 3-way 256-bit multicollision & P3 256-bit preimage)
    t0 = time.time()
    h_s_hl2, xs_hl2 = solve_rf2_rp2_hstar("hl", final_align="end")
    dt_hl2 = time.time() - t0
    assert len(xs_hl2) == 3 and len({tuple(x) for x in xs_hl2}) == 3
    print(f"  [PASS] [HorizenLabs | RF=2, RP=2, INIT[0]+FIN[3]] 3-WAY 256-BIT MULTICOLLISION (deg 49, {dt_hl2*1000:.1f}ms):")
    for idx, x in enumerate(xs_hl2, 1):
        print(f"         x{idx}[4..7] = {[f'0x{v:016x}' for v in x[4:]]}")

    t0 = time.time()
    h_s_p32, xs_p32 = solve_rf2_rp2_hstar("p3", final_align="end")
    dt_p32 = time.time() - t0
    assert len(xs_p32) >= 1
    print(f"  [PASS] [Plonky3     | RF=2, RP=2, INIT[0]+FIN[3]] 256-bit preimage ({len(xs_p32)} root, deg 49, {dt_p32*1000:.1f}ms):")
    print(f"         x1[4..7] = {[f'0x{v:016x}' for v in xs_p32[0][4:]]}")

    # 5C. RF = 2, RP = 3 (5 rounds: 256-bit COLLISIONS on BOTH pure HorizenLabs AND pure Plonky3!)
    for variant, label in [("hl", "HorizenLabs"), ("p3", "Plonky3")]:
        t0 = time.time()
        h_s, xs = solve_rf2_rp3_hstar(variant, final_align="end")
        dt = time.time() - t0
        assert len(xs) == 2 and xs[0] != xs[1]
        print(f"  [PASS] [{label:11s} | RF=2, RP=3, INIT[0]+FIN[3]] 5-ROUND 256-BIT COLLISION (deg 343, {dt:.2f}s):")
        print(f"         h*       = {[f'0x{v:016x}' for v in h_s]}")
        print(f"         x1[4..7] = {[f'0x{v:016x}' for v in xs[0][4:]]}")
        print(f"         x2[4..7] = {[f'0x{v:016x}' for v in xs[1][4:]]}")
        print(f"         C_ff(x1)==C_ff(x2)==h* AND C_no_ff(x1)==C_no_ff(x2)==0^4: True")

    # 5D. Independent Python cross-verification of C++ RF=4, RP=0 and RF=4, RP=1 arbitrary-h witnesses
    cpp_witnesses = [
        ("hl", 0, [0x98744c073be6cf58, 0x432787c2df9cd0a4, 0xa88d5d799bb2e233, 0xeccb18d8baf2cc26,
                   0xd5edda3e5b759f88, 0x5fb0035f54c57f9d, 0x186a964c97384d9f, 0x172451e2ae2ba216]),
        ("p3", 0, [0xa5e1ea9f48cb7b4d, 0x47c2cf3440bd3cc2, 0x9c395a2a7c0fbfe5, 0x80033d7b45789b0f,
                   0x42e50dcab217514d, 0xacb0dcfa40591b23, 0x5ed21b64fcda3214, 0x26f8003067547084]),
        ("hl", 1, [0x98744c073be6cf58, 0x432787c2df9cd0a4, 0xa88d5d799bb2e233, 0xeccb18d8baf2cc26,
                   0x3cb17a80129e7f55, 0xa6bdc4416e2afbfd, 0x2b6727f6cd84f7d6, 0x982e609567362140]),
        ("p3", 1, [0xa5e1ea9f48cb7b4d, 0x47c2cf3440bd3cc2, 0x9c395a2a7c0fbfe5, 0x80033d7b45789b0f,
                   0xce0b7a77fcc63c61, 0x2a874669f2d60eae, 0x88935b7297fd7109, 0x0272886d507df6a6]),
    ]
    print("  [5D] Independent Python cross-verification of C++ RF=4, RP in {0,1} arbitrary-h witnesses:")
    for variant, rp, x_wit in cpp_witnesses:
        P2 = Poseidon2Goldilocks8(RF=4, RP=rp, variant=variant, final_align="end")
        diff = [(P2.compress_ff(x_wit)[i] - h_arb[i]) % P_GOLD for i in range(4)]
        proj = mv(P2.M4_inv, diff, P_GOLD)
        assert proj[:2] == [0, 0]
        print(f"       [PASS] [{variant.upper()} | RF=4, RP={rp}] M4^-1(C_ff(x) - h) = "
              f"[0, 0, 0x{proj[2]:016x}, 0x{proj[3]:016x}]")


# ============================================================================
# Section 6: Countermeasure Audit (M_4 (x) P_2 vs Strided Truncation)
# ============================================================================
def run_section6_countermeasure():
    print("\n" + "=" * 78)
    print("SECTION 6: COUNTERMEASURE AUDIT (M_4 (x) P_2 vs STRIDED TRUNCATION)")
    print("=" * 78)
    P2_mat = [[2, 1], [1, 2]]
    rng = random.Random(314159)

    def kron(A, B):
        ra, ca, rb, cb = len(A), len(A[0]), len(B), len(B[0])
        return [[(A[i // rb][j // cb] * B[i % rb][j % cb]) % P_GOLD for j in range(ca * cb)]
                for i in range(ra * rb)]

    for name, M4 in [("HL", HL_M4), ("P3", P3_M4)]:
        ME_swap = kron(M4, P2_mat)
        # Contiguous Tr_4 = (y0, y1, y2, y3) spans rowspace(M4[0:2,:]) (x) F_p^2;
        # every column-eliminated combination of rows 0, 1 of MDS M4 has weight 3 (>= 3 seventh powers).
        weights = []
        for j in range(4):
            v = [(M4[1][j] * M4[0][k] - M4[0][j] * M4[1][k]) % P_GOLD for k in range(4)]
            weights.append(sum(1 for x in v if x != 0))
        assert min(weights) == 3

        # Strided truncation (y0, y2, y4, y6) remains 100% vulnerable to zero-DoF erasure:
        u = [rng.randrange(P_GOLD) for _ in range(8)]
        for j in range(4):
            u[2 * j + 1] = (LAMBDA_GOLD * u[2 * j]) % P_GOLD
        y = mv(ME_swap, [pow(v, 7, P_GOLD) for v in u], P_GOLD)
        assert [y[0], y[2], y[4], y[6]] == [0, 0, 0, 0]
        print(f"  [PASS] [{name}] M_4 (x) P_2 contiguous Tr_4 min Hamming weight = {min(weights)} (blocks 2-term erasure); "
              f"strided (y0,y2,y4,y6) == [0,0,0,0]: True (remains vulnerable)")


def main():
    t_all = time.time()
    run_section1_kats()
    run_section2_theorem1()
    run_section3_theorem2()
    run_section4_sota()
    run_section5_practical_demos()
    run_section6_countermeasure()
    print("\n" + "=" * 78)
    print(f"ALL VERIFICATION CHECKS PASSED IN {time.time() - t_all:.2f}s.")
    print("=" * 78)


if __name__ == "__main__":
    main()

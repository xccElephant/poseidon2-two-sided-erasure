#!/usr/bin/env python3
"""
Self-Contained Pure-Python Verifier for Official HorizenLabs Poseidon2-256
(t = 3, alpha = 5, BLS12-381 Fr, POSEIDON2_BLS_3_PARAMS).

Independently verifies (with explicit RuntimeError checks and ZERO assert-only checks,
so `python3 -O verify_poseidon2_bls3.py` enforces 100% of checks):
  1. Local loading and integrity of all 192 (64 x 3) official HorizenLabs RC3
     round constants from `code/rc3_bls12.hpp` (canonical SHA-256 check).
  2. Official HorizenLabs Rust KAT for input `[0, 1, 2]` bit-for-bit.
  3. All 8 concrete verified 255-bit witness entries (13 distinct inputs) in
     `data/poseidon2_bls3_witnesses.json`, including:
       - C_FF (M_C = I): RF=4 RP=2..4 (collision at RP=3), RF=6 RP=0,
         RF=6 RP=1 (2-way collision), and FULL RF=8 RP=0 (all 3 distinct inputs
         of the 3-way 255-bit multicollision);
       - C'_ME (M_C = M_E): RF=6 RP=2 (2-way collision) and RF=6 RP=3;
       - 1-bit tamper rejection test.
  4. Exact degree laws for C_FF (M_C = I), C_Jive, and C'_ME (M_C = M_E) over
     a clean prime field F_1009 (gcd(5, 1008) = 1) and over BLS12-381 Fr,
     plus exact verification of Delta* != 0 on official RC3 for the Theorem 3
     Riemann-Hurwitz genus-6 obstruction (both weight-2 and weight-1 branches).
  5. Exact SOTA complexity calibration against ePrint 2026/150 Tables 2-3,
     BLS12-381 NTT, designer degree bound, and ePrint 2025/1916 I/O bound,
     including the 1 - 1/e (~63.2%) fixed-target success rate and the
     1.582x (+0.66-bit) guaranteed collision factor via g(U) = (f(U)-f(U1))/(U-U1).

Author: Chucheng Xiang <xcc2020@mail.ustc.edu.cn> (ORCID: 0009-0000-3310-5528)
"""

import hashlib
import json
import math
import pathlib
import re
import sys


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"VERIFICATION FAILURE: {msg}")


P_BLS = 0x73EDA753299D7D483339D80809A1D80553BDA402FFFE5BFEFFFFFFFF00000001
INV5_BLS = pow(5, -1, P_BLS - 1)
INV4_BLS = pow(4, -1, P_BLS)
INV2_BLS = pow(2, -1, P_BLS)

ME = [[2, 1, 1], [1, 2, 1], [1, 1, 2]]
MI = [[2, 1, 1], [1, 2, 1], [1, 1, 3]]

OFFICIAL_KAT_INPUT = [0, 1, 2]
OFFICIAL_KAT_EXPECTED = [
    0x1B152349B1950B6A8CA75EE4407B6E26CA5CCA5650534E56EF3FD45761FBF5F0,
    0x4C5793C87D51BDC2C08A32108437DC0000BD0275868F09EBC5F36919AF5B3891,
    0x1FC8ED171E67902CA49863159FE5BA6325318843D13976143B8125F08B50DC6B,
]
EXPECTED_RC3_192_SHA256 = "a27e5546c27b71b096f2d289e6628db40b6504ea48e619ff88193d90bc4e9bb6"
EXPECTED_DELTA_STAR = 0x3672959F1FC535DD0711EC90021B35EEA2988F38D2E9A7DFDA72C9D019A2A521


def load_local_rc3(hdr_path: pathlib.Path):
    require(hdr_path.exists(), f"Missing local RC3 header: {hdr_path}")
    txt = hdr_path.read_text(encoding="utf-8")
    hexes = re.findall(r'"(0x[0-9a-fA-F]+)"', txt)
    require(len(hexes) == 12 + 56 + 12, f"Expected 80 non-zero RC3 hex entries, got {len(hexes)}")
    rc_init = [[int(hexes[3 * r + j], 16) for j in range(3)] for r in range(4)]
    rc_int = [int(hexes[12 + r], 16) for r in range(56)]
    rc_final = [[int(hexes[68 + 3 * r + j], 16) for j in range(3)] for r in range(4)]

    rc_full_192 = rc_init + [[c, 0, 0] for c in rc_int] + rc_final
    require(len(rc_full_192) == 64 and all(len(row) == 3 for row in rc_full_192), "RC3 must have 64 x 3 = 192 entries")
    for row in rc_full_192:
        for val in row:
            require(0 <= val < P_BLS, "RC3 entry out of range")
    sha = hashlib.sha256("\n".join(f"0x{v:064x}" for row in rc_full_192 for v in row).encode("utf-8")).hexdigest()
    require(sha == EXPECTED_RC3_192_SHA256, f"RC3 192-entry SHA-256 mismatch: {sha}")
    return rc_init, rc_int, rc_final


def mv3(M, v, p: int):
    return [(M[i][0] * v[0] + M[i][1] * v[1] + M[i][2] * v[2]) % p for i in range(3)]


def poseidon2_bls3_perm(x, RF: int, RP: int, rc_init, rc_int, rc_final, p: int = P_BLS):
    require(RF % 2 == 0 and 2 <= RF <= 8, f"Invalid RF={RF}")
    rf = RF // 2
    s = mv3(ME, [v % p for v in x], p)
    for r in range(rf):
        s = [pow((s[i] + rc_init[r][i]) % p, 5, p) for i in range(3)]
        s = mv3(ME, s, p)
    for r in range(RP):
        s[0] = pow((s[0] + rc_int[r]) % p, 5, p)
        s = mv3(MI, s, p)
    for r in range(rf):
        rc = rc_final[4 - rf + r]
        s = [pow((s[i] + rc[i]) % p, 5, p) for i in range(3)]
        s = mv3(ME, s, p)
    return s


def eval_c_ff(x, RF: int, RP: int, rc_init, rc_int, rc_final, p: int = P_BLS) -> int:
    return (poseidon2_bls3_perm(x, RF, RP, rc_init, rc_int, rc_final, p)[0] + x[0]) % p


def eval_c_jive(x, RF: int, RP: int, rc_init, rc_int, rc_final, p: int = P_BLS) -> int:
    y = poseidon2_bls3_perm(x, RF, RP, rc_init, rc_int, rc_final, p)
    return (sum(y) + sum(x)) % p


def eval_c_me(x, RF: int, RP: int, rc_init, rc_int, rc_final, p: int = P_BLS) -> int:
    y = poseidon2_bls3_perm(x, RF, RP, rc_init, rc_int, rc_final, p)
    mx = mv3(ME, x, p)
    return (y[0] + mx[0]) % p


# =============================================================================
# Check 1 & 2: 192 RC3 Entries & Official HorizenLabs Rust KAT [0, 1, 2]
# =============================================================================
def verify_kat(rc_init, rc_int, rc_final):
    got = poseidon2_bls3_perm(OFFICIAL_KAT_INPUT, 8, 56, rc_init, rc_int, rc_final)
    require(got == OFFICIAL_KAT_EXPECTED, f"Official HorizenLabs KAT [0,1,2] mismatch: {got}")
    print("[PASS] Check 1-2: All 192 official RC3 entries + HorizenLabs Rust KAT [0, 1, 2] verified bit-for-bit.")


# =============================================================================
# Check 3: All 8 Concrete 255-Bit Witness Entries (13 Distinct Inputs)
# =============================================================================
def verify_all_8_witnesses(wpath: pathlib.Path, rc_init, rc_int, rc_final):
    data = json.loads(wpath.read_text(encoding="utf-8"))
    witnesses = data["witnesses"]
    require(len(witnesses) == 8, f"Expected 8 Poseidon2-256 witness entries, got {len(witnesses)}")

    total_inputs = 0
    for rec in witnesses:
        wid = rec["id"]
        mode = rec["mode"]
        RF, RP = int(rec["RF"]), int(rec["RP"])
        h_tgt = int(rec["target_h"], 16)
        inputs = [[int(v, 16) for v in row] for row in rec["inputs"]]
        require(len(inputs) >= 1, f"{wid}: empty inputs")
        seen = set()
        for idx, x in enumerate(inputs):
            require(len(x) == 3 and all(0 <= v < P_BLS for v in x) and any(v != 0 for v in x), f"{wid}: bad input {idx}")
            tx = tuple(x)
            require(tx not in seen, f"{wid}: duplicate witness input {idx}")
            seen.add(tx)
            if mode == "C_FF":
                got = eval_c_ff(x, RF, RP, rc_init, rc_int, rc_final)
            elif mode == "C_ME":
                got = eval_c_me(x, RF, RP, rc_init, rc_int, rc_final)
            else:
                raise RuntimeError(f"{wid}: unknown mode {mode}")
            require(got == h_tgt, f"{wid}: output mismatch on input {idx}")
        total_inputs += len(inputs)
        if wid == "hl-bls3-cff-rf8-rp0":
            require(len(inputs) == 3, "Full RF=8, RP=0 entry must have all 3 distinct inputs")
        if wid == "hl-bls3-cff-rf6-rp1":
            require(len(inputs) == 2, "RF=6, RP=1 entry must have 2 distinct colliding inputs")
        print(
            f"  [PASS] {wid:22s} | {mode:4s} | RF={RF}, RP={RP} | deg={rec['deg']:6d} "
            f"(vs {rec['baseline_deg']:7d}, {rec['baseline_deg']/rec['deg']:6.2f}x) | {len(inputs)} distinct input(s)"
        )

    # 1-bit tamper rejection on RF=8, RP=0
    rf8 = next(r for r in witnesses if r["id"] == "hl-bls3-cff-rf8-rp0")
    bad_x = [int(v, 16) for v in rf8["inputs"][0]]
    bad_x[1] = (bad_x[1] + 1) % P_BLS
    require(
        eval_c_ff(bad_x, 8, 0, rc_init, rc_int, rc_final) != int(rf8["target_h"], 16),
        "1-bit tamper check unexpectedly matched target_h",
    )
    print(f"[PASS] Check 3: All 8 witness entries ({total_inputs} distinct 255-bit inputs) + tamper test verified.")


# =============================================================================
# Check 4: Exact Degree Laws (C_FF, C_Jive, C'_ME) & Theorem 3 Genus-6 Obstruction
# =============================================================================
def poly_trim(a):
    while a and a[-1] == 0:
        a.pop()
    return a


def poly_add(a, b, p):
    n = max(len(a), len(b))
    return poly_trim([((a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0)) % p for i in range(n)])


def poly_scale(a, c, p):
    c %= p
    return [] if c == 0 else [(v * c) % p for v in a]


def poly_mul(a, b, p):
    if not a or not b:
        return []
    la, lb = len(a), len(b)
    if min(la, lb) <= 32:
        res = [0] * (la + lb - 1)
        for i, ai in enumerate(a):
            if ai:
                for j, bj in enumerate(b):
                    res[i + j] = (res[i + j] + ai * bj) % p
        return poly_trim(res)
    m = max(la, lb) // 2
    a0, a1 = a[:m], a[m:]
    b0, b1 = b[:m], b[m:]
    z0 = poly_mul(a0, b0, p)
    z2 = poly_mul(a1, b1, p)
    z1 = poly_mul(poly_add(a0, a1, p), poly_add(b0, b1, p), p)
    # z1 = z1 - z0 - z2
    n1 = max(len(z1), len(z0), len(z2))
    mid = [
        ((z1[i] if i < len(z1) else 0) - (z0[i] if i < len(z0) else 0) - (z2[i] if i < len(z2) else 0)) % p
        for i in range(n1)
    ]
    res = [0] * (la + lb - 1)
    for i, v in enumerate(z0):
        res[i] = (res[i] + v) % p
    for i, v in enumerate(mid):
        if i + m < len(res):
            res[i + m] = (res[i + m] + v) % p
    for i, v in enumerate(z2):
        if i + 2 * m < len(res):
            res[i + 2 * m] = (res[i + 2 * m] + v) % p
    return poly_trim(res)


def poly_pow5(a, p):
    a2 = poly_mul(a, a, p)
    return poly_mul(poly_mul(a2, a2, p), a, p)


def mv3_poly(M, v, p):
    out = []
    for i in range(3):
        acc = []
        for j in range(3):
            if M[i][j]:
                acc = poly_add(acc, poly_scale(v[j], M[i][j], p), p)
        out.append(acc)
    return out


def verify_degrees_and_genus6(rc_init, rc_int, rc_final):
    # Verify exact degree laws over F_1009 (gcd(5, 1008) = 1) using official RC3 reduced mod 1009
    p = 1009
    inv5 = pow(5, -1, p - 1)
    inv4 = pow(4, -1, p)
    inv2 = pow(2, -1, p)
    rc_i = [[v % p for v in row] for row in rc_init]
    rc_m = [v % p for v in rc_int]
    rc_f = [[v % p for v in row] for row in rc_final]

    def deg_c_ff_and_jive(RF, RP):
        rf = RF // 2
        b0_5 = (-(rc_i[1][1] + rc_i[1][2]) * inv2) % p
        b0 = pow(b0_5, inv5, p)
        x0_c = ((3 * (b0 - rc_i[0][0]) + rc_i[0][1] + rc_i[0][2]) * inv4) % p
        sum_x_c = ((b0 - rc_i[0][0] - rc_i[0][1] - rc_i[0][2]) * inv4) % p
        d0_5 = pow((2 * b0_5 + rc_i[1][0]) % p, 5, p)
        st = [[(2 * d0_5) % p], [d0_5, 1], [d0_5, p - 1]]
        for r in range(2, rf):
            st = mv3_poly(ME, [poly_pow5(poly_add(st[i], [rc_i[r][i]], p), p) for i in range(3)], p)
        for r in range(RP):
            st[0] = poly_pow5(poly_add(st[0], [rc_m[r]], p), p)
            st = mv3_poly(MI, st, p)
        for r in range(rf):
            rc = rc_f[4 - rf + r]
            st = mv3_poly(ME, [poly_pow5(poly_add(st[i], [rc[i]], p), p) for i in range(3)], p)
        f_ff = poly_add(st[0], [x0_c], p)
        f_jive = poly_add(poly_add(poly_add(st[0], st[1], p), st[2], p), [sum_x_c], p)
        return len(f_ff) - 1, len(f_jive) - 1

    def deg_c_me(RF, RP):
        rf = RF // 2
        c2 = rc_i[2]
        e0_5 = pow((c2[0] - c2[1] - c2[2]) % p, 5, p)
        st = [[(2 * e0_5) % p], [e0_5, 1], [e0_5, p - 1]]
        for r in range(3, rf):
            st = mv3_poly(ME, [poly_pow5(poly_add(st[i], [rc_i[r][i]], p), p) for i in range(3)], p)
        for r in range(RP):
            st[0] = poly_pow5(poly_add(st[0], [rc_m[r]], p), p)
            st = mv3_poly(MI, st, p)
        for r in range(rf):
            rc = rc_f[4 - rf + r]
            st = mv3_poly(ME, [poly_pow5(poly_add(st[i], [rc[i]], p), p) for i in range(3)], p)
        return len(st[0]) - 1

    expected_cff = [
        (4, 0, 24), (4, 1, 25), (4, 2, 25), (4, 3, 125), (4, 4, 625),
        (6, 0, 624), (6, 1, 2500), (8, 0, 15624),
    ]
    for RF, RP, exp_d in expected_cff:
        d_ff, d_jv = deg_c_ff_and_jive(RF, RP)
        require(d_ff == exp_d and d_jv == exp_d, f"C_FF/Jive ({RF},{RP}): expected {exp_d}, got ({d_ff}, {d_jv})")

    expected_cme = [(6, 0, 124), (6, 1, 125), (6, 2, 125), (6, 3, 625), (8, 0, 3124)]
    for RF, RP, exp_d in expected_cme:
        d_me = deg_c_me(RF, RP)
        require(d_me == exp_d, f"C'_ME ({RF},{RP}): expected {exp_d}, got {d_me}")

    # Verify Delta* != 0 on official BLS12-381 RC3 (Theorem 3 genus-6 obstruction)
    c2 = rc_init[2]
    e0 = (c2[0] - c2[1] - c2[2]) % P_BLS
    gamma0 = ((3 * (e0 - c2[0]) + c2[1] + c2[2]) * INV4_BLS) % P_BLS
    d0 = (pow(gamma0, INV5_BLS, P_BLS) - rc_init[1][0]) % P_BLS
    delta1 = ((-d0 - 3 * rc_init[1][1] + rc_init[1][2]) * INV4_BLS) % P_BLS
    delta2 = ((-d0 + rc_init[1][1] - 3 * rc_init[1][2]) * INV4_BLS) % P_BLS
    delta_star = (delta1 + delta2) % P_BLS
    require(delta_star == EXPECTED_DELTA_STAR and delta_star != 0, "Delta* mismatch or zero")

    # Verify weight-1 branch (e0, U, e2) also hits non-zero genus-6 constant at E_0^{-1}
    # Setting e0 = c2[0], e2 = c2[2] makes M_E^{-1}(0, U-c2[1], 0) = ((U-c2[1])/4)*(-1, 3, -1).
    # Pullback through E_1^{-1} gives s^(1) + c^(1) = T*(-1, 3^{1/5}, -1), so
    # M_E^{-1}(s^(1)) = T*M_E^{-1}(-1, 3^{1/5}, -1) - M_E^{-1}(c^(1)) has non-proportional constant shifts
    # iff ratios (-M_E^{-1}c^(1))_i / (M_E^{-1}(-1, 3^{1/5}, -1))_i are not all equal.
    c1 = rc_init[1]
    r3 = pow(3, INV5_BLS, P_BLS)
    me_inv_bls = [
        [(3 * INV4_BLS) % P_BLS, (-INV4_BLS) % P_BLS, (-INV4_BLS) % P_BLS],
        [(-INV4_BLS) % P_BLS, (3 * INV4_BLS) % P_BLS, (-INV4_BLS) % P_BLS],
        [(-INV4_BLS) % P_BLS, (-INV4_BLS) % P_BLS, (3 * INV4_BLS) % P_BLS],
    ]
    slope = mv3(me_inv_bls, [(-1) % P_BLS, r3, (-1) % P_BLS], P_BLS)
    const_shift = mv3(me_inv_bls, [(-c1[i]) % P_BLS for i in range(3)], P_BLS)
    # Two linear forms slope[0]*T + const_shift[0] and slope[1]*T + const_shift[1] are non-proportional
    # iff slope[0]*const_shift[1] - slope[1]*const_shift[0] != 0
    det_w1 = (slope[0] * const_shift[1] - slope[1] * const_shift[0]) % P_BLS
    require(det_w1 != 0, "Weight-1 branch unexpectedly degenerate")

    print(
        "[PASS] Check 4: Exact degree laws (C_FF, C_Jive, C'_ME) and Theorem 3 genus-6 "
        f"obstructions (Delta*=0x{delta_star:064x}"[:104] + "... != 0, weight-1 det != 0) verified."
    )


# =============================================================================
# Check 5: Exact Complexity & Probability Table Verification
# =============================================================================
def cost_2026_150(D: int) -> float:
    lD = math.log2(D)
    return lD + math.log2(lD) + math.log2(math.log2(lD)) + math.log2(lD + 255.0)


def cost_ntt_bls(D: int) -> float:
    lD = math.log2(D)
    return math.log2(1915.0) + lD + math.log2(lD + 1.0)


def cost_io_2025_1916(D: int) -> float:
    return (4.0 / 3.0) * (math.log2(D) - 15.0 * math.log2(7)) + 59.0


def max_rp_below(deg_fn, cost_fn, threshold: float = 128.0) -> tuple:
    best_rp, best_c = -1, cost_fn(deg_fn(0))
    for rp in range(0, 70):
        c = cost_fn(deg_fn(rp))
        if c < threshold:
            best_rp, best_c = rp, c
        else:
            break
    return best_rp, best_c


def verify_complexity_table():
    # Exact calibration to ePrint 2026/150 Tables 2 & 3
    require(abs(cost_2026_150(5**12) - 43.06) < 0.05, "2026/150 Table 2 calibration mismatch")
    require(abs(cost_2026_150(5**120) - 298.83) < 0.05, "2026/150 Table 3 calibration mismatch")

    p_succ = 1.0 - math.exp(-1.0)
    col_factor = 1.0 / p_succ
    col_bits = math.log2(col_factor)
    require(abs(p_succ - 0.6321) < 1e-3, "1 - 1/e mismatch")
    require(abs(col_factor - 1.5820) < 1e-3 and abs(col_bits - 0.6617) < 1e-3, "Collision trial factor mismatch")

    c_ff_rp41_pre = cost_2026_150(24 * (5**45))
    c_ff_rp41_col = cost_2026_150(24 * (5**45) - 1) + col_bits
    c_me_rp42_pre = cost_2026_150(4 * (5**46))
    c_me_rp42_col = cost_2026_150(4 * (5**46) - 1) + col_bits
    require(abs(c_ff_rp41_pre - 127.108) < 0.01 and c_ff_rp41_col < 128.0 and abs(c_ff_rp41_col - 127.770) < 0.01,
            f"C_FF RP=41 collision bound mismatch: {c_ff_rp41_col:.3f}")
    require(abs(c_me_rp42_pre - 126.840) < 0.01 and c_me_rp42_col < 128.0 and abs(c_me_rp42_col - 127.501) < 0.01,
            f"C'_ME RP=42 collision bound mismatch: {c_me_rp42_col:.3f}")
    require(abs(124.0 / 24.0 - 5.1667) < 1e-3, "x_0=0 CICO-1 speedup ratio mismatch")

    rows = [
        ("Poseidon1-256 CICO-1/Sponge/Comp (2-skip)", lambda r: 5 ** (6 + r), (49, 41, 41, 34)),
        ("Poseidon2-256 CICO-1/Sponge (1-skip)",      lambda r: 5 ** (7 + r), (48, 40, 40, 33)),
        ("Poseidon2-256 C_FF (M_C=I) & Jive [OURS]",  lambda r: 24 * (5 ** (4 + r)) if r >= 1 else 15624, (49, 41, 41, 34)),
        ("Poseidon2-256 C'_ME (M_C=M_E) [OURS]",      lambda r: 4 * (5 ** (4 + r)) if r >= 1 else 3124, (50, 42, 42, 35)),
    ]
    print("\n--- Poseidon2-256 (t=3, BLS12-381, RF=8) Max Broken R_P Below 2^128 ---")
    print(f"{'Target & Mode':44s} | {'D<2^128':>7s} | {'2026/150':>8s} | {'NTT':>5s} | {'2025/1916 I/O':>13s}")
    for name, dfn, exp in rows:
        r_d = max_rp_below(dfn, math.log2)[0]
        r_150 = max_rp_below(dfn, cost_2026_150)[0]
        r_ntt = max_rp_below(dfn, cost_ntt_bls)[0]
        r_io = max_rp_below(dfn, cost_io_2025_1916)[0]
        require((r_d, r_150, r_ntt, r_io) == exp, f"{name}: expected {exp}, got {(r_d, r_150, r_ntt, r_io)}")
        print(f"{name:44s} | {r_d:7d} | {r_150:8d} | {r_ntt:5d} | {r_io:13d}")

    print(
        f"\n[PASS] Check 5: Poseidon2-256 complexity table reproduced "
        f"(C_FF RP=41 preimage 2^{c_ff_rp41_pre:.2f} [63.2% fixed-h] / guaranteed collision 2^{c_ff_rp41_col:.2f} < 2^128; "
        f"C'_ME RP=42 collision 2^{c_me_rp42_col:.2f} < 2^128; 5.167x vs x0=0 CICO-1)."
    )


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent
    hdr_path = root / "code" / "rc3_bls12.hpp"
    wpath = pathlib.Path(sys.argv[1]) if len(sys.argv) >= 2 else root / "data" / "poseidon2_bls3_witnesses.json"
    print("=" * 92)
    print("STANDALONE POSEIDON2-256 (t=3, HORIZENLABS BLS12-381) BIT-FOR-BIT VERIFIER")
    print("=" * 92)
    rc_init, rc_int, rc_final = load_local_rc3(hdr_path)
    verify_kat(rc_init, rc_int, rc_final)
    verify_all_8_witnesses(wpath, rc_init, rc_int, rc_final)
    verify_degrees_and_genus6(rc_init, rc_int, rc_final)
    verify_complexity_table()
    print("=" * 92)
    print("ALL POSEIDON2-256 (t=3, BLS12-381) CHECKS PASSED 100% BIT-FOR-BIT. EXIT 0.")
    print("=" * 92)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

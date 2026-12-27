"""
Exact complexity models and SOTA bound tables calibrated to:
  - Bak & Hostettler, ePrint 2026/1905 Eq. (1): delta^{1 - 1/omega} * M(D_I) * log2(D_I)
    with M(n) = n * log2(n) * log2(log2(n))
  - Merz & Rodriguez Garcia, ePrint 2026/306 Theorem 5.1 & Lemma 5.5: D_I^omega
  - Bak et al., ePrint 2025/2040 (CheapLunch): D_I^omega with exact alpha^4 ideal-degree drop

Author: Chucheng Xiang <xcc2020@mail.ustc.edu.cn> (ORCID: 0009-0000-3310-5528)
"""

import math

from .specs_31 import P_KB, P_M31


def log2_M(log2_n: float) -> float:
    """log2(M(n)) where M(n) = n * log2(n) * log2(log2(n)), given log2(n)."""
    ln = max(log2_n, 2.0)
    return log2_n + math.log2(ln) + math.log2(max(math.log2(ln), 1.0))


def log2_villard_1905(rf_rem: int, rp: int, d: int, omega: float) -> float:
    """Exact ePrint 2026/1905 Eq. (1) bivariate Villard cost in log2(field ops)."""
    l_d = math.log2(d)
    l_DI = (2 * rf_rem + rp) * l_d
    l_del = (rf_rem + rp) * l_d
    if l_DI <= 1.0:
        return 0.0
    return (1.0 - 1.0 / omega) * l_del + log2_M(l_DI) + math.log2(l_DI)


def log2_villard_asymptotic(rf_rem: int, rp: int, d: int, omega: float) -> float:
    """Zero-polylog asymptotic Villard cost: delta^{1 - 1/omega} * D_I."""
    l_d = math.log2(d)
    return (2 * rf_rem + rp) * l_d + (1.0 - 1.0 / omega) * (rf_rem + rp) * l_d


def log2_graeffe_1905(rf_rem: int, rp: int, d: int = 7, log2_p: float = 64.0) -> float:
    """Exact ePrint 2026/1905 Guess & Solve / Graeffe cost: M(delta) * log2(p * delta)."""
    l_del = (rf_rem + rp) * math.log2(d)
    return log2_M(l_del) + math.log2(log2_p + l_del)


def log2_gb_cheaplunch(log2_DI: float, omega: float) -> float:
    """ePrint 2026/306 & 2025/2040 Groebner-basis complexity: D_I^omega."""
    return omega * log2_DI


def log2_l55_collision(d: int, out_len: int, rf_rem: int, rp_eff: int, omega: float) -> float:
    """ePrint 2026/306 Lemma 5.5 collision GB bound: (d^{out_len * rf_rem + 2 * rp_eff})^omega."""
    return omega * (out_len * rf_rem + 2 * rp_eff) * math.log2(d)


def rf3_per_lane_solvability_prob(d: int) -> float:
    """
    Exact per-lane F_p solvability probability of x^d + (Delta - x)^d = K_2
    over random round constants:
      - d = 3 (KoalaBear): quadratic in x -> 1/2 (4-lane: (1/2)^4 = 1/16 = 6.25%).
      - d = 5 (Mersenne31): biquadratic in u = x - Delta/2 -> (1/2)*(3/4) = 3/8
        (4-lane: (3/8)^4 = 81/4096 ~= 1.98%).
    """
    if d == 3:
        return 0.5
    if d == 5:
        return 0.375
    raise ValueError(f"Unsupported S-box exponent d={d}")


def log2_l55_collision_s3_rf6(d: int, rp: int, omega: float) -> float:
    """
    Exact ePrint 2026/306 Lemma 5.5 collision GB bound on t = 16, R_F = 6 (out = 8,
    unconstrained C_noFF, official Plonky3 constants) using the partial 3-lane (s = 3)
    E_2 skip (Lemma 3.2 Case 2, ((3, 5), [d]^3 + [(d - 1) * d^2])):
      - rp = 0: (3, [1]^3 + [d]) -> d_I = d^{26}
      - rp = 1: ((3, 1), [1]^3 + [(d - 1) * d]) -> d_I = (d - 1)^2 * d^{26}
      - rp >= 2: ((3, 2), [1]^3 + [(d - 1) * d^2]) -> d_I = (d - 1)^2 * d^{24 + 2*rp}
    """
    ld = math.log2(d)
    if rp == 0:
        return omega * 26.0 * ld
    if rp == 1:
        return omega * (26.0 * ld + 2.0 * math.log2(d - 1))
    return omega * ((24.0 + 2.0 * rp) * ld + 2.0 * math.log2(d - 1))


def log2_l55_collision_sponge_t16(d: int, rf: int, rp: int, omega: float) -> float:
    """
    Exact ePrint 2026/306 Lemmas 5.4 + 5.5 2-permutation sponge collision cost
    for t = 16, c = 8, d_out = 8 (min_{0 <= o <= 8} max(d_I^{(0)}, d_I^{(1)})^omega).
    For o >= 5, Perm 0 has t - CT = 8 <= 4 + o (no Lemma 3.6 skip, r_F0 = 0),
    making max(d_I^{(0)}, d_I^{(1)}) strictly worse than o = 4 (r_F0 = 1, r_F1 = 2).
    """
    ld = math.log2(d)
    rf_half = rf // 2
    best = float("inf")
    for o in range(0, 9):
        nu1 = 8 + o
        s1 = nu1 % 4
        rf1_prime = (nu1 - s1) // 4 - 1
        r_f0 = 1 if o <= 4 else 0
        if o == 0:
            log2_d0 = 0.0
        else:
            exp0 = o * (rf - r_f0) + rp + 2 * (rf1_prime - 1) * rf1_prime + s1 * rf1_prime
            log2_d0 = exp0 * ld

        fl = nu1 // 4
        if fl < rf_half:
            if s1 == 0:
                log2_d1 = (8 * (rf - (fl - 1)) + 2 * rp) * ld
            else:
                log2_d1 = (8 * (rf - fl) + 2 * rp + 2 * (4 - s1)) * ld
        elif fl == rf_half:
            if s1 == 0:
                log2_d1 = (8 * (rf - (rf_half - 1)) + 2 * rp) * ld
            else:
                rem_dims = 4 - s1
                if rp == 0:
                    log2_d1 = (8 * (rf - rf_half) + 2 * rem_dims) * ld
                elif rp == 1:
                    log2_d1 = (8 * (rf - rf_half) + 2 * rem_dims) * ld + 2 * rem_dims * math.log2(d - 1)
                else:
                    log2_d1 = (
                        (8 * (rf - rf_half) + 2 * (rp - 2) + 4 * rem_dims) * ld
                        + 2 * rem_dims * math.log2(d - 1)
                    )
        else:
            log2_d1 = (8 * (rf - rf_half) + 2 * max(0, rp - 2)) * ld

        best = min(best, omega * max(log2_d0, log2_d1))
    return best


def max_rp_below(cost_fn, target_bits: float, rp_max: int = 85):
    """Return (max_rp, cost_at_max_or_rp0) where cost_fn(rp) < target_bits."""
    best_rp = -1
    best_cost = cost_fn(0)
    for rp in range(rp_max + 1):
        c = cost_fn(rp)
        if c < target_bits:
            best_rp = rp
            best_cost = c
        else:
            break
    return best_rp, best_cost


def kb24_rf4_setup_costs(omega: float):
    """
    Exact E_3 setup cost for t = 24 KoalaBear r_F = 4 skip (D_setup <= 3^4 * 9^4 = 3^{12} = 531,441).
    Returns dict with single-tuple, p-tuple (Villard), and p^2-tuple (4vGB) log2 costs.
    """
    l_D = 12 * math.log2(3)
    c_single = omega * l_D
    return {
        "D_setup": 3**12,
        "single_tuple_bits": c_single,
        "villard_p_tuples_bits": 31.0 + c_single,
        "gb4_p2_tuples_bits": 62.0 + c_single,
    }


def compute_poseidon64_sota():
    """Compute complete Poseidon2-64 (t=8, alpha=7) SOTA metrics under Eq. (1) and asymptotic."""
    out = {}
    for w in (2.81, 2.0):
        out[w] = {
            "col_rf8_base": max_rp_below(lambda r: 64.0 + log2_villard_1905(7, r, 7, w), 128.0, 22),
            "col_rf8_ours": max_rp_below(lambda r: 64.0 + log2_villard_1905(6, r, 7, w), 128.0, 22),
            "col_rf6_base": max_rp_below(lambda r: 64.0 + log2_villard_1905(5, r, 7, w), 128.0, 22),
            "col_rf6_ours": max_rp_below(lambda r: 64.0 + log2_villard_1905(4, r, 7, w), 128.0, 22),
            "pre_rf8_base": max_rp_below(lambda r: 128.0 + log2_villard_1905(7, r, 7, w), 256.0, 22),
            "pre_rf8_ours": max_rp_below(lambda r: 128.0 + log2_villard_1905(6, r, 7, w), 256.0, 22),
            "perm1_rf8_ours": log2_villard_1905(
                8, max(0, max_rp_below(lambda r: 64.0 + log2_villard_1905(6, r, 7, w), 128.0, 22)[0]), 7, w
            ),
            "pre_speedup_rp13": 2 ** (log2_villard_1905(7, 13, 7, w) - log2_villard_1905(6, 13, 7, w)),
            "cico4_gb_speedup_bits": 4 * math.log2(7) * w,
        }
    return out


def compute_poseidon31_sota():
    """
    Compute complete Poseidon2-31 SOTA metrics (KB-16, M31-16, KB-24):
      - KB-24 RF=8 uses r_F=4, auto r_P=2 (plus D_setup <= 3^{12} audit)
      - KB-16 & M31-16 RF=6 report official-RC C_noFF s=3 (1/6 and -1/0),
        2-permutation sponge (-1/3 and -1/-1), and generic-RC s=4 (3/9 and -1/3)
        baselines for ePrint 2026/306 Lemma 5.5
      - Clean split between C_noFF 0-preimage (in=0) and true CICO-8 (in=8, r_F=0)
    """
    log2_p_kb = math.log2(P_KB)
    log2_p_m31 = math.log2(P_M31)
    out = {
        "log2_p_kb": log2_p_kb,
        "log2_p_m31": log2_p_m31,
        "rf3_s4_prob_kb": rf3_per_lane_solvability_prob(3) ** 4,
        "rf3_s4_prob_m31": rf3_per_lane_solvability_prob(5) ** 4,
    }
    for w in (2.81, 2.0):
        l3, l5 = math.log2(3), math.log2(5)
        out[w] = {
            # Row 1: KB-16 RF=8 248b Collision (< 2^124), 2^93 * Vil
            "kb16_rf8_col_base": max_rp_below(lambda r: 93.0 + log2_villard_1905(6, r, 3, w), 124.0, 20),
            "kb16_rf8_col_ours": max_rp_below(lambda r: 93.0 + log2_villard_1905(5, r, 3, w), 124.0, 20),
            "kb16_rf8_col_ours_exactp": max_rp_below(
                lambda r: 3 * log2_p_kb + log2_villard_1905(5, r, 3, w), 4 * log2_p_kb, 20
            ),
            "kb16_rf8_col_l55": max_rp_below(lambda r: log2_l55_collision(3, 8, 5, r, w), 124.0, 20),
            "kb16_rf8_col_l55_sponge": max_rp_below(lambda r: log2_l55_collision_sponge_t16(3, 8, r, w), 124.0, 20),
            # Row 2: KB-16 RF=6 248b Collision (< 2^124), 2^93 * Vil
            "kb16_rf6_col_vil_base": max_rp_below(lambda r: 93.0 + log2_villard_1905(4, r, 3, w), 124.0, 20),
            "kb16_rf6_col_vil_ours": max_rp_below(lambda r: 93.0 + log2_villard_1905(3, r, 3, w), 124.0, 20),
            "kb16_rf6_col_l55_official_s3": max_rp_below(
                lambda r: log2_l55_collision_s3_rf6(3, r, w), 124.0, 20
            ),
            "kb16_rf6_col_l55_sponge": max_rp_below(
                lambda r: log2_l55_collision_sponge_t16(3, 6, r, w), 124.0, 20
            ),
            "kb16_rf6_col_l55_generic": max_rp_below(
                lambda r: log2_l55_collision(3, 8, 3, max(0, r - 2), w), 124.0, 20
            ),
            # Row 3: KB-16 RF=6 248b Collision (< 2^124), 2^62 * 4vGB
            "kb16_rf6_col_4gb_base": max_rp_below(lambda r: 62.0 + w * (4 * 4 + r) * l3, 124.0, 20),
            "kb16_rf6_col_4gb_ours": max_rp_below(lambda r: 62.0 + w * (4 * 3 + r) * l3, 124.0, 20),
            # Row 4: M31-16 RF=6 248b Collision (< 2^124), 2^93 * Vil
            "m31_rf6_col_vil_base": max_rp_below(lambda r: 93.0 + log2_villard_1905(4, r, 5, w), 124.0, 14),
            "m31_rf6_col_vil_ours": max_rp_below(lambda r: 93.0 + log2_villard_1905(3, r, 5, w), 124.0, 14),
            "m31_rf6_col_l55_official_s3": max_rp_below(
                lambda r: log2_l55_collision_s3_rf6(5, r, w), 124.0, 14
            ),
            "m31_rf6_col_l55_sponge": max_rp_below(
                lambda r: log2_l55_collision_sponge_t16(5, 6, r, w), 124.0, 14
            ),
            "m31_rf6_col_l55_generic": max_rp_below(
                lambda r: log2_l55_collision(5, 8, 3, max(0, r - 2), w), 124.0, 14
            ),
            # Row 5: KB-24 RF=8 248b Collision (< 2^124), r_F=4, auto r_P=2
            "kb24_rf8_col_vil_base": max_rp_below(
                lambda r: 93.0 + log2_villard_1905(4, max(0, r - 2), 3, w), 124.0, 23
            ),
            "kb24_rf8_col_vil_ours": max_rp_below(
                lambda r: 93.0 + log2_villard_1905(3, max(0, r - 2), 3, w), 124.0, 23
            ),
            "kb24_rf8_col_4gb_base": max_rp_below(lambda r: 62.0 + w * (4 * 4 + max(0, r - 2)) * l3, 124.0, 23),
            "kb24_rf8_col_4gb_ours": max_rp_below(lambda r: 62.0 + w * (4 * 3 + max(0, r - 2)) * l3, 124.0, 23),
            "kb24_rf8_col_l55": max_rp_below(
                lambda r: log2_l55_collision(3, 8, 4, max(0, r - 2), w), 124.0, 23
            ),
            "kb24_rf8_setup": kb24_rf4_setup_costs(w),
            # Row 6a: KB-16 RF=8 C_noFF 0-preimage (in = 0, r_F = 2 for Vil/4vGB; r_F = 1 (1,[1]^8) for 8vGB)
            "kb16_rf8_cnoff_vil_base": max_rp_below(lambda r: 186.0 + log2_villard_1905(6, r, 3, w), 248.0, 30),
            "kb16_rf8_cnoff_vil_ours": max_rp_below(lambda r: 186.0 + log2_villard_1905(5, r, 3, w), 248.0, 30),
            "kb16_rf8_cnoff_4gb_base": max_rp_below(lambda r: 124.0 + w * (4 * 6 + r) * l3, 248.0, 30),
            "kb16_rf8_cnoff_4gb_ours": max_rp_below(lambda r: 124.0 + w * (4 * 5 + r) * l3, 248.0, 30),
            "kb16_rf8_cnoff_8gb_base": max_rp_below(lambda r: w * (8 * 7 + r) * l3, 248.0, 35),
            "kb16_rf8_cnoff_8gb_ours": max_rp_below(lambda r: w * (8 * 7 - 4 + r) * l3, 248.0, 35),
            # Row 6b: KB-16 RF=8 true CICO-8 (in = 8, r_F = 0)
            "kb16_rf8_cico8_vil_base": max_rp_below(lambda r: 186.0 + log2_villard_1905(8, r, 3, w), 248.0, 30),
            "kb16_rf8_cico8_vil_ours": max_rp_below(lambda r: 186.0 + log2_villard_1905(7, r, 3, w), 248.0, 30),
            "kb16_rf8_cico8_4gb_base": max_rp_below(lambda r: 124.0 + w * (4 * 8 + r) * l3, 248.0, 30),
            "kb16_rf8_cico8_4gb_ours": max_rp_below(lambda r: 124.0 + w * (4 * 7 + r) * l3, 248.0, 30),
            "kb16_rf8_cico8_8gb_base": max_rp_below(lambda r: w * (8 * 8 + r) * l3, 248.0, 35),
            "kb16_rf8_cico8_8gb_ours": max_rp_below(lambda r: w * (8 * 8 - 4 + r) * l3, 248.0, 35),
            # Row 7a: M31-16 RF=8 C_noFF 0-preimage (in = 0, r_F = 2 for Vil/4vGB; r_F = 1 for 8vGB)
            "m31_rf8_cnoff_vil_base": max_rp_below(lambda r: 186.0 + log2_villard_1905(6, r, 5, w), 248.0, 20),
            "m31_rf8_cnoff_vil_ours": max_rp_below(lambda r: 186.0 + log2_villard_1905(5, r, 5, w), 248.0, 20),
            "m31_rf8_cnoff_4gb_base": max_rp_below(lambda r: 124.0 + w * (4 * 6 + r) * l5, 248.0, 20),
            "m31_rf8_cnoff_4gb_ours": max_rp_below(lambda r: 124.0 + w * (4 * 5 + r) * l5, 248.0, 20),
            "m31_rf8_cnoff_8gb_base": max_rp_below(lambda r: w * (8 * 7 + r) * l5, 248.0, 20),
            "m31_rf8_cnoff_8gb_ours": max_rp_below(lambda r: w * (8 * 7 - 4 + r) * l5, 248.0, 20),
            # Row 7b: M31-16 RF=8 true CICO-8 (in = 8, r_F = 0)
            "m31_rf8_cico8_vil_base": max_rp_below(lambda r: 186.0 + log2_villard_1905(8, r, 5, w), 248.0, 20),
            "m31_rf8_cico8_vil_ours": max_rp_below(lambda r: 186.0 + log2_villard_1905(7, r, 5, w), 248.0, 20),
            # CheapLunch GB speedups (exact alpha^{4*omega})
            "kb_gb_speedup_bits": 4 * l3 * w,
            "m31_gb_speedup_bits": 4 * l5 * w,
        }
    return out


def compute_pqpok_ci_sota():
    """
    Compute complete Track B PQ-PoK / Fiat-Shamir Correlation Intractability
    SOTA metrics for Plonky3 DuplexChallenger (a_0 = a_1 in F_{p^4}, generic p^4)
    and GL-8 DuplexChallenger<8,4> strict-sponge SumCheck (y_top = 0^4, generic 2^256).
    """
    tgt_kb = 4.0 * math.log2(P_KB)
    tgt_m31 = 4.0 * math.log2(P_M31)
    p2_kb = 2.0 * math.log2(P_KB)
    p2_m31 = 2.0 * math.log2(P_M31)
    l3, l5, l7 = math.log2(3), math.log2(5), math.log2(7)

    specs = [
        ("kb16_strict_sponge", 3, 8, 20, 1, 0, tgt_kb, p2_kb),
        ("kb16_compression", 3, 8, 20, 2, 0, tgt_kb, p2_kb),
        ("m31_16_strict_sponge", 5, 8, 14, 1, 0, tgt_m31, p2_m31),
        ("m31_16_compression", 5, 8, 14, 2, 0, tgt_m31, p2_m31),
        ("kb24_strict_sponge_rf2", 3, 8, 23, 2, 0, tgt_kb, p2_kb),
        ("kb24_strict_sponge_rf3", 3, 8, 23, 3, 0, tgt_kb, p2_kb),
        ("kb24_compression_rf4", 3, 8, 23, 4, 2, tgt_kb, p2_kb),
        ("gl8_strict_sponge_sumcheck", 7, 8, 22, 0, 0, 256.0, 128.0),
    ]

    out = {
        "target_kb_bits": tgt_kb,
        "target_m31_bits": tgt_m31,
        "kb24_rf3_setup_degrees": [3, 3, 3, 3, 9, 9, 9, 9],
        "kb24_rf3_setup_bezout": 3**12,
        "kb24_rf3_setup_fglm_281_bits": 2.81 * 12 * l3,
        "kb24_rf3_full_di2_bits": 2.0 * (4 * 4 + 23) * l3,
        "kb24_rf3_full_di2_n4_bits": 2.0 + 2.0 * (4 * 4 + 23) * l3,
    }
    for key, d, rf, rp_full, rF, rP, tgt, p2 in specs:
        ld = math.log2(d)
        row = {}
        for label, back in (("base", 0), ("ours", 1)):
            rem = rf - rF - back
            row[label] = {
                "rf_rem": rem,
                "vil_281": max_rp_below(lambda r: p2 + log2_villard_1905(rem, max(0, r - rP), d, 2.81), tgt, rp_full),
                "vil_200": max_rp_below(lambda r: p2 + log2_villard_1905(rem, max(0, r - rP), d, 2.0), tgt, rp_full),
                "gb4_281": max_rp_below(lambda r: 2.81 * (4 * rem + max(0, r - rP)) * ld, tgt, rp_full),
                "gb4_237": max_rp_below(lambda r: 2.371339 * (4 * rem + max(0, r - rP)) * ld, tgt, rp_full),
                "gb4_200": max_rp_below(lambda r: 2.0 * (4 * rem + max(0, r - rP)) * ld, tgt, rp_full),
            }
        out[key] = row
    return out


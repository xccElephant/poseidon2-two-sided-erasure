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
      - KB-16 & M31-16 RF=6 report BOTH official Plonky3 RCs (0/6 r_F=3 sols)
        and generic RCs (Lemma 3.2 Case 3 r_F=3, r_P=2)
      - Clean split between C_noFF 0-preimage (in=0) and true CICO-8 (in=8, r_F=0)
    """
    log2_p_kb = math.log2(P_KB)
    log2_p_m31 = math.log2(P_M31)
    out = {"log2_p_kb": log2_p_kb, "log2_p_m31": log2_p_m31}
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
            # Row 2: KB-16 RF=6 248b Collision (< 2^124), 2^93 * Vil
            "kb16_rf6_col_vil_base": max_rp_below(lambda r: 93.0 + log2_villard_1905(4, r, 3, w), 124.0, 20),
            "kb16_rf6_col_vil_ours": max_rp_below(lambda r: 93.0 + log2_villard_1905(3, r, 3, w), 124.0, 20),
            "kb16_rf6_col_l55_generic": max_rp_below(
                lambda r: log2_l55_collision(3, 8, 3, max(0, r - 2), w), 124.0, 20
            ),
            # Row 3: KB-16 RF=6 248b Collision (< 2^124), 2^62 * 4vGB
            "kb16_rf6_col_4gb_base": max_rp_below(lambda r: 62.0 + w * (4 * 4 + r) * l3, 124.0, 20),
            "kb16_rf6_col_4gb_ours": max_rp_below(lambda r: 62.0 + w * (4 * 3 + r) * l3, 124.0, 20),
            # Row 4: M31-16 RF=6 248b Collision (< 2^124), 2^93 * Vil
            "m31_rf6_col_vil_base": max_rp_below(lambda r: 93.0 + log2_villard_1905(4, r, 5, w), 124.0, 14),
            "m31_rf6_col_vil_ours": max_rp_below(lambda r: 93.0 + log2_villard_1905(3, r, 5, w), 124.0, 14),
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

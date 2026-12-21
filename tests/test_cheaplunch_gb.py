"""Tests for CheapLunch (ePrint 2025/2040) Groebner-basis algebraic regularity and alpha^4 ideal-degree drop."""

import random

from poseidon2_erasure.cheaplunch import (
    verify_cheaplunch_yrp_leading_coeffs,
    verify_cnoff_8v_e0_inversion_skip,
    verify_t8_cico4_qtop_regularity,
    verify_t16_cico8_qtop_regularity_kb,
    verify_t16_cico8_zeta1_branch,
)
from poseidon2_erasure.linalg import exact_deg_univar
from poseidon2_erasure.specs_31 import P_KB, P_M31, make_plonky3_31
from poseidon2_erasure.specs_64 import LAMBDA_GOLD, P_GOLD, Poseidon2Goldilocks8


def test_cheaplunch_v_qtop_equals_zero_over_fbar():
    # t = 8 Goldilocks CICO-4 RF = 2, RP = 0
    sc_gl = verify_t8_cico4_qtop_regularity()
    assert sc_gl == 9259400833873739906 and sc_gl != 0

    # t = 16 KoalaBear & M31 CICO-8 RF = 2, RP = 0 (zeta=1 branch)
    assert verify_t16_cico8_zeta1_branch(P_KB, 3) == 3687123
    assert verify_t16_cico8_zeta1_branch(P_M31, 5) == 312302812

    # Exhaustive check of ALL 2^4 * 3^4 = 1,296 root-of-unity branches over F_{p^2} on KB-16
    total_branches, singular_cnt = verify_t16_cico8_qtop_regularity_kb()
    assert total_branches == 1296
    assert singular_cnt == 0


def test_cheaplunch_yrp_leading_coefficients_rf_geq_4():
    res = verify_cheaplunch_yrp_leading_coeffs()
    for name in ("KB-16", "M31-16", "KB-24"):
        # Realistic RF >= 4 have strictly nonzero leading y_{RP} coefficients in all 4 lanes
        for rf in (4, 6, 8):
            diff01, all_nz = res[(name, rf)]
            assert all_nz, f"Zero leading y_RP coeff on {name} RF={rf}: {diff01}"
        # Toy RF=2 cancels lanes 1,2,3 (dropping degree even further)
        diff_rf2, all_nz_rf2 = res[(name, 2)]
        assert not all_nz_rf2 and diff_rf2[0] != 0 and diff_rf2[1:] == [0, 0, 0]


def test_small_round_gb_alpha4_degree_drop_and_cnoff_8v_skip():
    """
    Verify on small-round instances that all 4 erased equations drop in individual degree by alpha
    (so weighted Bezout product D_I drops by exactly alpha^4), and verify the (1, [1]^8) E_0 inversion
    skip for C_noFF 0-preimage (in = 0).
    """
    rng = random.Random(20252040)

    # 1. t = 8 Goldilocks CICO-4 (RF=2, RP=0): each of 4 output equations drops from deg 49 to deg 7 -> 7^4 drop
    perm8 = Poseidon2Goldilocks8(RF=2, RP=0, variant="p3")
    x0 = [rng.randrange(P_GOLD) for _ in range(4)]
    xd = [rng.randrange(P_GOLD) for _ in range(4)]
    for lane in range(4):
        deg_raw = exact_deg_univar(
            lambda t: perm8.permute([(x0[j] + t * xd[j]) % P_GOLD for j in range(4)] + [0, 0, 0, 0])[4 + lane],
            55,
            P_GOLD,
        )
        deg_erased = exact_deg_univar(
            lambda t: (lambda u: (u[lane] - LAMBDA_GOLD * u[4 + lane]) % P_GOLD)(
                perm8.state_before_last_sbox([(x0[j] + t * xd[j]) % P_GOLD for j in range(4)] + [0, 0, 0, 0])
            ),
            12,
            P_GOLD,
        )
        assert deg_raw == 49 and deg_erased == 7

    # 2. t = 16 KoalaBear CICO-8 (RF=2, RP=0): 4 block-diff equations drop from deg 9 to deg 3 (3^4 drop),
    #    4 remaining equations stay at deg 9 -> D_I drops from 3^{16} to 3^{12}
    perm16 = make_plonky3_31("kb", 16, RF=2, RP=0)
    z0 = [rng.randrange(P_KB) for _ in range(8)]
    zd = [rng.randrange(P_KB) for _ in range(8)]
    for lane in range(4):
        deg_raw = exact_deg_univar(
            lambda t: perm16.permute([(z0[j] + t * zd[j]) % P_KB for j in range(8)] + [0] * 8)[lane],
            12,
            P_KB,
        )
        deg_erased = exact_deg_univar(
            lambda t: (lambda u: (u[lane] - u[4 + lane]) % P_KB)(
                perm16.permute_with_trace([(z0[j] + t * zd[j]) % P_KB for j in range(8)] + [0] * 8)[1]
            ),
            6,
            P_KB,
        )
        assert deg_raw == 9 and deg_erased == 3

    # 3. C_noFF 0-preimage (in=0) 8vGB (1, [1]^8) E_0 inversion skip
    perm16_full = make_plonky3_31("kb", 16, RF=8, RP=0)
    W8 = [rng.randrange(P_KB) for _ in range(8)]
    C8 = [rng.randrange(P_KB) for _ in range(8)]
    x_inv, s_after_e0 = verify_cnoff_8v_e0_inversion_skip(perm16_full, W8, C8)
    assert len(x_inv) == 16 and len(s_after_e0) == 16

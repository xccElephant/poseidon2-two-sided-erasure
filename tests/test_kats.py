"""Bit-for-bit KAT tests for pure Poseidon2-64 (HorizenLabs & Plonky3) and Poseidon2-31 (Plonky3)."""

import random

from poseidon2_erasure.linalg import inv_mod, mat_vec
from poseidon2_erasure.specs_31 import (
    P_KB,
    P_M31,
    build_ME,
    mds_light_permutation,
    verify_official_31_kats,
)
from poseidon2_erasure.specs_64 import (
    HL_M4,
    P3_DIAG8_M_1,
    P3_M4,
    P_GOLD,
    external_linear_t4k,
    verify_official_64_kats,
)


def test_poseidon2_64_official_kats():
    p3_out, hl12_out, hl8_out = verify_official_64_kats()
    assert len(p3_out) == 8
    assert len(hl12_out) == 12
    assert len(hl8_out) == 8

    # Verify Plonky3 diagonal matches [-2, 1, 2, 1/2, 3, -1/2, -3, -4] mod P_GOLD
    inv2 = inv_mod(2, P_GOLD)
    assert P3_DIAG8_M_1 == [(-2) % P_GOLD, 1, 2, inv2, 3, (-inv2) % P_GOLD, (-3) % P_GOLD, (-4) % P_GOLD]

    # Verify Rust-transcribed external_linear_t4k == (I_2 + J_2) (x) M_4
    rng = random.Random(2026)
    for variant, M4 in [("hl", HL_M4), ("p3", P3_M4)]:
        ME = build_ME(8, P_GOLD, M4)
        for _ in range(10):
            v = [rng.randrange(P_GOLD) for _ in range(8)]
            assert external_linear_t4k(v, variant, P_GOLD) == mat_vec(ME, v, P_GOLD)


def test_poseidon2_31_official_kats():
    got_kb16, got_m31_16, got_kb24 = verify_official_31_kats()
    assert len(got_kb16) == 16
    assert len(got_m31_16) == 16
    assert len(got_kb24) == 24

    # Verify mds_light_permutation == (I_k + J_k) (x) M_4 identically (zero scaling)
    rng = random.Random(42)
    for p, t in [(P_KB, 16), (P_M31, 16), (P_KB, 24)]:
        ME = build_ME(t, p, P3_M4)
        for _ in range(10):
            v = [rng.randrange(p) for _ in range(t)]
            assert mds_light_permutation(v, p, P3_M4) == mat_vec(ME, v, p)

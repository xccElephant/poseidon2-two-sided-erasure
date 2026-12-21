#!/usr/bin/env python3
"""
Pure-specification Goldilocks Poseidon2 reference implementations for:
  1. HorizenLabs poseidon2 (ePrint 2023/323, poseidon2_instance_goldilocks.rs):
       - External 4x4 MDS: HLMDSMat4 = [[5,7,1,3],[4,6,1,1],[1,3,5,7],[1,1,4,6]]
       - Internal M_I = 11^T + diag(MAT_DIAG8_M_1)
       - Feed-forward compression: C(x) = Tr_4(P(x) + x)
  2. Plonky3 p3-goldilocks (goldilocks/src/poseidon2.rs, poseidon2/src/external.rs):
       - External 4x4 MDS: MDSMat4 = [[2,3,1,1],[1,2,3,1],[1,1,2,3],[3,1,1,2]]
       - Internal M_I = 11^T + diag(-2, 1, 2, 1/2, 3, -1/2, -3, -4)
       - Non-feed-forward TruncatedPermutation: Tr_4(P(x))
       - PaddingFreeSponge / Pad10Sponge: rate = state[0..4], capacity = state[4..8]
  3. Width-2 Poseidon2 (t = 2, M_E = [[2, 1], [1, 2]], M_I = [[2, 1], [1, 3]]).

Both HorizenLabs and Plonky3 use identical Grain LFSR round constants for
Goldilocks t = 8 (field_type=1, alpha=7, n=64, t=8, R_F=8, R_P=22).

Author: Chucheng Xiang <xcc2020@mail.ustc.edu.cn> (ORCID: 0009-0000-3310-5528)
"""

import math

P_GOLD = (1 << 64) - (1 << 32) + 1  # 0xFFFFFFFF00000001
ALPHA_GOLD = 7
ALPHA_INV_GOLD = pow(ALPHA_GOLD, -1, P_GOLD - 1)
LAMBDA_GOLD = pow((-2) % P_GOLD, ALPHA_INV_GOLD, P_GOLD)

# ============================================================================
# Official 4x4 MDS matrices
# ============================================================================
HL_M4 = [
    [5, 7, 1, 3],
    [4, 6, 1, 1],
    [1, 3, 5, 7],
    [1, 1, 4, 6],
]

P3_M4 = [
    [2, 3, 1, 1],
    [1, 2, 3, 1],
    [1, 1, 2, 3],
    [3, 1, 1, 2],
]

# ============================================================================
# Official internal diagonals M_I - 11^T for Goldilocks t = 8
# ============================================================================
# From HorizenLabs/poseidon2/plain_implementations/src/poseidon2/poseidon2_instance_goldilocks.rs
HL_DIAG8_M_1 = [
    0xa98811a1fed4e3a5,
    0x1cc48b54f377e2a0,
    0xe40cd4f6c5609a26,
    0x11de79ebca97a4a3,
    0x9177c73d8b7e929c,
    0x2a6fe8085797e791,
    0x3de6e93329f8d5ad,
    0x3f7af9125da962fe,
]

# From Plonky3/Plonky3/goldilocks/src/poseidon2.rs: [-2, 1, 2, 1/2, 3, -1/2, -3, -4] mod P_GOLD
P3_DIAG8_M_1 = [
    0xfffffffeffffffff,
    0x0000000000000001,
    0x0000000000000002,
    0x7fffffff80000001,
    0x0000000000000003,
    0x7fffffff80000000,
    0xfffffffefffffffe,
    0xfffffffefffffffd,
]

# ============================================================================
# Official Grain LFSR round constants for Goldilocks t = 8 (R_F = 8, R_P = 22)
# Identical bit-for-bit in HorizenLabs RC8 and Plonky3 GOLDILOCKS_POSEIDON2_RC_8_*
# ============================================================================
OFFICIAL_RC8_EXT_INIT = [
    [
        0xdd5743e7f2a5a5d9, 0xcb3a864e58ada44b, 0xffa2449ed32f8cdc, 0x42025f65d6bd13ee,
        0x7889175e25506323, 0x34b98bb03d24b737, 0xbdcc535ecc4faa2a, 0x5b20ad869fc0d033,
    ],
    [
        0xf1dda5b9259dfcb4, 0x27515210be112d59, 0x4227d1718c766c3f, 0x26d333161a5bd794,
        0x49b938957bf4b026, 0x4a56b5938b213669, 0x1120426b48c8353d, 0x6b323c3f10a56cad,
    ],
    [
        0xce57d6245ddca6b2, 0xb1fc8d402bba1eb1, 0xb5c5096ca959bd04, 0x6db55cd306d31f7f,
        0xc49d293a81cb9641, 0x1ce55a4fe979719f, 0xa92e60a9d178a4d1, 0x002cc64973bcfd8c,
    ],
    [
        0xcea721cce82fb11b, 0xe5b55eb8098ece81, 0x4e30525c6f1ddd66, 0x43c6702827070987,
        0xaca68430a7b5762a, 0x3674238634df9c93, 0x88cee1c825e33433, 0xde99ae8d74b57176,
    ],
]

OFFICIAL_RC8_INTERNAL = [
    0x488897d85ff51f56, 0x1140737ccb162218, 0xa7eeb9215866ed35, 0x9bd2976fee49fcc9,
    0xc0c8f0de580a3fcc, 0x4fb2dae6ee8fc793, 0x343a89f35f37395b, 0x223b525a77ca72c8,
    0x56ccb62574aaa918, 0xc4d507d8027af9ed, 0xa080673cf0b7e95c, 0xf0184884eb70dcf8,
    0x044f10b0cb3d5c69, 0xe9e3f7993938f186, 0x1b761c80e772f459, 0x606cec607a1b5fac,
    0x14a0c2e1d45f03cd, 0x4eace8855398574f, 0xf905ca7103eff3e6, 0xf8c8f8d20862c059,
    0xb524fe8bdd678e5a, 0xfbb7865901a1ec41,
]

OFFICIAL_RC8_EXT_FINAL = [
    [
        0x014ef1197d341346, 0x9725e20825d07394, 0xfdb25aef2c5bae3b, 0xbe5402dc598c971e,
        0x93a5711f04cdca3d, 0xc45a9a5b2f8fb97b, 0xfe8946a924933545, 0x2af997a27369091c,
    ],
    [
        0xaa62c88e0b294011, 0x058eb9d810ce9f74, 0xb3cb23eced349ae4, 0xa3648177a77b4a84,
        0x43153d905992d95d, 0xf4e2a97cda44aa4b, 0x5baa2702b908682f, 0x082923bdf4f750d1,
    ],
    [
        0x98ae09a325893803, 0xf8a6475077968838, 0xceb0735bf00b2c5f, 0x0a1a5d953888e072,
        0x2fcb190489f94475, 0xb5be06270dec69fc, 0x739cb934b09acf8b, 0x537750b75ec7f25b,
    ],
    [
        0xe9dd318bae1f3961, 0xf7462137299efe1a, 0xb1f6b8eee9adb940, 0xbdebcc8a809dfe6b,
        0x40fc1f791b178113, 0x3ac1c3362d014864, 0x9a016184bdb8aeba, 0x95f2394459fbc25e,
    ],
]

# ============================================================================
# Official KAT vectors from Plonky3 (t = 8) and HorizenLabs (t = 12)
# ============================================================================
# Plonky3 goldilocks/src/poseidon2.rs :: test_default_goldilocks_poseidon2_width_8
PLONKY3_KAT_T8_INPUT = [0, 1, 2, 3, 4, 5, 6, 7]
PLONKY3_KAT_T8_EXPECTED = [
    0x020cf04a1b214d14, 0x84e14aaaeacaed25, 0x1ae0f640e81c7457, 0xa4d204cbaeb0d8a5,
    0x0cf637b627b3a7ff, 0x788d304d948b486b, 0x7327133ea1949af4, 0xf415abb924da395b,
]

# HorizenLabs poseidon2.rs :: poseidon2_tests_goldilocks::kats (t = 12)
HL_DIAG12_M_1 = [
    0xc3b6c08e23ba9300, 0xd84b5de94a324fb6, 0x0d0c371c5b35b84f, 0x7964f570e7188037,
    0x5daf18bbd996604b, 0x6743bc47b9595257, 0x5528b9362c59bb70, 0xac45e25b7127b68b,
    0xa2077d7dfbb606b5, 0xf3faac6faee378ae, 0x0c6388b51545e883, 0xd27dbb6944917b60,
]
HL_RC12_INIT = [
    [0x13dcf33aba214f46, 0x30b3b654a1da6d83, 0x1fc634ada6159b56, 0x937459964dc03466,
     0xedd2ef2ca7949924, 0xede9affde0e22f68, 0x8515b9d6bac9282d, 0x6b5c07b4e9e900d8,
     0x1ec66368838c8a08, 0x9042367d80d1fbab, 0x400283564a3c3799, 0x4a00be0466bca75e],
    [0x7913beee58e3817f, 0xf545e88532237d90, 0x22f8cb8736042005, 0x6f04990e247a2623,
     0xfe22e87ba37c38cd, 0xd20e32c85ffe2815, 0x117227674048fe73, 0x4e9fb7ea98a6b145,
     0xe0866c232b8af08b, 0x00bbc77916884964, 0x7031c0fb990d7116, 0x240a9e87cf35108f],
    [0x2e6363a5a12244b3, 0x5e1c3787d1b5011c, 0x4132660e2a196e8b, 0x3a013b648d3d4327,
     0xf79839f49888ea43, 0xfe85658ebafe1439, 0xb6889825a14240bd, 0x578453605541382b,
     0x4508cda8f6b63ce9, 0x9c3ef35848684c91, 0x0812bde23c87178c, 0xfe49638f7f722c14],
    [0x8e3f688ce885cbf5, 0xb8e110acf746a87d, 0xb4b2e8973a6dabef, 0x9e714c5da3d462ec,
     0x6438f9033d3d0c15, 0x24312f7cf1a27199, 0x23f843bb47acbf71, 0x9183f11a34be9f01,
     0x839062fbb9d45dbf, 0x24b56e7e6c2e43fa, 0xe1683da61c962a72, 0xa95c63971a19bfa7],
]
HL_RC12_INT = [
    0x4adf842aa75d4316, 0xf8fbb871aa4ab4eb, 0x68e85b6eb2dd6aeb, 0x07a0b06b2d270380,
    0xd94e0228bd282de4, 0x8bdd91d3250c5278, 0x209c68b88bba778f, 0xb5e18cdab77f3877,
    0xb296a3e808da93fa, 0x8370ecbda11a327e, 0x3f9075283775dad8, 0xb78095bb23c6aa84,
    0x3f36b9fe72ad4e5f, 0x69bc96780b10b553, 0x3f1d341f2eb7b881, 0x4e939e9815838818,
    0xda366b3ae2a31604, 0xbc89db1e7287d509, 0x6102f411f9ef5659, 0x58725c5e7ac1f0ab,
    0x0df5856c798883e7, 0xf7bb62a8da4c961b,
]
HL_RC12_FIN = [
    [0xc68be7c94882a24d, 0xaf996d5d5cdaedd9, 0x9717f025e7daf6a5, 0x6436679e6e7216f4,
     0x8a223d99047af267, 0xbb512e35a133ba9a, 0xfbbf44097671aa03, 0xf04058ebf6811e61,
     0x5cca84703fac7ffb, 0x9b55c7945de6469f, 0x8e05bf09808e934f, 0x2ea900de876307d7],
    [0x7748fff2b38dfb89, 0x6b99a676dd3b5d81, 0xac4bb7c627cf7c13, 0xadb6ebe5e9e2f5ba,
     0x2d33378cafa24ae3, 0x1e5b73807543f8c2, 0x09208814bfebb10f, 0x782e64b6bb5b93dd,
     0xadd5a48eac90b50f, 0xadd4c54c736ea4b1, 0xd58dbb86ed817fd8, 0x6d5ed1a533f34ddd],
    [0x28686aa3e36b7cb9, 0x591abd3476689f36, 0x047d766678f13875, 0xa2a11112625f5b49,
     0x21fd10a3f8304958, 0xf9b40711443b0280, 0xd2697eb8b2bde88e, 0x3493790b51731b3f,
     0x11caf9dd73764023, 0x7acfb8f72878164e, 0x744ec4db23cefc26, 0x1e00e58f422c6340],
    [0x21dd28d906a62dda, 0xf32a46ab5f465b5f, 0xbfce13201f3f7e6b, 0xf30d2e7adb5304e2,
     0xecdf4ee4abad48e9, 0xf94e82182d395019, 0x4ee52e3744d887c5, 0xa1341c7cac0083b2,
     0x2302fb26c30c834a, 0xaea3c587273bf7d3, 0xf798e24961823ec7, 0x962deba3e9a2cd94],
]
HL_KAT_T12_INPUT = list(range(12))
HL_KAT_T12_EXPECTED = [
    0x01eaef96bdf1c0c1, 0x1f0d2cc525b2540c, 0x6282c1dfe1e0358d, 0xe780d721f698e1e6,
    0x280c0b6f753d833b, 0x1b942dd5023156ab, 0x43f0df3fcccb8398, 0xe8e8190585489025,
    0x56bdbf72f77ada22, 0x7911c32bf9dcd705, 0xec467926508fbe67, 0x6a50450ddf85a6ed,
]


# ============================================================================
# Modular linear algebra utilities
# ============================================================================
def inv_mod(a, p):
    return pow(a % p, -1, p)


def mv(M, v, p):
    return [sum(M[i][j] * v[j] for j in range(len(v))) % p for i in range(len(M))]


def mm(A, B, p):
    n, m, k = len(A), len(B[0]), len(B)
    return [[sum(A[i][r] * B[r][j] for r in range(k)) % p for j in range(m)] for i in range(n)]


def minv(M, p):
    n = len(M)
    A = [[M[i][j] % p for j in range(n)] + [1 if i == j else 0 for j in range(n)] for i in range(n)]
    for c in range(n):
        piv = next((r for r in range(c, n) if A[r][c] != 0), None)
        if piv is None:
            raise ValueError("Matrix is singular")
        A[c], A[piv] = A[piv], A[c]
        iv = inv_mod(A[c][c], p)
        A[c] = [(x * iv) % p for x in A[c]]
        for r in range(n):
            if r != c and A[r][c]:
                f = A[r][c]
                A[r] = [(A[r][j] - f * A[c][j]) % p for j in range(2 * n)]
    return [row[n:] for row in A]


# ============================================================================
# Faithful Rust-transcribed linear layers
# ============================================================================
def apply_hl_mat4(chunk, p):
    """Exact transcription of HorizenLabs matmul_m4."""
    x0, x1, x2, x3 = [v % p for v in chunk]
    t0 = (x0 + x1) % p
    t1 = (x2 + x3) % p
    t2 = (2 * x1 + t1) % p
    t3 = (2 * x3 + t0) % p
    t4 = (4 * t1 + t3) % p
    t5 = (4 * t0 + t2) % p
    t6 = (t3 + t5) % p
    t7 = (t2 + t4) % p
    return [t6, t5, t7, t4]


def apply_p3_mat4(chunk, p):
    """Exact transcription of Plonky3 MDSMat4 apply_mat4."""
    x0, x1, x2, x3 = [v % p for v in chunk]
    t01 = (x0 + x1) % p
    t23 = (x2 + x3) % p
    t0123 = (t01 + t23) % p
    t01123 = (t0123 + x1) % p
    t01233 = (t0123 + x3) % p
    y3 = (t01233 + 2 * x0) % p
    y1 = (t01123 + 2 * x2) % p
    y0 = (t01123 + t01) % p
    y2 = (t01233 + t23) % p
    return [y0, y1, y2, y3]


def external_linear_t4k(state, variant, p):
    """External linear layer M_E = circ(2 M_4, M_4, ..., M_4) for t in {8, 12, ...}."""
    fn4 = apply_hl_mat4 if variant == "hl" else apply_p3_mat4
    t = len(state)
    t4 = t // 4
    out = []
    for j in range(t4):
        out.extend(fn4(state[4 * j: 4 * (j + 1)], p))
    sums = [sum(out[4 * j + l] for j in range(t4)) % p for l in range(4)]
    return [(out[i] + sums[i % 4]) % p for i in range(t)]


def internal_linear(state, diag_m_1, p):
    """Internal linear layer M_I = 11^T + diag(diag_m_1)."""
    s = sum(state) % p
    return [(s + diag_m_1[i] * state[i]) % p for i in range(len(state))]


def official_rc8_slice(RF, RP, final_align="end"):
    """
    Slice official Grain LFSR round constants for reduced-round (RF, RP) Poseidon2-64 (t = 8).
    - final_align == 'end' (default): takes the first Rf initial external rounds,
      the first RP internal rounds, and the last Rf final external rounds
      (preserving both official E_0 and official E_{R_F - 1}).
    - final_align == 'start': takes OFFICIAL_RC8_EXT_FINAL[:Rf].
    """
    assert RF % 2 == 0 and 2 <= RF <= 8 and 0 <= RP <= 22
    Rf = RF // 2
    rc_init = [row[:] for row in OFFICIAL_RC8_EXT_INIT[:Rf]]
    if final_align == "end":
        rc_fin = [row[:] for row in OFFICIAL_RC8_EXT_FINAL[4 - Rf:]]
    else:
        rc_fin = [row[:] for row in OFFICIAL_RC8_EXT_FINAL[:Rf]]
    rc_int = OFFICIAL_RC8_INTERNAL[:RP]
    return rc_init + rc_fin, rc_int


class Poseidon2Goldilocks8:
    """
    Pure-specification Poseidon2 (t = 8, alpha = 7) supporting:
      - variant='hl': pure HorizenLabs (HLMDSMat4 + HL_DIAG8_M_1)
      - variant='p3': pure Plonky3 (MDSMat4 + P3_DIAG8_M_1)
    Defaults to official Grain LFSR round constants when p == P_GOLD.
    """
    def __init__(self, RF=8, RP=22, variant="hl", p=P_GOLD,
                 rc_ext=None, rc_int=None, diag_m_1=None, final_align="end"):
        assert variant in ("hl", "p3")
        assert RF % 2 == 0 and RF >= 2
        assert math.gcd(7, p - 1) == 1
        self.p = p
        self.RF = RF
        self.Rf = RF // 2
        self.RP = RP
        self.variant = variant
        self.M4 = HL_M4 if variant == "hl" else P3_M4
        self.M4_inv = minv(self.M4, p)
        self.alpha_inv = pow(7, -1, p - 1)
        self.lam = pow((-2) % p, self.alpha_inv, p)

        if diag_m_1 is not None:
            self.diag = [d % p for d in diag_m_1]
        elif p == P_GOLD:
            self.diag = HL_DIAG8_M_1[:] if variant == "hl" else P3_DIAG8_M_1[:]
        else:
            inv2 = inv_mod(2, p)
            if variant == "hl":
                self.diag = [d % p for d in HL_DIAG8_M_1]
            else:
                self.diag = [(-2) % p, 1, 2, inv2, 3, (-inv2) % p, (-3) % p, (-4) % p]

        if rc_ext is None or rc_int is None:
            rc_e_def, rc_i_def = official_rc8_slice(RF, RP, final_align=final_align)
            self.rc_ext = [[v % p for v in row] for row in (rc_ext if rc_ext is not None else rc_e_def)]
            self.rc_int = [v % p for v in (rc_int if rc_int is not None else rc_i_def)]
        else:
            self.rc_ext = [[v % p for v in row] for row in rc_ext]
            self.rc_int = [v % p for v in rc_int]

    def permute(self, x):
        p = self.p
        s = external_linear_t4k([v % p for v in x], self.variant, p)
        for r in range(self.Rf):
            s = [pow((s[i] + self.rc_ext[r][i]) % p, 7, p) for i in range(8)]
            s = external_linear_t4k(s, self.variant, p)
        for r in range(self.RP):
            s[0] = pow((s[0] + self.rc_int[r]) % p, 7, p)
            s = internal_linear(s, self.diag, p)
        for r in range(self.Rf, self.RF):
            s = [pow((s[i] + self.rc_ext[r][i]) % p, 7, p) for i in range(8)]
            s = external_linear_t4k(s, self.variant, p)
        return s

    def state_before_last_sbox(self, x):
        """Return u = state + rc_ext[RF - 1] immediately before the final S-box layer."""
        p = self.p
        s = external_linear_t4k([v % p for v in x], self.variant, p)
        for r in range(self.Rf):
            s = [pow((s[i] + self.rc_ext[r][i]) % p, 7, p) for i in range(8)]
            s = external_linear_t4k(s, self.variant, p)
        for r in range(self.RP):
            s[0] = pow((s[0] + self.rc_int[r]) % p, 7, p)
            s = internal_linear(s, self.diag, p)
        for r in range(self.Rf, self.RF - 1):
            s = [pow((s[i] + self.rc_ext[r][i]) % p, 7, p) for i in range(8)]
            s = external_linear_t4k(s, self.variant, p)
        return [(s[i] + self.rc_ext[self.RF - 1][i]) % p for i in range(8)]

    def compress_ff(self, x):
        """Official Poseidon2 feed-forward compression: C(x) = Tr_4(P(x) + x)."""
        y = self.permute(x)
        return [(y[i] + x[i]) % self.p for i in range(4)]

    def compress_no_ff(self, x):
        """Plonky3 TruncatedPermutation (no feed-forward): Tr_4(P(x))."""
        return self.permute(x)[:4]

    def sponge_1blk(self, m, iv=None):
        """1-block sponge: rate = state[0..4], capacity = state[4..8], output = state[0..4]."""
        cap = [0, 0, 0, 0] if iv is None else list(iv)
        return self.permute(list(m) + cap)[:4]

    def sponge_2blk(self, m1, m2, iv=None):
        """2-block overwrite sponge (Plonky3 PaddingFreeSponge): rate = state[0..4]."""
        cap = [0, 0, 0, 0] if iv is None else list(iv)
        st1 = self.permute(list(m1) + cap)
        return self.permute(list(m2) + st1[4:])[:4]


class Poseidon2Width2:
    """
    Official Poseidon2 permutation for t = 2:
      M_E = [[2, 1], [1, 2]], M_I = [[2, 1], [1, 3]].
    """
    def __init__(self, p, alpha, RF, RP, rc_ext, rc_int):
        assert RF % 2 == 0 and math.gcd(alpha, p - 1) == 1
        self.p = p
        self.alpha = alpha
        self.RF = RF
        self.Rf = RF // 2
        self.RP = RP
        self.rc_ext = rc_ext
        self.rc_int = rc_int
        self.lam = pow((-2) % p, pow(alpha, -1, p - 1), p)

    def _me(self, s):
        p = self.p
        return [(2 * s[0] + s[1]) % p, (s[0] + 2 * s[1]) % p]

    def _mi(self, s):
        p = self.p
        return [(2 * s[0] + s[1]) % p, (s[0] + 3 * s[1]) % p]

    def permute(self, x):
        p, a = self.p, self.alpha
        s = self._me([x[0] % p, x[1] % p])
        for r in range(self.Rf):
            s = [pow((s[0] + self.rc_ext[r][0]) % p, a, p),
                 pow((s[1] + self.rc_ext[r][1]) % p, a, p)]
            s = self._me(s)
        for r in range(self.RP):
            s[0] = pow((s[0] + self.rc_int[r]) % p, a, p)
            s = self._mi(s)
        for r in range(self.Rf, self.RF):
            s = [pow((s[0] + self.rc_ext[r][0]) % p, a, p),
                 pow((s[1] + self.rc_ext[r][1]) % p, a, p)]
            s = self._me(s)
        return s

    def state_before_last_sbox(self, x):
        p, a = self.p, self.alpha
        s = self._me([x[0] % p, x[1] % p])
        for r in range(self.Rf):
            s = [pow((s[0] + self.rc_ext[r][0]) % p, a, p),
                 pow((s[1] + self.rc_ext[r][1]) % p, a, p)]
            s = self._me(s)
        for r in range(self.RP):
            s[0] = pow((s[0] + self.rc_int[r]) % p, a, p)
            s = self._mi(s)
        for r in range(self.Rf, self.RF - 1):
            s = [pow((s[0] + self.rc_ext[r][0]) % p, a, p),
                 pow((s[1] + self.rc_ext[r][1]) % p, a, p)]
            s = self._me(s)
        return [(s[0] + self.rc_ext[self.RF - 1][0]) % p,
                (s[1] + self.rc_ext[self.RF - 1][1]) % p]


def verify_official_kats():
    """Verify bit-for-bit agreement with official Plonky3 (t=8) and HorizenLabs (t=12) KATs."""
    # 1. Plonky3 Goldilocks t = 8 KAT
    p3 = Poseidon2Goldilocks8(RF=8, RP=22, variant="p3")
    p3_out = p3.permute(PLONKY3_KAT_T8_INPUT)
    assert p3_out == PLONKY3_KAT_T8_EXPECTED, f"Plonky3 t=8 KAT mismatch: {p3_out}"

    # 2. HorizenLabs Goldilocks t = 12 KAT (exercises HLMDSMat4, M_E, M_I, and round order)
    s = external_linear_t4k(HL_KAT_T12_INPUT, "hl", P_GOLD)
    for rc in HL_RC12_INIT:
        s = [pow((s[i] + rc[i]) % P_GOLD, 7, P_GOLD) for i in range(12)]
        s = external_linear_t4k(s, "hl", P_GOLD)
    for rc in HL_RC12_INT:
        s[0] = pow((s[0] + rc) % P_GOLD, 7, P_GOLD)
        s = internal_linear(s, HL_DIAG12_M_1, P_GOLD)
    for rc in HL_RC12_FIN:
        s = [pow((s[i] + rc[i]) % P_GOLD, 7, P_GOLD) for i in range(12)]
        s = external_linear_t4k(s, "hl", P_GOLD)
    assert s == HL_KAT_T12_EXPECTED, f"HorizenLabs t=12 KAT mismatch: {s}"

    # 3. HorizenLabs Goldilocks t = 8 reference vector on [0..7]
    hl = Poseidon2Goldilocks8(RF=8, RP=22, variant="hl")
    hl_out8 = hl.permute(PLONKY3_KAT_T8_INPUT)
    return p3_out, s, hl_out8

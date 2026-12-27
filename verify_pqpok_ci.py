#!/usr/bin/env python3
"""
Self-Contained Pure-Python Verifier for Track B:
PQ-PoK / Fiat-Shamir Correlation Intractability on Official Plonky3 Poseidon2.

Independently verifies (with explicit RuntimeError checks and ZERO assert-only checks,
so `python3 -O verify_pqpok_ci.py` enforces 100% of checks):
  1. All 4 official unmodified Plonky3 KAT vectors (KB-16, M31-16, KB-24, GL-8).
  2. All 9 verified Plonky3 DuplexChallenger full 124-bit `a_0 == a_1` witnesses
     in `data/duplex_challenger_ci_witnesses.json` under exact upstream Plonky3
     `challenger/src/duplex_challenger.rs` semantics (num_absorbed length tag +
     LIFO output_buffer.pop()):
       - 3 KB-24 strict-sponge witnesses (RF=4, RP=0,1,2) with arbitrary fixed
         SHA-256 capacity and `+16` length tag (active pair (1,3), target blocks (2,3)).
       - 6 KB-16 & M31-16 compression-mode witnesses (RF=4, RP=0,1,2) with
         prior_cap_equiv[0] = (x[8] - 8) mod p and `+8` length tag.
       - Negative 1-bit tamper rejection test.
  3. Arbitrary-fixed-capacity strict-sponge forward skips:
       - t=16 (KB-16, M31-16) closed-form O(1) r_F=1 skip (4 free linear vars W).
       - t=24 (KB-24) closed-form O(1) r_F=2 skip (4 free linear vars V).
       - t=24 (KB-24) r_F=3 8-variable setup system: exact total degrees
         [3, 3, 3, 3, 9, 9, 9, 9], Bezout bound 3^12 = 531,441 (2^19.02),
         FGLM at omega=2.81 = 2^53.45, full 8/8 Jacobian rank over KoalaBear,
         and verified exact full-rank (8/8) finite-field root over F_11 proving
         strict post-E_2 affineness in 4 free variables V.
  4. Kalsta (2026) Fiat-Shamir SumCheck resolution on official Plonky3 KB-24:
       - Degree-3 round polynomial P(Z) = h_0 + c_1 Z + c_2 Z^2 + c_3 Z^3 for
         arbitrary verifier-prescribed false sum S_false and arbitrary fixed
         8-element prior capacity (including DuplexChallenger<24,16> `+16` tag),
         verifying P(0)=h_0, P(0)+P(1)=S_false, and exact O(1) E_0 skip.
       - Exact GL-8 DuplexChallenger<8,4> strict-sponge obstruction check
         (RATE=4, CAP=4 leaves 0 free rate DoFs for E_0 cancellation -> r_F=0).
  5. Complete PQ-PoK CI and SumCheck complexity table reproduction across
     omega in {2.81, 2.371339, 2.0} under exact ePrint 2026/1905 Eq. (1) and
     ePrint 2026/306 D_I^omega accounting.

Author: Chucheng Xiang <xcc2020@mail.ustc.edu.cn> (ORCID: 0009-0000-3310-5528)
"""

import hashlib
import json
import math
import pathlib
import random
import sys


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"VERIFICATION FAILURE: {msg}")


# =============================================================================
# Field Constants & Official Unmodified Plonky3 Specifications
# =============================================================================
P_KB = 0x7F000001                   # 2^31 - 2^24 + 1 = 2130706433
P_M31 = 0x7FFFFFFF                  # 2^31 - 1        = 2147483647
P_GOLD = (1 << 64) - (1 << 32) + 1  # 0xFFFFFFFF00000001

M4_P3 = [
    [2, 3, 1, 1],
    [1, 2, 3, 1],
    [1, 1, 2, 3],
    [3, 1, 1, 2],
]

KB16_EXT_INIT = [
    [0x7EE56A48, 0x11367045, 0x12E41941, 0x7EBBC12B, 0x1970B7D5, 0x662B60E8, 0x3E4990C6, 0x679F91F5,
     0x350813BB, 0x00874AD4, 0x28A0081A, 0x18FA5872, 0x5F25B071, 0x5E5D5998, 0x5E6FD3E7, 0x5B2E2660],
    [0x6F1837BF, 0x3FE6182B, 0x1EDD7AC5, 0x57470D00, 0x43D486D5, 0x1982C70F, 0x0EA53AF9, 0x61D6165B,
     0x51639C00, 0x2DEC352C, 0x2950E531, 0x2D2CB947, 0x08256CEF, 0x1A0109F6, 0x1F51FAF3, 0x5CEF1C62],
    [0x3D65E50E, 0x33D91626, 0x133D5A1E, 0x0FF49B0D, 0x38900CD1, 0x2C22CC3F, 0x28852BB2, 0x06C65A02,
     0x7B2CF7BC, 0x68016E1A, 0x15E16BC0, 0x5248149A, 0x6DD212A0, 0x18D6830A, 0x5001BE82, 0x64DAC34E],
    [0x5902B287, 0x426583A0, 0x0C921632, 0x3FE028A5, 0x245F8E49, 0x43BB297E, 0x7873DBD9, 0x3CC987DF,
     0x286BB4CE, 0x640A8DCD, 0x512A8E36, 0x03A4CF55, 0x481837A2, 0x03D6DA84, 0x73726AC7, 0x760E7FDF],
]

KB16_EXT_FINAL = [
    [0x43E7DC24, 0x259A5D61, 0x27E85A3B, 0x1B9133FA, 0x343E5628, 0x485CD4C2, 0x16E269F5, 0x165B60C6,
     0x25F683D9, 0x124F81F9, 0x174331F9, 0x77344DC5, 0x5A821DBA, 0x5FC4177F, 0x54153BF5, 0x5E3F1194],
    [0x3BDBF191, 0x088C84A3, 0x68256C9B, 0x3C90BBC6, 0x6846166A, 0x03F4238D, 0x463335FB, 0x5E3D3551,
     0x6E59AE6F, 0x32D06CC0, 0x596293F3, 0x6C87EDB2, 0x08FC60B5, 0x34BCCA80, 0x24F007F3, 0x62731C6F],
    [0x1E1DB6C6, 0x0CA409BB, 0x585C1E78, 0x56E94EDC, 0x16D22734, 0x18E11467, 0x7B2C3730, 0x770075E4,
     0x35D1B18C, 0x22BE3DB5, 0x4FB1FBB7, 0x477CB3ED, 0x7D5311C6, 0x5B62AE7D, 0x559C5FA8, 0x77F15048],
    [0x3211570B, 0x490FEF6A, 0x77EC311F, 0x2247171B, 0x4E0AC711, 0x2EDF69C9, 0x3B5A8850, 0x65809421,
     0x5619B4AA, 0x362019A7, 0x6BF9D4ED, 0x5B413DFF, 0x617E181E, 0x5E7AB57B, 0x33AD7833, 0x3466C7CA],
]

KB16_INT = [
    0x54DFEB5D, 0x7D40AFD6, 0x722CB316, 0x106A4573, 0x45A7CCDB, 0x44061375, 0x154077A5, 0x45744FAA,
    0x4EB5E5EE, 0x3794E83F, 0x47C7093C, 0x5694903C, 0x69CB6299, 0x373DF84C, 0x46A0DF58, 0x46B8758A,
    0x3241EBCB, 0x0B09D233, 0x1AF42357, 0x1E66CEC2,
]

KB24_EXT_INIT = [
    [0x1D0939DC, 0x6D050F8D, 0x628058AD, 0x2681385D, 0x3E3C62BE, 0x032CFAD8, 0x5A91BA3C, 0x015A56E6,
     0x696B889C, 0x0DBCD780, 0x5881B5C9, 0x2A076F2E, 0x55393055, 0x6513A085, 0x547AC78F, 0x4281C5B8,
     0x3E7A3F6C, 0x34562C19, 0x2C04E679, 0x0ED78234, 0x5F7A1AA9, 0x0177640E, 0x0EA4F8D1, 0x15BE7692],
    [0x6EAFDD62, 0x71A572C6, 0x72416F0A, 0x31CE1AD3, 0x2136A0CF, 0x1507C0EB, 0x1EB6E07A, 0x3A0CCF7B,
     0x38E4BF31, 0x44128286, 0x6B05E976, 0x244A9B92, 0x6E4B32A8, 0x78EE2496, 0x4761115B, 0x3D3A7077,
     0x75D3C670, 0x396A2475, 0x26DD00B4, 0x7DF50F59, 0x0CB922DF, 0x0568B190, 0x5BD3FCD6, 0x1351F58E],
    [0x52191B5F, 0x119171B8, 0x1E8BB727, 0x27D21F26, 0x36146613, 0x1EE817A2, 0x71ABE84E, 0x44B88070,
     0x5DC04410, 0x2AEAA2F6, 0x2B7BB311, 0x6906884D, 0x0522E053, 0x0C45A214, 0x1B016998, 0x479B1052,
     0x3ACC89BE, 0x0776021A, 0x7A34A1F5, 0x70F87911, 0x2CAF9D9E, 0x026AFF1B, 0x2C42468E, 0x67726B45],
    [0x09B6F53C, 0x73D76589, 0x5793EEB0, 0x29E720F3, 0x75FC8BDF, 0x4C2FAE0E, 0x20B41DB3, 0x7E491510,
     0x2CADEF18, 0x57FC24D6, 0x4D1ADE4A, 0x36BF8E3C, 0x3511B63C, 0x64D8476F, 0x732BA706, 0x46634978,
     0x0521C17C, 0x5EE69212, 0x3559CBA9, 0x2B33DF89, 0x653538D6, 0x5FDE8344, 0x4091605D, 0x2933BDDE],
]

KB24_EXT_FINAL = [
    [0x7D232359, 0x389D82F9, 0x259B2E6C, 0x45A94DEF, 0x0D497380, 0x5B049135, 0x3C268399, 0x78FEB2F9,
     0x300A3EEC, 0x505165BB, 0x20300973, 0x2327C081, 0x1A45A2F4, 0x5B32EA2E, 0x2D5D1A70, 0x053E613E,
     0x5433E39F, 0x495529F0, 0x1EAA1AA9, 0x578F572A, 0x698EDE71, 0x5A0F9DBA, 0x398A2E96, 0x0C7B2925],
    [0x2E6B9564, 0x026B00DE, 0x7644C1E9, 0x5C23D0BD, 0x3470B5EF, 0x6013CF3A, 0x48747288, 0x13B7A543,
     0x3EAEBD44, 0x0004E60C, 0x1E8363A2, 0x2343259A, 0x69DA0C2A, 0x06E3E4C4, 0x1095018E, 0x0DEEA348,
     0x1F4C5513, 0x4F9A3A98, 0x3179112B, 0x524ABB1F, 0x21615BA2, 0x23AB4065, 0x1202A1D1, 0x21D25B83],
    [0x6ED17C2F, 0x391E6B09, 0x5E4ED894, 0x6A2F58F2, 0x5D980D70, 0x3FA48C5E, 0x1F6366F7, 0x63540F5F,
     0x6A8235ED, 0x14C12A78, 0x6EDDE1C9, 0x58CE1C22, 0x718588BB, 0x334313AD, 0x7478DBC7, 0x647AD52F,
     0x39E82049, 0x6FEE146A, 0x082C2F24, 0x1F093015, 0x30173C18, 0x53F70C0D, 0x6028AB0C, 0x2F47A1EE],
    [0x26A6780E, 0x3540BC83, 0x1812B49F, 0x5149C827, 0x631DD925, 0x001F2DEA, 0x7DC05194, 0x3789672E,
     0x7CABF72E, 0x242DBE2F, 0x0B07A51D, 0x38653650, 0x50785C4E, 0x60E8A7E0, 0x07464338, 0x3482D6E1,
     0x08A69F1E, 0x3F2AFF24, 0x5814C30D, 0x13FECAB2, 0x61CB291A, 0x68C8226F, 0x5C757EEA, 0x289B4E1E],
]

KB24_INT = [
    0x1395D4CA, 0x5DBAC049, 0x51FC2727, 0x13407399, 0x39AC6953, 0x45E8726C, 0x75A7311C, 0x599F82C9,
    0x702CF13B, 0x026B8955, 0x44E09BBC, 0x2211207F, 0x5128B4E3, 0x591C41AF, 0x674F5C68, 0x3981D0D3,
    0x2D82F898, 0x707CD267, 0x3B4CCA45, 0x2AD0DC3C, 0x0CB79B37, 0x23F2F4E8, 0x3DE4E739,
]

M31_16_EXT_INIT = [
    [0x768BAB52, 0x70E0AB7D, 0x3D266C8A, 0x6DA42045, 0x600FEF22, 0x41DACE6B, 0x64F9BDD4, 0x5D42D4FE,
     0x76B1516D, 0x6FC9A717, 0x70AC4FB6, 0x00194EF6, 0x22B644E2, 0x1F7916D5, 0x47581BE2, 0x2710A123],
    [0x6284E867, 0x018D3AFE, 0x5DF99EF3, 0x4C1E467B, 0x566F6ABC, 0x2994E427, 0x538A6D42, 0x5D7BF2CF,
     0x7FDA2DAB, 0x0FD854C4, 0x46922FCA, 0x3D7763A1, 0x19FD05CA, 0x0A4BBB43, 0x15075851, 0x3D903D76],
    [0x2D290FF7, 0x40809FA0, 0x59DAC6EC, 0x127927A2, 0x6BBF0EA0, 0x0294140F, 0x24742976, 0x6E84C081,
     0x22484F4A, 0x354CAE59, 0x0453FFE1, 0x3F47A3CC, 0x0088204E, 0x6066E109, 0x3B7C4B80, 0x6B55665D],
    [0x3BC4B897, 0x735BF378, 0x508DAF42, 0x1884FC2B, 0x7214F24C, 0x7498BE0A, 0x1A60E640, 0x3303F928,
     0x29B46376, 0x5C96BB68, 0x65D097A5, 0x1D358E9F, 0x4A9A9017, 0x4724CF76, 0x347AF70F, 0x1E77E59A],
]

M31_16_EXT_FINAL = [
    [0x57090613, 0x1FA42108, 0x17BBEF50, 0x1FF7E11C, 0x047B24CA, 0x4E140275, 0x4FA086F5, 0x079B309C,
     0x1159BD47, 0x6D37E4E5, 0x075D8DCE, 0x12121CA0, 0x7F6A7C40, 0x68E182BA, 0x5493201B, 0x0444A80E],
    [0x0064F4C6, 0x6467ABE6, 0x66975762, 0x2AF68F9B, 0x345B33BE, 0x1B70D47F, 0x053DB717, 0x381189CB,
     0x43B915F8, 0x20DF3694, 0x0F459D26, 0x77A0E97B, 0x2F73E739, 0x1876C2F9, 0x65A0E29A, 0x4CABEFBE],
    [0x5ABD1268, 0x4D34A760, 0x12771799, 0x69A0C9AC, 0x39091E55, 0x7F611CD0, 0x3AF055DA, 0x7AC0BBDF,
     0x6E0F3A24, 0x41E3B6F7, 0x49B3756D, 0x568BC538, 0x20C079D8, 0x1701C72C, 0x7670DC6C, 0x5A439035],
    [0x7C93E00E, 0x561FBB4D, 0x1178907B, 0x02737406, 0x32FB24F1, 0x6323B60A, 0x6AB12418, 0x42C99CEA,
     0x155A0B97, 0x53D1C6AA, 0x2BD20347, 0x279B3D73, 0x4F5F3C70, 0x0245AF6C, 0x238359D3, 0x49966A59],
]

M31_16_INT = [
    0x7F7EC4BF, 0x0421926F, 0x5198E669, 0x34DB3148, 0x4368BAFD, 0x66685C7F, 0x78D3249A, 0x60187881,
    0x76DAD67A, 0x0690B437, 0x1EA95311, 0x40E5369A, 0x38F103FC, 0x1D226A21,
]

GL8_EXT_INIT = [
    [0xDD5743E7F2A5A5D9, 0xCB3A864E58ADA44B, 0xFFA2449ED32F8CDC, 0x42025F65D6BD13EE,
     0x7889175E25506323, 0x34B98BB03D24B737, 0xBDCC535ECC4FAA2A, 0x5B20AD869FC0D033],
    [0xF1DDA5B9259DFCB4, 0x27515210BE112D59, 0x4227D1718C766C3F, 0x26D333161A5BD794,
     0x49B938957BF4B026, 0x4A56B5938B213669, 0x1120426B48C8353D, 0x6B323C3F10A56CAD],
    [0xCE57D6245DDCA6B2, 0xB1FC8D402BBA1EB1, 0xB5C5096CA959BD04, 0x6DB55CD306D31F7F,
     0xC49D293A81CB9641, 0x1CE55A4FE979719F, 0xA92E60A9D178A4D1, 0x002CC64973BCFD8C],
    [0xCEA721CCE82FB11B, 0xE5B55EB8098ECE81, 0x4E30525C6F1DDD66, 0x43C6702827070987,
     0xACA68430A7B5762A, 0x3674238634DF9C93, 0x88CEE1C825E33433, 0xDE99AE8D74B57176],
]

GL8_INT = [
    0x488897D85FF51F56, 0x1140737CCB162218, 0xA7EEB9215866ED35, 0x9BD2976FEE49FCC9,
    0xC0C8F0DE580A3FCC, 0x4FB2DAE6EE8FC793, 0x343A89F35F37395B, 0x223B525A77CA72C8,
    0x56CCB62574AAA918, 0xC4D507D8027AF9ED, 0xA080673CF0B7E95C, 0xF0184884EB70DCF8,
    0x044F10B0CB3D5C69, 0xE9E3F7993938F186, 0x1B761C80E772F459, 0x606CEC607A1B5FAC,
    0x14A0C2E1D45F03CD, 0x4EACE8855398574F, 0xF905CA7103EFF3E6, 0xF8C8F8D20862C059,
    0xB524FE8BDD678E5A, 0xFBB7865901A1EC41,
]

GL8_EXT_FINAL = [
    [0x014EF1197D341346, 0x9725E20825D07394, 0xFDB25AEF2C5BAE3B, 0xBE5402DC598C971E,
     0x93A5711F04CDCA3D, 0xC45A9A5B2F8FB97B, 0xFE8946A924933545, 0x2AF997A27369091C],
    [0xAA62C88E0B294011, 0x058EB9D810CE9F74, 0xB3CB23ECED349AE4, 0xA3648177A77B4A84,
     0x43153D905992D95D, 0xF4E2A97CDA44AA4B, 0x5BAA2702B908682F, 0x082923BDF4F750D1],
    [0x98AE09A325893803, 0xF8A6475077968838, 0xCEB0735BF00B2C5F, 0x0A1A5D953888E072,
     0x2FCB190489F94475, 0xB5BE06270DEC69FC, 0x739CB934B09ACF8B, 0x537750B75EC7F25B],
    [0xE9DD318BAE1F3961, 0xF7462137299EFE1A, 0xB1F6B8EEE9ADB940, 0xBDEBCC8A809DFE6B,
     0x40FC1F791B178113, 0x3AC1C3362D014864, 0x9A016184BDB8AEBA, 0x95F2394459FBC25E],
]

P3_DIAG8 = [
    0xFFFFFFFEFFFFFFFF, 0x0000000000000001, 0x0000000000000002, 0x7FFFFFFF80000001,
    0x0000000000000003, 0x7FFFFFFF80000000, 0xFFFFFFFEFFFFFFFE, 0xFFFFFFFEFFFFFFFD,
]


def kb_diag_16():
    inv2k = lambda k: pow(1 << k, P_KB - 2, P_KB)
    return [
        (-2) % P_KB, 1, 2, inv2k(1), 3, 4, (-inv2k(1)) % P_KB, (-3) % P_KB,
        (-4) % P_KB, inv2k(8), inv2k(3), inv2k(24),
        (-inv2k(8)) % P_KB, (-inv2k(3)) % P_KB, (-inv2k(4)) % P_KB, (-inv2k(24)) % P_KB,
    ]


def kb_diag_24():
    inv2k = lambda k: pow(1 << k, P_KB - 2, P_KB)
    return [
        (-2) % P_KB, 1, 2, inv2k(1), 3, 4, (-inv2k(1)) % P_KB, (-3) % P_KB,
        (-4) % P_KB, inv2k(8), inv2k(2), inv2k(3), inv2k(4), inv2k(5), inv2k(6), inv2k(24),
        (-inv2k(8)) % P_KB, (-inv2k(3)) % P_KB, (-inv2k(4)) % P_KB, (-inv2k(5)) % P_KB,
        (-inv2k(6)) % P_KB, (-inv2k(7)) % P_KB, (-inv2k(9)) % P_KB, (-inv2k(24)) % P_KB,
    ]


def m31_diag_16():
    shifts = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 13, 14, 15, 16]
    return [(-2) % P_M31] + [(1 << s) % P_M31 for s in shifts]


# =============================================================================
# Finite-Field Linear Algebra & Univariate Root-Finding (Zero External Deps)
# =============================================================================
def mat_inv(M, p: int):
    n = len(M)
    A = [[M[i][j] % p for j in range(n)] + [1 if i == j else 0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = next((r for r in range(col, n) if A[r][col] != 0), None)
        require(piv is not None, f"Singular matrix at col {col} mod {p}")
        A[col], A[piv] = A[piv], A[col]
        inv_p = pow(A[col][col], p - 2, p)
        A[col] = [(v * inv_p) % p for v in A[col]]
        for row in range(n):
            if row != col and A[row][col] != 0:
                f = A[row][col]
                A[row] = [(A[row][j] - f * A[col][j]) % p for j in range(2 * n)]
    return [row[n:] for row in A]


def mat_rank(A, p: int) -> int:
    m, n = len(A), len(A[0])
    M = [[A[i][j] % p for j in range(n)] for i in range(m)]
    r = 0
    for c in range(n):
        piv = next((i for i in range(r, m) if M[i][c] != 0), None)
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        inv_p = pow(M[r][c], p - 2, p)
        M[r] = [(v * inv_p) % p for v in M[r]]
        for i in range(m):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [(M[i][j] - f * M[r][j]) % p for j in range(n)]
        r += 1
    return r


def mv(M, v, p: int):
    return [sum(M[i][j] * v[j] for j in range(len(v))) % p for i in range(len(M))]


def exact_degree_from_values(vals, p: int) -> int:
    cur = [v % p for v in vals]
    deg = -1
    for k in range(len(cur)):
        if any(v != 0 for v in cur):
            deg = k
        else:
            break
        cur = [(cur[i + 1] - cur[i]) % p for i in range(len(cur) - 1)]
    return deg


def sqrt_mod(a: int, p: int):
    """Tonelli-Shanks square root mod odd prime p, or None if non-residue."""
    a %= p
    if a == 0:
        return 0
    if pow(a, (p - 1) // 2, p) != 1:
        return None
    if p % 4 == 3:
        return pow(a, (p + 1) // 4, p)
    q, s = p - 1, 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    m, c, t, r = s, pow(z, q, p), pow(a, q, p), pow(a, (q + 1) // 2, p)
    while t != 1:
        i = 1
        t2 = (t * t) % p
        while t2 != 1:
            t2 = (t2 * t2) % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m = i
        c = (b * b) % p
        t = (t * c) % p
        r = (r * b) % p
    return r


# =============================================================================
# Pure Reference Poseidon2 & Upstream Plonky3 DuplexChallenger
# =============================================================================
def mds_light(state, p: int):
    t = len(state)
    s = list(state)
    for b in range(0, t, 4):
        s[b : b + 4] = mv(M4_P3, s[b : b + 4], p)
    sums = [sum(s[b + r] for b in range(0, t, 4)) % p for r in range(4)]
    return [(s[i] + sums[i % 4]) % p for i in range(t)]


def internal_matmul(state, diag_v, p: int):
    tot = sum(state) % p
    return [(tot + diag_v[i] * state[i]) % p for i in range(len(state))]


def make_perm_params(field: str, width: int, RF: int, RP: int):
    half = RF // 2
    if field == "kb" and width == 16:
        return P_KB, 3, kb_diag_16(), KB16_EXT_INIT[:half], KB16_INT[:RP], KB16_EXT_FINAL[4 - half :]
    if field == "kb" and width == 24:
        return P_KB, 3, kb_diag_24(), KB24_EXT_INIT[:half], KB24_INT[:RP], KB24_EXT_FINAL[4 - half :]
    if field == "m31" and width == 16:
        return P_M31, 5, m31_diag_16(), M31_16_EXT_INIT[:half], M31_16_INT[:RP], M31_16_EXT_FINAL[4 - half :]
    if field == "gl" and width == 8:
        return P_GOLD, 7, P3_DIAG8, GL8_EXT_INIT[:half], GL8_INT[:RP], GL8_EXT_FINAL[4 - half :]
    raise RuntimeError(f"Unsupported spec: field={field}, width={width}")


def permute_with_ulast(inp, p: int, d: int, diag_v, rc_init, rc_int, rc_final):
    t = len(inp)
    s = mds_light([x % p for x in inp], p)
    for rc in rc_init:
        s = [pow((s[i] + rc[i]) % p, d, p) for i in range(t)]
        s = mds_light(s, p)
    for rc0 in rc_int:
        s[0] = pow((s[0] + rc0) % p, d, p)
        s = internal_matmul(s, diag_v, p)
    u_last = None
    for idx, rc in enumerate(rc_final):
        u = [(s[i] + rc[i]) % p for i in range(t)]
        if idx == len(rc_final) - 1:
            u_last = list(u)
        s = [pow(u[i], d, p) for i in range(t)]
        s = mds_light(s, p)
    return s, u_last


class UpstreamDuplexChallenger:
    """
    Exact transcription of Plonky3/Plonky3 `challenger/src/duplex_challenger.rs`:
      - sponge_state[0..RATE] holds rate; sponge_state[RATE..WIDTH] holds capacity.
      - observe(v): pushes v to input_buffer; clears output_buffer; when
        len(input_buffer) == RATE, calls duplexing().
      - duplexing(): overwrites sponge_state[0..num_absorbed] = input_buffer;
        if num_absorbed > 0: sponge_state[RATE] += F::from_u8(num_absorbed);
        permutes sponge_state; sets output_buffer = sponge_state[0..RATE].
      - sample(): if input_buffer non-empty or output_buffer empty, calls duplexing();
        returns output_buffer.pop() (LIFO from the back!).
    """

    def __init__(self, field: str, width: int, rate: int, RF: int, RP: int, prior_capacity):
        self.p, self.d, self.diag, self.rc_i, self.rc_m, self.rc_f = make_perm_params(field, width, RF, RP)
        self.width = width
        self.rate = rate
        require(len(prior_capacity) == width - rate, "Invalid prior_capacity length")
        self.sponge_state = [0] * rate + [v % self.p for v in prior_capacity]
        self.input_buffer = []
        self.output_buffer = []
        self.last_pre_perm_state = None
        self.last_u_last = None

    def duplexing(self):
        num_absorbed = len(self.input_buffer)
        require(num_absorbed <= self.rate, "input_buffer overflow")
        for i, val in enumerate(self.input_buffer):
            self.sponge_state[i] = val % self.p
        self.input_buffer.clear()
        if num_absorbed > 0:
            self.sponge_state[self.rate] = (self.sponge_state[self.rate] + num_absorbed) % self.p
        self.last_pre_perm_state = list(self.sponge_state)
        self.sponge_state, self.last_u_last = permute_with_ulast(
            self.sponge_state, self.p, self.d, self.diag, self.rc_i, self.rc_m, self.rc_f
        )
        self.output_buffer = list(self.sponge_state[: self.rate])

    def observe(self, val: int):
        self.output_buffer.clear()
        self.input_buffer.append(val % self.p)
        if len(self.input_buffer) == self.rate:
            self.duplexing()

    def observe_slice(self, vals):
        for v in vals:
            self.observe(v)

    def sample(self) -> int:
        if self.input_buffer or not self.output_buffer:
            self.duplexing()
        return self.output_buffer.pop()

    def sample_ext4(self):
        return [self.sample() for _ in range(4)]


# =============================================================================
# Check 1: All 4 Official Plonky3 KATs
# =============================================================================
def verify_official_kats():
    kats = [
        (
            "KB-16 (RF=8, RP=20)", "kb", 16, 8, 20,
            [894848333, 1437655012, 1200606629, 1690012884, 71131202, 1749206695, 1717947831, 120589055,
             19776022, 42382981, 1831865506, 724844064, 171220207, 1299207443, 227047920, 1783754913],
            [1934285469, 604889435, 133449501, 1026180808, 1830659359, 176667110, 1391183747, 351743874,
             1238264085, 1292768839, 2023573270, 1201586780, 1360691759, 1230682461, 748270449, 651545025],
        ),
        (
            "M31-16 (RF=8, RP=14)", "m31", 16, 8, 14,
            list(range(16)),
            [0x0B2C803A, 0x5B1EE4D1, 0x49C6B1E3, 0x2CDC280C, 0x310A60C8, 0x530A729E, 0x4E61BCB4, 0x2E84D3C3,
             0x58709C08, 0x7E82AC42, 0x2162BCEF, 0x6D153AB6, 0x742CF0E3, 0x2F21632D, 0x61ADCE1E, 0x1973D6F1],
        ),
        (
            "KB-24 (RF=8, RP=23)", "kb", 24, 8, 23,
            [886409618, 1327899896, 1902407911, 591953491, 648428576, 1844789031, 1198336108, 355597330,
             1799586834, 59617783, 790334801, 1968791836, 559272107, 31054313, 1042221543, 474748436,
             135686258, 263665994, 1962340735, 1741539604, 2026927696, 449439011, 1131357108, 50869465],
            [382801106, 82839311, 1503190615, 1987418517, 854076995, 1862291425, 262755189, 1050814217,
             722724562, 741265943, 1026879332, 754316749, 1966025564, 1518878196, 502200188, 1368172258,
             845459257, 1711434837, 724453836, 171032289, 655223446, 1098636135, 407832555, 1707498914],
        ),
        (
            "GL-8 (RF=8, RP=22)", "gl", 8, 8, 22,
            list(range(8)),
            [0x020CF04A1B214D14, 0x84E14AAAEACAED25, 0x1AE0F640E81C7457, 0xA4D204CBAEB0D8A5,
             0x0CF637B627B3A7FF, 0x788D304D948B486B, 0x7327133EA1949AF4, 0xF415ABB924DA395B],
        ),
    ]
    for name, fld, w, rf, rp, inp, exp in kats:
        p, d, diag, rc_i, rc_m, rc_f = make_perm_params(fld, w, rf, rp)
        got, _ = permute_with_ulast(inp, p, d, diag, rc_i, rc_m, rc_f)
        require(got == exp, f"KAT mismatch on {name}")
    print("[PASS] Check 1: All 4 official Plonky3 KATs verified bit-for-bit (KB-16, M31-16, KB-24, GL-8).")


# =============================================================================
# Check 2: Independent Replay of All 9 DuplexChallenger `a_0 == a_1` Witnesses
# =============================================================================
def verify_all_9_duplex_witnesses(json_path: pathlib.Path):
    data = json.loads(json_path.read_text(encoding="utf-8"))
    kb24_list = data["kb24_strict_sponge_witnesses"]
    t16_list = data["t16_compression_witnesses"]
    require(len(kb24_list) == 3, f"Expected 3 KB-24 strict-sponge witnesses, got {len(kb24_list)}")
    require(len(t16_list) == 6, f"Expected 6 t=16 compression witnesses, got {len(t16_list)}")

    # Expected SHA-256 prior capacity for KB-24 strict sponge
    h_bytes = hashlib.sha256(b"EF-Poseidon-2026-PQ-PoK-WHIR-FRI").digest()
    sha_prior_cap = [int.from_bytes(h_bytes[4 * i : 4 * i + 4], "little") % P_KB for i in range(8)]

    count = 0
    for rec in kb24_list:
        require(rec["mode"] == "strict_sponge_arbitrary_fixed_capacity", "KB-24 mode mismatch")
        require(rec["prior_capacity"] == sha_prior_cap, "KB-24 SHA-256 prior_capacity mismatch")
        require(rec["length_tag_added"] == 16, "KB-24 length tag must be +16")
        exp_eff_cap = [(sha_prior_cap[0] + 16) % P_KB] + sha_prior_cap[1:]
        require(rec["effective_capacity"] == exp_eff_cap, "KB-24 effective_capacity mismatch")

        ch = UpstreamDuplexChallenger("kb", 24, 16, rec["RF"], rec["RP"], rec["prior_capacity"])
        ch.observe_slice(rec["observed_rate_input"])
        require(ch.last_pre_perm_state == rec["pre_perm_state_x"], f"{rec['target']}: pre_perm_state mismatch")
        require(ch.sponge_state == rec["post_perm_state_y"], f"{rec['target']}: post_perm_state mismatch")
        require(ch.last_u_last[8:12] == ch.last_u_last[12:16], f"{rec['target']}: Theorem 1B u^(2)==u^(3) failed")

        a0 = ch.sample_ext4()
        a1 = ch.sample_ext4()
        a2 = ch.sample_ext4()
        a3 = ch.sample_ext4()
        require(a0 == list(reversed(ch.sponge_state[12:16])), "KB-24 LIFO a_0 mapping failed")
        require(a1 == list(reversed(ch.sponge_state[8:12])), "KB-24 LIFO a_1 mapping failed")
        require(a0 == a1, f"{rec['target']}: a_0 != a_1")
        require(a0 == rec["sampled_a0"] and a1 == rec["sampled_a1"], f"{rec['target']}: sampled a0/a1 mismatch")
        require(a2 == rec["sampled_a2"] and a3 == rec["sampled_a3"], f"{rec['target']}: sampled a2/a3 mismatch")
        count += 1
        print(
            f"  [PASS] #{count} KB-24 Strict Sponge (RF={rec['RF']}, RP={rec['RP']}) | "
            f"a_0 == a_1 = {a0}"
        )

    for rec in t16_list:
        require(rec["mode"] == "compression_mode_free_capacity", "t=16 mode must be compression_mode_free_capacity")
        require(rec["length_tag_added"] == 8, "t=16 length tag must be +8")
        p = rec["prime"]
        prior_cap_equiv = rec["prior_capacity_equiv"]
        exp_eff_cap = [(prior_cap_equiv[0] + 8) % p] + prior_cap_equiv[1:]
        require(rec["effective_capacity"] == exp_eff_cap, f"{rec['target']}: effective_capacity mismatch")
        require(
            prior_cap_equiv[0] == (rec["pre_perm_state_x"][8] - 8) % p,
            f"{rec['target']}: prior_cap_equiv[0] != x[8] - 8",
        )

        ch = UpstreamDuplexChallenger(rec["field"], 16, 8, rec["RF"], rec["RP"], prior_cap_equiv)
        ch.observe_slice(rec["observed_rate_input"])
        require(ch.last_pre_perm_state == rec["pre_perm_state_x"], f"{rec['target']}: pre_perm_state mismatch")
        require(ch.sponge_state == rec["post_perm_state_y"], f"{rec['target']}: post_perm_state mismatch")
        require(ch.last_u_last[0:4] == ch.last_u_last[4:8], f"{rec['target']}: Theorem 1B u^(0)==u^(1) failed")

        a0 = ch.sample_ext4()
        a1 = ch.sample_ext4()
        require(a0 == list(reversed(ch.sponge_state[4:8])), "t=16 LIFO a_0 mapping failed")
        require(a1 == list(reversed(ch.sponge_state[0:4])), "t=16 LIFO a_1 mapping failed")
        require(a0 == a1, f"{rec['target']}: a_0 != a_1")
        require(a0 == rec["sampled_a0"] and a1 == rec["sampled_a1"], f"{rec['target']}: sampled a0/a1 mismatch")
        count += 1
        print(
            f"  [PASS] #{count} {rec['field'].upper()}-16 Compression   (RF={rec['RF']}, RP={rec['RP']}) | "
            f"a_0 == a_1 = {a0}"
        )

    # Negative 1-bit tamper check on KB-24 RF=4, RP=2
    tampered = list(kb24_list[2]["observed_rate_input"])
    tampered[0] = (tampered[0] + 1) % P_KB
    ch_bad = UpstreamDuplexChallenger("kb", 24, 16, 4, 2, kb24_list[2]["prior_capacity"])
    ch_bad.observe_slice(tampered)
    require(ch_bad.sample_ext4() != ch_bad.sample_ext4(), "Tamper test unexpectedly collided")
    print(f"[PASS] Check 2: All {count}/9 DuplexChallenger a_0==a_1 witnesses + 1-bit tamper rejection verified.")


# =============================================================================
# Check 3: Strict-Sponge Arbitrary-Capacity Forward Skips (r_F = 1, 2, 3)
# =============================================================================
def verify_strict_sponge_skips():
    # 3a. t=16 (KB-16 and M31-16) strict-sponge r_F=1 closed-form skip
    for field, p, d, ext0 in [("KB-16", P_KB, 3, KB16_EXT_INIT[0]), ("M31-16", P_M31, 5, M31_16_EXT_INIT[0])]:
        M4_inv = mat_inv(M4_P3, p)
        d_inv = pow(d, -1, p - 1)
        inv3 = pow(3, p - 2, p)
        rng = random.Random(20261227)
        # Arbitrary fixed capacity (already including +8 length tag)
        c2 = [rng.randrange(p) for _ in range(4)]
        c3 = [rng.randrange(p) for _ in range(4)]
        C0 = [ext0[4 * k : 4 * k + 4] for k in range(4)]
        rhs = mv(M4_inv, [(C0[0][i] + C0[1][i]) % p for i in range(4)], p)
        sum01 = [(-(2 * (c2[i] + c3[i]) + rhs[i]) * inv3) % p for i in range(4)]
        S0 = mv(M4_P3, [(sum01[i] + c2[i] + c3[i]) % p for i in range(4)], p)

        def after_e0(W):
            Z = [pow(w % p, d_inv, p) for w in W]
            x0 = mv(M4_inv, [(Z[i] - S0[i] - C0[0][i]) % p for i in range(4)], p)
            x1 = [(sum01[i] - x0[i]) % p for i in range(4)]
            s = mds_light(x0 + x1 + c2 + c3, p)
            s = [pow((s[i] + ext0[i]) % p, d, p) for i in range(16)]
            return mds_light(s, p)

        s0 = after_e0([0, 0, 0, 0])
        W1 = [rng.randrange(p) for _ in range(4)]
        W2 = [rng.randrange(p) for _ in range(4)]
        s1, s2 = after_e0(W1), after_e0(W2)
        s12 = after_e0([(W1[i] + W2[i]) % p for i in range(4)])
        for i in range(16):
            require((s12[i] - s1[i] - s2[i] + s0[i]) % p == 0, f"{field} r_F=1 non-affine at lane {i}")
        for i in range(8, 16):
            require(s1[i] == s0[i] and s2[i] == s0[i], f"{field} r_F=1 capacity lane {i} not constant")

    # 3b. t=24 (KB-24) strict-sponge r_F=2 closed-form skip with active pair (1, 3)
    p, d = P_KB, 3
    M4_inv = mat_inv(M4_P3, p)
    d_inv = pow(d, -1, p - 1)
    inv2 = pow(2, p - 2, p)
    C0 = [KB24_EXT_INIT[0][4 * k : 4 * k + 4] for k in range(6)]
    C1 = [KB24_EXT_INIT[1][4 * k : 4 * k + 4] for k in range(6)]
    C2 = [KB24_EXT_INIT[2][4 * k : 4 * k + 4] for k in range(6)]
    h_bytes = hashlib.sha256(b"EF-Poseidon-2026-PQ-PoK-WHIR-FRI").digest()
    prior_cap = [int.from_bytes(h_bytes[4 * i : 4 * i + 4], "little") % p for i in range(8)]
    eff_cap = [(prior_cap[0] + 16) % p] + prior_cap[1:]
    c4, c5 = eff_cap[:4], eff_cap[4:]
    a, b, o0, o1 = 1, 3, 0, 2
    C0_ab_inv = mv(M4_inv, [(C0[a][i] + C0[b][i]) % p for i in range(4)], p)
    V1 = [(-(C1[a][i] + C1[b][i]) * inv2) % p for i in range(4)]
    K1_tgt = mv(M4_inv, V1, p)
    M4_c4, M4_c5 = mv(M4_P3, c4, p), mv(M4_P3, c5, p)

    rng = random.Random(20261228)
    found_rf2 = None
    for _ in range(200):
        s_all = [rng.randrange(p) for _ in range(4)]
        S0 = mv(M4_P3, s_all, p)
        sum_ab = [(-2 * s_all[i] - C0_ab_inv[i]) % p for i in range(4)]
        K_o = [(3 * s_all[i] - c4[i] - c5[i] + C0_ab_inv[i]) % p for i in range(4)]
        u4 = [pow((S0[i] + M4_c4[i] + C0[4][i]) % p, 3, p) for i in range(4)]
        u5 = [pow((S0[i] + M4_c5[i] + C0[5][i]) % p, 3, p) for i in range(4)]
        T = [(K1_tgt[i] - u4[i] - u5[i]) % p for i in range(4)]
        Delta = [(2 * S0[i] + mv(M4_P3, K_o, p)[i] + C0[o0][i] + C0[o1][i]) % p for i in range(4)]
        y_o0, ok = [], True
        for i in range(4):
            D = Delta[i]
            # 3*D*y^2 - 3*D^2*y + (D^3 - T[i]) = 0 -> disc = 9*D^4 - 12*D*(D^3 - T) = 12*D*T - 3*D^4
            disc = (12 * D * T[i] - 3 * pow(D, 4, p)) % p
            rt = sqrt_mod(disc, p)
            if rt is None or D == 0:
                ok = False
                break
            y_val = ((3 * D * D + rt) * pow((6 * D) % p, p - 2, p)) % p
            require((pow(y_val, 3, p) + pow((D - y_val) % p, 3, p)) % p == T[i], "Quadratic root invalid")
            y_o0.append(y_val)
        if ok:
            x_o0 = mv(M4_inv, [(y_o0[i] - S0[i] - C0[o0][i]) % p for i in range(4)], p)
            x_o1 = [(K_o[i] - x_o0[i]) % p for i in range(4)]
            found_rf2 = (S0, sum_ab, x_o0, x_o1)
            break
    require(found_rf2 is not None, "Failed to sample KB-24 strict-sponge r_F=2 skip")
    S0, sum_ab, x_o0, x_o1 = found_rf2

    def after_e1(V):
        U = [pow(v % p, d_inv, p) for v in V]
        W = mv(M4_inv, [(U[i] - V1[i] - C1[a][i]) % p for i in range(4)], p)
        Z = [pow(w % p, d_inv, p) for w in W]
        x_a = mv(M4_inv, [(Z[i] - S0[i] - C0[a][i]) % p for i in range(4)], p)
        x_b = [(sum_ab[i] - x_a[i]) % p for i in range(4)]
        blks = [None] * 6
        blks[a], blks[b], blks[o0], blks[o1], blks[4], blks[5] = x_a, x_b, x_o0, x_o1, c4, c5
        s = mds_light([val for blk in blks for val in blk], p)
        for rc in (KB24_EXT_INIT[0], KB24_EXT_INIT[1]):
            s = [pow((s[i] + rc[i]) % p, 3, p) for i in range(24)]
            s = mds_light(s, p)
        return s

    s0 = after_e1([0, 0, 0, 0])
    V1t, V2t = [rng.randrange(p) for _ in range(4)], [rng.randrange(p) for _ in range(4)]
    s1, s2 = after_e1(V1t), after_e1(V2t)
    s12 = after_e1([(V1t[i] + V2t[i]) % p for i in range(4)])
    for i in range(24):
        require((s12[i] - s1[i] - s2[i] + s0[i]) % p == 0, f"KB-24 r_F=2 non-affine at lane {i}")
    for blk in (o0, o1, 4, 5):
        for i in range(4 * blk, 4 * blk + 4):
            require(s1[i] == s0[i] and s2[i] == s0[i], f"KB-24 r_F=2 inactive lane {i} not constant")

    # 3c. t=24 (KB-24) strict-sponge r_F=3 setup: exact degrees [3,3,3,3,9,9,9,9],
    #     full 8/8 Jacobian rank over P_KB, and exact full-rank (8/8) root over F_11
    def build_rf3_eval_and_jac(prime, c0_b, c1_b, c2_b, cap4, cap5):
        m4_inv = mat_inv(M4_P3, prime)
        i2 = pow(2, prime - 2, prime)
        c0_ab = mv(m4_inv, [(c0_b[a][i] + c0_b[b][i]) % prime for i in range(4)], prime)
        v1 = [(-(c1_b[a][i] + c1_b[b][i]) * i2) % prime for i in range(4)]
        v2 = [(-(c2_b[a][i] + c2_b[b][i]) * i2) % prime for i in range(4)]
        k1 = mv(m4_inv, v1, prime)
        k2 = mv(m4_inv, v2, prime)
        m4c4, m4c5 = mv(M4_P3, cap4, prime), mv(M4_P3, cap5, prime)

        def eval_F(z):
            sa, yo0 = z[:4], z[4:]
            s0_v = mv(M4_P3, sa, prime)
            ko = [(3 * sa[i] - cap4[i] - cap5[i] + c0_ab[i]) % prime for i in range(4)]
            dl = [(2 * s0_v[i] + mv(M4_P3, ko, prime)[i] + c0_b[o0][i] + c0_b[o1][i]) % prime for i in range(4)]
            uo0 = [pow(yo0[i], 3, prime) for i in range(4)]
            uo1 = [pow((dl[i] - yo0[i]) % prime, 3, prime) for i in range(4)]
            u4v = [pow((s0_v[i] + m4c4[i] + c0_b[4][i]) % prime, 3, prime) for i in range(4)]
            u5v = [pow((s0_v[i] + m4c5[i] + c0_b[5][i]) % prime, 3, prime) for i in range(4)]
            f1 = [(uo0[i] + uo1[i] + u4v[i] + u5v[i] - k1[i]) % prime for i in range(4)]
            ws = [0, 0, 0, 0]
            for idx, uj in ((o0, uo0), (o1, uo1), (4, u4v), (5, u5v)):
                bj = [(mv(M4_P3, uj, prime)[i] + v1[i] + c1_b[idx][i]) % prime for i in range(4)]
                for i in range(4):
                    ws[i] = (ws[i] + pow(bj[i], 3, prime)) % prime
            f2 = [(ws[i] - k2[i]) % prime for i in range(4)]
            return f1 + f2

        def eval_J(z):
            def d_add(x, y):
                return ((x[0] + y[0]) % prime, (x[1] + y[1]) % prime)

            def d_sub(x, y):
                return ((x[0] - y[0]) % prime, (x[1] - y[1]) % prime)

            def d_sc(x, c):
                return ((x[0] * c) % prime, (x[1] * c) % prime)

            def d_cb(x):
                return (pow(x[0], 3, prime), (3 * x[0] * x[0] * x[1]) % prime)

            def d_m4(vec):
                return [
                    (sum(M4_P3[r][c] * vec[c][0] for c in range(4)) % prime,
                     sum(M4_P3[r][c] * vec[c][1] for c in range(4)) % prime)
                    for r in range(4)
                ]

            cols = []
            for k in range(8):
                dz = [(z[j] % prime, 1 if j == k else 0) for j in range(8)]
                sa, yo0 = dz[:4], dz[4:]
                s0_v = d_m4(sa)
                ko = [((3 * sa[i][0] - cap4[i] - cap5[i] + c0_ab[i]) % prime, (3 * sa[i][1]) % prime) for i in range(4)]
                dl = [d_add(d_add(d_sc(s0_v[i], 2), d_m4(ko)[i]), ((c0_b[o0][i] + c0_b[o1][i]) % prime, 0)) for i in range(4)]
                uo0 = [d_cb(yo0[i]) for i in range(4)]
                uo1 = [d_cb(d_sub(dl[i], yo0[i])) for i in range(4)]
                u4v = [d_cb(d_add(s0_v[i], ((m4c4[i] + c0_b[4][i]) % prime, 0))) for i in range(4)]
                u5v = [d_cb(d_add(s0_v[i], ((m4c5[i] + c0_b[5][i]) % prime, 0))) for i in range(4)]
                f1_d = [d_add(d_add(uo0[i], uo1[i]), d_add(u4v[i], u5v[i]))[1] for i in range(4)]
                ws = [(0, 0)] * 4
                for idx, uj in ((o0, uo0), (o1, uo1), (4, u4v), (5, u5v)):
                    bj = [d_add(d_m4(uj)[i], ((v1[i] + c1_b[idx][i]) % prime, 0)) for i in range(4)]
                    wj = [d_cb(bj[i]) for i in range(4)]
                    for i in range(4):
                        ws[i] = d_add(ws[i], wj[i])
                cols.append(f1_d + [ws[i][1] for i in range(4)])
            return [[cols[c][r] for c in range(8)] for r in range(8)]

        return eval_F, eval_J, (c0_ab, v1, v2)

    f_kb, j_kb, _ = build_rf3_eval_and_jac(P_KB, C0, C1, C2, c4, c5)
    base_pt = [rng.randrange(P_KB) for _ in range(8)]
    dir_pt = [rng.randrange(P_KB) for _ in range(8)]
    line_vals = [f_kb([(base_pt[j] + t * dir_pt[j]) % P_KB for j in range(8)]) for t in range(12)]
    degs = [exact_degree_from_values([line_vals[t][eq] for t in range(12)], P_KB) for eq in range(8)]
    require(degs == [3, 3, 3, 3, 9, 9, 9, 9], f"Expected r_F=3 degrees [3,3,3,3,9,9,9,9], got {degs}")
    rk_kb = mat_rank(j_kb(base_pt), P_KB)
    require(rk_kb == 8, f"Expected full 8/8 Jacobian rank over P_KB, got {rk_kb}")

    bezout = (3**4) * (9**4)
    require(bezout == 531441 == 3**12, "Bezout bound mismatch")
    require(abs(math.log2(bezout) - 19.01955) < 1e-4, "log2(Bezout) mismatch")
    require(abs(2.81 * math.log2(bezout) - 53.4449) < 1e-3, "FGLM(2.81) setup mismatch")

    # Verified exact F_11 full-rank (8/8) solution proving post-E_2 affineness
    p11 = 11
    c0_11 = [[v % p11 for v in blk] for blk in C0]
    c1_11 = [[v % p11 for v in blk] for blk in C1]
    c2_11 = [[v % p11 for v in blk] for blk in C2]
    cap4_11, cap5_11 = [3, 0, 9, 1], [1, 4, 1, 7]
    z_f11 = [10, 7, 3, 6, 1, 7, 2, 5]
    f_11, j_11, (c0_ab_11, v1_11, v2_11) = build_rf3_eval_and_jac(p11, c0_11, c1_11, c2_11, cap4_11, cap5_11)
    require(f_11(z_f11) == [0] * 8, "F_11 r_F=3 root does not vanish")
    require(mat_rank(j_11(z_f11), p11) == 8, "F_11 r_F=3 root does not have full 8/8 Jacobian rank")

    m4_inv_11 = mat_inv(M4_P3, p11)
    d_inv_11 = pow(3, -1, p11 - 1)
    sa_11, yo0_11 = z_f11[:4], z_f11[4:]
    s0_11 = mv(M4_P3, sa_11, p11)
    sum_ab_11 = [(-2 * sa_11[i] - c0_ab_11[i]) % p11 for i in range(4)]
    ko_11 = [(3 * sa_11[i] - cap4_11[i] - cap5_11[i] + c0_ab_11[i]) % p11 for i in range(4)]
    xo0_11 = mv(m4_inv_11, [(yo0_11[i] - s0_11[i] - c0_11[o0][i]) % p11 for i in range(4)], p11)
    xo1_11 = [(ko_11[i] - xo0_11[i]) % p11 for i in range(4)]

    def after_e2_f11(V):
        u2 = [pow(v % p11, d_inv_11, p11) for v in V]
        x2 = mv(m4_inv_11, [(u2[i] - v2_11[i] - c2_11[a][i]) % p11 for i in range(4)], p11)
        u1 = [pow(v, d_inv_11, p11) for v in x2]
        x1 = mv(m4_inv_11, [(u1[i] - v1_11[i] - c1_11[a][i]) % p11 for i in range(4)], p11)
        u0 = [pow(v, d_inv_11, p11) for v in x1]
        xa = mv(m4_inv_11, [(u0[i] - s0_11[i] - c0_11[a][i]) % p11 for i in range(4)], p11)
        xb = [(sum_ab_11[i] - xa[i]) % p11 for i in range(4)]
        blks = [None] * 6
        blks[a], blks[b], blks[o0], blks[o1], blks[4], blks[5] = xa, xb, xo0_11, xo1_11, cap4_11, cap5_11
        s = mds_light([val for blk in blks for val in blk], p11)
        for rc_b in (c0_11, c1_11, c2_11):
            rc = [val for blk in rc_b for val in blk]
            s = [pow((s[i] + rc[i]) % p11, 3, p11) for i in range(24)]
            s = mds_light(s, p11)
        return s

    e2_0 = after_e2_f11([0, 0, 0, 0])
    for _ in range(8):
        v_a = [rng.randrange(p11) for _ in range(4)]
        v_b = [rng.randrange(p11) for _ in range(4)]
        e2_a, e2_b = after_e2_f11(v_a), after_e2_f11(v_b)
        e2_ab = after_e2_f11([(v_a[i] + v_b[i]) % p11 for i in range(4)])
        for i in range(24):
            require((e2_ab[i] - e2_a[i] - e2_b[i] + e2_0[i]) % p11 == 0, f"F_11 post-E2 non-affine lane {i}")
        for blk in (o0, o1, 4, 5):
            for i in range(4 * blk, 4 * blk + 4):
                require(e2_a[i] == e2_0[i] and e2_b[i] == e2_0[i], f"F_11 post-E2 inactive lane {i} moved")

    print(
        "[PASS] Check 3: Strict-sponge arbitrary-capacity skips verified "
        "(t=16 r_F=1; KB-24 r_F=2; KB-24 r_F=3 degs=[3,3,3,3,9,9,9,9], "
        "Bezout=531,441=2^19.02, FGLM(2.81)=2^53.45, Jac rank 8/8 over KB & F_11)."
    )


# =============================================================================
# Check 4: Kalsta (2026) SumCheck Resolution on KB-24 & GL-8 Sponge Boundary
# =============================================================================
def verify_kalsta_sumcheck():
    p, d = P_KB, 3
    d_inv = pow(d, -1, p - 1)
    M4_inv = mat_inv(M4_P3, p)
    rng = random.Random(20260101)
    prior_cap = [rng.randrange(p) for _ in range(8)]
    eff_cap = [(prior_cap[0] + 16) % p] + prior_cap[1:]
    c4, c5 = eff_cap[:4], eff_cap[4:]
    h0 = [rng.randrange(p) for _ in range(4)]
    S_false = [rng.randrange(p) for _ in range(4)]

    # SumCheck polynomial P(Z) = h0 + c1*Z + c2*Z^2 + c3*Z^3 in F_{p^4}[Z]
    # Constraints: P(0)=h0, P(0)+P(1) = 2*h0 + c1 + c2 + c3 = S_false
    K123 = [(S_false[i] - 2 * h0[i]) % p for i in range(4)]
    s_all = [(h0[i] + K123[i] + c4[i] + c5[i]) % p for i in range(4)]
    S0 = mv(M4_P3, s_all, p)
    C0 = [KB24_EXT_INIT[0][4 * k : 4 * k + 4] for k in range(6)]
    c0_12_inv = mv(M4_inv, [(C0[1][i] + C0[2][i]) % p for i in range(4)], p)
    K12 = [(-2 * s_all[i] - c0_12_inv[i]) % p for i in range(4)]
    c3 = [(K123[i] - K12[i]) % p for i in range(4)]

    def sumcheck_after_e0(W):
        Z = [pow(w % p, d_inv, p) for w in W]
        c1 = mv(M4_inv, [(Z[i] - S0[i] - C0[1][i]) % p for i in range(4)], p)
        c2 = [(K12[i] - c1[i]) % p for i in range(4)]
        for i in range(4):
            require((2 * h0[i] + c1[i] + c2[i] + c3[i]) % p == S_false[i], "SumCheck P(0)+P(1)!=S_false")
        # Include exact DuplexChallenger<24,16> +16 length tag via eff_cap
        state = h0 + c1 + c2 + c3 + eff_cap
        s = mds_light(state, p)
        s = [pow((s[i] + KB24_EXT_INIT[0][i]) % p, d, p) for i in range(24)]
        return mds_light(s, p)

    s0 = sumcheck_after_e0([0, 0, 0, 0])
    W1, W2 = [rng.randrange(p) for _ in range(4)], [rng.randrange(p) for _ in range(4)]
    s1, s2 = sumcheck_after_e0(W1), sumcheck_after_e0(W2)
    s12 = sumcheck_after_e0([(W1[i] + W2[i]) % p for i in range(4)])
    for i in range(24):
        require((s12[i] - s1[i] - s2[i] + s0[i]) % p == 0, f"Kalsta KB-24 E_0 skip non-affine at lane {i}")

    # Verify GL-8 DuplexChallenger<8,4> strict-sponge obstruction:
    # For fixed 4-element capacity x_bot, E_0 cancellation 3*M4*(x_top+x_bot)+C0_top+C0_bot=0
    # uniquely determines all 4 rate coordinates x_top (0 free DoFs -> r_F=0).
    M4_gl_inv = mat_inv(M4_P3, P_GOLD)
    inv3_gl = pow(3, P_GOLD - 2, P_GOLD)
    C0_gl_top, C0_gl_bot = GL8_EXT_INIT[0][:4], GL8_EXT_INIT[0][4:]
    cap_gl = [1234567, 8901234, 5678901, 2345678]
    eff_cap_gl = [(cap_gl[0] + 4) % P_GOLD] + cap_gl[1:]
    rhs_gl = mv(M4_gl_inv, [(-(C0_gl_top[i] + C0_gl_bot[i]) * inv3_gl) % P_GOLD for i in range(4)], P_GOLD)
    x_top_unique = [(rhs_gl[i] - eff_cap_gl[i]) % P_GOLD for i in range(4)]
    s_gl = mds_light(x_top_unique + eff_cap_gl, P_GOLD)
    for i in range(4):
        require(
            ((s_gl[i] + C0_gl_top[i]) + (s_gl[4 + i] + C0_gl_bot[i])) % P_GOLD == 0,
            "GL-8 unique E_0 cancellation point check failed",
        )
    print(
        "[PASS] Check 4: Kalsta (2026) KB-24 deg-3 SumCheck E_0-skip (arbitrary S_false & "
        "fixed cap +16 tag) and GL-8 DuplexChallenger<8,4> r_F=0 sponge boundary verified."
    )


# =============================================================================
# Check 5: Exact PQ-PoK CI Complexity Table Reproduction
# =============================================================================
def log2_M(log2_n: float) -> float:
    ln = max(log2_n, 2.0)
    return log2_n + math.log2(ln) + math.log2(max(math.log2(ln), 1.0))


def log2_villard_1905(rf_rem: int, rp: int, d: int, omega: float) -> float:
    ld = math.log2(d)
    l_DI = (2 * rf_rem + rp) * ld
    l_del = (rf_rem + rp) * ld
    if l_DI <= 1.0:
        return 0.0
    return (1.0 - 1.0 / omega) * l_del + log2_M(l_DI) + math.log2(l_DI)


def max_rp_below(cost_fn, target_bits: float, rp_max: int):
    best_rp, best_c = -1, cost_fn(0)
    for rp in range(rp_max + 1):
        c = cost_fn(rp)
        if c < target_bits:
            best_rp, best_c = rp, c
        else:
            break
    return best_rp, best_c


def verify_pqpok_complexity_table():
    tgt_kb = 4.0 * math.log2(P_KB)
    tgt_m31 = 4.0 * math.log2(P_M31)
    p2_kb = 2.0 * math.log2(P_KB)
    p2_m31 = 2.0 * math.log2(P_M31)
    l3 = math.log2(3)

    # Exact KB-24 r_F=3 + Thm 1B honest boundary checks
    c_kb24_full_200 = 2.0 * (4 * 4 + 23) * l3
    c_kb24_full_n4 = 2.0 + c_kb24_full_200
    c_kb24_full_237 = 2.371339 * (4 * 4 + 23) * l3
    c_kb24_full_281 = 2.81 * (4 * 4 + 23) * l3
    require(abs(c_kb24_full_200 - 123.6270) < 1e-3 and c_kb24_full_200 < tgt_kb, "KB-24 D_I^2 mismatch")
    require(abs(tgt_kb - 123.9547) < 1e-3, "p_KB^4 mismatch")
    require(abs(c_kb24_full_n4 - 125.6270) < 1e-3 and c_kb24_full_n4 > tgt_kb, "KB-24 n=4 prefactor check failed")
    require(abs(c_kb24_full_237 - 146.581) < 1e-2, "KB-24 omega=2.371339 check failed")
    require(abs(c_kb24_full_281 - 173.696) < 1e-2, "KB-24 omega=2.81 check failed")

    # (label, d, RF, RP_full, rF, rP, tgt, p2, expected_ours: (v281, v200, g281, g237, g200))
    rows = [
        ("KB-16  Strict Sponge (r_F=1)", 3, 8, 20, 1, 0, tgt_kb, p2_kb, (9, 10, 3, 8, 15)),
        ("KB-16  Compression   (r_F=2)", 3, 8, 20, 2, 0, tgt_kb, p2_kb, (10, 12, 7, 12, 19)),
        ("M31-16 Strict Sponge (r_F=1)", 5, 8, 14, 1, 0, tgt_m31, p2_m31, (3, 4, -1, -1, 2)),
        ("M31-16 Compression   (r_F=2)", 5, 8, 14, 2, 0, tgt_m31, p2_m31, (4, 5, -1, 2, 6)),
        ("KB-24  Strict Sponge (r_F=2)", 3, 8, 23, 2, 0, tgt_kb, p2_kb, (10, 12, 7, 12, 19)),
        ("KB-24  Strict Sponge (r_F=3)", 3, 8, 23, 3, 0, tgt_kb, p2_kb, (12, 14, 11, 16, 23)),
        ("KB-24  Compression   (r_F=4,r_P=2)", 3, 8, 23, 4, 2, tgt_kb, p2_kb, (16, 17, 17, 22, 23)),
        ("GL-8   Strict Sponge SumCheck (r_F=0)", 7, 8, 22, 0, 0, 256.0, 128.0, (13, 15, 4, 10, 17)),
    ]

    print("\n--- PQ-PoK / Fiat-Shamir CI Complexity Table (Max Broken R_P) ---")
    print(f"{'Instance & Mode':38s} | {'Vil(2.81)':>9s} | {'Vil(2.0)':>8s} | {'4vGB(2.81)':>10s} | {'4vGB(2.37)':>10s} | {'4vGB(2.0)':>9s} | {'Best(2.81 / 2.0)'}")
    for label, d, rf, rp_full, rF, rP, tgt, p2, exp in rows:
        ld = math.log2(d)
        rem = rf - rF - 1
        v281 = max_rp_below(lambda r: p2 + log2_villard_1905(rem, max(0, r - rP), d, 2.81), tgt, rp_full)[0]
        v200 = max_rp_below(lambda r: p2 + log2_villard_1905(rem, max(0, r - rP), d, 2.0), tgt, rp_full)[0]
        g281 = max_rp_below(lambda r: 2.81 * (4 * rem + max(0, r - rP)) * ld, tgt, rp_full)[0]
        g237 = max_rp_below(lambda r: 2.371339 * (4 * rem + max(0, r - rP)) * ld, tgt, rp_full)[0]
        g200 = max_rp_below(lambda r: 2.0 * (4 * rem + max(0, r - rP)) * ld, tgt, rp_full)[0]
        got = (v281, v200, g281, g237, g200)
        require(got == exp, f"{label}: expected {exp}, got {got}")
        b281 = rf + max(v281, g281)
        b200 = rf + max(v200, g200)
        tot = rf + rp_full
        print(
            f"{label:38s} | {v281:4d}/{rp_full:<4d} | {v200:3d}/{rp_full:<4d} | "
            f"{g281:5d}/{rp_full:<4d} | {g237:5d}/{rp_full:<4d} | {g200:4d}/{rp_full:<4d} | "
            f"{b281:2d}/{tot} / {b200:2d}/{tot}"
        )

    print(
        f"\n[PASS] Check 5: All 8 PQ-PoK CI complexity rows reproduced exactly "
        f"(KB-24 strict r_F=3: D_I^2={c_kb24_full_200:.3f}b < {tgt_kb:.3f}b; "
        f"n=4 prefactor={c_kb24_full_n4:.3f}b > {tgt_kb:.3f}b; "
        f"omega=2.81 strict 20/31 vs compression 25/31; GL-8 strict sponge 25/30)."
    )


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent
    wpath = pathlib.Path(sys.argv[1]) if len(sys.argv) >= 2 else root / "data" / "duplex_challenger_ci_witnesses.json"
    print("=" * 92)
    print("STANDALONE PQ-PoK / FIAT-SHAMIR CORRELATION INTRACTABILITY VERIFIER (PLONKY3 POSEIDON2)")
    print("=" * 92)
    verify_official_kats()
    verify_all_9_duplex_witnesses(wpath)
    verify_strict_sponge_skips()
    verify_kalsta_sumcheck()
    verify_pqpok_complexity_table()
    print("=" * 92)
    print("ALL PQ-PoK / FIAT-SHAMIR CI CHECKS PASSED 100% BIT-FOR-BIT. EXIT 0.")
    print("=" * 92)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

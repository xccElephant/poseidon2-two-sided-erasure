#!/usr/bin/env python3
"""
Standalone Zero-External-Dependency Pure-Python Witness Verifier
for Unified Poseidon2 Algebraic Erasure Witnesses (Poseidon2-31 & Poseidon2-64).

Independently verifies:
  1. Official unmodified Plonky3 KATs:
       - Poseidon2KoalaBear<16>  (RF=8, RP=20)
       - Poseidon2Mersenne31<16> (RF=8, RP=14)
       - Poseidon2KoalaBear<24>  (RF=8, RP=23)
       - Poseidon2Goldilocks<8>  (RF=8, RP=22)
  2. Every concrete witness in witnesses.json bit-for-bit against pure specs,
     including non-triviality, distinctness of multi-witness / collision pairs,
     exact pre-final-S-box erasure invariants, exact target/digest/projection checks,
     and canonical SHA-256 verification hashes.

Exits 0 iff every KAT and every witness passes 100% bit-for-bit.

Author: Chucheng Xiang <xcc2020@mail.ustc.edu.cn> (ORCID: 0009-0000-3310-5528)
"""

import hashlib
import json
import math
import pathlib
import sys

# =============================================================================
# Field Parameters & Official 4x4 MDS Matrices
# =============================================================================
P_KB = 0x7F000001                # 2^31 - 2^24 + 1 = 2130706433
P_M31 = 0x7FFFFFFF               # 2^31 - 1        = 2147483647
P_GOLD = (1 << 64) - (1 << 32) + 1  # 0xFFFFFFFF00000001

M4_P3 = [
    [2, 3, 1, 1],
    [1, 2, 3, 1],
    [1, 1, 2, 3],
    [3, 1, 1, 2],
]

M4_HL = [
    [5, 7, 1, 3],
    [4, 6, 1, 1],
    [1, 3, 5, 7],
    [1, 1, 4, 6],
]


def mat_inv_mod(M, p):
    n = len(M)
    A = [[M[i][j] % p for j in range(n)] + [1 if i == j else 0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = next(r for r in range(col, n) if A[r][col] % p != 0)
        A[col], A[piv] = A[piv], A[col]
        inv_p = pow(A[col][col], p - 2, p)
        A[col] = [(x * inv_p) % p for x in A[col]]
        for row in range(n):
            if row != col and A[row][col]:
                f = A[row][col]
                A[row] = [(A[row][j] - f * A[col][j]) % p for j in range(2 * n)]
    return [row[n:] for row in A]


def mv(M, v, p):
    return [sum(M[i][j] * v[j] for j in range(len(v))) % p for i in range(len(M))]


def mds_light(state, p, M4):
    t = len(state)
    s = list(state)
    for b in range(0, t, 4):
        s[b : b + 4] = mv(M4, s[b : b + 4], p)
    sums = [sum(s[b + r] for b in range(0, t, 4)) % p for r in range(4)]
    return [(s[i] + sums[i % 4]) % p for i in range(t)]


def internal_matmul(state, diag_v, p):
    tot = sum(state) % p
    return [(tot + diag_v[i] * state[i]) % p for i in range(len(state))]


# =============================================================================
# Official Unmodified Plonky3 / HorizenLabs Constants
# =============================================================================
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


HL_DIAG8 = [
    0xA98811A1FED4E3A5, 0x1CC48B54F377E2A0, 0xE40CD4F6C5609A26, 0x11DE79EBCA97A4A3,
    0x9177C73D8B7E929C, 0x2A6FE8085797E791, 0x3DE6E93329F8D5AD, 0x3F7AF9125DA962FE,
]

P3_DIAG8 = [
    0xFFFFFFFEFFFFFFFF, 0x0000000000000001, 0x0000000000000002, 0x7FFFFFFF80000001,
    0x0000000000000003, 0x7FFFFFFF80000000, 0xFFFFFFFEFFFFFFFE, 0xFFFFFFFEFFFFFFFD,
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


def permute_with_ulast(inp, p, d, diag_v, rc_init, rc_int, rc_final, M4):
    t = len(inp)
    s = [x % p for x in inp]
    s = mds_light(s, p, M4)
    for rc in rc_init:
        s = [pow((s[i] + rc[i]) % p, d, p) for i in range(t)]
        s = mds_light(s, p, M4)
    for rc0 in rc_int:
        s[0] = pow((s[0] + rc0) % p, d, p)
        s = internal_matmul(s, diag_v, p)
    u_last = None
    for idx, rc in enumerate(rc_final):
        u = [(s[i] + rc[i]) % p for i in range(t)]
        if idx == len(rc_final) - 1:
            u_last = list(u)
        s = [pow(u[i], d, p) for i in range(t)]
        s = mds_light(s, p, M4)
    return s, u_last


def verify_official_kats():
    # 1. Plonky3 KoalaBear<16>
    y, _ = permute_with_ulast(
        [894848333, 1437655012, 1200606629, 1690012884, 71131202, 1749206695, 1717947831, 120589055,
         19776022, 42382981, 1831865506, 724844064, 171220207, 1299207443, 227047920, 1783754913],
        P_KB, 3, kb_diag_16(), KB16_EXT_INIT, KB16_INT, KB16_EXT_FINAL, M4_P3
    )
    assert y == [
        1934285469, 604889435, 133449501, 1026180808, 1830659359, 176667110, 1391183747, 351743874,
        1238264085, 1292768839, 2023573270, 1201586780, 1360691759, 1230682461, 748270449, 651545025,
    ]
    # 2. Plonky3 Mersenne31<16>
    y, _ = permute_with_ulast(
        list(range(16)), P_M31, 5, m31_diag_16(), M31_16_EXT_INIT, M31_16_INT, M31_16_EXT_FINAL, M4_P3
    )
    assert y == [
        0x0B2C803A, 0x5B1EE4D1, 0x49C6B1E3, 0x2CDC280C, 0x310A60C8, 0x530A729E, 0x4E61BCB4, 0x2E84D3C3,
        0x58709C08, 0x7E82AC42, 0x2162BCEF, 0x6D153AB6, 0x742CF0E3, 0x2F21632D, 0x61ADCE1E, 0x1973D6F1,
    ]
    # 3. Plonky3 KoalaBear<24>
    y, _ = permute_with_ulast(
        [886409618, 1327899896, 1902407911, 591953491, 648428576, 1844789031, 1198336108, 355597330,
         1799586834, 59617783, 790334801, 1968791836, 559272107, 31054313, 1042221543, 474748436,
         135686258, 263665994, 1962340735, 1741539604, 2026927696, 449439011, 1131357108, 50869465],
        P_KB, 3, kb_diag_24(), KB24_EXT_INIT, KB24_INT, KB24_EXT_FINAL, M4_P3
    )
    assert y == [
        382801106, 82839311, 1503190615, 1987418517, 854076995, 1862291425, 262755189, 1050814217,
        722724562, 741265943, 1026879332, 754316749, 1966025564, 1518878196, 502200188, 1368172258,
        845459257, 1711434837, 724453836, 171032289, 655223446, 1098636135, 407832555, 1707498914,
    ]
    # 4. Plonky3 Goldilocks<8>
    y, _ = permute_with_ulast(
        list(range(8)), P_GOLD, 7, P3_DIAG8, GL8_EXT_INIT, GL8_INT, GL8_EXT_FINAL, M4_P3
    )
    assert y == [
        0x020CF04A1B214D14, 0x84E14AAAEACAED25, 0x1AE0F640E81C7457, 0xA4D204CBAEB0D8A5,
        0x0CF637B627B3A7FF, 0x788D304D948B486B, 0x7327133EA1949AF4, 0xF415ABB924DA395B,
    ]
    print("[PASS] All 4 official Plonky3 KATs verified bit-for-bit (KB16, M31-16, KB24, Goldilocks-8).")


def parse_val(v):
    return int(v, 16) if isinstance(v, str) and v.startswith("0x") else int(v)


def compute_record_hash(rec):
    canon = json.dumps(
        {k: v for k, v in rec.items() if k != "verification_sha256"},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canon).hexdigest()


def verify_entry(rec):
    wid = rec["id"]
    p = parse_val(rec["p"])
    d = int(rec["d"])
    t = int(rec["t"])
    RF = int(rec["RF"])
    RP = int(rec["RP"])
    half = RF // 2
    mode = rec["mode"]

    if "verification_sha256" in rec:
        got_hash = compute_record_hash(rec)
        assert got_hash == rec["verification_sha256"], f"{wid}: sha256 mismatch"

    if p == P_KB and t == 16:
        diag, rc_i, rc_m, rc_f, M4 = kb_diag_16(), KB16_EXT_INIT[:half], KB16_INT[:RP], KB16_EXT_FINAL[4 - half:], M4_P3
    elif p == P_KB and t == 24:
        diag, rc_i, rc_m, rc_f, M4 = kb_diag_24(), KB24_EXT_INIT[:half], KB24_INT[:RP], KB24_EXT_FINAL[4 - half:], M4_P3
    elif p == P_M31 and t == 16:
        diag, rc_i, rc_m, rc_f, M4 = m31_diag_16(), M31_16_EXT_INIT[:half], M31_16_INT[:RP], M31_16_EXT_FINAL[4 - half:], M4_P3
    elif p == P_GOLD and t == 8:
        variant = rec["variant"]
        M4 = M4_HL if variant == "hl" else M4_P3
        diag = HL_DIAG8 if variant == "hl" else P3_DIAG8
        rc_i, rc_m, rc_f = GL8_EXT_INIT[:half], GL8_INT[:RP], GL8_EXT_FINAL[4 - half:]
    else:
        raise ValueError(f"Unknown spec in {wid}")

    M4_inv = mat_inv_mod(M4, p)

    if p in (P_KB, P_M31):
        xs = [[parse_val(v) for v in rec["x_witness"]]]
        ys_exp = [[parse_val(v) for v in rec["y_output"]]]
        if "x_witness_2" in rec:
            xs.append([parse_val(v) for v in rec["x_witness_2"]])
            ys_exp.append([parse_val(v) for v in rec["y_output_2"]])
            assert xs[0] != xs[1], f"{wid}: duplicate witnesses"
        for idx, (x, y_exp) in enumerate(zip(xs, ys_exp)):
            assert len(x) == t and all(0 <= v < p for v in x) and any(v != 0 for v in x)
            y, u_last = permute_with_ulast(x, p, d, diag, rc_i, rc_m, rc_f, M4)
            assert y == y_exp, f"{wid} witness {idx}: y mismatch"
            assert u_last[0] == u_last[4] and u_last[1] == u_last[5], f"{wid}: u_last erasure failed"
            diff_noff = [(y[i] - y[4 + i]) % p for i in range(4)]
            proj_noff = mv(M4_inv, diff_noff, p)
            assert proj_noff[:2] == [0, 0], f"{wid}: C_noFF block-diff projection failed"
            if idx == 0:
                assert proj_noff == [parse_val(v) for v in rec["proj_cnoff"]]
            if "simultaneous_C_noFF_and_C_FF" in mode:
                diff_ff = [((y[i] + x[i]) - (y[4 + i] + x[4 + i])) % p for i in range(4)]
                proj_ff = mv(M4_inv, diff_ff, p)
                assert proj_ff[:2] == [0, 0], f"{wid}: C_FF block-diff projection failed"
                if idx == 0:
                    assert proj_ff == [parse_val(v) for v in rec["proj_cff"]]
        print(
            f"[PASS] {wid:24s} | {rec['instance']} | RF={RF}, RP={RP} | "
            f"deg_X={rec['deg_X']}, deg_R={rec['deg_R']} | {len(xs)} witness(es) | {rec['elapsed_sec']:.2f}s"
        )
    else:
        lam = pow((-2) % P_GOLD, pow(7, -1, P_GOLD - 1), P_GOLD)
        h = [parse_val(v) for v in rec["target_h"]]
        wlist = rec["witnesses"]
        assert len(wlist) >= 1, f"{wid}: no witnesses"
        seen = set()
        for idx, w in enumerate(wlist):
            x = [parse_val(v) for v in w["x"]]
            y_exp = [parse_val(v) for v in w["y"]]
            assert len(x) == 8 and all(0 <= v < P_GOLD for v in x) and any(v != 0 for v in x)
            tx = tuple(x)
            assert tx not in seen, f"{wid}: duplicate witness"
            seen.add(tx)
            y, u_last = permute_with_ulast(x, P_GOLD, 7, diag, rc_i, rc_m, rc_f, M4)
            assert y == y_exp, f"{wid} witness {idx}: y mismatch"
            cff = [(y[i] + x[i]) % P_GOLD for i in range(4)]
            proj = mv(M4_inv, [(cff[i] - h[i]) % P_GOLD for i in range(4)], P_GOLD)
            assert proj == [parse_val(v) for v in w["proj_m4inv_cff_minus_h"]]

            if mode == "full_256bit_C_FF_and_C_noFF_collision_h_star":
                assert len(wlist) >= 2, f"{wid}: expected >= 2 colliding witnesses"
                assert cff == h and y[:4] == [0, 0, 0, 0], f"{wid}: full 256-bit collision check failed"
                for lane in range(4):
                    assert (u_last[4 + lane] - lam * u_last[lane]) % P_GOLD == 0
            elif mode == "128bit_projected_C_FF_and_C_noFF_collision_2d_nullspace":
                assert len(wlist) >= 2, f"{wid}: expected >= 2 distinct witnesses"
                proj_nf = mv(M4_inv, y[:4], P_GOLD)
                assert proj[:2] == [0, 0] and proj_nf[:2] == [0, 0]
                for lane in (0, 1):
                    assert (u_last[4 + lane] - lam * u_last[lane]) % P_GOLD == 0
            elif mode == "128bit_projected_arbitrary_target_C_FF_preimage":
                assert proj[:2] == [0, 0]
                for lane in (0, 1):
                    assert (u_last[4 + lane] - lam * u_last[lane]) % P_GOLD == 0
            else:
                raise ValueError(f"Unknown mode {mode}")
        print(
            f"[PASS] {wid:24s} | {rec['instance']} | RF={RF}, RP={RP} | "
            f"deg_X={rec['deg_X']}, deg_R={rec['deg_R']} | {len(wlist)} witness(es) | {rec['elapsed_sec']:.2f}s"
        )


def main():
    here = pathlib.Path(__file__).resolve().parent
    default_path = here.parent / "data" / "witnesses.json"
    if not default_path.exists():
        default_path = here / "witnesses.json"
    wpath = pathlib.Path(sys.argv[1]) if len(sys.argv) >= 2 else default_path
    print("=" * 88)
    print("PURE-PYTHON BIT-FOR-BIT VERIFIER (UNMODIFIED OFFICIAL PLONKY3 & HORIZENLABS SPECS)")
    print("=" * 88)
    verify_official_kats()
    data = json.loads(wpath.read_text(encoding="utf-8"))
    entries = data["witnesses"]
    print(f"\nVerifying {len(entries)} witness entries from {wpath}...\n")
    for rec in entries:
        verify_entry(rec)
    print("\n" + "=" * 88)
    print(f"ALL {len(entries)} WITNESS ENTRIES + 4 OFFICIAL KATS VERIFIED BIT-FOR-BIT. EXIT 0.")
    print("=" * 88)


if __name__ == "__main__":
    main()

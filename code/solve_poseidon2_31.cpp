// C++17 OpenMP Bivariate Resultant Solver for Official Plonky3 Poseidon2-31
// Supports unmodified Plonky3 KoalaBear (p = 2^31 - 2^24 + 1, d = 3) for t = 16 and t = 24.
// Implements:
//   - Montgomery 31-bit field arithmetic + Radix-2 NTT (2-adicity = 24)
//   - Zero-allocation in-place fused 1-pass Euclidean PRS resultant
//   - Recursive Half-GCD + OpenMP-parallel NTT for fast root-finding
//   - Official Plonky3 bit-for-bit KAT self-test on startup
//   - Closed-form O(1) r_F = 2 (t = 16, pair=(1,2) & C_FF-compatible pair=(2,3))
//     and r_F = 3 (t = 24, pair=(4,5)) forward skips + Theorem 1B block-difference erasure
//
// Author: Chucheng Xiang <xcc2020@mail.ustc.edu.cn> (ORCID: 0009-0000-3310-5528)
// Compile: g++ -O2 -std=c++17 -fopenmp solve_poseidon2_31.cpp -o solve_poseidon2_31

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using u32 = uint32_t;
using u64 = uint64_t;

static constexpr u32 P_KB = 0x7F000001u;       // 2^31 - 2^24 + 1 = 2130706433
static constexpr u32 GEN_KB = 3u;              // Primitive root of F_{P_KB}^*
static constexpr u32 D_INV_KB = 1420470955u;   // 3^{-1} mod (P_KB - 1)
static constexpr u32 P_NEG_INV = 0x7EFFFFFFu;  // -P_KB^{-1} mod 2^32
static constexpr u32 MONT_R = (u32)((1ULL << 32) % P_KB);
static constexpr u32 MONT_R2 = (u32)(((1ULL << 32) % P_KB) * ((1ULL << 32) % P_KB) % P_KB);

static_assert((u32)(P_KB * P_NEG_INV) == 0xFFFFFFFFu, "Montgomery P_NEG_INV mismatch");
static_assert(((u64)3 * D_INV_KB) % (P_KB - 1) == 1, "D_INV_KB mismatch");

// ============================================================================
// KoalaBear Field & Montgomery Arithmetic
// ============================================================================
static inline u32 add_mod(u32 a, u32 b) {
    u32 s = a + b;
    return s >= P_KB ? s - P_KB : s;
}

static inline u32 sub_mod(u32 a, u32 b) {
    return a >= b ? a - b : a + P_KB - b;
}

static inline u32 mul_mod(u32 a, u32 b) {
    return (u32)(((u64)a * b) % P_KB);
}

static inline u32 mont_mul(u32 a, u32 b) {
    u64 t = (u64)a * b;
    u32 m = (u32)t * P_NEG_INV;
    u32 u = (u32)((t + (u64)m * P_KB) >> 32);
    return u >= P_KB ? u - P_KB : u;
}

static inline u32 to_mont(u32 a) {
    return mont_mul(a, MONT_R2);
}

static inline u32 from_mont(u32 a) {
    return mont_mul(a, 1u);
}

static inline u32 mont_pow3(u32 x) {
    return mont_mul(mont_mul(x, x), x);
}

static u32 pow_mod(u32 base, u32 exp) {
    u32 res = MONT_R;
    u32 b = to_mont(base);
    while (exp) {
        if (exp & 1u) res = mont_mul(res, b);
        b = mont_mul(b, b);
        exp >>= 1;
    }
    return from_mont(res);
}

static u32 mont_pow(u32 b, u32 exp) {
    u32 res = MONT_R;
    while (exp) {
        if (exp & 1u) res = mont_mul(res, b);
        b = mont_mul(b, b);
        exp >>= 1;
    }
    return res;
}

static inline u32 inv_mod(u32 a) {
    assert(a != 0);
    return pow_mod(a, P_KB - 2);
}

static inline u32 mont_inv(u32 a) {
    assert(a != 0);
    return mont_pow(a, P_KB - 2);
}

// ============================================================================
// Official Plonky3 Constants (verbatim from Plonky3/Plonky3)
// ============================================================================
static const u32 M4_P3[4][4] = {
    {2, 3, 1, 1},
    {1, 2, 3, 1},
    {1, 1, 2, 3},
    {3, 1, 1, 2}
};

static const u32 KB16_EXT_INIT[4][16] = {
    {0x7EE56A48, 0x11367045, 0x12E41941, 0x7EBBC12B, 0x1970B7D5, 0x662B60E8, 0x3E4990C6, 0x679F91F5,
     0x350813BB, 0x00874AD4, 0x28A0081A, 0x18FA5872, 0x5F25B071, 0x5E5D5998, 0x5E6FD3E7, 0x5B2E2660},
    {0x6F1837BF, 0x3FE6182B, 0x1EDD7AC5, 0x57470D00, 0x43D486D5, 0x1982C70F, 0x0EA53AF9, 0x61D6165B,
     0x51639C00, 0x2DEC352C, 0x2950E531, 0x2D2CB947, 0x08256CEF, 0x1A0109F6, 0x1F51FAF3, 0x5CEF1C62},
    {0x3D65E50E, 0x33D91626, 0x133D5A1E, 0x0FF49B0D, 0x38900CD1, 0x2C22CC3F, 0x28852BB2, 0x06C65A02,
     0x7B2CF7BC, 0x68016E1A, 0x15E16BC0, 0x5248149A, 0x6DD212A0, 0x18D6830A, 0x5001BE82, 0x64DAC34E},
    {0x5902B287, 0x426583A0, 0x0C921632, 0x3FE028A5, 0x245F8E49, 0x43BB297E, 0x7873DBD9, 0x3CC987DF,
     0x286BB4CE, 0x640A8DCD, 0x512A8E36, 0x03A4CF55, 0x481837A2, 0x03D6DA84, 0x73726AC7, 0x760E7FDF}
};

static const u32 KB16_EXT_FINAL[4][16] = {
    {0x43E7DC24, 0x259A5D61, 0x27E85A3B, 0x1B9133FA, 0x343E5628, 0x485CD4C2, 0x16E269F5, 0x165B60C6,
     0x25F683D9, 0x124F81F9, 0x174331F9, 0x77344DC5, 0x5A821DBA, 0x5FC4177F, 0x54153BF5, 0x5E3F1194},
    {0x3BDBF191, 0x088C84A3, 0x68256C9B, 0x3C90BBC6, 0x6846166A, 0x03F4238D, 0x463335FB, 0x5E3D3551,
     0x6E59AE6F, 0x32D06CC0, 0x596293F3, 0x6C87EDB2, 0x08FC60B5, 0x34BCCA80, 0x24F007F3, 0x62731C6F},
    {0x1E1DB6C6, 0x0CA409BB, 0x585C1E78, 0x56E94EDC, 0x16D22734, 0x18E11467, 0x7B2C3730, 0x770075E4,
     0x35D1B18C, 0x22BE3DB5, 0x4FB1FBB7, 0x477CB3ED, 0x7D5311C6, 0x5B62AE7D, 0x559C5FA8, 0x77F15048},
    {0x3211570B, 0x490FEF6A, 0x77EC311F, 0x2247171B, 0x4E0AC711, 0x2EDF69C9, 0x3B5A8850, 0x65809421,
     0x5619B4AA, 0x362019A7, 0x6BF9D4ED, 0x5B413DFF, 0x617E181E, 0x5E7AB57B, 0x33AD7833, 0x3466C7CA}
};

static const u32 KB16_INT[20] = {
    0x54DFEB5D, 0x7D40AFD6, 0x722CB316, 0x106A4573, 0x45A7CCDB, 0x44061375, 0x154077A5, 0x45744FAA,
    0x4EB5E5EE, 0x3794E83F, 0x47C7093C, 0x5694903C, 0x69CB6299, 0x373DF84C, 0x46A0DF58, 0x46B8758A,
    0x3241EBCB, 0x0B09D233, 0x1AF42357, 0x1E66CEC2
};

static const u32 KB24_EXT_INIT[4][24] = {
    {0x1D0939DC, 0x6D050F8D, 0x628058AD, 0x2681385D, 0x3E3C62BE, 0x032CFAD8, 0x5A91BA3C, 0x015A56E6,
     0x696B889C, 0x0DBCD780, 0x5881B5C9, 0x2A076F2E, 0x55393055, 0x6513A085, 0x547AC78F, 0x4281C5B8,
     0x3E7A3F6C, 0x34562C19, 0x2C04E679, 0x0ED78234, 0x5F7A1AA9, 0x0177640E, 0x0EA4F8D1, 0x15BE7692},
    {0x6EAFDD62, 0x71A572C6, 0x72416F0A, 0x31CE1AD3, 0x2136A0CF, 0x1507C0EB, 0x1EB6E07A, 0x3A0CCF7B,
     0x38E4BF31, 0x44128286, 0x6B05E976, 0x244A9B92, 0x6E4B32A8, 0x78EE2496, 0x4761115B, 0x3D3A7077,
     0x75D3C670, 0x396A2475, 0x26DD00B4, 0x7DF50F59, 0x0CB922DF, 0x0568B190, 0x5BD3FCD6, 0x1351F58E},
    {0x52191B5F, 0x119171B8, 0x1E8BB727, 0x27D21F26, 0x36146613, 0x1EE817A2, 0x71ABE84E, 0x44B88070,
     0x5DC04410, 0x2AEAA2F6, 0x2B7BB311, 0x6906884D, 0x0522E053, 0x0C45A214, 0x1B016998, 0x479B1052,
     0x3ACC89BE, 0x0776021A, 0x7A34A1F5, 0x70F87911, 0x2CAF9D9E, 0x026AFF1B, 0x2C42468E, 0x67726B45},
    {0x09B6F53C, 0x73D76589, 0x5793EEB0, 0x29E720F3, 0x75FC8BDF, 0x4C2FAE0E, 0x20B41DB3, 0x7E491510,
     0x2CADEF18, 0x57FC24D6, 0x4D1ADE4A, 0x36BF8E3C, 0x3511B63C, 0x64D8476F, 0x732BA706, 0x46634978,
     0x0521C17C, 0x5EE69212, 0x3559CBA9, 0x2B33DF89, 0x653538D6, 0x5FDE8344, 0x4091605D, 0x2933BDDE}
};

static const u32 KB24_EXT_FINAL[4][24] = {
    {0x7D232359, 0x389D82F9, 0x259B2E6C, 0x45A94DEF, 0x0D497380, 0x5B049135, 0x3C268399, 0x78FEB2F9,
     0x300A3EEC, 0x505165BB, 0x20300973, 0x2327C081, 0x1A45A2F4, 0x5B32EA2E, 0x2D5D1A70, 0x053E613E,
     0x5433E39F, 0x495529F0, 0x1EAA1AA9, 0x578F572A, 0x698EDE71, 0x5A0F9DBA, 0x398A2E96, 0x0C7B2925},
    {0x2E6B9564, 0x026B00DE, 0x7644C1E9, 0x5C23D0BD, 0x3470B5EF, 0x6013CF3A, 0x48747288, 0x13B7A543,
     0x3EAEBD44, 0x0004E60C, 0x1E8363A2, 0x2343259A, 0x69DA0C2A, 0x06E3E4C4, 0x1095018E, 0x0DEEA348,
     0x1F4C5513, 0x4F9A3A98, 0x3179112B, 0x524ABB1F, 0x21615BA2, 0x23AB4065, 0x1202A1D1, 0x21D25B83},
    {0x6ED17C2F, 0x391E6B09, 0x5E4ED894, 0x6A2F58F2, 0x5D980D70, 0x3FA48C5E, 0x1F6366F7, 0x63540F5F,
     0x6A8235ED, 0x14C12A78, 0x6EDDE1C9, 0x58CE1C22, 0x718588BB, 0x334313AD, 0x7478DBC7, 0x647AD52F,
     0x39E82049, 0x6FEE146A, 0x082C2F24, 0x1F093015, 0x30173C18, 0x53F70C0D, 0x6028AB0C, 0x2F47A1EE},
    {0x26A6780E, 0x3540BC83, 0x1812B49F, 0x5149C827, 0x631DD925, 0x001F2DEA, 0x7DC05194, 0x3789672E,
     0x7CABF72E, 0x242DBE2F, 0x0B07A51D, 0x38653650, 0x50785C4E, 0x60E8A7E0, 0x07464338, 0x3482D6E1,
     0x08A69F1E, 0x3F2AFF24, 0x5814C30D, 0x13FECAB2, 0x61CB291A, 0x68C8226F, 0x5C757EEA, 0x289B4E1E}
};

static const u32 KB24_INT[23] = {
    0x1395D4CA, 0x5DBAC049, 0x51FC2727, 0x13407399, 0x39AC6953, 0x45E8726C, 0x75A7311C, 0x599F82C9,
    0x702CF13B, 0x026B8955, 0x44E09BBC, 0x2211207F, 0x5128B4E3, 0x591C41AF, 0x674F5C68, 0x3981D0D3,
    0x2D82F898, 0x707CD267, 0x3B4CCA45, 0x2AD0DC3C, 0x0CB79B37, 0x23F2F4E8, 0x3DE4E739
};

static std::array<u32, 16> make_kb16_diag() {
    auto inv2k = [](int k) { return inv_mod(1u << k); };
    return {
        P_KB - 2, 1, 2, inv2k(1), 3, 4, P_KB - inv2k(1), P_KB - 3,
        P_KB - 4, inv2k(8), inv2k(3), inv2k(24),
        P_KB - inv2k(8), P_KB - inv2k(3), P_KB - inv2k(4), P_KB - inv2k(24)
    };
}

static std::array<u32, 24> make_kb24_diag() {
    auto inv2k = [](int k) { return inv_mod(1u << k); };
    return {
        P_KB - 2, 1, 2, inv2k(1), 3, 4, P_KB - inv2k(1), P_KB - 3,
        P_KB - 4, inv2k(8), inv2k(2), inv2k(3), inv2k(4), inv2k(5), inv2k(6), inv2k(24),
        P_KB - inv2k(8), P_KB - inv2k(3), P_KB - inv2k(4), P_KB - inv2k(5),
        P_KB - inv2k(6), P_KB - inv2k(7), P_KB - inv2k(9), P_KB - inv2k(24)
    };
}

// ============================================================================
// Small Linear Algebra (canonical representation)
// ============================================================================
using Vec4 = std::array<u32, 4>;
using Mat4 = std::array<std::array<u32, 4>, 4>;

static Vec4 mv4(const Mat4& M, const Vec4& v) {
    Vec4 out{};
    for (int i = 0; i < 4; ++i) {
        u32 acc = 0;
        for (int j = 0; j < 4; ++j) acc = add_mod(acc, mul_mod(M[i][j], v[j]));
        out[i] = acc;
    }
    return out;
}

static Mat4 mm4(const Mat4& A, const Mat4& B) {
    Mat4 C{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            u32 acc = 0;
            for (int k = 0; k < 4; ++k) acc = add_mod(acc, mul_mod(A[i][k], B[k][j]));
            C[i][j] = acc;
        }
    return C;
}

static std::vector<std::vector<u32>> mat_inv(std::vector<std::vector<u32>> M) {
    int n = (int)M.size();
    std::vector<std::vector<u32>> A(n, std::vector<u32>(2 * n, 0));
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) A[i][j] = M[i][j] % P_KB;
        A[i][n + i] = 1;
    }
    for (int c = 0; c < n; ++c) {
        int piv = c;
        while (piv < n && A[piv][c] == 0) ++piv;
        assert(piv < n);
        if (piv != c) std::swap(A[c], A[piv]);
        u32 iv = inv_mod(A[c][c]);
        for (int j = 0; j < 2 * n; ++j) A[c][j] = mul_mod(A[c][j], iv);
        for (int r = 0; r < n; ++r) {
            if (r != c && A[r][c]) {
                u32 f = A[r][c];
                for (int j = 0; j < 2 * n; ++j)
                    A[r][j] = sub_mod(A[r][j], mul_mod(f, A[c][j]));
            }
        }
    }
    std::vector<std::vector<u32>> invM(n, std::vector<u32>(n));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            invM[i][j] = A[i][n + j];
    return invM;
}

static Mat4 get_M4() {
    Mat4 M{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            M[i][j] = M4_P3[i][j];
    return M;
}

static Mat4 get_M4_inv() {
    std::vector<std::vector<u32>> M(4, std::vector<u32>(4));
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            M[i][j] = M4_P3[i][j];
    auto invM = mat_inv(M);
    Mat4 out{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            out[i][j] = invM[i][j];
    return out;
}

// ============================================================================
// Fast Plonky3 Poseidon2-31 Linear Layers (works in Montgomery OR canonical!)
// ============================================================================
static inline void apply_mat4_p3_fast(u32& x0, u32& x1, u32& x2, u32& x3) {
    u32 t01 = add_mod(x0, x1);
    u32 t23 = add_mod(x2, x3);
    u32 t0123 = add_mod(t01, t23);
    u32 t01123 = add_mod(t0123, x1);
    u32 t01233 = add_mod(t0123, x3);
    u32 y3 = add_mod(t01233, add_mod(x0, x0));
    u32 y1 = add_mod(t01123, add_mod(x2, x2));
    u32 y0 = add_mod(t01123, t01);
    u32 y2 = add_mod(t01233, t23);
    x0 = y0; x1 = y1; x2 = y2; x3 = y3;
}

template <int T>
static inline void mds_light_fast(std::array<u32, T>& s) {
    for (int b = 0; b < T; b += 4)
        apply_mat4_p3_fast(s[b], s[b + 1], s[b + 2], s[b + 3]);
    u32 sums[4] = {0, 0, 0, 0};
    for (int b = 0; b < T; b += 4) {
        sums[0] = add_mod(sums[0], s[b]);
        sums[1] = add_mod(sums[1], s[b + 1]);
        sums[2] = add_mod(sums[2], s[b + 2]);
        sums[3] = add_mod(sums[3], s[b + 3]);
    }
    for (int b = 0; b < T; b += 4) {
        s[b]     = add_mod(s[b],     sums[0]);
        s[b + 1] = add_mod(s[b + 1], sums[1]);
        s[b + 2] = add_mod(s[b + 2], sums[2]);
        s[b + 3] = add_mod(s[b + 3], sums[3]);
    }
}

// diag_mont is in Montgomery form; state s is in Montgomery form
template <int T>
static inline void internal_linear_mont(std::array<u32, T>& s, const std::array<u32, T>& diag_mont) {
    u32 tot = 0;
    for (int i = 0; i < T; ++i) tot = add_mod(tot, s[i]);
    for (int i = 0; i < T; ++i) s[i] = add_mod(tot, mont_mul(diag_mont[i], s[i]));
}

// Full official permutation (canonical in -> canonical out) for KAT & verification
template <int T>
static std::array<u32, T> permute_official(
    const std::array<u32, T>& inp,
    int RF, int RP,
    const std::array<u32, T>& diag_canon,
    const u32 rc_init[][T],
    const u32* rc_int,
    const u32 rc_final[][T]
) {
    int half = RF / 2;
    std::array<u32, T> s, diag_m;
    for (int i = 0; i < T; ++i) {
        s[i] = to_mont(inp[i] % P_KB);
        diag_m[i] = to_mont(diag_canon[i]);
    }
    mds_light_fast<T>(s);
    for (int r = 0; r < half; ++r) {
        for (int i = 0; i < T; ++i) s[i] = mont_pow3(add_mod(s[i], to_mont(rc_init[r][i])));
        mds_light_fast<T>(s);
    }
    for (int r = 0; r < RP; ++r) {
        s[0] = mont_pow3(add_mod(s[0], to_mont(rc_int[r])));
        internal_linear_mont<T>(s, diag_m);
    }
    for (int r = 4 - half; r < 4; ++r) {
        for (int i = 0; i < T; ++i) s[i] = mont_pow3(add_mod(s[i], to_mont(rc_final[r][i])));
        mds_light_fast<T>(s);
    }
    std::array<u32, T> out;
    for (int i = 0; i < T; ++i) out[i] = from_mont(s[i]);
    return out;
}

// ============================================================================
// Radix-2 NTT (Montgomery domain!) with OpenMP parallelization for large sizes
// ============================================================================
struct NTTPlanMont {
    int n;
    std::vector<u32> roots_fwd; // Montgomery form
    std::vector<u32> roots_inv; // Montgomery form
    u32 n_inv_m;                // Montgomery form

    explicit NTTPlanMont(int size) : n(size) {
        assert((size & (size - 1)) == 0 && size >= 2);
        n_inv_m = to_mont(inv_mod((u32)size));
        u32 w = to_mont(pow_mod(GEN_KB, (P_KB - 1) / (u32)size));
        u32 winv = mont_inv(w);
        roots_fwd.resize(size);
        roots_inv.resize(size);
        roots_fwd[0] = roots_inv[0] = MONT_R;
        for (int i = 1; i < size; ++i) {
            roots_fwd[i] = mont_mul(roots_fwd[i - 1], w);
            roots_inv[i] = mont_mul(roots_inv[i - 1], winv);
        }
    }

    void ntt(u32* a, bool invert, bool parallel = false) const {
        for (int i = 1, j = 0; i < n; ++i) {
            int bit = n >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) std::swap(a[i], a[j]);
        }
        const u32* rtab = invert ? roots_inv.data() : roots_fwd.data();
        for (int len = 2; len <= n; len <<= 1) {
            int half = len >> 1;
            int step = n / len;
            if (parallel && n >= 65536 && (n / len) >= 64) {
                #pragma omp parallel for schedule(static)
                for (int i = 0; i < n; i += len) {
                    for (int j = 0; j < half; ++j) {
                        u32 u = a[i + j];
                        u32 v = mont_mul(a[i + j + half], rtab[j * step]);
                        a[i + j] = add_mod(u, v);
                        a[i + j + half] = sub_mod(u, v);
                    }
                }
            } else if (parallel && n >= 65536 && half >= 4096) {
                for (int i = 0; i < n; i += len) {
                    #pragma omp parallel for schedule(static)
                    for (int j = 0; j < half; ++j) {
                        u32 u = a[i + j];
                        u32 v = mont_mul(a[i + j + half], rtab[j * step]);
                        a[i + j] = add_mod(u, v);
                        a[i + j + half] = sub_mod(u, v);
                    }
                }
            } else {
                for (int i = 0; i < n; i += len) {
                    for (int j = 0; j < half; ++j) {
                        u32 u = a[i + j];
                        u32 v = mont_mul(a[i + j + half], rtab[j * step]);
                        a[i + j] = add_mod(u, v);
                        a[i + j + half] = sub_mod(u, v);
                    }
                }
            }
        }
        if (invert) {
            if (parallel && n >= 65536) {
                #pragma omp parallel for schedule(static)
                for (int i = 0; i < n; ++i) a[i] = mont_mul(a[i], n_inv_m);
            } else {
                for (int i = 0; i < n; ++i) a[i] = mont_mul(a[i], n_inv_m);
            }
        }
    }

    void ntt(std::vector<u32>& a, bool invert, bool parallel = false) const {
        ntt(a.data(), invert, parallel);
    }
};

// Cached NTT plans (Montgomery domain)
static const NTTPlanMont& get_ntt_plan(int sz) {
    static std::vector<std::unique_ptr<NTTPlanMont>> cache(25);
    int lg = 0;
    while ((1 << lg) < sz) ++lg;
    assert((1 << lg) == sz && lg <= 24);
    if (!cache[lg]) cache[lg] = std::make_unique<NTTPlanMont>(sz);
    return *cache[lg];
}

// ============================================================================
// Polynomial Arithmetic over F_{P_KB} (ALL coefficients in Montgomery form!)
// ============================================================================
using Poly = std::vector<u32>;

static inline void trim(Poly& a) {
    while (!a.empty() && a.back() == 0) a.pop_back();
}

static Poly poly_add(const Poly& a, const Poly& b) {
    size_t n = std::max(a.size(), b.size());
    Poly r(n, 0);
    for (size_t i = 0; i < n; ++i) {
        u32 av = i < a.size() ? a[i] : 0;
        u32 bv = i < b.size() ? b[i] : 0;
        r[i] = add_mod(av, bv);
    }
    trim(r);
    return r;
}

static Poly poly_sub(const Poly& a, const Poly& b) {
    size_t n = std::max(a.size(), b.size());
    Poly r(n, 0);
    for (size_t i = 0; i < n; ++i) {
        u32 av = i < a.size() ? a[i] : 0;
        u32 bv = i < b.size() ? b[i] : 0;
        r[i] = sub_mod(av, bv);
    }
    trim(r);
    return r;
}

static Poly poly_neg(const Poly& a) {
    Poly r(a.size());
    for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] ? P_KB - a[i] : 0;
    return r;
}

static Poly poly_mul(const Poly& a, const Poly& b, bool parallel = false) {
    if (a.empty() || b.empty()) return {};
    size_t need = a.size() + b.size() - 1;
    if (std::min(a.size(), b.size()) <= 64) {
        Poly r(need, 0);
        for (size_t i = 0; i < a.size(); ++i) {
            u32 ai = a[i];
            if (!ai) continue;
            for (size_t j = 0; j < b.size(); ++j)
                r[i + j] = add_mod(r[i + j], mont_mul(ai, b[j]));
        }
        trim(r);
        return r;
    }
    int sz = 1;
    while ((size_t)sz < need) sz <<= 1;
    const auto& plan = get_ntt_plan(sz);
    Poly fa(sz, 0), fb(sz, 0);
    std::copy(a.begin(), a.end(), fa.begin());
    std::copy(b.begin(), b.end(), fb.begin());
    plan.ntt(fa, false, parallel);
    plan.ntt(fb, false, parallel);
    if (parallel && sz >= 65536) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < sz; ++i) fa[i] = mont_mul(fa[i], fb[i]);
    } else {
        for (int i = 0; i < sz; ++i) fa[i] = mont_mul(fa[i], fb[i]);
    }
    plan.ntt(fa, true, parallel);
    fa.resize(need);
    trim(fa);
    return fa;
}

static Poly poly_inv_series(const Poly& f, size_t k, bool parallel = false) {
    Poly g = {mont_inv(f[0])};
    u32 two_m = to_mont(2);
    for (size_t m = 1; m < k; m <<= 1) {
        size_t m2 = std::min(2 * m, k);
        Poly f_trunc(std::min(f.size(), m2));
        for (size_t i = 0; i < f_trunc.size(); ++i) f_trunc[i] = f[i];
        Poly fg = poly_mul(f_trunc, g, parallel);
        fg.resize(m2, 0);
        for (size_t i = 0; i < m2; ++i) fg[i] = fg[i] ? P_KB - fg[i] : 0;
        fg[0] = add_mod(fg[0], two_m);
        g = poly_mul(g, fg, parallel);
        if (g.size() > m2) g.resize(m2);
    }
    g.resize(k, 0);
    return g;
}

static std::pair<Poly, Poly> poly_divmod_schoolbook(Poly a, const Poly& b) {
    trim(a);
    assert(!b.empty());
    size_t db = b.size() - 1;
    if (a.size() <= db) return {{}, a};
    u32 ilb = mont_inv(b.back());
    Poly q(a.size() - db, 0);
    while (a.size() > db) {
        u32 c = mont_mul(a.back(), ilb);
        size_t sh = a.size() - 1 - db;
        q[sh] = c;
        for (size_t i = 0; i <= db; ++i)
            a[sh + i] = sub_mod(a[sh + i], mont_mul(c, b[i]));
        trim(a);
    }
    trim(q);
    return {q, a};
}

static std::pair<Poly, Poly> poly_divmod(const Poly& a, const Poly& b, bool parallel = false) {
    assert(!b.empty());
    if (a.size() < b.size()) return {{}, a};
    size_t db = b.size() - 1;
    size_t qlen = a.size() - db;
    if (db <= 64 || qlen <= 64) return poly_divmod_schoolbook(a, b);
    Poly rev_a(qlen), rev_b(std::min(b.size(), qlen));
    size_t da = a.size() - 1;
    for (size_t i = 0; i < qlen; ++i) rev_a[i] = a[da - i];
    for (size_t i = 0; i < rev_b.size(); ++i) rev_b[i] = b[db - i];
    Poly inv_rb = poly_inv_series(rev_b, qlen, parallel);
    Poly q_rev = poly_mul(rev_a, inv_rb, parallel);
    q_rev.resize(qlen, 0);
    Poly q(q_rev.rbegin(), q_rev.rend());
    trim(q);
    Poly qb = poly_mul(q, b, parallel);
    Poly r = poly_sub(a, qb);
    return {q, r};
}

// ============================================================================
// Recursive Half-GCD (O(D log^2 D)) in Montgomery Domain
// ============================================================================
struct PolyMat2 {
    Poly a, b, c, d; // [[a, b], [c, d]]
};

static PolyMat2 mat2_mul(const PolyMat2& L, const PolyMat2& R, bool par) {
    return {
        poly_add(poly_mul(L.a, R.a, par), poly_mul(L.b, R.c, par)),
        poly_add(poly_mul(L.a, R.b, par), poly_mul(L.b, R.d, par)),
        poly_add(poly_mul(L.c, R.a, par), poly_mul(L.d, R.c, par)),
        poly_add(poly_mul(L.c, R.b, par), poly_mul(L.d, R.d, par))
    };
}

static std::pair<Poly, Poly> mat2_apply(const PolyMat2& M, const Poly& u, const Poly& v, bool par) {
    return {
        poly_add(poly_mul(M.a, u, par), poly_mul(M.b, v, par)),
        poly_add(poly_mul(M.c, u, par), poly_mul(M.d, v, par))
    };
}

static Poly poly_shift_right(const Poly& f, size_t k) {
    if (f.size() <= k) return {};
    return Poly(f.begin() + k, f.end());
}

static PolyMat2 hgcd(Poly a, Poly b, bool par = false) {
    assert(a.size() > b.size());
    size_t m = (a.size() - 1 + 1) / 2; // ceil(deg(a) / 2)
    if (b.empty() || b.size() - 1 < m) {
        return {{MONT_R}, {}, {}, {MONT_R}};
    }
    if (a.size() <= 192) {
        PolyMat2 M = {{MONT_R}, {}, {}, {MONT_R}};
        while (!b.empty() && b.size() - 1 >= m) {
            auto [q, r] = poly_divmod_schoolbook(a, b);
            PolyMat2 step = {{}, {MONT_R}, {MONT_R}, poly_neg(q)};
            M = mat2_mul(step, M, false);
            a = std::move(b);
            b = std::move(r);
        }
        return M;
    }
    PolyMat2 M1 = hgcd(poly_shift_right(a, m), poly_shift_right(b, m), par);
    auto [a1, b1] = mat2_apply(M1, a, b, par);
    if (b1.empty() || b1.size() - 1 < m) return M1;
    auto [q, r] = poly_divmod(a1, b1, par);
    PolyMat2 step = {{}, {MONT_R}, {MONT_R}, poly_neg(q)};
    PolyMat2 M_mid = mat2_mul(step, M1, par);
    if (r.empty() || r.size() - 1 < m) return M_mid;
    size_t l = 2 * m - (b1.size() - 1);
    PolyMat2 M2 = hgcd(poly_shift_right(b1, l), poly_shift_right(r, l), par);
    return mat2_mul(M2, M_mid, par);
}

static Poly poly_gcd_fast(Poly a, Poly b, bool par = false) {
    trim(a); trim(b);
    if (a.size() < b.size()) std::swap(a, b);
    while (!b.empty()) {
        if (b.size() <= 256 || a.size() == b.size() || a.size() - b.size() > a.size() / 4) {
            auto [q, r] = poly_divmod(a, b, par);
            a = std::move(b);
            b = std::move(r);
        } else {
            PolyMat2 M = hgcd(a, b, par);
            auto [na, nb] = mat2_apply(M, a, b, par);
            a = std::move(na);
            b = std::move(nb);
            if (!b.empty()) {
                auto [q, r] = poly_divmod(a, b, par);
                a = std::move(b);
                b = std::move(r);
            }
        }
    }
    if (!a.empty()) {
        u32 il = mont_inv(a.back());
        for (u32& c : a) c = mont_mul(c, il);
    }
    return a;
}

struct FastPolyMod {
    Poly m;
    Poly inv_rev;
    size_t d;

    explicit FastPolyMod(Poly mod_in, bool par = false) {
        trim(mod_in);
        assert(mod_in.size() >= 2);
        u32 il = mont_inv(mod_in.back());
        for (u32& c : mod_in) c = mont_mul(c, il);
        m = std::move(mod_in);
        d = m.size() - 1;
        Poly rev_m(m.rbegin(), m.rend());
        inv_rev = poly_inv_series(rev_m, d, par);
    }

    Poly reduce(const Poly& a, bool par = false) const {
        if (a.size() <= d) {
            Poly r = a;
            trim(r);
            return r;
        }
        if (d <= 64) return poly_divmod_schoolbook(a, m).second;
        size_t n = a.size() - 1;
        size_t qlen = n - d + 1;
        Poly rev_a(qlen);
        for (size_t i = 0; i < qlen; ++i) rev_a[i] = a[n - i];
        Poly inv_t;
        if (qlen <= inv_rev.size()) {
            inv_t.assign(inv_rev.begin(), inv_rev.begin() + qlen);
        } else {
            inv_t = poly_inv_series(Poly(m.rbegin(), m.rend()), qlen, par);
        }
        Poly q_rev = poly_mul(rev_a, inv_t, par);
        q_rev.resize(qlen, 0);
        Poly q(q_rev.rbegin(), q_rev.rend());
        trim(q);
        Poly qm = poly_mul(q, m, par);
        return poly_sub(a, qm);
    }
};

static Poly poly_pow_mod(Poly base, u32 exp, const FastPolyMod& fm, bool par = false) {
    Poly res = {MONT_R};
    base = fm.reduce(base, par);
    while (exp) {
        if (exp & 1u) res = fm.reduce(poly_mul(res, base, par), par);
        exp >>= 1;
        if (exp) base = fm.reduce(poly_mul(base, base, par), par);
    }
    return res;
}

// Finds all distinct canonical roots in F_{P_KB} of Montgomery-form polynomial f
static std::vector<u32> find_roots_fp_mont(Poly f, bool par = true) {
    trim(f);
    if (f.size() <= 1) return {};
    FastPolyMod fm(f, par);
    Poly xp = poly_pow_mod({0, MONT_R}, P_KB, fm, par);
    Poly g = poly_gcd_fast(fm.m, poly_sub(xp, {0, MONT_R}), par);
    if (g.size() <= 1) return {};

    std::vector<u32> roots;
    std::vector<Poly> stack = {g};
    std::mt19937 rng(20261222u);
    while (!stack.empty()) {
        Poly h = std::move(stack.back());
        stack.pop_back();
        size_t dh = h.size() - 1;
        if (dh == 0) continue;
        if (dh == 1) {
            u32 r_m = h[0] ? P_KB - h[0] : 0;
            roots.push_back(from_mont(r_m));
            continue;
        }
        bool p_sub = par && (dh >= 2048);
        FastPolyMod fmh(h, p_sub);
        while (true) {
            u32 a = to_mont(rng() % P_KB);
            Poly t = poly_pow_mod({a, MONT_R}, (P_KB - 1) >> 1, fmh, p_sub);
            Poly d = poly_gcd_fast(fmh.m, poly_sub(t, {MONT_R}), p_sub);
            if (d.size() >= 2 && d.size() - 1 < dh) {
                auto [q, rem] = poly_divmod(fmh.m, d, p_sub);
                assert(rem.empty());
                stack.push_back(std::move(d));
                stack.push_back(std::move(q));
                break;
            }
        }
    }
    std::sort(roots.begin(), roots.end());
    roots.erase(std::unique(roots.begin(), roots.end()), roots.end());
    return roots;
}

// ============================================================================
// Ultra-Fast Zero-Allocation In-Place Fused 1-Pass PRS Resultant (Montgomery!)
// ============================================================================
static u32 poly_resultant_mont_inplace(u32* A, int da, u32* B, int db) {
    while (da >= 0 && A[da] == 0) --da;
    while (db >= 0 && B[db] == 0) --db;
    if (da < 0 || db < 0) return 0;
    u32 res = MONT_R;
    while (true) {
        if (db == 0) return mont_mul(res, mont_pow(B[0], (u32)da));
        if (da == 0) return mont_mul(res, mont_pow(A[0], (u32)db));
        if (da < db) {
            if ((da & 1) && (db & 1)) res = res ? P_KB - res : 0;
            std::swap(A, B);
            std::swap(da, db);
        }
        u32 lb = B[db];
        u32 ilb = mont_inv(lb);
        int orig_da = da;
        if (da == db + 1) {
            // Generic fused 1-pass reduction (saves 50% memory traffic)
            u32 c1 = mont_mul(A[db + 1], ilb);
            u32 a_mid_db = sub_mod(A[db], mont_mul(c1, B[db - 1]));
            u32 c0 = mont_mul(a_mid_db, ilb);
            A[0] = sub_mod(A[0], mont_mul(c0, B[0]));
            for (int i = 1; i < db; ++i) {
                u32 t = add_mod(mont_mul(c1, B[i - 1]), mont_mul(c0, B[i]));
                A[i] = sub_mod(A[i], t);
            }
            da = db - 1;
            while (da >= 0 && A[da] == 0) --da;
        } else {
            while (da >= db) {
                u32 c = mont_mul(A[da], ilb);
                int sh = da - db;
                for (int i = 0; i < db; ++i)
                    A[sh + i] = sub_mod(A[sh + i], mont_mul(c, B[i]));
                A[da] = 0;
                --da;
                while (da >= 0 && A[da] == 0) --da;
            }
        }
        if (da < 0) return 0;
        if ((orig_da & 1) && (db & 1)) res = res ? P_KB - res : 0;
        int diff = orig_da - da;
        if (diff == 1) res = mont_mul(res, lb);
        else if (diff == 2) res = mont_mul(res, mont_mul(lb, lb));
        else res = mont_mul(res, mont_pow(lb, (u32)diff));
        std::swap(A, B);
        std::swap(da, db);
    }
}

// ============================================================================
// KoalaBear t = 16 Closed-Form r_F = 2 Forward Skip (pair=(1,2) or pair=(2,3))
// ============================================================================
struct KB16Skip {
    int pair_a, pair_b, o0, o1;
    std::array<Vec4, 4> U;
    Vec4 a_a, b_a;
    Vec4 w_o0_m, w_o1_m; // post-E1 S-box constants in Montgomery form
    Mat4 M4_inv;

    static KB16Skip build(const Vec4& S0, int a, int b) {
        KB16Skip sk;
        sk.pair_a = a; sk.pair_b = b;
        int others[2], oi = 0;
        for (int i = 0; i < 4; ++i) if (i != a && i != b) others[oi++] = i;
        sk.o0 = others[0]; sk.o1 = others[1];

        Mat4 M4 = get_M4();
        sk.M4_inv = get_M4_inv();

        auto C0 = [&](int blk, int lane) { return KB16_EXT_INIT[0][4 * blk + lane]; };
        auto C1 = [&](int blk, int lane) { return KB16_EXT_INIT[1][4 * blk + lane]; };

        u32 inv2 = inv_mod(2);
        Vec4 neg_c1_sum{};
        for (int i = 0; i < 4; ++i)
            neg_c1_sum[i] = mul_mod(sub_mod(0, add_mod(C1(a, i), C1(b, i))), inv2);
        Vec4 sum_S = mv4(sk.M4_inv, neg_c1_sum);

        Vec4 S_o0 = S0, S_o1{};
        for (int i = 0; i < 4; ++i) S_o1[i] = sub_mod(sum_S[i], S_o0[i]);

        Vec4 a_o0{}, a_o1{}, r_o0{}, r_a{}, r_o1{};
        for (int i = 0; i < 4; ++i) {
            a_o0[i] = pow_mod(S_o0[i], D_INV_KB);
            a_o1[i] = pow_mod(S_o1[i], D_INV_KB);
            r_o0[i] = sub_mod(a_o0[i], C0(sk.o0, i));
            r_a[i]  = sub_mod(0, add_mod(C0(a, i), C0(b, i)));
            r_o1[i] = sub_mod(a_o1[i], C0(sk.o1, i));
        }

        auto B_inv = mat_inv({{2, 1, 1}, {2, 3, 2}, {1, 1, 2}});
        Vec4 W_o0{}, W_a{}, W_o1{};
        for (int i = 0; i < 4; ++i) {
            u32 rhs[3] = {r_o0[i], r_a[i], r_o1[i]};
            u32 sol[3] = {0, 0, 0};
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    sol[r] = add_mod(sol[r], mul_mod(B_inv[r][c], rhs[c]));
            W_o0[i] = sol[0]; W_a[i] = sol[1]; W_o1[i] = sol[2];
        }
        sk.U = {};
        sk.U[sk.o0] = mv4(sk.M4_inv, W_o0);
        sk.U[a]     = mv4(sk.M4_inv, W_a);
        sk.U[sk.o1] = mv4(sk.M4_inv, W_o1);

        Vec4 V0{};
        for (int i = 0; i < 4; ++i) {
            V0[i] = add_mod(add_mod(W_o0[i], W_a[i]), W_o1[i]);
            sk.a_a[i] = add_mod(add_mod(W_a[i], V0[i]), C0(a, i));
        }
        Vec4 V1 = mv4(M4, sum_S);
        for (int i = 0; i < 4; ++i) sk.b_a[i] = add_mod(V1[i], C1(a, i));

        Vec4 M4_So0 = mv4(M4, S_o0);
        Vec4 M4_So1 = mv4(M4, S_o1);
        for (int i = 0; i < 4; ++i) {
            u32 bo0 = add_mod(add_mod(M4_So0[i], V1[i]), C1(sk.o0, i));
            u32 bo1 = add_mod(add_mod(M4_So1[i], V1[i]), C1(sk.o1, i));
            sk.w_o0_m[i] = to_mont(pow_mod(bo0, 3));
            sk.w_o1_m[i] = to_mont(pow_mod(bo1, 3));
        }
        return sk;
    }

    // Build C_FF-compatible S0 for pair=(2,3) such that (M4^{-1}(U_0 - U_1))[0:2] == [t0, t1]
    static bool find_cff_S0(u32 t0, u32 t1, u32 seed, Vec4& S0_out) {
        Mat4 M4_inv = get_M4_inv();
        Mat4 M4_inv2 = mm4(M4_inv, M4_inv);
        auto sub22_inv = mat_inv({{M4_inv2[0][2], M4_inv2[0][3]}, {M4_inv2[1][2], M4_inv2[1][3]}});

        auto C0 = [&](int blk, int lane) { return KB16_EXT_INIT[0][4 * blk + lane]; };
        auto C1 = [&](int blk, int lane) { return KB16_EXT_INIT[1][4 * blk + lane]; };

        u32 inv2 = inv_mod(2);
        Vec4 neg_c1{};
        for (int i = 0; i < 4; ++i) neg_c1[i] = mul_mod(sub_mod(0, add_mod(C1(2, i), C1(3, i))), inv2);
        Vec4 kappa = mv4(M4_inv, neg_c1);

        Vec4 c0_diff{};
        for (int i = 0; i < 4; ++i) c0_diff[i] = sub_mod(C0(0, i), C0(1, i));
        Vec4 c_shift = mv4(M4_inv2, c0_diff);
        u32 rhs0 = add_mod(t0, c_shift[0]);
        u32 rhs1 = add_mod(t1, c_shift[1]);

        std::mt19937 rng(seed);
        for (int attempt = 0; attempt < 200; ++attempt) {
            u32 a0_0 = rng() % P_KB, a0_1 = rng() % P_KB;
            u32 a1_0 = pow_mod(sub_mod(kappa[0], pow_mod(a0_0, 3)), D_INV_KB);
            u32 a1_1 = pow_mod(sub_mod(kappa[1], pow_mod(a0_1, 3)), D_INV_KB);
            u32 diff0 = sub_mod(a0_0, a1_0);
            u32 diff1 = sub_mod(a0_1, a1_1);
            u32 rem0 = sub_mod(sub_mod(rhs0, mul_mod(M4_inv2[0][0], diff0)), mul_mod(M4_inv2[0][1], diff1));
            u32 rem1 = sub_mod(sub_mod(rhs1, mul_mod(M4_inv2[1][0], diff0)), mul_mod(M4_inv2[1][1], diff1));
            u32 diff2 = add_mod(mul_mod(sub22_inv[0][0], rem0), mul_mod(sub22_inv[0][1], rem1));
            u32 diff3 = add_mod(mul_mod(sub22_inv[1][0], rem0), mul_mod(sub22_inv[1][1], rem1));

            // Solve a^3 + (a - d_j)^3 - kappa[j] = 0 for j = 2, 3
            u32 a0_2 = 0, a0_3 = 0;
            bool ok = true;
            for (int idx = 0; idx < 2; ++idx) {
                u32 dj = (idx == 0) ? diff2 : diff3;
                u32 kj = kappa[2 + idx];
                // 2*a^3 - 3*dj*a^2 + 3*dj^2*a - dj^3 - kj = 0
                u32 dj2 = mul_mod(dj, dj);
                u32 dj3 = mul_mod(dj2, dj);
                Poly eq = {
                    to_mont(sub_mod(0, add_mod(dj3, kj))),
                    to_mont(mul_mod(3, dj2)),
                    to_mont(sub_mod(0, mul_mod(3, dj))),
                    to_mont(2)
                };
                auto rts = find_roots_fp_mont(eq, false);
                if (rts.empty()) { ok = false; break; }
                if (idx == 0) a0_2 = rts[0]; else a0_3 = rts[0];
            }
            if (ok) {
                S0_out = {pow_mod(a0_0, 3), pow_mod(a0_1, 3), pow_mod(a0_2, 3), pow_mod(a0_3, 3)};
                return true;
            }
        }
        return false;
    }

    std::array<u32, 16> x_from_X2(const Vec4& X2) const {
        Vec4 t1{}, t0{};
        for (int i = 0; i < 4; ++i) t1[i] = sub_mod(pow_mod(X2[i], D_INV_KB), b_a[i]);
        Vec4 X1 = mv4(M4_inv, t1);
        for (int i = 0; i < 4; ++i) t0[i] = sub_mod(pow_mod(X1[i], D_INV_KB), a_a[i]);
        Vec4 X0 = mv4(M4_inv, t0);

        std::array<Vec4, 4> blks = U;
        for (int i = 0; i < 4; ++i) {
            blks[pair_a][i] = add_mod(blks[pair_a][i], X0[i]);
            blks[pair_b][i] = sub_mod(0, X0[i]);
        }
        std::array<u32, 16> x{};
        for (int b = 0; b < 4; ++b)
            for (int i = 0; i < 4; ++i)
                x[4 * b + i] = blks[b][i];
        return x;
    }
};

// Evaluate u_last^{(0)}[0..1] - u_last^{(1)}[0..1] from post-E1 S-box state (ALL Montgomery!)
static inline void eval_kb16_post_E1_mont(
    const KB16Skip& sk,
    u32 x_m, u32 y_m, u32 c2_m, u32 c3_m,
    int RF, int RP,
    const std::array<u32, 16>& diag_m,
    const u32 rc_init_m[][16],
    const u32* rc_int_m,
    const u32 rc_final_m[][16],
    u32& r0_out, u32& r1_out
) {
    std::array<u32, 16> s;
    for (int i = 0; i < 4; ++i) {
        s[4 * sk.o0 + i] = sk.w_o0_m[i];
        s[4 * sk.o1 + i] = sk.w_o1_m[i];
    }
    u32 x2_m[4] = {x_m, y_m, c2_m, c3_m};
    for (int i = 0; i < 4; ++i) {
        s[4 * sk.pair_a + i] = x2_m[i];
        s[4 * sk.pair_b + i] = x2_m[i] ? P_KB - x2_m[i] : 0;
    }
    mds_light_fast<16>(s);
    int half = RF / 2;
    for (int r = 2; r < half; ++r) {
        for (int i = 0; i < 16; ++i) s[i] = mont_pow3(add_mod(s[i], rc_init_m[r][i]));
        mds_light_fast<16>(s);
    }
    for (int r = 0; r < RP; ++r) {
        s[0] = mont_pow3(add_mod(s[0], rc_int_m[r]));
        internal_linear_mont<16>(s, diag_m);
    }
    for (int r = 4 - half; r < 3; ++r) {
        for (int i = 0; i < 16; ++i) s[i] = mont_pow3(add_mod(s[i], rc_final_m[r][i]));
        mds_light_fast<16>(s);
    }
    // Final round constant addition (u_last = s + rc_final[3])
    u32 u0 = add_mod(s[0], rc_final_m[3][0]);
    u32 u4 = add_mod(s[4], rc_final_m[3][4]);
    u32 u1 = add_mod(s[1], rc_final_m[3][1]);
    u32 u5 = add_mod(s[5], rc_final_m[3][5]);
    r0_out = sub_mod(u0, u4);
    r1_out = sub_mod(u1, u5);
}

struct WitnessRecord {
    std::string id;
    std::string instance;
    std::string mode;
    int t, RF, RP, pair_a, pair_b;
    int deg_X, deg_R, Nx, Ny;
    int trial_used, num_y_roots, omp_threads;
    double elapsed_sec;
    std::vector<u32> x_witness;
    std::vector<u32> y_output;
    std::vector<u32> proj_cnoff;
    std::vector<u32> proj_cff;
    std::vector<u32> x_witness_2; // optional second distinct witness
    std::vector<u32> y_output_2;
};

static WitnessRecord solve_kb16(
    const std::string& id,
    int RF, int RP,
    int pair_a, int pair_b,
    bool use_cff_zero,
    int Nx, int Ny,
    int max_trials = 8
) {
    auto t_start = std::chrono::steady_clock::now();
    auto diag_canon = make_kb16_diag();
    std::array<u32, 16> diag_m;
    u32 rc_init_m[4][16], rc_final_m[4][16], rc_int_m[20];
    for (int i = 0; i < 16; ++i) diag_m[i] = to_mont(diag_canon[i]);
    for (int r = 0; r < 4; ++r)
        for (int i = 0; i < 16; ++i) {
            rc_init_m[r][i] = to_mont(KB16_EXT_INIT[r][i]);
            rc_final_m[r][i] = to_mont(KB16_EXT_FINAL[r][i]);
        }
    for (int r = 0; r < 20; ++r) rc_int_m[r] = to_mont(KB16_INT[r]);

    const auto& planX = get_ntt_plan(Nx);
    const auto& planY = get_ntt_plan(Ny);
    Mat4 M4_inv = get_M4_inv();

    int nthreads = 1;
    #ifdef _OPENMP
    nthreads = omp_get_max_threads();
    #endif

    std::cout << "[START] " << id << " | KB-16 RF=" << RF << " RP=" << RP
              << " pair=(" << pair_a << "," << pair_b << ") Nx=" << Nx << " Ny=" << Ny
              << " threads=" << nthreads << "\n" << std::flush;

    for (int trial = 1; trial <= max_trials; ++trial) {
        Vec4 S0{};
        if (use_cff_zero) {
            assert(pair_a == 2 && pair_b == 3);
            bool ok = KB16Skip::find_cff_S0(0, 0, 2026000u + (u32)trial * 97u, S0);
            assert(ok);
        } else {
            std::mt19937 rng(20261222u + (u32)trial * 1337u);
            for (int i = 0; i < 4; ++i) S0[i] = rng() % P_KB;
        }
        KB16Skip sk = KB16Skip::build(S0, pair_a, pair_b);
        u32 c2 = (0x1234567u * (u32)trial + 17u) % P_KB;
        u32 c3 = (0x2345678u * (u32)trial + 31u) % P_KB;
        u32 c2_m = to_mont(c2), c3_m = to_mont(c3);

        // Quick probe for exact deg_X
        int measured_deg_X = -1;
        {
            std::vector<u32> pv(Nx), qv(Nx);
            u32 y_probe_m = planY.roots_fwd[1];
            for (int j = 0; j < Nx; ++j)
                eval_kb16_post_E1_mont(sk, planX.roots_fwd[j], y_probe_m, c2_m, c3_m,
                                       RF, RP, diag_m, rc_init_m, rc_int_m, rc_final_m, pv[j], qv[j]);
            planX.ntt(pv, true, false);
            planX.ntt(qv, true, false);
            trim(pv); trim(qv);
            measured_deg_X = std::max((int)pv.size() - 1, (int)qv.size() - 1);
            assert(measured_deg_X > 0 && measured_deg_X < Nx - 4);
            std::cout << "  [trial " << trial << "] measured deg_X = (" << ((int)pv.size() - 1)
                      << ", " << ((int)qv.size() - 1) << ")\n" << std::flush;
        }

        std::vector<u32> R_eval(Ny, 0);
        auto t_eval0 = std::chrono::steady_clock::now();

        #pragma omp parallel
        {
            std::vector<u32> p_vals(Nx), q_vals(Nx);
            #pragma omp for schedule(dynamic, 32)
            for (int k = 0; k < Ny; ++k) {
                u32 y_m = planY.roots_fwd[k];
                for (int j = 0; j < Nx; ++j) {
                    eval_kb16_post_E1_mont(sk, planX.roots_fwd[j], y_m, c2_m, c3_m,
                                           RF, RP, diag_m, rc_init_m, rc_int_m, rc_final_m,
                                           p_vals[j], q_vals[j]);
                }
                planX.ntt(p_vals.data(), true, false);
                planX.ntt(q_vals.data(), true, false);
                int da = Nx - 1, db = Nx - 1;
                while (da >= 0 && p_vals[da] == 0) --da;
                while (db >= 0 && q_vals[db] == 0) --db;
                R_eval[k] = poly_resultant_mont_inplace(p_vals.data(), da, q_vals.data(), db);
            }
        }

        auto t_eval1 = std::chrono::steady_clock::now();
        planY.ntt(R_eval, true, true);
        trim(R_eval);
        int deg_R = (int)R_eval.size() - 1;
        double eval_sec = std::chrono::duration<double>(t_eval1 - t_eval0).count();
        std::cout << "  [trial " << trial << "] eval+PRS=" << std::fixed << std::setprecision(2)
                  << eval_sec << "s | exact deg(Res_X)=" << deg_R << " (Ny=" << Ny << ")\n" << std::flush;
        assert(deg_R > 0 && deg_R < Ny - 8);

        auto t_rf0 = std::chrono::steady_clock::now();
        auto y_roots = find_roots_fp_mont(R_eval, true);
        double rf_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_rf0).count();
        std::cout << "  [trial " << trial << "] root-finding=" << rf_sec << "s | found "
                  << y_roots.size() << " roots in F_p\n" << std::flush;
        if (y_roots.empty()) continue;

        std::vector<std::array<u32, 16>> sols;
        std::vector<std::array<u32, 16>> outs;
        for (u32 y0 : y_roots) {
            u32 y0_m = to_mont(y0);
            std::vector<u32> pv(Nx), qv(Nx);
            for (int j = 0; j < Nx; ++j)
                eval_kb16_post_E1_mont(sk, planX.roots_fwd[j], y0_m, c2_m, c3_m,
                                       RF, RP, diag_m, rc_init_m, rc_int_m, rc_final_m, pv[j], qv[j]);
            planX.ntt(pv, true, false);
            planX.ntt(qv, true, false);
            trim(pv); trim(qv);
            Poly g = poly_gcd_fast(pv, qv, false);
            auto x_roots = find_roots_fp_mont(g, false);
            for (u32 x0 : x_roots) {
                auto x_sol = sk.x_from_X2({x0, y0, c2, c3});
                auto y_out = permute_official<16>(x_sol, RF, RP, diag_canon, KB16_EXT_INIT, KB16_INT, KB16_EXT_FINAL);
                Vec4 diff_noff{}, diff_ff{};
                for (int i = 0; i < 4; ++i) {
                    diff_noff[i] = sub_mod(y_out[i], y_out[4 + i]);
                    diff_ff[i] = sub_mod(add_mod(y_out[i], x_sol[i]), add_mod(y_out[4 + i], x_sol[4 + i]));
                }
                Vec4 proj_noff = mv4(M4_inv, diff_noff);
                Vec4 proj_ff = mv4(M4_inv, diff_ff);
                assert(proj_noff[0] == 0 && proj_noff[1] == 0);
                if (use_cff_zero) assert(proj_ff[0] == 0 && proj_ff[1] == 0);
                sols.push_back(x_sol);
                outs.push_back(y_out);
                if (sols.size() >= 2) break;
            }
            if (sols.size() >= 2) break;
        }
        assert(!sols.empty());

        double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        Vec4 diff_noff{}, diff_ff{};
        for (int i = 0; i < 4; ++i) {
            diff_noff[i] = sub_mod(outs[0][i], outs[0][4 + i]);
            diff_ff[i] = sub_mod(add_mod(outs[0][i], sols[0][i]), add_mod(outs[0][4 + i], sols[0][4 + i]));
        }
        Vec4 proj_noff = mv4(M4_inv, diff_noff);
        Vec4 proj_ff = mv4(M4_inv, diff_ff);

        WitnessRecord rec;
        rec.id = id;
        rec.instance = "Poseidon2-31 KoalaBear t=16 (pure Plonky3)";
        rec.mode = use_cff_zero ? "simultaneous_C_noFF_and_C_FF_block_diff" : "C_noFF_block_diff";
        rec.t = 16; rec.RF = RF; rec.RP = RP;
        rec.pair_a = pair_a; rec.pair_b = pair_b;
        rec.deg_X = measured_deg_X; rec.deg_R = deg_R;
        rec.Nx = Nx; rec.Ny = Ny;
        rec.trial_used = trial; rec.num_y_roots = (int)y_roots.size();
        rec.omp_threads = nthreads; rec.elapsed_sec = total_sec;
        rec.x_witness.assign(sols[0].begin(), sols[0].end());
        rec.y_output.assign(outs[0].begin(), outs[0].end());
        rec.proj_cnoff.assign(proj_noff.begin(), proj_noff.end());
        rec.proj_cff.assign(proj_ff.begin(), proj_ff.end());
        if (sols.size() >= 2 && sols[1] != sols[0]) {
            rec.x_witness_2.assign(sols[1].begin(), sols[1].end());
            rec.y_output_2.assign(outs[1].begin(), outs[1].end());
        }
        std::cout << "[VERIFIED] " << id << " in " << std::fixed << std::setprecision(2)
                  << total_sec << "s | deg_X=" << measured_deg_X << ", deg_R=" << deg_R
                  << " | sols_extracted=" << sols.size() << "\n\n" << std::flush;
        return rec;
    }
    std::cerr << "ERROR: No root found within " << max_trials << " trials for " << id << "\n";
    std::exit(1);
}

// ============================================================================
// KoalaBear t = 24 Closed-Form O(1) r_F = 3 Forward Skip (pair=(4,5))
// ============================================================================
struct KB24SkipRF3 {
    std::array<Vec4, 5> U;
    Vec4 a4, b4, c4;
    std::array<Vec4, 4> w3_const_m; // post-E2 S-box blocks 0..3 in Montgomery form
    Mat4 M4_inv;

    static KB24SkipRF3 build(u32 seed) {
        KB24SkipRF3 sk;
        Mat4 M4 = get_M4();
        sk.M4_inv = get_M4_inv();
        u32 inv2 = inv_mod(2);
        auto C0 = [&](int blk, int lane) { return KB24_EXT_INIT[0][4 * blk + lane]; };
        auto C1 = [&](int blk, int lane) { return KB24_EXT_INIT[1][4 * blk + lane]; };
        auto C2 = [&](int blk, int lane) { return KB24_EXT_INIT[2][4 * blk + lane]; };

        Vec4 V1{}, K1{}, V2{};
        for (int i = 0; i < 4; ++i) {
            V1[i] = mul_mod(sub_mod(0, add_mod(C1(4, i), C1(5, i))), inv2);
            u32 sC1 = add_mod(add_mod(C1(0, i), C1(1, i)), add_mod(C1(2, i), C1(3, i)));
            K1[i] = add_mod(mul_mod(5, V1[i]), sC1);
            V2[i] = mul_mod(sub_mod(0, add_mod(C2(4, i), C2(5, i))), inv2);
        }
        Vec4 K2 = mv4(sk.M4_inv, V2);

        std::mt19937 rng(seed);
        Vec4 b0{}, b1{}, b2{}, b3{};
        bool found = false;
        for (int att = 0; att < 500 && !found; ++att) {
            for (int i = 0; i < 4; ++i) { b0[i] = rng() % P_KB; b1[i] = rng() % P_KB; }
            bool ok = true;
            for (int i = 0; i < 4; ++i) {
                u32 si = sub_mod(sub_mod(K1[i], b0[i]), b1[i]);
                u32 ri = sub_mod(sub_mod(K2[i], pow_mod(b0[i], 3)), pow_mod(b1[i], 3));
                u32 si2 = mul_mod(si, si), si3 = mul_mod(si2, si);
                Poly eq = {
                    to_mont(sub_mod(si3, ri)),
                    to_mont(sub_mod(0, mul_mod(3, si2))),
                    to_mont(mul_mod(3, si))
                };
                auto rts = find_roots_fp_mont(eq, false);
                if (rts.empty()) { ok = false; break; }
                b2[i] = rts[0];
                b3[i] = sub_mod(si, b2[i]);
            }
            if (ok) found = true;
        }
        assert(found);
        std::array<Vec4, 4> bs = {b0, b1, b2, b3};
        std::array<Vec4, 4> a_const{};
        for (int j = 0; j < 4; ++j) {
            Vec4 tmp{};
            for (int i = 0; i < 4; ++i) tmp[i] = sub_mod(sub_mod(bs[j][i], V1[i]), C1(j, i));
            Vec4 w1 = mv4(sk.M4_inv, tmp);
            for (int i = 0; i < 4; ++i) a_const[j][i] = pow_mod(w1[i], D_INV_KB);
        }
        auto B5_inv = mat_inv({
            {2, 1, 1, 1, 1},
            {1, 2, 1, 1, 1},
            {1, 1, 2, 1, 1},
            {1, 1, 1, 2, 1},
            {2, 2, 2, 2, 3}
        });
        std::array<Vec4, 5> W{};
        for (int i = 0; i < 4; ++i) {
            u32 rhs[5] = {
                sub_mod(a_const[0][i], C0(0, i)),
                sub_mod(a_const[1][i], C0(1, i)),
                sub_mod(a_const[2][i], C0(2, i)),
                sub_mod(a_const[3][i], C0(3, i)),
                sub_mod(0, add_mod(C0(4, i), C0(5, i)))
            };
            for (int r = 0; r < 5; ++r) {
                u32 acc = 0;
                for (int c = 0; c < 5; ++c) acc = add_mod(acc, mul_mod(B5_inv[r][c], rhs[c]));
                W[r][i] = acc;
            }
        }
        for (int j = 0; j < 5; ++j) sk.U[j] = mv4(sk.M4_inv, W[j]);
        Vec4 V0{};
        for (int i = 0; i < 4; ++i) {
            u32 s = 0;
            for (int j = 0; j < 5; ++j) s = add_mod(s, W[j][i]);
            V0[i] = s;
            sk.a4[i] = add_mod(add_mod(W[4][i], V0[i]), C0(4, i));
            sk.b4[i] = add_mod(V1[i], C1(4, i));
            sk.c4[i] = add_mod(V2[i], C2(4, i));
        }
        for (int j = 0; j < 4; ++j) {
            Vec4 w2{};
            for (int i = 0; i < 4; ++i) w2[i] = pow_mod(bs[j][i], 3);
            Vec4 M4w2 = mv4(M4, w2);
            for (int i = 0; i < 4; ++i) {
                u32 cj = add_mod(add_mod(M4w2[i], V2[i]), C2(j, i));
                sk.w3_const_m[j][i] = to_mont(pow_mod(cj, 3));
            }
        }
        return sk;
    }

    std::array<u32, 24> x_from_X3(const Vec4& X3) const {
        Vec4 t2{}, t1{}, t0{};
        for (int i = 0; i < 4; ++i) t2[i] = sub_mod(pow_mod(X3[i], D_INV_KB), c4[i]);
        Vec4 X2 = mv4(M4_inv, t2);
        for (int i = 0; i < 4; ++i) t1[i] = sub_mod(pow_mod(X2[i], D_INV_KB), b4[i]);
        Vec4 X1 = mv4(M4_inv, t1);
        for (int i = 0; i < 4; ++i) t0[i] = sub_mod(pow_mod(X1[i], D_INV_KB), a4[i]);
        Vec4 X0 = mv4(M4_inv, t0);

        std::array<u32, 24> x{};
        for (int b = 0; b < 5; ++b)
            for (int i = 0; i < 4; ++i)
                x[4 * b + i] = U[b][i];
        for (int i = 0; i < 4; ++i) {
            x[16 + i] = add_mod(x[16 + i], X0[i]);
            x[20 + i] = sub_mod(0, X0[i]);
        }
        return x;
    }
};

static inline void eval_kb24_post_E2_mont(
    const KB24SkipRF3& sk,
    u32 x_m, u32 y_m, u32 c2_m, u32 c3_m,
    int RF, int RP,
    const std::array<u32, 24>& diag_m,
    const u32 rc_init_m[][24],
    const u32* rc_int_m,
    const u32 rc_final_m[][24],
    u32& r0_out, u32& r1_out
) {
    std::array<u32, 24> s;
    for (int b = 0; b < 4; ++b)
        for (int i = 0; i < 4; ++i)
            s[4 * b + i] = sk.w3_const_m[b][i];
    u32 x3_m[4] = {x_m, y_m, c2_m, c3_m};
    for (int i = 0; i < 4; ++i) {
        s[16 + i] = x3_m[i];
        s[20 + i] = x3_m[i] ? P_KB - x3_m[i] : 0;
    }
    mds_light_fast<24>(s);
    int half = RF / 2;
    for (int r = 3; r < half; ++r) {
        for (int i = 0; i < 24; ++i) s[i] = mont_pow3(add_mod(s[i], rc_init_m[r][i]));
        mds_light_fast<24>(s);
    }
    for (int r = 0; r < RP; ++r) {
        s[0] = mont_pow3(add_mod(s[0], rc_int_m[r]));
        internal_linear_mont<24>(s, diag_m);
    }
    for (int r = 4 - half; r < 3; ++r) {
        for (int i = 0; i < 24; ++i) s[i] = mont_pow3(add_mod(s[i], rc_final_m[r][i]));
        mds_light_fast<24>(s);
    }
    u32 u0 = add_mod(s[0], rc_final_m[3][0]);
    u32 u4 = add_mod(s[4], rc_final_m[3][4]);
    u32 u1 = add_mod(s[1], rc_final_m[3][1]);
    u32 u5 = add_mod(s[5], rc_final_m[3][5]);
    r0_out = sub_mod(u0, u4);
    r1_out = sub_mod(u1, u5);
}

static WitnessRecord solve_kb24_rf3skip(
    const std::string& id,
    int RF, int RP,
    int Nx, int Ny,
    int max_trials = 8
) {
    auto t_start = std::chrono::steady_clock::now();
    auto diag_canon = make_kb24_diag();
    std::array<u32, 24> diag_m;
    u32 rc_init_m[4][24], rc_final_m[4][24], rc_int_m[23];
    for (int i = 0; i < 24; ++i) diag_m[i] = to_mont(diag_canon[i]);
    for (int r = 0; r < 4; ++r)
        for (int i = 0; i < 24; ++i) {
            rc_init_m[r][i] = to_mont(KB24_EXT_INIT[r][i]);
            rc_final_m[r][i] = to_mont(KB24_EXT_FINAL[r][i]);
        }
    for (int r = 0; r < 23; ++r) rc_int_m[r] = to_mont(KB24_INT[r]);

    const auto& planX = get_ntt_plan(Nx);
    const auto& planY = get_ntt_plan(Ny);
    Mat4 M4_inv = get_M4_inv();

    int nthreads = 1;
    #ifdef _OPENMP
    nthreads = omp_get_max_threads();
    #endif
    std::cout << "[START] " << id << " | KB-24 RF=" << RF << " RP=" << RP
              << " (r_F=3 O(1) skip, pair=(4,5)) Nx=" << Nx << " Ny=" << Ny
              << " threads=" << nthreads << "\n" << std::flush;

    for (int trial = 1; trial <= max_trials; ++trial) {
        KB24SkipRF3 sk = KB24SkipRF3::build(242400u + (u32)trial * 131u);
        u32 c2 = (0x1010101u * (u32)trial + 5u) % P_KB;
        u32 c3 = (0x2020202u * (u32)trial + 9u) % P_KB;
        u32 c2_m = to_mont(c2), c3_m = to_mont(c3);

        int measured_deg_X = -1;
        {
            std::vector<u32> pv(Nx), qv(Nx);
            u32 y_probe_m = planY.roots_fwd[1];
            for (int j = 0; j < Nx; ++j)
                eval_kb24_post_E2_mont(sk, planX.roots_fwd[j], y_probe_m, c2_m, c3_m,
                                       RF, RP, diag_m, rc_init_m, rc_int_m, rc_final_m, pv[j], qv[j]);
            planX.ntt(pv, true, false);
            planX.ntt(qv, true, false);
            trim(pv); trim(qv);
            measured_deg_X = std::max((int)pv.size() - 1, (int)qv.size() - 1);
            assert(measured_deg_X > 0 && measured_deg_X < Nx - 4);
            std::cout << "  [trial " << trial << "] measured deg_X = (" << ((int)pv.size() - 1)
                      << ", " << ((int)qv.size() - 1) << ")\n" << std::flush;
        }

        std::vector<u32> R_eval(Ny, 0);
        #pragma omp parallel
        {
            std::vector<u32> p_vals(Nx), q_vals(Nx);
            #pragma omp for schedule(dynamic, 32)
            for (int k = 0; k < Ny; ++k) {
                u32 y_m = planY.roots_fwd[k];
                for (int j = 0; j < Nx; ++j)
                    eval_kb24_post_E2_mont(sk, planX.roots_fwd[j], y_m, c2_m, c3_m,
                                           RF, RP, diag_m, rc_init_m, rc_int_m, rc_final_m,
                                           p_vals[j], q_vals[j]);
                planX.ntt(p_vals.data(), true, false);
                planX.ntt(q_vals.data(), true, false);
                int da = Nx - 1, db = Nx - 1;
                while (da >= 0 && p_vals[da] == 0) --da;
                while (db >= 0 && q_vals[db] == 0) --db;
                R_eval[k] = poly_resultant_mont_inplace(p_vals.data(), da, q_vals.data(), db);
            }
        }
        planY.ntt(R_eval, true, true);
        trim(R_eval);
        int deg_R = (int)R_eval.size() - 1;
        assert(deg_R > 0 && deg_R < Ny - 8);
        auto y_roots = find_roots_fp_mont(R_eval, true);
        std::cout << "  [trial " << trial << "] deg(Res_X)=" << deg_R << " | roots=" << y_roots.size() << "\n" << std::flush;
        if (y_roots.empty()) continue;

        std::vector<std::array<u32, 24>> sols, outs;
        for (u32 y0 : y_roots) {
            u32 y0_m = to_mont(y0);
            std::vector<u32> pv(Nx), qv(Nx);
            for (int j = 0; j < Nx; ++j)
                eval_kb24_post_E2_mont(sk, planX.roots_fwd[j], y0_m, c2_m, c3_m,
                                       RF, RP, diag_m, rc_init_m, rc_int_m, rc_final_m, pv[j], qv[j]);
            planX.ntt(pv, true, false);
            planX.ntt(qv, true, false);
            trim(pv); trim(qv);
            Poly g = poly_gcd_fast(pv, qv, false);
            for (u32 x0 : find_roots_fp_mont(g, false)) {
                auto x_sol = sk.x_from_X3({x0, y0, c2, c3});
                auto y_out = permute_official<24>(x_sol, RF, RP, diag_canon, KB24_EXT_INIT, KB24_INT, KB24_EXT_FINAL);
                Vec4 diff_noff{};
                for (int i = 0; i < 4; ++i) diff_noff[i] = sub_mod(y_out[i], y_out[4 + i]);
                Vec4 proj_noff = mv4(M4_inv, diff_noff);
                assert(proj_noff[0] == 0 && proj_noff[1] == 0);
                sols.push_back(x_sol);
                outs.push_back(y_out);
                if (sols.size() >= 2) break;
            }
            if (sols.size() >= 2) break;
        }
        assert(!sols.empty());
        double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        Vec4 diff_noff{};
        for (int i = 0; i < 4; ++i) diff_noff[i] = sub_mod(outs[0][i], outs[0][4 + i]);
        Vec4 proj_noff = mv4(M4_inv, diff_noff);

        WitnessRecord rec;
        rec.id = id;
        rec.instance = "Poseidon2-31 KoalaBear t=24 (pure Plonky3)";
        rec.mode = "C_noFF_block_diff_rF3_skip";
        rec.t = 24; rec.RF = RF; rec.RP = RP;
        rec.pair_a = 4; rec.pair_b = 5;
        rec.deg_X = measured_deg_X; rec.deg_R = deg_R;
        rec.Nx = Nx; rec.Ny = Ny;
        rec.trial_used = trial; rec.num_y_roots = (int)y_roots.size();
        rec.omp_threads = nthreads; rec.elapsed_sec = total_sec;
        rec.x_witness.assign(sols[0].begin(), sols[0].end());
        rec.y_output.assign(outs[0].begin(), outs[0].end());
        rec.proj_cnoff.assign(proj_noff.begin(), proj_noff.end());
        if (sols.size() >= 2 && sols[1] != sols[0]) {
            rec.x_witness_2.assign(sols[1].begin(), sols[1].end());
            rec.y_output_2.assign(outs[1].begin(), outs[1].end());
        }
        std::cout << "[VERIFIED] " << id << " in " << std::fixed << std::setprecision(2)
                  << total_sec << "s | deg_X=" << measured_deg_X << ", deg_R=" << deg_R << "\n\n" << std::flush;
        return rec;
    }
    std::cerr << "ERROR: No root found for " << id << "\n";
    std::exit(1);
}

// ============================================================================
// Self-Tests (Official Plonky3 KATs + Half-GCD + PRS)
// ============================================================================
static void run_selftests() {
    // 1. Montgomery arithmetic check
    std::mt19937 rng(42);
    for (int i = 0; i < 10000; ++i) {
        u32 a = rng() % P_KB, b = rng() % P_KB;
        assert(from_mont(mont_mul(to_mont(a), to_mont(b))) == mul_mod(a, b));
    }
    // 2. Official Plonky3 KB16 KAT
    std::array<u32, 16> inp16 = {
        894848333, 1437655012, 1200606629, 1690012884, 71131202, 1749206695, 1717947831, 120589055,
        19776022, 42382981, 1831865506, 724844064, 171220207, 1299207443, 227047920, 1783754913
    };
    std::array<u32, 16> exp16 = {
        1934285469, 604889435, 133449501, 1026180808, 1830659359, 176667110, 1391183747, 351743874,
        1238264085, 1292768839, 2023573270, 1201586780, 1360691759, 1230682461, 748270449, 651545025
    };
    auto got16 = permute_official<16>(inp16, 8, 20, make_kb16_diag(), KB16_EXT_INIT, KB16_INT, KB16_EXT_FINAL);
    assert(got16 == exp16);

    // 3. Official Plonky3 KB24 KAT
    std::array<u32, 24> inp24 = {
        886409618, 1327899896, 1902407911, 591953491, 648428576, 1844789031, 1198336108, 355597330,
        1799586834, 59617783, 790334801, 1968791836, 559272107, 31054313, 1042221543, 474748436,
        135686258, 263665994, 1962340735, 1741539604, 2026927696, 449439011, 1131357108, 50869465
    };
    std::array<u32, 24> exp24 = {
        382801106, 82839311, 1503190615, 1987418517, 854076995, 1862291425, 262755189, 1050814217,
        722724562, 741265943, 1026879332, 754316749, 1966025564, 1518878196, 502200188, 1368172258,
        845459257, 1711434837, 724453836, 171032289, 655223446, 1098636135, 407832555, 1707498914
    };
    auto got24 = permute_official<24>(inp24, 8, 23, make_kb24_diag(), KB24_EXT_INIT, KB24_INT, KB24_EXT_FINAL);
    assert(got24 == exp24);

    // 4. Half-GCD unit test on degree ~600 with nontrivial common factor
    Poly g_true(17);
    for (auto& c : g_true) c = to_mont(rng() % P_KB);
    g_true.back() = MONT_R;
    Poly a0(600), b0(580);
    for (auto& c : a0) c = to_mont(rng() % P_KB);
    for (auto& c : b0) c = to_mont(rng() % P_KB);
    a0.back() = b0.back() = MONT_R;
    Poly A = poly_mul(a0, g_true);
    Poly B = poly_mul(b0, g_true);
    Poly g_got = poly_gcd_fast(A, B, false);
    assert(g_got == g_true);

    std::cout << "[SELFTEST PASS] KoalaBear Montgomery, Plonky3 KB16/KB24 KATs, and Half-GCD verified.\n\n" << std::flush;
}

static void write_record_json(const WitnessRecord& r, const std::string& path) {
    std::ofstream out(path);
    auto dump_vec = [&](const std::vector<u32>& v) {
        out << "[";
        for (size_t i = 0; i < v.size(); ++i) {
            if (i) out << ", ";
            out << v[i];
        }
        out << "]";
    };
    out << "{\n";
    out << "  \"id\": \"" << r.id << "\",\n";
    out << "  \"instance\": \"" << r.instance << "\",\n";
    out << "  \"mode\": \"" << r.mode << "\",\n";
    out << "  \"p\": " << P_KB << ",\n";
    out << "  \"d\": 3,\n";
    out << "  \"t\": " << r.t << ",\n";
    out << "  \"RF\": " << r.RF << ",\n";
    out << "  \"RP\": " << r.RP << ",\n";
    out << "  \"pair\": [" << r.pair_a << ", " << r.pair_b << "],\n";
    out << "  \"deg_X\": " << r.deg_X << ",\n";
    out << "  \"deg_R\": " << r.deg_R << ",\n";
    out << "  \"Nx\": " << r.Nx << ",\n";
    out << "  \"Ny\": " << r.Ny << ",\n";
    out << "  \"trial_used\": " << r.trial_used << ",\n";
    out << "  \"num_y_roots\": " << r.num_y_roots << ",\n";
    out << "  \"omp_threads\": " << r.omp_threads << ",\n";
    out << "  \"elapsed_sec\": " << std::fixed << std::setprecision(3) << r.elapsed_sec << ",\n";
    out << "  \"x_witness\": "; dump_vec(r.x_witness); out << ",\n";
    out << "  \"y_output\": "; dump_vec(r.y_output); out << ",\n";
    out << "  \"proj_cnoff\": "; dump_vec(r.proj_cnoff); out << ",\n";
    out << "  \"proj_cff\": "; dump_vec(r.proj_cff);
    if (!r.x_witness_2.empty()) {
        out << ",\n  \"x_witness_2\": "; dump_vec(r.x_witness_2);
        out << ",\n  \"y_output_2\": "; dump_vec(r.y_output_2);
    }
    out << "\n}\n";
    out.close();
}

int main(int argc, char** argv) {
    run_selftests();
    std::string target = (argc >= 2) ? argv[1] : "all_kb16";
    std::string out_dir = (argc >= 3) ? argv[2] : "/tmp/poseidon2_witnesses";

    if (target == "kb16_8_0" || target == "all_kb16") {
        auto r1 = solve_kb16("kb16_rf8_rp0_p12", 8, 0, 1, 2, false, 512, 65536);
        write_record_json(r1, out_dir + "/kb16_rf8_rp0_p12.json");
        auto r2 = solve_kb16("kb16_rf8_rp0_cff", 8, 0, 2, 3, true, 512, 65536);
        write_record_json(r2, out_dir + "/kb16_rf8_rp0_cff.json");
    }
    if (target == "kb16_6_4" || target == "all_kb16") {
        auto r = solve_kb16("kb16_rf6_rp4_cff", 6, 4, 2, 3, true, 2048, 131072);
        write_record_json(r, out_dir + "/kb16_rf6_rp4_cff.json");
    }
    if (target == "kb16_8_2" || target == "all_kb16") {
        auto r = solve_kb16("kb16_rf8_rp2_cff", 8, 2, 2, 3, true, 2048, 1048576);
        write_record_json(r, out_dir + "/kb16_rf8_rp2_cff.json");
    }
    if (target == "kb24_8_0") {
        auto r = solve_kb24_rf3skip("kb24_rf8_rp0", 8, 0, 256, 16384);
        write_record_json(r, out_dir + "/kb24_rf8_rp0.json");
    }
    if (target == "kb24_8_2") {
        auto r = solve_kb24_rf3skip("kb24_rf8_rp2", 8, 2, 1024, 524288);
        write_record_json(r, out_dir + "/kb24_rf8_rp2.json");
    }
    return 0;
}

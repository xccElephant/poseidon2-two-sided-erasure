// C++17 OpenMP Bivariate Resultant Solver for Official Poseidon2-64 Goldilocks (t = 8, d = 7)
// Supports BOTH pure HorizenLabs (HLMDSMat4 + HL_DIAG8) and pure Plonky3 (MDSMat4 + P3_DIAG8)
// with 100% unmodified official Grain LFSR round constants.
//
// Features:
//   - Mixed-radix k * 2^m NTT (k in {1, 3, 5}) over Goldilocks p = 2^64 - 2^32 + 1
//   - Zero-allocation in-place fused 1-pass Euclidean PRS resultant
//   - Recursive Half-GCD + OpenMP-parallel Radix-2 NTT for fast degree-5.76M root-finding
//   - Official Plonky3 Goldilocks t = 8 KAT self-test on startup
//   - Targets:
//       * RF=2, RP=4: 6-round FULL 256-bit C_FF + C_noFF collision (bivariate 4x4 elim, deg_R = 2,401)
//       * RF=2, RP=5: 7-round C_FF witness via 2D (row0(M4), col_sums(M4)) nullspace (deg_T = deg_R = 343)
//       * RF=4, RP=2: 6-round arbitrary 256-bit target h (deg_X = 2,401, deg_R = 117,649)
//       * RF=6, RP=0: 6-FULL-ROUND arbitrary 256-bit target h (deg_X = 2,401, deg_R = 5,764,801)
//
// Author: Chucheng Xiang <xcc2020@mail.ustc.edu.cn> (ORCID: 0009-0000-3310-5528)
// Compile: g++ -O3 -march=native -std=c++17 -fopenmp solve_poseidon2_64.cpp -o solve_poseidon2_64

#include <algorithm>
#include <array>
#include <atomic>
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

using u64 = uint64_t;
using u128 = unsigned __int128;

static constexpr u64 P = 0xFFFFFFFF00000001ULL;          // 2^64 - 2^32 + 1
static constexpr u64 GEN = 7ULL;                         // Primitive root of F_P^*
static constexpr u64 ALPHA_INV = 10540996611094048183ULL; // 7^{-1} mod (P - 1)

// ============================================================================
// Goldilocks Field Arithmetic
// ============================================================================
static inline u64 add_mod(u64 a, u64 b) {
    u64 s = a + b;
    if (s < a || s >= P) s -= P;
    return s;
}

static inline u64 sub_mod(u64 a, u64 b) {
    return (a >= b) ? (a - b) : (P - (b - a));
}

static inline u64 reduce128(u128 prod) {
    u64 lo = (u64)prod;
    u64 hi = (u64)(prod >> 64);
    u64 hi_hi = hi >> 32;
    u64 hi_lo = hi & 0xFFFFFFFFULL;
    u64 t0 = (lo >= hi_hi) ? (lo - hi_hi) : (lo - hi_hi - 0xFFFFFFFFULL);
    u64 add_term = (hi_lo << 32) - hi_lo;
    u64 res = t0 + add_term;
    if (res < t0) res += 0xFFFFFFFFULL;
    if (res >= P) res -= P;
    if (res >= P) res -= P;
    return res;
}

static inline u64 mul_mod(u64 a, u64 b) {
    return reduce128((u128)a * b);
}

// Single-reduction (a*b + c*d) mod P; 2^128 ≡ (2^32 - 1)^2 = 0xFFFFFFFE00000001 (mod P)
static inline u64 mul2_add_mod(u64 a, u64 b, u64 c, u64 d) {
    u128 p1 = (u128)a * b;
    u128 p2 = (u128)c * d;
    u128 s = p1 + p2;
    u64 r = reduce128(s);
    if (s < p1) r = add_mod(r, 0xFFFFFFFE00000001ULL);
    return r;
}

static u64 pow_mod(u64 base, u64 exp) {
    u64 res = 1;
    base %= P;
    while (exp) {
        if (exp & 1ULL) res = mul_mod(res, base);
        base = mul_mod(base, base);
        exp >>= 1;
    }
    return res;
}

static inline u64 pow7(u64 x) {
    u64 x2 = mul_mod(x, x);
    u64 x4 = mul_mod(x2, x2);
    u64 x6 = mul_mod(x4, x2);
    return mul_mod(x6, x);
}

static inline u64 inv_mod(u64 a) {
    assert(a != 0);
    return pow_mod(a, P - 2);
}

// ============================================================================
// Official Unmodified Goldilocks t = 8 Constants (HorizenLabs & Plonky3)
// ============================================================================
using Vec4 = std::array<u64, 4>;
using Vec8 = std::array<u64, 8>;
using Mat4 = std::array<std::array<u64, 4>, 4>;

static const Mat4 HL_M4 = {{
    {5, 7, 1, 3},
    {4, 6, 1, 1},
    {1, 3, 5, 7},
    {1, 1, 4, 6}
}};

static const Mat4 P3_M4 = {{
    {2, 3, 1, 1},
    {1, 2, 3, 1},
    {1, 1, 2, 3},
    {3, 1, 1, 2}
}};

static const Vec8 HL_DIAG8 = {
    0xa98811a1fed4e3a5ULL, 0x1cc48b54f377e2a0ULL, 0xe40cd4f6c5609a26ULL, 0x11de79ebca97a4a3ULL,
    0x9177c73d8b7e929cULL, 0x2a6fe8085797e791ULL, 0x3de6e93329f8d5adULL, 0x3f7af9125da962feULL
};

static const Vec8 P3_DIAG8 = {
    0xfffffffeffffffffULL, 0x0000000000000001ULL, 0x0000000000000002ULL, 0x7fffffff80000001ULL,
    0x0000000000000003ULL, 0x7fffffff80000000ULL, 0xfffffffefffffffeULL, 0xfffffffefffffffdULL
};

static const std::array<Vec8, 4> OFFICIAL_RC8_EXT_INIT = {{
    {0xdd5743e7f2a5a5d9ULL, 0xcb3a864e58ada44bULL, 0xffa2449ed32f8cdcULL, 0x42025f65d6bd13eeULL,
     0x7889175e25506323ULL, 0x34b98bb03d24b737ULL, 0xbdcc535ecc4faa2aULL, 0x5b20ad869fc0d033ULL},
    {0xf1dda5b9259dfcb4ULL, 0x27515210be112d59ULL, 0x4227d1718c766c3fULL, 0x26d333161a5bd794ULL,
     0x49b938957bf4b026ULL, 0x4a56b5938b213669ULL, 0x1120426b48c8353dULL, 0x6b323c3f10a56cadULL},
    {0xce57d6245ddca6b2ULL, 0xb1fc8d402bba1eb1ULL, 0xb5c5096ca959bd04ULL, 0x6db55cd306d31f7fULL,
     0xc49d293a81cb9641ULL, 0x1ce55a4fe979719fULL, 0xa92e60a9d178a4d1ULL, 0x002cc64973bcfd8cULL},
    {0xcea721cce82fb11bULL, 0xe5b55eb8098ece81ULL, 0x4e30525c6f1ddd66ULL, 0x43c6702827070987ULL,
     0xaca68430a7b5762aULL, 0x3674238634df9c93ULL, 0x88cee1c825e33433ULL, 0xde99ae8d74b57176ULL}
}};

static const std::array<u64, 22> OFFICIAL_RC8_INTERNAL = {
    0x488897d85ff51f56ULL, 0x1140737ccb162218ULL, 0xa7eeb9215866ed35ULL, 0x9bd2976fee49fcc9ULL,
    0xc0c8f0de580a3fccULL, 0x4fb2dae6ee8fc793ULL, 0x343a89f35f37395bULL, 0x223b525a77ca72c8ULL,
    0x56ccb62574aaa918ULL, 0xc4d507d8027af9edULL, 0xa080673cf0b7e95cULL, 0xf0184884eb70dcf8ULL,
    0x044f10b0cb3d5c69ULL, 0xe9e3f7993938f186ULL, 0x1b761c80e772f459ULL, 0x606cec607a1b5facULL,
    0x14a0c2e1d45f03cdULL, 0x4eace8855398574fULL, 0xf905ca7103eff3e6ULL, 0xf8c8f8d20862c059ULL,
    0xb524fe8bdd678e5aULL, 0xfbb7865901a1ec41ULL
};

static const std::array<Vec8, 4> OFFICIAL_RC8_EXT_FINAL = {{
    {0x014ef1197d341346ULL, 0x9725e20825d07394ULL, 0xfdb25aef2c5bae3bULL, 0xbe5402dc598c971eULL,
     0x93a5711f04cdca3dULL, 0xc45a9a5b2f8fb97bULL, 0xfe8946a924933545ULL, 0x2af997a27369091cULL},
    {0xaa62c88e0b294011ULL, 0x058eb9d810ce9f74ULL, 0xb3cb23eced349ae4ULL, 0xa3648177a77b4a84ULL,
     0x43153d905992d95dULL, 0xf4e2a97cda44aa4bULL, 0x5baa2702b908682fULL, 0x082923bdf4f750d1ULL},
    {0x98ae09a325893803ULL, 0xf8a6475077968838ULL, 0xceb0735bf00b2c5fULL, 0x0a1a5d953888e072ULL,
     0x2fcb190489f94475ULL, 0xb5be06270dec69fcULL, 0x739cb934b09acf8bULL, 0x537750b75ec7f25bULL},
    {0xe9dd318bae1f3961ULL, 0xf7462137299efe1aULL, 0xb1f6b8eee9adb940ULL, 0xbdebcc8a809dfe6bULL,
     0x40fc1f791b178113ULL, 0x3ac1c3362d014864ULL, 0x9a016184bdb8aebaULL, 0x95f2394459fbc25eULL}
}};

// ============================================================================
// Small Linear Algebra
// ============================================================================
static inline Vec4 mv4(const Mat4& M, const Vec4& v) {
    Vec4 out{};
    for (int i = 0; i < 4; ++i) {
        u64 acc = 0;
        for (int j = 0; j < 4; ++j) acc = add_mod(acc, mul_mod(M[i][j], v[j]));
        out[i] = acc;
    }
    return out;
}

static Mat4 mm4(const Mat4& A, const Mat4& B) {
    Mat4 C{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            u64 acc = 0;
            for (int k = 0; k < 4; ++k) acc = add_mod(acc, mul_mod(A[i][k], B[k][j]));
            C[i][j] = acc;
        }
    return C;
}

static Mat4 inv4(const Mat4& M) {
    u64 A[4][8];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            A[i][j] = M[i][j];
            A[i][j + 4] = (i == j) ? 1ULL : 0ULL;
        }
    for (int c = 0; c < 4; ++c) {
        int piv = c;
        while (piv < 4 && A[piv][c] == 0) ++piv;
        assert(piv < 4);
        if (piv != c)
            for (int j = 0; j < 8; ++j) std::swap(A[c][j], A[piv][j]);
        u64 iv = inv_mod(A[c][c]);
        for (int j = 0; j < 8; ++j) A[c][j] = mul_mod(A[c][j], iv);
        for (int r = 0; r < 4; ++r) {
            if (r != c && A[r][c]) {
                u64 f = A[r][c];
                for (int j = 0; j < 8; ++j) A[r][j] = sub_mod(A[r][j], mul_mod(f, A[c][j]));
            }
        }
    }
    Mat4 out{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            out[i][j] = A[i][j + 4];
    return out;
}

// ============================================================================
// Pure-Spec Poseidon2-64 Permutation (arbitrary even RF in [2..8], RP in [0..22])
// ============================================================================
static inline void apply_mat4_hl(u64& x0, u64& x1, u64& x2, u64& x3) {
    u64 t0 = add_mod(x0, x1);
    u64 t1 = add_mod(x2, x3);
    u64 t2 = add_mod(add_mod(x1, x1), t1);
    u64 t3 = add_mod(add_mod(x3, x3), t0);
    u64 t4 = add_mod(mul_mod(4, t1), t3);
    u64 t5 = add_mod(mul_mod(4, t0), t2);
    u64 t6 = add_mod(t3, t5);
    u64 t7 = add_mod(t2, t4);
    x0 = t6; x1 = t5; x2 = t7; x3 = t4;
}

static inline void apply_mat4_p3(u64& x0, u64& x1, u64& x2, u64& x3) {
    u64 t01 = add_mod(x0, x1);
    u64 t23 = add_mod(x2, x3);
    u64 t0123 = add_mod(t01, t23);
    u64 t01123 = add_mod(t0123, x1);
    u64 t01233 = add_mod(t0123, x3);
    u64 y3 = add_mod(t01233, add_mod(x0, x0));
    u64 y1 = add_mod(t01123, add_mod(x2, x2));
    u64 y0 = add_mod(t01123, t01);
    u64 y2 = add_mod(t01233, t23);
    x0 = y0; x1 = y1; x2 = y2; x3 = y3;
}

static inline void external_linear(Vec8& s, bool is_hl) {
    if (is_hl) {
        apply_mat4_hl(s[0], s[1], s[2], s[3]);
        apply_mat4_hl(s[4], s[5], s[6], s[7]);
    } else {
        apply_mat4_p3(s[0], s[1], s[2], s[3]);
        apply_mat4_p3(s[4], s[5], s[6], s[7]);
    }
    for (int i = 0; i < 4; ++i) {
        u64 sum = add_mod(s[i], s[i + 4]);
        s[i] = add_mod(s[i], sum);
        s[i + 4] = add_mod(s[i + 4], sum);
    }
}

static inline void internal_linear(Vec8& s, const Vec8& diag) {
    u64 tot = 0;
    for (int i = 0; i < 8; ++i) tot = add_mod(tot, s[i]);
    for (int i = 0; i < 8; ++i) s[i] = add_mod(tot, mul_mod(diag[i], s[i]));
}

static Vec8 state_before_last_sbox(const Vec8& x, bool is_hl, int RF, int RP) {
    const Vec8& diag = is_hl ? HL_DIAG8 : P3_DIAG8;
    int half = RF / 2;
    Vec8 s = x;
    external_linear(s, is_hl);
    for (int r = 0; r < half; ++r) {
        for (int i = 0; i < 8; ++i) s[i] = pow7(add_mod(s[i], OFFICIAL_RC8_EXT_INIT[r][i]));
        external_linear(s, is_hl);
    }
    for (int r = 0; r < RP; ++r) {
        s[0] = pow7(add_mod(s[0], OFFICIAL_RC8_INTERNAL[r]));
        internal_linear(s, diag);
    }
    for (int r = 4 - half; r < 3; ++r) {
        for (int i = 0; i < 8; ++i) s[i] = pow7(add_mod(s[i], OFFICIAL_RC8_EXT_FINAL[r][i]));
        external_linear(s, is_hl);
    }
    for (int i = 0; i < 8; ++i) s[i] = add_mod(s[i], OFFICIAL_RC8_EXT_FINAL[3][i]);
    return s;
}

static Vec8 permute_official(const Vec8& x, bool is_hl, int RF, int RP) {
    Vec8 u = state_before_last_sbox(x, is_hl, RF, RP);
    for (int i = 0; i < 8; ++i) u[i] = pow7(u[i]);
    external_linear(u, is_hl);
    return u;
}

// ============================================================================
// Radix-2 NTT & Mixed-Radix k * 2^m NTT (k in {1, 3, 5}) over Goldilocks
// ============================================================================
struct NTTPlan {
    int n;
    std::vector<u64> roots_fwd;
    std::vector<u64> roots_inv;
    u64 n_inv;

    explicit NTTPlan(int size) : n(size) {
        assert((size & (size - 1)) == 0 && size >= 2);
        n_inv = inv_mod((u64)size);
        u64 w = pow_mod(GEN, (P - 1) / (u64)size);
        u64 winv = inv_mod(w);
        roots_fwd.resize(size);
        roots_inv.resize(size);
        roots_fwd[0] = roots_inv[0] = 1;
        for (int i = 1; i < size; ++i) {
            roots_fwd[i] = mul_mod(roots_fwd[i - 1], w);
            roots_inv[i] = mul_mod(roots_inv[i - 1], winv);
        }
    }

    void ntt(u64* a, bool invert, bool parallel = false) const {
        for (int i = 1, j = 0; i < n; ++i) {
            int bit = n >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) std::swap(a[i], a[j]);
        }
        const u64* rtab = invert ? roots_inv.data() : roots_fwd.data();
        for (int len = 2; len <= n; len <<= 1) {
            int half = len >> 1;
            int step = n / len;
            if (parallel && n >= 65536 && (n / len) >= 64) {
                #pragma omp parallel for schedule(static)
                for (int i = 0; i < n; i += len) {
                    for (int j = 0; j < half; ++j) {
                        u64 u = a[i + j];
                        u64 v = mul_mod(a[i + j + half], rtab[j * step]);
                        a[i + j] = add_mod(u, v);
                        a[i + j + half] = sub_mod(u, v);
                    }
                }
            } else if (parallel && n >= 65536 && half >= 4096) {
                for (int i = 0; i < n; i += len) {
                    #pragma omp parallel for schedule(static)
                    for (int j = 0; j < half; ++j) {
                        u64 u = a[i + j];
                        u64 v = mul_mod(a[i + j + half], rtab[j * step]);
                        a[i + j] = add_mod(u, v);
                        a[i + j + half] = sub_mod(u, v);
                    }
                }
            } else {
                for (int i = 0; i < n; i += len) {
                    for (int j = 0; j < half; ++j) {
                        u64 u = a[i + j];
                        u64 v = mul_mod(a[i + j + half], rtab[j * step]);
                        a[i + j] = add_mod(u, v);
                        a[i + j + half] = sub_mod(u, v);
                    }
                }
            }
        }
        if (invert) {
            if (parallel && n >= 65536) {
                #pragma omp parallel for schedule(static)
                for (int i = 0; i < n; ++i) a[i] = mul_mod(a[i], n_inv);
            } else {
                for (int i = 0; i < n; ++i) a[i] = mul_mod(a[i], n_inv);
            }
        }
    }

    void ntt(std::vector<u64>& a, bool invert, bool parallel = false) const {
        ntt(a.data(), invert, parallel);
    }
};

static const NTTPlan& get_ntt_plan(int sz) {
    static std::vector<std::unique_ptr<NTTPlan>> cache(26);
    int lg = 0;
    while ((1 << lg) < sz) ++lg;
    assert((1 << lg) == sz && lg <= 25);
    if (!cache[lg]) cache[lg] = std::make_unique<NTTPlan>(sz);
    return *cache[lg];
}

// Mixed-radix k * M NTT (k in {1, 3, 5}, M = 2^m) for exact tight interpolation!
struct MixedNTTPlan {
    int k, M, N;
    u64 wN, wN_inv, N_inv;
    std::vector<u64> tw_fwd; // tw_fwd[r * M + q] = wN^{r * q}
    std::vector<u64> tw_inv; // tw_inv[r * M + q] = wN^{-r * q}
    u64 wk_fwd[5][5];        // w_k^{r * c}
    u64 wk_inv[5][5];        // w_k^{-r * c}

    MixedNTTPlan(int k_in, int M_in) : k(k_in), M(M_in), N(k_in * M_in) {
        assert(k == 1 || k == 3 || k == 5);
        assert((M & (M - 1)) == 0 && M >= 2);
        assert((P - 1) % (u64)N == 0);
        wN = pow_mod(GEN, (P - 1) / (u64)N);
        wN_inv = inv_mod(wN);
        N_inv = inv_mod((u64)N);
        u64 wk = pow_mod(wN, (u64)M);
        u64 wki = inv_mod(wk);
        for (int r = 0; r < k; ++r)
            for (int c = 0; c < k; ++c) {
                wk_fwd[r][c] = pow_mod(wk, (u64)(r * c));
                wk_inv[r][c] = pow_mod(wki, (u64)(r * c));
            }
        tw_fwd.resize((size_t)k * M);
        tw_inv.resize((size_t)k * M);
        for (int r = 0; r < k; ++r) {
            u64 wr = pow_mod(wN, (u64)r);
            u64 wri = pow_mod(wN_inv, (u64)r);
            u64 cur = 1, curi = 1;
            for (int q = 0; q < M; ++q) {
                tw_fwd[(size_t)r * M + q] = cur;
                tw_inv[(size_t)r * M + q] = curi;
                cur = mul_mod(cur, wr);
                curi = mul_mod(curi, wri);
            }
        }
        (void)get_ntt_plan(M); // ensure cached before parallel loops
    }

    void transform(std::vector<u64>& a, bool invert, bool parallel = false) const {
        assert((int)a.size() == N);
        const auto& planM = get_ntt_plan(M);
        if (k == 1) {
            planM.ntt(a, invert, parallel);
            return;
        }
        std::vector<std::vector<u64>> b(k, std::vector<u64>(M));
        if (parallel && N >= 65536) {
            #pragma omp parallel for schedule(static)
            for (int q = 0; q < M; ++q) {
                for (int r = 0; r < k; ++r) b[r][q] = a[(size_t)r + (size_t)k * q];
            }
        } else {
            for (int q = 0; q < M; ++q)
                for (int r = 0; r < k; ++r) b[r][q] = a[(size_t)r + (size_t)k * q];
        }
        for (int r = 0; r < k; ++r) planM.ntt(b[r], invert, parallel);
        // Note: planM.ntt(..., true) already divided by M, so for invert we only divide by k!
        u64 k_inv = inv_mod((u64)k);
        const auto& tw = invert ? tw_inv : tw_fwd;
        const auto& wk = invert ? wk_inv : wk_fwd;
        if (parallel && N >= 65536) {
            #pragma omp parallel for schedule(static)
            for (int q = 0; q < M; ++q) {
                u64 t[5];
                for (int r = 0; r < k; ++r) t[r] = mul_mod(b[r][q], tw[(size_t)r * M + q]);
                for (int c = 0; c < k; ++c) {
                    u64 acc = 0;
                    for (int r = 0; r < k; ++r) acc = add_mod(acc, mul_mod(t[r], wk[r][c]));
                    if (invert) acc = mul_mod(acc, k_inv);
                    a[(size_t)c * M + q] = acc;
                }
            }
        } else {
            for (int q = 0; q < M; ++q) {
                u64 t[5];
                for (int r = 0; r < k; ++r) t[r] = mul_mod(b[r][q], tw[(size_t)r * M + q]);
                for (int c = 0; c < k; ++c) {
                    u64 acc = 0;
                    for (int r = 0; r < k; ++r) acc = add_mod(acc, mul_mod(t[r], wk[r][c]));
                    if (invert) acc = mul_mod(acc, k_inv);
                    a[(size_t)c * M + q] = acc;
                }
            }
        }
    }
};

// ============================================================================
// Fast Polynomial Arithmetic & Half-GCD over Goldilocks
// ============================================================================
using Poly = std::vector<u64>;

static inline void trim(Poly& a) {
    while (!a.empty() && a.back() == 0) a.pop_back();
}

static Poly poly_add(const Poly& a, const Poly& b) {
    size_t n = std::max(a.size(), b.size());
    Poly r(n, 0);
    for (size_t i = 0; i < n; ++i)
        r[i] = add_mod(i < a.size() ? a[i] : 0, i < b.size() ? b[i] : 0);
    trim(r);
    return r;
}

static Poly poly_sub(const Poly& a, const Poly& b) {
    size_t n = std::max(a.size(), b.size());
    Poly r(n, 0);
    for (size_t i = 0; i < n; ++i)
        r[i] = sub_mod(i < a.size() ? a[i] : 0, i < b.size() ? b[i] : 0);
    trim(r);
    return r;
}

static Poly poly_neg(const Poly& a) {
    Poly r(a.size());
    for (size_t i = 0; i < a.size(); ++i) r[i] = a[i] ? P - a[i] : 0;
    return r;
}

static Poly poly_mul(const Poly& a, const Poly& b, bool par = false) {
    if (a.empty() || b.empty()) return {};
    size_t need = a.size() + b.size() - 1;
    if (std::min(a.size(), b.size()) <= 64) {
        Poly r(need, 0);
        for (size_t i = 0; i < a.size(); ++i)
            if (a[i])
                for (size_t j = 0; j < b.size(); ++j)
                    r[i + j] = add_mod(r[i + j], mul_mod(a[i], b[j]));
        trim(r);
        return r;
    }
    int sz = 1;
    while ((size_t)sz < need) sz <<= 1;
    const auto& plan = get_ntt_plan(sz);
    Poly fa(sz, 0), fb(sz, 0);
    std::copy(a.begin(), a.end(), fa.begin());
    std::copy(b.begin(), b.end(), fb.begin());
    plan.ntt(fa, false, par);
    plan.ntt(fb, false, par);
    if (par && sz >= 65536) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < sz; ++i) fa[i] = mul_mod(fa[i], fb[i]);
    } else {
        for (int i = 0; i < sz; ++i) fa[i] = mul_mod(fa[i], fb[i]);
    }
    plan.ntt(fa, true, par);
    fa.resize(need);
    trim(fa);
    return fa;
}

static Poly poly_inv_series(const Poly& f, size_t k, bool par = false) {
    Poly g = {inv_mod(f[0])};
    for (size_t m = 1; m < k; m <<= 1) {
        size_t m2 = std::min(2 * m, k);
        Poly f_trunc(std::min(f.size(), m2));
        for (size_t i = 0; i < f_trunc.size(); ++i) f_trunc[i] = f[i];
        Poly fg = poly_mul(f_trunc, g, par);
        fg.resize(m2, 0);
        for (size_t i = 0; i < m2; ++i) fg[i] = fg[i] ? P - fg[i] : 0;
        fg[0] = add_mod(fg[0], 2);
        g = poly_mul(g, fg, par);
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
    u64 ilb = inv_mod(b.back());
    Poly q(a.size() - db, 0);
    while (a.size() > db) {
        u64 c = mul_mod(a.back(), ilb);
        size_t sh = a.size() - 1 - db;
        q[sh] = c;
        for (size_t i = 0; i <= db; ++i)
            a[sh + i] = sub_mod(a[sh + i], mul_mod(c, b[i]));
        trim(a);
    }
    trim(q);
    return {q, a};
}

static std::pair<Poly, Poly> poly_divmod(const Poly& a, const Poly& b, bool par = false) {
    assert(!b.empty());
    if (a.size() < b.size()) return {{}, a};
    size_t db = b.size() - 1;
    size_t qlen = a.size() - db;
    if (db <= 64 || qlen <= 64) return poly_divmod_schoolbook(a, b);
    Poly rev_a(qlen), rev_b(std::min(b.size(), qlen));
    size_t da = a.size() - 1;
    for (size_t i = 0; i < qlen; ++i) rev_a[i] = a[da - i];
    for (size_t i = 0; i < rev_b.size(); ++i) rev_b[i] = b[db - i];
    Poly inv_rb = poly_inv_series(rev_b, qlen, par);
    Poly q_rev = poly_mul(rev_a, inv_rb, par);
    q_rev.resize(qlen, 0);
    Poly q(q_rev.rbegin(), q_rev.rend());
    trim(q);
    Poly qb = poly_mul(q, b, par);
    Poly r = poly_sub(a, qb);
    return {q, r};
}

struct PolyMat2 {
    Poly a, b, c, d;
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
    size_t m = (a.size()) / 2;
    if (b.empty() || b.size() - 1 < m) return {{1}, {}, {}, {1}};
    if (a.size() <= 192) {
        PolyMat2 M = {{1}, {}, {}, {1}};
        while (!b.empty() && b.size() - 1 >= m) {
            auto [q, r] = poly_divmod_schoolbook(a, b);
            PolyMat2 step = {{}, {1}, {1}, poly_neg(q)};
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
    PolyMat2 step = {{}, {1}, {1}, poly_neg(q)};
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
        u64 il = inv_mod(a.back());
        for (u64& c : a) c = mul_mod(c, il);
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
        u64 il = inv_mod(mod_in.back());
        for (u64& c : mod_in) c = mul_mod(c, il);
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

static Poly poly_pow_mod(Poly base, u64 exp, const FastPolyMod& fm, bool par = false) {
    Poly res = {1};
    base = fm.reduce(base, par);
    while (exp) {
        if (exp & 1ULL) res = fm.reduce(poly_mul(res, base, par), par);
        exp >>= 1;
        if (exp) base = fm.reduce(poly_mul(base, base, par), par);
    }
    return res;
}

static std::vector<u64> find_roots_fp(Poly f, bool par = true) {
    trim(f);
    if (f.size() <= 1) return {};
    FastPolyMod fm(f, par);
    Poly xp = poly_pow_mod({0, 1}, P, fm, par);
    Poly g = poly_gcd_fast(fm.m, poly_sub(xp, {0, 1}), par);
    if (g.size() <= 1) return {};

    std::vector<u64> roots;
    std::vector<Poly> stack = {g};
    std::mt19937_64 rng(20261222ULL);
    while (!stack.empty()) {
        Poly h = std::move(stack.back());
        stack.pop_back();
        size_t dh = h.size() - 1;
        if (dh == 0) continue;
        if (dh == 1) {
            roots.push_back(sub_mod(0, h[0]));
            continue;
        }
        bool p_sub = par && (dh >= 2048);
        FastPolyMod fmh(h, p_sub);
        while (true) {
            u64 a = rng() % P;
            Poly t = poly_pow_mod({a, 1}, (P - 1) >> 1, fmh, p_sub);
            Poly d = poly_gcd_fast(fmh.m, poly_sub(t, {1}), p_sub);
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
// Ultra-Fast Zero-Allocation In-Place Fused 1-Pass PRS Resultant
// ============================================================================
static u64 poly_resultant_inplace(u64* A, int da, u64* B, int db) {
    while (da >= 0 && A[da] == 0) --da;
    while (db >= 0 && B[db] == 0) --db;
    if (da < 0 || db < 0) return 0;
    u64 res = 1;
    while (true) {
        if (db == 0) return mul_mod(res, pow_mod(B[0], (u64)da));
        if (da == 0) return mul_mod(res, pow_mod(A[0], (u64)db));
        if (da < db) {
            if ((da & 1) && (db & 1)) res = res ? P - res : 0;
            std::swap(A, B);
            std::swap(da, db);
        }
        u64 lb = B[db];
        u64 ilb = inv_mod(lb);
        int orig_da = da;
        if (da == db + 1) {
            u64 c1 = mul_mod(A[db + 1], ilb);
            u64 a_mid_db = sub_mod(A[db], mul_mod(c1, B[db - 1]));
            u64 c0 = mul_mod(a_mid_db, ilb);
            A[0] = sub_mod(A[0], mul_mod(c0, B[0]));
            for (int i = 1; i < db; ++i) {
                A[i] = sub_mod(A[i], mul2_add_mod(c1, B[i - 1], c0, B[i]));
            }
            da = db - 1;
            while (da >= 0 && A[da] == 0) --da;
        } else {
            while (da >= db) {
                u64 c = mul_mod(A[da], ilb);
                int sh = da - db;
                for (int i = 0; i < db; ++i)
                    A[sh + i] = sub_mod(A[sh + i], mul_mod(c, B[i]));
                A[da] = 0;
                --da;
                while (da >= 0 && A[da] == 0) --da;
            }
        }
        if (da < 0) return 0;
        if ((orig_da & 1) && (db & 1)) res = res ? P - res : 0;
        int diff = orig_da - da;
        if (diff == 1) res = mul_mod(res, lb);
        else if (diff == 2) res = mul_mod(res, mul_mod(lb, lb));
        else res = mul_mod(res, pow_mod(lb, (u64)diff));
        std::swap(A, B);
        std::swap(da, db);
    }
}

// ============================================================================
// JSON Output Helper
// ============================================================================
static std::string hex64(u64 v) {
    std::ostringstream os;
    os << "\"0x" << std::hex << std::setfill('0') << std::setw(16) << v << "\"";
    return os.str();
}

static void write_gl_json(
    const std::string& path,
    const std::string& id,
    const std::string& variant,
    const std::string& mode,
    int RF, int RP,
    int deg_X, int deg_R, int Nx, int Ny,
    int trial_used, int num_y_roots, int omp_threads, double elapsed_sec,
    const Vec4& target_h,
    const std::vector<Vec8>& xs,
    const std::vector<Vec8>& ys,
    const std::vector<Vec4>& projs
) {
    std::ofstream out(path);
    out << "{\n";
    out << "  \"id\": \"" << id << "\",\n";
    out << "  \"instance\": \"Poseidon2-64 Goldilocks t=8 (" << variant << ")\",\n";
    out << "  \"variant\": \"" << variant << "\",\n";
    out << "  \"mode\": \"" << mode << "\",\n";
    out << "  \"p\": \"0xffffffff00000001\",\n";
    out << "  \"d\": 7,\n";
    out << "  \"t\": 8,\n";
    out << "  \"RF\": " << RF << ",\n";
    out << "  \"RP\": " << RP << ",\n";
    out << "  \"deg_X\": " << deg_X << ",\n";
    out << "  \"deg_R\": " << deg_R << ",\n";
    out << "  \"Nx\": " << Nx << ",\n";
    out << "  \"Ny\": " << Ny << ",\n";
    out << "  \"trial_used\": " << trial_used << ",\n";
    out << "  \"num_y_roots\": " << num_y_roots << ",\n";
    out << "  \"omp_threads\": " << omp_threads << ",\n";
    out << "  \"elapsed_sec\": " << std::fixed << std::setprecision(3) << elapsed_sec << ",\n";
    out << "  \"target_h\": [";
    for (int i = 0; i < 4; ++i) out << (i ? ", " : "") << hex64(target_h[i]);
    out << "],\n";
    out << "  \"witnesses\": [\n";
    for (size_t w = 0; w < xs.size(); ++w) {
        out << "    {\n";
        out << "      \"x\": [";
        for (int i = 0; i < 8; ++i) out << (i ? ", " : "") << hex64(xs[w][i]);
        out << "],\n";
        out << "      \"y\": [";
        for (int i = 0; i < 8; ++i) out << (i ? ", " : "") << hex64(ys[w][i]);
        out << "],\n";
        out << "      \"proj_m4inv_cff_minus_h\": [";
        for (int i = 0; i < 4; ++i) out << (i ? ", " : "") << hex64(projs[w][i]);
        out << "]\n";
        out << "    }" << (w + 1 < xs.size() ? "," : "") << "\n";
    }
    out << "  ]\n";
    out << "}\n";
}

// ============================================================================
// Solver 1: RF=2, RP=4 FULL 256-bit 6-round C_FF + C_noFF Collision (deg_R = 2401)
// ============================================================================
static void solve_rf2_rp4_full256(bool is_hl, const std::string& out_dir) {
    auto t0 = std::chrono::steady_clock::now();
    std::string var = is_hl ? "hl" : "p3";
    std::string id = "gl8_rf2_rp4_full256_" + var;
    u64 lam = pow_mod(P - 2, ALPHA_INV);
    const Mat4& M4 = is_hl ? HL_M4 : P3_M4;
    Mat4 M4_inv = inv4(M4);
    const Vec8& diag = is_hl ? HL_DIAG8 : P3_DIAG8;
    const Vec8& C0 = OFFICIAL_RC8_EXT_INIT[0];
    const Vec8& Cf = OFFICIAL_RC8_EXT_FINAL[3];

    u64 inv3 = inv_mod(3), inv130 = inv_mod(130), inv387 = inv_mod(387);
    Vec4 diff_c0{};
    for (int i = 0; i < 4; ++i) diff_c0[i] = sub_mod(C0[4 + i], add_mod(C0[i], C0[i]));
    Vec4 h_star = mv4(M4_inv, diff_c0);
    for (int i = 0; i < 4; ++i) h_star[i] = mul_mod(h_star[i], inv3);
    Vec4 M4_hs = mv4(M4, h_star);
    Vec4 c0_sh{};
    for (int i = 0; i < 4; ++i) c0_sh[i] = add_mod(add_mod(M4_hs[i], M4_hs[i]), C0[i]);

    u64 rc0 = OFFICIAL_RC8_INTERNAL[0];
    u64 rc1 = OFFICIAL_RC8_INTERNAL[1];
    u64 rc2 = OFFICIAL_RC8_INTERNAL[2];
    u64 rc3 = OFFICIAL_RC8_INTERNAL[3];

    // Linear map: (s3, s2, u2, u3, s1, s0, u0, S) -> [r0, r1, r2, r3, y2, y3]
    auto lin_map = [&](u64 s3, u64 s2, u64 u2, u64 u3, u64 s1, u64 s0, u64 u0, u64 S) {
        u64 u1 = sub_mod(sub_mod(S, u2), u3);
        Vec8 v0 = {s0, mul_mod(130, u1), mul_mod(130, u2), mul_mod(130, u3),
                   mul_mod(257, u0), mul_mod(257, u1), mul_mod(257, u2), mul_mod(257, u3)};
        internal_linear(v0, diag); // st1
        Vec8 st2 = v0; st2[0] = s1;
        internal_linear(st2, diag);
        u64 y2 = add_mod(st2[0], rc2);
        Vec8 st3 = st2; st3[0] = s2;
        internal_linear(st3, diag);
        u64 y3 = add_mod(st3[0], rc3);
        Vec8 st4 = st3; st4[0] = s3;
        internal_linear(st4, diag);
        std::array<u64, 6> out{};
        for (int i = 0; i < 4; ++i) {
            u64 ui = add_mod(st4[i], Cf[i]);
            u64 u4i = add_mod(st4[4 + i], Cf[4 + i]);
            out[i] = sub_mod(u4i, mul_mod(lam, ui));
        }
        out[4] = y2;
        out[5] = y3;
        return out;
    };

    auto b0 = lin_map(0, 0, 0, 0, 0, 0, 0, 0);
    std::array<std::array<u64, 6>, 8> cols{};
    for (int k = 0; k < 8; ++k) {
        u64 a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        a[k] = 1;
        auto r = lin_map(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
        for (int i = 0; i < 6; ++i) cols[k][i] = sub_mod(r[i], b0[i]);
    }
    // Invert 4x4 block for (s3, s2, u2, u3) from r0..r3 = 0
    Mat4 A4{};
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            A4[r][c] = cols[c][r];
    Mat4 A4_inv = inv4(A4);

    // Express [s3, s2, u2, u3] = vc + v_s1*s1 + v_s0*s0 + v_u0*u0 + v_S*S
    auto solve4 = [&](const Vec4& neg_rhs) {
        Vec4 rhs{};
        for (int i = 0; i < 4; ++i) rhs[i] = sub_mod(0, neg_rhs[i]);
        return mv4(A4_inv, rhs);
    };
    Vec4 vc = solve4({b0[0], b0[1], b0[2], b0[3]});
    Vec4 v_s1 = solve4({cols[4][0], cols[4][1], cols[4][2], cols[4][3]});
    Vec4 v_s0 = solve4({cols[5][0], cols[5][1], cols[5][2], cols[5][3]});
    Vec4 v_u0 = solve4({cols[6][0], cols[6][1], cols[6][2], cols[6][3]});
    Vec4 v_S  = solve4({cols[7][0], cols[7][1], cols[7][2], cols[7][3]});

    // Given (y0, y1): u0 = (y0 - rc0)/130, s0 = y0^7,
    // y1 = 387*S + 257*u0 + (1 + diag[0])*s0 + rc1 => S = (y1 - rc1 - 257*u0 - (1+diag[0])*s0)/387
    u64 one_plus_d0 = add_mod(1, diag[0]);
    auto eval_FG_pt = [&](u64 y0, u64 y1, u64& F_out, u64& G_out) {
        u64 u0 = mul_mod(sub_mod(y0, rc0), inv130);
        u64 s0 = pow7(y0);
        u64 s1 = pow7(y1);
        u64 S = mul_mod(sub_mod(sub_mod(sub_mod(y1, rc1), mul_mod(257, u0)), mul_mod(one_plus_d0, s0)), inv387);
        Vec4 sol{};
        for (int i = 0; i < 4; ++i) {
            u64 v = vc[i];
            v = add_mod(v, mul_mod(v_s1[i], s1));
            v = add_mod(v, mul_mod(v_s0[i], s0));
            v = add_mod(v, mul_mod(v_u0[i], u0));
            v = add_mod(v, mul_mod(v_S[i], S));
            sol[i] = v;
        }
        auto res = lin_map(sol[0], sol[1], sol[2], sol[3], s1, s0, u0, S);
        F_out = sub_mod(pow7(res[4]), sol[1]); // y2^7 - s2
        G_out = sub_mod(pow7(res[5]), sol[0]); // y3^7 - s3
    };

    // deg_{y1}(F) = 49, deg_{y1}(G) = 49, deg(Res_{y1}) = 7^4 = 2401!
    int Nx = 64, Ny = 4096;
    const auto& planX = get_ntt_plan(Nx);
    const auto& planY = get_ntt_plan(Ny);

    std::vector<u64> R_eval(Ny, 0);
    #pragma omp parallel
    {
        std::vector<u64> fv(Nx), gv(Nx);
        #pragma omp for schedule(dynamic, 16)
        for (int k = 0; k < Ny; ++k) {
            u64 y0 = planY.roots_fwd[k];
            for (int j = 0; j < Nx; ++j)
                eval_FG_pt(y0, planX.roots_fwd[j], fv[j], gv[j]);
            planX.ntt(fv.data(), true, false);
            planX.ntt(gv.data(), true, false);
            int da = Nx - 1, db = Nx - 1;
            while (da >= 0 && fv[da] == 0) --da;
            while (db >= 0 && gv[db] == 0) --db;
            R_eval[k] = poly_resultant_inplace(fv.data(), da, gv.data(), db);
        }
    }
    planY.ntt(R_eval, true, true);
    trim(R_eval);
    int deg_R = (int)R_eval.size() - 1;
    auto y0_roots = find_roots_fp(R_eval, true);

    std::vector<Vec8> xs, ys;
    std::vector<Vec4> projs;
    for (u64 y0 : y0_roots) {
        std::vector<u64> fv(Nx), gv(Nx);
        for (int j = 0; j < Nx; ++j) eval_FG_pt(y0, planX.roots_fwd[j], fv[j], gv[j]);
        planX.ntt(fv, true, false);
        planX.ntt(gv, true, false);
        trim(fv); trim(gv);
        Poly g = poly_gcd_fast(fv, gv, false);
        for (u64 y1 : find_roots_fp(g, false)) {
            u64 u0 = mul_mod(sub_mod(y0, rc0), inv130);
            u64 s0 = pow7(y0);
            u64 s1 = pow7(y1);
            u64 S = mul_mod(sub_mod(sub_mod(sub_mod(y1, rc1), mul_mod(257, u0)), mul_mod(one_plus_d0, s0)), inv387);
            Vec4 sol{};
            for (int i = 0; i < 4; ++i) {
                u64 v = vc[i];
                v = add_mod(v, mul_mod(v_s1[i], s1));
                v = add_mod(v, mul_mod(v_s0[i], s0));
                v = add_mod(v, mul_mod(v_u0[i], u0));
                v = add_mod(v, mul_mod(v_S[i], S));
                sol[i] = v;
            }
            u64 u2 = sol[2], u3 = sol[3];
            u64 u1 = sub_mod(sub_mod(S, u2), u3);
            Vec4 W = mv4(M4_inv, {u0, u1, u2, u3});
            Vec4 Z{};
            for (int i = 0; i < 4; ++i) Z[i] = sub_mod(pow_mod(W[i], ALPHA_INV), c0_sh[i]);
            Vec4 xb = mv4(M4_inv, Z);
            Vec8 x_sol = {h_star[0], h_star[1], h_star[2], h_star[3], xb[0], xb[1], xb[2], xb[3]};
            Vec8 y_out = permute_official(x_sol, is_hl, 2, 4);
            // Verify ALL 4 output lanes: C_noFF == 0^4 AND C_FF == h_star!
            for (int i = 0; i < 4; ++i) {
                assert(y_out[i] == 0);
                assert(add_mod(y_out[i], x_sol[i]) == h_star[i]);
            }
            xs.push_back(x_sol);
            ys.push_back(y_out);
            projs.push_back({0, 0, 0, 0});
        }
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    int nthreads = 1;
    #ifdef _OPENMP
    nthreads = omp_get_max_threads();
    #endif
    std::cout << "[VERIFIED] " << id << " | RF=2, RP=4 FULL 256-bit C_FF+C_noFF (" << xs.size()
              << " roots, deg_R=" << deg_R << ", " << std::fixed << std::setprecision(2)
              << secs << "s)\n" << std::flush;
    write_gl_json(out_dir + "/" + id + ".json", id, var,
                  xs.size() >= 2 ? "full_256bit_C_FF_and_C_noFF_collision_h_star"
                                 : "full_256bit_C_FF_and_C_noFF_preimage_h_star",
                  2, 4, 49, deg_R, Nx, Ny, 1, (int)y0_roots.size(), nthreads, secs, h_star, xs, ys, projs);
}

// ============================================================================
// Solver 2: RF=2, RP=5 (7-round) 2D (row0(M4), col_sums(M4)) Nullspace C_FF Witness
// Exact deg_T = 343, deg(Res_T) = 343! Finds >= 2 distinct witnesses!
// ============================================================================
static void solve_rf2_rp5_2d_nullspace(bool is_hl, int RP, const std::string& out_dir) {
    auto t0 = std::chrono::steady_clock::now();
    std::string var = is_hl ? "hl" : "p3";
    std::string id = "gl8_rf2_rp" + std::to_string(RP) + "_2dnull_" + var;
    u64 lam = pow_mod(P - 2, ALPHA_INV);
    const Mat4& M4 = is_hl ? HL_M4 : P3_M4;
    Mat4 M4_inv = inv4(M4);
    const Vec8& diag = is_hl ? HL_DIAG8 : P3_DIAG8;
    const Vec8& C0 = OFFICIAL_RC8_EXT_INIT[0];
    const Vec8& Cf = OFFICIAL_RC8_EXT_FINAL[3];

    u64 inv3 = inv_mod(3);
    Vec4 diff_c0{};
    for (int i = 0; i < 4; ++i) diff_c0[i] = sub_mod(C0[4 + i], add_mod(C0[i], C0[i]));
    Vec4 h_star = mv4(M4_inv, diff_c0);
    for (int i = 0; i < 4; ++i) h_star[i] = mul_mod(h_star[i], inv3);
    Vec4 M4_hs = mv4(M4, h_star);
    Vec4 c0_sh{};
    for (int i = 0; i < 4; ++i) c0_sh[i] = add_mod(add_mod(M4_hs[i], M4_hs[i]), C0[i]);

    // 2D nullspace of [row0(M4); col_sums(M4)]
    Vec4 row0{}, csum{};
    for (int j = 0; j < 4; ++j) {
        row0[j] = M4[0][j];
        u64 s = 0;
        for (int r = 0; r < 4; ++r) s = add_mod(s, M4[r][j]);
        csum[j] = s;
    }
    u64 det2 = sub_mod(mul_mod(row0[0], csum[1]), mul_mod(row0[1], csum[0]));
    assert(det2 != 0);
    u64 idet2 = inv_mod(det2);
    auto solve2 = [&](u64 b0, u64 b1) -> std::pair<u64, u64> {
        u64 x0 = mul_mod(idet2, sub_mod(mul_mod(csum[1], b0), mul_mod(row0[1], b1)));
        u64 x1 = mul_mod(idet2, sub_mod(mul_mod(row0[0], b1), mul_mod(csum[0], b0)));
        return {x0, x1};
    };
    auto [v1_0, v1_1] = solve2(sub_mod(0, row0[2]), sub_mod(0, csum[2]));
    auto [v2_0, v2_1] = solve2(sub_mod(0, row0[3]), sub_mod(0, csum[3]));
    Vec4 v1 = {v1_0, v1_1, 1, 0};
    Vec4 v2 = {v2_0, v2_1, 0, 1};

    int exp_deg = 1;
    for (int i = 0; i < RP - 2; ++i) exp_deg *= 7; // 343 for RP=5, 2401 for RP=6
    int N = 1;
    while (N <= exp_deg + 8) N <<= 1;
    const auto& plan = get_ntt_plan(N);

    std::vector<Vec8> xs, ys;
    std::vector<Vec4> projs;
    int deg_T = -1, deg_R = -1, last_trial = 0, last_roots = 0;

    for (int trial = 1; trial <= 10 && xs.size() < 2; ++trial) {
        last_trial = trial;
        Vec4 base = {
            (0x1111111111111111ULL * (u64)trial) % P,
            (0x2222222222222222ULL * (u64)trial + 7ULL) % P,
            (0x3333333333333333ULL * (u64)trial + 13ULL) % P,
            (0x4444444444444444ULL * (u64)trial + 29ULL) % P
        };

        auto eval_pt = [&](u64 T, u64 Y, u64& r0_o, u64& r1_o) {
            Vec8 w{};
            for (int j = 0; j < 4; ++j) {
                u64 wj = add_mod(base[j], add_mod(mul_mod(T, v1[j]), mul_mod(Y, v2[j])));
                w[j] = wj;
                w[4 + j] = mul_mod(128, wj);
            }
            external_linear(w, is_hl);
            for (int r = 0; r < RP; ++r) {
                w[0] = pow7(add_mod(w[0], OFFICIAL_RC8_INTERNAL[r]));
                internal_linear(w, diag);
            }
            u64 u0 = add_mod(w[0], Cf[0]), u4 = add_mod(w[4], Cf[4]);
            u64 u1 = add_mod(w[1], Cf[1]), u5 = add_mod(w[5], Cf[5]);
            r0_o = sub_mod(u4, mul_mod(lam, u0));
            r1_o = sub_mod(u5, mul_mod(lam, u1));
        };

        std::vector<u64> R_eval(N, 0);
        #pragma omp parallel
        {
            std::vector<u64> pv(N), qv(N);
            #pragma omp for schedule(dynamic, 16)
            for (int k = 0; k < N; ++k) {
                u64 Y = plan.roots_fwd[k];
                for (int j = 0; j < N; ++j) eval_pt(plan.roots_fwd[j], Y, pv[j], qv[j]);
                plan.ntt(pv.data(), true, false);
                plan.ntt(qv.data(), true, false);
                int da = N - 1, db = N - 1;
                while (da >= 0 && pv[da] == 0) --da;
                while (db >= 0 && qv[db] == 0) --db;
                R_eval[k] = poly_resultant_inplace(pv.data(), da, qv.data(), db);
            }
        }
        plan.ntt(R_eval, true, true);
        trim(R_eval);
        deg_R = (int)R_eval.size() - 1;
        assert(deg_R == exp_deg);
        auto y_roots = find_roots_fp(R_eval, true);
        last_roots = (int)y_roots.size();
        for (u64 Y0 : y_roots) {
            std::vector<u64> pv(N), qv(N);
            for (int j = 0; j < N; ++j) eval_pt(plan.roots_fwd[j], Y0, pv[j], qv[j]);
            plan.ntt(pv, true, false);
            plan.ntt(qv, true, false);
            trim(pv); trim(qv);
            deg_T = std::max((int)pv.size() - 1, (int)qv.size() - 1);
            assert(deg_T == exp_deg);
            Poly g = poly_gcd_fast(pv, qv, false);
            for (u64 T0 : find_roots_fp(g, false)) {
                Vec4 W{};
                for (int j = 0; j < 4; ++j)
                    W[j] = add_mod(base[j], add_mod(mul_mod(T0, v1[j]), mul_mod(Y0, v2[j])));
                Vec4 Z{};
                for (int i = 0; i < 4; ++i) Z[i] = sub_mod(pow_mod(W[i], ALPHA_INV), c0_sh[i]);
                Vec4 xb = mv4(M4_inv, Z);
                Vec8 x_sol = {h_star[0], h_star[1], h_star[2], h_star[3], xb[0], xb[1], xb[2], xb[3]};
                Vec8 y_out = permute_official(x_sol, is_hl, 2, RP);
                Vec4 diff_ff{}, diff_noff{};
                for (int i = 0; i < 4; ++i) {
                    diff_ff[i] = sub_mod(add_mod(y_out[i], x_sol[i]), h_star[i]);
                    diff_noff[i] = y_out[i];
                }
                Vec4 p_ff = mv4(M4_inv, diff_ff);
                Vec4 p_nf = mv4(M4_inv, diff_noff);
                assert(p_ff[0] == 0 && p_ff[1] == 0 && p_nf[0] == 0 && p_nf[1] == 0);
                if (xs.empty() || x_sol != xs[0]) {
                    xs.push_back(x_sol);
                    ys.push_back(y_out);
                    projs.push_back(p_ff);
                }
                if (xs.size() >= 2) break;
            }
            if (xs.size() >= 2) break;
        }
    }
    assert(xs.size() >= 2 && xs[0] != xs[1]);
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    int nthreads = 1;
    #ifdef _OPENMP
    nthreads = omp_get_max_threads();
    #endif
    std::cout << "[VERIFIED] " << id << " | RF=2, RP=" << RP << " 2D-nullspace 128-bit projected C_FF+C_noFF collision ("
              << xs.size() << " distinct witnesses, deg_T=" << deg_T << ", deg_R=" << deg_R << ", "
              << std::fixed << std::setprecision(2) << secs << "s)\n" << std::flush;
    write_gl_json(out_dir + "/" + id + ".json", id, var,
                  "128bit_projected_C_FF_and_C_noFF_collision_2d_nullspace",
                  2, RP, deg_T, deg_R, N, N, last_trial, last_roots, nthreads, secs, h_star, xs, ys, projs);
}

// ============================================================================
// Solver 3: Theorem 2 Arbitrary 256-bit Target h for RF=4, RP=2 & RF=6, RP=0
// Uses mixed-radix k * 2^m NTT (Nx = 5*512 = 2560, Ny = 131072 or 3*2^21 = 6291456)!
// ============================================================================
static void solve_arbitrary_target(
    const std::string& id,
    bool is_hl,
    int RF, int RP,
    int kx, int Mx,
    int ky, int My,
    int exp_dx, int exp_di,
    const Vec4& h,
    const std::string& out_dir,
    int max_trials = 6
) {
    auto t_start = std::chrono::steady_clock::now();
    std::string var = is_hl ? "hl" : "p3";
    u64 lam = pow_mod(P - 2, ALPHA_INV);
    const Mat4& M4 = is_hl ? HL_M4 : P3_M4;
    Mat4 M4_inv = inv4(M4);
    Mat4 M4_sq = mm4(M4, M4);
    const Vec8& C0 = OFFICIAL_RC8_EXT_INIT[0];

    Vec4 M4h = mv4(M4, h);
    u64 rhs0 = sub_mod(add_mod(sub_mod(0, mul_mod(3, M4h[0])), C0[4]), mul_mod(2, C0[0]));
    u64 rhs1 = sub_mod(add_mod(sub_mod(0, mul_mod(3, M4h[1])), C0[5]), mul_mod(2, C0[1]));
    u64 m00 = mul_mod(3, M4_sq[0][2]), m01 = mul_mod(3, M4_sq[0][3]);
    u64 m10 = mul_mod(3, M4_sq[1][2]), m11 = mul_mod(3, M4_sq[1][3]);
    u64 det = sub_mod(mul_mod(m00, m11), mul_mod(m01, m10));
    assert(det != 0);
    u64 idet = inv_mod(det);
    u64 a2 = mul_mod(idet, sub_mod(mul_mod(m11, rhs0), mul_mod(m01, rhs1)));
    u64 a3 = mul_mod(idet, sub_mod(mul_mod(m00, rhs1), mul_mod(m10, rhs0)));

    Vec4 dx = mv4(M4, {0, 0, a2, a3});
    Vec4 x_top{};
    for (int i = 0; i < 4; ++i) x_top[i] = add_mod(h[i], dx[i]);
    Vec4 M4_xtop = mv4(M4, x_top);
    Vec4 c0_shift{};
    for (int i = 0; i < 4; ++i) c0_shift[i] = add_mod(mul_mod(2, M4_xtop[i]), C0[i]);

    MixedNTTPlan planX(kx, Mx);
    MixedNTTPlan planY(ky, My);
    int Nx = planX.N, Ny = planY.N;

    // Precompute X_j^{1/7} and Y_k^{1/7} via multiplicative homomorphism
    u64 wx_inv7 = pow_mod(planX.wN, ALPHA_INV);
    u64 wy_inv7 = pow_mod(planY.wN, ALPHA_INV);
    std::vector<u64> Zx(Nx), Zy(Ny);
    Zx[0] = Zy[0] = 1;
    for (int j = 1; j < Nx; ++j) Zx[j] = mul_mod(Zx[j - 1], wx_inv7);
    for (int k = 1; k < Ny; ++k) Zy[k] = mul_mod(Zy[k - 1], wy_inv7);

    int nthreads = 1;
    #ifdef _OPENMP
    nthreads = omp_get_max_threads();
    #endif
    std::cout << "[START] " << id << " | GL-8 (" << var << ") RF=" << RF << " RP=" << RP
              << " Nx=" << Nx << " Ny=" << Ny << " threads=" << nthreads << "\n" << std::flush;

    for (int trial = 1; trial <= max_trials; ++trial) {
        u64 c2 = (0x1111111111111111ULL * (u64)trial) % P;
        u64 c3 = (0x2222222222222222ULL + (u64)trial) % P;

        Vec4 base_v = {sub_mod(0, c0_shift[0]), sub_mod(0, c0_shift[1]), c2, c3};
        Vec4 base_xb = mv4(M4_inv, base_v);

        // Quick probe for exact deg_X
        {
            std::vector<u64> pv(Nx), qv(Nx);
            u64 z1 = Zy[1];
            Vec4 xb_y;
            for (int i = 0; i < 4; ++i) xb_y[i] = add_mod(base_xb[i], mul_mod(M4_inv[i][1], z1));
            for (int j = 0; j < Nx; ++j) {
                u64 z0 = Zx[j];
                Vec8 x_in = {x_top[0], x_top[1], x_top[2], x_top[3],
                             add_mod(xb_y[0], mul_mod(M4_inv[0][0], z0)),
                             add_mod(xb_y[1], mul_mod(M4_inv[1][0], z0)),
                             add_mod(xb_y[2], mul_mod(M4_inv[2][0], z0)),
                             add_mod(xb_y[3], mul_mod(M4_inv[3][0], z0))};
                Vec8 u = state_before_last_sbox(x_in, is_hl, RF, RP);
                pv[j] = sub_mod(u[4], mul_mod(lam, u[0]));
                qv[j] = sub_mod(u[5], mul_mod(lam, u[1]));
            }
            planX.transform(pv, true, false);
            planX.transform(qv, true, false);
            trim(pv); trim(qv);
            assert((int)pv.size() - 1 == exp_dx && (int)qv.size() - 1 == exp_dx);
            std::cout << "  [trial " << trial << "] verified exact deg_X = (" << ((int)pv.size() - 1)
                      << ", " << ((int)qv.size() - 1) << ")\n" << std::flush;
        }

        std::vector<u64> R_eval(Ny, 0);
        auto t_ev0 = std::chrono::steady_clock::now();
        std::atomic<int> done_cnt{0};
        int report_step = std::max(1, Ny / 10);

        #pragma omp parallel
        {
            std::vector<u64> pv(Nx), qv(Nx);
            #pragma omp for schedule(dynamic, 32)
            for (int k = 0; k < Ny; ++k) {
                u64 z1 = Zy[k];
                Vec4 xb_y;
                for (int i = 0; i < 4; ++i) xb_y[i] = add_mod(base_xb[i], mul_mod(M4_inv[i][1], z1));
                for (int j = 0; j < Nx; ++j) {
                    u64 z0 = Zx[j];
                    Vec8 x_in = {x_top[0], x_top[1], x_top[2], x_top[3],
                                 add_mod(xb_y[0], mul_mod(M4_inv[0][0], z0)),
                                 add_mod(xb_y[1], mul_mod(M4_inv[1][0], z0)),
                                 add_mod(xb_y[2], mul_mod(M4_inv[2][0], z0)),
                                 add_mod(xb_y[3], mul_mod(M4_inv[3][0], z0))};
                    Vec8 u = state_before_last_sbox(x_in, is_hl, RF, RP);
                    pv[j] = sub_mod(u[4], mul_mod(lam, u[0]));
                    qv[j] = sub_mod(u[5], mul_mod(lam, u[1]));
                }
                planX.transform(pv, true, false);
                planX.transform(qv, true, false);
                int da = Nx - 1, db = Nx - 1;
                while (da >= 0 && pv[da] == 0) --da;
                while (db >= 0 && qv[db] == 0) --db;
                R_eval[k] = poly_resultant_inplace(pv.data(), da, qv.data(), db);
                if (Ny >= 1000000) {
                    int c = done_cnt.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (c % report_step == 0 || c == Ny) {
                        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ev0).count();
                        #pragma omp critical
                        std::cout << "    [progress] " << c << "/" << Ny << " ("
                                  << std::fixed << std::setprecision(1) << (100.0 * c / Ny)
                                  << "%, " << dt << "s elapsed)\n" << std::flush;
                    }
                }
            }
        }
        double ev_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ev0).count();
        auto t_interp0 = std::chrono::steady_clock::now();
        planY.transform(R_eval, true, true);
        trim(R_eval);
        int deg_R = (int)R_eval.size() - 1;
        double interp_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_interp0).count();
        std::cout << "  [trial " << trial << "] eval+PRS=" << std::fixed << std::setprecision(2)
                  << ev_sec << "s | interp=" << interp_sec << "s | exact deg(Res_X)=" << deg_R
                  << " (expected " << exp_di << ")\n" << std::flush;
        assert(deg_R == exp_di);

        auto t_rf0 = std::chrono::steady_clock::now();
        auto y_roots = find_roots_fp(R_eval, true);
        double rf_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_rf0).count();
        std::cout << "  [trial " << trial << "] root-finding=" << rf_sec << "s | found "
                  << y_roots.size() << " roots in F_p\n" << std::flush;
        if (y_roots.empty()) continue;

        std::vector<Vec8> xs, ys;
        std::vector<Vec4> projs;
        for (u64 y0 : y_roots) {
            u64 z1 = pow_mod(y0, ALPHA_INV);
            Vec4 xb_y;
            for (int i = 0; i < 4; ++i) xb_y[i] = add_mod(base_xb[i], mul_mod(M4_inv[i][1], z1));
            std::vector<u64> pv(Nx), qv(Nx);
            for (int j = 0; j < Nx; ++j) {
                u64 z0 = Zx[j];
                Vec8 x_in = {x_top[0], x_top[1], x_top[2], x_top[3],
                             add_mod(xb_y[0], mul_mod(M4_inv[0][0], z0)),
                             add_mod(xb_y[1], mul_mod(M4_inv[1][0], z0)),
                             add_mod(xb_y[2], mul_mod(M4_inv[2][0], z0)),
                             add_mod(xb_y[3], mul_mod(M4_inv[3][0], z0))};
                Vec8 u = state_before_last_sbox(x_in, is_hl, RF, RP);
                pv[j] = sub_mod(u[4], mul_mod(lam, u[0]));
                qv[j] = sub_mod(u[5], mul_mod(lam, u[1]));
            }
            planX.transform(pv, true, false);
            planX.transform(qv, true, false);
            trim(pv); trim(qv);
            Poly g = poly_gcd_fast(pv, qv, false);
            for (u64 x0 : find_roots_fp(g, false)) {
                u64 z0 = pow_mod(x0, ALPHA_INV);
                Vec8 x_sol = {x_top[0], x_top[1], x_top[2], x_top[3],
                              add_mod(xb_y[0], mul_mod(M4_inv[0][0], z0)),
                              add_mod(xb_y[1], mul_mod(M4_inv[1][0], z0)),
                              add_mod(xb_y[2], mul_mod(M4_inv[2][0], z0)),
                              add_mod(xb_y[3], mul_mod(M4_inv[3][0], z0))};
                Vec8 y_out = permute_official(x_sol, is_hl, RF, RP);
                Vec4 diff{};
                for (int i = 0; i < 4; ++i) diff[i] = sub_mod(add_mod(y_out[i], x_sol[i]), h[i]);
                Vec4 proj = mv4(M4_inv, diff);
                assert(proj[0] == 0 && proj[1] == 0);
                xs.push_back(x_sol);
                ys.push_back(y_out);
                projs.push_back(proj);
                if (xs.size() >= 2) break;
            }
            if (xs.size() >= 2) break;
        }
        assert(!xs.empty());
        double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        std::cout << "[VERIFIED] " << id << " in " << std::fixed << std::setprecision(2)
                  << total_sec << "s | deg_X=" << exp_dx << ", deg_R=" << deg_R
                  << " | sols=" << xs.size() << "\n\n" << std::flush;
        write_gl_json(out_dir + "/" + id + ".json", id, var,
                      "128bit_projected_arbitrary_target_C_FF_preimage",
                      RF, RP, exp_dx, deg_R, Nx, Ny, trial, (int)y_roots.size(), nthreads, total_sec,
                      h, xs, ys, projs);
        return;
    }
    std::cerr << "ERROR: No root found within " << max_trials << " trials for " << id << "\n";
    std::exit(1);
}

// ============================================================================
// Self-Tests (Goldilocks mul_mod, Official Plonky3 KAT, Mixed-Radix NTT, HGCD)
// ============================================================================
static void run_selftests() {
    std::mt19937_64 rng(42);
    for (int i = 0; i < 20000; ++i) {
        u64 a = rng() % P, b = rng() % P, c = rng() % P, d = rng() % P;
        assert(mul_mod(a, b) == (u64)(((u128)a * b) % P));
        u64 ref2 = add_mod((u64)(((u128)a * b) % P), (u64)(((u128)c * d) % P));
        assert(mul2_add_mod(a, b, c, d) == ref2);
    }
    // Edge case: max operands (P-1)*(P-1) + (P-1)*(P-1) overflows u128!
    assert(mul2_add_mod(P - 1, P - 1, P - 1, P - 1) == 2ULL);
    // Official Plonky3 Goldilocks t=8 KAT
    Vec8 kat_in = {0, 1, 2, 3, 4, 5, 6, 7};
    Vec8 kat_exp = {
        0x020cf04a1b214d14ULL, 0x84e14aaaeacaed25ULL, 0x1ae0f640e81c7457ULL, 0xa4d204cbaeb0d8a5ULL,
        0x0cf637b627b3a7ffULL, 0x788d304d948b486bULL, 0x7327133ea1949af4ULL, 0xf415abb924da395bULL
    };
    assert(permute_official(kat_in, false, 8, 22) == kat_exp);

    // Mixed-radix NTT roundtrip & exact evaluation check for k = 3 and k = 5
    for (int k : {3, 5}) {
        MixedNTTPlan mp(k, 16);
        std::vector<u64> poly(mp.N);
        for (int i = 0; i < mp.N; ++i) poly[i] = rng() % P;
        auto evals = poly;
        mp.transform(evals, false, false);
        // Check evals[j] == poly(wN^j) for j = 0, 1, 7, N-1
        for (int j : {0, 1, 7, mp.N - 1}) {
            u64 x = pow_mod(mp.wN, (u64)j), acc = 0;
            for (int i = mp.N - 1; i >= 0; --i) acc = add_mod(mul_mod(acc, x), poly[i]);
            assert(evals[j] == acc);
        }
        mp.transform(evals, true, false);
        assert(evals == poly);
    }

    // Half-GCD unit test
    Poly g_true(19);
    for (auto& c : g_true) c = rng() % P;
    g_true.back() = 1;
    Poly a0(600), b0(580);
    for (auto& c : a0) c = rng() % P;
    for (auto& c : b0) c = rng() % P;
    a0.back() = b0.back() = 1;
    assert(poly_gcd_fast(poly_mul(a0, g_true), poly_mul(b0, g_true), false) == g_true);

    std::cout << "[SELFTEST PASS] Goldilocks mul_mod, Plonky3 t=8 KAT, Mixed-Radix NTT (3,5), and Half-GCD verified.\n\n" << std::flush;
}

int main(int argc, char** argv) {
    run_selftests();
    std::string target = (argc >= 2) ? argv[1] : "fast";
    std::string out_dir = (argc >= 3) ? argv[2] : "/tmp/poseidon2_witnesses";

    const Vec4 h_arb = {
        0x0123456789abcdefULL,
        0xfedcba9876543210ULL,
        0x0011223344556677ULL,
        0x8899aabbccddeeffULL
    };

    if (target == "rf2" || target == "fast" || target == "all") {
        solve_rf2_rp4_full256(true, out_dir);
        solve_rf2_rp4_full256(false, out_dir);
        solve_rf2_rp5_2d_nullspace(true, 5, out_dir);
        solve_rf2_rp5_2d_nullspace(false, 5, out_dir);
        solve_rf2_rp5_2d_nullspace(true, 6, out_dir);
        solve_rf2_rp5_2d_nullspace(false, 6, out_dir);
    }
    if (target == "rf4_rp2" || target == "fast" || target == "all") {
        solve_arbitrary_target("gl8_rf4_rp2_hl", true,  4, 2, 5, 512, 1, 131072, 2401, 117649, h_arb, out_dir);
        solve_arbitrary_target("gl8_rf4_rp2_p3", false, 4, 2, 5, 512, 1, 131072, 2401, 117649, h_arb, out_dir);
    }
    if (target == "rf6_rp0_hl" || target == "rf6_rp0" || target == "all") {
        solve_arbitrary_target("gl8_rf6_rp0_hl", true,  6, 0, 5, 512, 3, 2097152, 2401, 5764801, h_arb, out_dir);
    }
    if (target == "rf6_rp0_p3" || target == "rf6_rp0" || target == "all") {
        solve_arbitrary_target("gl8_rf6_rp0_p3", false, 6, 0, 5, 512, 3, 2097152, 2401, 5764801, h_arb, out_dir);
    }
    return 0;
}

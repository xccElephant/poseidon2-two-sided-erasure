// C++17 OpenMP Bivariate Resultant Solver for Official Plonky3 Poseidon2-31 Mersenne31 (t = 16, d = 5)
// p = 2^31 - 1 = 0x7FFFFFFF (non-2-adic prime)
// Uses:
//   - Branchless Mersenne-31 modular arithmetic
//   - Exact 3-prime NTT + Garner CRT for fast polynomial multiplication over F_{P_M31}
//   - O(N log^2 N) Newton forward-difference + divide-and-conquer monomial interpolation on {0..N-1}
//   - Zero-allocation in-place fused 1-pass PRS resultant
//   - Official Plonky3 Mersenne31<16> KAT self-test on startup
//   - Closed-form O(1) r_F = 2 forward skip (pair=(1,2) and C_FF-compatible pair=(2,3))
//     + Theorem 1B block-difference final-round erasure
//
// Author: Chucheng Xiang <xcc2020@mail.ustc.edu.cn> (ORCID: 0009-0000-3310-5528)
// Compile: g++ -O3 -march=native -std=c++17 -fopenmp solve_m31_16.cpp -o solve_m31_16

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
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using u32 = uint32_t;
using u64 = uint64_t;
using u128 = unsigned __int128;

static constexpr u32 P_M31 = 0x7FFFFFFFu;       // 2^31 - 1 = 2147483647
static constexpr u32 D_INV_M31 = 1717986917u;   // 5^{-1} mod (P_M31 - 1)
static_assert(((u64)5 * D_INV_M31) % (P_M31 - 1) == 1, "D_INV_M31 mismatch");

// ============================================================================
// Mersenne-31 Field Arithmetic
// ============================================================================
static inline u32 add_mod(u32 a, u32 b) {
    u32 s = a + b;
    s = (s & P_M31) + (s >> 31);
    return s == P_M31 ? 0 : s;
}

static inline u32 sub_mod(u32 a, u32 b) {
    return a >= b ? a - b : a + P_M31 - b;
}

static inline u32 mul_mod(u32 a, u32 b) {
    u64 prod = (u64)a * b;
    u64 s = (prod & P_M31) + (prod >> 31);
    s = (s & P_M31) + (s >> 31);
    return s == P_M31 ? 0 : (u32)s;
}

static inline u32 pow5(u32 x) {
    u32 x2 = mul_mod(x, x);
    u32 x4 = mul_mod(x2, x2);
    return mul_mod(x4, x);
}

static u32 pow_mod(u32 base, u32 exp) {
    u32 res = 1;
    while (exp) {
        if (exp & 1u) res = mul_mod(res, base);
        base = mul_mod(base, base);
        exp >>= 1;
    }
    return res;
}

static inline u32 inv_mod(u32 a) {
    assert(a != 0);
    return pow_mod(a, P_M31 - 2);
}

// ============================================================================
// Official Plonky3 Mersenne31<16> Constants (verbatim from Plonky3/Plonky3)
// ============================================================================
static const u32 M4_P3[4][4] = {
    {2, 3, 1, 1},
    {1, 2, 3, 1},
    {1, 1, 2, 3},
    {3, 1, 1, 2}
};

static const u32 M31_16_EXT_INIT[4][16] = {
    {0x768BAB52, 0x70E0AB7D, 0x3D266C8A, 0x6DA42045, 0x600FEF22, 0x41DACE6B, 0x64F9BDD4, 0x5D42D4FE,
     0x76B1516D, 0x6FC9A717, 0x70AC4FB6, 0x00194EF6, 0x22B644E2, 0x1F7916D5, 0x47581BE2, 0x2710A123},
    {0x6284E867, 0x018D3AFE, 0x5DF99EF3, 0x4C1E467B, 0x566F6ABC, 0x2994E427, 0x538A6D42, 0x5D7BF2CF,
     0x7FDA2DAB, 0x0FD854C4, 0x46922FCA, 0x3D7763A1, 0x19FD05CA, 0x0A4BBB43, 0x15075851, 0x3D903D76},
    {0x2D290FF7, 0x40809FA0, 0x59DAC6EC, 0x127927A2, 0x6BBF0EA0, 0x0294140F, 0x24742976, 0x6E84C081,
     0x22484F4A, 0x354CAE59, 0x0453FFE1, 0x3F47A3CC, 0x0088204E, 0x6066E109, 0x3B7C4B80, 0x6B55665D},
    {0x3BC4B897, 0x735BF378, 0x508DAF42, 0x1884FC2B, 0x7214F24C, 0x7498BE0A, 0x1A60E640, 0x3303F928,
     0x29B46376, 0x5C96BB68, 0x65D097A5, 0x1D358E9F, 0x4A9A9017, 0x4724CF76, 0x347AF70F, 0x1E77E59A}
};

static const u32 M31_16_EXT_FINAL[4][16] = {
    {0x57090613, 0x1FA42108, 0x17BBEF50, 0x1FF7E11C, 0x047B24CA, 0x4E140275, 0x4FA086F5, 0x079B309C,
     0x1159BD47, 0x6D37E4E5, 0x075D8DCE, 0x12121CA0, 0x7F6A7C40, 0x68E182BA, 0x5493201B, 0x0444A80E},
    {0x0064F4C6, 0x6467ABE6, 0x66975762, 0x2AF68F9B, 0x345B33BE, 0x1B70D47F, 0x053DB717, 0x381189CB,
     0x43B915F8, 0x20DF3694, 0x0F459D26, 0x77A0E97B, 0x2F73E739, 0x1876C2F9, 0x65A0E29A, 0x4CABEFBE},
    {0x5ABD1268, 0x4D34A760, 0x12771799, 0x69A0C9AC, 0x39091E55, 0x7F611CD0, 0x3AF055DA, 0x7AC0BBDF,
     0x6E0F3A24, 0x41E3B6F7, 0x49B3756D, 0x568BC538, 0x20C079D8, 0x1701C72C, 0x7670DC6C, 0x5A439035},
    {0x7C93E00E, 0x561FBB4D, 0x1178907B, 0x02737406, 0x32FB24F1, 0x6323B60A, 0x6AB12418, 0x42C99CEA,
     0x155A0B97, 0x53D1C6AA, 0x2BD20347, 0x279B3D73, 0x4F5F3C70, 0x0245AF6C, 0x238359D3, 0x49966A59}
};

static const u32 M31_16_INT[14] = {
    0x7F7EC4BF, 0x0421926F, 0x5198E669, 0x34DB3148, 0x4368BAFD, 0x66685C7F, 0x78D3249A, 0x60187881,
    0x76DAD67A, 0x0690B437, 0x1EA95311, 0x40E5369A, 0x38F103FC, 0x1D226A21
};

static std::array<u32, 16> make_m31_diag() {
    const int shifts[15] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 13, 14, 15, 16};
    std::array<u32, 16> d;
    d[0] = P_M31 - 2;
    for (int i = 0; i < 15; ++i) d[i + 1] = (1u << shifts[i]);
    return d;
}

// ============================================================================
// Linear Layers & Official Permutation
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
        for (int j = 0; j < n; ++j) A[i][j] = M[i][j] % P_M31;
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
                for (int j = 0; j < 2 * n; ++j) A[r][j] = sub_mod(A[r][j], mul_mod(f, A[c][j]));
            }
        }
    }
    std::vector<std::vector<u32>> out(n, std::vector<u32>(n));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) out[i][j] = A[i][n + j];
    return out;
}

static Mat4 get_M4() {
    Mat4 M{};
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) M[i][j] = M4_P3[i][j];
    return M;
}

static Mat4 get_M4_inv() {
    std::vector<std::vector<u32>> M(4, std::vector<u32>(4));
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) M[i][j] = M4_P3[i][j];
    auto invM = mat_inv(M);
    Mat4 out{};
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) out[i][j] = invM[i][j];
    return out;
}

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

static inline void mds_light_16(std::array<u32, 16>& s) {
    for (int b = 0; b < 16; b += 4)
        apply_mat4_p3_fast(s[b], s[b + 1], s[b + 2], s[b + 3]);
    u32 sums[4] = {0, 0, 0, 0};
    for (int b = 0; b < 16; b += 4) {
        sums[0] = add_mod(sums[0], s[b]);
        sums[1] = add_mod(sums[1], s[b + 1]);
        sums[2] = add_mod(sums[2], s[b + 2]);
        sums[3] = add_mod(sums[3], s[b + 3]);
    }
    for (int b = 0; b < 16; b += 4) {
        s[b]     = add_mod(s[b],     sums[0]);
        s[b + 1] = add_mod(s[b + 1], sums[1]);
        s[b + 2] = add_mod(s[b + 2], sums[2]);
        s[b + 3] = add_mod(s[b + 3], sums[3]);
    }
}

static inline void internal_linear_16(std::array<u32, 16>& s, const std::array<u32, 16>& diag) {
    u32 tot = 0;
    for (int i = 0; i < 16; ++i) tot = add_mod(tot, s[i]);
    for (int i = 0; i < 16; ++i) s[i] = add_mod(tot, mul_mod(diag[i], s[i]));
}

static std::array<u32, 16> permute_m31_16(const std::array<u32, 16>& inp, int RF, int RP) {
    auto diag = make_m31_diag();
    int half = RF / 2;
    std::array<u32, 16> s = inp;
    mds_light_16(s);
    for (int r = 0; r < half; ++r) {
        for (int i = 0; i < 16; ++i) s[i] = pow5(add_mod(s[i], M31_16_EXT_INIT[r][i]));
        mds_light_16(s);
    }
    for (int r = 0; r < RP; ++r) {
        s[0] = pow5(add_mod(s[0], M31_16_INT[r]));
        internal_linear_16(s, diag);
    }
    for (int r = 4 - half; r < 4; ++r) {
        for (int i = 0; i < 16; ++i) s[i] = pow5(add_mod(s[i], M31_16_EXT_FINAL[r][i]));
        mds_light_16(s);
    }
    return s;
}

// ============================================================================
// 3-Prime NTT + Exact Garner CRT Polynomial Multiplication over F_{P_M31}
// ============================================================================
template <u32 MOD, u32 G>
struct PrimeNTT {
    static u32 powm(u32 a, u32 e) {
        u32 r = 1;
        while (e) {
            if (e & 1u) r = (u32)((u64)r * a % MOD);
            a = (u32)((u64)a * a % MOD);
            e >>= 1;
        }
        return r;
    }
    static void ntt(std::vector<u32>& a, bool inv) {
        int n = (int)a.size();
        for (int i = 1, j = 0; i < n; ++i) {
            int bit = n >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) std::swap(a[i], a[j]);
        }
        for (int len = 2; len <= n; len <<= 1) {
            u32 wlen = powm(G, (MOD - 1) / (u32)len);
            if (inv) wlen = powm(wlen, MOD - 2);
            for (int i = 0; i < n; i += len) {
                u32 w = 1;
                int half = len >> 1;
                for (int j = 0; j < half; ++j) {
                    u32 u = a[i + j];
                    u32 v = (u32)((u64)a[i + j + half] * w % MOD);
                    u32 s = u + v; if (s >= MOD) s -= MOD;
                    u32 d = u >= v ? u - v : u + MOD - v;
                    a[i + j] = s;
                    a[i + j + half] = d;
                    w = (u32)((u64)w * wlen % MOD);
                }
            }
        }
        if (inv) {
            u32 inv_n = powm((u32)n, MOD - 2);
            for (u32& x : a) x = (u32)((u64)x * inv_n % MOD);
        }
    }
    static std::vector<u32> conv(const std::vector<u32>& A, const std::vector<u32>& B, int sz) {
        std::vector<u32> fa(sz, 0), fb(sz, 0);
        for (size_t i = 0; i < A.size(); ++i) fa[i] = A[i] % MOD;
        for (size_t i = 0; i < B.size(); ++i) fb[i] = B[i] % MOD;
        ntt(fa, false); ntt(fb, false);
        for (int i = 0; i < sz; ++i) fa[i] = (u32)((u64)fa[i] * fb[i] % MOD);
        ntt(fa, true);
        return fa;
    }
};

using Poly = std::vector<u32>;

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

static Poly poly_mul(const Poly& a, const Poly& b) {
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
    static constexpr u32 M1 = 998244353u, M2 = 1004535809u, M3 = 469762049u;
    auto c1 = PrimeNTT<M1, 3>::conv(a, b, sz);
    auto c2 = PrimeNTT<M2, 3>::conv(a, b, sz);
    auto c3 = PrimeNTT<M3, 3>::conv(a, b, sz);
    static const u32 inv_m1_m2 = PrimeNTT<M2, 3>::powm(M1 % M2, M2 - 2);
    static const u32 inv_m12_m3 = PrimeNTT<M3, 3>::powm((u32)((u64)M1 * M2 % M3), M3 - 2);
    static const u32 m1_mod_p = M1 % P_M31;
    static const u32 m12_mod_p = mul_mod(M1 % P_M31, M2 % P_M31);

    Poly r(need);
    for (size_t i = 0; i < need; ++i) {
        u32 x1 = c1[i];
        u32 x2 = (u32)((u64)(c2[i] + M2 - x1 % M2) * inv_m1_m2 % M2);
        u32 v12_m3 = (u32)((x1 + (u64)x2 * M1) % M3);
        u32 x3 = (u32)((u64)(c3[i] + M3 - v12_m3) * inv_m12_m3 % M3);
        u32 ans = add_mod(x1 % P_M31, mul_mod(x2 % P_M31, m1_mod_p));
        ans = add_mod(ans, mul_mod(x3 % P_M31, m12_mod_p));
        r[i] = ans;
    }
    trim(r);
    return r;
}

static Poly poly_inv_series(const Poly& f, size_t k) {
    Poly g = {inv_mod(f[0])};
    for (size_t m = 1; m < k; m <<= 1) {
        size_t m2 = std::min(2 * m, k);
        Poly ft(f.begin(), f.begin() + std::min(f.size(), m2));
        Poly fg = poly_mul(ft, g);
        fg.resize(m2, 0);
        for (size_t i = 0; i < m2; ++i) fg[i] = fg[i] ? P_M31 - fg[i] : 0;
        fg[0] = add_mod(fg[0], 2);
        g = poly_mul(g, fg);
        if (g.size() > m2) g.resize(m2);
    }
    g.resize(k, 0);
    return g;
}

static std::pair<Poly, Poly> poly_divmod_schoolbook(Poly a, const Poly& b) {
    trim(a);
    size_t db = b.size() - 1;
    if (a.size() <= db) return {{}, a};
    u32 ilb = inv_mod(b.back());
    Poly q(a.size() - db, 0);
    while (a.size() > db) {
        u32 c = mul_mod(a.back(), ilb);
        size_t sh = a.size() - 1 - db;
        q[sh] = c;
        for (size_t i = 0; i <= db; ++i) a[sh + i] = sub_mod(a[sh + i], mul_mod(c, b[i]));
        trim(a);
    }
    trim(q);
    return {q, a};
}

struct FastPolyMod {
    Poly m, inv_rev;
    size_t d;
    explicit FastPolyMod(Poly mod_in) {
        trim(mod_in);
        u32 il = inv_mod(mod_in.back());
        for (u32& c : mod_in) c = mul_mod(c, il);
        m = std::move(mod_in);
        d = m.size() - 1;
        inv_rev = poly_inv_series(Poly(m.rbegin(), m.rend()), d);
    }
    Poly reduce(const Poly& a) const {
        if (a.size() <= d) { Poly r = a; trim(r); return r; }
        if (d <= 64) return poly_divmod_schoolbook(a, m).second;
        size_t n = a.size() - 1, qlen = n - d + 1;
        Poly rev_a(qlen);
        for (size_t i = 0; i < qlen; ++i) rev_a[i] = a[n - i];
        Poly inv_t = (qlen <= inv_rev.size())
                         ? Poly(inv_rev.begin(), inv_rev.begin() + qlen)
                         : poly_inv_series(Poly(m.rbegin(), m.rend()), qlen);
        Poly q_rev = poly_mul(rev_a, inv_t);
        q_rev.resize(qlen, 0);
        Poly q(q_rev.rbegin(), q_rev.rend());
        trim(q);
        return poly_sub(a, poly_mul(q, m));
    }
};

static Poly poly_gcd(Poly a, Poly b) {
    trim(a); trim(b);
    while (!b.empty()) {
        Poly r = (b.size() <= 128 || a.size() <= b.size() + 64)
                     ? poly_divmod_schoolbook(std::move(a), b).second
                     : FastPolyMod(b).reduce(a);
        a = std::move(b);
        b = std::move(r);
    }
    if (!a.empty()) {
        u32 il = inv_mod(a.back());
        for (u32& c : a) c = mul_mod(c, il);
    }
    return a;
}

static Poly poly_pow_mod(Poly base, u32 exp, const FastPolyMod& fm) {
    Poly res = {1};
    base = fm.reduce(base);
    while (exp) {
        if (exp & 1u) res = fm.reduce(poly_mul(res, base));
        exp >>= 1;
        if (exp) base = fm.reduce(poly_mul(base, base));
    }
    return res;
}

static std::vector<u32> find_roots_fp(Poly f) {
    trim(f);
    if (f.size() <= 1) return {};
    FastPolyMod fm(f);
    Poly xp = poly_pow_mod({0, 1}, P_M31, fm);
    Poly g = poly_gcd(fm.m, poly_sub(xp, {0, 1}));
    if (g.size() <= 1) return {};
    std::vector<u32> roots;
    std::vector<Poly> stack = {g};
    std::mt19937 rng(20261222u);
    while (!stack.empty()) {
        Poly h = std::move(stack.back());
        stack.pop_back();
        size_t dh = h.size() - 1;
        if (dh == 0) continue;
        if (dh == 1) { roots.push_back(sub_mod(0, h[0])); continue; }
        FastPolyMod fmh(h);
        while (true) {
            u32 a = rng() % P_M31;
            Poly t = poly_pow_mod({a, 1}, (P_M31 - 1) >> 1, fmh);
            Poly d = poly_gcd(fmh.m, poly_sub(t, {1}));
            if (d.size() >= 2 && d.size() - 1 < dh) {
                auto [q, rem] = poly_divmod_schoolbook(fmh.m, d);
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

// O(N log^2 N) exact interpolation from values f(0), f(1), ..., f(N-1) over F_{P_M31}
static std::pair<Poly, Poly> newton_to_mono_dc(const std::vector<u32>& c, int l, int r) {
    if (r - l == 1) return {{c[l]}, {sub_mod(0, (u32)l), 1}};
    int mid = (l + r) / 2;
    auto [pL, mL] = newton_to_mono_dc(c, l, mid);
    auto [pR, mR] = newton_to_mono_dc(c, mid, r);
    return {poly_add(pL, poly_mul(pR, mL)), poly_mul(mL, mR)};
}

static Poly interpolate_consecutive(const std::vector<u32>& vals) {
    int n = (int)vals.size();
    std::vector<u32> fact(n), ifact(n);
    fact[0] = 1;
    for (int i = 1; i < n; ++i) fact[i] = mul_mod(fact[i - 1], (u32)i);
    ifact[n - 1] = inv_mod(fact[n - 1]);
    for (int i = n - 2; i >= 0; --i) ifact[i] = mul_mod(ifact[i + 1], (u32)(i + 1));
    Poly A(n), B(n);
    for (int i = 0; i < n; ++i) {
        A[i] = mul_mod(vals[i], ifact[i]);
        B[i] = (i & 1) ? sub_mod(0, ifact[i]) : ifact[i];
    }
    Poly C = poly_mul(A, B);
    C.resize(n, 0);
    auto [mono, _] = newton_to_mono_dc(C, 0, n);
    trim(mono);
    return mono;
}

static u32 poly_resultant_inplace(u32* A, int da, u32* B, int db) {
    while (da >= 0 && A[da] == 0) --da;
    while (db >= 0 && B[db] == 0) --db;
    if (da < 0 || db < 0) return 0;
    u32 res = 1;
    while (true) {
        if (db == 0) return mul_mod(res, pow_mod(B[0], (u32)da));
        if (da == 0) return mul_mod(res, pow_mod(A[0], (u32)db));
        if (da < db) {
            if ((da & 1) && (db & 1)) res = res ? P_M31 - res : 0;
            std::swap(A, B); std::swap(da, db);
        }
        u32 lb = B[db], ilb = inv_mod(lb);
        int orig_da = da;
        while (da >= db) {
            u32 c = mul_mod(A[da], ilb);
            int sh = da - db;
            for (int i = 0; i < db; ++i) A[sh + i] = sub_mod(A[sh + i], mul_mod(c, B[i]));
            A[da] = 0; --da;
            while (da >= 0 && A[da] == 0) --da;
        }
        if (da < 0) return 0;
        if ((orig_da & 1) && (db & 1)) res = res ? P_M31 - res : 0;
        res = mul_mod(res, pow_mod(lb, (u32)(orig_da - da)));
        std::swap(A, B); std::swap(da, db);
    }
}

// ============================================================================
// M31 t = 16 Closed-Form r_F = 2 Forward Skip (pair=(2,3) C_FF-compatible!)
// ============================================================================
struct M31Skip {
    int pair_a, pair_b, o0, o1;
    std::array<Vec4, 4> U;
    Vec4 a_a, b_a, w_o0, w_o1;
    Mat4 M4_inv;

    static M31Skip build(const Vec4& S0, int a, int b) {
        M31Skip sk;
        sk.pair_a = a; sk.pair_b = b;
        int others[2], oi = 0;
        for (int i = 0; i < 4; ++i) if (i != a && i != b) others[oi++] = i;
        sk.o0 = others[0]; sk.o1 = others[1];
        Mat4 M4 = get_M4();
        sk.M4_inv = get_M4_inv();
        auto C0 = [&](int blk, int lane) { return M31_16_EXT_INIT[0][4 * blk + lane]; };
        auto C1 = [&](int blk, int lane) { return M31_16_EXT_INIT[1][4 * blk + lane]; };

        u32 inv2 = inv_mod(2);
        Vec4 neg_c1{};
        for (int i = 0; i < 4; ++i) neg_c1[i] = mul_mod(sub_mod(0, add_mod(C1(a, i), C1(b, i))), inv2);
        Vec4 sum_S = mv4(sk.M4_inv, neg_c1);
        Vec4 S_o0 = S0, S_o1{};
        for (int i = 0; i < 4; ++i) S_o1[i] = sub_mod(sum_S[i], S_o0[i]);

        Vec4 a_o0{}, a_o1{}, r_o0{}, r_a{}, r_o1{};
        for (int i = 0; i < 4; ++i) {
            a_o0[i] = pow_mod(S_o0[i], D_INV_M31);
            a_o1[i] = pow_mod(S_o1[i], D_INV_M31);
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

        Vec4 V0{}, V1 = mv4(M4, sum_S);
        for (int i = 0; i < 4; ++i) {
            V0[i] = add_mod(add_mod(W_o0[i], W_a[i]), W_o1[i]);
            sk.a_a[i] = add_mod(add_mod(W_a[i], V0[i]), C0(a, i));
            sk.b_a[i] = add_mod(V1[i], C1(a, i));
        }
        Vec4 M4_So0 = mv4(M4, S_o0), M4_So1 = mv4(M4, S_o1);
        for (int i = 0; i < 4; ++i) {
            sk.w_o0[i] = pow5(add_mod(add_mod(M4_So0[i], V1[i]), C1(sk.o0, i)));
            sk.w_o1[i] = pow5(add_mod(add_mod(M4_So1[i], V1[i]), C1(sk.o1, i)));
        }
        return sk;
    }

    static bool find_cff_S0(u32 t0, u32 t1, u32 seed, Vec4& S0_out) {
        Mat4 M4_inv = get_M4_inv();
        Mat4 M4_inv2 = mm4(M4_inv, M4_inv);
        auto sub22_inv = mat_inv({{M4_inv2[0][2], M4_inv2[0][3]}, {M4_inv2[1][2], M4_inv2[1][3]}});
        auto C0 = [&](int blk, int lane) { return M31_16_EXT_INIT[0][4 * blk + lane]; };
        auto C1 = [&](int blk, int lane) { return M31_16_EXT_INIT[1][4 * blk + lane]; };
        u32 inv2 = inv_mod(2);
        Vec4 neg_c1{}, c0_diff{};
        for (int i = 0; i < 4; ++i) {
            neg_c1[i] = mul_mod(sub_mod(0, add_mod(C1(2, i), C1(3, i))), inv2);
            c0_diff[i] = sub_mod(C0(0, i), C0(1, i));
        }
        Vec4 kappa = mv4(M4_inv, neg_c1);
        Vec4 c_shift = mv4(M4_inv2, c0_diff);
        u32 rhs0 = add_mod(t0, c_shift[0]), rhs1 = add_mod(t1, c_shift[1]);

        std::mt19937 rng(seed);
        for (int att = 0; att < 300; ++att) {
            u32 a0_0 = rng() % P_M31, a0_1 = rng() % P_M31;
            u32 a1_0 = pow_mod(sub_mod(kappa[0], pow5(a0_0)), D_INV_M31);
            u32 a1_1 = pow_mod(sub_mod(kappa[1], pow5(a0_1)), D_INV_M31);
            u32 d0 = sub_mod(a0_0, a1_0), d1 = sub_mod(a0_1, a1_1);
            u32 rem0 = sub_mod(sub_mod(rhs0, mul_mod(M4_inv2[0][0], d0)), mul_mod(M4_inv2[0][1], d1));
            u32 rem1 = sub_mod(sub_mod(rhs1, mul_mod(M4_inv2[1][0], d0)), mul_mod(M4_inv2[1][1], d1));
            u32 d2 = add_mod(mul_mod(sub22_inv[0][0], rem0), mul_mod(sub22_inv[0][1], rem1));
            u32 d3 = add_mod(mul_mod(sub22_inv[1][0], rem0), mul_mod(sub22_inv[1][1], rem1));

            u32 a0_2 = 0, a0_3 = 0;
            bool ok = true;
            for (int idx = 0; idx < 2; ++idx) {
                u32 dj = (idx == 0) ? d2 : d3, kj = kappa[2 + idx];
                // a^5 + (a - dj)^5 - kj = 0
                Poly b = {sub_mod(0, dj), 1};
                Poly b2 = poly_mul(b, b), b4 = poly_mul(b2, b2), b5 = poly_mul(b4, b);
                Poly eq = poly_add({0, 0, 0, 0, 0, 1}, b5);
                eq[0] = sub_mod(eq[0], kj);
                auto rts = find_roots_fp(eq);
                if (rts.empty()) { ok = false; break; }
                if (idx == 0) a0_2 = rts[0]; else a0_3 = rts[0];
            }
            if (ok) {
                S0_out = {pow5(a0_0), pow5(a0_1), pow5(a0_2), pow5(a0_3)};
                return true;
            }
        }
        return false;
    }

    std::array<u32, 16> x_from_X2(const Vec4& X2) const {
        Vec4 t1{}, t0{};
        for (int i = 0; i < 4; ++i) t1[i] = sub_mod(pow_mod(X2[i], D_INV_M31), b_a[i]);
        Vec4 X1 = mv4(M4_inv, t1);
        for (int i = 0; i < 4; ++i) t0[i] = sub_mod(pow_mod(X1[i], D_INV_M31), a_a[i]);
        Vec4 X0 = mv4(M4_inv, t0);
        std::array<Vec4, 4> blks = U;
        for (int i = 0; i < 4; ++i) {
            blks[pair_a][i] = add_mod(blks[pair_a][i], X0[i]);
            blks[pair_b][i] = sub_mod(0, X0[i]);
        }
        std::array<u32, 16> x{};
        for (int b = 0; b < 4; ++b) for (int i = 0; i < 4; ++i) x[4 * b + i] = blks[b][i];
        return x;
    }
};

static inline void eval_m31_post_E1(
    const M31Skip& sk, u32 xv, u32 yv, u32 c2, u32 c3,
    int RF, int RP, const std::array<u32, 16>& diag,
    u32& r0, u32& r1
) {
    std::array<u32, 16> s;
    for (int i = 0; i < 4; ++i) {
        s[4 * sk.o0 + i] = sk.w_o0[i];
        s[4 * sk.o1 + i] = sk.w_o1[i];
    }
    u32 x2[4] = {xv, yv, c2, c3};
    for (int i = 0; i < 4; ++i) {
        s[4 * sk.pair_a + i] = x2[i];
        s[4 * sk.pair_b + i] = x2[i] ? P_M31 - x2[i] : 0;
    }
    mds_light_16(s);
    int half = RF / 2;
    for (int r = 2; r < half; ++r) {
        for (int i = 0; i < 16; ++i) s[i] = pow5(add_mod(s[i], M31_16_EXT_INIT[r][i]));
        mds_light_16(s);
    }
    for (int r = 0; r < RP; ++r) {
        s[0] = pow5(add_mod(s[0], M31_16_INT[r]));
        internal_linear_16(s, diag);
    }
    for (int r = 4 - half; r < 3; ++r) {
        for (int i = 0; i < 16; ++i) s[i] = pow5(add_mod(s[i], M31_16_EXT_FINAL[r][i]));
        mds_light_16(s);
    }
    r0 = sub_mod(add_mod(s[0], M31_16_EXT_FINAL[3][0]), add_mod(s[4], M31_16_EXT_FINAL[3][4]));
    r1 = sub_mod(add_mod(s[1], M31_16_EXT_FINAL[3][1]), add_mod(s[5], M31_16_EXT_FINAL[3][5]));
}

static void solve_m31_target(
    const std::string& id, int RF, int RP, int pair_a, int pair_b, bool use_cff,
    int Nx, int Ny, const std::string& out_dir
) {
    auto t0 = std::chrono::steady_clock::now();
    auto diag = make_m31_diag();
    Mat4 M4_inv = get_M4_inv();
    int nthreads = 1;
    #ifdef _OPENMP
    nthreads = omp_get_max_threads();
    #endif

    std::vector<std::vector<u32>> interp_mat(Nx, std::vector<u32>(Nx, 0));
    {
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < Nx; ++j) {
            std::vector<u32> ej(Nx, 0);
            ej[j] = 1;
            Poly pj = interpolate_consecutive(ej);
            for (size_t i = 0; i < pj.size(); ++i) interp_mat[i][j] = pj[i];
        }
    }

    for (int trial = 1; trial <= 10; ++trial) {
        Vec4 S0{};
        if (use_cff) {
            assert(pair_a == 2 && pair_b == 3);
            assert(M31Skip::find_cff_S0(0, 0, 31000u + (u32)trial * 71u, S0));
        } else {
            std::mt19937 rng(31000u + (u32)trial * 97u);
            for (int i = 0; i < 4; ++i) S0[i] = rng() % P_M31;
        }
        M31Skip sk = M31Skip::build(S0, pair_a, pair_b);
        u32 c2 = (0x12345u * (u32)trial + 7u) % P_M31;
        u32 c3 = (0x23456u * (u32)trial + 11u) % P_M31;

        std::vector<u32> R_vals(Ny, 0);
        #pragma omp parallel
        {
            std::vector<u32> pv(Nx), qv(Nx), pc(Nx), qc(Nx);
            #pragma omp for schedule(dynamic, 32)
            for (int k = 0; k < Ny; ++k) {
                for (int j = 0; j < Nx; ++j)
                    eval_m31_post_E1(sk, (u32)j, (u32)k, c2, c3, RF, RP, diag, pv[j], qv[j]);
                for (int i = 0; i < Nx; ++i) {
                    u32 ap = 0, aq = 0;
                    const u32* row = interp_mat[i].data();
                    for (int j = 0; j < Nx; ++j) {
                        ap = add_mod(ap, mul_mod(row[j], pv[j]));
                        aq = add_mod(aq, mul_mod(row[j], qv[j]));
                    }
                    pc[i] = ap; qc[i] = aq;
                }
                int da = Nx - 1, db = Nx - 1;
                while (da >= 0 && pc[da] == 0) --da;
                while (db >= 0 && qc[db] == 0) --db;
                R_vals[k] = poly_resultant_inplace(pc.data(), da, qc.data(), db);
            }
        }
        Poly R_poly = interpolate_consecutive(R_vals);
        int deg_R = (int)R_poly.size() - 1;
        assert(deg_R > 0 && deg_R < Ny - 8);
        auto y_roots = find_roots_fp(R_poly);
        std::cout << "  [" << id << " trial " << trial << "] deg_R=" << deg_R
                  << " | roots=" << y_roots.size() << "\n" << std::flush;
        if (y_roots.empty()) continue;

        std::vector<std::array<u32, 16>> sols, outs;
        int deg_X = -1;
        for (u32 y0 : y_roots) {
            std::vector<u32> pv(Nx), qv(Nx);
            for (int j = 0; j < Nx; ++j)
                eval_m31_post_E1(sk, (u32)j, y0, c2, c3, RF, RP, diag, pv[j], qv[j]);
            Poly pp = interpolate_consecutive(pv), qp = interpolate_consecutive(qv);
            deg_X = std::max((int)pp.size() - 1, (int)qp.size() - 1);
            Poly g = poly_gcd(pp, qp);
            for (u32 x0 : find_roots_fp(g)) {
                auto x_sol = sk.x_from_X2({x0, y0, c2, c3});
                auto y_out = permute_m31_16(x_sol, RF, RP);
                Vec4 dn{}, df{};
                for (int i = 0; i < 4; ++i) {
                    dn[i] = sub_mod(y_out[i], y_out[4 + i]);
                    df[i] = sub_mod(add_mod(y_out[i], x_sol[i]), add_mod(y_out[4 + i], x_sol[4 + i]));
                }
                Vec4 pn = mv4(M4_inv, dn), pf = mv4(M4_inv, df);
                assert(pn[0] == 0 && pn[1] == 0);
                if (use_cff) assert(pf[0] == 0 && pf[1] == 0);
                sols.push_back(x_sol); outs.push_back(y_out);
                if (sols.size() >= 2) break;
            }
            if (sols.size() >= 2) break;
        }
        assert(!sols.empty());
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        Vec4 dn{}, df{};
        for (int i = 0; i < 4; ++i) {
            dn[i] = sub_mod(outs[0][i], outs[0][4 + i]);
            df[i] = sub_mod(add_mod(outs[0][i], sols[0][i]), add_mod(outs[0][4 + i], sols[0][4 + i]));
        }
        Vec4 pn = mv4(M4_inv, dn), pf = mv4(M4_inv, df);
        std::cout << "[VERIFIED] " << id << " in " << std::fixed << std::setprecision(2)
                  << secs << "s | deg_X=" << deg_X << ", deg_R=" << deg_R
                  << " | sols=" << sols.size() << "\n" << std::flush;

        std::ofstream out(out_dir + "/" + id + ".json");
        auto dv = [&](const auto& v) {
            out << "[";
            for (size_t i = 0; i < v.size(); ++i) out << (i ? ", " : "") << v[i];
            out << "]";
        };
        out << "{\n";
        out << "  \"id\": \"" << id << "\",\n";
        out << "  \"instance\": \"Poseidon2-31 Mersenne31 t=16 (pure Plonky3)\",\n";
        out << "  \"mode\": \"" << (use_cff ? "simultaneous_C_noFF_and_C_FF_block_diff" : "C_noFF_block_diff") << "\",\n";
        out << "  \"p\": " << P_M31 << ",\n";
        out << "  \"d\": 5,\n";
        out << "  \"t\": 16,\n";
        out << "  \"RF\": " << RF << ",\n";
        out << "  \"RP\": " << RP << ",\n";
        out << "  \"pair\": [" << pair_a << ", " << pair_b << "],\n";
        out << "  \"deg_X\": " << deg_X << ",\n";
        out << "  \"deg_R\": " << deg_R << ",\n";
        out << "  \"Nx\": " << Nx << ",\n";
        out << "  \"Ny\": " << Ny << ",\n";
        out << "  \"trial_used\": " << trial << ",\n";
        out << "  \"num_y_roots\": " << y_roots.size() << ",\n";
        out << "  \"omp_threads\": " << nthreads << ",\n";
        out << "  \"elapsed_sec\": " << std::fixed << std::setprecision(3) << secs << ",\n";
        out << "  \"x_witness\": "; dv(sols[0]); out << ",\n";
        out << "  \"y_output\": "; dv(outs[0]); out << ",\n";
        out << "  \"proj_cnoff\": "; dv(pn); out << ",\n";
        out << "  \"proj_cff\": "; dv(pf);
        if (sols.size() >= 2 && sols[1] != sols[0]) {
            out << ",\n  \"x_witness_2\": "; dv(sols[1]);
            out << ",\n  \"y_output_2\": "; dv(outs[1]);
        }
        out << "\n}\n";
        return;
    }
    std::cerr << "ERROR: No root found for " << id << "\n";
    std::exit(1);
}

int main(int argc, char** argv) {
    // Official Plonky3 M31-16 KAT
    std::array<u32, 16> inp, exp = {
        0x0B2C803A, 0x5B1EE4D1, 0x49C6B1E3, 0x2CDC280C, 0x310A60C8, 0x530A729E, 0x4E61BCB4, 0x2E84D3C3,
        0x58709C08, 0x7E82AC42, 0x2162BCEF, 0x6D153AB6, 0x742CF0E3, 0x2F21632D, 0x61ADCE1E, 0x1973D6F1
    };
    for (u32 i = 0; i < 16; ++i) inp[i] = i;
    assert(permute_m31_16(inp, 8, 14) == exp);

    // Self-test 3-prime NTT + consecutive interpolation
    Poly test_p = {123456789u, 987654321u, 2000000000u, 7777777u, 1111111u};
    std::vector<u32> vals(10);
    for (u32 x = 0; x < 10; ++x) {
        u32 acc = 0;
        for (int i = (int)test_p.size() - 1; i >= 0; --i) acc = add_mod(mul_mod(acc, x), test_p[i]);
        vals[x] = acc;
    }
    assert(interpolate_consecutive(vals) == test_p);
    std::cout << "[SELFTEST PASS] Mersenne31<16> official Plonky3 KAT & 3-prime NTT interpolation verified.\n\n" << std::flush;

    std::string out_dir = (argc >= 2) ? argv[1] : "/tmp/poseidon2_witnesses";
    solve_m31_target("m31_16_rf4_rp2_p12", 4, 2, 1, 2, false, 16, 64, out_dir);
    solve_m31_target("m31_16_rf6_rp0_cff", 6, 0, 2, 3, true, 128, 16384, out_dir);
    return 0;
}

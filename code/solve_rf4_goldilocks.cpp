// Standalone C++17 Bivariate Resultant Solver over Goldilocks (p = 2^64 - 2^32 + 1)
// Demonstrates Simultaneous Front+Back Full-Round Erasure (Theorem 2) for arbitrary
// 256-bit targets h on BOTH pure HorizenLabs and pure Plonky3 Poseidon2-64 (t = 8, alpha = 7)
// with unmodified official Grain LFSR round constants:
//   - RF = 4, RP = 0 (4 full rounds -> 2 remaining, deg(Res_X) = 7^4 = 2,401)
//   - RF = 4, RP = 1 (5 rounds: 4 full + 1 partial -> 2 full + 1 partial remaining,
//                     exact deg(Res_X) = 7^5 = 16,807)
//
// Author: Chucheng Xiang <xcc2020@mail.ustc.edu.cn> (ORCID: 0009-0000-3310-5528)
// Compile: g++ -O3 -std=c++17 -fopenmp solve_rf4_goldilocks.cpp -o solve_rf4_goldilocks

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using u64 = uint64_t;
using u128 = unsigned __int128;

static constexpr u64 P = 0xFFFFFFFF00000001ULL; // 2^64 - 2^32 + 1
static constexpr u64 GEN = 7ULL;                // Primitive root of F_P^*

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

static inline u64 mul_mod(u64 a, u64 b) {
    u128 prod = (u128)a * b;
    u64 lo = (u64)prod;
    u64 hi = (u64)(prod >> 64);
    u64 hi_hi = hi >> 32;
    u64 hi_lo = hi & 0xFFFFFFFFULL;
    // prod = lo + hi * (2^32 - 1) = lo - hi_hi + (hi_lo << 32) - hi_lo (mod P)
    // Carefully track borrows/carries mod P:
    u64 t0 = (lo >= hi_hi) ? (lo - hi_hi) : (lo - hi_hi - 0xFFFFFFFFULL);
    // Note: if lo < hi_hi, (lo - hi_hi) wraps mod 2^64 by +2^64, and 2^64 ≡ 2^32 - 1 (mod P),
    // so subtracting (2^32 - 1) restores exact residue in [0, 2^64).
    u64 add_term = (hi_lo << 32) - hi_lo; // hi_lo * (2^32 - 1) <= (2^32-1)^2 < P
    u64 res = t0 + add_term;
    if (res < t0) res += 0xFFFFFFFFULL; // carry out of 2^64 -> + (2^32 - 1)
    if (res >= P) res -= P;
    if (res >= P) res -= P;
    return res;
}

static u64 pow_mod(u64 base, u64 exp) {
    u64 res = 1;
    base %= P;
    while (exp) {
        if (exp & 1) res = mul_mod(res, base);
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
// Official Goldilocks t = 8 Constants (HorizenLabs & Plonky3)
// ============================================================================
static const std::array<std::array<u64, 4>, 4> HL_M4 = {{
    {5, 7, 1, 3},
    {4, 6, 1, 1},
    {1, 3, 5, 7},
    {1, 1, 4, 6}
}};

static const std::array<std::array<u64, 4>, 4> P3_M4 = {{
    {2, 3, 1, 1},
    {1, 2, 3, 1},
    {1, 1, 2, 3},
    {3, 1, 1, 2}
}};

static const std::array<u64, 8> HL_DIAG8 = {
    0xa98811a1fed4e3a5ULL, 0x1cc48b54f377e2a0ULL, 0xe40cd4f6c5609a26ULL, 0x11de79ebca97a4a3ULL,
    0x9177c73d8b7e929cULL, 0x2a6fe8085797e791ULL, 0x3de6e93329f8d5adULL, 0x3f7af9125da962feULL
};

static const std::array<u64, 8> P3_DIAG8 = {
    0xfffffffeffffffffULL, 0x0000000000000001ULL, 0x0000000000000002ULL, 0x7fffffff80000001ULL,
    0x0000000000000003ULL, 0x7fffffff80000000ULL, 0xfffffffefffffffeULL, 0xfffffffefffffffdULL
};

// Official Grain LFSR external constants: INIT[0], INIT[1], FINAL[2], FINAL[3]
static const std::array<std::array<u64, 8>, 4> RC_EXT_4 = {{
    {0xdd5743e7f2a5a5d9ULL, 0xcb3a864e58ada44bULL, 0xffa2449ed32f8cdcULL, 0x42025f65d6bd13eeULL,
     0x7889175e25506323ULL, 0x34b98bb03d24b737ULL, 0xbdcc535ecc4faa2aULL, 0x5b20ad869fc0d033ULL},
    {0xf1dda5b9259dfcb4ULL, 0x27515210be112d59ULL, 0x4227d1718c766c3fULL, 0x26d333161a5bd794ULL,
     0x49b938957bf4b026ULL, 0x4a56b5938b213669ULL, 0x1120426b48c8353dULL, 0x6b323c3f10a56cadULL},
    {0x98ae09a325893803ULL, 0xf8a6475077968838ULL, 0xceb0735bf00b2c5fULL, 0x0a1a5d953888e072ULL,
     0x2fcb190489f94475ULL, 0xb5be06270dec69fcULL, 0x739cb934b09acf8bULL, 0x537750b75ec7f25bULL},
    {0xe9dd318bae1f3961ULL, 0xf7462137299efe1aULL, 0xb1f6b8eee9adb940ULL, 0xbdebcc8a809dfe6bULL,
     0x40fc1f791b178113ULL, 0x3ac1c3362d014864ULL, 0x9a016184bdb8aebaULL, 0x95f2394459fbc25eULL}
}};

// Official Grain LFSR internal constant RC_INT[0]
static constexpr u64 RC_INT_0 = 0x488897d85ff51f56ULL;

// ============================================================================
// Small Matrix Helpers (4x4)
// ============================================================================
using Mat4 = std::array<std::array<u64, 4>, 4>;
using Vec4 = std::array<u64, 4>;
using Vec8 = std::array<u64, 8>;

static inline Vec4 mv4(const Mat4& M, const Vec4& v) {
    Vec4 out{};
    for (int i = 0; i < 4; ++i) {
        u64 acc = 0;
        for (int j = 0; j < 4; ++j)
            acc = add_mod(acc, mul_mod(M[i][j], v[j]));
        out[i] = acc;
    }
    return out;
}

static Mat4 mm4(const Mat4& A, const Mat4& B) {
    Mat4 C{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            u64 acc = 0;
            for (int k = 0; k < 4; ++k)
                acc = add_mod(acc, mul_mod(A[i][k], B[k][j]));
            C[i][j] = acc;
        }
    return C;
}

static Mat4 inv4(const Mat4& M) {
    u64 A[4][8];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            A[i][j] = M[i][j];
            A[i][j + 4] = (i == j) ? 1 : 0;
        }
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
                for (int j = 0; j < 8; ++j)
                    A[r][j] = sub_mod(A[r][j], mul_mod(f, A[c][j]));
            }
        }
    }
    Mat4 invM{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            invM[i][j] = A[i][j + 4];
    return invM;
}

// ============================================================================
// Pure-Spec Poseidon2-64 Permutation (RF = 4, RP in {0, 1})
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

static inline void internal_linear(Vec8& s, const std::array<u64, 8>& diag) {
    u64 tot = 0;
    for (int i = 0; i < 8; ++i) tot = add_mod(tot, s[i]);
    for (int i = 0; i < 8; ++i) s[i] = add_mod(tot, mul_mod(diag[i], s[i]));
}

static Vec8 state_before_last_sbox_rf4(const Vec8& x, bool is_hl, int RP) {
    const auto& diag = is_hl ? HL_DIAG8 : P3_DIAG8;
    Vec8 s = x;
    external_linear(s, is_hl);
    // Initial 2 external rounds
    for (int r = 0; r < 2; ++r) {
        for (int i = 0; i < 8; ++i) s[i] = pow7(add_mod(s[i], RC_EXT_4[r][i]));
        external_linear(s, is_hl);
    }
    // Internal rounds (RP = 0 or 1)
    if (RP == 1) {
        s[0] = pow7(add_mod(s[0], RC_INT_0));
        internal_linear(s, diag);
    }
    // First of the 2 final external rounds
    for (int i = 0; i < 8; ++i) s[i] = pow7(add_mod(s[i], RC_EXT_4[2][i]));
    external_linear(s, is_hl);
    // Add final round constant -> state u entering E_{RF-1}
    for (int i = 0; i < 8; ++i) s[i] = add_mod(s[i], RC_EXT_4[3][i]);
    return s;
}

static Vec8 permute_rf4(const Vec8& x, bool is_hl, int RP) {
    Vec8 u = state_before_last_sbox_rf4(x, is_hl, RP);
    for (int i = 0; i < 8; ++i) u[i] = pow7(u[i]);
    external_linear(u, is_hl);
    return u;
}

// ============================================================================
// Radix-2 NTT & Fast Polynomial Arithmetic over Goldilocks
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

    void ntt(std::vector<u64>& a, bool invert) const {
        for (int i = 1, j = 0; i < n; ++i) {
            int bit = n >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) std::swap(a[i], a[j]);
        }
        const auto& rtab = invert ? roots_inv : roots_fwd;
        for (int len = 2; len <= n; len <<= 1) {
            int half = len >> 1;
            int step = n / len;
            for (int i = 0; i < n; i += len) {
                for (int j = 0; j < half; ++j) {
                    u64 u = a[i + j];
                    u64 v = mul_mod(a[i + j + half], rtab[j * step]);
                    a[i + j] = add_mod(u, v);
                    a[i + j + half] = sub_mod(u, v);
                }
            }
        }
        if (invert) {
            for (int i = 0; i < n; ++i) a[i] = mul_mod(a[i], n_inv);
        }
    }
};

using Poly = std::vector<u64>;

static inline void trim(Poly& a) {
    while (!a.empty() && a.back() == 0) a.pop_back();
}

static Poly poly_sub(const Poly& a, const Poly& b) {
    size_t n = std::max(a.size(), b.size());
    Poly r(n, 0);
    for (size_t i = 0; i < n; ++i) {
        u64 av = (i < a.size()) ? a[i] : 0;
        u64 bv = (i < b.size()) ? b[i] : 0;
        r[i] = sub_mod(av, bv);
    }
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
    NTTPlan plan(sz);
    Poly fa(sz, 0), fb(sz, 0);
    std::copy(a.begin(), a.end(), fa.begin());
    std::copy(b.begin(), b.end(), fb.begin());
    plan.ntt(fa, false);
    plan.ntt(fb, false);
    for (int i = 0; i < sz; ++i) fa[i] = mul_mod(fa[i], fb[i]);
    plan.ntt(fa, true);
    fa.resize(need);
    trim(fa);
    return fa;
}

static Poly poly_mod_schoolbook(Poly a, const Poly& m) {
    trim(a);
    size_t dm = m.size() - 1;
    u64 ilm = inv_mod(m.back());
    while (a.size() > dm) {
        u64 c = mul_mod(a.back(), ilm);
        size_t sh = a.size() - 1 - dm;
        for (size_t i = 0; i <= dm; ++i)
            a[sh + i] = sub_mod(a[sh + i], mul_mod(c, m[i]));
        trim(a);
    }
    return a;
}

// Fast polynomial inverse mod x^k (Newton iteration) for fast Barrett reduction
static Poly poly_inv_series(const Poly& f, size_t k) {
    Poly g = {inv_mod(f[0])};
    for (size_t m = 1; m < k; m <<= 1) {
        size_t m2 = std::min(2 * m, k);
        Poly f_trunc(std::min(f.size(), m2));
        for (size_t i = 0; i < f_trunc.size(); ++i) f_trunc[i] = f[i];
        Poly fg = poly_mul(f_trunc, g);
        fg.resize(m2, 0);
        for (size_t i = 0; i < m2; ++i) fg[i] = sub_mod(0, fg[i]);
        fg[0] = add_mod(fg[0], 2);
        g = poly_mul(g, fg);
        if (g.size() > m2) g.resize(m2);
    }
    g.resize(k, 0);
    return g;
}

struct FastPolyMod {
    Poly m;      // monic modulus of degree d
    Poly inv_rev;
    size_t d;

    explicit FastPolyMod(Poly mod_in) {
        trim(mod_in);
        assert(mod_in.size() >= 2);
        u64 il = inv_mod(mod_in.back());
        for (u64& c : mod_in) c = mul_mod(c, il);
        m = std::move(mod_in);
        d = m.size() - 1;
        Poly rev_m(m.rbegin(), m.rend());
        inv_rev = poly_inv_series(rev_m, d);
    }

    Poly reduce(const Poly& a) const {
        if (a.size() <= d) {
            Poly r = a;
            trim(r);
            return r;
        }
        if (d <= 64) return poly_mod_schoolbook(a, m);
        size_t n = a.size() - 1;
        size_t qlen = n - d + 1;
        Poly rev_a(qlen);
        for (size_t i = 0; i < qlen; ++i) rev_a[i] = a[n - i];
        Poly inv_t(inv_rev.begin(), inv_rev.begin() + std::min(inv_rev.size(), qlen));
        if (inv_t.size() < qlen) inv_t = poly_inv_series(Poly(m.rbegin(), m.rend()), qlen);
        Poly q_rev = poly_mul(rev_a, inv_t);
        q_rev.resize(qlen, 0);
        Poly q(q_rev.rbegin(), q_rev.rend());
        trim(q);
        Poly qm = poly_mul(q, m);
        return poly_sub(a, qm);
    }
};

static Poly poly_gcd(Poly a, Poly b) {
    trim(a); trim(b);
    while (!b.empty()) {
        Poly r = (b.size() <= 128 || a.size() <= b.size() + 64)
                     ? poly_mod_schoolbook(std::move(a), b)
                     : FastPolyMod(b).reduce(a);
        a = std::move(b);
        b = std::move(r);
    }
    if (!a.empty()) {
        u64 il = inv_mod(a.back());
        for (u64& c : a) c = mul_mod(c, il);
    }
    return a;
}

static Poly poly_pow_mod(Poly base, u64 exp, const FastPolyMod& fm) {
    Poly res = {1};
    base = fm.reduce(base);
    while (exp) {
        if (exp & 1) res = fm.reduce(poly_mul(res, base));
        exp >>= 1;
        if (exp) base = fm.reduce(poly_mul(base, base));
    }
    return res;
}

static std::vector<u64> find_roots_fp(Poly f) {
    trim(f);
    if (f.size() <= 1) return {};
    FastPolyMod fm(f);
    // Compute x^P - x mod f
    Poly xp = poly_pow_mod({0, 1}, P, fm);
    Poly g = poly_gcd(fm.m, poly_sub(xp, {0, 1}));
    if (g.size() <= 1) return {};

    std::vector<u64> roots;
    std::vector<Poly> stack = {g};
    std::mt19937_64 rng(20261221ULL);
    while (!stack.empty()) {
        Poly h = std::move(stack.back());
        stack.pop_back();
        size_t dh = h.size() - 1;
        if (dh == 0) continue;
        if (dh == 1) {
            roots.push_back(sub_mod(0, h[0]));
            continue;
        }
        FastPolyMod fmh(h);
        while (true) {
            u64 a = rng() % P;
            Poly t = poly_pow_mod({a, 1}, (P - 1) >> 1, fmh);
            Poly d = poly_gcd(fmh.m, poly_sub(t, {1}));
            if (d.size() >= 2 && d.size() - 1 < dh) {
                // Quotient q = h / d
                Poly rem = fmh.m;
                size_t dd = d.size() - 1;
                Poly q(dh - dd + 1, 0);
                u64 ild = inv_mod(d.back());
                while (rem.size() > dd) {
                    u64 c = mul_mod(rem.back(), ild);
                    size_t sh = rem.size() - 1 - dd;
                    q[sh] = c;
                    for (size_t i = 0; i <= dd; ++i)
                        rem[sh + i] = sub_mod(rem[sh + i], mul_mod(c, d[i]));
                    trim(rem);
                }
                trim(q);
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

// Scalar resultant via Euclidean PRS for polynomials of degree <= ~400
static u64 poly_resultant_scalar(Poly a, Poly b) {
    trim(a); trim(b);
    if (a.empty() || b.empty()) return 0;
    u64 res = 1;
    while (true) {
        size_t da = a.size() - 1, db = b.size() - 1;
        if (db == 0) return mul_mod(res, pow_mod(b[0], da));
        if (da == 0) return mul_mod(res, pow_mod(a[0], db));
        u64 ilb = inv_mod(b.back());
        Poly r = a;
        while (r.size() > db) {
            u64 c = mul_mod(r.back(), ilb);
            size_t sh = r.size() - 1 - db;
            for (size_t i = 0; i <= db; ++i)
                r[sh + i] = sub_mod(r[sh + i], mul_mod(c, b[i]));
            trim(r);
        }
        if (r.empty()) return 0;
        size_t dr = r.size() - 1;
        if ((da & 1) && (db & 1)) res = sub_mod(0, res);
        res = mul_mod(res, pow_mod(b.back(), da - dr));
        a = std::move(b);
        b = std::move(r);
    }
}

// ============================================================================
// Theorem 2 Arbitrary-Target Solver for RF = 4, RP in {0, 1}
// ============================================================================
static void solve_arbitrary_target(const std::string& label, bool is_hl, int RP, const Vec4& h) {
    auto t_start = std::chrono::steady_clock::now();

    // Exact 7^{-1} mod (P - 1)
    // P - 1 = 0xFFFFFFFF00000000 = 18446744069414584320
    // 7^{-1} mod (P - 1) = 10540996611094048183
    u64 alpha_inv = 10540996611094048183ULL;
    assert(pow_mod(pow7(123456789ULL), alpha_inv) == 123456789ULL);
    u64 lam = pow_mod(P - 2, alpha_inv);
    assert(add_mod(pow7(lam), 2) == 0);

    const Mat4& M4 = is_hl ? HL_M4 : P3_M4;
    Mat4 M4_inv = inv4(M4);
    Mat4 M4_sq = mm4(M4, M4);

    // Solve 3 * M4^2[0:2, 2:4] * [a2, a3]^T = (-3 M4 h + C0_bot - 2 C0_top)[0:2]
    Vec4 M4h = mv4(M4, h);
    u64 rhs0 = sub_mod(add_mod(sub_mod(0, mul_mod(3, M4h[0])), RC_EXT_4[0][4]), mul_mod(2, RC_EXT_4[0][0]));
    u64 rhs1 = sub_mod(add_mod(sub_mod(0, mul_mod(3, M4h[1])), RC_EXT_4[0][5]), mul_mod(2, RC_EXT_4[0][1]));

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
    for (int i = 0; i < 4; ++i) c0_shift[i] = add_mod(mul_mod(2, M4_xtop[i]), RC_EXT_4[0][i]);

    // Degree parameters:
    //   RP = 0: deg_X = deg_Y = 7^2 = 49,    deg(Res_X) = 7^4 = 2401  -> Nx = 64,   Ny = 4096
    //   RP = 1: deg_X = deg_Y = 7^3 = 343,   deg(Res_X) = 7^5 = 16807 -> Nx = 512,  Ny = 32768
    int exp_dx = (RP == 0) ? 49 : 343;
    int exp_di = (RP == 0) ? 2401 : 16807;
    int Nx = (RP == 0) ? 64 : 512;
    int Ny = (RP == 0) ? 4096 : 32768;

    NTTPlan planX(Nx);
    NTTPlan planY(Ny);

    // Precompute X_j^{1/7} and Y_k^{1/7} via multiplicative homomorphism!
    u64 wx_inv7 = pow_mod(planX.roots_fwd[1], alpha_inv);
    u64 wy_inv7 = pow_mod(planY.roots_fwd[1], alpha_inv);
    std::vector<u64> Zx(Nx), Zy(Ny);
    Zx[0] = Zy[0] = 1;
    for (int j = 1; j < Nx; ++j) Zx[j] = mul_mod(Zx[j - 1], wx_inv7);
    for (int k = 1; k < Ny; ++k) Zy[k] = mul_mod(Zy[k - 1], wy_inv7);

    // Precompute M4_inv columns 0 and 1 contribution for fast make_x
    for (u64 trial = 1; trial <= 10; ++trial) {
        u64 c2 = 0x1111111111111111ULL * trial;
        u64 c3 = 0x2222222222222222ULL + trial;

        // Base x_bot when z0 = 0, z1 = 0:
        Vec4 base_v = {sub_mod(0, c0_shift[0]), sub_mod(0, c0_shift[1]), c2, c3};
        Vec4 base_xb = mv4(M4_inv, base_v);

        std::vector<u64> R_eval(Ny, 0);

        #pragma omp parallel for schedule(dynamic, 16)
        for (int k = 0; k < Ny; ++k) {
            u64 z1 = Zy[k];
            Vec4 xb_y;
            for (int i = 0; i < 4; ++i)
                xb_y[i] = add_mod(base_xb[i], mul_mod(M4_inv[i][1], z1));

            std::vector<u64> p_vals(Nx), q_vals(Nx);
            for (int j = 0; j < Nx; ++j) {
                u64 z0 = Zx[j];
                Vec8 x_in;
                for (int i = 0; i < 4; ++i) x_in[i] = x_top[i];
                for (int i = 0; i < 4; ++i)
                    x_in[4 + i] = add_mod(xb_y[i], mul_mod(M4_inv[i][0], z0));
                Vec8 u = state_before_last_sbox_rf4(x_in, is_hl, RP);
                p_vals[j] = sub_mod(u[4], mul_mod(lam, u[0]));
                q_vals[j] = sub_mod(u[5], mul_mod(lam, u[1]));
            }
            planX.ntt(p_vals, true);
            planX.ntt(q_vals, true);
            trim(p_vals);
            trim(q_vals);
            R_eval[k] = poly_resultant_scalar(std::move(p_vals), std::move(q_vals));
        }

        planY.ntt(R_eval, true);
        trim(R_eval);
        int deg_R = (int)R_eval.size() - 1;
        assert(deg_R == exp_di);

        auto y_roots = find_roots_fp(R_eval);
        if (y_roots.empty()) continue;

        // Recover X for the first root y0 via gcd(r0(X, y0), r1(X, y0))
        for (u64 y0 : y_roots) {
            u64 z1 = pow_mod(y0, alpha_inv);
            Vec4 xb_y;
            for (int i = 0; i < 4; ++i)
                xb_y[i] = add_mod(base_xb[i], mul_mod(M4_inv[i][1], z1));

            std::vector<u64> p_vals(Nx), q_vals(Nx);
            for (int j = 0; j < Nx; ++j) {
                u64 z0 = Zx[j];
                Vec8 x_in;
                for (int i = 0; i < 4; ++i) x_in[i] = x_top[i];
                for (int i = 0; i < 4; ++i)
                    x_in[4 + i] = add_mod(xb_y[i], mul_mod(M4_inv[i][0], z0));
                Vec8 u = state_before_last_sbox_rf4(x_in, is_hl, RP);
                p_vals[j] = sub_mod(u[4], mul_mod(lam, u[0]));
                q_vals[j] = sub_mod(u[5], mul_mod(lam, u[1]));
            }
            planX.ntt(p_vals, true);
            planX.ntt(q_vals, true);
            trim(p_vals);
            trim(q_vals);
            assert((int)p_vals.size() - 1 == exp_dx);
            assert((int)q_vals.size() - 1 == exp_dx);

            Poly g = poly_gcd(p_vals, q_vals);
            auto x_roots = find_roots_fp(g);
            for (u64 x0 : x_roots) {
                u64 z0 = pow_mod(x0, alpha_inv);
                Vec8 x_sol;
                for (int i = 0; i < 4; ++i) x_sol[i] = x_top[i];
                for (int i = 0; i < 4; ++i)
                    x_sol[4 + i] = add_mod(xb_y[i], mul_mod(M4_inv[i][0], z0));

                // Independent full permutation check!
                Vec8 y_out = permute_rf4(x_sol, is_hl, RP);
                Vec4 H_ff, diff;
                for (int i = 0; i < 4; ++i) {
                    H_ff[i] = add_mod(y_out[i], x_sol[i]);
                    diff[i] = sub_mod(H_ff[i], h[i]);
                }
                Vec4 proj = mv4(M4_inv, diff);
                assert(proj[0] == 0 && proj[1] == 0);

                auto t_end = std::chrono::steady_clock::now();
                double secs = std::chrono::duration<double>(t_end - t_start).count();
                std::cout << "[" << label << " | RF=4, RP=" << RP << "] "
                          << "EXACT deg_X=" << exp_dx << ", deg(Res_X)=" << deg_R
                          << " (trial=" << trial << ", " << y_roots.size() << " roots, "
                          << std::fixed << std::setprecision(2) << secs << "s)\n";
                std::cout << "  Target h  = [" << std::hex << std::setfill('0');
                for (int i = 0; i < 4; ++i)
                    std::cout << "0x" << std::setw(16) << h[i] << (i < 3 ? ", " : "]\n");
                std::cout << "  Witness x = [";
                for (int i = 0; i < 8; ++i)
                    std::cout << "0x" << std::setw(16) << x_sol[i] << (i < 7 ? ", " : "]\n");
                std::cout << "  M4^{-1}(C_ff(x) - h) = [0x" << std::setw(16) << proj[0]
                          << ", 0x" << std::setw(16) << proj[1]
                          << ", 0x" << std::setw(16) << proj[2]
                          << ", 0x" << std::setw(16) << proj[3] << "]" << std::dec
                          << "  -> VERIFIED 128-bit projected preimage!\n\n" << std::flush;
                return;
            }
        }
    }
    std::cerr << "No root found within 10 trials!\n";
    std::exit(1);
}

int main() {
    // Self-test fast Goldilocks mul_mod against exact 128-bit % P
    std::mt19937_64 rng(42);
    for (int i = 0; i < 10000; ++i) {
        u64 a = rng() % P, b = rng() % P;
        assert(mul_mod(a, b) == (u64)(((u128)a * b) % P));
    }

    // Arbitrary fixed 256-bit target h (not h*)
    const Vec4 h_arb = {
        0x0123456789abcdefULL,
        0xfedcba9876543210ULL,
        0x0011223344556677ULL,
        0x8899aabbccddeeffULL
    };

    std::cout << "==============================================================================\n";
    std::cout << "C++17 GOLDILOCKS BIVARIATE RESULTANT SOLVER (THEOREM 2 ARBITRARY TARGET h)\n";
    std::cout << "Pure HorizenLabs & Pure Plonky3 | Official Unmodified Grain LFSR Constants\n";
    std::cout << "==============================================================================\n\n";

    solve_arbitrary_target("HorizenLabs", true,  0, h_arb);
    solve_arbitrary_target("Plonky3",     false, 0, h_arb);
    solve_arbitrary_target("HorizenLabs", true,  1, h_arb);
    solve_arbitrary_target("Plonky3",     false, 1, h_arb);

    std::cout << "ALL 4 HIGH-ROUND GOLDILOCKS ARBITRARY-TARGET DEMOS VERIFIED BIT-FOR-BIT.\n";
    return 0;
}

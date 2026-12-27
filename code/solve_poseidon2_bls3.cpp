// Standalone C++17 BLS12-381 Fr NTT + Barrett Cantor-Zassenhaus solver for
// Poseidon2-256 (t=3, alpha=5, HorizenLabs official POSEIDON2_BLS_3_PARAMS)
// Compression-mode (b0, X, -X) eigenvector skip.
// Author: Chucheng Xiang <xcc2020@mail.ustc.edu.cn> (ORCID: 0009-0000-3310-5528)
// Compile: g++ -O3 -std=c++17 -fopenmp solve_poseidon2_bls3.cpp -o solve_poseidon2_bls3

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <string>
#include <vector>
#include "rc3_bls12.hpp"

using u64 = uint64_t;
using u128 = __uint128_t;

// BLS12-381 Fr modulus p = 0x73eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000001
static constexpr u64 MOD[4] = {
    0xffffffff00000001ULL,
    0x53bda402fffe5bfeULL,
    0x3339d80809a1d805ULL,
    0x73eda753299d7d48ULL
};
// -p^{-1} mod 2^64 = 0xfffffffeffffffff
static constexpr u64 INV_P = 0xfffffffeffffffffULL;
// R = 2^256 mod p
static constexpr u64 R1[4] = {
    0x00000001fffffffeULL,
    0x5884b7fa00034802ULL,
    0x998c4fefecbc4ff5ULL,
    0x1824b159acc5056fULL
};
// R^2 = 2^512 mod p
static constexpr u64 R2[4] = {
    0xc999e990f3f29c6dULL,
    0x2b6cedcb87925c23ULL,
    0x05d314967254398fULL,
    0x0748d9d99f59ff11ULL
};

struct Fr {
    u64 v[4]; // Montgomery form: a*R mod p

    static inline bool ge_mod(const u64 a[4]) {
        for (int i = 3; i >= 0; --i) {
            if (a[i] != MOD[i]) return a[i] > MOD[i];
        }
        return true;
    }

    static inline void sub_mod(u64 a[4]) {
        u128 b = 0;
        for (int i = 0; i < 4; ++i) {
            u128 ai = a[i];
            u128 mi = (u128)MOD[i] + b;
            if (ai >= mi) { a[i] = (u64)(ai - mi); b = 0; }
            else { a[i] = (u64)((((u128)1 << 64) + ai) - mi); b = 1; }
        }
    }

    static inline Fr zero() { return {{0, 0, 0, 0}}; }
    static inline Fr one()  { return {{R1[0], R1[1], R1[2], R1[3]}}; }

    inline bool is_zero() const { return (v[0] | v[1] | v[2] | v[3]) == 0; }
    inline bool operator==(const Fr& o) const {
        return v[0]==o.v[0] && v[1]==o.v[1] && v[2]==o.v[2] && v[3]==o.v[3];
    }
    inline bool operator!=(const Fr& o) const { return !(*this == o); }

    static inline Fr add(const Fr& a, const Fr& b) {
        Fr r;
        u128 c = 0;
        for (int i = 0; i < 4; ++i) {
            c += (u128)a.v[i] + b.v[i];
            r.v[i] = (u64)c;
            c >>= 64;
        }
        if (c || ge_mod(r.v)) sub_mod(r.v);
        return r;
    }

    static inline Fr sub(const Fr& a, const Fr& b) {
        Fr r;
        u128 borrow = 0;
        for (int i = 0; i < 4; ++i) {
            u128 ai = a.v[i];
            u128 bi = (u128)b.v[i] + borrow;
            if (ai >= bi) { r.v[i] = (u64)(ai - bi); borrow = 0; }
            else { r.v[i] = (u64)((((u128)1 << 64) + ai) - bi); borrow = 1; }
        }
        if (borrow) {
            u128 c = 0;
            for (int i = 0; i < 4; ++i) {
                c += (u128)r.v[i] + MOD[i];
                r.v[i] = (u64)c;
                c >>= 64;
            }
        }
        return r;
    }

    static inline Fr neg(const Fr& a) {
        return a.is_zero() ? a : sub(zero(), a);
    }

    static inline Fr mul(const Fr& a, const Fr& b) {
        // CIOS Montgomery multiplication (p < 2^255 so top carry fits cleanly)
        u64 t[5] = {0, 0, 0, 0, 0};
        for (int i = 0; i < 4; ++i) {
            u128 c = 0;
            for (int j = 0; j < 4; ++j) {
                c += (u128)a.v[j] * b.v[i] + t[j];
                t[j] = (u64)c;
                c >>= 64;
            }
            c += t[4];
            t[4] = (u64)c;
            u64 m = t[0] * INV_P;
            c = ((u128)m * MOD[0] + t[0]) >> 64;
            for (int j = 1; j < 4; ++j) {
                c += (u128)m * MOD[j] + t[j];
                t[j - 1] = (u64)c;
                c >>= 64;
            }
            c += t[4];
            t[3] = (u64)c;
            t[4] = (u64)(c >> 64);
        }
        Fr r = {{t[0], t[1], t[2], t[3]}};
        if (t[4] || ge_mod(r.v)) sub_mod(r.v);
        return r;
    }

    static inline Fr sqr(const Fr& a) { return mul(a, a); }

    static inline Fr from_raw(const u64 raw[4]) {
        Fr x = {{raw[0], raw[1], raw[2], raw[3]}};
        Fr r2 = {{R2[0], R2[1], R2[2], R2[3]}};
        return mul(x, r2);
    }

    static inline Fr from_u64(u64 x) {
        u64 raw[4] = {x, 0, 0, 0};
        return from_raw(raw);
    }

    static inline void to_raw(const Fr& a, u64 out[4]) {
        Fr one_raw = {{1, 0, 0, 0}};
        Fr r = mul(a, one_raw);
        for (int i = 0; i < 4; ++i) out[i] = r.v[i];
    }

    static Fr from_hex(const char* s) {
        if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s += 2;
        std::string h(s);
        while (h.size() < 64) h = "0" + h;
        u64 raw[4] = {0, 0, 0, 0};
        for (int i = 0; i < 4; ++i) {
            std::string chunk = h.substr(64 - 16 * (i + 1), 16);
            raw[i] = std::stoull(chunk, nullptr, 16);
        }
        return from_raw(raw);
    }

    std::string to_hex() const {
        u64 raw[4];
        to_raw(*this, raw);
        char buf[80];
        std::snprintf(buf, sizeof(buf), "0x%016llx%016llx%016llx%016llx",
            (unsigned long long)raw[3], (unsigned long long)raw[2],
            (unsigned long long)raw[1], (unsigned long long)raw[0]);
        return std::string(buf);
    }

    static Fr pow_limbs(Fr base, const u64 exp[4]) {
        Fr res = one();
        for (int i = 0; i < 4; ++i) {
            u64 e = exp[i];
            for (int b = 0; b < 64; ++b) {
                if ((e >> b) & 1ULL) res = mul(res, base);
                base = sqr(base);
            }
        }
        return res;
    }

    static Fr pow_u64(Fr base, u64 e) {
        Fr res = one();
        while (e) {
            if (e & 1ULL) res = mul(res, base);
            base = sqr(base);
            e >>= 1;
        }
        return res;
    }

    static inline Fr pow5(const Fr& a) {
        Fr a2 = sqr(a);
        Fr a4 = sqr(a2);
        return mul(a4, a);
    }

    static Fr inv(const Fr& a) {
        // p - 2
        u64 pm2[4] = {MOD[0] - 2, MOD[1], MOD[2], MOD[3]};
        return pow_limbs(a, pm2);
    }

    static Fr inv5(const Fr& a) {
        // 5^{-1} mod (p-1) = 0x5cb152a8ee17976cf5c7e0066e1b1337763150026665166599999998cccccccd
        // Verify dynamically: compute 5^{-1} mod (p-1) via: 4*(p-1)+1 is div by 5 since p-1 = 0 mod 5? No: p mod 5 = 2!
        // p mod 5: 0xffffffff00000001 mod 5 = ... let's compute exact from (3*(p-1)+1)/5 or check in init!
        static u64 e[4] = {0, 0, 0, 0};
        static bool init = false;
        if (!init) {
            // (p-1) mod 5: p = 52435875175126190479447740508185965837690552500527637822603658699938581184513 -> ends in 3, so p-1 ends in 2.
            // 5 * d = 1 mod (p-1): since p-1 = 2 mod 5, 2*(p-1)+1 = 5 mod 5 -> d = (2*(p-1) + 1) / 5!
            // Compute 2*(p-1) + 1:
            u64 num[5] = {0, 0, 0, 0, 0};
            u128 c = 1;
            for (int i = 0; i < 4; ++i) {
                u64 pi = (i == 0) ? (MOD[0] - 1) : MOD[i];
                c += (u128)pi * 2;
                num[i] = (u64)c;
                c >>= 64;
            }
            num[4] = (u64)c;
            u128 rem = num[4];
            for (int i = 3; i >= 0; --i) {
                u128 cur = (rem << 64) | num[i];
                e[i] = (u64)(cur / 5);
                rem = cur % 5;
            }
            if (rem != 0) {
                std::fprintf(stderr, "FATAL: inv5 exponent division remainder nonzero\n");
                std::exit(1);
            }
            init = true;
        }
        return pow_limbs(a, e);
    }
};

// Primitive 2^32-th root of unity in BLS12-381 Fr (g = 7, w = 7^((p-1)/2^32))
static Fr OMEGA_32;
static void init_ntt() {
    // (p-1) >> 32
    u64 q[4];
    for (int i = 0; i < 3; ++i) q[i] = (MOD[i] >> 32) | (MOD[i + 1] << 32);
    q[3] = MOD[3] >> 32;
    OMEGA_32 = Fr::pow_limbs(Fr::from_u64(7), q);
    Fr chk = Fr::pow_u64(OMEGA_32, 1ULL << 31);
    if (!(chk == Fr::neg(Fr::one()))) {
        std::fprintf(stderr, "FATAL: invalid 2^32-th primitive root of unity\n");
        std::exit(1);
    }
}

using Poly = std::vector<Fr>;

static void poly_trim(Poly& a) {
    while (!a.empty() && a.back().is_zero()) a.pop_back();
}

static void ntt(Poly& a, bool invert) {
    size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        Fr wlen = Fr::pow_u64(OMEGA_32, (1ULL << 32) / len);
        if (invert) wlen = Fr::inv(wlen);
        size_t half = len >> 1;
        std::vector<Fr> ws(half);
        ws[0] = Fr::one();
        for (size_t k = 1; k < half; ++k) ws[k] = Fr::mul(ws[k - 1], wlen);
        #pragma omp parallel for schedule(static) if (n >= 4096)
        for (size_t i = 0; i < n; i += len) {
            for (size_t k = 0; k < half; ++k) {
                Fr u = a[i + k];
                Fr v = Fr::mul(a[i + k + half], ws[k]);
                a[i + k] = Fr::add(u, v);
                a[i + k + half] = Fr::sub(u, v);
            }
        }
    }
    if (invert) {
        Fr inv_n = Fr::inv(Fr::from_u64(n));
        #pragma omp parallel for schedule(static) if (n >= 4096)
        for (size_t i = 0; i < n; ++i) a[i] = Fr::mul(a[i], inv_n);
    }
}

static Poly poly_add(const Poly& a, const Poly& b) {
    size_t n = std::max(a.size(), b.size());
    Poly r(n, Fr::zero());
    for (size_t i = 0; i < a.size(); ++i) r[i] = a[i];
    for (size_t i = 0; i < b.size(); ++i) r[i] = Fr::add(r[i], b[i]);
    poly_trim(r);
    return r;
}

static Poly poly_sub(const Poly& a, const Poly& b) {
    size_t n = std::max(a.size(), b.size());
    Poly r(n, Fr::zero());
    for (size_t i = 0; i < a.size(); ++i) r[i] = a[i];
    for (size_t i = 0; i < b.size(); ++i) r[i] = Fr::sub(r[i], b[i]);
    poly_trim(r);
    return r;
}

static Poly poly_mul(const Poly& a, const Poly& b) {
    if (a.empty() || b.empty()) return {};
    size_t sz = a.size() + b.size() - 1;
    if (std::min(a.size(), b.size()) <= 32) {
        Poly r(sz, Fr::zero());
        for (size_t i = 0; i < a.size(); ++i)
            for (size_t j = 0; j < b.size(); ++j)
                r[i + j] = Fr::add(r[i + j], Fr::mul(a[i], b[j]));
        poly_trim(r);
        return r;
    }
    size_t n = 1;
    while (n < sz) n <<= 1;
    Poly fa(n, Fr::zero()), fb(n, Fr::zero());
    std::copy(a.begin(), a.end(), fa.begin());
    std::copy(b.begin(), b.end(), fb.begin());
    ntt(fa, false);
    ntt(fb, false);
    #pragma omp parallel for schedule(static) if (n >= 4096)
    for (size_t i = 0; i < n; ++i) fa[i] = Fr::mul(fa[i], fb[i]);
    ntt(fa, true);
    fa.resize(sz);
    poly_trim(fa);
    return fa;
}

static Poly poly_sqr(const Poly& a) {
    if (a.empty()) return {};
    size_t sz = 2 * a.size() - 1;
    if (a.size() <= 32) return poly_mul(a, a);
    size_t n = 1;
    while (n < sz) n <<= 1;
    Poly fa(n, Fr::zero());
    std::copy(a.begin(), a.end(), fa.begin());
    ntt(fa, false);
    #pragma omp parallel for schedule(static) if (n >= 4096)
    for (size_t i = 0; i < n; ++i) fa[i] = Fr::sqr(fa[i]);
    ntt(fa, true);
    fa.resize(sz);
    poly_trim(fa);
    return fa;
}

static Poly poly_pow5(const Poly& a) {
    Poly a2 = poly_sqr(a);
    Poly a4 = poly_sqr(a2);
    return poly_mul(a4, a);
}

// Newton inversion: returns a^{-1} mod x^m (requires a[0] != 0)
static Poly poly_inv_series(const Poly& a, size_t m) {
    Poly g = {Fr::inv(a[0])};
    size_t k = 1;
    while (k < m) {
        size_t k2 = std::min(2 * k, m);
        Poly a_trunc(a.begin(), a.begin() + std::min(a.size(), k2));
        Poly prod = poly_mul(g, a_trunc);
        if (prod.size() > k2) prod.resize(k2);
        // 2 - prod
        Poly two_minus(k2, Fr::zero());
        two_minus[0] = Fr::from_u64(2);
        for (size_t i = 0; i < prod.size(); ++i) two_minus[i] = Fr::sub(two_minus[i], prod[i]);
        g = poly_mul(g, two_minus);
        if (g.size() > k2) g.resize(k2);
        k = k2;
    }
    g.resize(m, Fr::zero());
    return g;
}

struct BarrettMod {
    Poly f;      // monic, deg d
    Poly inv_rf; // rev(f)^{-1} mod x^d
    size_t d;

    void init(const Poly& mod_in) {
        f = mod_in;
        poly_trim(f);
        d = f.size() - 1;
        Fr inv_lc = Fr::inv(f[d]);
        for (auto& c : f) c = Fr::mul(c, inv_lc);
        Poly rf(f.rbegin(), f.rend());
        inv_rf = poly_inv_series(rf, d);
    }

    // Reduce a (deg < 2d) modulo monic f of deg d
    Poly reduce(const Poly& a) const {
        if (a.size() <= d) return a;
        size_t m = a.size() - d; // deg(q) + 1 <= d
        Poly ra(m);
        for (size_t i = 0; i < m; ++i) ra[i] = a[a.size() - 1 - i];
        Poly inv_trunc(inv_rf.begin(), inv_rf.begin() + m);
        Poly rq = poly_mul(ra, inv_trunc);
        rq.resize(m, Fr::zero());
        Poly q(rq.rbegin(), rq.rend());
        poly_trim(q);
        Poly qf = poly_mul(q, f);
        Poly rem(d, Fr::zero());
        for (size_t i = 0; i < d && i < a.size(); ++i) rem[i] = a[i];
        for (size_t i = 0; i < d && i < qf.size(); ++i) rem[i] = Fr::sub(rem[i], qf[i]);
        poly_trim(rem);
        return rem;
    }
};

static Poly poly_mod_naive(Poly a, const Poly& b) {
    poly_trim(a);
    size_t db = b.size() - 1;
    Fr inv_lb = Fr::inv(b[db]);
    while (a.size() > db) {
        Fr c = Fr::mul(a.back(), inv_lb);
        size_t sh = a.size() - 1 - db;
        for (size_t i = 0; i <= db; ++i) a[sh + i] = Fr::sub(a[sh + i], Fr::mul(c, b[i]));
        poly_trim(a);
    }
    return a;
}

static Poly poly_div_exact(Poly a, const Poly& b) {
    poly_trim(a);
    size_t db = b.size() - 1;
    if (a.size() <= db) return {};
    size_t dq = a.size() - 1 - db;
    Poly q(dq + 1, Fr::zero());
    Fr inv_lb = Fr::inv(b[db]);
    while (a.size() > db) {
        Fr c = Fr::mul(a.back(), inv_lb);
        size_t sh = a.size() - 1 - db;
        q[sh] = c;
        for (size_t i = 0; i <= db; ++i) a[sh + i] = Fr::sub(a[sh + i], Fr::mul(c, b[i]));
        poly_trim(a);
    }
    if (!a.empty()) {
        std::fprintf(stderr, "FATAL: poly_div_exact remainder nonzero\n");
        std::exit(1);
    }
    poly_trim(q);
    return q;
}

static Poly poly_gcd(Poly a, Poly b) {
    poly_trim(a); poly_trim(b);
    while (!b.empty()) {
        Poly r = poly_mod_naive(std::move(a), b);
        a = std::move(b);
        b = std::move(r);
    }
    if (!a.empty()) {
        Fr inv_lc = Fr::inv(a.back());
        for (auto& c : a) c = Fr::mul(c, inv_lc);
    }
    return a;
}

static Poly poly_pow_mod_limbs(const Poly& base, const u64 exp[4], const BarrettMod& bm) {
    Poly res = {Fr::one()};
    Poly b = bm.reduce(base);
    // Find highest set bit
    int hi = 255;
    while (hi >= 0 && !((exp[hi >> 6] >> (hi & 63)) & 1ULL)) --hi;
    for (int bit = hi; bit >= 0; --bit) {
        res = bm.reduce(poly_sqr(res));
        if ((exp[bit >> 6] >> (bit & 63)) & 1ULL) {
            res = bm.reduce(poly_mul(res, b));
        }
    }
    return res;
}

static std::array<Fr, 3> mat_ME(const std::array<Fr, 3>& s) {
    Fr sum = Fr::add(Fr::add(s[0], s[1]), s[2]);
    return {Fr::add(s[0], sum), Fr::add(s[1], sum), Fr::add(s[2], sum)};
}
static std::array<Fr, 3> mat_MI(const std::array<Fr, 3>& s) {
    Fr sum = Fr::add(Fr::add(s[0], s[1]), s[2]);
    return {Fr::add(s[0], sum), Fr::add(s[1], sum), Fr::add(Fr::add(s[2], s[2]), sum)};
}
static std::array<Fr, 3> mat_ME_inv(const std::array<Fr, 3>& s) {
    Fr inv4 = Fr::inv(Fr::from_u64(4));
    Fr sum = Fr::add(Fr::add(s[0], s[1]), s[2]);
    // (4*s_i - sum) / 4 = s_i - sum/4
    Fr q = Fr::mul(sum, inv4);
    return {Fr::sub(s[0], q), Fr::sub(s[1], q), Fr::sub(s[2], q)};
}

static Fr eval_c_ff(std::array<Fr, 3> x, int RF, int RP) {
    Fr x0 = x[0];
    int rf = RF / 2;
    auto s = mat_ME(x);
    for (int r = 0; r < rf; ++r) {
        for (int i = 0; i < 3; ++i) s[i] = Fr::pow5(Fr::add(s[i], Fr::from_hex(RC3_EXT_INIT_HEX[r][i])));
        s = mat_ME(s);
    }
    for (int r = 0; r < RP; ++r) {
        s[0] = Fr::pow5(Fr::add(s[0], Fr::from_hex(RC3_INT_HEX[r])));
        s = mat_MI(s);
    }
    for (int r = 0; r < rf; ++r) {
        for (int i = 0; i < 3; ++i) s[i] = Fr::pow5(Fr::add(s[i], Fr::from_hex(RC3_EXT_FINAL_HEX[4 - rf + r][i])));
        s = mat_ME(s);
    }
    return Fr::add(s[0], x0);
}

static void solve_instance(int RF, int RP) {
    using clock = std::chrono::steady_clock;
    auto t0 = clock::now();
    int rf = RF / 2;
    Fr c0[3], c1[3];
    for (int i = 0; i < 3; ++i) {
        c0[i] = Fr::from_hex(RC3_EXT_INIT_HEX[0][i]);
        c1[i] = Fr::from_hex(RC3_EXT_INIT_HEX[1][i]);
    }
    Fr inv2 = Fr::inv(Fr::from_u64(2));
    Fr b0_5 = Fr::mul(Fr::neg(Fr::add(c1[1], c1[2])), inv2);
    Fr b0 = Fr::inv5(b0_5);
    std::array<Fr, 3> s0_base = {Fr::sub(b0, c0[0]), Fr::neg(c0[1]), Fr::neg(c0[2])};
    Fr x0_const = mat_ME_inv(s0_base)[0];
    Fr A1 = Fr::add(b0_5, c1[1]);
    Fr d0 = Fr::add(Fr::add(b0_5, b0_5), c1[0]);
    Fr d0_5 = Fr::pow5(d0);

    std::array<Poly, 3> st;
    st[0] = {Fr::add(d0_5, d0_5)};
    st[1] = {d0_5, Fr::one()};
    st[2] = {d0_5, Fr::neg(Fr::one())};

    auto apply_ME_poly = [&](std::array<Poly, 3>& v) {
        Poly sum = poly_add(poly_add(v[0], v[1]), v[2]);
        v[0] = poly_add(v[0], sum);
        v[1] = poly_add(v[1], sum);
        v[2] = poly_add(v[2], sum);
    };
    auto apply_MI_poly = [&](std::array<Poly, 3>& v) {
        Poly sum = poly_add(poly_add(v[0], v[1]), v[2]);
        v[0] = poly_add(v[0], sum);
        v[1] = poly_add(v[1], sum);
        v[2] = poly_add(poly_add(v[2], v[2]), sum);
    };

    for (int r = 2; r < rf; ++r) {
        for (int i = 0; i < 3; ++i) {
            st[i] = poly_pow5(poly_add(st[i], {Fr::from_hex(RC3_EXT_INIT_HEX[r][i])}));
        }
        apply_ME_poly(st);
    }
    for (int r = 0; r < RP; ++r) {
        st[0] = poly_pow5(poly_add(st[0], {Fr::from_hex(RC3_INT_HEX[r])}));
        apply_MI_poly(st);
    }
    for (int r = 0; r < rf; ++r) {
        for (int i = 0; i < 3; ++i) {
            st[i] = poly_pow5(poly_add(st[i], {Fr::from_hex(RC3_EXT_FINAL_HEX[4 - rf + r][i])}));
        }
        apply_ME_poly(st);
    }
    Poly f = poly_add(st[0], {x0_const});
    auto t_poly = clock::now();
    size_t deg = f.size() - 1;
    double dt_poly = std::chrono::duration<double>(t_poly - t0).count();
    std::printf("[RF=%d, RP=%d] Built poly deg=%zu in %.3fs\n", RF, RP, deg, dt_poly);
    std::fflush(stdout);

    // Search target h_try = 0, 1, ... until X^p - X has a root in F_p
    for (u64 h_try = 0; h_try < 20; ++h_try) {
        Fr h_target = Fr::add(Fr::from_hex("0x123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"),
                              Fr::from_u64(h_try));
        Poly fh = poly_sub(f, {h_target});
        auto t_r0 = clock::now();
        BarrettMod bm; bm.init(fh);
        auto t_bm = clock::now();
        Poly xp = poly_pow_mod_limbs({Fr::zero(), Fr::one()}, MOD, bm);
        auto t_xp = clock::now();
        Poly g = poly_gcd(bm.f, poly_sub(xp, {Fr::zero(), Fr::one()}));
        auto t_g = clock::now();
        double dt_bm = std::chrono::duration<double>(t_bm - t_r0).count();
        double dt_xp = std::chrono::duration<double>(t_xp - t_bm).count();
        double dt_g  = std::chrono::duration<double>(t_g - t_xp).count();
        size_t nr = g.size() - 1;
        std::printf("  h_try=%llu: #roots=%zu (barrett=%.3fs, X^p=%.3fs, gcd=%.3fs)\n",
                    (unsigned long long)h_try, nr, dt_bm, dt_xp, dt_g);
        std::fflush(stdout);
        if (nr >= 1) {
            // Recursively split g to extract and verify ALL distinct roots in F_p
            u64 pm1h[4];
            for (int i = 0; i < 3; ++i) pm1h[i] = (MOD[i] >> 1) | (MOD[i + 1] << 63);
            pm1h[3] = MOD[3] >> 1;
            u64 seed = 1;
            std::vector<Fr> roots;
            std::function<void(Poly)> split_roots = [&](Poly h) {
                poly_trim(h);
                if (h.size() <= 1) return;
                if (h.size() == 2) {
                    roots.push_back(Fr::neg(Fr::mul(h[0], Fr::inv(h[1]))));
                    return;
                }
                while (true) {
                    BarrettMod hbm; hbm.init(h);
                    Poly t = poly_pow_mod_limbs({Fr::from_u64(seed++), Fr::one()}, pm1h, hbm);
                    Poly g1 = poly_gcd(hbm.f, poly_sub(t, {Fr::one()}));
                    if (g1.size() >= 2 && g1.size() < hbm.f.size()) {
                        Poly g2 = poly_div_exact(hbm.f, g1);
                        split_roots(std::move(g1));
                        split_roots(std::move(g2));
                        return;
                    }
                }
            };
            split_roots(std::move(g));
            if (roots.size() != nr) {
                std::fprintf(stderr, "FATAL: expected %zu roots, extracted %zu\n", nr, roots.size());
                std::exit(1);
            }
            std::vector<std::array<Fr, 3>> sols;
            std::printf("  VERIFIED %zu DISTINCT ROOT(S) BIT-FOR-BIT! h=%s\n",
                        roots.size(), h_target.to_hex().c_str());
            for (size_t idx = 0; idx < roots.size(); ++idx) {
                Fr U_val = roots[idx];
                Fr T_val = Fr::sub(Fr::inv5(U_val), A1);
                Fr X_val = Fr::inv5(T_val);
                std::array<Fr, 3> s0 = {Fr::sub(b0, c0[0]), Fr::sub(X_val, c0[1]), Fr::sub(Fr::neg(X_val), c0[2])};
                auto x_sol = mat_ME_inv(s0);
                Fr out = eval_c_ff(x_sol, RF, RP);
                if (!(out == h_target)) {
                    std::fprintf(stderr, "FATAL: witness %zu verification failed\n", idx);
                    std::exit(1);
                }
                for (const auto& prev : sols) {
                    if (prev[0] == x_sol[0] && prev[1] == x_sol[1] && prev[2] == x_sol[2]) {
                        std::fprintf(stderr, "FATAL: duplicate witness root %zu\n", idx);
                        std::exit(1);
                    }
                }
                sols.push_back(x_sol);
                std::printf("    root[%zu]:\n      x0=%s\n      x1=%s\n      x2=%s\n",
                            idx, x_sol[0].to_hex().c_str(),
                            x_sol[1].to_hex().c_str(), x_sol[2].to_hex().c_str());
            }
            break;
        }
    }
}

int main() {
    init_ntt();
    solve_instance(6, 1); // deg = 2,500
    solve_instance(8, 0); // deg = 15,624 (FULL RF = 8!)
    return 0;
}

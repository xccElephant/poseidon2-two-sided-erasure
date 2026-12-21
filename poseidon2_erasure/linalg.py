"""
Exact finite-field linear algebra and univariate polynomial arithmetic over F_p.

Author: Chucheng Xiang <xcc2020@mail.ustc.edu.cn> (ORCID: 0009-0000-3310-5528)
"""

import random


def inv_mod(a: int, p: int) -> int:
    return pow(a % p, -1, p)


def mat_vec(M, v, p: int):
    return [sum(M[i][j] * v[j] for j in range(len(v))) % p for i in range(len(M))]


def mat_mul(A, B, p: int):
    n, m, k = len(A), len(B[0]), len(B)
    return [[sum(A[i][r] * B[r][j] for r in range(k)) % p for j in range(m)] for i in range(n)]


def mat_inv(M, p: int):
    """Exact Gauss-Jordan matrix inversion over F_p."""
    n = len(M)
    A = [[M[i][j] % p for j in range(n)] + [1 if i == j else 0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = next((r for r in range(col, n) if A[r][col] % p != 0), None)
        if piv is None:
            raise ValueError("Matrix is singular over F_p")
        A[col], A[piv] = A[piv], A[col]
        iv = inv_mod(A[col][col], p)
        A[col] = [(x * iv) % p for x in A[col]]
        for row in range(n):
            if row != col and A[row][col]:
                fac = A[row][col]
                A[row] = [(A[row][j] - fac * A[col][j]) % p for j in range(2 * n)]
    return [row[n:] for row in A]


def mat_rank(M, p: int) -> int:
    """Exact rank of a matrix over F_p."""
    R = [[x % p for x in row] for row in M]
    rows_cnt, cols_cnt = len(R), len(R[0])
    rk = 0
    for col in range(cols_cnt):
        piv = next((r for r in range(rk, rows_cnt) if R[r][col] != 0), None)
        if piv is None:
            continue
        R[rk], R[piv] = R[piv], R[rk]
        iv = inv_mod(R[rk][col], p)
        R[rk] = [(x * iv) % p for x in R[rk]]
        for r in range(rk + 1, rows_cnt):
            if R[r][col]:
                fac = R[r][col]
                R[r] = [(R[r][j] - fac * R[rk][j]) % p for j in range(cols_cnt)]
        rk += 1
        if rk == rows_cnt:
            break
    return rk


def kron(A, B, p: int):
    """Kronecker product A (x) B over F_p."""
    ra, ca, rb, cb = len(A), len(A[0]), len(B), len(B[0])
    return [
        [(A[i // rb][j // cb] * B[i % rb][j % cb]) % p for j in range(ca * cb)]
        for i in range(ra * rb)
    ]


# ============================================================================
# Univariate polynomial arithmetic over F_p (ascending degree: a[0] + a[1]*x + ...)
# ============================================================================
def poly_trim(a):
    while a and a[-1] == 0:
        a.pop()
    return a


def poly_add(a, b, p: int):
    n = max(len(a), len(b))
    return poly_trim([((a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0)) % p for i in range(n)])


def poly_sub(a, b, p: int):
    n = max(len(a), len(b))
    return poly_trim([((a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0)) % p for i in range(n)])


def poly_scale(a, c: int, p: int):
    c %= p
    if c == 0 or not a:
        return []
    return [(x * c) % p for x in a]


def poly_mul(a, b, p: int):
    if not a or not b:
        return []
    res = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                res[i + j] = (res[i + j] + ai * bj) % p
    return poly_trim(res)


def poly_pow(a, e: int, p: int):
    res = [1]
    base = poly_trim(list(a))
    while e > 0:
        if e & 1:
            res = poly_mul(res, base, p)
        e >>= 1
        if e:
            base = poly_mul(base, base, p)
    return res


def poly_divmod(a, b, p: int):
    a = poly_trim(list(a))
    b = poly_trim(list(b))
    if not b:
        raise ZeroDivisionError("Polynomial division by zero")
    db = len(b) - 1
    if len(a) - 1 < db:
        return [], a
    inv_lb = inv_mod(b[-1], p)
    q = [0] * (len(a) - db)
    while len(a) - 1 >= db and a:
        da = len(a) - 1
        coef = (a[-1] * inv_lb) % p
        shift = da - db
        q[shift] = coef
        for i in range(db + 1):
            a[shift + i] = (a[shift + i] - coef * b[i]) % p
        poly_trim(a)
    return poly_trim(q), a


def poly_mod(a, m, p: int):
    return poly_divmod(a, m, p)[1]


def poly_gcd(a, b, p: int):
    a, b = poly_trim(list(a)), poly_trim(list(b))
    while b:
        a, b = b, poly_mod(a, b, p)
    if a:
        il = inv_mod(a[-1], p)
        a = [(x * il) % p for x in a]
    return a


def poly_powmod(base, exp: int, mod, p: int):
    res = [1]
    b = poly_mod(base, mod, p)
    e = exp
    while e > 0:
        if e & 1:
            res = poly_mod(poly_mul(res, b, p), mod, p)
        e >>= 1
        if e:
            b = poly_mod(poly_mul(b, b, p), mod, p)
    return res


def poly_eval(a, x: int, p: int) -> int:
    acc = 0
    for c in reversed(a):
        acc = (acc * x + c) % p
    return acc


def poly_resultant_scalar(a, b, p: int) -> int:
    """Exact scalar resultant Res(a, b) over F_p via Euclidean PRS."""
    a, b = poly_trim(list(a)), poly_trim(list(b))
    if not a or not b:
        return 0
    res = 1
    while True:
        da, db = len(a) - 1, len(b) - 1
        if db == 0:
            return (res * pow(b[0], da, p)) % p
        if da == 0:
            return (res * pow(a[0], db, p)) % p
        r = poly_mod(a, b, p)
        if not r:
            return 0
        dr = len(r) - 1
        if (da & 1) and (db & 1):
            res = (-res) % p
        res = (res * pow(b[-1], da - dr, p)) % p
        a, b = b, r


def newton_to_monomial(vals, p: int):
    """Interpolate univariate polynomial from values at x = 0, 1, ..., len(vals)-1."""
    n = len(vals)
    diffs = [v % p for v in vals]
    nc = []
    fact = 1
    for k in range(n):
        if k:
            fact = (fact * k) % p
        nc.append((diffs[0] * inv_mod(fact, p)) % p)
        diffs = [(diffs[i + 1] - diffs[i]) % p for i in range(len(diffs) - 1)]
    poly = [0] * n
    basis = [1]
    for k in range(n):
        ck = nc[k]
        if ck:
            for i, bi in enumerate(basis):
                poly[i] = (poly[i] + ck * bi) % p
        if k + 1 < n:
            nb = [0] * (len(basis) + 1)
            for i, bi in enumerate(basis):
                nb[i] = (nb[i] - k * bi) % p
                nb[i + 1] = (nb[i + 1] + bi) % p
            basis = nb
    return poly_trim(poly)


def exact_degree_from_values(vals, p: int) -> int:
    """Exact polynomial degree via forward finite differences on x = 0..len(vals)-1."""
    n = len(vals)
    diffs = [v % p for v in vals]
    deg = -1
    for k in range(n):
        if any(v != 0 for v in diffs):
            deg = k
        else:
            break
        diffs = [(diffs[i + 1] - diffs[i]) % p for i in range(len(diffs) - 1)]
    return deg


def exact_deg_univar(fn, max_deg: int, p: int) -> int:
    """Exact polynomial degree of fn(x) via forward finite differences on x = 0..max_deg+2."""
    vals = [fn(i) % p for i in range(max_deg + 3)]
    return exact_degree_from_values(vals, p)


def find_roots_fp(f, p: int, seed: int = 20261221):
    """Find all distinct roots in F_p via Cantor-Zassenhaus."""
    f = poly_trim(list(f))
    if len(f) <= 1:
        return []
    il = inv_mod(f[-1], p)
    f = [(x * il) % p for x in f]
    xp = poly_powmod([0, 1], p, f, p)
    g = poly_gcd(f, poly_sub(xp, [0, 1], p), p)
    if len(g) <= 1:
        return []
    roots = []
    rng = random.Random(seed)
    stack = [g]
    while stack:
        h = stack.pop()
        dh = len(h) - 1
        if dh == 0:
            continue
        if dh == 1:
            roots.append((-h[0]) % p)
            continue
        while True:
            a = rng.randrange(p)
            t = poly_powmod([a, 1], (p - 1) // 2, h, p)
            d = poly_gcd(h, poly_sub(t, [1], p), p)
            if 1 <= len(d) - 1 < dh:
                q, _ = poly_divmod(h, d, p)
                stack.append(d)
                stack.append(q)
                break
    return sorted(set(roots))


# ============================================================================
# Symbolic Poseidon2 linear layer helpers over F_p[X]
# ============================================================================
def poly_mds_light(state_polys, p: int, M4):
    """Symbolic M_E = P_k (x) M_4 over F_p[X] for any t = 4k >= 4."""
    t = len(state_polys)
    s = [list(poly) for poly in state_polys]
    for b in range(0, t, 4):
        chunk = s[b : b + 4]
        new_chunk = []
        for r in range(4):
            acc = []
            for c in range(4):
                acc = poly_add(acc, poly_scale(chunk[c], M4[r][c], p), p)
            new_chunk.append(acc)
        s[b : b + 4] = new_chunk
    sums = []
    for r in range(4):
        acc = []
        for b in range(0, t, 4):
            acc = poly_add(acc, s[b + r], p)
        sums.append(acc)
    for i in range(t):
        s[i] = poly_add(s[i], sums[i % 4], p)
    return s


def poly_internal_matmul(state_polys, diag_v, p: int):
    """Symbolic M_I = 11^T + diag(diag_v) over F_p[X]."""
    full_sum = []
    for poly in state_polys:
        full_sum = poly_add(full_sum, poly, p)
    return [poly_add(full_sum, poly_scale(state_polys[i], diag_v[i], p), p) for i in range(len(state_polys))]

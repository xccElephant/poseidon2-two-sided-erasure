"""
Countermeasure verification for M_E^{swap} = M_4 (x) P_k across all widths
t = 4k in {8, 12, 16, 20, 24}:
  - Exact minimum row-space Hamming weight of contiguous truncation
    (Tr_4 for t = 8; Tr_8 for t in {12, 16, 20, 24}):
      t = 8, 12, 16 -> exact min weight 3
      t = 20, 24    -> exact min weight 4
  - Exact vulnerability of strided truncation:
      t = 8          -> {2r : r = 0..3} = (0, 2, 4, 6), min weight 2
      t = 4k >= 12   -> {r*k + a, r*k + b : r = 0..3} (e.g. (0,6,12,18,1,7,13,19) on t=24),
                        min weight 2 (conjugates back to P_k (x) M_4).

Author: Chucheng Xiang <xcc2020@mail.ustc.edu.cn> (ORCID: 0009-0000-3310-5528)
"""

import itertools

from .linalg import kron, mat_rank


def build_pk(k: int, p: int):
    return [[(2 if i == j else 1) % p for j in range(k)] for i in range(k)]


def build_me_swap(M4, t: int, p: int):
    """Build transposed Kronecker matrix M_4 (x) P_k for t = 4k."""
    assert t % 4 == 0 and t >= 8
    k = t // 4
    return kron(M4, build_pk(k, p), p)


def vulnerable_strided_indices(t: int, a: int = 0, b: int = 1):
    """
    Return the exact strided output indices vulnerable under M_4 (x) P_k:
      - t = 8 (k = 2):  [0, 2, 4, 6] (single-block binomial erasure)
      - t = 4k >= 12:   [r*k + a for r in 0..3] + [r*k + b for r in 0..3]
                        (block-difference erasure; e.g. [0,6,12,18,1,7,13,19] for t=24).
    """
    assert t % 4 == 0 and t >= 8
    k = t // 4
    if t == 8:
        return [r * k + a for r in range(4)]
    assert 0 <= a < b < k
    return [r * k + a for r in range(4)] + [r * k + b for r in range(4)]


def exact_min_rowspace_weight(submatrix, p: int, max_weight: int = 4):
    """
    Compute the exact minimum Hamming weight (up to max_weight) of any nonzero
    vector in rowspace(submatrix) over F_p.

    A nonzero vector in rowspace(A) has support inside S iff deleting the columns
    in S strictly reduces rank(A).
    """
    n_cols = len(submatrix[0])
    full_rk = mat_rank(submatrix, p)
    for w in range(1, max_weight + 1):
        for support in itertools.combinations(range(n_cols), w):
            sset = set(support)
            reduced = [[row[c] for c in range(n_cols) if c not in sset] for row in submatrix]
            if mat_rank(reduced, p) < full_rk:
                return w, support
    return None, None


def audit_countermeasure_width(M4, t: int, p: int):
    """Return exact contiguous and strided minimum row-space weights for M_4 (x) P_k."""
    out_len = 4 if t == 8 else 8
    ME_swap = build_me_swap(M4, t, p)
    A_contig = ME_swap[:out_len]
    w_contig, sup_contig = exact_min_rowspace_weight(A_contig, p, max_weight=4)

    strided_idx = vulnerable_strided_indices(t, a=0, b=1)
    A_strided = [ME_swap[i] for i in strided_idx]
    w_strided, sup_strided = exact_min_rowspace_weight(A_strided, p, max_weight=3)

    result = {
        "t": t,
        "k": t // 4,
        "out_len": out_len,
        "contig_min_weight": w_contig,
        "contig_example_support": sup_contig,
        "strided_indices": strided_idx,
        "strided_min_weight": w_strided,
        "strided_example_support": sup_strided,
    }
    if t == 24:
        # Confirm literal t=16 strided mask (0,4,8,12,1,5,9,13) is NOT vulnerable on t=24
        lit_mask = [0, 4, 8, 12, 1, 5, 9, 13]
        w_lit, _ = exact_min_rowspace_weight([ME_swap[i] for i in lit_mask], p, max_weight=2)
        result["literal_t16_mask_min_weight_leq2"] = w_lit
    return result

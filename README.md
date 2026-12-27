# Two-Sided Full-Round Erasure on Poseidon2

**Author:** Chucheng Xiang (`xcc2020@mail.ustc.edu.cn`, ORCID: [0009-0000-3310-5528](https://orcid.org/0009-0000-3310-5528))  
**ePrint:** IACR Cryptology ePrint Archive, Paper 2026/3510 — [https://eprint.iacr.org/2026/3510](https://eprint.iacr.org/2026/3510) (short URL: [https://ia.cr/2026/3510](https://ia.cr/2026/3510), `v4` / release `v2.2.0`)

Standalone manuscript (`v4`) and pure-specification verification suite (`v2.2.0`) for:

> *Two-Sided Full-Round Erasure on Poseidon2: Collision, Preimage, Gröbner-Basis, and Fiat–Shamir Correlation Intractability Attacks on Poseidon2-256, Poseidon2-64, and Poseidon2-31*

Covers **all three official Ethereum Foundation Poseidon2 field families (`256 / 64 / 31` bits)**, **all widths $t \in \{2, 3, 8, 12, 16, 20, 24\}$**, and **all three EF Attack Reward Program 2026 properties** (collision resistance, preimage/CICO resistance, and PQ-PoK / Fiat–Shamir correlation intractability), backed by **6 official bit-for-bit KATs** and **42 concrete verified witness entries (61 distinct witness inputs)**.

## Release v2.2.0 / ePrint v4 Revision Notes

- **Adds EF Property #3 — PQ-PoK / Fiat–Shamir Correlation Intractability on Plonky3 `DuplexChallenger` (Section 7, `verify_pqpok_ci.py`, `data/duplex_challenger_ci_witnesses.json`):**
  - Implements exact upstream Plonky3 `challenger/src/duplex_challenger.rs` semantics (`num_absorbed` length tag `+16`/`+8`/`+4` on `sponge_state[RATE]` + LIFO `output_buffer.pop()`).
  - Introduces arbitrary-fixed-capacity strict-sponge skips ($r_F = 1$ on $t = 16$; $r_F = 2, 3$ on $t = 24$, with exact $r_F = 3$ 8-variable setup degrees `[3, 3, 3, 3, 9, 9, 9, 9]`, Bézout $3^{12} = 531{,}441 \approx 2^{19.02}$, FGLM $2^{53.45}$ at $\omega = 2.81$, full `8/8` Jacobian rank over KoalaBear, and a verified full-rank $\mathbb{F}_{11}$ solution).
  - Honest KoalaBear-24 strict-sponge $r_F = 3$ complexity accounting: `20/31` rounds at $\omega = 2.81$ (strictly separated from `25/31` in compression mode), `24/31` rounds at $\omega = 2.37134$, and reaching the idealized $D_I^2$ ($\omega = 2.0, C = 1$) lower-bound threshold at `31/31` rounds (`123.627 < 123.955` bits, `0.328`-bit margin; `n = 4` FGLM prefactor gives `125.63 > 123.96`).
  - Resolves Kalsta's (2026) open problem on Structured-CICO Fiat–Shamir SumCheck via an $O(1)$ degree-3 $E_0$-skip on KoalaBear-24 for arbitrary false sum $S_{\text{false}}$ and arbitrary fixed capacity, and establishes the exact Goldilocks-8 `DuplexChallenger<8, 4>` strict-sponge boundary ($r_F = 0$, giving `25/30` rounds at $\omega = 2.0$ via Theorem 1A alone).
  - Adds **9 verified full 124-bit `DuplexChallenger` $a_0 = a_1$ witnesses** (3 KoalaBear-24 strict-sponge with fixed SHA-256 capacity + 6 KoalaBear-16/M31-16 explicitly labeled Compression Mode, all at reduced-round `RF = 4, RP in {0, 1, 2}` below Plonky3's `rounds_f >= 6` assertion).
- **Adds Official HorizenLabs Poseidon2-256 (`t = 3`, BLS12-381, $\alpha = 5$) (Section 8, `verify_poseidon2_bls3.py`, `code/solve_poseidon2_bls3.cpp`, `code/rc3_bls12.hpp`, `data/poseidon2_bls3_witnesses.json`):**
  - Exploits the $\lambda = 1$ eigenvector $(0, 1, -1)$ of $M_E = \mathrm{circ}(2, 1, 1)$ to skip $E_0$ and $E_1$ with persistent leading-term cancellation in Davies–Meyer $C_{\mathrm{FF}}$ ($M_C = I$) and Jive compression: $\deg_U = 24\cdot 5^{R_P+4}$ at $R_F = 8$ ($5.21\times$ vs. $5^{R_P+7}$, $5.167\times$ vs. lane-0 CICO-1 $124\cdot 5^{R_P+4}$), $4\cdot 5^{R_P+3}$ at $R_F = 6$ ($6.25\times$), and $5^{R_P}$ at $R_F = 4$ ($125\times$, auto-skipping $I_0, I_1$).
  - Explicit probability & collision accounting: random fixed-target preimages succeed with probability $1 - e^{-1} \approx 63.2\%$ on the unique 1D line; guaranteed 255-bit collisions via $g(U) = (f_U(U) - f_U(U_1))/(U - U_1)$ incur a $1.582\times$ ($+0.66$-bit) trial factor, achieving $2^{127.77} < 2^{128}$ at $R_F = 8, R_P = 41$ under ePrint 2026/150 ($+1$ round across all four published models).
  - Concrete vs. ideal-permutation separation for $M_C = M_E$ ($31.25\times$ / $R_P = 42$ at $R_F = 8$; $625\times$ / 5 skipped rounds at $R_F = 6$) and Riemann–Hurwitz genus-6 tightness proof (covering both weight-2 and weight-1 branches for 1-variable rational pullback skips).
  - Adds **8 concrete verified 255-bit BLS12-381 witness entries (13 distinct inputs)**, including all 3 distinct inputs of a full-$R_F = 8, R_P = 0$ 3-way multicollision ($\deg = 15{,}624$) and a clean C++17 solver with recursive Cantor–Zassenhaus root-splitting.

## Release v2.1.0 / ePrint v3 Highlights (Preserved Intact)

- **Zero-DoF Exact Final-Round Erasure Across All Widths $t = 4k \ge 8$ and $t = 2$:** Theorem 1A ($t \in \{2, 8\}$) and Theorem 1B (all $t = 4k \ge 8$).
- **Poseidon2-64 ($t = 8, \alpha = 7$, Goldilocks):** At $R_F = 8$, 256-bit collisions reach $R_P = 1$ ($2^{125.9}$) / $R_P = 2$ ($2^{127.5}$); arbitrary-target $C_{\mathrm{FF}}$ preimages reach $R_P = 14$ ($2^{252.2}$) / $R_P = 16$ ($2^{252.7}$).
- **Poseidon2-31 ($t = 16$ KoalaBear/M31 & $t = 24$ KoalaBear):** First $R_F = 8$ 248-bit collision break on KoalaBear-16 ($R_P = 0$); first $R_F = 6$ $\omega = 2.81$ collision break on M31-16 ($R_P = 0$ / $1$); KoalaBear-24 $r_F = 4$ auto-skips $r_P = 2$ ($R_P = 5$ Villard / $R_P = 9$ 4vGB); exact official-RC $s = 4$ ($0/6$) vs. $s = 3$ ($\Theta(p)$) characterization; exact CheapLunch $\alpha^{4\omega}$ ($+4$ partial rounds) Gröbner-basis speedups.
- **25 Concrete Verified Poseidon2-64/31 Collision & Preimage Witness Entries (39 Distinct Inputs)** on 100% unmodified official specs.
- **Generalized $M_4 \otimes P_k$ Countermeasure:** Exact contiguous minimum row-space weights $3$ ($t \in \{8, 12, 16\}$) and $4$ ($t \in \{20, 24\}$), while general strided masks $\{r\cdot k + a, r\cdot k + b\}_{r=0}^3$ retain weight $2$.

## Repository Layout

```text
.
├── .github/workflows/ci.yml                 # Deterministic Ubuntu CI (pytest + all verifiers + 5 C++17 builds)
├── LICENSE                                  # MIT License (paper/ under CC BY 4.0)
├── README.md
├── SHA256SUMS.txt                           # Verified SHA-256 manifest of all release files
├── pyproject.toml                           # Package & pytest configuration (v2.2.0)
├── verify_pqpok_ci.py                       # Standalone zero-assert PQ-PoK / Fiat-Shamir CI verifier (9 witnesses)
├── verify_poseidon2_bls3.py                 # Standalone zero-assert Poseidon2-256 BLS12-381 verifier (8 entries / 13 inputs)
├── poseidon2_erasure/                       # Modular zero-dependency Python verification package
│   ├── linalg.py                            # Exact F_p linear algebra, polynomials, resultants, root-finding
│   ├── specs_64.py                          # Pure HorizenLabs & Plonky3 Poseidon2-64 (t=8, t=12 KAT) + t=2
│   ├── specs_31.py                          # Pure Plonky3 Poseidon2-31 (KB-16, M31-16, KB-24) + KATs
│   ├── attacks.py                           # Theorems 1A/1B/2, t=16 r_F=2 & C_FF pair=(2,3), s=4/s=3 r_F=3, t=24 skips
│   ├── cheaplunch.py                        # V(Q^top)={0} proofs, y_RP leading coeffs, (1,[1]^8) E_0 skip
│   ├── complexity.py                        # Exact 2026/1905 Eq.(1), 2026/306 Lemmas 5.4 & 5.5, and PQ-PoK CI tables
│   └── countermeasure.py                    # Exact M_4 (x) P_k min row-space weights for t=8,12,16,20,24
├── tests/                                   # Full pytest verification suite (25 tests)
├── scripts/
│   ├── verify_witnesses.py                  # Standalone bit-for-bit verifier (16 entries + 4 Plonky3 KATs)
│   └── ingest_witnesses.py                  # Unified bit-for-bit verifier (25 entries / 39 inputs) & LaTeX table generator
├── data/
│   ├── witnesses.json                       # 16 multi-core Poseidon2-64/31 witness entries (25 inputs) + SHA-256 hashes
│   ├── witnesses_v1.json                    # 9 baseline Goldilocks witness entries (14 inputs)
│   ├── duplex_challenger_ci_witnesses.json  # 9 verified Plonky3 DuplexChallenger full 124-bit a_0 == a_1 witnesses
│   └── poseidon2_bls3_witnesses.json        # 8 verified HorizenLabs BLS12-381 witness entries (13 inputs)
├── code/
│   ├── Makefile                             # One-command pytest, all verifiers, C++17 builds, and PDF build
│   ├── solve_poseidon2_31.cpp               # OpenMP C++17 KoalaBear t=16, 24 NTT + PRS + Half-GCD solver
│   ├── solve_poseidon2_64.cpp               # OpenMP C++17 Goldilocks mixed-radix NTT + PRS + Half-GCD solver
│   ├── solve_m31_16.cpp                     # OpenMP C++17 Mersenne31 3-prime CRT NTT + Newton solver
│   ├── solve_rf4_goldilocks.cpp             # Standalone 4-core Goldilocks RF=4, RP in {0,1} solver
│   ├── solve_poseidon2_bls3.cpp             # OpenMP C++17 BLS12-381 NTT + Barrett recursive Cantor-Zassenhaus solver
│   ├── rc3_bls12.hpp                        # Official HorizenLabs POSEIDON2_BLS_3_PARAMS RC3 round constants
│   └── verify_all.py                        # CLI wrapper running pytest and all standalone verifiers
└── paper/
    ├── main.tex                             # Unified IACR ePrint v4 LaTeX manuscript
    ├── references.bib                       # BibTeX bibliography
    ├── tables/witness_table.tex             # Auto-generated 25-row Poseidon2-64/31 LaTeX witness table
    └── main.pdf                             # Compiled v4 manuscript (28 pages, 0 warnings, 0 overfull hboxes)
```

## Reproducing All Verifications

```bash
# Run the complete deterministic verification suite (25 pytest checks + all 42 witness entries)
pytest -v

# Run all standalone zero-dependency verifiers directly (with -O to confirm zero assert reliance)
python3 scripts/verify_witnesses.py data/witnesses.json
python3 scripts/ingest_witnesses.py --check-only
python3 -O verify_pqpok_ci.py
python3 -O verify_poseidon2_bls3.py

# Verify file integrity against SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt

# Compile all five C++17 OpenMP solvers
cd code && make build-cpp

# Compile the unified v4 paper
cd code && make paper
```

## Citation

If you use this paper or verification suite in your work, please cite IACR Cryptology ePrint Archive, Paper 2026/3510 ([https://eprint.iacr.org/2026/3510](https://eprint.iacr.org/2026/3510), short URL [https://ia.cr/2026/3510](https://ia.cr/2026/3510)):

```bibtex
@misc{cryptoeprint:2026/3510,
      author = {Chucheng Xiang},
      title = {Two-Sided Full-Round Erasure on Poseidon2: Collision, Preimage, Gr{\"o}bner-Basis, and Fiat--Shamir Correlation Intractability Attacks on Poseidon2-256, Poseidon2-64, and Poseidon2-31},
      howpublished = {Cryptology {ePrint} Archive, Paper 2026/3510},
      year = {2026},
      url = {https://eprint.iacr.org/2026/3510}
}
```

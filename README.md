# Two-Sided Full-Round Erasure on Narrow-Width Poseidon2

**Author:** Chucheng Xiang (`xcc2020@mail.ustc.edu.cn`, ORCID: [0009-0000-3310-5528](https://orcid.org/0009-0000-3310-5528))

Standalone manuscript and pure-specification verification suite for:

> *Two-Sided Full-Round Erasure on Narrow-Width Poseidon2: Improved Algebraic Collision and Preimage Attacks on Poseidon2-64 ($t = 8$) and $t = 2$*

## Highlights

- **Zero-DoF Exact Final-Round Erasure (Theorem 1):** For narrow-width Poseidon2 ($t = 8$ with $M_E = P_2 \otimes M_4$, and $t = 2$ with $M_E = P_2$) over any prime field $\mathbb{F}_p$ with $\gcd(\alpha, p - 1) = 1$, every homogeneous output equation $(M_4^{-1} y_{\mathrm{top}})_i = 0$ (or $(M_4^{-1} y_{\mathrm{bot}})_i = 0$) factors with exact algebraic equivalence into the affine relation $u_{\mathrm{bot}}[i] = (-2)^{1/\alpha} u_{\mathrm{top}}[i]$ before the final S-box layer $E_{R_F - 1}$, spending zero degrees of freedom. This holds uniformly for both pure HorizenLabs (`HLMDSMat4`) and pure Plonky3 (`MDSMat4`), immediately saving one full round on standard CICO-4 ($t = 8$) and $t = 2$ Poseidon2.
- **Simultaneous Front+Back Full-Round Erasure (Theorem 2):** Combining backward erasure with a forward block-circulant skip of $E_0$ leaves $R_F - 2$ active full rounds. For official feed-forward compression $C_{\mathrm{FF}}(x) = \mathrm{Tr}_4(P(x) + x)$, $\det(3 M_4^2[0{:}2, 2{:}4]) = 54$ (HorizenLabs) and $504$ (Plonky3), with $0/36$ singular $2\times 2$ submatrices on both, enabling arbitrary-target preimage attacks across all $h \in \mathbb{F}_p^4$. Arbitrary-target back-erasure fails without feed-forward (Plonky3 `TruncatedPermutation`), while 256-bit collisions and $0$-preimages succeed across feed-forward compression, `TruncatedPermutation`, and 2-block sponges (using a $2^{77.6}$ Perm-1 Villard precomputation).
- **Updated SOTA Bounds on Poseidon2-64 ($t = 8, \alpha = 7, R_F = 8$) under ePrint 2026/1905 Eq. (1):**
  - **256-bit collision ($< 2^{128}$):** $+2$ partial rounds ($R_P = 1$ at $2^{125.9}$ for $\omega = 2.81$; $R_P = 2$ at $2^{127.5}$ for $\omega = 2.0$; at $R_F = 6$, $R_P = 4$ / $5$).
  - **256-bit arbitrary-target preimage ($< 2^{256}$, feed-forward compression):** $+1$ partial round ($\approx 204\times$ faster at $\omega = 2.81$, reaching $R_P = 14$ at $2^{252.2}$; $R_P = 16$ at $2^{252.7}$ for $\omega = 2.0$).
- **Pure-Specification Goldilocks Demonstrations (100% Unmodified Official Grain LFSR Round Constants):**
  - Bit-for-bit agreement with official Plonky3 ($t = 8$) and HorizenLabs ($t = 12$) KAT vectors.
  - Verified 5-round ($R_F = 2, R_P = 3$) 256-bit collisions on both pure HorizenLabs and pure Plonky3 ($\deg = 343$, $\approx 4.1\,\mathrm{s}$ in Python), plus a 4-round ($R_F = 2, R_P = 2$) 3-way 256-bit multicollision on pure HorizenLabs ($73\,\mathrm{ms}$).
  - Verified 4-round ($R_F = 4, R_P = 0$, $\deg(\mathrm{Res}_X) = 2{,}401$, $\le 1.6\,\mathrm{s}$) and 5-round ($R_F = 4, R_P = 1$, $\deg(\mathrm{Res}_X) = 16{,}807$, $24$--$73\,\mathrm{s}$) arbitrary-target bivariate resultant solves directly over 64-bit Goldilocks on both pure specifications in C++17.
- **Countermeasure Audit (Theorem 4 & Proposition 3):** $M_4 \otimes P_2$ raises the minimum row-space Hamming weight of contiguous $\mathrm{Tr}_4$ to $3$ (blocking 2-term linear factorization) while leaving strided truncation $(y_0, y_2, y_4, y_6)$ identically vulnerable.

## Repository Layout

```text
.
├── LICENSE
├── README.md
├── .github/workflows/verify.yml   # Continuous verification of Python + C++17 suites
├── code/
│   ├── Makefile                   # One-command build & verification targets
│   ├── poseidon2_specs.py         # Pure HorizenLabs, Plonky3, and t = 2 reference implementations + official KATs
│   ├── verify_all.py              # Standalone verification of Theorems 1-4, SOTA tables, and RF = 2 practical attacks
│   ├── solve_rf4_goldilocks.cpp   # OpenMP C++17 NTT bivariate resultant solver for RF = 4, RP in {0, 1}
│   └── verify_output.txt          # Saved end-to-end execution transcript
└── paper/
    ├── main.tex                   # IACR ePrint LaTeX manuscript
    ├── references.bib             # BibTeX bibliography
    ├── main.bbl                   # Pre-generated bibliography for single-pass LaTeX builds
    └── main.pdf                   # Compiled 16-page manuscript
```

## Reproducing All Verifications

### Requirements

- Python 3.8+ (standard library only; no external packages required)
- `g++` (C++17 with OpenMP support, e.g., GCC 9+)
- TeX Live (`pdflatex`, `bibtex`, `tikz`, `lmodern`) to recompile the paper

### Run the Complete Verification Suite

```bash
cd code
make all
```

To run individual stages:

```bash
# Python verification (official KATs, Theorems 1-4, 2026/1905 Table 2 & 3 reproduction,
# SOTA tables, RF=2 RP=1..3 collisions/preimages, cross-check of C++ RF=4 witnesses)
python3 verify_all.py

# C++17 high-round arbitrary-target Goldilocks solver (RF=4, RP=0 and RF=4, RP=1)
g++ -O3 -std=c++17 -fopenmp solve_rf4_goldilocks.cpp -o /tmp/solve_rf4_goldilocks
/tmp/solve_rf4_goldilocks
```

To regenerate `code/verify_output.txt` end-to-end:

```bash
cd code
make verify-log
```

## Compiling the Paper

```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The resulting `paper/main.pdf` builds cleanly with zero undefined references or citations.

## License

- Source code (`code/`): [MIT License](LICENSE).
- Manuscript (`paper/`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Contact: [xcc2020@mail.ustc.edu.cn](mailto:xcc2020@mail.ustc.edu.cn).

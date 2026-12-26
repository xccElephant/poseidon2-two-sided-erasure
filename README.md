# Two-Sided Full-Round Erasure on Poseidon2

**Author:** Chucheng Xiang (`xcc2020@mail.ustc.edu.cn`, ORCID: [0009-0000-3310-5528](https://orcid.org/0009-0000-3310-5528))  
**ePrint:** IACR Cryptology ePrint Archive, Paper 2026/3510 — [https://eprint.iacr.org/2026/3510](https://eprint.iacr.org/2026/3510) (short URL: [https://ia.cr/2026/3510](https://ia.cr/2026/3510), `v3` / release `v2.1.0`)

Standalone manuscript (`v3`) and pure-specification verification suite (`v2.1.0`) for:

> *Two-Sided Full-Round Erasure on Poseidon2: Improved Algebraic Collision, Preimage, and Gröbner-Basis Attacks on Poseidon2-64 ($t = 8$) and Poseidon2-31 ($t = 16, 24$)*

## Release v2.1.0 / ePrint v3 Revision Notes

- Scopes Proposition 3 (`check_t16_rf3_all6_pairs`) strictly to the full 4-lane ($s = 4$) $r_F = 3$ skip on unconstrained $t = 16$ inputs ($\mathrm{IN} = 0, \nu = 16$; Lemma 3.2 Case 2 $s = 0$ at $R_F = 8$ and Case 3 at $R_F = 6$), correcting the $\alpha = 5$ per-lane solvability probability to exact $3/8$ (4-lane $81/4096 \approx 1.98\%$).
- Adds constructive partial 3-lane ($s = 3$) $r_F = 3$ sampling (`sample_t16_rf3_s3_skip` and `trace_t16_rf3_s3_degrees` in `poseidon2_erasure/attacks.py`) verifying $\Theta(p)$ official-Plonky3-constant solutions ($\sim 1.5\times 10^8$ on KoalaBear-16, $\sim 6.4\times 10^7$ on Mersenne31-16) and exact Lemma 3.2 Case 2 ($s = 3$) $I_0..I_3$ degrees $[2, 6, 18, 54]$ and $[4, 20, 100, 500]$.
- Refines the ePrint 2026/306 Lemma 5.5 comparison column in Tables 1 and 5 (`poseidon2_erasure/complexity.py`) to report official-RC $C_{\mathrm{noFF}}$ $s = 3$ (`1 / 6` on KoalaBear-16 $R_F = 6$, `-1 / 0` on Mersenne31-16 $R_F = 6$), 2-permutation sponge (`-1 / 3`, `-1 / -1`), and generic-RC $s = 4$ (`3 / 9`, `-1 / 3`). All core theorems, our own attack complexities, SOTA leads, and all 25 concrete witnesses remain unchanged.

## Highlights

- **Zero-DoF Exact Final-Round Erasure Across All Widths $t = 4k \ge 8$ and $t = 2$:**
  - *Theorem 1A ($t \in \{2, 8\}$):* For $M_E = P_2 \otimes M_4$ (and $P_2$ on $t = 2$), $(M_4^{-1} y_{\mathrm{top}})_i = 0 \iff u_{\mathrm{bot}}[i] = (-2)^{1/\alpha} u_{\mathrm{top}}[i]$, erasing $E_{R_F - 1}$ with zero degrees of freedom spent.
  - *Theorem 1B (ALL $t = 4k \ge 8$):* Subtracting any two output 4-blocks cancels the shared block sum identically: $y^{(a)} - y^{(b)} = M_4(u^{(a)\circ\alpha} - u^{(b)\circ\alpha})$, so $(M_4^{-1}(y^{(a)} - y^{(b)}))_i = 0 \iff u^{(a)}[i] = u^{(b)}[i]$ with zero degrees of freedom spent, directly targeting 8-element (248-bit) outputs of Plonky3 `TruncatedPermutation`, `PaddingFreeSponge`, and $C_{\mathrm{FF}}$ on **Poseidon2-31** ($t = 16$ KoalaBear/M31 and $t = 24$ KoalaBear).
- **Updated SOTA Bounds (Calibrated to ePrint 2026/1905 Eq. (1) and ePrint 2026/306 Lemmas 5.4 and 5.5):**
  - **Poseidon2-64 ($t = 8, \alpha = 7$, Goldilocks):** At $R_F = 8$, 256-bit collisions gain $+2$ partial rounds ($R_P = 1$ at $2^{125.9}$ for $\omega = 2.81$; $R_P = 2$ at $2^{127.5}$ for $\omega = 2.0$) across $C_{\mathrm{FF}}$, `TruncatedPermutation`, and 2-block sponges (via $2^{77.6}$ Perm-1 Villard precomputation); arbitrary-target $C_{\mathrm{FF}}$ preimages reach $R_P = 14$ ($2^{252.2}$) / $R_P = 16$ ($2^{252.7}$, $\approx 204\times$ speedup).
  - **Poseidon2-31 ($t = 16$ KoalaBear/M31 & $t = 24$ KoalaBear):** First $R_F = 8$ 248-bit collision break on KoalaBear-16 ($R_P = 0$, $2^{123.92}$ / $2^{122.78}$); first $R_F = 6$ $\omega = 2.81$ collision break on M31-16 ($R_P = 0$ at $2^{120.95}$; $R_P = 1$ at $2^{123.95}$ for $\omega = 2.0$); on KoalaBear-24 ($R_F = 8$), $r_F = 4$ auto-skips $r_P = 2$ (with $E_3$ setup $D_{\mathrm{setup}} \le 3^{12}$, all setup costs $< 2^{124}$), reaching $R_P = 5$ (Villard, $\omega = 2.81$) and $R_P = 9$ (4vGB, $\omega = 2.0$, $+4$ rounds over 2026/306 Lemma 5.5).
  - **Full ($s = 4$) vs. Partial ($s = 3$) $r_F = 3$ Skipping on Official Plonky3 $t = 16$ Constants:** At $\mathrm{IN} = 0, \nu = 16$, the full 4-lane ($s = 4$) $r_F = 3$ skip has $0/6$ solutions over $\mathbb{F}_p$ on unmodified official Plonky3 `KoalaBear<16>` and `Mersenne31<16>` constants, whereas relaxing $E_2$ to $s = 3$ lanes yields $\Theta(p)$ official-RC solutions for Lemma 3.2 Case 2's $((3, 5), [\alpha]^3 + [(\alpha - 1)\alpha^2])$ skip (Lemma 5.5 `1 / 6` on KB-16 and `-1 / 0` on M31-16 at $R_F = 6$ in $C_{\mathrm{noFF}}$; `-1 / 3` and `-1 / -1` in 2-permutation sponge mode). Our closed-form $r_F = 2$ skip guarantees $p^4$ solutions for every constant vector, supports $C_{\mathrm{FF}}$ collisions via `pair = (2, 3)`, and composed with Theorem 1B outperforms official-RC Lemma 5.5 on every row.
- **Explicit CheapLunch Gröbner-Basis Regularity & $\alpha^{4\omega}$ Speedups:** Proves $V(Q^{\mathrm{top}}) = \{0\}$ over $\overline{\mathbb{F}}_p$ (including exhaustive verification of all $1{,}296$ root-of-unity branches over $\mathbb{F}_{p^2}$ for KoalaBear-16 CICO-8), yielding exact $+4$ partial-round speedups on CICO-4 ($2^{31.6}\times$), KoalaBear CICO-8 / $C_{\mathrm{noFF}}$ $0$-preimage ($2^{17.8}\times$), and M31 ($2^{26.1}\times$).
- **25 Concrete Verified Witness Entries (39 Distinct Witness Inputs) on 100% Unmodified Official Specs** (all verified bit-for-bit in pure Python; multi-threaded C++17 runs executed CPU-only on a dual-socket AMD EPYC 9K84 server, $192$--$240$ threads):
  - **Poseidon2-31 KoalaBear `t=16` (Plonky3):** Full `RF=8, RP=0` (`1.79s`), `RF=6, RP=4` (`5.70s`), and **full `RF=8, RP=2`** (10 rounds, $\deg_X = 1{,}944, \deg(\mathrm{Res}) = 472{,}176$, `28.76s`, 2 simultaneous $C_{\mathrm{noFF}} + C_{\mathrm{FF}}$ witnesses).
  - **Poseidon2-31 KoalaBear `t=24` (Plonky3):** Full `RF=8, RP=0` (`0.15s`) and **full `RF=8, RP=2`** (10 rounds, $\deg(\mathrm{Res}) = 39{,}312$, `5.78s`).
  - **Poseidon2-31 Mersenne31 `t=16` (Plonky3):** `RF=4, RP=2` (`0.02s`) and **`RF=6, RP=0`** (6 full rounds, $\deg(\mathrm{Res}) = 12{,}544$, `4.24s`, 2 simultaneous $C_{\mathrm{noFF}} + C_{\mathrm{FF}}$ witnesses).
  - **Poseidon2-64 Goldilocks `t=8` (HorizenLabs & Plonky3):** 6-round **`RF=2, RP=4`** (pure HL) true full 256-bit $C_{\mathrm{FF}}(x_1) = C_{\mathrm{FF}}(x_2) = h^*$ & $C_{\mathrm{noFF}} = 0^4$ collision (`0.53s`), 7-/8-round (`RF=2, RP=5, 6`) **128-bit projected** $C_{\mathrm{FF}} + C_{\mathrm{noFF}}$ collisions via the 2D nullspace (`0.06–1.79s`, HL & P3), 6-round (`RF=4, RP=2`, `47.6s`/`88.3s`) arbitrary-target solves (HL & P3), and **flagship 6-full-round `RF=6, RP=0`** arbitrary-target solve on pure HorizenLabs ($\deg(\mathrm{Res}) = 7^8 = 5{,}764{,}801$, `29.3 min` on 240 threads, 2 distinct witnesses; pure Plonky3 confirmed exact $(2{,}401, 5{,}764{,}801)$ across 3 trials with 0 roots in $\mathbb{F}_p$).
- **Generalized $M_4 \otimes P_k$ Countermeasure:** Exact minimum row-space Hamming weights of contiguous truncation are $3$ ($t \in \{8, 12, 16\}$) and $4$ ($t \in \{20, 24\}$), while general strided indices $\{r\cdot k + a, r\cdot k + b\}_{r=0}^3$ (e.g., `(0, 6, 12, 18, 1, 7, 13, 19)` on $t = 24$) retain weight $2$.

## Repository Layout

```text
.
├── .github/workflows/ci.yml       # Deterministic Ubuntu CI (pytest + witness verifiers + C++17 build)
├── LICENSE                        # MIT License (paper/ under CC BY 4.0)
├── README.md
├── pyproject.toml                 # Package & pytest configuration (v2.1.0)
├── poseidon2_erasure/             # Modular zero-dependency Python verification package
│   ├── linalg.py                  # Exact F_p linear algebra, polynomials, resultants, root-finding
│   ├── specs_64.py                # Pure HorizenLabs & Plonky3 Poseidon2-64 (t=8, t=12 KAT) + t=2
│   ├── specs_31.py                # Pure Plonky3 Poseidon2-31 (KB-16, M31-16, KB-24) + KATs
│   ├── attacks.py                 # Theorem 1A/1B/2, t=16 r_F=2 & C_FF pair=(2,3), s=4 & s=3 r_F=3, t=24 skips
│   ├── cheaplunch.py              # V(Q^top)={0} proofs, y_RP leading coeffs, (1,[1]^8) E_0 skip
│   ├── complexity.py              # Exact 2026/1905 Eq.(1), 2026/306 Lemmas 5.4 & 5.5, and SOTA tables
│   └── countermeasure.py          # Exact M_4 (x) P_k min row-space weights for t=8,12,16,20,24
├── tests/                         # Full pytest verification suite (22 tests)
├── scripts/
│   ├── verify_witnesses.py        # Standalone zero-dependency bit-for-bit verifier (16 entries + 4 KATs)
│   └── ingest_witnesses.py        # Unified bit-for-bit verifier (25 entries / 39 inputs) & LaTeX table generator
├── data/
│   ├── witnesses.json             # 16 multi-core CPU witness entries (25 distinct inputs) + SHA-256 hashes
│   └── witnesses_v1.json          # 9 baseline Goldilocks witness entries (14 distinct inputs)
├── code/
│   ├── Makefile                   # One-command pytest, witness verification, C++17 builds, and PDF build
│   ├── solve_poseidon2_31.cpp     # OpenMP C++17 KoalaBear t=16, 24 NTT + PRS + Half-GCD solver
│   ├── solve_poseidon2_64.cpp     # OpenMP C++17 Goldilocks mixed-radix NTT + PRS + Half-GCD solver
│   ├── solve_m31_16.cpp           # OpenMP C++17 Mersenne31 3-prime CRT NTT + Newton solver
│   ├── solve_rf4_goldilocks.cpp   # Standalone 4-core Goldilocks RF=4, RP in {0,1} solver
│   └── verify_all.py              # CLI wrapper running pytest and both witness verifiers
└── paper/
    ├── main.tex                   # Unified IACR ePrint v3 LaTeX manuscript
    ├── references.bib             # BibTeX bibliography
    ├── tables/witness_table.tex   # Auto-generated 25-row LaTeX witness table
    └── main.pdf                   # Compiled manuscript
```

## Reproducing All Verifications

```bash
# Run the complete deterministic verification suite (22 pytest checks + all 25 witness entries)
pytest -v

# Run the standalone zero-dependency verifier on the 16 multi-core CPU witness entries + 4 official KATs
python3 scripts/verify_witnesses.py data/witnesses.json

# Verify all 25 witness entries (39 distinct inputs) and regenerate paper/tables/witness_table.tex
python3 scripts/ingest_witnesses.py

# Compile all four C++17 OpenMP solvers (without re-running multi-minute searches)
cd code && make build-cpp

# Compile the unified v3 paper
cd code && make paper
```

## Citation

If you use this paper or verification suite in your work, please cite IACR Cryptology ePrint Archive, Paper 2026/3510 ([https://eprint.iacr.org/2026/3510](https://eprint.iacr.org/2026/3510), short URL [https://ia.cr/2026/3510](https://ia.cr/2026/3510)):

```bibtex
@misc{cryptoeprint:2026/3510,
      author = {Chucheng Xiang},
      title = {Two-Sided Full-Round Erasure on Poseidon2: Improved Algebraic Collision, Preimage, and Gröbner-Basis Attacks on Poseidon2-64 ($t = 8$) and Poseidon2-31 ($t = 16, 24$)},
      howpublished = {Cryptology {ePrint} Archive, Paper 2026/3510},
      year = {2026},
      url = {https://eprint.iacr.org/2026/3510}
}
```

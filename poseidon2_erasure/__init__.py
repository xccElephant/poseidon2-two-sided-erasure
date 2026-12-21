"""
Pure-specification verification package for:
  "Two-Sided Full-Round Erasure on Poseidon2: Improved Algebraic Collision,
   Preimage, and Groebner-Basis Attacks on Poseidon2-64 (t = 8) and
   Poseidon2-31 (t = 16, 24)"

Author: Chucheng Xiang <xcc2020@mail.ustc.edu.cn> (ORCID: 0009-0000-3310-5528)
"""

from . import attacks, cheaplunch, complexity, countermeasure, linalg, specs_31, specs_64

__all__ = [
    "attacks",
    "cheaplunch",
    "complexity",
    "countermeasure",
    "linalg",
    "specs_31",
    "specs_64",
]

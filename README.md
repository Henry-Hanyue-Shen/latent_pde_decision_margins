# How training through an Allen–Cahn-type latent PDE reshapes an encoder's decision margins

Hanyue Shen. *How training through an Allen–Cahn-type latent PDE reshapes an encoder's decision margins*. Letter, 2026.

- [`paper/`](paper/) — the Letter ([`Shen_PRE_letter.pdf`](paper/Shen_PRE_letter.pdf)) and its Supplemental Material with the complete proofs ([`Shen_PRE_letter_SM.pdf`](paper/Shen_PRE_letter_SM.pdf)).
- [`numerics/`](numerics/) — Rust programs that reproduce the theoretical checks of the Letter.

The code in `numerics/` is released under the MIT License ([`LICENSE`](LICENSE)). The PDFs in `paper/` are the author's submitted manuscript and Supplemental Material. They are not covered by the MIT License, and all rights are reserved by the author.

## Quick start

```sh
cd numerics
cargo test --release
cargo run --release --bin pre_check
```

The crate uses the Rust standard library only. `pre_check` runs 11 checks and prints one PASS or FAIL line for each.

| Check | Letter |
|---|---|
| Clipped Euler map, pooled loss and deployment rule against the Python implementation | Eq. (1) |
| Hand-written discrete adjoint against PyTorch autograd and finite differences | Direct latent velocity |
| Two-field binary reduction, sum deficit and its bounds | Observation 2(a), Fig. 1(a,b) |
| Restricted sign laws on class-tied and winner-separated fields | Proposition 1 |
| Contraction at fixed mean that changes the rounded decision | Example 3, Fig. 2(b,c) |
| Latent, weight and activation quantizers | Rounding setting |
| Site and plurality certificates and the exact radius, exhaustively for three classes | Observation 4 |
| Curvature changes and the variance identity | Fig. 1(c), Observation 2(b), Fig. 2(a) |
| Latent-only flip law and its counterexample, by Monte Carlo | Theorem 5 |
| First-order flip law and its counterexample, by Monte Carlo | Theorem 6 |
| Flip-law estimators and bits saved | Corollary 7 |

The command `cargo run --release --bin fliplaw -- data.csv --bits 8` reads per-site margins `m` and shifts `D` and prints the near-tie density, the conditional mean shift at near ties and the two flip-law predictions. With `--identity identity.csv` it also prints the bits saved against an identity-trained encoder measured at the same rounding step. The test fixtures in `numerics/tests/data/` were generated from the author's Python implementation of the training map and quantizers, which is available upon request. See [`numerics/README.md`](numerics/README.md) for the modules and conventions.

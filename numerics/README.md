# latent_pde

CPU, float64 Rust code for the theory computations in the PRE Letter and its
Supplemental Material dated 2026-12-17. Edition 2021, standard library only,
no external dependencies, no `unsafe`, no network, and no GPU access. The
PyTorch encoder/training pipeline is outside this crate's scope.

## Run

From the repository root, with cargo 1.94.1 or later:

```sh
cd numerics
export CARGO_TARGET_DIR="$PWD/target"
cargo test --release
cargo run --release --bin pre_check
cargo clippy --all-targets -- -D warnings
```

`.cargo/config.toml` also sets the build directory and `CARGO_TARGET_DIR` inside
the crate. When using `--manifest-path` from another directory, set the environment
variable explicitly as above. No dependencies are downloaded. `pre_check` prints
one PASS/FAIL line for each of 11 checks and exits nonzero on any failure. It embeds
the fixtures, so the executable can be run from any working directory. The saved
outputs are `TEST_LOG.txt`, `PRE_CHECK.txt`, and `CLIPPY_LOG.txt`.

## Modules and interface

| Module | Implements |
|---|---|
| `grid` | `Grid::new(R,C)`, default 7 x 7; `L_D=4I-W`, `d_partial=L_D 1`, including one-row/one-column grids. Letter Eq. (1), Observation 2(a). |
| `map` | Distances to standard-basis prototypes, stable softmax, cubic reaction, clipped Euler steps, `phi`, trajectories, pooled loss, deployment labels/plurality. Eq. (1). |
| `grad` | Exact local `DF`, hand-written discrete adjoint, direct latent and margin velocities, explicit class-tied `c_p`, and the domain check for Proposition 1(c) (SM Sec. S1). Proposition 1. |
| `binary` | `(s,u)` reduction with class-coordinate clips, `(v,F_s,F_u)`, deficit recurrence, scalar reaction derivatives, positive fixed point `u_star`. SM Eq. (S1), Observation 2(a). |
| `quant` | `qlat`, per-output-channel `qw`, per-tensor unsigned `qa`, and latent spacing `delta`. Matches `waq_eval.py`. |
| `cert` | Strict site and plurality tests, tie-aware exact radius, and exact transfer iff. Observation 4 and its SM proof. |
| `fliplaw` | Near-tie density/conditional-shift estimates, histogram integral, observed/crossing fractions, and bits saved. Theorems 5, 6 and Corollary 7. |
| `example3` | Gradient-ranked direction, sigmoid encoder, ordinary parameter velocity, scaled-time RK4 path, and ideal two-bit vote count. Example 3, Figure 2(b,c), SM Lemma S1. |
| `curvature` | Analytic directional second derivatives through distances, softmax, cubic reaction and clips; conservative reference and Gauss-Legendre quadrature. Variance identity of Observation 2(b), Figures 1(c) and 2(a). |
| `rng` | Deterministic SplitMix64, with a tested reference output. |
| `csv` | CSV reader supporting quoted fields, escaped quotes and quoted newlines. |
| `checks` | Reusable audits shared by the test suite and `pre_check`. |

Fields are flat site-major arrays: `z[p*L+j]`, with row-major sites. All class
indices in the API are **zero based**; the paper's classes 1 and 2 are API indices
0 and 1. All floating-point calculations use `f64`. Counts and indices use integer
types. API misuse (invalid dimensions/parameters) raises an assertion; the CLI
reports invalid input with exit status 2.

```rust
use latent_pde::{grid::Grid, map::Model, grad};

let model = Model::new(Grid::new(3, 4), 3, 5, 7.3, 0.05, 0.1);
let z0 = vec![0.2; 12 * 5];
let endpoint = model.phi(&z0, 4);
let loss = model.pooled_loss(&endpoint, 0);
let gradient = grad::gradient(&model, &z0, 4, 0);
let deployed_class = model.vote(&z0);
assert!(loss.is_finite() && gradient.len() == z0.len());
assert_eq!(deployed_class, 0);
```

## Python conventions and numerical choices

* **Initial clip and T=0.** Python clips to `[-2,2]` before the loop, including at
  depth zero. The Letter calls T=0 identity training because its encoder field is
  already in `[-1,1]`. For out-of-domain API inputs, T=0 is the initial clip.
* **Diffusion sign.** Python's `lap`/convolution computes `W-4I`; the crate stores
  the positive operator `L_D=4I-W` and uses `-nu L_D`. This is the same update.
* **Reaction arithmetic.** The source evaluates `d*(1-d*d)`. The implementation
  preserves this evaluation order rather than using `d-d.powi(3)`. Distances are
  evaluated directly in Rust; PyTorch may choose a matrix-multiplication `cdist`
  backend. Agreement is numerical within the requested tolerance, not a promise
  of bitwise identity for the map across math libraries.
* **Loss scale.** The attraction uses `tau`; the pooled loss uses unit-scale
  negative Euclidean distances, exactly as Python cross entropy does. It is not
  squared-distance loss. Stable softmax/log-sum-exp are used.
* **Clipping derivatives.** PyTorch clamp uses derivative one at an exact
  endpoint, zero strictly outside. The adjoint follows this convention for all
  three clips. `_pre_common.py` uses strict-interior masks for its smooth jets
  and rejects kink inputs; these agree off the kinks. At zero prototype distance
  the first derivative uses PyTorch's zero norm subgradient. Second derivatives
  require nonzero distances and reject clip kinks.
* **Binary coordinates.** The usual binary API has `u=z1-z2`. Example 3 follows
  the figure's simultaneous label swap: true class 2 and `u=z2-z1`. Clips always
  apply to the original two coordinates, never independently to `s` and `u`.
  The linear deficit recurrence is documented for inactive step clips.
* **Quantizers.** Half-integers round to even in the *integer level index*.
  `qlat` keeps Python's exact order `(clip(x)+1)/2*m`, round, `/m*2-1`.
  `qw` floors the *step*, after division by its maximum integer level, at
  `1e-12`. `qa` has no step floor: range zero produces NaN, as Python does.
  Latent/activation bits 1..32 and weight bits 2..32 are supported. The supplied
  Python arrays agree exactly, including representable ties and clipped inputs.
* **Certificates.** The error bound assumes the original and shifted latent
  fields are in `[-1,1]`, as in the paper. An arbitrary out-of-range input can be
  clipped by `qlat`, but the same margin certificate need not apply to it.
  All sufficient inequalities are strict; both site and image ties use the
  lowest class index. The radius takes the existing plurality winner.
* **Example 3.** Gradient ties are resolved by ascending site index. The analytic
  depth-one formula makes symmetry-related ties exact; it agrees with the
  published direction. The parameter path uses ordinary parameter descent,
  with the fixed figure scaling `t_hat=epsilon*A0*t_opt`, RK4 step 0.05 and
  horizon 20. A half-step path is also checked. At the exact ideal threshold
  `u=1/3`, half-to-even selects the same level for both coordinates and class 1
  wins; all compared path samples are away from this threshold.
* **Bit saving notation.** `quant::delta(b)` is the spacing `Delta_b`.
  `fliplaw::bits_saved(C_I,C_P)` is `Delta b=log2(C_I/C_P)`; it is a different
  quantity. The latter is +infinity at `C_P=0`, and requires `C_I>0`.
* **Precision and noise.** The training references can use float32/AMP and
  stochastic latent noise. This crate and its generated comparisons use the
  deterministic map in float64, with noise disabled, as requested. The figure
  setting is beta=2, tau=2*sqrt(2), eta=0.05, nu=0.1; tau=10 is not substituted
  into those figures. Neumann diffusion is used only for the conservative
  curvature reference.

## fliplaw CSV CLI

```sh
cargo run --release --bin fliplaw -- tests/data/fliplaw_example.csv --bits 2
cargo run --release --bin fliplaw -- pde.csv --bits 8 --identity identity.csv
```

Required columns are `m,D`; optional columns are `changed,runner_lower`.
`m` is the nonnegative float margin and `D=delta_runner-delta_winner` is the
signed change measured on the unrounded shifted field. Boolean columns accept
`0/1` or `true/false`. Header order is arbitrary; additional columns are ignored.
Empty data, malformed rows, negative margins and nonfinite numbers are rejected.

The near-tie cutoff is inclusive, `m<=0.02`. Outputs are `F_m(0.02)`,
`rho_zero=F_m(0.02)/0.02`, the conditional mean of `max(D,0)`, their product,
`q`, the latent prediction, optional measured changed fraction, and the fraction
with `D>m`. The latter is only the winner/runner crossing count, not a substitute
for measured changes involving third classes.

The histogram has bins `[j*0.001,(j+1)*0.001)`, normalized by **all** samples.
The triangular kernel is integrated exactly over each constant-density bin,
including a partial bin at `Delta_b`. `q` is measured among near ties whose
runner-up index is lower. Without `runner_lower`, `q` and the latent prediction
are reported as `unavailable`; no value such as 1/2 is silently assumed. With no
near ties the conditional mean is unavailable and the first-order estimate is
zero. `changed` refers to whichever experiment the input rows describe; supply
appropriately measured data when evaluating either theorem.

`--identity` computes a bit saving from the two first-order estimates. Both files
must use the same perturbation scale. This implements the coefficient ratio in
Corollary 7, not interpolation of empirical bit-width sweeps. With the example
CSV, rho=37.5, conditional mean=1/300, first-order prediction=0.125,
q=2/3, latent prediction=0.648416666667, and measured changed fraction=0.25.

## Reproducibility and reference data

Run the fixture generator only when regeneration is wanted:

```sh
python -B tests/data/generate.py
```

It uses CPU NumPy/PyTorch (verified here: NumPy 1.26.4, PyTorch 2.12.1+cu130;
no CUDA operations). It extracts named function ASTs from `grid_cap.py`,
`ref_train_flow_noise.py`, and `waq_eval.py`, without importing or running their
training/data-loading entry points. `_ac_step` and all three quantizer functions
are executed unchanged. On 7 x 7 fields it also cross-checks the training script's
`ac_flow`. PyTorch autograd supplies the gradient references. The other fixtures
are selected columns copied from the two supplied figure CSVs. The complete
figure scripts depend on external helpers absent from this distribution; no
replacement of those helpers is needed to use the published reference values.

`provenance.json` records versions, seed, CPU device and SHA-256 hashes of the
supplied Python, TeX, and figure CSV sources. The fixture directory is about
620 KiB, and normal Rust tests need neither Python nor the original paper files.
Neither `../reference/` nor `../paper/` is modified.

| Fixture | Contents |
|---|---|
| `cases.csv`, `fields.csv` | 16 random/structured cases, 1074 coordinates: K=3/L=5/3x4 at T=0,1,4; K=L=2/7x7 at T=50; active initial, force and state clips. Loss, endpoint, gradient, kink distance and clip counts. |
| `quantizers.csv` | 1978 scalar references across random arrays, exact ties, out-of-range inputs, zero/tiny weight channels, multiple bit widths. |
| `physics.csv` | All 49 sites at n=0..50, including contrasts, deficits and lower/upper deficit bounds. |
| `example3.csv`, `example3_direction.csv`, `example3_closed.csv` | All 401 source path points, all 49 direction entries, all 801 half-step closed-form path points. |
| `curvature_modes.csv` | All 49 cosine probes at depths 1 and 50, zero-padded and conservative reference values. |
| `variance.csv`, `variance_direction.csv` | All 61 variance-law points and all 49 entries of the witness direction. |
| `fliplaw_example.csv` | Small CLI/estimator example with known answers. |

## Checks and observed numbers

All 11 release tests pass. `pre_check` runs the same checks, including every
coordinate in every gradient fixture; central finite differences use step
`2e-6` and relative L2 tolerance `1e-6`. Map/loss tolerance is `1e-12`,
autograd tolerance `1e-10`, and figure trajectory tolerance `1e-9`.

| Check | Observed result on this host |
|---|---|
| Map/loss/deployment | Maximum endpoint error `1.110e-16`, loss error `2.220e-16`; both tie rules and exclusion of unused coordinates verified. |
| Adjoint | Maximum autograd error `4.337e-17`; finite-difference relative L2 error `9.935e-9`. All three clips exercised. |
| Binary/deficit | Reduction error `9.992e-16`; all 2499 figure rows within `4.441e-16`; `e^1=eta*nu*d_partial` verified. |
| Proposition 1 | 128 grid/class/temperature/depth cases; explicit tied coefficient error `9.095e-12`, minimum `c_p=9.618e-4`; SM S2 checked at K=4, a-=0.6, b+=0.05, tau=10, nu=0.1; minimum binary margin velocity `3.400e-3`. |
| Example 3 | `g.d=0.001537449582431`; variance `2.604166666667e-7 -> 4.137227095334e-9`; class-2 rounded votes `25 -> 0`, unrounded votes 49 throughout; first changed sample `t_hat=4.80`; maximum CSV error `1.128e-13`. Identity parameter slope `-4.163e-17`. |
| Quantizers | All 1978 references equal exactly; half-to-even, clipping, per-channel floor and zero activation range checked. |
| Certificates/radius | 119 original count vectors and 2891 original-target pairs; exact agreement with enumeration of actual label assignments and transfer iff. Also 8928 certified shifted/rounded sites and 148 certified images, no violation. |
| Curvature/variance | 98 mode values within `2.949e-17`; maximal boundary corrections `0.446219226%` at T=1 and `4.916489864%` at T=50. Variance CSV error `3.331e-16`, identity residual `4.759e-18`; variance-growth witness `dV/dt=7.155175493381e-9` while loss falls by `1.753736123544e-7`. |
| Theorem 5 | 1,000,000 seeded sites: observed `0.184979`, prediction `0.185000` (0.054 standard errors). SM counterexample `0.374553`, consistent with `3/8`, rejecting the invalid `1/4`. |
| Theorem 6 | 2,000,000 seeded sites: fixed density `g(m,x)=12(1-m)x(1-x)` on the unit square has C=1 and exact `f=h-0.3h^2`. At h=0.4,0.2,0.1,0.05,0.025, measured f/h is `0.880150,0.939582,0.970325,0.988850,0.996700`; all within 4 standard errors of the finite-h formula. SM density at eps=0.8,h=0.1 gives `0.053875` against `h(1/2+eps/20)=0.054`, rather than `h/2=0.05`. |
| Estimators/Corollary 7 | Known CSV estimates, fractional last histogram bin, missing optional data, malformed input, quoted CSV, SplitMix64 reference, and `bits_saved(1,1/4)=2` verified. |

At n=50, for corner, edge midpoint and center respectively:

| Quantity | Corner | Edge midpoint | Center |
|---|---:|---:|---:|
| Contrast | 0.660957088883 | 0.740057505715 | 0.820904048053 |
| Sum deficit | 0.154124156758 | 0.081780127679 | 0.000072195149 |

The computed corner bracket is `[0.149652032518, 0.156325895098]`, matching
Figure 1(b), and `u_star=0.957504024077`.

These are numerical checks, not substitutes for the SM's proofs at every finite
depth. The crate implements all items requested in the brief. It does not train
CNNs, reproduce the empirical tables for 300 trained encoders without their
checkpoints/data, or reproduce plot artwork. The curvature audit checks every
plotted cosine-mode value; it does not claim to compare all entries of the
CSV's additional full Hessian audit matrices. The layerwise CNN experiment in
Observation 8 remains part of the existing PyTorch pipeline.

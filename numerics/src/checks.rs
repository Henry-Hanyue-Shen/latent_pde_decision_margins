//! Shared numerical audits used by cargo test and pre_check.
//! Fixtures are embedded, so pre_check works from any current directory.
use crate::{
    binary::{self, BinaryState},
    cert, csv, curvature,
    example3::{self, Example3},
    fliplaw, grad,
    grid::Grid,
    map::Model,
    quant,
    rng::SplitMix64,
};

pub type CheckResult = Result<String, String>;
pub type Check = (&'static str, fn() -> CheckResult);
macro_rules! ensure {($c:expr,$($arg:tt)*)=>{let passed = $c; if !passed {return Err(format!($($arg)*));}};}
fn rows(s: &str) -> Vec<Vec<String>> {
    csv::parse(s).unwrap().into_iter().skip(1).collect()
}
fn f(s: &str) -> f64 {
    s.parse().unwrap()
}
fn n(s: &str) -> usize {
    s.parse().unwrap()
}
fn max_error(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    if a.iter().chain(b).any(|x| !x.is_finite()) {
        return f64::INFINITY;
    }
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}
fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}
fn variance(x: &[f64]) -> f64 {
    let m = mean(x);
    x.iter().map(|x| (x - m).powi(2)).sum::<f64>() / x.len() as f64
}
struct Fixture {
    name: String,
    model: Model,
    depth: usize,
    y: usize,
    loss: f64,
    input: Vec<f64>,
    output: Vec<f64>,
    gradient: Vec<f64>,
}
fn fixtures() -> Vec<Fixture> {
    let field = rows(include_str!("../tests/data/fields.csv"));
    rows(include_str!("../tests/data/cases.csv"))
        .iter()
        .map(|r| {
            let selected: Vec<_> = field.iter().filter(|v| v[0] == r[0]).collect();
            Fixture {
                name: r[0].clone(),
                model: Model::new(
                    Grid::new(n(&r[1]), n(&r[2])),
                    n(&r[3]),
                    n(&r[4]),
                    f(&r[6]),
                    f(&r[7]),
                    f(&r[8]),
                ),
                depth: n(&r[5]),
                y: n(&r[9]),
                loss: f(&r[10]),
                input: selected.iter().map(|v| f(&v[2])).collect(),
                output: selected.iter().map(|v| f(&v[3])).collect(),
                gradient: selected.iter().map(|v| f(&v[4])).collect(),
            }
        })
        .collect()
}

pub fn grid_and_map() -> CheckResult {
    let grid = Grid::default();
    let bd = grid.boundary_deficit();
    ensure!(
        bd.iter().sum::<f64>() == 28.0 && bd[0] == 2.0 && bd[3] == 1.0 && bd[24] == 0.0,
        "7x7 boundary deficits"
    );
    ensure!(
        Grid::new(1, 1).boundary_deficit() == vec![4.0],
        "single-site grid"
    );
    ensure!(
        max_error(&grid.laplacian(&vec![1.0; 49], 1), &bd) == 0.0,
        "L_D 1"
    );
    let (mut state_err, mut loss_err) = (0.0_f64, 0.0_f64);
    let data = fixtures();
    for c in &data {
        let output = c.model.phi(&c.input, c.depth);
        let loss = c.model.pooled_loss(&output, c.y);
        let e = max_error(&output, &c.output);
        let le = (loss - c.loss).abs();
        ensure!(
            e < 1e-12 && le < 1e-12,
            "{}: state={e:e} loss={le:e}",
            c.name
        );
        state_err = state_err.max(e);
        loss_err = loss_err.max(le);
    }
    let m = Model::new(Grid::new(1, 4), 3, 4, 10.0, 0.05, 0.1);
    let z = [
        0.4, 0.4, -0.2, 9., 0.1, 0.7, 0.7, 9., -0.1, -0.2, 0.8, 9., 0.3, 0.3, 0.3, 9.,
    ];
    ensure!(
        m.labels(&z) == vec![0, 1, 2, 0] && m.vote(&z) == 0,
        "deployment uses first K with lowest-index ties"
    );
    ensure!(cert::winner(&[2, 2, 2]) == 0, "plurality ties");
    Ok(format!("{} Python cases; max |Phi-Python|={state_err:.3e}, |loss-Python|={loss_err:.3e}; boundary sum=28",data.len()))
}

pub fn gradients() -> CheckResult {
    let (mut torch_error, mut finite_rel) = (0.0_f64, 0.0_f64);
    let mut dimensions = 0;
    let clip_counts = rows(include_str!("../tests/data/cases.csv")).iter().fold(
        [0usize; 3],
        |mut counts, row| {
            for j in 0..3 {
                counts[j] += n(&row[12 + j]);
            }
            counts
        },
    );
    ensure!(
        clip_counts.iter().all(|n| *n > 0),
        "every clip must be exercised"
    );
    for c in fixtures() {
        let g = grad::gradient(&c.model, &c.input, c.depth, c.y);
        let e = max_error(&g, &c.gradient);
        torch_error = torch_error.max(e);
        ensure!(e < 1e-10, "{}: autograd error {e:e}", c.name);
        let mut fd = Vec::new();
        let step = 2e-6;
        for j in 0..c.input.len() {
            let mut plus = c.input.clone();
            let mut minus = c.input.clone();
            plus[j] += step;
            minus[j] -= step;
            fd.push(
                (c.model.loss(&plus, c.depth, c.y) - c.model.loss(&minus, c.depth, c.y))
                    / (2.0 * step),
            );
        }
        let error = g
            .iter()
            .zip(&fd)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        let norm = g.iter().map(|a| a * a).sum::<f64>().sqrt();
        let rel = error / norm.max(1e-14);
        finite_rel = finite_rel.max(rel);
        ensure!(
            rel < 1e-6,
            "{}: finite-difference relative L2 error {rel:e}",
            c.name
        );
        dimensions += g.len();
    }
    // Explicit initial-clamp endpoint subgradient: PyTorch takes derivative one.
    let model = Model::new(Grid::new(1, 1), 2, 2, 2.0, 0.05, 0.1);
    let at = grad::gradient(&model, &[2., -0.3], 0, 0);
    let beyond = grad::gradient(&model, &[2.0001, -0.3], 0, 0);
    ensure!(
        at[0] != 0.0 && beyond[0] == 0.0,
        "initial clamp endpoint mask"
    );
    Ok(format!("{dimensions} coordinates; max |adjoint-autograd|={torch_error:.3e}; central FD relative L2={finite_rel:.3e}; active initial/force/state clips={clip_counts:?}"))
}

pub fn binary_reduction() -> CheckResult {
    let model = Model::binary();
    let mut rng = SplitMix64::new(8123);
    let mut worst = 0.0_f64;
    for clipped in [false, true] {
        let m = if clipped {
            Model::new(Grid::new(3, 4), 2, 2, 2.8, 0.137, 2.3)
        } else {
            model.clone()
        };
        let input: Vec<_> = (0..m.grid.sites() * 2)
            .map(|_| {
                if clipped {
                    rng.range(-3.5, 3.5)
                } else {
                    rng.range(-0.2, 0.9)
                }
            })
            .collect();
        let mut z = m.phi(&input, 0);
        let mut reduced = BinaryState::from_field(&z);
        for _ in 0..50 {
            z = m.step(&z);
            reduced = reduced.step(&m);
            worst = worst.max(max_error(&z, &reduced.field()));
        }
    }
    ensure!(worst < 1e-12, "two-field recurrence error {worst:e}");
    let mut state = BinaryState {
        s: vec![1.; 49],
        u: vec![0.3; 49],
    };
    let mut history = vec![state.clone()];
    let mut recur_error = 0.0_f64;
    for _ in 0..50 {
        let enext = state.deficit_next(&model);
        state = state.step(&model);
        recur_error = recur_error.max(max_error(
            &enext,
            &state.s.iter().map(|s| 1. - s).collect::<Vec<_>>(),
        ));
        history.push(state.clone());
    }
    let expected: Vec<_> = model
        .grid
        .boundary_deficit()
        .iter()
        .map(|d| model.eta * model.nu * d)
        .collect();
    ensure!(
        max_error(
            &expected,
            &history[1].s.iter().map(|s| 1. - s).collect::<Vec<_>>()
        ) < 1e-15,
        "e^1=eta nu d_partial"
    );
    let v = (1. / 2.0_f64.sqrt() - (1. / 2.0_f64.sqrt()).atanh() / 2.).max(1. - 1.0_f64.tanh());
    let kappa = 1. - (0.2_f64.powi(2) + 3. * v * v) / 4.;
    let mut low = vec![0.; 49];
    let mut high = low.clone();
    let mut bounds = vec![(low.clone(), high.clone())];
    for _ in 0..50 {
        let ll = model.grid.laplacian(&low, 1);
        let lh = model.grid.laplacian(&high, 1);
        for p in 0..49 {
            low[p] += -model.eta * model.nu * ll[p] - model.eta * low[p] + expected[p];
            high[p] += -model.eta * model.nu * lh[p] - model.eta * kappa * high[p] + expected[p];
        }
        bounds.push((low.clone(), high.clone()));
    }
    let mut csv_error = 0.0_f64;
    for r in rows(include_str!("../tests/data/physics.csv")) {
        let (step, p) = (n(&r[0]), n(&r[1]));
        let s = &history[step];
        let e = 1. - s.s[p];
        csv_error = csv_error.max(max_error(
            &[s.s[p], s.u[p], e, bounds[step].0[p], bounds[step].1[p]],
            &r[2..7].iter().map(|x| f(x)).collect::<Vec<_>>(),
        ));
        ensure!(
            e >= bounds[step].0[p] - 1e-12 && e <= bounds[step].1[p] + 1e-12,
            "deficit bracket n={step} p={p}"
        );
    }
    let end = &history[50];
    let corner = 1. - end.s[0];
    ensure!(
        csv_error < 1e-9 && recur_error < 1e-12,
        "CSV {csv_error:e}, deficit recurrence {recur_error:e}"
    );
    ensure!(
        (0.149652..=0.156326).contains(&corner),
        "corner deficit={corner}"
    );
    ensure!(
        (binary::u_star(2.) - 0.957_504_024_077_268_8).abs() < 1e-15,
        "u_star"
    );
    Ok(format!("2499 figure sites/steps; reduction={worst:.3e}, CSV={csv_error:.3e}; u50=[{:.12},{:.12},{:.12}], e50=[{corner:.12},{:.12},{:.12}]; bounds=[{:.12},{:.12}], u*={:.12}",end.u[0],end.u[3],end.u[24],1.-end.s[3],1.-end.s[24],low[0],high[0],binary::u_star(2.)))
}

pub fn sign_laws() -> CheckResult {
    let mut rng = SplitMix64::new(20261217);
    let mut cases = 0;
    let mut explicit = 0.0_f64;
    let mut min_c = f64::INFINITY;
    let mut min_margin = f64::INFINITY;
    for (r, c) in [(1, 1), (1, 5), (3, 4), (7, 7)] {
        for k in [2, 3, 5] {
            for tau in [2.8, 10.] {
                let m = Model::new(Grid::new(r, c), k, k + 2, tau, 0.05, 0.1);
                ensure!(
                    m.eta * (1. + 4. * m.nu) < 1. && 8. * m.nu + 2. / (3. * 3.0_f64.sqrt()) < 5.,
                    "class-tied hypotheses"
                );
                let z: Vec<_> = (0..m.grid.sites())
                    .flat_map(|_| {
                        let x = rng.range(0., 1. / k as f64);
                        let mut s = vec![x; k];
                        s.extend([rng.range(-1., 1.), rng.range(-1., 1.)]);
                        s
                    })
                    .collect();
                for t in [0, 1, 4, 50] {
                    let y = k - 1;
                    let velocity = grad::velocity(&m, &z, t, y);
                    let cp = grad::class_tied_coefficients(&m, &z, t);
                    for (p, cp) in cp.iter().enumerate() {
                        ensure!(*cp > 0., "c_p>0");
                        min_c = min_c.min(*cp);
                        for j in 0..m.width {
                            let expected = if j == y {
                                (k - 1) as f64 * cp
                            } else if j < k {
                                -cp
                            } else {
                                0.
                            };
                            explicit = explicit.max((velocity[p * m.width + j] - expected).abs());
                            ensure!(
                                (velocity[p * m.width + j] - expected).abs() < 1e-10,
                                "explicit class-tied coefficient"
                            );
                            if j < k {
                                ensure!(
                                    velocity[p * m.width + j] * if j == y { 1. } else { -1. } > 0.,
                                    "class-tied signs"
                                );
                            }
                        }
                    }
                    cases += 1;
                }
            }
        }
        let m = Model::new(Grid::new(r, c), 4, 6, 10., 0.05, 0.1);
        ensure!(
            grad::winner_box_conditions(&m, 0.6, 0.05),
            "SM S2 conditions"
        );
        let z: Vec<_> = (0..m.grid.sites())
            .flat_map(|_| {
                let a = rng.range(0.6, 0.99);
                let b = rng.range(0.001, 0.05);
                [a, b, b, b, 0., 0.]
            })
            .collect();
        for state in m.trajectory(&z, 50) {
            for s in state.chunks_exact(6) {
                ensure!(
                    (0.6..=1.).contains(&s[0])
                        && (0.0..=0.05).contains(&s[1])
                        && (s[1] - s[2]).abs() < 1e-14
                        && (s[1] - s[3]).abs() < 1e-14
                        && s[4] == 0.
                        && s[5] == 0.,
                    "winner box invariance"
                );
            }
        }
        for t in [0, 1, 4, 50] {
            let v = grad::velocity(&m, &z, t, 0);
            for s in v.chunks_exact(6) {
                ensure!(
                    s[0] > 0.
                        && s[1..4].iter().all(|x| *x < 0.)
                        && s[4].abs() < 1e-14
                        && s[5].abs() < 1e-14,
                    "winner box signs T={t}"
                );
            }
            cases += 1;
        }
        let m = Model::new(Grid::new(r, c), 2, 2, 2.0 * 2.0_f64.sqrt(), 0.05, 0.1);
        ensure!(
            m.tau <= 16. / 5. && 4. * m.nu + 2. / (3. * 3.0_f64.sqrt()) < 5.,
            "binary hypotheses"
        );
        let z: Vec<_> = (0..m.grid.sites())
            .flat_map(|_| {
                let s = rng.range(0.05, 1.);
                let u = rng.range(0., s.min(binary::u_star(2.)));
                [(s + u) / 2., (s - u) / 2.]
            })
            .collect();
        for state in m.trajectory(&z, 50) {
            for p in state.chunks_exact(2) {
                let s = p[0] + p[1];
                let u = p[0] - p[1];
                ensure!(
                    (0. ..=1. + 1e-14).contains(&s)
                        && u >= -1e-14
                        && u <= s + 1e-14
                        && u <= binary::u_star(2.) + 1e-14,
                    "binary sector invariance"
                );
            }
        }
        for t in [0, 1, 4, 50] {
            let g = grad::gradient(&m, &z, t, 0);
            for p in 0..m.grid.sites() {
                let v = grad::margin_velocity(&g, 2, p, 0, 1);
                ensure!(v > 0., "binary contrast sign");
                min_margin = min_margin.min(v);
            }
            cases += 1;
        }
    }
    Ok(format!("{cases} fields/depths; tied max coefficient error={explicit:.3e}, min c_p={min_c:.3e}; S2 verified (K=4,a-=0.6,b+=0.05,tau=10,nu=0.1); min binary margin velocity={min_margin:.3e}"))
}

pub fn example_three() -> CheckResult {
    let ex = Example3::default();
    let path = ex.path(0.05, 400);
    let fine = ex.path(0.025, 800);
    ensure!(
        ex.a0 > 0. && ex.direction.iter().sum::<f64>().abs() < 2e-13,
        "Example 3 direction/A0"
    );
    ensure!(
        (ex.a0 - 0.0015374495824308793).abs() < 1e-14,
        "A0 reference"
    );
    let mut error = 0.0_f64;
    let mut fine_error = 0.0_f64;
    let mut prior_var = f64::INFINITY;
    let mut prior_loss = f64::INFINITY;
    let mut first_changed = None;
    let var0 = variance(&ex.field(0.));
    for r in rows(include_str!("../tests/data/example3.csv")) {
        let i = n(&r[0]);
        let alpha = path[i];
        let u = ex.field(alpha);
        let z = example3::embed(&u);
        let rounded: Vec<_> = z.iter().map(|z| quant::qlat(*z, 2)).collect();
        let count = ex
            .model
            .labels(&rounded)
            .iter()
            .filter(|k| **k == 1)
            .count();
        let float_count = ex.model.labels(&z).iter().filter(|k| **k == 1).count();
        let loss = ex.model.loss(&z, 1, 1);
        let var = variance(&u);
        let slope = example3::contrast_gradient(&ex.model, &u, 1)
            .iter()
            .zip(&ex.direction)
            .map(|(g, d)| g * d)
            .sum::<f64>();
        let dist = u
            .iter()
            .map(|u| (u - ex.c).abs())
            .fold(f64::INFINITY, f64::min);
        let actual = [
            alpha,
            example3::sigmoid(alpha),
            mean(&u),
            var,
            var / var0,
            count as f64,
            float_count as f64,
            (ex.model.vote(&rounded) + 1) as f64,
            loss,
            slope,
            dist,
        ];
        let expected: Vec<_> = r[2..13].iter().map(|x| f(x)).collect();
        error = error.max(max_error(&actual, &expected));
        ensure!(
            count == ex.ideal_class2_votes(alpha) && float_count == 49 && ex.model.vote(&z) == 1,
            "Example3 votes sample {i}"
        );
        ensure!(
            var < prior_var
                && loss <= prior_loss + 1e-15
                && slope > 0.
                && (mean(&u) - ex.mu).abs() < 2e-15,
            "Example3 descent sample {i}"
        );
        if count == 0 && first_changed.is_none() {
            first_changed = Some(i);
        }
        prior_var = var;
        prior_loss = loss;
        fine_error = fine_error.max((alpha - fine[2 * i]).abs());
    }
    for r in rows(include_str!("../tests/data/example3_direction.csv")) {
        let p = n(&r[0]);
        let expected = [f(&r[1]), f(&r[2]), f(&r[3]), f(&r[4])];
        let actual = [
            ex.direction[p],
            ex.baseline_gradient[p],
            ex.field(0.)[p],
            ex.field(path[400])[p],
        ];
        error = error.max(max_error(&actual, &expected));
    }
    for (i, r) in rows(include_str!("../tests/data/example3_closed.csv"))
        .iter()
        .enumerate()
    {
        error = error.max((fine[i] - f(&r[1])).abs());
        ensure!(
            ex.ideal_class2_votes(fine[i]) == n(&r[4]),
            "fine path votes"
        );
    }
    let identity = example3::contrast_gradient(&ex.model, &ex.field(0.), 0)
        .iter()
        .zip(&ex.direction)
        .map(|(g, d)| g * d)
        .sum::<f64>();
    ensure!(
        identity.abs() < 2e-12,
        "identity parameter gradient={identity}"
    );
    ensure!(
        error < 2e-9 && fine_error < 1e-7,
        "Example3 CSV {error:e}, refinement {fine_error:e}"
    );
    ensure!(
        first_changed == Some(96),
        "first changed sample {first_changed:?}"
    );
    Ok(format!("g.d={:.15}; variance {:.12e}->{:.12e}; votes 25->0, float=49; first change t_hat=4.80; alpha20={:.12}; CSV={error:.3e}, RK4 refinement={fine_error:.3e}, identity slope={identity:.3e}",ex.a0,var0,prior_var,path[400]))
}

pub fn quantizers() -> CheckResult {
    let rows = rows(include_str!("../tests/data/quantizers.csv"));
    let mut max = 0.0_f64;
    let mut count = 0;
    for r in rows.iter().filter(|r| r[0] != "qw") {
        let b = n(&r[1]) as u32;
        let x = f(&r[5]);
        let expected = f(&r[6]);
        let result = if r[0] == "qlat" {
            quant::qlat(x, b)
        } else {
            quant::qa(x, b, f(&r[2]))
        };
        max = max.max((result - expected).abs());
        ensure!(
            result == expected,
            "{} b={b} input={x} actual={result} expected={expected}",
            r[0]
        );
        count += 1;
    }
    for b in [2, 3, 4, 8, 16] {
        let selected: Vec<_> = rows
            .iter()
            .filter(|r| r[0] == "qw" && n(&r[1]) == b)
            .collect();
        let input: Vec<_> = selected.iter().map(|r| f(&r[5])).collect();
        let expected: Vec<_> = selected.iter().map(|r| f(&r[6])).collect();
        let actual = quant::qw(&input, b as u32, 32);
        let e = max_error(&actual, &expected);
        max = max.max(e);
        ensure!(actual == expected, "qw b={b} error={e:e}");
        count += actual.len();
    }
    ensure!(
        quant::qa(1., 2, 6.) == 0. && quant::qa(3., 2, 6.) == 4. && quant::qa(5., 2, 6.) == 4.,
        "activation exact half ties"
    );
    ensure!(
        quant::qlat(0., 1) == -1. && quant::qlat(0., 2) == 2. / 3.0 * 2. - 1.,
        "latent zero tie"
    );
    ensure!(
        quant::qa(0., 4, 0.).is_nan(),
        "zero activation range matches Python NaN"
    );
    Ok(format!("{count} Python scalar references, exact equality; max error={max:.1e}; half-to-even, clipping, per-channel scale floor and zero range covered"))
}

pub fn certificates_and_radius() -> CheckResult {
    let mut vectors = 0;
    let mut pairs = 0;
    for total in 1usize..=7 {
        let counts: Vec<Vec<usize>> = (0..=total)
            .flat_map(|a| (0..=total - a).map(move |b| vec![a, b, total - a - b]))
            .collect();
        for original in &counts {
            let c = cert::winner(original);
            let original_labels: Vec<_> = original
                .iter()
                .enumerate()
                .flat_map(|(j, n)| std::iter::repeat_n(j, *n))
                .collect();
            let mut distances = vec![usize::MAX; (total + 1) * (total + 1)];
            // Actual label assignments, independently of the count-radius formula.
            for code in 0..3usize.pow(total as u32) {
                let mut x = code;
                let mut target = [0; 3];
                let mut changed = 0;
                for old in &original_labels {
                    let label = x % 3;
                    x /= 3;
                    target[label] += 1;
                    changed += usize::from(label != *old);
                }
                let key = target[0] * (total + 1) + target[1];
                distances[key] = distances[key].min(changed);
            }
            let brute = counts
                .iter()
                .filter(|t| cert::winner(t) != c)
                .map(|t| distances[t[0] * (total + 1) + t[1]])
                .min()
                .unwrap();
            ensure!(
                cert::radius(original) == brute,
                "radius {original:?}: formula={} brute={brute}",
                cert::radius(original)
            );
            for target in &counts {
                ensure!(
                    cert::survives(original, target) == (cert::winner(target) == c),
                    "transfer iff {original:?}->{target:?}"
                );
                pairs += 1;
            }
            vectors += 1;
        }
    }
    ensure!(
        vectors == 119 && pairs == 2891,
        "exhaustive totals {vectors},{pairs}"
    );
    let mut rng = SplitMix64::new(19281);
    let mut certified = 0;
    let mut images = 0;
    let model = Model::new(Grid::new(1, 7), 3, 3, 10., 0.05, 0.1);
    for _ in 0..2000 {
        let mut original = Vec::new();
        let mut perturbed = Vec::new();
        let mut uncertain = 0;
        for _ in 0..7 {
            let z: Vec<_> = (0..3).map(|_| rng.range(-1., 1.)).collect();
            let shifted: Vec<_> = z
                .iter()
                .map(|x| (x + rng.range(-0.1, 0.1)).clamp(-1., 1.))
                .collect();
            let eps = max_error(&z, &shifted);
            let winner = crate::map::argmax(&z);
            let runner = (0..3)
                .filter(|j| *j != winner)
                .max_by(|a, b| z[*a].total_cmp(&z[*b]))
                .unwrap();
            let margin = z[winner] - z[runner];
            let q: Vec<_> = shifted.iter().map(|x| quant::qlat(*x, 4)).collect();
            if cert::site_certified(margin, quant::delta(4), eps) {
                ensure!(crate::map::argmax(&q) == winner, "shift+round certificate");
                certified += 1;
            } else {
                uncertain += 1;
            }
            if cert::site_certified(margin, 0., eps) {
                ensure!(
                    crate::map::argmax(&shifted) == winner,
                    "shift-only certificate"
                );
            }
            if cert::site_certified(margin, quant::delta(4), 0.) {
                ensure!(
                    crate::map::argmax(&z.iter().map(|x| quant::qlat(*x, 4)).collect::<Vec<_>>())
                        == winner,
                    "latent certificate"
                );
            }
            original.extend(z);
            perturbed.extend(q);
        }
        let mut counts = vec![0; 3];
        for j in model.labels(&original) {
            counts[j] += 1;
        }
        if cert::plurality_certified(&counts, uncertain) {
            ensure!(
                model.vote(&original) == model.vote(&perturbed),
                "plurality certificate"
            );
            images += 1;
        }
    }
    ensure!(
        !cert::site_certified(quant::delta(4), quant::delta(4), 0.)
            && !cert::plurality_certified(&[5, 3], 1),
        "certificate inequalities must be strict"
    );
    ensure!(certified > 0 && images > 0, "certificate tests vacuous");
    Ok(format!("119 original vectors, 2891 original-target pairs; all radii and transfer iff exact; {certified} certified shifted/rounded sites, {images} certified images"))
}

pub fn curvature_and_variance() -> CheckResult {
    let model = Model::binary();
    let mut mode_error = 0.0_f64;
    let mut percent_error = 0.0_f64;
    let mut max_percent = [0.0_f64; 2];
    for r in rows(include_str!("../tests/data/curvature_modes.csv")) {
        let t = n(&r[0]);
        let k = n(&r[2]);
        let l = n(&r[3]);
        let cosine = |p: usize, j: usize| {
            (std::f64::consts::PI * j as f64 * (p as f64 + 0.5) / 7.).cos()
                * ((if j == 0 { 1. } else { 2. }) / 7.0_f64).sqrt()
        };
        let h: Vec<_> = (0..49)
            .map(|p| cosine(p / 7, k) * cosine(p % 7, l))
            .collect();
        let d = curvature::contrast(&model, &[0.3; 49], &h, t, false);
        let n = curvature::contrast(&model, &[0.3; 49], &h, t, true);
        mode_error = mode_error
            .max((d - f(&r[5])).abs())
            .max((n - f(&r[6])).abs());
        let percent = 100. * (d / n - 1.);
        percent_error = percent_error.max((percent - f(&r[7])).abs());
        max_percent[usize::from(t == 50)] = max_percent[usize::from(t == 50)].max(percent.abs());
    }
    ensure!(
        mode_error < 1e-12 && percent_error < 1e-9,
        "curvature CSV {mode_error:e}, percent={percent_error:e}"
    );
    let base = vec![0.331; 49];
    let g = example3::contrast_gradient(&model, &base, 10);
    let avg = mean(&g);
    let rho: Vec<_> = g.iter().map(|g| g - avg).collect();
    let norm = rho.iter().map(|x| x * x).sum::<f64>().sqrt();
    let h: Vec<_> = rho.iter().map(|x| x / norm).collect();
    let hc = curvature::contrast(&model, &base, &h, 10, false);
    ensure!(
        (norm - 0.001754454246946927).abs() < 1e-14 && (hc - 0.014362361267595599).abs() < 1e-13,
        "variance reference norm/curvature"
    );
    for r in rows(include_str!("../tests/data/variance_direction.csv")) {
        let p = n(&r[0]);
        ensure!(
            (rho[p] - f(&r[1])).abs() < 1e-13 && (h[p] - f(&r[2])).abs() < 1e-12,
            "variance direction p={p}"
        );
    }
    let nodes = curvature::quadrature(16);
    let mut variance_error = 0.0_f64;
    let mut identity_error = 0.0_f64;
    for r in rows(include_str!("../tests/data/variance.csv")) {
        let eps = f(&r[0]);
        let u: Vec<_> = h.iter().map(|h| 0.331 - eps * h).collect();
        let integrated: f64 = nodes
            .iter()
            .map(|(t, w)| {
                let x: Vec<_> = h.iter().map(|h| 0.331 - eps * t * h).collect();
                w * curvature::contrast(&model, &x, &h, 10, false)
            })
            .sum();
        let force = 2. * eps * norm / 49.;
        let damping = -2. * eps * eps * integrated / 49.;
        let predicted = force + damping;
        let gradient = example3::contrast_gradient(&model, &u, 10);
        let m = mean(&u);
        let measured = -2. / 49.
            * u.iter()
                .zip(gradient)
                .map(|(u, g)| (u - m) * g)
                .sum::<f64>();
        let loss = model.loss(&example3::embed(&u), 10, 1);
        let actual = [
            predicted,
            measured,
            force,
            damping,
            integrated,
            loss,
            m,
            variance(&u),
        ];
        let expected: Vec<_> = r[1..9].iter().map(|x| f(x)).collect();
        variance_error = variance_error.max(max_error(&actual, &expected));
        identity_error = identity_error.max((predicted - measured).abs());
    }
    let witness: Vec<_> = h.iter().map(|h| 0.331 - 1e-4 * h).collect();
    let gw = example3::contrast_gradient(&model, &witness, 10);
    let mw = mean(&witness);
    let rate = -2. / 49.
        * witness
            .iter()
            .zip(gw)
            .map(|(u, g)| (u - mw) * g)
            .sum::<f64>();
    let loss_change =
        model.loss(&example3::embed(&witness), 10, 1) - model.loss(&example3::embed(&base), 10, 1);
    ensure!(
        rate > 0. && loss_change < 0. && variance_error < 1e-10 && identity_error < 1e-13,
        "variance-law CSV {variance_error:e}, identity {identity_error:e}"
    );
    Ok(format!("98 cosine probes: max |curvature-CSV|={mode_error:.3e}, corrections={:.9}%/{:.9}%; 61 variance points: CSV={variance_error:.3e}, identity={identity_error:.3e}; witness dV/dt={rate:.12e}, loss change={loss_change:.12e}",max_percent[0],max_percent[1]))
}

fn standard_error(probability: f64, count: usize) -> f64 {
    (probability * (1. - probability) / count as f64).sqrt()
}
pub fn latent_flip_monte_carlo() -> CheckResult {
    let mut rng = SplitMix64::new(59302);
    let samples = 1_000_000;
    let q = 0.37;
    let spacing = quant::delta(3);
    let mut changed = 0;
    let mut counter = 0;
    for _ in 0..samples {
        let m = spacing * rng.uniform();
        let phase = spacing * rng.uniform();
        let lower = rng.uniform() < q;
        // Interior nearest-level cell centered at 1/7, lower boundary 0.
        let winner = phase;
        let runner = winner - m;
        let z = if lower {
            [runner, winner]
        } else {
            [winner, runner]
        };
        let before = crate::map::argmax(&z);
        let after = crate::map::argmax(&z.map(|x| quant::qlat(x, 3)));
        changed += usize::from(before != after);
        // SM counterexample: phase uniform given m but not given index priority.
        let lower = phase >= spacing / 2.;
        let z = if lower {
            [runner, winner]
        } else {
            [winner, runner]
        };
        counter += usize::from(
            crate::map::argmax(&z) != crate::map::argmax(&z.map(|x| quant::qlat(x, 3))),
        );
    }
    let observed = changed as f64 / samples as f64;
    let counter = counter as f64 / samples as f64;
    let expected = q / 2.;
    let z = (observed - expected).abs() / standard_error(expected, samples);
    let cz = (counter - 3. / 8.).abs() / standard_error(3. / 8., samples);
    ensure!(
        z <= 4. && cz <= 4.,
        "latent MC z={z}, counterexample z={cz}"
    );
    ensure!(
        (counter - 0.25).abs() > 20. * standard_error(0.25, samples),
        "counterexample must reject 1/4"
    );
    Ok(format!("N={samples}; hypotheses A-C: changed={observed:.6}, formula={expected:.6}, z={z:.3}; SM counterexample={counter:.6}, exact=0.375000, invalid formula=0.250000 (z_exact={cz:.3})"))
}

pub fn first_order_monte_carlo() -> CheckResult {
    let mut rng = SplitMix64::new(61189);
    let samples = 2_000_000;
    let steps = [0.4, 0.2, 0.1, 0.05, 0.025];
    let mut counts = [0usize; 5];
    // Fixed g(m,x)=12(1-m)x(1-x), m,x in [0,1]. C=1; exact f=h-0.3h^2.
    for _ in 0..samples {
        let m = 1. - (1. - rng.uniform()).sqrt();
        let x = loop {
            let x = rng.uniform();
            if rng.uniform() <= 4. * x * (1. - x) {
                break x;
            }
        };
        for (i, h) in steps.iter().enumerate() {
            // z_w=m/2, z_r=-m/2, delta_w=0, delta_r=h*x (B=1).
            counts[i] += usize::from(-m / 2. + h * x > m / 2.);
        }
    }
    let mut ratios = Vec::new();
    let mut max_z = 0.0_f64;
    for (i, h) in steps.iter().enumerate() {
        let expected = h - 0.3 * h * h;
        let observed = counts[i] as f64 / samples as f64;
        let z = (observed - expected).abs() / standard_error(expected, samples);
        max_z = max_z.max(z);
        ensure!(
            z <= 4.,
            "fixed-density MC at h={h}: {observed} vs {expected}, z={z}"
        );
        ratios.push(observed / h);
    }
    ensure!(
        (1. - ratios[4]).abs() < (1. - ratios[0]).abs() && (ratios[4] - 1.).abs() < 0.025,
        "f/h convergence {ratios:?}"
    );
    // SM g_h counterexample, exact conditional-density rejection sampling.
    let eps = 0.8;
    let h = 0.1;
    let mut accepted = 0;
    let mut flipped = 0;
    while accepted < samples {
        let m = rng.uniform();
        let x = rng.uniform();
        let density = 6. * x * (1. - x) * (1. + eps * (m / h).min(1.) * (2. * x - 1.));
        if rng.uniform() * 1.5 * (1. + eps) <= density {
            accepted += 1;
            flipped += usize::from(h * x > m);
        }
    }
    let measured = flipped as f64 / samples as f64;
    let expected = h * (0.5 + eps / 20.);
    let invalid = h / 2.;
    let z = (measured - expected).abs() / standard_error(expected, samples);
    ensure!(
        z <= 4. && (measured - invalid).abs() > 10. * standard_error(invalid, samples),
        "SM density MC measured={measured}, expected={expected}, z={z}"
    );
    Ok(format!("N={samples}; fixed density C=1, h={steps:?}, f/h={ratios:.6?}, max z={max_z:.3}; SM eps=0.8,h=0.1: measured={measured:.6}, exact h(1/2+eps/20)={expected:.6}, invalid h/2={invalid:.6}, z={z:.3}"))
}

pub fn estimators() -> CheckResult {
    let samples = fliplaw::read_csv(include_str!("../tests/data/fliplaw_example.csv"))
        .map_err(|e| e.to_string())?;
    let e = fliplaw::estimate(&samples, 2);
    ensure!(
        e.count == 4 && e.near_count == 3 && e.near_fraction == 0.75 && e.rho_zero == 37.5,
        "near-tie estimator"
    );
    ensure!(
        (e.conditional_positive_shift.unwrap() - 1. / 300.).abs() < 1e-16
            && (e.first_order - 0.125).abs() < 1e-15,
        "conditional shift estimator"
    );
    ensure!(
        e.q == Some(2. / 3.) && e.observed_changed == Some(0.25) && e.crossing_fraction == 0.25,
        "optional estimators"
    );
    // Independent exact integration: four occupied bins, each with density 250.
    let expected = (2. / 3.) * (1. - (0.0015 + 0.0105 + 0.0205 + 0.0405) / 4. / quant::delta(2));
    ensure!(
        (e.latent_prediction.unwrap() - expected).abs() < 1e-14,
        "histogram integral"
    );
    let bins = fliplaw::read_csv("m,D\n0.001,0\n0.002,0\n").unwrap();
    let actual = fliplaw::histogram_integral(&bins, 0.0025);
    let exact = ((0.002 - 0.001) - (0.002_f64.powi(2) - 0.001_f64.powi(2)) / (2. * 0.0025))
        / (2. * 0.001)
        + ((0.0025 - 0.002) - (0.0025_f64.powi(2) - 0.002_f64.powi(2)) / (2. * 0.0025))
            / (2. * 0.001);
    ensure!((actual - exact).abs() < 1e-14, "fractional histogram bin");
    let absent = fliplaw::estimate(&fliplaw::read_csv("m,D\n0.1,0.2\n").unwrap(), 8);
    ensure!(
        absent.conditional_positive_shift.is_none()
            && absent.first_order == 0.
            && absent.q.is_none()
            && absent.latent_prediction.is_none(),
        "no near ties handling"
    );
    for text in [
        "m,D\n-1,0\n",
        "m,D\nNaN,0\n",
        "m,D\n0,inf\n",
        "m,D\n",
        "m,other\n0,1\n",
        "m,D,changed\n0,1,maybe\n",
    ] {
        ensure!(
            fliplaw::read_csv(text).is_err(),
            "invalid CSV accepted: {text:?}"
        );
    }
    ensure!(
        csv::parse("a,b\r\n\"x,y\",\"z\"\"w\"\r\n").unwrap()[1] == vec!["x,y", "z\"w"],
        "quoted CSV"
    );
    ensure!(
        fliplaw::bits_saved(1., 0.25) == 2. && fliplaw::bits_saved(1., 0.).is_infinite(),
        "bits saved"
    );
    let mut rng = SplitMix64::new(0);
    ensure!(
        rng.next_u64() == 0xe220a8397b1dcdaf,
        "SplitMix64 reference vector"
    );
    Ok(format!("rho(0)=37.5, E[D+|near]=1/300, first-order=0.125, q=2/3, latent={:.12}, observed=0.25; bits_saved(1,1/4)=2; CSV edge cases and SplitMix64 reference pass",e.latent_prediction.unwrap()))
}

pub fn all() -> Vec<Check> {
    vec![
        ("grid/map/loss/deployment", grid_and_map),
        ("discrete adjoint", gradients),
        ("binary/deficit/Figure 1ab", binary_reduction),
        ("Proposition 1 sign laws", sign_laws),
        ("Example 3/Figure 2bc", example_three),
        ("quantizers", quantizers),
        ("certificates/exact radius", certificates_and_radius),
        ("curvature/variance/Figures 1c,2a", curvature_and_variance),
        ("Theorem 5 Monte Carlo", latent_flip_monte_carlo),
        ("Theorem 6 Monte Carlo", first_order_monte_carlo),
        ("estimators/Corollary 7/CSV/RNG", estimators),
    ]
}

//! Exact discrete reverse-mode differentiation of Letter Eq. (1), Proposition 1.
use crate::map::{distances, probabilities, Model};

/// Full local DF, in row-major output/input order, including Dq.
pub fn site_jacobian(model: &Model, z: &[f64]) -> Vec<f64> {
    assert_eq!(z.len(), model.width);
    let s = model.site(z);
    let l = model.width;
    let mut out = vec![0.0; l * l];
    for j in 0..l {
        let mean: f64 = (0..model.classes)
            .map(|k| s.weights[k] * s.unit[k][j])
            .sum();
        for i in 0..l {
            let dq = if i < model.classes {
                -model.tau * s.weights[i] * (s.unit[i][j] - mean)
            } else {
                0.0
            };
            out[i * l + j] = (1.0 - 3.0 * s.displacement[i] * s.displacement[i])
                * (dq - if i == j { 1.0 } else { 0.0 });
        }
    }
    out
}

/// Gradient with PyTorch clamp subgradients: mask is one *at* each endpoint.
/// Derivatives at clip kinks and zero distances are chosen subgradients.
pub fn gradient(model: &Model, z0: &[f64], depth: usize, y: usize) -> Vec<f64> {
    assert!(y < model.classes);
    let states = model.trajectory(z0, depth);
    let (r, unit) = distances(&model.mean(&states[depth]), model.classes);
    let w = probabilities(&r.iter().map(|x| -x).collect::<Vec<_>>());
    let l = model.width;
    let pcount = model.grid.sites();
    let terminal: Vec<_> = (0..l)
        .map(|j| {
            (unit[y][j] - (0..model.classes).map(|k| w[k] * unit[k][j]).sum::<f64>())
                / pcount as f64
        })
        .collect();
    let mut b: Vec<_> = (0..pcount).flat_map(|_| terminal.iter().copied()).collect();
    for z in states[..depth].iter().rev() {
        let (raw, proposed) = model.proposal(z);
        let a: Vec<_> = b
            .iter()
            .zip(proposed)
            .map(|(v, x)| if x.abs() <= 3.0 { *v } else { 0.0 })
            .collect();
        let t: Vec<_> = a
            .iter()
            .zip(raw)
            .map(|(v, x)| if x.abs() <= 5.0 { model.eta * v } else { 0.0 })
            .collect();
        let lt = model.grid.laplacian(&t, l);
        b = a.iter().zip(lt).map(|(v, x)| v - model.nu * x).collect();
        for p in 0..pcount {
            let jac = site_jacobian(model, &z[p * l..(p + 1) * l]);
            for j in 0..l {
                b[p * l + j] += (0..l).map(|i| jac[i * l + j] * t[p * l + i]).sum::<f64>();
            }
        }
    }
    for (v, x) in b.iter_mut().zip(z0) {
        if x.abs() > 2.0 {
            *v = 0.0;
        }
    }
    b
}

pub fn velocity(model: &Model, z: &[f64], depth: usize, y: usize) -> Vec<f64> {
    gradient(model, z, depth, y)
        .into_iter()
        .map(|x| -x)
        .collect()
}
/// SM measurement protocol: dL/dz_(p,r) - dL/dz_(p,y).
pub fn margin_velocity(gradient: &[f64], width: usize, p: usize, y: usize, runner: usize) -> f64 {
    assert!(y < width && runner < width);
    gradient[p * width + runner] - gradient[p * width + y]
}

/// Explicit c_p = (M^T 1)_p / (P K r_T), SM proof of Proposition 1(b).
/// Caller supplies a class-tied input satisfying that proposition's hypotheses.
pub fn class_tied_coefficients(model: &Model, z: &[f64], depth: usize) -> Vec<f64> {
    let states = model.trajectory(z, depth);
    let k = model.classes as f64;
    let radius = distances(&model.mean(&states[depth]), model.classes).0[0];
    let mut b = vec![1.0; model.grid.sites()];
    for state in states[..depth].iter().rev() {
        let lap = model.grid.laplacian(&b, 1);
        b = state
            .chunks_exact(model.width)
            .enumerate()
            .map(|(p, s)| {
                let r = distances(s, model.classes).0[0];
                let gamma = (1.0 - 3.0 * (1.0 / k - s[0]).powi(2)) * (model.tau / (k * r) - 1.0);
                b[p] + model.eta * (-model.nu * lap[p] + gamma * b[p])
            })
            .collect();
    }
    b.into_iter()
        .map(|x| x / (model.grid.sites() as f64 * k * radius))
        .collect()
}

/// Check all winner-box conditions of Proposition 1(c), stated in SM Sec. S1.
pub fn winner_box_conditions(model: &Model, a: f64, b: f64) -> bool {
    if !(0.0 < b && b < a && a < 1.0) {
        return false;
    }
    let k = model.classes as f64;
    let ry = ((a - 1.0).powi(2) + (k - 1.0) * b * b).sqrt();
    let rl = (a * a + (b - 1.0).powi(2) + (k - 2.0) * b * b).sqrt();
    let w = 1.0 / (1.0 + (k - 1.0) * (-model.tau * (rl - ry)).exp());
    let d = w - a;
    model.eta * (1.0 + 4.0 * model.nu) <= 1.0
        && (1.0 - w) / (k - 1.0) <= b
        && d - d * d * d >= 4.0 * model.nu * a
        && (1.0 - a).max(b) < 1.0 / 3.0_f64.sqrt()
}

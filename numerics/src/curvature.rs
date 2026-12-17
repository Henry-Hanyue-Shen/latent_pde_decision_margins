//! Analytic directional second variations for the variance identity of Letter Observation 2(b) and Figure 1(c).
//! Propagates the full distance/softmax/cubic jets, including clip masks.
use crate::map::{distances, probabilities, Model};

fn lap(model: &Model, x: &[f64], conservative: bool) -> Vec<f64> {
    let mut out = model.grid.laplacian(x, model.width);
    if conservative {
        let bd = model.grid.boundary_deficit();
        for (p, d) in bd.iter().enumerate() {
            for j in 0..model.width {
                out[p * model.width + j] -= d * x[p * model.width + j];
            }
        }
    }
    out
}
fn radial_jets(z: &[f64], t: &[f64], a: &[f64], k: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (r, unit) = distances(z, k);
    assert!(
        r.iter().all(|r| *r > 0.0),
        "second derivatives require nonzero prototype distances"
    );
    let norm = t.iter().map(|v| v * v).sum::<f64>();
    let first: Vec<_> = unit
        .iter()
        .map(|u| u.iter().zip(t).map(|(u, t)| u * t).sum::<f64>())
        .collect();
    let second = unit
        .iter()
        .enumerate()
        .map(|(j, u)| {
            u.iter().zip(a).map(|(u, a)| u * a).sum::<f64>() + (norm - first[j] * first[j]) / r[j]
        })
        .collect();
    (r, first, second)
}
/// h^T H_T h for arbitrary initial latent direction h. `conservative=true`
/// selects L_N only for the figure's conservative reference, never deployment.
pub fn directional(
    model: &Model,
    z0: &[f64],
    h: &[f64],
    depth: usize,
    y: usize,
    conservative: bool,
) -> f64 {
    model.validate(z0);
    assert_eq!(z0.len(), h.len());
    assert!(y < model.classes);
    assert!(
        z0.iter().all(|x| (x.abs() - 2.0).abs() > 1e-12),
        "clip kink"
    );
    let mut z: Vec<_> = z0.iter().map(|x| x.clamp(-2.0, 2.0)).collect();
    let mut t: Vec<_> = z0
        .iter()
        .zip(h)
        .map(|(x, v)| if x.abs() < 2.0 { *v } else { 0.0 })
        .collect();
    let mut a = vec![0.0; z.len()];
    let l = model.width;
    let k = model.classes;
    for _ in 0..depth {
        let lz = lap(model, &z, conservative);
        let lt = lap(model, &t, conservative);
        let la = lap(model, &a, conservative);
        for p in 0..model.grid.sites() {
            let start = p * l;
            let end = start + l;
            let (r, rp, rpp) = radial_jets(&z[start..end], &t[start..end], &a[start..end], k);
            let w = probabilities(&r.iter().map(|r| -model.tau * r).collect::<Vec<_>>());
            let lp: Vec<_> = rp.iter().map(|x| -model.tau * x).collect();
            let lpp: Vec<_> = rpp.iter().map(|x| -model.tau * x).collect();
            let mean: f64 = w.iter().zip(&lp).map(|(w, x)| w * x).sum();
            let mean2: f64 = w.iter().zip(&lpp).map(|(w, x)| w * x).sum();
            let var: f64 = w.iter().zip(&lp).map(|(w, x)| w * (x - mean).powi(2)).sum();
            for j in 0..l {
                let i = start + j;
                let (q, qp, qpp) = if j < k {
                    (
                        w[j],
                        w[j] * (lp[j] - mean),
                        w[j] * ((lp[j] - mean).powi(2) + lpp[j] - mean2 - var),
                    )
                } else {
                    (0.0, 0.0, 0.0)
                };
                let d = q - z[i];
                let dp = qp - t[i];
                let dpp = qpp - a[i];
                let raw = -model.nu * lz[i] + d * (1.0 - d * d);
                let fp = -model.nu * lt[i] + (1.0 - 3.0 * d * d) * dp;
                let fpp = -model.nu * la[i] + (1.0 - 3.0 * d * d) * dpp - 6.0 * d * dp * dp;
                let proposed = z[i] + model.eta * raw.clamp(-5.0, 5.0);
                assert!(
                    (raw.abs() - 5.0).abs() > 1e-12 && (proposed.abs() - 3.0).abs() > 1e-12,
                    "clip kink"
                );
                let fm = if raw.abs() < 5.0 { 1.0 } else { 0.0 };
                let sm = if proposed.abs() < 3.0 { 1.0 } else { 0.0 };
                t[i] = sm * (t[i] + model.eta * fm * fp);
                a[i] = sm * (a[i] + model.eta * fm * fpp);
                z[i] = proposed.clamp(-3.0, 3.0);
            }
        }
    }
    let (r, rp, rpp) = radial_jets(&model.mean(&z), &model.mean(&t), &model.mean(&a), k);
    let w = probabilities(&r.iter().map(|x| -x).collect::<Vec<_>>());
    let mean: f64 = w.iter().zip(&rp).map(|(w, x)| w * x).sum();
    rpp[y] - w.iter().zip(&rpp).map(|(w, x)| w * x).sum::<f64>()
        + w.iter()
            .zip(&rp)
            .map(|(w, x)| w * (x - mean).powi(2))
            .sum::<f64>()
}
/// Contrast direction u -> ((1+u)/2,(1-u)/2), true class 1.
pub fn contrast(model: &Model, u: &[f64], h: &[f64], depth: usize, conservative: bool) -> f64 {
    let z: Vec<_> = u
        .iter()
        .flat_map(|u| [(1.0 + u) / 2.0, (1.0 - u) / 2.0])
        .collect();
    let t: Vec<_> = h.iter().flat_map(|h| [h / 2.0, -h / 2.0]).collect();
    directional(model, &z, &t, depth, 0, conservative)
}
/// Gauss-Legendre nodes and weights on [0,1], for the variance-law integral.
pub fn quadrature(order: usize) -> Vec<(f64, f64)> {
    assert!(order > 0);
    let mut out = Vec::with_capacity(order);
    for i in 0..order {
        let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (order as f64 + 0.5)).cos();
        let mut derivative = 0.0;
        for _ in 0..30 {
            let (mut p0, mut p1) = (1.0, x);
            for n in 2..=order {
                let p = ((2 * n - 1) as f64 * x * p1 - (n - 1) as f64 * p0) / n as f64;
                p0 = p1;
                p1 = p;
            }
            derivative = order as f64 * (x * p1 - p0) / (x * x - 1.0);
            let next = x - p1 / derivative;
            if (next - x).abs() < 1e-15 {
                x = next;
                break;
            }
            x = next;
        }
        out.push((
            (x + 1.0) / 2.0,
            1.0 / ((1.0 - x * x) * derivative * derivative),
        ));
    }
    out
}

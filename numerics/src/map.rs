//! The deterministic clipped map and pooled loss of Letter Eq. (1).
use crate::grid::Grid;

#[derive(Clone, Debug)]
pub struct Model {
    pub grid: Grid,
    pub classes: usize,
    pub width: usize,
    pub tau: f64,
    pub eta: f64,
    pub nu: f64,
}

/// Reaction data reused by the exact site Jacobian.
pub(crate) struct Site {
    pub weights: Vec<f64>,
    pub unit: Vec<Vec<f64>>,
    pub displacement: Vec<f64>,
    pub force: Vec<f64>,
}

pub(crate) fn probabilities(logits: &[f64]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut w: Vec<_> = logits.iter().map(|x| (x - max).exp()).collect();
    let sum: f64 = w.iter().sum();
    for x in &mut w {
        *x /= sum;
    }
    w
}

/// Euclidean prototype distances and unit directions. At a zero distance,
/// the direction is zero, matching PyTorch's chosen norm/cdist subgradient.
pub(crate) fn distances(z: &[f64], classes: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let mut radii = Vec::with_capacity(classes);
    let mut unit = Vec::with_capacity(classes);
    for k in 0..classes {
        let mut d = z.to_vec();
        d[k] -= 1.0;
        let r = d.iter().map(|x| x * x).sum::<f64>().sqrt();
        for x in &mut d {
            *x = if r == 0.0 { 0.0 } else { *x / r };
        }
        radii.push(r);
        unit.push(d);
    }
    (radii, unit)
}

impl Model {
    pub fn new(grid: Grid, classes: usize, width: usize, tau: f64, eta: f64, nu: f64) -> Self {
        assert!(classes >= 2 && classes <= width);
        assert!(tau.is_finite() && tau > 0.0 && eta.is_finite() && eta > 0.0);
        assert!(nu.is_finite() && nu >= 0.0);
        Self {
            grid,
            classes,
            width,
            tau,
            eta,
            nu,
        }
    }
    pub fn binary() -> Self {
        Self::new(Grid::default(), 2, 2, 2.0 * 2.0_f64.sqrt(), 0.05, 0.1)
    }
    pub(crate) fn validate(&self, z: &[f64]) {
        assert_eq!(z.len(), self.grid.sites() * self.width);
        assert!(z.iter().all(|x| x.is_finite()));
    }
    pub(crate) fn site(&self, z: &[f64]) -> Site {
        let (r, unit) = distances(z, self.classes);
        let weights = probabilities(&r.iter().map(|x| -self.tau * x).collect::<Vec<_>>());
        let displacement: Vec<_> = z
            .iter()
            .enumerate()
            .map(|(j, x)| weights.get(j).copied().unwrap_or(0.0) - x)
            .collect();
        // Preserve the Python d*(1-d*d) arithmetic, rather than d-d.powi(3).
        let force = displacement.iter().map(|d| d * (1.0 - d * d)).collect();
        Site {
            weights,
            unit,
            displacement,
            force,
        }
    }
    pub fn reaction(&self, z: &[f64]) -> Vec<f64> {
        assert_eq!(z.len(), self.width);
        self.site(z).force
    }
    /// Unclipped force and state proposal, needed for the discrete adjoint masks.
    pub fn proposal(&self, z: &[f64]) -> (Vec<f64>, Vec<f64>) {
        self.validate(z);
        let mut raw = self.grid.laplacian(z, self.width);
        for (p, site) in z.chunks_exact(self.width).enumerate() {
            let f = self.reaction(site);
            for j in 0..self.width {
                raw[p * self.width + j] = -self.nu * raw[p * self.width + j] + f[j];
            }
        }
        let proposed = z
            .iter()
            .zip(&raw)
            .map(|(x, f)| x + self.eta * f.clamp(-5.0, 5.0))
            .collect();
        (raw, proposed)
    }
    pub fn step(&self, z: &[f64]) -> Vec<f64> {
        self.proposal(z)
            .1
            .into_iter()
            .map(|x| x.clamp(-3.0, 3.0))
            .collect()
    }
    /// Includes the Python initial clip, even for T=0.
    pub fn trajectory(&self, z0: &[f64], depth: usize) -> Vec<Vec<f64>> {
        self.validate(z0);
        let mut states = vec![z0.iter().map(|x| x.clamp(-2.0, 2.0)).collect::<Vec<_>>()];
        for _ in 0..depth {
            states.push(self.step(states.last().unwrap()));
        }
        states
    }
    pub fn phi(&self, z0: &[f64], depth: usize) -> Vec<f64> {
        self.validate(z0);
        let mut z: Vec<_> = z0.iter().map(|x| x.clamp(-2.0, 2.0)).collect();
        for _ in 0..depth {
            z = self.step(&z);
        }
        z
    }
    pub fn mean(&self, z: &[f64]) -> Vec<f64> {
        self.validate(z);
        (0..self.width)
            .map(|j| {
                z.chunks_exact(self.width).map(|s| s[j]).sum::<f64>() / self.grid.sites() as f64
            })
            .collect()
    }
    /// Unit-scale pooled loss (tau appears only in the training map).
    pub fn pooled_loss(&self, z: &[f64], y: usize) -> f64 {
        assert!(y < self.classes);
        let (r, _) = distances(&self.mean(z), self.classes);
        let m = r.iter().copied().fold(f64::INFINITY, f64::min);
        r[y] - m + r.iter().map(|x| (m - x).exp()).sum::<f64>().ln()
    }
    pub fn loss(&self, z0: &[f64], depth: usize, y: usize) -> f64 {
        self.pooled_loss(&self.phi(z0, depth), y)
    }
    /// Deployment uses the input field, without applying Phi_T.
    pub fn labels(&self, z: &[f64]) -> Vec<usize> {
        self.validate(z);
        z.chunks_exact(self.width)
            .map(|s| argmax(&s[..self.classes]))
            .collect()
    }
    pub fn vote(&self, z: &[f64]) -> usize {
        let mut n = vec![0; self.classes];
        for k in self.labels(z) {
            n[k] += 1;
        }
        crate::cert::winner(&n)
    }
}

/// Lowest index on ties, including signed zero.
pub fn argmax(x: &[f64]) -> usize {
    assert!(!x.is_empty() && x.iter().all(|v| v.is_finite()));
    let mut best = 0;
    for k in 1..x.len() {
        if x[k] > x[best] {
            best = k;
        }
    }
    best
}

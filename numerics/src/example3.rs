//! Example 3: sigmoid encoder and fixed-mean parameter descent (Figure 2 b,c).
use crate::{binary::scalar_reaction, grad, map::Model};

pub fn sigmoid(alpha: f64) -> f64 {
    1.0 / (1.0 + (-alpha).exp())
}
/// Class 2 is the true class, so u = z_2-z_1 here.
pub fn embed(u: &[f64]) -> Vec<f64> {
    u.iter()
        .flat_map(|u| [(1.0 - u) / 2.0, (1.0 + u) / 2.0])
        .collect()
}
pub fn contrast_gradient(model: &Model, u: &[f64], depth: usize) -> Vec<f64> {
    grad::gradient(model, &embed(u), depth, 1)
        .chunks_exact(2)
        .map(|g| (g[1] - g[0]) / 2.0)
        .collect()
}
/// Closed depth-one derivative, SM Lemma S1 / `_pre_common.one_step_gradient`.
pub fn one_step_gradient(model: &Model, u: &[f64]) -> Vec<f64> {
    let bd = model.grid.boundary_deficit();
    let p = u.len() as f64;
    assert_eq!(u.len(), model.grid.sites());
    let beta = model.tau / 2.0_f64.sqrt();
    let eb = model.eta * model.nu * bd.iter().sum::<f64>() / p;
    let big_u = u
        .iter()
        .zip(&bd)
        .map(|(u, d)| u + model.eta * scalar_reaction(*u, beta).0 - model.eta * model.nu * d * u)
        .sum::<f64>()
        / p;
    let a = (eb * eb + (big_u - 1.0).powi(2)).sqrt();
    let b = (eb * eb + (big_u + 1.0).powi(2)).sqrt();
    let gap = (a - b) / 2.0_f64.sqrt();
    let first = sigmoid(gap) * ((big_u - 1.0) / a - (big_u + 1.0) / b) / 2.0_f64.sqrt();
    u.iter()
        .zip(bd)
        .map(|(u, d)| {
            first * (1.0 + model.eta * scalar_reaction(*u, beta).1 - model.eta * model.nu * d) / p
        })
        .collect()
}

#[derive(Clone, Debug)]
pub struct Example3 {
    pub model: Model,
    pub epsilon: f64,
    pub c: f64,
    pub mu: f64,
    pub direction: Vec<f64>,
    pub baseline_gradient: Vec<f64>,
    pub a0: f64,
}
impl Default for Example3 {
    fn default() -> Self {
        Self::new(0.001)
    }
}
impl Example3 {
    pub fn new(epsilon: f64) -> Self {
        assert!(epsilon > 0.0 && epsilon < 0.1);
        let model = Model::binary();
        let c = 1.0 / 3.0;
        // Exact depth-one formula makes symmetry-related gradient ties exact.
        let baseline_gradient = one_step_gradient(&model, &[c; 49]);
        let mut order: Vec<_> = (0..49).collect();
        order.sort_by(|a, b| {
            baseline_gradient[*b]
                .total_cmp(&baseline_gradient[*a])
                .then(a.cmp(b))
        });
        let mut direction = vec![-25.0 / 24.0; 49];
        for p in &order[..25] {
            direction[*p] = 1.0;
        }
        let a0 = baseline_gradient
            .iter()
            .zip(&direction)
            .map(|(g, d)| g * d)
            .sum();
        Self {
            model,
            epsilon,
            c,
            mu: c - epsilon / 4.0,
            direction,
            baseline_gradient,
            a0,
        }
    }
    pub fn field(&self, alpha: f64) -> Vec<f64> {
        self.direction
            .iter()
            .map(|d| self.mu + self.epsilon * sigmoid(alpha) * d)
            .collect()
    }
    /// d alpha / d t_opt under ordinary parameter gradient descent.
    pub fn velocity(&self, alpha: f64) -> f64 {
        let s = sigmoid(alpha);
        let g = contrast_gradient(&self.model, &self.field(alpha), 1);
        -self.epsilon
            * s
            * (1.0 - s)
            * g.iter()
                .zip(&self.direction)
                .map(|(g, d)| g * d)
                .sum::<f64>()
    }
    /// Figure time t_hat = epsilon*A0*t_opt, fixed once at the baseline.
    pub fn scaled_velocity(&self, alpha: f64) -> f64 {
        self.velocity(alpha) / (self.epsilon * self.a0)
    }
    /// RK4 at the figure's dt=0.05, horizon=20 (other resolutions also supported).
    pub fn path(&self, dt: f64, count: usize) -> Vec<f64> {
        assert!(dt > 0.0 && dt.is_finite());
        let mut out = vec![0.0];
        for i in 0..count {
            let x = out[i];
            let k1 = self.scaled_velocity(x);
            let k2 = self.scaled_velocity(x + dt * k1 / 2.0);
            let k3 = self.scaled_velocity(x + dt * k2 / 2.0);
            let k4 = self.scaled_velocity(x + dt * k3);
            out.push(x + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0);
        }
        out
    }
    /// Ideal two-bit class-2 vote near c=1/3. Exactly at c, half-to-even
    /// selects level index 2 for both coordinates, hence class 1 wins the tie.
    pub fn ideal_class2_votes(&self, alpha: f64) -> usize {
        self.field(alpha).iter().filter(|u| **u > self.c).count()
    }
}

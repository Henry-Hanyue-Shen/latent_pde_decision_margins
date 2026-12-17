//! Exact two-field reduction, SM Eq. (S1), and Observation 2(a).
use crate::map::Model;

#[derive(Clone, Debug)]
pub struct BinaryState {
    pub s: Vec<f64>,
    pub u: Vec<f64>,
}

/// (v, F_s, F_u) at a site; valid off the simplex as well.
pub fn reaction(s: f64, u: f64, tau: f64) -> (f64, f64, f64) {
    let e = 1.0 - s;
    let r1 = ((e * e + (u - 1.0).powi(2)) / 2.0).sqrt();
    let r2 = ((e * e + (u + 1.0).powi(2)) / 2.0).sqrt();
    let v = (tau * (r2 - r1) / 2.0).tanh() - u;
    (
        v,
        e * (1.0 - (e * e + 3.0 * v * v) / 4.0),
        v * (1.0 - (v * v + 3.0 * e * e) / 4.0),
    )
}

impl BinaryState {
    pub fn from_field(z: &[f64]) -> Self {
        assert_eq!(z.len() % 2, 0);
        Self {
            s: z.chunks_exact(2).map(|p| p[0] + p[1]).collect(),
            u: z.chunks_exact(2).map(|p| p[0] - p[1]).collect(),
        }
    }
    pub fn field(&self) -> Vec<f64> {
        assert_eq!(self.s.len(), self.u.len());
        self.s
            .iter()
            .zip(&self.u)
            .flat_map(|(s, u)| [(s + u) / 2.0, (s - u) / 2.0])
            .collect()
    }
    pub fn step(&self, model: &Model) -> Self {
        assert_eq!((model.classes, model.width), (2, 2));
        assert_eq!(self.s.len(), self.u.len());
        let ls = model.grid.laplacian(&self.s, 1);
        let lu = model.grid.laplacian(&self.u, 1);
        let mut out = self.clone();
        for p in 0..self.s.len() {
            let (_, fs, fu) = reaction(self.s[p], self.u[p], model.tau);
            let rs = -model.nu * ls[p] + fs;
            let ru = -model.nu * lu[p] + fu;
            // Clips belong to class coordinates, never independently to s,u.
            let a = ((self.s[p] + self.u[p]) / 2.0
                + model.eta * ((rs + ru) / 2.0).clamp(-5.0, 5.0))
            .clamp(-3.0, 3.0);
            let b = ((self.s[p] - self.u[p]) / 2.0
                + model.eta * ((rs - ru) / 2.0).clamp(-5.0, 5.0))
            .clamp(-3.0, 3.0);
            out.s[p] = a + b;
            out.u[p] = a - b;
        }
        out
    }
    /// Observation 2(a), valid when the class-coordinate step clips are inactive.
    pub fn deficit_next(&self, model: &Model) -> Vec<f64> {
        let e: Vec<_> = self.s.iter().map(|s| 1.0 - s).collect();
        let le = model.grid.laplacian(&e, 1);
        let bd = model.grid.boundary_deficit();
        (0..e.len())
            .map(|p| {
                let v = reaction(self.s[p], self.u[p], model.tau).0;
                let kappa = 1.0 - (e[p] * e[p] + 3.0 * v * v) / 4.0;
                e[p] - model.eta * model.nu * le[p] - model.eta * kappa * e[p]
                    + model.eta * model.nu * bd[p]
            })
            .collect()
    }
}

/// Positive root of u=tanh(beta*u), for beta>1; zero for beta<=1.
pub fn u_star(beta: f64) -> f64 {
    assert!(beta.is_finite() && beta > 0.0);
    if beta <= 1.0 {
        return 0.0;
    }
    let (mut lo, mut hi) = (f64::EPSILON, 1.0);
    for _ in 0..80 {
        let mid = (lo + hi) / 2.0;
        if (beta * mid).tanh() > mid {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo + hi) / 2.0
}

/// R,R',R'' on the prototype segment, as in `_pre_common.scalar_reaction`.
pub fn scalar_reaction(u: f64, beta: f64) -> (f64, f64, f64) {
    let t = (beta * u).tanh();
    let v = t - u;
    let vp = beta * (1.0 - t * t) - 1.0;
    let vpp = -2.0 * beta * beta * t * (1.0 - t * t);
    (
        v - v * v * v / 4.0,
        (1.0 - 3.0 * v * v / 4.0) * vp,
        (1.0 - 3.0 * v * v / 4.0) * vpp - 1.5 * v * vp * vp,
    )
}

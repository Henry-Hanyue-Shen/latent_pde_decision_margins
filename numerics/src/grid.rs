//! Zero-padded five-point Laplacian, Letter Eq. (1) and Observation 2(a).

#[derive(Clone, Debug)]
pub struct Grid {
    pub rows: usize,
    pub cols: usize,
}

impl Default for Grid {
    fn default() -> Self {
        Self::new(7, 7)
    }
}

impl Grid {
    pub fn new(rows: usize, cols: usize) -> Self {
        assert!(rows > 0 && cols > 0 && rows.checked_mul(cols).is_some());
        Self { rows, cols }
    }
    pub fn sites(&self) -> usize {
        self.rows * self.cols
    }
    /// Neighbors in the Python padded-slice order: up, down, left, right.
    pub fn neighbors(&self, p: usize) -> impl Iterator<Item = usize> {
        assert!(p < self.sites());
        let r = p / self.cols;
        let c = p % self.cols;
        [
            r.checked_sub(1).map(|rr| rr * self.cols + c),
            (r + 1 < self.rows).then_some(p + self.cols),
            c.checked_sub(1).map(|cc| r * self.cols + cc),
            (c + 1 < self.cols).then_some(p + 1),
        ]
        .into_iter()
        .flatten()
    }
    /// Apply `L_D = 4I-W` to a site-major field with `width` coordinates.
    pub fn laplacian(&self, z: &[f64], width: usize) -> Vec<f64> {
        assert!(width > 0);
        assert_eq!(z.len(), self.sites() * width);
        let mut out = vec![0.0; z.len()];
        for p in 0..self.sites() {
            for j in 0..width {
                let sum: f64 = self.neighbors(p).map(|q| z[q * width + j]).sum();
                out[p * width + j] = 4.0 * z[p * width + j] - sum;
            }
        }
        out
    }
    /// `d_partial = L_D 1`; handles degenerate rectangles as well as 7 x 7.
    pub fn boundary_deficit(&self) -> Vec<f64> {
        (0..self.sites())
            .map(|p| (4 - self.neighbors(p).count()) as f64)
            .collect()
    }
}

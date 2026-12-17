//! Empirical estimators for Theorems 5,6 and Corollary 7; SM measurement protocol.
use crate::{csv, quant};
pub const NEAR_TIE_H: f64 = 0.02;
pub const HISTOGRAM_BIN: f64 = 0.001;

#[derive(Clone, Debug)]
pub struct Sample {
    pub margin: f64,
    pub shift: f64,
    pub changed: Option<bool>,
    pub runner_lower: Option<bool>,
}
#[derive(Clone, Debug)]
pub struct Estimates {
    pub count: usize,
    pub near_count: usize,
    pub near_fraction: f64,
    pub rho_zero: f64,
    pub conditional_positive_shift: Option<f64>,
    pub first_order: f64,
    pub q: Option<f64>,
    pub latent_prediction: Option<f64>,
    pub observed_changed: Option<f64>,
    pub crossing_fraction: f64,
}
fn boolean(x: &str) -> Result<bool, String> {
    match x.trim() {
        "1" | "true" | "True" => Ok(true),
        "0" | "false" | "False" => Ok(false),
        _ => Err(format!("invalid boolean {x:?}")),
    }
}
pub fn read_csv(text: &str) -> Result<Vec<Sample>, String> {
    let rows = csv::parse(text)?;
    let header = rows.first().ok_or("empty CSV")?;
    let index = |name: &str| header.iter().position(|s| s.trim() == name);
    let mi = index("m").ok_or("missing m column")?;
    let di = index("D").ok_or("missing D column")?;
    let ci = index("changed");
    let ri = index("runner_lower");
    let mut out = Vec::new();
    for (i, row) in rows.iter().enumerate().skip(1) {
        if row.len() == 1 && row[0].trim().is_empty() {
            continue;
        }
        if row.len() != header.len() {
            return Err(format!("row {}: wrong column count", i + 1));
        }
        let number = |j: usize| -> Result<f64, String> {
            row[j]
                .trim()
                .parse()
                .map_err(|_| format!("row {}: invalid number {:?}", i + 1, row[j]))
        };
        let margin = number(mi)?;
        let shift = number(di)?;
        if !margin.is_finite() || margin < 0.0 || !shift.is_finite() {
            return Err(format!(
                "row {}: m must be finite/nonnegative and D finite",
                i + 1
            ));
        }
        out.push(Sample {
            margin,
            shift,
            changed: ci.map(|j| boolean(&row[j])).transpose()?,
            runner_lower: ri.map(|j| boolean(&row[j])).transpose()?,
        });
    }
    if out.is_empty() {
        return Err("CSV has no data rows".into());
    }
    Ok(out)
}
/// Exact integration of a piecewise-constant histogram density on bins of width
/// 0.001, including the fractional bin containing Delta. Normalized by all sites.
pub fn histogram_integral(samples: &[Sample], spacing: f64) -> f64 {
    assert!(!samples.is_empty() && spacing > 0.0 && spacing.is_finite());
    let mut bins = vec![0usize; (spacing / HISTOGRAM_BIN).ceil() as usize];
    for s in samples {
        let j = (s.margin / HISTOGRAM_BIN).floor() as usize;
        if j < bins.len() {
            bins[j] += 1;
        }
    }
    bins.iter()
        .enumerate()
        .map(|(j, n)| {
            let a = j as f64 * HISTOGRAM_BIN;
            let b = ((j + 1) as f64 * HISTOGRAM_BIN).min(spacing);
            *n as f64 / (samples.len() as f64 * HISTOGRAM_BIN)
                * ((b - a) - (b * b - a * a) / (2.0 * spacing))
        })
        .sum()
}
pub fn estimate(samples: &[Sample], bits: u32) -> Estimates {
    assert!(!samples.is_empty());
    assert!(samples
        .iter()
        .all(|s| s.margin.is_finite() && s.margin >= 0.0 && s.shift.is_finite()));
    let n = samples.len();
    let near: Vec<_> = samples.iter().filter(|s| s.margin <= NEAR_TIE_H).collect();
    let near_count = near.len();
    let sum: f64 = near.iter().map(|s| s.shift.max(0.0)).sum();
    let conditional_positive_shift = (near_count > 0).then(|| sum / near_count as f64);
    let q = if near_count > 0 && near.iter().all(|s| s.runner_lower.is_some()) {
        Some(
            near.iter().filter(|s| s.runner_lower == Some(true)).count() as f64 / near_count as f64,
        )
    } else {
        None
    };
    let observed_changed = if samples.iter().all(|s| s.changed.is_some()) {
        Some(samples.iter().filter(|s| s.changed == Some(true)).count() as f64 / n as f64)
    } else {
        None
    };
    let near_fraction = near_count as f64 / n as f64;
    Estimates {
        count: n,
        near_count,
        near_fraction,
        rho_zero: near_fraction / NEAR_TIE_H,
        conditional_positive_shift,
        first_order: sum / (n as f64 * NEAR_TIE_H),
        q,
        latent_prediction: q.map(|q| q * histogram_integral(samples, quant::delta(bits))),
        observed_changed,
        crossing_fraction: samples.iter().filter(|s| s.shift > s.margin).count() as f64 / n as f64,
    }
}
/// Delta b, a bit saving (not the latent spacing Delta_b). CP=0 gives +infinity.
pub fn bits_saved(identity: f64, pde: f64) -> f64 {
    assert!(identity.is_finite() && identity > 0.0 && pde.is_finite() && pde >= 0.0);
    (identity / pde).log2()
}

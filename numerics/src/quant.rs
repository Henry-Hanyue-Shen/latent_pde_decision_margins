//! Float64 versions of `waq_eval.py`, with torch.round's half-to-even rule.

fn levels(bits: u32) -> f64 {
    assert!((1..=32).contains(&bits));
    ((1_u64 << bits) - 1) as f64
}

/// Latent level spacing, Letter Observation 4 and Theorem 5.
pub fn delta(bits: u32) -> f64 {
    2.0 / levels(bits)
}
pub fn qlat(x: f64, bits: u32) -> f64 {
    let m = levels(bits);
    // Arithmetic order deliberately identical to the Python implementation.
    ((x.clamp(-1.0, 1.0) + 1.0) / 2.0 * m).round_ties_even() / m * 2.0 - 1.0
}
/// Unsigned, per-tensor activation quantization. r=0 reproduces Python NaNs.
pub fn qa(x: f64, bits: u32, range: f64) -> f64 {
    assert!(range.is_finite() && range >= 0.0);
    let s = range / levels(bits);
    (x.clamp(0.0, range) / s).round_ties_even() * s
}
/// Symmetric weights: contiguous output channels with `channel_size` elements.
pub fn qw(weights: &[f64], bits: u32, channel_size: usize) -> Vec<f64> {
    assert!((2..=32).contains(&bits) && channel_size > 0);
    assert_eq!(weights.len() % channel_size, 0);
    assert!(weights.iter().all(|x| x.is_finite()));
    let m = levels(bits - 1);
    weights
        .chunks_exact(channel_size)
        .flat_map(|channel| {
            let s = (channel.iter().map(|x| x.abs()).fold(0.0, f64::max) / m).max(1e-12);
            channel
                .iter()
                .map(move |x| (x / s).round_ties_even().clamp(-m, m) * s)
        })
        .collect()
}

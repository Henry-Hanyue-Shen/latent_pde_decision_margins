//! Observation 4: strict site/vote tests and the exact tie-aware image radius.

pub fn winner(counts: &[usize]) -> usize {
    assert!(!counts.is_empty());
    let mut c = 0;
    for j in 1..counts.len() {
        if counts[j] > counts[c] {
            c = j;
        }
    }
    c
}
/// Requires both latent fields in [-1,1] for the quantization error bound.
pub fn site_certified(margin: f64, spacing: f64, epsilon: f64) -> bool {
    assert!(margin.is_finite() && spacing.is_finite() && epsilon.is_finite());
    assert!(margin >= 0.0 && spacing >= 0.0 && epsilon >= 0.0);
    margin > spacing + 2.0 * epsilon
}
pub fn plurality_certified(counts: &[usize], uncertain: usize) -> bool {
    assert!(counts.len() >= 2);
    let c = winner(counts);
    let lead = counts[c]
        - (0..counts.len())
            .filter(|j| *j != c)
            .map(|j| counts[j])
            .max()
            .unwrap();
    uncertain <= (lead.saturating_sub(1)) / 2 && lead > 0
}
pub fn thresholds(counts: &[usize]) -> Vec<usize> {
    assert!(counts.len() >= 2 && counts.iter().sum::<usize>() > 0);
    let c = winner(counts);
    (0..counts.len())
        .map(|j| {
            if j == c {
                0
            } else {
                counts[c] - counts[j] + usize::from(j > c)
            }
        })
        .collect()
}
/// Minimum number of suitable single-site label changes to change the image.
pub fn radius(counts: &[usize]) -> usize {
    let c = winner(counts);
    thresholds(counts)
        .into_iter()
        .enumerate()
        .filter(|(j, _)| *j != c)
        .map(|(_, t)| t.div_ceil(2))
        .min()
        .unwrap()
}
/// Exact iff criterion with d_j = target_j - original_j (SM proof of Prop. 4(c)).
pub fn survives(counts: &[usize], target: &[usize]) -> bool {
    assert_eq!(counts.len(), target.len());
    assert_eq!(counts.iter().sum::<usize>(), target.iter().sum::<usize>());
    let c = winner(counts);
    let theta = thresholds(counts);
    let dc = target[c] as i128 - counts[c] as i128;
    (0..counts.len())
        .filter(|j| *j != c)
        .all(|j| target[j] as i128 - counts[j] as i128 - dc < theta[j] as i128)
}

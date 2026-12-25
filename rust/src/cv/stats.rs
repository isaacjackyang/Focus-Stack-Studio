//! Sums, percentiles and medians.

use rayon::prelude::*;

/// Adds up in fixed blocks, so that the result does not depend on the number of processors.
pub fn sum(v: &[f32]) -> f64 {
    let parts: Vec<f64> = v.par_chunks(1 << 14).map(|c| c.iter().map(|v| f64::from(*v)).sum()).collect();
    parts.iter().sum()
}

/// Percentiles with linear interpolation between the neighbours. An empty slice gives zeros.
pub fn percentiles<const N: usize>(v: &[f32], q: [f64; N]) -> [f32; N] {
    if v.is_empty() {
        return [0.0; N];
    }
    let mut v = v.to_vec();
    q.map(|q| {
        let at = q / 100.0 * (v.len() - 1) as f64;
        let (i, t) = (at.floor() as usize, at.fract());
        let (_, lo, above) = v.select_nth_unstable_by(i, f32::total_cmp);
        let lo = f64::from(*lo);
        if t == 0.0 {
            return lo as f32;
        }
        let hi = f64::from(above.iter().copied().fold(f32::INFINITY, f32::min));
        (lo + (hi - lo) * t) as f32
    })
}

pub fn percentile(v: &[f32], q: f64) -> f32 {
    percentiles(v, [q])[0]
}

pub fn median(v: &[f32]) -> f32 {
    percentile(v, 50.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_interpolate() {
        let v = [4.0, 1.0, 3.0, 2.0];
        assert_eq!(percentiles(&v, [0.0, 50.0, 90.0, 100.0]), [1.0, 2.5, 3.7, 4.0]);
        assert_eq!(percentile(&[7.0], 33.0), 7.0);
        assert_eq!(percentile(&[], 33.0), 0.0);
        assert_eq!(median(&[5.0, 1.0, 2.0]), 2.0);
    }
}

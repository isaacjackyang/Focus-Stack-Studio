//! How much of the detail of a frame is only noise.

use crate::cv::{Mat, Plane, stats};

const TONES: usize = 16;

/// The mean square of the noise in the finest details, for dark to bright places.
#[derive(Clone, Debug)]
pub struct Noise {
    tones: [f32; TONES],
}

impl Noise {
    /// Looks for the places with the least detail: only noise is left there. `energy` is the mean
    /// square of the finest details and `gray` the brightness of the same places.
    pub fn measure(energy: &Plane, gray: &Plane, cover: &Plane) -> Self {
        let mut groups = vec![vec![]; TONES];
        // a sample is enough; the step has no common factor with usual widths
        let step = (energy.data.len() / 200_000).max(1) | 1;
        for ((e, g), c) in energy.data.iter().zip(&gray.data).zip(&cover.data).step_by(step) {
            if *c > 0.99 {
                groups[tone(*g) as usize].push(*e);
            }
        }
        let tones = std::array::from_fn(|i| {
            if groups[i].len() < 200 { f32::NAN } else { stats::percentile(&groups[i], 10.0) }
        });
        Noise { tones }
    }

    /// Joins what was measured in all frames. Places without detail in one frame may have it in
    /// another, so the lowest numbers are the right ones.
    pub fn join(all: &[Noise], least: f32) -> Self {
        let mut tones: [f32; TONES] = std::array::from_fn(|k| {
            let known: Vec<f32> = all.iter().map(|n| n.tones[k]).filter(|v| v.is_finite()).collect();
            if known.is_empty() { f32::NAN } else { stats::percentile(&known, 10.0) }
        });
        // tones that never occur without detail stand out from their neighbours
        let known: Vec<f32> = tones.iter().copied().filter(|v| v.is_finite()).collect();
        let usual = if known.is_empty() { least } else { stats::percentile(&known, 25.0) };
        for t in &mut tones {
            *t = if t.is_finite() { t.clamp(usual * 0.25, usual * 6.0) } else { usual }.max(least);
        }
        Noise { tones }
    }

    pub fn at(&self, gray: f32) -> f32 {
        let t = tone(gray);
        let i = (t as usize).min(TONES - 2);
        let f = (t - i as f32 - 0.5).clamp(0.0, 1.0);
        self.tones[i] + (self.tones[i + 1] - self.tones[i]) * f
    }
}

fn tone(gray: f32) -> f32 {
    (gray * TONES as f32).clamp(0.0, TONES as f32 - 0.01)
}

/// How strong white noise of the strength 1 is in the details of every level of a pyramid.
pub fn of_levels(levels: usize) -> Vec<f32> {
    let n = 256.max(1 << (levels + 3)).min(1024);
    let mut seed = 0x1234_5678_9abc_def1u64;
    let mut random = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    let mut image: Mat<f32> = Mat::from_vec(n, n, 1, (0..n * n).map(|_| random() * 12f32.sqrt()).collect());
    let mut out: Vec<f32> = vec![];
    for _ in 0..levels {
        if image.w < 32 {
            // from here on it falls by four with every level
            out.push(out.last().map_or(1.0, |v| v / 4.0));
            continue;
        }
        let small = crate::cv::pyramid::down(&image);
        let soft = crate::cv::pyramid::up(&small, image.w, image.h);
        let detail = Plane::build(image.w, image.h, |i| (image.data[i] - soft.data[i]).powi(2));
        out.push(detail.mean() as f32);
        image = small;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_falls_from_level_to_level() {
        let levels = of_levels(7);
        assert!((0.8..1.0).contains(&levels[0]), "{levels:?}");
        for pair in levels.windows(2) {
            assert!((0.04..0.4).contains(&(pair[1] / pair[0])), "{levels:?}");
        }
    }

    #[test]
    fn finds_the_noise_beside_the_detail() {
        let energy = Mat::build(200, 200, |i| if i % 200 < 60 { 1e-4 } else { 0.3 });
        let gray = Mat::filled(200, 200, 1, 0.4);
        let noise = Noise::join(&[Noise::measure(&energy, &gray, &Mat::filled(200, 200, 1, 1.0))], 1e-9);
        assert!((noise.at(0.4) - 1e-4).abs() < 1e-6 && (noise.at(0.9) - 1e-4).abs() < 1e-6);
    }
}

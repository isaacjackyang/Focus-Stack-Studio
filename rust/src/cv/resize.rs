//! Changing the size of images.

use super::Mat;
use rayon::prelude::*;

/// Source pixels and their weights for every pixel of the result, along one axis.
struct Taps {
    first: Vec<usize>,
    index: Vec<usize>,
    weight: Vec<f32>,
}

impl Taps {
    fn new(from: usize, to: usize) -> Self {
        let mut taps = Taps { first: vec![0], index: vec![], weight: vec![] };
        let scale = from as f64 / to as f64;
        let last = from as isize - 1;
        for x in 0..to {
            let mut add = |i: isize, w: f64| {
                if w > 1e-6 {
                    taps.index.push(i.clamp(0, last) as usize);
                    taps.weight.push(w as f32);
                }
            };
            if scale > 1.0 {
                // the mean of the covered area
                let (a, b) = (x as f64 * scale, (x + 1) as f64 * scale);
                for i in a.floor() as isize..b.ceil() as isize {
                    let covered = b.min(i as f64 + 1.0) - a.max(i as f64);
                    add(i, covered / scale);
                }
            } else {
                let centre = (x as f64 + 0.5) * scale - 0.5;
                let i = centre.floor();
                add(i as isize, 1.0 - (centre - i));
                add(i as isize + 1, centre - i);
            }
            taps.first.push(taps.index.len());
        }
        taps
    }

    fn of(&self, x: usize) -> impl Iterator<Item = (usize, f32)> + '_ {
        let range = self.first[x]..self.first[x + 1];
        self.index[range.clone()].iter().copied().zip(self.weight[range].iter().copied())
    }
}

/// Takes the mean of the covered area for smaller images and lines between the pixels for larger
/// ones.
pub fn resize(src: &Mat<f32>, w: usize, h: usize) -> Mat<f32> {
    if src.size() == (w, h) {
        return src.clone();
    }
    let c = src.c;
    let (across, down) = (Taps::new(src.w, w), Taps::new(src.h, h));
    let mut out = Mat::new(w, h, c);
    out.par_rows().for_each_init(
        || vec![0.0f32; src.w * c],
        |line, (y, out)| {
            line.fill(0.0);
            for (from, weight) in down.of(y) {
                for (o, v) in line.iter_mut().zip(src.row(from)) {
                    *o += v * weight;
                }
            }
            for (x, o) in out.chunks_exact_mut(c).enumerate() {
                for (i, w) in across.of(x) {
                    for (o, v) in o.iter_mut().zip(&line[i * c..]) {
                        *o += v * w;
                    }
                }
            }
        },
    );
    out
}

/// The size that has this longest side, never larger than before.
pub fn fit(w: usize, h: usize, longest: usize) -> (usize, usize) {
    let factor = (longest as f64 / w.max(h) as f64).min(1.0);
    let size = |n: usize| ((n as f64 * factor).round() as usize).max(1);
    (size(w), size(h))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_flat_image_stays_flat_and_the_mean_is_kept() {
        let flat = Mat::filled(37, 23, 3, 0.7f32);
        for (w, h) in [(18, 11), (90, 51), (37, 60), (5, 23)] {
            let out = resize(&flat, w, h);
            assert_eq!((out.w, out.h, out.c), (w, h, 3));
            assert!(out.data.iter().all(|v| (*v - 0.7).abs() < 1e-5), "{w} x {h}");
        }
        let ramp = Mat::build(40, 30, |i| i as f32);
        assert!((resize(&ramp, 7, 9).mean() - ramp.mean()).abs() < 0.01);
        assert_eq!(fit(4000, 3000, 1000), (1000, 750));
        assert_eq!(fit(400, 300, 1000), (400, 300));
    }
}

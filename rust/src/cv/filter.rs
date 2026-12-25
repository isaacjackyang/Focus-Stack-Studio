//! Blurring and derivatives.

use super::{Border, Mat};
use rayon::prelude::*;

/// `out += k * (a + b)`
fn add_pair(out: &mut [f32], a: &[f32], b: &[f32], k: f32) {
    #[inline(always)]
    fn run(out: &mut [f32], a: &[f32], b: &[f32], k: f32) {
        for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
            *o += k * (a + b);
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        fn wide(out: &mut [f32], a: &[f32], b: &[f32], k: f32) {
            run(out, a, b, k);
        }
        if is_x86_feature_detected!("avx2") {
            // SAFETY: the processor has AVX2, this was just checked. The result is the same.
            return unsafe { wide(out, a, b, k) };
        }
    }
    run(out, a, b, k);
}

/// The half of a symmetric kernel that starts in the middle.
fn gaussian_kernel(size: usize, sigma: f64) -> Vec<f64> {
    let half: Vec<f64> = (0..=size / 2).map(|i| (-((i * i) as f64) / (2.0 * sigma * sigma)).exp()).collect();
    let sum = half[0] + 2.0 * half[1..].iter().sum::<f64>();
    half.iter().map(|v| v / sum).collect()
}

/// Convolution with a symmetric kernel in both directions, `half` starts in the middle.
pub fn symmetric(src: &Mat<f32>, half: &[f32], border: Border) -> Mat<f32> {
    let (w, h, c, r) = (src.w, src.h, src.c, half.len() - 1);
    let mut across = Mat::new(w, h, c);
    let at = |i: isize, n: usize| border.index(i, n);
    across.par_rows().for_each_init(
        || vec![0.0f32; (w + 2 * r) * c],
        |padded, (y, out)| {
            let row = src.row(y);
            padded[r * c..(r + w) * c].copy_from_slice(row);
            for x in (0..r).chain(r + w..w + 2 * r) {
                let from = at(x as isize - r as isize, w);
                for k in 0..c {
                    padded[x * c + k] = from.map_or(0.0, |s| row[s * c + k]);
                }
            }
            for (o, v) in out.iter_mut().zip(row) {
                *o = v * half[0];
            }
            for (i, k) in half.iter().enumerate().skip(1) {
                add_pair(out, &padded[(r - i) * c..], &padded[(r + i) * c..], *k);
            }
        },
    );
    let zeros = vec![0.0f32; w * c];
    let mut out = Mat::new(w, h, c);
    out.par_rows().for_each(|(y, out)| {
        for (o, v) in out.iter_mut().zip(across.row(y)) {
            *o = v * half[0];
        }
        for (i, k) in half.iter().enumerate().skip(1) {
            let row = |y: isize| at(y, h).map_or(&zeros[..], |y| across.row(y));
            add_pair(out, row(y as isize - i as isize), row((y + i) as isize), *k);
        }
    });
    out
}

/// Gaussian blur of numbers, the kernel reaches four sigma.
pub fn gaussian(src: &Mat<f32>, sigma: f64) -> Mat<f32> {
    gaussian_border(src, sigma, Border::Reflect101)
}

pub fn gaussian_border(src: &Mat<f32>, sigma: f64, border: Border) -> Mat<f32> {
    let size = (sigma * 8.0 + 1.0).round_ties_even() as usize | 1;
    let half: Vec<f32> = gaussian_kernel(size, sigma).iter().map(|v| *v as f32).collect();
    symmetric(src, &half, border)
}

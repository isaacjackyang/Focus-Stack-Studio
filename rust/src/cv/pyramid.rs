//! Image pyramids: every level has half the size of the one before.

use super::{Border, Mat};
use rayon::prelude::*;

/// Blurs and drops every second row and column.
pub fn down(src: &Mat<f32>) -> Mat<f32> {
    let (w, h, c) = (src.w.div_ceil(2), src.h.div_ceil(2), src.c);
    let index = |i: isize, n: usize| Border::Reflect101.index(i, n).unwrap_or(0);
    let columns: Vec<[usize; 5]> =
        (0..w).map(|x| std::array::from_fn(|k| index((2 * x + k) as isize - 2, src.w) * c)).collect();
    let mut across = Mat::new(w, src.h, c);
    across.par_rows().for_each(|(y, out)| {
        let row = src.row(y);
        for (o, at) in out.chunks_exact_mut(c).zip(&columns) {
            for (k, o) in o.iter_mut().enumerate() {
                let v = at.map(|i| row[i + k]);
                *o = v[2] * 6.0 + (v[1] + v[3]) * 4.0 + v[0] + v[4];
            }
        }
    });
    let mut out = Mat::new(w, h, c);
    out.par_rows().for_each(|(y, out)| {
        let r: [&[f32]; 5] = std::array::from_fn(|k| across.row(index((2 * y + k) as isize - 2, src.h)));
        for (i, o) in out.iter_mut().enumerate() {
            *o = (r[2][i] * 6.0 + (r[1][i] + r[3][i]) * 4.0 + r[0][i] + r[4][i]) * (1.0 / 256.0);
        }
    });
    out
}

/// The opposite of `down`: `w` and `h` are the size of the level before.
pub fn up(src: &Mat<f32>, w: usize, h: usize) -> Mat<f32> {
    let c = src.c;
    // before the first pixel comes the second one, after the last pixel comes the last one again
    let before = |i: usize, n: usize| if i == 0 { 1.min(n - 1) } else { i - 1 };
    let after = |i: usize, n: usize| (i + 1).min(n - 1);
    let mut across = Mat::new(w, src.h, c);
    across.par_rows().for_each(|(y, out)| {
        let row = src.row(y);
        for (x, o) in out.chunks_exact_mut(c).enumerate() {
            let i = (x / 2).min(src.w - 1);
            for (k, o) in o.iter_mut().enumerate() {
                let at = |i: usize| row[i * c + k];
                *o = if x % 2 == 0 {
                    at(before(i, src.w)) + at(i) * 6.0 + at(after(i, src.w))
                } else {
                    (at(i) + at(after(i, src.w))) * 4.0
                };
            }
        }
    });
    let mut out = Mat::new(w, h, c);
    out.par_rows().for_each(|(y, out)| {
        let i = (y / 2).min(src.h - 1);
        let (a, b, d) = (across.row(before(i, src.h)), across.row(i), across.row(after(i, src.h)));
        for (k, o) in out.iter_mut().enumerate() {
            *o = if y % 2 == 0 { a[k] + b[k] * 6.0 + d[k] } else { (b[k] + d[k]) * 4.0 } * (1.0 / 64.0);
        }
    });
    out
}

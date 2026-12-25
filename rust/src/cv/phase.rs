//! Finds how far an image is shifted against another one, from the phases of their frequencies.

use super::Plane;
use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::cell::RefCell;
use std::sync::Arc;

/// A window that fades out towards the edges.
pub fn fade_window(w: usize, h: usize) -> Plane {
    let wave = |i: usize, n: usize| (std::f64::consts::PI * i as f64 / (n as f64 - 1.0)).sin().max(0.0);
    Plane::build(w, h, |i| (wave(i % w, w) * wave(i / w, h)) as f32)
}

/// The next number that only has the factors 2, 3 and 5: the transform is fast for it.
fn fast_size(n: usize) -> usize {
    (n..)
        .find(|n| {
            let mut n = *n;
            for f in [2, 3, 5] {
                while n % f == 0 {
                    n /= f;
                }
            }
            n == 1
        })
        .expect("there is always a power of two")
}

#[derive(Default)]
struct Work {
    planner: Option<FftPlanner<f32>>,
    data: Vec<Complex32>,
    turned: Vec<Complex32>,
    scratch: Vec<Complex32>,
}

fn lines(fft: &Arc<dyn Fft<f32>>, data: &mut [Complex32], scratch: &mut Vec<Complex32>) {
    let need = fft.get_inplace_scratch_len();
    if scratch.len() < need {
        scratch.resize(need, Complex32::default());
    }
    fft.process_with_scratch(data, scratch);
}

fn turn(from: &[Complex32], to: &mut Vec<Complex32>, w: usize) {
    let h = from.len() / w;
    to.clear();
    to.reserve(from.len());
    for x in 0..w {
        to.extend((0..h).map(|y| from[y * w + x]));
    }
}

/// The shift (x, y) that leads from `a` to `b`, and how clear it is (about 0 to 1).
pub fn shift(a: &Plane, b: &Plane) -> (f64, f64, f64) {
    thread_local!(static WORK: RefCell<Work> = RefCell::default());
    WORK.with_borrow_mut(|work| shift_with(a, b, work))
}

fn shift_with(a: &Plane, b: &Plane, work: &mut Work) -> (f64, f64, f64) {
    let (w, h) = (fast_size(a.w), fast_size(a.h));
    let Work { planner, data, turned, scratch } = work;
    let planner = planner.get_or_insert_with(FftPlanner::new);
    // both images are real: one transform is enough for them, as real and imaginary part
    data.clear();
    data.resize(w * h, Complex32::default());
    for y in 0..a.h {
        for ((o, a), b) in data[y * w..].iter_mut().zip(a.row(y)).zip(b.row(y)) {
            *o = Complex32::new(*a, *b);
        }
    }
    lines(&planner.plan_fft_forward(w), data, scratch);
    turn(data, turned, w);
    lines(&planner.plan_fft_forward(h), turned, scratch);

    // the result needs only the direction of `a * conj(b)`; column x is at x * h now
    data.clear();
    data.resize(w * h, Complex32::default());
    for x in 0..w {
        for y in 0..h {
            let z = turned[x * h + y];
            let m = turned[(w - x) % w * h + (h - y) % h].conj();
            let a = (z + m) * 0.5;
            let b = (z - m) * Complex32::new(0.0, -0.5);
            let p = a * b.conj();
            let size = p.norm();
            data[x * h + y] = p * (size / (size * size + f32::EPSILON));
        }
    }
    lines(&planner.plan_fft_inverse(h), data, scratch);
    turn(data, turned, h);
    lines(&planner.plan_fft_inverse(w), turned, scratch);

    // the highest place, with no shift in the middle
    let (cx, cy) = (w / 2, h / 2);
    let at = |x: usize, y: usize| turned[(y + h - cy) % h * w + (x + w - cx) % w].re;
    let (mut px, mut py, mut top) = (0, 0, f32::MIN);
    for y in 0..h {
        for x in 0..w {
            let v = at(x, y);
            if v > top {
                (px, py, top) = (x, y, v);
            }
        }
    }
    let (mut sum, mut sx, mut sy) = (0.0f64, 0.0f64, 0.0f64);
    for y in py.saturating_sub(2)..=(py + 2).min(h - 1) {
        for x in px.saturating_sub(2)..=(px + 2).min(w - 1) {
            let v = f64::from(at(x, y));
            sum += v;
            sx += v * x as f64;
            sy += v * y as f64;
        }
    }
    // OpenCV takes w / 2.0 as the middle and so finds half a pixel too much for odd sizes
    let response = sum / (w * h) as f64;
    let sum = if sum == 0.0 { f64::EPSILON } else { sum };
    (cx as f64 - sx / sum, cy as f64 - sy / sum, response)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cv::filter::gaussian;

    /// A cut out of blurred noise.
    fn scene(w: usize, h: usize, x: usize, y: usize) -> Plane {
        let mut seed = 7u32;
        let noise = (0..160 * 160).map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as f32 / 65536.0
        });
        let all = gaussian(&Plane::from_vec(160, 160, 1, noise.collect()), 1.2).crop(10 + x, 10 + y, w, h);
        let window = fade_window(w, h);
        Plane::build(w, h, |i| (all.data[i] - 0.5) * window.data[i])
    }

    #[test]
    fn equal_images_are_not_shifted() {
        // 44 is filled up to 45, an odd size
        for n in [44, 45, 60, 74, 108] {
            let a = scene(n, n, 0, 0);
            let (x, y, response) = shift(&a, &a);
            assert!(x.abs() < 1e-3 && y.abs() < 1e-3, "{n}: {x} {y}");
            assert!(response > 0.5, "{response}");
        }
    }

    #[test]
    fn finds_the_direction_of_a_shift() {
        let (x, y, _) = shift(&scene(100, 80, 3, 0), &scene(100, 80, 0, 2));
        assert!((x - 3.0).abs() < 0.6 && (y + 2.0).abs() < 0.6, "{x} {y}");
    }

    #[test]
    fn fast_sizes() {
        assert_eq!([44, 46, 58, 97, 108, 121].map(fast_size), [45, 48, 60, 100, 108, 125]);
    }
}

//! Moving the pixels of an image.

use super::{Border, Mat, Plane, Rgb};
use rayon::prelude::*;
use std::sync::LazyLock;

/// Tells for every place of the result where to read in a frame.
///
/// Places are measured from the middle of the image, half of its longer side is 1. So the same pose
/// holds for every size of the same frame. The matrix moves, turns and zooms. The other numbers are
/// what a lens adds that moves as a whole to focus, as in a phone. They are all small:
///
/// - `bend`, `bend4`: the zoom changes with the distance from the middle, by `r²` and `r⁴`
/// - `tilt`: the zoom changes from one side to the other, the camera was tilted
/// - `lean`: together with `tilt`, the axis of the lens does not go through the middle
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub m: [[f64; 3]; 2],
    pub bend: f64,
    pub bend4: f64,
    pub tilt: [f64; 2],
    pub lean: [f64; 2],
}

/// How many numbers a pose has.
pub const NUMBERS: usize = 12;

impl Pose {
    pub const IDENTITY: Pose = Pose::matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);

    pub const fn matrix(m: [[f64; 3]; 2]) -> Self {
        Pose { m, bend: 0.0, bend4: 0.0, tilt: [0.0; 2], lean: [0.0; 2] }
    }

    pub fn zoom(scale: f64) -> Self {
        Pose::matrix([[scale, 0.0, 0.0], [0.0, scale, 0.0]])
    }

    pub fn moved(mut self, u: f64, v: f64) -> Self {
        self.m[0][2] += u;
        self.m[1][2] += v;
        self
    }

    /// All numbers. The place that is read depends linearly on them.
    pub fn numbers(&self) -> [f64; NUMBERS] {
        let ([a, b], t, l) = (self.m, self.tilt, self.lean);
        [a[0], a[1], a[2], b[0], b[1], b[2], self.bend, self.bend4, t[0], t[1], l[0], l[1]]
    }

    pub fn from_numbers(n: [f64; NUMBERS]) -> Self {
        Pose {
            m: [[n[0], n[1], n[2]], [n[3], n[4], n[5]]],
            bend: n[6],
            bend4: n[7],
            tilt: [n[8], n[9]],
            lean: [n[10], n[11]],
        }
    }

    fn is_matrix(&self) -> bool {
        self.numbers()[6..].iter().all(|n| *n == 0.0)
    }

    #[inline(always)]
    pub fn at(&self, u: f64, v: f64) -> (f64, f64) {
        let (m, r2) = (&self.m, u * u + v * v);
        let grow = r2 * (self.bend + r2 * self.bend4) + self.tilt[0] * u + self.tilt[1] * v;
        (
            m[0][0] * u + m[0][1] * v + m[0][2] + grow * u + self.lean[0] * r2,
            m[1][0] * u + m[1][1] * v + m[1][2] + grow * v + self.lean[1] * r2,
        )
    }

    /// First `other`, then this one. Exact for matrices, otherwise the pose that comes closest,
    /// which is about a tenth of a pixel away in a picture of 4000 pixels.
    pub fn after(&self, other: &Pose) -> Pose {
        if self.is_matrix() && other.is_matrix() {
            let (a, b) = (&self.m, &other.m);
            let mut m = [[0.0; 3]; 2];
            for i in 0..2 {
                for j in 0..3 {
                    m[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + if j == 2 { a[i][2] } else { 0.0 };
                }
            }
            return Pose::matrix(m);
        }
        Pose::through(|u, v| {
            let (x, y) = other.at(u, v);
            ((u, v), self.at(x, y))
        })
    }

    pub fn inverse(&self) -> Pose {
        if self.is_matrix() {
            let m = &self.m;
            let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
            let (a, b, c, d) = (m[1][1] / det, -m[0][1] / det, -m[1][0] / det, m[0][0] / det);
            let shift = [-(a * m[0][2] + b * m[1][2]), -(c * m[0][2] + d * m[1][2])];
            return Pose::matrix([[a, b, shift[0]], [c, d, shift[1]]]);
        }
        Pose::through(|u, v| (self.at(u, v), (u, v)))
    }

    /// The pose that leads best from the first to the second place of every pair (least squares).
    fn through(pair: impl Fn(f64, f64) -> ((f64, f64), (f64, f64))) -> Pose {
        const N: isize = 6;
        let mut a = [[0.0f64; NUMBERS + 1]; NUMBERS];
        for i in -N..=N {
            for j in -N..=N {
                let (x, y) = (i as f64 / N as f64, j as f64 / N as f64);
                // no picture reaches farther than this from its middle
                if x * x + y * y > 1.7 {
                    continue;
                }
                let ((u, v), to) = pair(x, y);
                let r2 = u * u + v * v;
                let rows = [
                    [u, v, 1.0, 0.0, 0.0, 0.0, u * r2, u * r2 * r2, u * u, u * v, r2, 0.0],
                    [0.0, 0.0, 0.0, u, v, 1.0, v * r2, v * r2 * r2, u * v, v * v, 0.0, r2],
                ];
                for (row, wanted) in rows.iter().zip([to.0, to.1]) {
                    for p in 0..NUMBERS {
                        for q in 0..NUMBERS {
                            a[p][q] += row[p] * row[q];
                        }
                        a[p][NUMBERS] += row[p] * wanted;
                    }
                }
            }
        }
        // the matrix is symmetric and positive: no pivoting is needed
        for i in 0..NUMBERS {
            let row = a[i];
            for r in 0..NUMBERS {
                if r != i {
                    let f = a[r][i] / row[i];
                    for k in i..=NUMBERS {
                        a[r][k] -= f * row[k];
                    }
                }
            }
        }
        Pose::from_numbers(std::array::from_fn(|i| a[i][NUMBERS] / a[i][i]))
    }

    /// The mean enlargement.
    pub fn scale(&self) -> f64 {
        let m = &self.m;
        (m[0][0] * m[1][1] - m[0][1] * m[1][0]).abs().sqrt()
    }

    /// The pose in pixels, for images of this size.
    pub fn pixels(&self, w: usize, h: usize) -> PixelPose {
        PixelPose { pose: *self, grid: Grid::new(w, h) }
    }
}

/// Converts between pixels and the measures of a pose.
#[derive(Clone, Copy, Debug)]
pub struct Grid {
    pub cx: f64,
    pub cy: f64,
    pub unit: f64,
}

impl Grid {
    pub fn new(w: usize, h: usize) -> Self {
        Grid { cx: (w as f64 - 1.0) * 0.5, cy: (h as f64 - 1.0) * 0.5, unit: w.max(h) as f64 * 0.5 }
    }

    #[inline(always)]
    pub fn from_pixel(&self, x: f64, y: f64) -> (f64, f64) {
        ((x - self.cx) / self.unit, (y - self.cy) / self.unit)
    }

    #[inline(always)]
    pub fn to_pixel(&self, u: f64, v: f64) -> (f64, f64) {
        (u * self.unit + self.cx, v * self.unit + self.cy)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PixelPose {
    pose: Pose,
    grid: Grid,
}

impl PixelPose {
    #[inline(always)]
    pub fn at(&self, x: f64, y: f64) -> (f64, f64) {
        let (u, v) = self.grid.from_pixel(x, y);
        let (u, v) = self.pose.at(u, v);
        self.grid.to_pixel(u, v)
    }
}

/// Reads all channels between four pixels. Outside of the image are zeros.
#[inline(always)]
pub fn bilinear<const C: usize>(src: &Mat<f32>, x: f64, y: f64) -> [f32; C] {
    let (fx, fy) = (x.floor(), y.floor());
    let (tx, ty) = ((x - fx) as f32, (y - fy) as f32);
    let (ix, iy) = (fx as isize, fy as isize);
    let (w, h) = (src.w as isize, src.h as isize);
    let mut out = [0.0; C];
    if ix >= 0 && iy >= 0 && ix + 1 < w && iy + 1 < h {
        let i = (iy as usize * src.w + ix as usize) * C;
        let (above, below) = (&src.data[i..i + 2 * C], &src.data[i + src.w * C..i + (src.w + 2) * C]);
        for (k, o) in out.iter_mut().enumerate() {
            let a = above[k] + (above[k + C] - above[k]) * tx;
            let b = below[k] + (below[k + C] - below[k]) * tx;
            *o = a + (b - a) * ty;
        }
        return out;
    }
    for (dx, dy, weight) in [(0, 0, (1.0 - tx) * (1.0 - ty)), (1, 0, tx * (1.0 - ty)), (0, 1, (1.0 - tx) * ty), (1, 1, tx * ty)] {
        let (x, y) = (ix.saturating_add(dx), iy.saturating_add(dy));
        if (0..w).contains(&x) && (0..h).contains(&y) {
            let i = (y as usize * src.w + x as usize) * C;
            for (o, v) in out.iter_mut().zip(&src.data[i..i + C]) {
                *o += v * weight;
            }
        }
    }
    out
}

/// Warps one channel quickly, for measuring.
pub fn warp_plane(src: &Plane, pose: &Pose) -> Plane {
    let pose = pose.pixels(src.w, src.h);
    let mut out = Mat::new(src.w, src.h, 1);
    out.par_rows().for_each(|(y, out)| {
        for (x, o) in out.iter_mut().enumerate() {
            let (sx, sy) = pose.at(x as f64, y as f64);
            [*o] = bilinear::<1>(src, sx, sy);
        }
    });
    out
}

const TAPS: usize = 6;
const PHASES: usize = 2048;

/// Weights of the six pixels around a place, for every fraction of a pixel (Lanczos).
static LANCZOS: LazyLock<Vec<[f32; TAPS]>> = LazyLock::new(|| {
    use std::f64::consts::PI;
    (0..=PHASES)
        .map(|i| {
            let t = i as f64 / PHASES as f64;
            let weights: [f64; TAPS] = std::array::from_fn(|k| {
                let d = (k as f64 - 2.0 - t) * PI;
                if d.abs() < 1e-9 { 1.0 } else { d.sin() * (d / 3.0).sin() * 3.0 / (d * d) }
            });
            let sum: f64 = weights.iter().sum();
            weights.map(|w| (w / sum) as f32)
        })
        .collect()
});

/// Reads a colour between the pixels with as little loss of detail as possible. Outside of the picture
/// its edge goes on.
#[inline(always)]
pub fn sharp<T: Copy + Default + Send + Sync>(src: &Mat<T>, sx: f64, sy: f64) -> [f32; 3]
where
    f32: From<T>,
{
    let (w, h) = src.size();
    let table = &*LANCZOS;
    let (sx, sy) = (sx.clamp(-1e6, 1e6), sy.clamp(-1e6, 1e6));
    let (fx, fy) = (sx.floor(), sy.floor());
    let across = &table[((sx - fx) * PHASES as f64 + 0.5) as usize];
    let down = &table[((sy - fy) * PHASES as f64 + 0.5) as usize];
    let (ix, iy) = (fx as isize - 2, fy as isize - 2);
    let mut sum = [0.0f32; 3];
    if ix >= 0 && iy >= 0 && ix + TAPS as isize <= w as isize && iy + TAPS as isize <= h as isize {
        let from = ix as usize * 3;
        for (j, wy) in down.iter().enumerate() {
            let row = &src.row(iy as usize + j)[from..from + 3 * TAPS];
            let mut line = [0.0f32; 3];
            for (p, wx) in row.chunks_exact(3).zip(across) {
                for k in 0..3 {
                    line[k] += f32::from(p[k]) * wx;
                }
            }
            for k in 0..3 {
                sum[k] += line[k] * wy;
            }
        }
    } else {
        let at = |i: isize, n: usize| Border::Replicate.index(i, n).unwrap_or(0);
        for (j, wy) in down.iter().enumerate() {
            let row = src.row(at(iy + j as isize, h));
            for (i, wx) in across.iter().enumerate() {
                let from = at(ix + i as isize, w) * 3;
                for k in 0..3 {
                    sum[k] += f32::from(row[from + k]) * wx * wy;
                }
            }
        }
    }
    sum
}

/// Warps a picture for the final result, with as little loss of detail as possible. Also tells how
/// far the frame covers every place: 1 inside and 0 outside. Where the frame ends inside of the
/// result, this changes softly over `soft` pixels, so that no line can be seen there. At the edge of
/// the result itself the frame counts fully.
pub fn warp_picture(src: &Rgb, pose: &Pose, gain: [f32; 3], soft: f64) -> (Rgb, Plane) {
    let (w, h) = src.size();
    let plain = *pose == Pose::IDENTITY;
    let pose = pose.pixels(w, h);
    let mut out = Mat::new(w, h, 3);
    let mut cover = Mat::filled(w, h, 1, 1.0f32);
    if plain {
        out.par_rows().for_each(|(y, out)| {
            for (o, v) in out.chunks_exact_mut(3).zip(src.row(y).chunks_exact(3)) {
                for k in 0..3 {
                    o[k] = v[k] * gain[k];
                }
            }
        });
        return (out, cover);
    }
    out.par_rows().zip(cover.par_rows()).for_each(|((y, out), (_, cover))| {
        for (x, (o, c)) in out.chunks_exact_mut(3).zip(cover.iter_mut()).enumerate() {
            let (sx, sy) = pose.at(x as f64, y as f64);
            let inside = (sx.min(w as f64 - 1.0 - sx)).min(sy.min(h as f64 - 1.0 - sy));
            let border = (x.min(w - 1 - x)).min(y.min(h - 1 - y)) as f64;
            let reach = inside + (soft + 0.75 - border).max(0.0);
            // the outer half of the last pixel still belongs to the frame
            *c = if inside < -0.75 { 0.0 } else { (reach / soft).clamp(0.0, 1.0) as f32 };
            let sum = sharp(src, sx, sy);
            for k in 0..3 {
                o[k] = sum[k] * gain[k];
            }
        }
    });
    (out, cover)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poses_chain_and_invert() {
        let a = Pose::matrix([[1.02, 0.01, 0.03], [-0.02, 0.98, -0.01]]);
        let b = Pose::zoom(0.9).moved(0.1, 0.2);
        let (u, v) = b.at(0.3, -0.4);
        let (direct, chained) = (a.at(u, v), a.after(&b).at(0.3, -0.4));
        assert!((direct.0 - chained.0).abs() < 1e-12 && (direct.1 - chained.1).abs() < 1e-12);
        let (u, v) = a.inverse().at(a.at(0.5, 0.6).0, a.at(0.5, 0.6).1);
        assert!((u - 0.5).abs() < 1e-12 && (v - 0.6).abs() < 1e-12);
        assert!((b.scale() - 0.9).abs() < 1e-12);
    }

    #[test]
    fn bent_poses_chain_and_invert_nearly_exactly() {
        let a = Pose {
            bend: 0.008,
            bend4: -0.003,
            tilt: [0.003, -0.002],
            lean: [-0.002, 0.001],
            ..Pose::matrix([[1.05, 0.01, 0.01], [-0.01, 1.05, -0.02]])
        };
        let b = Pose { bend: -0.005, tilt: [0.0, 0.002], ..Pose::zoom(0.97).moved(0.01, 0.0) };
        let (chained, back) = (a.after(&b), a.inverse());
        for (u, v) in [(0.0, 0.0), (1.0, 0.75), (-1.0, 0.6), (0.5, -0.7)] {
            let ((x, y), (cx, cy)) = (b.at(u, v), chained.at(u, v));
            let direct = a.at(x, y);
            let (bx, by) = back.at(a.at(u, v).0, a.at(u, v).1);
            // half of 4000 pixels is 1
            let error = |x: f64, y: f64| x.hypot(y) * 2000.0;
            assert!(error(direct.0 - cx, direct.1 - cy) < 0.2, "{}", error(direct.0 - cx, direct.1 - cy));
            assert!(error(bx - u, by - v) < 0.2, "{}", error(bx - u, by - v));
        }
    }

    #[test]
    fn one_pose_fits_every_size() {
        let pose = Pose { bend: 0.01, tilt: [0.004, -0.002], ..Pose::matrix([[1.02, 0.01, 0.03], [-0.02, 0.98, -0.01]]) };
        // the same place in an image and in one of a quarter of the size
        let (x, y) = pose.pixels(400, 200).at(101.5, 41.5);
        let (sx, sy) = pose.pixels(100, 50).at(25.0, 10.0);
        assert!((x - (4.0 * sx + 1.5)).abs() < 1e-9 && (y - (4.0 * sy + 1.5)).abs() < 1e-9);
    }

    #[test]
    fn half_a_pixel_and_back_keeps_the_detail() {
        let wave = |x: f64| (0.5 + 0.4 * (x * 1.2).sin()) as f32;
        let src = Mat::from_vec(64, 16, 3, (0..64 * 16 * 3).map(|i| wave((i / 3 % 64) as f64)).collect());
        let half = 0.5 / 32.0;
        let (out, cover) = warp_picture(&src, &Pose::IDENTITY.moved(half, 0.0), [1.0; 3], 1.0);
        for x in 8..56 {
            assert!((out.data[(8 * 64 + x) * 3] - wave(x as f64 + 0.5)).abs() < 0.01);
        }
        // half a pixel is missing at the right edge, that does not matter
        assert_eq!((cover.data[8 * 64 + 30], cover.data[8 * 64 + 63]), (1.0, 1.0));
        let (_, cover) = warp_picture(&src, &Pose::IDENTITY.moved(10.0 / 32.0, 0.0), [1.0; 3], 4.0);
        let row: Vec<f32> = (48..58).map(|x| cover.data[8 * 64 + x]).collect();
        assert_eq!(row, [1.0, 1.0, 0.75, 0.5, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let (same, _) = warp_picture(&src, &Pose::IDENTITY, [1.0; 3], 1.0);
        assert_eq!(same, src);
    }
}

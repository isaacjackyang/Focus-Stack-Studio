//! Finds the pose between two images that makes them correlate best (Evangelidis and Psarakis,
//! "Parametric Image Alignment Using Enhanced Correlation Coefficient Maximization").
//!
//! The correlation does not depend on the brightness and contrast of the images, so it also works
//! between frames that are not equally sharp.

use super::warp::{Grid, Pose, bilinear};
use super::{Border, Mat, Plane};
use rayon::prelude::*;

/// What the pose may do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Motion {
    Shift,
    /// Shift, turn and zoom.
    Similar,
    /// Also the bend of the lens, which changes with the focus.
    Lens,
    /// Everything a pose can do: the lens of a phone, and the tilt of the hand.
    Phone,
}

impl Motion {
    fn parameters(self) -> usize {
        match self {
            Motion::Shift => 2,
            Motion::Similar => 4,
            Motion::Lens => 5,
            Motion::Phone => 10,
        }
    }
}

const MAX: usize = 10;
/// How large the numbers of the lens usually are between two frames. They are only believed to be
/// larger if the images show it clearly.
const USUAL: [f64; MAX] = [0.0, 0.0, 0.0, 0.0, 0.01, 0.004, 0.004, 0.004, 0.004, 0.004];
/// That many neighbouring pixels tell the same.
const ALIKE: f64 = 30.0;
type Vector = [f64; MAX];
type Matrix = [Vector; MAX];

/// What one row of the image adds to the sums.
#[derive(Clone, Copy, Default)]
struct Sums {
    count: f64,
    template: f64,
    template2: f64,
    image: f64,
    image2: f64,
    both: f64,
    hessian: Matrix,
    slope: Vector,
    slope_template: Vector,
    slope_image: Vector,
}

impl Sums {
    fn add(&mut self, o: &Sums) {
        self.count += o.count;
        self.template += o.template;
        self.template2 += o.template2;
        self.image += o.image;
        self.image2 += o.image2;
        self.both += o.both;
        for i in 0..MAX {
            for j in i..MAX {
                self.hessian[i][j] += o.hessian[i][j];
            }
            self.slope[i] += o.slope[i];
            self.slope_template[i] += o.slope_template[i];
            self.slope_image[i] += o.slope_image[i];
        }
    }
}

/// A pose and how well the images correlate with it (1 is perfect).
#[derive(Clone, Copy, Debug)]
pub struct Match {
    pub pose: Pose,
    pub correlation: f64,
}

/// An image with its slopes, ready to be compared.
pub struct Prepared {
    /// brightness and slope in both directions
    pub(crate) field: Mat<f32>,
}

impl Prepared {
    pub fn new(image: &Plane) -> Self {
        let (w, h) = image.size();
        let mut field = Mat::<f32>::new(w, h, 3);
        let index = |i: isize, n: usize| Border::Reflect101.index(i, n).unwrap_or(0);
        field.par_rows().for_each(|(y, out)| {
            let (above, row, below) =
                (image.row(index(y as isize - 1, h)), image.row(y), image.row(index(y as isize + 1, h)));
            for (x, o) in out.chunks_exact_mut(3).enumerate() {
                let gx = row[index(x as isize + 1, w)] - row[index(x as isize - 1, w)];
                o.copy_from_slice(&[row[x], gx * 0.5, (below[x] - above[x]) * 0.5]);
            }
        });
        Prepared { field }
    }

    pub fn size(&self) -> (usize, usize) {
        self.field.size()
    }
}

/// Improves `start`, which tells for every place of the template where to read in the image. `None`
/// if the images do not correlate or the search fails. Stops when the edges of the image move by
/// less than `precision` pixels.
pub fn find_pose(
    template: &Prepared,
    image: &Prepared,
    start: &Pose,
    motion: Motion,
    rounds: usize,
    precision: f64,
) -> Option<Match> {
    let n = motion.parameters();
    let (w, h) = template.size();
    let unit = Grid::new(w, h).unit;
    let mut best: Option<Match> = None;
    let mut pose = *start;
    for _ in 0..=rounds {
        let rows: Vec<Sums> =
            (0..h).into_par_iter().with_min_len(8).map(|y| row_sums(y, template, image, &pose, motion)).collect();
        let mut s = Sums::default();
        rows.iter().for_each(|row| s.add(row));
        // at least a fifth of the images must overlap
        if s.count < 0.2 * (w * h) as f64 {
            break;
        }
        let (mean_t, mean_i) = (s.template / s.count, s.image / s.count);
        let template_norm = (s.template2 - mean_t * s.template).max(0.0).sqrt();
        let image_norm = (s.image2 - mean_i * s.image).max(0.0).sqrt();
        let correlation = s.both - mean_t * s.image;
        let rho = correlation / (image_norm * template_norm);
        if !rho.is_finite() {
            break;
        }
        if best.is_none_or(|b| rho > b.correlation) {
            best = Some(Match { pose, correlation: rho });
        }
        let unsure = image_norm * image_norm / s.count * (1.0 - rho * rho) * ALIKE;
        let prior: Vector = std::array::from_fn(|i| if USUAL[i] > 0.0 { unsure / (USUAL[i] * USUAL[i]) } else { 0.0 });
        for i in 0..n {
            s.hessian[i][i] += prior[i];
        }
        let Some(inverse) = invert(&s.hessian, n) else { break };
        let on_image: Vector = std::array::from_fn(|i| s.slope_image[i] - mean_i * s.slope[i]);
        let on_template: Vector = std::array::from_fn(|i| s.slope_template[i] - mean_t * s.slope[i]);
        let step = apply(&inverse, &on_image);
        let above = image_norm * image_norm - dot(&on_image, &step);
        let below = correlation - dot(&on_template, &step);
        if below <= 0.0 {
            break;
        }
        let lambda = above / below;
        let now = lens(&pose);
        let error: Vector = std::array::from_fn(|i| lambda * on_template[i] - on_image[i] - prior[i] * now[i]);
        let step = apply(&inverse, &error);
        update(&mut pose, &step, motion);
        let far = step.iter().fold(0.0f64, |a, b| a.max(b.abs())) * unit;
        if !far.is_finite() {
            break;
        }
        if far < precision {
            // so small a step cannot make it worse
            return best.map(|b| Match { pose, correlation: b.correlation });
        }
    }
    best
}

fn row_sums(y: usize, template: &Prepared, image: &Prepared, pose: &Pose, motion: Motion) -> Sums {
    let (w, h) = template.size();
    let grid = Grid::new(w, h);
    let n = motion.parameters();
    let mut s = Sums::default();
    let (right, bottom) = (w as f64 - 1.0, h as f64 - 1.0);
    for x in 0..w {
        let (u, v) = grid.from_pixel(x as f64, y as f64);
        let (pu, pv) = pose.at(u, v);
        let (sx, sy) = grid.to_pixel(pu, pv);
        if !(sx >= 0.0 && sy >= 0.0 && sx <= right && sy <= bottom) {
            continue;
        }
        let [value, gx, gy] = bilinear::<3>(&image.field, sx, sy).map(f64::from);
        let t = f64::from(template.field.data[(y * w + x) * 3]);
        s.count += 1.0;
        s.template += t;
        s.template2 += t * t;
        s.image += value;
        s.image2 += value * value;
        s.both += t * value;
        let (gx, gy) = (gx * grid.unit, gy * grid.unit);
        let (r2, along) = (u * u + v * v, gx * u + gy * v);
        let j: Vector = [
            gx,
            gy,
            along,
            gy * u - gx * v,
            along * r2,
            along * r2 * r2,
            along * u,
            along * v,
            gx * r2,
            gy * r2,
        ];
        for a in 0..n {
            for b in a..n {
                s.hessian[a][b] += j[a] * j[b];
            }
            s.slope[a] += j[a];
            s.slope_template[a] += j[a] * t;
            s.slope_image[a] += j[a] * value;
        }
    }
    s
}

fn update(pose: &mut Pose, p: &Vector, motion: Motion) {
    let m = &mut pose.m;
    m[0][2] += p[0];
    m[1][2] += p[1];
    if motion != Motion::Shift {
        m[0][0] += p[2];
        m[1][1] += p[2];
        m[1][0] += p[3];
        m[0][1] -= p[3];
    }
    if matches!(motion, Motion::Lens | Motion::Phone) {
        pose.bend += p[4];
    }
    if motion == Motion::Phone {
        pose.bend4 += p[5];
        pose.tilt = [pose.tilt[0] + p[6], pose.tilt[1] + p[7]];
        pose.lean = [pose.lean[0] + p[8], pose.lean[1] + p[9]];
    }
}

/// The numbers of the lens at the places they have in a step.
fn lens(p: &Pose) -> Vector {
    [0.0, 0.0, 0.0, 0.0, p.bend, p.bend4, p.tilt[0], p.tilt[1], p.lean[0], p.lean[1]]
}

fn dot(a: &Vector, b: &Vector) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn apply(m: &Matrix, v: &Vector) -> Vector {
    m.map(|row| dot(&row, v))
}

/// Inverts a symmetric matrix, only its upper half is given.
fn invert(upper: &Matrix, n: usize) -> Option<Matrix> {
    let mut a = *upper;
    let mut inverse = Matrix::default();
    let largest = (0..n).map(|i| a[i][i]).fold(0.0, f64::max);
    for i in 0..n {
        for j in 0..i {
            a[i][j] = a[j][i];
        }
        inverse[i][i] = 1.0;
    }
    for i in 0..n {
        let best = (i..n).max_by(|p, q| a[*p][i].abs().total_cmp(&a[*q][i].abs()))?;
        a.swap(i, best);
        inverse.swap(i, best);
        let pivot = a[i][i];
        if pivot.is_nan() || pivot.abs() <= largest * 1e-9 {
            return None;
        }
        for k in 0..n {
            a[i][k] /= pivot;
            inverse[i][k] /= pivot;
        }
        for r in (0..n).filter(|r| *r != i) {
            let f = a[r][i];
            for k in 0..n {
                a[r][k] -= f * a[i][k];
                inverse[r][k] -= f * inverse[i][k];
            }
        }
    }
    Some(inverse)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cv::filter::gaussian;
    use crate::cv::warp::warp_plane;

    fn scene(w: usize, h: usize) -> Plane {
        let mut seed = 7u32;
        let noise = (0..w * h).map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as f32 / 65536.0
        });
        gaussian(&Mat::from_vec(w, h, 1, noise.collect()), 3.0)
    }

    #[test]
    fn finds_every_motion_again() {
        let image = scene(220, 180);
        let (a, b) = (1.012, 0.011);
        let similar = Pose::matrix([[a, -b, 0.021], [b, a, -0.013]]);
        let cases = [
            (Motion::Shift, Pose::IDENTITY.moved(0.021, -0.013)),
            (Motion::Similar, similar),
            (Motion::Lens, Pose { bend: 0.006, ..similar }),
            (Motion::Phone, Pose { bend: 0.006, bend4: -0.003, tilt: [0.004, -0.003], lean: [-0.003, 0.002], ..similar }),
        ];
        let mut start = Pose::IDENTITY;
        for (motion, truth) in cases {
            // another brightness and contrast must not matter
            let template = warp_plane(&image, &truth).map(|v| 0.3 + 0.6 * v);
            let (template, image) = (Prepared::new(&template), Prepared::new(&image));
            let found = find_pose(&template, &image, &start, motion, 60, 1e-3).unwrap();
            assert!(found.correlation > 0.99, "{motion:?}: {}", found.correlation);
            for (x, y) in [(20.0, 20.0), (200.0, 30.0), (110.0, 160.0)] {
                let (a, b) = (truth.pixels(220, 180).at(x, y), found.pose.pixels(220, 180).at(x, y));
                assert!((a.0 - b.0).hypot(a.1 - b.1) < 0.05, "{motion:?} at {x} {y}: {a:?} {b:?}");
            }
            // the bend is small, it is searched from what the simpler motion found
            start = found.pose;
        }
    }

    #[test]
    fn flat_images_have_no_pose() {
        let flat = Prepared::new(&Mat::filled(60, 50, 1, 0.5));
        assert!(find_pose(&flat, &flat, &Pose::IDENTITY, Motion::Similar, 90, 1e-3).is_none());
    }
}

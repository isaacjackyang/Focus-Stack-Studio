//! What the images tell about the lens, at many places of the picture.
//!
//! The lens of a phone moves as a whole to focus. That zooms (focus breathing), it bends the
//! picture around an axis that is not in its middle, and near things grow a little more than far
//! ones. The last effect cannot be described by one pose for the whole picture. But a frame is only
//! used where it is in focus, so it is enough to know the right pose for the depth it is focused on.

use crate::cv::{Plane, stats};
use crate::cv::ecc::{Match, Prepared};
use crate::cv::warp::{Grid, Pose, bilinear};
use rayon::prelude::*;

/// The net of places has this many meshes along the longer side.
const MESHES: usize = 64;
/// That many neighbouring pixels tell the same.
const ALIKE: f64 = 30.0;
/// The numbers of a fit: shift, zoom, turn and bend; what only phones need; the parallax.
const PLAIN: usize = 5;
const PHONE: usize = 10;
const ALL: usize = 13;
/// The patches for testing the result have this many knots in both directions.
const PATCH: usize = 6;
/// How large the numbers usually are between two frames, 0 if they can be anything. They are only
/// believed to be larger if the images show it clearly.
const USUAL: [f64; ALL] = [0.0, 0.0, 0.0, 0.0, 0.01, 0.004, 0.004, 0.004, 0.004, 0.004, 0.002, 0.002, 0.002];

/// What two frames can do to each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Model {
    /// Zoom, turn, shift and the bend of the lens.
    Plain,
    /// Also a tilt, and a lens whose axis is not in the middle.
    Phone,
    /// Also a different zoom and shift for near and far things.
    Parallax,
}

/// The places where the images are looked at.
#[derive(Clone, Copy, Debug)]
pub struct Net {
    w: usize,
    h: usize,
}

impl Net {
    pub fn new(width: usize, height: usize) -> Self {
        let longest = width.max(height) as f64;
        let count = |n: usize| (n as f64 / longest * MESHES as f64).round().max(2.0) as usize + 1;
        Net { w: count(width), h: count(height) }
    }

    pub fn len(&self) -> usize {
        self.w * self.h
    }

    pub fn place(&self, i: usize) -> (f64, f64) {
        let middle = |n: usize| (n as f64 - 1.0) * 0.5;
        let mesh = 2.0 / MESHES as f64;
        (((i % self.w) as f64 - middle(self.w)) * mesh, ((i / self.w) as f64 - middle(self.h)) * mesh)
    }

    /// The knot above and left of a place, and how far the place is into the mesh.
    #[inline(always)]
    fn find(&self, u: f64, v: f64) -> (usize, usize, f64, f64) {
        let half = MESHES as f64 / 2.0;
        let x = (u * half + (self.w as f64 - 1.0) * 0.5).clamp(0.0, self.w as f64 - 1.000_001);
        let y = (v * half + (self.h as f64 - 1.0) * 0.5).clamp(0.0, self.h as f64 - 1.000_001);
        (x as usize, y as usize, x.fract(), y.fract())
    }
}

/// How much fine detail a frame has around every knot.
pub fn sharpness(gray: &Plane, soft: &Plane, net: &Net) -> Plane {
    let grid = Grid::new(gray.w, gray.h);
    let mut sums = vec![(0.0f64, 0.0f64); net.len()];
    for y in 0..gray.h {
        for x in 0..gray.w {
            let i = y * gray.w + x;
            let (u, v) = grid.from_pixel(x as f64, y as f64);
            let (kx, ky, mx, my) = net.find(u, v);
            let k = (ky + usize::from(my >= 0.5)) * net.w + kx + usize::from(mx >= 0.5);
            sums[k].0 += f64::from(gray.data[i] - soft.data[i]).powi(2);
            sums[k].1 += 1.0;
        }
    }
    Plane::from_vec(net.w, net.h, 1, sums.iter().map(|(s, n)| (s / n.max(1.0)) as f32).collect())
}

/// What the pixels around every knot tell about its shift, `a * shift = b` with `a` as xx, xy, yy.
pub struct Evidence {
    net: Net,
    knots: Vec<([f64; 3], [f64; 2])>,
    unsure: f64,
}

/// Compares two images that lie on each other as `found` tells.
pub fn look(template: &Prepared, image: &Prepared, found: &Match, net: Net) -> Evidence {
    let (w, h) = template.size();
    let grid = Grid::new(w, h);
    type Sums = [f64; 5];
    // every row of meshes adds to the knots above and below
    let mut rows: Vec<Vec<usize>> = vec![vec![]; net.h - 1];
    for y in 0..h {
        rows[net.find(0.0, grid.from_pixel(0.0, y as f64).1).1].push(y);
    }
    let bands: Vec<(Vec<Sums>, f64, f64)> = rows
        .par_iter()
        .map(|rows| {
            let mut sums = vec![Sums::default(); 2 * net.w];
            let (mut count, mut error) = (0.0, 0.0);
            for y in rows {
                for x in 0..w {
                    let (u, v) = grid.from_pixel(x as f64, *y as f64);
                    let (pu, pv) = found.pose.at(u, v);
                    let (sx, sy) = grid.to_pixel(pu, pv);
                    if !(sx >= 0.0 && sy >= 0.0 && sx <= w as f64 - 1.0 && sy <= h as f64 - 1.0) {
                        continue;
                    }
                    let i = bilinear::<3>(&image.field, sx, sy).map(f64::from);
                    let t = &template.field.data[(y * w + x) * 3..][..3];
                    // the slope of both images, so that noise does not make the shift smaller
                    let gx = (i[1] + f64::from(t[1])) * 0.5 * grid.unit;
                    let gy = (i[2] + f64::from(t[2])) * 0.5 * grid.unit;
                    let e = f64::from(t[0]) - i[0];
                    count += 1.0;
                    error += e * e;
                    let (k, _, mx, my) = net.find(u, v);
                    let all = [gx * gx, gx * gy, gy * gy, gx * e, gy * e];
                    for (k, part) in [
                        (k, (1.0 - mx) * (1.0 - my)),
                        (k + 1, mx * (1.0 - my)),
                        (k + net.w, (1.0 - mx) * my),
                        (k + net.w + 1, mx * my),
                    ] {
                        for (s, v) in sums[k].iter_mut().zip(all) {
                            *s += part * v;
                        }
                    }
                }
            }
            (sums, count, error)
        })
        .collect();
    let mut knots = vec![([0.0; 3], [0.0; 2]); net.len()];
    let (mut count, mut error) = (0.0, 0.0);
    for (row, (sums, c, e)) in bands.iter().enumerate() {
        count += c;
        error += e;
        for (k, s) in knots[row * net.w..].iter_mut().zip(sums) {
            (0..3).for_each(|i| k.0[i] += s[i]);
            (0..2).for_each(|i| k.1[i] += s[3 + i]);
        }
    }
    Evidence { net, knots, unsure: (error / f64::max(count, 1.0) * ALIKE).max(1e-12) }
}

/// The pose between two frames, for things in the middle of the depth and how it changes from the
/// first to the last frame's focus.
#[derive(Clone, Copy, Debug)]
pub struct Between {
    pub pose: Pose,
    /// shift in both directions, and zoom
    pub parallax: [f64; 3],
}

impl Between {
    /// The pose for things at this depth, -0.5 to 0.5.
    pub fn at(&self, depth: f64) -> Pose {
        let mut pose = self.pose.moved(self.parallax[0] * depth, self.parallax[1] * depth);
        pose.m[0][0] += self.parallax[2] * depth;
        pose.m[1][1] += self.parallax[2] * depth;
        pose
    }
}

impl Evidence {
    /// The best pose that the model allows. `start` is the pose the images were compared with, and
    /// `depths` has the depth of every knot and how sure it is.
    ///
    /// At the outline of a thing its blur hides and shows what is behind it, which looks like a
    /// movement. Knots that do not agree with the others count less.
    ///
    /// With `half` 0 or 1 only every second patch of the picture is used, for a test how certain the
    /// result is.
    pub fn fit(&self, start: &Pose, model: Model, depths: &[(f64, f64)], half: Option<usize>) -> Between {
        // numbers the model does not have are taken away
        let from = start.numbers();
        let mut begin = *start;
        if model == Model::Plain {
            (begin.bend4, begin.tilt, begin.lean) = (0.0, [0.0; 2], [0.0; 2]);
        }
        let to = begin.numbers();
        let missing = Pose::from_numbers(std::array::from_fn(|i| from[i] - to[i]));
        let n = match model {
            Model::Plain => PLAIN,
            Model::Phone => PHONE,
            Model::Parallax => ALL,
        };
        let rows: Vec<Row> = (0..self.knots.len())
            .filter(|k| half.is_none_or(|half| (k % self.net.w / PATCH + k / self.net.w / PATCH) % 2 == half))
            .filter_map(|k| {
                let (s, b) = &self.knots[k];
                let (depth, sure) = if model == Model::Parallax { depths[k] } else { (0.0, 1.0) };
                // the slopes must go in more than one direction
                let det = s[0] * s[2] - s[1] * s[1];
                if sure <= 0.0 || det <= 1e-4 * (s[0] + s[2]).powi(2) {
                    return None;
                }
                let (u, v) = self.net.place(k);
                let (mx, my) = missing.at(u, v);
                let r2 = u * u + v * v;
                Some(Row {
                    s: *s,
                    // the shift this knot wants for itself
                    wants: [mx + (s[2] * b[0] - s[1] * b[1]) / det, my + (s[0] * b[1] - s[1] * b[0]) / det],
                    x: [1.0, 0.0, u, -v, u * r2, u * r2 * r2, u * u, u * v, r2, 0.0, depth, 0.0, u * depth],
                    y: [0.0, 1.0, v, u, v * r2, v * r2 * r2, u * v, v * v, 0.0, r2, 0.0, depth, v * depth],
                    sure,
                })
            })
            .collect();
        let now = [0.0, 0.0, 0.0, 0.0, to[6], to[7], to[8], to[9], to[10], to[11], 0.0, 0.0, 0.0];
        let mut trust: Vec<f64> = rows.iter().map(|r| r.sure).collect();
        let mut x = [0.0; ALL];
        for _ in 0..6 {
            x = self.solve(&rows, &trust, &now, n);
            let errors: Vec<f32> = rows.iter().map(|r| r.error(&x) as f32).collect();
            let usual = f64::from(stats::median(&errors)).max(1e-20);
            for ((t, r), e) in trust.iter_mut().zip(&rows).zip(&errors) {
                *t = r.sure / (1.0 + f64::from(*e) / (2.0 * usual)).powi(2);
            }
        }
        let step = [x[2], -x[3], x[0], x[3], x[2], x[1], x[4], x[5], x[6], x[7], x[8], x[9]];
        Between {
            pose: Pose::from_numbers(std::array::from_fn(|i| to[i] + step[i])),
            parallax: [x[10], x[11], x[12]],
        }
    }

    fn solve(&self, rows: &[Row], trust: &[f64], now: &[f64; ALL], n: usize) -> [f64; ALL] {
        let mut a = [[0.0f64; ALL + 1]; ALL];
        for (r, t) in rows.iter().zip(trust) {
            for i in 0..n {
                let sx = t * (r.x[i] * r.s[0] + r.y[i] * r.s[1]);
                let sy = t * (r.x[i] * r.s[1] + r.y[i] * r.s[2]);
                for j in 0..n {
                    a[i][j] += sx * r.x[j] + sy * r.y[j];
                }
                a[i][ALL] += sx * r.wants[0] + sy * r.wants[1];
            }
        }
        for i in 0..ALL {
            // numbers that are not searched stay 0
            a[i][i] += if i < n { 1e-9 } else { 1.0 };
            if i < n && USUAL[i] > 0.0 {
                let prior = self.unsure / (USUAL[i] * USUAL[i]);
                a[i][i] += prior;
                a[i][ALL] -= prior * now[i];
            }
        }
        // the matrix is symmetric and positive: no pivoting is needed
        for i in 0..ALL {
            let row = a[i];
            for r in (0..ALL).filter(|r| *r != i) {
                let f = a[r][i] / row[i];
                for k in i..=ALL {
                    a[r][k] -= f * row[k];
                }
            }
        }
        std::array::from_fn(|i| a[i][ALL] / a[i][i])
    }
}

/// One knot in the equations of a fit.
struct Row {
    s: [f64; 3],
    wants: [f64; 2],
    /// how much every number moves the knot
    x: [f64; ALL],
    y: [f64; ALL],
    sure: f64,
}

impl Row {
    /// How badly the numbers fit to the knot, more for knots that know their shift well.
    fn error(&self, numbers: &[f64; ALL]) -> f64 {
        let sum = |parts: &[f64; ALL]| parts.iter().zip(numbers).map(|(a, b)| a * b).sum::<f64>();
        let (dx, dy) = (sum(&self.x) - self.wants[0], sum(&self.y) - self.wants[1]);
        self.s[0] * dx * dx + 2.0 * self.s[1] * dx * dy + self.s[2] * dy * dy
    }
}

/// The depth of every knot of one frame, -0.5 to 0.5, and how sure it is: where the frames have the
/// most fine detail. `poses` lead from this frame to the others.
pub fn depths(net: &Net, sharp: &[(Pose, &Plane)], places: &[f64]) -> Vec<(f64, f64)> {
    (0..net.len())
        .map(|k| {
            let (u, v) = net.place(k);
            let values: Vec<f64> = sharp
                .iter()
                .map(|(pose, plane)| {
                    let (x, y) = pose.at(u, v);
                    let (kx, ky, mx, my) = net.find(x, y);
                    f64::from(bilinear::<1>(plane, kx as f64 + mx, ky as f64 + my)[0])
                })
                .collect();
            let least = values.iter().copied().fold(f64::MAX, f64::min);
            let most = values.iter().copied().fold(0.0, f64::max);
            // the middle of the upper part of the curve
            let (mut sum, mut middle) = (0.0, 0.0);
            for (v, place) in values.iter().zip(places) {
                let part = ((v - least) / (most - least).max(1e-20)).powi(4);
                sum += part;
                middle += part * place;
            }
            (middle / sum.max(1e-20), ((most / least.max(1e-20) - 1.0) / 2.0).clamp(0.0, 1.0))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cv::filter::gaussian;
    use crate::cv::warp::warp_plane;

    /// Near things are on the left, far ones on the right, and the near ones grow more.
    #[test]
    fn near_and_far_things_get_their_own_pose() {
        let (w, h) = (400, 300);
        let mut seed = 5u32;
        let noise = (0..w * h).map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as f32 / 65536.0 - 0.5
        });
        let template = gaussian(&Plane::from_vec(w, h, 1, noise.collect()), 1.5);
        let truth = Between { pose: Pose::zoom(1.0).moved(0.001, -0.001), parallax: [0.002, 0.0, 0.006] };
        // `template` at a place is `image` at the pose of the place
        let parts = [-0.5, 0.5].map(|depth| warp_plane(&template, &truth.at(depth).inverse()));
        let image = Plane::build(w, h, |i| parts[usize::from(i % w >= w / 2)].data[i]);
        let net = Net::new(w, h);
        let depths: Vec<(f64, f64)> =
            (0..net.len()).map(|k| (if net.place(k).0 < 0.0 { -0.5 } else { 0.5 }, 1.0)).collect();
        let start = Match { pose: Pose::IDENTITY, correlation: 1.0 };
        let evidence = look(&Prepared::new(&template), &Prepared::new(&image), &start, net);
        let found = evidence.fit(&start.pose, Model::Parallax, &depths, None);
        for (depth, u) in [(-0.5, -0.9), (-0.5, -0.1), (0.5, 0.1), (0.5, 0.9)] {
            for v in [-0.7, 0.7] {
                let ((x, y), (a, b)) = (truth.at(depth).at(u, v), found.at(depth).at(u, v));
                let pixels = (x - a).hypot(y - b) * w as f64 / 2.0;
                // one step only; without the parallax it would be 0.7
                assert!(pixels < 0.3, "{depth} {u} {v}: {pixels}");
            }
        }
    }

    #[test]
    fn the_sharpest_frame_tells_the_depth() {
        let net = Net::new(400, 300);
        let planes = [0.1, 0.9, 0.2].map(|v| Plane::filled(net.w, net.h, 1, v));
        let sharp: Vec<(Pose, &Plane)> = planes.iter().map(|p| (Pose::IDENTITY, p)).collect();
        let (depth, sure) = depths(&net, &sharp, &[-0.5, 0.0, 0.5])[net.len() / 2];
        assert!(depth.abs() < 0.01 && sure == 1.0);
        // the same everywhere: nothing is known
        let sharp: Vec<(Pose, &Plane)> = (0..3).map(|_| (Pose::IDENTITY, &planes[0])).collect();
        assert_eq!(depths(&net, &sharp, &[-0.5, 0.0, 0.5])[0].1, 0.0);
    }
}

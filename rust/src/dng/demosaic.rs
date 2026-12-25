//! Makes three colours for every pixel of a sensor that sees only one at each place. The colours may
//! repeat in any pattern: the usual one of 2 × 2, those of new phones where four, nine or sixteen
//! neighbours have the same colour, and X-Trans with 6 × 6.
//!
//! The difference between green and the other colour changes slowly. It is estimated along the rows
//! and along the columns, and then joined from the four directions, each counting by how smooth the
//! difference is there (after Pekkucuksen and Altunbasak, "Gradient based threshold free color filter
//! array interpolation"). So lines are followed and not crossed.
//!
//! All this is done with logarithms: a texture or a shadow changes all colours by the same factor, so
//! the difference of the logarithms stays the same where the plain difference does not. In the end
//! the differences are made to agree with their neighbours by medians, the measured numbers stay.

use crate::cv::{Border, Mat, Plane, Rgb};
use rayon::prelude::*;

/// The colours of the first pixels: 0 red, 1 green, 2 blue.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pattern {
    pub w: usize,
    pub h: usize,
    pub colours: Vec<usize>,
}

impl Pattern {
    #[inline]
    pub fn at(&self, x: usize, y: usize) -> usize {
        self.colours[(y % self.h) * self.w + x % self.w]
    }

    /// Whether all three colours are there, and not too rarely.
    pub fn usable(&self) -> bool {
        let enough = |c: usize| self.colours.iter().filter(|k| **k == c).count() * 9 >= self.colours.len();
        self.colours.len() == self.w * self.h && self.colours.iter().all(|c| *c < 3) && (0..3).all(enough)
    }

    /// How many pixels lie between two places with the same colour in the lines that have it.
    fn reach(&self) -> usize {
        let run = |c: usize| {
            (0..self.h)
                .map(|y| {
                    let mut longest = 0;
                    let mut now = 0;
                    for x in 0..self.w * 2 {
                        now = if self.at(x, y) == c { 0 } else { now + 1 };
                        longest = longest.max(now.min(self.w));
                    }
                    longest
                })
                .min()
                .unwrap_or(1)
        };
        (0..3).map(run).max().unwrap_or(1).max(1)
    }
}

/// Keeps the logarithm from exploding in the dark, where there is only noise.
const DARK: f32 = 0.001;
/// Differences of the brightness that belong to the same surface, as logarithm.
const SAME: f32 = 0.12;


/// For one place of a line with several colours: how much every number of the line around it counts
/// for the difference between green and the colour of the place itself. All colours are taken to
/// follow the same curve, only at different heights.
fn difference(colours: &[usize], sigma: f64) -> Option<Vec<f32>> {
    let middle = colours.len() / 2;
    let own = colours[middle];
    // the unknowns: three heights and the shape of the curve
    const N: usize = 5;
    let row = |k: usize| -> Vec<f64> {
        let d = (k as f64 - middle as f64) / middle as f64;
        let mut row = vec![0.0; N];
        row[colours[k]] = 1.0;
        (row[3], row[4]) = (d, d * d);
        row
    };
    let weight = |k: usize| (-(k as f64 - middle as f64).powi(2) / (2.0 * sigma * sigma)).exp();
    let mut square = vec![vec![0.0; N + 1]; N];
    for k in 0..colours.len() {
        let r = row(k);
        for i in 0..N {
            for j in 0..N {
                square[i][j] += weight(k) * r[i] * r[j];
            }
        }
    }
    if square[1][1] < 1e-6 || square[own][own] < 1e-6 {
        return None;
    }
    for (i, r) in square.iter_mut().enumerate() {
        r[i] += 1e-7;
        // what is asked for: the height of green minus the own one
        r[N] = f64::from(i == 1) - f64::from(i == own);
    }
    // elimination with the largest number of every column
    for i in 0..N {
        let best = (i..N).max_by(|a, b| square[*a][i].abs().total_cmp(&square[*b][i].abs()))?;
        square.swap(i, best);
        let pivot = square[i].clone();
        for (j, r) in square.iter_mut().enumerate() {
            if j != i {
                let f = r[i] / pivot[i];
                r.iter_mut().zip(&pivot).for_each(|(v, p)| *v -= f * p);
            }
        }
    }
    let solved: Vec<f64> = (0..N).map(|i| square[i][N] / square[i][i]).collect();
    Some((0..colours.len()).map(|k| (weight(k) * row(k).iter().zip(&solved).map(|(a, b)| a * b).sum::<f64>()) as f32).collect())
}

/// How many rows around a part of the picture have an influence on it.
pub fn margin(pattern: &Pattern) -> usize {
    pattern.w.max(pattern.h) * 6
}

/// `first` is the number of the first row in the whole picture.
pub fn demosaic(raw: &Plane, pattern: &Pattern, first: usize) -> Rgb {
    let (w, h) = raw.size();
    let raw = &raw.map(|v| (v.max(0.0) + DARK).ln());
    let colour = |x: usize, y: usize| pattern.at(x, y + first);
    let period = pattern.w.max(pattern.h);
    // beyond the border comes the nearest place where the pattern is the same
    let inside = |i: isize, n: usize, step: usize| -> usize {
        let (step, n) = (step as isize, n as isize);
        let i = if i < 0 { i.rem_euclid(step) } else if i >= n { n - step + (i - n).rem_euclid(step) } else { i };
        i.clamp(0, n - 1) as usize
    };
    let ix = |x: usize, d: isize| inside(x as isize + d, w, pattern.w);
    let iy = |y: usize, d: isize| inside(y as isize + d, h, pattern.h);
    let radius = period;
    let r = radius as isize;
    // green minus the own colour, seen along the rows and along the columns
    let along = |down: bool| {
        let filters: Vec<Vec<f32>> = (0..pattern.w * pattern.h)
            .map(|i| {
                let (x, y) = (i % pattern.w + radius * pattern.w, i / pattern.w + radius * pattern.h);
                let line: Vec<usize> = (0..2 * radius + 1)
                    .map(|k| if down { pattern.at(x, y + k - radius) } else { pattern.at(x + k - radius, y) })
                    .collect();
                difference(&line, 0.22 * period as f64).unwrap_or_default()
            })
            .collect();
        let mut out = Plane::new(w, h, 1);
        out.par_rows().for_each(|(y, out)| {
            for (x, o) in out.iter_mut().enumerate() {
                if colour(x, y) != 1 {
                    let filter = &filters[(y + first) % pattern.h * pattern.w + x % pattern.w];
                    *o = filter
                        .iter()
                        .enumerate()
                        .map(|(k, f)| f * raw.data[if down { iy(y, k as isize - r) * w + x } else { y * w + ix(x, k as isize - r) }])
                        .sum();
                }
            }
        });
        out
    };
    let (rows, columns) = rayon::join(|| along(false), || along(true));
    // how much it changes from one place to the next one with the same colour
    let rough = |difference: &Plane, down: bool| {
        let mut change = Plane::new(w, h, 1);
        change.par_rows().for_each(|(y, out)| {
            for (x, o) in out.iter_mut().enumerate() {
                let c = colour(x, y);
                if c == 1 {
                    continue;
                }
                let mut sum = 0.0;
                for side in [-1, 1] {
                    let next = (1..=period as isize).map(|d| if down { (x, iy(y, side * d)) } else { (ix(x, side * d), y) }).find(|(x, y)| colour(*x, *y) == c);
                    if let Some((nx, ny)) = next {
                        sum += (difference.data[ny * w + nx] - difference.data[y * w + x]).abs();
                    }
                }
                *o = sum;
            }
        });
        // over a few lines across
        let across = period as isize / 2;
        let mut out = Plane::new(w, h, 1);
        out.par_rows().for_each(|(y, out)| {
            for (x, o) in out.iter_mut().enumerate() {
                *o = (-across..=across).map(|d| change.data[if down { y * w + ix(x, d) } else { iy(y, d) * w + x }]).sum();
            }
        });
        out
    };
    let (rough_rows, rough_columns) = rayon::join(|| rough(&rows, false), || rough(&columns, true));
    let length = period as isize;
    let mut own = Plane::new(w, h, 1);
    own.par_rows().for_each(|(y, out)| {
        for (x, o) in out.iter_mut().enumerate() {
            let c = colour(x, y);
            if c == 1 {
                continue;
            }
            let (mut sum, mut total) = (0.0f32, 0.0f32);
            for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                let (difference, rough) = if dy == 0 { (&rows, &rough_rows) } else { (&columns, &rough_columns) };
                let (mut mean, mut count, mut change) = (0.0, 0.0, 0.0);
                for k in 0..=length {
                    let (nx, ny) = (ix(x, dx * k), iy(y, dy * k));
                    let i = ny * w + nx;
                    change += rough.data[i];
                    if colour(nx, ny) == c {
                        mean += difference.data[i];
                        count += 1.0;
                    }
                }
                let weight = 1.0 / (change.powi(4) + 1e-10);
                sum += weight * mean / count;
                total += weight;
            }
            *o = sum / total;
        }
    });
    let mut green = Plane::new(w, h, 1);
    green.par_rows().for_each(|(y, out)| {
        out.iter_mut().enumerate().for_each(|(x, o)| *o = raw.data[y * w + x] + own.data[y * w + x]);
    });
    // the other two differences come from the places around, those that look the same count more
    let looks = green.map(|v| v / SAME);
    let colours = spread(&own, Some(&looks), &colour, pattern.reach() as f32);
    let part = |c: usize| {
        let mut plane = Plane::new(w, h, 1);
        plane.par_rows().for_each(|(y, out)| out.iter_mut().enumerate().for_each(|(x, o)| *o = colours.data[3 * (y * w + x) + c]));
        (0..3).fold(plane, |p, _| median(&p))
    };
    let (red, blue) = rayon::join(|| part(0), || part(2));
    let mut out = Rgb::new(w, h, 3);
    out.par_rows().for_each(|(y, out)| {
        for (x, o) in out.chunks_exact_mut(3).enumerate() {
            let i = y * w + x;
            // the measured numbers stay
            let green = raw.data[i] + [red.data[i], 0.0, blue.data[i]][colour(x, y)];
            let colours = [green - red.data[i], green, green - blue.data[i]];
            o.copy_from_slice(&colours.map(|v| v.exp() - DARK));
        }
    });
    out
}

/// For every place the mean of the numbers of each colour around it: near ones count more, and
/// those that look the same. It goes along the rows first and then along the columns.
fn spread(values: &Plane, looks: Option<&Plane>, colour: &(impl Fn(usize, usize) -> usize + Sync), sigma: f32) -> Rgb {
    let (w, h) = values.size();
    let r = (sigma * 2.5).ceil() as isize;
    let near: Vec<f32> = (-r..=r).map(|d| (-((d * d) as f32) / (2.0 * sigma * sigma)).exp()).collect();
    let same = |a: usize, b: usize| match looks {
        Some(looks) => {
            let far = (looks.data[a] - looks.data[b]).powi(2);
            1.0 / (1.0 + far * far)
        }
        None => 1.0,
    };
    let at = |v: usize, d: isize, n: usize| Border::Reflect101.index(v as isize + d, n).unwrap_or(0);
    // the sums and the weights of the three colours
    let mut rows: Mat<f32> = Mat::new(w, h, 6);
    rows.par_rows().for_each(|(y, out)| {
        for (x, o) in out.chunks_exact_mut(6).enumerate() {
            for (k, weight) in near.iter().enumerate() {
                let nx = at(x, k as isize - r, w);
                let i = y * w + nx;
                let weight = weight * same(y * w + x, i);
                let c = colour(nx, y);
                o[c] += weight * values.data[i];
                o[c + 3] += weight;
            }
        }
    });
    let mut out = Rgb::new(w, h, 3);
    out.par_rows().for_each(|(y, out)| {
        for (x, o) in out.chunks_exact_mut(3).enumerate() {
            let mut sum = [1e-20f32; 6];
            for (k, weight) in near.iter().enumerate() {
                let i = at(y, k as isize - r, h) * w + x;
                let weight = weight * same(y * w + x, i);
                sum.iter_mut().zip(&rows.data[6 * i..][..6]).for_each(|(s, v)| *s += weight * v);
            }
            (0..3).for_each(|c| o[c] = sum[c] / sum[c + 3]);
        }
    });
    out
}

/// The middle one of the nine numbers around every place.
pub fn median(src: &Plane) -> Plane {
    let (w, h) = src.size();
    let mut out = Plane::new(w, h, 1);
    out.par_rows().for_each(|(y, out)| {
        let rows = [y.saturating_sub(1), y, (y + 1).min(h - 1)].map(|y| src.row(y));
        for (x, o) in out.iter_mut().enumerate() {
            let xs = [x.saturating_sub(1), x, (x + 1).min(w - 1)];
            // every column in order, then only the middle ones can be the median
            let columns = xs.map(|x| {
                let (a, b, c) = (rows[0][x], rows[1][x], rows[2][x]);
                let (low, high) = (a.min(b), a.max(b));
                [low.min(c), low.max(high.min(c)), high.max(c)]
            });
            let [a, b, c] = columns;
            let middle = |a: f32, b: f32, c: f32| a.min(b).max(a.max(b).min(c));
            *o = middle(a[0].max(b[0]).max(c[0]), middle(a[1], b[1], c[1]), a[2].min(b[2]).min(c[2]));
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cv::resize;
    use crate::picture::Picture;

    fn quad(size: usize) -> Pattern {
        let colours = (0..size * 2).flat_map(|y| (0..size * 2).map(move |x| x / size + y / size)).collect();
        Pattern { w: size * 2, h: size * 2, colours }
    }

    fn x_trans() -> Pattern {
        let rows = ["GBGGRG", "RGRBGB", "GBGGRG", "GRGGBG", "BGBRGR", "GRGGBG"];
        let colours = rows.iter().flat_map(|r| r.bytes().map(|c| "RGB".bytes().position(|k| k == c).unwrap())).collect();
        Pattern { w: 6, h: 6, colours }
    }

    fn mosaic(truth: &Rgb, pattern: &Pattern) -> Plane {
        let (w, h) = truth.size();
        Plane::from_vec(w, h, 1, (0..w * h).map(|i| truth.data[3 * i + pattern.at(i % w, i / w)]).collect())
    }

    /// The error in decibels for what the eye sees, without the borders.
    fn quality(a: &Rgb, b: &Rgb) -> f64 {
        let (w, h) = a.size();
        let mut sum = 0.0;
        for y in 16..h - 16 {
            for i in (y * w + 16) * 3..(y * w + w - 16) * 3 {
                let d = a.data[i].clamp(0.0, 1.0).powf(1.0 / 2.2) - b.data[i].clamp(0.0, 1.0).powf(1.0 / 2.2);
                sum += f64::from(d * d);
            }
        }
        -10.0 * (sum / ((w - 32) * (h - 32) * 3) as f64).log10()
    }

    #[test]
    fn patterns_are_told_apart() {
        assert!(quad(1).usable() && quad(2).usable() && x_trans().usable());
        assert_eq!((quad(1).reach(), quad(2).reach(), quad(3).reach(), x_trans().reach()), (1, 2, 3, 3));
        assert!(!Pattern { w: 2, h: 2, colours: vec![0, 1, 1, 3] }.usable());
    }

    #[test]
    fn flat_colours_stay_exact() {
        for pattern in [quad(2), quad(3), quad(4), x_trans()] {
            let truth = Mat::from_vec(60, 48, 3, [0.5, 0.2, 0.05].repeat(60 * 48));
            let out = demosaic(&mosaic(&truth, &pattern), &pattern, 0);
            assert!(out.data.iter().zip(&truth.data).all(|(a, b)| (a - b).abs() < 1e-3), "{pattern:?}");
        }
    }

    /// Compares with other ways: FOCUS_STACK_TRUTH names pictures.
    #[test]
    #[ignore]
    fn quality_with_real_pictures() {
        for file in std::env::var("FOCUS_STACK_TRUTH").unwrap().split(';') {
            let picture = Picture::read(file.as_ref()).unwrap();
            let (w, h) = (picture.pixels.w.min(1200), picture.pixels.h.min(800));
            let truth = picture.pixels.crop(0, 0, w, h).map(|v| (f32::from(v) / 65535.0).powf(2.2));
            for (name, pattern) in [("bayer", quad(1)), ("quad", quad(2)), ("nona", quad(3)), ("x-trans", x_trans())] {
                let mut raw = mosaic(&truth, &pattern);
                let noise: f32 = std::env::var("NOISE").map_or(0.0, |v| v.parse().unwrap());
                let mut seed = 77u32;
                for v in &mut raw.data {
                    let mut random = || {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        (seed >> 16) as f32 / 65536.0 - 0.5
                    };
                    *v += noise * (random() + random() + random()) * (*v + 0.002).max(0.0).sqrt() * 2.0;
                }
                let ours = quality(&demosaic(&raw, &pattern, 0), &truth);
                // four or nine pixels as one, as most programs do it
                let n = pattern.w / 2;
                let small = resize::resize(&raw, w / n, h / n);
                let other = resize::resize(&demosaic(&small, &quad(1), 0), w, h);
                println!("{name}: {ours:.2} dB, as one pixel {:.2} dB", quality(&other, &truth));
            }
        }
    }
}

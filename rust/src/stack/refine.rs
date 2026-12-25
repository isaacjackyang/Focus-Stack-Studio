//! Finds what the stacked picture is still missing close to outlines.
//!
//! Light from a blurred outline spills over what is behind it, in every photo in which the things
//! behind are sharp. So the details there are weak, and the fusion easily takes them from the wrong
//! frame. Here the program calculates how every photo should look if the stacked picture and its
//! depth were right: every surface is blurred by its distance from the focus and hides what is
//! behind it. What the real photo shows and the calculated one does not is a detail that is
//! missing, and it is added to the picture.
//!
//! How much and in which way the lens blurs is measured in the photos themselves. If they do not
//! behave like that at all, the picture stays as it is.

use super::depth::{Depth, FINE_LEVELS, detail, energy, largest};
use super::{Alignment, Monitor, Outlines, Source, Stage, each_frame, register};
use crate::cv::filter::gaussian;
use crate::cv::pyramid::{down, up};
use crate::cv::{Mat, Plane, Rgb, color, resize};
use crate::problem::Problem;
use rayon::prelude::*;

type Four = [f32; 4];

/// What the light of a point looks like when it is out of focus.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Spot {
    Disc,
    Soft,
}

/// What was found out about the lens.
#[derive(Clone, Debug)]
pub struct Lens {
    spot: Spot,
    /// the numbers in the files are the square root of the light
    root: bool,
    /// where the focus of every frame is: the difference of two is the radius of the blur in pixels
    place: Vec<f32>,
}

/// The radii that are tried.
const RADII: [f32; 15] = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 13.0, 16.0, 20.0];
/// The parts of the picture that are looked at to measure the lens, and what is around them.
const SAMPLE: usize = 128;
const AROUND: usize = 24;
/// The picture is worked on in parts of this size.
const TILE: usize = 256;
/// Surfaces that are closer to each other than this many frames do not hide each other.
const APART: f32 = 1.0;
/// A blur with a larger radius than this is cut off.
const WIDEST: usize = 118;
/// Between two photos the blur changes about equally everywhere: so strongly this is believed.
const HOLD: f64 = 0.3;
/// The lens is only understood if less than this part of the differences is left.
const EXPLAINED: f64 = 0.6;
/// What is weaker than this many times the noise is not added.
const CLEAR: f32 = 1.5;
/// Something has moved where the photos that are sharp there differ from each other by more than
/// this part of the details. From twice as much on nothing is added at all.
const MOVED: f32 = 0.01;

fn mirror(i: isize, n: usize) -> usize {
    let n = n as isize;
    let i = if i < 0 { -i } else { i };
    (if i >= n { 2 * n - 2 - i } else { i }).clamp(0, n - 1) as usize
}

/// Blurs four numbers per pixel.
fn blur(src: &[Four], w: usize, spot: Spot, r: f32) -> Vec<Four> {
    let h = src.len() / w;
    if r < 0.3 {
        return src.to_vec();
    }
    // large spots do not need all pixels
    if r > 6.0 && w % 2 == 0 && h % 2 == 0 && w.min(h) > 16 {
        let (sw, sh) = (w / 2, h / 2);
        let small: Vec<Four> = (0..sw * sh)
            .map(|i| {
                let at = (i / sw * 2) * w + i % sw * 2;
                std::array::from_fn(|c| (src[at][c] + src[at + 1][c] + src[at + w][c] + src[at + w + 1][c]) * 0.25)
            })
            .collect();
        let small = blur(&small, sw, spot, r / 2.0);
        let mut out = vec![[0.0; 4]; w * h];
        for (y, out) in out.chunks_exact_mut(w).enumerate() {
            let near = &small[y / 2 * sw..][..sw];
            let far = &small[(if y % 2 == 0 { (y / 2).max(1) - 1 } else { (y / 2 + 1).min(sh - 1) }) * sw..][..sw];
            for (x, o) in out.iter_mut().enumerate() {
                let (a, b) = (x / 2, if x % 2 == 0 { (x / 2).max(1) - 1 } else { (x / 2 + 1).min(sw - 1) });
                for c in 0..4 {
                    o[c] = near[a][c] * 0.5625 + (near[b][c] + far[a][c]) * 0.1875 + far[b][c] * 0.0625;
                }
            }
        }
        return out;
    }
    match spot {
        Spot::Disc => disc(src, w, h, r),
        Spot::Soft => soft(src, w, h, r / 2.0),
    }
}

/// Every row of a disc is a sum over neighbours, which is a difference of two running sums.
fn disc(src: &[Four], w: usize, h: usize, r: f32) -> Vec<Four> {
    let n = (r + 0.5).ceil() as isize;
    let rows: Vec<(isize, f32)> = (-n..=n)
        .map(|y| (y, (-n..=n).map(|x| (r + 0.5 - ((x * x + y * y) as f32).sqrt()).clamp(0.0, 1.0)).sum::<f32>() * 0.5))
        .filter(|row| row.1 > 0.01)
        .collect();
    let part = 0.5 / rows.iter().map(|row| row.1).sum::<f32>();
    let pad = n as usize + 1;
    let line = w + 2 * pad + 1;
    let mut sums = vec![[0f32; 4]; line * h];
    for (sums, src) in sums.chunks_exact_mut(line).zip(src.chunks_exact(w)) {
        let mut sum = [0f32; 4];
        for (x, s) in sums.iter_mut().skip(1).enumerate() {
            let v = &src[mirror(x as isize - pad as isize, w)];
            for c in 0..4 {
                sum[c] += v[c];
            }
            *s = sum;
        }
    }
    let mut out = vec![[0f32; 4]; w * h];
    for (y, out) in out.chunks_exact_mut(w).enumerate() {
        for (dy, half) in &rows {
            let sums = &sums[mirror(y as isize + dy, h) * line..][..line];
            let (from, to) = (pad as f32 + 0.5 - half, pad as f32 + 0.5 + half);
            let ((a, fa), (b, fb)) = ((from as usize, from.fract()), (to as usize, to.fract()));
            let (left, right) = (&sums[a..a + w + 1], &sums[b..b + w + 1]);
            for (x, o) in out.iter_mut().enumerate() {
                for c in 0..4 {
                    let l = left[x][c] + (left[x + 1][c] - left[x][c]) * fa;
                    o[c] += right[x][c] + (right[x + 1][c] - right[x][c]) * fb - l;
                }
            }
        }
        for v in out.iter_mut().flatten() {
            *v *= part;
        }
    }
    out
}

fn soft(src: &[Four], w: usize, h: usize, sigma: f32) -> Vec<Four> {
    let n = (sigma * 3.0).ceil() as isize;
    let taps: Vec<f32> = (-n..=n).map(|i| (-0.5 * (i as f32 / sigma).powi(2)).exp()).collect();
    let all: f32 = taps.iter().sum();
    let taps: Vec<f32> = taps.iter().map(|t| t / all).collect();
    let mut across = vec![[0f32; 4]; w * h];
    for (out, src) in across.chunks_exact_mut(w).zip(src.chunks_exact(w)) {
        for (x, o) in out.iter_mut().enumerate() {
            for (k, t) in taps.iter().enumerate() {
                let v = &src[mirror(x as isize + k as isize - n, w)];
                for c in 0..4 {
                    o[c] += v[c] * t;
                }
            }
        }
    }
    let mut out = vec![[0f32; 4]; w * h];
    for (y, out) in out.chunks_exact_mut(w).enumerate() {
        for (k, t) in taps.iter().enumerate() {
            let row = &across[mirror(y as isize + k as isize - n, h) * w..][..w];
            for (o, v) in out.iter_mut().zip(row) {
                for c in 0..4 {
                    o[c] += v[c] * t;
                }
            }
        }
    }
    out
}

/// Parts of all frames, to measure the lens.
pub struct Samples {
    corners: Vec<(usize, usize)>,
    side: usize,
    /// for every frame the numbers of all parts
    frames: Vec<Vec<f32>>,
}

fn cut(rgb: &Rgb, (x, y): (usize, usize), side: usize) -> impl Iterator<Item = &[f32]> {
    (y..y + side).map(move |y| &rgb.row(y)[3 * x..3 * (x + side)])
}

impl Samples {
    /// Chooses parts with clear details, so that every depth is there.
    pub fn choose(depth: &Depth, frames: usize) -> Self {
        let (w, h) = depth.map.size();
        let side = (SAMPLE + 2 * AROUND).min(w).min(h);
        let mut parts = vec![];
        for y in (0..=h - side).step_by(SAMPLE) {
            for x in (0..=w - side).step_by(SAMPLE) {
                let (mut sure, mut hist) = (0.0, vec![0f32; frames + 1]);
                for yy in (y..y + side).step_by(4) {
                    for xx in (x..x + side).step_by(4) {
                        let s = depth.sure.row(yy)[xx];
                        sure += s;
                        hist[(depth.map.row(yy)[xx].round().max(0.0) as usize).min(frames)] += s;
                    }
                }
                parts.push((sure, hist, (x, y)));
            }
        }
        let mut have = vec![1f32; frames + 1];
        let mut corners = vec![];
        while corners.len() < 32 && !parts.is_empty() {
            // the part that tells most about depths which are still rare
            let gain = |hist: &[f32]| hist.iter().zip(&have).map(|(a, b)| a / (b + 200.0)).sum::<f32>();
            let best = (0..parts.len()).max_by(|a, b| gain(&parts[*a].1).total_cmp(&gain(&parts[*b].1))).unwrap_or(0);
            let (_, hist, corner) = parts.swap_remove(best);
            have.iter_mut().zip(&hist).for_each(|(a, b)| *a += b);
            corners.push(corner);
        }
        Samples { corners, side, frames: vec![] }
    }

    pub fn frame(&mut self, rgb: &Rgb) {
        self.frames.push(self.corners.iter().flat_map(|c| cut(rgb, *c, self.side).flatten().copied()).collect());
    }
}

/// How well one frame agrees with the picture when that is blurred with every radius, for every
/// depth.
type Table = Vec<Vec<[f64; RADII.len()]>>;

fn cost(table: &Table, place: &[f32]) -> f64 {
    let mut all = 0.0;
    for (k, row) in table.iter().enumerate() {
        for (j, errors) in row.iter().enumerate() {
            let r = (place[j] - place[k]).abs().min(RADII[RADII.len() - 1]);
            // the parabolas through the three numbers before and after, mixed
            let i = RADII.iter().rposition(|v| *v <= r).unwrap_or(0).min(RADII.len() - 2);
            let through = |i: usize| {
                let [a, b, c] = [RADII[i], RADII[i + 1], RADII[i + 2]];
                f64::from((r - b) * (r - c) / ((a - b) * (a - c))) * errors[i]
                    + f64::from((r - a) * (r - c) / ((b - a) * (b - c))) * errors[i + 1]
                    + f64::from((r - a) * (r - b) / ((c - a) * (c - b))) * errors[i + 2]
            };
            let f = f64::from((r - RADII[i]) / (RADII[i + 1] - RADII[i]));
            let last = RADII.len() - 3;
            all += (through(i.max(1) - 1) * (1.0 - f) + through(i.min(last)) * f).max(0.0);
        }
    }
    all
}

fn places(gaps: &[f32]) -> Vec<f32> {
    let mut sum = 0.0;
    std::iter::once(0.0)
        .chain(gaps.iter().map(|g| {
            sum += g;
            sum
        }))
        .collect()
}

/// Finds the blur that explains the frames best. `None` if they do not tell.
fn measure(samples: &Samples, picture: &Rgb, map: &Plane) -> Option<Lens> {
    let n = samples.frames.len();
    let side = samples.side;
    let try_out = |spot: Spot, root: bool| -> Option<(f64, Lens)> {
        let tables: Vec<Table> = samples
            .corners
            .par_iter()
            .enumerate()
            .map(|(t, corner)| {
                let mut table = vec![vec![[0f64; RADII.len()]; n]; n];
                let light = |v: f32| if root { v * v } else { v };
                let sharp: Vec<Four> = cut(picture, *corner, side)
                    .flat_map(|row| row.chunks_exact(3))
                    .map(|p| [light(p[0]), light(p[1]), light(p[2]), 0.0])
                    .collect();
                let d = |x: usize, y: usize| map.row(corner.1 + y)[corner.0 + x];
                // only surfaces without jumps around them
                let mut clean = vec![usize::MAX; side * side];
                for y in AROUND.min(side)..side.saturating_sub(AROUND) {
                    for x in AROUND.min(side)..side.saturating_sub(AROUND) {
                        let here = d(x, y);
                        let j = here.round();
                        let r = AROUND * 2 / 3;
                        let even = [(r, 0), (0, r), (r, 2 * r), (2 * r, r), (r / 2, r / 2), (r / 2, r * 3 / 2), (r * 3 / 2, r / 2), (r * 3 / 2, r * 3 / 2)]
                            .iter()
                            .all(|(dx, dy)| (d(x + dx - r, y + dy - r) - here).abs() < 0.8);
                        if (here - j).abs() < 0.35 && even && j >= 0.0 && (j as usize) < n {
                            clean[y * side + x] = j as usize;
                        }
                    }
                }
                for (i, r) in RADII.iter().enumerate() {
                    let soft = blur(&sharp, side, spot, *r);
                    for (k, table) in table.iter_mut().enumerate() {
                        let real = &samples.frames[k][t * side * side * 3..][..side * side * 3];
                        for ((s, f), j) in soft.iter().zip(real.chunks_exact(3)).zip(&clean) {
                            if *j != usize::MAX {
                                for c in 0..3 {
                                    let v = if root { s[c].max(0.0).sqrt() } else { s[c] };
                                    table[*j][i] += f64::from((v - f[c]).powi(2).min(0.01));
                                }
                            }
                        }
                    }
                }
                table
            })
            .collect();
        let mut table = vec![vec![[0f64; RADII.len()]; n]; n];
        for t in &tables {
            for (a, b) in table.iter_mut().flatten().flatten().zip(t.iter().flatten().flatten()) {
                *a += b;
            }
        }
        // first all gaps alike, then every one for itself
        let mut best = (f64::MAX, 0.0);
        for i in 0..90 {
            let step = 0.05 * 1.07f32.powi(i);
            let c = cost(&table, &places(&vec![step; n - 1]));
            if c < best.0 {
                best = (c, step);
            }
        }
        let (_, step) = best;
        let mut gaps = vec![step; n - 1];
        // a gap that nothing is known about stays like the others
        let hold = cost(&table, &places(&gaps)) * HOLD;
        let total = |gaps: &[f32]| {
            cost(&table, &places(gaps)) + hold * gaps.iter().map(|g| f64::from((g / step).ln().powi(2))).sum::<f64>() / n as f64
        };
        let mut now = total(&gaps);
        for size in [1.3f32, 1.12, 1.05, 1.02] {
            for _ in 0..6 {
                let before = now;
                for g in 0..gaps.len() {
                    for f in [size, 1.0 / size] {
                        let old = gaps[g];
                        gaps[g] = (old * f).clamp(step * 0.2, step * 5.0);
                        let c = total(&gaps);
                        if c < now {
                            now = c;
                        } else {
                            gaps[g] = old;
                        }
                    }
                }
                if now >= before {
                    break;
                }
            }
        }
        let place = places(&gaps);
        let without = cost(&table, &vec![0.0; n]);
        let with = cost(&table, &place);
        // the blur must change by a pixel at least, or there is nothing to learn from it
        (place[n - 1] > 1.0 && with < EXPLAINED * without).then_some((with, Lens { spot, root, place }))
    };
    let all = [(Spot::Disc, false), (Spot::Soft, false), (Spot::Disc, true), (Spot::Soft, true)];
    all.into_iter().filter_map(|(s, r)| try_out(s, r)).min_by(|a, b| a.0.total_cmp(&b.0)).map(|v| v.1)
}

struct Model<'a> {
    lens: &'a Lens,
    picture: &'a Rgb,
    map: &'a Plane,
    margin: usize,
}

impl Model<'_> {
    /// How frame `k` should look in a part of the picture, and how much of the light of the things
    /// themselves gets through what is in front of them.
    fn show(&self, k: usize, x0: usize, y0: usize, w: usize, h: usize) -> Vec<Four> {
        let m = self.margin;
        let (iw, ih) = self.map.size();
        let (tw, th) = (w + 2 * m, h + 2 * m);
        let n = self.lens.place.len();
        let mut sharp = Vec::with_capacity(tw * th);
        let mut deep = Vec::with_capacity(tw * th);
        for y in 0..th {
            let y = mirror((y0 + y) as isize - m as isize, ih);
            let (rgb, map) = (self.picture.row(y), self.map.row(y));
            for x in 0..tw {
                let x = mirror((x0 + x) as isize - m as isize, iw);
                let p = &rgb[3 * x..3 * x + 3];
                sharp.push(if self.lens.root { [p[0] * p[0], p[1] * p[1], p[2] * p[2], 1.0] } else { [p[0], p[1], p[2], 1.0] });
                deep.push(map[x].clamp(0.0, n as f32 - 1.0));
            }
        }
        let low = deep.iter().copied().fold(f32::MAX, f32::min) as usize;
        let high = (deep.iter().copied().fold(0.0, f32::max).ceil() as usize).min(n - 1);
        let inner = |i: usize| (i / w + m) * tw + i % w + m;
        // the layers before this one are in front
        let first: Vec<usize> = (0..w * h).map(|i| (deep[inner(i)] - APART + 1.0).floor().max(0.0) as usize).collect();
        let mut sum = vec![[0f32; 4]; w * h];
        let mut front = vec![[0f32; 4]; w * h];
        let mut layer = vec![];
        for j in low..=high {
            let r = (self.lens.place[j] - self.lens.place[k]).abs();
            // only what is close enough to be seen in this part
            let reach = if self.lens.spot == Spot::Soft { 1.4 * r } else { r };
            let close = (reach.ceil() as usize + 2).next_multiple_of(8).min(m);
            let (skip, lw) = (m - close, w + 2 * close);
            let mut empty = true;
            layer.clear();
            for y in skip..th - skip {
                let row = y * tw + skip..y * tw + skip + lw;
                layer.extend(sharp[row.clone()].iter().zip(&deep[row]).map(|(p, d)| {
                    let part = (1.0 - (d - j as f32).abs()).max(0.0);
                    empty &= part == 0.0;
                    p.map(|v| v * part)
                }));
            }
            if empty {
                continue;
            }
            let layer = blur(&layer, lw, self.lens.spot, r);
            for (i, ((sum, front), first)) in sum.iter_mut().zip(&mut front).zip(&first).enumerate() {
                let v = &layer[(i / w + close) * lw + i % w + close];
                for c in 0..4 {
                    sum[c] += v[c];
                }
                if *first > j {
                    *front = *sum;
                }
            }
        }
        for (i, (sum, front)) in sum.iter_mut().zip(&front).enumerate() {
            let rest = sum[3] - front[3];
            let own = &sharp[inner(i)];
            let through = (1.0 - front[3]).clamp(0.0, 1.0);
            let much = front[3].max(1.0);
            for c in 0..3 {
                let behind = if rest > 1e-3 { (sum[c] - front[c]) / rest } else { own[c] };
                let light = front[c] / much + through * behind;
                sum[c] = if self.lens.root { light.max(0.0).sqrt() } else { light };
            }
            sum[3] = through;
        }
        sum
    }

    /// Leaves in a registered frame only what the model does not explain, close to outlines. Gives
    /// back how much of the light of the things themselves gets through.
    fn compare(&self, k: usize, frame: &mut Rgb, cover: &Plane, near: &Plane) -> Plane {
        let (w, h) = self.map.size();
        let mut through = Plane::new(w, h, 1);
        let parts = frame.data.par_chunks_mut(w * 3 * TILE).zip(through.data.par_chunks_mut(w * TILE));
        parts.enumerate().for_each(|(row, (rest, through))| {
            let (y0, th) = (row * TILE, through.len() / w);
            let shown: Vec<(usize, Option<Vec<Four>>)> = (0..w.div_ceil(TILE))
                .into_par_iter()
                .map(|x| {
                    let (x0, tw) = (x * TILE, TILE.min(w - x * TILE));
                    let any = (y0..y0 + th).any(|y| near.row(y)[x0..x0 + tw].iter().any(|v| *v > 0.001));
                    (x0, any.then(|| self.show(k, x0, y0, tw, th)))
                })
                .collect();
            for (y, (rest, through)) in rest.chunks_exact_mut(3 * w).zip(through.chunks_exact_mut(w)).enumerate() {
                for (x0, shown) in &shown {
                    let tw = TILE.min(w - x0);
                    let Some(shown) = shown else {
                        rest[3 * x0..3 * (x0 + tw)].fill(0.0);
                        continue;
                    };
                    for (x, p) in shown[y * tw..(y + 1) * tw].iter().enumerate().map(|(x, p)| (x0 + x, p)) {
                        let seen = if cover.row(y0 + y)[x] > 0.99 { near.row(y0 + y)[x] } else { 0.0 };
                        rest[3 * x..3 * x + 3].iter_mut().zip(p).for_each(|(r, p)| *r = (*r - p) * seen);
                        through[x] = p[3] * seen;
                    }
                }
            }
        });
        through
    }
}

/// Where outlines are close, from 0 to 1.
fn outlines(map: &Plane, reach: usize) -> Plane {
    let (w, h) = map.size();
    let cell = 8;
    let (cw, ch) = (w.div_ceil(cell), h.div_ceil(cell));
    let jump = Plane::build(cw, ch, |i| {
        let (x, y) = (i % cw * cell, i / cw * cell);
        let (mut low, mut high) = (f32::MAX, f32::MIN);
        for y in y.saturating_sub(1)..(y + cell + 1).min(h) {
            for v in &map.row(y)[x.saturating_sub(1)..(x + cell + 1).min(w)] {
                (low, high) = (low.min(*v), high.max(*v));
            }
        }
        if high - low > APART { 1.0 } else { 0.0 }
    });
    let r = reach.div_ceil(cell) + 1;
    let wide = largest(&jump, r);
    let smooth = gaussian(&wide, 1.0);
    resize::resize(&smooth, cw * cell, ch * cell).crop(0, 0, w, h)
}

/// What the frames tell about the missing details of one size.
struct Level {
    /// the details themselves, each frame counting by `weight`
    sum: Rgb,
    /// the `weight`, the clearest detail, and of the frames that are focused there: the sum of the
    /// squares, the number and the sum of the details
    more: Mat<f32>,
    /// how clear the details are that the picture already has
    known: Plane,
    /// how bright the picture is, and its depth
    shade: Plane,
    place: Plane,
}

/// Adds the missing details to the picture.
pub fn refine(
    source: &(impl Source + ?Sized),
    alignment: &Alignment,
    depth: &Depth,
    mut picture: Rgb,
    samples: &Samples,
    ahead: usize,
    monitor: &Monitor,
) -> Result<(Rgb, Outlines), Problem> {
    let frames = alignment.frames();
    let n = frames.len();
    // the depth without the frames that are not used
    let map = depth.map.map(|d| {
        let k = frames.iter().rposition(|f| *f as f32 <= d).unwrap_or(0);
        k as f32 + frames.get(k + 1).map_or(0.0, |next| (d - frames[k] as f32) / (next - frames[k]) as f32)
    });
    let Some(lens) = measure(samples, &picture, &map) else { return Ok((picture, Outlines::Unclear)) };
    let widest = lens.place[n - 1].ceil() as usize;
    let near = outlines(&map, widest.min(WIDEST) + 4);
    if near.max() <= 0.0 {
        return Ok((picture, Outlines::Added));
    }
    let model = Model { lens: &lens, picture: &picture, map: &map, margin: (widest + 2).min(WIDEST).next_multiple_of(8) };
    let mut levels: Vec<Level> = vec![];
    let (mut level, mut shade, mut place) = (picture.clone(), color::gray(&picture), map.clone());
    for l in 0..FINE_LEVELS {
        let next = down(&level);
        let mut known = energy(&detail(&level, &next));
        known.par_rows().for_each(|(y, out)| {
            out.iter_mut().zip(shade.row(y)).for_each(|(v, s)| *v /= depth.noise[l].at(*s));
        });
        let small = (down(&shade), down(&place));
        levels.push(Level { sum: Rgb::new(level.w, level.h, 3), more: Mat::new(level.w, level.h, 7), known, shade, place });
        (level, (shade, place)) = (next, small);
    }
    drop((level, shade, place));
    each_frame(source, &frames, ahead, |k, i, photo| {
        let (mut level, cover) = register(&photo, alignment, i);
        drop(photo);
        let mut through = model.compare(k, &mut level, &cover, &near);
        for (l, out) in levels.iter_mut().enumerate() {
            let next = down(&level);
            let fine = detail(&level, &next);
            let strength = energy(&fine);
            out.sum.par_rows().zip(out.more.par_rows()).for_each(|((y, sum), (_, more))| {
                let (strength, through, shade, place) = (strength.row(y), through.row(y), out.shade.row(y), out.place.row(y));
                for (x, (sum, more)) in sum.chunks_exact_mut(3).zip(more.chunks_exact_mut(7)).enumerate() {
                    let clear = strength[x] / depth.noise[l].at(shade[x]);
                    let weight = clear.max(1.0) * (through[x] + 1e-4);
                    let focused = (1.0 - (place[x] - k as f32).abs() / 1.5).max(0.0);
                    sum.iter_mut().zip(&fine.row(y)[3 * x..]).for_each(|(s, v)| *s += v * weight);
                    more[0] += weight;
                    more[1] = more[1].max(clear);
                    let own = &fine.row(y)[3 * x..3 * x + 3];
                    more[2] += focused * own.iter().map(|v| v * v).sum::<f32>();
                    more[4..].iter_mut().zip(own).for_each(|(m, v)| *m += focused * v);
                    more[3] += focused;
                }
            });
            if l + 1 < FINE_LEVELS {
                (level, through) = (next, down(&through));
            }
        }
        monitor.step(Stage::Refine, (k + 1) as f32 / n as f32)
    })?;

    let mut missing: Option<Rgb> = None;
    for (l, Level { mut sum, more, known, shade, .. }) in levels.into_iter().enumerate().rev() {
        let around = 4.0 / f64::from(1u32 << l);
        let known = gaussian(&known, around);
        let differ = Plane::build(more.w, more.h, |i| {
            let m = &more.data[7 * i..7 * i + 7];
            let count = m[3].max(1e-3);
            let mean = (m[4] * m[4] + m[5] * m[5] + m[6] * m[6]) / (count * count);
            (m[2] / count - mean).max(0.0) / 3.0 / depth.noise[l].at(shade.data[i])
        });
        let differ = gaussian(&differ, around);
        let soft = missing.map(|m| up(&m, sum.w, sum.h));
        sum.par_rows().for_each(|(y, out)| {
            for (x, (o, more)) in out.chunks_exact_mut(3).zip(more.row(y).chunks_exact(7)).enumerate() {
                let moved = differ.row(y)[x] / known.row(y)[x].max(1e-6) / MOVED;
                let part = (1.0 - CLEAR / more[1].max(1e-6)).max(0.0) * (2.0 - moved).clamp(0.0, 1.0);
                o.iter_mut().for_each(|v| *v *= part / more[0].max(1e-6));
            }
            if let Some(soft) = &soft {
                out.iter_mut().zip(soft.row(y)).for_each(|(o, s)| *o += s);
            }
        });
        missing = Some(sum);
    }
    let missing = missing.expect("there is a level");
    picture.data.par_iter_mut().zip(&missing.data).for_each(|(p, m)| *p += m);
    Ok((picture, Outlines::Added))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_out_how_the_lens_blurs() {
        let (side, n) = (SAMPLE + 2 * AROUND, 5);
        let mut seed = 9u32;
        let mut noise = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as f32 / 65536.0
        };
        let raw = Rgb::from_vec(side, side, 3, (0..side * side * 3).map(|_| noise()).collect());
        let picture = gaussian(&raw, 0.8).map(|v| (0.5 + 2.0 * (v - 0.5)).clamp(0.05, 1.0));
        for (spot, root) in [(Spot::Disc, false), (Spot::Soft, false), (Spot::Disc, true)] {
            let place = [0.0, 1.6, 3.2, 5.6, 7.2];
            let light = |v: f32| if root { v * v } else { v };
            let sharp: Vec<Four> = picture.data.chunks_exact(3).map(|p| [light(p[0]), light(p[1]), light(p[2]), 0.0]).collect();
            let mut samples = Samples { corners: vec![(0, 0)], side, frames: vec![vec![]; n] };
            for (k, frame) in samples.frames.iter_mut().enumerate() {
                let near = blur(&sharp, side, spot, place[k]);
                *frame = near.iter().flat_map(|v| [v[0], v[1], v[2]]).map(|v| if root { v.sqrt() } else { v }).collect();
            }
            // everything is as far away as the focus of the first frame
            let lens = measure(&samples, &picture, &Plane::new(side, side, 1)).expect("the blur is clear");
            assert_eq!((lens.spot, lens.root), (spot, root));
            for (found, real) in lens.place.iter().zip(place) {
                assert!((found - real).abs() < 0.25, "{spot:?} {root}: {:?}", lens.place);
            }
        }
    }

    #[test]
    fn blur_keeps_the_light() {
        for spot in [Spot::Disc, Spot::Soft] {
            for r in [0.0, 0.7, 3.3, 9.0, 21.0] {
                for v in blur(&vec![[0.25, 0.5, 0.75, 1.0]; 64 * 48], 64, spot, r) {
                    assert!((0..4).all(|c| (v[c] - 0.25 * (c + 1) as f32).abs() < 2e-3), "{spot:?} {r}: {v:?}");
                }
            }
        }
    }
}

//! Finds out for every place which frame is focused there.

use super::check::{Check, Watch};
use super::noise::{Noise, of_levels};
use super::{Alignment, Monitor, Source, Stage, each_frame, register};
use crate::cv::filter::{gaussian, symmetric};
use crate::cv::pyramid::{down, up};
use crate::cv::{Border, Mat, Plane, Rgb, color, resize};
use crate::problem::Problem;
use rayon::prelude::*;

/// The levels of the pyramid that tell whether something is in focus: the finest details.
pub const FINE_LEVELS: usize = 3;
/// At most this many numbers are kept to compare all frames everywhere.
const VOLUME: usize = 80_000_000;
/// What a step to the next frame and what a jump to any other frame costs between two neighbours.
const STEP: f32 = 0.04;
const JUMP: f32 = 1.0;
/// How much easier a jump is at an edge of the picture.
const EDGE: f32 = 8.0;
/// How much the two finest levels count for finding the focus.
const PARTS: [f32; 2] = [0.4, 0.6];
/// Details that are weaker than this part of a strong edge close by may only be the border of its
/// blur.
const WEAK: f32 = 0.003;

pub struct Depth {
    /// The number of the sharpest frame, with fractions between two frames.
    pub map: Plane,
    /// How sure that is, from 0 to 1.
    pub sure: Plane,
    /// The noise in every one of the finest levels.
    pub noise: Vec<Noise>,
    /// Places that deserve a second look.
    pub check: Check,
}

/// The mean square of the details of all colours, of the place and its closest neighbours.
pub fn energy(detail: &Rgb) -> Plane {
    let square = Plane::build(detail.w, detail.h, |i| {
        let p = &detail.data[3 * i..3 * i + 3];
        (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) * (1.0 / 3.0)
    });
    symmetric(&square, &[0.375, 0.25, 0.0625], Border::Reflect101)
}

/// The mean strength of the details of a place and its closest neighbours. A strong edge spreads
/// less over its neighbours here than in `energy`.
pub fn strength(detail: &Rgb) -> Plane {
    let size = Plane::build(detail.w, detail.h, |i| {
        let p = &detail.data[3 * i..3 * i + 3];
        ((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) * (1.0 / 3.0)).sqrt()
    });
    symmetric(&size, &[0.375, 0.25, 0.0625], Border::Reflect101)
}

/// The largest number within a square around every place.
pub fn largest(src: &Plane, radius: usize) -> Plane {
    let row = |src: &Plane| {
        let mut out = Plane::new(src.h, src.w, 1);
        // turned by a quarter, so that doing it twice covers both directions
        out.par_rows().for_each(|(x, out)| {
            let (a, b) = (x.saturating_sub(radius), (x + radius).min(src.w - 1));
            for (y, o) in out.iter_mut().enumerate() {
                *o = src.row(y)[a..=b].iter().copied().fold(f32::MIN, f32::max);
            }
        });
        out
    };
    row(&row(src))
}

/// What the level has and the next one does not have.
pub fn detail(level: &Rgb, next: &Rgb) -> Rgb {
    let mut soft = up(next, level.w, level.h);
    let n = level.w * level.c;
    soft.par_rows().for_each(|(y, out)| {
        for (o, v) in out.iter_mut().zip(&level.data[y * n..]) {
            *o = v - *o;
        }
    });
    soft
}

pub fn measure(
    source: &(impl Source + ?Sized),
    alignment: &Alignment,
    ahead: usize,
    monitor: &Monitor,
) -> Result<Depth, Problem> {
    let (w, h) = (alignment.width, alignment.height);
    let frames = alignment.frames();
    let n = frames.len();
    let mut cell = if w * h <= 4_000_000 { 2 } else { 4 };
    while (w / cell) * (h / cell) * n > VOLUME {
        cell *= 2;
    }
    let (cw, ch) = (w.div_ceil(cell), h.div_ceil(cell));
    let white = of_levels(FINE_LEVELS);
    let mut slices: Vec<Plane> = Vec::with_capacity(n);
    let mut noises: Vec<Vec<Noise>> = vec![vec![]; FINE_LEVELS];
    let mut mixed_noise = vec![];
    // the brightness of the sharpest frame so far, everywhere
    let mut sharpest = Plane::filled(w, h, 1, -1.0);
    let mut guide = Plane::new(w, h, 1);
    let mut step = 1.0f32 / 65535.0;
    let mut watch = Watch::new(w, h);
    each_frame(source, &frames, ahead, |k, i, picture| {
        if picture.bits == 8 {
            step = 1.0 / 255.0;
        }
        let (rgb, cover) = register(&picture, alignment, i);
        drop(picture);
        let gray = color::gray(&rgb);
        watch.frame(&rgb, &cover);
        let mut level = rgb;
        let mut brightness = gray.clone();
        let mut seen = cover.clone();
        let mut mixed = Plane::new(cw, ch, 1);
        let mut fine = vec![];
        for l in 0..FINE_LEVELS {
            let next = down(&level);
            let d = detail(&level, &next);
            let e = energy(&d);
            noises[l].push(Noise::measure(&e, &brightness, &seen));
            let strong = strength(&d);
            watch.level(l, &strong);
            if let Some(part) = PARTS.get(l) {
                let small = resize::resize(&strong, cw, ch);
                mixed.par_rows().for_each(|(y, out)| {
                    for (o, v) in out.iter_mut().zip(small.row(y)) {
                        *o += v * v / white[l] * part;
                    }
                });
                fine.push(e);
            }
            level = next;
            brightness = down(&brightness);
            seen = down(&seen);
        }
        let coarse = up(&fine[1], w, h);
        let sharp = Plane::build(w, h, |i| {
            if cover.data[i] > 0.99 { fine[0].data[i] / white[0] + coarse.data[i] / white[1] } else { 0.0 }
        });
        guide.par_rows().zip(sharpest.par_rows()).for_each(|((y, g), (_, best))| {
            for (((g, best), s), v) in g.iter_mut().zip(best).zip(sharp.row(y)).zip(gray.row(y)) {
                if s > best {
                    (*best, *g) = (*s, *v);
                }
            }
        });
        let small_cover = resize::resize(&cover, cw, ch);
        mixed_noise.push(Noise::measure(&mixed, &resize::resize(&gray, cw, ch), &small_cover));
        // a frame knows nothing about what it does not show
        mixed.par_rows().for_each(|(y, out)| {
            for (o, c) in out.iter_mut().zip(small_cover.row(y)) {
                if *c < 0.98 {
                    *o = 0.0;
                }
            }
        });
        slices.push(mixed);
        monitor.step(Stage::Depth, 0.85 * (k + 1) as f32 / n as f32)
    })?;

    // the rounding of the numbers in the files alone makes about this much noise
    let least = 0.05 * step * step;
    let noise: Vec<Noise> = noises.iter().map(|all| Noise::join(all, least)).collect();
    let mixed_noise = Noise::join(&mixed_noise, least);
    let small_guide = resize::resize(&guide, cw, ch);
    let (cost, sure) = costs(&slices, &small_guide, &mixed_noise, w.max(h) / 83 / cell);
    drop(slices);
    let cells = smooth(&cost, n, &small_guide);
    monitor.step(Stage::Depth, 0.95)?;
    let (mut map, sure) = enlarge(&cells, &sure, &small_guide, &guide);
    // so far this counts only the frames that are used
    if n < alignment.used.len() {
        let top = n as f32 - 1.0;
        map = map.map(|d| {
            let i = d.clamp(0.0, top);
            let (a, b) = (frames[i as usize] as f32, frames[(i as usize + 1).min(n - 1)] as f32);
            a + (b - a) * i.fract()
        });
    }
    monitor.step(Stage::Depth, 1.0)?;
    Ok(Depth { map, sure, noise, check: watch.finish() })
}

/// How little every frame fits to every cell, from 0 to 1, and how clear the choice is there. The
/// numbers of one cell lie next to each other.
fn costs(slices: &[Plane], guide: &Plane, noise: &Noise, radius: usize) -> (Vec<f32>, Plane) {
    let (w, h) = guide.size();
    let n = slices.len();
    let wide: Vec<Plane> = slices.par_iter().map(|s| gaussian(s, 4.0)).collect();
    let top = Plane::build(w, h, |i| slices.iter().map(|s| s.data[i]).fold(0.0, f32::max));
    let strong = largest(&top, radius);
    let mut cost = vec![0.0f32; w * h * n];
    let mut sure = Plane::new(w, h, 1);
    cost.par_chunks_mut(w * n).zip(sure.par_rows()).for_each_init(
        || vec![0.0f32; n],
        |around, (cost, (y, sure))| {
            for (x, (cost, sure)) in cost.chunks_exact_mut(n).zip(sure.iter_mut()).enumerate() {
                let i = y * w + x;
                let noise = noise.at(guide.data[i]);
                let (mut top, mut wide_top, mut wide_low) = (0.0f32, 0.0f32, f32::MAX);
                for k in 0..n {
                    // how many times stronger than noise the details are
                    cost[k] = (slices[k].data[i] / noise - 1.0).max(0.0);
                    top = top.max(cost[k]);
                    // over a larger area even details that are weaker than the noise make a difference
                    around[k] = wide[k].data[i] / noise;
                    wide_top = wide_top.max(around[k]);
                    wide_low = wide_low.min(around[k]);
                }
                let doubt = strong.data[i] / noise * WEAK;
                let here = top * top / (top * top + 1.0 + doubt * doubt);
                let range = wide_top - wide_low;
                let there = (1.0 - here) * range * range / (range * range + 0.01 + doubt * doubt);
                for (c, a) in cost.iter_mut().zip(around.iter()) {
                    *c = here * (1.0 - (*c / top.max(1e-9)).sqrt())
                        + there * (1.0 - ((a - wide_low) / range.max(1e-9)).sqrt());
                }
                *sure = here + there;
            }
        },
    );
    (cost, sure)
}

/// Goes one step along a line: adds the cheapest way to come here from the cell before.
#[inline(always)]
fn advance(before: &[f32], cost: &[f32], jump: f32, now: &mut [f32]) {
    let n = cost.len();
    let least = before.iter().copied().fold(f32::MAX, f32::min);
    for d in 0..n {
        let mut way = before[d].min(least + jump);
        if d > 0 {
            way = way.min(before[d - 1] + STEP);
        }
        if d + 1 < n {
            way = way.min(before[d + 1] + STEP);
        }
        now[d] = cost[d] + way - least;
    }
}

/// Chooses a frame for every cell so that neighbours have the same one or the next one, except
/// where the picture has an edge (Hirschmüller, "Stereo Processing by Semiglobal Matching").
/// Places without any detail get what fits to their surroundings.
fn smooth(cost: &[f32], n: usize, guide: &Plane) -> Plane {
    let (w, h) = guide.size();
    let line = w * n;
    let jump = |a: usize, b: usize| {
        let unlike = (guide.data[a] - guide.data[b]).abs();
        (JUMP / (1.0 + unlike * EDGE)).max(1.5 * STEP)
    };
    let mut total = vec![0.0f32; cost.len()];
    // along the rows
    total.par_chunks_mut(line).enumerate().for_each(|(y, total)| {
        let cost = &cost[y * line..(y + 1) * line];
        let (mut before, mut now) = (vec![0.0f32; n], vec![0.0f32; n]);
        for forward in [true, false] {
            before.fill(0.0);
            for k in 0..w {
                let x = if forward { k } else { w - 1 - k };
                let from = if k == 0 { x } else if forward { x - 1 } else { x + 1 };
                advance(&before, &cost[x * n..(x + 1) * n], jump(y * w + x, y * w + from), &mut now);
                for (t, v) in total[x * n..(x + 1) * n].iter_mut().zip(&now) {
                    *t += v;
                }
                std::mem::swap(&mut before, &mut now);
            }
        }
    });
    // from row to row, straight and diagonally
    for downwards in [true, false] {
        let mut before = vec![0.0f32; line * 3];
        let mut now = vec![0.0f32; line * 3];
        for k in 0..h {
            let y = if downwards { k } else { h - 1 - k };
            let from = if k == 0 { y } else if downwards { y - 1 } else { y + 1 };
            let total = &mut total[y * line..(y + 1) * line];
            now.par_chunks_mut(3 * n).zip(total.par_chunks_mut(n)).with_min_len(64).enumerate().for_each(
                |(x, (now, total))| {
                    let here = &cost[(y * w + x) * n..(y * w + x + 1) * n];
                    for (dir, now) in now.chunks_exact_mut(n).enumerate() {
                        let px = (x + dir).wrapping_sub(1);
                        if k == 0 || px >= w {
                            now.copy_from_slice(here);
                        } else {
                            let at = (px * 3 + dir) * n;
                            advance(&before[at..at + n], here, jump(y * w + x, from * w + px), now);
                        }
                        for (t, v) in total.iter_mut().zip(now.iter()) {
                            *t += v;
                        }
                    }
                },
            );
            std::mem::swap(&mut before, &mut now);
        }
    }
    Plane::build(w, h, |i| {
        let t = &total[i * n..(i + 1) * n];
        let best = (0..n).min_by(|a, b| t[*a].total_cmp(&t[*b])).unwrap_or(0);
        if best == 0 || best + 1 == n {
            return best as f32;
        }
        // the lowest place of a parabola through the three costs
        let (a, b, c) = (t[best - 1], t[best], t[best + 1]);
        let bend = a - 2.0 * b + c;
        best as f32 + if bend > 1e-6 { (0.5 * (a - c) / bend).clamp(-0.5, 0.5) } else { 0.0 }
    })
}

/// Enlarges the depth to the size of the picture. Every pixel gets the depth of those cells around
/// it that look like it, so the steps in the depth lie exactly on the edges of the picture.
fn enlarge(cells: &Plane, sure: &Plane, small: &Plane, guide: &Plane) -> (Plane, Plane) {
    let (w, h) = guide.size();
    let (sx, sy) = (cells.w as f32 / w as f32, cells.h as f32 / h as f32);
    let mut both = Mat::<f32>::new(w, h, 2);
    both.par_rows().for_each(|(y, out)| {
        let cy = (y as f32 + 0.5) * sy - 0.5;
        let y0 = cy.floor() as isize - 1;
        for (x, o) in out.chunks_exact_mut(2).enumerate() {
            let cx = (x as f32 + 0.5) * sx - 0.5;
            let x0 = cx.floor() as isize - 1;
            let g = guide.data[y * w + x];
            let mut near = [(0.0f32, 0.0f32, 0.0f32); 16];
            let mut best = (0.0f32, 0.0f32);
            for (k, slot) in near.iter_mut().enumerate() {
                let (ix, iy) = (x0 + (k % 4) as isize, y0 + (k / 4) as isize);
                let i = iy.clamp(0, cells.h as isize - 1) as usize * cells.w + ix.clamp(0, cells.w as isize - 1) as usize;
                let far = (ix as f32 - cx).powi(2) + (iy as f32 - cy).powi(2);
                let unlike = (g - small.data[i]) * 12.0;
                let weight = (-0.8 * far).exp() * (0.02 + sure.data[i]) / (1.0 + unlike * unlike);
                *slot = (weight, cells.data[i], sure.data[i]);
                if weight > best.0 {
                    best = (weight, cells.data[i]);
                }
            }
            let (mut sum, mut d, mut s) = (0.0, 0.0, 0.0);
            for (weight, depth, sure) in near {
                if (depth - best.1).abs() <= 1.0 {
                    sum += weight;
                    d += weight * depth;
                    s += weight * sure;
                }
            }
            o[0] = d / sum;
            o[1] = s / sum;
        }
    });
    (Plane::build(w, h, |i| both.data[2 * i]), Plane::build(w, h, |i| both.data[2 * i + 1]))
}

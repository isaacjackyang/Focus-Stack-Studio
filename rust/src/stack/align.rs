//! Finds out how the frames lie on each other.
//!
//! Frames that follow each other are nearly equally sharp, so they can be compared much better than
//! frames that are far apart. Every frame is compared with the next two, and then the poses are
//! chosen that agree best with all of the comparisons.

use super::lens::{self, Between, Evidence, Model, Net};
use super::{Monitor, Source, Stage, each_frame};
use crate::cv::ecc::{Match, Motion, Prepared, find_pose};
use crate::cv::filter::gaussian;
use crate::cv::warp::{NUMBERS, Pose, warp_plane};
use crate::cv::{Plane, Rgb, color, phase, resize, stats};
use crate::problem::Problem;
use rayon::prelude::*;
use std::collections::VecDeque;

/// The longest side of the images that are compared.
const FINE: usize = 2048;
const COARSE: usize = 256;
/// The longest side of the images the brightness is compared with.
const TINY: usize = 96;
/// A frame is compared with this many before it.
const REACH: usize = 2;

#[derive(Clone, Debug)]
pub struct Alignment {
    /// The frame that is not moved.
    pub reference: usize,
    /// Where to read in every frame for a place in the reference, for things that are in focus there.
    pub poses: Vec<Pose>,
    /// Makes the frames as bright as the reference, for red, green and blue.
    pub gains: Vec<[f32; 3]>,
    /// `false` for frames that show something else than the others.
    pub used: Vec<bool>,
    /// How well a frame fits to its neighbours, 1 is perfect.
    pub correlation: Vec<f64>,
    /// What the lens does besides zooming: "plain", "phone" or "parallax".
    pub lens: &'static str,
    pub width: usize,
    pub height: usize,
}

impl Alignment {
    /// How much the field of view changes from the widest to the narrowest frame, 0.1 is 10 %.
    pub fn breathing(&self) -> f64 {
        let scales = || self.frames().into_iter().map(|i| self.poses[i].scale());
        scales().fold(f64::MIN, f64::max) / scales().fold(f64::MAX, f64::min) - 1.0
    }

    /// The numbers of the frames that are used.
    pub fn frames(&self) -> Vec<usize> {
        (0..self.used.len()).filter(|i| self.used[*i]).collect()
    }
}

/// What is kept of a frame for comparing it.
struct Look {
    index: usize,
    /// from coarse to fine
    levels: Vec<Prepared>,
    coarse: Plane,
    tiny: Rgb,
}

/// Two frames that were compared: a place in `a` is at `pose` of that place in `b`.
struct Link {
    a: usize,
    b: usize,
    found: Match,
    evidence: Option<Evidence>,
    /// logarithm of how much brighter `b` is than `a`
    brighter: [f64; 3],
}

pub fn align(source: &(impl Source + ?Sized), search: bool, ahead: usize, monitor: &Monitor) -> Result<Alignment, Problem> {
    let n = source.len();
    let all: Vec<usize> = (0..n).collect();
    let mut size = None;
    let mut before: VecDeque<Look> = VecDeque::new();
    let mut links: Vec<Link> = vec![];
    let mut sharp: Vec<Plane> = vec![];
    monitor.step(Stage::Align, 0.0)?;
    each_frame(source, &all, ahead, |_, i, picture| {
        let this = picture.size();
        if this.0.min(this.1) < 64 {
            return Err(Problem::TooSmall(this.0, this.1));
        }
        let expected = *size.get_or_insert(this);
        if this != expected {
            return Err(Problem::Size { name: source.name(i), size: this, expected });
        }
        let net = Net::new(this.0, this.1);
        let (look, detail) = Look::new(i, &picture.numbers(), &net);
        sharp.push(detail);
        let found: Vec<Option<Link>> = before.par_iter().map(|other| compare(other, &look, search, net)).collect();
        links.extend(found.into_iter().flatten());
        before.push_back(look);
        if before.len() > REACH {
            before.pop_front();
        }
        monitor.step(Stage::Align, (i + 1) as f32 / n as f32)
    })?;
    let (width, height) = size.expect("there are frames");
    Ok(solve(&links, &sharp, width, height))
}

impl Look {
    fn new(index: usize, picture: &Rgb, net: &Net) -> (Self, Plane) {
        let (w, h) = picture.size();
        let (tw, th) = resize::fit(w, h, TINY);
        let gray = color::gray(picture);
        let (fw, fh) = resize::fit(w, h, FINE);
        let mut planes = vec![resize::resize(&gray, fw, fh)];
        let sharp = lens::sharpness(&planes[0], &gaussian(&planes[0], 1.5), net);
        while let Some(last) = planes.last().filter(|p| p.w.max(p.h) > COARSE) {
            let (w, h) = resize::fit(w, h, last.w.max(last.h).div_ceil(2));
            planes.push(resize::resize(last, w, h));
        }
        planes.reverse();
        let levels = planes.par_iter().map(|p| Prepared::new(&even(p))).collect();
        (Look { index, levels, coarse: even(&planes[0]), tiny: resize::resize(picture, tw, th) }, sharp)
    }
}

/// Takes away the brightness and evens out the contrast, so that a few strong edges do not decide
/// everything.
fn even(plane: &Plane) -> Plane {
    let soft = gaussian(plane, 0.8);
    let mean = gaussian(&soft, 6.0);
    let high = Plane::build(plane.w, plane.h, |i| soft.data[i] - mean.data[i]);
    let power = gaussian(&high.map(|v| v * v), 12.0);
    let usual = (power.mean() as f32).max(1e-9);
    Plane::build(plane.w, plane.h, |i| high.data[i] / (power.data[i] + usual).sqrt())
}

fn compare(a: &Look, b: &Look, search: bool, net: Net) -> Option<Link> {
    let mut found = if search { find(a, b)? } else { Match { pose: Pose::IDENTITY, correlation: 1.0 } };
    let evidence = search.then(|| {
        let (a, b) = (a.levels.last().expect("there is a level"), b.levels.last().expect("there is a level"));
        // the search stops early, this goes the last bit
        for _ in 0..2 {
            found.pose = lens::look(a, b, &found, net).fit(&found.pose, Model::Phone, &[], None).pose;
        }
        lens::look(a, b, &found, net)
    });
    // the brightness is compared where both frames show the same
    let moved = |k: usize| {
        let channel = |p: &Rgb| Plane::build(p.w, p.h, |i| p.data[3 * i + k]);
        (channel(&a.tiny), warp_plane(&channel(&b.tiny), &found.pose))
    };
    let brighter = std::array::from_fn(|k| {
        let (a, b) = moved(k);
        // blur moves light around but does not change its sum
        let margin = 4 + a.w / 16;
        let (mut count, mut sum_a, mut sum_b) = (0, 0.0f64, 0.0f64);
        for y in margin.min(a.h / 3)..a.h - margin.min(a.h / 3) {
            for x in margin..a.w - margin {
                let (va, vb) = (a.data[y * a.w + x], b.data[y * a.w + x]);
                // white that is burnt out does not get brighter
                if va < 0.97 && vb < 0.97 {
                    count += 1;
                    sum_a += f64::from(va);
                    sum_b += f64::from(vb);
                }
            }
        }
        if count < 50 || sum_a.min(sum_b) < 0.01 * f64::from(count) { 0.0 } else { (sum_b / sum_a).ln() }
    });
    Some(Link { a: a.index, b: b.index, found, evidence, brighter })
}

fn find(a: &Look, b: &Look) -> Option<Match> {
    // where to start: the shift between the frames, or a zoom if they do not fit well then
    let begin = |zoom: f64| -> Option<Match> {
        let (w, h) = a.coarse.size();
        let window = phase::fade_window(w, h);
        let fade = |p: &Plane| Plane::build(w, h, |i| p.data[i] * window.data[i]);
        let zoomed = if zoom == 1.0 { fade(&b.coarse) } else { fade(&warp_plane(&b.coarse, &Pose::zoom(zoom))) };
        let (x, y, _) = phase::shift(&fade(&a.coarse), &zoomed);
        let unit = w.max(h) as f64 / 2.0;
        let start = Pose::zoom(zoom).moved(-x / unit * zoom, -y / unit * zoom);
        let shifted = find_pose(&a.levels[0], &b.levels[0], &start, Motion::Similar, 30, 0.01);
        let plain = find_pose(&a.levels[0], &b.levels[0], &Pose::zoom(zoom), Motion::Similar, 30, 0.01);
        better(shifted, plain)
    };
    let mut best = begin(1.0);
    if best.is_none_or(|m| m.correlation < 0.8) {
        for zoom in [0.96, 1.04, 0.92, 1.08, 0.86, 1.14] {
            best = better(best, begin(zoom));
        }
    }
    let mut best = best.filter(|m| m.correlation > 0.35 && plausible(&m.pose))?;
    for (k, (a, b)) in a.levels.iter().zip(&b.levels).enumerate().skip(1) {
        // the finer levels only correct what the coarse ones have found
        let (motion, rounds) = if k == 1 { (Motion::Lens, 20) } else { (Motion::Phone, 10) };
        if let Some(found) = find_pose(a, b, &best.pose, motion, rounds, 0.01).filter(|m| plausible(&m.pose)) {
            best = found;
        }
    }
    Some(best)
}

fn better(a: Option<Match>, b: Option<Match>) -> Option<Match> {
    match (a, b) {
        (Some(a), Some(b)) => Some(if b.correlation > a.correlation { b } else { a }),
        (a, b) => a.or(b),
    }
}

/// Frames of one series do not differ more than this.
fn plausible(p: &Pose) -> bool {
    let turn = p.m[1][0].atan2(p.m[0][0]).abs();
    (0.75..1.33).contains(&p.scale()) && turn < 0.2 && p.m[0][2].hypot(p.m[1][2]) < 0.5
        && p.numbers()[6..].iter().all(|n| n.abs() < 0.05)
}

/// The poses of all frames that agree best with the poses of the links, measured from the first
/// frame that is used. Links that do not agree with the others count less.
fn graph(n: usize, first: usize, links: &[&Link], found: &[Pose]) -> Vec<Pose> {
    let mut poses = vec![Pose::IDENTITY; n];
    // a first guess along the chain, then corrections until all links agree as well as possible
    let mut known = vec![false; n];
    known[first] = true;
    for _ in 0..n {
        for (l, found) in links.iter().zip(found) {
            if known[l.a] && !known[l.b] {
                poses[l.b] = found.after(&poses[l.a]);
                known[l.b] = true;
            } else if known[l.b] && !known[l.a] {
                poses[l.a] = found.inverse().after(&poses[l.b]);
                known[l.a] = true;
            }
        }
    }
    let none = Pose::IDENTITY.numbers();
    for _ in 0..6 {
        let errors: Vec<[f64; NUMBERS]> = links
            .iter()
            .zip(found)
            .map(|(l, found)| {
                let error = found.after(&poses[l.a]).after(&poses[l.b].inverse()).numbers();
                std::array::from_fn(|k| error[k] - none[k])
            })
            .collect();
        let sizes: Vec<f32> = errors.iter().map(|e| e.iter().map(|v| v.abs()).sum::<f64>() as f32).collect();
        let usual = f64::from(stats::median(&sizes)).max(1e-5);
        let weights: Vec<f64> = links
            .iter()
            .zip(&sizes)
            .map(|(l, s)| trust(l) / (1.0 + (f64::from(*s) / (3.0 * usual)).powi(2)))
            .collect();
        let step: [Vec<f64>; NUMBERS] = std::array::from_fn(|k| {
            let wanted: Vec<f64> = errors.iter().map(|e| e[k]).collect();
            chain(n, first, links, &weights, &wanted)
        });
        for i in 0..n {
            poses[i] = Pose::from_numbers(std::array::from_fn(|k| none[k] + step[k][i])).after(&poses[i]);
        }
    }
    poses
}

/// The poses from the reference to every frame, for the depth that is in focus in the frame.
fn focused(n: usize, reference: usize, links: &[&Link], between: &[Between]) -> Vec<Pose> {
    let at = |depth: f64| {
        let found: Vec<Pose> = between.iter().map(|b| b.at(depth)).collect();
        let poses = graph(n, reference, links, &found);
        poses.iter().map(Pose::numbers).collect::<Vec<_>>()
    };
    if between.iter().all(|b| b.parallax == [0.0; 3]) {
        return at(0.0).into_iter().map(Pose::from_numbers).collect();
    }
    let (first, last) = (at(-0.5), at(0.5));
    (0..n)
        .map(|i| {
            let part = depth_of(i, n) + 0.5;
            Pose::from_numbers(std::array::from_fn(|k| first[i][k] + (last[i][k] - first[i][k]) * part))
        })
        .collect()
}

/// The depth that is in focus in a frame, from -0.5 for the first one to 0.5 for the last one.
fn depth_of(frame: usize, n: usize) -> f64 {
    frame as f64 / (n.max(2) - 1) as f64 - 0.5
}

/// How far the poses are from each other, in parts of the longer side: the mean over the picture,
/// for the frame where it is most.
fn difference(a: &[Pose], b: &[Pose], net: &Net) -> f64 {
    let one = |a: &Pose, b: &Pose| {
        let far = |i: usize| {
            let (u, v) = net.place(i);
            let (p, q) = (a.at(u, v), b.at(u, v));
            (p.0 - q.0).hypot(p.1 - q.1) / 2.0
        };
        (0..net.len()).map(far).sum::<f64>() / net.len() as f64
    };
    a.iter().zip(b).map(|(a, b)| one(a, b)).fold(0.0, f64::max)
}

/// Finds the poses with the simplest model of the lens that is good enough. More numbers than needed
/// only make the result less exact.
fn choose_lens(
    used: &[bool],
    reference: usize,
    links: &[&Link],
    sharp: &[Plane],
    net: &Net,
    poses: &[Pose],
) -> (Vec<Pose>, &'static str) {
    let n = used.len();
    let frames: Vec<usize> = (0..n).filter(|i| used[*i]).collect();
    let places: Vec<f64> = frames.iter().map(|i| depth_of(*i, n)).collect();
    // the depth of the knots as every frame sees them
    let depths: Vec<Vec<(f64, f64)>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let back = poses[i].inverse();
            let all: Vec<(Pose, &Plane)> = frames.iter().map(|f| (poses[*f].after(&back), &sharp[*f])).collect();
            lens::depths(net, &all, &places)
        })
        .collect();
    let with = |model: Model, half: Option<usize>| {
        let between: Vec<Between> = links
            .iter()
            .map(|l| match &l.evidence {
                Some(e) => e.fit(&l.found.pose, model, &depths[l.a], half),
                None => Between { pose: l.found.pose, parallax: [0.0; 3] },
            })
            .collect();
        focused(n, reference, links, &between)
    };
    use Model::{Parallax, Phone, Plain};
    let tasks = [
        (Plain, None),
        (Phone, None),
        (Phone, Some(0)),
        (Phone, Some(1)),
        (Parallax, None),
        (Parallax, Some(0)),
        (Parallax, Some(1)),
    ];
    let done: Vec<Vec<Pose>> = tasks.par_iter().map(|(model, half)| with(*model, *half)).collect();
    // what is only noise is different in the two halves of the picture
    let real = |simple: usize, more: usize| {
        let gain = difference(&done[simple], &done[more], net);
        gain > LEAST && gain > CERTAIN * difference(&done[more + 1], &done[more + 2], net)
    };
    let (best, name) = match (real(1, 4), real(0, 1)) {
        (true, _) => (4, "parallax"),
        (_, true) => (1, "phone"),
        _ => (0, "plain"),
    };
    (done[best].clone(), name)
}

/// A model of the lens with more numbers is only used if it moves a frame by more than this part of
/// the longer side, and that many times more than two halves of the picture disagree about it.
const LEAST: f64 = 5e-5;
const CERTAIN: f64 = 2.5;

fn solve(links: &[Link], sharp: &[Plane], width: usize, height: usize) -> Alignment {
    let n = sharp.len();
    // the largest group of frames that fit to each other
    let mut group: Vec<usize> = (0..n).collect();
    for _ in 0..n {
        for l in links {
            let low = group[l.a].min(group[l.b]);
            (group[l.a], group[l.b]) = (low, low);
        }
    }
    let size = |g: usize| group.iter().filter(|x| **x == g).count();
    let main = (0..n).max_by_key(|g| (size(*g), n - g)).unwrap_or(0);
    let alone = size(main) < 2;
    // without any match (a blank wall) the frames are taken as they are
    let used: Vec<bool> = (0..n).map(|i| alone || group[i] == main).collect();
    let links: Vec<&Link> = links.iter().filter(|l| used[l.a] && used[l.b]).collect();
    let mut correlation = vec![0.0f64; n];
    for l in &links {
        for i in [l.a, l.b] {
            correlation[i] = correlation[i].max(l.found.correlation);
        }
    }
    let first = used.iter().position(|u| *u).unwrap_or(0);
    let mut poses = vec![Pose::IDENTITY; n];
    if !alone {
        poses = graph(n, first, &links, &links.iter().map(|l| l.found.pose).collect::<Vec<_>>());
    }
    let reference = choose_reference(&poses, &used, width, height);
    let mut lens = "plain";
    if !alone && links.iter().any(|l| l.evidence.is_some()) {
        (poses, lens) = choose_lens(&used, reference, &links, sharp, &Net::new(width, height), &poses);
    }
    poses[reference] = Pose::IDENTITY;
    let mut gains = vec![[1.0f32; 3]; n];
    let weights: Vec<f64> = links.iter().map(|l| trust(l)).collect();
    for k in 0..3 {
        let wanted: Vec<f64> = links.iter().map(|l| l.brighter[k]).collect();
        for (g, b) in gains.iter_mut().zip(chain(n, reference, &links, &weights, &wanted)) {
            g[k] = (-b).exp() as f32;
        }
    }
    Alignment { reference, poses, gains, used, correlation, lens, width, height }
}

fn trust(l: &Link) -> f64 {
    let c = l.found.correlation.clamp(0.01, 0.9999);
    c * c / (1.0 - c * c)
}

/// The numbers whose differences along the links are as close to the wanted ones as possible.
/// The first one is 0.
fn chain(n: usize, first: usize, links: &[&Link], weights: &[f64], wanted: &[f64]) -> Vec<f64> {
    let mut a = vec![vec![0.0; n + 1]; n];
    for i in 0..n {
        a[i][i] = 1e-12;
    }
    a[first][first] = 1e12;
    for ((l, w), d) in links.iter().zip(weights).zip(wanted) {
        a[l.a][l.a] += w;
        a[l.b][l.b] += w;
        a[l.a][l.b] -= w;
        a[l.b][l.a] -= w;
        a[l.a][n] -= w * d;
        a[l.b][n] += w * d;
    }
    // the matrix is symmetric and positive: no pivoting is needed
    for i in 0..n {
        let row = a[i].clone();
        for r in a.iter_mut().skip(i + 1).filter(|r| r[i] != 0.0) {
            let f = r[i] / row[i];
            for k in i..=n {
                r[k] -= f * row[k];
            }
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let rest: f64 = (i + 1..n).map(|k| a[i][k] * x[k]).sum();
        x[i] = (a[i][n] - rest) / a[i][i];
    }
    x
}

/// The frame that all others cover best: at its edges nothing is missing in the other frames. With
/// focus breathing this is the one with the smallest field of view, so no detail is lost either.
fn choose_reference(poses: &[Pose], used: &[bool], width: usize, height: usize) -> usize {
    let frames: Vec<usize> = (0..poses.len()).filter(|i| used[*i]).collect();
    let unit = width.max(height) as f64;
    let (u, v) = (width as f64 / unit, height as f64 / unit);
    let missing = |r: usize| -> f64 {
        let back = poses[r].inverse();
        frames
            .iter()
            .map(|i| {
                let p = poses[*i].after(&back);
                [(-u, -v), (u, -v), (u, v), (-u, v)]
                    .iter()
                    .map(|(x, y)| {
                        let (x, y) = p.at(*x, *y);
                        (x.abs() - u).max(0.0) + (y.abs() - v).max(0.0)
                    })
                    .sum::<f64>()
            })
            .sum::<f64>()
            / frames.len() as f64
    };
    let middle = poses.len() as f64 / 2.0 - 0.5;
    frames
        .iter()
        .copied()
        .min_by(|a, b| {
            // a tenth of a percent is not worth a frame far from the middle
            let cost = |i: usize| (missing(i) / 2e-3).round();
            let far = |i: usize| (i as f64 - middle).abs();
            cost(*a).total_cmp(&cost(*b)).then(far(*a).total_cmp(&far(*b)))
        })
        .unwrap_or(0)
}

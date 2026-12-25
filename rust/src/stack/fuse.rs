//! Adds up what is sharp in the frames.
//!
//! Every frame is taken apart into details of different size (a Laplacian pyramid). For every size
//! the frames count by how much detail they have at a place and by how close their focus is to the
//! depth of the place. Where there is no detail, several frames are averaged: that takes away noise.

use super::depth::{Depth, detail, energy};
use super::noise::of_levels;
use super::refine::{Samples, refine};
use super::{Alignment, Mode, Monitor, Options, Outlines, Source, Stage, each_frame, register};
use crate::cv::pyramid::{down, up};
use crate::cv::{Plane, Rgb, color};
use crate::picture::Picture;
use crate::problem::Problem;
use rayon::prelude::*;

/// The sums over the frames for one size of details.
struct Level {
    sum: Rgb,
    weight: Plane,
}

pub fn fuse(
    source: &(impl Source + ?Sized),
    alignment: &Alignment,
    depth: &Depth,
    options: Options,
    monitor: &Monitor,
) -> Result<(Picture, Outlines), Problem> {
    let mode = options.mode;
    let (w, h) = (alignment.width, alignment.height);
    let frames = alignment.frames();
    let mut sizes = vec![(w, h)];
    while let Some((w, h)) = sizes.last().copied().filter(|(w, h)| *w.min(h) >= 24) {
        sizes.push((w.div_ceil(2), h.div_ceil(2)));
    }
    let base = sizes.len() - 1;
    let white = of_levels(sizes.len());
    let mut levels: Vec<Level> =
        sizes.iter().map(|(w, h)| Level { sum: Rgb::new(*w, *h, 3), weight: Plane::new(*w, *h, 1) }).collect();
    let (mut profile, mut exif) = (None, None);
    let mut samples = Samples::choose(depth, alignment.used.len());
    each_frame(source, &frames, options.ahead, |k, i, picture| {
        if i == alignment.reference {
            (profile, exif) = (picture.profile.clone(), picture.exif.clone());
        }
        let (mut level, mut cover) = register(&picture, alignment, i);
        drop(picture);
        if options.refine {
            samples.frame(&level);
        }
        // how close the focus of this frame is to the depth
        let mut near = nearness(depth, i as f32, &cover, mode);
        let mut gray = color::gray(&level);
        for (l, out) in levels.iter_mut().enumerate() {
            if l == base {
                add(out, &level, |i| near.data[i] + 1e-6 * cover.data[i]);
                break;
            }
            let next = down(&level);
            let fine = detail(&level, &next);
            match mode {
                Mode::Slices => add(out, &fine, |i| near.data[i] + 1e-6 * cover.data[i]),
                Mode::Balanced => {
                    let strength = energy(&fine);
                    let (known, factor) = match depth.noise.get(l) {
                        Some(noise) => (noise, 1.0),
                        None => {
                            let last = depth.noise.len() - 1;
                            (&depth.noise[last], white[l] / white[last])
                        }
                    };
                    add(out, &fine, |i| {
                        let ratio = strength.data[i] / (known.at(gray.data[i]) * factor);
                        let ratio = ratio.max(1.0);
                        // the strongest detail is preferred: this is the power of 2.5
                        let sharp = ratio * ratio * ratio.sqrt();
                        sharp * (near.data[i] + ANYWHERE * cover.data[i] * cover.data[i])
                    });
                }
            }
            level = next;
            cover = down(&cover);
            near = down(&near);
            gray = down(&gray);
        }
        monitor.step(Stage::Fuse, 0.97 * (k + 1) as f32 / frames.len() as f32)
    })?;

    let mut result: Option<Rgb> = None;
    for level in levels.into_iter().rev() {
        let Level { mut sum, weight } = level;
        let soft = result.map(|r| up(&r, sum.w, sum.h));
        let n = sum.w * 3;
        sum.par_rows().for_each(|(y, out)| {
            for (o, w) in out.chunks_exact_mut(3).zip(weight.row(y)) {
                for v in o {
                    *v /= w.max(f32::MIN_POSITIVE);
                }
            }
            if let Some(soft) = &soft {
                for (o, s) in out.iter_mut().zip(&soft.data[y * n..]) {
                    *o += s;
                }
            }
        });
        result = Some(sum);
    }
    monitor.step(Stage::Fuse, 1.0)?;
    let mut numbers = result.expect("there is a level");
    let mut outlines = Outlines::Off;
    if options.refine {
        (numbers, outlines) = refine(source, alignment, depth, numbers, &samples, options.ahead, monitor)?;
    }
    let mut exif = exif.unwrap_or_default();
    exif.stacked(frames.len());
    Ok((Picture { exif: Some(exif), ..Picture::from_numbers(&numbers, profile) }, outlines))
}

/// How much a frame counts whose focus is somewhere else.
const ANYWHERE: f32 = 0.1;

fn add(out: &mut Level, part: &Rgb, weight: impl Fn(usize) -> f32 + Sync) {
    let w = part.w;
    out.sum.par_rows().zip(out.weight.par_rows()).for_each(|((y, sum), (_, total))| {
        for (x, ((s, t), p)) in sum.chunks_exact_mut(3).zip(total).zip(part.row(y).chunks_exact(3)).enumerate() {
            let weight = weight(y * w + x);
            *t += weight;
            for k in 0..3 {
                s[k] += p[k] * weight;
            }
        }
    });
}

fn nearness(depth: &Depth, frame: f32, cover: &Plane, mode: Mode) -> Plane {
    Plane::build(cover.w, cover.h, |i| {
        let far = (depth.map.data[i] - frame).abs();
        let near = match mode {
            // the two closest frames, with a short transition in the middle between them
            Mode::Slices => ((1.0 - far) * 2.5 - 0.75).clamp(0.0, 1.0),
            // the less is known about the depth, the more frames are averaged
            Mode::Balanced => {
                let width = 0.5 + 1.5 * (1.0 - depth.sure.data[i]);
                (-0.5 * (far / width).powi(2)).exp()
            }
        };
        near * cover.data[i]
    })
}

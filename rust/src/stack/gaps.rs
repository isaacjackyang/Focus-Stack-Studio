//! Finds where a focus series has steps that are too wide, so that a camera can take the missing
//! photos right away.
//!
//! `check::Peak` tells how sharp a place would be in a photo between two others. If enough places
//! would become clearly better, that photo is missing.

use super::check::{BETTER, CELL, Peak};
use super::depth::{detail, strength};
use super::noise::Noise;
use super::{Monitor, Selected, Source, Stage, align, each_frame, register};
use crate::cv::pyramid::down;
use crate::cv::{Plane, color, resize};
use crate::problem::Problem;

/// The photos are compared with this size.
const LONGEST: usize = 2048;
/// The smallest part of all clear places that must become better.
const PART: f32 = 0.025;

/// `places` tells for every frame where it is focused, in dioptres or any other measure in which the
/// blur grows evenly. Returns at most `most` places between them where a photo is missing.
pub fn gaps(source: &(impl Source + ?Sized), places: &[f32], most: usize, monitor: &Monitor) -> Result<Vec<f32>, Problem> {
    let n = source.len();
    if n < 3 || places.len() != n || most == 0 {
        return Ok(vec![]);
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|a, b| places[*a].total_cmp(&places[*b]));
    let source = &Selected { source, order, longest: LONGEST };
    let alignment = align::align(source, true, 1, monitor)?;
    let frames = alignment.frames();
    let places: Vec<f32> = frames.iter().map(|i| places[source.order[*i]]).collect();
    let (cw, ch) = (alignment.width.div_ceil(CELL), alignment.height.div_ceil(CELL));
    let (mut slices, mut noises) = (vec![], vec![]);
    let mut bright = Plane::new(cw, ch, 1);
    each_frame(source, &frames, 1, |k, i, picture| {
        let (picture, cover) = register(&picture, &alignment, i);
        bright = resize::resize(&color::gray(&picture), cw, ch);
        let cover = resize::resize(&cover, cw, ch);
        // only the finest details: the coarser ones hardly change with the focus
        let fine = strength(&detail(&picture, &down(&picture)));
        let mut cells = resize::resize(&fine, cw, ch).map(|v| v * v);
        noises.push(Noise::measure(&cells, &bright, &cover));
        // what a frame does not show is not compared
        cells.data.iter_mut().zip(&cover.data).for_each(|(o, c)| *o = if *c < 0.98 { f32::NAN } else { *o });
        slices.push(cells);
        monitor.step(Stage::Depth, (k + 1) as f32 / frames.len() as f32)
    })?;
    let noise = Noise::join(&noises, 1e-9);

    let n = frames.len();
    // how many places every gap would make better, and by how much
    let mut better = vec![(0usize, 0.0f32); n.saturating_sub(1)];
    let mut clear = 0;
    for cell in 0..cw * ch {
        let own = noise.at(bright.data[cell]);
        let seen: Vec<f32> = slices.iter().map(|s| s.data[cell]).collect();
        if n < 3 || seen.iter().any(|v| v.is_nan()) {
            continue;
        }
        let Some(peak) = Peak::find(&places, &seen, own) else { continue };
        clear += 1;
        if peak.at <= places[0] || peak.at >= places[n - 1] {
            continue;
        }
        let gap = places.partition_point(|x| *x <= peak.at) - 1;
        let gain = peak.gain(0.5 * (places[gap] + places[gap + 1]));
        if gain > BETTER {
            better[gap].0 += 1;
            better[gap].1 += gain.ln();
        }
    }
    let least = (clear as f32 * PART).max(12.0);
    let mut missing: Vec<usize> = (0..better.len()).filter(|k| better[*k].0 as f32 >= least).collect();
    missing.sort_by(|a, b| better[*b].1.total_cmp(&better[*a].1));
    missing.truncate(most);
    let mut found: Vec<f32> = missing.iter().map(|k| 0.5 * (places[*k] + places[*k + 1])).collect();
    found.sort_by(f32::total_cmp);
    Ok(found)
}

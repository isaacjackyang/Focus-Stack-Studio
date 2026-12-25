//! Which photos to take: finds the focus range that shows something of the scene.

use crate::cv::{Mat, Plane, color, resize};

/// How many places of the focus are tried.
pub const SAMPLES: usize = 15;
const TILE: usize = 16;
const COUNTS: [usize; 13] = [9, 13, 17, 21, 25, 29, 33, 41, 49, 57, 65, 73, 80];

/// A focus sweep: from 0 (far) to 1 (near).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sweep {
    pub start: f32,
    pub end: f32,
    pub count: usize,
}

impl Sweep {
    /// The places of the focus, in their order.
    pub fn positions(&self) -> Vec<f32> {
        let last = self.count.max(2) - 1;
        (0..self.count.max(2)).map(|i| self.start + (self.end - self.start) * i as f32 / last as f32).collect()
    }
}

/// How sharp the parts of an image are.
pub fn sharpness(image: &Mat<u8>) -> Vec<f32> {
    let (w, h) = resize::fit(image.w, image.h, 320);
    let gray: Plane = color::gray(&resize::resize(&image.map(f32::from), w, h));
    let mut tiles = vec![];
    for ty in 0..(h / TILE).max(1) {
        for tx in 0..(w / TILE).max(1) {
            let (mut sum, mut n) = (0.0, 0);
            for y in (ty * TILE).max(1)..((ty + 1) * TILE).min(h - 1) {
                for x in (tx * TILE).max(1)..((tx + 1) * TILE).min(w - 1) {
                    let at = |x: usize, y: usize| gray.data[y * w + x];
                    sum += (4.0 * at(x, y) - at(x - 1, y) - at(x + 1, y) - at(x, y - 1) - at(x, y + 1)).abs();
                    n += 1;
                }
            }
            tiles.push(sum / n.max(1) as f32);
        }
    }
    tiles
}

/// How many photos the lens needs for its whole range of `steps` steps: long ranges are divided
/// finely.
fn lens_estimate(steps: i32) -> usize {
    21 + match steps {
        300.. => 12,
        180.. => 8,
        90.. => 4,
        40.. => 2,
        _ => 0,
    }
}

/// Chooses the range that has something in focus from trial images that are spread evenly over the
/// whole range. `None` if nothing in the scene gets sharper anywhere.
pub fn choose(samples: &[Vec<f32>], lens_steps: i32) -> Option<Sweep> {
    let n = samples.len();
    let tiles = samples.iter().map(Vec::len).min().unwrap_or(0);
    let mut wins = vec![0usize; n];
    let mut counted = 0;
    for t in 0..tiles {
        let mut order: Vec<(f32, usize)> = samples.iter().enumerate().map(|(i, s)| (s[t], i)).collect();
        order.sort_by(|a, b| b.0.total_cmp(&a.0));
        // a tile without detail is equally blurred everywhere
        if order.len() > 1 && order[0].0 > 0.0 && (order[0].0 - order[1].0) / order[0].0 >= 0.06 {
            wins[order[0].1] += 1;
            counted += 1;
        }
    }
    let least = ((tiles as f32 * 0.02).round() as usize).max(1);
    let good: Vec<usize> = (0..n).filter(|i| wins[*i] >= least).collect();
    let (first, last) = (*good.first()?, *good.last()?);
    if counted == 0 {
        return None;
    }
    let step = 1.0 / (n - 1) as f32;
    let place = |i: usize| i as f32 * step;
    // half of the way to the next sample may be in focus, too
    let start = (place(first.saturating_sub(1)) - step * 0.35).clamp(0.0, 1.0);
    let end = (place((last + 1).min(n - 1)) + step * 0.35).clamp(0.0, 1.0);
    let groups = good.windows(2).filter(|p| p[1] > p[0] + 1).count();
    let span = end - start;
    let wanted = ((lens_estimate(lens_steps) as f32 * span).round() as usize)
        .max((span * 36.0).round() as usize + 3)
        .max(good.len() * 4 + groups * 4);
    let count = COUNTS.into_iter().find(|c| *c >= wanted).unwrap_or(80);
    // more photos than the lens has places are useless
    let places = (span * lens_steps as f32).floor() as usize + 1;
    Some(Sweep { start, end, count: count.min(places).max(2) })
}

/// The whole range, if nothing is known.
pub fn everything(lens_steps: i32) -> Sweep {
    let count = lens_estimate(lens_steps).min(lens_steps.max(1) as usize + 1).max(2);
    Sweep { start: 0.0, end: 1.0, count }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tiles that are sharpest at the given samples.
    fn scene(best: &[usize]) -> Vec<Vec<f32>> {
        (0..SAMPLES)
            .map(|i| best.iter().map(|b| 10.0 / (1.0 + (i as f32 - *b as f32).abs())).collect())
            .collect()
    }

    #[test]
    fn covers_what_is_in_focus() {
        let sweep = choose(&scene(&[5, 6, 6, 7, 8, 8]), 250).unwrap();
        let step = 1.0 / 14.0;
        assert!((sweep.start - 3.65 * step).abs() < 1e-5 && (sweep.end - 9.35 * step).abs() < 1e-5, "{sweep:?}");
        assert_eq!(sweep.count, 25.min(COUNTS.into_iter().find(|c| *c >= 18).unwrap()));
        let whole = choose(&scene(&(0..15).collect::<Vec<_>>()), 1000).unwrap();
        assert_eq!((whole.start, whole.end, whole.count), (0.0, 1.0, 65));
        // a lens with few places
        assert_eq!(choose(&scene(&(0..15).collect::<Vec<_>>()), 12).unwrap().count, 13);
    }

    #[test]
    fn a_blank_wall_has_no_focus() {
        assert_eq!(choose(&vec![vec![1.0; 40]; SAMPLES], 250), None);
        assert_eq!(everything(250), Sweep { start: 0.0, end: 1.0, count: 29 });
        assert_eq!(everything(4).count, 5);
    }

    #[test]
    fn positions_include_both_ends() {
        let sweep = Sweep { start: 0.2, end: 0.8, count: 4 };
        let positions = sweep.positions();
        assert!(positions.iter().zip([0.2, 0.4, 0.6, 0.8]).all(|(a, b)| (a - b).abs() < 1e-6));
    }

    #[test]
    fn a_sharp_image_has_more_sharpness() {
        let image = |soft: usize| {
            Mat::from_vec(320, 160, 3, (0..320 * 160 * 3).map(|i| if i / 3 / soft % 2 == 0 { 50 } else { 180 }).collect())
        };
        let (sharp, soft) = (sharpness(&image(2)), sharpness(&image(8)));
        assert_eq!(sharp.len(), 200);
        assert!(sharp.iter().sum::<f32>() > 2.0 * soft.iter().sum::<f32>());
    }
}

//! Looks for the places of a finished picture that deserve a second look, so that nobody has to go
//! through all of it at full size:
//! - places that no photo shows sharply because the series does not reach far enough,
//! - places that would be sharper with a photo between two others,
//! - places where something moved while the photos were taken.
//!
//! The strength of the details of a place falls with the distance d from its focus about like
//! 1 / (1 + d²). So 1 / strength is a parabola, and three photos tell where the place would have
//! been sharpest and how sharp.

use super::noise::Noise;
use crate::cv::{Plane, Rgb, resize};

/// So many times stronger than the noise the details of a place must be to say something about it.
pub const CLEAR: f32 = 6.0;
/// What makes a place sharper by less than this factor is not worth mentioning.
pub const BETTER: f32 = 1.12;
/// The size of the cells in pixels of the level that is looked at.
pub const CELL: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// sharpest before the first or behind the last photo
    Reach,
    /// sharpest between two photos that are too far apart
    Gap,
    /// not the same in all photos
    Moved,
}

/// A group of cells with the same problem.
#[derive(Clone, Debug, PartialEq)]
pub struct Spot {
    pub kind: Kind,
    /// in pixels of the picture
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
    /// the pixels it covers
    pub size: usize,
}

#[derive(Clone, Debug, Default)]
pub struct Check {
    /// the size of the map
    pub w: usize,
    pub h: usize,
    /// pixels of the picture for one cell
    pub cell: usize,
    pub kinds: Vec<Option<Kind>>,
    /// the largest one first
    pub spots: Vec<Spot>,
}

impl Check {
    /// The part of the picture with a certain problem.
    pub fn part(&self, kind: Kind) -> f64 {
        self.kinds.iter().filter(|k| **k == Some(kind)).count() as f64 / self.kinds.len().max(1) as f64
    }
}

/// Where a place would be sharpest and what that would change.
pub struct Peak {
    pub at: f32,
    parabola: [f32; 5],
    /// one over the strength in the best photo
    now: f32,
}

impl Peak {
    /// `seen` is the mean square of the details in the photos focused at `places`, `own` its noise.
    /// `None` if there is too little to see.
    pub fn find(places: &[f32], seen: &[f32], own: f32) -> Option<Peak> {
        let n = places.len();
        let best = (0..n).max_by(|a, b| seen[*a].total_cmp(&seen[*b]))?;
        if n < 3 || seen[best] < CLEAR * own {
            return None;
        }
        let middle = best.clamp(1, n - 2);
        let at = |k: usize| (places[k], 1.0 / (seen[k] - own).max(0.05 * own).sqrt());
        let [(xa, ya), (xb, yb), (xc, yc)] = [at(middle - 1), at(middle), at(middle + 1)];
        if xb - xa < 1e-6 || xc - xb < 1e-6 {
            return None;
        }
        let (left, right) = ((yb - ya) / (xb - xa), (yc - yb) / (xc - xb));
        let bend = (right - left) / (xc - xa);
        let peak = if bend > 0.0 {
            0.5 * (xa + xb) - 0.5 * left / bend
        } else if best == 0 {
            f32::NEG_INFINITY
        } else if best == n - 1 {
            f32::INFINITY
        } else {
            places[best]
        };
        Some(Peak { at: peak, parabola: [xa, xb, ya, left, bend.max(0.0)], now: 1.0 / (seen[best] - own).sqrt() })
    }

    /// How many times sharper than now the place would be in a photo focused at `x`.
    pub fn gain(&self, x: f32) -> f32 {
        let [xa, xb, ya, left, bend] = self.parabola;
        let then = ya + left * (x - xa) + bend * (x - xa) * (x - xb);
        // the peak of a parabola through noisy numbers can fall below zero
        self.now / then.max(0.1 * self.now)
    }
}

/// What is collected from the frames.
pub struct Watch {
    cell: usize,
    w: usize,
    h: usize,
    /// for every level: the strength of the details in the cells, for every frame
    details: Vec<Vec<Plane>>,
    noises: Vec<Vec<Noise>>,
    /// the colours of the cells
    tones: Vec<Rgb>,
    covers: Vec<Plane>,
}

/// The smallest part of the picture a group must have to be mentioned, in cells.
const LEAST: usize = 5;

impl Watch {
    pub fn new(w: usize, h: usize) -> Self {
        // the finest details of large photos are blurred by the lens and the sensor in any case
        let cell = if w.max(h) >= 3000 { 2 * CELL } else { CELL };
        Watch { cell, w: w.div_ceil(cell), h: h.div_ceil(cell), details: vec![], noises: vec![], tones: vec![], covers: vec![] }
    }

    pub fn frame(&mut self, picture: &Rgb, cover: &Plane) {
        self.tones.push(resize::resize(picture, self.w, self.h));
        self.covers.push(resize::resize(cover, self.w, self.h));
    }

    /// The strength of the details of one level of the frame that was given last.
    pub fn level(&mut self, l: usize, strength: &Plane) {
        // the first level of large photos says nothing
        let Some(l) = l.checked_sub(usize::from(self.cell > CELL)) else { return };
        if self.details.len() <= l {
            self.details.push(vec![]);
            self.noises.push(vec![]);
        }
        let cells = resize::resize(strength, self.w, self.h).map(|v| v * v);
        let bright = crate::cv::color::gray(self.tones.last().expect("a frame comes before its levels"));
        self.noises[l].push(Noise::measure(&cells, &bright, self.covers.last().expect("the same")));
        self.details[l].push(cells);
    }

    pub fn finish(self) -> Check {
        let n = self.tones.len();
        let places: Vec<f32> = (0..n).map(|k| k as f32).collect();
        let noises: Vec<Noise> = self.noises.iter().map(|all| Noise::join(all, 1e-9)).collect();
        let cells = self.w * self.h;
        let moved = self.moved();
        let kinds: Vec<Option<Kind>> = (0..cells)
            .map(|i| {
                if moved[i] {
                    return Some(Kind::Moved);
                }
                if n < 3 || self.covers.iter().any(|c| c.data[i] < 0.98) {
                    return None;
                }
                let bright = self.tones[n / 2].data[3 * i + 1];
                // the finest details that can be seen decide
                let peak = self.details.iter().zip(&noises).find_map(|(level, noise)| {
                    let seen: Vec<f32> = level.iter().map(|s| s.data[i]).collect();
                    Peak::find(&places, &seen, noise.at(bright))
                })?;
                let last = n as f32 - 1.0;
                if peak.at < -0.5 || peak.at > last + 0.5 {
                    let beyond = if peak.at < 0.0 { peak.at.max(-1.0) } else { peak.at.min(last + 1.0) };
                    return (peak.gain(beyond) > BETTER).then_some(Kind::Reach);
                }
                let between = peak.at.clamp(0.0, last - 1e-3).floor() + 0.5;
                (peak.gain(between) > BETTER).then_some(Kind::Gap)
            })
            .collect();
        let mut check = Check { w: self.w, h: self.h, cell: self.cell, kinds, spots: vec![] };
        check.group();
        check
    }

    /// Something that moves changes its place from one photo to the next one, while blur changes
    /// slowly over many photos.
    fn moved(&self) -> Vec<bool> {
        let n = self.tones.len();
        let (w, h) = (self.w, self.h);
        let mut out = vec![false; w * h];
        for i in 0..w * h {
            if self.covers.iter().any(|c| c.data[i] < 0.98) {
                continue;
            }
            let step = |k: usize, i: usize| -> f32 {
                (0..3).map(|c| (self.tones[k + 1].data[3 * i + c] - self.tones[k].data[3 * i + c]).abs()).fold(0.0, f32::max)
            };
            let mut steps: Vec<f32> = (0..n - 1).map(|k| step(k, i)).collect();
            let (k, most) = steps.iter().copied().enumerate().fold((0, 0.0), |a, b| if b.1 > a.1 { b } else { a });
            if most < 0.05 {
                continue;
            }
            steps.sort_by(f32::total_cmp);
            let usual = steps[steps.len() / 2];
            // how different the surroundings are in the two photos
            let (x, y) = (i % w, i / w);
            let (mut low, mut high) = (f32::MAX, f32::MIN);
            for ny in y.saturating_sub(2)..(y + 3).min(h) {
                for nx in x.saturating_sub(2)..(x + 3).min(w) {
                    for k in [k, k + 1] {
                        let v = self.tones[k].data[3 * (ny * w + nx) + 1];
                        (low, high) = (low.min(v), high.max(v));
                    }
                }
            }
            // blur can only bring a cell a part of the way to its surroundings
            out[i] = most > 0.45 * (high - low) && (n < 4 || most > 3.0 * usual + 0.02);
        }
        out
    }
}

impl Check {
    /// Joins cells that lie next to each other and drops single ones.
    fn group(&mut self) {
        let (w, h) = (self.w, self.h);
        let mut done = vec![false; w * h];
        for start in 0..w * h {
            let Some(kind) = self.kinds[start].filter(|_| !done[start]) else { continue };
            done[start] = true;
            let mut group = vec![start];
            let mut next = 0;
            while let Some(&i) = group.get(next) {
                next += 1;
                let (x, y) = (i % w, i / w);
                // small holes do not take a group apart
                for ny in y.saturating_sub(2)..(y + 3).min(h) {
                    for nx in x.saturating_sub(2)..(x + 3).min(w) {
                        let i = ny * w + nx;
                        if !done[i] && self.kinds[i] == Some(kind) {
                            done[i] = true;
                            group.push(i);
                        }
                    }
                }
            }
            if group.len() < LEAST {
                group.iter().for_each(|i| self.kinds[*i] = None);
                continue;
            }
            let side = |f: &dyn Fn(usize) -> usize| {
                let all = || group.iter().map(|i| f(*i));
                (all().min().unwrap_or(0), all().max().unwrap_or(0) + 1)
            };
            let ((x0, x1), (y0, y1)) = (side(&|i| i % w), side(&|i| i / w));
            let c = self.cell;
            self.spots.push(Spot { kind, x: x0 * c, y: y0 * c, w: (x1 - x0) * c, h: (y1 - y0) * c, size: group.len() * c * c });
        }
        self.spots.sort_by_key(|s| std::cmp::Reverse(s.size));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_where_a_place_would_be_sharpest() {
        // the strength of something at 2.4 in photos at whole numbers
        let places: Vec<f32> = (0..6).map(|k| k as f32).collect();
        let seen = |focus: f32, blur: f32| -> Vec<f32> {
            places.iter().map(|p| (1.0 / (1.0 + blur * (p - focus).powi(2))).powi(2)).collect()
        };
        let peak = Peak::find(&places, &seen(2.4, 1.0), 1e-6).unwrap();
        assert!((peak.at - 2.4).abs() < 1e-3, "{}", peak.at);
        assert!((peak.gain(2.4) - 1.16).abs() < 1e-2);
        assert!(peak.gain(2.5) > 1.12 && Peak::find(&places, &seen(2.4, 0.2), 1e-6).unwrap().gain(2.5) < 1.05);
        assert!(Peak::find(&places, &seen(7.0, 1.0), 1e-6).unwrap().at > 5.5);
        assert!(Peak::find(&places, &seen(2.4, 1.0), 0.5).is_none());
    }

    #[test]
    fn neighbours_become_one_spot() {
        let (w, h) = (20, 10);
        let mut kinds = vec![None; w * h];
        for (x, y) in [(2, 2), (3, 2), (2, 3), (4, 4), (5, 4), (15, 8)] {
            kinds[y * w + x] = Some(Kind::Moved);
        }
        let mut check = Check { w, h, cell: 8, kinds, spots: vec![] };
        check.group();
        assert_eq!(check.spots, [Spot { kind: Kind::Moved, x: 16, y: 16, w: 32, h: 24, size: 320 }]);
        assert!(check.kinds[8 * w + 15].is_none() && check.part(Kind::Moved) == 0.025);
    }
}

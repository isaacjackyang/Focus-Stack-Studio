//! Painting from single photos into the finished picture, where no program can know what is right:
//! crossing hairs, reflections, something that moved.

use crate::cv::Mat;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;

/// Something to paint from: a photo that lies exactly on the picture.
pub struct Layer {
    pub pixels: Mat<u16>,
    /// where the photo shows something
    pub covered: Vec<bool>,
}

/// What a stroke takes its pixels from.
#[derive(Clone)]
pub enum Paint {
    /// a photo of the series, with its number
    Photo(usize, Arc<Layer>),
    /// the picture as it was in the beginning
    Original,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Brush {
    /// in pixels of the picture
    pub radius: f32,
    /// the part of the radius that is painted completely, from 0 to 1
    pub hard: f32,
}

/// A part of the picture: from (x0, y0) to before (x1, y1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Area {
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
}

impl Area {
    fn join(self, other: Area) -> Area {
        Area { x0: self.x0.min(other.x0), y0: self.y0.min(other.y0), x1: self.x1.max(other.x1), y1: self.y1.max(other.y1) }
    }
}

const TILE: usize = 128;

#[derive(Clone)]
struct Tile {
    pixels: Vec<u16>,
    /// 0 for the original, otherwise the number of the photo plus one
    marks: Vec<u16>,
}

/// The tiles that a stroke has changed.
type Step = Vec<(usize, Tile)>;

struct Stroke {
    paint: Paint,
    brush: Brush,
    at: (f32, f32),
    /// the tiles before the stroke and how much of the paint they have by now
    tiles: HashMap<usize, (Tile, Vec<f32>)>,
}

pub struct Retouch {
    now: Mat<u16>,
    /// the tiles as they were before the first stroke on them
    first: HashMap<usize, Vec<u16>>,
    marks: Mat<u16>,
    stroke: Option<Stroke>,
    past: Vec<Step>,
    future: Vec<Step>,
}

/// The most tiles that are kept to go back, about half a gigabyte.
const KEPT: usize = 4000;

impl Retouch {
    pub fn new(picture: Mat<u16>) -> Self {
        let marks = Mat::new(picture.w, picture.h, 1);
        Retouch { now: picture, first: HashMap::new(), marks, stroke: None, past: vec![], future: vec![] }
    }

    pub fn pixels(&self) -> &Mat<u16> {
        &self.now
    }

    pub fn can_undo(&self) -> bool {
        !self.past.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.future.is_empty()
    }

    /// How many pixels came from which photo.
    pub fn used(&self) -> Vec<(usize, usize)> {
        let mut counts: HashMap<u16, usize> = HashMap::new();
        for mark in self.marks.data.iter().filter(|m| **m > 0) {
            *counts.entry(*mark).or_default() += 1;
        }
        let mut found: Vec<(usize, usize)> = counts.into_iter().map(|(m, n)| (usize::from(m) - 1, n)).collect();
        found.sort_unstable();
        found
    }

    pub fn changed(&self) -> bool {
        self.marks.data.iter().any(|m| *m > 0)
    }

    /// Where something was painted: white, everything else black.
    pub fn mask(&self) -> Mat<u16> {
        let (w, h) = self.marks.size();
        let mut out = Mat::new(w, h, 3);
        out.par_rows().for_each(|(y, out)| {
            for (o, m) in out.chunks_exact_mut(3).zip(self.marks.row(y)) {
                o.fill(if *m > 0 { u16::MAX } else { 0 });
            }
        });
        out
    }

    /// Puts the brush down. Tells what has changed.
    pub fn begin(&mut self, paint: Paint, brush: Brush, x: f32, y: f32) -> Option<Area> {
        self.end();
        self.stroke = Some(Stroke { paint, brush, at: (x, y), tiles: HashMap::new() });
        self.dab(x, y)
    }

    /// Moves the brush.
    pub fn go(&mut self, x: f32, y: f32) -> Option<Area> {
        let stroke = self.stroke.as_mut()?;
        let (x0, y0) = std::mem::replace(&mut stroke.at, (x, y));
        let space = (stroke.brush.radius * 0.2).max(0.5);
        let steps = ((x - x0).hypot(y - y0) / space).ceil().max(1.0);
        let mut area: Option<Area> = None;
        for k in 1..=steps as usize {
            let t = k as f32 / steps;
            if let Some(new) = self.dab(x0 + (x - x0) * t, y0 + (y - y0) * t) {
                area = Some(area.map_or(new, |a| a.join(new)));
            }
        }
        area
    }

    /// Lifts the brush: the stroke becomes one step.
    pub fn end(&mut self) {
        let Some(stroke) = self.stroke.take() else { return };
        let step: Step = stroke.tiles.into_iter().map(|(i, (tile, _))| (i, tile)).collect();
        if !step.is_empty() {
            self.past.push(step);
            while self.past.len() > 1 && self.past.iter().map(Vec::len).sum::<usize>() > KEPT {
                self.past.remove(0);
            }
            self.future.clear();
        }
    }

    pub fn undo(&mut self) -> Option<Area> {
        self.end();
        let step = self.past.pop()?;
        let (step, area) = self.exchange(step);
        self.future.push(step);
        area
    }

    pub fn redo(&mut self) -> Option<Area> {
        self.end();
        let step = self.future.pop()?;
        let (step, area) = self.exchange(step);
        self.past.push(step);
        area
    }

    fn across(&self) -> usize {
        self.now.w.div_ceil(TILE)
    }

    fn tile_area(&self, i: usize) -> Area {
        let (x0, y0) = (i % self.across() * TILE, i / self.across() * TILE);
        Area { x0, y0, x1: (x0 + TILE).min(self.now.w), y1: (y0 + TILE).min(self.now.h) }
    }

    fn take(&self, i: usize) -> Tile {
        let a = self.tile_area(i);
        let (w, h) = (a.x1 - a.x0, a.y1 - a.y0);
        Tile { pixels: self.now.crop(a.x0, a.y0, w, h).data, marks: self.marks.crop(a.x0, a.y0, w, h).data }
    }

    fn exchange(&mut self, step: Step) -> (Step, Option<Area>) {
        let mut area: Option<Area> = None;
        let back = step
            .into_iter()
            .map(|(i, tile)| {
                let old = self.take(i);
                let a = self.tile_area(i);
                let w = a.x1 - a.x0;
                for y in a.y0..a.y1 {
                    let from = (y - a.y0) * w;
                    let at = y * self.now.w + a.x0;
                    self.now.data[at * 3..][..w * 3].copy_from_slice(&tile.pixels[from * 3..][..w * 3]);
                    self.marks.data[at..][..w].copy_from_slice(&tile.marks[from..][..w]);
                }
                area = Some(area.map_or(a, |b| b.join(a)));
                (i, old)
            })
            .collect();
        (back, area)
    }

    fn dab(&mut self, x: f32, y: f32) -> Option<Area> {
        let mut stroke = self.stroke.take()?;
        let r = stroke.brush.radius.max(0.5);
        let (w, h) = self.now.size();
        let low = |v: f32| (v - r - 1.0).floor().max(0.0) as usize;
        let high = |v: f32, n: usize| ((v + r + 2.0).floor().max(0.0) as usize).min(n);
        let area = Area { x0: low(x), y0: low(y), x1: high(x, w), y1: high(y, h) };
        if area.x0 >= area.x1 || area.y0 >= area.y1 {
            self.stroke = Some(stroke);
            return None;
        }
        let hard = (stroke.brush.hard.clamp(0.0, 0.98) * r).min(r - 0.7).max(0.0);
        let mark = match &stroke.paint {
            Paint::Photo(i, _) => *i as u16 + 1,
            Paint::Original => 0,
        };
        for ty in area.y0 / TILE..=(area.y1 - 1) / TILE {
            for tx in area.x0 / TILE..=(area.x1 - 1) / TILE {
                let i = ty * self.across() + tx;
                let a = self.tile_area(i);
                let tw = a.x1 - a.x0;
                if !self.first.contains_key(&i) {
                    // what was never painted needs no way back
                    if matches!(stroke.paint, Paint::Original) {
                        continue;
                    }
                    self.first.insert(i, self.take(i).pixels);
                }
                let (before, done) = stroke
                    .tiles
                    .entry(i)
                    .or_insert_with(|| (self.take(i), vec![0.0; tw * (a.y1 - a.y0)]));
                for py in area.y0.max(a.y0)..area.y1.min(a.y1) {
                    for px in area.x0.max(a.x0)..area.x1.min(a.x1) {
                        let far = (px as f32 + 0.5 - x).hypot(py as f32 + 0.5 - y);
                        let t = ((r - far) / (r - hard)).clamp(0.0, 1.0);
                        let mut amount = t * t * (3.0 - 2.0 * t);
                        let at = py * w + px;
                        let k = (py - a.y0) * tw + px - a.x0;
                        let source = match &stroke.paint {
                            Paint::Photo(_, layer) => {
                                // nothing comes from beyond the border of the photo
                                if !layer.covered[at] {
                                    amount = 0.0;
                                }
                                &layer.pixels.data[at * 3..][..3]
                            }
                            Paint::Original => &self.first[&i][k * 3..][..3],
                        };
                        // going over a place again does not make it stronger
                        if amount <= done[k] {
                            continue;
                        }
                        done[k] = amount;
                        for c in 0..3 {
                            let (old, new) = (f32::from(before.pixels[k * 3 + c]), f32::from(source[c]));
                            self.now.data[at * 3 + c] = (old + (new - old) * amount + 0.5) as u16;
                        }
                        self.marks.data[at] = if amount >= 0.5 { mark } else { before.marks[k] };
                    }
                }
            }
        }
        self.stroke = Some(stroke);
        Some(area)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer(w: usize, h: usize, v: u16) -> Arc<Layer> {
        Arc::new(Layer { pixels: Mat::filled(w, h, 3, v), covered: (0..w * h).map(|i| i >= w * 10).collect() })
    }

    #[test]
    fn paints_undoes_and_paints_again() {
        let (w, h) = (300, 200);
        let mut r = Retouch::new(Mat::filled(w, h, 3, 1000));
        let at = |r: &Retouch, x: usize, y: usize| r.pixels().data[(y * w + x) * 3];
        let brush = Brush { radius: 20.0, hard: 0.5 };
        let paint = Paint::Photo(4, layer(w, h, 9000));
        let area = r.begin(paint.clone(), brush, 60.0, 100.0).unwrap();
        assert!(area.x0 <= 40 && area.x1 >= 80);
        // over the border between two tiles, and twice over the same place
        r.go(200.0, 100.0);
        r.go(60.0, 100.0);
        r.end();
        assert_eq!((at(&r, 60, 100), at(&r, 128, 100), at(&r, 200, 105), at(&r, 130, 130)), (9000, 9000, 9000, 1000));
        let edge = at(&r, 130, 115);
        assert!((1500..8500).contains(&edge), "the brush has a soft border: {edge}");
        assert!(r.changed() && r.used()[0].0 == 4 && r.used()[0].1 > 4000);

        // back to the original in the middle
        r.begin(Paint::Original, brush, 130.0, 100.0);
        r.end();
        assert_eq!((at(&r, 130, 100), at(&r, 60, 100)), (1000, 9000));
        r.undo();
        assert_eq!(at(&r, 130, 100), 9000);
        let painted = r.pixels().clone();
        r.undo();
        assert!(!r.changed() && !r.can_undo() && r.pixels().data.iter().all(|v| *v == 1000));
        r.redo();
        assert_eq!(*r.pixels(), painted);
        r.redo();
        assert!(at(&r, 130, 100) == 1000 && !r.can_redo());

        // the photo shows nothing in its first rows, and the brush may leave the picture
        r.begin(paint, brush, 250.0, 2.0);
        assert_eq!((at(&r, 250, 5), at(&r, 250, 11)), (1000, 9000));
        assert!(r.go(400.0, 400.0).is_some());
        r.end();
        assert_eq!(r.mask().size(), (w, h));
    }
}

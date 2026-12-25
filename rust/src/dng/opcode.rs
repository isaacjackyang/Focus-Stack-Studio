//! Corrections that the camera asks for: brightness of the lens, broken pixels and bent lines.

use crate::cv::Mat;
use crate::cv::warp::sharp;

/// How bright the lens draws every place, measured on a coarse net.
pub struct GainMap {
    area: [usize; 4],
    plane: usize,
    planes: usize,
    pitch: [usize; 2],
    points: [usize; 2],
    spacing: [f64; 2],
    origin: [f64; 2],
    map_planes: usize,
    gains: Vec<f32>,
}

/// Straightens lines and puts the colours onto each other.
pub struct Straighten {
    /// four numbers for the distance from the centre and two across, for every colour
    colours: Vec<[f64; 6]>,
    centre: [f64; 2],
}

/// Makes the corners brighter by a polynomial of the distance.
pub struct Vignette {
    k: [f64; 5],
    centre: [f64; 2],
}

pub enum Opcode {
    /// all pixels with this number are broken
    BadValue(u16),
    /// broken places: top, left, bottom, right
    BadPlaces(Vec<[usize; 4]>),
    Gain(GainMap),
    Straighten(Straighten),
    Vignette(Vignette),
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(head)
    }
    fn whole(&mut self) -> Option<usize> {
        Some(u32::from_be_bytes(self.take(4)?.try_into().ok()?) as usize)
    }
    fn real(&mut self) -> Option<f64> {
        Some(f64::from_be_bytes(self.take(8)?.try_into().ok()?)).filter(|v| v.is_finite())
    }
    fn single(&mut self) -> Option<f32> {
        Some(f32::from_be_bytes(self.take(4)?.try_into().ok()?)).filter(|v| v.is_finite())
    }
}

fn list<T>(n: usize, mut f: impl FnMut() -> Option<T>) -> Option<Vec<T>> {
    // not reserved in advance: a broken file could ask for any amount
    let mut out = vec![];
    for _ in 0..n {
        out.push(f()?);
    }
    Some(out)
}

/// Reads a list of corrections. Those that are not known are left out.
pub fn read(data: &[u8]) -> Vec<Opcode> {
    let mut reader = Reader(data);
    let mut found = vec![];
    for _ in 0..reader.whole().unwrap_or(0) {
        let Some(head) = list(4, || reader.whole()) else { break };
        let (id, size) = (head[0], head[3]);
        let Some(body) = reader.take(size) else { break };
        found.extend(one(id, Reader(body)));
    }
    found
}

fn one(id: usize, mut r: Reader) -> Option<Opcode> {
    Some(match id {
        1 => {
            let n = r.whole().filter(|n| *n == 1 || *n == 3)?;
            let colours = list(n, || list(6, || r.real())?.try_into().ok())?;
            Opcode::Straighten(Straighten { colours, centre: [r.real()?, r.real()?] })
        }
        3 => Opcode::Vignette(Vignette { k: list(5, || r.real())?.try_into().ok()?, centre: [r.real()?, r.real()?] }),
        4 => Opcode::BadValue(r.whole()? as u16),
        5 => {
            let (_, points, areas) = (r.whole()?, r.whole()?, r.whole()?);
            let mut places = list(points, || {
                let (y, x) = (r.whole()?, r.whole()?);
                Some([y, x, y + 1, x + 1])
            })?;
            let areas: Vec<[usize; 4]> = list(areas, || list(4, || r.whole())?.try_into().ok())?;
            places.extend(areas);
            Opcode::BadPlaces(places)
        }
        9 => {
            let area = list(4, || r.whole())?.try_into().ok()?;
            let (plane, planes) = (r.whole()?, r.whole()?);
            let pitch = [r.whole()?.max(1), r.whole()?.max(1)];
            let points = [r.whole()?, r.whole()?];
            let spacing = [r.real()?, r.real()?];
            let origin = [r.real()?, r.real()?];
            let map_planes = r.whole()?;
            let count = points[0].checked_mul(points[1])?.checked_mul(map_planes)?;
            let gains = list(count, || r.single())?;
            if count == 0 {
                return None;
            }
            Opcode::Gain(GainMap { area, plane, planes, pitch, points, spacing, origin, map_planes, gains })
        }
        _ => return None,
    })
}

impl GainMap {
    /// Corrects a row of the picture. `size` is that of the whole picture, `channels` how many
    /// numbers a pixel has.
    pub fn apply(&self, row: &mut [f32], y: usize, size: (usize, usize), channels: usize) {
        let [top, left, bottom, right] = self.area;
        if y < top || y >= bottom || (y - top) % self.pitch[0] != 0 {
            return;
        }
        // the two points of the net around a place, and how near the second one is
        let around = |i: usize, n: usize, axis: usize| {
            let last = self.points[axis] - 1;
            if last == 0 || self.spacing[axis] <= 0.0 {
                return (0, 0, 0.0);
            }
            let at = ((i as f64 + 0.5) / n as f64 - self.origin[axis]) / self.spacing[axis];
            let at = at.clamp(0.0, last as f64);
            let k = (at as usize).min(last - 1);
            (k, k + 1, (at - k as f64) as f32)
        };
        let (above, below, ty) = around(y, size.1, 0);
        let stride = self.points[1] * self.map_planes;
        for x in (left..right.min(size.0)).step_by(self.pitch[1]) {
            let (a, b, tx) = around(x, size.0, 1);
            for plane in self.plane..(self.plane + self.planes).min(channels) {
                let k = (plane - self.plane).min(self.map_planes - 1);
                let line = |j: usize| {
                    let (a, b) = (self.gains[j * stride + a * self.map_planes + k], self.gains[j * stride + b * self.map_planes + k]);
                    a + (b - a) * tx
                };
                let (up, down) = (line(above), line(below));
                row[x * channels + plane] *= up + (down - up) * ty;
            }
        }
    }
}

/// The centre in pixels and the distance to the farthest corner.
fn frame(centre: [f64; 2], size: (usize, usize)) -> (f64, f64, f64) {
    let (w, h) = (size.0 as f64 - 1.0, size.1 as f64 - 1.0);
    let (cx, cy) = (centre[0] * w, centre[1] * h);
    (cx, cy, cx.max(w - cx).hypot(cy.max(h - cy)).max(1.0))
}

impl Straighten {
    fn from(&self, k: &[f64; 6], x: f64, y: f64, (cx, cy, m): (f64, f64, f64)) -> (f64, f64) {
        let (dx, dy) = ((x - cx) / m, (y - cy) / m);
        let r2 = dx * dx + dy * dy;
        let f = k[0] + r2 * (k[1] + r2 * (k[2] + r2 * k[3]));
        let across = 2.0 * dx * dy;
        (
            cx + m * (f * dx + k[4] * across + k[5] * (r2 + 2.0 * dx * dx)),
            cy + m * (f * dy + k[5] * across + k[4] * (r2 + 2.0 * dy * dy)),
        )
    }

    /// Whether it moves anything by more than a few hundredths of a pixel.
    pub fn matters(&self, size: (usize, usize)) -> bool {
        let frame = frame(self.centre, size);
        self.colours.iter().any(|k| {
            (0..=8).flat_map(|j| (0..=8).map(move |i| (i, j))).any(|(i, j)| {
                let (x, y) = ((size.0 - 1) as f64 * f64::from(i) / 8.0, (size.1 - 1) as f64 * f64::from(j) / 8.0);
                let (sx, sy) = self.from(k, x, y, frame);
                (sx - x).hypot(sy - y) > 0.05
            })
        })
    }

    pub fn apply(&self, src: &Mat<u16>) -> Mat<u16> {
        use rayon::prelude::*;
        let frame = frame(self.centre, src.size());
        let mut out = Mat::new(src.w, src.h, 3);
        out.par_rows().for_each(|(y, out)| {
            for (x, o) in out.chunks_exact_mut(3).enumerate() {
                let mut read = [0.0; 3];
                for (c, k) in self.colours.iter().enumerate() {
                    let (sx, sy) = self.from(k, x as f64, y as f64, frame);
                    let colours = sharp(src, sx, sy);
                    if self.colours.len() == 1 { read = colours } else { read[c] = colours[c] }
                }
                for (o, v) in o.iter_mut().zip(read) {
                    *o = (v + 0.5) as u16;
                }
            }
        });
        out
    }
}

impl Vignette {
    pub fn gain(&self, x: usize, y: usize, size: (usize, usize)) -> f32 {
        let (cx, cy, m) = frame(self.centre, size);
        let r2 = ((x as f64 - cx).powi(2) + (y as f64 - cy).powi(2)) / (m * m);
        (1.0 + r2 * self.k.iter().rev().fold(0.0, |s, k| s * r2 + k)) as f32
    }
}

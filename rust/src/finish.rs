//! The last touch before saving: which part of the picture, and a bar that shows the true size.

use crate::cv::Mat;
use crate::picture::Picture;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Crop {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

impl Crop {
    /// The part of it that is inside of a picture, at least a few pixels.
    pub fn within(self, (w, h): (usize, usize)) -> Crop {
        let (cw, ch) = (self.w.clamp(16.min(w), w), self.h.clamp(16.min(h), h));
        Crop { x: self.x.min(w - cw), y: self.y.min(h - ch), w: cw, h: ch }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Corner {
    BottomLeft,
    BottomRight,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Finish {
    pub crop: Option<Crop>,
    /// pixels for one millimetre of the subject
    pub per_mm: Option<f64>,
    pub bar: Option<Corner>,
}

impl Finish {
    pub const NONE: Finish = Finish { crop: None, per_mm: None, bar: None };

    /// Cuts out the part and writes the bar into it.
    pub fn apply(&self, picture: &Picture) -> Picture {
        let mut out = self.cut(picture);
        if let Some(per_mm) = self.per_mm {
            out.exif.get_or_insert_default().scale = Some(per_mm * 10.0);
            if let Some(corner) = self.bar {
                let bar = Bar::new(out.pixels.size(), per_mm);
                draw_bar(&mut out.pixels, &bar, corner);
            }
        }
        out
    }

    /// Only cuts out the part.
    pub fn cut(&self, picture: &Picture) -> Picture {
        let pixels = match self.crop.map(|c| c.within(picture.size())) {
            Some(c) => picture.pixels.crop(c.x, c.y, c.w, c.h),
            None => picture.pixels.clone(),
        };
        Picture { pixels, profile: picture.profile.clone(), bits: picture.bits, exif: picture.exif.clone() }
    }
}

/// A bar of a round length that fits to a picture.
#[derive(Clone, Debug, PartialEq)]
pub struct Bar {
    pub text: String,
    /// in pixels
    pub length: f64,
    /// the height of the capital letters
    pub letters: f64,
    pub thick: f64,
    pub margin: f64,
}

impl Bar {
    pub fn new(size: (usize, usize), per_mm: f64) -> Self {
        let wide = size.0 as f64 * 0.22;
        // 1, 2 or 5 and zeros
        let most = wide / per_mm;
        let power = 10f64.powf(most.log10().floor());
        let mm = [5.0, 2.0, 1.0].into_iter().map(|k| k * power).find(|v| *v <= most * 1.0001).unwrap_or(power);
        let (number, unit) = match mm {
            v if v >= 1000.0 => (v / 1000.0, "m"),
            v if v >= 10.0 => (v / 10.0, "cm"),
            v if v >= 0.999 => (v, "mm"),
            v => (v * 1000.0, "µm"),
        };
        let short = size.0.min(size.1) as f64;
        // no more digits than there are
        let number = (number * 1000.0).round() / 1000.0;
        Bar { text: format!("{number} {unit}"), length: mm * per_mm, letters: short * 0.022, thick: short * 0.006, margin: short * 0.035 }
    }
}

/// The lines of the letters in a box of 4 wide and 6 high, with the origin at the top left.
fn letter(c: char) -> (&'static [&'static [(f64, f64)]], f64) {
    const SIX: &[&[(f64, f64)]] = &[&[(3.6, 0.6), (2.5, 0.0), (1.4, 0.2), (0.4, 1.6), (0.0, 3.6), (0.4, 5.2), (1.5, 6.0), (2.7, 5.9), (3.8, 5.0), (4.0, 3.9), (3.5, 2.8), (2.3, 2.3), (1.0, 2.7), (0.1, 3.8)]];
    const NINE: &[&[(f64, f64)]] = &[&[(0.4, 5.4), (1.5, 6.0), (2.6, 5.8), (3.6, 4.4), (4.0, 2.4), (3.6, 0.8), (2.5, 0.0), (1.3, 0.1), (0.2, 1.0), (0.0, 2.1), (0.5, 3.2), (1.7, 3.7), (3.0, 3.3), (3.9, 2.2)]];
    match c {
        '0' => (&[&[(2.0, 0.0), (0.7, 0.5), (0.0, 2.0), (0.0, 4.0), (0.7, 5.5), (2.0, 6.0), (3.3, 5.5), (4.0, 4.0), (4.0, 2.0), (3.3, 0.5), (2.0, 0.0)]], 4.0),
        '1' => (&[&[(0.4, 1.4), (2.0, 0.0), (2.0, 6.0)]], 3.0),
        '2' => (&[&[(0.1, 1.5), (0.8, 0.4), (2.0, 0.0), (3.2, 0.4), (3.8, 1.5), (3.4, 2.8), (0.0, 6.0), (4.0, 6.0)]], 4.0),
        '5' => (&[&[(3.6, 0.0), (0.6, 0.0), (0.3, 2.8), (1.8, 2.3), (3.2, 2.7), (4.0, 4.0), (3.5, 5.4), (2.0, 6.0), (0.7, 5.7), (0.0, 4.9)]], 4.0),
        '6' => (SIX, 4.0),
        '9' => (NINE, 4.0),
        '3' => (&[&[(0.1, 0.8), (1.0, 0.1), (2.2, 0.0), (3.4, 0.6), (3.6, 1.7), (2.8, 2.7), (1.6, 2.8)], &[(1.6, 2.8), (3.2, 3.1), (4.0, 4.3), (3.4, 5.5), (2.0, 6.0), (0.8, 5.7), (0.0, 4.9)]], 4.0),
        '4' => (&[&[(3.0, 6.0), (3.0, 0.0), (0.0, 4.2), (4.0, 4.2)]], 4.0),
        '7' => (&[&[(0.0, 0.0), (4.0, 0.0), (1.4, 6.0)]], 4.0),
        '8' => (&[&[(2.0, 2.8), (0.6, 2.2), (0.4, 1.0), (1.2, 0.1), (2.8, 0.1), (3.6, 1.0), (3.4, 2.2), (2.0, 2.8), (0.4, 3.6), (0.0, 4.8), (0.9, 5.9), (3.1, 5.9), (4.0, 4.8), (3.6, 3.6), (2.0, 2.8)]], 4.0),
        '.' => (&[&[(0.3, 5.9), (0.3, 6.0)]], 0.6),
        'm' => (&[&[(0.0, 2.0), (0.0, 6.0)], &[(0.0, 3.2), (0.8, 2.2), (1.8, 2.1), (2.5, 2.9), (2.5, 6.0)], &[(2.5, 3.2), (3.3, 2.2), (4.3, 2.1), (5.0, 2.9), (5.0, 6.0)]], 5.0),
        'c' => (&[&[(3.2, 2.8), (2.4, 2.1), (1.3, 2.1), (0.3, 2.9), (0.0, 4.0), (0.3, 5.1), (1.3, 5.9), (2.4, 5.9), (3.2, 5.2)]], 3.2),
        'µ' => (&[&[(0.0, 2.0), (0.0, 7.6)], &[(0.0, 4.8), (0.6, 5.8), (1.6, 6.0), (2.6, 5.4), (3.0, 4.6)], &[(3.0, 2.0), (3.0, 6.0)]], 3.0),
        _ => (&[], 1.6),
    }
}

pub type Line = [(f64, f64); 2];

/// The lines of a text whose letters are `size` high, and how wide it is.
fn write(text: &str, size: f64) -> (Vec<Line>, f64) {
    let unit = size / 6.0;
    let (mut lines, mut x) = (vec![], 0.0);
    for c in text.chars() {
        let (strokes, width) = letter(c);
        for stroke in strokes {
            lines.extend(stroke.windows(2).map(|p| [0, 1].map(|k| (x + p[k].0 * unit, p[k].1 * unit))));
        }
        x += (width + 1.5) * unit;
    }
    (lines, x - 1.5 * unit)
}

/// Everything that is drawn, in pixels of the picture.
pub struct Drawing {
    /// left, top, right and bottom of the bar
    pub bar: [f64; 4],
    pub letters: Vec<Line>,
    /// half of the width of the lines
    pub stroke: f64,
    /// the width of the dark edge around everything
    pub edge: f64,
}

impl Bar {
    pub fn drawing(&self, size: (usize, usize), corner: Corner) -> Drawing {
        let (w, h) = (size.0 as f64, size.1 as f64);
        let left = match corner {
            Corner::BottomLeft => self.margin,
            Corner::BottomRight => w - self.margin - self.length,
        };
        let y = h - self.margin;
        let (letters, wide) = write(&self.text, self.letters);
        let (tx, ty) = (left + (self.length - wide) / 2.0, y - self.thick * 1.6 - self.letters * 1.35);
        Drawing {
            bar: [left, y - self.thick / 2.0, left + self.length, y + self.thick / 2.0],
            letters: letters.into_iter().map(|line| line.map(|(x, y)| (x + tx, y + ty))).collect(),
            stroke: (self.letters * 0.075).max(0.6),
            edge: (self.letters * 0.11).max(1.0),
        }
    }
}

/// White lines on a dark edge can be seen on every background.
fn draw_bar(pixels: &mut Mat<u16>, bar: &Bar, corner: Corner) {
    let d = bar.drawing(pixels.size(), corner);
    let [left, top, right, bottom] = d.bar;
    // the ends of the bar are cut straight, so it has exactly the right length
    let far = |px: f64, py: f64| {
        let (dx, dy) = ((left - px).max(px - right), (top - py).max(py - bottom));
        let mut far = dx.max(0.0).hypot(dy.max(0.0)) + dx.max(dy).min(0.0);
        for [(ax, ay), (bx, by)] in &d.letters {
            let (ux, uy) = (bx - ax, by - ay);
            let t = (((px - ax) * ux + (py - ay) * uy) / (ux * ux + uy * uy).max(1e-9)).clamp(0.0, 1.0);
            far = far.min((px - ax - t * ux).hypot(py - ay - t * uy) - d.stroke);
        }
        far
    };
    let (mut x0, mut x1, mut y0) = (left, right, top);
    for (x, y) in d.letters.iter().flatten() {
        (x0, x1, y0) = (x0.min(*x), x1.max(*x), y0.min(*y));
    }
    let from = |v: f64| (v - 3.0 * d.edge).floor().max(0.0) as usize;
    let to = |v: f64, n: usize| ((v + 3.0 * d.edge).ceil().max(0.0) as usize).min(n);
    let (across, down) = (from(x0)..to(x1, pixels.w), from(y0)..to(bottom, pixels.h));
    let n = pixels.w * 3;
    for py in down {
        for px in across.clone() {
            let far = far(px as f64 + 0.5, py as f64 + 0.5);
            let white = (0.5 - far).clamp(0.0, 1.0);
            let dark = 0.75 * (1.0 - (far / (2.0 * d.edge)).clamp(0.0, 1.0));
            for v in &mut pixels.data[py * n + px * 3..][..3] {
                let under = f64::from(*v) * (1.0 - dark);
                *v = (under + (65535.0 - under) * white) as u16;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bar_has_a_round_length() {
        let text = |per_mm: f64| Bar::new((4000, 3000), per_mm).text;
        assert_eq!(text(100.0), "5 mm");
        assert_eq!(text(40.0), "2 cm");
        assert_eq!(text(5000.0), "100 µm");
        assert_eq!(text(1600.0), "500 µm");
        assert_eq!(text(0.8), "1 m");
        let bar = Bar::new((4000, 3000), 37.0);
        assert!((bar.length - 740.0).abs() < 1e-9 && bar.text == "2 cm");
    }

    #[test]
    fn cuts_and_measures() {
        let picture = Picture::from_bytes(1200, 800, &vec![90; 1200 * 800 * 3]);
        let crop = Crop { x: 200, y: 100, w: 800, h: 600 };
        let finish = Finish { crop: Some(crop), per_mm: Some(20.0), bar: Some(Corner::BottomRight) };
        let out = finish.apply(&picture);
        assert_eq!((out.size(), out.exif.as_ref().unwrap().scale), ((800, 600), Some(200.0)));
        // 5 mm are 100 pixels
        let line = out.pixels.row(600 - 21);
        let white: Vec<usize> = (0..800).filter(|x| line[x * 3] > 60000).collect();
        assert_eq!((white.len(), white[0], white[99]), (100, 679, 778));
        assert_eq!(finish.cut(&picture).pixels, picture.pixels.crop(200, 100, 800, 600));
        assert_eq!(Crop { x: 5000, y: 0, w: 3, h: 9000 }.within((100, 50)), Crop { x: 84, y: 0, w: 16, h: 50 });
    }
}

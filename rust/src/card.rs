//! True colours with the help of a colour card (24 patches, "ColorChecker Classic").
//!
//! A photo of the card in the same light tells how the camera sees known colours. From that comes a
//! matrix that turns what the camera sees into what is there. It works on linear light, so it also
//! puts the brightness right.

use crate::cv::Mat;
use crate::picture::{Picture, name_of};
use crate::problem::Problem;
use crate::profile::{Light, Matrix, Space, apply, change};
use serde_json::{Value, json};
use std::path::Path;

/// The colours of the patches in CIE Lab for D50, row by row from the brown one to the black one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edition {
    /// made since November 2014
    New,
    Old,
}

const NEW: [[f64; 3]; 24] = [
    [37.54, 14.37, 14.92], [64.66, 19.27, 17.50], [49.32, -3.82, -22.54], [43.46, -12.74, 22.72], [54.94, 9.61, -24.79], [70.48, -32.26, -0.37],
    [62.73, 35.83, 56.50], [39.43, 10.75, -45.17], [50.57, 48.64, 16.67], [30.10, 22.54, -20.87], [71.77, -24.13, 58.19], [71.51, 18.24, 67.37],
    [28.37, 15.42, -49.80], [54.38, -39.72, 32.27], [42.43, 51.05, 28.62], [81.80, 2.67, 80.41], [50.63, 51.28, -14.12], [49.57, -29.71, -28.32],
    [95.19, -1.03, 2.93], [81.29, -0.57, 0.44], [66.89, -0.75, -0.06], [50.76, -0.13, 0.14], [35.63, -0.46, -0.48], [20.64, 0.07, -0.46],
];
const OLD: [[f64; 3]; 24] = [
    [37.986, 13.555, 14.059], [65.711, 18.130, 17.810], [49.927, -4.880, -21.925], [43.139, -13.095, 21.905], [55.112, 8.844, -25.399], [70.719, -33.397, -0.199],
    [62.661, 36.067, 57.096], [40.020, 10.410, -45.964], [51.124, 48.239, 16.248], [30.325, 22.976, -21.587], [72.532, -23.709, 57.255], [71.941, 19.363, 67.857],
    [28.778, 14.179, -50.297], [55.261, -38.342, 31.370], [42.101, 53.378, 28.190], [81.733, 4.039, 79.819], [51.935, 49.986, -14.574], [51.038, -28.631, -28.638],
    [96.539, -0.425, 1.186], [81.257, -0.638, -0.335], [66.766, -0.734, -0.504], [50.867, -0.153, -0.270], [35.656, -0.421, -1.231], [20.461, -0.079, -0.973],
];

const WHITE: [f64; 3] = [0.9642, 1.0, 0.8249];

fn xyz(lab: [f64; 3]) -> [f64; 3] {
    let y = (lab[0] + 16.0) / 116.0;
    let back = |t: f64| if t > 6.0 / 29.0 { t.powi(3) } else { (t - 4.0 / 29.0) * 108.0 / 841.0 };
    [WHITE[0] * back(y + lab[1] / 500.0), WHITE[1] * back(y), WHITE[2] * back(y - lab[2] / 200.0)]
}

fn lab(xyz: [f64; 3]) -> [f64; 3] {
    let f = |k: usize| {
        let t = xyz[k] / WHITE[k];
        if t > (6.0f64 / 29.0).powi(3) { t.cbrt() } else { t * 841.0 / 108.0 + 4.0 / 29.0 }
    };
    [116.0 * f(1) - 16.0, 500.0 * (f(0) - f(1)), 200.0 * (f(1) - f(2))]
}

/// How different two colours look (CIEDE2000). One can just be seen.
pub fn difference(a: [f64; 3], b: [f64; 3]) -> f64 {
    let chroma = |l: [f64; 3]| l[1].hypot(l[2]);
    let mean = (chroma(a) + chroma(b)) / 2.0;
    let seventh = |c: f64| (c.powi(7) / (c.powi(7) + 25f64.powi(7))).sqrt();
    let g = 1.5 - 0.5 * seventh(mean);
    let (a1, a2) = (a[1] * g, b[1] * g);
    let (c1, c2) = (a1.hypot(a[2]), a2.hypot(b[2]));
    let angle = |x: f64, y: f64| if x == 0.0 && y == 0.0 { 0.0 } else { y.atan2(x).to_degrees().rem_euclid(360.0) };
    let (h1, h2) = (angle(a1, a[2]), angle(a2, b[2]));
    let gray = c1 * c2 == 0.0;
    let turn = if gray { 0.0 } else { (h2 - h1 + 180.0).rem_euclid(360.0) - 180.0 };
    let (dl, dc) = (b[0] - a[0], c2 - c1);
    let dh = 2.0 * (c1 * c2).sqrt() * (turn / 2.0).to_radians().sin();
    let (l, c) = ((a[0] + b[0]) / 2.0, (c1 + c2) / 2.0);
    let h = if gray { h1 + h2 } else { (h1 + turn / 2.0).rem_euclid(360.0) };
    let wave = |factor: f64, shift: f64| (factor * h - shift).to_radians().cos();
    let t = 1.0 - 0.17 * wave(1.0, 30.0) + 0.24 * wave(2.0, 0.0) + 0.32 * wave(3.0, -6.0) - 0.20 * wave(4.0, 63.0);
    let light = (l - 50.0).powi(2);
    let sl = 1.0 + 0.015 * light / (20.0 + light).sqrt();
    let (sc, sh) = (1.0 + 0.045 * c, 1.0 + 0.015 * c * t);
    let rotate = -2.0 * seventh(c) * (60.0 * (-((h - 275.0) / 25.0).powi(2)).exp()).to_radians().sin();
    let (dl, dc, dh) = (dl / sl, dc / sc, dh / sh);
    (dl * dl + dc * dc + dh * dh + rotate * dc * dh).max(0.0).sqrt()
}

/// Why a photo of a card cannot be used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// the corners do not enclose a card
    Corners,
    /// the white patch is brighter than the photo can show
    TooBright,
    TooDark,
    /// the patches do not have the colours of a card in this order
    NoCard,
}

/// What a photo of a card has told.
#[derive(Clone, Debug, PartialEq)]
pub struct Card {
    pub matrix: Matrix,
    /// the mean and the largest difference to the true colours, without and with the matrix
    pub before: (f64, f64),
    pub after: (f64, f64),
}

/// Where a place of the card (from 0 to 1) is in the picture: the four corners decide, also when the
/// card was photographed at an angle.
pub fn place(corners: &[[f64; 2]; 4], u: f64, v: f64) -> [f64; 2] {
    let [a, b, c, d] = *corners;
    // from the unit square to any four corners (Heckbert)
    let (sx, sy) = (a[0] - b[0] + c[0] - d[0], a[1] - b[1] + c[1] - d[1]);
    let (dx1, dx2, dy1, dy2) = (b[0] - c[0], d[0] - c[0], b[1] - c[1], d[1] - c[1]);
    let det = dx1 * dy2 - dx2 * dy1;
    let (g, h) = if det.abs() < 1e-12 { (0.0, 0.0) } else { ((sx * dy2 - dx2 * sy) / det, (dx1 * sy - sx * dy1) / det) };
    let w = g * u + h * v + 1.0;
    let one = |k: usize| ((b[k] - a[k] + g * b[k]) * u + (d[k] - a[k] + h * d[k]) * v + a[k]) / w;
    [one(0), one(1)]
}

/// The middle of the patches: 6 in a row, 4 rows. The card is measured from the outer edges of the
/// patches in its corners.
pub fn middle(i: usize) -> [f64; 2] {
    // the gap between two patches is about a seventh of a patch
    const GAP: f64 = 0.15;
    let along = |k: usize, n: usize| (k as f64 * (1.0 + GAP) + 0.5) / (n as f64 + (n as f64 - 1.0) * GAP);
    [along(i % 6, 6), along(i / 6, 4)]
}

/// Measures the card between the corners (top left, top right, bottom right, bottom left, in pixels,
/// where the brown patch is at the top left).
pub fn measure(picture: &Picture, corners: &[[f64; 2]; 4], edition: Edition) -> Result<Card, Refusal> {
    let light = Light::new(picture.profile.as_deref()).ok_or(Refusal::NoCard)?;
    let (w, h) = picture.size();
    // all turns go the same way round
    let turn = |k: usize| {
        let (a, b, c) = (corners[k], corners[(k + 1) % 4], corners[(k + 2) % 4]);
        (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
    };
    if (0..4).any(|k| turn(k) < 400.0) {
        return Err(Refusal::Corners);
    }
    let mut seen = [[0.0; 3]; 24];
    for (i, seen) in seen.iter_mut().enumerate() {
        let [u, v] = middle(i);
        // half of the patch around its middle
        const SIDE: usize = 24;
        let mut pixels = Mat::new(SIDE, SIDE, 3);
        let mut bright = 0;
        for k in 0..SIDE * SIDE {
            let away = |k: usize| (k as f64 / (SIDE - 1) as f64 - 0.5) * 0.5;
            let [x, y] = place(corners, u + away(k % SIDE) / 6.75, v + away(k / SIDE) / 4.45);
            if x < 0.0 || y < 0.0 || x >= w as f64 || y >= h as f64 {
                return Err(Refusal::Corners);
            }
            let p = &picture.pixels.data[(y as usize * w + x as usize) * 3..][..3];
            bright += usize::from(p.iter().any(|v| *v > 65270));
            for (to, v) in pixels.data[k * 3..].iter_mut().zip(p) {
                *to = f32::from(*v) / 65535.0;
            }
        }
        if bright * 20 > SIDE * SIDE {
            return Err(Refusal::TooBright);
        }
        *seen = light.mean(&pixels);
    }
    if seen[18][1] < 0.04 {
        return Err(Refusal::TooDark);
    }
    let list = if edition == Edition::New { &NEW } else { &OLD };
    // the brightness of the gray patches must fall, otherwise the card lies the other way round
    if (18..23).any(|i| seen[i][1] <= seen[i + 1][1]) {
        return Err(Refusal::NoCard);
    }
    let right = list.map(xyz);
    let card = solve(&seen, &right);
    if card.after.0 > 12.0 { Err(Refusal::NoCard) } else { Ok(card) }
}

/// The same for a card that lies in any direction. Also tells the corners in their right order.
pub fn measure_turned(picture: &Picture, corners: &[[f64; 2]; 4], edition: Edition) -> Result<(Card, [[f64; 2]; 4]), Refusal> {
    let mut first = None;
    for k in [0, 2, 1, 3] {
        let turned = std::array::from_fn(|i| corners[(i + k) % 4]);
        match measure(picture, &turned, edition) {
            Ok(card) => return Ok((card, turned)),
            Err(refusal) => first = first.or(Some(refusal)),
        }
    }
    Err(first.unwrap_or(Refusal::NoCard))
}

/// How a patch of the card looks on a screen.
pub fn shown(edition: Edition, i: usize) -> [u8; 3] {
    let list = if edition == Edition::New { &NEW } else { &OLD };
    apply(&Space::Srgb.from_xyz(), xyz(list[i])).map(|v| (Space::Srgb.curve(v.clamp(0.0, 1.0) as f32) * 255.0 + 0.5) as u8)
}

/// The matrix that makes the seen colours as similar as possible to the right ones for the eye.
fn solve(seen: &[[f64; 3]; 24], right: &[[f64; 3]; 24]) -> Card {
    // Least squares for XYZ, where an error counts by how much brighter or darker it makes a colour
    // look. The gray patches count more: a tint of gray is seen first.
    let mut matrix = [[0.0; 3]; 3];
    let weight = |i: usize| {
        let y = right[i][1];
        (if i >= 18 { 2.0 } else { 1.0 }) / y.max(0.01).powf(4.0 / 3.0)
    };
    let mut square = [[0.0; 3]; 3];
    for (i, s) in seen.iter().enumerate() {
        for (j, row) in square.iter_mut().enumerate() {
            for (k, v) in row.iter_mut().enumerate() {
                *v += weight(i) * s[j] * s[k];
            }
        }
    }
    if let Some(back) = crate::profile::invert(&square) {
        for (k, row) in matrix.iter_mut().enumerate() {
            let right: [f64; 3] = std::array::from_fn(|j| (0..24).map(|i| weight(i) * right[i][k] * seen[i][j]).sum());
            *row = apply(&back, right);
        }
    }
    let errors = |change: &dyn Fn([f64; 3]) -> [f64; 3]| {
        let all: Vec<f64> = seen.iter().zip(right).map(|(s, r)| difference(lab(change(*s)), lab(*r))).collect();
        (all.iter().sum::<f64>() / 24.0, all.iter().copied().fold(0.0, f64::max))
    };
    Card { matrix, before: errors(&|v| v), after: errors(&|v| apply(&matrix, v)) }
}

impl Card {
    /// Puts the colours of a picture right. Returns `false` if its colours cannot be understood.
    pub fn apply(&self, pixels: &mut Mat<u16>, profile: Option<&[u8]>) -> bool {
        change(pixels, profile, &self.matrix)
    }

    pub fn to_json(&self) -> Value {
        json!({
            "kind": "focus-stack-studio colour card",
            "matrix_xyz_d50": self.matrix,
            "difference_before": [self.before.0, self.before.1],
            "difference_after": [self.after.0, self.after.1],
        })
    }

    /// Reads a profile that was saved before.
    pub fn read(path: &Path) -> Result<Card, Problem> {
        let failed = |cause: String| Problem::Read { name: name_of(path), cause };
        let text = std::fs::read_to_string(path).map_err(|e| failed(e.to_string()))?;
        let value = serde_json::from_str(&text).map_err(|e| failed(e.to_string()))?;
        Card::from_json(&value).ok_or_else(|| failed("no colour card profile".into()))
    }

    pub fn from_json(value: &Value) -> Option<Card> {
        let rows = value.get("matrix_xyz_d50")?.as_array()?;
        let mut matrix = [[0.0; 3]; 3];
        for (row, from) in matrix.iter_mut().zip(rows) {
            for (v, from) in row.iter_mut().zip(from.as_array()?) {
                *v = from.as_f64()?;
            }
        }
        crate::profile::invert(&matrix)?;
        let pair = |name: &str| Some((value.get(name)?.get(0)?.as_f64()?, value.get(name)?.get(1)?.as_f64()?));
        Some(Card { matrix, before: pair("difference_before")?, after: pair("difference_after")? })
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::profile::invert;

    #[test]
    fn differences_are_those_of_the_standard() {
        // from the test data of Sharma, Wu and Dalal
        for (a, b, right) in [
            ([50.0, 2.6772, -79.7751], [50.0, 0.0, -82.7485], 2.0425),
            ([50.0, -1.3802, -84.2814], [50.0, 0.0, -82.7485], 1.0000),
            ([50.0, 2.5, 0.0], [73.0, 25.0, -18.0], 27.1492),
            ([60.2574, -34.0099, 36.2677], [60.4626, -34.1751, 39.4387], 1.2644),
            ([22.7233, 20.0904, -46.6940], [23.0331, 14.9730, -42.5619], 2.0373),
            ([50.0, 0.0, 0.0], [50.0, -1.0, 2.0], 2.3669),
        ] {
            assert!((difference(a, b) - right).abs() < 1e-4, "{a:?} {b:?}: {}", difference(a, b));
        }
        let colour = [40.0, 12.0, -30.0];
        assert!(lab(xyz(colour)).iter().zip(colour).all(|(a, b)| (a - b).abs() < 1e-9));
    }

    /// A photo of a card at an angle, with a camera that sees colours in its own way.
    pub fn photo(camera: &Matrix, space: Space) -> (Picture, [[f64; 2]; 4]) {
        let corners = [[70.0, 60.0], [560.0, 90.0], [530.0, 400.0], [90.0, 380.0]];
        let (w, h) = (640, 460);
        let to = space.from_xyz();
        let numbers = |xyz: [f64; 3]| {
            apply(&to, apply(camera, xyz)).map(|v| (space.curve(v.clamp(0.0, 1.0) as f32) * 65535.0 + 0.5) as u16)
        };
        let mut pixels = Mat::from_vec(w, h, 3, numbers([0.03, 0.031, 0.025]).repeat(w * h));
        for (i, colour) in NEW.iter().enumerate() {
            let [u, v] = middle(i);
            for k in 0..150 * 150 {
                let away = |k: usize| k as f64 / 149.0 - 0.5;
                let [x, y] = place(&corners, u + away(k % 150) / 6.75, v + away(k / 150) / 4.45);
                pixels.data[(y as usize * w + x as usize) * 3..][..3].copy_from_slice(&numbers(xyz(*colour)));
            }
        }
        (Picture { pixels, profile: space.icc(), bits: 16, exif: None }, corners)
    }

    #[test]
    fn a_wrong_camera_is_put_right() {
        let camera = [[0.62, 0.10, 0.02], [0.05, 0.60, -0.03], [0.01, 0.08, 0.50]];
        for space in [Space::DisplayP3, Space::ProPhoto] {
            let (mut picture, corners) = photo(&camera, space);
            let card = measure(&picture, &corners, Edition::New).unwrap();
            assert!(card.before.0 > 8.0 && card.after.0 < 0.6, "{space:?}: {card:?}");
            let right = invert(&camera).unwrap();
            let gray = apply(&card.matrix, apply(&camera, WHITE));
            assert!(gray.iter().zip(WHITE).all(|(a, b)| (a - b).abs() < 0.01), "{gray:?} {right:?}");
            assert_eq!(Card::from_json(&card.to_json()), Some(card.clone()));
            // measured again after the correction nothing is left to do
            let profile = picture.profile.clone();
            assert!(card.apply(&mut picture.pixels, profile.as_deref()));
            let again = measure(&picture, &corners, Edition::New).unwrap();
            assert!(again.before.0 < 1.0, "{space:?}: {again:?}");
        }
    }

    #[test]
    fn refuses_what_is_no_card() {
        let one = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let (picture, corners) = photo(&one, Space::ProPhoto);
        let [a, b, c, d] = corners;
        assert_eq!(measure(&picture, &[c, d, a, b], Edition::New), Err(Refusal::NoCard));
        assert_eq!(measure_turned(&picture, &[c, d, a, b], Edition::New).unwrap().1, corners);
        // the brown and the white patch as they are known
        let near = |i: usize, right: [i32; 3]| shown(Edition::Old, i).iter().zip(right).all(|(a, b)| (i32::from(*a) - b).abs() < 4);
        assert!(near(0, [115, 82, 68]) && near(18, [243, 243, 242]), "{:?} {:?}", shown(Edition::Old, 0), shown(Edition::Old, 18));
        assert_eq!(measure(&picture, &[b, a, d, c], Edition::New), Err(Refusal::Corners));
        assert_eq!(measure(&picture, &[a, [900.0, 90.0], c, d], Edition::New), Err(Refusal::Corners));
        let (bright, _) = photo(&one.map(|r| r.map(|v| v * 1.4)), Space::Srgb);
        assert_eq!(measure(&bright, &corners, Edition::New), Err(Refusal::TooBright));
        let (dark, _) = photo(&one.map(|r| r.map(|v| v * 0.02)), Space::Srgb);
        assert_eq!(measure(&dark, &corners, Edition::New), Err(Refusal::TooDark));
    }
}

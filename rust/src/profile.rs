//! What the numbers of a picture mean as colours (ICC profiles).

use crate::cv::{Mat, Rgb};
use moxcms::{ColorProfile, Layout, ToneReprCurve, TransformExecutor, TransformOptions, curve_from_gamma};
use rayon::prelude::*;
use std::sync::Arc;

pub type Matrix = [[f64; 3]; 3];

/// The colours that raw photos are developed to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Space {
    /// what every screen and program understands
    #[default]
    Srgb,
    /// the screens of phones and good monitors
    DisplayP3,
    /// all colours that a camera can see, needs 16 bit and a program that knows profiles
    ProPhoto,
}

impl Space {
    fn profile(self) -> ColorProfile {
        let mut profile = match self {
            Space::Srgb => ColorProfile::new_srgb(),
            Space::DisplayP3 => ColorProfile::new_display_p3(),
            Space::ProPhoto => ColorProfile::new_pro_photo_rgb(),
        };
        // the matrix and the curve say everything, and this short form of them is not needed
        profile.cicp = None;
        profile
    }

    pub fn icc(self) -> Option<Vec<u8>> {
        self.profile().encode().ok()
    }

    /// From XYZ with D50 as white to the linear colours.
    pub fn from_xyz(self) -> Matrix {
        invert(&self.profile().colorant_matrix().v).expect("the colours of a space are independent")
    }

    /// From a linear number to the stored one.
    pub fn curve(self, v: f32) -> f32 {
        match self {
            Space::ProPhoto => v.powf(1.0 / 1.8),
            _ if v <= 0.003_130_8 => v * 12.92,
            _ => 1.055 * v.powf(1.0 / 2.4) - 0.055,
        }
    }
}

pub fn times(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

pub fn apply(m: &Matrix, v: [f64; 3]) -> [f64; 3] {
    m.map(|row| row.iter().zip(v).map(|(a, b)| a * b).sum())
}

pub fn invert(m: &Matrix) -> Option<Matrix> {
    let minor = |i: usize, j: usize| {
        let (a, b, c, d) = ((i + 1) % 3, (i + 2) % 3, (j + 1) % 3, (j + 2) % 3);
        m[a][c] * m[b][d] - m[a][d] * m[b][c]
    };
    let det: f64 = (0..3).map(|j| m[0][j] * minor(0, j)).sum();
    (det.abs() > 1e-12).then(|| std::array::from_fn(|i| std::array::from_fn(|j| minor(j, i) / det)))
}

/// The profile of a picture, sRGB if it has none that can be used.
fn read(profile: Option<&[u8]>) -> ColorProfile {
    let known = profile.and_then(|p| ColorProfile::new_from_slice(p).ok());
    known.filter(|p| p.color_space == moxcms::DataColorSpace::Rgb).unwrap_or_else(ColorProfile::new_srgb)
}

fn options() -> TransformOptions {
    TransformOptions { prefer_fixed_point: false, ..TransformOptions::default() }
}

/// Makes the colours of a picture right for the screen.
#[derive(Clone)]
pub struct Screen(Option<Arc<dyn TransformExecutor<u16> + Send + Sync>>);

impl Screen {
    pub fn new(profile: Option<&[u8]>) -> Self {
        let from = read(profile);
        let to = ColorProfile::new_srgb();
        let same = |a: [[f64; 3]; 3], b: [[f64; 3]; 3]| a.iter().flatten().zip(b.iter().flatten()).all(|(a, b)| (a - b).abs() < 2e-3);
        // nothing to do for sRGB itself
        if profile.is_none() || (from.is_matrix_shaper() && same(from.colorant_matrix().v, to.colorant_matrix().v) && is_srgb(&from)) {
            return Screen(None);
        }
        Screen(from.create_transform_16bit(Layout::Rgb, &to, Layout::Rgb, options()).ok())
    }

    /// Whether the colours are shown as they are stored.
    pub fn plain(&self) -> bool {
        self.0.is_none()
    }

    /// A row of pixels for the screen.
    pub fn row(&self, row: &[u16]) -> Vec<u8> {
        let byte = |v: &u16| ((u32::from(*v) + 128) / 257) as u8;
        let mut out = vec![0u16; row.len()];
        match &self.0 {
            Some(change) if change.transform(row, &mut out).is_ok() => out.iter().map(byte).collect(),
            _ => row.iter().map(byte).collect(),
        }
    }

    pub fn bytes(&self, pixels: &Mat<u16>) -> Mat<u8> {
        let mut out = Mat::new(pixels.w, pixels.h, 3);
        out.par_rows().for_each(|(y, out)| out.copy_from_slice(&self.row(pixels.row(y))));
        out
    }
}

/// Whether the curve is the one of sRGB. The profiles of many programs have it as a table.
fn is_srgb(profile: &ColorProfile) -> bool {
    let Some(curve) = &profile.red_trc else { return false };
    let value = |v: f32| -> Option<f32> {
        Some(match curve {
            ToneReprCurve::Lut(table) if table.is_empty() => v,
            ToneReprCurve::Lut(table) if table.len() == 1 => v.powf(f32::from(table[0]) / 256.0),
            ToneReprCurve::Lut(table) => f32::from(table[(v * (table.len() - 1) as f32).round() as usize]) / 65535.0,
            ToneReprCurve::Parametric(p) => match p[..] {
                [g] => v.powf(g),
                [g, a, b, c, d, ..] => if v >= d { (a * v + b).powf(g) } else { c * v },
                _ => return None,
            },
        })
    };
    [0.02f32, 0.2, 0.5, 0.8].iter().all(|v| {
        let right = if *v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
        value(*v).is_some_and(|v| (v - right).abs() < 0.003)
    })
}

/// Changes the colours of a picture with a matrix for XYZ (white D50), for linear light.
pub fn change(pixels: &mut Mat<u16>, profile: Option<&[u8]>, matrix: &Matrix) -> bool {
    let Some(light) = Light::new(profile) else { return false };
    let xyz = light.to_xyz();
    let Some(back) = invert(&xyz) else { return false };
    let m = times(&back, &times(matrix, &xyz)).map(|row| row.map(|v| v as f32));
    pixels.par_rows().for_each(|(_, row)| {
        let mut linear = light.linear(row);
        for p in linear.chunks_exact_mut(3) {
            let v = [p[0], p[1], p[2]];
            for (o, m) in p.iter_mut().zip(&m) {
                *o = (m[0] * v[0] + m[1] * v[1] + m[2] * v[2]).clamp(0.0, 1.0);
            }
        }
        light.stored(&linear, row);
    });
    true
}

type Floats = Arc<dyn TransformExecutor<f32> + Send + Sync>;

/// Goes from the stored numbers of a picture to linear light and back.
pub struct Light {
    there: Floats,
    back: Floats,
    linear: ColorProfile,
}

impl Light {
    pub fn new(profile: Option<&[u8]>) -> Option<Self> {
        let own = read(profile);
        let mut linear = ColorProfile::new_pro_photo_rgb();
        let line = curve_from_gamma(1.0);
        (linear.red_trc, linear.green_trc, linear.blue_trc) = (Some(line.clone()), Some(line.clone()), Some(line));
        Some(Light {
            there: own.create_transform_f32(Layout::Rgb, &linear, Layout::Rgb, options()).ok()?,
            back: linear.create_transform_f32(Layout::Rgb, &own, Layout::Rgb, options()).ok()?,
            linear,
        })
    }

    pub fn to_xyz(&self) -> Matrix {
        self.linear.colorant_matrix().v
    }

    pub fn linear(&self, row: &[u16]) -> Vec<f32> {
        let numbers: Vec<f32> = row.iter().map(|v| f32::from(*v) * (1.0 / 65535.0)).collect();
        let mut out = vec![0.0; row.len()];
        let _ = self.there.transform(&numbers, &mut out);
        out
    }

    fn stored(&self, linear: &[f32], row: &mut [u16]) {
        let mut out = vec![0.0; row.len()];
        let _ = self.back.transform(linear, &mut out);
        row.iter_mut().zip(out).for_each(|(o, v)| *o = (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16);
    }

    /// The mean colour of some pixels in XYZ.
    pub fn mean(&self, pixels: &Rgb) -> [f64; 3] {
        let words: Vec<u16> = pixels.data.iter().map(|v| (v * 65535.0 + 0.5) as u16).collect();
        let linear = self.linear(&words);
        let n = (linear.len() / 3).max(1) as f64;
        let mean = std::array::from_fn(|k| linear.iter().skip(k).step_by(3).map(|v| f64::from(*v)).sum::<f64>() / n);
        apply(&self.to_xyz(), mean)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colours_survive_the_way_through_every_space() {
        // linear sRGB colours, stored in each space, look the same on the screen
        let srgb = Space::Srgb;
        let to_xyz = invert(&srgb.from_xyz()).unwrap();
        for space in [Space::Srgb, Space::DisplayP3, Space::ProPhoto] {
            let icc = space.icc().unwrap();
            let screen = Screen::new(Some(&icc));
            assert_eq!(screen.plain(), space == Space::Srgb, "{space:?}");
            for colour in [[1.0, 1.0, 1.0], [0.2, 0.2, 0.2], [0.8, 0.1, 0.05], [0.02, 0.3, 0.6]] {
                let own = apply(&space.from_xyz(), apply(&to_xyz, colour));
                let stored = own.map(|v| (space.curve(v.clamp(0.0, 1.0) as f32) * 65535.0 + 0.5) as u16);
                let seen = screen.row(&stored);
                let right = colour.map(|v| (srgb.curve(v as f32) * 255.0 + 0.5) as u8);
                assert!(seen.iter().zip(right).all(|(a, b)| a.abs_diff(b) <= 1), "{space:?} {colour:?}: {seen:?} {right:?}");
            }
        }
    }

    #[test]
    fn a_matrix_changes_light_and_not_numbers() {
        for space in [Space::Srgb, Space::DisplayP3, Space::ProPhoto] {
            let icc = space.icc();
            let numbers = [0.1f32, 0.25, 0.4, 0.4, 0.4, 0.4];
            let stored = |factor: f32| numbers.map(|v| (space.curve(v * factor) * 65535.0 + 0.5) as u16).to_vec();
            let one = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            for (matrix, factor) in [(one, 1.0), (one.map(|r| r.map(|v| v * 1.5)), 1.5f32)] {
                let mut pixels = Mat::from_vec(2, 1, 3, stored(1.0));
                assert!(change(&mut pixels, icc.as_deref(), &matrix));
                for (a, b) in pixels.data.iter().zip(stored(factor)) {
                    assert!(a.abs_diff(b) < 40, "{space:?} {factor}: {:?} {:?}", pixels.data, stored(factor));
                }
            }
        }
    }

    #[test]
    fn a_broken_profile_is_ignored() {
        assert!(Screen::new(Some(b"not a profile")).plain());
        assert_eq!(Screen::new(None).row(&[0, 32896, 65535]), [0, 128, 255]);
    }
}

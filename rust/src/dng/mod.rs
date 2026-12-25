//! Reads the raw photos of phones and cameras in the DNG format, up to version 1.7.
//!
//! The picture is developed plainly: the corrections that the camera wrote into the file, its white
//! balance and its colours. There is no tone curve, no noise reduction and no sharpening, so that the
//! frames of a series stay comparable and nothing is lost before they are stacked.

mod colour;
mod demosaic;
mod ljpeg;
mod opcode;

use crate::cv::{Mat, Plane, Rgb};
use crate::exif::Exif;
use crate::picture::Picture;
use crate::profile::Space;
use opcode::Opcode;
use demosaic::Pattern;
use crate::tiff::{Directory, Tiff};
use rayon::prelude::*;

#[derive(Debug, PartialEq)]
pub enum Refusal {
    Broken(&'static str),
    /// A valid file of a kind that is not known here.
    Unknown(String),
}

use Refusal::{Broken, Unknown};

/// Whether this is a DNG file. Its start looks like any other TIFF file.
pub fn is_dng(data: &[u8]) -> bool {
    Tiff::new(data).is_some_and(|t| t.directories().first().is_some_and(|d| t.number(d, 50706).is_some()))
}

/// The numbers of the sensor, or of a picture that already has three colours.
struct Raw {
    data: Mat<u16>,
    /// the colours of the first pixels of the active area, `None` for three colours
    pattern: Option<Pattern>,
}

/// Develops the photo to the colours of `space`.
pub fn read(data: &[u8], space: Space) -> Result<Picture, Refusal> {
    let tiff = Tiff::new(data).ok_or(Broken("not a DNG file"))?;
    let directories = tiff.directories();
    let first = directories.first().ok_or(Broken("the file has no content"))?;
    let kind = |d: &Directory| tiff.number(d, 262).unwrap_or(0.0) as u32;
    let area = |d: &Directory| tiff.number(d, 256).unwrap_or(0.0) * tiff.number(d, 257).unwrap_or(0.0);
    // the others are previews
    let main = directories
        .iter()
        .filter(|d| matches!(kind(d), 32803 | 34892) && tiff.number(d, 254).unwrap_or(0.0) as u32 & 1 == 0)
        .max_by(|a, b| area(a).total_cmp(&area(b)))
        .ok_or(Broken("there is no raw picture in the file"))?;

    let mut raw = Raw { data: samples(&tiff, main)?, pattern: None };
    if kind(main) == 32803 {
        raw.pattern = Some(read_pattern(&tiff, main)?);
        if raw.data.c != 1 {
            return Err(Unknown("mosaic with several channels".into()));
        }
    } else if raw.data.c != 3 {
        return Err(Unknown(format!("{} colours", raw.data.c)));
    }
    if tiff.numbers(first, 50728).len() > 3 {
        return Err(Unknown("sensor with four colours".into()));
    }
    for correction in opcode::read(tiff.bytes(main, 51008)) {
        repair(&mut raw, &correction);
    }

    let whole = raw.data.size();
    let area: Vec<usize> = tiff.numbers(main, 50829).iter().map(|v| *v as usize).collect();
    let [top, left, bottom, right] = match area[..] {
        [t, l, b, r] if t < b && l < r && b <= whole.1 && r <= whole.0 => [t, l, b, r],
        _ => [0, 0, whole.1, whole.0],
    };
    let size = (right - left, bottom - top);
    if size.0 < 16 || size.1 < 16 {
        return Err(Broken("the picture is too small"));
    }
    let levels = Levels::read(&tiff, main, &raw, size);
    let before = opcode::read(tiff.bytes(main, 51009));
    let after = opcode::read(tiff.bytes(main, 51022));
    let (balance, matrix) = colour::conversion(&tiff, first, space);

    // one row of the active area, corrected and with the right white
    let row = |y: usize| {
        let c = raw.data.c;
        let mut row = levels.apply(&raw.data.row(top + y)[left * c..right * c], y);
        for correction in &before {
            brighten(correction, &mut row, y, size, c);
        }
        for (x, v) in row.chunks_exact_mut(c).enumerate() {
            for (k, v) in v.iter_mut().enumerate() {
                *v *= balance[raw.pattern.as_ref().map_or(k, |p| p.at(x, y))];
            }
        }
        row
    };
    // Bands need little memory. The numbers are stored as roots: this keeps the dark tones exact.
    let margin = raw.pattern.as_ref().map_or(0, demosaic::margin);
    let rows_at_once = 64.max(margin * 5);
    let root = |v: f32| (v.clamp(0.0, 1.0).sqrt() * 65535.0 + 0.5) as u16;
    let mut picture: Mat<u16> = Mat::new(size.0, size.1, 3);
    picture.data.par_chunks_mut(size.0 * 3 * rows_at_once).enumerate().for_each(|(i, out)| {
        let y = i * rows_at_once;
        let rows = out.len() / (size.0 * 3);
        let (from, to) = (y.saturating_sub(margin), (y + rows + margin).min(size.1));
        let mut band = Vec::with_capacity((to - from) * size.0 * raw.data.c);
        (from..to).for_each(|y| band.extend(row(y)));
        let mut band: Rgb = match &raw.pattern {
            Some(pattern) => demosaic::demosaic(&Plane::from_vec(size.0, to - from, 1, band), pattern, from),
            None => Mat::from_vec(size.0, to - from, 3, band),
        };
        let n = size.0 * 3;
        for (j, out) in out.chunks_exact_mut(n).enumerate() {
            let row = &mut band.data[(y - from + j) * n..][..n];
            for correction in &after {
                brighten(correction, row, y + j, size, 3);
            }
            out.iter_mut().zip(row).for_each(|(o, v)| *o = root(*v));
        }
    });
    drop(raw);
    for correction in &after {
        if let Opcode::Straighten(s) = correction
            && s.matters(size)
        {
            picture = s.apply(&picture);
        }
    }

    // the part that the camera shows
    let part = |tag: u16| tiff.numbers(main, tag).iter().map(|v| v.round().max(0.0) as usize).collect::<Vec<_>>();
    if let (&[x, y], &[w, h]) = (&part(50719)[..], &part(50720)[..])
        && w >= 16
        && h >= 16
        && x + w <= size.0
        && y + h <= size.1
        && (w, h) != size
    {
        picture = picture.crop(x, y, w, h);
    }
    let exposure = tiff.number(first, 50730).unwrap_or(0.0).clamp(-6.0, 6.0).exp2() as f32;
    develop(&mut picture, &matrix, exposure, space);
    let bits = 16;
    let orientation = tiff.number(first, 274).unwrap_or(1.0) as u8;
    Ok(Picture { pixels: turn(picture, orientation), profile: space.icc(), bits, exif: Exif::read(data) })
}

/// The colours of the pixels that repeat all over the sensor.
fn read_pattern(tiff: &Tiff, main: &Directory) -> Result<Pattern, Refusal> {
    let repeat = tiff.numbers(main, 33421);
    let colours: Vec<usize> = tiff.numbers(main, 33422).iter().map(|v| *v as usize).collect();
    let name = || repeat.iter().map(f64::to_string).collect::<Vec<_>>().join(" × ");
    let [h, w] = repeat[..] else { return Err(Unknown("sensor pattern".into())) };
    if !(2.0..=12.0).contains(&w) || !(2.0..=12.0).contains(&h) || tiff.number(main, 50711).unwrap_or(1.0) != 1.0 {
        return Err(Unknown(format!("sensor pattern {}", name())));
    }
    let pattern = Pattern { w: w as usize, h: h as usize, colours };
    if !pattern.usable() {
        return Err(Unknown("sensor with other colours than red, green and blue".into()));
    }
    Ok(pattern)
}

/// Reads the numbers of all tiles or strips.
fn samples(tiff: &Tiff, main: &Directory) -> Result<Mat<u16>, Refusal> {
    let whole = |tag: u16, other: usize| tiff.number(main, tag).map_or(other, |v| v as usize);
    let (w, h, c) = (whole(256, 0), whole(257, 0), whole(277, 1));
    let (bits, compression) = (whole(258, 1), whole(259, 1));
    if w == 0 || h == 0 || c == 0 || c > 4 || w.saturating_mul(h) > 1 << 30 {
        return Err(Broken("the size of the picture is not possible"));
    }
    if whole(339, 1) != 1 {
        return Err(Unknown("floating point numbers".into()));
    }
    if whole(284, 1) != 1 && c > 1 {
        return Err(Unknown("separate colour planes".into()));
    }
    if !(8..=16).contains(&bits) {
        return Err(Unknown(format!("{bits} bit")));
    }
    let tiles = tiff.number(main, 322).is_some();
    let (tw, th) = if tiles { (whole(322, w), whole(323, h)) } else { (w, whole(278, h).min(h)) };
    let (offsets, counts) = if tiles { (324, 325) } else { (273, 279) };
    let (offsets, counts) = (tiff.numbers(main, offsets), tiff.numbers(main, counts));
    let across = w.div_ceil(tw.max(1));
    if tw == 0 || th == 0 || offsets.len() < across * h.div_ceil(th) || counts.len() < offsets.len() {
        return Err(Broken("parts of the picture are missing"));
    }
    if tw.saturating_mul(th) > 1 << 30 {
        return Err(Broken("the size of the picture is not possible"));
    }

    let mut out = Mat::new(w, h, c);
    out.data.par_chunks_mut(w * c * th).enumerate().try_for_each(|(j, band)| {
        // all tiles next to each other, then their rows can be written
        let rows = band.len() / (w * c);
        let parts = (0..across)
            .into_par_iter()
            .map(|i| {
                let k = j * across + i;
                let data = tiff.part(offsets[k] as usize, counts[k] as usize).ok_or(Broken("the file is cut off"))?;
                // strips can end early
                let height = if tiles { th } else { rows };
                unpack(data, compression, bits, (tw, height, c), whole(317, 1), tiff.little())
            })
            .collect::<Result<Vec<_>, _>>()?;
        for (i, part) in parts.iter().enumerate() {
            let n = tw.min(w - i * tw) * c;
            for y in 0..rows {
                band[y * w * c + i * tw * c..][..n].copy_from_slice(&part[y * tw * c..][..n]);
            }
        }
        Ok(())
    })?;
    Ok(interleaved(out, whole(50975, 1), whole(52547, 1)))
}

/// The numbers of one tile or strip, row by row.
fn unpack(
    data: &[u8],
    compression: usize,
    bits: usize,
    (w, h, c): (usize, usize, usize),
    predictor: usize,
    little: bool,
) -> Result<Vec<u16>, Refusal> {
    let n = w * h * c;
    let numbers = match compression {
        1 => plain(data, bits, w * c, n, little),
        7 => ljpeg::decode(data).ok_or(Broken("a part cannot be decoded (lossless JPEG)"))?,
        8 | 32946 => {
            use std::io::Read;
            let mut bytes = vec![];
            let most = (n * bits).div_ceil(8) + h;
            flate2::read::ZlibDecoder::new(data)
                .take(most as u64)
                .read_to_end(&mut bytes)
                .map_err(|_| Broken("a part cannot be decoded (Deflate)"))?;
            let mut numbers = plain(&bytes, bits, w * c, n, little);
            match predictor {
                1 => {}
                2 => {
                    for row in numbers.chunks_exact_mut(w * c) {
                        for i in c..row.len() {
                            row[i] = row[i].wrapping_add(row[i - c]);
                        }
                    }
                    if bits < 16 {
                        numbers.iter_mut().for_each(|v| *v &= (1 << bits) - 1);
                    }
                }
                other => return Err(Unknown(format!("predictor {other}"))),
            }
            numbers
        }
        34892 => {
            let image = image::load_from_memory_with_format(data, image::ImageFormat::Jpeg)
                .map_err(|_| Broken("a part cannot be decoded (JPEG)"))?;
            let bytes = if c == 1 { image.into_luma8().into_raw() } else { image.into_rgb8().into_raw() };
            bytes.into_iter().map(u16::from).collect()
        }
        52546 => jpeg_xl(data, bits, c).ok_or(Broken("a part cannot be decoded (JPEG XL)"))?,
        other => return Err(Unknown(format!("compression {other}"))),
    };
    if numbers.len() < n { Err(Broken("a part of the picture is too short")) } else { Ok(numbers) }
}

/// Numbers that are not compressed. Those with 8 and 16 bits are whole bytes, all others are packed
/// from the highest bit on, and every row starts with a new byte.
fn plain(data: &[u8], bits: usize, row: usize, n: usize, little: bool) -> Vec<u16> {
    match bits {
        8 => data.iter().take(n).map(|v| u16::from(*v)).collect(),
        16 => {
            let join = if little { u16::from_le_bytes } else { u16::from_be_bytes };
            data.chunks_exact(2).take(n).map(|b| join([b[0], b[1]])).collect()
        }
        _ => {
            let mut out = Vec::with_capacity(n);
            for bytes in data.chunks_exact((row * bits).div_ceil(8)).take(n / row) {
                let (mut store, mut count, mut bytes) = (0u32, 0, bytes.iter());
                for _ in 0..row {
                    while count < bits {
                        store = store << 8 | u32::from(*bytes.next().unwrap_or(&0));
                        count += 8;
                    }
                    count -= bits;
                    out.push((store >> count) as u16 & ((1 << bits) - 1));
                }
            }
            out
        }
    }
}

fn jpeg_xl(data: &[u8], bits: usize, c: usize) -> Option<Vec<u16>> {
    let image = jxl_oxide::JxlImage::builder().read(data).ok()?;
    let frame = image.render_frame(0).ok()?.image_all_channels();
    let most = ((1u32 << bits) - 1) as f32;
    let numbers = frame.buf().chunks_exact(frame.channels()).flat_map(|p| p.iter().take(c));
    (frame.channels() >= c).then(|| numbers.map(|v| (v.clamp(0.0, 1.0) * most + 0.5) as u16).collect())
}

/// Some files store the pixels of the same colour together, which compresses better.
fn interleaved(src: Mat<u16>, rows: usize, columns: usize) -> Mat<u16> {
    if rows <= 1 && columns <= 1 {
        return src;
    }
    // for every stored line the place where it belongs
    let places = |n: usize, factor: usize| -> Vec<usize> {
        (0..factor.max(1)).flat_map(|k| (k..n).step_by(factor.max(1))).collect()
    };
    let (xs, ys) = (places(src.w, columns), places(src.h, rows));
    let mut out = Mat::new(src.w, src.h, src.c);
    let n = src.w * src.c;
    for (from, y) in ys.iter().enumerate() {
        let out = &mut out.data[y * n..][..n];
        for (p, x) in src.row(from).chunks_exact(src.c).zip(&xs) {
            out[x * src.c..][..src.c].copy_from_slice(p);
        }
    }
    out
}

/// What is black and what is white for the sensor.
struct Levels {
    /// what the stored numbers mean, if they are not the measured ones
    table: Vec<u16>,
    repeat: (usize, usize),
    black: Vec<f32>,
    rows: Vec<f32>,
    columns: Vec<f32>,
    scale: Vec<f32>,
    channels: usize,
}

impl Levels {
    fn read(tiff: &Tiff, main: &Directory, raw: &Raw, size: (usize, usize)) -> Self {
        let c = raw.data.c;
        let numbers = |tag: u16| -> Vec<f32> { tiff.numbers(main, tag).iter().map(|v| *v as f32).collect() };
        let table: Vec<u16> = tiff.numbers(main, 50712).iter().map(|v| *v as u16).collect();
        let bits = tiff.number(main, 258).unwrap_or(16.0) as u32;
        let repeat = match tiff.numbers(main, 50713)[..] {
            [rows, columns] if rows >= 1.0 && columns >= 1.0 => (rows as usize, columns as usize),
            _ => (1, 1),
        };
        let n = repeat.0.saturating_mul(repeat.1).saturating_mul(c);
        let mut black = numbers(50714);
        if black.len() != n {
            let same = black.first().copied().unwrap_or(0.0);
            black = vec![same; c];
        }
        let repeat = if black.len() == n { repeat } else { (1, 1) };
        let (mut rows, mut columns) = (numbers(50716), numbers(50715));
        rows.resize(size.1, 0.0);
        columns.resize(size.0, 0.0);
        let mut white = numbers(50717);
        if white.is_empty() {
            white.push(((1u32 << bits.min(16)) - 1) as f32);
        }
        let mean = |values: &[f32]| values.iter().sum::<f32>() / values.len().max(1) as f32;
        let lines = mean(&rows) + mean(&columns);
        let scale = (0..c)
            .map(|k| {
                let own: Vec<f32> = black.iter().skip(k).step_by(c).copied().collect();
                let most = own.iter().copied().fold(0.0, f32::max) + lines;
                1.0 / (white.get(k).unwrap_or(&white[0]) - most).max(1.0)
            })
            .collect();
        Levels { table, repeat, black, rows, columns, scale, channels: c }
    }

    fn apply(&self, row: &[u16], y: usize) -> Vec<f32> {
        let c = self.channels;
        let black = &self.black[(y % self.repeat.0) * self.repeat.1 * c..][..self.repeat.1 * c];
        let mut out = Vec::with_capacity(row.len());
        for (x, p) in row.chunks_exact(c).enumerate() {
            let line = self.rows[y] + self.columns[x];
            for (k, v) in p.iter().enumerate() {
                let v = match self.table.last() {
                    Some(last) => *self.table.get(usize::from(*v)).unwrap_or(last),
                    None => *v,
                };
                out.push((f32::from(v) - black[(x % self.repeat.1) * c + k] - line) * self.scale[k]);
            }
        }
        out
    }
}

/// The corrections that only change the brightness.
fn brighten(correction: &Opcode, row: &mut [f32], y: usize, size: (usize, usize), channels: usize) {
    match correction {
        Opcode::Gain(map) => map.apply(row, y, size, channels),
        Opcode::Vignette(lens) => {
            for (x, p) in row.chunks_exact_mut(channels).enumerate() {
                let gain = lens.gain(x, y, size);
                p.iter_mut().for_each(|v| *v *= gain);
            }
        }
        _ => {}
    }
}

/// Fills broken pixels from the good ones of the same colour around them.
fn repair(raw: &mut Raw, correction: &Opcode) {
    let (w, h) = raw.data.size();
    let Some(pattern) = &raw.pattern else { return };
    // so far away the same colour comes again
    let step = pattern.w.max(pattern.h) as isize;
    let mut broken: Vec<usize> = match correction {
        Opcode::BadValue(value) => (0..w * h).filter(|i| raw.data.data[*i] == *value).collect(),
        Opcode::BadPlaces(places) => places
            .iter()
            .flat_map(|[t, l, b, r]| (*t..(*b).min(h)).flat_map(move |y| (*l..(*r).min(w)).map(move |x| y * w + x)))
            .collect(),
        _ => return,
    };
    broken.sort_unstable();
    let fixed: Vec<(usize, u16)> = broken
        .iter()
        .filter_map(|i| {
            let (x, y) = ((i % w) as isize, (i / w) as isize);
            let good = |dx: isize, dy: isize| {
                let (x, y) = (x + dx, y + dy);
                let inside = x >= 0 && y >= 0 && x < w as isize && y < h as isize;
                let i = inside.then(|| y as usize * w + x as usize)?;
                broken.binary_search(&i).is_err().then(|| i32::from(raw.data.data[i]))
            };
            // along the line that changes least
            let pairs = [(step, 0), (0, step), (step, step), (step, -step)];
            let best = pairs
                .iter()
                .filter_map(|(dx, dy)| Some((good(*dx, *dy)?, good(-dx, -dy)?)))
                .min_by_key(|(a, b)| (a - b).abs())
                .map(|(a, b)| (a + b) / 2);
            let any = || pairs.iter().find_map(|(dx, dy)| good(*dx, *dy).or_else(|| good(-dx, -dy)));
            best.or_else(any).map(|v| (*i, v as u16))
        })
        .collect();
    for (i, v) in fixed {
        raw.data.data[i] = v;
    }
}

/// From the roots of the sensor colours to the stored numbers.
fn develop(picture: &mut Mat<u16>, matrix: &[[f32; 3]; 3], exposure: f32, space: Space) {
    // the curve is looked up by the root because that is nearly straight
    let curve: Vec<f32> = (0..=4097)
        .map(|i| 65535.0 * space.curve((i as f32 / 4096.0).powi(2)))
        .collect();
    picture.par_rows().for_each(|(_, row)| {
        for p in row.chunks_exact_mut(3) {
            let v = [0, 1, 2].map(|k| (f32::from(p[k]) * (1.0 / 65535.0)).powi(2));
            // many phones expose for the lights and ask for brighter tones: this must not cut them off
            let most = v[0].max(v[1]).max(v[2]);
            let gain = if exposure > 1.0 { exposure / (1.0 + most * (exposure - 1.0)) } else { exposure };
            for (o, m) in p.iter_mut().zip(matrix) {
                let v = (m[0] * v[0] + m[1] * v[1] + m[2] * v[2]) * gain;
                let at = v.clamp(0.0, 1.0).sqrt() * 4096.0;
                let i = at as usize;
                *o = (curve[i] + (curve[i + 1] - curve[i]) * (at - i as f32) + 0.5) as u16;
            }
        }
    });
}

/// Turns the picture upright, `orientation` as in EXIF.
fn turn(src: Mat<u16>, orientation: u8) -> Mat<u16> {
    let (w, h) = src.size();
    let from = |x: usize, y: usize| match orientation {
        2 => (w - 1 - x, y),
        3 => (w - 1 - x, h - 1 - y),
        4 => (x, h - 1 - y),
        5 => (y, x),
        6 => (y, h - 1 - x),
        7 => (w - 1 - y, h - 1 - x),
        _ => (w - 1 - y, x),
    };
    if !(2..=8).contains(&orientation) {
        return src;
    }
    let mut out = if orientation >= 5 { Mat::new(h, w, 3) } else { Mat::new(w, h, 3) };
    out.par_rows().for_each(|(y, out)| {
        for (x, o) in out.chunks_exact_mut(3).enumerate() {
            let (x, y) = from(x, y);
            o.copy_from_slice(&src.data[(y * w + x) * 3..][..3]);
        }
    });
    out
}

#[cfg(test)]
pub mod tests;

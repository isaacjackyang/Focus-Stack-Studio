//! Pictures as they are stored: 16 bit per colour, with their colour profile.

use crate::cv::{Mat, Rgb};
use crate::dng;
use crate::exif::{Exif, tiff_directory};
use crate::problem::Problem;
use crate::profile::Space;
use image::codecs::jpeg::{JpegEncoder, PixelDensity};
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{DynamicImage, ExtendedColorType, ImageDecoder, ImageEncoder, ImageReader};
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// The file types that can be read.
const PLAIN: [&str; 7] = ["tif", "tiff", "png", "jpg", "jpeg", "bmp", "webp"];

/// The endings of all files that can be read.
pub fn readable() -> Vec<&'static str> {
    let mut all = PLAIN.to_vec();
    all.push("dng");
    #[cfg(feature = "brands")]
    all.extend(crate::brands::ENDINGS);
    all
}

fn ending(path: &Path) -> String {
    path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default()
}

#[derive(Clone, Debug, PartialEq)]
pub struct Picture {
    /// red, green, blue
    pub pixels: Mat<u16>,
    /// how the numbers become colours, sRGB if there is none
    pub profile: Option<Vec<u8>>,
    /// how many bits the file had for each colour
    pub bits: u8,
    /// what the camera wrote about the photo
    pub exif: Option<Exif>,
}

impl Picture {
    pub fn from_bytes(w: usize, h: usize, rgb: &[u8]) -> Self {
        let data = rgb.iter().map(|v| u16::from(*v) * 257).collect();
        Picture { pixels: Mat::from_vec(w, h, 3, data), profile: None, bits: 8, exif: None }
    }

    /// Rounds numbers from 0 to 1.
    pub fn from_numbers(rgb: &Rgb, profile: Option<Vec<u8>>) -> Self {
        Picture { pixels: rgb.map(|v| (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16), profile, bits: 16, exif: None }
    }

    pub fn numbers(&self) -> Rgb {
        self.pixels.map(|v| f32::from(v) * (1.0 / 65535.0))
    }

    pub fn size(&self) -> (usize, usize) {
        self.pixels.size()
    }

    /// The bytes for the screen and for files with 8 bit.
    pub fn bytes(&self) -> Mat<u8> {
        self.pixels.map(|v| ((u32::from(v) + 128) / 257) as u8)
    }

    pub fn read(path: &Path) -> Result<Self, Problem> {
        Self::read_as(path, Space::Srgb)
    }

    /// Reads a file and turns it upright as its metadata says. Raw photos are developed to the
    /// colours of `space`, all others keep their own.
    pub fn read_as(path: &Path, space: Space) -> Result<Self, Problem> {
        let failed = |cause: String| Problem::Read { name: name_of(path), cause };
        // some programs name their DNG files .tif
        let ending = ending(path);
        let develop = |data: &[u8]| {
            dng::read(data, space).map_err(|refusal| match refusal {
                dng::Refusal::Broken(cause) => failed(cause.into()),
                dng::Refusal::Unknown(kind) => Problem::Raw { name: name_of(path), kind },
            })
        };
        #[cfg(feature = "brands")]
        if crate::brands::ENDINGS.contains(&ending.as_str()) {
            let data = crate::brands::to_dng(path).map_err(|kind| Problem::Raw { name: name_of(path), kind })?;
            return develop(&data);
        }
        if ["dng", "tif", "tiff"].contains(&ending.as_str()) {
            let data = std::fs::read(path).map_err(|e| failed(e.to_string()))?;
            if ending == "dng" || dng::is_dng(&data) {
                return develop(&data);
            }
        }
        let load = || -> image::ImageResult<Picture> {
            let mut reader = ImageReader::open(path)?.with_guessed_format()?;
            reader.no_limits();
            let mut decoder = reader.into_decoder()?;
            let profile = decoder.icc_profile().unwrap_or(None).filter(|p| !p.is_empty());
            let orientation = decoder.orientation()?;
            let mut exif = decoder.exif_metadata().unwrap_or(None).and_then(|e| Exif::read(&e));
            if exif.is_none() && ["tif", "tiff"].contains(&ending.as_str()) {
                // the data of a photo is spread over the whole file there
                exif = std::fs::read(path).ok().and_then(|data| Exif::read(&data));
            }
            let kind = decoder.color_type();
            let bits = if kind.bytes_per_pixel() / kind.channel_count() > 1 { 16 } else { 8 };
            let gray = !kind.has_color();
            let mut image = DynamicImage::from_decoder(decoder)?;
            image.apply_orientation(orientation);
            let (w, h) = (image.width() as usize, image.height() as usize);
            // the profile of a gray picture does not fit the colours that are written later
            let profile = profile.filter(|_| !gray);
            Ok(Picture { pixels: Mat::from_vec(w, h, 3, image.into_rgb16().into_raw()), profile, bits, exif })
        };
        load().map_err(|e| failed(e.to_string()))
    }

    /// The size of the picture in a file, if possible without reading all of it.
    pub fn size_of(path: &Path) -> Result<(usize, usize), Problem> {
        #[cfg(feature = "brands")]
        if crate::brands::ENDINGS.contains(&ending(path).as_str())
            && let Some(size) = crate::brands::size(path)
        {
            return Ok(size);
        }
        // the first picture in a TIFF file can be a preview
        let raw = |p: &Path| !["png", "jpg", "jpeg", "bmp", "webp"].contains(&ending(p).as_str());
        let known = || {
            let mut decoder = ImageReader::open(path).ok()?.with_guessed_format().ok()?.into_decoder().ok()?;
            let (w, h) = decoder.dimensions();
            let turned = matches!(decoder.orientation().ok()?.to_exif(), 5..=8);
            Some(if turned { (h as usize, w as usize) } else { (w as usize, h as usize) })
        };
        match (!raw(path)).then(known).flatten() {
            Some(size) => Ok(size),
            None => Self::read(path).map(|p| p.size()),
        }
    }

    /// Writes a file, its ending tells the type. TIFF and PNG get 16 bit, JPEG has only 8.
    pub fn write(&self, path: &Path) -> Result<(), Problem> {
        let ending = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
        let failed = |cause: String| Problem::Write { name: name_of(path), cause };
        // a file that could not be written completely must not replace a good one
        let mut part = path.as_os_str().to_owned();
        part.push(".part");
        let part = Path::new(&part);
        let save = || -> image::ImageResult<()> {
            let mut out = BufWriter::new(File::create(part)?);
            let (w, h) = (self.pixels.w as u32, self.pixels.h as u32);
            let block = || self.exif.as_ref().map(|e| e.block(w, h, self.profile.is_none()));
            let words = || -> Vec<u8> { self.pixels.data.iter().flat_map(|v| v.to_ne_bytes()).collect() };
            match ending.as_str() {
                "tif" | "tiff" => {
                    let (at, directory) = tiff_directory(w, h, self.profile.as_deref(), self.exif.as_ref())
                        .ok_or_else(|| std::io::Error::other("the picture is too large for a TIFF file"))?;
                    out.write_all(b"II*\0")?;
                    out.write_all(&at.to_le_bytes())?;
                    for y in 0..self.pixels.h {
                        let row: Vec<u8> = self.pixels.row(y).iter().flat_map(|v| v.to_le_bytes()).collect();
                        out.write_all(&row)?;
                    }
                    out.write_all(&directory)?;
                }
                "png" => {
                    let mut encoder = PngEncoder::new_with_quality(&mut out, CompressionType::Fast, FilterType::Adaptive);
                    self.add_profile(&mut encoder);
                    if let Some(block) = block() {
                        let _ = encoder.set_exif_metadata(block);
                    }
                    encoder.write_image(&words(), w, h, ExtendedColorType::Rgb16)?;
                }
                _ => {
                    let mut encoder = JpegEncoder::new_with_quality(&mut out, 97);
                    self.add_profile(&mut encoder);
                    if let Some(block) = block() {
                        let _ = encoder.set_exif_metadata(block);
                    }
                    if let Some(scale) = self.exif.as_ref().and_then(|e| e.scale).filter(|s| *s < 25000.0) {
                        encoder.set_pixel_density(PixelDensity::dpi((scale * 2.54).round() as u16));
                    }
                    encoder.write_image(&self.bytes().data, w, h, ExtendedColorType::Rgb8)?;
                }
            }
            out.flush()?;
            Ok(())
        };
        if !["tif", "tiff", "png", "jpg", "jpeg"].contains(&ending.as_str()) {
            return Err(Problem::Format(name_of(path)));
        }
        let result = save()
            .map_err(|e| e.to_string())
            .and_then(|()| std::fs::rename(part, path).map_err(|e| e.to_string()));
        if result.is_err() {
            let _ = std::fs::remove_file(part);
        }
        result.map_err(failed)
    }

    fn add_profile(&self, encoder: &mut impl ImageEncoder) {
        if let Some(profile) = &self.profile {
            // every type that is written here can hold one
            let _ = encoder.set_icc_profile(profile.clone());
        }
    }
}

/// Many phones save every raw photo a second time as JPEG. Only the raw one is kept then.
pub fn without_copies(files: &mut Vec<PathBuf>) {
    let raws: HashSet<PathBuf> = files.iter().filter(|p| is_raw(p)).map(|p| p.with_extension("")).collect();
    files.retain(|p| is_raw(p) || !raws.contains(&p.with_extension("")));
}

/// Whether the name says that this is a raw photo.
pub fn is_raw(path: &Path) -> bool {
    is_readable(path) && !PLAIN.contains(&ending(path).as_str())
}

/// Whether the name says that this is a photo.
pub fn is_readable(path: &Path) -> bool {
    readable().contains(&ending(path).as_str())
}

/// The photos in a folder in the order of their names.
pub fn photos_in(folder: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut found: Vec<PathBuf> =
        std::fs::read_dir(folder)?.flatten().map(|e| e.path()).filter(|p| is_readable(p) && p.is_file()).collect();
    sort(&mut found);
    without_copies(&mut found);
    Ok(found)
}

/// Sorts files as people do: 2 comes before 10.
pub fn sort(files: &mut [PathBuf]) {
    files.sort_by_cached_key(|p| natural(&p.to_string_lossy()));
}

fn natural(name: &str) -> Vec<(u64, String)> {
    let mut parts = vec![];
    let mut rest = name;
    while !rest.is_empty() {
        let text = rest.find(|c: char| c.is_ascii_digit()).unwrap_or(rest.len());
        let (word, after) = rest.split_at(text);
        let digits = after.find(|c: char| !c.is_ascii_digit()).unwrap_or(after.len());
        let (number, after) = after.split_at(digits);
        parts.push((0, word.to_lowercase()));
        parts.push((number.parse().unwrap_or(u64::MAX), String::new()));
        rest = after;
    }
    parts
}

pub fn name_of(path: &Path) -> String {
    path.file_name().unwrap_or(path.as_os_str()).to_string_lossy().into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_keep_16_bit_and_the_profile() {
        let dir = std::env::temp_dir().join(format!("focus-stack-picture-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let data = (0..70 * 40 * 3).map(|i| (i * 7919 % 65536) as u16).collect();
        let picture =
            Picture { pixels: Mat::from_vec(70, 40, 3, data), profile: Some(b"not a real profile".to_vec()), bits: 16, exif: None };
        for name in ["a.tif", "a.png"] {
            let path = dir.join(name);
            picture.write(&path).unwrap();
            assert_eq!(Picture::read(&path).unwrap(), picture, "{name}");
            let mut known = picture.clone();
            let mut exif = Exif::default();
            exif.stacked(7);
            exif.scale = Some(500.0);
            known.exif = Some(exif);
            known.write(&path).unwrap();
            assert_eq!(Picture::read(&path).unwrap().pixels, picture.pixels, "{name} with metadata");
        }
        let path = dir.join("a.jpg");
        picture.write(&path).unwrap();
        let read = Picture::read(&path).unwrap();
        assert_eq!((read.bits, read.size(), &read.profile), (8, (70, 40), &picture.profile));
        assert_eq!(picture.write(&dir.join("a.gif")), Err(Problem::Format("a.gif".into())));
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 3);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_raw_photo_replaces_its_copy() {
        let mut files: Vec<PathBuf> = ["a/1.dng", "a/1.jpg", "a/2.JPG", "b/1.jpg", "b/2.DNG"].map(PathBuf::from).to_vec();
        without_copies(&mut files);
        assert_eq!(files, ["a/1.dng", "a/2.JPG", "b/1.jpg", "b/2.DNG"].map(PathBuf::from));
    }

    #[test]
    fn numbers_in_names_are_sorted_by_their_size() {
        let mut names = ["IMG_10.tif", "img_2.tif", "IMG_1.tif", "a.tif"].map(PathBuf::from);
        sort(&mut names);
        assert_eq!(names, ["a.tif", "IMG_1.tif", "img_2.tif", "IMG_10.tif"].map(PathBuf::from));
    }

    #[test]
    fn numbers_and_bytes_are_exact() {
        let bytes: Vec<u8> = (0..=255).chain(0..=255).chain(0..=255).collect();
        let picture = Picture::from_bytes(256, 1, &bytes);
        assert_eq!(picture.bytes().data, bytes);
        assert_eq!(Picture::from_numbers(&picture.numbers(), None).pixels, picture.pixels);
    }
}

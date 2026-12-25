//! Raw photos in the formats of the camera makers. The library `rawler` knows these formats; it
//! hands them on as DNG, and `dng` develops them like all others.

use rawler::decoders::RawDecodeParams;
use rawler::dng::convert::{ConvertParams, convert_raw_source};
use rawler::dng::{CropMode, DngCompression};
use rawler::rawsource::RawSource;
use std::io::Cursor;
use std::path::Path;

/// The endings of the files, from Canon to Sony.
pub const ENDINGS: [&str; 21] = [
    "3fr", "arw", "cr2", "cr3", "crw", "dcr", "erf", "fff", "iiq", "kdc", "mef", "mos", "mrw", "nef", "nrw", "orf", "pef",
    "raf", "rw2", "rwl", "srw",
];

/// The same photo as DNG. The numbers of the sensor stay as they are.
pub fn to_dng(path: &Path) -> Result<Vec<u8>, String> {
    let source = RawSource::new(path).map_err(|e| e.to_string())?;
    let settings = ConvertParams::default()
        .with_embedded(false)
        .with_preview(false)
        .with_thumbnail(false)
        .with_compression(DngCompression::Uncompressed)
        .with_crop(CropMode::Best);
    let mut out = Cursor::new(vec![]);
    // damaged files can surprise the library
    let work = std::panic::AssertUnwindSafe(|| convert_raw_source(&source, &mut out, "", &settings));
    match std::panic::catch_unwind(work) {
        Ok(Ok(_)) => Ok(out.into_inner()),
        Ok(Err(e)) => Err(first_line(&e.to_string())),
        Err(_) => Err("the file is damaged".into()),
    }
}

/// The size of the picture, without developing it.
pub fn size(path: &Path) -> Option<(usize, usize)> {
    let source = RawSource::new(path).ok()?;
    let work = std::panic::AssertUnwindSafe(|| {
        let (decoder, first) = (rawler::get_decoder(&source).ok()?, RawDecodeParams::default());
        let image = decoder.raw_image(&source, &first, true).ok()?;
        let turned = decoder.raw_metadata(&source, &first).ok()?.exif.orientation.unwrap_or(1);
        let part = image.crop_area.or(image.active_area);
        let (w, h) = part.map_or((image.width, image.height), |r| (r.d.w, r.d.h));
        Some(if (5..=8).contains(&turned) { (h, w) } else { (w, h) })
    });
    std::panic::catch_unwind(work).ok().flatten()
}

fn first_line(text: &str) -> String {
    text.lines().next().unwrap_or_default().trim().to_string()
}

#[cfg(test)]
mod tests {
    use crate::dng::tests::File;
    use crate::picture::Picture;
    use crate::problem::Problem;

    /// A file as a Nikon D6 could write it, with gray fields and a red one.
    fn nef() -> Vec<u8> {
        let (w, h) = (160usize, 120usize);
        let numbers = (0..w * h).flat_map(|i| {
            let (x, y) = (i % w, i / w);
            // white is where the numbers times the white balance are equal
            let light = [0.1, 0.2, 0.4, 0.8][x / 40];
            let seen = [light / 2.0, light, light, light / 1.5][(y & 1) * 2 + (x & 1)];
            let seen = if y >= 60 && (x | y) & 1 != 0 { seen * 0.2 } else { seen };
            ((seen * 14512.0 + 1008.0) as u16).to_le_bytes()
        });
        let mut file = File::new(false, w as u32, h as u32, 32803, 14, 1, numbers.collect());
        file.tags.retain(|t| t.0 != 50706);
        file.put(271, 2, b"NIKON CORPORATION\0".to_vec());
        file.put(272, 2, b"NIKON D6\0".to_vec());
        file.short(274, &[6]);
        // the notes of the maker: a TIFF file of its own with the white balance and the black level
        let mut notes = b"Nikon\0\x02\x11\0\0II\x2a\0\x08\0\0\0\x02\0".to_vec();
        notes.extend([0x0c, 0, 5, 0, 4, 0, 0, 0, 38, 0, 0, 0]);
        notes.extend([0x3d, 0, 3, 0, 4, 0, 0, 0, 70, 0, 0, 0]);
        notes.extend([0; 4]);
        for v in [200u32, 100, 150, 100, 100, 100, 100, 100] {
            notes.extend(v.to_le_bytes());
        }
        for v in [1008u16; 4] {
            notes.extend(v.to_le_bytes());
        }
        file.put(37500, 7, notes);
        file.finish()
    }

    #[test]
    fn a_file_of_a_maker_is_developed() {
        let folder = std::env::temp_dir().join(format!("focus-stack-brands-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("photo.NEF");
        std::fs::write(&path, nef()).unwrap();
        let picture = Picture::read(&path).unwrap();
        // 8 pixels at every side are not shown, and the camera was held upright
        assert_eq!((picture.size(), Picture::size_of(&path).unwrap()), ((104, 144), (104, 144)));
        let at = |x: usize, y: usize| -> [i32; 3] {
            std::array::from_fn(|k| i32::from(picture.pixels.data[(y * 104 + x) * 3 + k]))
        };
        // turned by a quarter: the upper half of the sensor is on the right side
        for (y, light) in [(16, 0.1f32), (52, 0.2), (92, 0.4), (130, 0.8)] {
            let gray = at(80, y);
            let right = 65535.0 * crate::profile::Space::Srgb.curve(light);
            assert!(gray.iter().all(|v| (*v as f32 - right).abs() < 900.0), "{light}: {gray:?}, not {right}");
            let red = at(20, y);
            assert!(red[0] > red[1] * 3 / 2 && red[0] > red[2] * 3 / 2, "{red:?}");
        }
        assert_eq!(picture.exif.unwrap().text(272).as_deref(), Some("D6"));

        std::fs::write(&path, &nef()[..9000]).unwrap();
        assert!(matches!(Picture::read(&path), Err(Problem::Read { .. } | Problem::Raw { .. })));
        std::fs::write(&path, b"nothing").unwrap();
        assert!(Picture::read(&path).is_err());
        std::fs::remove_dir_all(&folder).unwrap();
    }
}

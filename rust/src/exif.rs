//! What a camera writes into its files about a photo: which camera and lens, when, how long, how
//! wide open. A stack keeps what was said about its reference photo.
//!
//! Left out are the place where the photo was taken, the numbers of the devices and everything that
//! is only true for the original file, such as its small preview.

use crate::tiff::{SIZES, Tiff};

#[derive(Clone, Debug, PartialEq)]
struct Entry {
    tag: u16,
    kind: u16,
    /// the lowest byte of every number first
    data: Vec<u8>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Exif {
    /// about the file
    main: Vec<Entry>,
    /// about taking the photo
    photo: Vec<Entry>,
    /// pixels for one centimetre of the subject
    pub scale: Option<f64>,
}

/// Maker, model, date, artist, copyright.
const MAIN: [u16; 5] = [271, 272, 306, 315, 33432];
/// Exposure time, aperture, sensitivity, dates, bias, metering, light, flash, focal length, lens.
const PHOTO: [u16; 34] = [
    33434, 33437, 34850, 34855, 34864, 34865, 34866, 36867, 36868, 36880, 36881, 36882, 37377, 37378, 37379, 37380, 37381,
    37383, 37384, 37385, 37386, 37520, 37521, 37522, 41495, 41986, 41987, 41988, 41989, 41990, 42034, 42035, 42036, 42080,
];
const PHOTO_POINTER: u16 = 34665;

impl Entry {
    fn text(tag: u16, text: &str) -> Self {
        Entry { tag, kind: 2, data: text.bytes().chain([0]).collect() }
    }

    fn short(tag: u16, v: u16) -> Self {
        Entry { tag, kind: 3, data: v.to_le_bytes().into() }
    }

    fn long(tag: u16, v: u32) -> Self {
        Entry { tag, kind: 4, data: v.to_le_bytes().into() }
    }

    fn fraction(tag: u16, v: f64) -> Self {
        let below = if v < 4000.0 { 1_000_000.0 } else { 1000.0 };
        let above = (v * below).round().clamp(0.0, f64::from(u32::MAX)) as u32;
        Entry { tag, kind: 5, data: [above.to_le_bytes(), (below as u32).to_le_bytes()].concat() }
    }

    fn count(&self) -> usize {
        self.data.len() / SIZES[usize::from(self.kind)]
    }
}

fn collect(tiff: &Tiff, directory: &crate::tiff::Directory, wanted: &[u16]) -> Vec<Entry> {
    let mut found: Vec<Entry> = wanted
        .iter()
        .filter_map(|tag| {
            let (kind, _) = directory.kind(*tag)?;
            let mut data = tiff.bytes(directory, *tag).to_vec();
            // a text or a note of this size is not one
            if data.len() > 4096 {
                return None;
            }
            if !tiff.little() {
                let unit = match kind {
                    3 | 8 => 2,
                    4 | 5 | 9 | 10 | 11 | 13 => 4,
                    12 => 8,
                    _ => 1,
                };
                data.chunks_exact_mut(unit).for_each(<[u8]>::reverse);
            }
            Some(Entry { tag: *tag, kind, data })
        })
        .collect();
    found.sort_by_key(|e| e.tag);
    found
}

impl Exif {
    /// Reads the block that is in JPEG, PNG and WebP files, or a whole TIFF file.
    pub fn read(data: &[u8]) -> Option<Self> {
        let data = data.strip_prefix(b"Exif\0\0").unwrap_or(data);
        let tiff = Tiff::new(data)?;
        let first = tiff.directories().into_iter().next()?;
        let photo = tiff.number(&first, PHOTO_POINTER).and_then(|at| tiff.directory_at(at as usize));
        let mut exif = Exif { main: collect(&tiff, &first, &MAIN), ..Exif::default() };
        // some cameras write all of it into one directory
        exif.photo = collect(&tiff, photo.as_ref().unwrap_or(&first), &PHOTO);
        (!exif.main.is_empty() || !exif.photo.is_empty()).then_some(exif)
    }

    /// The text of a tag.
    pub fn text(&self, tag: u16) -> Option<String> {
        let entry = self.main.iter().chain(&self.photo).find(|e| e.tag == tag && e.kind == 2)?;
        let text = String::from_utf8_lossy(&entry.data);
        Some(text.trim_matches(['\0', ' ']).to_string()).filter(|t| !t.is_empty())
    }

    pub fn number(&self, tag: u16) -> Option<f64> {
        let e = self.main.iter().chain(&self.photo).find(|e| e.tag == tag)?;
        let whole = |at: usize| Some(f64::from(u32::from_le_bytes(e.data.get(at..at + 4)?.try_into().ok()?)));
        match e.kind {
            3 => Some(f64::from(u16::from_le_bytes(e.data.get(..2)?.try_into().ok()?))),
            4 => whole(0),
            5 => Some(whole(0)? / whole(4)?.max(1.0)),
            _ => None,
        }
    }

    /// Says that the picture was made of `n` photos.
    pub fn stacked(&mut self, n: usize) {
        self.main.retain(|e| e.tag != 270);
        self.main.push(Entry::text(270, &format!("Focus stack of {n} photos")));
    }

    /// The entries of the first directory without those that only the file knows.
    fn entries(&self, sizes: Option<(u32, u32, bool)>) -> (Vec<Entry>, Vec<Entry>) {
        let mut main = self.main.clone();
        main.push(Entry::text(305, concat!("Focus Stack Studio ", env!("CARGO_PKG_VERSION"))));
        // the pixels are already upright
        main.push(Entry::short(274, 1));
        let scale = self.scale.map_or(300.0 / 2.54, |s| s.min(4e6));
        main.push(Entry::fraction(282, scale));
        main.push(Entry::fraction(283, scale));
        main.push(Entry::short(296, 3));
        let mut photo = self.photo.clone();
        photo.push(Entry { tag: 36864, kind: 7, data: b"0232".into() });
        if let Some((w, h, srgb)) = sizes {
            photo.push(Entry::short(40961, if srgb { 1 } else { 0xFFFF }));
            photo.push(Entry::long(40962, w));
            photo.push(Entry::long(40963, h));
        }
        photo.sort_by_key(|e| e.tag);
        (main, photo)
    }

    /// The block for JPEG and PNG files.
    pub fn block(&self, w: u32, h: u32, srgb: bool) -> Vec<u8> {
        let (main, photo) = self.entries(Some((w, h, srgb)));
        let mut out = b"II*\0\x08\0\0\0".to_vec();
        out.extend(directories(main, photo, 8));
        out
    }
}

/// Two directories for the place `at` of a file, the second one hangs on the first.
fn directories(mut main: Vec<Entry>, photo: Vec<Entry>, at: usize) -> Vec<u8> {
    main.push(Entry::long(PHOTO_POINTER, 0));
    main.sort_by_key(|e| e.tag);
    let length = |entries: &[Entry]| {
        6 + 12 * entries.len() + entries.iter().map(|e| e.data.len().next_multiple_of(2)).filter(|n| *n > 4).sum::<usize>()
    };
    let second = at + length(&main);
    if let Some(pointer) = main.iter_mut().find(|e| e.tag == PHOTO_POINTER) {
        pointer.data = (second as u32).to_le_bytes().into();
    }
    let mut out = directory(&main, at);
    out.extend(directory(&photo, second));
    out
}

fn directory(entries: &[Entry], at: usize) -> Vec<u8> {
    let mut out = (entries.len() as u16).to_le_bytes().to_vec();
    let mut rest: Vec<u8> = vec![];
    let after = at + 6 + 12 * entries.len();
    for e in entries {
        out.extend(e.tag.to_le_bytes());
        out.extend(e.kind.to_le_bytes());
        out.extend((e.count() as u32).to_le_bytes());
        if e.data.len() <= 4 {
            out.extend((0..4).map(|i| e.data.get(i).copied().unwrap_or(0)));
        } else {
            out.extend(((after + rest.len()) as u32).to_le_bytes());
            rest.extend(&e.data);
            rest.resize(rest.len().next_multiple_of(2), 0);
        }
    }
    out.extend([0; 4]);
    out.extend(rest);
    out
}

/// Everything of a TIFF file with 16 bit but its pixels, which lie from byte 8 on. The first number
/// is the place where the directory begins.
pub fn tiff_directory(w: u32, h: u32, profile: Option<&[u8]>, exif: Option<&Exif>) -> Option<(u32, Vec<u8>)> {
    let bytes = u64::from(w) * u64::from(h) * 6;
    // more does not fit into this format
    let at = u32::try_from(8 + bytes).ok().filter(|at| *at < u32::MAX - (1 << 24))?;
    const ROWS: u32 = 64;
    let strips = h.div_ceil(ROWS);
    let row = w * 6;
    let longs = |f: &dyn Fn(u32) -> u32| (0..strips).flat_map(|i| f(i).to_le_bytes()).collect::<Vec<u8>>();
    let none = Exif::default();
    let (mut main, photo) = exif.unwrap_or(&none).entries(Some((w, h, profile.is_none())));
    main.extend([
        Entry::long(256, w),
        Entry::long(257, h),
        Entry { tag: 258, kind: 3, data: [16u16; 3].iter().flat_map(|v| v.to_le_bytes()).collect() },
        Entry::short(259, 1),
        Entry::short(262, 2),
        Entry { tag: 273, kind: 4, data: longs(&|i| 8 + i * ROWS * row) },
        Entry::short(277, 3),
        Entry::long(278, ROWS),
        Entry { tag: 279, kind: 4, data: longs(&|i| (h - i * ROWS).min(ROWS) * row) },
        Entry::short(284, 1),
    ]);
    if let Some(profile) = profile {
        main.push(Entry { tag: 34675, kind: 7, data: profile.to_vec() });
    }
    Some((at, directories(main, photo, at as usize)))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A block as a camera writes it, with the highest byte first.
    fn block() -> Vec<u8> {
        let mut out = b"MM\0*\0\0\0\x08".to_vec();
        let entry = |tag: u16, kind: u16, count: u32, value: [u8; 4]| {
            [&tag.to_be_bytes()[..], &kind.to_be_bytes(), &count.to_be_bytes(), &value].concat()
        };
        // maker, orientation, the photo and the place where it was taken
        out.extend(4u16.to_be_bytes());
        out.extend(entry(271, 2, 4, *b"Abc\0"));
        out.extend(entry(274, 3, 1, [0, 6, 0, 0]));
        out.extend(entry(34665, 4, 1, 62u32.to_be_bytes()));
        out.extend(entry(34853, 4, 1, 62u32.to_be_bytes()));
        out.extend([0; 4]);
        assert_eq!(out.len(), 62);
        out.extend(2u16.to_be_bytes());
        out.extend(entry(33434, 5, 1, 92u32.to_be_bytes()));
        out.extend(entry(34855, 3, 1, [0, 100, 0, 0]));
        out.extend([0; 4]);
        out.extend([1u32.to_be_bytes(), 250u32.to_be_bytes()].concat());
        out
    }

    #[test]
    fn keeps_what_is_known_about_the_photo() {
        let mut exif = Exif::read(&block()).unwrap();
        assert_eq!((exif.text(271).as_deref(), exif.number(33434), exif.number(34855)), (Some("Abc"), Some(0.004), Some(100.0)));
        exif.stacked(12);
        exif.scale = Some(812.5);
        let again = exif.block(640, 480, true);
        let tiff = Tiff::new(&again).unwrap();
        let first = &tiff.directories()[0];
        assert_eq!(tiff.number(first, 274), Some(1.0));
        assert_eq!(tiff.number(first, 282), Some(812.5));
        // the place is a secret of the user
        assert_eq!(tiff.number(first, 34853), None);
        let read = Exif::read(&[b"Exif\0\0", &again[..]].concat()).unwrap();
        assert_eq!((read.text(271), read.number(33434)), (exif.text(271), exif.number(33434)));
        assert_eq!(String::from_utf8_lossy(tiff.bytes(first, 270)), "Focus stack of 12 photos\0");
        assert!(Exif::read(b"nothing of this kind").is_none());
    }
}

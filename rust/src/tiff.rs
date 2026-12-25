//! The structure of TIFF files: DNG files have it, and so has the data about a photo (EXIF).

use std::collections::BTreeMap;

pub struct Tiff<'a> {
    data: &'a [u8],
    little: bool,
}

/// One directory: for every tag its type, how many values it has and where they are.
pub struct Directory {
    entries: BTreeMap<u16, (u16, usize, usize)>,
}

impl Directory {
    /// The type and the number of the values of a tag.
    pub fn kind(&self, tag: u16) -> Option<(u16, usize)> {
        self.entries.get(&tag).map(|(kind, count, _)| (*kind, *count))
    }
}

/// How many bytes a value of every type has.
pub const SIZES: [usize; 14] = [0, 1, 1, 2, 4, 8, 1, 1, 2, 4, 8, 4, 8, 4];

impl<'a> Tiff<'a> {
    pub fn new(data: &'a [u8]) -> Option<Self> {
        match data.get(..4)? {
            [b'I', b'I', 42, 0] => Some(Tiff { data, little: true }),
            [b'M', b'M', 0, 42] => Some(Tiff { data, little: false }),
            _ => None,
        }
    }

    pub fn little(&self) -> bool {
        self.little
    }

    fn whole(&self, at: usize, size: usize) -> Option<u64> {
        let bytes = self.data.get(at..at.checked_add(size)?)?;
        let add = |sum: u64, b: &u8| sum << 8 | u64::from(*b);
        Some(if self.little { bytes.iter().rev().fold(0, add) } else { bytes.iter().fold(0, add) })
    }

    /// All directories of the file, the first one first.
    pub fn directories(&self) -> Vec<Directory> {
        let mut found = vec![];
        let mut open: Vec<usize> = self.whole(4, 4).map(|v| v as usize).into_iter().collect();
        let mut seen = vec![];
        while let Some(at) = open.pop() {
            // a broken file could lead in circles
            if at == 0 || seen.contains(&at) || seen.len() > 64 {
                continue;
            }
            seen.push(at);
            let Some((directory, next)) = self.directory(at) else { continue };
            open.push(next);
            // smaller and larger versions of the picture
            open.extend(self.numbers(&directory, 330).iter().map(|v| *v as usize));
            found.push(directory);
        }
        found
    }

    /// The directory at a place of the file.
    pub fn directory_at(&self, at: usize) -> Option<Directory> {
        self.directory(at).map(|(d, _)| d)
    }

    fn directory(&self, at: usize) -> Option<(Directory, usize)> {
        let count = self.whole(at, 2)? as usize;
        let mut entries = BTreeMap::new();
        for i in 0..count {
            let e = at + 2 + 12 * i;
            let (tag, kind) = (self.whole(e, 2)? as u16, self.whole(e + 2, 2)? as u16);
            let count = self.whole(e + 4, 4)? as usize;
            let size = SIZES.get(kind as usize).copied().unwrap_or(0).checked_mul(count)?;
            let place = if size <= 4 { e + 8 } else { self.whole(e + 8, 4)? as usize };
            if size > 0 && place.checked_add(size)? <= self.data.len() {
                entries.insert(tag, (kind, count, place));
            }
        }
        Some((Directory { entries }, self.whole(at + 2 + 12 * count, 4).unwrap_or(0) as usize))
    }

    /// The values of a tag as numbers, nothing if it is not there.
    pub fn numbers(&self, directory: &Directory, tag: u16) -> Vec<f64> {
        let Some(&(kind, count, at)) = directory.entries.get(&tag) else { return vec![] };
        let size = SIZES[kind as usize];
        let read = |i: usize| -> Option<f64> {
            let at = at + i * size;
            Some(match kind {
                5 => self.whole(at, 4)? as f64 / (self.whole(at + 4, 4)? as f64).max(1.0),
                6 => f64::from(self.whole(at, 1)? as u8 as i8),
                8 => f64::from(self.whole(at, 2)? as u16 as i16),
                9 => f64::from(self.whole(at, 4)? as u32 as i32),
                10 => {
                    let below = f64::from(self.whole(at + 4, 4)? as u32 as i32);
                    f64::from(self.whole(at, 4)? as u32 as i32) / if below == 0.0 { 1.0 } else { below }
                }
                11 => f64::from(f32::from_bits(self.whole(at, 4)? as u32)),
                12 => f64::from_bits(self.whole(at, 8)?),
                _ => self.whole(at, size)? as f64,
            })
        };
        (0..count).filter_map(read).collect()
    }

    /// The first value of a tag.
    pub fn number(&self, directory: &Directory, tag: u16) -> Option<f64> {
        self.numbers(directory, tag).first().copied()
    }

    /// A piece of the file.
    pub fn part(&self, at: usize, size: usize) -> Option<&'a [u8]> {
        self.data.get(at..at.checked_add(size)?)
    }

    pub fn bytes(&self, directory: &Directory, tag: u16) -> &'a [u8] {
        match directory.entries.get(&tag) {
            Some((kind, count, at)) => &self.data[*at..*at + count * SIZES[*kind as usize]],
            None => &[],
        }
    }
}

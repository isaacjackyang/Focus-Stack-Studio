//! Lossless JPEG (ITU T.81, process 14), the usual compression inside of DNG files.

/// Decodes all numbers in the order in which they are stored: row by row, and all components of a
/// pixel after each other. `None` if this is another kind of JPEG or a broken one.
pub fn decode(data: &[u8]) -> Option<Vec<u16>> {
    let mut at = 2;
    let mut tables: [Option<Table>; 4] = [const { None }; 4];
    let (mut bits, mut w, mut h, mut parts, mut restart) = (0u32, 0usize, 0usize, 0usize, 0usize);
    if data.get(..2)? != [0xFF, 0xD8] {
        return None;
    }
    loop {
        while *data.get(at)? == 0xFF && *data.get(at + 1)? == 0xFF {
            at += 1;
        }
        let marker = *data.get(at + 1)?;
        if data[at] != 0xFF {
            return None;
        }
        let size = usize::from(u16::from_be_bytes([*data.get(at + 2)?, *data.get(at + 3)?]));
        let body = data.get(at + 4..at + 2 + size)?;
        at += 2 + size;
        match marker {
            // Huffman tables
            0xC4 => {
                let mut rest = body;
                while rest.len() > 17 {
                    let counts: [u8; 16] = rest[1..17].try_into().ok()?;
                    let total: usize = counts.iter().map(|c| usize::from(*c)).sum();
                    let values = rest.get(17..17 + total)?;
                    *tables.get_mut(usize::from(rest[0] & 15))? = Some(Table::new(&counts, values)?);
                    rest = &rest[17 + total..];
                }
            }
            0xC3 => {
                bits = u32::from(*body.first()?);
                h = usize::from(u16::from_be_bytes([*body.get(1)?, *body.get(2)?]));
                w = usize::from(u16::from_be_bytes([*body.get(3)?, *body.get(4)?]));
                parts = usize::from(*body.get(5)?);
                // every component must have the full size
                if (0..parts).any(|k| body.get(7 + 3 * k) != Some(&0x11)) {
                    return None;
                }
            }
            // other kinds of JPEG
            0xC0..=0xCF => return None,
            0xDD => restart = usize::from(u16::from_be_bytes([*body.first()?, *body.get(1)?])),
            0xDA => {
                if w * h * parts == 0 || usize::from(*body.first()?) != parts || !(2..=16).contains(&bits) {
                    return None;
                }
                let used: Vec<&Table> = (0..parts)
                    .map(|k| tables.get(usize::from(*body.get(2 + 2 * k)? >> 4))?.as_ref())
                    .collect::<Option<_>>()?;
                let predictor = *body.get(1 + 2 * parts)?;
                let shift = u32::from(*body.get(3 + 2 * parts)? & 15);
                let scan = Scan { w, h, parts, predictor, shift, start: 1 << (bits - shift - 1), restart };
                return Some(scan.decode(data.get(at..)?, &used));
            }
            _ => {}
        }
    }
}

struct Scan {
    w: usize,
    h: usize,
    parts: usize,
    predictor: u8,
    shift: u32,
    start: i32,
    restart: usize,
}

impl Scan {
    fn decode(&self, data: &[u8], tables: &[&Table]) -> Vec<u16> {
        let n = self.w * self.parts;
        let mut out = vec![0u16; n * self.h];
        let mut bits = Bits { data, at: 0, store: 0, count: 0 };
        // the first row after a restart is predicted from the left only
        let mut first = true;
        for y in 0..self.h {
            for x in 0..self.w {
                if self.restart > 0 && (y * self.w + x) % self.restart == 0 && x + y > 0 {
                    bits.restart();
                    first = true;
                }
                let fresh = self.restart > 0 && (y * self.w + x) % self.restart == 0;
                for (k, table) in tables.iter().enumerate() {
                    let i = y * n + x * self.parts + k;
                    let old = |i: usize| i32::from(out[i]);
                    let guess = if (x == 0 && first) || fresh {
                        self.start
                    } else if first {
                        old(i - self.parts)
                    } else if x == 0 {
                        old(i - n)
                    } else {
                        let (a, b, c) = (old(i - self.parts), old(i - n), old(i - n - self.parts));
                        match self.predictor {
                            1 => a,
                            2 => b,
                            3 => c,
                            4 => a + b - c,
                            5 => a + ((b - c) >> 1),
                            6 => b + ((a - c) >> 1),
                            7 => (a + b) >> 1,
                            _ => 0,
                        }
                    };
                    out[i] = (guess + bits.difference(table)) as u16;
                }
            }
            first = false;
        }
        if self.shift > 0 {
            out.iter_mut().for_each(|v| *v <<= self.shift);
        }
        out
    }
}

/// Finds the code at the start of 16 bits: its value and its length.
struct Table(Vec<(u8, u8)>);

impl Table {
    fn new(counts: &[u8; 16], values: &[u8]) -> Option<Self> {
        let mut table = vec![(0, 0); 1 << 16];
        let (mut from, mut k) = (0usize, 0);
        for (i, count) in counts.iter().enumerate() {
            let size = 1usize << (15 - i);
            for _ in 0..*count {
                table.get_mut(from..from + size)?.fill((values[k], i as u8 + 1));
                from += size;
                k += 1;
            }
        }
        Some(Table(table))
    }
}

struct Bits<'a> {
    data: &'a [u8],
    at: usize,
    store: u64,
    count: u32,
}

impl Bits<'_> {
    #[inline]
    fn fill(&mut self) {
        while self.count <= 48 {
            let byte = match self.data.get(self.at) {
                Some(0xFF) => {
                    if self.data.get(self.at + 1) == Some(&0) {
                        self.at += 2;
                        0xFF
                    } else {
                        // a marker: nothing more until the next restart
                        0
                    }
                }
                Some(b) => {
                    self.at += 1;
                    *b
                }
                None => 0,
            };
            self.store = self.store << 8 | u64::from(byte);
            self.count += 8;
        }
    }

    #[inline]
    fn take(&mut self, n: u32) -> i32 {
        self.count -= n;
        (self.store >> self.count) as i32 & ((1 << n) - 1)
    }

    #[inline]
    fn difference(&mut self, table: &Table) -> i32 {
        self.fill();
        let (size, length) = table.0[(self.store >> (self.count - 16)) as usize & 0xFFFF];
        self.count -= u32::from(length);
        match size {
            0 => 0,
            16.. => 32768,
            size => {
                let v = self.take(u32::from(size));
                if v < 1 << (size - 1) { v - (1 << size) + 1 } else { v }
            }
        }
    }

    /// Goes on behind the next restart marker.
    fn restart(&mut self) {
        while self.at + 1 < self.data.len()
            && !(self.data[self.at] == 0xFF && (0xD0..=0xD7).contains(&self.data[self.at + 1]))
        {
            self.at += 1;
        }
        self.at += 2;
        (self.store, self.count) = (0, 0);
    }
}

//! The image operations the stacker is built from, in plain Rust.
//!
//! Pictures are numbers from 0 to 1 throughout: nothing is rounded to bytes on the way.

pub mod color;
pub mod ecc;
pub mod filter;
pub mod phase;
pub mod pyramid;
pub mod resize;
pub mod stats;
pub mod warp;

use rayon::prelude::*;

/// An image: `c` interleaved channels, rows from top to bottom.
#[derive(Clone, Debug, PartialEq)]
pub struct Mat<T> {
    pub w: usize,
    pub h: usize,
    pub c: usize,
    pub data: Vec<T>,
}

/// One channel of numbers.
pub type Plane = Mat<f32>;
/// A picture with the channels red, green, blue.
pub type Rgb = Mat<f32>;

impl<T: Copy + Default + Send + Sync> Mat<T> {
    pub fn new(w: usize, h: usize, c: usize) -> Self {
        Self::filled(w, h, c, T::default())
    }

    pub fn filled(w: usize, h: usize, c: usize, v: T) -> Self {
        Mat { w, h, c, data: vec![v; w * h * c] }
    }

    pub fn from_vec(w: usize, h: usize, c: usize, data: Vec<T>) -> Self {
        assert_eq!(data.len(), w * h * c, "size of the image data");
        Mat { w, h, c, data }
    }

    /// Calculates one channel, `f` gets the index of the pixel.
    pub fn build(w: usize, h: usize, f: impl Fn(usize) -> T + Sync) -> Self {
        let mut out = Self::new(w, h, 1);
        out.par_rows().for_each(|(y, row)| {
            for (x, v) in row.iter_mut().enumerate() {
                *v = f(y * w + x);
            }
        });
        out
    }

    /// The rows with their numbers, to be written in parallel.
    pub fn par_rows(&mut self) -> impl IndexedParallelIterator<Item = (usize, &mut [T])> {
        let n = (self.w * self.c).max(1);
        self.data.par_chunks_mut(n).enumerate()
    }

    pub fn row(&self, y: usize) -> &[T] {
        let n = self.w * self.c;
        &self.data[y * n..(y + 1) * n]
    }

    pub fn map<U: Copy + Default + Send + Sync>(&self, f: impl Fn(T) -> U + Sync) -> Mat<U> {
        let mut out = Mat::new(self.w, self.h, self.c);
        let n = self.w * self.c;
        out.par_rows().for_each(|(y, row)| {
            for (o, v) in row.iter_mut().zip(&self.data[y * n..]) {
                *o = f(*v);
            }
        });
        out
    }

    /// (width, height)
    pub fn size(&self) -> (usize, usize) {
        (self.w, self.h)
    }

    pub fn crop(&self, x: usize, y: usize, w: usize, h: usize) -> Self {
        let mut data = Vec::with_capacity(w * h * self.c);
        for row in y..y + h {
            data.extend_from_slice(&self.row(row)[x * self.c..(x + w) * self.c]);
        }
        Mat { w, h, c: self.c, data }
    }
}

impl Mat<f32> {
    pub fn max(&self) -> f32 {
        self.data.par_chunks(1 << 16).map(|c| c.iter().copied().fold(f32::MIN, f32::max)).reduce(|| f32::MIN, f32::max)
    }

    pub fn sum(&self) -> f64 {
        stats::sum(&self.data)
    }

    pub fn mean(&self) -> f64 {
        self.sum() / self.data.len().max(1) as f64
    }
}

/// What lies outside of the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Border {
    /// `gfedcb|abcdefgh|gfedcba`
    Reflect101,
    /// `aaaaaa|abcdefgh|hhhhhhh`
    Replicate,
    /// zeros
    Zero,
}

impl Border {
    /// The index to read instead of `i`, `None` for a zero.
    pub fn index(self, i: isize, n: usize) -> Option<usize> {
        let m = n as isize;
        if (0..m).contains(&i) {
            return Some(i as usize);
        }
        match self {
            Border::Zero => None,
            Border::Replicate => Some(i.clamp(0, m - 1) as usize),
            _ if n == 1 => Some(0),
            Border::Reflect101 => {
                let k = i.rem_euclid(2 * m - 2);
                Some(if k < m { k } else { 2 * m - 2 - k } as usize)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn borders_mirror_the_image() {
        let read = |b: Border| (-4..8).map(|i| b.index(i, 4)).collect::<Option<Vec<_>>>();
        assert_eq!(read(Border::Reflect101).unwrap(), [2, 3, 2, 1, 0, 1, 2, 3, 2, 1, 0, 1]);
        assert_eq!(read(Border::Replicate).unwrap(), [0, 0, 0, 0, 0, 1, 2, 3, 3, 3, 3, 3]);
        assert_eq!(read(Border::Zero), None);
        assert_eq!(Border::Reflect101.index(-3, 1), Some(0));
    }
}

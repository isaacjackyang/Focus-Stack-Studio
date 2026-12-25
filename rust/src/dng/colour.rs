//! From the colours of the sensor to those of a picture, as the DNG specification describes it.

use crate::profile::{Matrix, Space, apply, invert, times};
use crate::tiff::{Directory, Tiff};

const ONE: Matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
/// The white of all connection spaces, D50.
const D50: [f64; 3] = [0.9642, 1.0, 0.8249];
const BRADFORD: Matrix = [[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]];

fn diagonal(v: [f64; 3]) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| if i == j { v[i] } else { 0.0 }))
}

/// The temperature of a white in Kelvin (McCamy).
fn temperature(xyz: [f64; 3]) -> f64 {
    let sum: f64 = xyz.iter().sum();
    let (x, y) = (xyz[0] / sum, xyz[1] / sum);
    let n = (x - 0.3320) / (0.1858 - y);
    (((449.0 * n + 3525.0) * n + 6823.3) * n + 5520.33).clamp(2000.0, 50000.0)
}

/// The temperature of the light a matrix was measured with.
fn light(number: f64) -> f64 {
    match number as u32 {
        3 | 17 | 24 => 2856.0,
        2 | 14 => 4150.0,
        15 => 3450.0,
        18 => 4874.0,
        23 => 5000.0,
        12 => 6430.0,
        13 => 4950.0,
        10 | 19 => 6774.0,
        11 | 22 => 7500.0,
        21 => 6504.0,
        _ => 5500.0,
    }
}

/// What the numbers of the sensor must be multiplied with to make gray things gray, the smallest
/// is 1. Then the matrix that makes the linear colours of a space from them.
pub fn conversion(tiff: &Tiff, main: &Directory, space: Space) -> ([f32; 3], [[f32; 3]; 3]) {
    let matrix = |tag: u16| -> Option<Matrix> {
        let n = tiff.numbers(main, tag);
        (n.len() == 9).then(|| std::array::from_fn(|i| std::array::from_fn(|j| n[3 * i + j])))
    };
    let three = |tag: u16| -> Option<[f64; 3]> {
        tiff.numbers(main, tag).try_into().ok().filter(|v: &[f64; 3]| v.iter().all(|x| *x > 0.0))
    };
    let lights = [50778, 50779].map(|tag| light(tiff.number(main, tag).unwrap_or(21.0)));
    // two matrices are mixed by the inverse of the temperature
    let mixed = |tags: [u16; 2], kelvin: f64| -> Option<Matrix> {
        let (a, Some(b)) = (matrix(tags[0])?, matrix(tags[1])) else { return matrix(tags[0]) };
        let [ta, tb] = lights.map(|t| 1.0 / t);
        let part = if ta == tb { 0.0 } else { ((1.0 / kelvin - ta) / (tb - ta)).clamp(0.0, 1.0) };
        Some(std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] + (b[i][j] - a[i][j]) * part)))
    };
    let balance = diagonal(three(50727).unwrap_or([1.0; 3]));
    let sensor = |kelvin: f64| times(&balance, &mixed([50723, 50724], kelvin).unwrap_or(ONE));
    let from_xyz = |kelvin: f64| mixed([50721, 50722], kelvin).map(|m| times(&sensor(kelvin), &m));

    // the white of the picture depends on its temperature and the other way round
    let mut kelvin = 5000.0;
    let mut neutral = three(50728);
    let mut white = D50;
    if let Some(xy) = Some(tiff.numbers(main, 50729)).filter(|v| v.len() == 2 && v[1] > 0.0 && neutral.is_none()) {
        white = [xy[0] / xy[1], 1.0, (1.0 - xy[0] - xy[1]) / xy[1]];
        kelvin = temperature(white);
        neutral = from_xyz(kelvin).map(|m| apply(&m, white));
    }
    let neutral = neutral.unwrap_or([1.0; 3]);
    for _ in 0..30 {
        let Some(back) = from_xyz(kelvin).and_then(|m| invert(&m)) else { break };
        let xyz = apply(&back, neutral);
        if xyz.iter().any(|v| *v <= 0.0) {
            break;
        }
        white = xyz.map(|v| v / xyz[1]);
        let next = temperature(white);
        if (next - kelvin).abs() < 0.5 {
            break;
        }
        kelvin = (kelvin + next) * 0.5;
    }

    let most = neutral.iter().copied().fold(0.0, f64::max);
    let neutral = neutral.map(|v| v / most);
    let forward = mixed([50964, 50965], kelvin).zip(invert(&sensor(kelvin))).map(|(forward, back)| {
        let gray = apply(&back, neutral).map(|v| 1.0 / v);
        times(&times(&forward, &diagonal(gray)), &back)
    });
    let to_xyz = forward.or_else(|| {
        // the white of the picture becomes D50
        let cone = |xyz: [f64; 3]| apply(&BRADFORD, xyz);
        let (from, to) = (cone(white), cone(D50));
        let adapt = times(
            &invert(&BRADFORD)?,
            &times(&diagonal(std::array::from_fn(|i| to[i] / from[i])), &BRADFORD),
        );
        Some(times(&adapt, &invert(&from_xyz(kelvin)?)?))
    });
    let result = match to_xyz {
        Some(m) => {
            let m = times(&m, &diagonal(neutral));
            let bright = apply(&m, [1.0; 3])[1];
            times(&space.from_xyz(), &m.map(|row| row.map(|v| v / bright)))
        }
        None => ONE,
    };
    (neutral.map(|v| (1.0 / v) as f32), result.map(|row| row.map(|v| v as f32)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn white_stays_white() {
        let white = apply(&Space::Srgb.from_xyz(), D50);
        assert!(white.iter().all(|v| (v - 1.0).abs() < 2e-3), "{white:?}");
        let m = [[2.0, 0.3, 0.0], [0.1, 1.5, 0.2], [0.0, 0.4, 1.2]];
        let one = times(&m, &invert(&m).unwrap());
        assert!((0..9).all(|i| (one[i / 3][i % 3] - ONE[i / 3][i % 3]).abs() < 1e-12));
        assert!((temperature([0.95047, 1.0, 1.08883]) - 6504.0).abs() < 30.0);
        assert!((temperature([1.0985, 1.0, 0.35585]) - 2856.0).abs() < 30.0);
    }
}

//! Brightness, and colours for maps.

use super::{Plane, Rgb};

/// Brightness of a picture (Rec. 709 weights: noise is lowest in green).
pub fn gray(src: &Rgb) -> Plane {
    assert_eq!(src.c, 3, "a picture has three channels");
    Plane::build(src.w, src.h, |i| {
        let p = &src.data[3 * i..3 * i + 3];
        0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
    })
}

/// Blue over green to red for numbers from 0 to 1 (an approximation of the map "Turbo").
pub fn turbo(v: f32) -> [f32; 3] {
    // the very ends of the map are nearly black
    let v = 0.07 + 0.86 * v.clamp(0.0, 1.0);
    let poly = |k: [f32; 6]| k.iter().rev().fold(0.0, |s, k| s * v + k).clamp(0.0, 1.0);
    [
        poly([0.135_721_38, 4.615_392_6, -42.660_32, 132.131_08, -152.942_4, 59.286_38]),
        poly([0.091_402_61, 2.194_188_4, 4.842_966_6, -14.185_033, 4.277_298_6, 2.829_566]),
        poly([0.106_673_3, 12.641_946, -60.582_05, 110.362_77, -89.903_11, 27.348_25]),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn near_is_blue_and_far_is_red() {
        assert!(turbo(0.1)[2] > turbo(0.1)[0] && turbo(0.9)[0] > turbo(0.9)[2]);
    }
}

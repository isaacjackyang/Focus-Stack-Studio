//! A camera that only exists in the program, to try everything without a real one.

use super::{Camera, FocusRange};
use crate::cv::filter::gaussian;
use crate::cv::{Mat, Rgb};
use crate::problem::Problem;
use rayon::prelude::*;
use std::time::{Duration, Instant};

const W: usize = 960;
const H: usize = 640;
const LEVELS: usize = 7;

pub struct Demo {
    /// the scene with more and more blur
    blurred: Vec<Rgb>,
    /// 0 is far, 1 is near
    depth: Vec<f32>,
    focus: i32,
    next: Instant,
    seed: u32,
}

/// Random numbers from -0.5 to 0.5.
fn random(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    (*seed >> 16) as f32 / 65536.0 - 0.5
}

impl Demo {
    pub fn new() -> Self {
        let mut seed = 5;
        let raw = Mat::from_vec(W, H, 1, (0..W * H).map(|_| random(&mut seed)).collect());
        let (fine, coarse) = (gaussian(&raw, 0.8), gaussian(&raw, 9.0));
        let mut scene = Rgb::new(W, H, 3);
        let mut depth = vec![0.0; W * H];
        for y in 0..H {
            for x in 0..W {
                let i = y * W + x;
                let (u, v) = (x as f32 / W as f32, y as f32 / H as f32);
                // a table that comes nearer, with five standing discs on it
                let mut d = 0.15 + 0.7 * v;
                let mut tone = [0.52, 0.49, 0.45];
                for k in 0..5 {
                    let t = k as f32 / 4.0;
                    let (cx, cy, r) = (0.14 + 0.18 * k as f32, 0.30 + 0.38 * t, 0.10 + 0.03 * t);
                    if ((u - cx) * 1.5).hypot(v - cy) < r {
                        d = 0.2 + 0.7 * t;
                        tone = [0.35 + 0.35 * t, 0.42, 0.68 - 0.4 * t];
                        // stripes like on a coin
                        if (((u - cx) * 1.5).hypot(v - cy) * 160.0).sin() > 0.75 {
                            tone = tone.map(|c| c * 0.6);
                        }
                    }
                }
                depth[i] = d;
                let texture = 0.5 * fine.data[i] + 2.2 * coarse.data[i];
                for k in 0..3 {
                    scene.data[3 * i + k] = (tone[k] + texture * 0.6).clamp(0.02, 0.98);
                }
            }
        }
        let blurred = (0..LEVELS)
            .map(|k| if k == 0 { scene.clone() } else { gaussian(&scene, 0.6 * 1.6f64.powi(k as i32 - 1)) })
            .collect();
        Demo { blurred, depth, focus: 125, next: Instant::now(), seed }
    }
}

impl Camera for Demo {
    fn frame(&mut self) -> Result<Mat<u8>, Problem> {
        std::thread::sleep(self.next.saturating_duration_since(Instant::now()));
        self.next = Instant::now() + Duration::from_millis(40);
        let focus = self.focus as f32 / 250.0;
        let start = (random(&mut self.seed) * 1e6) as u32;
        let mut out = Mat::new(W, H, 3);
        out.par_rows().for_each(|(y, row)| {
            let mut seed = start ^ (y as u32).wrapping_mul(7919);
            for (x, o) in row.chunks_exact_mut(3).enumerate() {
                let i = y * W + x;
                let sigma = (self.depth[i] - focus).abs() * 9.0;
                let level = if sigma < 0.6 { sigma / 0.6 } else { 1.0 + (sigma / 0.6).ln() / 1.6f32.ln() };
                let level = level.min(LEVELS as f32 - 1.001);
                let (k, t) = (level as usize, level.fract());
                for (c, o) in o.iter_mut().enumerate() {
                    let v = self.blurred[k].data[3 * i + c] * (1.0 - t) + self.blurred[k + 1].data[3 * i + c] * t;
                    *o = ((v + 0.02 * random(&mut seed)) * 255.0 + 0.5) as u8;
                }
            }
        });
        Ok(out)
    }

    fn focus(&self) -> Option<FocusRange> {
        Some(FocusRange { min: 0, max: 250, step: 1, now: self.focus, auto: false })
    }

    fn set_focus(&mut self, value: i32) -> bool {
        self.focus = value;
        true
    }

    fn hold(&mut self) {}

    fn release(&mut self) {}
}

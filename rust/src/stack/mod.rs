//! From a series of photos with different focus to one that is sharp everywhere.
//!
//! Every frame is read twice or three times and only a few of them are in memory at once:
//! 1. `align` measures how the frames lie on each other and how bright they are.
//! 2. `depth` puts them on each other and finds out which one is sharp at which place.
//! 3. `fuse` puts them on each other again and adds up what is sharp.
//!
//! The frames are resampled only once, everything is calculated with floating point numbers, and
//! nothing is sharpened afterwards: the result shows what the lens has drawn.

mod align;
pub mod check;
mod depth;
mod fuse;
mod gaps;
mod lens;
mod noise;
mod refine;

use crate::card::Card;
use crate::cv::warp::{Pose, warp_picture};
use crate::cv::{Plane, Rgb, color, resize};
use crate::picture::{Picture, name_of};
use crate::problem::Problem;
use rayon::prelude::*;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::sync_channel;

pub use align::Alignment;
pub use check::Check;
pub use gaps::gaps;

/// How the frames are put together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Takes the sharpest details of all frames and averages where there are none: most detail and
    /// least noise.
    Balanced,
    /// Takes every place from the frame that is focused there: the cleanest edges.
    Slices,
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub mode: Mode,
    /// `false` if the frames already lie exactly on each other
    pub align: bool,
    /// whether details that are missing close to outlines are added
    pub refine: bool,
    /// how many frames are loaded at the same time: more is faster and needs more memory
    pub ahead: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options { mode: Mode::Balanced, align: true, refine: true, ahead: 4 }
    }
}

/// Where the frames come from.
pub trait Source: Sync {
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn name(&self, i: usize) -> String;
    fn load(&self, i: usize) -> Result<Picture, Problem>;
}

impl Source for [PathBuf] {
    fn len(&self) -> usize {
        <[PathBuf]>::len(self)
    }
    fn name(&self, i: usize) -> String {
        name_of(&self[i])
    }
    fn load(&self, i: usize) -> Result<Picture, Problem> {
        Picture::read(&self[i])
    }
}

impl Source for [Picture] {
    fn len(&self) -> usize {
        <[Picture]>::len(self)
    }
    fn name(&self, i: usize) -> String {
        format!("{}", i + 1)
    }
    fn load(&self, i: usize) -> Result<Picture, Problem> {
        Ok(self[i].clone())
    }
}

/// The same frames in another order, and smaller if they would need too much memory.
pub struct Selected<'a, S: Source + ?Sized> {
    pub source: &'a S,
    pub order: Vec<usize>,
    /// the longest side of the pictures
    pub longest: usize,
}

impl<S: Source + ?Sized> Source for Selected<'_, S> {
    fn len(&self) -> usize {
        self.order.len()
    }
    fn name(&self, i: usize) -> String {
        self.source.name(self.order[i])
    }
    fn load(&self, i: usize) -> Result<Picture, Problem> {
        let picture = self.source.load(self.order[i])?;
        let (w, h) = picture.size();
        if w.max(h) <= self.longest {
            return Ok(picture);
        }
        let factor = self.longest as f64 / w.max(h) as f64;
        let size = |n: usize| ((n as f64 * factor).round() as usize).max(1);
        let small = resize::resize(&picture.numbers(), size(w), size(h));
        Ok(Picture { exif: picture.exif, ..Picture::from_numbers(&small, picture.profile) })
    }
}

/// What is being done at the moment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Align,
    Depth,
    Fuse,
    Refine,
}

/// Tells how far the work is, and is asked whether to go on.
pub struct Monitor<'a> {
    /// gets the stage and the finished part of the whole work from 0 to 1
    pub report: &'a (dyn Fn(Stage, f32) + Sync),
    pub cancel: &'a AtomicBool,
}

impl Monitor<'_> {
    fn step(&self, stage: Stage, done: f32) -> Result<(), Problem> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err(Problem::Cancelled);
        }
        // how much of the time every stage takes, roughly
        let (from, part) = match stage {
            Stage::Align => (0.0, 0.2),
            Stage::Depth => (0.2, 0.25),
            Stage::Fuse => (0.45, 0.25),
            Stage::Refine => (0.7, 0.3),
        };
        (self.report)(stage, from + part * done.clamp(0.0, 1.0));
        Ok(())
    }
}

/// What was done with the details that are missing close to outlines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outlines {
    Added,
    /// nobody wanted it
    Off,
    NoMemory,
    /// the photos do not tell how the lens blurs
    Unclear,
}

/// The finished picture and what is known about it.
pub struct Stacked {
    pub picture: Picture,
    /// the number of the sharpest frame for every pixel, with fractions between two frames
    pub depth: Plane,
    pub check: Check,
    pub alignment: Alignment,
    pub outlines: Outlines,
    pub names: Vec<String>,
    pub options: Options,
    /// what has put the colours right, if anything
    pub card: Option<Card>,
}

impl Stacked {
    /// The depth as brightness, from black for the first frame to white for the last one, or as
    /// colours from blue to red.
    pub fn depth_picture(&self, colours: bool) -> Picture {
        let top = (self.names.len().max(2) - 1) as f32;
        let (w, h) = self.depth.size();
        let mut rgb = Rgb::new(w, h, 3);
        rgb.par_rows().for_each(|(y, out)| {
            for (o, d) in out.chunks_exact_mut(3).zip(self.depth.row(y)) {
                let v = d / top;
                o.copy_from_slice(&if colours { color::turbo(v) } else { [v; 3] });
            }
        });
        Picture::from_numbers(&rgb, None)
    }

    /// Everything that is needed to understand later how the picture was made.
    pub fn report(&self) -> Value {
        let a = &self.alignment;
        let frames: Vec<Value> = (0..self.names.len())
            .map(|i| {
                let p = &a.poses[i];
                json!({
                    "name": self.names[i],
                    "used": a.used[i],
                    "pose": p.m,
                    "bend": p.bend,
                    "bend4": p.bend4,
                    "tilt": p.tilt,
                    "lean": p.lean,
                    "scale": p.scale(),
                    "gain": a.gains[i],
                    "correlation": a.correlation[i],
                })
            })
            .collect();
        let (width, height) = self.picture.size();
        json!({
            "program": concat!("Focus Stack Studio ", env!("CARGO_PKG_VERSION")),
            "mode": match self.options.mode { Mode::Balanced => "balanced", Mode::Slices => "slices" },
            "aligned": self.options.align,
            "width": width,
            "height": height,
            "reference": a.reference,
            "lens": a.lens,
            "breathing": a.breathing(),
            "outlines": match self.outlines {
                Outlines::Added => "missing details added",
                Outlines::Off => "off",
                Outlines::NoMemory => "not enough memory",
                Outlines::Unclear => "blur of the lens not clear",
            },
            "pose_unit": "half of the longer side, measured from the middle of the picture",
            "frames": frames,
        })
    }
}

/// Puts the frames together.
pub fn stack(source: &(impl Source + ?Sized), options: Options, monitor: &Monitor) -> Result<Stacked, Problem> {
    let n = source.len();
    if n < 2 {
        return Err(Problem::TooFew(n));
    }
    // the memory is the limit, not the processor: a second thread on the same core only disturbs
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let threads = if threads > 8 { threads / 2 } else { threads };
    let work = || {
        let alignment = align::align(source, options.align, options.ahead, monitor)?;
        let depth = depth::measure(source, &alignment, options.ahead, monitor)?;
        let (picture, outlines) = fuse::fuse(source, &alignment, &depth, options, monitor)?;
        Ok((alignment, depth, picture, outlines))
    };
    let (alignment, depth, picture, outlines) = match rayon::ThreadPoolBuilder::new().num_threads(threads).build() {
        Ok(pool) => pool.install(work)?,
        Err(_) => work()?,
    };
    let names = (0..n).map(|i| source.name(i)).collect();
    Ok(Stacked { picture, depth: depth.map, check: depth.check, alignment, outlines, names, options, card: None })
}

/// Loads frames ahead of the work with them, in their order.
fn each_frame(
    source: &(impl Source + ?Sized),
    frames: &[usize],
    ahead: usize,
    mut work: impl FnMut(usize, usize, Picture) -> Result<(), Problem>,
) -> Result<(), Problem> {
    let loaders = ahead.clamp(1, frames.len().max(1));
    std::thread::scope(|scope| {
        let queues: Vec<_> = (0..loaders)
            .map(|k| {
                let (send, receive) = sync_channel(0);
                scope.spawn(move || {
                    for i in frames.iter().skip(k).step_by(loaders) {
                        // the other side is gone when the work was stopped
                        if send.send(source.load(*i)).is_err() {
                            break;
                        }
                    }
                });
                receive
            })
            .collect();
        for (k, i) in frames.iter().enumerate() {
            let picture = queues[k % loaders].recv().map_err(|_| Problem::Read {
                name: source.name(*i),
                cause: "the program could not load it".into(),
            })??;
            work(k, *i, picture)?;
        }
        Ok(())
    })
}

/// Puts a frame onto the reference. Also tells where the frame has something to show.
fn register(picture: &Picture, alignment: &Alignment, i: usize) -> (Rgb, Plane) {
    let pose: &Pose = &alignment.poses[i];
    warp_picture(&picture.numbers(), pose, alignment.gains[i], 6.0)
}

/// A single frame as it lies on the reference, and where it shows something.
pub fn frame(source: &(impl Source + ?Sized), alignment: &Alignment, i: usize) -> Result<(Picture, Plane), Problem> {
    let picture = source.load(i)?;
    if picture.size() != (alignment.width, alignment.height) {
        let expected = (alignment.width, alignment.height);
        return Err(Problem::Size { name: source.name(i), size: picture.size(), expected });
    }
    let (rgb, cover) = register(&picture, alignment, i);
    Ok((Picture::from_numbers(&rgb, picture.profile), cover))
}

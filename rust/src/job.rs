//! One order from the files to the finished picture: used by the window, by many stacks one after
//! the other, and by the command line.

use crate::card::Card;
use crate::memory;
use crate::picture::Picture;
use crate::problem::Problem;
use crate::profile::Space;
use crate::retouch::Layer;
use crate::stack::{Mode, Monitor, Options, Outlines, Source, Stacked, frame, stack};
use std::path::PathBuf;

/// Files whose raw photos are developed to a certain space of colours.
#[derive(Clone, Debug)]
pub struct Photos {
    pub files: Vec<PathBuf>,
    pub space: Space,
}

impl Source for Photos {
    fn len(&self) -> usize {
        self.files.len()
    }
    fn name(&self, i: usize) -> String {
        self.files.as_slice().name(i)
    }
    fn load(&self, i: usize) -> Result<Picture, Problem> {
        Picture::read_as(&self.files[i], self.space)
    }
}

#[derive(Clone, Debug)]
pub struct Job {
    pub photos: Photos,
    pub mode: Mode,
    pub align: bool,
    /// whether details that are missing close to outlines are added
    pub refine: bool,
    /// how many photos are read at the same time, `None` to look how much memory is free
    pub ahead: Option<usize>,
    /// puts the colours right
    pub card: Option<Card>,
}

impl Job {
    pub fn run(&self, monitor: &Monitor) -> Result<Stacked, Problem> {
        let n = self.photos.files.len();
        if n < 2 {
            return Err(Problem::TooFew(n));
        }
        let size = Picture::size_of(&self.photos.files[0])?;
        let (ahead, refine) = match self.ahead {
            Some(ahead) => (ahead, self.refine && memory::refines(size, n, ahead, memory::free(), 0.8)),
            None => memory::plan(size, n, self.refine, memory::free())?,
        };
        let mut done = stack(&self.photos, Options { mode: self.mode, align: self.align, refine, ahead }, monitor)?;
        if self.refine && !refine {
            done.outlines = Outlines::NoMemory;
        }
        if let Some(card) = &self.card {
            let picture = &mut done.picture;
            if card.apply(&mut picture.pixels, picture.profile.as_deref()) {
                done.card = Some(card.clone());
            }
        }
        Ok(done)
    }
}

/// One of the photos as it lies on the finished picture, with the same brightness and colours.
pub fn layer(photos: &Photos, stacked: &Stacked, i: usize) -> Result<Layer, Problem> {
    let (picture, cover) = frame(photos, &stacked.alignment, i)?;
    let mut pixels = picture.pixels;
    if let Some(card) = &stacked.card {
        card.apply(&mut pixels, picture.profile.as_deref());
    }
    Ok(Layer { pixels, covered: cover.data.iter().map(|c| *c > 0.98).collect() })
}

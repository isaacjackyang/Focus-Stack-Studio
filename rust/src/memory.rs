//! How much memory a stack needs and how much there is.

use crate::problem::Problem;

/// So many bytes every pixel of a frame needs at most while it is stacked, those of every further
/// frame, and those of every frame that is loaded at the same time.
const WORK: f64 = 118.0;
const FRAME: f64 = 1.0;
const LOAD: f64 = 17.0;
/// What every pixel needs on top of that while missing details are added close to outlines.
const REFINE: f64 = 70.0;
/// More frames at the same time make nothing faster.
pub const MOST_AHEAD: usize = 4;

/// The free memory of the computer in bytes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Free {
    /// in the memory itself
    pub fast: f64,
    /// with the part of the disk that the system uses as memory: more than this is not possible
    pub all: f64,
}

pub fn need(size: (usize, usize), frames: usize, ahead: usize) -> f64 {
    size.0 as f64 * size.1 as f64 * (WORK + FRAME * frames as f64 + LOAD * ahead as f64)
}

#[cfg(all(windows, feature = "desktop"))]
pub fn free() -> Option<Free> {
    use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut status = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    // SAFETY: the structure tells its own size, as the function expects it
    unsafe { GlobalMemoryStatusEx(&mut status) }.ok()?;
    Some(Free { fast: status.ullAvailPhys as f64, all: status.ullAvailPageFile as f64 })
}

#[cfg(not(all(windows, feature = "desktop")))]
pub fn free() -> Option<Free> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let read = |name: &str| -> Option<f64> {
        let line = info.lines().find_map(|l| l.strip_prefix(name))?;
        Some(line.trim_start_matches(':').trim().trim_end_matches("kB").trim().parse::<f64>().ok()? * 1024.0)
    };
    let fast = read("MemAvailable")?;
    Some(Free { fast, all: fast + read("SwapFree").unwrap_or(0.0) })
}

/// Whether a `share` of the fast memory is enough to add missing details close to outlines.
pub fn refines(size: (usize, usize), frames: usize, ahead: usize, free: Option<Free>, share: f64) -> bool {
    let more = size.0 as f64 * size.1 as f64 * REFINE;
    free.is_none_or(|f| need(size, frames, ahead) + more < share * f.fast)
}

/// How many frames to load at the same time, so that the computer does not start to use its disk,
/// and whether there is room to add details close to outlines, if that is wanted.
/// A program that asks for more memory than there is ends at once: that is refused before.
pub fn plan(size: (usize, usize), frames: usize, refine: bool, free: Option<Free>) -> Result<(usize, bool), Problem> {
    let Some(free) = free else { return Ok((MOST_AHEAD, refine)) };
    let least = need(size, frames, 1);
    if least > 0.9 * free.all {
        let tenths = |v: f64| (v / 1e8).ceil() as u32;
        return Err(Problem::Memory { need: tenths(least), free: tenths(free.all) });
    }
    let refine = refine && refines(size, frames, 1, Some(free), 0.8);
    let fits = |ahead: &usize| {
        if refine { refines(size, frames, *ahead, Some(free), 0.8) } else { need(size, frames, *ahead) < 0.8 * free.fast }
    };
    Ok(((1..=MOST_AHEAD).rev().find(fits).unwrap_or(1), refine))
}

/// The longest side the frames can have if only a `share` of the fast memory may be used.
pub fn longest(size: (usize, usize), frames: usize, free: Option<Free>, share: f64) -> usize {
    let factor = free.map_or(1.0, |f| (f.fast * share / need(size, frames, 1)).sqrt().min(1.0));
    ((size.0.max(size.1) as f64 * factor) as usize).max(1024)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_fewer_frames_if_the_memory_is_short() {
        let gb = |fast: f64, all: f64| Some(Free { fast: fast * 1e9, all: all * 1e9 });
        let size = (4000, 3000);
        assert_eq!(plan(size, 12, true, gb(16.0, 30.0)), Ok((4, true)));
        assert_eq!(plan(size, 12, false, gb(2.8, 30.0)), Ok((3, false)));
        // the details close to outlines are more important than speed
        assert_eq!(plan(size, 12, true, gb(3.4, 30.0)), Ok((1, true)));
        assert_eq!(plan(size, 12, true, gb(2.8, 30.0)), Ok((3, false)));
        // slow, but possible
        assert_eq!(plan(size, 12, true, gb(1.0, 30.0)), Ok((1, false)));
        assert_eq!(plan(size, 12, true, gb(1.0, 1.5)), Err(Problem::Memory { need: 18, free: 15 }));
        assert_eq!(plan(size, 12, true, None), Ok((4, true)));
        assert!(free().is_none_or(|f| f.fast > 1e6 && f.all >= 1e6));
    }

    #[test]
    fn large_photos_are_made_smaller_only_if_the_memory_is_short() {
        let gb = |v: f64| Some(Free { fast: v * 1e9, all: v * 1e9 });
        let size = (4080, 3072);
        assert_eq!(longest(size, 14, None, 0.6), 4080);
        assert_eq!(longest(size, 14, gb(6.0), 0.6), 4080);
        let small = longest(size, 14, gb(1.5), 0.6);
        assert!((2000..3000).contains(&small), "{small}");
        assert_eq!(longest(size, 14, gb(0.001), 0.6), 1024);
    }
}

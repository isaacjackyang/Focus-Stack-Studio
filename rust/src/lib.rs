//! Focus stacking: takes photos with different focus and makes one that is sharp everywhere.

pub mod batch;
#[cfg(feature = "brands")]
pub mod brands;
#[cfg(feature = "desktop")]
pub mod camera;
pub mod card;
pub mod cv;
pub mod dng;
pub mod exif;
pub mod finish;
#[cfg(feature = "desktop")]
pub mod gui;
pub mod job;
pub mod memory;
pub mod picture;
pub mod problem;
pub mod profile;
pub mod retouch;
pub mod save;
pub mod stack;
pub mod tiff;

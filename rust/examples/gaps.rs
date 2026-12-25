//! Tells where photos are missing in a focus series: `gaps PLACE=FILE…`
use focus_stack_studio::stack::{Monitor, gaps};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

fn main() {
    let mut places: Vec<f32> = vec![];
    let mut files: Vec<PathBuf> = vec![];
    for arg in std::env::args().skip(1) {
        let (place, file) = arg.split_once('=').expect("PLACE=FILE");
        places.push(place.parse().expect("a number"));
        files.push(file.into());
    }
    let monitor = Monitor { report: &|_, _| {}, cancel: &AtomicBool::new(false) };
    let start = std::time::Instant::now();
    match gaps(files.as_slice(), &places, 4, &monitor) {
        Ok(found) => println!("{found:?} in {:.1} s", start.elapsed().as_secs_f32()),
        Err(problem) => println!("{problem}"),
    }
}

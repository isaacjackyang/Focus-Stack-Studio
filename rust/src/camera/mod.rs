//! The camera: shows what it sees, moves its focus and takes the photos.
//!
//! A thread of its own talks to the camera, because every answer of a camera can take long.

mod demo;
pub mod plan;
#[cfg(windows)]
mod windows;

use crate::cv::{Mat, Rgb};
use crate::picture::Picture;
use crate::problem::Problem;
use crate::stack::{Monitor, gaps};
use plan::Sweep;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Device {
    pub name: String,
    pub id: String,
}

/// Where the focus can be set to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FocusRange {
    pub min: i32,
    pub max: i32,
    pub step: i32,
    pub now: i32,
    pub auto: bool,
}

impl FocusRange {
    /// The number for a place from 0 (far) to 1 (near).
    pub fn at(&self, place: f32) -> i32 {
        let steps = ((self.max - self.min) as f32 * place.clamp(0.0, 1.0) / self.step as f32).round() as i32;
        (self.min + steps * self.step).min(self.max)
    }

    pub fn steps(&self) -> i32 {
        (self.max - self.min) / self.step
    }
}

trait Camera {
    /// Waits for the next image.
    fn frame(&mut self) -> Result<Mat<u8>, Problem>;
    fn focus(&self) -> Option<FocusRange>;
    fn set_focus(&mut self, value: i32) -> bool;
    /// Fixes the brightness and the colours.
    fn hold(&mut self);
    /// Sets everything as it was before.
    fn release(&mut self);
}

const DEMO: &str = "demo";

fn devices(demo: bool) -> Vec<Device> {
    #[cfg(windows)]
    let mut found = self::windows::devices();
    #[cfg(not(windows))]
    let mut found = vec![];
    if demo {
        found.push(Device { name: "模擬相機 Demo camera".into(), id: DEMO.into() });
    }
    found
}

/// The cameras of this computer.
pub fn list() -> Result<Vec<Device>, Problem> {
    #[cfg(windows)]
    self::windows::start()?;
    Ok(devices(false))
}

fn open(id: &str) -> Result<Box<dyn Camera>, Problem> {
    if id == DEMO {
        return Ok(Box::new(demo::Demo::new()));
    }
    #[cfg(windows)]
    return Ok(Box::new(self::windows::Webcam::open(id)?));
    #[cfg(not(windows))]
    Err(Problem::NoCamera)
}

/// Photos in a folder that only exists as long as they are needed.
#[derive(Debug)]
pub struct Shots {
    folder: PathBuf,
    pub files: Vec<PathBuf>,
}

impl Shots {
    fn new() -> std::io::Result<Self> {
        static NUMBER: AtomicU64 = AtomicU64::new(0);
        let name = format!("focus-stack-studio-{}-{}", std::process::id(), NUMBER.fetch_add(1, Ordering::Relaxed));
        let folder = std::env::temp_dir().join(name);
        // must be new: the folder gets deleted at the end
        std::fs::create_dir(&folder)?;
        Ok(Shots { folder, files: vec![] })
    }

    fn add(&mut self, picture: &Picture) -> Result<(), Problem> {
        let path = self.folder.join(format!("frame_{:02}.tif", self.files.len() + 1));
        picture.write(&path)?;
        self.files.push(path);
        Ok(())
    }

    /// Puts the photos and their names into the order of the focus.
    fn arrange(&mut self, places: &[f32]) -> std::io::Result<()> {
        let mut order: Vec<usize> = (0..self.files.len()).collect();
        order.sort_by(|a, b| places[*a].total_cmp(&places[*b]));
        // the first names are only for a moment: the right ones may still be in use
        for (new, old) in order.iter().enumerate() {
            let path = self.folder.join(format!("new_{new}.tif"));
            std::fs::rename(&self.files[*old], &path)?;
            self.files[*old] = path;
        }
        self.files = order.iter().map(|i| self.files[*i].clone()).collect();
        for (i, file) in self.files.iter_mut().enumerate() {
            let path = self.folder.join(format!("frame_{:02}.tif", i + 1));
            std::fs::rename(&*file, &path)?;
            *file = path;
        }
        Ok(())
    }

    /// Copies the photos to a folder that the user keeps.
    pub fn keep(&self, folder: &Path) -> Result<(), Problem> {
        let copy = || -> std::io::Result<()> {
            std::fs::create_dir_all(folder)?;
            for file in &self.files {
                std::fs::copy(file, folder.join(file.file_name().unwrap_or_default()))?;
            }
            Ok(())
        };
        copy().map_err(|e| Problem::Write { name: folder.display().to_string(), cause: e.to_string() })
    }
}

impl Drop for Shots {
    fn drop(&mut self) {
        for file in &self.files {
            let _ = std::fs::remove_file(file);
        }
        // also when a photo could not be written completely; only empties what was made here
        let _ = std::fs::remove_dir(&self.folder);
    }
}

/// What the camera is doing.
#[derive(Clone, Debug, PartialEq)]
pub enum Work {
    /// looks for cameras
    Search,
    Opening,
    /// shows a preview
    Watch,
    /// tries out the focus
    Scout {
        done: usize,
        of: usize,
    },
    Shoot {
        done: usize,
        of: usize,
    },
    /// looks whether photos are missing
    Check,
    /// no camera, or it does not work
    Idle,
}

/// What is known about the camera at the moment.
#[derive(Clone)]
pub struct State {
    pub devices: Vec<Device>,
    pub selected: Option<String>,
    pub focus: Option<FocusRange>,
    pub work: Work,
    pub problem: Option<Problem>,
    /// what the camera sees, with a number that changes with every image
    pub image: Option<(u64, Arc<Mat<u8>>)>,
    /// the full size of the images
    pub size: (usize, usize),
    pub last_image: Instant,
}

enum Order {
    Select(String),
    Focus(f32),
    Shoot(Option<Sweep>, bool),
    Quit,
}

/// The photos that were taken and how.
pub type Taken = Result<(Shots, Sweep), Problem>;

pub struct Service {
    state: Arc<Mutex<State>>,
    orders: Sender<Order>,
    taken: Receiver<Taken>,
    cancel: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    demo: bool,
    wake: Arc<dyn Fn() + Send + Sync>,
}

impl Service {
    /// Starts looking for cameras. `wake` is called when there is something new.
    pub fn new(demo: bool, wake: impl Fn() + Send + Sync + 'static) -> Self {
        Self::start(demo, Arc::new(wake), None, None)
    }

    fn start(
        demo: bool,
        wake: Arc<dyn Fn() + Send + Sync>,
        before: Option<JoinHandle<()>>,
        selected: Option<String>,
    ) -> Self {
        let state = Arc::new(Mutex::new(State {
            devices: vec![],
            selected,
            focus: None,
            work: Work::Search,
            problem: None,
            image: None,
            size: (0, 0),
            last_image: Instant::now(),
        }));
        let (orders, receive) = channel();
        let (send, taken) = channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let worker =
            Worker { state: state.clone(), orders: receive, taken: send, cancel: cancel.clone(), wake: wake.clone(), next: 0 };
        let thread = std::thread::spawn(move || {
            // two threads cannot have the same camera, but one that is stuck must not block forever
            let begin = Instant::now();
            while before.as_ref().is_some_and(|b| !b.is_finished()) && begin.elapsed() < Duration::from_secs(3) {
                std::thread::sleep(Duration::from_millis(20));
            }
            worker.run(demo);
        });
        Service { state, orders, taken, cancel, thread: Some(thread), demo, wake }
    }

    pub fn state(&self) -> State {
        self.state.lock().unwrap().clone()
    }

    /// Looks for cameras again and opens the chosen one anew.
    pub fn search_again(&mut self) {
        self.stop();
        let selected = self.state().selected;
        *self = Service::start(self.demo, self.wake.clone(), self.thread.take(), selected);
    }

    pub fn select(&self, id: &str) {
        self.order(Order::Select(id.into()));
    }

    /// Shows the preview with this focus, from 0 (far) to 1 (near).
    pub fn focus(&self, place: f32) {
        self.order(Order::Focus(place));
    }

    /// Takes the photos. Without a sweep the program chooses one itself. With `fill` it takes
    /// further photos between two others where a place would be sharper.
    pub fn shoot(&self, sweep: Option<Sweep>, fill: bool) {
        self.cancel.store(false, Ordering::Relaxed);
        self.order(Order::Shoot(sweep, fill));
    }

    /// Stops taking photos.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    /// The photos, as soon as they are finished.
    pub fn taken(&self) -> Option<Taken> {
        self.taken.try_recv().ok()
    }

    fn order(&self, order: Order) {
        // fails only if the thread has ended, then the state tells why
        let _ = self.orders.send(order);
    }

    fn stop(&self) {
        self.cancel();
        self.order(Order::Quit);
    }
}

impl Drop for Service {
    fn drop(&mut self) {
        self.stop();
        // the camera gets its settings back before the program ends
        if let Some(thread) = self.thread.take() {
            let begin = Instant::now();
            while !thread.is_finished() && begin.elapsed() < Duration::from_secs(2) {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }
}

/// So many photos are taken afterwards at most.
const MORE: usize = 8;

fn wait_from(name: &str, usual: u64) -> Duration {
    Duration::from_millis(std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(usual))
}

struct Worker {
    state: Arc<Mutex<State>>,
    orders: Receiver<Order>,
    taken: Sender<Taken>,
    cancel: Arc<AtomicBool>,
    wake: Arc<dyn Fn() + Send + Sync>,
    next: u64,
}

impl Worker {
    fn change(&self, f: impl FnOnce(&mut State)) {
        f(&mut self.state.lock().unwrap());
        (self.wake)();
    }

    fn run(mut self, demo: bool) {
        #[cfg(windows)]
        if let Err(problem) = self::windows::start() {
            return self.change(|s| (s.work, s.problem) = (Work::Idle, Some(problem)));
        }
        let found = devices(demo);
        let mut wanted = None;
        self.change(|s| {
            let still = s.selected.take().filter(|id| found.iter().any(|d| d.id == *id));
            // a real camera comes before the simulated one
            wanted = still.or(found.first().map(|d| d.id.clone()));
            s.selected = wanted.clone();
            s.devices = found;
            if wanted.is_none() {
                (s.work, s.problem) = (Work::Idle, Some(Problem::NoCamera));
            }
        });
        let mut camera: Option<Box<dyn Camera>> = None;
        loop {
            if let Some(id) = wanted.take() {
                // the old camera is closed before the new one is opened
                drop(camera.take());
                self.change(|s| {
                    (s.work, s.problem, s.image, s.focus) = (Work::Opening, None, None, None);
                    s.selected = Some(id.clone());
                });
                match open(&id).and_then(|mut c| c.frame().map(|image| (c, image))) {
                    Ok((c, image)) => {
                        let focus = c.focus();
                        self.change(|s| (s.work, s.focus) = (Work::Watch, focus));
                        self.show(image);
                        camera = Some(c);
                    }
                    Err(problem) => self.change(|s| (s.work, s.problem) = (Work::Idle, Some(problem))),
                }
            }
            let order = match &mut camera {
                None => match self.orders.recv() {
                    Ok(order) => Some(order),
                    Err(_) => return,
                },
                Some(c) => {
                    match c.frame() {
                        Ok(image) => self.show(image),
                        Err(problem) => {
                            camera = None;
                            self.change(|s| (s.work, s.problem) = (Work::Idle, Some(problem)));
                            continue;
                        }
                    }
                    self.orders.try_recv().ok()
                }
            };
            // only the newest place of a slider matters
            let mut place = None;
            let mut order = order;
            while let Some(Order::Focus(p)) = order {
                place = Some(p);
                order = self.orders.try_recv().ok();
            }
            if let (Some(place), Some(c)) = (place, &mut camera)
                && let Some(range) = c.focus()
            {
                c.set_focus(range.at(place));
            }
            match order {
                Some(Order::Quit) => return,
                Some(Order::Select(id)) => wanted = Some(id),
                Some(Order::Shoot(sweep, fill)) => {
                    let result = match &mut camera {
                        Some(c) => {
                            let result = self.shoot(c.as_mut(), sweep, fill);
                            c.release();
                            result
                        }
                        None => Err(Problem::NoCamera),
                    };
                    let lost = matches!(result, Err(Problem::CameraLost(_)));
                    if lost {
                        camera = None;
                    }
                    let _ = self.taken.send(result);
                    self.change(|s| s.work = if lost { Work::Idle } else { Work::Watch });
                }
                _ => {}
            }
        }
    }

    fn show(&mut self, image: Mat<u8>) {
        self.next += 1;
        let next = self.next;
        self.change(|s| {
            s.size = image.size();
            s.image = Some((next, Arc::new(image)));
            s.last_image = Instant::now();
        });
    }

    fn go_on(&self) -> Result<(), Problem> {
        if self.cancel.load(Ordering::Relaxed) { Err(Problem::Cancelled) } else { Ok(()) }
    }

    /// Moves the focus and waits until the lens stands still.
    fn settle(&mut self, camera: &mut dyn Camera, value: i32, wait: Duration, skip: usize) -> Result<(), Problem> {
        if !camera.set_focus(value) {
            return Err(Problem::NoFocus);
        }
        let begin = Instant::now();
        let mut seen = 0;
        while begin.elapsed() < wait || seen < skip {
            self.go_on()?;
            // images that were on their way while the lens moved
            let image = camera.frame()?;
            self.show(image);
            seen += 1;
        }
        Ok(())
    }

    fn shoot(&mut self, camera: &mut dyn Camera, sweep: Option<Sweep>, fill: bool) -> Taken {
        let range = camera.focus().ok_or(Problem::NoFocus)?;
        let failed = |e: std::io::Error| Problem::Write {
            name: std::env::temp_dir().display().to_string(),
            cause: e.to_string(),
        };
        let mut shots = Shots::new().map_err(failed)?;
        camera.hold();
        let sweep = match sweep {
            Some(sweep) => sweep,
            None => self.scout(camera, &range)?,
        };
        let mut positions = sweep.positions();
        let wait = wait_from("FOCUS_STACK_CAPTURE_SETTLE_MS", 320);
        let skip = wait_from("FOCUS_STACK_SETTLE_FRAME_DISCARD_COUNT", 4).as_millis() as usize;
        for (i, place) in positions.iter().enumerate() {
            self.change(|s| s.work = Work::Shoot { done: i, of: positions.len() });
            // the first way is the longest one
            let wait = if i == 0 { wait * 2 } else { wait };
            self.settle(camera, range.at(*place), wait, skip)?;
            shots.add(&self.photo(camera)?)?;
        }
        if fill {
            self.change(|s| s.work = Work::Check);
            let monitor = Monitor { report: &|_, _| {}, cancel: &self.cancel.clone() };
            // the photos are fine as they are if this does not work
            let more = match gaps(shots.files.as_slice(), &positions, MORE.min(positions.len()), &monitor) {
                Err(Problem::Cancelled) => return Err(Problem::Cancelled),
                found => found.unwrap_or_default(),
            };
            let new: Vec<f32> = more
                .into_iter()
                .filter(|m| positions.iter().all(|p| range.at(*p) != range.at(*m)))
                .collect();
            for (i, place) in new.iter().enumerate() {
                self.change(|s| s.work = Work::Shoot { done: positions.len(), of: positions.len() + new.len() - i });
                self.settle(camera, range.at(*place), if i == 0 { wait * 2 } else { wait }, skip)?;
                shots.add(&self.photo(camera)?)?;
                positions.push(*place);
            }
            if !new.is_empty() {
                shots.arrange(&positions).map_err(failed)?;
            }
        }
        self.change(|s| s.work = Work::Shoot { done: positions.len(), of: positions.len() });
        Ok((shots, sweep))
    }

    /// The mean of four images has half of the noise, and finer steps than the 8 bit of one image.
    fn photo(&mut self, camera: &mut dyn Camera) -> Result<Picture, Problem> {
        const IMAGES: usize = 4;
        let mut sum: Option<Rgb> = None;
        for _ in 0..IMAGES {
            self.go_on()?;
            let image = camera.frame()?;
            match &mut sum {
                None => sum = Some(image.map(f32::from)),
                Some(sum) if sum.size() == image.size() => {
                    for (s, v) in sum.data.iter_mut().zip(&image.data) {
                        *s += f32::from(*v);
                    }
                }
                Some(_) => return Err(Problem::CameraLost("size".into())),
            }
            self.show(image);
        }
        let sum = sum.expect("there are images");
        Ok(Picture::from_numbers(&sum.map(|v| v / (IMAGES as f32 * 255.0)), None))
    }

    /// Tries out the whole range to find where something gets sharp.
    fn scout(&mut self, camera: &mut dyn Camera, range: &FocusRange) -> Result<Sweep, Problem> {
        let n = plan::SAMPLES.min(range.steps() as usize + 1).max(2);
        let wait = wait_from("FOCUS_STACK_SETTLE_MS", 180);
        let mut samples = vec![];
        for i in 0..n {
            self.change(|s| s.work = Work::Scout { done: i, of: n });
            let wait = if i == 0 { wait * 3 } else { wait };
            self.settle(camera, range.at(i as f32 / (n - 1) as f32), wait, 2)?;
            let image = camera.frame()?;
            samples.push(plan::sharpness(&image));
            self.show(image);
        }
        Ok(plan::choose(&samples, range.steps()).unwrap_or(plan::everything(range.steps())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wait(what: &str, limit: u64, mut done: impl FnMut() -> bool) {
        let begin = Instant::now();
        while !done() {
            assert!(begin.elapsed() < Duration::from_secs(limit), "{what}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn demo() -> Service {
        let service = Service::new(true, || {});
        service.select(DEMO);
        wait("a preview", 20, || {
            let s = service.state();
            s.selected.as_deref() == Some(DEMO) && s.work == Work::Watch && s.image.is_some()
        });
        service
    }

    #[test]
    fn places_of_the_focus_fit_to_the_steps() {
        let range = FocusRange { min: 10, max: 250, step: 5, now: 0, auto: true };
        assert_eq!([0.0, 0.5, 0.503, 1.0, 7.0].map(|p| range.at(p)), [10, 130, 130, 250, 250]);
        assert_eq!(range.steps(), 48);
    }

    #[test]
    fn takes_photos_and_cleans_up() {
        let service = demo();
        service.shoot(Some(Sweep { start: 0.1, end: 0.9, count: 3 }), false);
        let mut taken = None;
        wait("three photos", 30, || {
            taken = service.taken();
            taken.is_some()
        });
        let (shots, sweep) = taken.unwrap().unwrap();
        assert_eq!((shots.files.len(), sweep.count), (3, 3));
        let first = Picture::read(&shots.files[0]).unwrap();
        assert_eq!((first.bits, first.size()), (16, service.state().size));
        let folder = shots.folder.clone();
        let kept = folder.with_extension("kept");
        shots.keep(&kept).unwrap();
        assert_eq!(std::fs::read_dir(&kept).unwrap().count(), 3);
        drop(shots);
        assert!(!folder.exists() && kept.exists());
        std::fs::remove_dir_all(&kept).unwrap();
    }

    #[test]
    fn takes_missing_photos_by_itself() {
        let service = demo();
        service.shoot(Some(Sweep { start: 0.15, end: 0.9, count: 4 }), true);
        let mut taken = None;
        wait("the photos", 60, || {
            taken = service.taken();
            taken.is_some()
        });
        let (shots, _) = taken.unwrap().unwrap();
        assert!((5..=8).contains(&shots.files.len()), "{}", shots.files.len());
        // the names follow the focus
        let mut sorted = shots.files.clone();
        crate::picture::sort(&mut sorted);
        assert_eq!(sorted, shots.files);
        let places: Vec<f32> = (0..shots.files.len()).map(|i| i as f32).collect();
        let sharp = |k: usize| plan::sharpness(&Picture::read(&shots.files[k]).unwrap().bytes());
        // the far end of the table is at the top, the near one at the bottom
        let (first, last) = (sharp(0), sharp(places.len() - 1));
        assert!(first[..20].iter().sum::<f32>() > last[..20].iter().sum::<f32>());
        assert!(first[first.len() - 20..].iter().sum::<f32>() < last[last.len() - 20..].iter().sum::<f32>());
    }

    #[test]
    fn taking_photos_can_be_stopped() {
        let service = demo();
        service.shoot(None, false);
        wait("the search for the focus", 20, || matches!(service.state().work, Work::Scout { done: 1.., .. }));
        service.cancel();
        let mut taken = None;
        wait("the end", 10, || {
            taken = service.taken();
            taken.is_some()
        });
        assert_eq!(taken.unwrap().unwrap_err(), Problem::Cancelled);
        wait("the preview again", 10, || service.state().work == Work::Watch);
    }

    #[test]
    fn the_demo_scene_is_found_by_itself() {
        let service = demo();
        service.shoot(None, false);
        let mut taken = None;
        wait("the photos", 90, || {
            taken = service.taken();
            taken.is_some()
        });
        let (shots, sweep) = taken.unwrap().unwrap();
        // the scene lies between 0.15 and 0.9
        assert!(sweep.start < 0.2 && sweep.end > 0.85, "{sweep:?}");
        assert_eq!(shots.files.len(), sweep.count);
    }
}

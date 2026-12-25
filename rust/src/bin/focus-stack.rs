//! Stacks files without a window: for scripts and for measuring the quality.

use clap::{Parser, ValueEnum};
use focus_stack_studio::batch::{Target, find, stack_one};
use focus_stack_studio::card::Card;
use focus_stack_studio::finish::{Corner, Crop, Finish};
use focus_stack_studio::job::{Job, Photos};
use focus_stack_studio::picture::{Picture, photos_in};
use focus_stack_studio::problem::Problem;
use focus_stack_studio::profile::Space;
use focus_stack_studio::save::Output;
use focus_stack_studio::stack::{Mode, Monitor, Outlines};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::AtomicBool;

#[derive(Clone, Copy, ValueEnum)]
enum Way {
    /// most detail and least noise
    Balanced,
    /// cleanest edges
    Slices,
}

#[derive(Clone, Copy, ValueEnum)]
enum Colours {
    /// for every screen and program
    Srgb,
    /// for the screens of phones and good monitors
    P3,
    /// everything a camera can see, for further work with 16 bit
    Prophoto,
}

impl From<Colours> for Space {
    fn from(colours: Colours) -> Self {
        match colours {
            Colours::Srgb => Space::Srgb,
            Colours::P3 => Space::DisplayP3,
            Colours::Prophoto => Space::ProPhoto,
        }
    }
}

/// Makes one picture that is sharp everywhere from photos with different focus.
#[derive(Parser)]
#[command(version)]
struct Args {
    /// The photos in the order of their focus, or a folder with them
    #[arg(required_unless_present = "cameras")]
    images: Vec<PathBuf>,
    /// The result: .tif or .png with 16 bit, or .jpg. With --batch the folder for all results
    #[arg(short, long, required_unless_present = "cameras")]
    output: Option<PathBuf>,
    #[arg(short, long, value_enum, default_value = "balanced")]
    mode: Way,
    /// The photos already lie exactly on each other
    #[arg(long)]
    no_align: bool,
    /// Leaves the places close to outlines as they are: faster
    #[arg(long)]
    no_refine: bool,
    /// Reads one photo after the other: slower, but needs much less memory
    #[arg(long)]
    low_memory: bool,
    /// The colours that raw photos are developed to
    #[arg(long, value_enum, default_value = "srgb")]
    colours: Colours,
    /// Every folder with photos inside of the given ones is a series of its own
    #[arg(long)]
    batch: bool,
    /// Puts the colours right with a profile that the program has saved (JSON)
    #[arg(long, value_name = "FILE")]
    card: Option<PathBuf>,
    /// Keeps only this part of the picture: X,Y,WIDTH,HEIGHT in pixels
    #[arg(long, value_parser = parse_crop, value_name = "X,Y,W,H")]
    crop: Option<Crop>,
    /// So many pixels are one millimetre: draws a scale bar and writes the resolution into the file
    #[arg(long, value_parser = parse_scale, value_name = "PIXELS")]
    per_mm: Option<f64>,
    /// Also writes a map of the depth: black is the first photo, white the last one
    #[arg(long)]
    depth: Option<PathBuf>,
    /// Also writes how the picture was made (JSON)
    #[arg(long)]
    report: Option<PathBuf>,
    /// Only lists the cameras of this computer
    #[arg(long)]
    cameras: bool,
}

fn parse_crop(text: &str) -> Result<Crop, String> {
    let numbers: Vec<usize> = text.split(',').filter_map(|v| v.trim().parse().ok()).collect();
    match numbers[..] {
        [x, y, w, h] if w > 0 && h > 0 => Ok(Crop { x, y, w, h }),
        _ => Err("four numbers are needed: X,Y,WIDTH,HEIGHT".into()),
    }
}

fn parse_scale(text: &str) -> Result<f64, String> {
    text.parse().ok().filter(|v: &f64| v.is_finite() && *v > 0.0).ok_or("a number above 0 is needed".into())
}

/// Stacks many series. One that does not work does not stop the others.
fn run_batch(args: &Args, job: &Job, monitor: &Monitor) -> Result<(), Problem> {
    let target = Target { folder: args.output.clone().unwrap_or_default(), ending: "tif", report: args.report.is_some() };
    let mut last = Ok(());
    for series in args.images.iter().flat_map(|folder| find(folder)) {
        match stack_one(&series, job, &target, monitor) {
            Ok(path) => eprintln!("\r{}: {}", series.name, path.display()),
            Err(problem) => {
                eprintln!("\r{}: {problem}", series.name);
                last = Err(problem);
            }
        }
    }
    last
}

fn files(given: &[PathBuf]) -> Result<Vec<PathBuf>, Problem> {
    let [folder] = given else { return Ok(given.to_vec()) };
    if !folder.is_dir() {
        return Ok(given.to_vec());
    }
    let failed = |e: std::io::Error| Problem::Read { name: folder.display().to_string(), cause: e.to_string() };
    photos_in(folder).map_err(failed)
}

fn run(args: &Args) -> Result<(), Problem> {
    if args.cameras {
        for device in focus_stack_studio::camera::list()? {
            println!("{}", device.name);
        }
        return Ok(());
    }
    let mode = match args.mode {
        Way::Balanced => Mode::Balanced,
        Way::Slices => Mode::Slices,
    };
    let monitor = Monitor {
        report: &|stage, part| eprint!("\r{stage:?} {:3.0} % ", part * 100.0),
        cancel: &AtomicBool::new(false),
    };
    let files = if args.batch { vec![] } else { files(&args.images)? };
    let job = Job {
        photos: Photos { files, space: args.colours.into() },
        mode,
        align: !args.no_align,
        refine: !args.no_refine,
        ahead: args.low_memory.then_some(1),
        card: args.card.as_deref().map(Card::read).transpose()?,
    };
    if args.batch {
        return run_batch(args, &job, &monitor);
    }
    let done = job.run(&monitor)?;
    eprintln!();
    for (used, name) in done.alignment.used.iter().zip(&done.names) {
        if !used {
            eprintln!("\"{name}\" does not fit to the others and was left out");
        }
    }
    match done.outlines {
        Outlines::NoMemory => eprintln!("not enough memory to add details close to outlines"),
        Outlines::Unclear => eprintln!("the blur of the lens is not clear, the outlines stay as they are"),
        Outlines::Added | Outlines::Off => {}
    }
    let finish = Finish { crop: args.crop, per_mm: args.per_mm, bar: args.per_mm.map(|_| Corner::BottomRight) };
    if let Some(path) = &args.output {
        finish.apply(&done.picture).write(path)?;
    }
    if let Some(path) = &args.depth {
        let depth: Picture = finish.cut(&done.depth_picture(false));
        depth.write(path)?;
    }
    if let Some(path) = &args.report {
        let report = Output { stacked: &done, retouch: None, finish, report: true }.report_json();
        std::fs::write(path, format!("{report:#}\n"))
            .map_err(|e| Problem::Write { name: path.display().to_string(), cause: e.to_string() })?;
    }
    Ok(())
}

fn main() -> ExitCode {
    match run(&Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(problem) => {
            eprintln!("\n{problem}");
            ExitCode::FAILURE
        }
    }
}

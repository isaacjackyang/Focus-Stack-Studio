//! The program with the window.
#![windows_subsystem = "windows"]

use clap::Parser;
use focus_stack_studio::gui::{self, Options};
use std::path::PathBuf;

/// Takes photos with different focus, or opens them, and makes one that is sharp everywhere.
#[derive(Parser)]
#[command(version)]
struct Args {
    /// Photos to open
    images: Vec<PathBuf>,
    /// Adds a simulated camera to try the program without a real one
    #[arg(long)]
    demo_camera: bool,
}

fn main() {
    let args = Args::parse();
    let options = Options { demo: args.demo_camera, camera: true, files: args.images };
    if let Err(reason) = gui::run(options) {
        rfd::MessageDialog::new()
            .set_level(rfd::MessageLevel::Error)
            .set_title("Focus Stack Studio")
            .set_description(format!("無法顯示視窗 / Cannot show the window:\n{reason}"))
            .show();
        std::process::exit(1);
    }
}

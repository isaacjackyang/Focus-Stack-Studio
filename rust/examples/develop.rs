//! Develops raw photos without stacking them: `develop [srgb|p3|prophoto] OUT_FOLDER FILES…`
use focus_stack_studio::picture::Picture;
use focus_stack_studio::profile::Space;
use std::path::Path;

fn main() {
    let mut args = std::env::args().skip(1).peekable();
    let space = match args.peek().map(String::as_str) {
        Some("p3") => Space::DisplayP3,
        Some("prophoto") => Space::ProPhoto,
        _ => Space::Srgb,
    };
    args.next_if(|a| ["srgb", "p3", "prophoto"].contains(&a.as_str()));
    let out = args.next().expect("a folder for the results");
    for file in args {
        let path = Path::new(&file);
        let start = std::time::Instant::now();
        match Picture::read_as(path, space) {
            Ok(picture) => {
                let took = start.elapsed().as_secs_f32();
                let name = path.file_stem().unwrap_or_default().to_string_lossy();
                picture.write(&Path::new(&out).join(format!("{name}.tif"))).expect("the result can be written");
                println!("{file}: {:?} in {took:.2} s", picture.size());
            }
            Err(problem) => println!("{problem}"),
        }
    }
}

//! Many series one after the other: every folder is one.

use crate::finish::Finish;
use crate::job::{Job, Photos};
use crate::picture::photos_in;
use crate::problem::Problem;
use crate::save::{Output, free_name};
use crate::stack::Monitor;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Series {
    pub name: String,
    pub files: Vec<PathBuf>,
}

/// The folder for the results that is suggested. It is no series itself.
pub const RESULTS: &str = "focus-stack";

/// The series in a folder: every folder inside of it with at least two photos, also deeper ones, and
/// the folder itself.
pub fn find(folder: &Path) -> Vec<Series> {
    let mut found = vec![];
    look(folder, folder, 0, &mut found);
    found
}

fn look(top: &Path, folder: &Path, depth: usize, found: &mut Vec<Series>) {
    let files = photos_in(folder).unwrap_or_default();
    if files.len() >= 2 {
        // the names of all folders below the first one, so that they stay different
        let below = folder.strip_prefix(top).unwrap_or(Path::new(""));
        let names: Vec<String> = below.iter().map(|p| p.to_string_lossy().into_owned()).collect();
        let own = || folder.file_name().map_or("stack".into(), |n| n.to_string_lossy().into_owned());
        found.push(Series { name: if names.is_empty() { own() } else { names.join("_") }, files });
    }
    if depth >= 4 {
        return;
    }
    let mut inside: Vec<PathBuf> =
        std::fs::read_dir(folder).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    inside.retain(|p| p.file_name().is_some_and(|n| n != RESULTS));
    crate::picture::sort(&mut inside);
    for folder in inside {
        look(top, &folder, depth + 1, found);
    }
}

/// How the results are written.
#[derive(Clone, Debug)]
pub struct Target {
    pub folder: PathBuf,
    /// "tif", "png" or "jpg"
    pub ending: &'static str,
    pub report: bool,
}

/// Stacks one series with the settings of `job` and tells the name of the new file.
pub fn stack_one(series: &Series, job: &Job, target: &Target, monitor: &Monitor) -> Result<PathBuf, Problem> {
    let job = Job { photos: Photos { files: series.files.clone(), space: job.photos.space }, ..job.clone() };
    let stacked = job.run(monitor)?;
    std::fs::create_dir_all(&target.folder)
        .map_err(|e| Problem::Write { name: target.folder.display().to_string(), cause: e.to_string() })?;
    let name = free_name(Some(&target.folder), &series.name);
    let path = target.folder.join(format!("{name}.{}", target.ending));
    Output { stacked: &stacked, retouch: None, finish: Finish::NONE, report: target.report }.write(&path)?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_folder_is_a_series() {
        let top = std::env::temp_dir().join(format!("focus-stack-batch-{}", std::process::id()));
        for (folder, files) in [("coin 2", 3), ("coin 10", 2), ("empty", 0), ("one", 1), ("box/lid", 2), (RESULTS, 4)] {
            let folder = top.join(folder);
            std::fs::create_dir_all(&folder).unwrap();
            (0..files).for_each(|i| std::fs::write(folder.join(format!("{i}.jpg")), b"").unwrap());
            std::fs::write(folder.join("notes.txt"), b"").unwrap();
        }
        let found: Vec<(String, usize)> = find(&top).into_iter().map(|s| (s.name, s.files.len())).collect();
        assert_eq!(found, [("box_lid".into(), 2), ("coin 2".into(), 3), ("coin 10".into(), 2)]);
        let own = find(&top.join("coin 2"));
        assert_eq!((own.len(), own[0].name.as_str()), (1, "coin 2"));
        std::fs::remove_dir_all(&top).unwrap();
    }
}

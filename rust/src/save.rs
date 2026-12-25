//! Writes a finished picture and what belongs to it.

use crate::card::Card;
use crate::finish::Finish;
use crate::picture::{Picture, name_of};
use crate::problem::Problem;
use crate::retouch::Retouch;
use crate::stack::Stacked;
use crate::stack::check::Kind;
use serde_json::json;
use std::path::Path;

pub struct Output<'a> {
    pub stacked: &'a Stacked,
    pub retouch: Option<&'a Retouch>,
    pub finish: Finish,
    /// also the map of the depth, the map of what was painted, and how everything was made
    pub report: bool,
}

impl Output<'_> {
    pub fn write(&self, path: &Path) -> Result<(), Problem> {
        let made = &self.stacked.picture;
        let retouch = self.retouch.filter(|r| r.changed());
        let part = |pixels| Picture { pixels, profile: made.profile.clone(), bits: made.bits, exif: made.exif.clone() };
        match retouch {
            Some(r) => self.finish.apply(&part(r.pixels().clone())),
            None => self.finish.apply(made),
        }
        .write(path)?;
        if !self.report {
            return Ok(());
        }
        let stem = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        let beside = |end: &str| path.with_file_name(format!("{stem}{end}"));
        // the maps lie exactly on the picture, so they are cut in the same way
        self.finish.cut(&self.stacked.depth_picture(false)).write(&beside("_depth.png"))?;
        if let Some(r) = retouch {
            let mask = Picture { pixels: r.mask(), profile: None, bits: 16, exif: None };
            self.finish.cut(&mask).write(&beside("_retouch.png"))?;
        }
        let file = beside(".json");
        std::fs::write(&file, format!("{:#}\n", self.report_json()))
            .map_err(|e| Problem::Write { name: name_of(&file), cause: e.to_string() })
    }

    /// Everything that is needed to understand later how the picture was made.
    pub fn report_json(&self) -> serde_json::Value {
        let mut report = self.stacked.report();
        let names = &self.stacked.names;
        let painted = self.retouch.map(Retouch::used).unwrap_or_default();
        report["retouched"] = painted.iter().map(|(i, n)| json!({ "from": names[*i], "pixels": n })).collect();
        report["crop"] = self.finish.crop.map_or(json!(null), |c| {
            let c = c.within(self.stacked.picture.size());
            json!({ "x": c.x, "y": c.y, "width": c.w, "height": c.h })
        });
        report["pixels_per_mm"] = json!(self.finish.per_mm);
        report["scale_bar"] = json!(self.finish.per_mm.is_some() && self.finish.bar.is_some());
        report["colour_card"] = self.stacked.card.as_ref().map_or(json!(null), Card::to_json);
        let part = |kind: Kind| json!((self.stacked.check.part(kind) * 1e4).round() / 1e4);
        report["check"] = json!({
            "beyond_the_series": part(Kind::Reach),
            "between_two_photos": part(Kind::Gap),
            "moved": part(Kind::Moved),
            "largest": self.stacked.check.spots.iter().take(20).map(|s| json!({
                "kind": match s.kind {
                    Kind::Reach => "beyond_the_series",
                    Kind::Gap => "between_two_photos",
                    Kind::Moved => "moved",
                },
                "x": s.x, "y": s.y, "width": s.w, "height": s.h,
            })).collect::<Vec<_>>(),
        });
        report
    }
}

/// A name that is not used in the folder yet.
pub fn free_name(folder: Option<&Path>, stem: &str) -> String {
    let free = |name: &str| {
        folder.is_none_or(|f| ["tif", "tiff", "png", "jpg", "jpeg"].iter().all(|e| !f.join(format!("{name}.{e}")).exists()))
    };
    std::iter::once(stem.to_string())
        .chain((2..10_000).map(|i| format!("{stem}-{i}")))
        .find(|n| free(n))
        .unwrap_or(stem.into())
}

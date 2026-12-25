//! The finished picture: looking at it, finishing it by hand, and saving it.

use super::look::{self, card, message, name, note, title, wide_button};
use super::relief::Relief;
use super::stage::{self, Canvas, Prepared, Sight, View};
use super::{App, Message};
use crate::camera::Shots;
use crate::finish::{Bar, Corner, Crop, Finish};
use crate::job::{Photos, layer};
use crate::picture::{Picture, name_of};
use crate::problem::{Lang, Problem};
use crate::profile::Screen;
use crate::retouch::{Area, Brush, Layer, Paint, Retouch};
use crate::save::Output;
use crate::stack::check::{Kind, Spot};
use crate::stack::{Outlines, Stacked};
use eframe::egui::{
    self, Align2, Color32, ColorImage, FontId, Key, Modifiers, PointerButton, Pos2, Rect, RichText, Stroke, StrokeKind,
    TextureHandle, TextureOptions, Ui, Vec2, pos2, vec2,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// What is shown of the finished picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Picture,
    Depth,
    Check,
    Relief,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tool {
    Brush,
    Crop,
    Scale,
}

/// A result with everything the screen needs.
pub struct Finished {
    pub stacked: Stacked,
    pub photos: Photos,
    pub shots: Option<Shots>,
    pub picture: Prepared,
    pub depth: Prepared,
    pub seconds: f32,
}

/// A photo to paint from.
struct Slot {
    photo: usize,
    layer: Arc<Layer>,
    canvas: Canvas,
}

/// Everything about painting by hand.
struct Painting {
    /// shared with the thread that saves the picture; nothing can be painted meanwhile
    retouch: Arc<Retouch>,
    screen: Screen,
    radius: f32,
    /// how soft the border of the brush is, from 0 to 1
    soft: f32,
    /// takes away what was painted
    erase: bool,
    photo: usize,
    /// the photos that were used last, the newest one at the end
    slots: Vec<Slot>,
    loading: Option<usize>,
    down: bool,
}

/// Photos in memory at the same time.
const SLOTS: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Ratio {
    Free,
    Picture,
    Is(f32),
}

pub struct Shown {
    pub stacked: Arc<Stacked>,
    pub photos: Photos,
    pub shots: Option<Arc<Shots>>,
    picture: Canvas,
    depth: Canvas,
    /// the places that deserve a look, as colours
    marks: TextureHandle,
    relief: Relief,
    seconds: f32,
    pub saved: Option<PathBuf>,
    pub side: Side,
    pub view: View,
    pub tool: Option<Tool>,
    /// the place that was chosen in the list
    spot: Option<usize>,
    painting: Option<Painting>,
    pub finish: Finish,
    ratio: Ratio,
    /// what is being moved: which edge, and the frame and the pointer in the beginning
    grip: Option<([i8; 2], Rect, Pos2)>,
    /// a line of known length on the picture
    line: Option<[Pos2; 2]>,
    /// the end of the line that is being moved
    end: Option<usize>,
    length: f64,
    /// where the picture is shown, and the pixels of the screen for one point
    area: Option<(Rect, f32)>,
}

fn mark_colour(kind: Kind) -> Color32 {
    match kind {
        Kind::Reach => Color32::from_rgb(0xFF, 0x9F, 0x40),
        Kind::Gap => Color32::from_rgb(0x5B, 0xC8, 0xFF),
        Kind::Moved => Color32::from_rgb(0xFF, 0x5C, 0xC8),
    }
}

fn mark_name(kind: Kind, lang: Lang) -> &'static str {
    match kind {
        Kind::Reach => lang.pick("沒有照片對到焦", "Not in focus in any photo"),
        Kind::Gap => lang.pick("兩張之間差太遠", "Too far between two photos"),
        Kind::Moved => lang.pick("拍攝時移動過", "Something moved"),
    }
}

fn load_marks(ctx: &egui::Context, stacked: &Stacked) -> TextureHandle {
    let c = &stacked.check;
    let pixels = c.kinds.iter().map(|k| k.map_or(Color32::TRANSPARENT, |k| mark_colour(k).gamma_multiply(0.45))).collect();
    ctx.load_texture("marks", ColorImage::new([c.w.max(1), c.h.max(1)], pixels), TextureOptions::NEAREST)
}

fn frame_of(crop: Crop) -> Rect {
    Rect::from_min_size(pos2(crop.x as f32, crop.y as f32), vec2(crop.w as f32, crop.h as f32))
}

fn crop_of(r: Rect, size: Vec2) -> Crop {
    let whole = |v: f32| v.round().max(0.0) as usize;
    Crop { x: whole(r.min.x), y: whole(r.min.y), w: whole(r.width()), h: whole(r.height()) }
        .within((size.x as usize, size.y as usize))
}

/// The frame after one of its edges (or all of it) was moved. `grip` tells for both directions
/// whether the first edge (-1), the last one (1) or none (0) is held.
fn moved(from: Rect, grip: [i8; 2], by: Vec2, ratio: Option<f32>, size: Vec2) -> Rect {
    const LEAST: f32 = 32.0;
    if grip == [0, 0] {
        let by = by.clamp(-from.min.to_vec2(), size - from.max.to_vec2());
        return from.translate(by);
    }
    let (mut low, mut high) = (from.min.to_vec2(), from.max.to_vec2());
    for k in 0..2 {
        let least = LEAST.min(size[k]);
        match grip[k] {
            -1 => low[k] = (low[k] + by[k]).clamp(0.0, high[k] - least),
            1 => high[k] = (high[k] + by[k]).clamp(low[k] + least, size[k]),
            _ => {}
        }
    }
    let Some(ratio) = ratio else { return Rect::from_min_max(low.to_pos2(), high.to_pos2()) };
    // the side that is not moved follows, and the place that is not moved stays
    let wide = high - low;
    let mut wanted = if grip[0] != 0 { vec2(wide.x, wide.x / ratio) } else { vec2(wide.y * ratio, wide.y) };
    let still: Vec2 = Vec2::from([0, 1].map(|k| match grip[k] {
        -1 => high[k],
        1 => low[k],
        _ => (low[k] + high[k]) / 2.0,
    }));
    for k in 0..2 {
        let room = match grip[k] {
            -1 => still[k],
            1 => size[k] - still[k],
            _ => 2.0 * still[k].min(size[k] - still[k]),
        };
        if wanted[k] > room {
            wanted *= room / wanted[k];
        }
    }
    let low = Vec2::from([0, 1].map(|k| match grip[k] {
        -1 => still[k] - wanted[k],
        1 => still[k],
        _ => still[k] - wanted[k] / 2.0,
    }));
    Rect::from_min_size(low.to_pos2(), wanted)
}

impl Shown {
    pub fn new(ctx: &egui::Context, f: Finished) -> Self {
        Shown {
            marks: load_marks(ctx, &f.stacked),
            relief: Relief::new(&f.stacked.depth, f.stacked.names.len()),
            stacked: Arc::new(f.stacked),
            photos: f.photos,
            shots: f.shots.map(Arc::new),
            picture: Canvas::new(ctx, "result", f.picture),
            depth: Canvas::new(ctx, "depth", f.depth),
            seconds: f.seconds,
            saved: None,
            side: Side::Picture,
            view: View::default(),
            tool: None,
            spot: None,
            painting: None,
            finish: Finish::NONE,
            ratio: Ratio::Free,
            grip: None,
            line: None,
            end: None,
            length: 10.0,
            area: None,
        }
    }

    /// Makes the textures anew for another window.
    pub fn attach(&mut self, ctx: &egui::Context) {
        let made = &self.stacked.picture;
        let now = self.painting.as_ref().map(|p| Picture { pixels: p.retouch.pixels().clone(), profile: made.profile.clone(), bits: 16, exif: None });
        self.picture = Canvas::new(ctx, "result", Prepared::new(now.as_ref().unwrap_or(made)));
        self.depth = Canvas::new(ctx, "depth", Prepared::new(&self.stacked.depth_picture(true)));
        self.marks = load_marks(ctx, &self.stacked);
        if let Some(p) = &mut self.painting {
            p.slots.clear();
            p.loading = None;
        }
    }

    #[cfg(test)]
    pub fn can_paint(&self) -> bool {
        self.painting.as_ref().is_some_and(|p| p.slots.iter().any(|s| s.photo == p.photo))
    }

    pub fn retouch(&self) -> Option<&Arc<Retouch>> {
        self.painting.as_ref().map(|p| &p.retouch)
    }

    /// The photo that is sharpest at a place of the picture.
    fn sharpest(&self, at: Pos2) -> usize {
        let depth = &self.stacked.depth;
        let (x, y) = ((at.x.max(0.0) as usize).min(depth.w - 1), (at.y.max(0.0) as usize).min(depth.h - 1));
        let wanted = depth.data[y * depth.w + x];
        let used = &self.stacked.alignment.used;
        let far = |i: usize| (i as f32 - wanted).abs();
        (0..used.len()).filter(|i| used[*i]).min_by(|a, b| far(*a).total_cmp(&far(*b))).unwrap_or(0)
    }

    /// Opens the brush with the photo that is sharpest at a place.
    fn paint_at(&mut self, at: Pos2) {
        let photo = self.sharpest(at);
        let stacked = &self.stacked;
        let longest = stacked.picture.pixels.w.max(stacked.picture.pixels.h) as f32;
        let painting = self.painting.get_or_insert_with(|| Painting {
            retouch: Arc::new(Retouch::new(stacked.picture.pixels.clone())),
            screen: Screen::new(stacked.picture.profile.as_deref()),
            radius: (longest / 80.0).max(4.0),
            soft: 0.5,
            erase: false,
            photo,
            slots: vec![],
            loading: None,
            down: false,
        });
        (painting.photo, painting.erase) = (photo, false);
        (self.tool, self.side) = (Some(Tool::Brush), Side::Picture);
    }

    fn leave_tool(&mut self) {
        if let Some(p) = &mut self.painting {
            if let Some(r) = Arc::get_mut(&mut p.retouch) {
                r.end();
            }
            p.down = false;
            // they need much memory
            p.slots.clear();
        }
        (self.tool, self.grip, self.end) = (None, None, None);
    }

    fn look_at(&mut self, spot: usize, area: Rect, dots: f32) {
        let s = &self.stacked.check.spots[spot];
        let part = Rect::from_min_size(pos2(s.x as f32, s.y as f32), vec2(s.w as f32, s.h as f32));
        self.view.look_at(part, area, self.picture.size(), dots);
        self.spot = Some(spot);
    }

    pub fn output(&self) -> (Arc<Stacked>, Option<Arc<Retouch>>, Finish) {
        (self.stacked.clone(), self.retouch().cloned(), self.finish)
    }
}

/// Writes the picture and what belongs to it.
pub fn write(
    path: &Path,
    (stacked, retouch, finish): &(Arc<Stacked>, Option<Arc<Retouch>>, Finish),
    report: bool,
    shots: Option<&Shots>,
) -> Result<(), Problem> {
    Output { stacked, retouch: retouch.as_deref(), finish: *finish, report }.write(path)?;
    if let Some(shots) = shots {
        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
        shots.keep(&path.with_file_name(format!("{stem}_frames")))?;
    }
    Ok(())
}

impl App {
    /// A photo to paint from was read.
    pub(super) fn layer_ready(&mut self, stacked: &Arc<Stacked>, photo: usize, result: Result<(Layer, Prepared), Problem>) {
        let Some(shown) = self.result.as_mut().filter(|s| Arc::ptr_eq(&s.stacked, stacked)) else { return };
        let Some(p) = &mut shown.painting else { return };
        p.loading = None;
        match result {
            // the tool may be closed by now
            Ok((layer, image)) if shown.tool == Some(Tool::Brush) => {
                if p.slots.len() >= SLOTS {
                    p.slots.remove(0);
                }
                p.slots.push(Slot { photo, layer: Arc::new(layer), canvas: Canvas::new(&self.ctx, "layer", image) });
            }
            Ok(_) => {}
            Err(problem) => {
                self.problem = Some(problem);
                shown.leave_tool();
            }
        }
    }

    /// Reads the photo that is wanted for painting.
    fn load_layer(&mut self) {
        let Some(shown) = &mut self.result else { return };
        let Some(p) = &mut shown.painting else { return };
        if let Some(i) = p.slots.iter().position(|s| s.photo == p.photo) {
            let slot = p.slots.remove(i);
            p.slots.push(slot);
            return;
        }
        if p.erase || p.loading.is_some() {
            return;
        }
        p.loading = Some(p.photo);
        let (photo, photos, stacked) = (p.photo, shown.photos.clone(), shown.stacked.clone());
        // the files of the camera must not disappear meanwhile
        let shots = shown.shots.clone();
        self.spawn(move || {
            let result = layer(&photos, &stacked, photo).map(|layer| {
                let picture =
                    Picture { pixels: layer.pixels, profile: stacked.picture.profile.clone(), bits: 16, exif: None };
                let image = Prepared::new(&picture);
                (Layer { pixels: picture.pixels, covered: layer.covered }, image)
            });
            drop(shots);
            Message::Layer(stacked, photo, Box::new(result))
        });
    }

    pub(super) fn result_keys(&mut self, ui: &Ui) {
        let pressed = |m: Modifiers, k: Key| ui.input_mut(|i| i.consume_key(m, k));
        if pressed(Modifiers::COMMAND, Key::S) {
            self.save();
        }
        let Some(shown) = &mut self.result else { return };
        let typing = ui.ctx().text_edit_focused();
        if shown.tool.is_some() && !typing && pressed(Modifiers::NONE, Key::Escape) {
            shown.leave_tool();
        }
        if shown.tool == Some(Tool::Brush) && !typing {
            let redo = pressed(Modifiers::COMMAND | Modifiers::SHIFT, Key::Z) || pressed(Modifiers::COMMAND, Key::Y);
            let undo = pressed(Modifiers::COMMAND, Key::Z);
            if redo || undo {
                shown.step(redo);
            }
            if let Some(p) = &mut shown.painting {
                let larger = [Key::OpenBracket, Key::CloseBracket].map(|k| ui.input(|i| i.key_pressed(k)));
                match larger {
                    [true, _] => p.radius = (p.radius / 1.2).max(LEAST),
                    [_, true] => p.radius = (p.radius * 1.2).min(MOST),
                    _ => {}
                }
            }
        }
    }

    // --------------------------------------------------------------- the picture

    pub(super) fn result_stage(&mut self, ui: &mut Ui, area: Rect) {
        if self.result.as_ref().is_some_and(|s| s.tool == Some(Tool::Brush)) {
            self.load_layer();
        }
        let (lang, busy) = (self.lang, self.busy);
        let Some(shown) = &mut self.result else { return };
        shown.area = Some((area, ui.ctx().pixels_per_point()));
        if shown.side == Side::Relief {
            shown.relief.show(ui, area, shown.picture.whole());
            look::badge(ui, area.min + vec2(16.0, 16.0), look::GOOD, lang.pick("立體檢視：拖曳轉動", "Relief: drag to turn"));
            return;
        }
        let tool = shown.tool;
        let source = tool == Some(Tool::Brush) && !ui.ctx().text_edit_focused() && ui.input(|i| i.key_down(Key::Space));
        let mut badge = match shown.side {
            Side::Depth => lang.pick("對焦分布：藍＝第一張，紅＝最後一張", "Focus map: blue = first photo, red = last"),
            Side::Check => lang.pick("檢查：有顏色的地方值得放大看", "Check: look closer at the coloured places"),
            _ => lang.pick("完成品", "Result"),
        }
        .to_string();
        let mut canvas = if shown.side == Side::Depth { &shown.depth } else { &shown.picture };
        if let Some(p) = shown.painting.as_ref().filter(|_| source)
            && let Some(slot) = p.slots.iter().find(|s| s.photo == p.photo)
        {
            canvas = &slot.canvas;
            badge = match lang {
                Lang::Zh => format!("來源：第 {} 張", p.photo + 1),
                Lang::En => format!("Source: photo {}", p.photo + 1),
            };
        }
        let sight = stage::show(ui, area, canvas, &mut shown.view, tool.is_some());
        match (tool, shown.side) {
            (Some(Tool::Brush), _) => shown.brush(ui, area, &sight, lang, busy || source),
            (Some(Tool::Crop), _) => shown.crop(ui, area, &sight),
            (Some(Tool::Scale), _) => shown.scale(ui, area, &sight),
            (None, Side::Check) => shown.show_marks(ui, area, &sight),
            _ => {}
        }
        if shown.side != Side::Depth {
            shown.show_finish(ui, area, &sight);
        }
        let canvas = if shown.side == Side::Depth { &shown.depth } else { &shown.picture };
        let words = stage::Words {
            fit: lang.pick("符合", "Fit"),
            closer: lang.pick("放大（+）", "Zoom in (+)"),
            farther: lang.pick("縮小（−）", "Zoom out (−)"),
            pixels: "1:1",
        };
        stage::zoom_buttons(ui, area, canvas, &mut shown.view, &words);
        look::badge(ui, area.min + vec2(16.0, 16.0), look::GOOD, &badge);
    }

    // --------------------------------------------------------------- beside it

    pub(super) fn result_panel(&mut self, ui: &mut Ui) {
        match self.result.as_ref().and_then(|s| s.tool) {
            Some(Tool::Brush) => return self.brush_panel(ui),
            Some(Tool::Crop) => return self.crop_panel(ui),
            Some(Tool::Scale) => return self.scale_panel(ui),
            None => {}
        }
        let lang = self.lang;
        let Some(shown) = &mut self.result else { return };
        let stacked = shown.stacked.clone();
        card(ui, |ui| {
            title(ui, lang.pick("檢查完成品", "Look at the result"));
            let sides = [
                (Side::Picture, lang.pick("合成結果", "Picture")),
                (Side::Depth, lang.pick("對焦分布", "Focus map")),
                (Side::Check, lang.pick("檢查", "Check")),
                (Side::Relief, lang.pick("立體", "Relief")),
            ];
            look::choice(ui, &mut shown.side, &sides);
            match shown.side {
                Side::Check => shown.spots_panel(ui, lang),
                Side::Relief => {
                    note(ui, lang.pick(
                        "由對焦位置推算的起伏，只看形狀，不能用來量測。拖曳轉動，滾輪縮放。",
                        "The shape as the focus tells it, not for measuring. Drag to turn, scroll to zoom.",
                    ));
                    let words = (
                        lang.pick("起伏", "Height"),
                        lang.pick("前後對調（第一張在最前面）", "The first photo is in front"),
                        lang.pick("轉回原位", "Turn back"),
                    );
                    shown.relief.settings(ui, words.0, words.1, words.2);
                }
                _ => note(ui, lang.pick(
                    "滾輪縮放、拖曳移動、連按兩下切換原始像素。",
                    "Scroll to zoom, drag to move, double-click for the real pixels.",
                )),
            }
            let n = stacked.check.spots.len();
            if n > 0 && shown.side == Side::Picture {
                let text = match lang {
                    Lang::Zh => format!("有 {n} 處值得放大檢查。"),
                    Lang::En => format!("{n} places deserve a closer look."),
                };
                ui.horizontal(|ui| {
                    ui.label(RichText::new(text).color(look::WARN));
                    if ui.button(lang.pick("查看", "Show")).clicked() {
                        shown.side = Side::Check;
                    }
                });
            }
        });
        self.left_out_card(ui, &stacked);
        self.finish_card(ui);
        self.save_card(ui, &stacked);
    }

    fn left_out_card(&self, ui: &mut Ui, stacked: &Stacked) {
        let left_out: Vec<&str> =
            stacked.names.iter().zip(&stacked.alignment.used).filter(|(_, u)| !**u).map(|(n, _)| n.as_str()).collect();
        if left_out.is_empty() {
            return;
        }
        card(ui, |ui| {
            let n = left_out.len();
            let (headline, text) = if self.zh() {
                (format!("有 {n} 張沒有採用"), format!("和其他照片對不起來：{}", left_out.join("、")))
            } else {
                (format!("{n} left out"), format!("They do not fit to the others: {}", left_out.join(", ")))
            };
            message(ui, look::WARN, &headline, &text);
        });
    }

    /// The tools to change the picture by hand.
    fn finish_card(&mut self, ui: &mut Ui) {
        let (lang, busy) = (self.lang, self.busy);
        let Some(shown) = &mut self.result else { return };
        card(ui, |ui| {
            title(ui, lang.pick("修整", "Finish by hand"));
            let tools = [
                (Tool::Brush, lang.pick("修圖筆刷", "Brush")),
                (Tool::Crop, lang.pick("裁切", "Crop")),
                (Tool::Scale, lang.pick("比例尺", "Scale")),
            ];
            let mut chosen = None;
            ui.horizontal(|ui| {
                let width = (ui.available_width() - 16.0) / 3.0;
                for (tool, text) in tools {
                    if ui.add_enabled(!busy, egui::Button::new(text).min_size(vec2(width, 36.0))).clicked() {
                        chosen = Some(tool);
                    }
                }
            });
            match chosen {
                Some(Tool::Brush) => shown.paint_at(shown.middle()),
                Some(tool) => {
                    (shown.tool, shown.side) = (Some(tool), Side::Picture);
                    if tool == Tool::Crop {
                        shown.view = View::default();
                    }
                }
                None => {}
            }
            let mut done = vec![];
            if let Some(used) = shown.retouch().map(|r| r.used()).filter(|u| !u.is_empty()) {
                done.push(match lang {
                    Lang::Zh => format!("已用 {} 張照片修圖", used.len()),
                    Lang::En => format!("painted from {} photos", used.len()),
                });
            }
            if let Some(c) = shown.finish.crop {
                done.push(match lang {
                    Lang::Zh => format!("裁成 {} × {}", c.w, c.h),
                    Lang::En => format!("cropped to {} × {}", c.w, c.h),
                });
            }
            if let Some(per_mm) = shown.finish.per_mm {
                done.push(match lang {
                    Lang::Zh => format!("每公釐 {per_mm:.1} 像素"),
                    Lang::En => format!("{per_mm:.1} pixels per mm"),
                });
            }
            let text = if done.is_empty() {
                lang.pick("自動合成不對的地方可以手動修；原本的結果不會被改掉。", "Put right what the program could not know. The first result is kept.").into()
            } else {
                done.join(lang.pick("，", ", "))
            };
            note(ui, text);
        });
    }

    fn save_card(&mut self, ui: &mut Ui, stacked: &Stacked) {
        let Some(shown) = &self.result else { return };
        let (saved, seconds, from_camera) = (shown.saved.clone(), shown.seconds, shown.shots.is_some());
        let crop = shown.finish.crop;
        let zh = self.zh();
        card(ui, |ui| {
            title(ui, self.t("儲存", "Save"));
            let (w, h) = crop.map_or(stacked.picture.size(), |c| (c.w, c.h));
            let n = stacked.alignment.used.iter().filter(|u| **u).count();
            note(
                ui,
                if zh {
                    format!("{w} × {h}，由 {n} 張合成，花了 {seconds:.1} 秒。TIFF 與 PNG 保留 16-bit 色階。")
                } else {
                    format!("{w} × {h} from {n} photos in {seconds:.1} s. TIFF and PNG keep 16 bits.")
                },
            );
            let breathing = stacked.alignment.breathing() * 100.0;
            if breathing >= 0.2 {
                let more = match stacked.alignment.lens {
                    "phone" => self.t("，並校正鏡頭變形", ", and the bend of the lens"),
                    "parallax" => self.t("，並校正鏡頭變形與前後景視差", ", the bend of the lens and the parallax"),
                    _ => "",
                };
                note(
                    ui,
                    if zh {
                        format!("已補償 {breathing:.1}% 的對焦呼吸效應{more}。")
                    } else {
                        format!("Took out {breathing:.1}% of focus breathing{more}.")
                    },
                );
            }
            match stacked.outlines {
                Outlines::Added => note(ui, self.t("已補回輪廓旁缺少的細節。", "Added missing details close to outlines.")),
                Outlines::NoMemory => note(ui, self.t("記憶體不足，沒有補回輪廓旁的細節。", "Not enough memory to add details close to outlines.")),
                Outlines::Unclear => note(ui, self.t("看不出鏡頭模糊的規律，輪廓旁維持原樣。", "The blur of the lens is not clear, so the outlines stay as they are.")),
                Outlines::Off => {}
            }
            if let Some(card) = &stacked.card {
                note(ui, if zh {
                    format!("已用色卡校正，平均色差由 {:.1} 降到 {:.1}。", card.before.0, card.after.0)
                } else {
                    format!("Colours put right with a card: mean difference {:.1} instead of {:.1}.", card.after.0, card.before.0)
                });
            }
            look::check(ui, &mut self.with_report, self.lang.pick("附上對焦分布圖與製作紀錄", "With focus map and record"));
            if from_camera {
                look::check(ui, &mut self.with_shots, self.lang.pick("附上每張原始照片", "With all original photos"));
            }
            let text = match (self.busy, &saved) {
                (true, _) => self.t("正在儲存…", "Saving…"),
                (_, Some(_)) => self.t("另存一份…", "Save another copy…"),
                _ => self.t("儲存完成圖…", "Save the result…"),
            };
            if wide_button(ui, saved.is_none(), !self.busy, text, "").clicked() {
                self.save();
            }
            if let Some(path) = &saved {
                message(ui, look::GOOD, self.t("已儲存", "Saved"), &path.display().to_string());
            }
        });
        let text = match (from_camera, saved.is_some()) {
            (true, false) => self.t("放棄並重新拍攝", "Discard and take new photos"),
            (true, true) => self.t("拍下一組", "Take the next photos"),
            (false, false) => self.t("放棄並回到影像清單", "Discard and go back to the images"),
            (false, true) => self.t("回到影像清單", "Back to the images"),
        };
        if wide_button(ui, saved.is_some(), !self.busy, text, "").clicked() {
            self.leave_result();
        }
        let reference = name_of(Path::new(&stacked.names[stacked.alignment.reference]));
        let text = if zh { format!("構圖以「{reference}」為準。") } else { format!("The framing follows \"{reference}\".") };
        note(ui, text);
    }

    fn brush_panel(&mut self, ui: &mut Ui) {
        let (lang, busy) = (self.lang, self.busy);
        let Some(shown) = &mut self.result else { return };
        let mut step = None;
        let mut close = false;
        card(ui, |ui| {
            title(ui, lang.pick("修圖筆刷", "Brush"));
            let names = &shown.stacked.names;
            let used = &shown.stacked.alignment.used;
            let Some(p) = &mut shown.painting else { return };
            let kinds = [(false, lang.pick("從照片塗入", "Paint a photo")), (true, lang.pick("還原", "Take back"))];
            look::choice(ui, &mut p.erase, &kinds);
            if p.erase {
                note(ui, lang.pick("塗過的地方會變回自動合成的樣子。", "Where you paint, the first result comes back."));
            } else {
                ui.horizontal(|ui| {
                    let next = |from: usize, back: bool| {
                        if back { (0..from).rev().find(|i| used[*i]) } else { (from + 1..used.len()).find(|i| used[*i]) }
                    };
                    for (back, text, hint) in [
                        (true, "◀", lang.pick("前一張", "Photo before")),
                        (false, "▶", lang.pick("後一張", "Next photo")),
                    ] {
                        let to = next(p.photo, back);
                        if ui.add_enabled(to.is_some(), egui::Button::new(text)).on_hover_text(hint).clicked()
                            && let Some(to) = to
                        {
                            p.photo = to;
                        }
                    }
                    let text = match lang {
                        Lang::Zh => format!("第 {} 張（共 {} 張）", p.photo + 1, names.len()),
                        Lang::En => format!("Photo {} of {}", p.photo + 1, names.len()),
                    };
                    ui.label(RichText::new(text).font(look::bold(14.0)));
                    if p.loading.is_some() {
                        ui.label(RichText::new(lang.pick("讀取中…", "Loading…")).color(look::QUIET));
                    }
                });
                note(ui, &names[p.photo]);
                note(ui, lang.pick(
                    "在畫面上按右鍵，會改用那裡最清楚的照片。按住空白鍵可以看來源照片。",
                    "Right-click a place to paint from the photo that is sharpest there. Hold the space bar to see the photo.",
                ));
            }
            let slider = |ui: &mut Ui, text: &str, slider: egui::Slider| {
                ui.horizontal(|ui| {
                    let label = ui.label(text);
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().slider_width = 180.0;
                        ui.add(slider).labelled_by(label.id);
                    });
                });
            };
            slider(ui, lang.pick("大小 [ ]", "Size [ ]"), egui::Slider::new(&mut p.radius, LEAST..=MOST).logarithmic(true).fixed_decimals(0));
            slider(ui, lang.pick("柔邊", "Soft edge"), egui::Slider::new(&mut p.soft, 0.0..=1.0).custom_formatter(|v, _| format!("{:.0}%", v * 100.0)));
            ui.horizontal(|ui| {
                if ui.add_enabled(!busy && p.retouch.can_undo(), egui::Button::new(lang.pick("復原", "Undo"))).on_hover_text("Ctrl+Z").clicked() {
                    step = Some(false);
                }
                if ui.add_enabled(!busy && p.retouch.can_redo(), egui::Button::new(lang.pick("重做", "Redo"))).on_hover_text("Ctrl+Y").clicked() {
                    step = Some(true);
                }
            });
            note(ui, lang.pick("左鍵塗抹，中鍵或右鍵拖曳移動畫面，滾輪縮放。", "Paint with the left button, move with the middle or right one, scroll to zoom."));
            close = wide_button(ui, true, true, lang.pick("完成修圖", "Done"), "").clicked();
        });
        if let Some(redo) = step {
            shown.step(redo);
        }
        if close {
            shown.leave_tool();
        }
    }

    fn crop_panel(&mut self, ui: &mut Ui) {
        let lang = self.lang;
        let Some(shown) = &mut self.result else { return };
        card(ui, |ui| {
            title(ui, lang.pick("裁切", "Crop"));
            let size = shown.picture.size();
            let before = shown.ratio;
            let ratios = [
                (Ratio::Free, lang.pick("自由", "Free")),
                (Ratio::Picture, lang.pick("原比例", "Same")),
                (Ratio::Is(1.0), "1:1"),
                (Ratio::Is(4.0 / 3.0), "4:3"),
                (Ratio::Is(1.5), "3:2"),
                (Ratio::Is(16.0 / 9.0), "16:9"),
            ];
            look::choice(ui, &mut shown.ratio, &ratios);
            let mut frame = shown.finish.crop.map_or(Rect::from_min_size(Pos2::ZERO, size), frame_of);
            let turn = shown.ratio_number().is_some_and(|r| r != 1.0)
                && ui.button(lang.pick("直式／橫式", "Turn")).clicked();
            if turn && let Ratio::Is(r) = &mut shown.ratio {
                *r = 1.0 / *r;
            } else if turn {
                shown.ratio = Ratio::Is(size.y / size.x);
            }
            if shown.ratio != before
                && let Some(ratio) = shown.ratio_number()
            {
                // as large as possible inside of what was chosen
                let old = frame.size();
                let new = if old.x / old.y > ratio { vec2(old.y * ratio, old.y) } else { vec2(old.x, old.x / ratio) };
                frame = Rect::from_center_size(frame.center(), new);
                shown.set_crop(frame);
            }
            let c = shown.finish.crop.unwrap_or(Crop { x: 0, y: 0, w: size.x as usize, h: size.y as usize });
            name(ui, &format!("{} × {}", c.w, c.h));
            note(ui, lang.pick(
                "拖曳邊框或角落調整，拖曳中間移動。儲存時才會裁切，隨時可以改。",
                "Drag the edges or corners, or the middle to move it. The picture is cut only when it is saved.",
            ));
            if shown.finish.crop.is_some() && ui.button(lang.pick("恢復全圖", "Whole picture")).clicked() {
                shown.finish.crop = None;
                shown.saved = None;
            }
            if wide_button(ui, true, true, lang.pick("完成裁切", "Done"), "").clicked() {
                shown.leave_tool();
            }
        });
    }

    fn scale_panel(&mut self, ui: &mut Ui) {
        let lang = self.lang;
        let Some(shown) = &mut self.result else { return };
        card(ui, |ui| {
            title(ui, lang.pick("比例尺", "Scale"));
            note(ui, lang.pick(
                "在畫面上沿著已知長度拖一條線（例如一起拍進去的尺），再輸入它的真實長度。",
                "Drag a line along something of known length, a ruler in the picture for example, and enter how long it is.",
            ));
            let pixels = shown.line.map(|[a, b]| f64::from(a.distance(b))).filter(|d| *d >= 2.0);
            ui.horizontal(|ui| {
                let label = ui.label(lang.pick("真實長度", "True length"));
                let value = egui::DragValue::new(&mut shown.length).range(0.0001..=100_000.0).speed(0.1).max_decimals(4).suffix(" mm");
                ui.add_sized([120.0, 32.0], value).labelled_by(label.id);
                if ui.add_enabled(pixels.is_some(), egui::Button::new(lang.pick("設定比例", "Set scale"))).clicked()
                    && let Some(pixels) = pixels
                {
                    shown.finish.per_mm = Some(pixels / shown.length);
                    shown.finish.bar.get_or_insert(Corner::BottomRight);
                    shown.saved = None;
                }
            });
            if let Some(per_mm) = shown.finish.per_mm {
                let text = match lang {
                    Lang::Zh => format!("每公釐 {per_mm:.2} 像素。現在拖出的線會直接顯示長度。"),
                    Lang::En => format!("{per_mm:.2} pixels per mm. New lines show their length."),
                };
                message(ui, look::GOOD, lang.pick("比例已設定", "The scale is set"), &text);
                let mut bar = shown.finish.bar.is_some();
                if look::check(ui, &mut bar, lang.pick("在圖上畫出比例尺", "Draw a bar on the picture")).changed() {
                    shown.finish.bar = bar.then_some(Corner::BottomRight);
                    shown.saved = None;
                }
                if let Some(corner) = &mut shown.finish.bar {
                    let corners = [
                        (Corner::BottomLeft, lang.pick("左下角", "Bottom left")),
                        (Corner::BottomRight, lang.pick("右下角", "Bottom right")),
                    ];
                    if look::choice(ui, corner, &corners) {
                        shown.saved = None;
                    }
                }
                if ui.button(lang.pick("取消比例", "Remove the scale")).clicked() {
                    (shown.finish.per_mm, shown.finish.bar, shown.saved) = (None, None, None);
                }
            }
            if wide_button(ui, shown.finish.per_mm.is_some(), true, lang.pick("完成", "Done"), "").clicked() {
                shown.leave_tool();
            }
        });
    }
}

const LEAST: f32 = 1.0;
const MOST: f32 = 800.0;
/// How near the pointer must be to take hold of something.
const NEAR: f32 = 12.0;

impl Shown {
    fn ratio_number(&self) -> Option<f32> {
        let size = self.picture.size();
        match self.ratio {
            Ratio::Free => None,
            Ratio::Picture => Some(size.x / size.y),
            Ratio::Is(r) => Some(r),
        }
    }

    fn set_crop(&mut self, frame: Rect) {
        let size = self.picture.size();
        let crop = crop_of(frame, size);
        let all = crop.w as f32 >= size.x && crop.h as f32 >= size.y;
        self.finish.crop = (!all).then_some(crop);
        self.saved = None;
    }

    /// The place of the picture in the middle of the window.
    fn middle(&self) -> Pos2 {
        (self.view.middle() * self.picture.size()).to_pos2()
    }

    /// Goes one stroke back or forward.
    fn step(&mut self, redo: bool) {
        let Some(p) = &mut self.painting else { return };
        let Some(retouch) = Arc::get_mut(&mut p.retouch) else { return };
        if let Some(area) = if redo { retouch.redo() } else { retouch.undo() } {
            self.picture.update(area, retouch.pixels(), &p.screen);
            self.saved = None;
        }
    }

    fn brush(&mut self, ui: &Ui, area: Rect, sight: &Sight, lang: Lang, blocked: bool) {
        let at = sight.pointer();
        if let Some(at) = at.filter(|_| sight.response.secondary_clicked()) {
            let photo = self.sharpest(at);
            if let Some(p) = &mut self.painting {
                (p.photo, p.erase) = (photo, false);
            }
        }
        let Some(p) = &mut self.painting else { return };
        let slot = p.slots.iter().find(|s| s.photo == p.photo);
        let ready = !blocked && (p.erase || slot.is_some());
        let held = sight.response.is_pointer_button_down_on() && ui.input(|i| i.pointer.button_down(PointerButton::Primary));
        let place = ui.input(|i| i.pointer.latest_pos()).map(|at| sight.to_picture(at));
        if let Some(retouch) = Arc::get_mut(&mut p.retouch) {
            let mut changed: Option<Area> = None;
            if held && let Some(at) = place {
                if p.down {
                    changed = retouch.go(at.x, at.y);
                } else if ready && sight.pointer().is_some() {
                    let paint = match slot.filter(|_| !p.erase) {
                        Some(slot) => Paint::Photo(slot.photo, slot.layer.clone()),
                        None => Paint::Original,
                    };
                    p.down = true;
                    changed = retouch.begin(paint, Brush { radius: p.radius, hard: 1.0 - p.soft }, at.x, at.y);
                }
            } else if p.down {
                p.down = false;
                retouch.end();
            }
            if let Some(area) = changed {
                self.picture.update(area, retouch.pixels(), &p.screen);
                self.saved = None;
            }
        }
        if let Some(at) = at {
            let at = sight.to_screen(at);
            let painter = ui.painter_at(area);
            let r = (p.radius * sight.scale).max(2.0);
            painter.circle_stroke(at, r + 1.0, Stroke::new(1.0f32, Color32::from_black_alpha(200)));
            painter.circle_stroke(at, r, Stroke::new(1.0f32, Color32::WHITE));
            if p.soft > 0.02 && r > 8.0 {
                painter.circle_stroke(at, r * (1.0 - p.soft), Stroke::new(1.0f32, Color32::from_white_alpha(110)));
            }
            if !ready && !blocked {
                let text = lang.pick("讀取照片中…", "Loading the photo…");
                let galley = painter.layout_no_wrap(text.into(), FontId::proportional(13.0), look::TEXT);
                let rect = Align2::CENTER_CENTER.anchor_size(at, galley.size() + vec2(20.0, 10.0));
                painter.rect_filled(rect, 6.0, Color32::from_black_alpha(210));
                painter.galley(rect.min + vec2(10.0, 5.0), galley, look::TEXT);
            }
            if !sight.response.dragged_by(PointerButton::Middle) && !sight.response.dragged_by(PointerButton::Secondary) {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
            }
        }
    }

    fn crop(&mut self, ui: &Ui, area: Rect, sight: &Sight) {
        let size = self.picture.size();
        let frame = self.finish.crop.map_or(Rect::from_min_size(Pos2::ZERO, size), frame_of);
        let seen = sight.rect(frame);
        let find = |at: Pos2| -> Option<[i8; 2]> {
            let side = |v: f32, low: f32, high: f32| {
                if (v - low).abs() <= NEAR && (v - low).abs() <= (v - high).abs() {
                    Some(-1)
                } else if (v - high).abs() <= NEAR {
                    Some(1)
                } else {
                    (v > low && v < high).then_some(0)
                }
            };
            Some([side(at.x, seen.min.x, seen.max.x)?, side(at.y, seen.min.y, seen.max.y)?])
        };
        let over = sight.response.hover_pos().filter(|_| sight.pointer().is_some()).and_then(find);
        let primary = PointerButton::Primary;
        if sight.response.drag_started_by(primary) {
            // where the button went down, not where the pointer is after the first move
            let start = ui.input(|i| i.pointer.press_origin());
            self.grip = start.and_then(|at| find(at).map(|grip| (grip, frame, sight.to_picture(at))));
        }
        if let Some((grip, from, start)) = self.grip {
            if sight.response.dragged_by(primary) {
                if let Some(at) = sight.response.interact_pointer_pos() {
                    let by = sight.to_picture(at) - start;
                    self.set_crop(moved(from, grip, by, self.ratio_number(), size));
                }
            } else {
                self.grip = None;
            }
        }
        if let Some(grip) = self.grip.map(|g| g.0).or(over) {
            use egui::CursorIcon::{Move, ResizeHorizontal, ResizeNeSw, ResizeNwSe, ResizeVertical};
            ui.ctx().set_cursor_icon(match grip {
                [0, 0] => Move,
                [_, 0] => ResizeHorizontal,
                [0, _] => ResizeVertical,
                [x, y] if x == y => ResizeNwSe,
                _ => ResizeNeSw,
            });
        }
        let seen = sight.rect(self.finish.crop.map_or(Rect::from_min_size(Pos2::ZERO, size), frame_of));
        let painter = ui.painter_at(area);
        for k in [1.0, 2.0] {
            let line = Stroke::new(1.0f32, Color32::from_white_alpha(70));
            painter.vline(seen.min.x + seen.width() * k / 3.0, seen.y_range(), line);
            painter.hline(seen.x_range(), seen.min.y + seen.height() * k / 3.0, line);
        }
        painter.rect_stroke(seen, 0.0, Stroke::new(1.5f32, Color32::WHITE), StrokeKind::Middle);
        for x in [seen.min.x, seen.center().x, seen.max.x] {
            for y in [seen.min.y, seen.center().y, seen.max.y] {
                if pos2(x, y) != seen.center() {
                    let handle = Rect::from_center_size(pos2(x, y), Vec2::splat(9.0));
                    painter.rect(handle, 2.0, Color32::WHITE, Stroke::new(1.0f32, Color32::BLACK), StrokeKind::Outside);
                }
            }
        }
    }

    fn scale(&mut self, ui: &Ui, area: Rect, sight: &Sight) {
        let primary = PointerButton::Primary;
        let size = self.picture.size();
        let inside = |at: Pos2| sight.to_picture(at).clamp(Pos2::ZERO, size.to_pos2());
        if sight.response.drag_started_by(primary)
            && let Some(at) = ui.input(|i| i.pointer.press_origin())
        {
            let held = self.line.and_then(|line| (0..2).find(|k| sight.to_screen(line[*k]).distance(at) <= NEAR));
            self.end = Some(held.unwrap_or_else(|| {
                self.line = Some([inside(at); 2]);
                1
            }));
        }
        if let (Some(end), Some(line)) = (self.end, &mut self.line) {
            if sight.response.dragged_by(primary) {
                if let Some(at) = sight.response.interact_pointer_pos() {
                    line[end] = inside(at);
                }
            } else {
                self.end = None;
            }
        }
        if sight.pointer().is_some() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
        }
        if let Some(line) = self.line {
            let painter = ui.painter_at(area);
            let [a, b] = line.map(|p| sight.to_screen(p));
            painter.line_segment([a, b], Stroke::new(4.0f32, Color32::from_black_alpha(180)));
            painter.line_segment([a, b], Stroke::new(2.0f32, look::ACCENT_LIGHT));
            for p in [a, b] {
                painter.circle(p, 5.0, look::ACCENT_LIGHT, Stroke::new(1.5f32, Color32::BLACK));
            }
            let pixels = f64::from(line[0].distance(line[1]));
            let text = match self.finish.per_mm {
                Some(per_mm) => format!("{:.3} mm", pixels / per_mm),
                None => format!("{pixels:.0} px"),
            };
            look::badge(ui, a + (b - a) / 2.0 + vec2(10.0, 10.0), look::ACCENT_LIGHT, &text);
        }
    }

    /// Shows what the picture will be like when it is saved.
    fn show_finish(&self, ui: &Ui, area: Rect, sight: &Sight) {
        let size = self.picture.size();
        let painter = ui.painter_at(area);
        let crop = self.finish.crop.map(|c| c.within(self.stacked.picture.size()));
        let part = crop.map_or(Rect::from_min_size(Pos2::ZERO, size), frame_of);
        if crop.is_some() {
            let (all, part) = (sight.rect(Rect::from_min_size(Pos2::ZERO, size)), sight.rect(part));
            let dark = Color32::from_black_alpha(if self.tool == Some(Tool::Crop) { 150 } else { 225 });
            for r in [
                Rect::from_min_max(all.min, pos2(all.max.x, part.min.y)),
                Rect::from_min_max(pos2(all.min.x, part.max.y), all.max),
                Rect::from_min_max(pos2(all.min.x, part.min.y), pos2(part.min.x, part.max.y)),
                Rect::from_min_max(pos2(part.max.x, part.min.y), pos2(all.max.x, part.max.y)),
            ] {
                painter.rect_filled(r, 0.0, dark);
            }
        }
        if let (Some(per_mm), Some(corner)) = (self.finish.per_mm, self.finish.bar) {
            let inside = (part.width() as usize, part.height() as usize);
            let d = Bar::new(inside, per_mm).drawing(inside, corner);
            let at = |x: f64, y: f64| sight.to_screen(part.min + vec2(x as f32, y as f32));
            let bar = Rect::from_min_max(at(d.bar[0], d.bar[1]), at(d.bar[2], d.bar[3]));
            let (stroke, edge) = (d.stroke as f32 * sight.scale, d.edge as f32 * sight.scale);
            for (colour, more) in [(Color32::from_black_alpha(150), edge), (Color32::WHITE, 0.0)] {
                painter.rect_filled(bar.expand(more), 0.0, colour);
                for [a, b] in &d.letters {
                    let (a, b, r) = (at(a.0, a.1), at(b.0, b.1), stroke + more);
                    painter.line_segment([a, b], Stroke::new(2.0 * r, colour));
                    if more == 0.0 {
                        painter.circle_filled(a, r, colour);
                        painter.circle_filled(b, r, colour);
                    }
                }
            }
        }
    }

    fn show_marks(&self, ui: &Ui, area: Rect, sight: &Sight) {
        let c = &self.stacked.check;
        let size = vec2((c.w * c.cell) as f32, (c.h * c.cell) as f32);
        let painter = ui.painter_at(area.intersect(sight.rect(Rect::from_min_size(Pos2::ZERO, self.picture.size()))));
        let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
        painter.image(self.marks.id(), sight.rect(Rect::from_min_size(Pos2::ZERO, size)), uv, Color32::WHITE);
        if let Some(s) = self.spot.and_then(|i| c.spots.get(i)) {
            let r = Rect::from_min_size(pos2(s.x as f32, s.y as f32), vec2(s.w as f32, s.h as f32));
            let r = sight.rect(r).expand(4.0);
            let painter = ui.painter_at(area);
            painter.rect_stroke(r, 4.0, Stroke::new(4.0f32, Color32::from_black_alpha(160)), StrokeKind::Outside);
            painter.rect_stroke(r, 4.0, Stroke::new(2.0f32, mark_colour(s.kind)), StrokeKind::Outside);
        }
    }

    /// The list of the places that deserve a look.
    fn spots_panel(&mut self, ui: &mut Ui, lang: Lang) {
        let stacked = self.stacked.clone();
        let spots = &stacked.check.spots;
        if spots.is_empty() {
            message(
                ui,
                look::GOOD,
                lang.pick("沒有發現問題", "Nothing found"),
                lang.pick("每個看得出細節的地方都有對焦清楚的照片，也沒有發現移動。", "Every place with details is sharp in a photo, and nothing seems to have moved."),
            );
            return;
        }
        for kind in [Kind::Moved, Kind::Reach, Kind::Gap] {
            let part = stacked.check.part(kind) * 100.0;
            if part == 0.0 {
                continue;
            }
            let what = match kind {
                Kind::Moved => lang.pick("可能有殘影。用筆刷從其中一張塗入。", "There may be ghosts. Paint this place from one photo."),
                Kind::Reach => lang.pick("重拍時把對焦範圍往前或往後延伸。", "Next time let the focus go farther."),
                Kind::Gap => lang.pick("重拍時增加張數會更清楚。", "More photos would make it sharper."),
            };
            message(ui, mark_colour(kind), &format!("{}（{part:.1}%）", mark_name(kind, lang)), what);
        }
        const LISTED: usize = 12;
        let mut look = None;
        let mut paint = None;
        for (i, spot) in spots.iter().enumerate().take(LISTED) {
            ui.horizontal(|ui| {
                let text = format!("{}. {}", i + 1, mark_name(spot.kind, lang));
                let (dot, _) = ui.allocate_exact_size(vec2(10.0, 20.0), egui::Sense::hover());
                ui.painter().circle_filled(dot.center(), 4.5, mark_colour(spot.kind));
                if ui.selectable_label(self.spot == Some(i), text).clicked() {
                    look = Some(i);
                }
                if spot.kind == Kind::Moved {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button(lang.pick("修這裡", "Paint")).clicked() {
                            (look, paint) = (Some(i), Some(spot));
                        }
                    });
                }
            });
        }
        if spots.len() > LISTED {
            let more = spots.len() - LISTED;
            note(ui, match lang {
                Lang::Zh => format!("還有 {more} 處較小的。"),
                Lang::En => format!("and {more} smaller ones."),
            });
        }
        if let (Some(i), Some((area, dots))) = (look, self.area) {
            self.look_at(i, area, dots);
        }
        if let Some(Spot { x, y, w, h, .. }) = paint {
            self.paint_at(pos2((x + w / 2) as f32, (y + h / 2) as f32));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_keeps_its_shape_and_stays_inside() {
        let size = vec2(1000.0, 600.0);
        let rect = |x: f32, y: f32, w: f32, h: f32| Rect::from_min_size(pos2(x, y), vec2(w, h));
        let from = rect(100.0, 100.0, 300.0, 200.0);
        assert_eq!(moved(from, [0, 0], vec2(900.0, -20.0), None, size), rect(700.0, 80.0, 300.0, 200.0));
        assert_eq!(moved(from, [1, 0], vec2(50.0, 70.0), None, size), rect(100.0, 100.0, 350.0, 200.0));
        assert_eq!(moved(from, [-1, -1], vec2(-500.0, 500.0), None, size), rect(0.0, 268.0, 400.0, 32.0));
        // the opposite corner stays where it is
        assert_eq!(moved(from, [1, 1], vec2(100.0, 0.0), Some(1.0), size), rect(100.0, 100.0, 400.0, 400.0));
        assert_eq!(moved(from, [1, 1], vec2(500.0, 0.0), Some(1.0), size), rect(100.0, 100.0, 500.0, 500.0));
        let r = moved(from, [0, 1], vec2(0.0, 400.0), Some(2.0), size);
        assert!((r.center().x - 250.0).abs() < 0.01 && (r.width() / r.height() - 2.0).abs() < 0.01 && r.min.x >= 0.0, "{r:?}");
        assert_eq!(crop_of(rect(10.4, 9.6, 100.2, 50.0), size), Crop { x: 10, y: 10, w: 100, h: 50 });
    }
}

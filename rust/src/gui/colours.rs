//! The colours of raw photos, and true colours with a photo of a colour card.

use super::look::{self, card, message, name, note, title, wide_button};
use super::stage::{self, Canvas, Prepared, View};
use super::{App, Message};
use crate::card::{Card, Edition, Refusal, measure_turned, middle, place, shown};
use crate::picture::{Picture, is_raw, name_of, readable};
use crate::problem::Problem;
use crate::profile::Space;
use eframe::egui::{self, Color32, PointerButton, Pos2, Rect, Stroke, Ui, Vec2, pos2, vec2};
use std::path::Path;

/// The photo of a card is open and its corners are being put into place.
pub struct CardPhoto {
    picture: Picture,
    canvas: Canvas,
    view: View,
    edition: Edition,
    corners: [[f64; 2]; 4],
    held: Option<usize>,
    found: Result<Card, Refusal>,
}

impl CardPhoto {
    fn measure(&mut self) {
        self.found = measure_turned(&self.picture, &self.corners, self.edition).map(|(card, _)| card);
    }
}

impl App {
    /// The settings for colours beside the lists of photos.
    pub(super) fn colour_card(&mut self, ui: &mut Ui) {
        let (lang, free) = (self.lang, !self.busy);
        let raw = self.files.iter().chain(self.batch.lines.iter().flat_map(|l| &l.series.files)).any(|f| is_raw(f));
        card(ui, |ui| {
            title(ui, lang.pick("色彩", "Colours"));
            if raw {
                name(ui, lang.pick("RAW 顯影的色域", "Colours of raw photos"));
                let spaces = [(Space::Srgb, "sRGB"), (Space::DisplayP3, "Display P3"), (Space::ProPhoto, "ProPhoto")];
                look::choice(ui, &mut self.space, &spaces);
                note(ui, match self.space {
                    Space::Srgb => lang.pick("到處都能正確顯示。", "Looks right everywhere."),
                    Space::DisplayP3 => lang.pick("較鮮豔的顏色也保留，適合新的手機與螢幕。", "Keeps stronger colours, for new phones and screens."),
                    Space::ProPhoto => lang.pick(
                        "保留相機看得到的所有顏色，適合典藏與後製。請存成 16-bit TIFF 或 PNG。",
                        "Keeps every colour of the camera, for archives and further work. Save it as TIFF or PNG with 16 bits.",
                    ),
                });
            }
            match &self.card {
                Some(c) => {
                    let text = if self.zh() {
                        format!("平均色差 {:.1} → {:.1}（1 以下肉眼難以分辨）。", c.before.0, c.after.0)
                    } else {
                        format!("Mean difference {:.1} → {:.1} (below 1 nobody can see).", c.before.0, c.after.0)
                    };
                    message(ui, look::GOOD, lang.pick("會套用色卡校正", "Colours are put right with a card"), &text);
                    ui.horizontal(|ui| {
                        if ui.add_enabled(free, egui::Button::new(lang.pick("儲存校正檔…", "Save profile…"))).clicked() {
                            self.save_card_profile();
                        }
                        if ui.button(lang.pick("移除", "Remove")).clicked() {
                            self.card = None;
                        }
                    });
                }
                None => {
                    note(ui, lang.pick(
                        "用同樣的燈光與相機設定拍一張 24 色色卡，就能校正成真實的顏色。",
                        "Take a photo of a colour card with 24 patches in the same light and with the same settings to get true colours.",
                    ));
                    ui.horizontal(|ui| {
                        if ui.add_enabled(free, egui::Button::new(lang.pick("色卡照片…", "Photo of a card…"))).clicked() {
                            self.choose_card(true);
                        }
                        if ui.add_enabled(free, egui::Button::new(lang.pick("載入校正檔…", "Load profile…"))).clicked() {
                            self.choose_card(false);
                        }
                    });
                }
            }
        });
    }

    fn choose_card(&mut self, photo: bool) {
        self.busy = true;
        let title = self.t("選擇色卡照片或校正檔", "Choose the photo of a card or a profile").to_string();
        self.spawn(move || {
            let dialog = rfd::FileDialog::new().set_title(title);
            if photo {
                Message::CardPhoto(dialog.add_filter("*", &readable()).pick_file().map(|p| Box::new(open(&p))))
            } else {
                Message::Card(dialog.add_filter("JSON", &["json"]).pick_file().map(|p| Card::read(&p)))
            }
        });
    }

    fn save_card_profile(&mut self) {
        let Some(card) = self.card.clone() else { return };
        self.busy = true;
        self.spawn(move || {
            let file = rfd::FileDialog::new().add_filter("JSON", &["json"]).set_file_name("colour-card.json").save_file();
            Message::Card(file.map(|path| match std::fs::write(&path, format!("{:#}\n", card.to_json())) {
                Ok(()) => Ok(card),
                Err(e) => Err(Problem::Write { name: name_of(&path), cause: e.to_string() }),
            }))
        });
    }

    pub(super) fn card_photo_ready(&mut self, result: Result<(Picture, Prepared), Problem>) {
        match result {
            Ok((picture, image)) => {
                let (w, h) = (picture.pixels.w as f64, picture.pixels.h as f64);
                // the card has the shape of 6 to 4 patches
                let half = (w * 0.3).min(h * 0.3 * 1.5);
                let (l, r, t, b) = (w / 2.0 - half, w / 2.0 + half, h / 2.0 - half / 1.5, h / 2.0 + half / 1.5);
                let mut photo = CardPhoto {
                    canvas: Canvas::new(&self.ctx, "card", image),
                    picture,
                    view: View::default(),
                    edition: Edition::New,
                    corners: [[l, t], [r, t], [r, b], [l, b]],
                    held: None,
                    found: Err(Refusal::NoCard),
                };
                photo.measure();
                self.card_photo = Some(photo);
                self.problem = None;
            }
            Err(problem) => self.problem = Some(problem),
        }
    }

    pub(super) fn card_panel(&mut self, ui: &mut Ui) {
        let lang = self.lang;
        let Some(photo) = &mut self.card_photo else { return };
        let mut done = None;
        card(ui, |ui| {
            title(ui, lang.pick("色卡校正", "Colour card"));
            note(ui, lang.pick(
                "把四個角拖到最外側色塊的外緣，讓小方框落在每個色塊中間。色卡轉了方向也沒關係。",
                "Drag the four corners to the outer edges of the patches in the corners, so that every small frame lies in its patch. The card may lie in any direction.",
            ));
            name(ui, lang.pick("色卡製造時間", "When the card was made"));
            let editions = [
                (Edition::New, lang.pick("2014 年 11 月後", "Since Nov 2014")),
                (Edition::Old, lang.pick("更早", "Before")),
            ];
            if look::choice(ui, &mut photo.edition, &editions) {
                photo.measure();
            }
            match &photo.found {
                Ok(c) => {
                    let text = match lang {
                        crate::problem::Lang::Zh => format!(
                            "平均色差由 {:.1} 降到 {:.1}，最大由 {:.1} 降到 {:.1}。",
                            c.before.0, c.after.0, c.before.1, c.after.1
                        ),
                        crate::problem::Lang::En => format!(
                            "The mean difference falls from {:.1} to {:.1}, the largest one from {:.1} to {:.1}.",
                            c.before.0, c.after.0, c.before.1, c.after.1
                        ),
                    };
                    let good = c.after.0 < 4.0;
                    let headline = if good { lang.pick("找到色卡", "The card was found") } else { lang.pick("不太準，請檢查四個角", "Not very good, check the corners") };
                    message(ui, if good { look::GOOD } else { look::WARN }, headline, &text);
                }
                Err(refusal) => {
                    let text = match refusal {
                        Refusal::Corners => lang.pick("四個角沒有圍出一張色卡，或超出畫面。", "The corners do not enclose a card, or lie outside of the picture."),
                        Refusal::TooBright => lang.pick("白色塊過曝，請降低曝光重拍。", "The white patch is too bright. Take the photo again with less light."),
                        Refusal::TooDark => lang.pick("照片太暗，請增加曝光重拍。", "The photo is too dark. Take it again with more light."),
                        Refusal::NoCard => lang.pick("這個範圍的顏色不像 24 色色卡，請調整四個角。", "This does not look like a card with 24 patches yet. Move the corners."),
                    };
                    message(ui, look::WARN, lang.pick("還不能校正", "Not ready yet"), text);
                }
            }
            if wide_button(ui, true, photo.found.is_ok(), lang.pick("使用這個校正", "Use this"), "").clicked() {
                done = Some(photo.found.clone().ok());
            }
            if wide_button(ui, false, true, lang.pick("取消", "Cancel"), "").clicked() {
                done = Some(None);
            }
        });
        if let Some(card) = done {
            self.card = card.or(self.card.take());
            self.card_photo = None;
        }
    }

    pub(super) fn card_stage(&mut self, ui: &mut Ui, area: Rect) {
        let lang = self.lang;
        let Some(photo) = &mut self.card_photo else { return };
        let sight = stage::show(ui, area, &photo.canvas, &mut photo.view, true);
        let size = photo.canvas.size();
        let on_screen = |c: [f64; 2]| sight.to_screen(pos2(c[0] as f32, c[1] as f32));
        let primary = PointerButton::Primary;
        if sight.response.drag_started_by(primary)
            && let Some(at) = ui.input(|i| i.pointer.press_origin())
        {
            let far = |k: &usize| on_screen(photo.corners[*k]).distance(at);
            photo.held = (0..4).min_by(|a, b| far(a).total_cmp(&far(b))).filter(|k| far(k) < 30.0);
        }
        if let Some(k) = photo.held {
            if sight.response.dragged_by(primary) {
                if let Some(at) = sight.response.interact_pointer_pos() {
                    let at = sight.to_picture(at).clamp(Pos2::ZERO, size.to_pos2());
                    photo.corners[k] = [f64::from(at.x), f64::from(at.y)];
                    photo.measure();
                }
            } else {
                photo.held = None;
            }
        }
        let painter = ui.painter_at(area);
        let line = |a: Pos2, b: Pos2, colour: Color32| {
            painter.line_segment([a, b], Stroke::new(3.0f32, Color32::from_black_alpha(150)));
            painter.line_segment([a, b], Stroke::new(1.5f32, colour));
        };
        let colour = if photo.found.is_ok() { look::GOOD } else { look::WARN };
        let corners = photo.corners;
        for i in 0..24 {
            let [u, v] = middle(i);
            let quarter = |x: f64, y: f64| on_screen(place(&corners, u + x * 0.25 / 6.75, v + y * 0.25 / 4.45));
            let around = [quarter(-1.0, -1.0), quarter(1.0, -1.0), quarter(1.0, 1.0), quarter(-1.0, 1.0)];
            (0..4).for_each(|k| line(around[k], around[(k + 1) % 4], colour));
        }
        // the patches as they should look, to find the right direction
        let step = 22.0;
        let corner = area.right_top() + vec2(-6.0 * step - 16.0, 16.0);
        painter.rect_filled(Rect::from_min_size(corner, vec2(6.0, 4.0) * step).expand(6.0), 6.0, Color32::from_black_alpha(220));
        for i in 0..24 {
            let [r, g, b] = shown(photo.edition, i);
            let at = corner + vec2((i % 6) as f32, (i / 6) as f32) * step;
            painter.rect_filled(Rect::from_min_size(at, Vec2::splat(step - 2.0)), 2.0, Color32::from_rgb(r, g, b));
        }
        for k in 0..4 {
            line(on_screen(corners[k]), on_screen(corners[(k + 1) % 4]), Color32::WHITE);
        }
        for k in 0..4 {
            let r = if photo.held == Some(k) { 10.0 } else { 8.0 };
            painter.circle(on_screen(corners[k]), r, look::ACCENT_LIGHT, Stroke::new(2.0f32, Color32::BLACK));
        }
        let words = stage::Words {
            fit: lang.pick("符合", "Fit"),
            closer: lang.pick("放大（+）", "Zoom in (+)"),
            farther: lang.pick("縮小（−）", "Zoom out (−)"),
            pixels: "1:1",
        };
        stage::zoom_buttons(ui, area, &photo.canvas, &mut photo.view, &words);
        look::badge(ui, area.min + vec2(16.0, 16.0), colour, lang.pick("色卡照片", "Photo of the card"));
    }
}

/// Reads the photo of a card, raw photos with all their colours.
pub fn open(path: &Path) -> Result<(Picture, Prepared), Problem> {
    let picture = Picture::read_as(path, Space::ProPhoto)?;
    let image = Prepared::new(&picture);
    Ok((picture, image))
}

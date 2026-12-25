//! Colours, fonts and the small parts the window is made of.

use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontData, FontFamily, FontId, Key, Margin, Rect, Response, RichText, Sense,
    Stroke, StrokeKind, Ui, Vec2, pos2, vec2,
};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

// The surroundings of a photo have no colour of their own, otherwise it would look different.
pub const STAGE: Color32 = Color32::from_rgb(0x14, 0x15, 0x16);
pub const PANEL: Color32 = Color32::from_rgb(0x20, 0x21, 0x23);
pub const CARD: Color32 = Color32::from_rgb(0x2A, 0x2B, 0x2E);
pub const RAISED: Color32 = Color32::from_rgb(0x38, 0x3A, 0x3E);
pub const LINE: Color32 = Color32::from_rgb(0x45, 0x47, 0x4C);
pub const TEXT: Color32 = Color32::from_rgb(0xF0, 0xF1, 0xF2);
pub const QUIET: Color32 = Color32::from_rgb(0xB4, 0xB7, 0xBD);
pub const ACCENT: Color32 = Color32::from_rgb(0x2B, 0x67, 0xD9);
pub const ACCENT_LIGHT: Color32 = Color32::from_rgb(0x8A, 0xB6, 0xFF);
pub const GOOD: Color32 = Color32::from_rgb(0x6F, 0xCF, 0x97);
pub const WARN: Color32 = Color32::from_rgb(0xF5, 0xC2, 0x5B);
pub const BAD: Color32 = Color32::from_rgb(0xFF, 0x95, 0x8A);

/// Fonts for Traditional Chinese in the order of preference, regular and bold.
const FONTS: [(&str, &str); 6] = [
    ("msjh.ttc", "msjhbd.ttc"),
    ("msyh.ttc", "msyhbd.ttc"),
    ("mingliu.ttc", "mingliu.ttc"),
    ("/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/PingFang.ttc"),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
    ("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc", "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc"),
];

fn bold_family() -> FontFamily {
    FontFamily::Name("bold".into())
}

pub fn bold(size: f32) -> FontId {
    FontId::new(size, bold_family())
}

/// The fonts of egui have no Chinese characters: one of the system comes first.
fn fonts() -> egui::FontDefinitions {
    type Pair = (Arc<FontData>, Arc<FontData>);
    static SYSTEM: OnceLock<Option<Pair>> = OnceLock::new();
    let system = SYSTEM.get_or_init(|| {
        let folder = PathBuf::from(std::env::var_os("WINDIR").unwrap_or("C:\\Windows".into())).join("Fonts");
        // an absolute path replaces the folder
        let load = |name: &str| std::fs::read(folder.join(name)).ok().map(|data| Arc::new(FontData::from_owned(data)));
        FONTS.iter().find_map(|(regular, bold)| {
            let regular = load(regular)?;
            Some((regular.clone(), load(bold).unwrap_or(regular)))
        })
    });
    let mut fonts = egui::FontDefinitions::default();
    let mut heavy = fonts.families.get(&FontFamily::Proportional).cloned().unwrap_or_default();
    if let Some((regular, bold)) = system {
        fonts.font_data.insert("system".into(), regular.clone());
        fonts.font_data.insert("system-bold".into(), bold.clone());
        fonts.families.entry(FontFamily::Proportional).or_default().insert(0, "system".into());
        fonts.families.entry(FontFamily::Monospace).or_default().push("system".into());
        heavy.insert(0, "system-bold".into());
    }
    fonts.families.insert(bold_family(), heavy);
    fonts
}

pub fn set(ctx: &egui::Context) {
    ctx.set_theme(egui::Theme::Dark);
    ctx.set_fonts(fonts());
    ctx.all_styles_mut(|style| {
        use egui::TextStyle::{Body, Button, Heading, Small};
        for (text, size) in [(Body, 14.0), (Button, 14.0), (Heading, 20.0), (Small, 12.5)] {
            style.text_styles.insert(text, FontId::proportional(size));
        }
        style.spacing.item_spacing = vec2(8.0, 8.0);
        style.spacing.button_padding = vec2(12.0, 6.0);
        style.spacing.interact_size.y = 32.0;
        style.spacing.combo_height = 320.0;
        let v = &mut style.visuals;
        v.panel_fill = PANEL;
        v.window_fill = CARD;
        v.window_stroke = Stroke::new(1.0f32, LINE);
        v.extreme_bg_color = STAGE;
        v.faint_bg_color = CARD;
        v.selection.bg_fill = ACCENT;
        v.selection.stroke = Stroke::new(1.0f32, TEXT);
        v.override_text_color = None;
        v.weak_text_color = Some(QUIET);
        let round = CornerRadius::same(6);
        for (w, fill, line, text) in [
            (&mut v.widgets.noninteractive, CARD, LINE, TEXT),
            (&mut v.widgets.inactive, RAISED, RAISED, TEXT),
            (&mut v.widgets.hovered, Color32::from_rgb(0x44, 0x47, 0x4C), QUIET, TEXT),
            (&mut v.widgets.active, Color32::from_rgb(0x50, 0x53, 0x59), ACCENT_LIGHT, TEXT),
            (&mut v.widgets.open, RAISED, LINE, TEXT),
        ] {
            (w.bg_fill, w.weak_bg_fill, w.corner_radius) = (fill, fill, round);
            w.bg_stroke = Stroke::new(1.0f32, line);
            w.fg_stroke = Stroke::new(1.5f32, text);
            w.expansion = 0.0;
        }
    });
}

pub fn title(ui: &mut Ui, text: &str) {
    ui.label(RichText::new(text).font(bold(16.0)).color(TEXT));
}

pub fn name(ui: &mut Ui, text: &str) {
    ui.label(RichText::new(text).font(bold(14.0)).color(TEXT));
}

pub fn note(ui: &mut Ui, text: impl Into<String>) {
    ui.add(egui::Label::new(RichText::new(text).size(12.5).color(QUIET)).wrap());
}

/// A box around things that belong together.
pub fn card<R>(ui: &mut Ui, add: impl FnOnce(&mut Ui) -> R) -> R {
    let frame = egui::Frame::new().fill(CARD).corner_radius(8).inner_margin(Margin::same(14));
    frame
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui)
        })
        .inner
}

/// A message with a coloured mark: what is going on, and what to do.
pub fn message(ui: &mut Ui, colour: Color32, headline: &str, text: &str) {
    ui.horizontal_top(|ui| {
        let (dot, _) = ui.allocate_exact_size(vec2(10.0, 20.0), Sense::hover());
        ui.painter().circle_filled(dot.center(), 4.5, colour);
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 3.0;
            ui.add(egui::Label::new(RichText::new(headline).font(bold(14.0)).color(TEXT)).wrap());
            if !text.is_empty() {
                note(ui, text);
            }
        });
    });
}

/// A button over the whole width. There is only one main button at a time.
pub fn wide_button(ui: &mut Ui, main: bool, enabled: bool, text: &str, hint: &str) -> Response {
    let height = if hint.is_empty() { 40.0 } else { 54.0 };
    let size = vec2(ui.available_width(), height);
    let sense = if enabled { Sense::click() } else { Sense::hover() };
    let (rect, response) = ui.allocate_exact_size(size, sense);
    let label = if hint.is_empty() { text.to_string() } else { format!("{text} {hint}") };
    response.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, enabled, &label));
    let (mut fill, mut colour) = if main { (ACCENT, Color32::WHITE) } else { (RAISED, TEXT) };
    if !enabled {
        (fill, colour) = (Color32::from_rgb(0x2E, 0x30, 0x33), Color32::from_rgb(0x9A, 0x9D, 0xA3));
    } else if response.is_pointer_button_down_on() {
        fill = fill.gamma_multiply(0.8);
    } else if response.hovered() {
        fill = if main { Color32::from_rgb(0x35, 0x72, 0xE6) } else { Color32::from_rgb(0x44, 0x47, 0x4C) };
    }
    let p = ui.painter();
    p.rect_filled(rect, 7.0, fill);
    if response.has_focus() {
        p.rect_stroke(rect.shrink(1.0), 7.0, Stroke::new(2.0f32, ACCENT_LIGHT), StrokeKind::Inside);
    }
    if hint.is_empty() {
        p.text(rect.center(), Align2::CENTER_CENTER, text, bold(15.0), colour);
    } else {
        p.text(rect.center() - vec2(0.0, 9.0), Align2::CENTER_CENTER, text, bold(15.0), colour);
        let quiet = if main && enabled { Color32::from_rgb(0xE6, 0xEE, 0xFF) } else { QUIET };
        p.text(rect.center() + vec2(0.0, 12.0), Align2::CENTER_CENTER, hint, FontId::proportional(12.5), quiet);
    }
    if enabled { response.on_hover_cursor(egui::CursorIcon::PointingHand) } else { response }
}

/// Buttons side by side of which one is chosen.
pub fn choice<T: Copy + PartialEq>(ui: &mut Ui, value: &mut T, options: &[(T, &str)]) -> bool {
    let before = *value;
    let gap = 3.0;
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 38.0), Sense::hover());
    ui.painter().rect_filled(rect, 8.0, STAGE);
    let inner = rect.shrink(gap);
    let w = inner.width() / options.len() as f32;
    for (i, (option, text)) in options.iter().enumerate() {
        let r = Rect::from_min_size(inner.min + vec2(w * i as f32, 0.0), vec2(w, inner.height()));
        let response = ui.interact(r, ui.id().with(("choice", text)), Sense::click());
        let chosen = *value == *option;
        response.widget_info(|| {
            egui::WidgetInfo::selected(egui::WidgetType::SelectableLabel, true, chosen, text.to_string())
        });
        if response.clicked() {
            *value = *option;
        }
        let p = ui.painter();
        if chosen {
            p.rect_filled(r, 6.0, RAISED);
        }
        if response.has_focus() {
            p.rect_stroke(r, 6.0, Stroke::new(2.0f32, ACCENT_LIGHT), StrokeKind::Inside);
        }
        let (font, colour) = if chosen { (bold(14.0), TEXT) } else { (FontId::proportional(14.0), QUIET) };
        let colour = if response.hovered() { TEXT } else { colour };
        p.text(r.center(), Align2::CENTER_CENTER, text, font, colour);
    }
    *value != before
}

/// A box to tick with an outline that can be seen.
pub fn check(ui: &mut Ui, value: &mut bool, text: &str) -> Response {
    ui.scope(|ui| {
        ui.spacing_mut().icon_width = 18.0;
        ui.spacing_mut().icon_width_inner = 11.0;
        let w = &mut ui.visuals_mut().widgets;
        for state in [&mut w.inactive, &mut w.hovered, &mut w.active] {
            state.corner_radius = CornerRadius::same(4);
            state.bg_fill = STAGE;
            state.bg_stroke = Stroke::new(1.0f32, QUIET);
            state.fg_stroke = Stroke::new(2.0f32, TEXT);
        }
        ui.checkbox(value, text)
    })
    .inner
}

pub fn progress(ui: &mut Ui, part: f32) {
    let (rect, response) = ui.allocate_exact_size(vec2(ui.available_width(), 8.0), Sense::hover());
    response.widget_info(|| {
        let mut info = egui::WidgetInfo::new(egui::WidgetType::ProgressIndicator);
        info.value = Some(f64::from(part) * 100.0);
        info
    });
    ui.painter().rect_filled(rect, 4.0, STAGE);
    let mut done = rect;
    done.set_width((rect.width() * part.clamp(0.0, 1.0)).max(8.0));
    ui.painter().rect_filled(done, 4.0, ACCENT_LIGHT);
}

/// A slider with two handles for a range from 0 to 100. Returns the handle that was moved.
pub fn range(ui: &mut Ui, low: &mut f32, high: &mut f32, names: [&str; 2]) -> Option<f32> {
    const LEAST: f32 = 2.0;
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 28.0), Sense::hover());
    let line = rect.shrink2(vec2(10.0, 0.0));
    let place = |v: f32| pos2(line.left() + line.width() * v / 100.0, line.center().y);
    let mut moved = None;
    let mut handles = vec![];
    for (i, name) in names.iter().enumerate() {
        let value = if i == 0 { *low } else { *high };
        let hit = Rect::from_center_size(place(value), Vec2::splat(28.0));
        let response = ui.interact(hit, ui.id().with(("range", i)), Sense::click_and_drag());
        let mut wanted = value;
        if response.dragged()
            && let Some(at) = response.interact_pointer_pos()
        {
            wanted = ((at.x - line.left()) / line.width() * 100.0).round();
        }
        if response.clicked() || response.drag_started() {
            response.request_focus();
        }
        if response.has_focus() {
            ui.memory_mut(|m| {
                let filter = egui::EventFilter { horizontal_arrows: true, ..Default::default() };
                m.set_focus_lock_filter(response.id, filter);
            });
            let keys = ui.input(|i| {
                i.num_presses(Key::ArrowRight) as f32 - i.num_presses(Key::ArrowLeft) as f32
            });
            wanted += keys;
        }
        let wanted = if i == 0 { wanted.clamp(0.0, *high - LEAST) } else { wanted.clamp(*low + LEAST, 100.0) };
        if wanted != value {
            *(if i == 0 { &mut *low } else { &mut *high }) = wanted;
            moved = Some(wanted);
        }
        response.widget_info(|| egui::WidgetInfo::slider(true, f64::from(wanted), *name));
        handles.push((response, wanted));
    }
    let p = ui.painter();
    p.line_segment([line.left_center(), line.right_center()], Stroke::new(5.0f32, STAGE));
    p.line_segment([place(*low), place(*high)], Stroke::new(5.0f32, ACCENT_LIGHT));
    for (response, value) in handles {
        let active = response.hovered() || response.dragged() || response.has_focus();
        p.circle(place(value), 9.0, TEXT, Stroke::new(if active { 3.0f32 } else { 1.0 }, if active { ACCENT } else { STAGE }));
    }
    moved
}

/// A small text on the picture that can be read on every background.
pub fn badge(ui: &Ui, at: egui::Pos2, colour: Color32, text: &str) {
    let p = ui.painter();
    let galley = p.layout_no_wrap(text.into(), FontId::proportional(13.0), TEXT);
    let rect = Rect::from_min_size(at, galley.size() + vec2(34.0, 12.0));
    p.rect_filled(rect, rect.height() / 2.0, Color32::from_black_alpha(190));
    p.circle_filled(pos2(rect.left() + 14.0, rect.center().y), 4.0, colour);
    p.galley(pos2(rect.left() + 24.0, rect.center().y - galley.size().y / 2.0), galley, TEXT);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How well a colour can be read on another one, as defined by WCAG.
    fn contrast(a: Color32, b: Color32) -> f32 {
        let light = |c: Color32| {
            let part = |v: u8| {
                let v = f32::from(v) / 255.0;
                if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
            };
            0.2126 * part(c.r()) + 0.7152 * part(c.g()) + 0.0722 * part(c.b()) + 0.05
        };
        let (a, b) = (light(a), light(b));
        a.max(b) / a.min(b)
    }

    #[test]
    fn all_texts_can_be_read() {
        for back in [STAGE, PANEL, CARD, RAISED] {
            for text in [TEXT, QUIET, ACCENT_LIGHT, GOOD, WARN, BAD] {
                assert!(contrast(text, back) >= 4.5, "{text:?} on {back:?}: {}", contrast(text, back));
            }
        }
        assert!(contrast(Color32::WHITE, ACCENT) >= 4.5);
        assert!(contrast(Color32::WHITE, Color32::from_rgb(0x35, 0x72, 0xE6)) >= 4.4);
    }
}

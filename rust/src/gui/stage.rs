//! The large area with the picture: fits it into the window, or shows every pixel of it.

use super::look;
use crate::cv::{Mat, resize};
use crate::picture::Picture;
use crate::profile::Screen;
use crate::retouch::Area;
use eframe::egui::{
    self, Color32, ColorImage, Context, Key, PointerButton, Pos2, Rect, Response, Sense, TextureHandle, TextureOptions, Ui, Vec2, pos2, vec2,
};
use rayon::prelude::*;

/// The longest side of the image that is shown as a whole.
const WHOLE: usize = 2048;
const TILE: usize = 2048;
/// More pixels than this are shown with half of the size, for the memory of the graphics card.
const MOST: usize = 120_000_000;

/// A picture made ready for the graphics card, in a thread that has time for it.
pub struct Prepared {
    size: [usize; 2],
    whole: ColorImage,
    tiles: Vec<([usize; 2], ColorImage)>,
    /// pixels of the picture for one pixel of the tiles
    step: usize,
}

pub fn colour_image(w: usize, h: usize, rgb: &[u8]) -> ColorImage {
    let pixels = rgb.par_chunks_exact(3).map(|p| Color32::from_rgb(p[0], p[1], p[2])).collect();
    ColorImage::new([w, h], pixels)
}

/// Makes a picture smaller for the screen.
pub fn small_image(picture: &Picture, longest: usize) -> ColorImage {
    let (w, h) = resize::fit(picture.pixels.w, picture.pixels.h, longest);
    let small = resize::resize(&picture.pixels.map(f32::from), w, h).map(|v| (v + 0.5) as u16);
    let bytes: Mat<u8> = Screen::new(picture.profile.as_deref()).bytes(&small);
    colour_image(w, h, &bytes.data)
}

impl Prepared {
    pub fn new(picture: &Picture) -> Self {
        let (w, h) = picture.size();
        let step = if w * h > MOST { 2 } else { 1 };
        let bytes = Screen::new(picture.profile.as_deref()).bytes(&picture.pixels);
        let (tw, th) = (w.div_ceil(step), h.div_ceil(step));
        let corners: Vec<[usize; 2]> =
            (0..th).step_by(TILE).flat_map(|y| (0..tw).step_by(TILE).map(move |x| [x, y])).collect();
        let tiles = corners
            .into_par_iter()
            .map(|[x0, y0]| {
                let (cw, ch) = ((tw - x0).min(TILE), (th - y0).min(TILE));
                let mut pixels = Vec::with_capacity(cw * ch);
                for y in y0..y0 + ch {
                    let row = bytes.row(y * step);
                    pixels.extend((x0..x0 + cw).map(|x| {
                        let p = &row[x * step * 3..];
                        Color32::from_rgb(p[0], p[1], p[2])
                    }));
                }
                ([x0, y0], ColorImage::new([cw, ch], pixels))
            })
            .collect();
        Prepared { size: [w, h], whole: small_image(picture, WHOLE), tiles, step }
    }
}

/// A picture on the graphics card.
pub struct Canvas {
    size: Vec2,
    whole: TextureHandle,
    tiles: Vec<(Rect, TextureHandle)>,
    step: usize,
}

/// Enlarged pixels stay visible as they are.
const SHARP: TextureOptions = TextureOptions { magnification: egui::TextureFilter::Nearest, ..TextureOptions::LINEAR };

impl Canvas {
    pub fn new(ctx: &Context, name: &str, p: Prepared) -> Self {
        let step = p.step as f32;
        let tiles = p
            .tiles
            .into_iter()
            .map(|([x, y], image)| {
                let size = vec2(image.size[0] as f32, image.size[1] as f32) * step;
                let rect = Rect::from_min_size(pos2(x as f32, y as f32) * step, size);
                (rect, ctx.load_texture(format!("{name} {x} {y}"), image, SHARP))
            })
            .collect();
        Canvas {
            size: vec2(p.size[0] as f32, p.size[1] as f32),
            whole: ctx.load_texture(name, p.whole, TextureOptions::LINEAR),
            tiles,
            step: p.step,
        }
    }

    pub fn size(&self) -> Vec2 {
        self.size
    }

    /// The whole picture in one small image.
    pub fn whole(&self) -> &TextureHandle {
        &self.whole
    }

    /// Shows what has changed in a part of the picture.
    pub fn update(&mut self, area: Area, pixels: &Mat<u16>, screen: &Screen) {
        let step = self.step;
        for (rect, texture) in &mut self.tiles {
            let [tw, th] = texture.size();
            let (left, top) = (rect.min.x as usize / step, rect.min.y as usize / step);
            let (x0, x1) = ((area.x0 / step).max(left), area.x1.div_ceil(step).min(left + tw));
            let (y0, y1) = ((area.y0 / step).max(top), area.y1.div_ceil(step).min(top + th));
            if x0 >= x1 || y0 >= y1 {
                continue;
            }
            let mut part = Mat::new(x1 - x0, y1 - y0, 3);
            part.par_rows().for_each(|(y, out)| {
                let row = pixels.row((y0 + y) * step);
                for (x, out) in out.chunks_exact_mut(3).enumerate() {
                    out.copy_from_slice(&row[(x0 + x) * step * 3..][..3]);
                }
            });
            let image = colour_image(part.w, part.h, &screen.bytes(&part).data);
            texture.set_partial([x0 - left, y0 - top], image, SHARP);
        }
        let [ww, wh] = self.whole.size();
        let (w, h) = pixels.size();
        let (x0, x1) = (area.x0 * ww / w, (area.x1 * ww).div_ceil(w).min(ww));
        let (y0, y1) = (area.y0 * wh / h, (area.y1 * wh).div_ceil(h).min(wh));
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let mut part: Mat<u16> = Mat::new(x1 - x0, y1 - y0, 3);
        part.par_rows().for_each(|(y, out)| {
            let rows = (y0 + y) * h / wh..((y0 + y + 1) * h).div_ceil(wh);
            for (x, out) in out.chunks_exact_mut(3).enumerate() {
                let columns = (x0 + x) * w / ww..((x0 + x + 1) * w).div_ceil(ww);
                let mut sum = [0u64; 3];
                for row in rows.clone().map(|y| pixels.row(y)) {
                    for p in row[columns.start * 3..columns.end * 3].chunks_exact(3) {
                        (0..3).for_each(|c| sum[c] += u64::from(p[c]));
                    }
                }
                let n = (rows.len() * columns.len()) as u64;
                (0..3).for_each(|c| out[c] = ((sum[c] + n / 2) / n) as u16);
            }
        });
        let image = colour_image(part.w, part.h, &screen.bytes(&part).data);
        self.whole.set_partial([x0, y0], image, TextureOptions::LINEAR);
    }
}

/// Which part of the picture is visible.
#[derive(Clone, Copy, Debug)]
pub struct View {
    /// pixels of the screen for one pixel of the picture, `None` to fit it into the area
    zoom: Option<f32>,
    /// the place of the picture in the middle of the area, from 0 to 1
    centre: Vec2,
}

impl Default for View {
    fn default() -> Self {
        View { zoom: None, centre: Vec2::splat(0.5) }
    }
}

const STEPS: f32 = 1.25;
const LARGEST: f32 = 8.0;

impl View {
    fn fitting(area: Rect, size: Vec2, dots: f32) -> f32 {
        (area.width() / size.x).min(area.height() / size.y) * dots
    }

    pub fn middle(&self) -> Vec2 {
        self.centre
    }

    /// Changes the zoom so that the place under `at` stays where it is.
    fn zoom_to(&mut self, zoom: f32, at: egui::Pos2, area: Rect, size: Vec2, dots: f32) {
        let fit = Self::fitting(area, size, dots);
        let old = self.zoom.unwrap_or(fit);
        let zoom = zoom.min(LARGEST.max(fit));
        if zoom <= fit * 1.001 {
            *self = View::default();
            return;
        }
        let away = (at - area.center()) * dots;
        self.centre += away * (1.0 / old - 1.0 / zoom) / size;
        self.zoom = Some(zoom);
    }

    /// Shows a part of the picture with something around it.
    pub fn look_at(&mut self, part: Rect, area: Rect, size: Vec2, dots: f32) {
        let around = part.expand(part.size().max_elem().max(120.0) * 0.75);
        let fit = Self::fitting(area, size, dots);
        let zoom = Self::fitting(area, around.size(), dots).min(2.0);
        self.zoom = (zoom > fit).then_some(zoom);
        self.centre = if zoom > fit { part.center().to_vec2() / size } else { Vec2::splat(0.5) };
    }

    /// Does not let the picture leave the area.
    fn hold(&mut self, area: Rect, size: Vec2, dots: f32) {
        let Some(zoom) = self.zoom else { return };
        let half = area.size() * dots / (size * zoom) * 0.5;
        for k in 0..2 {
            self.centre[k] =
                if half[k] >= 0.5 { 0.5 } else { self.centre[k].clamp(half[k], 1.0 - half[k]) };
        }
    }
}

/// Words of the zoom buttons.
pub struct Words<'a> {
    pub fit: &'a str,
    pub closer: &'a str,
    pub farther: &'a str,
    pub pixels: &'a str,
}

/// Where the picture is on the screen.
pub struct Sight {
    origin: Pos2,
    /// points of the screen for one pixel of the picture
    pub scale: f32,
    pub response: Response,
    /// where the zoom buttons are
    bar: Rect,
}

impl Sight {
    pub fn to_screen(&self, at: Pos2) -> Pos2 {
        self.origin + at.to_vec2() * self.scale
    }

    pub fn to_picture(&self, at: Pos2) -> Pos2 {
        ((at - self.origin) / self.scale).to_pos2()
    }

    pub fn rect(&self, r: Rect) -> Rect {
        Rect::from_min_max(self.to_screen(r.min), self.to_screen(r.max))
    }

    /// The place of the picture under the pointer.
    pub fn pointer(&self) -> Option<Pos2> {
        self.response.hover_pos().filter(|at| !self.bar.contains(*at)).map(|at| self.to_picture(at))
    }
}

fn bar(area: Rect) -> Rect {
    Rect::from_center_size(pos2(area.center().x, area.bottom() - 34.0), vec2(330.0, 44.0))
}

/// Shows the picture. The left button of the mouse moves it, unless a `tool` needs that button.
pub fn show(ui: &mut Ui, area: Rect, canvas: &Canvas, view: &mut View, tool: bool) -> Sight {
    let dots = ui.ctx().pixels_per_point();
    let size = canvas.size;
    let bar = bar(area);
    let response = ui.interact(area, ui.id().with("stage"), Sense::click_and_drag());
    let fit = View::fitting(area, size, dots);
    let now = view.zoom.unwrap_or(fit);
    let moving = response.dragged_by(PointerButton::Middle)
        || response.dragged_by(PointerButton::Secondary)
        || !tool && response.dragged();
    if moving && view.zoom.is_some() {
        view.centre -= response.drag_delta() * dots / (size * now);
    }
    if let Some(at) = response.hover_pos().filter(|at| !bar.contains(*at)) {
        let (wheel, pinch) = ui.input(|i| (i.smooth_scroll_delta().y, i.zoom_delta()));
        let factor = if pinch != 1.0 { pinch } else { (wheel * 0.004).exp() };
        if factor != 1.0 {
            view.zoom_to(now * factor, at, area, size, dots);
        }
        if response.double_clicked() && !tool {
            // to the real pixels and back
            if view.zoom.is_some() { *view = View::default() } else { view.zoom_to(1.0f32.max(fit * 2.0), at, area, size, dots) }
        }
    }
    let typing = ui.ctx().text_edit_focused();
    let key = |keys: &[Key]| !typing && ui.input(|i| !i.modifiers.any() && keys.iter().any(|k| i.key_pressed(*k)));
    if key(&[Key::Plus, Key::Equals]) {
        view.zoom_to(now * STEPS, area.center(), area, size, dots);
    }
    if key(&[Key::Minus]) {
        view.zoom_to(now / STEPS, area.center(), area, size, dots);
    }
    if key(&[Key::Num0]) {
        *view = View::default();
    }
    if key(&[Key::Num1]) {
        view.zoom_to(1.0, area.center(), area, size, dots);
    }
    view.hold(area, size, dots);

    let zoom = view.zoom.unwrap_or(fit);
    let shown = size * zoom / dots;
    let origin = area.center() - view.centre * shown;
    let painter = ui.painter_at(area);
    let everything = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
    let whole = canvas.whole.size_vec2().x / size.x;
    if zoom <= whole * 1.05 {
        painter.image(canvas.whole.id(), Rect::from_min_size(origin, shown), everything, Color32::WHITE);
    } else {
        for (rect, texture) in &canvas.tiles {
            let r = Rect::from_min_size(origin + rect.min.to_vec2() * zoom / dots, rect.size() * zoom / dots);
            if r.intersects(area) {
                painter.image(texture.id(), r, everything, Color32::WHITE);
            }
        }
    }
    let response = if moving {
        response.on_hover_cursor(egui::CursorIcon::Grabbing)
    } else if view.zoom.is_some() && !tool {
        response.on_hover_cursor(egui::CursorIcon::Grab)
    } else {
        response
    };
    Sight { origin, scale: zoom / dots, response, bar }
}

/// The buttons to zoom, on top of everything.
pub fn zoom_buttons(ui: &mut Ui, area: Rect, canvas: &Canvas, view: &mut View, words: &Words) {
    let dots = ui.ctx().pixels_per_point();
    let (size, bar) = (canvas.size, bar(area));
    let zoom = view.zoom.unwrap_or(View::fitting(area, size, dots));
    ui.painter_at(area).rect_filled(bar, 10.0, Color32::from_black_alpha(205));
    ui.scope_builder(egui::UiBuilder::new().max_rect(bar.shrink(6.0)).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let button = |ui: &mut Ui, text: &str, width: f32, hint: &str| {
            ui.add_sized([width, 32.0], egui::Button::new(text)).on_hover_text(hint).clicked()
        };
        if button(ui, "−", 40.0, words.farther) {
            view.zoom_to(zoom / STEPS, area.center(), area, size, dots);
        }
        let percent = format!("{:.0}%", zoom * 100.0);
        ui.add_sized([62.0, 32.0], egui::Label::new(egui::RichText::new(percent).color(look::TEXT)));
        if button(ui, "+", 40.0, words.closer) {
            view.zoom_to(zoom * STEPS, area.center(), area, size, dots);
        }
        if button(ui, words.fit, 76.0, "0") {
            *view = View::default();
        }
        if button(ui, words.pixels, 70.0, "1") {
            view.zoom_to(1.0, area.center(), area, size, dots);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_place_under_the_pointer_stays() {
        let area = Rect::from_min_size(pos2(0.0, 0.0), vec2(800.0, 600.0));
        let size = vec2(4000.0, 3000.0);
        let mut view = View::default();
        let at = pos2(200.0, 150.0);
        // what is at a place of the screen
        let seen = |v: &View| v.centre * size + (at - area.center()) / v.zoom.unwrap_or(0.2);
        let before = seen(&view);
        view.zoom_to(1.0, at, area, size, 1.0);
        assert!((seen(&view) - before).length() < 0.1);
        view.zoom_to(3.0, at, area, size, 1.0);
        assert!((seen(&view) - before).length() < 0.1);
        view.centre = vec2(-3.0, 0.5);
        view.hold(area, size, 1.0);
        assert!((view.centre.x - 800.0 / 4000.0 / 3.0 / 2.0).abs() < 1e-5);
        view.zoom_to(0.01, at, area, size, 1.0);
        assert!(view.zoom.is_none());
    }

    #[test]
    fn a_place_is_shown_with_its_surroundings() {
        let area = Rect::from_min_size(pos2(0.0, 0.0), vec2(800.0, 600.0));
        let size = vec2(4000.0, 3000.0);
        let mut view = View::default();
        let part = Rect::from_min_size(pos2(1000.0, 600.0), vec2(400.0, 200.0));
        view.look_at(part, area, size, 1.0);
        assert!((view.zoom.unwrap() - 600.0 / 800.0).abs() < 1e-4 && view.centre == vec2(0.3, 700.0 / 3000.0), "{view:?}");
        view.look_at(Rect::from_min_size(pos2(0.0, 0.0), size), area, size, 1.0);
        assert!(view.zoom.is_none());
    }

    #[test]
    fn tiles_cover_the_picture() {
        let picture = Picture::from_bytes(2100, 90, &vec![7; 2100 * 90 * 3]);
        let p = Prepared::new(&picture);
        assert_eq!(p.tiles.iter().map(|(at, i)| (*at, i.size)).collect::<Vec<_>>(), [([0, 0], [2048, 90]), ([2048, 0], [52, 90])]);
        assert_eq!(p.whole.size[0], 2048);
    }
}

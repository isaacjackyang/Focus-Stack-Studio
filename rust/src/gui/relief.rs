//! The finished picture as a relief that can be turned: high is where the first or the last photo
//! was sharp. It shows the shape, but it is no measurement.

use super::look;
use crate::cv::{Plane, resize};
use eframe::egui::{self, Color32, Mesh, Rect, Sense, TextureHandle, Ui, Vec2, pos2, vec2};

/// The points along the longer side.
const POINTS: usize = 200;

pub struct Relief {
    w: usize,
    h: usize,
    /// from 0 for the first photo to 1 for the last one
    depth: Vec<f32>,
    /// the longer side is 1
    size: Vec2,
    turn: Vec2,
    zoom: f32,
    pub height: f32,
    /// the first photo is in front
    pub first_near: bool,
}

const TURN: Vec2 = vec2(0.45, -0.35);

impl Relief {
    pub fn new(depth: &Plane, photos: usize) -> Self {
        let (w, h) = resize::fit(depth.w, depth.h, POINTS);
        let top = (photos.max(2) - 1) as f32;
        let small = resize::resize(depth, w.max(2), h.max(2)).map(|v| v / top);
        let size = vec2(depth.w as f32, depth.h as f32) / depth.w.max(depth.h) as f32;
        Relief { w: small.w, h: small.h, depth: small.data, size, turn: TURN, zoom: 1.0, height: 0.35, first_near: false }
    }

    pub fn straight(&mut self) {
        (self.turn, self.zoom) = (TURN, 1.0);
    }

    /// Where the points are: on the plane of the screen, and how near they are.
    fn points(&self) -> Vec<(Vec2, f32)> {
        let ((sx, cx), (sy, cy)) = (self.turn.x.sin_cos(), self.turn.y.sin_cos());
        let side = if self.first_near { -1.0 } else { 1.0 };
        (0..self.w * self.h)
            .map(|i| {
                let x = ((i % self.w) as f32 / (self.w - 1) as f32 - 0.5) * self.size.x;
                let y = ((i / self.w) as f32 / (self.h - 1) as f32 - 0.5) * self.size.y;
                let z = (self.depth[i] - 0.5) * side * self.height;
                let (x, z) = (x * cx + z * sx, z * cx - x * sx);
                let (y, z) = (y * cy + z * sy, z * cy - y * sy);
                // what is nearer looks a little larger
                (vec2(x, y) * (3.0 / (3.0 - z)), z)
            })
            .collect()
    }

    pub fn show(&mut self, ui: &mut Ui, area: Rect, texture: &TextureHandle) {
        let response = ui.interact(area, ui.id().with("relief"), Sense::click_and_drag());
        if response.dragged() {
            let by = response.drag_delta() / area.size().min_elem() * 3.0;
            self.turn = (self.turn + by).clamp(Vec2::splat(-1.4), Vec2::splat(1.4));
        }
        if response.hovered() {
            let (wheel, pinch) = ui.input(|i| (i.smooth_scroll_delta().y, i.zoom_delta()));
            let factor = if pinch != 1.0 { pinch } else { (wheel * 0.004).exp() };
            self.zoom = (self.zoom * factor).clamp(0.5, 8.0);
        }
        if response.double_clicked() {
            self.straight();
        }
        let scale = (area.width() / self.size.x).min(area.height() / self.size.y) * 0.82 * self.zoom;
        let points = self.points();
        let mut mesh = Mesh::with_texture(texture.id());
        for (i, (at, _)) in points.iter().enumerate() {
            let uv = pos2((i % self.w) as f32 / (self.w - 1) as f32, (i / self.w) as f32 / (self.h - 1) as f32);
            mesh.vertices.push(egui::epaint::Vertex { pos: area.center() + *at * scale, uv, color: Color32::WHITE });
        }
        // what is far away is painted first
        let mut cells: Vec<usize> = (0..self.w * (self.h - 1)).filter(|i| (i + 1) % self.w != 0).collect();
        let near = |i: usize| points[i].1 + points[i + 1].1 + points[i + self.w].1 + points[i + self.w + 1].1;
        cells.sort_by(|a, b| near(*a).total_cmp(&near(*b)));
        for i in cells {
            let [a, b, c, d] = [i, i + 1, i + self.w, i + self.w + 1].map(|k| k as u32);
            mesh.add_triangle(a, b, c);
            mesh.add_triangle(b, d, c);
        }
        ui.painter_at(area).add(mesh);
        let icon = if response.dragged() { egui::CursorIcon::Grabbing } else { egui::CursorIcon::Grab };
        response.on_hover_cursor(icon);
    }

    /// The settings beside the picture.
    pub fn settings(&mut self, ui: &mut Ui, height: &str, flip: &str, back: &str) {
        ui.horizontal(|ui| {
            let label = ui.label(height);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().slider_width = 200.0;
                ui.add(egui::Slider::new(&mut self.height, 0.0..=1.0).show_value(false)).labelled_by(label.id);
            });
        });
        look::check(ui, &mut self.first_near, flip);
        if ui.button(back).clicked() {
            self.straight();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn near_places_move_with_the_turn() {
        // a step in the middle
        let depth = Plane::from_vec(400, 200, 1, (0..400 * 200).map(|i| if i % 400 < 200 { 0.0 } else { 4.0 }).collect());
        let mut relief = Relief::new(&depth, 5);
        assert_eq!((relief.w, relief.h, relief.size), (200, 100, vec2(1.0, 0.5)));
        relief.turn = Vec2::ZERO;
        let middle = |r: &Relief| (r.points()[50 * 200 + 20], r.points()[50 * 200 + 180]);
        let (left, right) = middle(&relief);
        assert!(left.1 < 0.0 && right.1 > 0.0 && (left.0.y - right.0.y).abs() < 1e-2);
        relief.first_near = true;
        let (left, right) = middle(&relief);
        assert!(left.1 > 0.0 && right.1 < 0.0);
    }
}

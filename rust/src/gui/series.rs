//! Many series one after the other: every folder is one.

use super::look::{self, card, message, note, title, wide_button};
use super::{App, Job, Message};
use crate::batch::{RESULTS, Series, Target, find, stack_one};
use crate::job::{Job as Order, Photos};
use crate::picture::name_of;
use crate::problem::Problem;
use crate::stack::{Monitor, Stage};
use eframe::egui::{self, RichText, Ui, vec2};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug, PartialEq)]
pub enum Status {
    Waiting,
    Working,
    Done(PathBuf),
    Failed(Problem),
}

pub struct Line {
    pub series: Series,
    pub status: Status,
}

#[derive(Default)]
pub struct Batch {
    pub lines: Vec<Line>,
    /// where the results go
    pub folder: Option<PathBuf>,
    pub ending: Ending,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Ending {
    #[default]
    Tiff,
    Png,
    Jpeg,
}

impl App {
    /// Takes over the folders with all series in them.
    pub(super) fn add_series(&mut self, folders: &[PathBuf]) {
        let batch = &mut self.batch;
        for folder in folders.iter().filter(|f| f.is_dir()) {
            for series in find(folder) {
                if batch.lines.iter().all(|l| l.series.files != series.files) {
                    batch.lines.push(Line { series, status: Status::Waiting });
                }
            }
            batch.folder.get_or_insert_with(|| folder.join(RESULTS));
        }
        self.problem = if batch.lines.is_empty() && !folders.is_empty() { Some(Problem::TooFew(0)) } else { None };
    }

    fn choose_folder(&mut self, target: bool) {
        self.busy = true;
        let title = self.t("選擇資料夾", "Choose a folder").to_string();
        self.spawn(move || {
            let found = rfd::FileDialog::new().set_title(title).pick_folder();
            if target { Message::Target(found) } else { Message::Folders(found.into_iter().collect()) }
        });
    }

    fn series_to_do(&self) -> usize {
        self.batch.lines.iter().filter(|l| !matches!(l.status, Status::Done(_))).count()
    }

    pub(super) fn start_batch(&mut self) {
        let Some(folder) = self.batch.folder.clone() else { return };
        self.problem = None;
        let mut list = vec![];
        for (i, line) in self.batch.lines.iter_mut().enumerate() {
            if !matches!(line.status, Status::Done(_)) {
                line.status = Status::Waiting;
                list.push((i, line.series.clone()));
            }
        }
        let ending = match self.batch.ending {
            Ending::Tiff => "tif",
            Ending::Png => "png",
            Ending::Jpeg => "jpg",
        };
        let target = Target { folder, ending, report: self.with_report };
        let order = Order { photos: Photos { files: vec![], space: self.space }, ..self.order(vec![], false) };
        let progress = Arc::new(Mutex::new((Stage::Align, 0.0)));
        let cancel = Arc::new(AtomicBool::new(false));
        self.job = Some(Job { progress: progress.clone(), cancel: cancel.clone(), from_camera: false });
        let (tx, ctx) = (self.tx.clone(), self.ctx.clone());
        self.spawn(move || {
            let of = list.len().max(1) as f32;
            for (done, (i, series)) in list.into_iter().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                let _ = tx.send(Message::Series(i, Status::Working));
                let report = |stage, part| {
                    *progress.lock().unwrap() = (stage, (done as f32 + part) / of);
                    ctx.request_repaint();
                };
                let status = match stack_one(&series, &order, &target, &Monitor { report: &report, cancel: &cancel }) {
                    Ok(path) => Status::Done(path),
                    Err(Problem::Cancelled) => Status::Waiting,
                    // one bad series must not stop the others
                    Err(problem) => Status::Failed(problem),
                };
                let _ = tx.send(Message::Series(i, status));
            }
            Message::BatchEnd
        });
    }

    pub(super) fn batch_panel(&mut self, ui: &mut Ui) {
        let (lang, free) = (self.lang, !self.busy);
        card(ui, |ui| {
            title(ui, lang.pick("1. 選擇資料夾", "1. Choose folders"));
            note(ui, lang.pick(
                "每個放有照片的子資料夾算一組，會依序合成。也可以把資料夾拖進視窗。",
                "Every folder with photos is one series; they are stacked one after the other. You can also drop folders into the window.",
            ));
            ui.horizontal(|ui| {
                if ui.add_enabled(free, egui::Button::new(lang.pick("加入資料夾…", "Add a folder…"))).clicked() {
                    self.choose_folder(false);
                }
                if !self.batch.lines.is_empty() && ui.button(lang.pick("清除", "Clear")).clicked() {
                    (self.batch.lines, self.batch.folder, self.problem) = (vec![], None, None);
                }
            });
        });
        card(ui, |ui| {
            title(ui, lang.pick("2. 成品放在哪裡", "2. Where the results go"));
            match &self.batch.folder {
                Some(folder) => note(ui, folder.display().to_string()),
                None => note(ui, lang.pick("加入資料夾後會自動建議。", "Suggested as soon as there is a folder.")),
            }
            if ui.add_enabled(free, egui::Button::new(lang.pick("變更…", "Change…"))).clicked() {
                self.choose_folder(true);
            }
            let endings = [(Ending::Tiff, "TIFF"), (Ending::Png, "PNG"), (Ending::Jpeg, "JPEG")];
            look::choice(ui, &mut self.batch.ending, &endings);
            look::check(ui, &mut self.with_report, lang.pick("附上對焦分布圖與製作紀錄", "With focus map and record"));
        });
        card(ui, |ui| {
            self.mode_settings(ui);
            self.align_setting(ui);
        });
        self.colour_card(ui);
    }

    pub(super) fn batch_start(&mut self, ui: &mut Ui) {
        ui.spacing_mut().item_spacing.y = 12.0;
        let count = |f: fn(&Status) -> bool| self.batch.lines.iter().filter(|l| f(&l.status)).count();
        let (done, failed) = (count(|s| matches!(s, Status::Done(_))), count(|s| matches!(s, Status::Failed(_))));
        if done + failed > 0 {
            let text = if self.zh() { format!("完成 {done} 組，{failed} 組沒有成功") } else { format!("{done} finished, {failed} failed") };
            message(ui, if failed > 0 { look::WARN } else { look::GOOD }, &text, "");
        }
        let n = self.series_to_do();
        let text = match (n, self.zh()) {
            (0, _) => self.t("開始合成", "Stack").to_string(),
            (n, true) => format!("依序合成 {n} 組"),
            (n, false) => format!("Stack {n} series"),
        };
        if wide_button(ui, true, n > 0 && !self.busy, &text, "").clicked() {
            self.start_batch();
        }
    }

    pub(super) fn batch_stage(&mut self, ui: &mut Ui, area: egui::Rect, working: bool) {
        let lang = self.lang;
        let mut remove = None;
        ui.scope_builder(egui::UiBuilder::new().max_rect(area.shrink(16.0)), |ui| {
            egui::ScrollArea::vertical().auto_shrink([false; 2]).show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 8.0;
                for (i, line) in self.batch.lines.iter().enumerate() {
                    let frame = egui::Frame::new().fill(look::CARD).corner_radius(8).inner_margin(egui::Margin::symmetric(14, 10));
                    frame.show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal(|ui| {
                            let (colour, text) = match &line.status {
                                Status::Waiting => (look::QUIET, lang.pick("等待中", "Waiting").to_string()),
                                Status::Working => (look::ACCENT_LIGHT, lang.pick("合成中…", "Stacking…").to_string()),
                                Status::Done(path) => (look::GOOD, format!("{}  {}", lang.pick("完成", "Done"), name_of(path))),
                                Status::Failed(problem) => (look::BAD, problem.text(lang)),
                            };
                            let (dot, _) = ui.allocate_exact_size(vec2(12.0, 20.0), egui::Sense::hover());
                            ui.painter().circle_filled(dot.center(), 4.5, colour);
                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing.y = 2.0;
                                ui.label(RichText::new(&line.series.name).font(look::bold(15.0)));
                                let n = line.series.files.len();
                                let photos = lang.pick("張", "photos");
                                note(ui, format!("{n} {photos} · {text}"));
                            });
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                let hint = format!("{} {}", lang.pick("移除", "Remove"), line.series.name);
                                if !working && ui.button("×").on_hover_text(hint).clicked() {
                                    remove = Some(i);
                                }
                            });
                        });
                    });
                }
            });
        });
        if let Some(i) = remove {
            self.batch.lines.remove(i);
        }
    }
}

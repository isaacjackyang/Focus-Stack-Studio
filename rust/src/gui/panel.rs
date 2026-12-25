//! The right side of the window: what can be done next.

use super::series::Status;
use super::look::{self, card, message, name, note, progress, title, wide_button};
use super::{App, Tab};
use crate::camera::plan::Sweep;
use crate::camera::{State, Work};
use crate::problem::{Lang, Problem};
use crate::stack::{Mode, Stage};
use eframe::egui::{self, RichText, Ui};

impl App {
    pub(super) fn controls(&mut self, ui: &mut Ui, state: Option<&State>, working: bool) {
        // the main button of the import stays visible in small windows
        if self.tab != Tab::Camera && self.result.is_none() && self.card_photo.is_none() && !working {
            let frame = egui::Frame::new().fill(look::PANEL).inner_margin(egui::Margin::same(16));
            egui::Panel::bottom("start").resizable(false).frame(frame).show_inside(ui, |ui| {
                if self.tab == Tab::Files { self.start_panel(ui) } else { self.batch_start(ui) }
            });
        }
        egui::ScrollArea::vertical().auto_shrink([false; 2]).show(ui, |ui| {
            egui::Frame::new().inner_margin(egui::Margin::same(16)).show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 12.0;
                self.header(ui);
                if self.result.is_some() {
                    self.problem_card(ui);
                    self.result_panel(ui);
                } else if working {
                    self.progress_card(ui, state);
                } else if self.card_photo.is_some() {
                    self.card_panel(ui);
                } else {
                    let tabs = [
                        (Tab::Camera, self.lang.pick("相機拍攝", "Camera")),
                        (Tab::Files, self.lang.pick("匯入影像", "Images")),
                        (Tab::Series, self.lang.pick("批次合成", "Batch")),
                    ];
                    if look::choice(ui, &mut self.tab, &tabs) {
                        self.problem = None;
                    }
                    self.problem_card(ui);
                    match self.tab {
                        Tab::Camera => self.camera_panel(ui, state),
                        Tab::Files => self.files_panel(ui),
                        Tab::Series => self.batch_panel(ui),
                    }
                }
            });
        });
    }

    fn header(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.label(RichText::new(self.t("焦點堆疊工作室", "Focus Stack Studio")).font(look::bold(20.0)));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let (text, hint) = self.lang.pick2(("EN", "Switch to English"), ("中文", "切換為中文"));
                if ui.button(text).on_hover_text(hint).clicked() {
                    self.lang = if self.lang == Lang::Zh { Lang::En } else { Lang::Zh };
                }
            });
        });
    }

    fn problem_card(&mut self, ui: &mut Ui) {
        let Some(problem) = &self.problem else { return };
        let text = problem.text(self.lang);
        card(ui, |ui| {
            message(ui, look::BAD, self.t("無法完成", "This did not work"), &text);
            ui.horizontal(|ui| {
                ui.add_space(18.0);
                if ui.button(self.t("知道了", "OK")).clicked() {
                    self.problem = None;
                }
            });
        });
    }

    fn progress_card(&mut self, ui: &mut Ui, state: Option<&State>) {
        let zh = self.zh();
        let (headline, text, part) = if let Some(job) = &self.job {
            let (stage, part) = *job.progress.lock().unwrap();
            let text = match stage {
                Stage::Align => self.t("比對每張照片的位置、縮放與亮度", "Comparing position, zoom and brightness"),
                Stage::Depth => self.t("找出每個位置最清楚的照片", "Finding the sharpest photo for every place"),
                Stage::Fuse => self.t("以完整解析度合成", "Putting together in full resolution"),
                Stage::Refine => self.t("補回輪廓旁缺少的細節", "Adding missing details close to outlines"),
            };
            let part = if job.from_camera { 0.55 + 0.45 * part } else { part };
            let text = match self.batch.lines.iter().position(|l| l.status == Status::Working) {
                Some(i) if zh => format!("第 {} 組「{}」：{text}", i + 1, self.batch.lines[i].series.name),
                Some(i) => format!("Series {} \"{}\": {text}", i + 1, self.batch.lines[i].series.name),
                None => text.to_string(),
            };
            (self.t("正在合成", "Stacking"), text, part)
        } else if self.countdown.is_some() {
            let text = self.t("請不要碰觸相機、桌面與主體。", "Do not touch the camera, the table or the subject.");
            (self.t("準備拍攝", "Get ready"), text.to_string(), 0.0)
        } else {
            match state.map(|s| &s.work) {
                Some(Work::Shoot { done, of }) => {
                    let text = if zh {
                        format!("第 {} 張，共 {of} 張。請保持相機與主體不動。", (done + 1).min(*of))
                    } else {
                        format!("Photo {} of {of}. Keep the camera and the subject still.", (done + 1).min(*of))
                    };
                    (self.t("正在拍攝", "Taking photos"), text, 0.15 + 0.35 * *done as f32 / *of as f32)
                }
                Some(Work::Check) => {
                    let text = self.t("檢查相鄰兩張之間有沒有拍漏的位置。", "Looking for places between two photos that are not sharp.");
                    (self.t("正在檢查是否要補拍", "Looking for missing photos"), text.to_string(), 0.5)
                }
                Some(Work::Scout { done, of }) => {
                    let text = self.t("試拍整個對焦範圍，找出主體的前後位置。", "Trying the whole range to find the subject.");
                    (self.t("正在尋找對焦範圍", "Finding the focus range"), text.to_string(), 0.15 * *done as f32 / *of as f32)
                }
                _ => (self.t("請稍候", "Please wait"), String::new(), 0.0),
            }
        };
        card(ui, |ui| {
            ui.horizontal(|ui| {
                title(ui, headline);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(RichText::new(format!("{:.0}%", part * 100.0)).font(look::bold(16.0)));
                });
            });
            progress(ui, part);
            note(ui, text);
            let stopping = self.job.as_ref().is_some_and(|j| j.cancel.load(std::sync::atomic::Ordering::Relaxed));
            let text = if stopping { self.t("正在停止…", "Stopping…") } else { self.t("取消（Esc）", "Cancel (Esc)") };
            if wide_button(ui, false, !stopping, text, "").clicked() {
                self.cancel();
            }
        });
    }

    // -------------------------------------------------------------- camera

    fn camera_panel(&mut self, ui: &mut Ui, state: Option<&State>) {
        let ready = state.is_some_and(|s| s.work == Work::Watch && s.focus.is_some());
        card(ui, |ui| {
            let zh = self.zh();
            match state {
                Some(s) if ready => {
                    let steps = s.focus.map_or(0, |f| f.steps());
                    let (w, h) = s.size;
                    let text = if zh {
                        format!("{w} × {h}，對焦可分 {steps} 階。拍攝時會固定曝光與白平衡。")
                    } else {
                        format!("{w} × {h}, {steps} focus steps. Exposure and white balance stay fixed while taking photos.")
                    };
                    message(ui, look::GOOD, self.t("可以拍攝", "Ready"), &text);
                }
                Some(s) if s.work == Work::Watch => {
                    message(
                        ui,
                        look::WARN,
                        self.t("只能預覽", "Preview only"),
                        &Problem::NoFocus.text(self.lang),
                    );
                }
                Some(s) if s.work == Work::Idle => {
                    let text = s.problem.as_ref().map(|p| p.text(self.lang)).unwrap_or_default();
                    message(ui, look::BAD, self.t("相機無法使用", "The camera does not work"), &text);
                }
                None => message(ui, look::QUIET, self.t("沒有使用相機", "The camera is off"), ""),
                _ => message(
                    ui,
                    look::QUIET,
                    self.t("正在連接相機…", "Connecting to the camera…"),
                    self.t("第一次啟動可能需要幾秒。", "This can take a few seconds."),
                ),
            }
        });

        card(ui, |ui| {
            ui.horizontal(|ui| {
                title(ui, self.t("1. 選擇相機", "1. Choose a camera"));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button(self.t("重新偵測", "Search again")).clicked() {
                        self.preview = None;
                        if let Some(camera) = &mut self.camera {
                            camera.search_again();
                        }
                    }
                });
            });
            let devices = state.map(|s| s.devices.as_slice()).unwrap_or_default();
            let now = state.and_then(|s| s.selected.as_deref());
            let shown = devices.iter().find(|d| Some(d.id.as_str()) == now);
            let text = shown.map_or(self.t("沒有相機", "No camera"), |d| d.name.as_str()).to_string();
            let mut chosen = None;
            ui.add_enabled_ui(!devices.is_empty(), |ui| {
                let r = egui::ComboBox::from_id_salt("camera").width(ui.available_width()).selected_text(&text).show_ui(
                    ui,
                    |ui| {
                        for d in devices {
                            if ui.selectable_label(Some(d.id.as_str()) == now, &d.name).clicked() {
                                chosen = Some(d.id.clone());
                            }
                        }
                    },
                );
                let label = self.t("相機", "Camera");
                r.response.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::ComboBox, true, label));
            });
            if let (Some(id), Some(camera)) = (chosen, &self.camera) {
                camera.select(&id);
                self.preview = None;
            }
        });

        card(ui, |ui| {
            title(ui, self.t("2. 拍攝並合成", "2. Take photos and stack"));
            let (text, hint) = self.lang.pick2(
                ("全自動拍攝", "自動找出對焦範圍與張數"),
                ("Fully automatic", "Finds the focus range and the number of photos"),
            );
            if wide_button(ui, true, ready, text, hint).clicked() {
                self.shoot(None);
            }
            look::check(ui, &mut self.fill, self.lang.pick("拍完自動檢查，缺的地方補拍", "Check afterwards and take missing photos"));
            ui.separator();
            name(ui, self.t("自訂範圍", "Own range"));
            self.sweep_settings(ui, ready);
            let text = if self.zh() { format!("以自訂範圍拍 {} 張", self.count) } else { format!("Take {} photos", self.count) };
            if wide_button(ui, false, ready, &text, "").clicked() {
                self.shoot(Some(Sweep { start: self.low / 100.0, end: self.high / 100.0, count: self.count }));
            }
        });

        card(ui, |ui| self.mode_settings(ui));
    }

    fn sweep_settings(&mut self, ui: &mut Ui, ready: bool) {
        ui.horizontal(|ui| {
            let text = if self.zh() {
                format!("遠 {:.0}%", self.low)
            } else {
                format!("Far {:.0}%", self.low)
            };
            ui.label(RichText::new(text).color(look::QUIET));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let text = if self.zh() {
                    format!("近 {:.0}%", self.high)
                } else {
                    format!("Near {:.0}%", self.high)
                };
                ui.label(RichText::new(text).color(look::QUIET));
            });
        });
        let names = self.lang.pick2(("最遠的對焦位置", "最近的對焦位置"), ("Farthest focus", "Nearest focus"));
        let moved = look::range(ui, &mut self.low, &mut self.high, [names.0, names.1]);
        if let (Some(place), Some(camera), true) = (moved, &self.camera, ready) {
            camera.focus(place / 100.0);
        }
        note(ui, self.t("拖曳時預覽會跟著對焦：左邊對到最遠處，右邊對到最近處。", "The preview follows: set the left handle to the farthest part and the right one to the nearest."));
        ui.horizontal(|ui| {
            let label = ui.label(self.t("張數", "Photos"));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().slider_width = 200.0;
                ui.add(egui::Slider::new(&mut self.count, 2..=80)).labelled_by(label.id);
            });
        });
    }

    pub(super) fn mode_settings(&mut self, ui: &mut Ui) {
        title(ui, self.t("合成方式", "How to stack"));
        let modes = [
            (Mode::Balanced, self.lang.pick("A 平衡融合", "A  Balanced")),
            (Mode::Slices, self.lang.pick("B 清晰切片", "B  Slices")),
        ];
        look::choice(ui, &mut self.mode, &modes);
        note(
            ui,
            match self.mode {
                Mode::Balanced => self.t(
                    "結合每張照片最清楚的細節，平坦處取平均降低雜訊。適合大多數主體。",
                    "Joins the sharpest details of all photos and averages plain areas against noise. Right for most subjects.",
                ),
                Mode::Slices => self.t(
                    "每個位置只取對焦最準的一兩張。最接近原始照片，雜訊也和原片相同。",
                    "Takes every place from the one or two photos focused there. Closest to the originals, with the same noise.",
                ),
            },
        );
    }

    // --------------------------------------------------------------- files

    fn files_panel(&mut self, ui: &mut Ui) {
        card(ui, |ui| {
            title(ui, self.t("1. 選擇影像", "1. Choose images"));
            let text = match (self.files.len(), self.zh()) {
                (0, _) => self.t("也可以直接把檔案或資料夾拖進視窗。", "You can also drop files or a folder into the window.").into(),
                (n, true) => format!("已選 {n} 張，依檔名排序。請確認順序就是對焦由前到後（或由後到前）。"),
                (n, false) => format!("{n} images, sorted by name. Their order should follow the focus."),
            };
            note(ui, text);
            ui.horizontal(|ui| {
                let free = !self.busy;
                if ui.add_enabled(free, egui::Button::new(self.t("選擇影像…", "Choose images…"))).clicked() {
                    self.choose_files(false);
                }
                if ui.add_enabled(free, egui::Button::new(self.t("資料夾…", "Folder…"))).clicked() {
                    self.choose_files(true);
                }
                if !self.files.is_empty() && ui.button(self.t("清除", "Clear")).clicked() {
                    self.files.clear();
                    self.thumbs.clear();
                    self.problem = None;
                }
            });
        });
        card(ui, |ui| {
            self.mode_settings(ui);
            self.align_setting(ui);
        });
        self.colour_card(ui);
    }

    pub(super) fn align_setting(&mut self, ui: &mut Ui) {
        look::check(ui, &mut self.align, self.lang.pick("自動對齊位置、縮放與亮度", "Align position, zoom and brightness"));
        if !self.align {
            note(ui, self.t("照片必須已經完全重疊，否則會出現殘影。", "The photos must already lie exactly on each other, or there will be ghosts."));
        }
        look::check(ui, &mut self.refine, self.lang.pick("補回輪廓旁的細節（較慢）", "Add details close to outlines (slower)"));
    }

    fn start_panel(&mut self, ui: &mut Ui) {
        ui.spacing_mut().item_spacing.y = 12.0;
        let blocked = self.files_blocked();
        let n = self.files.len();
        if let Some(problem) = blocked.as_ref().filter(|_| n > 0) {
            message(ui, look::WARN, self.t("還不能合成", "Not ready yet"), &problem.text(self.lang));
        }
        let text = match (n, self.zh()) {
            (0, _) => self.t("開始合成", "Stack").to_string(),
            (n, true) => format!("合成 {n} 張影像"),
            (n, false) => format!("Stack {n} images"),
        };
        if wide_button(ui, true, blocked.is_none(), &text, "").clicked() {
            self.start_files();
        }
    }
}

impl Lang {
    /// Picks one of two pairs of texts.
    fn pick2<'a>(self, zh: (&'a str, &'a str), en: (&'a str, &'a str)) -> (&'a str, &'a str) {
        if self == Lang::Zh { zh } else { en }
    }
}

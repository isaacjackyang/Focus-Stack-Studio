//! The window of the program.
//!
//! On the left is the picture, on the right is what can be done next. Everything that takes time
//! runs in other threads and sends a `Message` when it is finished.

mod colours;
mod look;
mod panel;
mod relief;
mod result;
mod series;
mod stage;
mod window;

use crate::camera::plan::Sweep;
use crate::camera::{Service, Shots, State, Work};
use crate::card::Card;
use crate::job::{Job as Order, Photos};
use crate::picture::{Picture, is_readable, name_of, photos_in, readable, sort, without_copies};
use crate::problem::{Lang, Problem};
use crate::profile::Space;
use crate::retouch::Layer;
use crate::save::free_name;
use crate::stack::{Mode, Monitor, Stacked, Stage};
use eframe::egui::{self, Align2, ColorImage, FontId, Key, Modifiers, Rect, TextureHandle, TextureOptions, Ui, pos2, vec2};
use colours::CardPhoto;
use result::{Finished, Shown, write};
use series::{Batch, Status};
use stage::Prepared;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub use window::{icon, run};

const COUNTDOWN: Duration = Duration::from_secs(2);
/// A camera that sends nothing for this long has a problem.
const SILENCE: Duration = Duration::from_secs(5);

pub struct Options {
    /// Offers a simulated camera.
    pub demo: bool,
    /// Uses the cameras of the computer.
    pub camera: bool,
    pub files: Vec<PathBuf>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tab {
    Camera,
    Files,
    Series,
}

enum Message {
    Chosen(Vec<PathBuf>),
    Thumb(PathBuf, Result<(ColorImage, (usize, usize)), Problem>),
    Stacked(Box<Result<Finished, Problem>>),
    /// a photo to paint from
    Layer(Arc<Stacked>, usize, Box<Result<(Layer, Prepared), Problem>>),
    /// folders with series, and where the results go
    Folders(Vec<PathBuf>),
    Target(Option<PathBuf>),
    Series(usize, Status),
    BatchEnd,
    CardPhoto(Option<Box<Result<(Picture, Prepared), Problem>>>),
    Card(Option<Result<Card, Problem>>),
    /// `None` if the user closed the dialog
    Saved(Option<Result<PathBuf, Problem>>),
}

/// The frames are being put together.
struct Job {
    progress: Arc<Mutex<(Stage, f32)>>,
    cancel: Arc<AtomicBool>,
    from_camera: bool,
}

enum Thumb {
    Loading,
    Ready(TextureHandle, (usize, usize)),
    Broken(Problem),
}

pub struct App {
    ctx: egui::Context,
    lang: Lang,
    tab: Tab,
    demo: bool,
    with_camera: bool,
    camera: Option<Service>,
    /// what the camera shows: number of the image and its texture
    preview: Option<(u64, TextureHandle)>,
    low: f32,
    high: f32,
    count: usize,
    mode: Mode,
    align: bool,
    refine: bool,
    /// the colours that raw photos are developed to
    space: Space,
    /// puts the colours of all pictures right
    card: Option<Card>,
    card_photo: Option<CardPhoto>,
    /// the camera takes missing photos afterwards
    fill: bool,
    files: Vec<PathBuf>,
    thumbs: HashMap<PathBuf, Thumb>,
    /// photos are taken soon: since when, and with which settings
    countdown: Option<(Instant, Option<Sweep>)>,
    job: Option<Job>,
    result: Option<Shown>,
    batch: Batch,
    /// what is saved besides the picture
    with_report: bool,
    with_shots: bool,
    /// a dialog of the system is open or a file is being written
    busy: bool,
    folder: Option<PathBuf>,
    problem: Option<Problem>,
    tx: Sender<Message>,
    rx: Receiver<Message>,
}

impl App {
    pub fn new(ctx: &egui::Context, options: Options) -> Self {
        let mut app = App::closed(options);
        app.attach(ctx);
        app
    }

    /// Everything but a window.
    fn closed(options: Options) -> Self {
        let (tx, rx) = channel();
        App {
            ctx: egui::Context::default(),
            lang: Lang::Zh,
            tab: if options.files.is_empty() { Tab::Camera } else { Tab::Files },
            demo: options.demo,
            with_camera: options.camera,
            camera: None,
            preview: None,
            low: 15.0,
            high: 85.0,
            count: 9,
            mode: Mode::Balanced,
            align: true,
            refine: true,
            space: Space::Srgb,
            card: None,
            card_photo: None,
            fill: true,
            files: vec![],
            thumbs: HashMap::new(),
            countdown: None,
            job: None,
            result: None,
            batch: Batch::default(),
            with_report: false,
            with_shots: false,
            busy: false,
            folder: None,
            problem: None,
            tx: {
                if !options.files.is_empty() {
                    let _ = tx.send(Message::Chosen(options.files));
                }
                tx
            },
            rx,
        }
    }

    /// Goes on in the window of `ctx`.
    fn attach(&mut self, ctx: &egui::Context) {
        look::set(ctx);
        self.ctx = ctx.clone();
        // textures belong to the window they were made for
        self.preview = None;
        self.camera = None;
        self.thumbs.clear();
        self.load_thumbs();
        if let Some(shown) = &mut self.result {
            shown.attach(ctx);
        }
        // a moment of work with four corners
        self.card_photo = None;
    }

    fn t<'a>(&self, zh: &'a str, en: &'a str) -> &'a str {
        self.lang.pick(zh, en)
    }

    fn zh(&self) -> bool {
        self.lang == Lang::Zh
    }

    /// Runs `work` in the background and sends its answer.
    fn spawn(&self, work: impl FnOnce() -> Message + Send + 'static) {
        let (tx, ctx) = (self.tx.clone(), self.ctx.clone());
        std::thread::spawn(move || {
            let _ = tx.send(work());
            ctx.request_repaint();
        });
    }

    // ------------------------------------------------------------- what happens

    fn poll(&mut self) {
        while let Ok(message) = self.rx.try_recv() {
            match message {
                Message::Chosen(paths) => {
                    self.busy = false;
                    self.add_files(&paths);
                }
                Message::Thumb(path, result) => {
                    let thumb = match result {
                        Ok((image, size)) => {
                            let name = path.display().to_string();
                            Thumb::Ready(self.ctx.load_texture(name, image, TextureOptions::LINEAR), size)
                        }
                        Err(problem) => Thumb::Broken(problem),
                    };
                    if let Some(place) = self.thumbs.get_mut(&path) {
                        *place = thumb;
                    }
                }
                Message::Stacked(result) => {
                    self.job = None;
                    match *result {
                        Ok(f) => {
                            self.result = Some(Shown::new(&self.ctx, f));
                        }
                        Err(Problem::Cancelled) => {}
                        Err(problem) => self.problem = Some(problem),
                    }
                }
                Message::Layer(stacked, photo, result) => self.layer_ready(&stacked, photo, *result),
                Message::Folders(folders) => {
                    self.busy = false;
                    self.add_series(&folders);
                }
                Message::Target(folder) => {
                    self.busy = false;
                    self.batch.folder = folder.or(self.batch.folder.take());
                }
                Message::Series(i, status) => {
                    if let Some(line) = self.batch.lines.get_mut(i) {
                        line.status = status;
                    }
                }
                Message::BatchEnd => self.job = None,
                Message::CardPhoto(result) => {
                    self.busy = false;
                    if let Some(result) = result {
                        self.card_photo_ready(*result);
                    }
                }
                Message::Card(result) => {
                    self.busy = false;
                    match result {
                        Some(Ok(card)) => (self.card, self.problem) = (Some(card), None),
                        Some(Err(problem)) => self.problem = Some(problem),
                        None => {}
                    }
                }
                Message::Saved(result) => {
                    self.busy = false;
                    match result {
                        Some(Ok(path)) => {
                            self.folder = path.parent().map(Path::to_path_buf);
                            if let Some(shown) = &mut self.result {
                                shown.saved = Some(path);
                            }
                            self.problem = None;
                        }
                        Some(Err(problem)) => self.problem = Some(problem),
                        None => {}
                    }
                }
            }
        }
        if let Some(taken) = self.camera.as_ref().and_then(Service::taken) {
            match taken {
                Ok((shots, _)) => {
                    let files = shots.files.clone();
                    self.start_job(files, Some(shots), true);
                }
                Err(Problem::Cancelled) => {}
                Err(problem) => self.problem = Some(problem),
            }
        }
        if let Some((since, sweep)) = self.countdown {
            if since.elapsed() >= COUNTDOWN {
                self.countdown = None;
                if let Some(camera) = &self.camera {
                    camera.shoot(sweep, self.fill);
                }
            } else {
                self.ctx.request_repaint_after(Duration::from_millis(50));
            }
        }
    }

    fn add_files(&mut self, paths: &[PathBuf]) {
        let mut unknown = None;
        for path in paths {
            if path.is_dir() {
                self.files.extend(photos_in(path).unwrap_or_default());
            } else if is_readable(path) {
                self.files.push(path.clone());
            } else {
                unknown = Some(Problem::Format(name_of(path)));
            }
        }
        sort(&mut self.files);
        self.files.dedup();
        without_copies(&mut self.files);
        self.problem = unknown;
        if !paths.is_empty() {
            self.tab = Tab::Files;
        }
        self.load_thumbs();
    }

    fn load_thumbs(&mut self) {
        let new: Vec<PathBuf> = self.files.iter().filter(|p| !self.thumbs.contains_key(*p)).cloned().collect();
        for path in &new {
            self.thumbs.insert(path.clone(), Thumb::Loading);
        }
        // a few threads: every photo needs much memory while it is read
        let queue = Arc::new(Mutex::new(new.into_iter()));
        for _ in 0..4 {
            let (queue, tx, ctx) = (queue.clone(), self.tx.clone(), self.ctx.clone());
            std::thread::spawn(move || {
                loop {
                    let Some(path) = queue.lock().unwrap().next() else { return };
                    let result = Picture::read(&path).map(|p| (stage::small_image(&p, 360), p.size()));
                    if tx.send(Message::Thumb(path, result)).is_err() {
                        return;
                    }
                    ctx.request_repaint();
                }
            });
        }
    }

    fn choose_files(&mut self, folder: bool) {
        if self.busy {
            return;
        }
        self.busy = true;
        let title = self.t("選擇同一組不同對焦的照片", "Choose the photos of one focus series").to_string();
        let kind = self.t("影像", "Images").to_string();
        self.spawn(move || {
            let dialog = rfd::FileDialog::new().set_title(title);
            Message::Chosen(if folder {
                dialog.pick_folder().into_iter().collect()
            } else {
                dialog.add_filter(kind, &readable()).pick_files().unwrap_or_default()
            })
        });
    }

    /// The settings of the window for some files.
    fn order(&self, files: Vec<PathBuf>, from_camera: bool) -> Order {
        Order {
            photos: Photos { files, space: self.space },
            mode: self.mode,
            align: self.align || from_camera,
            refine: self.refine,
            ahead: None,
            card: self.card.clone(),
        }
    }

    fn start_job(&mut self, files: Vec<PathBuf>, shots: Option<Shots>, from_camera: bool) {
        self.problem = None;
        let progress = Arc::new(Mutex::new((Stage::Align, 0.0)));
        let cancel = Arc::new(AtomicBool::new(false));
        self.job = Some(Job { progress: progress.clone(), cancel: cancel.clone(), from_camera });
        let order = self.order(files, from_camera);
        let ctx = self.ctx.clone();
        self.spawn(move || {
            let begin = Instant::now();
            let report = |stage, part| {
                *progress.lock().unwrap() = (stage, part);
                ctx.request_repaint();
            };
            let result = order.run(&Monitor { report: &report, cancel: &cancel }).map(|stacked| {
                Finished {
                    picture: Prepared::new(&stacked.picture),
                    depth: Prepared::new(&stacked.depth_picture(true)),
                    seconds: begin.elapsed().as_secs_f32(),
                    stacked,
                    photos: order.photos.clone(),
                    shots,
                }
            });
            Message::Stacked(Box::new(result))
        });
    }

    fn save(&mut self) {
        let Some(shown) = self.result.as_ref().filter(|_| !self.busy) else { return };
        let (output, shots) = (shown.output(), shown.shots.clone().filter(|_| self.with_shots));
        let report = self.with_report;
        let stem = match &shown.shots {
            Some(_) => "focus-stack".to_string(),
            None => {
                let first = Path::new(&shown.stacked.names[0]).file_stem().unwrap_or_default().to_string_lossy();
                format!("{first}_stack")
            }
        };
        let folder = self.folder.clone().or(self.files.first().and_then(|f| f.parent()).map(Path::to_path_buf));
        let title = self.t("儲存完成圖", "Save the result").to_string();
        self.busy = true;
        self.spawn(move || {
            let mut dialog = rfd::FileDialog::new()
                .set_title(title)
                .add_filter("TIFF 16-bit", &["tif", "tiff"])
                .add_filter("PNG 16-bit", &["png"])
                .add_filter("JPEG 8-bit", &["jpg", "jpeg"]);
            if let Some(folder) = &folder {
                dialog = dialog.set_directory(folder);
            }
            dialog = dialog.set_file_name(format!("{}.tif", free_name(folder.as_deref(), &stem)));
            Message::Saved(dialog.save_file().map(|path| write(&path, &output, report, shots.as_deref()).map(|()| path)))
        });
    }

    /// Goes back to taking or choosing photos.
    fn leave_result(&mut self) {
        self.result = None;
        self.problem = None;
    }

    fn cancel(&mut self) {
        self.countdown = None;
        if let Some(job) = &self.job {
            job.cancel.store(true, Ordering::Relaxed);
        }
        if let Some(camera) = &self.camera {
            camera.cancel();
        }
    }

    /// Starts taking photos after a moment, so that nobody touches the table any more.
    fn shoot(&mut self, sweep: Option<Sweep>) {
        self.problem = None;
        self.countdown = Some((Instant::now(), sweep));
        self.ctx.request_repaint();
    }

    fn start_files(&mut self) {
        if self.job.is_none() && self.files_blocked().is_none() {
            self.start_job(self.files.clone(), None, false);
        }
    }

    /// Why the chosen files cannot be put together.
    fn files_blocked(&self) -> Option<Problem> {
        if self.files.len() < 2 {
            return Some(Problem::TooFew(self.files.len()));
        }
        let mut expected = None;
        for path in &self.files {
            match self.thumbs.get(path) {
                Some(Thumb::Broken(problem)) => return Some(problem.clone()),
                Some(Thumb::Ready(_, size)) => {
                    let expected = *expected.get_or_insert(*size);
                    if *size != expected {
                        return Some(Problem::Size { name: name_of(path), size: *size, expected });
                    }
                }
                _ => {}
            }
        }
        None
    }

    fn camera_state(&self) -> Option<State> {
        let mut state = self.camera.as_ref()?.state();
        if state.work == Work::Watch && state.last_image.elapsed() > SILENCE {
            state.work = Work::Idle;
            state.problem = Some(Problem::CameraLost(format!("{} s", SILENCE.as_secs())));
        }
        Some(state)
    }

    /// Whether photos are being taken or put together.
    fn working(&self, state: Option<&State>) -> bool {
        self.job.is_some()
            || self.countdown.is_some()
            || state.is_some_and(|s| matches!(s.work, Work::Scout { .. } | Work::Shoot { .. } | Work::Check))
    }

    // ------------------------------------------------------------- the window

    pub fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        // the camera is only used when it is needed
        if self.camera.is_none() && self.with_camera && self.tab == Tab::Camera {
            let ctx = self.ctx.clone();
            self.camera = Some(Service::new(self.demo, move || ctx.request_repaint()));
        }
        self.poll();
        let state = self.camera_state();
        let working = self.working(state.as_ref());
        if self.tab != Tab::Camera && !working && self.camera.is_some() {
            // other programs can have it now
            self.camera = None;
            self.preview = None;
        }
        self.keys(ui, working);
        let dropped: Vec<PathBuf> =
            ui.input(|i| i.raw.dropped_files.iter().filter_map(|f| f.path.clone()).collect());
        if !dropped.is_empty() && !working && self.result.is_none() && self.card_photo.is_none() {
            if self.tab == Tab::Series { self.add_series(&dropped) } else { self.add_files(&dropped) }
        }

        let frame = egui::Frame::new().fill(look::PANEL);
        egui::Panel::right("controls").exact_size(384.0).resizable(false).frame(frame).show_inside(ui, |ui| {
            self.controls(ui, state.as_ref(), working);
        });
        let frame = egui::Frame::new().fill(look::STAGE);
        egui::CentralPanel::default().frame(frame).show_inside(ui, |ui| self.stage(ui, state.as_ref(), working));
    }

    fn keys(&mut self, ui: &Ui, working: bool) {
        let pressed = |m: Modifiers, k: Key| ui.input_mut(|i| i.consume_key(m, k));
        if working {
            if pressed(Modifiers::NONE, Key::Escape) {
                self.cancel();
            }
        } else if self.result.is_some() {
            self.result_keys(ui);
        } else if self.card_photo.is_some() {
            if pressed(Modifiers::NONE, Key::Escape) {
                self.card_photo = None;
            }
        } else if self.tab != Tab::Series && pressed(Modifiers::COMMAND, Key::O) {
            self.choose_files(false);
        }
    }

    fn stage(&mut self, ui: &mut Ui, state: Option<&State>, working: bool) {
        let area = ui.max_rect();
        if self.result.is_some() {
            return self.result_stage(ui, area);
        }
        if self.card_photo.is_some() {
            return self.card_stage(ui, area);
        }
        match self.tab {
            Tab::Camera => self.camera_stage(ui, area, state),
            Tab::Files if self.files.is_empty() => self.empty_stage(ui, area),
            Tab::Files => self.files_stage(ui, area, working),
            Tab::Series if self.batch.lines.is_empty() => self.empty_stage(ui, area),
            Tab::Series => self.batch_stage(ui, area, working),
        }
        let hovering = ui.input(|i| !i.raw.hovered_files.is_empty());
        if hovering && !working {
            let r = area.shrink(12.0);
            ui.painter().rect(
                r,
                10.0,
                egui::Color32::from_black_alpha(200),
                egui::Stroke::new(2.0f32, look::ACCENT_LIGHT),
                egui::StrokeKind::Inside,
            );
            let text = self.t("放開以加入影像", "Drop to add the images");
            ui.painter().text(r.center(), Align2::CENTER_CENTER, text, look::bold(20.0), look::TEXT);
        }
    }

    fn camera_stage(&mut self, ui: &mut Ui, area: Rect, state: Option<&State>) {
        if let Some((number, image)) = state.and_then(|s| s.image.as_ref())
            && self.preview.as_ref().is_none_or(|(old, _)| old != number)
        {
            let picture = stage::colour_image(image.w, image.h, &image.data);
            match &mut self.preview {
                Some((old, texture)) => {
                    texture.set(picture, TextureOptions::LINEAR);
                    *old = *number;
                }
                None => self.preview = Some((*number, self.ctx.load_texture("preview", picture, TextureOptions::LINEAR))),
            }
        }
        let alive = state.is_some_and(|s| s.image.is_some() && s.work != Work::Idle);
        if let Some((_, texture)) = self.preview.as_ref().filter(|_| alive) {
            let size = texture.size_vec2();
            let fit = (area.width() / size.x).min(area.height() / size.y);
            let rect = Rect::from_center_size(area.center(), size * fit);
            let uv = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
            ui.painter().image(texture.id(), rect, uv, egui::Color32::WHITE);
        } else {
            let text = match state.map(|s| &s.work) {
                Some(Work::Idle) | None => self.t("沒有相機畫面", "No camera image"),
                _ => self.t("正在連接相機…", "Connecting to the camera…"),
            };
            ui.painter().text(area.center(), Align2::CENTER_CENTER, text, FontId::proportional(17.0), look::QUIET);
        }
        if let Some((since, _)) = self.countdown {
            let left = COUNTDOWN.saturating_sub(since.elapsed()).as_secs_f32().ceil();
            ui.painter().circle_filled(area.center(), 62.0, egui::Color32::from_black_alpha(190));
            ui.painter().text(area.center(), Align2::CENTER_CENTER, format!("{left}"), look::bold(64.0), look::TEXT);
        } else if alive {
            look::badge(ui, area.min + vec2(16.0, 16.0), look::GOOD, self.t("即時預覽", "Live preview"));
        }
    }

    fn empty_stage(&mut self, ui: &mut Ui, area: Rect) {
        if self.tab == Tab::Series {
            let text = self.t("把放有各組照片的資料夾拖到這裡", "Drop the folder with all series here");
            ui.painter().text(area.center(), Align2::CENTER_CENTER, text, look::bold(20.0), look::TEXT);
            return;
        }
        let r = Rect::from_center_size(area.center(), vec2((area.width() - 48.0).min(560.0), 250.0));
        let line = egui::Stroke::new(1.5f32, look::LINE);
        ui.painter().rect_stroke(r, 12.0, line, egui::StrokeKind::Inside);
        ui.scope_builder(egui::UiBuilder::new().max_rect(r.shrink(28.0)), |ui| {
            ui.vertical_centered(|ui| {
                ui.add_space(18.0);
                ui.label(egui::RichText::new(self.t("把照片拖到這裡", "Drop the photos here")).font(look::bold(22.0)));
                look::note(
                    ui,
                    self.t(
                        "同一個主體、不同對焦位置的一組照片。支援手機與各家相機的 RAW、TIFF、PNG（含 16-bit）、JPEG、BMP、WebP。",
                        "One subject, photographed with different focus. Raw photos of phones and cameras, TIFF, PNG (also 16 bit), JPEG, BMP and WebP.",
                    ),
                );
                ui.add_space(10.0);
                let text = self.t("選擇影像…", "Choose images…");
                if ui.add_enabled(!self.busy, egui::Button::new(text).min_size(vec2(170.0, 40.0))).clicked() {
                    self.choose_files(false);
                }
            });
        });
    }

    fn files_stage(&mut self, ui: &mut Ui, area: Rect, working: bool) {
        let mut remove = None;
        ui.scope_builder(egui::UiBuilder::new().max_rect(area.shrink(16.0)), |ui| {
            egui::ScrollArea::vertical().auto_shrink([false; 2]).show(ui, |ui| {
                let gap = 12.0;
                let columns = ((ui.available_width() + gap) / (190.0 + gap)).floor().max(1.0);
                let width = ((ui.available_width() - gap * (columns - 1.0)) / columns).floor();
                let size = vec2(width, width * 0.72 + 28.0);
                egui::Grid::new("files").spacing([gap, gap]).show(ui, |ui| {
                    for (i, path) in self.files.iter().enumerate() {
                        let (rect, response) = ui.allocate_exact_size(size, egui::Sense::hover());
                        if ui.is_rect_visible(rect) && self.thumb(ui, rect, i, path, &response, working) {
                            remove = Some(i);
                        }
                        if (i + 1) as f32 % columns == 0.0 {
                            ui.end_row();
                        }
                    }
                });
            });
        });
        if let Some(i) = remove {
            let path = self.files.remove(i);
            self.thumbs.remove(&path);
            self.problem = None;
        }
    }

    /// One of the chosen photos. Tells whether it shall be removed.
    fn thumb(&self, ui: &mut Ui, rect: Rect, i: usize, path: &Path, response: &egui::Response, working: bool) -> bool {
        let p = ui.painter_at(rect);
        p.rect_filled(rect, 8.0, look::CARD);
        let mut image = rect.shrink(4.0);
        image.set_height(rect.height() - 32.0);
        let quiet = FontId::proportional(13.0);
        match self.thumbs.get(path) {
            Some(Thumb::Ready(texture, _)) => {
                let size = texture.size_vec2();
                let fit = (image.width() / size.x).min(image.height() / size.y);
                let r = Rect::from_center_size(image.center(), size * fit);
                p.image(texture.id(), r, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), egui::Color32::WHITE);
            }
            Some(Thumb::Broken(_)) => {
                p.text(image.center(), Align2::CENTER_CENTER, self.t("無法讀取", "Cannot be read"), quiet, look::BAD);
            }
            _ => {
                p.text(image.center(), Align2::CENTER_CENTER, self.t("讀取中…", "Loading…"), quiet, look::QUIET);
            }
        }
        let text = format!("{}  {}", i + 1, name_of(path));
        let mut job = egui::text::LayoutJob::simple_singleline(text, FontId::proportional(12.5), look::TEXT);
        job.wrap = egui::text::TextWrapping::truncate_at_width(rect.width() - 20.0);
        let galley = p.layout_job(job);
        p.galley(pos2(rect.left() + 10.0, rect.bottom() - 14.0 - galley.size().y / 2.0), galley, look::TEXT);
        let cross = Rect::from_min_size(pos2(rect.right() - 36.0, rect.top() + 8.0), vec2(28.0, 28.0));
        let hint = if self.zh() { format!("移除第 {} 張", i + 1) } else { format!("Remove image {}", i + 1) };
        if working {
            return false;
        }
        let id = ui.id().with(("remove", path));
        // also visible for those who use the keyboard
        let visible = response.contains_pointer() || ui.memory(|m| m.has_focus(id));
        let button = ui.interact(cross, id, egui::Sense::click()).on_hover_text(&hint);
        button.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, &hint));
        if visible || button.hovered() {
            let fill = if button.hovered() { look::RAISED } else { egui::Color32::from_black_alpha(190) };
            p.rect_filled(cross, 6.0, fill);
            p.text(cross.center(), Align2::CENTER_CENTER, "×", FontId::proportional(18.0), look::TEXT);
        }
        button.clicked()
    }
}

#[cfg(test)]
mod tests;

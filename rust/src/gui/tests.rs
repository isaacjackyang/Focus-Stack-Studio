use super::*;
use super::result::{Side, Tool};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;

fn window(options: Options, size: [f32; 2]) -> Harness<'static, App> {
    Harness::builder().with_size(size).wgpu().build_eframe(|cc| App::new(&cc.egui_ctx, options))
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut Ui, frame: &mut eframe::Frame) {
        App::ui(self, ui, frame);
    }
}

fn wait(h: &mut Harness<'_, App>, what: &str, done: impl Fn(&App) -> bool) {
    let begin = Instant::now();
    while !done(h.state()) {
        assert!(begin.elapsed() < Duration::from_secs(60), "{what}");
        h.step();
        std::thread::sleep(Duration::from_millis(10));
    }
    h.run_steps(3);
}

/// Keeps a picture of the window if FOCUS_STACK_SHOTS names a folder.
fn shot(h: &mut Harness<'_, App>, name: &str) {
    if let Some(folder) = std::env::var_os("FOCUS_STACK_SHOTS") {
        h.run_steps(2);
        h.render().unwrap().save(PathBuf::from(folder).join(format!("{name}.png"))).unwrap();
    }
}

fn folder(name: &str) -> PathBuf {
    let folder = std::env::temp_dir().join(format!("focus-stack-gui-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    folder
}

/// Two stripes patterns, each of them blurred in one of the files.
fn photos(folder: &Path, n: usize) -> Vec<PathBuf> {
    use crate::cv::{Mat, filter::gaussian};
    let (w, h) = (420, 280);
    let mut seed = 9u32;
    let noise = (0..w * h * 3).map(|_| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 16) as f32 / 65536.0
    });
    let sharp = gaussian(&Mat::from_vec(w, h, 3, noise.collect()), 1.0).map(|v| (v - 0.5) * 2.0 + 0.5);
    (0..n)
        .map(|i| {
            let t = i as f64 / (n - 1) as f64;
            let (a, b) = (gaussian(&sharp, 0.05 + 3.0 * t), gaussian(&sharp, 3.05 - 3.0 * t));
            let data = (0..w * h * 3).map(|k| if k / 3 % w < w / 2 { a.data[k] } else { b.data[k] }).collect();
            let path = folder.join(format!("photo {}.png", i + 1));
            Picture::from_numbers(&Mat::from_vec(w, h, 3, data), None).write(&path).unwrap();
            path
        })
        .collect()
}

#[test]
fn opens_photos_and_stacks_them() {
    let folder = folder("files");
    let files = photos(&folder, 11);
    let mut h = window(Options { demo: false, camera: false, files: vec![folder.clone()] }, [1320.0, 840.0]);
    wait(&mut h, "thumbnails", |a| a.files.len() == 11 && a.thumbs.values().all(|t| matches!(t, Thumb::Ready(..))));
    // 2 comes before 10
    assert_eq!(h.state().files, files);
    shot(&mut h, "files");
    h.get_by_label("合成 11 張影像").click();
    h.step();
    wait(&mut h, "the result", |a| a.result.is_some());
    shot(&mut h, "result");
    assert_eq!(h.state().result.as_ref().unwrap().stacked.picture.size(), (420, 280));
    h.get_by_label("對焦分布").click();
    h.run_steps(3);
    assert_eq!(h.state().result.as_ref().unwrap().side, Side::Depth);
    shot(&mut h, "depth");

    // saving, without the dialog of the system
    let (path, output) = (folder.join("out").join("stack.tif"), h.state().result.as_ref().unwrap().output());
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    write(&path, &output, true, None).unwrap();
    let mut names: Vec<_> = std::fs::read_dir(folder.join("out")).unwrap().map(|e| name_of(&e.unwrap().path())).collect();
    names.sort();
    assert_eq!(names, ["stack.json", "stack.tif", "stack_depth.png"]);
    assert_eq!(free_name(path.parent(), "stack"), "stack-2");
    h.state().tx.send(Message::Saved(Some(Ok(path)))).unwrap();
    h.run_steps(3);
    shot(&mut h, "saved");
    h.get_by_label("回到影像清單").click();
    h.run_steps(3);
    assert!(h.state().result.is_none() && h.state().files.len() == 11);
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn takes_photos_with_the_demo_camera() {
    let mut h = window(Options { demo: true, camera: true, files: vec![] }, [1320.0, 840.0]);
    wait(&mut h, "a list of cameras", |a| a.camera_state().is_some_and(|s| !s.devices.is_empty()));
    h.state().camera.as_ref().unwrap().select("demo");
    wait(&mut h, "the preview", |a| {
        a.preview.is_some() && a.camera_state().is_some_and(|s| s.focus.is_some() && s.selected.as_deref() == Some("demo"))
    });
    shot(&mut h, "camera");
    (h.state_mut().count, h.state_mut().fill) = (5, false);
    h.run_steps(2);
    h.get_by_label("以自訂範圍拍 5 張").click();
    h.step();
    assert!(h.state().countdown.is_some());
    shot(&mut h, "countdown");
    wait(&mut h, "the first photos", |a| {
        a.camera_state().is_some_and(|s| matches!(s.work, Work::Shoot { done: 2.., .. }))
    });
    shot(&mut h, "shooting");
    wait(&mut h, "the result", |a| a.result.is_some());
    shot(&mut h, "camera-result");
    let shown = h.state().result.as_ref().unwrap();
    assert_eq!((shown.shots.as_ref().unwrap().files.len(), shown.stacked.names.len()), (5, 5));
    h.get_by_label("放棄並重新拍攝").click();
    h.run_steps(3);
    assert!(h.state().result.is_none());
}

#[test]
fn escape_stops_the_work() {
    let mut h = window(Options { demo: true, camera: true, files: vec![] }, [960.0, 620.0]);
    wait(&mut h, "a list of cameras", |a| a.camera_state().is_some_and(|s| !s.devices.is_empty()));
    h.state().camera.as_ref().unwrap().select("demo");
    wait(&mut h, "the preview", |a| a.preview.is_some() && a.camera_state().is_some_and(|s| s.focus.is_some()));
    shot(&mut h, "small");
    h.get_by_label("全自動拍攝 自動找出對焦範圍與張數").click();
    wait(&mut h, "the search", |a| {
        a.camera_state().is_some_and(|s| matches!(s.work, Work::Scout { done: 1.., .. }))
    });
    h.key_press(Key::Escape);
    wait(&mut h, "the end", |a| !a.working(a.camera_state().as_ref()));
    assert!(h.state().result.is_none() && h.state().problem.is_none());
}

#[test]
fn tells_what_is_wrong_with_the_files() {
    let folder = folder("wrong");
    let files = photos(&folder, 2);
    let broken = folder.join("photo 3.png");
    std::fs::write(&broken, b"this is no picture").unwrap();
    let mut h = window(Options { demo: false, camera: false, files: vec![] }, [960.0, 620.0]);
    h.state_mut().tab = Tab::Files;
    h.run_steps(3);
    shot(&mut h, "empty");
    let loaded = |a: &App| a.thumbs.values().all(|t| !matches!(t, Thumb::Loading));
    h.state_mut().add_files(&files[..1]);
    assert_eq!(h.state().files_blocked(), Some(Problem::TooFew(1)));
    h.state_mut().add_files(&[files[1].clone(), broken]);
    wait(&mut h, "all files", loaded);
    assert!(matches!(h.state().files_blocked(), Some(Problem::Read { .. })));
    shot(&mut h, "broken");
    // the third one is taken out again
    h.get_by_label("移除第 3 張").click();
    h.run_steps(3);
    assert_eq!((h.state().files.len(), h.state().files_blocked()), (2, None));
    h.state_mut().add_files(&[folder.join("notes.txt")]);
    h.run_steps(2);
    assert_eq!(h.state().problem, Some(Problem::Format("notes.txt".into())));
    h.get_by_label("EN").click();
    h.run_steps(3);
    shot(&mut h, "english");
    std::fs::remove_dir_all(&folder).unwrap();
}

/// Presses the left button, moves along the points and lets it go.
fn drag(h: &mut Harness<'_, App>, points: &[egui::Pos2]) {
    let button = |pos, pressed| egui::Event::PointerButton {
        pos,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };
    h.event(egui::Event::PointerMoved(points[0]));
    h.step();
    h.event(button(points[0], true));
    h.step();
    for p in &points[1..] {
        h.event(egui::Event::PointerMoved(*p));
        h.step();
    }
    h.event(button(points[points.len() - 1], false));
    h.run_steps(2);
}

#[test]
fn the_result_can_be_finished_by_hand() {
    let folder = folder("finish");
    let files = photos(&folder, 5);
    // something red is only there in the last photos
    for file in &files[3..] {
        let mut p = Picture::read(file).unwrap();
        for y in 120..170 {
            for x in 190..240 {
                p.pixels.data[(y * 420 + x) * 3..][..3].copy_from_slice(&[60000, 4000, 4000]);
            }
        }
        p.write(file).unwrap();
    }
    let mut h = window(Options { demo: false, camera: false, files }, [1320.0, 840.0]);
    wait(&mut h, "thumbnails", |a| a.files.len() == 5 && a.thumbs.values().all(|t| matches!(t, Thumb::Ready(..))));
    h.state_mut().start_files();
    wait(&mut h, "the result", |a| a.result.is_some());
    h.get_by_label("檢查").click();
    h.run_steps(3);
    shot(&mut h, "check");
    let spots = h.state().result.as_ref().unwrap().stacked.check.spots.clone();
    assert!(spots.iter().any(|s| s.kind == crate::stack::check::Kind::Moved && s.x < 240 && s.x + s.w > 190), "{spots:?}");
    h.get_by_label("立體").click();
    h.run_steps(3);
    shot(&mut h, "relief");

    // the picture is shown as large as possible in the left part of the window
    let (area, middle) = (vec2(936.0, 840.0), pos2(468.0, 420.0));
    let scale = (area.x / 420.0).min(area.y / 280.0);
    let at = |x: f32, y: f32| middle + (vec2(x, y) - vec2(210.0, 140.0)) * scale;
    let pixel = |a: &App, x: usize, y: usize| {
        let shown = a.result.as_ref().unwrap();
        let pixels = shown.retouch().map_or(&shown.stacked.picture.pixels, |r| r.pixels());
        pixels.data[(y * 420 + x) * 3..][..3].to_vec()
    };
    h.get_by_label("修圖筆刷").click();
    h.run_steps(3);
    assert_eq!(h.state().result.as_ref().unwrap().tool, Some(Tool::Brush));
    let photo = |h: &mut Harness<'_, App>, i: usize| {
        while !h.query_by_label(&format!("第 {} 張（共 5 張）", i + 1)).is_some() {
            h.get_by_label("▶").click();
            h.run_steps(2);
        }
        let begin = Instant::now();
        while !h.state().result.as_ref().unwrap().can_paint() {
            assert!(begin.elapsed() < Duration::from_secs(20), "the photo to paint from");
            h.step();
            std::thread::sleep(Duration::from_millis(10));
        }
    };
    photo(&mut h, 4);
    let before = pixel(h.state(), 215, 145);
    drag(&mut h, &[at(200.0, 145.0), at(215.0, 145.0), at(230.0, 145.0)]);
    let red = pixel(h.state(), 215, 145);
    assert!(red[0] > 55000 && red[1] < 9000, "{before:?} {red:?}");
    shot(&mut h, "brush");
    h.key_press_modifiers(Modifiers::COMMAND, Key::Z);
    h.run_steps(2);
    assert_eq!(pixel(h.state(), 215, 145), before);
    h.key_press_modifiers(Modifiers::COMMAND, Key::Y);
    h.run_steps(2);
    assert_eq!(pixel(h.state(), 215, 145), red);
    h.get_by_label("完成修圖").click();
    h.run_steps(3);

    h.get_by_label("裁切").click();
    h.run_steps(3);
    drag(&mut h, &[at(420.0, 280.0), at(400.0, 250.0), at(340.0, 200.0)]);
    let crop = h.state().result.as_ref().unwrap().finish.crop.unwrap();
    assert!(crop.x == 0 && crop.y == 0 && crop.w.abs_diff(340) < 3 && crop.h.abs_diff(200) < 3, "{crop:?}");
    shot(&mut h, "crop");
    h.get_by_label("完成裁切").click();
    h.run_steps(3);

    h.get_by_label("比例尺").click();
    h.run_steps(3);
    drag(&mut h, &[at(50.0, 60.0), at(100.0, 60.0), at(250.0, 60.0)]);
    h.get_by_label("設定比例").click();
    h.run_steps(3);
    let per_mm = h.state().result.as_ref().unwrap().finish.per_mm.unwrap();
    assert!((per_mm - 20.0).abs() < 0.3, "{per_mm}");
    shot(&mut h, "scale");
    h.key_press(Key::Escape);
    h.run_steps(3);
    shot(&mut h, "finished");

    let path = folder.join("done.png");
    write(&path, &h.state().result.as_ref().unwrap().output(), true, None).unwrap();
    let saved = Picture::read(&path).unwrap();
    assert_eq!(saved.size(), (crop.w, crop.h));
    assert_eq!(saved.pixels.data[(145 * crop.w + 215) * 3..][..3], red);
    assert_eq!(Picture::read(&folder.join("done_retouch.png")).unwrap().size(), saved.size());
    let report = std::fs::read_to_string(folder.join("done.json")).unwrap();
    assert!(report.contains("\"retouched\"") && report.contains("photo 5.png"));
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn many_series_are_stacked_one_after_the_other() {
    let folder = folder("series");
    for name in ["coin 1", "coin 2", "coin 3"] {
        std::fs::create_dir_all(folder.join(name)).unwrap();
        photos(&folder.join(name), 3);
    }
    std::fs::write(folder.join("coin 2").join("photo 2.png"), b"this is no picture").unwrap();
    let mut h = window(Options { demo: false, camera: false, files: vec![] }, [1100.0, 760.0]);
    h.get_by_label("批次合成").click();
    h.run_steps(3);
    h.state().tx.send(Message::Folders(vec![folder.clone()])).unwrap();
    h.run_steps(3);
    h.get_by_label("依序合成 3 組").click();
    h.step();
    wait(&mut h, "all series", |a| a.job.is_none());
    shot(&mut h, "batch");
    let status: Vec<bool> = h.state().batch.lines.iter().map(|l| matches!(l.status, Status::Done(_))).collect();
    assert_eq!(status, [true, false, true]);
    assert!(folder.join("focus-stack").join("coin 3.tif").exists());
    // only the one that failed is left to do
    assert!(h.query_by_label("依序合成 1 組").is_some());
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn a_photo_of_a_colour_card_puts_the_colours_right() {
    let camera = [[0.62, 0.10, 0.02], [0.05, 0.60, -0.03], [0.01, 0.08, 0.50]];
    let (picture, corners) = crate::card::tests::photo(&camera, Space::ProPhoto);
    let mut h = window(Options { demo: false, camera: false, files: vec![] }, [1320.0, 840.0]);
    h.get_by_label("匯入影像").click();
    h.run_steps(3);
    let image = Prepared::new(&picture);
    h.state().tx.send(Message::CardPhoto(Some(Box::new(Ok((picture, image)))))).unwrap();
    h.run_steps(3);
    shot(&mut h, "card-before");
    let scale = 936.0f32 / 640.0;
    let at = |c: [f64; 2]| pos2(468.0, 420.0) + (vec2(c[0] as f32, c[1] as f32) - vec2(320.0, 230.0)) * scale;
    // where the corners are in the beginning
    let start = [[128.0, 102.0], [512.0, 102.0], [512.0, 358.0], [128.0, 358.0]];
    for (from, to) in start.into_iter().zip(corners) {
        drag(&mut h, &[at(from), at([(from[0] + to[0]) / 2.0, (from[1] + to[1]) / 2.0]), at(to)]);
    }
    shot(&mut h, "card");
    h.get_by_label("使用這個校正").click();
    h.run_steps(3);
    let card = h.state().card.clone().expect("a card");
    assert!(card.after.0 < 1.5 && card.before.0 > 5.0, "{card:?}");
    shot(&mut h, "card-used");
}

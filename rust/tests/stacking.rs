//! Stacks small series that are made here, so that the right result is known.

use focus_stack_studio::cv::filter::gaussian;
use focus_stack_studio::cv::warp::{Pose, warp_picture};
use focus_stack_studio::cv::{Mat, Rgb};
use focus_stack_studio::picture::Picture;
use focus_stack_studio::problem::Problem;
use focus_stack_studio::stack::{Mode, Monitor, Options, Outlines, Stacked, gaps, stack};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

const W: usize = 301;
const H: usize = 200;

/// A picture full of details.
fn scene(seed: u32) -> Rgb {
    let mut seed = seed;
    let mut noise = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 16) as f32 / 65536.0 - 0.5
    };
    let raw = Mat::from_vec(W, H, 3, (0..W * H * 3).map(|_| noise()).collect());
    let (fine, coarse) = (gaussian(&raw, 1.0), gaussian(&raw, 5.0));
    let data = fine.data.iter().zip(&coarse.data).map(|(a, b)| 0.45 + 0.8 * a + 2.0 * b).collect();
    Mat::from_vec(W, H, 3, data)
}

/// The left half is in focus in the first frame, the right half in the last one.
fn series(truth: &Rgb, n: usize, pose: impl Fn(usize) -> Pose, gain: impl Fn(usize) -> f32) -> Vec<Picture> {
    (0..n)
        .map(|i| {
            let t = i as f64 / (n - 1) as f64;
            let near = gaussian(truth, 0.05 + 4.0 * t);
            let far = gaussian(truth, 0.05 + 4.0 * (1.0 - t));
            let data = (0..W * H * 3)
                .map(|k| {
                    let right = ((k / 3 % W) as f32 - W as f32 / 2.0 + 5.0).clamp(0.0, 10.0) / 10.0;
                    near.data[k] * (1.0 - right) + far.data[k] * right
                })
                .collect();
            let (moved, _) = warp_picture(&Mat::from_vec(W, H, 3, data), &pose(i), [gain(i); 3], 1.0);
            Picture::from_numbers(&moved, None)
        })
        .collect()
}

fn run(frames: &[Picture], options: Options) -> Result<Stacked, Problem> {
    stack(frames, options, &Monitor { report: &|_, _| {}, cancel: &AtomicBool::new(false) })
}

/// The mean difference between two pictures, without the borders.
fn difference(a: &Rgb, b: &Rgb) -> f32 {
    let mut sum = 0.0;
    let mut n = 0;
    for y in 20..H - 20 {
        for x in (20..W / 2 - 15).chain(W / 2 + 15..W - 20) {
            for k in 0..3 {
                let i = (y * W + x) * 3 + k;
                sum += (a.data[i] - b.data[i]).abs();
                n += 1;
            }
        }
    }
    sum / n as f32
}

#[test]
fn both_halves_become_sharp() {
    let truth = scene(3);
    let frames = series(&truth, 5, |_| Pose::IDENTITY, |_| 1.0);
    let best = frames.iter().map(|f| difference(&f.numbers(), &truth)).fold(f32::MAX, f32::min);
    for mode in [Mode::Balanced, Mode::Slices] {
        let done = run(&frames, Options { mode, ..Options::default() }).unwrap();
        let error = difference(&done.picture.numbers(), &truth);
        assert!(error < 0.1 * best, "{mode:?}: {error}, a single frame has {best}");
        // the depth tells which frame was used
        assert!(done.depth.data[100 * W + 60] < 0.6 && done.depth.data[100 * W + 240] > 3.4);
        assert_eq!(done.picture.size(), (W, H));
    }
}

/// Frames that are moved by a tiny bit do not have the very last pixels of the picture. They must be
/// used there nevertheless, the reference may be blurred.
#[test]
fn the_edges_are_sharp_too() {
    let truth = scene(7);
    let pose = |i: usize| Pose::IDENTITY.moved(if i == 2 { 0.0 } else { 0.002 * (i as f64 - 2.0) / 2.0 }, 0.0);
    let frames = series(&truth, 5, pose, |_| 1.0);
    let done = run(&frames, Options::default()).unwrap();
    assert_eq!(done.alignment.reference, 2);
    let rim = |a: &Rgb| {
        let columns = (2..5).chain(W - 5..W - 2);
        let places = columns.flat_map(|x| (20..H - 20).map(move |y| (y * W + x) * 3));
        places.map(|i| (a.data[i] - truth.data[i]).abs()).sum::<f32>()
    };
    let (error, reference) = (rim(&done.picture.numbers()), rim(&frames[2].numbers()));
    assert!(error < 0.25 * reference, "{error}, the reference has {reference}");
}

/// The lens of a phone zooms by many percent, and bends the picture around an axis that is not in its
/// middle.
#[test]
fn the_breathing_of_a_phone_is_taken_out() {
    let truth = scene(11);
    let pose = |i: usize| {
        let t = i as f64 / 5.0;
        // the stabilizer moves too
        let shake = [0.0, 0.01, -0.012, 0.008, -0.006, 0.01][i];
        Pose { bend: 0.012 * t, bend4: -0.004 * t, tilt: [0.012 * t, -0.008 * t], lean: [-0.006 * t, 0.0], ..Pose::zoom(1.0 - 0.12 * t) }
            .moved(shake, -0.7 * shake)
    };
    let frames = series(&truth, 6, pose, |_| 1.0);
    let done = run(&frames, Options::default()).unwrap();
    assert!(done.alignment.used.iter().all(|u| *u));
    assert_ne!(done.alignment.lens, "plain");
    let r = done.alignment.reference;
    for i in 0..6 {
        for (u, v) in [(0.0, 0.0), (-0.85, -0.55), (0.85, -0.55), (0.85, 0.55), (-0.85, 0.55)] {
            // the same thing in the reference and in this frame
            let (fu, fv) = done.alignment.poses[i].at(u, v);
            let ((x, y), (rx, ry)) = (pose(i).at(fu, fv), pose(r).at(u, v));
            let pixels = (x - rx).hypot(y - ry) * W as f64 / 2.0;
            assert!(pixels < 0.6, "frame {i} at {u} {v}: {pixels}");
        }
    }
}

#[test]
fn movement_zoom_and_flicker_are_taken_back() {
    let truth = scene(4);
    let pose = |i: usize| {
        let t = i as f64 - 3.0;
        Pose::zoom(1.0 + 0.006 * t).moved(0.004 * t, if i % 2 == 0 { 0.006 } else { -0.003 })
    };
    let gain = |i: usize| if i % 2 == 0 { 1.0 } else { 0.94 };
    let frames = series(&truth, 7, pose, gain);
    let done = run(&frames, Options::default()).unwrap();
    let r = done.alignment.reference;
    let (seen, _) = warp_picture(&truth, &pose(r), [gain(r); 3], 1.0);
    let error = difference(&done.picture.numbers(), &seen);
    let plain = run(&frames, Options { align: false, ..Options::default() }).unwrap();
    let without = difference(&plain.picture.numbers(), &seen);
    assert!(error < 0.012 && error < 0.35 * without, "{error}, without alignment {without}");
}

#[test]
fn a_frame_of_something_else_is_left_out() {
    let mut frames = series(&scene(5), 5, |_| Pose::IDENTITY, |_| 1.0);
    frames.push(Picture::from_numbers(&scene(99), None));
    let done = run(&frames, Options::default()).unwrap();
    assert_eq!(done.alignment.used, [true, true, true, true, true, false]);
    assert!(difference(&done.picture.numbers(), &scene(5)) < 0.01);
    assert_eq!(done.report()["frames"][5]["used"], false);
}

#[test]
fn pictures_without_any_detail_stay_what_they_are() {
    let wall = Picture::from_numbers(&Mat::filled(W, H, 3, 0.5), None);
    for mode in [Mode::Balanced, Mode::Slices] {
        let done = run(&[wall.clone(), wall.clone(), wall.clone()], Options { mode, ..Options::default() }).unwrap();
        let far = done.picture.pixels.data.iter().zip(&wall.pixels.data).map(|(a, b)| a.abs_diff(*b)).max();
        assert!(far.unwrap() <= 1, "{far:?}");
    }
}

#[test]
fn equal_frames_give_the_same_picture() {
    let one = Picture::from_numbers(&scene(8), None);
    let done = run(&[one.clone(), one.clone()], Options::default()).unwrap();
    assert!(difference(&done.picture.numbers(), &one.numbers()) < 1e-4);
}

#[test]
fn refuses_what_cannot_be_stacked() {
    let one = Picture::from_numbers(&scene(1), None);
    let small = Picture::from_bytes(80, 70, &vec![90; 80 * 70 * 3]);
    let tiny = Picture::from_bytes(20, 70, &vec![90; 20 * 70 * 3]);
    let refused = |frames: &[Picture]| run(frames, Options::default()).err().unwrap();
    assert_eq!(refused(&[]), Problem::TooFew(0));
    assert_eq!(refused(std::slice::from_ref(&one)), Problem::TooFew(1));
    assert_eq!(refused(&[tiny.clone(), tiny]), Problem::TooSmall(20, 70));
    assert_eq!(refused(&[one, small]), Problem::Size { name: "2".into(), size: (80, 70), expected: (W, H) });
}

#[test]
fn can_be_stopped_and_tells_how_far_it_is() {
    let frames = series(&scene(6), 4, |_| Pose::IDENTITY, |_| 1.0);
    let cancel = AtomicBool::new(false);
    let seen = Mutex::new(vec![]);
    let stop_at = |limit: f32| {
        cancel.store(false, Ordering::Relaxed);
        seen.lock().unwrap().clear();
        let report = |_, part: f32| {
            seen.lock().unwrap().push(part);
            if part >= limit {
                cancel.store(true, Ordering::Relaxed);
            }
        };
        stack(frames.as_slice(), Options::default(), &Monitor { report: &report, cancel: &cancel }).err()
    };
    assert_eq!(stop_at(2.0), None);
    let parts = seen.lock().unwrap().clone();
    assert!(parts.windows(2).all(|p| p[0] <= p[1]) && parts.last() == Some(&1.0), "{parts:?}");
    assert_eq!(stop_at(0.4), Some(Problem::Cancelled));
}

/// A wall that leads away from the camera: every column has its own distance.
fn slope(truth: &Rgb, places: &[f32], blur: f32) -> Vec<Picture> {
    const STEPS: usize = 60;
    let soft: Vec<Rgb> = (0..=STEPS).map(|k| gaussian(truth, 0.05 + f64::from(blur) * k as f64 / STEPS as f64)).collect();
    let frame = |place: &f32| {
        let data = (0..W * H * 3).map(|i| {
            let far = ((i / 3 % W) as f32 / (W - 1) as f32 - place).abs() * STEPS as f32;
            let k = (far as usize).min(STEPS - 1);
            soft[k].data[i] + (soft[k + 1].data[i] - soft[k].data[i]) * (far - k as f32)
        });
        Picture::from_numbers(&Mat::from_vec(W, H, 3, data.collect()), None)
    };
    places.iter().map(frame).collect()
}

#[test]
fn missing_photos_of_a_series_are_found() {
    let truth = scene(21);
    let find = |places: &[f32], most: usize| {
        let monitor = Monitor { report: &|_, _| {}, cancel: &AtomicBool::new(false) };
        gaps(slope(&truth, places, 5.0).as_slice(), places, most, &monitor).unwrap()
    };
    let all: Vec<f32> = (0..=12).map(|i| i as f32 / 12.0).collect();
    assert!(find(&all, 4).is_empty(), "{:?}", find(&all, 4));
    // two photos are missing, and the last one was taken first
    let mut some = all.clone();
    some.remove(8);
    some.remove(3);
    some.rotate_right(1);
    let found = find(&some, 4);
    assert!(found.len() == 2 && (found[0] - 0.25).abs() < 0.01 && (found[1] - 2.0 / 3.0).abs() < 0.01, "{found:?}");
    assert_eq!(find(&some, 1).len(), 1);
    assert!(find(&all[..2], 4).is_empty());
}

#[test]
fn tells_which_places_deserve_a_second_look() {
    use focus_stack_studio::stack::check::Kind;
    let truth = scene(21);
    let places = |from: f32, to: f32, n: usize| -> Vec<f32> {
        (0..n).map(|i| from + (to - from) * i as f32 / (n - 1) as f32).collect()
    };
    let check = |frames: &[Picture]| run(frames, Options::default()).unwrap().check;

    // enough photos over the whole depth
    let good = slope(&truth, &places(0.0, 1.0, 13), 5.0);
    let found = check(&good);
    assert!(found.part(Kind::Moved) == 0.0 && found.part(Kind::Gap) < 0.01, "{:?}", found.spots);
    // the front is out of reach
    let short = check(&slope(&truth, &places(0.0, 0.6, 9), 8.0));
    assert!(short.part(Kind::Reach) > 0.05 && short.part(Kind::Moved) < 0.002, "{:?}", short.spots);
    let spot = short.spots.iter().find(|s| s.kind == Kind::Reach).unwrap();
    assert!(spot.x + spot.w > truth.w * 9 / 10, "{spot:?}");
    // too few photos
    let few = check(&slope(&truth, &places(0.0, 1.0, 5), 12.0));
    assert!(few.part(Kind::Gap) > 0.1, "{}", few.part(Kind::Gap));

    // something is there in the first half of the series and somewhere else in the second one
    let mut moved = good;
    let n = moved.len();
    for (i, frame) in moved.iter_mut().enumerate() {
        let x0 = if i < n / 2 { 60 } else { 100 };
        for y in 60..90 {
            for x in x0..x0 + 24 {
                frame.pixels.data[(y * truth.w + x) * 3..][..3].copy_from_slice(&[60000, 9000, 9000]);
            }
        }
    }
    let found = check(&moved);
    let spots: Vec<_> = found.spots.iter().filter(|s| s.kind == Kind::Moved).collect();
    assert!(!spots.is_empty() && spots.iter().all(|s| s.x + s.w > 50 && s.x < 134 && s.y + s.h > 50 && s.y < 100), "{spots:?}");
}

/// Bars in front of a wall. They are sharp in the first frame, the wall is sharp in the last one.
fn bars(wall: &Rgb, n: usize) -> (Rgb, Vec<Picture>) {
    let front = |x: usize| x % 60 >= 26 && x % 60 < 33;
    // the bars with how much they cover
    let rgb = Mat::from_vec(W, H, 3, (0..W * H * 3).map(|i| if front(i / 3 % W) { 0.12 } else { 0.0 }).collect());
    let cover = Mat::from_vec(W, H, 1, (0..W * H).map(|i| if front(i % W) { 1.0 } else { 0.0 }).collect());
    let frame = |near: f64, far: f64| {
        let (rgb, cover, wall) = (gaussian(&rgb, near), gaussian(&cover, near), gaussian(wall, far));
        let data = (0..W * H * 3).map(|i| rgb.data[i] + (1.0 - cover.data[i / 3]) * wall.data[i]).collect();
        Mat::from_vec(W, H, 3, data)
    };
    let sigma = |k: usize| 0.05 + 1.2 * k as f64;
    let frames = (0..n).map(|k| Picture::from_numbers(&frame(sigma(k), sigma(n - 1 - k)), None)).collect();
    (frame(0.05, 0.05), frames)
}

#[test]
fn details_behind_outlines_are_added() {
    let (truth, frames) = bars(&scene(5), 5);
    for mode in [Mode::Balanced, Mode::Slices] {
        let options = Options { mode, align: false, ..Options::default() };
        let done = run(&frames, options).unwrap();
        let plain = run(&frames, Options { refine: false, ..options }).unwrap();
        assert_eq!((done.outlines, plain.outlines), (Outlines::Added, Outlines::Off));
        let (with, without) = (difference(&done.picture.numbers(), &truth), difference(&plain.picture.numbers(), &truth));
        assert!(with < 0.8 * without, "{mode:?}: {with} instead of {without}");
    }
}

/// If the photos do not become blurred the way a lens does it, nothing is made up.
#[test]
fn nothing_is_added_if_the_blur_is_not_clear() {
    let truth = scene(6);
    let frames = vec![Picture::from_numbers(&truth, None); 4];
    let options = Options { align: false, ..Options::default() };
    let done = run(&frames, options).unwrap();
    assert_eq!(done.outlines, Outlines::Unclear);
    let plain = run(&frames, Options { refine: false, ..options }).unwrap();
    assert!(done.picture.pixels == plain.picture.pixels);
}

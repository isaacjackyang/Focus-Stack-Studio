//! The stacking of Focus Stack Studio for the Android app: `FocusStackCore.kt` calls it.

use focus_stack_studio::memory::{self, Free};
use focus_stack_studio::picture::Picture;
use focus_stack_studio::problem::{Lang, Problem};
use focus_stack_studio::stack::{Mode, Monitor, Options, Outlines, Selected, Source, gaps, stack};
use jni::JNIEnv;
use jni::objects::{JClass, JFloatArray, JObject, JObjectArray, JString, JValue};
use jni::sys::{jboolean, jfloatArray, jint};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{Sender, channel};

/// The part of the free memory that is used.
const SHARE: f64 = 0.6;

pub enum News {
    Progress(i32),
    Log(String),
}

/// Stacks the files in the order of their focus and writes the result as `out`.
pub fn stack_files(
    files: &[PathBuf],
    places: &[f32],
    mode: Mode,
    out: &Path,
    free: Option<Free>,
    news: &Sender<News>,
) -> Result<(), Problem> {
    let log = |text: String| drop(news.send(News::Log(text)));
    let mut order: Vec<usize> = (0..files.len()).collect();
    if places.len() == files.len() {
        order.sort_by(|a, b| places[*a].total_cmp(&places[*b]));
    }
    let first = files.first().ok_or(Problem::TooFew(0))?;
    let size = Picture::size_of(first)?;
    let longest = memory::longest(size, files.len(), free, SHARE);
    log(format!(
        "{} frames with {} x {} pixels, free memory {}",
        files.len(),
        size.0,
        size.1,
        free.map_or("unknown".into(), |v| format!("{:.1} GB", v.fast / 1e9))
    ));
    if longest < size.0.max(size.1) {
        log(format!("not enough memory for the full size, the longest side becomes {longest}"));
    }
    let scale = longest as f64 / size.0.max(size.1) as f64;
    let small = [size.0, size.1].map(|v| if scale < 1.0 { (v as f64 * scale) as usize } else { v });
    let refine = memory::refines((small[0], small[1]), files.len(), 1, free, SHARE);
    let source = Selected { source: files, order, longest };
    let sender = std::sync::Mutex::new((news.clone(), -1));
    let report = |_, part: f32| {
        // writing the file is the rest
        let percent = (part * 97.0) as i32;
        let mut sender = sender.lock().unwrap();
        if percent > sender.1 {
            sender.1 = percent;
            let _ = sender.0.send(News::Progress(percent));
        }
    };
    let monitor = Monitor { report: &report, cancel: &AtomicBool::new(false) };
    let done = stack(&source, Options { mode, refine, ahead: 1, ..Options::default() }, &monitor)?;
    for (i, used) in done.alignment.used.iter().enumerate() {
        if !used {
            log(format!("{} does not fit to the others and was left out", source.name(i)));
        }
    }
    let breathing = done.alignment.breathing() * 100.0;
    log(format!("lens model {:?}, focus breathing {breathing:.1} %", done.alignment.lens));
    log(match done.outlines {
        Outlines::Added => "missing details added close to outlines".into(),
        Outlines::Off | Outlines::NoMemory => "not enough memory to add details close to outlines".into(),
        Outlines::Unclear => "the blur of the lens is not clear, the outlines stay as they are".into(),
    });
    done.picture.write(out)?;
    let _ = news.send(News::Progress(100));
    Ok(())
}

/// Runs the work on a thread of its own and gives its news to the app from this one, because only
/// this one belongs to Java.
fn run<T: Send>(
    env: &mut JNIEnv,
    listener: Option<&JObject>,
    work: impl FnOnce(&Sender<News>) -> Result<T, Problem> + Send,
) -> Option<T> {
    let result = std::thread::scope(|scope| {
        let (send, receive) = channel();
        let worker = scope.spawn(move || work(&send));
        for news in receive {
            let Some(listener) = listener else { continue };
            let told = match news {
                News::Progress(percent) => {
                    env.call_method(listener, "onProgress", "(I)V", &[JValue::Int(percent)]).map(drop)
                }
                News::Log(text) => env.new_string(text).and_then(|text| {
                    env.call_method(listener, "onLog", "(Ljava/lang/String;)V", &[JValue::Object(&text)]).map(drop)
                }),
            };
            // the work goes on even if the app cannot show how far it is
            if told.is_err() {
                let _ = env.exception_clear();
            }
        }
        worker.join()
    });
    let text = match result {
        Ok(Ok(value)) => return Some(value),
        Ok(Err(problem)) => format!("{} / {}", problem.text(Lang::Zh), problem.text(Lang::En)),
        Err(_) => "合成時發生內部錯誤。 / An internal error happened while stacking.".into(),
    };
    let _ = env.throw_new("java/lang/IllegalStateException", text);
    None
}

fn paths(env: &mut JNIEnv, files: &JObjectArray) -> jni::errors::Result<Vec<PathBuf>> {
    (0..env.get_array_length(files)?)
        .map(|i| {
            let file = JString::from(env.get_object_array_element(files, i)?);
            let path = String::from(env.get_string(&file)?);
            env.delete_local_ref(file)?;
            Ok(PathBuf::from(path))
        })
        .collect()
}

fn numbers(env: &mut JNIEnv, array: &JFloatArray) -> jni::errors::Result<Vec<f32>> {
    let mut out = vec![0.0; env.get_array_length(array)? as usize];
    env.get_float_array_region(array, 0, &mut out)?;
    Ok(out)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_focusstack_studio_camera_FocusStackCore_nativeStack(
    mut env: JNIEnv,
    _class: JClass,
    files: JObjectArray,
    places: JFloatArray,
    slices: jboolean,
    out: JString,
    listener: JObject,
) {
    // Java has already thrown an exception if one of these fails
    let Ok(files) = paths(&mut env, &files) else { return };
    let Ok(places) = numbers(&mut env, &places) else { return };
    let Ok(out) = env.get_string(&out).map(|s| PathBuf::from(String::from(s))) else { return };
    let mode = if slices != 0 { Mode::Slices } else { Mode::Balanced };
    run(&mut env, Some(&listener), |news| stack_files(&files, &places, mode, &out, memory::free(), news));
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_focusstack_studio_camera_FocusStackCore_nativeGaps(
    mut env: JNIEnv,
    _class: JClass,
    files: JObjectArray,
    places: JFloatArray,
    most: jint,
) -> jfloatArray {
    let none = std::ptr::null_mut();
    let Ok(files) = paths(&mut env, &files) else { return none };
    let Ok(places) = numbers(&mut env, &places) else { return none };
    let found = run(&mut env, None, |_| {
        let monitor = Monitor { report: &|_, _| {}, cancel: &AtomicBool::new(false) };
        gaps(files.as_slice(), &places, most.max(0) as usize, &monitor)
    });
    let Some(found) = found else { return none };
    let Ok(array) = env.new_float_array(found.len() as i32) else { return none };
    match env.set_float_array_region(&array, 0, &found) {
        Ok(()) => array.into_raw(),
        Err(_) => none,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_in_any_order_become_one_picture() {
        let dir = std::env::temp_dir().join(format!("focus-stack-android-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // four stripes, and in every photo another one has its lines
        let files: Vec<PathBuf> = [2usize, 0, 3, 1]
            .iter()
            .map(|sharp| {
                let line = |x: usize, y: usize| if (x * 7 + y * 13) % 11 < 5 { 230 } else { 30 };
                let rgb: Vec<u8> = (0..320 * 200)
                    .map(|i| (i % 320, i / 320))
                    .map(|(x, y)| if x / 80 == *sharp { line(x, y) } else { 121 })
                    .flat_map(|v| [v; 3])
                    .collect();
                let path = dir.join(format!("{sharp}.png"));
                Picture::from_bytes(320, 200, &rgb).write(&path).unwrap();
                path
            })
            .collect();
        let (send, receive) = channel();
        let out = dir.join("out.jpg");
        stack_files(&files, &[2.0, 0.0, 3.0, 1.0], Mode::Balanced, &out, Some(Free { fast: 4e9, all: 4e9 }), &send).unwrap();
        drop(send);
        let news: Vec<News> = receive.iter().collect();
        let percents: Vec<i32> = news.iter().filter_map(|n| if let News::Progress(p) = n { Some(*p) } else { None }).collect();
        assert!(percents.is_sorted() && percents.last() == Some(&100));
        assert_eq!(Picture::read(&out).unwrap().size(), (320, 200));
        assert!(matches!(
            stack_files(&files[..1], &[1.0], Mode::Balanced, &out, None, &channel().0),
            Err(Problem::TooFew(1))
        ));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

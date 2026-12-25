//! Cameras on Windows, through Media Foundation.

use super::{Camera, Device, FocusRange};
use crate::cv::Mat;
use crate::problem::Problem;
use rayon::prelude::*;
use std::time::{Duration, Instant};
use windows::Win32::Media::DirectShow::*;
use windows::Win32::Media::MediaFoundation::*;
use windows::Win32::System::Com::{COINIT_MULTITHREADED, CoInitializeEx, CoTaskMemFree};
use windows::core::{GUID, Interface, PWSTR, Result};

const STREAM: u32 = MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32;
/// Larger images make the preview slow and are not sharper with the small lenses of webcams.
const MOST_PIXELS: u64 = 16_000_000;

/// Prepares this thread. Has to be called before anything else here.
pub fn start() -> std::result::Result<(), Problem> {
    // SAFETY: plain calls into the system without pointers. They may be repeated.
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        MFStartup(MF_VERSION, MFSTARTUP_LITE).map_err(|e| Problem::CameraBusy(e.message()))
    }
}

fn text(activate: &IMFActivate, key: &GUID) -> Option<String> {
    let (mut text, mut length) = (PWSTR::null(), 0);
    // SAFETY: the system fills in a text that belongs to us, it is copied and then given back.
    unsafe {
        activate.GetAllocatedString(key, &mut text, &mut length).ok()?;
        let copy = text.to_string().ok();
        CoTaskMemFree(Some(text.0 as *const _));
        copy
    }
}

fn sources() -> Result<Vec<(Device, IMFActivate)>> {
    let mut found = vec![];
    // SAFETY: the system returns an array of `count` objects. Taking them out moves their ownership
    // into Rust, afterwards only the memory of the array has to be given back.
    unsafe {
        let mut attributes = None;
        MFCreateAttributes(&mut attributes, 1)?;
        let Some(attributes) = attributes else { return Ok(found) };
        attributes.SetGUID(&MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID)?;
        let (mut list, mut count) = (std::ptr::null_mut(), 0);
        MFEnumDeviceSources(&attributes, &mut list, &mut count)?;
        for i in 0..count as usize {
            let Some(activate) = (*list.add(i)).take() else { continue };
            let name = text(&activate, &MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME).unwrap_or_else(|| format!("{}", i + 1));
            let id = text(&activate, &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK).unwrap_or(name.clone());
            found.push((Device { name, id }, activate));
        }
        CoTaskMemFree(Some(list as *const _));
    }
    Ok(found)
}

pub fn devices() -> Vec<Device> {
    sources().unwrap_or_default().into_iter().map(|(device, _)| device).collect()
}

pub struct Webcam {
    source: IMFMediaSource,
    reader: IMFSourceReader,
    control: Option<IAMCameraControl>,
    picture: Option<IAMVideoProcAmp>,
    width: usize,
    height: usize,
    /// bytes from one row to the next, negative if the last row comes first
    stride: isize,
    /// settings of the camera from before they were held: which one, its value and its flags
    before: Vec<(Setting, i32, i32)>,
}

#[derive(Clone, Copy, PartialEq)]
enum Setting {
    Focus,
    Exposure,
    WhiteBalance,
    Gain,
}

fn size(kind: &IMFMediaType, key: &GUID) -> (u32, u32) {
    // SAFETY: reads a number.
    let both = unsafe { kind.GetUINT64(key) }.unwrap_or(0);
    ((both >> 32) as u32, both as u32)
}

/// The number in an environment variable.
fn wish(name: &str) -> Option<u64> {
    std::env::var(name).ok()?.trim().parse().ok()
}

impl Webcam {
    pub fn open(id: &str) -> std::result::Result<Self, Problem> {
        let all = sources().map_err(|e| Problem::CameraBusy(e.message()))?;
        let (_, activate) = all.into_iter().find(|(d, _)| d.id == id).ok_or(Problem::NoCamera)?;
        Self::from(&activate).map_err(|e| Problem::CameraBusy(e.message()))
    }

    fn from(activate: &IMFActivate) -> Result<Self> {
        // SAFETY: all objects are counted references that the wrapper gives back by itself.
        unsafe {
            let source: IMFMediaSource = activate.ActivateObject()?;
            let mut attributes = None;
            MFCreateAttributes(&mut attributes, 1)?;
            if let Some(a) = &attributes {
                // lets the system unpack compressed images
                a.SetUINT32(&MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, 1)?;
            }
            let reader = MFCreateSourceReaderFromMediaSource(&source, attributes.as_ref())?;
            let (kind, (w, h)) = best_type(&reader)?;
            reader.SetCurrentMediaType(STREAM, None, &kind)?;
            let rgb = MFCreateMediaType()?;
            rgb.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)?;
            rgb.SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_RGB32)?;
            rgb.SetUINT64(&MF_MT_FRAME_SIZE, u64::from(w) << 32 | u64::from(h))?;
            reader.SetCurrentMediaType(STREAM, None, &rgb)?;
            let mut camera = Webcam {
                control: source.cast().ok(),
                picture: source.cast().ok(),
                source,
                reader,
                width: 0,
                height: 0,
                stride: 0,
                before: vec![],
            };
            camera.read_layout()?;
            Ok(camera)
        }
    }

    fn read_layout(&mut self) -> Result<()> {
        // SAFETY: reads numbers of the current image type.
        unsafe {
            let kind = self.reader.GetCurrentMediaType(STREAM)?;
            let (w, h) = size(&kind, &MF_MT_FRAME_SIZE);
            (self.width, self.height) = (w as usize, h as usize);
            self.stride = kind.GetUINT32(&MF_MT_DEFAULT_STRIDE).map_or(w as isize * 4, |s| s as i32 as isize);
        }
        Ok(())
    }

    fn get(&self, what: Setting) -> Option<(i32, i32)> {
        let (mut value, mut flags) = (0, 0);
        // SAFETY: the system writes two numbers.
        unsafe {
            match what {
                Setting::Focus => self.control.as_ref()?.Get(CameraControl_Focus.0, &mut value, &mut flags),
                Setting::Exposure => self.control.as_ref()?.Get(CameraControl_Exposure.0, &mut value, &mut flags),
                Setting::WhiteBalance => self.picture.as_ref()?.Get(VideoProcAmp_WhiteBalance.0, &mut value, &mut flags),
                Setting::Gain => self.picture.as_ref()?.Get(VideoProcAmp_Gain.0, &mut value, &mut flags),
            }
        }
        .ok()?;
        Some((value, flags))
    }

    fn set(&self, what: Setting, value: i32, flags: i32) -> bool {
        // SAFETY: passes numbers only.
        let done = unsafe {
            match (what, &self.control, &self.picture) {
                (Setting::Focus, Some(c), _) => c.Set(CameraControl_Focus.0, value, flags),
                (Setting::Exposure, Some(c), _) => c.Set(CameraControl_Exposure.0, value, flags),
                (Setting::WhiteBalance, _, Some(p)) => p.Set(VideoProcAmp_WhiteBalance.0, value, flags),
                (Setting::Gain, _, Some(p)) => p.Set(VideoProcAmp_Gain.0, value, flags),
                _ => return false,
            }
        };
        done.is_ok()
    }

    fn read(&mut self) -> Result<Option<Mat<u8>>> {
        let (mut flags, mut sample) = (0u32, None);
        // SAFETY: the buffer stays locked while its bytes are copied. Its length is checked before.
        unsafe {
            self.reader.ReadSample(STREAM, 0, None, Some(&mut flags), None, Some(&mut sample))?;
            if flags & (MF_SOURCE_READERF_ERROR.0 | MF_SOURCE_READERF_ENDOFSTREAM.0) as u32 != 0 {
                return Err(windows::core::Error::from_hresult(MF_E_END_OF_STREAM));
            }
            if flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED.0 as u32 != 0 {
                self.read_layout()?;
            }
            let Some(sample): Option<IMFSample> = sample else { return Ok(None) };
            let buffer = sample.ConvertToContiguousBuffer()?;
            let (mut data, mut length) = (std::ptr::null_mut(), 0u32);
            buffer.Lock(&mut data, None, Some(&mut length))?;
            let bytes = std::slice::from_raw_parts(data, length as usize);
            let (row, upwards) = (self.stride.unsigned_abs(), self.stride < 0);
            let (w, h) = (self.width, self.height);
            let image = (row >= w * 4 && bytes.len() >= row * (h - 1) + w * 4).then(|| {
                let mut image = Mat::new(w, h, 3);
                image.par_rows().for_each(|(y, out)| {
                    let from = if upwards { h - 1 - y } else { y } * row;
                    for (o, p) in out.chunks_exact_mut(3).zip(bytes[from..from + w * 4].chunks_exact(4)) {
                        // blue comes first
                        (o[0], o[1], o[2]) = (p[2], p[1], p[0]);
                    }
                });
                image
            });
            buffer.Unlock()?;
            Ok(image)
        }
    }
}

/// Chooses the largest image that comes at least five times in a second, or the one that is closest
/// to the size the user wants (FOCUS_STACK_PREVIEW_WIDTH and FOCUS_STACK_PREVIEW_HEIGHT).
fn best_type(reader: &IMFSourceReader) -> Result<(IMFMediaType, (u32, u32))> {
    let wanted = wish("FOCUS_STACK_PREVIEW_WIDTH").zip(wish("FOCUS_STACK_PREVIEW_HEIGHT"));
    let mut best = None;
    let mut top = (0, 0);
    let mut i = 0;
    // SAFETY: reads descriptions only.
    while let Ok(kind) = unsafe { reader.GetNativeMediaType(STREAM, i) } {
        i += 1;
        let (w, h) = size(&kind, &MF_MT_FRAME_SIZE);
        let (count, seconds) = size(&kind, &MF_MT_FRAME_RATE);
        let rate = count / seconds.max(1);
        let pixels = u64::from(w) * u64::from(h);
        if pixels == 0 || pixels > MOST_PIXELS {
            continue;
        }
        let fits = match wanted {
            Some((ww, wh)) => u64::MAX - (u64::from(w).abs_diff(ww) + u64::from(h).abs_diff(wh)),
            None => pixels,
        };
        let score = (if rate >= 5 { fits } else { 0 }, rate.min(30));
        if best.is_none() || score > top {
            (best, top) = (Some((kind, (w, h))), score);
        }
    }
    best.ok_or(windows::core::Error::from_hresult(MF_E_INVALIDMEDIATYPE))
}

impl Camera for Webcam {
    fn frame(&mut self) -> std::result::Result<Mat<u8>, Problem> {
        let start = Instant::now();
        loop {
            match self.read() {
                Ok(Some(image)) => return Ok(image),
                // a gap in the stream
                Ok(None) if start.elapsed() < Duration::from_secs(5) => {}
                Ok(None) => return Err(Problem::CameraLost("timeout".into())),
                Err(e) => return Err(Problem::CameraLost(e.message())),
            }
        }
    }

    fn focus(&self) -> Option<FocusRange> {
        let control = self.control.as_ref()?;
        let (mut min, mut max, mut step, mut usual, mut can) = (0, 0, 0, 0, 0);
        // SAFETY: the system writes five numbers.
        unsafe { control.GetRange(CameraControl_Focus.0, &mut min, &mut max, &mut step, &mut usual, &mut can) }.ok()?;
        if can & CameraControl_Flags_Manual.0 == 0 || max <= min {
            return None;
        }
        let (now, flags) = self.get(Setting::Focus).unwrap_or((usual, 0));
        Some(FocusRange { min, max, step: step.max(1), now, auto: flags & CameraControl_Flags_Auto.0 != 0 })
    }

    fn set_focus(&mut self, value: i32) -> bool {
        if !self.before.iter().any(|(what, ..)| *what == Setting::Focus)
            && let Some((value, flags)) = self.get(Setting::Focus)
        {
            self.before.push((Setting::Focus, value, flags));
        }
        self.set(Setting::Focus, value, CameraControl_Flags_Manual.0)
    }

    /// Keeps the brightness and the colours as they are now, so that all photos are equal.
    fn hold(&mut self) {
        for what in [Setting::Exposure, Setting::WhiteBalance, Setting::Gain] {
            if let Some((value, flags)) = self.get(what) {
                // the flags for automatic and manual are the same for all settings
                if self.set(what, value, CameraControl_Flags_Manual.0) {
                    self.before.push((what, value, flags));
                }
            }
        }
    }

    fn release(&mut self) {
        for (what, value, flags) in std::mem::take(&mut self.before) {
            self.set(what, value, if flags == 0 { CameraControl_Flags_Manual.0 } else { flags });
        }
    }
}

impl Drop for Webcam {
    fn drop(&mut self) {
        self.release();
        // SAFETY: nothing uses the camera any more. Without this it would stay busy for other programs.
        unsafe {
            let _ = self.source.Shutdown();
        }
    }
}

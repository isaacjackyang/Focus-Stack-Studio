//! What can go wrong, in the words of the user.

/// The language of the interface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lang {
    Zh,
    En,
}

impl Lang {
    /// Picks one of two texts.
    pub fn pick<'a>(self, zh: &'a str, en: &'a str) -> &'a str {
        match self {
            Lang::Zh => zh,
            Lang::En => en,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Problem {
    /// The user stopped it.
    Cancelled,
    TooFew(usize),
    Size { name: String, size: (usize, usize), expected: (usize, usize) },
    TooSmall(usize, usize),
    Read { name: String, cause: String },
    Write { name: String, cause: String },
    Format(String),
    /// A raw file of a kind that cannot be read.
    Raw { name: String, kind: String },
    /// The memory is too small, in tenths of a gigabyte.
    Memory { need: u32, free: u32 },
    NoCamera,
    CameraBusy(String),
    CameraLost(String),
    NoFocus,
}

impl Problem {
    pub fn text(&self, lang: Lang) -> String {
        let zh = lang == Lang::Zh;
        match self {
            Problem::Cancelled => lang.pick("已取消。", "Cancelled.").into(),
            Problem::TooFew(n) if zh => format!("至少需要 2 張影像，目前只有 {n} 張。"),
            Problem::TooFew(n) => format!("At least 2 images are needed, there are only {n}."),
            Problem::Size { name, size, expected } if zh => format!(
                "「{name}」的尺寸是 {} × {}，和其他影像的 {} × {} 不同。請只選同一組照片。",
                size.0, size.1, expected.0, expected.1
            ),
            Problem::Size { name, size, expected } => format!(
                "\"{name}\" has {} × {} pixels, the other images have {} × {}. Choose images of one series only.",
                size.0, size.1, expected.0, expected.1
            ),
            Problem::TooSmall(w, h) if zh => format!("影像太小（{w} × {h}），短邊至少要 64 像素。"),
            Problem::TooSmall(w, h) => {
                format!("The images are too small ({w} × {h}), the shorter side needs at least 64 pixels.")
            }
            Problem::Read { name, cause } if zh => format!("無法讀取「{name}」：{cause}"),
            Problem::Read { name, cause } => format!("Cannot read \"{name}\": {cause}"),
            Problem::Write { name, cause } if zh => format!("無法寫入「{name}」：{cause}"),
            Problem::Write { name, cause } => format!("Cannot write \"{name}\": {cause}"),
            Problem::Format(name) if zh => format!("不支援「{name}」的檔案格式，請用 .tif、.png、.jpg 或 .dng。"),
            Problem::Format(name) => format!("The file type of \"{name}\" is not supported, use .tif, .png, .jpg or .dng."),
            Problem::Raw { name, kind } if zh => {
                format!("「{name}」這種 RAW 還不支援（{kind}）。請先用其他軟體轉成 16-bit .tif 再匯入。")
            }
            Problem::Raw { name, kind } => {
                format!("\"{name}\" is a kind of raw file that is not supported ({kind}). Convert it to a 16-bit .tif first.")
            }
            Problem::Memory { need, free } => {
                let (need, free) = (f64::from(*need) / 10.0, f64::from(*free) / 10.0);
                if zh {
                    format!("記憶體不足：這組照片至少需要 {need:.1} GB，目前只剩 {free:.1} GB。請關閉其他程式，或改用較小的照片。")
                } else {
                    format!("Not enough memory: these photos need at least {need:.1} GB and {free:.1} GB are free. Close other programs or use smaller photos.")
                }
            }
            Problem::NoCamera => lang.pick("找不到相機。請接上相機後重新偵測。", "No camera found. Connect one and search again.").into(),
            Problem::CameraBusy(cause) if zh => {
                format!("無法開啟相機。請先關閉其他正在使用相機的程式，並確認 Windows 允許桌面應用程式使用相機。（{cause}）")
            }
            Problem::CameraBusy(cause) => format!(
                "The camera cannot be opened. Close other programs that use it and check that Windows lets desktop apps use the camera. ({cause})"
            ),
            Problem::CameraLost(cause) if zh => format!("相機沒有再傳來畫面，請檢查連接後重新偵測。（{cause}）"),
            Problem::CameraLost(cause) => {
                format!("The camera stopped sending images. Check the connection and search again. ({cause})")
            }
            Problem::NoFocus => lang
                .pick(
                    "這台相機不開放程式控制對焦，無法自動連拍。你可以自己拍好照片，再用「匯入影像」合成。",
                    "This camera does not let programs control its focus. Take the photos yourself and use \"Import images\".",
                )
                .into(),
        }
    }
}

impl std::fmt::Display for Problem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text(Lang::En))
    }
}

impl std::error::Error for Problem {}

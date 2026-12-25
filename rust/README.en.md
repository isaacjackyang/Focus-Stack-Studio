# Focus Stack Studio (native Rust version)

[繁體中文](README.md) · [English](README.en.md) · [日本語](README.ja.md) · [한국어](README.ko.md)

> The app's interface is available in Traditional Chinese (default) and English. Click **EN** to switch.

Combines a set of photos of one subject, taken at different focus positions, into a single photo that is sharp from front to back. It is a single exe and needs no Python, OpenCV or browser.

## Starting

```powershell
cd rust
cargo build --release
.\target\release\focus-stack-studio.exe
```

- `--demo-camera`: adds a simulated camera so that you can go through the whole workflow without hardware.
- You can also pass photos or a folder as arguments to open them directly.

Command-line tool without a window:

```powershell
.\target\release\focus-stack.exe D:\photos\coin -o coin.tif --depth depth.png --report coin.json
```

| Option | Function |
|---|---|
| `--mode slices` | Uses Mode B |
| `--no-align` | No alignment |
| `--no-refine` | Does not restore detail beside outlines (faster) |
| `--low-memory` | Reads photos one at a time (slower; about 2.5 GB for 12 megapixels, or about 1.5 GB with `--no-refine`) |
| `--colours p3`/`prophoto` | Develops RAW to Display P3 or ProPhoto RGB |
| `--card FILE` | Applies a color card correction saved by the windowed app (JSON) |
| `--crop X,Y,W,H` | Keeps only this area (in pixels) |
| `--per-mm PIXELS` | Pixels per millimeter: draws a scale bar and writes the file's resolution |
| `--batch` | Each subfolder is one set; `-o` is the folder for the results |
| `--cameras` | Lists cameras |

Files in a folder are read in natural order: `IMG_2` comes before `IMG_10`, with no need for leading zeros.

## Using it

- **Camera**: fully automatic (15 trial positions find the range and number of photos), or a custom range with 2–80 photos. Each photo is the average of four frames. Exposure, white balance and gain are fixed during capture and restored afterward. The camera must provide UVC manual focus. With automatic extra shots enabled, places where focus steps are too wide are found after capture and up to 8 more photos are taken.
- **Images**: DNG, RAW from many camera brands, TIFF, PNG (including 16-bit), JPEG, BMP and WebP. A RAW and a JPEG with the same name are the same photo, and only the RAW is used.
- **Batch**: choose a folder in which each subfolder is one set. If one set fails, the others are not affected.
- **Color**: RAW can be developed to sRGB, Display P3 or ProPhoto RGB. Photograph a 24-patch color card and click its four corners to calculate a correction and apply it to the whole set. Corrections can be saved and reused.
- **Checking**: 1:1 view, focus map and 3D relief view. The quality map marks three kinds of suspicious places: not covered by the focus range, photos too far apart, and movement during capture.
- **Brush**: paint content from one of the original photos into the result with a brush, with undo and redo.
- **Crop** and **Scale**: measure a known length to draw a scale bar.
- **Saving**: TIFF and PNG are 16-bit and keep the ICC color profile and EXIF of the reference photo. The preview also follows the profile. You can include the focus map, a processing record (JSON) and the original photos.
- Shortcuts: `Ctrl+O` open, `Ctrl+S` save, `Esc` cancel, `+` `−` `0` `1` zoom.

Environment variables: `FOCUS_STACK_PREVIEW_WIDTH`, `FOCUS_STACK_PREVIEW_HEIGHT` (the camera's highest resolution by default), `FOCUS_STACK_SETTLE_MS` (180), `FOCUS_STACK_CAPTURE_SETTLE_MS` (320), `FOCUS_STACK_SETTLE_FRAME_DISCARD_COUNT` (4).

## Algorithm

Everything runs in floating point at full resolution, and memory use hardly grows with the number of photos. The desktop version first estimates what it needs. If free memory is insufficient, it reads photos one at a time, and if that is still not enough, it skips step 4.

1. **Alignment** (`stack/align.rs`): each photo is compared only with its two neighbors before and after, whose blur is similar, which is most accurate. ECC finds shift, rotation, scale and lens curvature, and a best overall solution is then found across all links. Brightness is corrected per color. Photos that cannot be aligned are excluded and reported.
   - **Focus breathing on phones** (`stack/lens.rs`): when a phone focuses, the whole lens group moves. Besides scaling, the center of the distortion is not in the middle of the frame, and near objects are magnified more than distant ones. The program adds decentering distortion, tilt, and scaling and shift specific to the "focus depth" of each photo. The more complex model is used only when the two halves of the frame independently give the same answer; ordinary cameras keep the simple model. False shifts at the border between foreground and background are weighted down automatically.
2. **Focus distribution** (`stack/depth.rs`): after estimating noise, the amount of detail at every position in every photo is calculated. Semi-global matching lets neighboring positions inform one another, and areas without texture are filled from their surroundings.
3. **Fusion** (`stack/fuse.rs`): each photo is resampled only once (Lanczos).
   - Mode A, Balanced: weighted at each scale by amount of detail and focus distance; flat areas are averaged to reduce noise.
   - Mode B, Slices: each position uses only the one or two photos focused nearest to it, joined at multiple scales.
4. **Restoring detail beside outlines** (`stack/refine.rs`): when the foreground is out of focus, its light spreads over what lies behind, so detail beside outlines fades or is taken from the wrong photo. The program first measures how the lens blurs from the photos (blur between each pair, shape of the light spot, tone scale), then predicts from the result and focus distribution what each photo should look like. What is in the real photos but not in the prediction is the detail missing from the result, and it is restored only near outlines.
   - Where the photos focused on a place disagree with one another, something is taken to have moved during capture, and nothing is restored.
   - If the lens's blur cannot be measured or free memory is insufficient, the result stays as it is, and this is stated on screen and in the processing record.
   - Total time increases by roughly 30% to 100%. The step can be turned off.

There is no sharpening, deconvolution or local contrast enhancement, and no invented pixels are added outside the frame. All restored detail comes from the original photos. Results look softer than in the old version but are faithful to what the lens captured.

### DNG

`src/dng/` reads DNG files from phones and cameras directly (up to version 1.7): images already in three colors, or any repeating arrangement of red, green and blue sensor pixels, including ordinary Bayer, Quad Bayer (2 × 2, 3 × 3 or 4 × 4 of one color) and X-Trans. It supports 8–16 bits, uncompressed, lossless JPEG, Deflate, JPEG and JPEG XL. It applies the file's black and white levels, bad pixels, lens shading, distortion correction, white balance, color matrices and orientation, and outputs 16-bit sRGB, Display P3 or ProPhoto RGB. In all three color spaces, the mean error against LibRaw is below one ten-thousandth.

- Demosaicing estimates along the direction of texture in the logarithmic domain, then makes the color differences consistent. On a computer-generated test scene it reaches 49.9 dB, against 38.0 dB for LibRaw's AHD; the gap is much smaller on real photos.
- Quad Bayer is reconstructed directly at full resolution without first binning pixels of the same color. In a simulation from photos this gives 34.8 dB, against 29.4 dB for binning and enlarging. When noise is very high, binning is better.
- No style curve, noise reduction or sharpening is applied, so images look flatter than the phone's own JPEG. When a file asks for higher exposure (such as ProRAW), highlights are compressed smoothly and not clipped.
- Floating-point DNG and sensors with colors other than red, green and blue are not supported. The program explains the reason; convert such files to 16-bit TIFF first.

### RAW from camera brands

`src/brands.rs` uses [rawler](https://crates.io/crates/rawler) to read Canon (CR2, CR3), Nikon (NEF, NRW), Sony (ARW), Fujifilm (RAF), Panasonic (RW2), Olympus (ORF), Pentax (PEF), Samsung (SRW) and other formats, which are then developed by the DNG process above. Nikon high-efficiency compression (HE, HE★) and very new models may not be readable.

rawler is licensed under LGPL-2.1. If you distribute the program to others, you must comply with its terms. If you do not need this feature, you can leave it out:

```powershell
cargo build --release --no-default-features --features desktop
```

The Android version does not include rawler.

### Android

`android/` packages the same core as a library for phones (JNI). The app's Gradle build compiles it automatically; see the [app notes](../platforms/android-app/README.md) (in Chinese). `stack/gaps.rs` finds places where focus steps are too wide so that the app can take extra shots on the spot.

## Quality tests

`tools/bench_scenes.py` generates synthetic scenes with known correct answers and scores the results, and `tools/bench_python.py` runs the original Python version for comparison.

| Scene | Mode | PSNR original → new (dB) | Detail kept original → new |
|---|---|---|---|
| Artifact | A | 35.1 → **44.0** | 0.53 → **0.93** |
| Artifact | B | 28.4 → **43.6** | 0.12 → **0.96** |
| Large depth | A | 34.3 → **41.4** | 0.61 → **0.89** |
| Large depth | B | 27.4 → **41.1** | 0.12 → **0.91** |
| Only 4 photos | A | 37.8 → **43.7** | 0.67 → **0.89** |
| Only 4 photos | B | 34.2 → **43.3** | 0.44 → **0.89** |
| Low-texture ceramic | A | 38.1 → **42.9** | 0.67 → **0.90** |
| Low-texture ceramic | B | 28.9 → **41.4** | 0.15 → **0.94** |
| Handheld + flicker | A | 36.3 → **43.9** | 0.68 → **0.93** |
| Handheld + flicker | B | 29.1 → **42.8** | 0.11 → **0.96** |
| 16-bit | A | 35.4 → **44.5** | 0.55 → **0.95** |
| 16-bit | B | 29.1 → **44.6** | 0.12 → **0.97** |
| 6 megapixels | A | 35.3 → **45.3** | 0.26 → **0.82** |
| 6 megapixels | B | 31.9 → **44.7** | 0.04 → **0.82** |
| Phone close-up, 9% breathing | A | 36.9 → **42.6** | 0.60 → **0.90** |
| Phone close-up, 9% breathing | B | 29.8 → **41.5** | 0.13 → **0.93** |
| Phone, 5 photos, 14% breathing | A | 34.1 → **42.2** | 0.47 → **0.87** |
| Phone, 5 photos, 14% breathing | B | 31.7 → **41.6** | 0.18 → **0.88** |
| Phone handheld, 8% breathing | A | 32.2 → **42.4** | 0.44 → **0.87** |
| Phone handheld, 8% breathing | B | 29.2 → **41.5** | 0.14 → **0.89** |
| Phone macro, 10% breathing + parallax | A | 36.0 → **40.6** | 0.62 → **0.89** |
| Phone macro, 10% breathing + parallax | B | 28.3 → **39.8** | 0.10 → **0.91** |

For the 6-megapixel and phone scenes, the original version's own sharpening and contrast enhancement were turned off. With them on, the 6-megapixel scene reaches only about 21.7 dB in both modes.

A detail value of 1 is identical to the correct answer. These are computer-generated scenes, not real photos.

Effect of turning "restoring detail beside outlines" off and on, PSNR (dB):

| Scene | Mode A off → on | Mode B off → on |
|---|---|---|
| Artifact | 41.48 → **44.03** | 41.03 → **43.62** |
| Phone handheld, 8% breathing | 41.22 → **42.43** | 40.51 → **41.54** |
| Brighter bokeh edges (spherical aberration) | 41.56 → **42.28** | 41.05 → **41.69** |
| Phone, brighter bokeh edges | 41.51 → **42.11** | 40.79 → **41.24** |
| Blurred by light intensity (nonlinear tone scale) | 41.37 → **43.35** | 41.30 → **43.44** |
| Fine hairs moving during capture | 28.12 → **28.17** | 28.03 → **28.12** |

The blur in the test scenes is close to what this step assumes, so real photos may improve less.

## Tests

```powershell
cargo test --workspace
```

Set `FOCUS_STACK_SHOTS=<folder>` to save screenshots of the interface in its various states as well.

## Not yet covered

- Restoring outline detail has been verified only on computer-generated scenes, not on real photos.
- Camera control supports Windows only. Images can still be imported on other systems.
- DNG decoding has been verified with files we made ourselves and compared with LibRaw. It has not been tested on real photos from different phone brands.
- For camera-brand RAW, only the workflow has been tested, with a Nikon file we made ourselves. No real RAW photo has been tested.
- Color card correction has been tested with simulated photos of a card, not with a real one.
- The new core for Android builds, and its call sequence has been tested in Java on a computer. It has not yet been run on a phone.
- Parallax compensation assumes that the focus depths of adjacent photos are spaced roughly evenly. With large hand movement, or a camera moving back and forth on a rail, background hidden by the foreground may still be inconsistent.
- Photos taken after a phone switches lenses by itself (for example, jumping to ultra-wide macro) are excluded, so lock the lens while shooting.

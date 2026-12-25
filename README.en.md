# Focus Stack Studio

[繁體中文](README.md) · [English](README.en.md) · [日本語](README.ja.md) · [한국어](README.ko.md)

This is a focus stacking prototype built with Python and HTML. It currently has:

- Native desktop camera control of USB webcams in Python
- An HTML interface served by Flask with a large preview
- Focus stacking in the Python back end with OpenCV
- The finished image shown right away, ready to save as JPEG
- An abstracted camera layer that keeps the same interface contract for a future Android bridge

## Native Rust version

[rust/](rust/) is a desktop version rewritten in Rust: a single exe, a native window, entirely new stacking algorithms and 16-bit output. See [rust/README.en.md](rust/README.en.md) for building and using it. The Android app uses the same Rust core. The rest of this page describes the Python version.

## Installation

```powershell
python -m pip install -r requirements.txt
```

## Starting

```powershell
python app.py
```

This opens your browser at [http://127.0.0.1:8000](http://127.0.0.1:8000) automatically.

## Usage

1. Connect a USB webcam.
2. Run `python app.py`.
3. The web page shows a live preview supplied by the Python back end.
4. The control panel first lists the cameras it has detected so that you can choose one.
5. Set how many photos to take with the `拍照張數 / Frame Count` slider, currently in the range `1-80`.
6. Under `合成模式 / Stacking Mode`, choose `模式 A / Balanced Blend` or `模式 B / Sharp Cut Fill`.
7. Set the start and end focus with the two-ended `焦距範圍 / Focus Range` bar.
8. If the webcam supports manual focus control through OpenCV, `拍照並自動合成 / Capture & Stack` sweeps the focus and stacks the photos automatically.
9. When the result appears, choose `儲存完成圖 / Save Result` or `放棄這張照片 / Discard Result`.

## The current stacking algorithm in detail

The Python desktop version and uploaded images share one stacker, implemented in [focus_stacking.py](focus_stacking.py). The Android app has switched to the [Rust core](rust/README.en.md), so this section does not apply to it. The interface now offers two modes:

- Mode A: balanced blend. This is the current default. It gives priority to suppressing ghosting, shadow edges, dirty backgrounds and black specks.
- Mode B: sharpness first. It takes only the truly sharpest regions of each image, keeps a single base image wherever nothing was selected, and does not use full multi-band blending.

The preprocessing shared by A and B comes first, followed by each of the two stacking paths.

### Shared preprocessing

1. Choosing the working size
   - All input images are first brought to the size of the chosen reference frame, rather than always using the first image.
   - By default, `reference_strategy = AUTO`:
     - With `<= 3` images, the one with the most overall detail becomes the reference
     - With more images, the sharpest one near the middle of the sequence is preferred, so that the reference does not fall at either end of the focus range
   - If the originals are too large, they are first reduced according to `max_output_edge`.
   - With more images, the working size is lowered further so that memory and pyramid costs do not get out of hand:
     - `21+` images: longest edge at most `1152`
     - `32+` images: longest edge at most `1080`
     - `48+` images: longest edge at most `1024`

2. Global alignment
   - Android manifest v3 first uses the physical camera, crop, intrinsics and distortion of each frame to undistort every image onto one virtual camera canvas, and creates a validity mask at the same time.
   - Grayscale images are first reduced to within `max_alignment_edge`. An alignment mask is built that keeps only shared detail and excludes areas that are too dark or too bright.
   - The default alignment model is `AFFINE`, not a fixed `MOTION_EUCLIDEAN`. If the caller specifies `HOMOGRAPHY`, failures fall back through `AFFINE -> EUCLIDEAN -> TRANSLATION`; if the default `AFFINE` fails, it falls back through `EUCLIDEAN -> TRANSLATION`.
   - For input with lens metadata, a scale seed is built from the focal length ratio, followed by SIFT/AKAZE feature matching with RANSAC, and finally ECC refinement. Without metadata, a breathing-aware scale/translation seed is still used.
   - After a warp is applied, a masked residual checks whether the image really matches the reference better than the original did. Without a clear improvement, the global warp is not forced.
   - On the v3 path, warp borders are filled with a constant, and the validity mask is multiplied all the way into the local flow, focus score and blend weight. The output is cropped to the valid rectangle shared by all frames, so reflected borders never enter the stack. Older ordinary uploads keep the compatible reflected-border behavior.

3. Local alignment compensation
   - After global alignment, a conservative compensation of local residuals follows.
   - This is not dense optical flow. The image is divided into overlapping patches, `phaseCorrelate()` estimates local shifts, and the results of many patches are accumulated into a support-guided flow.
   - The process runs from coarse to fine. Depending on the allowed `local_alignment_max_shift` and the image size, it uses some of the scales `0.25x / 0.35x / 0.6x / 1.0x`. Each level pre-warps with the flow of the previous one before refining it.
   - Only when support coverage is sufficient and the masked residual really drops after the local warp is the result mixed back into the image, controlled by `local_alignment_strength`. This keeps low-texture areas from being distorted too much.

4. Sharpness score map
   - Each image is converted to grayscale and lightly Gaussian blurred before its high-frequency energy is calculated.
   - The score does not rely on a single Laplacian but combines:
     - `72%` Laplacian energy
     - `28%` Sobel gradient magnitude
   - The sharpness map is then smoothed once more to reduce winner changes caused by noise at single points.

5. Stability with many images
   - The system no longer splits every set of `20+` images. It first estimates the approximate working set of stacking them directly.
   - The segmented pipeline is used only in one of these cases:
     - There are very many images, currently `60+`
     - The estimated stacking working set exceeds about `700 MB`
     - The direct process actually raises a `MemoryError`
   - The segmented process divides the focus sequence into overlapping chunks, stacks each one, and then merges the intermediate results in a second stage. It is a safety net, not the default path.

### Three-stage high-quality pipeline (Mode A)

1. RAW/DNG, adaptive extra shots and full-resolution Top-K
   - (The Android parts describe the design before the switch to the Rust core.) Android uses CameraX 1.5 to query whether the current physical camera supports `OUTPUT_FORMAT_RAW_JPEG`. If it does, a native JPEG and a DNG are output together at every focus point, and `stack-and-raw` saves the DNG as well. OpenCV on phones cannot be guaranteed to decode every manufacturer's DNG, so stacking currently uses the native JPEG of the same exposure and leaves the DNG for a later RAW workflow. Unreliable Bayer decoding is not mixed into the result.
   - Full-resolution sources keep the native CameraX JPEG and no longer go through a second `JPEG -> Bitmap -> JPEG` compression.
   - After the first round, the shared focus measure checks how well adjacent focal planes overlap. If there are sharpness gaps, up to 4 extra shots are taken midway between the two diopter values.
   - The working resolution is used only to estimate candidates. The full-resolution streaming stage keeps the three highest-ranked sources for each pixel. The Top-1 frame alone takes over confident areas, and only highly uncertain areas let the Top-K compete again, so false sharpness is not produced by averaging many frames.

2. 3D focus volume and edge-aware depth map
   - The sharpness maps are arranged into a three-dimensional focus volume along the actual `LENS_FOCUS_DISTANCE`. They are first stabilized with neighbors along the focus axis, then continuous depth is estimated by parabolic peak interpolation.
   - Uncertainty combines the margin between first and second place, peak curvature and signal strength. Confident winners are not overwritten by smoothing.
   - Only low-confidence depth goes through a guided filter, guided by the reference image, so depth can be continuous within one material without crossing clear object edges. This step mainly removes fragmented winners and small blurry patches.

3. Focus calibration, depth-aware mesh warp and PSF deconvolution
   - For every round of shots, the estimated scale, X/Y center drift and radial breathing coefficient of each frame are calibrated against actual diopters with a quadratic curve. Outliers that depart from the focus trend are pulled back, while observed rotation and shear are kept.
   - After calibration, aligned frames, validity, focus maps and selection masks are generated again from the original lens-normalized frames. Working resolution and full resolution use the same global/radial/local geometric parameters.
   - Local flow is first converted into a smooth mesh, and the consistency between that frame's focus and the continuous depth controls where it applies. Shifts that compensate the foreground are therefore not forced onto the background.
   - After stacking, 2 conservative iterations of Richardson-Lucy PSF deconvolution are applied to luminance only. PSF strength follows the depth gradient, highly uncertain areas get less deconvolution weight, and chroma is untouched, which reduces colored halos and noise amplification.

Android and the desktop still run the core above from the same [focus_stacking.py](focus_stacking.py). Android only changes the full-resolution stage to memmap + halo tile streaming, with no separate reduced algorithm.

## Mode A / Balanced Blend

Mode A aims to suppress ghosting, shadow edges, dirty backgrounds and black specks as far as possible while keeping detail. It is currently the most complete and most conservative path.

1. Stabilized decision map
   - The first and second sharpness rank of every pixel are found first.
   - If first place is only slightly better than second, the raw winner is not trusted directly. The neighborhood-smoothed `stable_best_map` is used instead.
   - The purpose is to avoid erratic pixel-by-pixel switching where the focal plane crosses object boundaries.

2. Edge-conservative weight masks
   - The winner mask of each image first goes through a morphological close to fill broken holes.
   - Three versions of the mask are generated:
     - `core_mask`: the eroded core, keeping only the most trustworthy interior
     - `soft_mask`: a softened version of the original winner mask
     - `expanded_soft_mask`: an outer transition band, dilated and then softened
   - The three are not simply added but controlled by `dominance` and `wide_dominance`. Even if an image is close to a pixel, its spillover weight is held down unless it really beat second place in sharpness.
   - In addition, `soft_conflict` is now built from `ambiguity` and label boundaries. It further suppresses the outer blending band at blurry boundaries and wherever first and second place are too close.

3. Multi-band blending
   - Mode A uses Laplacian pyramid blending rather than a single-level weighted average.
   - A Laplacian pyramid is built for each image and a Gaussian pyramid for each weight map.
   - Each level is accumulated, normalized and finally reconstructed. The current implementation accumulates image by image instead of keeping all pyramids in memory, which is more stable with many images.
   - Most of Mode A's subject detail is preserved in this step.

4. Repairing low-detail backgrounds
   - If part of the background is not truly sharp in any photo, mixing the high-frequency residuals of many images usually only makes it dirty.
   - In that case an aligned `temporal median fallback` is created, and `repair_mask` pulls these low-detail areas back toward the conservative version.
   - `repair_mask` considers:
     - `top_focus`
     - The winner margin
     - The brightness difference between the stacked image and the fallback
   - It is therefore not a blanket cut across the image. It repairs only areas that are blurry in every image and were dirtied by repeated stacking.

5. Repairing high-conflict edges
   - This is currently the most important step against ghosting.
   - The system also calculates:
     - `disagreement`, the pixel divergence of each image from the average
     - `ambiguity`, how unclear the focus competition is
     - `boundary`, the position of focal-plane label boundaries
   - Where an area is near a boundary, the images differ greatly and no winner clearly stands out, an `edge_conflict_mask` is generated.
   - It is then turned into a more decisive `hard_conflict_transition_mask`, which pulls these places back toward a composite of single winner labels, so that two edges do not keep mixing into an astigmatism-like double image.

6. Final sharpening
   - Only one light unsharp mask is applied at the end.
   - `repair_mask` and conflict repair areas are protected, so black specks and double edges that were just suppressed are not amplified again.

## Mode B / Sharp Cut Fill

Mode B aims to keep detail more decisively in regions that are really sharp and to keep a single base image elsewhere, so that the background is not mixed repeatedly. The result is sharper overall than Mode A, but depends more on choosing the winners correctly.

1. Winner-first decision map
   - The raw best map comes from `argmax(focus_maps)`.
   - Mode B does not trust the raw map completely, however. With many images or in low-confidence areas, a more stable `stable_best_map` is still built.
   - The current logic is:
     - Confident areas keep the raw winner
     - Only low-confidence areas fall back to the stable label map
   - This serves two purposes:
     - Detail is not smoothed too much
     - Winners are not scattered in fragments when there are many images

2. Building the confident selection
   - Mode B first builds a `reliable` condition that admits only winners that are truly sharp enough.
   - It checks:
     - Whether `top_focus` is above the dynamic `focus_floor`
     - Whether the winner margin exceeds `hard_margin`
   - With many images, `focus_floor` and `hard_margin` are raised slightly, so that with 30, 40 or 50 images each one does not end up with a pile of tiny fragments.

3. Cleaning up fragments and softening joins
   - The reliable winner masks first go through a morphological open/close.
   - A connected components pass then removes isolated fragments that are too small.
   - As before, these are built:
     - `core_mask`
     - `soft_mask`
     - `expanded_soft_mask`
   - Mode B's blending band is smaller than A's, however, and more sensitive to `ambiguity` and boundaries, because this mode by nature keeps only the sharpest source.
   - In practice, Mode B allows a little overlap at boundaries, but only where both adjacent winners are truly sharp enough.

4. Choosing the single fallback image
   - Unlike Mode A, Mode B does not apply full multi-band blending to the whole image.
   - It first finds the areas that were not selected, which form `uncovered_mask`.
   - If there is little uncovered area, the image with the highest average sharpness overall is chosen directly.
   - If the uncovered area is significant, the base becomes the image whose appearance within that area is closest to the temporal median.
   - With many images, this lowers the risk that a poorly chosen base gives the whole background a color cast or odd brightness, or that one extremely blurry image drags it down.

5. Normalized weighted compositing
   - Mode B still uses weights in the end, but not full multi-band blending.
   - The process is:
     - Multiply the fallback image by its fallback weight
     - Add the sharp areas given by each image's selection mask, one image at a time
     - Divide by the total weight
   - This is more stable than the early approach of pasting images on top of one another, and less likely to leave hard cuts at the joins.

6. Repairing high-conflict edges
   - Mode B uses the same `edge_conflict_mask`.
   - Instead of falling back to full blending as in Mode A, it builds a `winner_composite`:
     - Selected sharp areas keep the winner
     - Unselected areas keep the fallback
   - Only at high-conflict edges is the result pulled back toward this `winner_composite`.
   - With many images, this hard repair is slightly weaker, so that fine but correct detail edges are not wiped out with it.

7. Final sharpening
   - Mode B also applies a light unsharp mask.
   - The fallback area and conflict repair area are protected, so sharpening is concentrated in the sharp areas that were finally selected.

## Summary of the differences between A and B

- Mode A is more like edge-conservative multi-band blending.
- Mode B is more like winner-first selection of sharp areas, with holes filled from a single base image.
- Mode A is better when:
  - The background is messy and easily turns dirty or speckled with black
  - The subject has complex boundaries
  - Suppressing ghosting and double outlines comes first
- Mode B is better when:
  - You want the sharpest areas to be even sharper
  - You do not want every blurry area mixed repeatedly
  - You accept that areas without a sharp source keep the soft look of a single base image

## Automatic parameter tuning

The mode decides only the blending strategy. Both A and B switch parameters automatically with the number of photos, on these principles:

- Few photos: focal planes are far apart and winners are easily misjudged, so the margin is higher, the decision kernel larger and local alignment stronger.
- A medium number: a balance between detail and stability.
- Many photos: fewer pyramid levels and a smaller working size, putting success rate and stability first.

Based on the current defaults of `StackingConfig()`, the actual values are as follows. If a caller raises some of these fields, some parameters keep the higher value and are not entirely overridden by this table.

- `<= 3` photos
  - `focus_confidence_margin = 0.34`
  - `mask_blur_sigma = 2.6`
  - `decision_kernel_size = 15`
  - `blend_pyramid_levels = 5`
  - `edge_guard_core_kernel_size = 11`
  - `edge_guard_confidence_power = 2.2`
  - `local_alignment_strength = 0.96`
  - `local_alignment_max_shift = 8.4 px`
- `4-5` photos
  - `focus_confidence_margin = 0.28`
  - `mask_blur_sigma = 2.4`
  - `decision_kernel_size = 13`
  - `blend_pyramid_levels = 5`
  - `edge_guard_core_kernel_size = 9`
  - `edge_guard_confidence_power = 2.0`
  - `local_alignment_strength = 0.88`
  - `local_alignment_max_shift = 7.0 px`
- `6-8` photos
  - `focus_confidence_margin = 0.22`
  - `mask_blur_sigma = 2.4`
  - `decision_kernel_size = 11`
  - `blend_pyramid_levels = 4`
  - `edge_guard_core_kernel_size = 7`
  - `edge_guard_confidence_power = 1.8`
  - `local_alignment_strength = 0.76`
  - `local_alignment_max_shift = 5.4 px`
- `9-16` photos
  - `focus_confidence_margin = 0.16`
  - `mask_blur_sigma = 2.4`
  - `decision_kernel_size = 9`
  - `blend_pyramid_levels = 4`
  - `edge_guard_core_kernel_size = 7`
  - `edge_guard_confidence_power = 1.6`
  - `local_alignment_strength = 0.60`
  - `local_alignment_max_shift = 4.0 px`
- `17-24` photos
  - `focus_confidence_margin = 0.18`
  - `mask_blur_sigma = 2.28`
  - `decision_kernel_size = 9`
  - `blend_pyramid_levels = 3`
  - `edge_guard_core_kernel_size = 7`
  - `edge_guard_confidence_power = 1.45`
  - `local_alignment_strength = 0.52`
  - `local_alignment_max_shift = 3.0 px`
- `25-32` photos
  - `focus_confidence_margin = 0.17`
  - `mask_blur_sigma = 2.3`
  - `decision_kernel_size = 9`
  - `blend_pyramid_levels = 3`
  - `edge_guard_core_kernel_size = 7`
  - `edge_guard_confidence_power = 1.42`
  - `local_alignment_strength = 0.48`
  - `local_alignment_max_shift = 2.8 px`
- `>= 33` photos
  - `focus_confidence_margin = 0.15`
  - `mask_blur_sigma = 2.2`
  - `decision_kernel_size = 7`
  - `blend_pyramid_levels = 3`
  - `edge_guard_core_kernel_size = 5`
  - `edge_guard_confidence_power = 1.3`
  - `local_alignment_strength = 0.42`
  - `local_alignment_max_shift = 2.2 px`

Think of `focus_confidence_margin` as how much sharper first place must be than second to win outright. The higher it is, the more conservative the algorithm: it is less likely to pick up ghosting at edges but may lose a little detail at the joins.

`edge_guard_core_kernel_size`, `edge_guard_confidence_power` and `mask_blur_sigma` mainly control how conservative mask joins are and how wide the transition is.

`local_alignment_strength` and `local_alignment_max_shift` control the strength of local residual alignment. They are higher with few photos, because the focus differs more between photos and shifts at boundaries are more noticeable, and lower with many photos to avoid local distortion.

## Current architecture

- [focus_stacking.py](focus_stacking.py)
  The shared stacking core
- [camera_adapters/desktop.py](camera_adapters/desktop.py)
  Native desktop control of USB webcams
- [camera_adapters/android.py](camera_adapters/android.py)
  Skeleton of the Android camera back end
- [web/camera-provider.js](web/camera-provider.js)
  The front end's platform provider abstraction
- [platforms/android/BRIDGE_CONTRACT.md](platforms/android/BRIDGE_CONTRACT.md)
  Data contract for the Android camera list, lens switching and bridge (in Chinese)

## USB webcam focus settings

Webcams differ greatly in how well they support `CAP_PROP_FOCUS` in OpenCV. If the focus range cannot be determined automatically, set it with environment variables:

```powershell
$env:FOCUS_STACK_FOCUS_MIN="0"
$env:FOCUS_STACK_FOCUS_MAX="255"
python app.py
```

Other available settings:

```powershell
$env:FOCUS_STACK_CAMERA_INDEX="0"
$env:FOCUS_STACK_MAX_CAMERA_INDEX="5"
$env:FOCUS_STACK_PREVIEW_WIDTH="1280"
$env:FOCUS_STACK_PREVIEW_HEIGHT="960"
$env:FOCUS_STACK_SETTLE_MS="180"
$env:FOCUS_STACK_PREVIEW_FPS="24"
$env:FOCUS_STACK_PREVIEW_JPEG_QUALITY="78"
$env:FOCUS_STACK_PREVIEW_MAX_EDGE="960"
python app.py
```

## Android App

The Android app can already take photos and stack them at full resolution on the phone itself:

- The HTML/JS side can switch providers
- `platforms/android-app` for Android uses WebView + CameraX/Camera2
- The `window.FocusStackAndroid` bridge wraps errors and returns the lens list, lens switching and status
- `captureStack()` on Android is connected to manual focus stepping, multi-shot capture and the Rust stacking core, the same as the Rust desktop version, without Python
- If the lens reports stabilization support through the public Camera2 capabilities, OIS is enabled by preference, otherwise preview / electronic stabilization
- The lens list now includes focal length, closest focusing distance and a "telephoto macro candidate" (長焦微距候選) label, which helps you pick the right lens on phones such as the Xperia 1 VI
- Before a focus sweep starts, the physical camera, zoom/crop and AE/AWB are fixed. Each photo is taken only in `LENS_STATE_STATIONARY` and once the measured focus distance has been reached. If the lens or the crop/focal length changes, the set is aborted at once
- Supported lenses take a DNG and a native JPEG together. Lenses without RAW fall back safely to native JPEG, which does not affect stacking
- Full-resolution native JPEGs are stacked by default. Lenses with RAW support can stack DNGs instead, read one at a time. Images are reduced automatically only when the phone runs short of memory, and this is recorded in the diagnostic log
- After the first round, places where focus steps are too wide are found and up to 4 extra shots are taken
- Progress is updated continuously through alignment, focus distribution and blending

See [platforms/android-app/README.md](platforms/android-app/README.md) (in Chinese) for details of the Android project.

## Limitations

- Whether native focus sweeps work depends on whether the USB webcam driver exposes `CAP_PROP_FOCUS` through OpenCV
- Some webcams only report autofocus status and cannot step focus manually in a reliable way
- If the camera's focus range cannot be determined automatically, you may need to set `FOCUS_STACK_FOCUS_MIN` and `FOCUS_STACK_FOCUS_MAX` yourself
- Keep the subject and camera as steady as possible while shooting
- On Android, quality still depends on how steady the subject is during capture. The algorithm can compensate for translation, scaling, breathing and local residuals, but cannot restore content that moved or was covered during capture

# Focus Stack Studio

這是一個用 Python + HTML 做的 Focus Stacking 原型，目前已經改成：

- Python 桌面原生相機控制 USB webcam
- HTML 介面透過 Flask 顯示大畫面預覽
- Python 後端用 OpenCV 做焦點堆疊
- 完成後直接顯示成品並可儲存 JPEG
- 相機層已抽象化，為未來 Android bridge 保留相同介面契約

## 安裝

```powershell
python -m pip install -r requirements.txt
```

## 啟動

```powershell
python app.py
```

執行後會自動開啟瀏覽器並進入 [http://127.0.0.1:8000](http://127.0.0.1:8000)。

## 使用方式

1. 連接 USB webcam。
2. 執行 `python app.py`。
3. 網頁會顯示由 Python 後端提供的即時預覽。
4. 控制面板會先列出目前偵測到的鏡頭，讓使用者挑選。
5. 使用 `拍照張數 / Frame Count` 滑桿調整要拍幾張，目前範圍是 `1-80`。
6. 在 `合成模式 / Stacking Mode` 選擇 `模式 A / Balanced Blend` 或 `模式 B / Sharp Cut Fill`。
7. 使用雙端 `焦距範圍 / Focus Range` bar 設定起始焦點與結束焦點。
8. 若這顆 webcam 支援 OpenCV 手動焦距控制，按 `拍照並自動合成 / Capture & Stack` 後會自動掃描焦距並合成。
9. 結果顯示後，可按 `儲存完成圖 / Save Result` 或 `放棄這張照片 / Discard Result`。

## 目前合成演算法詳解

桌面版、上傳圖片與 Android App 共用同一個 Python stacker，實作在 [focus_stacking.py](/C:/Users/USER/Focus%20Stacking/focus_stacking.py)。Android 只把全解析度精修改成逐張、重疊分塊的串流資料流，清晰區、呼吸效應補償與融合規則仍來自同一份核心。現在 UI 內有兩種模式：

- 模式 A：平衡融合。這是目前的預設模式，會優先壓鬼影、陰影邊、背景髒訊和黑點。
- 模式 B：清晰優先。只抓每張圖真正最清楚的區域來覆蓋，未被選中的地方直接保留單一底圖，不走完整多頻帶融合。

下面先說 A / B 共同會做的前處理，再分別解釋兩條合成路徑。

### 共用前處理

1. 工作尺寸決策
   - 所有輸入影像會先統一到選出的 reference frame 尺寸，而不是固定以第一張為準。
   - 預設 `reference_strategy = AUTO`：
     - `<= 3` 張時，直接選整體細節量最高的那張當 reference
     - 張數更多時，優先在序列中段附近挑最清楚的那張，避免 reference 掉到焦程兩端
   - 若原圖太大，會先依 `max_output_edge` 縮小。
   - 張數越多時，工作尺寸還會再自動下修，避免高張數時記憶體和金字塔成本失控：
     - `21+` 張：最長邊最多 `1152`
     - `32+` 張：最長邊最多 `1080`
     - `48+` 張：最長邊最多 `1024`

2. 全域對齊
   - Android manifest v3 會先依逐幀 physical camera、crop、intrinsics 與 distortion，把每張影像 undistort 到同一個虛擬相機畫布，並同步產生 validity mask。
   - 灰階圖會先縮到 `max_alignment_edge` 以內，並建立 alignment mask，只保留共享細節且排除過暗 / 過亮區域。
   - 預設 alignment model 是 `AFFINE`，不是固定 `MOTION_EUCLIDEAN`。若呼叫端指定 `HOMOGRAPHY`，失敗時會依序退回 `AFFINE -> EUCLIDEAN -> TRANSLATION`；若預設 `AFFINE` 失敗，則會退到 `EUCLIDEAN -> TRANSLATION`。
   - 對有鏡頭 metadata 的輸入，先用焦段比建立 scale seed，再做 SIFT/AKAZE feature matching + RANSAC，最後交給 ECC refine；沒有 metadata 時仍保留 breathing-aware scale/translation seed。
   - warp 套用後，還會以 masked residual 檢查是否真的比原圖更貼近 reference；如果沒有明顯改善，就不強行套用全域 warp。
   - v3 路徑的 warp 邊界使用常數填充，validity mask 會一路乘進 local flow、focus score 與 blend weight；輸出裁成所有幀共同有效矩形，不讓反射邊界參與合成。舊版一般上傳仍保留相容的反射邊界行為。

3. 局部對齊補償
   - 在全域對齊之後，還會再做一層保守的局部殘差補償。
   - 這一層不是 dense optical flow，而是把畫面切成重疊 patch，用 `phaseCorrelate()` 估局部位移，再把多個 patch 的結果累積成 support-guided flow。
   - 流程是 coarse-to-fine，會依允許的 `local_alignment_max_shift` 和影像尺寸，自動走 `0.25x / 0.35x / 0.6x / 1.0x` 裡的部分尺度；每一層都會先用上一層 flow 預 warp 再細修。
   - 只有在 support coverage 足夠、而且局部 warp 後的 masked residual 確實下降時，才會用 `local_alignment_strength` 控制混回原圖，避免低紋理區被過度扭曲。

4. 清晰度評分圖
   - 每張圖先轉灰階，做輕微 Gaussian blur 後，再計算高頻能量。
   - 評分不是只看單一 Laplacian，而是：
     - `72%` Laplacian energy
     - `28%` Sobel gradient magnitude
   - 再對清晰度圖做一次平滑，減少單點雜訊造成的 winner 跳動。

5. 高張數穩定策略
   - 現在系統不會再把 `20+` 張全部一律切成分段，而是先估算直接堆疊的大致 working set。
   - 只有符合其中之一，才會啟用 segmented pipeline：
     - 張數非常高，目前門檻是 `60+`
     - 估算合成工作集超過約 `700 MB`
     - 或直推流程真的丟出 `MemoryError`
   - 分段流程會把焦距序列切成重疊 chunk，各段先合成，再把中繼結果做第二階段合併。這一層是保底穩定機制，不是預設主路徑。

### 三階段高畫質管線（模式 A）

1. RAW/DNG、自適應補拍與全解析度 Top-K
   - Android 使用 CameraX 1.5 查詢目前實體鏡頭是否支援 `OUTPUT_FORMAT_RAW_JPEG`。支援時每個焦點同步輸出原生 JPEG 與 DNG；`stack-and-raw` 會把 DNG 一起保存。手機內建 OpenCV 無法保證解碼每一款廠商 DNG，因此目前合成採用同次曝光的原生 JPEG，DNG 保留給後續 RAW 工作流，不會把不可靠的 Bayer 解碼混進成品。
   - 全解析度來源直接保留 CameraX 原生 JPEG，不再經過 `JPEG -> Bitmap -> JPEG` 二次壓縮。
   - 首輪拍攝後會用共用 focus measure 檢查相鄰焦平面的覆蓋重疊；若存在清晰度缺口，會在兩個 diopter 中點最多補拍 4 張。
   - 工作解析度只負責估計候選。全解析度串流階段會保留每個像素排名前三的來源；高信心區由 Top-1 單幀接管，只有高不確定區允許 Top-K 重新競爭，因此不靠多幀平均製造假銳利。

2. 3D Focus Volume 與邊緣感知深度圖
   - 每張清晰度圖會沿實際 `LENS_FOCUS_DISTANCE` 排成三維 focus volume，先做焦軸鄰域穩定，再以拋物線峰值插值估計連續深度。
   - 不確定度同時使用第一名/第二名 margin、峰值曲率與訊號強度；高信心 winner 不被平滑覆寫。
   - 低信心深度才送進 guided filter，guide 使用 reference 影像，因此深度能在同材質區連續，但不會跨越清楚的物體邊緣。這一層主要用來消除零碎 winner 與小模糊塊。

3. 焦距標定、Depth-aware Mesh Warp 與 PSF 反卷積
   - 每輪拍攝會把各幀估到的縮放、X/Y 中心飄移與 radial breathing 係數對實際 diopter 做二次曲線標定；偏離焦距趨勢的 outlier 會被拉回，但仍保留觀測到的旋轉與剪切。
   - 標定完成後會由原始的 lens-normalized frames 重新生成 aligned frames、validity、focus maps 與 selection masks；工作解析度和全解析度都套用同一組 global/radial/local 幾何參數。
   - 局部 flow 會先轉成平滑 mesh，再以該幀焦距和連續深度的一致性控制套用範圍，避免把前景的位移補償硬套到背景。
   - 合成後只對亮度做 2 次保守的 Richardson-Lucy PSF 反卷積。PSF 強度依深度梯度改變，高不確定區降低反卷積權重，色度不動，以減少彩色光暈與噪點放大。

Android 與桌面仍由同一份 [focus_stacking.py](/C:/Users/USER/Focus%20Stacking/focus_stacking.py) 執行以上核心。Android 只把全解析度階段改成 memmap + halo tile 串流，沒有另一套降級算法。

## 模式 A / Balanced Blend

模式 A 的設計目標是：在保留細節的同時，盡量壓低鬼影、陰影邊、背景髒訊與黑點。它是目前功能最完整、保守度最高的路徑。

1. 穩定化決策圖
   - 先求出每個像素目前的第一名與第二名清晰度。
   - 如果第一名只比第二名好一點點，不會直接相信 raw winner，而是回退到鄰域平滑後的 `stable_best_map`。
   - 這一步的目的，是讓焦面跨過物體邊界時，不要一個像素一個像素亂切。

2. 邊緣保守權重遮罩
   - 對每張圖的 winner mask 先做 morphology close，把破碎孔洞補起來。
   - 同時生成三種版本的遮罩：
     - `core_mask`：經過 erosion 的核心區，只保留最可信的內層
     - `soft_mask`：原始 winner mask 的柔化版本
     - `expanded_soft_mask`：擴張後再柔化的外層過渡帶
   - 這三層不是直接相加，而是會被 `dominance` 和 `wide_dominance` 控制。也就是說，該張圖就算鄰近這個像素，只要它在清晰度上其實沒有真正贏過第二名，spillover 權重就會被壓下去。
   - 另外現在還會再用 `ambiguity` 與 label boundary 建出 `soft_conflict`，在模糊邊界或第一名/第二名差距太小的地方，額外抑制外圈融合帶。

3. 多頻帶融合
   - 模式 A 不是單層加權平均，而是做 Laplacian pyramid blending。
   - 每張影像建立 Laplacian pyramid，每張權重建立 Gaussian pyramid。
   - 每一層先累加，再正規化，最後重建。現在的實作改成逐張累加，不再把所有金字塔整批留在記憶體裡，高張數比較穩。
   - 模式 A 的主體細節大多是在這一步被保留下來。

4. 低細節背景修復
   - 若某些背景在全部照片裡都沒有真正清楚，直接混合多張高頻殘差通常只會變髒。
   - 這時會建立一張對齊後的 `temporal median fallback`，再用 `repair_mask` 把這些低細節區往保守版本拉回去。
   - `repair_mask` 會同時看：
     - `top_focus`
     - winner margin
     - 合成圖與 fallback 之間的亮度差
   - 所以它不是全圖一刀切，而是只修「所有張都糊，又因重複疊圖變髒」的區域。

5. 高衝突邊界修復
   - 這是目前壓鬼影最重要的一層。
   - 系統會額外計算：
     - 各張影像相對於平均圖的像素分歧度 `disagreement`
     - 焦點競爭的模糊程度 `ambiguity`
     - 焦面 label 的邊界位置 `boundary`
   - 若某區域同時滿足「在邊界附近」、「多張圖彼此差很大」、「第一名沒有明顯勝出」，就會生成 `edge_conflict_mask`。
   - 接著再把它轉成更果斷的 `hard_conflict_transition_mask`，把這些地方往單一 winner label composite 拉回去，避免兩張邊緣繼續混出像散光的雙影。

6. 最後銳化
   - 最後只做一次輕量 unsharp mask。
   - `repair_mask` 和 conflict repair 區都會被保護，避免剛壓掉的黑點或邊界雙影又被銳化放大。

## 模式 B / Sharp Cut Fill

模式 B 的設計目標是：讓真正清楚的區域更果斷地保留細節，未清晰區則盡量維持單一底圖，不讓背景被過度重複混合。整體會比模式 A 更銳，但容錯率也比較仰賴正確的 winner 判定。

1. Winner-first 決策圖
   - 先從 `argmax(focus_maps)` 拿到 raw best map。
   - 但模式 B 不是完全相信 raw map。對高張數或低信心區域，還是會建立較穩的 `stable_best_map`。
   - 目前的邏輯是：
     - 高信心區保留 raw winner
     - 低信心區才回退到穩定版 label map
   - 這樣做的目的是同時兼顧：
     - 細節不要被過度平滑
     - 高張數時也不要出現滿地碎片 winner

2. 高信心選區建立
   - 模式 B 會先建立一個 `reliable` 條件，只讓真正夠清楚的 winner 進入選區。
   - 這裡會同時看：
     - `top_focus` 有沒有高過動態 `focus_floor`
     - winner margin 有沒有超過 `hard_margin`
   - 對高張數時，`focus_floor` 和 `hard_margin` 會再拉高一點，避免 30、40、50 張時每一張都只分到一堆細小碎片。

3. 碎片清理與交界軟化
   - 對可靠 winner mask 會先做 morphology open/close。
   - 接著還會做 connected components 清理，把太小的獨立碎片去掉。
   - 然後一樣建立：
     - `core_mask`
     - `soft_mask`
     - `expanded_soft_mask`
   - 但是模式 B 的融合帶比 A 小，而且對 `ambiguity` 與 boundary 更敏感，因為它本來就偏向「只保留最清楚的來源」。
   - 實務上可以把它理解成：模式 B 允許邊界有一點 overlap，但 overlap 只會存在於相鄰 winner 都真的夠清楚的地方。

4. 單一底圖 fallback 選擇
   - 模式 B 不會像模式 A 那樣對整張圖做完整多頻帶混合。
   - 它會先看哪些區域沒有被選中，形成 `uncovered_mask`。
   - 若 uncovered 區很少，就直接選全域平均清晰度最高的那張。
   - 若 uncovered 區明顯存在，就改選「在 uncovered 區域內，外觀最接近 temporal median」的那張當底圖。
   - 這能降低高張數時因為選錯底圖，造成整片背景偏色、亮度怪、或被某張極端模糊圖拖走的風險。

5. 正規化加權合成
   - 模式 B 最終仍然會做加權，但不是完整多頻帶融合。
   - 流程是：
     - 先把 fallback image 乘上 fallback weight
     - 再逐張把 selection mask 對應的清晰區加上去
     - 最後除以 total weight
   - 這樣做比早期的「一張一張直接蓋上去」更穩，也比較不容易在交界處留下硬切痕跡。

6. 高衝突邊界修復
   - 模式 B 也會吃同一套 `edge_conflict_mask`。
   - 但它不是回退到模式 A 式的全融合，而是建立一張 `winner_composite`：
     - 已選清晰區保留 winner
     - 未選區保留 fallback
   - 再只在高衝突邊界把結果往這張 `winner_composite` 拉回去。
   - 高張數時這個 hard repair 的力道還會略微下降，避免把很多本來就細小但正確的 detail edge 一起抹掉。

7. 最後銳化
   - 模式 B 也會做輕量 unsharp mask。
   - 但 fallback 區和 conflict repair 區會被保護，所以它的銳化實際上主要集中在最終被選中的清晰區。

## A / B 兩種模式的差異總結

- 模式 A 比較像「邊緣保守的多頻帶融合」。
- 模式 B 比較像「winner-first 的清晰區選取，再用單一底圖補空洞」。
- 模式 A 更適合：
  - 背景本來就很亂、很容易出現髒訊或黑點
  - 主體邊界比較複雜
  - 想優先壓鬼影與雙輪廓
- 模式 B 更適合：
  - 你想要最清楚區域更銳利
  - 不希望所有模糊區都被反覆混合
  - 願意接受未清晰區維持單張底圖的保守模糊感

## 自動調參規則

模式選擇只決定融合策略；A / B 兩種模式都會依照拍照張數自動切換參數。核心原則是：

- 張數少時：焦面跨度大，winner 比較容易切錯，所以 margin 更高、decision kernel 更大、局部對齊更強。
- 中張數時：保留細節與穩定度取平衡。
- 高張數時：降低金字塔層數與工作尺寸，優先把成功率與穩定度守住。

以目前 `StackingConfig()` 的預設值為基準，實際自動切換表如下。如果外部另外把某些欄位調得更高，部分參數會保留較高值，不一定完全被下面這張表覆寫。

- `<= 3` 張
  - `focus_confidence_margin = 0.34`
  - `mask_blur_sigma = 2.6`
  - `decision_kernel_size = 15`
  - `blend_pyramid_levels = 5`
  - `edge_guard_core_kernel_size = 11`
  - `edge_guard_confidence_power = 2.2`
  - `local_alignment_strength = 0.96`
  - `local_alignment_max_shift = 8.4 px`
- `4-5` 張
  - `focus_confidence_margin = 0.28`
  - `mask_blur_sigma = 2.4`
  - `decision_kernel_size = 13`
  - `blend_pyramid_levels = 5`
  - `edge_guard_core_kernel_size = 9`
  - `edge_guard_confidence_power = 2.0`
  - `local_alignment_strength = 0.88`
  - `local_alignment_max_shift = 7.0 px`
- `6-8` 張
  - `focus_confidence_margin = 0.22`
  - `mask_blur_sigma = 2.4`
  - `decision_kernel_size = 11`
  - `blend_pyramid_levels = 4`
  - `edge_guard_core_kernel_size = 7`
  - `edge_guard_confidence_power = 1.8`
  - `local_alignment_strength = 0.76`
  - `local_alignment_max_shift = 5.4 px`
- `9-16` 張
  - `focus_confidence_margin = 0.16`
  - `mask_blur_sigma = 2.4`
  - `decision_kernel_size = 9`
  - `blend_pyramid_levels = 4`
  - `edge_guard_core_kernel_size = 7`
  - `edge_guard_confidence_power = 1.6`
  - `local_alignment_strength = 0.60`
  - `local_alignment_max_shift = 4.0 px`
- `17-24` 張
  - `focus_confidence_margin = 0.18`
  - `mask_blur_sigma = 2.28`
  - `decision_kernel_size = 9`
  - `blend_pyramid_levels = 3`
  - `edge_guard_core_kernel_size = 7`
  - `edge_guard_confidence_power = 1.45`
  - `local_alignment_strength = 0.52`
  - `local_alignment_max_shift = 3.0 px`
- `25-32` 張
  - `focus_confidence_margin = 0.17`
  - `mask_blur_sigma = 2.3`
  - `decision_kernel_size = 9`
  - `blend_pyramid_levels = 3`
  - `edge_guard_core_kernel_size = 7`
  - `edge_guard_confidence_power = 1.42`
  - `local_alignment_strength = 0.48`
  - `local_alignment_max_shift = 2.8 px`
- `>= 33` 張
  - `focus_confidence_margin = 0.15`
  - `mask_blur_sigma = 2.2`
  - `decision_kernel_size = 7`
  - `blend_pyramid_levels = 3`
  - `edge_guard_core_kernel_size = 5`
  - `edge_guard_confidence_power = 1.3`
  - `local_alignment_strength = 0.42`
  - `local_alignment_max_shift = 2.2 px`

可以把 `focus_confidence_margin` 理解成「第一名要比第二名清楚多少，才允許直接勝出」。這個值越高，演算法越保守，越不容易切到邊緣鬼影，但也可能稍微犧牲一些交界細節。

`edge_guard_core_kernel_size`、`edge_guard_confidence_power`、`mask_blur_sigma` 主要是在控制遮罩交界的保守程度與過渡寬度。

`local_alignment_strength` 和 `local_alignment_max_shift` 則是在控制局部殘差對齊的力道。張數少時這兩個值會更高，因為每張焦距差大，邊界位移感也更明顯；張數多時則會收斂，避免局部扭曲。

## 目前架構

- [focus_stacking.py](/C:/Users/USER/Focus%20Stacking/focus_stacking.py)
  共用的 stacking 核心
- [camera_adapters/desktop.py](/C:/Users/USER/Focus%20Stacking/camera_adapters/desktop.py)
  桌面原生 USB webcam 相機控制
- [camera_adapters/android.py](/C:/Users/USER/Focus%20Stacking/camera_adapters/android.py)
  Android 相機 backend 骨架
- [web/camera-provider.js](/C:/Users/USER/Focus%20Stacking/web/camera-provider.js)
  前端的 platform provider 抽象層
- [platforms/android/BRIDGE_CONTRACT.md](/C:/Users/USER/Focus%20Stacking/platforms/android/BRIDGE_CONTRACT.md)
  Android 相機列表、鏡頭切換與 bridge 資料契約

## USB webcam 焦距設定

不同 webcam 對 OpenCV 的 `CAP_PROP_FOCUS` 支援程度差很多。若焦距範圍無法自動判定，可以用環境變數指定：

```powershell
$env:FOCUS_STACK_FOCUS_MIN="0"
$env:FOCUS_STACK_FOCUS_MAX="255"
python app.py
```

其他可用設定：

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

Android App 已經可以直接拍攝並在手機本機完成全解析度堆疊：

- HTML/JS 端已能切換 provider
- Android `platforms/android-app` 使用 WebView + CameraX/Camera2
- `window.FocusStackAndroid` bridge 已接上錯誤封裝與鏡頭列表/切換/狀態回傳
- Android `captureStack()` 已接上手動焦距步進、多張拍攝與共用 Python 核心，不再使用另一套簡化 stacker
- Android 鏡頭若透過公開 Camera2 能力回報支援防手震，會預設優先開啟 OIS，否則退到 preview / electronic stabilization
- Android 鏡頭列表現在會附帶焦段、最近對焦距離與「長焦微距候選」標示，方便在 Xperia 1 VI 這類機型挑到對的鏡頭
- Android 端以 schema v3 manifest 傳遞每幀工作圖、原生 JPEG、DNG、physical camera ID、焦段、實際 diopter、crop、intrinsics、distortion、pose、曝光、ISO、AWB 與 sensor timestamp，不再依賴容易錯位的平行路徑陣列
- focus sweep 開始前會固定 physical camera、zoom/crop、AE/AWB；每張只在 `LENS_STATE_STATIONARY` 且實測 focus distance 到位後拍攝，偵測到鏡頭或 crop/焦段切換會立即中止該組
- 支援的鏡頭會同步拍攝 DNG + 原生 JPEG；不支援 RAW 的鏡頭會安全退回原生 JPEG，不影響疊圖
- 手機先以工作解析度執行 Focus Volume、焦距標定、ECC affine、縮放 / 飄移與局部 flow，再逐張讀取原始照片做全解析度 Top-K 接管
- 全解析度階段以帶 halo 的 tile 處理，遮罩與座標都使用全圖座標，因此不會在 tile 邊界重新判斷或產生硬接縫
- 合成暫存使用磁碟映射，避免把整批 12MP 原圖與多組 float 陣列同時留在記憶體
- 進度會依讀圖、對齊、清晰區、原圖合成、接管、增強與 JPEG 輸出持續更新

Android 專案說明可看 [platforms/android-app/README.md](/C:/Users/USER/Focus%20Stacking/platforms/android-app/README.md)。

## 限制

- 是否能原生掃焦，取決於 USB webcam 驅動是否透過 OpenCV 暴露 `CAP_PROP_FOCUS`
- 有些 webcam 只能提供自動對焦狀態，不能穩定進行手動焦距步進
- 若相機無法自動判定焦距範圍，可能需要手動設定 `FOCUS_STACK_FOCUS_MIN` 與 `FOCUS_STACK_FOCUS_MAX`
- 拍攝時請盡量保持主體與相機穩定
- Android 的結果品質仍取決於拍攝期間的主體穩定度；演算法可補償平移、縮放、呼吸效應與局部殘差，但無法還原拍攝期間已移動或被遮擋的內容

# Android App

這個資料夾是 Focus Stack Studio 的 Android App：

- `WebView` 載入共用的 [web/index.html](/C:/Users/USER/Focus%20Stacking/web/index.html)
- 相機層走 Android `CameraX/Camera2`
- 透過 `window.FocusStackAndroid` bridge 把鏡頭列表、鏡頭切換、預覽與拍攝命令送給前端

## 目前已完成

- Android Studio 專案骨架
- `WebViewAssetLoader` 載入本機 HTML/CSS/JS
- `FocusStackBridge` 錯誤封裝與資料回傳
- Android 鏡頭列舉、切換、焦距能力偵測
- 若鏡頭回報支援防手震，預設會先套用光學防手震，否則再嘗試 preview / electronic stabilization
- 鏡頭列表會顯示焦段、最近對焦距離，並盡量標出「長焦微距候選」鏡頭
- 預覽畫面以 Base64 JPEG 輪詢回傳給共用前端
- `captureStack()` 已接上原生手動焦距步進與多張拍攝
- Android 端直接封裝共用的 `focus_stacking.py`，不是另一套簡化算法
- CameraX 1.5 會逐鏡頭查詢 RAW+JPEG 能力；支援時同步輸出 DNG 與原生 JPEG，並移除全解析度 JPEG 二次壓縮
- 首輪拍攝後會分析焦面覆蓋缺口，必要時在相鄰 diopter 中點自適應補拍，最多 4 張
- Kotlin 以 schema v3 manifest 傳遞每幀原生 JPEG、DNG、工作圖、physical camera ID、焦段、實測焦距、crop、intrinsics、distortion、pose、曝光、ISO、AWB 與 sensor timestamp
- 每次 sweep 固定 physical camera、zoom/crop、AE/AWB 與 distortion correction mode；只有鏡頭回報 stationary 且實測焦距到位才拍，任何實體鏡頭、焦段、crop 或 zoom 變動都會中止該組
- Python 先將每顆鏡頭正規化至共同虛擬相機畫布，並讓 validity mask 貫穿 feature/RANSAC/ECC、local flow、focus score 與 blend；輸出只保留共同有效視野
- 工作解析度階段包含 3D Focus Volume、邊緣感知連續深度、Top-K、焦距 breathing 標定、ECC affine 與局部 flow
- 原始解析度階段逐張讀取照片，以重疊 tile 套用 depth-aware mesh warp、高信心單幀接管、低信心 Top-K 重選與無接縫融合
- 輸出前以深度與不確定度控制兩次亮度 PSF 反卷積，再做保守的局部細節增強
- 合成進度會回報讀圖、對齊、mask、原圖接管、增強與輸出階段
- 磁碟映射暫存與逐張原圖解碼可避免整批 12MP 影像同時造成 OOM
- 基本 launcher icon 資源

## 驗證重點

1. 使用 12MP、14 張以上的實拍序列確認完整進度能走到 100%
2. 確認輸出尺寸與第一張原圖一致
3. 放大檢查清晰區邊界、物體輪廓與 tile 邊界，確認沒有雙邊、硬接縫或局部霧化
4. 在 `stack-and-raw` 模式確認支援 RAW 的鏡頭同時保存 `.jpg` 與 `.dng`；不支援時應明確退回 JPEG

## 鏡頭與幾何測試矩陣

- 實體鏡頭：超廣角、主鏡、長焦、微距候選
- 視角：`0.5x`、`1x`、`3x`
- 幾何：桶狀/枕狀徑向畸變、不同長寬比拒絕、共同有效視野裁切
- 狀態：lens stationary、AE/AWB lock、physical camera switch、crop/zoom/focal change abort
- 對齊：focal seed、feature + RANSAC、ECC refine、隨 diopter 變化的 scale/center/radial model、工作/全解析度 transform 一致性

自動化覆蓋在 `tests/test_lens_aware_pipeline.py`；Android 編譯用 `gradlew.bat :app:compileDebugKotlin` 驗證 Camera2/CameraX 介面。

## 開啟方式

1. 使用 Android Studio 開啟 [platforms/android-app](/C:/Users/USER/Focus%20Stacking/platforms/android-app)
2. 等 Gradle sync 完成
3. 在實機或模擬器上執行

## 注意

- 若鏡頭的 `LENS_INFO_MINIMUM_FOCUS_DISTANCE <= 0`，代表該鏡頭不支援手動焦距掃描
- DNG 目前作為同次曝光的原始檔保存；手機內建 OpenCV 無法保證解碼所有廠商 DNG，所以疊圖使用原生 JPEG，避免不可靠的 Bayer 解碼降低成品質量
- Sony Xperia 1 VI 官方把「長焦微距」放在原廠相機的「更多 > 長焦微距」模式裡；在我們 app 裡，若 Sony 有把對應鏡頭公開成標準 `cameraId`，選單會出現帶有「長焦微距候選」與近拍距離的鏡頭標籤，直接切過去即可
- 若 Sony 只把它做成原廠相機專屬模式、沒有曝光成公開 Camera2 capability，我們就不能像切一般鏡頭那樣直接呼叫該模式，只能挑公開可見的長焦鏡頭做近拍控制
- 共用算法可補償平移、縮放、呼吸效應與局部殘差，但拍攝期間仍應盡量保持相機和主體穩定

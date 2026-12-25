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
- 合成使用 [rust/](../../rust/README.md) 的核心，和 Rust 桌面版相同；`FocusStackCore.kt` 是唯一的呼叫入口
- CameraX 1.5 會逐鏡頭查詢 RAW+JPEG 能力；支援時同步輸出 DNG 與原生 JPEG，並移除全解析度 JPEG 二次壓縮
- 首輪拍攝後會分析焦面覆蓋缺口，必要時在相鄰 diopter 中點自適應補拍，最多 4 張；存檔時依焦距重新編號，搬到電腦可直接合成
- 每次 sweep 固定 physical camera、zoom/crop、AE/AWB 與 distortion correction mode；只有鏡頭回報 stationary 且實測焦距到位才拍，任何實體鏡頭、焦段、crop 或 zoom 變動都會中止該組
- 合成進度會回報對齊、對焦分布、融合與輸出
- 逐張讀取原圖，1200 萬像素約需 1.5 GB 記憶體；可用記憶體不足時會縮小影像，並寫進診斷紀錄
- 記憶體更充裕時（1200 萬像素約 2.5 GB）會另外補回輪廓旁的細節，合成時間較長；不足時略過，並寫進診斷紀錄
- 基本 launcher icon 資源

## 驗證重點

1. 使用 12MP、14 張以上的實拍序列確認完整進度能走到 100%
2. 確認輸出尺寸與第一張原圖一致
3. 放大檢查清晰區邊界、物體輪廓與 tile 邊界，確認沒有雙邊、硬接縫或局部霧化
4. 在 `stack-and-raw` 模式確認支援 RAW 的鏡頭同時保存 `.jpg` 與 `.dng`；不支援時應明確退回 JPEG
5. 「合成來源」選 DNG 時確認合成完成、色彩與 JPEG 版相近，並記錄所需時間與記憶體

## 鏡頭與幾何測試矩陣

- 實體鏡頭：超廣角、主鏡、長焦、微距候選
- 視角：`0.5x`、`1x`、`3x`
- 幾何：桶狀/枕狀徑向畸變、不同長寬比拒絕、共同有效視野裁切
- 狀態：lens stationary、AE/AWB lock、physical camera switch、crop/zoom/focal change abort
- 對齊：對焦呼吸、變形中心偏移、傾斜與前後景視差，由 `rust/src/stack/lens.rs` 估計

合成核心的測試在 `rust/`（`cargo test --workspace`）；Android 編譯用 `gradlew.bat :app:compileDebugKotlin` 驗證 Camera2/CameraX 介面。

## 開啟方式

1. 使用 Android Studio 開啟 [platforms/android-app](/C:/Users/USER/Focus%20Stacking/platforms/android-app)
2. 等 Gradle sync 完成
3. 在實機或模擬器上執行

## 注意

- 若鏡頭的 `LENS_INFO_MINIMUM_FOCUS_DISTANCE <= 0`，代表該鏡頭不支援手動焦距掃描
- 預設用原生 JPEG 合成，速度較快。支援 RAW 的鏡頭可在「合成來源」改選 DNG，由手機直接顯影並合成；較慢，任何一張 DNG 缺少或無法讀取時會自動改用 JPEG
- 同時保存的 DNG 也可以在 Rust 桌面版匯入，得到 16-bit 成品
- 拍攝與合成期間螢幕保持開啟
- Sony Xperia 1 VI 官方把「長焦微距」放在原廠相機的「更多 > 長焦微距」模式裡；在我們 app 裡，若 Sony 有把對應鏡頭公開成標準 `cameraId`，選單會出現帶有「長焦微距候選」與近拍距離的鏡頭標籤，直接切過去即可
- 若 Sony 只把它做成原廠相機專屬模式、沒有曝光成公開 Camera2 capability，我們就不能像切一般鏡頭那樣直接呼叫該模式，只能挑公開可見的長焦鏡頭做近拍控制
- 共用算法可補償平移、縮放、呼吸效應與局部殘差，但拍攝期間仍應盡量保持相機和主體穩定

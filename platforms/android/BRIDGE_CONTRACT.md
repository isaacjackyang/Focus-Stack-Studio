# Android Bridge Contract

這份契約定義未來 Android WebView 原生 bridge 與目前 HTML 介面之間的資料交換方式。  
The contract below defines how the future Android native bridge will talk to the current HTML interface.

## JavaScript 端預期物件

WebView 注入一個全域物件：

```javascript
window.FocusStackAndroid
```

## 必要方法

除了原始資料本體之外，bridge 也可以回傳帶有錯誤包裝的 envelope：

```json
{
  "ok": true,
  "data": {}
}
```

或：

```json
{
  "ok": false,
  "error": "Camera permission is required."
}
```

目前共用前端已經支援這兩種格式。  
The shared frontend now supports both the raw payload form and the wrapped result envelope shown above.

### `listCameras()`

回傳相機列表，格式如下：

```json
[
  {
    "cameraIndex": 0,
    "labelZh": "後鏡頭 0 | 長焦微距候選 | 15.6 mm | 近拍 4.0 cm",
    "labelEn": "Rear Camera 0 | Tele-macro candidate | 15.6 mm | Close 4.0 cm",
    "manualFocusSupported": true,
    "autofocusSupported": true,
    "focalLengthMm": 15.6,
    "closestFocusDistanceCm": 4.0,
    "teleMacroCandidate": true,
    "stabilizationSupported": true,
    "stabilizationMode": "optical",
    "selected": true
  },
  {
    "cameraIndex": 1,
    "labelZh": "後鏡頭 1 | 超廣角 | 2.2 mm",
    "labelEn": "Rear Camera 1 | Ultra-wide | 2.2 mm",
    "selected": false
  }
]
```

### `selectCamera(cameraIndex)`

輸入一個鏡頭索引或鏡頭 ID，並回傳與 `getCameraStatus()` 相同格式的狀態資料。

### `getCameraStatus()`

回傳 JSON 字串或可直接序列化的物件，格式如下：

```json
{
  "backend": "android-bridge",
  "platformTarget": "android",
  "ready": true,
  "previewKind": "bridge",
  "previewUrl": null,
  "cameraIndex": 0,
  "messageZh": "Android 原生相機已就緒。",
  "messageEn": "Android native camera is ready.",
  "focus": {
    "manualFocusSupported": true,
    "autofocusSupported": true,
    "currentFocus": 0.4,
    "focusMin": 0.0,
    "focusMax": 1.0,
    "closestFocusDistanceCm": 4.0,
    "focalLengthMm": 15.6,
    "teleMacroCandidate": true,
    "stabilizationSupported": true,
    "stabilizationMode": "optical",
    "stabilizationFallback": false,
    "sweepStrategy": "manual",
    "messageZh": "可進行 Android 原生焦距掃描。已預設開啟光學防手震。這顆鏡頭符合長焦微距條件，可把焦距 bar 往近端拉，當成 Xperia 長焦微距候選鏡頭使用。",
    "messageEn": "Android native focus sweep is available. Optical stabilization is enabled by default. This lens matches a tele-macro profile, so you can pull the focus bar toward the near end and use it as a tele-macro candidate."
  }
}
```

### `getPreviewFrame()`

回傳一張 JPEG 的 Base64 字串，可帶或不帶 `data:image/jpeg;base64,` 前綴。

### `captureStack(payloadJson)`

輸入：

```json
{
  "captureCount": 9,
  "startFocusRatio": 0.15,
  "endFocusRatio": 0.85,
  "stackSource": "jpeg"
}
```

- `stackSource`（可省略）：`"jpeg"` 或 `"dng"`，預設 `"jpeg"`。只有鏡頭能力中的 `dngStack` 為 `true` 時才可選 `"dng"`；DNG 無法使用時原生層會退回 JPEG。

輸出：

- 可直接回傳完成圖 JPEG 的 Base64 字串
- 或回傳 envelope 形式：

```json
{
  "ok": true,
  "data": {
    "imageBase64": "<base64 jpeg>",
    "processingMs": 240
  }
}
```

- 由 Android 原生層負責完成焦距掃描與拍照
- 合成由 Rust 核心完成（`rust/android`），前端契約不變

## 實作建議

- 原生相機使用 Camera2 或 CameraX + Camera2 interop
- 手動焦距控制應使用 `LENS_FOCUS_DISTANCE`
- 若鏡頭透過 Camera2 回報支援防手震，可在預設 request options 先啟用 OIS，沒有 OIS 再依序退到 preview / video stabilization
- Android 應提供鏡頭列表與目前選定鏡頭，對應網頁版的鏡頭選單
- `listCameras()` 可額外帶出焦段、最近對焦距離與長焦微距候選標記，幫前端辨識像 Xperia 1 VI 這類機型的長焦近拍鏡頭
- Android 應接受拍照張數與起始/結束焦點比例，對應目前網頁版的雙端 bar
- 焦點堆疊核心可沿用本專案的 [focus_stacking.py](/C:/Users/USER/Focus%20Stacking/focus_stacking.py)
- 若 Android 包裝時仍採 WebView，HTML/JS 可直接沿用現在的 [web/app.js](/C:/Users/USER/Focus%20Stacking/web/app.js) 與 [web/camera-provider.js](/C:/Users/USER/Focus%20Stacking/web/camera-provider.js)

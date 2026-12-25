const MIN_FOCUS_GAP = 2;
const RESULT_PREVIEW_MIN_SCALE = 1;
const RESULT_PREVIEW_MAX_SCALE = 6;
const RESULT_PREVIEW_SCALE_STEP = 0.25;
const CAPTURE_COUNTDOWN_SECONDS = 2;
const AUTO_SCOUT_SAMPLE_COUNT = 15;
const AUTO_SCOUT_PREVIEW_MAX_EDGE = 320;
const AUTO_SCOUT_TILE_SIZE = 16;
const AUTO_SCOUT_SETTLE_DELAY_MS = 180;
const AUTO_SCOUT_SIGNIFICANT_TILE_RATIO = 0.02;
const AUTO_SCOUT_MARGIN_RATIO = 0.06;
const AUTO_CAPTURE_COUNT_STEPS = [9, 13, 17, 21, 25, 29, 33, 41, 49, 57, 65, 73, 80];
const ERROR_SOURCE_CAPTURE_FLOW = "capture-flow";
const ERROR_SOURCE_CAMERA_STATUS = "camera-status";

const appShell = document.getElementById("appShell");
const preview = document.getElementById("preview");
const resultImage = document.getElementById("resultImage");
const captureButton = document.getElementById("captureButton");
const autoCaptureButton = document.getElementById("autoCaptureButton");
const saveButton = document.getElementById("saveButton");
const discardButton = document.getElementById("discardButton");
const statusBadge = document.getElementById("statusBadge");
const resultBadge = document.getElementById("resultBadge");
const helperText = document.getElementById("helperText");
const progressCard = document.getElementById("progressCard");
const progressTrack = document.getElementById("progressTrack");
const progressFill = document.getElementById("progressFill");
const progressPercentText = document.getElementById("progressPercentText");
const progressCaption = document.getElementById("progressCaption");
const errorCard = document.getElementById("errorCard");
const errorText = document.getElementById("errorText");
const captureCountSlider = document.getElementById("captureCountSlider");
const captureCountValue = document.getElementById("captureCountValue");
const stackingModeSelect = document.getElementById("stackingModeSelect");
const captureOutputSelect = document.getElementById("captureOutputSelect");
const stackSourceSelect = document.getElementById("stackSourceSelect");
const stabilizationEnabledCheckbox = document.getElementById("stabilizationEnabledCheckbox");
const cameraSelect = document.getElementById("cameraSelect");
const refreshCamerasButton = document.getElementById("refreshCamerasButton");
const focusStartSlider = document.getElementById("focusStartSlider");
const focusEndSlider = document.getElementById("focusEndSlider");
const focusRangeBar = document.getElementById("focusRangeBar");
const focusRangeValue = document.getElementById("focusRangeValue");
const focusStartLabel = document.getElementById("focusStartLabel");
const focusEndLabel = document.getElementById("focusEndLabel");
const resultPreviewModal = document.getElementById("resultPreviewModal");
const resultPreviewViewport = document.getElementById("resultPreviewViewport");
const resultPreviewImage = document.getElementById("resultPreviewImage");
const resultPreviewZoomValue = document.getElementById("resultPreviewZoomValue");
const resultZoomOutButton = document.getElementById("resultZoomOutButton");
const resultZoomResetButton = document.getElementById("resultZoomResetButton");
const resultZoomInButton = document.getElementById("resultZoomInButton");
const closeResultPreviewButton = document.getElementById("closeResultPreviewButton");
const resultPreviewDialog = document.getElementById("resultPreviewDialog");
const languageToggleButton = document.getElementById("languageToggleButton");
const cameraReadinessCard = document.getElementById("cameraReadinessCard");
const readinessTitle = document.getElementById("readinessTitle");
const readinessText = document.getElementById("readinessText");
const platformCapabilityChip = document.getElementById("platformCapabilityChip");
const focusCapabilityChip = document.getElementById("focusCapabilityChip");
const rawOutputRow = document.getElementById("rawOutputRow");
const stackSourceRow = document.getElementById("stackSourceRow");
const stackSourceCapabilityNote = document.getElementById("stackSourceCapabilityNote");
const rawOutputCapabilityNote = document.getElementById("rawOutputCapabilityNote");
const stabilizationRow = document.getElementById("stabilizationRow");
const stabilizationCapabilityNote = document.getElementById("stabilizationCapabilityNote");
const captureSetup = document.getElementById("captureSetup");
const captureToolbar = document.getElementById("captureToolbar");
const customSettingsDetails = document.getElementById("customSettingsDetails");
const resultActions = document.getElementById("resultActions");

let provider = null;
let cameraStatus = null;
let cameraDevices = [];
let currentResultUrl = "";
let currentResultBlob = null;
let isBusy = false;
let hasResult = false;
let sliderScrollLockY = 0;
let sliderInteractionActive = false;
let previewFocusDebounceTimer = 0;
let pendingPreviewFocus = null;
let previewFocusRequestInFlight = false;
let viewportRefreshTimer = 0;
let previewSuspendedForStacking = false;
let resultPreviewResizeObserver = null;
let autoScoutCanvas = null;
let autoScoutContext = null;
let captureInProgress = false;
let resultPreviewReturnFocus = null;
let uiLanguage = readSavedUiLanguage();
const resultPreviewState = {
  open: false,
  scale: RESULT_PREVIEW_MIN_SCALE,
  translateX: 0,
  translateY: 0,
  pointers: new Map(),
  dragPointerId: null,
  dragStartPointerX: 0,
  dragStartPointerY: 0,
  dragStartTranslateX: 0,
  dragStartTranslateY: 0,
  pinchStartDistance: 0,
  pinchStartScale: RESULT_PREVIEW_MIN_SCALE,
};

bootstrap();

async function bootstrap() {
  registerServiceWorker();
  applyUiLanguage({ refreshDynamic: false });
  provider = window.FocusStackProviders.select();

  languageToggleButton.addEventListener("click", handleLanguageToggle);
  captureCountSlider.addEventListener("input", handleCaptureSettingsChange);
  stackingModeSelect.addEventListener("change", handleCaptureSettingsChange);
  captureOutputSelect.addEventListener("change", handleCaptureSettingsChange);
  stackSourceSelect.addEventListener("change", handleCaptureSettingsChange);
  stabilizationEnabledCheckbox.addEventListener("change", handleCaptureSettingsChange);
  focusStartSlider.addEventListener("input", () => handleFocusRangeInput("start"));
  focusEndSlider.addEventListener("input", () => handleFocusRangeInput("end"));
  captureButton.addEventListener("click", handleCapture);
  autoCaptureButton.addEventListener("click", handleAutoCapture);
  saveButton.addEventListener("click", saveResult);
  discardButton.addEventListener("click", discardResult);
  cameraSelect.addEventListener("change", handleCameraSelectionChange);
  refreshCamerasButton.addEventListener("click", handleCameraRefreshClick);

  installResultPreviewInteractions();
  installPreviewStatusHandlers();
  installSliderInteractionGuards();
  clearCaptureError();
  hideCaptureProgress();
  installViewportPreviewRefresh();
  renderCaptureCountValue();
  updateFocusRangeUi();
  await initializeCamera();
}

async function initializeCamera() {
  updateStatus(bi("正在連線相機…", "Connecting to the camera..."), "busy");
  try {
    cameraDevices = await provider.getDevices();
    renderCameraOptions();
    cameraStatus = await provider.getStatus();
    attachLivePreviewIfAllowed();
  } catch (error) {
    cameraStatus = buildFallbackStatus(error);
    attachLivePreviewIfAllowed();
  }

  updateCameraReadinessStatus();
  updateCaptureHint();
  syncCameraStatusErrorCard({ preserveExisting: false });
  syncUiState();
}

function shouldAttachLivePreview() {
  return !hasResult && !previewSuspendedForStacking;
}

function isDesktopNativeCameraFlow() {
  return provider?.kind === "desktop-native" || cameraStatus?.platformTarget === "desktop";
}

function getCaptureCapabilities() {
  const androidCapture = provider?.kind === "android-bridge" || cameraStatus?.platformTarget === "android";
  const declaredCapabilities = cameraStatus?.capabilities ?? {};
  return {
    rawBurst: typeof declaredCapabilities.rawBurst === "boolean"
      ? declaredCapabilities.rawBurst
      : androidCapture,
    dngStack: declaredCapabilities.dngStack === true,
    stabilization: typeof declaredCapabilities.stabilization === "boolean"
      ? declaredCapabilities.stabilization
      : androidCapture && Boolean(cameraStatus?.focus?.stabilizationSupported),
  };
}

function syncCapabilityControls() {
  const capabilities = getCaptureCapabilities();
  const rawOption = captureOutputSelect.querySelector('option[value="stack-and-raw"]');

  if (rawOption) {
    rawOption.disabled = !capabilities.rawBurst;
  }
  if (!capabilities.rawBurst && captureOutputSelect.value === "stack-and-raw") {
    captureOutputSelect.value = "stack-only";
  }
  rawOutputRow.classList.toggle("is-unsupported", !capabilities.rawBurst);
  rawOutputCapabilityNote.textContent = capabilities.rawBurst
    ? bi("可保留合成結果與本次 Raw 連拍資料。", "The result and this sweep's raw burst can both be retained.")
    : bi("桌面相機目前只支援合成結果；Raw 連拍選項已停用。", "Desktop capture currently supports the stacked result only; raw burst is disabled.");

  if (!capabilities.dngStack) {
    stackSourceSelect.value = "jpeg";
  }
  stackSourceRow.classList.toggle("is-unsupported", !capabilities.dngStack);
  stackSourceCapabilityNote.textContent = capabilities.dngStack
    ? bi("DNG 沒有手機的銳化與降噪，細節較真實，但顏色較平實，合成也較久。", "DNG has none of the phone's sharpening and noise reduction: truer detail, plainer colors, and slower stacking.")
    : bi("目前平台或鏡頭不提供 DNG，會使用 JPEG 合成。", "This platform or lens provides no DNG, so JPEG frames are stacked.");

  if (!capabilities.stabilization) {
    stabilizationEnabledCheckbox.checked = false;
  }
  stabilizationRow.classList.toggle("is-unsupported", !capabilities.stabilization);
  stabilizationCapabilityNote.textContent = capabilities.stabilization
    ? bi("這顆鏡頭回報可用的防手震模式；預設仍關閉以減少堆疊位移。", "This lens reports a stabilization mode. It remains off by default to reduce stack drift.")
    : bi("目前平台或鏡頭不支援可控防手震；此選項已停用。", "Controllable stabilization is unavailable on this platform or lens, so the option is disabled.");
}

function attachLivePreviewIfAllowed() {
  if (!provider || !shouldAttachLivePreview()) {
    return;
  }
  provider.attachPreview(preview);
}

async function suspendPreviewForStacking() {
  if (!provider || previewSuspendedForStacking) {
    return;
  }

  previewSuspendedForStacking = true;
  try {
    if (typeof provider.suspendPreview === "function") {
      await provider.suspendPreview(preview);
      return;
    }
    if (typeof provider.detachPreview === "function") {
      provider.detachPreview(preview);
    }
  } catch (error) {
    console.warn("Preview suspension failed", error);
  }
}

async function resumePreviewAfterStacking() {
  if (!provider || !previewSuspendedForStacking) {
    return;
  }

  previewSuspendedForStacking = false;
  try {
    if (typeof provider.resumePreview === "function") {
      await provider.resumePreview(preview);
      return;
    }
  } catch (error) {
    console.warn("Preview resume failed", error);
  }

  attachLivePreviewIfAllowed();
}

function buildFallbackStatus(error) {
  const message = formatError(error);
  return {
    backend: "unknown",
    platformTarget: "desktop",
    ready: false,
    previewKind: "mjpeg",
    previewUrl: null,
    cameraIndex: null,
    messageZh: `無法初始化原生相機。${message}`,
    messageEn: `Unable to initialize the native camera. ${message}`,
    focus: {
      manualFocusSupported: false,
      autofocusSupported: false,
      currentFocus: null,
      focusMin: null,
      focusMax: null,
      sweepStrategy: "unsupported",
      messageZh: "目前沒有可用的相機能力資料。",
      messageEn: "No camera capability data is available yet.",
    },
  };
}

function renderCameraOptions() {
  cameraSelect.innerHTML = "";

  if (!cameraDevices.length) {
    const option = document.createElement("option");
    option.value = "";
    option.textContent = bi("找不到鏡頭", "No Cameras Found");
    cameraSelect.append(option);
    return;
  }

  for (const device of cameraDevices) {
    const option = document.createElement("option");
    option.value = String(device.cameraIndex);
    option.textContent = bi(device.labelZh, device.labelEn);
    option.selected = Boolean(device.selected);
    cameraSelect.append(option);
  }
}

function handleCaptureSettingsChange() {
  clearCaptureError({ preserveStatusError: true });
  renderCaptureCountValue();
  updateCaptureHint();
}

function handleFocusRangeInput(changedHandle) {
  clearCaptureError({ preserveStatusError: true });
  updateFocusRangeUi(changedHandle);
  schedulePreviewFocusForHandle(changedHandle);
  updateCaptureHint();
}

function renderCaptureCountValue() {
  const captureCount = getSelectedCaptureCount();
  captureCountValue.textContent = bi(`${captureCount} 張`, `${captureCount} Frames`);
}

function getSelectedCaptureCount() {
  return Number(captureCountSlider.value);
}

function getSelectedStackingMode() {
  return stackingModeSelect.value === "B" ? "B" : "A";
}

function getSelectedStackingModeSummary() {
  const stackingMode = getSelectedStackingMode();
  if (stackingMode === "B") {
    return {
      zh: "合成模式為模式 B（清晰優先、單一底圖補完）。",
      en: "Stacking mode: B (sharp-cut selection with a single fallback base).",
    };
  }

  return {
    zh: "合成模式為模式 A（平衡融合與背景修復）。",
    en: "Stacking mode: A (balanced blend with background repair).",
  };
}

function getSelectedCaptureOutputMode() {
  return captureOutputSelect.value === "stack-and-raw" ? "stack-and-raw" : "stack-only";
}

function getSelectedStackSource() {
  return stackSourceSelect.value === "dng" ? "dng" : "jpeg";
}

function getSelectedCaptureOutputSummary() {
  if (getSelectedCaptureOutputMode() === "stack-and-raw") {
    return {
      zh: "儲存內容為合成結果加 raw 連拍，存檔時會另建獨立資料夾。",
      en: "Save output: stacked result plus burst raw frames in a separate folder.",
    };
  }

  return {
    zh: "儲存內容為單張合成結果。",
    en: "Save output: stacked result only.",
  };
}

function getCaptureStabilizationEnabled() {
  return Boolean(stabilizationEnabledCheckbox?.checked);
}

function getSelectedStabilizationSummary() {
  if (getCaptureStabilizationEnabled()) {
    return {
      zh: "拍照時會嘗試開啟防手震。",
      en: "Capture stabilization will be requested during shooting.",
    };
  }

  return {
    zh: "拍照時會以一般模式進行，避免防手震額外位移。",
    en: "Capture will use the standard mode to avoid stabilization-induced drift.",
  };
}

function updateFocusRangeUi(changedHandle = null) {
  let startValue = Number(focusStartSlider.value);
  let endValue = Number(focusEndSlider.value);

  if (endValue - startValue < MIN_FOCUS_GAP) {
    if (changedHandle === "start") {
      startValue = endValue - MIN_FOCUS_GAP;
    } else {
      endValue = startValue + MIN_FOCUS_GAP;
    }
  }

  startValue = Math.max(0, Math.min(100 - MIN_FOCUS_GAP, startValue));
  endValue = Math.max(MIN_FOCUS_GAP, Math.min(100, endValue));

  if (endValue - startValue < MIN_FOCUS_GAP) {
    endValue = Math.min(100, startValue + MIN_FOCUS_GAP);
    startValue = Math.max(0, endValue - MIN_FOCUS_GAP);
  }

  focusStartSlider.value = String(startValue);
  focusEndSlider.value = String(endValue);
  focusRangeBar.style.setProperty("--range-start", `${startValue}%`);
  focusRangeBar.style.setProperty("--range-end", `${endValue}%`);

  const startRatio = startValue / 100;
  const endRatio = endValue / 100;
  const actualRange = getActualFocusRange(startRatio, endRatio);

  focusRangeValue.textContent = bi(
    `遠 ${startValue}% 到 近 ${endValue}%${actualRange.zh}`,
    `Far ${startValue}% to Near ${endValue}%${actualRange.en}`,
  );
  focusStartLabel.textContent = bi(`起始焦點 ${startValue}%`, `Start ${startValue}%`);
  focusEndLabel.textContent = bi(`結束焦點 ${endValue}%`, `End ${endValue}%`);
}

function getFocusRangeSelection() {
  const startPercent = Number(focusStartSlider.value);
  const endPercent = Number(focusEndSlider.value);
  return {
    startPercent,
    endPercent,
    startRatio: startPercent / 100,
    endRatio: endPercent / 100,
  };
}

async function handleCameraSelectionChange() {
  if (isBusy || hasResult) {
    return;
  }

  clearCaptureError();
  const cameraIndex = Number(cameraSelect.value);
  if (!Number.isFinite(cameraIndex)) {
    return;
  }

  isBusy = true;
  updateStatus(bi("正在切換鏡頭…", "Switching Camera..."));
  syncUiState();

  try {
    cameraStatus = await provider.selectCamera(cameraIndex);
    await refreshCameraInventory({ preserveStatus: true });
    attachLivePreviewIfAllowed();
    updateCameraReadinessStatus();
  } catch (error) {
    updateStatus(bi("切換鏡頭失敗", "Camera Switch Failed"));
    setHelperText(
      `${formatError(error)} 請重新偵測鏡頭或確認該裝置沒有被其他程式占用。`,
      `${formatError(error)} Please refresh the camera list or make sure the device is not being used by another app.`,
    );
    await refreshCameraInventory();
  } finally {
    isBusy = false;
    updateCameraReadinessStatus();
    updateCaptureHint();
    syncCameraStatusErrorCard({ preserveExisting: false });
    syncUiState();
  }
}

async function handleCameraRefreshClick() {
  if (isBusy || hasResult) {
    return;
  }

  clearCaptureError();
  isBusy = true;
  updateStatus(bi("正在重新偵測鏡頭…", "Refreshing cameras..."), "busy");
  syncUiState();
  try {
    await refreshCameraInventory();
  } finally {
    isBusy = false;
    updateCameraReadinessStatus();
    updateCaptureHint();
    syncUiState();
  }
}

async function refreshCameraInventory(options = {}) {
  const { preserveStatus = false } = options;
  try {
    cameraDevices = await provider.getDevices();
    renderCameraOptions();
    if (!preserveStatus) {
      cameraStatus = await provider.getStatus();
    }
  } catch (error) {
    cameraDevices = [];
    renderCameraOptions();
    if (!preserveStatus) {
      cameraStatus = buildFallbackStatus(error);
    }
  }

  if (!hasResult) {
    attachLivePreviewIfAllowed();
  }
  updateCameraReadinessStatus();
  updateCaptureHint();
  syncCameraStatusErrorCard({ preserveExisting: false });
  syncUiState();
}

function updateCaptureHint() {
  syncCapabilityControls();
  const captureCount = getSelectedCaptureCount();
  const selectedCamera = getSelectedCameraSummary();
  const focusRange = getFocusRangeSummary();
  const stackingMode = getSelectedStackingModeSummary();
  const captureOutput = getSelectedCaptureOutputSummary();
  const stabilization = getSelectedStabilizationSummary();
  const summary = {
    zh: `目前設定 ${captureCount} 張。${stackingMode.zh} ${captureOutput.zh} ${stabilization.zh} ${focusRange.zh} ${selectedCamera.zh}`,
    en: `Current setup: ${captureCount} frames. ${stackingMode.en} ${captureOutput.en} ${stabilization.en} ${focusRange.en} ${selectedCamera.en}`,
  };

  platformCapabilityChip.textContent = isDesktopNativeCameraFlow()
    ? bi("桌面原生相機", "Desktop native camera")
    : bi("Android Camera2", "Android Camera2");

  if (!cameraStatus?.ready) {
    focusCapabilityChip.textContent = bi("相機未連線", "Camera unavailable");
    setReadinessText(
      cameraStatus?.messageZh || "尚未取得可用的相機畫面。",
      cameraStatus?.messageEn || "No usable camera preview is available yet.",
    );
    const recovery = isDesktopNativeCameraFlow()
      ? {
        zh: "請確認 USB webcam 已連接且沒有被其他程式占用。",
        en: "Confirm the USB webcam is connected and not in use by another app.",
      }
      : {
        zh: "請確認已授予相機權限，並重新偵測鏡頭。",
        en: "Confirm camera permission is granted, then refresh the lens list.",
      };
    setHelperText(
      `${summary.zh} ${cameraStatus?.messageZh || "原生相機尚未就緒。"} ${recovery.zh}`,
      `${summary.en} ${cameraStatus?.messageEn || "The native camera is not ready yet."} ${recovery.en}`,
    );
    return;
  }

  const focus = cameraStatus.focus ?? {};
  if (focus.manualFocusSupported) {
    focusCapabilityChip.textContent = bi("可手動掃焦", "Manual focus sweep ready");
    setReadinessText(
      "鏡頭已就緒，可使用全自動掃描或自訂焦距範圍開始拍攝。",
      "The lens is ready. Start with full auto or use a custom focus range.",
    );
    const rangeText = getActualFocusRangeText();
    setHelperText(
      `${summary.zh} ${cameraStatus.messageZh} ${focus.messageZh} ${rangeText.zh}`,
      `${summary.en} ${cameraStatus.messageEn} ${focus.messageEn} ${rangeText.en}`,
    );
    return;
  }

  if (focus.autofocusSupported) {
    focusCapabilityChip.textContent = bi("僅支援自動對焦", "Autofocus only");
    setReadinessText(
      "目前鏡頭只能自動對焦，無法可靠地執行多幀焦距掃描。",
      "This lens only exposes autofocus, so a reliable multi-frame focus sweep is unavailable.",
    );
    const manualFocusGuidance = isDesktopNativeCameraFlow()
      ? {
        zh: "請改用支援手動對焦的 USB webcam，或設定 FOCUS_STACK_FOCUS_MIN / FOCUS_STACK_FOCUS_MAX 後重試。",
        en: "Use a USB webcam with manual focus, or configure FOCUS_STACK_FOCUS_MIN / FOCUS_STACK_FOCUS_MAX and retry.",
      }
      : {
        zh: "請切換到支援 Camera2 手動焦距控制的實體鏡頭。",
        en: "Switch to a physical lens that exposes Camera2 manual focus control.",
      };
    setHelperText(
      `${summary.zh} 目前只偵測到自動對焦，不能可靠地做手動焦距掃描。${manualFocusGuidance.zh}`,
      `${summary.en} Only autofocus was detected, so a reliable manual focus sweep is unavailable. ${manualFocusGuidance.en}`,
    );
    return;
  }

  focusCapabilityChip.textContent = bi("不支援手動掃焦", "Manual focus unavailable");
  setReadinessText(
    "目前鏡頭沒有提供手動對焦控制，拍攝按鈕已停用。",
    "This lens does not expose manual focus control, so capture is disabled.",
  );
  setHelperText(
    `${summary.zh} 目前這顆鏡頭沒有提供可用的手動焦距控制，因此原生 focus stacking 拍攝已停用。`,
    `${summary.en} This lens does not expose usable manual focus control, so native focus stacking capture is disabled.`,
  );
}

function getSelectedCameraSummary() {
  const currentDevice =
    cameraDevices.find((device) => device.selected) ||
    cameraDevices.find((device) => device.cameraIndex === cameraStatus?.cameraIndex);

  if (!currentDevice) {
    return {
      zh: "尚未選定鏡頭。",
      en: "No camera is currently selected.",
    };
  }

  return {
    zh: `目前鏡頭為 ${currentDevice.labelZh}。`,
    en: `Current camera: ${currentDevice.labelEn}.`,
  };
}

function getFocusRangeSummary() {
  const { startPercent, endPercent } = getFocusRangeSelection();
  return {
    zh: `焦距範圍從 ${startPercent}% 到 ${endPercent}%。`,
    en: `Focus range from ${startPercent}% to ${endPercent}%.`,
  };
}

function getActualFocusRange(startRatio, endRatio) {
  const focus = cameraStatus?.focus;
  if (focus?.focusMin === null || focus?.focusMax === null || focus?.focusMin === undefined || focus?.focusMax === undefined) {
    return { zh: "", en: "" };
  }

  const startValue = focus.focusMin + (focus.focusMax - focus.focusMin) * startRatio;
  const endValue = focus.focusMin + (focus.focusMax - focus.focusMin) * endRatio;
  return {
    zh: `，約 ${formatNumber(startValue)} 到 ${formatNumber(endValue)}`,
    en: `, approx ${formatNumber(startValue)} to ${formatNumber(endValue)}`,
  };
}

function getActualFocusRangeText() {
  const { startRatio, endRatio } = getFocusRangeSelection();
  const actualRange = getActualFocusRange(startRatio, endRatio);
  if (!actualRange.zh && !actualRange.en) {
    return {
      zh: "可使用原生焦距掃描。",
      en: "Native focus sweeping is available.",
    };
  }
  return {
    zh: `本次掃描會使用你設定的焦距區段${actualRange.zh}。`,
    en: `This capture will use your selected focus segment${actualRange.en}.`,
  };
}

async function handleCapture() {
  if (isBusy || hasResult || !canCaptureNativeStack()) {
    return;
  }

  const focusRange = getFocusRangeSelection();
  await runCapturePlan({
    captureMode: "manual",
    captureCount: getSelectedCaptureCount(),
    startFocusRatio: focusRange.startRatio,
    endFocusRatio: focusRange.endRatio,
    stackingMode: getSelectedStackingMode(),
    captureOutputMode: getSelectedCaptureOutputMode(),
    stackSource: getSelectedStackSource(),
    enableStabilization: getCaptureStabilizationEnabled(),
    helperSummaryZh: `會依你目前設定的焦距區段，從 ${focusRange.startPercent}% 掃到 ${focusRange.endPercent}%，共拍攝 ${getSelectedCaptureCount()} 張。`,
    helperSummaryEn: `The current focus range will sweep from ${focusRange.startPercent}% to ${focusRange.endPercent}% across ${getSelectedCaptureCount()} frame(s).`,
  });
}

async function handleAutoCapture() {
  if (isBusy || hasResult || !canCaptureNativeStack()) {
    return;
  }

  await runCapturePlan(buildAutoCapturePlan());
}

function buildAutoCapturePlan() {
  const autoCaptureCount = estimateAutoCaptureCountFromLens();
  const rationale = buildAutoCaptureRationale(autoCaptureCount);
  return {
    captureMode: "auto",
    captureCount: autoCaptureCount,
    startFocusRatio: 0,
    endFocusRatio: 1,
    stackingMode: getSelectedStackingMode(),
    captureOutputMode: getSelectedCaptureOutputMode(),
    stackSource: getSelectedStackSource(),
    enableStabilization: getCaptureStabilizationEnabled(),
    helperSummaryZh: rationale.zh,
    helperSummaryEn: rationale.en,
  };
}

function estimateAutoCaptureCountFromLens() {
  const focus = cameraStatus?.focus ?? {};
  let targetCount = isDesktopNativeCameraFlow() ? 21 : 13;
  const focusMin = readFiniteNumber(focus.focusMin);
  const focusMax = readFiniteNumber(focus.focusMax);
  const focusSpan = focusMin !== null && focusMax !== null ? Math.max(0, focusMax - focusMin) : null;
  const closestFocusDistanceCm = readFiniteNumber(focus.closestFocusDistanceCm);
  const focalLengthMm = readFiniteNumber(focus.focalLengthMm);

  if (focus.teleMacroCandidate) {
    targetCount += 26;
  } else if (focus.macroCandidate) {
    targetCount += 16;
  } else if (focus.telephotoCandidate) {
    targetCount += 8;
  }

  if (closestFocusDistanceCm !== null) {
    if (closestFocusDistanceCm <= 5) {
      targetCount += 18;
    } else if (closestFocusDistanceCm <= 8) {
      targetCount += 14;
    } else if (closestFocusDistanceCm <= 12) {
      targetCount += 10;
    } else if (closestFocusDistanceCm <= 20) {
      targetCount += 6;
    } else if (closestFocusDistanceCm <= 35) {
      targetCount += 3;
    }
  }

  if (focalLengthMm !== null) {
    if (focalLengthMm >= 12) {
      targetCount += 10;
    } else if (focalLengthMm >= 8) {
      targetCount += 6;
    } else if (focalLengthMm >= 5) {
      targetCount += 3;
    } else if (focalLengthMm <= 2.5) {
      targetCount -= 2;
    }
  }

  if (focusSpan !== null) {
    if (isDesktopNativeCameraFlow()) {
      if (focusSpan >= 300) {
        targetCount += 12;
      } else if (focusSpan >= 180) {
        targetCount += 8;
      } else if (focusSpan >= 90) {
        targetCount += 4;
      } else if (focusSpan >= 40) {
        targetCount += 2;
      }
    } else if (focusSpan >= 8) {
      targetCount += 10;
    } else if (focusSpan >= 5) {
      targetCount += 7;
    } else if (focusSpan >= 3) {
      targetCount += 4;
    } else if (focusSpan >= 1.5) {
      targetCount += 2;
    }
  }

  if (focus.logicalMultiCamera) {
    targetCount += 2;
  }

  const boundedCount = Math.max(AUTO_CAPTURE_COUNT_STEPS[0], Math.min(80, Math.round(targetCount)));
  return snapAutoCaptureCount(boundedCount);
}

function buildAutoCaptureRationale(captureCount) {
  const focus = cameraStatus?.focus ?? {};
  const reasonsZh = [`全自動會從最遠端一路掃到最近端，並估計拍攝 ${captureCount} 張。`];
  const reasonsEn = [`Full auto will sweep from the far end to the near end and use an estimated ${captureCount} frame(s).`];
  const closestFocusDistanceCm = readFiniteNumber(focus.closestFocusDistanceCm);
  const focalLengthMm = readFiniteNumber(focus.focalLengthMm);

  if (focus.teleMacroCandidate) {
    reasonsZh.push("目前鏡頭屬於長焦微距候選，景深很薄，所以張數會拉高。");
    reasonsEn.push("The current lens behaves like a tele-macro candidate, so the frame count is raised for thinner depth of field.");
  } else if (focus.macroCandidate) {
    reasonsZh.push("目前鏡頭有近拍能力，會用較保守的高張數。");
    reasonsEn.push("The current lens can focus close, so the plan uses a more conservative higher frame count.");
  } else if (focus.telephotoCandidate) {
    reasonsZh.push("目前鏡頭偏長焦，會增加一些張數來降低漏焦區。");
    reasonsEn.push("The current lens is telephoto-leaning, so extra frames are used to reduce missed focus zones.");
  }

  if (closestFocusDistanceCm !== null && closestFocusDistanceCm <= 20) {
    reasonsZh.push(`最近對焦約 ${formatNumber(closestFocusDistanceCm)} cm，屬於近距離題材。`);
    reasonsEn.push(`Closest focus is about ${formatNumber(closestFocusDistanceCm)} cm, which suggests close-range subjects.`);
  }

  if (focalLengthMm !== null) {
    reasonsZh.push(`鏡頭焦段約 ${formatNumber(focalLengthMm)} mm，已一起納入估算。`);
    reasonsEn.push(`A focal length of about ${formatNumber(focalLengthMm)} mm is also included in the estimate.`);
  }

  return {
    zh: reasonsZh.join(" "),
    en: reasonsEn.join(" "),
  };
}

function readFiniteNumber(value) {
  const numericValue = Number(value);
  return Number.isFinite(numericValue) ? numericValue : null;
}

function snapAutoCaptureCount(targetCount) {
  for (const captureCount of AUTO_CAPTURE_COUNT_STEPS) {
    if (targetCount <= captureCount) {
      return captureCount;
    }
  }
  return AUTO_CAPTURE_COUNT_STEPS[AUTO_CAPTURE_COUNT_STEPS.length - 1];
}

async function resolveAutoScoutPlan(plan) {
  cancelPendingPreviewFocusUpdates();
  await waitForPreviewFocusIdle();

  const focusSamples = buildAutoScoutFocusSamples(AUTO_SCOUT_SAMPLE_COUNT);
  const scoutSamples = [];
  updateAutoScoutProgress(0, focusSamples.length);

  for (let index = 0; index < focusSamples.length; index += 1) {
    const focusRatio = focusSamples[index];
    cameraStatus = await provider.setPreviewFocus(focusRatio);
    await delay(AUTO_SCOUT_SETTLE_DELAY_MS);
    const sample = captureAutoScoutSample(focusRatio, index, focusSamples.length);
    if (sample) {
      scoutSamples.push(sample);
    }
    updateAutoScoutProgress(index + 1, focusSamples.length);
  }

  const resolvedPlan = deriveAutoCapturePlanFromScoutSamples(plan, scoutSamples);
  applyAutoCapturePlanToControls(resolvedPlan);
  cameraStatus = await provider.setPreviewFocus(resolvedPlan.startFocusRatio);
  await delay(Math.min(220, AUTO_SCOUT_SETTLE_DELAY_MS));
  updateCaptureHint();
  return resolvedPlan;
}

function cancelPendingPreviewFocusUpdates() {
  pendingPreviewFocus = null;
  if (previewFocusDebounceTimer) {
    window.clearTimeout(previewFocusDebounceTimer);
    previewFocusDebounceTimer = 0;
  }
}

async function waitForPreviewFocusIdle() {
  for (let retry = 0; retry < 12; retry += 1) {
    if (!previewFocusRequestInFlight) {
      return;
    }
    await delay(40);
  }
}

function buildAutoScoutFocusSamples(sampleCount) {
  if (sampleCount <= 1) {
    return [0];
  }

  return Array.from({ length: sampleCount }, (_, index) => index / (sampleCount - 1));
}

function updateAutoScoutProgress(currentStep, totalSteps) {
  const safeTotalSteps = Math.max(1, totalSteps);
  const normalizedStep = Math.min(safeTotalSteps, Math.max(0, currentStep));
  const percent = clampProgressPercent((normalizedStep / safeTotalSteps) * 100);
  const summaryZh = `掃描 ${percent}% / 拍照 0% / 合成 0%`;
  const summaryEn = `Scout ${percent}% / Capture 0% / Stacking 0%`;
  const captionZh =
    normalizedStep >= safeTotalSteps
      ? "掃描完成，正在整理拍攝計畫"
      : `全自動掃描 ${normalizedStep}/${safeTotalSteps}`;
  const captionEn =
    normalizedStep >= safeTotalSteps
      ? "Scout complete, resolving the capture plan"
      : `Auto scout ${normalizedStep}/${safeTotalSteps}`;
  updateStatus(
    bi(
      normalizedStep >= safeTotalSteps
        ? "全自動掃描完成，正在計算正式拍攝範圍"
        : `全自動掃描中 ${normalizedStep}/${safeTotalSteps}`,
      normalizedStep >= safeTotalSteps
        ? "Auto scout complete, resolving the capture range"
        : `Auto scouting ${normalizedStep}/${safeTotalSteps}`,
    ),
  );
  setHelperText(
    "全自動目前只在移動焦點與讀取預覽，不會拍正式照片。掃描完成後才會進入倒數與正式拍攝。",
    "Full auto is only moving focus and reading preview frames right now. Countdown and real capture start after the scout pass finishes.",
  );
  setCaptureProgress(percent, captionZh, captionEn, summaryZh, summaryEn);
}

function captureAutoScoutSample(focusRatio, sampleIndex, totalSamples) {
  const naturalWidth = preview.naturalWidth || 0;
  const naturalHeight = preview.naturalHeight || 0;
  if (!naturalWidth || !naturalHeight) {
    return null;
  }

  const targetScale = Math.min(1, AUTO_SCOUT_PREVIEW_MAX_EDGE / Math.max(naturalWidth, naturalHeight));
  const targetWidth = Math.max(48, Math.round(naturalWidth * targetScale));
  const targetHeight = Math.max(48, Math.round(naturalHeight * targetScale));
  const { canvas, context } = ensureAutoScoutCanvas(targetWidth, targetHeight);
  context.clearRect(0, 0, targetWidth, targetHeight);
  context.drawImage(preview, 0, 0, targetWidth, targetHeight);

  const imageData = context.getImageData(0, 0, targetWidth, targetHeight);
  const sharpnessAnalysis = analyzePreviewSharpness(imageData, targetWidth, targetHeight);
  if (!sharpnessAnalysis) {
    return null;
  }

  return {
    focusRatio,
    sampleIndex,
    totalSamples,
    width: targetWidth,
    height: targetHeight,
    ...sharpnessAnalysis,
  };
}

function ensureAutoScoutCanvas(width, height) {
  if (!autoScoutCanvas) {
    autoScoutCanvas = document.createElement("canvas");
    autoScoutContext = autoScoutCanvas.getContext("2d", { willReadFrequently: true });
  }

  if (!autoScoutContext) {
    throw new Error("Auto scout preview analysis is unavailable in this browser.");
  }

  if (autoScoutCanvas.width !== width || autoScoutCanvas.height !== height) {
    autoScoutCanvas.width = width;
    autoScoutCanvas.height = height;
  }

  return {
    canvas: autoScoutCanvas,
    context: autoScoutContext,
  };
}

function analyzePreviewSharpness(imageData, width, height) {
  if (!imageData?.data?.length || width < 3 || height < 3) {
    return null;
  }

  const tileSize = AUTO_SCOUT_TILE_SIZE;
  const tileColumns = Math.max(1, Math.ceil(width / tileSize));
  const tileRows = Math.max(1, Math.ceil(height / tileSize));
  const tileScores = new Float32Array(tileColumns * tileRows);
  const tileCounts = new Uint16Array(tileColumns * tileRows);
  const grayscale = new Float32Array(width * height);
  const { data } = imageData;

  for (let index = 0, pixelIndex = 0; index < grayscale.length; index += 1, pixelIndex += 4) {
    grayscale[index] = data[pixelIndex] * 0.299 + data[pixelIndex + 1] * 0.587 + data[pixelIndex + 2] * 0.114;
  }

  for (let y = 1; y < height - 1; y += 1) {
    for (let x = 1; x < width - 1; x += 1) {
      const index = y * width + x;
      const laplacian = Math.abs(
        grayscale[index] * 4 -
          grayscale[index - 1] -
          grayscale[index + 1] -
          grayscale[index - width] -
          grayscale[index + width],
      );
      const tileX = Math.min(tileColumns - 1, Math.floor(x / tileSize));
      const tileY = Math.min(tileRows - 1, Math.floor(y / tileSize));
      const tileIndex = tileY * tileColumns + tileX;
      tileScores[tileIndex] += laplacian;
      tileCounts[tileIndex] += 1;
    }
  }

  let globalSharpness = 0;
  for (let tileIndex = 0; tileIndex < tileScores.length; tileIndex += 1) {
    const normalizedScore = tileCounts[tileIndex] > 0 ? tileScores[tileIndex] / tileCounts[tileIndex] : 0;
    tileScores[tileIndex] = normalizedScore;
    globalSharpness += normalizedScore;
  }

  return {
    tileColumns,
    tileRows,
    tileScores: Array.from(tileScores),
    globalSharpness: tileScores.length ? globalSharpness / tileScores.length : 0,
  };
}

function deriveAutoCapturePlanFromScoutSamples(basePlan, scoutSamples) {
  if (!Array.isArray(scoutSamples) || scoutSamples.length < 3) {
    const fallbackCount = estimateAutoCaptureCountFromLens();
    return {
      ...basePlan,
      captureCount: fallbackCount,
      startFocusRatio: 0,
      endFocusRatio: 1,
      helperSummaryZh: `全自動掃描沒有取得足夠的預覽樣本，這次回退成全範圍拍攝 ${fallbackCount} 張。`,
      helperSummaryEn: `Full auto could not collect enough scout samples, so this run falls back to ${fallbackCount} frame(s) across the full range.`,
    };
  }

  const tileCount = Math.min(...scoutSamples.map((sample) => sample.tileScores.length));
  if (tileCount <= 0) {
    const fallbackCount = estimateAutoCaptureCountFromLens();
    return {
      ...basePlan,
      captureCount: fallbackCount,
      startFocusRatio: 0,
      endFocusRatio: 1,
      helperSummaryZh: `全自動掃描沒有算出有效的清晰度分布，這次回退成全範圍拍攝 ${fallbackCount} 張。`,
      helperSummaryEn: `Full auto could not derive a valid sharpness distribution, so this run falls back to ${fallbackCount} frame(s) across the full range.`,
    };
  }

  const winningTiles = new Array(scoutSamples.length).fill(0);
  const significantWinners = [];
  const bestTileScores = [];
  for (let tileIndex = 0; tileIndex < tileCount; tileIndex += 1) {
    let bestSampleIndex = -1;
    let bestScore = -Infinity;
    let secondScore = -Infinity;

    for (let sampleIndex = 0; sampleIndex < scoutSamples.length; sampleIndex += 1) {
      const score = scoutSamples[sampleIndex].tileScores[tileIndex];
      if (score > bestScore) {
        secondScore = bestScore;
        bestScore = score;
        bestSampleIndex = sampleIndex;
      } else if (score > secondScore) {
        secondScore = score;
      }
    }

    if (bestSampleIndex < 0 || !Number.isFinite(bestScore) || bestScore <= 0) {
      continue;
    }

    const marginRatio = secondScore > 0 ? (bestScore - secondScore) / bestScore : 1;
    if (marginRatio < AUTO_SCOUT_MARGIN_RATIO) {
      continue;
    }

    winningTiles[bestSampleIndex] += 1;
    bestTileScores.push(bestScore);
  }

  const significantTileThreshold = Math.max(1, Math.round(tileCount * AUTO_SCOUT_SIGNIFICANT_TILE_RATIO));
  for (let sampleIndex = 0; sampleIndex < winningTiles.length; sampleIndex += 1) {
    if (winningTiles[sampleIndex] >= significantTileThreshold) {
      significantWinners.push(sampleIndex);
    }
  }

  if (!significantWinners.length) {
    const fallbackCount = estimateAutoCaptureCountFromLens();
    return {
      ...basePlan,
      captureCount: fallbackCount,
      startFocusRatio: 0,
      endFocusRatio: 1,
      helperSummaryZh: `全自動掃描的差異不夠明顯，這次改用全範圍拍攝 ${fallbackCount} 張。`,
      helperSummaryEn: `The scout pass did not find a strong focus distribution, so this run uses ${fallbackCount} frame(s) across the full range.`,
    };
  }

  const firstWinner = significantWinners[0];
  const lastWinner = significantWinners[significantWinners.length - 1];
  const sampleStep = scoutSamples.length > 1 ? 1 / (scoutSamples.length - 1) : 1;
  const startFocusRatio = Math.max(0, scoutSamples[Math.max(0, firstWinner - 1)].focusRatio - sampleStep * 0.35);
  const endFocusRatio = Math.min(1, scoutSamples[Math.min(scoutSamples.length - 1, lastWinner + 1)].focusRatio + sampleStep * 0.35);
  const spanRatio = Math.max(sampleStep, endFocusRatio - startFocusRatio);
  const contiguousSegments = countContiguousSampleSegments(significantWinners);
  const rangeDrivenCount = Math.round(spanRatio * 36) + 3;
  const scoutDrivenCount = significantWinners.length * 4 + Math.max(0, contiguousSegments - 1) * 4;
  const finalCaptureCount = snapAutoCaptureCount(
    Math.max(estimateAutoCaptureCountFromLens(), rangeDrivenCount, scoutDrivenCount),
  );
  const startPercent = Math.round(startFocusRatio * 100);
  const endPercent = Math.round(endFocusRatio * 100);

  return {
    ...basePlan,
    captureCount: finalCaptureCount,
    startFocusRatio,
    endFocusRatio,
    helperSummaryZh: `全自動先掃描了 ${scoutSamples.length} 個焦點位置，判斷有效清晰區大致落在 ${startPercent}% 到 ${endPercent}%，這次會正式拍攝 ${finalCaptureCount} 張。`,
    helperSummaryEn: `Full auto scanned ${scoutSamples.length} focus positions, estimated the useful sharp region between ${startPercent}% and ${endPercent}%, and will capture ${finalCaptureCount} frame(s).`,
  };
}

function countContiguousSampleSegments(indices) {
  if (!indices.length) {
    return 0;
  }

  let segments = 1;
  for (let index = 1; index < indices.length; index += 1) {
    if (indices[index] - indices[index - 1] > 1) {
      segments += 1;
    }
  }
  return segments;
}

function applyAutoCapturePlanToControls(plan) {
  captureCountSlider.value = String(plan.captureCount);
  renderCaptureCountValue();

  const startPercent = clampNumber(Math.round(plan.startFocusRatio * 100), 0, 100 - MIN_FOCUS_GAP);
  const endPercent = clampNumber(Math.round(plan.endFocusRatio * 100), MIN_FOCUS_GAP, 100);
  focusStartSlider.value = String(startPercent);
  focusEndSlider.value = String(Math.max(startPercent + MIN_FOCUS_GAP, endPercent));
  updateFocusRangeUi();
}

async function runCapturePlan(plan) {
  clearCaptureError();
  let resolvedPlan = plan;
  setHelperText(plan.helperSummaryZh, plan.helperSummaryEn);
  updateStatus(
    plan.captureMode === "auto"
      ? bi(`全自動準備中，預估拍攝 ${plan.captureCount} 張`, `Preparing full auto with an estimated ${plan.captureCount} frame(s)`)
      : bi(`依目前設定準備拍攝 ${plan.captureCount} 張`, `Preparing ${plan.captureCount} frame(s) with the current range`),
  );

  captureInProgress = true;
  isBusy = true;
  syncUiState();

  try {
    showLivePreview();
    if (plan.captureMode === "auto") {
      resolvedPlan = await resolveAutoScoutPlan(plan);
      setHelperText(resolvedPlan.helperSummaryZh, resolvedPlan.helperSummaryEn);
    }

    await runCaptureCountdown(resolvedPlan.captureCount);
    updateCaptureProgress({
      stage: "queued",
      currentFrame: 0,
      completedFrames: 0,
      totalFrames: resolvedPlan.captureCount,
    });
    const result = provider.captureStackWithProgress
      ? await provider.captureStackWithProgress(
        {
          captureCount: resolvedPlan.captureCount,
          stackingMode: resolvedPlan.stackingMode,
          captureOutputMode: resolvedPlan.captureOutputMode,
          stackSource: resolvedPlan.stackSource,
          enableStabilization: resolvedPlan.enableStabilization,
          startFocusRatio: resolvedPlan.startFocusRatio,
          endFocusRatio: resolvedPlan.endFocusRatio,
        },
        updateCaptureProgress,
      )
      : await provider.captureStack({
        captureCount: resolvedPlan.captureCount,
        stackingMode: resolvedPlan.stackingMode,
        captureOutputMode: resolvedPlan.captureOutputMode,
        stackSource: resolvedPlan.stackSource,
        enableStabilization: resolvedPlan.enableStabilization,
        startFocusRatio: resolvedPlan.startFocusRatio,
        endFocusRatio: resolvedPlan.endFocusRatio,
      });
    updateStatus(
      result.processingMs
        ? bi(`合成完成 ${result.processingMs} ms`, `Stacking Complete ${result.processingMs} ms`)
        : bi("合成完成", "Stacking Complete"),
    );
    showResult(result.blob);
  } catch (error) {
    hideCaptureProgress();
    updateStatus(bi("拍攝失敗", "Capture failed"), "blocked");
    showCaptureError(error);
    await resumePreviewAfterStacking();
    showLivePreview();
    await refreshCameraStatus();
    setHelperText(
      "已回到串流畫面。請先查看下方失敗原因，再調整鏡頭、焦距範圍或拍照張數後重試。",
      "Returned to the live preview. Check the failure details below, then adjust the camera, focus range, or frame count and try again.",
    );
  } finally {
    captureInProgress = false;
    isBusy = false;
    syncUiState();
  }
}

async function refreshCameraStatus() {
  try {
    cameraStatus = await provider.getStatus();
  } catch (error) {
    cameraStatus = buildFallbackStatus(error);
  }

  if (!hasResult) {
    attachLivePreviewIfAllowed();
  }
  await refreshCameraInventory({ preserveStatus: true });
  updateCaptureHint();
  syncCameraStatusErrorCard({ preserveExisting: true });
}

function canCaptureNativeStack() {
  return Boolean(cameraStatus?.ready && cameraStatus?.focus?.manualFocusSupported);
}

function showResult(resultBlob) {
  clearCaptureError();
  hideCaptureProgress();
  releaseCurrentResult();
  currentResultBlob = resultBlob;
  currentResultUrl = URL.createObjectURL(resultBlob);
  hasResult = true;
  resultImage.src = currentResultUrl;
  resultImage.classList.add("is-visible");
  preview.classList.remove("is-visible");
  resultBadge.hidden = false;
  updateStatus(bi("合成完成", "Stacking complete"), "ready");
  setHelperText(
    "完成品已顯示。點一下照片可放大檢查，返回後再選擇儲存完成圖或放棄這張照片。",
    "The stacked result is on screen. Tap the photo to inspect it, then return to save or discard it.",
  );
  syncUiState();
}

function showLivePreview() {
  closeResultPreview({ restoreFocus: false });
  resultImage.classList.remove("is-visible");
  preview.classList.add("is-visible");
  resultBadge.hidden = true;
}

async function saveResult() {
  if (!currentResultUrl || !currentResultBlob) {
    return;
  }

  closeResultPreview({ restoreFocus: false });
  const fileName = `focus-stack-${timestamp()}.jpg`;
  isBusy = true;
  syncUiState();
  updateStatus(bi("正在儲存完成圖…", "Saving Result..."));

  try {
    const captureOutputMode = getSelectedCaptureOutputMode();
    const saveOutcome = provider.saveResult
      ? await provider.saveResult(currentResultBlob, fileName, { captureOutputMode })
      : await fallbackSaveResult(currentResultBlob, fileName);
    const saveDestinationZh = saveOutcome.folderName
      ? `${saveOutcome.locationZh || "下載位置"}，資料夾 ${saveOutcome.folderName}`
      : `${saveOutcome.locationZh || "下載位置"}，檔名 ${saveOutcome.fileName || fileName}`;
    const saveDestinationEn = saveOutcome.folderName
      ? `${saveOutcome.locationEn || "the download location"}, folder ${saveOutcome.folderName}`
      : `${saveOutcome.locationEn || "the download location"} as ${saveOutcome.fileName || fileName}`;
    const rawSummaryZh = saveOutcome.savedRawFrameCount
      ? `，另含 ${saveOutcome.savedRawFrameCount} 張 raw 連拍`
      : "";
    const rawSummaryEn = saveOutcome.savedRawFrameCount
      ? ` with ${saveOutcome.savedRawFrameCount} burst raw frame(s)`
      : "";
    await resetAfterResult(
      `已儲存完成圖到 ${saveDestinationZh}${rawSummaryZh}，已回到原生串流畫面。`,
      `Saved the result to ${saveDestinationEn}${rawSummaryEn}, and returned to the native live preview.`,
    );
  } catch (error) {
    updateStatus(bi("儲存失敗", "Save Failed"));
    showCaptureError(error);
    setHelperText(
      "儲存沒有完成，完成圖仍保留在畫面上，你可以再試一次。",
      "Saving did not finish. The result is still on screen, so you can try again.",
    );
  } finally {
    isBusy = false;
    syncUiState();
  }
}

  async function discardResult() {
    if (!hasResult || isBusy) {
      return;
    }

    closeResultPreview({ restoreFocus: false });
    isBusy = true;
    syncUiState();
    updateStatus(bi("正在放棄完成圖…", "Discarding Result..."));

    try {
      await Promise.resolve(provider.discardPendingCaptureOutput?.());
    } catch (error) {
        console.warn("Pending capture bundle discard failed", error);
    } finally {
      try {
        await resetAfterResult(
          "已放棄這張照片，已回到原生串流畫面。",
          "The result was discarded and the app has returned to the native live preview.",
        );
      } finally {
        isBusy = false;
        syncUiState();
      }
    }
  }

async function resetAfterResult(statusMessageZh, statusMessageEn) {
  clearCaptureError();
  hideCaptureProgress();
  closeResultPreview({ restoreFocus: false });
  releaseCurrentResult();
  hasResult = false;
  resultImage.removeAttribute("src");
  await resumePreviewAfterStacking();
  showLivePreview();
  await refreshCameraStatus();
  updateCameraReadinessStatus();
  const captureCount = getSelectedCaptureCount();
  const focusRange = getFocusRangeSelection();
  const stackingMode = getSelectedStackingModeSummary();
  const captureOutput = getSelectedCaptureOutputSummary();
  setHelperText(
    `${statusMessageZh} 目前設定 ${captureCount} 張，${stackingMode.zh} ${captureOutput.zh} 焦距範圍 ${focusRange.startPercent}% 到 ${focusRange.endPercent}%，按下拍照並自動合成即可開始下一次拍攝。`,
    `${statusMessageEn} The next session is set to ${captureCount} frames with ${stackingMode.en} ${captureOutput.en} Focus range ${focusRange.startPercent}% to ${focusRange.endPercent}%. Tap Capture & Stack to start again.`,
  );
  syncUiState();
}

  function releaseCurrentResult() {
    resultPreviewImage.removeAttribute("src");
    resetResultPreviewTransform();
    resultImage.removeAttribute("src");

    if (!currentResultUrl) {
      currentResultBlob = null;
      return;
  }

  URL.revokeObjectURL(currentResultUrl);
  currentResultUrl = "";
  currentResultBlob = null;
}

function syncUiState() {
  syncCapabilityControls();
  const capabilities = getCaptureCapabilities();
  const canInspectResult = hasResult && !isBusy;
  captureButton.disabled = !canCaptureNativeStack() || isBusy || hasResult;
  autoCaptureButton.disabled = !canCaptureNativeStack() || isBusy || hasResult;
  saveButton.disabled = !hasResult || isBusy;
  discardButton.disabled = !hasResult || isBusy;
  captureCountSlider.disabled = isBusy || hasResult;
  stackingModeSelect.disabled = isBusy || hasResult;
  captureOutputSelect.disabled = isBusy || hasResult || !capabilities.rawBurst;
  stackSourceSelect.disabled = isBusy || hasResult || !capabilities.dngStack;
  stabilizationEnabledCheckbox.disabled = isBusy || hasResult || !capabilities.stabilization;
  focusStartSlider.disabled = isBusy || hasResult;
  focusEndSlider.disabled = isBusy || hasResult;
  cameraSelect.disabled = isBusy || hasResult || cameraDevices.length === 0;
  refreshCamerasButton.disabled = isBusy || hasResult;
  languageToggleButton.disabled = isBusy;
  captureSetup.hidden = hasResult;
  resultActions.hidden = !hasResult;
  document.body.classList.toggle("is-capture-running", captureInProgress);
  document.body.classList.toggle("has-result", hasResult);
  resultImage.tabIndex = canInspectResult ? 0 : -1;
  resultImage.classList.toggle("is-result-inspectable", canInspectResult);
  resultImage.setAttribute("aria-disabled", String(!canInspectResult));
}

function updateStatus(message, state = null) {
  statusBadge.textContent = message;
  readinessTitle.textContent = message;
  if (state) {
    cameraReadinessCard.dataset.state = state;
  } else if (captureInProgress || isBusy) {
    cameraReadinessCard.dataset.state = "busy";
  }
}

function setReadinessText(zhText, enText) {
  readinessText.textContent = bi(zhText, enText);
}

function updateCameraReadinessStatus() {
  if (hasResult) {
    updateStatus(bi("合成完成", "Stacking complete"), "ready");
    return;
  }

  if (isBusy) {
    updateStatus(bi("正在更新相機狀態…", "Updating camera status..."), "busy");
    return;
  }

  if (!cameraStatus?.ready) {
    updateStatus(bi("相機未就緒", "Camera not ready"), "blocked");
    return;
  }

  if (!cameraStatus?.focus?.manualFocusSupported) {
    updateStatus(bi("鏡頭無法手動掃焦", "Manual focus sweep unavailable"), "blocked");
    return;
  }

  updateStatus(bi("可以開始拍攝", "Ready to capture"), "ready");
}

function setHelperText(zhText, enText) {
  helperText.textContent = bi(zhText, enText);
}

function delay(ms) {
  return new Promise((resolve) => {
    window.setTimeout(resolve, ms);
  });
}

async function runCaptureCountdown(totalFrames) {
  for (
    let remainingSeconds = CAPTURE_COUNTDOWN_SECONDS;
    remainingSeconds >= 1;
    remainingSeconds -= 1
  ) {
    updateCaptureProgress({
      stage: "countdown",
      currentFrame: 0,
      completedFrames: 0,
      totalFrames,
      countdownSecondsRemaining: remainingSeconds,
      progressPercent: 0,
    });
    await delay(1000);
  }
}

function setCaptureProgress(activePercent, captionZh, captionEn, percentSummaryZh, percentSummaryEn) {
  const normalizedPercent = clampProgressPercent(activePercent);
  progressCard.hidden = false;
  progressFill.style.width = `${normalizedPercent}%`;
  progressTrack.setAttribute("aria-valuenow", String(normalizedPercent));
  progressTrack.setAttribute("aria-valuetext", bi(percentSummaryZh, percentSummaryEn));
  progressPercentText.textContent = bi(percentSummaryZh, percentSummaryEn);
  progressCaption.textContent = bi(captionZh, captionEn);
}

function hideCaptureProgress() {
  progressCard.hidden = true;
  progressFill.style.width = "0%";
  progressTrack.setAttribute("aria-valuenow", "0");
  progressTrack.setAttribute("aria-valuetext", bi("拍照 0% / 合成 0%", "Capture 0% / Stacking 0%"));
  progressPercentText.textContent = bi("拍照 0% / 合成 0%", "Capture 0% / Stacking 0%");
  progressCaption.textContent = bi("準備開始拍攝", "Preparing Capture");
}

function clampProgressPercent(value) {
  if (!Number.isFinite(Number(value))) {
    return 0;
  }
  return Math.min(100, Math.max(0, Math.round(Number(value))));
}

function deriveCaptureStagePercent(progress, totalFrames, currentFrame) {
  const explicitCapturePercent = Number(progress.captureProgressPercent);
  if (Number.isFinite(explicitCapturePercent)) {
    return clampProgressPercent(explicitCapturePercent);
  }

  if (progress.stage === "countdown") {
    return 0;
  }

  if (progress.stage === "queued" || progress.stage === "locking-camera") {
    return 0;
  }

  if (progress.stage === "waiting-stationary" || progress.stage === "capturing") {
    const completedFrames = Math.min(
      totalFrames,
      Math.max(0, Number(progress.completedFrames) || Math.max(0, currentFrame - 1)),
    );
    const inFlightWeight = currentFrame > completedFrames ? 0.45 : 0;
    const captureFraction = Math.min(1, (completedFrames + inFlightWeight) / totalFrames);
    return clampProgressPercent(captureFraction * 100);
  }

  if (progress.stage === "stacking" || progress.stage === "completed") {
    return 100;
  }

  return 0;
}

function deriveStackingStagePercent(progress) {
  const explicitStackingPercent = Number(progress.stackingProgressPercent);
  if (Number.isFinite(explicitStackingPercent)) {
    return clampProgressPercent(explicitStackingPercent);
  }

  if (progress.stage === "completed") {
    return 100;
  }

  if (progress.stage === "stacking") {
    const legacyStagePercent = Number(progress.progressPercent);
    if (Number.isFinite(legacyStagePercent)) {
      return clampProgressPercent(legacyStagePercent);
    }
    return 8;
  }

  return 0;
}

function deriveActiveStagePercent(progress, capturePercent, stackingPercent) {
  if (progress.stage === "stacking" || progress.stage === "completed") {
    return stackingPercent;
  }
  return capturePercent;
}

function formatProgressSummary(capturePercent, stackingPercent) {
  return {
    zh: `拍照 ${capturePercent}% / 合成 ${stackingPercent}%`,
    en: `Capture ${capturePercent}% / Stacking ${stackingPercent}%`,
  };
}

function showCaptureError(error) {
  const message = describeError(error);
  const guidance = buildFailureGuidance();
  setErrorCardMessage(
    `${message.zh} ${guidance.zh}`.trim(),
    `${message.en} ${guidance.en}`.trim(),
    ERROR_SOURCE_CAPTURE_FLOW,
  );
}

function clearCaptureError(options = {}) {
  const { source = null, preserveStatusError = false } = options;
  const activeSource = getActiveErrorSource();
  if (preserveStatusError && activeSource === ERROR_SOURCE_CAMERA_STATUS) {
    return;
  }
  if (source && activeSource && activeSource !== source) {
    return;
  }

  errorCard.hidden = true;
  errorText.textContent = "";
  delete errorCard.dataset.errorSource;
}

function setErrorCardMessage(zhText, enText, source = ERROR_SOURCE_CAPTURE_FLOW) {
  errorText.textContent = bi(zhText, enText);
  errorCard.hidden = false;
  errorCard.dataset.errorSource = source;
  if (source === ERROR_SOURCE_CAPTURE_FLOW) {
    window.requestAnimationFrame(() => {
      errorCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
      errorCard.focus({ preventScroll: true });
    });
  }
}

function getActiveErrorSource() {
  return errorCard.dataset.errorSource || "";
}

function installPreviewStatusHandlers() {
  preview.addEventListener("error", handlePreviewElementError);
}

async function handlePreviewElementError() {
  if (!provider || !isDesktopNativeCameraFlow() || hasResult || previewSuspendedForStacking) {
    return;
  }

  try {
    cameraStatus = await provider.getStatus();
  } catch (error) {
    cameraStatus = buildFallbackStatus(error);
  }

  updateStatus(
    cameraStatus?.ready ? bi("預覽更新失敗", "Preview refresh failed") : bi("相機未就緒", "Camera not ready"),
    "blocked",
  );
  updateCaptureHint();
  syncCameraStatusErrorCard({ preserveExisting: false, previewFailure: true });
  syncUiState();
}

function syncCameraStatusErrorCard(options = {}) {
  const { preserveExisting = true, previewFailure = false } = options;
  const activeSource = getActiveErrorSource();

  if (!isDesktopNativeCameraFlow()) {
    clearCaptureError({ source: ERROR_SOURCE_CAMERA_STATUS });
    return;
  }

  if (cameraStatus?.ready && !previewFailure) {
    clearCaptureError({ source: ERROR_SOURCE_CAMERA_STATUS });
    return;
  }

  if (preserveExisting && activeSource && activeSource !== ERROR_SOURCE_CAMERA_STATUS) {
    return;
  }

  if (cameraStatus?.ready && previewFailure) {
    setErrorCardMessage(
      "桌面相機預覽串流載入失敗。請重新整理鏡頭列表，或確認相機沒有被其他程式占用後再試。",
      "The desktop camera preview stream failed to load. Refresh the camera list, or make sure no other app is using the camera, then try again.",
      ERROR_SOURCE_CAMERA_STATUS,
    );
    return;
  }

  const statusMessageZh = cameraStatus?.messageZh || "桌面原生相機尚未就緒。";
  const statusMessageEn = cameraStatus?.messageEn || "The native camera is not ready yet.";
  const guidanceZh = previewFailure
    ? "預覽更新也失敗了，請重新整理鏡頭列表，或重新插拔 USB webcam 後再試。"
    : "請確認 USB webcam 已連接、沒有被其他程式占用，必要時重新插拔後再重新整理鏡頭列表。";
  const guidanceEn = previewFailure
    ? "Preview refresh also failed. Refresh the camera list, or reconnect the USB webcam and try again."
    : "Confirm the USB webcam is connected and not in use by another app, then reconnect it if needed and refresh the camera list.";

  setErrorCardMessage(
    `${statusMessageZh} ${guidanceZh}`.trim(),
    `${statusMessageEn} ${guidanceEn}`.trim(),
    ERROR_SOURCE_CAMERA_STATUS,
  );
}

function installResultPreviewInteractions() {
  resultImage.addEventListener("click", openResultPreview);
  resultImage.addEventListener("keydown", handleResultImageKeydown);
  resultPreviewModal.addEventListener("click", handleResultPreviewBackdropClick);
  resultPreviewImage.addEventListener("load", handleResultPreviewImageLoad);
  resultPreviewViewport.addEventListener("wheel", handleResultPreviewWheel, { passive: false });
  resultPreviewViewport.addEventListener("pointerdown", handleResultPreviewPointerDown);
  resultPreviewViewport.addEventListener("pointermove", handleResultPreviewPointerMove);
  resultPreviewViewport.addEventListener("pointerup", handleResultPreviewPointerUp);
  resultPreviewViewport.addEventListener("pointercancel", handleResultPreviewPointerUp);
  resultPreviewViewport.addEventListener("dblclick", handleResultPreviewDoubleClick);
  resultZoomOutButton.addEventListener("click", () => stepResultPreviewZoom(-RESULT_PREVIEW_SCALE_STEP));
  resultZoomResetButton.addEventListener("click", resetResultPreviewTransform);
  resultZoomInButton.addEventListener("click", () => stepResultPreviewZoom(RESULT_PREVIEW_SCALE_STEP));
  closeResultPreviewButton.addEventListener("click", () => closeResultPreview({ restoreFocus: true }));
  window.addEventListener("keydown", handleResultPreviewWindowKeydown);
  window.addEventListener("resize", handleResultPreviewViewportResize);
  window.addEventListener("orientationchange", handleResultPreviewViewportResize);
  installResultPreviewResizeObserver();
}

function installResultPreviewResizeObserver() {
  if (typeof window.ResizeObserver !== "function" || resultPreviewResizeObserver) {
    return;
  }

  resultPreviewResizeObserver = new window.ResizeObserver(() => {
    handleResultPreviewViewportResize();
  });
  resultPreviewResizeObserver.observe(resultPreviewViewport);
  resultPreviewResizeObserver.observe(resultPreviewModal);
}

function handleResultImageKeydown(event) {
  if (event.key !== "Enter" && event.key !== " ") {
    return;
  }

  event.preventDefault();
  openResultPreview();
}

function openResultPreview() {
  if (isBusy || !hasResult || !currentResultUrl || resultPreviewState.open) {
    return;
  }

  resultPreviewState.open = true;
  resultPreviewReturnFocus = document.activeElement instanceof HTMLElement
    ? document.activeElement
    : resultImage;
  resultPreviewModal.hidden = false;
  resultPreviewModal.setAttribute("aria-hidden", "false");
  appShell.inert = true;
  document.body.classList.add("is-result-preview-open");
  resultPreviewImage.src = currentResultUrl;
  resetResultPreviewTransform();

  if (resultPreviewImage.complete) {
    renderResultPreviewTransform();
  }

  queueResultPreviewLayoutSync();
  window.requestAnimationFrame(() => closeResultPreviewButton.focus({ preventScroll: true }));
}

function closeResultPreview(options = {}) {
  const { restoreFocus = false } = options;

  if (!resultPreviewState.open && resultPreviewModal.hidden) {
    return;
  }

  resultPreviewState.open = false;
  resultPreviewModal.hidden = true;
  resultPreviewModal.setAttribute("aria-hidden", "true");
  appShell.inert = false;
  document.body.classList.remove("is-result-preview-open");
  resultPreviewState.pointers.clear();
  resultPreviewState.dragPointerId = null;
  resultPreviewState.pinchStartDistance = 0;
  resultPreviewViewport.classList.remove("is-panning");
  resetResultPreviewTransform();

  if (restoreFocus && hasResult) {
    const focusTarget = resultPreviewReturnFocus?.isConnected
      ? resultPreviewReturnFocus
      : resultImage;
    focusTarget.focus({ preventScroll: true });
  }
  resultPreviewReturnFocus = null;
}

function handleResultPreviewBackdropClick(event) {
  if (event.target !== resultPreviewModal) {
    return;
  }

  closeResultPreview({ restoreFocus: true });
}

function handleResultPreviewWindowKeydown(event) {
  if (!resultPreviewState.open) {
    return;
  }

  if (event.key === "Escape") {
    event.preventDefault();
    closeResultPreview({ restoreFocus: true });
    return;
  }

  if (event.key === "Tab") {
    trapResultPreviewFocus(event);
    return;
  }

  if (event.key === "+" || event.key === "=" || event.key === "Add") {
    event.preventDefault();
    stepResultPreviewZoom(RESULT_PREVIEW_SCALE_STEP);
    return;
  }

  if (event.key === "-" || event.key === "_" || event.key === "Subtract") {
    event.preventDefault();
    stepResultPreviewZoom(-RESULT_PREVIEW_SCALE_STEP);
    return;
  }

  if (event.key === "0") {
    event.preventDefault();
    resetResultPreviewTransform();
  }
}

function trapResultPreviewFocus(event) {
  const focusableElements = Array.from(
    resultPreviewDialog.querySelectorAll(
      'button:not(:disabled), [href], input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [tabindex]:not([tabindex="-1"])',
    ),
  ).filter((element) => !element.hidden && element.getClientRects().length > 0);

  if (!focusableElements.length) {
    event.preventDefault();
    resultPreviewDialog.focus({ preventScroll: true });
    return;
  }

  const firstElement = focusableElements[0];
  const lastElement = focusableElements[focusableElements.length - 1];
  const activeElement = document.activeElement;

  if (event.shiftKey && (activeElement === firstElement || !resultPreviewDialog.contains(activeElement))) {
    event.preventDefault();
    lastElement.focus({ preventScroll: true });
    return;
  }

  if (!event.shiftKey && activeElement === lastElement) {
    event.preventDefault();
    firstElement.focus({ preventScroll: true });
  }
}

function handleResultPreviewImageLoad() {
  if (!resultPreviewState.open) {
    return;
  }

  renderResultPreviewTransform();
  queueResultPreviewLayoutSync();
}

function handleResultPreviewViewportResize() {
  if (!resultPreviewState.open) {
    return;
  }

  renderResultPreviewTransform();
}

function queueResultPreviewLayoutSync() {
  window.requestAnimationFrame(() => {
    if (!resultPreviewState.open) {
      return;
    }

    renderResultPreviewTransform();
    window.requestAnimationFrame(() => {
      if (!resultPreviewState.open) {
        return;
      }

      renderResultPreviewTransform();
    });
  });
}

function handleResultPreviewWheel(event) {
  if (!resultPreviewState.open) {
    return;
  }

  event.preventDefault();
  const scaleFactor = event.deltaY < 0 ? 1.16 : 1 / 1.16;
  setResultPreviewScale(resultPreviewState.scale * scaleFactor, event.clientX, event.clientY);
}

function handleResultPreviewDoubleClick(event) {
  if (!resultPreviewState.open) {
    return;
  }

  event.preventDefault();
  const nextScale = resultPreviewState.scale > 1.4 ? RESULT_PREVIEW_MIN_SCALE : 2.4;
  setResultPreviewScale(nextScale, event.clientX, event.clientY);
}

function handleResultPreviewPointerDown(event) {
  if (!resultPreviewState.open) {
    return;
  }

  event.preventDefault();
  resultPreviewViewport.setPointerCapture?.(event.pointerId);
  resultPreviewState.pointers.set(event.pointerId, {
    x: event.clientX,
    y: event.clientY,
  });

  if (resultPreviewState.pointers.size === 1) {
    beginResultPreviewDrag(event.pointerId);
  } else if (resultPreviewState.pointers.size === 2) {
    beginResultPreviewPinch();
  }

  updateResultPreviewInteractionState();
}

function handleResultPreviewPointerMove(event) {
  if (!resultPreviewState.open || !resultPreviewState.pointers.has(event.pointerId)) {
    return;
  }

  event.preventDefault();
  resultPreviewState.pointers.set(event.pointerId, {
    x: event.clientX,
    y: event.clientY,
  });

  if (resultPreviewState.pointers.size >= 2) {
    const distance = getResultPreviewPointerDistance();
    if (distance > 0 && resultPreviewState.pinchStartDistance > 0) {
      const midpoint = getResultPreviewPointerMidpoint();
      const nextScale = resultPreviewState.pinchStartScale * (distance / resultPreviewState.pinchStartDistance);
      setResultPreviewScale(nextScale, midpoint.x, midpoint.y);
    }
    return;
  }

  if (
    resultPreviewState.dragPointerId !== event.pointerId ||
    resultPreviewState.scale <= RESULT_PREVIEW_MIN_SCALE
  ) {
    return;
  }

  const deltaX = event.clientX - resultPreviewState.dragStartPointerX;
  const deltaY = event.clientY - resultPreviewState.dragStartPointerY;
  resultPreviewState.translateX = resultPreviewState.dragStartTranslateX + deltaX;
  resultPreviewState.translateY = resultPreviewState.dragStartTranslateY + deltaY;
  renderResultPreviewTransform();
}

function handleResultPreviewPointerUp(event) {
  if (resultPreviewState.pointers.has(event.pointerId)) {
    resultPreviewState.pointers.delete(event.pointerId);
  }

  resultPreviewViewport.releasePointerCapture?.(event.pointerId);

  if (resultPreviewState.pointers.size >= 2) {
    beginResultPreviewPinch();
  } else if (resultPreviewState.pointers.size === 1) {
    const [pointerId] = resultPreviewState.pointers.keys();
    beginResultPreviewDrag(pointerId);
    resultPreviewState.pinchStartDistance = 0;
  } else {
    resultPreviewState.dragPointerId = null;
    resultPreviewState.pinchStartDistance = 0;
  }

  updateResultPreviewInteractionState();
}

function beginResultPreviewDrag(pointerId) {
  const pointer = resultPreviewState.pointers.get(pointerId);
  if (!pointer) {
    return;
  }

  resultPreviewState.dragPointerId = pointerId;
  resultPreviewState.dragStartPointerX = pointer.x;
  resultPreviewState.dragStartPointerY = pointer.y;
  resultPreviewState.dragStartTranslateX = resultPreviewState.translateX;
  resultPreviewState.dragStartTranslateY = resultPreviewState.translateY;
}

function beginResultPreviewPinch() {
  resultPreviewState.dragPointerId = null;
  resultPreviewState.pinchStartDistance = getResultPreviewPointerDistance();
  resultPreviewState.pinchStartScale = resultPreviewState.scale;
}

function getResultPreviewPointerDistance() {
  const [firstPointer, secondPointer] = [...resultPreviewState.pointers.values()];
  if (!firstPointer || !secondPointer) {
    return 0;
  }

  return Math.hypot(secondPointer.x - firstPointer.x, secondPointer.y - firstPointer.y);
}

function getResultPreviewPointerMidpoint() {
  const [firstPointer, secondPointer] = [...resultPreviewState.pointers.values()];
  if (!firstPointer || !secondPointer) {
    return { x: window.innerWidth / 2, y: window.innerHeight / 2 };
  }

  return {
    x: (firstPointer.x + secondPointer.x) / 2,
    y: (firstPointer.y + secondPointer.y) / 2,
  };
}

function updateResultPreviewInteractionState() {
  const isZoomed = resultPreviewState.scale > RESULT_PREVIEW_MIN_SCALE;
  const isPanning = resultPreviewState.scale > RESULT_PREVIEW_MIN_SCALE && resultPreviewState.pointers.size > 0;
  resultPreviewViewport.classList.toggle("is-zoomed", isZoomed);
  resultPreviewViewport.classList.toggle("is-panning", isPanning);
}

function stepResultPreviewZoom(delta) {
  const nextScale = resultPreviewState.scale + delta;
  setResultPreviewScale(nextScale);
}

function setResultPreviewScale(nextScale, clientX = null, clientY = null) {
  if (!resultPreviewState.open) {
    return;
  }

  const clampedScale = clampNumber(nextScale, RESULT_PREVIEW_MIN_SCALE, RESULT_PREVIEW_MAX_SCALE);
  const currentScale = resultPreviewState.scale;

  if (Math.abs(clampedScale - currentScale) < 0.001) {
    return;
  }

  const origin = getResultPreviewOrigin(clientX, clientY);
  const scaleRatio = clampedScale / currentScale;
  resultPreviewState.translateX = origin.x - scaleRatio * (origin.x - resultPreviewState.translateX);
  resultPreviewState.translateY = origin.y - scaleRatio * (origin.y - resultPreviewState.translateY);
  resultPreviewState.scale = clampedScale;

  if (clampedScale === RESULT_PREVIEW_MIN_SCALE) {
    resultPreviewState.translateX = 0;
    resultPreviewState.translateY = 0;
  }

  renderResultPreviewTransform();
}

function resetResultPreviewTransform() {
  resultPreviewState.scale = RESULT_PREVIEW_MIN_SCALE;
  resultPreviewState.translateX = 0;
  resultPreviewState.translateY = 0;
  renderResultPreviewTransform();
}

function renderResultPreviewTransform() {
  const clampedTranslation = clampResultPreviewTranslation(
    resultPreviewState.translateX,
    resultPreviewState.translateY,
    resultPreviewState.scale,
  );

  resultPreviewState.translateX = clampedTranslation.x;
  resultPreviewState.translateY = clampedTranslation.y;
  resultPreviewImage.style.transform = `translate3d(${clampedTranslation.x}px, ${clampedTranslation.y}px, 0) scale(${resultPreviewState.scale})`;
  resultPreviewZoomValue.textContent = `${Math.round(resultPreviewState.scale * 100)}%`;
  resultZoomOutButton.disabled = resultPreviewState.scale <= RESULT_PREVIEW_MIN_SCALE;
  resultZoomInButton.disabled = resultPreviewState.scale >= RESULT_PREVIEW_MAX_SCALE;
  resultZoomResetButton.disabled =
    resultPreviewState.scale === RESULT_PREVIEW_MIN_SCALE &&
    clampedTranslation.x === 0 &&
    clampedTranslation.y === 0;
  updateResultPreviewInteractionState();
}

function clampResultPreviewTranslation(translateX, translateY, scale) {
  const metrics = getResultPreviewMetrics();
  if (!metrics) {
    return { x: 0, y: 0 };
  }

  const maxTranslateX = Math.max(0, (metrics.fittedWidth * scale - metrics.fittedWidth) / 2);
  const maxTranslateY = Math.max(0, (metrics.fittedHeight * scale - metrics.fittedHeight) / 2);
  return {
    x: clampNumber(translateX, -maxTranslateX, maxTranslateX),
    y: clampNumber(translateY, -maxTranslateY, maxTranslateY),
  };
}

function getResultPreviewMetrics() {
  const viewportRect = resultPreviewViewport.getBoundingClientRect();
  if (!viewportRect.width || !viewportRect.height) {
    return null;
  }

  const naturalWidth = resultPreviewImage.naturalWidth || viewportRect.width;
  const naturalHeight = resultPreviewImage.naturalHeight || viewportRect.height;
  const imageRatio = naturalWidth / naturalHeight;
  const viewportRatio = viewportRect.width / viewportRect.height;
  let fittedWidth = viewportRect.width;
  let fittedHeight = viewportRect.height;

  if (imageRatio > viewportRatio) {
    fittedHeight = fittedWidth / imageRatio;
  } else {
    fittedWidth = fittedHeight * imageRatio;
  }

  return {
    fittedWidth,
    fittedHeight,
    viewportLeft: viewportRect.left,
    viewportTop: viewportRect.top,
    viewportWidth: viewportRect.width,
    viewportHeight: viewportRect.height,
  };
}

function getResultPreviewOrigin(clientX, clientY) {
  const metrics = getResultPreviewMetrics();
  if (!metrics) {
    return { x: 0, y: 0 };
  }

  const resolvedClientX = clientX ?? metrics.viewportLeft + metrics.viewportWidth / 2;
  const resolvedClientY = clientY ?? metrics.viewportTop + metrics.viewportHeight / 2;
  return {
    x: resolvedClientX - metrics.viewportLeft - metrics.viewportWidth / 2,
    y: resolvedClientY - metrics.viewportTop - metrics.viewportHeight / 2,
  };
}

function installViewportPreviewRefresh() {
  const scheduleRefresh = () => {
    if (viewportRefreshTimer) {
      window.clearTimeout(viewportRefreshTimer);
    }
    viewportRefreshTimer = window.setTimeout(() => {
      viewportRefreshTimer = 0;
      refreshPreviewAfterViewportChange();
    }, 120);
  };

  window.addEventListener("orientationchange", scheduleRefresh);
  window.addEventListener("resize", scheduleRefresh);
  window.addEventListener("focusstack:force-preview-refresh", scheduleRefresh);
}

function refreshPreviewAfterViewportChange() {
  if (hasResult || isBusy || !provider) {
    return;
  }

  preview.classList.add("is-visible");
  if (typeof provider.forcePreviewRefresh === "function") {
    provider.forcePreviewRefresh(preview);
    return;
  }
  attachLivePreviewIfAllowed();
}

async function fallbackSaveResult(blob, fileName) {
  const objectUrl = URL.createObjectURL(blob);
  try {
    const anchor = document.createElement("a");
    anchor.href = objectUrl;
    anchor.download = fileName;
    anchor.click();
  } finally {
    window.setTimeout(() => URL.revokeObjectURL(objectUrl), 500);
  }
  return {
    saved: true,
    locationZh: "瀏覽器下載位置",
    locationEn: "the browser download location",
    fileName,
  };
}

function updateCaptureProgress(progress) {
  if (!progress) {
    return;
  }

  const totalFrames = Math.max(1, Number(progress.totalFrames) || 1);
  const currentFrame = Math.min(
    totalFrames,
    Math.max(0, Number(progress.currentFrame) || 0),
  );
  const capturePercent = deriveCaptureStagePercent(progress, totalFrames, currentFrame);
  const stackingPercent = deriveStackingStagePercent(progress);
  const activePercent = deriveActiveStagePercent(progress, capturePercent, stackingPercent);
  const progressSummary = formatProgressSummary(capturePercent, stackingPercent);

  if (progress.stage === "countdown") {
    const remainingSeconds = Math.max(
      1,
      Number(progress.countdownSecondsRemaining) || CAPTURE_COUNTDOWN_SECONDS,
    );
    updateStatus(
      bi(
        `${remainingSeconds} 秒後開始拍攝… (${progressSummary.zh})`,
        `Starting in ${remainingSeconds}s... (${progressSummary.en})`,
      ),
    );
    setHelperText(
      `已按下拍照，將在 ${remainingSeconds} 秒後開始拍攝 ${totalFrames} 張，請放開手機並保持穩定。`,
      `Capture starts in ${remainingSeconds} second(s) for ${totalFrames} frame(s). Release the phone and keep it steady.`,
    );
    setCaptureProgress(
      activePercent,
      `倒數 ${remainingSeconds} 秒`,
      `Starting in ${remainingSeconds}s`,
      progressSummary.zh,
      progressSummary.en,
    );
    return;
  }

  if (progress.stage === "queued") {
    updateStatus(bi(`準備開始拍攝… (${progressSummary.zh})`, `Preparing Capture... (${progressSummary.en})`));
    setHelperText(
      `正在準備拍攝 ${totalFrames} 張，目前 ${progressSummary.zh}，請保持鏡頭與主體穩定。`,
      `Preparing to capture ${totalFrames} frame(s). ${progressSummary.en}. Keep the camera and subject steady.`,
    );
    setCaptureProgress(activePercent, "正在準備拍攝", "Preparing Capture", progressSummary.zh, progressSummary.en);
    return;
  }

  if (progress.stage === "locking-camera") {
    updateStatus(bi("正在鎖定鏡頭與曝光…", "Locking lens and exposure..."), "busy");
    setReadinessText(
      "正在鎖定實體鏡頭、變焦／裁切、AE 與 AWB；完成前請勿移動手機。",
      "Locking the physical camera, zoom/crop, AE, and AWB. Keep the phone still.",
    );
    setCaptureProgress(activePercent, "鎖定鏡頭與曝光", "Locking lens and exposure", progressSummary.zh, progressSummary.en);
    return;
  }

  if (progress.stage === "waiting-stationary") {
    const displayFrame = Math.max(1, currentFrame);
    updateStatus(
      bi(
        `等待鏡頭穩定 ${displayFrame}/${totalFrames}`,
        `Waiting for lens ${displayFrame}/${totalFrames}`,
      ),
      "busy",
    );
    setReadinessText(
      `第 ${displayFrame} 張正在等待鏡頭 stationary 與實測焦距穩定，尚未按下快門。`,
      `Frame ${displayFrame} is waiting for a stationary lens and measured focus before capture.`,
    );
    setCaptureProgress(
      activePercent,
      `等待鏡頭穩定 ${displayFrame} / ${totalFrames}`,
      `Waiting for lens ${displayFrame} of ${totalFrames}`,
      progressSummary.zh,
      progressSummary.en,
    );
    return;
  }

  if (progress.stage === "capturing") {
    const displayFrame = Math.max(1, currentFrame);
    updateStatus(
      bi(
        `正在拍攝 ${displayFrame}/${totalFrames} (${progressSummary.zh})`,
        `Capturing ${displayFrame}/${totalFrames} (${progressSummary.en})`,
      ),
    );
    setHelperText(
      `目前正在拍攝第 ${displayFrame} / ${totalFrames} 張，目前 ${progressSummary.zh}，請保持穩定與補光。`,
      `Capturing frame ${displayFrame} of ${totalFrames}. ${progressSummary.en}. Keep the scene steady and well lit.`,
    );
    setCaptureProgress(
      activePercent,
      `正在拍攝第 ${displayFrame} / ${totalFrames} 張`,
      `Capturing Frame ${displayFrame} of ${totalFrames}`,
      progressSummary.zh,
      progressSummary.en,
    );
    return;
  }

  if (progress.stage === "stacking") {
    void suspendPreviewForStacking();
    updateStatus(
      bi(
        `拍攝完成，畫面合成中… (${progressSummary.zh})`,
        `Capture Finished, Stacking... (${progressSummary.en})`,
      ),
    );
    setHelperText(
      `已完成 ${totalFrames} 張拍攝，正在合成完成圖，目前 ${progressSummary.zh}，請稍候。`,
      `${totalFrames} frame(s) captured. The final image is being stacked now. ${progressSummary.en}.`,
    );
    setCaptureProgress(activePercent, "畫面合成中", "Stacking in Progress", progressSummary.zh, progressSummary.en);
    return;
  }

  if (progress.stage === "completed") {
    setCaptureProgress(100, "合成完成", "Stacking Complete", progressSummary.zh, progressSummary.en);
    updateStatus(
      progress.processingMs
        ? bi(`合成完成 ${progress.processingMs} ms`, `Stacking Complete ${progress.processingMs} ms`)
        : bi("合成完成", "Stacking Complete"),
    );
    return;
  }

  if (progress.stage === "failed") {
    hideCaptureProgress();
  }
}

function schedulePreviewFocusForHandle(handle) {
  if (hasResult || isBusy || !cameraStatus?.ready || !cameraStatus?.focus?.manualFocusSupported) {
    return;
  }

  const focusRange = getFocusRangeSelection();
  const focusRatio = handle === "start" ? focusRange.startRatio : focusRange.endRatio;

  pendingPreviewFocus = {
    handle,
    focusRatio,
  };

  if (previewFocusDebounceTimer) {
    window.clearTimeout(previewFocusDebounceTimer);
  }

  previewFocusDebounceTimer = window.setTimeout(() => {
    previewFocusDebounceTimer = 0;
    flushPreviewFocusUpdate();
  }, 75);
}

async function flushPreviewFocusUpdate() {
  if (!pendingPreviewFocus || previewFocusRequestInFlight || hasResult || isBusy) {
    return;
  }

  const request = pendingPreviewFocus;
  pendingPreviewFocus = null;
  previewFocusRequestInFlight = true;

  try {
    cameraStatus = await provider.setPreviewFocus(request.focusRatio);
    updateCaptureHint();
  } catch (error) {
    updateStatus(bi("預覽焦點更新失敗", "Preview Focus Update Failed"));
    showCaptureError(error);
  } finally {
    previewFocusRequestInFlight = false;
    if (pendingPreviewFocus) {
      flushPreviewFocusUpdate();
    }
  }
}

function readSavedUiLanguage() {
  try {
    return window.localStorage.getItem("focus-stack-ui-language") === "en" ? "en" : "zh";
  } catch (error) {
    return "zh";
  }
}

function handleLanguageToggle() {
  if (isBusy) {
    return;
  }
  uiLanguage = uiLanguage === "zh" ? "en" : "zh";
  try {
    window.localStorage.setItem("focus-stack-ui-language", uiLanguage);
  } catch (error) {
    console.warn("Unable to save UI language preference", error);
  }
  applyUiLanguage({ refreshDynamic: true });
}

function applyUiLanguage(options = {}) {
  const { refreshDynamic = true } = options;
  document.documentElement.lang = uiLanguage === "zh" ? "zh-Hant" : "en";
  document.title = uiLanguage === "zh"
    ? "Focus Stack Studio 焦點堆疊工作室"
    : "Focus Stack Studio";

  for (const element of document.querySelectorAll("[data-zh][data-en]")) {
    element.textContent = uiLanguage === "zh" ? element.dataset.zh : element.dataset.en;
  }

  languageToggleButton.textContent = uiLanguage === "zh" ? "EN" : "中文";
  languageToggleButton.setAttribute(
    "aria-label",
    uiLanguage === "zh" ? "Switch interface to English" : "切換介面為繁體中文",
  );
  preview.alt = bi("相機即時預覽", "Live camera preview");
  resultImage.alt = bi("完成的焦點堆疊照片", "Completed focus-stacked image");
  resultImage.setAttribute("aria-label", bi("開啟完成圖檢查", "Open result inspection"));
  resultPreviewImage.alt = bi("完成品放大預覽", "Magnified result preview");
  cameraSelect.setAttribute("aria-label", bi("鏡頭選擇", "Camera selection"));
  progressTrack.setAttribute("aria-label", bi("拍攝與合成進度", "Capture and stacking progress"));

  if (!refreshDynamic) {
    return;
  }

  renderCameraOptions();
  renderCaptureCountValue();
  updateFocusRangeUi();
  updateCameraReadinessStatus();
  updateCaptureHint();
  syncUiState();
}

function bi(zhText, enText) {
  return uiLanguage === "zh" ? zhText : enText;
}

function formatError(error) {
  const message = getRawErrorMessage(error);
  if (message) {
    return message;
  }
  return bi("發生未預期的錯誤。", "An unexpected error occurred.");
}

function describeError(error) {
  const message = getRawErrorMessage(error);
  if (!message) {
    return {
      zh: "拍攝流程回傳未預期的錯誤。",
      en: "The capture pipeline returned an unexpected error.",
    };
  }

  if (message.includes(" / ")) {
    const [zh, en] = message.split(" / ", 2).map((part) => part.trim());
    return {
      zh: zh || message,
      en: en || zh || message,
    };
  }

  return {
    zh: `拍攝流程回傳：${message}`,
    en: `Capture pipeline reported: ${message}`,
  };
}

function getRawErrorMessage(error) {
  if (error instanceof Error && typeof error.message === "string") {
    return error.message.trim();
  }

  if (typeof error === "string") {
    return error.trim();
  }

  if (error && typeof error === "object") {
    if (typeof error.error === "string") {
      return error.error.trim();
    }
    if (typeof error.message === "string") {
      return error.message.trim();
    }
    try {
      return JSON.stringify(error);
    } catch (jsonError) {
      console.warn("Unable to serialize error payload", jsonError);
    }
  }

  return "";
}

function buildFailureGuidance() {
  const focus = cameraStatus?.focus ?? {};
  if (!cameraStatus?.ready) {
    return {
      zh: "目前相機沒有回到就緒狀態，請先重新整理鏡頭列表或重新開啟 App。",
      en: "The camera is not ready again yet. Refresh the camera list or reopen the app first.",
    };
  }

  if (!focus.manualFocusSupported) {
    return {
      zh: "目前鏡頭回報不支援手動焦距，請切換其他鏡頭後再試。",
      en: "The current lens reports no manual focus support. Try switching to another camera.",
    };
  }

  return {
    zh: "建議先縮小焦距範圍、減少拍照張數，並保持補光與固定後再重試。",
    en: "Try a smaller focus range, fewer frames, and steadier lighting or support before trying again.",
  };
}

function installSliderInteractionGuards() {
  const sliders = [focusStartSlider, focusEndSlider];
  sliders.forEach((slider) => {
    slider.addEventListener("pointerdown", lockPageScrollForSlider);
    slider.addEventListener("pointerup", unlockPageScrollForSlider);
    slider.addEventListener("pointercancel", unlockPageScrollForSlider);
    slider.addEventListener("change", unlockPageScrollForSlider);
    slider.addEventListener("touchstart", lockPageScrollForSlider, { passive: true });
    slider.addEventListener("touchend", unlockPageScrollForSlider, { passive: true });
    slider.addEventListener("touchcancel", unlockPageScrollForSlider, { passive: true });
  });

  document.addEventListener("pointerup", unlockPageScrollForSlider);
  document.addEventListener("pointercancel", unlockPageScrollForSlider);
  document.addEventListener("touchend", unlockPageScrollForSlider, { passive: true });
  document.addEventListener("touchcancel", unlockPageScrollForSlider, { passive: true });
  window.addEventListener("blur", unlockPageScrollForSlider);
}

function lockPageScrollForSlider(event) {
  if (sliderInteractionActive) {
    return;
  }

  sliderScrollLockY = window.scrollY;
  sliderInteractionActive = true;
  document.body.style.top = `-${sliderScrollLockY}px`;
  document.body.classList.add("is-slider-adjusting");
}

function unlockPageScrollForSlider() {
  if (!sliderInteractionActive) {
    return;
  }

  sliderInteractionActive = false;
  document.body.classList.remove("is-slider-adjusting");
  document.body.style.removeProperty("top");
  window.scrollTo(0, sliderScrollLockY);

  if (previewFocusDebounceTimer) {
    window.clearTimeout(previewFocusDebounceTimer);
    previewFocusDebounceTimer = 0;
  }
  flushPreviewFocusUpdate();
}

function formatNumber(value) {
  return Number(value).toFixed(value > 10 ? 0 : 2).replace(/\.00$/, "");
}

function clampNumber(value, minimum, maximum) {
  return Math.min(maximum, Math.max(minimum, Number(value) || 0));
}

function timestamp() {
  const now = new Date();
  const pad = (value) => String(value).padStart(2, "0");
  return [
    now.getFullYear(),
    pad(now.getMonth() + 1),
    pad(now.getDate()),
    "-",
    pad(now.getHours()),
    pad(now.getMinutes()),
    pad(now.getSeconds()),
  ].join("");
}

async function registerServiceWorker() {
  if (!("serviceWorker" in navigator)) {
    return;
  }

  if (typeof window.FocusStackAndroid !== "undefined") {
    return;
  }

  const isLocalRun =
    window.location.hostname === "127.0.0.1" || window.location.hostname === "localhost";

  if (isLocalRun) {
    try {
      const registrations = await navigator.serviceWorker.getRegistrations();
      await Promise.all(registrations.map((registration) => registration.unregister()));

      if ("caches" in window) {
        const keys = await window.caches.keys();
        await Promise.all(
          keys
            .filter((key) => key.startsWith("focus-stack-studio"))
            .map((key) => window.caches.delete(key)),
        );
      }
    } catch (error) {
      console.warn("Service worker cleanup failed", error);
    }
    return;
  }

  try {
    await navigator.serviceWorker.register("service-worker.js");
  } catch (error) {
    console.warn("Service worker registration failed", error);
  }
}

package com.focusstack.studio.camera

import android.content.ContentValues
import android.content.Context
import android.content.pm.ApplicationInfo
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.YuvImage
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.media.MediaScannerConnection
import android.media.ExifInterface
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.provider.MediaStore
import android.util.Base64
import android.util.Log
import android.util.Size
import android.view.Surface
import androidx.activity.ComponentActivity
import androidx.camera.camera2.interop.Camera2CameraControl
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.CaptureRequestOptions
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.util.Locale
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CountDownLatch
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs


private const val PREVIEW_WIDTH = 960
private const val PREVIEW_HEIGHT = 720
private const val CAPTURE_FALLBACK_WIDTH = 1600
private const val CAPTURE_FALLBACK_HEIGHT = 1200
private const val STILL_CAPTURE_TARGET_AREA = 12_000_000L
private const val STILL_CAPTURE_MIN_ACCEPTABLE_AREA = 8_000_000L
private const val STILL_CAPTURE_MAX_ACCEPTABLE_AREA = 13_500_000L
private const val STILL_CAPTURE_ASPECT_TOLERANCE = 0.045f
private const val FOCUS_SETTLE_MS = 180L
private const val LENS_STATIONARY_TIMEOUT_MS = 3_000L
private const val CAPTURE_RESULT_TIMEOUT_MS = 2_500L
private const val CAMERA_OPTION_TIMEOUT_MS = 4_000L
private const val STILL_CAPTURE_TIMEOUT_MS = 15_000L
private const val PREVIEW_JPEG_QUALITY = 74
private const val CAPTURE_PROGRESS_MAX = 58
private const val STACKING_PROGRESS_START = 59
private const val STACKING_PROGRESS_END = 99
private const val CAPTURE_DEBUG_TAG = "FocusStackDebug"
private const val CAPTURE_DEBUG_ROOT_DIR = "focus-stack-debug"
private const val CAPTURE_DEBUG_JPEG_QUALITY = 95
private const val PENDING_CAPTURE_ROOT_DIR = "focus-stack-pending"
private const val STACK_WORKING_ROOT_DIR = "focus-stack-working"
private const val STACK_WORKING_JPEG_QUALITY = 92
private const val STACK_WORKING_MAX_EDGE_DEFAULT = 1280
private const val STACK_WORKING_MAX_EDGE_MEDIUM = 1152
private const val STACK_WORKING_MAX_EDGE_HIGH = 1080
private const val STACK_WORKING_MAX_EDGE_EXTREME = 1024
private const val ADAPTIVE_MAX_SUPPLEMENTAL_FRAMES = 4
private const val ENABLE_SHARED_PYTHON_DIAGNOSTICS = false

private enum class StabilizationMode {
    OFF,
    OPTICAL,
    PREVIEW,
    VIDEO,
}

private data class StabilizationProfile(
    val preferredMode: StabilizationMode,
    val opticalSupported: Boolean,
    val previewSupported: Boolean,
    val videoSupported: Boolean,
) {
    val supported: Boolean
        get() = opticalSupported || previewSupported || videoSupported
}

private data class CameraProfile(
    val cameraId: String,
    val lensFacing: Int?,
    val manualFocusSupported: Boolean,
    val autofocusSupported: Boolean,
    val minFocusDistance: Float,
    val closestFocusDistanceCm: Float?,
    val focalLengthsMm: FloatArray,
    val nominalFocalLengthMm: Float?,
    val logicalMultiCamera: Boolean,
    val physicalCameraIds: Set<String>,
    val stabilization: StabilizationProfile,
    val telephotoCandidate: Boolean,
    val ultraWideCandidate: Boolean,
    val macroCandidate: Boolean,
    val teleMacroCandidate: Boolean,
)

private enum class CaptureOutputMode(
    val wireValue: String,
    val includesRawFrames: Boolean,
) {
    STACK_ONLY("stack-only", false),
    STACK_AND_RAW("stack-and-raw", true),
    ;

    companion object {
        fun fromWireValue(value: String?): CaptureOutputMode {
            return entries.firstOrNull { mode -> mode.wireValue == value } ?: STACK_ONLY
        }
    }
}

private data class DebugCapturedFrame(
    val index: Int,
    val focusDistance: Float,
    val fileName: String,
    val width: Int,
    val height: Int,
    val dngFileName: String? = null,
)

private data class CapturedStill(
    val bitmap: Bitmap,
    val jpegFile: File,
    val dngFile: File?,
    val metadata: CapturedFrameMetadata,
)

private data class CaptureResultSnapshot(
    val sequence: Long,
    val logicalCameraId: String,
    val physicalCameraId: String?,
    val focusDistance: Float?,
    val focalLengthMm: Float?,
    val lensState: Int?,
    val zoomRatio: Float?,
    val cropRegion: Rect?,
    val exposureTimeNs: Long?,
    val sensitivityIso: Int?,
    val aeLocked: Boolean?,
    val aeState: Int?,
    val awbMode: Int?,
    val awbLocked: Boolean?,
    val awbState: Int?,
    val awbGains: FloatArray?,
    val sensorTimestampNs: Long?,
    val distortionCorrectionMode: Int?,
    val jpegOrientationDegrees: Int?,
    val stillCapture: Boolean,
)

private data class SweepCaptureLock(
    val logicalCameraId: String,
    val physicalCameraId: String,
    val focalLengthMm: Float,
    val zoomRatio: Float,
    val cropRegion: Rect,
    val aeLockSupported: Boolean,
    val awbLockSupported: Boolean,
    val distortionCorrectionMode: Int?,
)

private class CaptureDiagnosticsSession(
    val runId: String,
    val outputDir: File,
    val cameraId: String,
    val request: NativeFocusSweepRequest,
    val captureOutputMode: CaptureOutputMode,
    val focusMin: Float,
    val focusMax: Float,
    val plannedFocusPositions: MutableList<Float>,
    val captureTargetSize: Size,
    val startedAtEpochMs: Long,
) {
    val capturedFrames: MutableList<DebugCapturedFrame> = mutableListOf()
    val logs: MutableList<String> = mutableListOf()
}

private class PendingCaptureBundle(
    val runId: String,
    val outputDir: File,
    val rawFramesDir: File,
    val cameraId: String,
    val request: NativeFocusSweepRequest,
    val focusMin: Float,
    val focusMax: Float,
    val plannedFocusPositions: MutableList<Float>,
    val captureTargetSize: Size,
    val startedAtEpochMs: Long,
) {
    val capturedFrames: MutableList<DebugCapturedFrame> = mutableListOf()
    var processingMs: Long? = null
    var stackedResultWidth: Int? = null
    var stackedResultHeight: Int? = null
}

class AndroidCameraController(
    private val activity: ComponentActivity,
    private val appContext: Context,
) {
    private val cameraManager = appContext.getSystemService(CameraManager::class.java)
    private val mainHandler = Handler(Looper.getMainLooper())
    private val analysisExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private val captureExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private val captureJobExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private val cameraProviderFuture = ProcessCameraProvider.getInstance(appContext)
    private val operationLock = Any()
    private val captureJobs = ConcurrentHashMap<String, CaptureJobSnapshot>()
    private val captureResultSequence = AtomicLong(0L)
    private val captureDiagnosticsEnabled =
        (appContext.applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE) != 0
    private var latestPendingCaptureBundle: PendingCaptureBundle? = null

    @Volatile
    private var permissionGranted = false

    @Volatile
    private var latestPreviewBase64: String = ""

    @Volatile
    private var previewSuspended = false

    @Volatile
    private var selectedCameraId: String? = null

    @Volatile
    private var selectedPhysicalCameraId: String? = null

    @Volatile
    private var latestCaptureResult: CaptureResultSnapshot? = null

    @Volatile
    private var latestStillCaptureResult: CaptureResultSnapshot? = null

    @Volatile
    private var cameraProviderReady = false

    @Volatile
    private var currentFocusDistance: Float? = null

    @Volatile
    private var currentDisplayRotation: Int = Surface.ROTATION_0

    @Volatile
    private var currentAppliedStabilizationMode: StabilizationMode = StabilizationMode.OFF

    @Volatile
    private var currentStabilizationFallback = false

    @Volatile
    private var currentStillCaptureSize: Size = Size(CAPTURE_FALLBACK_WIDTH, CAPTURE_FALLBACK_HEIGHT)

    private var selectedCameraIndex: Int? = null
    private var imageAnalysis: ImageAnalysis? = null
    private var imageCapture: ImageCapture? = null
    private var boundCamera: Camera? = null
    private var cameraProvider: ProcessCameraProvider? = null
    private var rawJpegCaptureSupported: Boolean = false

    private val sessionCaptureCallback = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(
            session: CameraCaptureSession,
            request: CaptureRequest,
            result: TotalCaptureResult,
        ) {
            val logicalId = selectedCameraId ?: return
            val gains = result.get(CaptureResult.COLOR_CORRECTION_GAINS)
            val captureIntent = request.get(CaptureRequest.CONTROL_CAPTURE_INTENT)
            val snapshot = CaptureResultSnapshot(
                sequence = captureResultSequence.incrementAndGet(),
                logicalCameraId = logicalId,
                physicalCameraId = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    result.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID)
                } else {
                    null
                },
                focusDistance = result.get(CaptureResult.LENS_FOCUS_DISTANCE),
                focalLengthMm = result.get(CaptureResult.LENS_FOCAL_LENGTH),
                lensState = result.get(CaptureResult.LENS_STATE),
                zoomRatio = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                    result.get(CaptureResult.CONTROL_ZOOM_RATIO)
                } else {
                    null
                },
                cropRegion = result.get(CaptureResult.SCALER_CROP_REGION)?.let { Rect(it) },
                exposureTimeNs = result.get(CaptureResult.SENSOR_EXPOSURE_TIME),
                sensitivityIso = result.get(CaptureResult.SENSOR_SENSITIVITY),
                aeLocked = result.get(CaptureResult.CONTROL_AE_LOCK),
                aeState = result.get(CaptureResult.CONTROL_AE_STATE),
                awbMode = result.get(CaptureResult.CONTROL_AWB_MODE),
                awbLocked = result.get(CaptureResult.CONTROL_AWB_LOCK),
                awbState = result.get(CaptureResult.CONTROL_AWB_STATE),
                awbGains = gains?.let {
                    floatArrayOf(it.red, it.greenEven, it.greenOdd, it.blue)
                },
                sensorTimestampNs = result.get(CaptureResult.SENSOR_TIMESTAMP),
                distortionCorrectionMode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                    result.get(CaptureResult.DISTORTION_CORRECTION_MODE)
                } else {
                    null
                },
                jpegOrientationDegrees = result.get(CaptureResult.JPEG_ORIENTATION),
                stillCapture = captureIntent == CaptureRequest.CONTROL_CAPTURE_INTENT_STILL_CAPTURE ||
                    captureIntent == CaptureRequest.CONTROL_CAPTURE_INTENT_ZERO_SHUTTER_LAG,
            )
            latestCaptureResult = snapshot
            if (snapshot.stillCapture) {
                latestStillCaptureResult = snapshot
            }
        }
    }

    init {
        cameraProviderFuture.addListener(
            {
                runCatching {
                    cameraProvider = cameraProviderFuture.get()
                    cameraProviderReady = true
                    if (permissionGranted && selectedCameraId == null) {
                        ensureDefaultCameraSelected()
                    }
                }.onFailure {
                    cameraProviderReady = false
                }
            },
            ContextCompat.getMainExecutor(appContext),
        )
    }

    fun updatePermissionState(granted: Boolean) {
        synchronized(operationLock) {
            permissionGranted = granted
            if (!granted) {
                clearPendingCaptureBundle()
                latestPreviewBase64 = ""
                previewSuspended = false
                selectedCameraId = null
                selectedPhysicalCameraId = null
                latestCaptureResult = null
                latestStillCaptureResult = null
                selectedCameraIndex = null
                currentFocusDistance = null
                currentAppliedStabilizationMode = StabilizationMode.OFF
                currentStabilizationFallback = false
                currentStillCaptureSize = Size(CAPTURE_FALLBACK_WIDTH, CAPTURE_FALLBACK_HEIGHT)
                runOnMainBlocking {
                    cameraProvider?.unbindAll()
                    imageAnalysis = null
                    imageCapture = null
                    boundCamera = null
                }
            }
        }
    }

    fun ensureDefaultCameraSelected() {
        if (!permissionGranted || selectedCameraId != null || !cameraProviderReady) {
            return
        }
        val cameras = getCameraIds()
        if (cameras.isNotEmpty()) {
            selectCameraInternal(0)
        }
    }

    fun updateDisplayRotation(rotation: Int) {
        synchronized(operationLock) {
            currentDisplayRotation = rotation
            runOnMainBlocking {
                imageAnalysis?.targetRotation = rotation
                imageCapture?.targetRotation = rotation
            }
        }
    }

    fun listCamerasJson(): String {
        val array = JSONArray()
        val cameraIds = getCameraIds()
        val currentIndex = selectedCameraIndex

        cameraIds.forEachIndexed { index, cameraId ->
            val profile = buildCameraProfile(cameraId, cameraIds)
            val labels = buildCameraLabel(index, profile)
            array.put(
                JSONObject()
                    .put("cameraIndex", index)
                    .put("cameraId", cameraId)
                    .put("lensFacing", buildLensFacingValue(profile.lensFacing))
                    .put("labelZh", labels.first)
                    .put("labelEn", labels.second)
                    .put("manualFocusSupported", profile.manualFocusSupported)
                    .put("autofocusSupported", profile.autofocusSupported)
                    .put(
                        "focalLengthMm",
                        profile.nominalFocalLengthMm?.toDouble() ?: JSONObject.NULL,
                    )
                    .put(
                        "closestFocusDistanceCm",
                        profile.closestFocusDistanceCm?.toDouble() ?: JSONObject.NULL,
                    )
                    .put("telephotoCandidate", profile.telephotoCandidate)
                    .put("macroCandidate", profile.macroCandidate)
                    .put("teleMacroCandidate", profile.teleMacroCandidate)
                    .put("logicalMultiCamera", profile.logicalMultiCamera)
                    .put("stabilizationSupported", profile.stabilization.supported)
                    .put(
                        "stabilizationMode",
                        stabilizationModeKey(profile.stabilization.preferredMode),
                    )
                    .put("selected", currentIndex == index),
            )
        }

        return array.toString()
    }

    fun selectCameraJson(cameraIndex: Int): String {
        selectCameraInternal(cameraIndex)
        return getCameraStatusJson()
    }

    fun getCameraStatusJson(): String {
        ensureDefaultCameraSelected()
        val cameraIds = getCameraIds()
        val selectedIndex = selectedCameraIndex
        val selectedId = selectedCameraId

        if (!permissionGranted) {
            return buildStatusJson(
                ready = false,
                cameraIndex = selectedIndex,
                focus = buildFocusJson(cameraId = null, characteristics = null),
                messageZh = "尚未取得相機權限，Android 原生相機無法啟動。",
                messageEn = "Camera permission has not been granted, so the Android native camera cannot start.",
            ).toString()
        }

        if (cameraIds.isEmpty()) {
            return buildStatusJson(
                ready = false,
                cameraIndex = null,
                focus = buildFocusJson(cameraId = null, characteristics = null),
                messageZh = "找不到可用的 Android 鏡頭。",
                messageEn = "No Android camera is currently available.",
            ).toString()
        }

        if (selectedId == null) {
            val messageZh = if (cameraProviderReady) {
                "Android 原生相機已偵測到鏡頭，正在建立預設預覽。"
            } else {
                "Android 原生相機引擎啟動中，正在等待預設鏡頭。"
            }
            val messageEn = if (cameraProviderReady) {
                "Android native camera detected available lenses and is preparing the default preview."
            } else {
                "The Android native camera engine is starting and waiting for the default lens."
            }
            return buildStatusJson(
                ready = false,
                cameraIndex = selectedIndex,
                focus = buildFocusJson(cameraId = null, characteristics = null),
                messageZh = messageZh,
                messageEn = messageEn,
            ).toString()
        }

        val characteristics = getCharacteristics(selectedId)
        if (!cameraProviderReady) {
            return buildStatusJson(
                ready = false,
                cameraIndex = selectedIndex,
                focus = buildFocusJson(selectedId, characteristics),
                messageZh = "Android 原生相機引擎啟動中，請稍候再試。",
                messageEn = "The Android native camera engine is still starting. Please try again in a moment.",
            ).toString()
        }

        val focusJson = buildFocusJson(selectedId, characteristics)
        val ready = imageAnalysis != null && imageCapture != null && boundCamera != null
        val manualFocusSupported = focusJson.getBoolean("manualFocusSupported")
        val messageZh = if (manualFocusSupported) {
            "Android 原生相機已就緒，可直接做手動焦距掃描與本機合成。"
        } else {
            "Android 原生相機已就緒，但目前這顆鏡頭不支援手動焦距控制。"
        }
        val messageEn = if (manualFocusSupported) {
            "Android native camera is ready for manual focus sweeping and on-device stacking."
        } else {
            "Android native camera is ready, but this lens does not support manual focus control."
        }

        return buildStatusJson(
            ready = ready,
            cameraIndex = selectedIndex,
            focus = focusJson,
            messageZh = messageZh,
            messageEn = messageEn,
        ).toString()
    }

    fun getPreviewFrameDataUrl(): String {
        return if (previewSuspended || latestPreviewBase64.isBlank()) {
            ""
        } else {
            "data:image/jpeg;base64,$latestPreviewBase64"
        }
    }

    fun setPreviewSuspended(suspended: Boolean) {
        previewSuspended = suspended
        if (suspended) {
            latestPreviewBase64 = ""
        }
    }

    fun previewFocusJson(payloadJson: String): String {
        synchronized(operationLock) {
            ensureDefaultCameraSelected()
            val selectedId = selectedCameraId ?: throw IllegalStateException(
                "尚未選取 Android 鏡頭。 / No Android camera is selected yet."
            )
            if (!cameraProviderReady) {
                throw IllegalStateException(
                    "Android 原生相機引擎仍在啟動中。 / The Android camera engine is still starting."
                )
            }
            if (!buildCameraProfile(selectedId).manualFocusSupported) {
                throw IllegalStateException(
                    "目前選取的鏡頭不支援手動焦距預覽。 / The selected Android camera does not support live manual focus preview."
                )
            }

            val request = PreviewFocusRequest.fromJson(payloadJson)
            val focusCapabilities = buildFocusJson(selectedId, getCharacteristics(selectedId))
            val focusMin = focusCapabilities.optDouble("focusMin", 0.0).toFloat()
            val focusMax = focusCapabilities.optDouble("focusMax", 0.0).toFloat()
            val focusDistance = mapFocusRatio(focusMin, focusMax, request.focusRatio)
            applyManualFocusDistance(focusDistance)
            Thread.sleep(minOf(FOCUS_SETTLE_MS, 90L))
            return getCameraStatusJson()
        }
    }

    fun startCaptureStackJobJson(payloadJson: String): String {
        val request = NativeFocusSweepRequest.fromJson(payloadJson)
        val jobId = UUID.randomUUID().toString()
        val captureJob = CaptureJobSnapshot(jobId = jobId, totalFrames = request.captureCount)
        captureJobs[jobId] = captureJob

        captureJobExecutor.execute {
            runCatching {
                executeCaptureStack(request, captureJob)
            }.onSuccess { result ->
                captureJob.currentFrame = request.captureCount
                captureJob.completedFrames = request.captureCount
                captureJob.progressPercent = 100
                captureJob.processingMs = result.processingMs
                captureJob.imageBase64 = result.imageBase64
                captureJob.stage = "completed"
            }.onFailure { error ->
                captureJob.error = error.message ?: "Android native capture failed."
                captureJob.stage = "failed"
            }
        }

        return JSONObject()
            .put("jobId", jobId)
            .put("totalFrames", request.captureCount)
            .toString()
    }

    fun getCaptureJobJson(jobId: String): String {
        val captureJob = captureJobs[jobId] ?: throw IllegalArgumentException(
            "找不到拍攝工作。 / Capture job was not found."
        )
        return captureJob.toStatusJson().toString()
    }

    fun getCaptureResultJson(jobId: String): String {
        val captureJob = captureJobs[jobId] ?: throw IllegalArgumentException(
            "找不到拍攝工作。 / Capture job was not found."
        )
        return captureJob.toResultJson().toString()
    }

    fun saveImageJson(payloadJson: String): String {
        val request = SaveImageRequest.fromJson(payloadJson)
        val savedImage = if (request.captureOutputMode.includesRawFrames) {
            savePendingCaptureBundleToGallery(request)
        } else {
            saveImageToGallery(request)
        }
        return JSONObject()
            .put("saved", true)
            .put("fileName", savedImage.fileName)
            .put("locationZh", savedImage.locationZh)
            .put("locationEn", savedImage.locationEn)
            .put("uri", savedImage.uri.toString())
            .put("folderName", savedImage.folderName ?: JSONObject.NULL)
            .put("savedRawFrameCount", savedImage.savedRawFrameCount)
            .toString()
    }

    fun discardPendingCaptureOutputJson(): String {
        clearPendingCaptureBundle()
        return JSONObject().put("discarded", true).toString()
    }

    fun captureStack(payloadJson: String): NativeCaptureStackResult {
        val request = NativeFocusSweepRequest.fromJson(payloadJson)
        return executeCaptureStack(request, null)
    }

    private fun executeCaptureStack(
        request: NativeFocusSweepRequest,
        captureJob: CaptureJobSnapshot?,
    ): NativeCaptureStackResult {
        synchronized(operationLock) {
            val selectedId = selectedCameraId ?: throw IllegalStateException(
                "尚未選取 Android 鏡頭。 / No Android camera is selected yet."
            )

            if (!cameraProviderReady) {
                throw IllegalStateException(
                    "Android 原生相機引擎仍在啟動中。 / The Android camera engine is still starting."
                )
            }

            if (!buildCameraProfile(selectedId).manualFocusSupported) {
                throw IllegalStateException(
                    "目前選取的鏡頭不支援手動焦距控制。 / The selected Android camera does not support manual focus control."
                )
            }

            captureJob?.stage = "locking-camera"
            clearPendingCaptureBundle()

            val sweepLock = prepareSweepCaptureLock(selectedId)
            val captureUseCase = imageCapture ?: throw IllegalStateException(
                "Android 拍照模組尚未就緒。 / Android image capture is not ready yet."
            )

            val focusCapabilities = buildFocusJson(selectedId, getCharacteristics(selectedId))
            val focusMin = focusCapabilities.optDouble("focusMin", 0.0).toFloat()
            val focusMax = focusCapabilities.optDouble("focusMax", 0.0).toFloat()
            val captureOutputMode = request.captureOutputMode
            val enableStabilization = request.enableStabilization
            val captureTargetSize = currentStillCaptureSize
            val plannedFocusPositions = if (request.captureCount == 1) {
                val midpointRatio = (request.startFocusRatio + request.endFocusRatio) / 2f
                listOf(currentFocusDistance ?: mapFocusRatio(focusMin, focusMax, midpointRatio))
            } else {
                buildFocusPositions(
                    request.captureCount,
                    mapFocusRatio(focusMin, focusMax, request.startFocusRatio),
                    mapFocusRatio(focusMin, focusMax, request.endFocusRatio),
                )
            }
            val diagnosticsSession = prepareCaptureDiagnosticsSession(
                cameraId = selectedId,
                request = request,
                captureOutputMode = captureOutputMode,
                focusMin = focusMin,
                focusMax = focusMax,
                plannedFocusPositions = plannedFocusPositions.toMutableList(),
                captureTargetSize = captureTargetSize,
            )
            val pendingCaptureBundle = if (captureOutputMode.includesRawFrames) {
                preparePendingCaptureBundle(
                    cameraId = selectedId,
                    request = request,
                    focusMin = focusMin,
                    focusMax = focusMax,
                    plannedFocusPositions = plannedFocusPositions,
                    captureTargetSize = captureTargetSize,
                )
            } else {
                null
            }

            val startedAt = SystemClock.elapsedRealtime()
            val workingStackDirectory = prepareWorkingStackDirectory(diagnosticsSession)
            val workingStackFiles = mutableListOf<File>()
            val fullResolutionStackFiles = mutableListOf<File>()
            val rawStackFiles = mutableListOf<File?>()
            val capturedFocusPositions = mutableListOf<Float>()
            val capturedFrameMetadata = mutableListOf<CapturedFrameMetadata>()
            var singleFrameResultBytes: ByteArray? = null
            var singleFrameResultWidth: Int? = null
            var singleFrameResultHeight: Int? = null
            try {
                appendCaptureDiagnosticsLog(
                    diagnosticsSession,
                    "Starting capture on camera=$selectedId with ${plannedFocusPositions.size} frame(s), focusRange=[${formatFocusDistance(plannedFocusPositions.first())}, ${formatFocusDistance(plannedFocusPositions.last())}], settleMs=$FOCUS_SETTLE_MS, stabilizationRequested=$enableStabilization stabilization=${stabilizationModeKey(currentAppliedStabilizationMode)} fallback=$currentStabilizationFallback, stillCapture=${captureTargetSize.width}x${captureTargetSize.height}, rawJpeg=$rawJpegCaptureSupported, saveMode=${captureOutputMode.wireValue}",
                )
                appendCaptureDiagnosticsLog(
                    diagnosticsSession,
                    "Working stack max edge resolved to ${resolveStackWorkingMaxEdge(request.captureCount)} for ${request.captureCount} frame(s).",
                )

                for ((index, focusDistance) in plannedFocusPositions.withIndex()) {
                    captureJob?.stage = "waiting-stationary"
                    captureJob?.currentFrame = index + 1
                    captureJob?.completedFrames = index
                    captureJob?.progressPercent = capturePhaseProgress(index, plannedFocusPositions.size)
                    appendCaptureDiagnosticsLog(
                        diagnosticsSession,
                        "Capturing frame ${index + 1}/${plannedFocusPositions.size} at focusDistance=${formatFocusDistance(focusDistance)}",
                    )
                    val focusRequestSequence = captureResultSequence.get()
                    applyManualFocusDistance(
                        focusDistance = focusDistance,
                        enableStabilization = enableStabilization,
                        sweepLock = sweepLock,
                    )
                    waitForLensStationary(
                        requestedFocusDistance = focusDistance,
                        sweepLock = sweepLock,
                        afterSequence = focusRequestSequence,
                    )
                    captureJob?.stage = "capturing"
                    val capturedStill = captureStillBitmap(captureUseCase, focusDistance, sweepLock)
                    val capturedBitmap = capturedStill.bitmap
                    capturedFrameMetadata += capturedStill.metadata
                    recordCapturedDiagnosticsFrame(
                        session = diagnosticsSession,
                        bitmap = capturedBitmap,
                        frameIndex = index,
                        focusDistance = focusDistance,
                    )
                    if (request.captureCount == 1) {
                        singleFrameResultBytes = encodeBitmapToJpegBytes(capturedBitmap, CAPTURE_DEBUG_JPEG_QUALITY)
                        singleFrameResultWidth = capturedBitmap.width
                        singleFrameResultHeight = capturedBitmap.height
                        appendCaptureDiagnosticsLog(
                            diagnosticsSession,
                            "Single-frame capture will return full-resolution output at ${capturedBitmap.width}x${capturedBitmap.height}",
                        )
                        if (!capturedBitmap.isRecycled) {
                            capturedBitmap.recycle()
                        }
                        capturedStill.jpegFile.delete()
                        capturedStill.dngFile?.delete()
                        captureJob?.completedFrames = index + 1
                        captureJob?.progressPercent = capturePhaseProgress(index + 1, plannedFocusPositions.size)
                        continue
                    }
                    val fullResolutionStackFile = recordPendingCaptureFrame(
                        bundle = pendingCaptureBundle,
                        bitmap = capturedBitmap,
                        nativeJpegFile = capturedStill.jpegFile,
                        dngFile = capturedStill.dngFile,
                        frameIndex = index,
                        focusDistance = focusDistance,
                    ) ?: preserveNativeJpegStackFrame(
                        sourceFile = capturedStill.jpegFile,
                        outputDirectory = workingStackDirectory,
                        frameIndex = index,
                    )
                    appendCaptureDiagnosticsLog(
                        diagnosticsSession,
                        "Saved full-resolution stack frame ${index + 1} to ${fullResolutionStackFile.name}",
                    )
                    fullResolutionStackFiles += fullResolutionStackFile
                    rawStackFiles += pendingCaptureBundle?.capturedFrames
                        ?.lastOrNull()
                        ?.dngFileName
                        ?.let { File(pendingCaptureBundle.rawFramesDir, it) }
                    capturedFocusPositions += capturedStill.metadata.actualFocusDiopters
                    val stackReadyBitmap = prepareBitmapForStacking(capturedBitmap, request.captureCount)
                    if (stackReadyBitmap !== capturedBitmap && !capturedBitmap.isRecycled) {
                        capturedBitmap.recycle()
                    }
                    appendCaptureDiagnosticsLog(
                        diagnosticsSession,
                        "Prepared stack frame ${index + 1} at ${stackReadyBitmap.width}x${stackReadyBitmap.height}",
                    )
                    val workingStackFile = writeWorkingStackFrame(
                        bitmap = stackReadyBitmap,
                        outputDirectory = workingStackDirectory,
                        frameIndex = index,
                    )
                    appendCaptureDiagnosticsLog(
                        diagnosticsSession,
                        "Saved working stack frame ${index + 1} to ${workingStackFile.name}",
                    )
                    workingStackFiles += workingStackFile
                    if (!stackReadyBitmap.isRecycled) {
                        stackReadyBitmap.recycle()
                    }
                    capturedStill.jpegFile.delete()
                    capturedStill.dngFile?.delete()
                    captureJob?.completedFrames = index + 1
                    captureJob?.progressPercent = capturePhaseProgress(index + 1, plannedFocusPositions.size)
                }

                if (request.captureCount > 1) {
                    captureJob?.stage = "analyzing-focus-coverage"
                    captureJob?.progressPercent = CAPTURE_PROGRESS_MAX
                    val suggestions = runCatching {
                        PythonFocusStacker.suggestSupplementalFocusPositions(
                            context = appContext,
                            frameFiles = workingStackFiles,
                            focusPositions = capturedFocusPositions,
                            maxSupplemental = ADAPTIVE_MAX_SUPPLEMENTAL_FRAMES,
                        )
                    }.onFailure { error ->
                        appendCaptureDiagnosticsLog(
                            diagnosticsSession,
                            "Adaptive focus coverage analysis skipped: ${error.message ?: error::class.java.simpleName}",
                        )
                    }.getOrDefault(emptyList())
                        .filter { candidate ->
                            candidate in minOf(focusMin, focusMax)..maxOf(focusMin, focusMax) &&
                                capturedFocusPositions.none { existing -> abs(existing - candidate) < 0.002f }
                        }
                    diagnosticsSession?.plannedFocusPositions?.addAll(suggestions)
                    pendingCaptureBundle?.plannedFocusPositions?.addAll(suggestions)
                    appendCaptureDiagnosticsLog(
                        diagnosticsSession,
                        "Adaptive focus coverage requested ${suggestions.size} supplemental frame(s): ${suggestions.joinToString { formatFocusDistance(it) }}",
                    )

                    for (focusDistance in suggestions) {
                        val frameIndex = workingStackFiles.size
                        captureJob?.stage = "adaptive-capturing"
                        captureJob?.currentFrame = frameIndex + 1
                        val focusRequestSequence = captureResultSequence.get()
                        applyManualFocusDistance(
                            focusDistance = focusDistance,
                            enableStabilization = enableStabilization,
                            sweepLock = sweepLock,
                        )
                        waitForLensStationary(
                            requestedFocusDistance = focusDistance,
                            sweepLock = sweepLock,
                            afterSequence = focusRequestSequence,
                        )
                        val capturedStill = captureStillBitmap(captureUseCase, focusDistance, sweepLock)
                        val capturedBitmap = capturedStill.bitmap
                        capturedFrameMetadata += capturedStill.metadata
                        recordCapturedDiagnosticsFrame(
                            session = diagnosticsSession,
                            bitmap = capturedBitmap,
                            frameIndex = frameIndex,
                            focusDistance = focusDistance,
                        )
                        val fullResolutionStackFile = recordPendingCaptureFrame(
                            bundle = pendingCaptureBundle,
                            bitmap = capturedBitmap,
                            nativeJpegFile = capturedStill.jpegFile,
                            dngFile = capturedStill.dngFile,
                            frameIndex = frameIndex,
                            focusDistance = focusDistance,
                        ) ?: preserveNativeJpegStackFrame(
                            sourceFile = capturedStill.jpegFile,
                            outputDirectory = workingStackDirectory,
                            frameIndex = frameIndex,
                        )
                        fullResolutionStackFiles += fullResolutionStackFile
                        rawStackFiles += pendingCaptureBundle?.capturedFrames
                            ?.lastOrNull()
                            ?.dngFileName
                            ?.let { File(pendingCaptureBundle.rawFramesDir, it) }
                        capturedFocusPositions += capturedStill.metadata.actualFocusDiopters
                        val stackReadyBitmap = prepareBitmapForStacking(capturedBitmap, request.captureCount)
                        if (stackReadyBitmap !== capturedBitmap && !capturedBitmap.isRecycled) {
                            capturedBitmap.recycle()
                        }
                        workingStackFiles += writeWorkingStackFrame(
                            bitmap = stackReadyBitmap,
                            outputDirectory = workingStackDirectory,
                            frameIndex = frameIndex,
                        )
                        if (!stackReadyBitmap.isRecycled) {
                            stackReadyBitmap.recycle()
                        }
                        capturedStill.jpegFile.delete()
                        capturedStill.dngFile?.delete()
                        appendCaptureDiagnosticsLog(
                            diagnosticsSession,
                            "Captured adaptive frame ${frameIndex + 1} at focusDistance=${formatFocusDistance(focusDistance)}",
                        )
                    }
                }

                captureJob?.stage = "stacking"
                captureJob?.currentFrame = workingStackFiles.size
                captureJob?.completedFrames = workingStackFiles.size
                captureJob?.progressPercent = STACKING_PROGRESS_START
                val stackedBytes = if (request.captureCount == 1) {
                    captureJob?.progressPercent = STACKING_PROGRESS_END
                    singleFrameResultBytes ?: throw IllegalStateException(
                        "單張拍攝結果遺失。 / The single-frame capture result is missing."
                    )
                } else {
                    val pythonDiagnosticsDirectory = if (ENABLE_SHARED_PYTHON_DIAGNOSTICS) {
                        diagnosticsSession?.outputDir?.resolve("python-backend")?.apply {
                            mkdirs()
                        }
                    } else {
                        null
                    }
                    appendCaptureDiagnosticsLog(
                        diagnosticsSession,
                        "Starting shared Python backend with ${workingStackFiles.size} working and ${fullResolutionStackFiles.size} full-resolution frame file(s).",
                    )
                    runCatching {
                        PythonFocusStacker.stackFilesToJpeg(
                            context = appContext,
                            frameFiles = workingStackFiles,
                            fullResolutionFrameFiles = fullResolutionStackFiles,
                            focusPositions = capturedFocusPositions,
                            frameMetadata = capturedFrameMetadata,
                            rawFrameFiles = rawStackFiles,
                            initialFrameCount = plannedFocusPositions.size,
                            stackingMode = request.stackingMode,
                            diagnosticsOutputDir = pythonDiagnosticsDirectory,
                            onProgress = { stackingPercent ->
                                captureJob?.progressPercent = stackingPhaseProgress(stackingPercent)
                            },
                            onLog = { stackerMessage ->
                                appendCaptureDiagnosticsLog(
                                    diagnosticsSession,
                                    "python: $stackerMessage",
                                )
                            },
                        )
                    }.getOrElse { error ->
                        throw IllegalStateException(
                            "影像合成失敗，請減少拍照張數或縮小焦距範圍後再試。 / Focus stacking failed. Try fewer frames or a narrower focus range.",
                            error,
                        )
                    }
                }
                val processingMs = SystemClock.elapsedRealtime() - startedAt
                saveCaptureDiagnosticsStackedResult(diagnosticsSession, stackedBytes)
                savePendingCaptureBundleResult(
                    bundle = pendingCaptureBundle,
                    stackedBytes = stackedBytes,
                    outputWidth = singleFrameResultWidth,
                    outputHeight = singleFrameResultHeight,
                    processingMs = processingMs,
                )
                appendCaptureDiagnosticsLog(
                    diagnosticsSession,
                    "Capture run completed in ${processingMs}ms.",
                )
                finalizeCaptureDiagnosticsSession(
                    session = diagnosticsSession,
                    processingMs = processingMs,
                    status = "completed",
                    error = null,
                )
                latestPendingCaptureBundle = pendingCaptureBundle
                return NativeCaptureStackResult(
                    imageBase64 = Base64.encodeToString(stackedBytes, Base64.NO_WRAP),
                    processingMs = processingMs,
                )
            } catch (error: Throwable) {
                val processingMs = SystemClock.elapsedRealtime() - startedAt
                appendCaptureDiagnosticsError(
                    session = diagnosticsSession,
                    message = "Capture run failed after ${processingMs}ms: ${error.message ?: error::class.java.simpleName}",
                    error = error,
                )
                finalizeCaptureDiagnosticsSession(
                    session = diagnosticsSession,
                    processingMs = processingMs,
                    status = "failed",
                    error = error,
                )
                cleanupPendingCaptureBundle(pendingCaptureBundle)
                throw error
            } finally {
                runCatching { clearFocusOverride() }
                currentFocusDistance = null
                cleanupWorkingStackDirectory(workingStackDirectory)
            }
        }
    }

    private fun capturePhaseProgress(
        completedFrames: Int,
        totalFrames: Int,
    ): Int {
        val safeTotal = totalFrames.coerceAtLeast(1)
        val safeCompleted = completedFrames.coerceIn(0, safeTotal)
        if (safeCompleted <= 0) {
            return 4
        }
        return ((safeCompleted * CAPTURE_PROGRESS_MAX) / safeTotal)
            .coerceIn(4, CAPTURE_PROGRESS_MAX)
    }

    private fun stackingPhaseProgress(stackingPercent: Int): Int {
        val safePercent = stackingPercent.coerceIn(0, 100)
        return (
            STACKING_PROGRESS_START +
                ((STACKING_PROGRESS_END - STACKING_PROGRESS_START) * safePercent / 100)
            ).coerceIn(STACKING_PROGRESS_START, STACKING_PROGRESS_END)
    }

    fun release() {
        synchronized(operationLock) {
            runOnMainBlocking {
                cameraProvider?.unbindAll()
                imageAnalysis = null
                imageCapture = null
                boundCamera = null
            }
            currentAppliedStabilizationMode = StabilizationMode.OFF
            currentStabilizationFallback = false
            analysisExecutor.shutdown()
            captureExecutor.shutdown()
            captureJobExecutor.shutdown()
            captureJobs.clear()
        }
    }

    private fun selectCameraInternal(cameraIndex: Int) {
        synchronized(operationLock) {
            if (!permissionGranted) {
                throw IllegalStateException("Camera permission is required before selecting a camera.")
            }
            if (!cameraProviderReady) {
                throw IllegalStateException(
                    "The Android camera engine is still starting. Please try again in a moment."
                )
            }

            val cameraIds = getCameraIds()
            val targetId = cameraIds.getOrNull(cameraIndex)
                ?: throw IllegalArgumentException("Camera index $cameraIndex is not available.")

            runOnMainBlocking {
                bindCameraUseCases(targetId, physicalCameraId = null)
                selectedCameraId = targetId
                selectedPhysicalCameraId = null
                selectedCameraIndex = cameraIndex
                currentFocusDistance = null
            }
        }
    }

    private fun bindCameraUseCases(
        cameraId: String,
        physicalCameraId: String? = null,
    ) {
        val provider = cameraProvider ?: throw IllegalStateException(
            "Android camera provider is not ready yet."
        )
        provider.unbindAll()
        latestPreviewBase64 = ""
        latestCaptureResult = null
        latestStillCaptureResult = null
        currentAppliedStabilizationMode = StabilizationMode.OFF
        currentStabilizationFallback = false
        val stillCaptureTargetSize = resolveStillCaptureTargetSize(cameraId)
        currentStillCaptureSize = stillCaptureTargetSize

        val selector = CameraSelector.Builder()
            .addCameraFilter { cameraInfos ->
                cameraInfos.filter { info ->
                    Camera2CameraInfo.from(info).cameraId == cameraId
                }
            }
            .build()
        val selectedCameraInfo = selector.filter(provider.availableCameraInfos).firstOrNull()
        rawJpegCaptureSupported = selectedCameraInfo?.let { cameraInfo ->
            ImageCapture.getImageCaptureCapabilities(cameraInfo)
                .supportedOutputFormats
                .contains(ImageCapture.OUTPUT_FORMAT_RAW_JPEG)
        } == true

        val analysisBuilder = ImageAnalysis.Builder()
            .setTargetResolution(Size(PREVIEW_WIDTH, PREVIEW_HEIGHT))
            .setTargetRotation(currentDisplayRotation)
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
        val analysisInterop = Camera2Interop.Extender(analysisBuilder)
            .setSessionCaptureCallback(sessionCaptureCallback)
        if (physicalCameraId != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            analysisInterop.setPhysicalCameraId(physicalCameraId)
        }
        val analysis = analysisBuilder.build()

        analysis.setAnalyzer(analysisExecutor) { imageProxy ->
            if (previewSuspended) {
                latestPreviewBase64 = ""
                imageProxy.close()
                return@setAnalyzer
            }
            latestPreviewBase64 = imageProxyToBase64(imageProxy)
            imageProxy.close()
        }

        val stillCaptureBuilder = ImageCapture.Builder()
            .setTargetResolution(stillCaptureTargetSize)
            .setTargetRotation(currentDisplayRotation)
            .setCaptureMode(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY)
        val stillCaptureInterop = Camera2Interop.Extender(stillCaptureBuilder)
        if (physicalCameraId != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            stillCaptureInterop.setPhysicalCameraId(physicalCameraId)
        }
        if (rawJpegCaptureSupported) {
            stillCaptureBuilder.setOutputFormat(ImageCapture.OUTPUT_FORMAT_RAW_JPEG)
        }
        val stillCapture = stillCaptureBuilder.build()

        boundCamera = provider.bindToLifecycle(activity, selector, analysis, stillCapture)
        imageAnalysis = analysis
        imageCapture = stillCapture
        selectedPhysicalCameraId = physicalCameraId
        applyCameraDefaults(cameraId)
    }

    private fun awaitCaptureResult(
        afterSequence: Long = -1L,
        timeoutMs: Long = CAPTURE_RESULT_TIMEOUT_MS,
        predicate: (CaptureResultSnapshot) -> Boolean = { true },
    ): CaptureResultSnapshot {
        val deadline = SystemClock.elapsedRealtime() + timeoutMs
        while (SystemClock.elapsedRealtime() < deadline) {
            val snapshot = latestCaptureResult
            if (snapshot != null && snapshot.sequence > afterSequence && predicate(snapshot)) {
                return snapshot
            }
            Thread.sleep(20L)
        }
        throw IllegalStateException(
            "無法取得相機的逐幀 CaptureResult。 / Timed out waiting for per-frame camera metadata."
        )
    }

    private fun prepareSweepCaptureLock(cameraId: String): SweepCaptureLock {
        var snapshot = awaitCaptureResult()
        val profile = buildCameraProfile(cameraId)
        var physicalCameraId = snapshot.physicalCameraId ?: selectedPhysicalCameraId
        if (profile.logicalMultiCamera && physicalCameraId.isNullOrBlank()) {
            throw IllegalStateException(
                "邏輯多鏡頭沒有回報 active physical camera ID，無法安全鎖定本次焦距掃描。 / The logical camera did not report an active physical camera ID, so the sweep cannot be locked safely."
            )
        }
        if (physicalCameraId.isNullOrBlank()) {
            physicalCameraId = cameraId
        }

        if (profile.logicalMultiCamera && selectedPhysicalCameraId != physicalCameraId) {
            val previousSequence = captureResultSequence.get()
            runOnMainBlocking {
                bindCameraUseCases(cameraId, physicalCameraId = physicalCameraId)
            }
            snapshot = awaitCaptureResult(afterSequence = previousSequence) { result ->
                (result.physicalCameraId ?: selectedPhysicalCameraId) == physicalCameraId
            }
        }

        val characteristics = getCharacteristics(cameraId)
        val aeLockSupported =
            characteristics.get(CameraCharacteristics.CONTROL_AE_LOCK_AVAILABLE) == true
        val awbLockSupported =
            characteristics.get(CameraCharacteristics.CONTROL_AWB_LOCK_AVAILABLE) == true
        if (!aeLockSupported || !awbLockSupported) {
            throw IllegalStateException(
                "這顆鏡頭無法同時鎖定 AE 與 AWB，已拒絕開始 focus sweep。 / This lens cannot lock both AE and AWB, so the focus sweep was not started."
            )
        }
        val focalLength = snapshot.focalLengthMm
            ?: throw IllegalStateException("CaptureResult did not report focal length.")
        val cropRegion = snapshot.cropRegion
            ?: throw IllegalStateException("CaptureResult did not report sensor crop region.")
        val zoomRatio = snapshot.zoomRatio ?: 1f
        val distortionMode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val availableModes =
                characteristics.get(CameraCharacteristics.DISTORTION_CORRECTION_AVAILABLE_MODES)
                    ?: intArrayOf()
            if (availableModes.contains(CaptureRequest.DISTORTION_CORRECTION_MODE_OFF)) {
                CaptureRequest.DISTORTION_CORRECTION_MODE_OFF
            } else {
                snapshot.distortionCorrectionMode
            }
        } else {
            null
        }
        return SweepCaptureLock(
            logicalCameraId = cameraId,
            physicalCameraId = physicalCameraId,
            focalLengthMm = focalLength,
            zoomRatio = zoomRatio,
            cropRegion = Rect(cropRegion),
            aeLockSupported = true,
            awbLockSupported = true,
            distortionCorrectionMode = distortionMode,
        )
    }

    private fun assertSweepLock(
        snapshot: CaptureResultSnapshot,
        sweepLock: SweepCaptureLock,
    ) {
        val physicalId = snapshot.physicalCameraId ?: selectedPhysicalCameraId ?: snapshot.logicalCameraId
        check(physicalId == sweepLock.physicalCameraId) {
            "拍攝期間偵測到實體鏡頭切換，已中止本次合成。 / The active physical camera changed during capture."
        }
        val focalLength = snapshot.focalLengthMm
            ?: throw IllegalStateException("CaptureResult did not report focal length.")
        check(abs(focalLength - sweepLock.focalLengthMm) <= maxOf(0.02f, sweepLock.focalLengthMm * 0.005f)) {
            "拍攝期間焦段發生變化，已中止本次合成。 / Focal length changed during capture."
        }
        val crop = snapshot.cropRegion
            ?: throw IllegalStateException("CaptureResult did not report sensor crop region.")
        check(
            maxOf(
                abs(crop.left - sweepLock.cropRegion.left),
                abs(crop.top - sweepLock.cropRegion.top),
                abs(crop.right - sweepLock.cropRegion.right),
                abs(crop.bottom - sweepLock.cropRegion.bottom),
            ) <= 2
        ) {
            "拍攝期間 sensor crop region 發生變化，已中止本次合成。 / Sensor crop changed during capture."
        }
        val zoomRatio = snapshot.zoomRatio ?: 1f
        check(abs(zoomRatio - sweepLock.zoomRatio) <= 0.002f) {
            "拍攝期間 zoom ratio 發生變化，已中止本次合成。 / Zoom ratio changed during capture."
        }
        check(snapshot.aeLocked == true && snapshot.awbLocked == true) {
            "AE 或 AWB 尚未鎖定，已拒絕拍攝。 / AE or AWB was not locked before capture."
        }
        check(
            snapshot.aeState == CaptureResult.CONTROL_AE_STATE_LOCKED &&
                snapshot.awbState == CaptureResult.CONTROL_AWB_STATE_LOCKED
        ) {
            "AE 或 AWB 的實測狀態尚未進入 LOCKED，已拒絕拍攝。 / Measured AE or AWB state was not LOCKED before capture."
        }
    }

    private fun waitForLensStationary(
        requestedFocusDistance: Float,
        sweepLock: SweepCaptureLock,
        afterSequence: Long,
    ): CaptureResultSnapshot {
        val minimumReadyAt = SystemClock.elapsedRealtime() + FOCUS_SETTLE_MS
        val deadline = SystemClock.elapsedRealtime() + LENS_STATIONARY_TIMEOUT_MS
        var lastSnapshot: CaptureResultSnapshot? = null
        while (SystemClock.elapsedRealtime() < deadline) {
            val snapshot = latestCaptureResult
            if (snapshot != null && snapshot.sequence > afterSequence) {
                lastSnapshot = snapshot
                assertSweepLock(snapshot, sweepLock)
                val actualFocus = snapshot.focusDistance
                val focusTolerance = maxOf(0.015f, abs(requestedFocusDistance) * 0.015f)
                if (
                    SystemClock.elapsedRealtime() >= minimumReadyAt &&
                    snapshot.lensState == CaptureResult.LENS_STATE_STATIONARY &&
                    actualFocus != null &&
                    abs(actualFocus - requestedFocusDistance) <= focusTolerance
                ) {
                    return snapshot
                }
            }
            Thread.sleep(20L)
        }
        val detail = lastSnapshot?.let { snapshot ->
            "lastState=${snapshot.lensState} actualFocus=${snapshot.focusDistance}"
        } ?: "no CaptureResult"
        throw IllegalStateException(
            "鏡頭未在期限內進入 stationary，已拒絕拍攝：$detail / Lens did not become stationary before the capture deadline."
        )
    }

    private fun buildCapturedFrameMetadata(
        requestedFocusDistance: Float,
        snapshot: CaptureResultSnapshot,
        sweepLock: SweepCaptureLock,
    ): CapturedFrameMetadata {
        assertSweepLock(snapshot, sweepLock)
        check(snapshot.lensState == CaptureResult.LENS_STATE_STATIONARY) {
            "Still capture completed while the lens was not stationary."
        }
        val physicalCharacteristics = runCatching {
            getCharacteristics(sweepLock.physicalCameraId)
        }.getOrElse {
            getCharacteristics(sweepLock.logicalCameraId)
        }
        val gains = snapshot.awbGains
        return CapturedFrameMetadata(
            logicalCameraId = sweepLock.logicalCameraId,
            physicalCameraId = sweepLock.physicalCameraId,
            requestedFocusDiopters = requestedFocusDistance,
            actualFocusDiopters = snapshot.focusDistance
                ?: throw IllegalStateException("Still CaptureResult did not report focus distance."),
            focalLengthMm = snapshot.focalLengthMm
                ?: throw IllegalStateException("Still CaptureResult did not report focal length."),
            zoomRatio = snapshot.zoomRatio ?: sweepLock.zoomRatio,
            cropRegion = snapshot.cropRegion?.let { Rect(it) } ?: Rect(sweepLock.cropRegion),
            intrinsicCalibration = physicalCharacteristics.get(
                CameraCharacteristics.LENS_INTRINSIC_CALIBRATION
            )?.copyOf(),
            distortion = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                physicalCharacteristics.get(CameraCharacteristics.LENS_DISTORTION)?.copyOf()
            } else {
                null
            },
            poseRotation = physicalCharacteristics.get(CameraCharacteristics.LENS_POSE_ROTATION)?.copyOf(),
            poseTranslation = physicalCharacteristics.get(CameraCharacteristics.LENS_POSE_TRANSLATION)?.copyOf(),
            activeArray = physicalCharacteristics.get(
                CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE
            )?.let { Rect(it) },
            preCorrectionActiveArray = physicalCharacteristics.get(
                CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE
            )?.let { Rect(it) },
            distortionCorrectionMode = snapshot.distortionCorrectionMode,
            focusDistanceCalibration = physicalCharacteristics.get(
                CameraCharacteristics.LENS_INFO_FOCUS_DISTANCE_CALIBRATION
            ),
            lensState = snapshot.lensState,
            exposureTimeNs = snapshot.exposureTimeNs
                ?: throw IllegalStateException("Still CaptureResult did not report exposure time."),
            sensitivityIso = snapshot.sensitivityIso
                ?: throw IllegalStateException("Still CaptureResult did not report ISO sensitivity."),
            aeLocked = snapshot.aeLocked == true,
            aeState = snapshot.aeState,
            awbMode = snapshot.awbMode
                ?: throw IllegalStateException("Still CaptureResult did not report AWB mode."),
            awbLocked = snapshot.awbLocked == true,
            awbState = snapshot.awbState
                ?: throw IllegalStateException("Still CaptureResult did not report AWB state."),
            awbGains = gains?.copyOf(),
            sensorTimestampNs = snapshot.sensorTimestampNs
                ?: throw IllegalStateException("Still CaptureResult did not report sensor timestamp."),
            jpegOrientationDegrees = snapshot.jpegOrientationDegrees ?: 0,
        )
    }

    private fun applyManualFocusDistance(
        focusDistance: Float,
        enableStabilization: Boolean = false,
        sweepLock: SweepCaptureLock? = null,
    ) {
        val cameraId = selectedCameraId ?: throw IllegalStateException(
            "尚未選取 Android 鏡頭。 / No Android camera is selected yet."
        )
        runCatching {
            applyPreferredRequestOptions(
                cameraId = cameraId,
                manualFocusDistance = focusDistance,
                enableStabilization = enableStabilization,
                sweepLock = sweepLock,
            )
        }.getOrElse { error ->
            throw IllegalStateException(
                "無法把鏡頭移到焦距 ${formatFocusDistance(focusDistance)}。這顆鏡頭可能不接受手動焦距步進。 / Unable to move the lens to focus distance ${formatFocusDistance(focusDistance)}. This lens may reject manual focus stepping.",
                error,
            )
        }
        currentFocusDistance = focusDistance
    }

    private fun clearFocusOverride() {
        val cameraId = selectedCameraId ?: return
        applyCameraDefaults(cameraId)
    }

    private fun captureStillBitmap(
        captureUseCase: ImageCapture,
        focusDistance: Float,
        sweepLock: SweepCaptureLock,
    ): CapturedStill {
        var failure: Throwable? = null
        val resultSequenceBeforeCapture = captureResultSequence.get()
        val jpegFile = prepareStillCaptureOutputFile(".jpg")
        val dngFile = if (rawJpegCaptureSupported) prepareStillCaptureOutputFile(".dng") else null
        val latch = CountDownLatch(if (dngFile == null) 1 else 2)
        val callback = object : ImageCapture.OnImageSavedCallback {
            override fun onImageSaved(outputFileResults: ImageCapture.OutputFileResults) {
                latch.countDown()
            }

            override fun onError(exception: ImageCaptureException) {
                failure = IllegalStateException(
                    "焦距 ${formatFocusDistance(focusDistance)} 的拍攝失敗：${exception.message ?: "Android still capture error."} / Capture at focus distance ${formatFocusDistance(focusDistance)} failed: ${exception.message ?: "Android still capture error."}",
                    exception,
                )
                while (latch.count > 0) {
                    latch.countDown()
                }
            }
        }

        if (dngFile != null) {
            captureUseCase.takePicture(
                ImageCapture.OutputFileOptions.Builder(dngFile).build(),
                ImageCapture.OutputFileOptions.Builder(jpegFile).build(),
                captureExecutor,
                callback,
            )
        } else {
            captureUseCase.takePicture(
                ImageCapture.OutputFileOptions.Builder(jpegFile).build(),
                captureExecutor,
                callback,
            )
        }

        check(latch.await(STILL_CAPTURE_TIMEOUT_MS, TimeUnit.MILLISECONDS)) {
            "焦距 ${formatFocusDistance(focusDistance)} 的拍攝逾時。請縮小焦距範圍或重新啟動相機後再試。 / Still capture timed out at focus distance ${formatFocusDistance(focusDistance)}. Try a narrower focus range or restart the camera."
        }
        failure?.let { throw it }
        check(jpegFile.exists() && jpegFile.length() > 0L) {
            "CameraX 未輸出焦距 ${formatFocusDistance(focusDistance)} 的 JPEG。"
        }
        if (dngFile != null) {
            check(dngFile.exists() && dngFile.length() > 0L) {
                "CameraX 宣告支援 RAW+JPEG，但未輸出焦距 ${formatFocusDistance(focusDistance)} 的 DNG。"
            }
        }
        val resultDeadline = SystemClock.elapsedRealtime() + CAPTURE_RESULT_TIMEOUT_MS
        var stillSnapshot: CaptureResultSnapshot? = null
        while (SystemClock.elapsedRealtime() < resultDeadline) {
            val candidate = latestStillCaptureResult
            if (candidate != null && candidate.sequence > resultSequenceBeforeCapture) {
                stillSnapshot = candidate
                break
            }
            Thread.sleep(15L)
        }
        val resolvedStillSnapshot = stillSnapshot ?: throw IllegalStateException(
            "JPEG 已輸出，但沒有收到對應的 still CaptureResult。 / JPEG completed without a matching still CaptureResult."
        )
        val actualFocus = resolvedStillSnapshot.focusDistance
            ?: throw IllegalStateException("Still CaptureResult did not report focus distance.")
        val focusTolerance = maxOf(0.015f, abs(focusDistance) * 0.015f)
        check(abs(actualFocus - focusDistance) <= focusTolerance) {
            "Still capture focus distance did not match the requested position."
        }
        return CapturedStill(
            bitmap = decodeCapturedStillBitmap(jpegFile),
            jpegFile = jpegFile,
            dngFile = dngFile,
            metadata = buildCapturedFrameMetadata(
                requestedFocusDistance = focusDistance,
                snapshot = resolvedStillSnapshot,
                sweepLock = sweepLock,
            ),
        )
    }

    private fun prepareStillCaptureOutputFile(extension: String): File {
        val captureDirectory = File(appContext.cacheDir, "still-capture").apply { mkdirs() }
        return File.createTempFile("capture-", extension, captureDirectory)
    }

    private fun decodeCapturedStillBitmap(file: File): Bitmap {
        val options = BitmapFactory.Options().apply {
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val decoded = BitmapFactory.decodeFile(file.absolutePath, options)
            ?: throw IllegalStateException("Unable to decode captured still JPEG: ${file.absolutePath}")
        val orientation = runCatching {
            ExifInterface(file.absolutePath).getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_NORMAL,
            )
        }.getOrDefault(ExifInterface.ORIENTATION_NORMAL)
        val rotationDegrees = when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> 90
            ExifInterface.ORIENTATION_ROTATE_180 -> 180
            ExifInterface.ORIENTATION_ROTATE_270 -> 270
            else -> 0
        }
        return rotateBitmap(decoded, rotationDegrees)
    }

    private fun prepareCaptureDiagnosticsSession(
        cameraId: String,
        request: NativeFocusSweepRequest,
        captureOutputMode: CaptureOutputMode,
        focusMin: Float,
        focusMax: Float,
        plannedFocusPositions: List<Float>,
        captureTargetSize: Size,
    ): CaptureDiagnosticsSession? {
        if (!captureDiagnosticsEnabled) {
            return null
        }

        return runCatching {
            val baseDirectory = appContext.getExternalFilesDir(Environment.DIRECTORY_PICTURES)
                ?: File(appContext.filesDir, "pictures").apply { mkdirs() }
            val debugRootDirectory = File(baseDirectory, CAPTURE_DEBUG_ROOT_DIR).apply { mkdirs() }
            val runId = "run-${System.currentTimeMillis()}-${UUID.randomUUID().toString().take(8)}"
            val outputDirectory = File(debugRootDirectory, runId).apply { mkdirs() }
            val session = CaptureDiagnosticsSession(
                runId = runId,
                outputDir = outputDirectory,
                cameraId = cameraId,
                request = request,
                captureOutputMode = captureOutputMode,
                focusMin = focusMin,
                focusMax = focusMax,
                plannedFocusPositions = plannedFocusPositions.toMutableList(),
                captureTargetSize = captureTargetSize,
                startedAtEpochMs = System.currentTimeMillis(),
            )
            writeCaptureDiagnosticsMetadata(session, status = "started", processingMs = null, error = null)
            appendCaptureDiagnosticsLog(
                session,
                "Prepared diagnostics session at ${outputDirectory.absolutePath}",
            )
            session
        }.getOrElse { error ->
            Log.w(
                CAPTURE_DEBUG_TAG,
                "Unable to prepare capture diagnostics directory: ${error.message ?: error::class.java.simpleName}",
                error,
            )
            null
        }
    }

    private fun preparePendingCaptureBundle(
        cameraId: String,
        request: NativeFocusSweepRequest,
        focusMin: Float,
        focusMax: Float,
        plannedFocusPositions: List<Float>,
        captureTargetSize: Size,
    ): PendingCaptureBundle {
        val baseDirectory = appContext.getExternalFilesDir(Environment.DIRECTORY_PICTURES)
            ?: File(appContext.filesDir, "pictures").apply { mkdirs() }
        val pendingRootDirectory = File(baseDirectory, PENDING_CAPTURE_ROOT_DIR).apply { mkdirs() }
        val runId = "run-${System.currentTimeMillis()}-${UUID.randomUUID().toString().take(8)}"
        val outputDirectory = File(pendingRootDirectory, runId).apply {
            if (exists()) {
                deleteRecursively()
            }
            mkdirs()
        }
        val rawFramesDirectory = File(outputDirectory, "raw").apply { mkdirs() }
        return PendingCaptureBundle(
            runId = runId,
            outputDir = outputDirectory,
            rawFramesDir = rawFramesDirectory,
            cameraId = cameraId,
            request = request,
            focusMin = focusMin,
            focusMax = focusMax,
            plannedFocusPositions = plannedFocusPositions.toMutableList(),
            captureTargetSize = captureTargetSize,
            startedAtEpochMs = System.currentTimeMillis(),
        ).also { bundle ->
            writePendingCaptureBundleMetadata(bundle)
        }
    }

    private fun recordPendingCaptureFrame(
        bundle: PendingCaptureBundle?,
        bitmap: Bitmap,
        nativeJpegFile: File,
        dngFile: File?,
        frameIndex: Int,
        focusDistance: Float,
    ): File? {
        if (bundle == null) {
            return null
        }

        val fileName = "frame_${(frameIndex + 1).toString().padStart(2, '0')}.jpg"
        val outputFile = File(bundle.rawFramesDir, fileName)
        nativeJpegFile.copyTo(outputFile, overwrite = true)
        val dngFileName = dngFile?.let { sourceDng ->
            "frame_${(frameIndex + 1).toString().padStart(2, '0')}.dng".also { name ->
                sourceDng.copyTo(File(bundle.rawFramesDir, name), overwrite = true)
            }
        }
        bundle.capturedFrames += DebugCapturedFrame(
            index = frameIndex,
            focusDistance = focusDistance,
            fileName = fileName,
            width = bitmap.width,
            height = bitmap.height,
            dngFileName = dngFileName,
        )
        writePendingCaptureBundleMetadata(bundle)
        return outputFile
    }

    private fun preserveNativeJpegStackFrame(
        sourceFile: File,
        outputDirectory: File,
        frameIndex: Int,
    ): File {
        val outputFile = File(
            outputDirectory,
            "full_${(frameIndex + 1).toString().padStart(2, '0')}.jpg",
        )
        sourceFile.copyTo(outputFile, overwrite = true)
        return outputFile
    }

    private fun savePendingCaptureBundleResult(
        bundle: PendingCaptureBundle?,
        stackedBytes: ByteArray,
        outputWidth: Int?,
        outputHeight: Int?,
        processingMs: Long,
    ) {
        if (bundle == null) {
            return
        }

        File(bundle.outputDir, "stacked_result.jpg").writeBytes(stackedBytes)
        val resolvedOutputSize = decodeImageBounds(stackedBytes)
        bundle.processingMs = processingMs
        bundle.stackedResultWidth = outputWidth ?: resolvedOutputSize?.width
        bundle.stackedResultHeight = outputHeight ?: resolvedOutputSize?.height
        writePendingCaptureBundleMetadata(bundle)
    }

    private fun writePendingCaptureBundleMetadata(bundle: PendingCaptureBundle) {
        val capturedFramesJson = JSONArray()
        bundle.capturedFrames.sortedBy { frame -> frame.index }.forEach { frame ->
            capturedFramesJson.put(
                JSONObject()
                    .put("index", frame.index)
                    .put("focusDistance", frame.focusDistance.toDouble())
                    .put("fileName", frame.fileName)
                    .put("width", frame.width)
                    .put("height", frame.height)
                    .put("dngFileName", frame.dngFileName ?: JSONObject.NULL),
            )
        }
        val plannedFocusJson = JSONArray()
        bundle.plannedFocusPositions.forEach { focusDistance ->
            plannedFocusJson.put(focusDistance.toDouble())
        }
        val metadata = JSONObject()
            .put("runId", bundle.runId)
            .put("cameraId", bundle.cameraId)
            .put("captureCount", bundle.request.captureCount)
            .put("captureOutputMode", bundle.request.captureOutputMode.wireValue)
            .put("enableStabilization", bundle.request.enableStabilization)
            .put("focusMin", bundle.focusMin.toDouble())
            .put("focusMax", bundle.focusMax.toDouble())
            .put("plannedFocusPositions", plannedFocusJson)
            .put("startedAtEpochMs", bundle.startedAtEpochMs)
            .put("captureWidth", bundle.captureTargetSize.width)
            .put("captureHeight", bundle.captureTargetSize.height)
            .put("rawFrameCount", bundle.capturedFrames.size)
            .put("stackedResultWidth", bundle.stackedResultWidth ?: JSONObject.NULL)
            .put("stackedResultHeight", bundle.stackedResultHeight ?: JSONObject.NULL)
            .put("processingMs", bundle.processingMs ?: JSONObject.NULL)
            .put("capturedFrames", capturedFramesJson)
        File(bundle.outputDir, "metadata.json").writeText(metadata.toString(2))
    }

    private fun cleanupPendingCaptureBundle(bundle: PendingCaptureBundle?) {
        if (bundle == null) {
            return
        }
        runCatching {
            if (bundle.outputDir.exists()) {
                bundle.outputDir.deleteRecursively()
            }
        }.onFailure { error ->
            Log.w(
                CAPTURE_DEBUG_TAG,
                "Unable to clean pending capture bundle ${bundle.outputDir.absolutePath}: ${error.message ?: error::class.java.simpleName}",
                error,
            )
        }
    }

    private fun clearPendingCaptureBundle() {
        val bundle = latestPendingCaptureBundle
        latestPendingCaptureBundle = null
        cleanupPendingCaptureBundle(bundle)
    }

    private fun recordCapturedDiagnosticsFrame(
        session: CaptureDiagnosticsSession?,
        bitmap: Bitmap,
        frameIndex: Int,
        focusDistance: Float,
    ) {
        if (session == null) {
            return
        }

        runCatching {
            val fileName = "frame_${(frameIndex + 1).toString().padStart(2, '0')}.jpg"
            saveBitmapJpeg(
                bitmap = bitmap,
                file = File(session.outputDir, fileName),
                jpegQuality = CAPTURE_DEBUG_JPEG_QUALITY,
            )
            session.capturedFrames += DebugCapturedFrame(
                index = frameIndex,
                focusDistance = focusDistance,
                fileName = fileName,
                width = bitmap.width,
                height = bitmap.height,
            )
            writeCaptureDiagnosticsMetadata(
                session = session,
                status = "capturing",
                processingMs = null,
                error = null,
            )
            appendCaptureDiagnosticsLog(
                session,
                "Saved raw frame ${frameIndex + 1} to $fileName (${bitmap.width}x${bitmap.height})",
            )
        }.onFailure { error ->
            Log.w(
                CAPTURE_DEBUG_TAG,
                "[${session.runId}] Unable to save raw frame ${frameIndex + 1}: ${error.message ?: error::class.java.simpleName}",
                error,
            )
        }
    }

    private fun saveCaptureDiagnosticsStackedResult(
        session: CaptureDiagnosticsSession?,
        stackedBytes: ByteArray,
    ) {
        if (session == null) {
            return
        }

        runCatching {
            File(session.outputDir, "stacked_result.jpg").writeBytes(stackedBytes)
            appendCaptureDiagnosticsLog(session, "Saved stacked_result.jpg")
        }.onFailure { error ->
            Log.w(
                CAPTURE_DEBUG_TAG,
                "[${session.runId}] Unable to save stacked result: ${error.message ?: error::class.java.simpleName}",
                error,
            )
        }
    }

    private fun finalizeCaptureDiagnosticsSession(
        session: CaptureDiagnosticsSession?,
        processingMs: Long?,
        status: String,
        error: Throwable?,
    ) {
        if (session == null) {
            return
        }

        runCatching {
            if (session.logs.isNotEmpty()) {
                writeTextFile(
                    file = File(session.outputDir, "log.txt"),
                    contents = session.logs.joinToString(separator = "\n", postfix = "\n"),
                )
            }
            if (error != null) {
                writeTextFile(
                    file = File(session.outputDir, "error.txt"),
                    contents = error.stackTraceToString(),
                )
            }
            writeCaptureDiagnosticsMetadata(
                session = session,
                status = status,
                processingMs = processingMs,
                error = error,
            )
        }.onFailure { finalizeError ->
            Log.w(
                CAPTURE_DEBUG_TAG,
                "[${session.runId}] Unable to finalize diagnostics session: ${finalizeError.message ?: finalizeError::class.java.simpleName}",
                finalizeError,
            )
        }
    }

    private fun writeCaptureDiagnosticsMetadata(
        session: CaptureDiagnosticsSession,
        status: String,
        processingMs: Long?,
        error: Throwable?,
    ) {
        val plannedFocusJson = JSONArray()
        session.plannedFocusPositions.forEach { focusDistance ->
            plannedFocusJson.put(focusDistance.toDouble())
        }
        val capturedFramesJson = JSONArray()
        session.capturedFrames.forEach { frame ->
            capturedFramesJson.put(
                JSONObject()
                    .put("index", frame.index)
                    .put("focusDistance", frame.focusDistance.toDouble())
                    .put("fileName", frame.fileName)
                    .put("width", frame.width)
                    .put("height", frame.height),
            )
        }
        val metadata = JSONObject()
            .put("runId", session.runId)
            .put("status", status)
            .put("cameraId", session.cameraId)
            .put("captureCount", session.request.captureCount)
            .put("captureOutputMode", session.captureOutputMode.wireValue)
            .put("enableStabilization", session.request.enableStabilization)
            .put("startFocusRatio", session.request.startFocusRatio.toDouble())
            .put("endFocusRatio", session.request.endFocusRatio.toDouble())
            .put("focusMin", session.focusMin.toDouble())
            .put("focusMax", session.focusMax.toDouble())
            .put("plannedFocusPositions", plannedFocusJson)
            .put("capturedFrames", capturedFramesJson)
            .put("capturedFrameCount", session.capturedFrames.size)
            .put("focusSettleMs", FOCUS_SETTLE_MS)
            .put("workingStackMaxEdge", resolveStackWorkingMaxEdge(session.request.captureCount))
            .put("captureWidth", session.captureTargetSize.width)
            .put("captureHeight", session.captureTargetSize.height)
            .put("stabilizationMode", stabilizationModeKey(currentAppliedStabilizationMode))
            .put("stabilizationFallback", currentStabilizationFallback)
            .put("deviceManufacturer", Build.MANUFACTURER)
            .put("deviceModel", Build.MODEL)
            .put("sdkInt", Build.VERSION.SDK_INT)
            .put("startedAtEpochMs", session.startedAtEpochMs)
            .put("processingMs", processingMs ?: JSONObject.NULL)
            .put("outputDir", session.outputDir.absolutePath)
            .put("error", error?.message ?: JSONObject.NULL)
        File(session.outputDir, "metadata.json").writeText(metadata.toString(2))
    }

    private fun appendCaptureDiagnosticsLog(
        session: CaptureDiagnosticsSession?,
        message: String,
    ) {
        if (session == null) {
            return
        }

        val formattedMessage = "${System.currentTimeMillis()} $message"
        session.logs += formattedMessage
        Log.i(CAPTURE_DEBUG_TAG, "[${session.runId}] $message")
    }

    private fun appendCaptureDiagnosticsError(
        session: CaptureDiagnosticsSession?,
        message: String,
        error: Throwable,
    ) {
        if (session == null) {
            return
        }

        val formattedMessage = "${System.currentTimeMillis()} ERROR $message"
        session.logs += formattedMessage
        Log.e(CAPTURE_DEBUG_TAG, "[${session.runId}] $message", error)
    }

    private fun saveBitmapJpeg(
        bitmap: Bitmap,
        file: File,
        jpegQuality: Int,
    ) {
        FileOutputStream(file).use { output ->
            bitmap.compress(Bitmap.CompressFormat.JPEG, jpegQuality, output)
        }
    }

    private fun encodeBitmapToJpegBytes(
        bitmap: Bitmap,
        jpegQuality: Int,
    ): ByteArray {
        return ByteArrayOutputStream().use { output ->
            bitmap.compress(Bitmap.CompressFormat.JPEG, jpegQuality, output)
            output.toByteArray()
        }
    }

    private fun decodeImageBounds(imageBytes: ByteArray): Size? {
        return BitmapFactory.Options().run {
            inJustDecodeBounds = true
            BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size, this)
            if (outWidth > 0 && outHeight > 0) {
                Size(outWidth, outHeight)
            } else {
                null
            }
        }
    }

    private fun writeTextFile(
        file: File,
        contents: String,
    ) {
        file.writeText(contents)
    }

    private fun prepareBitmapForStacking(
        bitmap: Bitmap,
        captureCount: Int,
    ): Bitmap {
        val maxEdge = resolveStackWorkingMaxEdge(captureCount)
        val resizedBitmap = resizeBitmapToMaxEdge(bitmap, maxEdge)
        val normalizedBitmap = ensureArgb8888Bitmap(resizedBitmap)
        if (normalizedBitmap !== resizedBitmap && resizedBitmap !== bitmap && !resizedBitmap.isRecycled) {
            resizedBitmap.recycle()
        }
        return normalizedBitmap
    }

    private fun resolveStackWorkingMaxEdge(captureCount: Int): Int {
        return when {
            captureCount >= 48 -> STACK_WORKING_MAX_EDGE_EXTREME
            captureCount >= 32 -> STACK_WORKING_MAX_EDGE_HIGH
            captureCount >= 21 -> STACK_WORKING_MAX_EDGE_MEDIUM
            else -> STACK_WORKING_MAX_EDGE_DEFAULT
        }
    }

    private fun resizeBitmapToMaxEdge(
        bitmap: Bitmap,
        maxEdge: Int,
    ): Bitmap {
        val longestEdge = maxOf(bitmap.width, bitmap.height)
        if (longestEdge <= maxEdge) {
            return bitmap
        }

        val scale = maxEdge.toFloat() / longestEdge.toFloat()
        val targetWidth = (bitmap.width * scale).toInt().coerceAtLeast(1)
        val targetHeight = (bitmap.height * scale).toInt().coerceAtLeast(1)
        return Bitmap.createScaledBitmap(bitmap, targetWidth, targetHeight, true)
    }

    private fun ensureArgb8888Bitmap(bitmap: Bitmap): Bitmap {
        if (bitmap.config == Bitmap.Config.ARGB_8888) {
            return bitmap
        }

        return bitmap.copy(Bitmap.Config.ARGB_8888, false)
    }

    private fun prepareWorkingStackDirectory(
        diagnosticsSession: CaptureDiagnosticsSession?,
    ): File {
        val rootDirectory = File(appContext.cacheDir, STACK_WORKING_ROOT_DIR).apply { mkdirs() }
        val runId = diagnosticsSession?.runId ?: "run-${System.currentTimeMillis()}-${UUID.randomUUID().toString().take(8)}"
        return File(rootDirectory, runId).apply {
            if (exists()) {
                deleteRecursively()
            }
            mkdirs()
        }
    }

    private fun writeWorkingStackFrame(
        bitmap: Bitmap,
        outputDirectory: File,
        frameIndex: Int,
    ): File {
        val outputFile = File(outputDirectory, "stack_input_${(frameIndex + 1).toString().padStart(2, '0')}.jpg")
        saveBitmapJpeg(
            bitmap = bitmap,
            file = outputFile,
            jpegQuality = STACK_WORKING_JPEG_QUALITY,
        )
        return outputFile
    }

    private fun writeHighResolutionStackFrame(
        bitmap: Bitmap,
        outputDirectory: File,
        frameIndex: Int,
    ): File {
        val outputFile = File(outputDirectory, "full_input_${(frameIndex + 1).toString().padStart(2, '0')}.jpg")
        saveBitmapJpeg(
            bitmap = bitmap,
            file = outputFile,
            jpegQuality = CAPTURE_DEBUG_JPEG_QUALITY,
        )
        return outputFile
    }

    private fun cleanupWorkingStackDirectory(outputDirectory: File?) {
        if (outputDirectory == null) {
            return
        }
        runCatching {
            if (outputDirectory.exists()) {
                outputDirectory.deleteRecursively()
            }
        }.onFailure { error ->
            Log.w(
                CAPTURE_DEBUG_TAG,
                "Unable to clean working stack directory ${outputDirectory.absolutePath}: ${error.message ?: error::class.java.simpleName}",
                error,
            )
        }
    }

    private fun buildStatusJson(
        ready: Boolean,
        cameraIndex: Int?,
        focus: JSONObject,
        messageZh: String,
        messageEn: String,
    ): JSONObject {
        return JSONObject()
            .put("backend", "android-native-route-b")
            .put("platformTarget", "android")
            .put("ready", ready)
            .put("previewKind", "bridge")
            .put("previewUrl", JSONObject.NULL)
            .put("cameraIndex", cameraIndex)
            .put("messageZh", messageZh)
            .put("messageEn", messageEn)
            .put("focus", focus)
            .put(
                "capabilities",
                JSONObject()
                    .put("rawBurst", true)
                    .put("stabilization", focus.optBoolean("stabilizationSupported", false)),
            )
    }

    private fun buildFocusJson(
        cameraId: String?,
        characteristics: CameraCharacteristics?,
    ): JSONObject {
        if (cameraId == null || characteristics == null) {
            return JSONObject()
                .put("manualFocusSupported", false)
                .put("autofocusSupported", false)
                .put("currentFocus", JSONObject.NULL)
                .put("focusMin", JSONObject.NULL)
                .put("focusMax", JSONObject.NULL)
                .put("closestFocusDistanceCm", JSONObject.NULL)
                .put("focalLengthMm", JSONObject.NULL)
                .put("telephotoCandidate", false)
                .put("macroCandidate", false)
                .put("teleMacroCandidate", false)
                .put("logicalMultiCamera", false)
                .put("stabilizationSupported", false)
                .put("stabilizationMode", stabilizationModeKey(StabilizationMode.OFF))
                .put("stabilizationFallback", false)
                .put("sweepStrategy", "bridge-pending")
                .put("messageZh", "等待 Android 原生相機初始化。")
                .put("messageEn", "Waiting for Android native camera initialization.")
        }

        val profile = buildCameraProfile(cameraId)
        val isCurrentSelection = cameraId == selectedCameraId
        val effectiveStabilizationMode = if (isCurrentSelection) {
            currentAppliedStabilizationMode
        } else {
            profile.stabilization.preferredMode
        }
        val stabilizationFallback = isCurrentSelection && currentStabilizationFallback
        val messageZhParts = mutableListOf<String>()
        val messageEnParts = mutableListOf<String>()

        if (profile.manualFocusSupported) {
            messageZhParts += "可進行 Android 原生焦距掃描。"
            messageEnParts += "Android native focus sweep is available."
        } else {
            messageZhParts += "這顆 Android 鏡頭沒有提供可用的手動焦距控制。"
            messageEnParts += "This Android lens does not expose usable manual focus control."
        }

        when {
            stabilizationFallback -> {
                messageZhParts += "鏡頭回報支援防手震，但這次工作階段無法穩定套用，已回退成一般模式。"
                messageEnParts += "The lens reported stabilization support, but this session had to fall back to the standard request path."
            }
            effectiveStabilizationMode != StabilizationMode.OFF -> {
                messageZhParts += "目前工作階段使用${stabilizationModeLabelZh(effectiveStabilizationMode)}。"
                messageEnParts += "The current session is using ${stabilizationModeLabelEn(effectiveStabilizationMode)}."
            }
        }

        when {
            profile.teleMacroCandidate -> {
                messageZhParts += "這顆鏡頭符合長焦微距條件，可把焦距 bar 往近端拉，當成 Xperia 長焦微距候選鏡頭使用。"
                messageEnParts += "This lens matches a tele-macro profile, so you can pull the focus bar toward the near end and use it as a tele-macro candidate."
            }
            profile.macroCandidate -> {
                messageZhParts += "這顆鏡頭有近拍能力，可把焦距 bar 往近端調整來做微距堆疊。"
                messageEnParts += "This lens can focus close, so you can move the focus bar toward the near end for macro-oriented stacks."
            }
        }

        return JSONObject()
            .put("manualFocusSupported", profile.manualFocusSupported)
            .put("autofocusSupported", profile.autofocusSupported)
            .put(
                "currentFocus",
                currentFocusDistance?.toDouble() ?: JSONObject.NULL,
            )
            .put("focusMin", if (profile.manualFocusSupported) 0.0 else JSONObject.NULL)
            .put(
                "focusMax",
                if (profile.manualFocusSupported) profile.minFocusDistance.toDouble() else JSONObject.NULL,
            )
            .put(
                "closestFocusDistanceCm",
                profile.closestFocusDistanceCm?.toDouble() ?: JSONObject.NULL,
            )
            .put(
                "focalLengthMm",
                profile.nominalFocalLengthMm?.toDouble() ?: JSONObject.NULL,
            )
            .put("telephotoCandidate", profile.telephotoCandidate)
            .put("macroCandidate", profile.macroCandidate)
            .put("teleMacroCandidate", profile.teleMacroCandidate)
            .put("logicalMultiCamera", profile.logicalMultiCamera)
            .put("stabilizationSupported", profile.stabilization.supported)
            .put("stabilizationMode", stabilizationModeKey(effectiveStabilizationMode))
            .put("stabilizationFallback", stabilizationFallback)
            .put("sweepStrategy", if (profile.manualFocusSupported) "manual" else "unsupported")
            .put("messageZh", messageZhParts.joinToString(" "))
            .put("messageEn", messageEnParts.joinToString(" "))
    }

    private fun buildCameraLabel(index: Int, profile: CameraProfile): Pair<String, String> {
        val baseLabelZh = when (profile.lensFacing) {
            CameraCharacteristics.LENS_FACING_FRONT -> "前鏡頭 $index"
            CameraCharacteristics.LENS_FACING_EXTERNAL -> "外接鏡頭 $index"
            else -> "後鏡頭 $index"
        }
        val baseLabelEn = when (profile.lensFacing) {
            CameraCharacteristics.LENS_FACING_FRONT -> "Front Camera $index"
            CameraCharacteristics.LENS_FACING_EXTERNAL -> "External Camera $index"
            else -> "Rear Camera $index"
        }
        val detailZh = mutableListOf<String>()
        val detailEn = mutableListOf<String>()

        buildLensRoleLabelZh(profile)?.let { detailZh += it }
        buildLensRoleLabelEn(profile)?.let { detailEn += it }
        profile.nominalFocalLengthMm?.let { focalLength ->
            val focalLabel = formatMetricValue(focalLength)
            detailZh += "$focalLabel mm"
            detailEn += "$focalLabel mm"
        }
        profile.closestFocusDistanceCm?.let { closestFocus ->
            if (closestFocus <= 20f) {
                val focusLabel = formatMetricValue(closestFocus)
                detailZh += "近拍 $focusLabel cm"
                detailEn += "Close $focusLabel cm"
            }
        }

        val suffixZh = if (detailZh.isNotEmpty()) {
            " | ${detailZh.joinToString(" | ")}"
        } else {
            ""
        }
        val suffixEn = if (detailEn.isNotEmpty()) {
            " | ${detailEn.joinToString(" | ")}"
        } else {
            ""
        }
        return "$baseLabelZh$suffixZh" to "$baseLabelEn$suffixEn"
    }

    private fun buildLensFacingValue(lensFacing: Int?): String {
        return when (lensFacing) {
            CameraCharacteristics.LENS_FACING_FRONT -> "front"
            CameraCharacteristics.LENS_FACING_EXTERNAL -> "external"
            else -> "rear"
        }
    }

    private fun buildCameraProfile(
        cameraId: String,
        availableCameraIds: List<String> = getCameraIds(),
    ): CameraProfile {
        val characteristics = getCharacteristics(cameraId)
        val minFocusDistance =
            characteristics.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f
        val afModes =
            characteristics.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES) ?: intArrayOf()
        val focalLengths =
            characteristics.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS) ?: floatArrayOf()
        val capabilities =
            characteristics.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: intArrayOf()
        val lensFacing = characteristics.get(CameraCharacteristics.LENS_FACING)
        val nominalFocalLengthMm = focalLengths.maxOrNull()
        val closestFocusDistanceCm = if (minFocusDistance > 0f) {
            100f / minFocusDistance
        } else {
            null
        }
        val rearNominalFocalLengths = availableCameraIds.mapNotNull { candidateCameraId ->
            val candidateCharacteristics = getCharacteristics(candidateCameraId)
            if (candidateCharacteristics.get(CameraCharacteristics.LENS_FACING) != CameraMetadata.LENS_FACING_BACK) {
                return@mapNotNull null
            }
            val candidateFocalLengths =
                candidateCharacteristics.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
                    ?: return@mapNotNull null
            candidateFocalLengths.maxOrNull()
        }.sorted()
        val shortestRearFocal = rearNominalFocalLengths.firstOrNull()
        val longestRearFocal = rearNominalFocalLengths.lastOrNull()
        val hasDistinctRearSpread =
            shortestRearFocal != null &&
                longestRearFocal != null &&
                longestRearFocal >= shortestRearFocal * 1.6f
        val telephotoCandidate = when {
            lensFacing != CameraMetadata.LENS_FACING_BACK || nominalFocalLengthMm == null -> false
            hasDistinctRearSpread -> nominalFocalLengthMm + 0.35f >= (longestRearFocal ?: nominalFocalLengthMm)
            else -> nominalFocalLengthMm >= 10f
        }
        val ultraWideCandidate = when {
            lensFacing != CameraMetadata.LENS_FACING_BACK || nominalFocalLengthMm == null -> false
            hasDistinctRearSpread ->
                nominalFocalLengthMm <= (shortestRearFocal ?: nominalFocalLengthMm) + 0.35f &&
                    nominalFocalLengthMm * 1.6f <= (longestRearFocal ?: nominalFocalLengthMm)
            else -> nominalFocalLengthMm <= 2.5f
        }
        val logicalMultiCamera =
            capabilities.contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA) ||
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                    characteristics.physicalCameraIds.isNotEmpty()
                } else {
                    false
                }
        val physicalCameraIds = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            characteristics.physicalCameraIds
        } else {
            emptySet()
        }
        val stabilization = detectStabilizationProfile(characteristics)
        val macroCandidate = closestFocusDistanceCm != null && closestFocusDistanceCm <= 10f
        val teleMacroCandidate =
            telephotoCandidate &&
                closestFocusDistanceCm != null &&
                closestFocusDistanceCm <= 6f

        return CameraProfile(
            cameraId = cameraId,
            lensFacing = lensFacing,
            manualFocusSupported = minFocusDistance > 0f,
            autofocusSupported = afModes.any { mode -> mode != CameraMetadata.CONTROL_AF_MODE_OFF },
            minFocusDistance = minFocusDistance,
            closestFocusDistanceCm = closestFocusDistanceCm,
            focalLengthsMm = focalLengths,
            nominalFocalLengthMm = nominalFocalLengthMm,
            logicalMultiCamera = logicalMultiCamera,
            physicalCameraIds = physicalCameraIds,
            stabilization = stabilization,
            telephotoCandidate = telephotoCandidate,
            ultraWideCandidate = ultraWideCandidate,
            macroCandidate = macroCandidate,
            teleMacroCandidate = teleMacroCandidate,
        )
    }

    private fun detectStabilizationProfile(
        characteristics: CameraCharacteristics,
    ): StabilizationProfile {
        val opticalModes =
            characteristics.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)
                ?: intArrayOf()
        val videoModes =
            characteristics.get(CameraCharacteristics.CONTROL_AVAILABLE_VIDEO_STABILIZATION_MODES)
                ?: intArrayOf()
        val opticalSupported = opticalModes.contains(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_ON)
        val previewSupported =
            videoModes.contains(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_PREVIEW_STABILIZATION)
        val videoSupported = videoModes.contains(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_ON)
        val preferredMode = when {
            opticalSupported -> StabilizationMode.OPTICAL
            previewSupported -> StabilizationMode.PREVIEW
            videoSupported -> StabilizationMode.VIDEO
            else -> StabilizationMode.OFF
        }
        return StabilizationProfile(
            preferredMode = preferredMode,
            opticalSupported = opticalSupported,
            previewSupported = previewSupported,
            videoSupported = videoSupported,
        )
    }

    private fun applyCameraDefaults(cameraId: String) {
        applyPreferredRequestOptions(
            cameraId = cameraId,
            manualFocusDistance = null,
            enableStabilization = false,
            sweepLock = null,
        )
    }

    private fun applyPreferredRequestOptions(
        cameraId: String,
        manualFocusDistance: Float?,
        enableStabilization: Boolean,
        sweepLock: SweepCaptureLock? = null,
    ) {
        val camera = boundCamera ?: throw IllegalStateException(
            "Android camera session is not bound."
        )
        val profile = buildCameraProfile(cameraId)
        val primaryOptions = buildCameraRequestOptions(
            profile = profile,
            manualFocusDistance = manualFocusDistance,
            includeStabilization = enableStabilization,
            sweepLock = sweepLock,
        )

        val primaryResult = runCatching {
            applyCameraRequestOptions(camera, primaryOptions)
        }
        primaryResult.onSuccess {
            currentAppliedStabilizationMode = if (enableStabilization) {
                profile.stabilization.preferredMode
            } else {
                StabilizationMode.OFF
            }
            currentStabilizationFallback = false
            return
        }

        if (!enableStabilization || profile.stabilization.preferredMode == StabilizationMode.OFF) {
            throw primaryResult.exceptionOrNull()
                ?: IllegalStateException("Unable to apply the default camera request options.")
        }

        val fallbackOptions = buildCameraRequestOptions(
            profile = profile,
            manualFocusDistance = manualFocusDistance,
            includeStabilization = false,
            sweepLock = sweepLock,
        )
        applyCameraRequestOptions(camera, fallbackOptions)
        currentAppliedStabilizationMode = StabilizationMode.OFF
        currentStabilizationFallback = true
    }

    private fun buildCameraRequestOptions(
        profile: CameraProfile,
        manualFocusDistance: Float?,
        includeStabilization: Boolean,
        sweepLock: SweepCaptureLock? = null,
    ): CaptureRequestOptions? {
        val builder = CaptureRequestOptions.Builder()
        var hasOptions = false

        if (includeStabilization) {
            hasOptions = addStabilizationRequestOptions(builder, profile.stabilization.preferredMode) || hasOptions
        }

        if (sweepLock != null) {
            if (sweepLock.aeLockSupported) {
                builder.setCaptureRequestOption(CaptureRequest.CONTROL_AE_LOCK, true)
            }
            if (sweepLock.awbLockSupported) {
                builder.setCaptureRequestOption(CaptureRequest.CONTROL_AWB_LOCK, true)
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                builder.setCaptureRequestOption(CaptureRequest.CONTROL_ZOOM_RATIO, sweepLock.zoomRatio)
            } else {
                builder.setCaptureRequestOption(CaptureRequest.SCALER_CROP_REGION, Rect(sweepLock.cropRegion))
            }
            sweepLock.distortionCorrectionMode?.let { mode ->
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                    builder.setCaptureRequestOption(CaptureRequest.DISTORTION_CORRECTION_MODE, mode)
                }
            }
            hasOptions = true
        }

        if (manualFocusDistance != null) {
            builder.setCaptureRequestOption(
                CaptureRequest.CONTROL_AF_MODE,
                CaptureRequest.CONTROL_AF_MODE_OFF,
            )
            builder.setCaptureRequestOption(
                CaptureRequest.LENS_FOCUS_DISTANCE,
                manualFocusDistance,
            )
            hasOptions = true
        } else if (profile.autofocusSupported) {
            builder.setCaptureRequestOption(
                CaptureRequest.CONTROL_AF_MODE,
                CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE,
            )
            hasOptions = true
        }

        return if (hasOptions) {
            builder.build()
        } else {
            null
        }
    }

    private fun addStabilizationRequestOptions(
        builder: CaptureRequestOptions.Builder,
        mode: StabilizationMode,
    ): Boolean {
        return when (mode) {
            StabilizationMode.OFF -> false
            StabilizationMode.OPTICAL -> {
                builder.setCaptureRequestOption(
                    CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE,
                    CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_ON,
                )
                true
            }
            StabilizationMode.PREVIEW -> {
                builder.setCaptureRequestOption(
                    CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE,
                    CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_PREVIEW_STABILIZATION,
                )
                true
            }
            StabilizationMode.VIDEO -> {
                builder.setCaptureRequestOption(
                    CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE,
                    CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_ON,
                )
                true
            }
        }
    }

    private fun applyCameraRequestOptions(
        camera: Camera,
        options: CaptureRequestOptions?,
    ) {
        val camera2Control = Camera2CameraControl.from(camera.cameraControl)
        val requestFuture = if (options == null) {
            camera2Control.clearCaptureRequestOptions()
        } else {
            camera2Control.setCaptureRequestOptions(options)
        }
        requestFuture.get(CAMERA_OPTION_TIMEOUT_MS, TimeUnit.MILLISECONDS)
    }

    private fun buildLensRoleLabelZh(profile: CameraProfile): String? {
        return when {
            profile.teleMacroCandidate -> "長焦微距候選"
            profile.telephotoCandidate -> "長焦"
            profile.ultraWideCandidate -> "超廣角"
            profile.macroCandidate -> "近拍候選"
            profile.logicalMultiCamera -> "多鏡頭"
            else -> null
        }
    }

    private fun buildLensRoleLabelEn(profile: CameraProfile): String? {
        return when {
            profile.teleMacroCandidate -> "Tele-macro candidate"
            profile.telephotoCandidate -> "Telephoto"
            profile.ultraWideCandidate -> "Ultra-wide"
            profile.macroCandidate -> "Macro candidate"
            profile.logicalMultiCamera -> "Multi-lens"
            else -> null
        }
    }

    private fun getCharacteristics(cameraId: String): CameraCharacteristics {
        return cameraManager.getCameraCharacteristics(cameraId)
    }

    private fun resolveStillCaptureTargetSize(cameraId: String): Size {
        val characteristics = getCharacteristics(cameraId)
        val streamConfigurationMap =
            characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        val outputSizes = streamConfigurationMap?.getOutputSizes(ImageFormat.JPEG)?.toList().orEmpty()
        return choosePreferredStillCaptureSize(outputSizes)
    }

    private fun choosePreferredStillCaptureSize(outputSizes: List<Size>): Size {
        val fallbackSize = Size(CAPTURE_FALLBACK_WIDTH, CAPTURE_FALLBACK_HEIGHT)
        if (outputSizes.isEmpty()) {
            return fallbackSize
        }

        val uniqueSizes = outputSizes.distinctBy { size -> "${size.width}x${size.height}" }
        val fourThreeSizes = uniqueSizes.filter { size -> isAspectRatioClose(size, 4f / 3f) }
        val candidateSizes = if (fourThreeSizes.isNotEmpty()) {
            fourThreeSizes
        } else {
            uniqueSizes
        }
        val preferredWindow = candidateSizes.filter { size ->
            val area = sizeArea(size)
            area in STILL_CAPTURE_MIN_ACCEPTABLE_AREA..STILL_CAPTURE_MAX_ACCEPTABLE_AREA
        }
        val prioritizedSizes = if (preferredWindow.isNotEmpty()) {
            preferredWindow
        } else {
            candidateSizes
        }
        return prioritizedSizes.minByOrNull { size ->
            abs(sizeArea(size) - STILL_CAPTURE_TARGET_AREA)
        } ?: candidateSizes.maxByOrNull { sizeArea(it) } ?: fallbackSize
    }

    private fun isAspectRatioClose(size: Size, targetRatio: Float): Boolean {
        if (size.width <= 0 || size.height <= 0) {
            return false
        }
        val ratio = size.width.toFloat() / size.height.toFloat()
        return abs(ratio - targetRatio) <= STILL_CAPTURE_ASPECT_TOLERANCE
    }

    private fun sizeArea(size: Size): Long {
        return size.width.toLong() * size.height.toLong()
    }

    private fun getCameraIds(): List<String> {
        if (!permissionGranted) {
            return emptyList()
        }
        return cameraManager.cameraIdList.filter { cameraId ->
            val characteristics = getCharacteristics(cameraId)
            val capabilities =
                characteristics.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
                    ?: intArrayOf()
            capabilities.contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_BACKWARD_COMPATIBLE)
        }
    }

    private fun saveImageToGallery(request: SaveImageRequest): SavedImageInfo {
        val imageBytes = decodeBase64ImagePayload(
            request.imageBase64 ?: throw IllegalStateException(
                "缺少要儲存的圖片資料。 / Missing image data to save."
            )
        )
        val fileName = sanitizeFileName(request.fileName)
        val relativePath = "${Environment.DIRECTORY_PICTURES}/Focus Stack Studio"
        val uri = saveBytesToPublicStorage(
            relativePath = relativePath,
            fileName = fileName,
            mimeType = "image/jpeg",
            bytes = imageBytes,
        )
        return SavedImageInfo(
            fileName = fileName,
            locationZh = "手機相簿的 Pictures/Focus Stack Studio",
            locationEn = "Pictures/Focus Stack Studio in the device gallery",
            uri = uri,
        )
    }

    private fun savePendingCaptureBundleToGallery(request: SaveImageRequest): SavedImageInfo {
        val bundle = latestPendingCaptureBundle ?: throw IllegalStateException(
            "找不到這次拍攝的 raw 暫存資料。請重新拍攝後再儲存。 / The raw capture bundle is no longer available. Capture again before saving."
        )
        val fileName = sanitizeFileName(request.fileName)
        val folderName = fileName.substringBeforeLast('.').ifBlank {
            "focus-stack-${System.currentTimeMillis()}"
        }
        val relativePath = "${Environment.DIRECTORY_PICTURES}/Focus Stack Studio/$folderName"
        val rawRelativePath = "$relativePath/raw"
        val stackedFile = File(bundle.outputDir, "stacked_result.jpg")
        if (!stackedFile.exists()) {
            throw IllegalStateException(
                "找不到合成結果檔案。 / The stacked result file is missing."
            )
        }

        val resultUri = saveBytesToPublicStorage(
            relativePath = relativePath,
            fileName = fileName,
            mimeType = "image/jpeg",
            bytes = stackedFile.readBytes(),
        )
        bundle.capturedFrames.sortedBy { frame -> frame.index }.forEach { frame ->
            val rawFile = File(bundle.rawFramesDir, frame.fileName)
            if (!rawFile.exists()) {
                return@forEach
            }
            saveBytesToPublicStorage(
                relativePath = rawRelativePath,
                fileName = frame.fileName,
                mimeType = "image/jpeg",
                bytes = rawFile.readBytes(),
            )
            frame.dngFileName?.let { dngFileName ->
                val dngFile = File(bundle.rawFramesDir, dngFileName)
                if (dngFile.exists()) {
                    saveBytesToPublicStorage(
                        relativePath = rawRelativePath,
                        fileName = dngFileName,
                        mimeType = "image/x-adobe-dng",
                        bytes = dngFile.readBytes(),
                    )
                }
            }
        }
        val metadataFile = File(bundle.outputDir, "metadata.json")
        if (metadataFile.exists()) {
            runCatching {
                saveBytesToPublicStorage(
                    relativePath = relativePath,
                    fileName = "metadata.json",
                    mimeType = "application/json",
                    bytes = metadataFile.readBytes(),
                )
            }.onFailure { error ->
                Log.w(
                    CAPTURE_DEBUG_TAG,
                    "Skipping metadata export for raw capture bundle ${bundle.runId}: ${error.message ?: error::class.java.simpleName}",
                    error,
                )
            }
        }

        latestPendingCaptureBundle = null
        cleanupPendingCaptureBundle(bundle)
        return SavedImageInfo(
            fileName = fileName,
            locationZh = "手機相簿的 Pictures/Focus Stack Studio",
            locationEn = "Pictures/Focus Stack Studio in the device gallery",
            uri = resultUri,
            folderName = folderName,
            savedRawFrameCount = bundle.capturedFrames.size,
        )
    }

    private fun saveBytesToPublicStorage(
        relativePath: String,
        fileName: String,
        mimeType: String,
        bytes: ByteArray,
    ): Uri {
        val sanitizedFileName = sanitizeFileName(fileName)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, sanitizedFileName)
                put(MediaStore.MediaColumns.MIME_TYPE, mimeType)
                put(MediaStore.MediaColumns.RELATIVE_PATH, relativePath)
                put(MediaStore.MediaColumns.IS_PENDING, 1)
            }
            val resolver = appContext.contentResolver
            val collection = if (mimeType.startsWith("image/")) {
                MediaStore.Images.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
            } else {
                MediaStore.Files.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
            }
            val uri = resolver.insert(collection, values) ?: throw IllegalStateException(
                "無法建立儲存位置。 / Unable to create the Android save location."
            )
            try {
                resolver.openOutputStream(uri)?.use { output ->
                    output.write(bytes)
                } ?: throw IllegalStateException(
                    "無法寫入檔案。 / Unable to write the file."
                )
                values.clear()
                values.put(MediaStore.MediaColumns.IS_PENDING, 0)
                resolver.update(uri, values, null, null)
                return uri
            } catch (error: Throwable) {
                resolver.delete(uri, null, null)
                throw error
            }
        }

        val relativeSubPath = relativePath
            .removePrefix("${Environment.DIRECTORY_PICTURES}/")
            .removePrefix(Environment.DIRECTORY_PICTURES)
            .trimStart('/', '\\')
        val outputDir = File(
            Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES),
            relativeSubPath,
        )
        if (!outputDir.exists() && !outputDir.mkdirs()) {
            throw IllegalStateException(
                "無法建立圖片資料夾。 / Unable to create the Pictures folder."
            )
        }
        val outputFile = File(outputDir, sanitizedFileName)
        FileOutputStream(outputFile).use { output ->
            output.write(bytes)
        }
        MediaScannerConnection.scanFile(
            appContext,
            arrayOf(outputFile.absolutePath),
            arrayOf(mimeType),
            null,
        )
        return Uri.fromFile(outputFile)
    }

    private fun decodeBase64ImagePayload(payload: String): ByteArray {
        val cleanPayload = payload.substringAfter(",", payload)
        return try {
            Base64.decode(cleanPayload, Base64.DEFAULT)
        } catch (error: IllegalArgumentException) {
            throw IllegalStateException(
                "圖片資料無法解碼。 / The image payload could not be decoded.",
                error,
            )
        }
    }

    private fun sanitizeFileName(fileName: String): String {
        val trimmed = fileName.trim()
        if (trimmed.isEmpty()) {
            return "focus-stack-${System.currentTimeMillis()}.jpg"
        }
        val safeName = trimmed.replace(Regex("[\\\\/:*?\"<>|]"), "-")
        return if (safeName.lowercase(Locale.US).endsWith(".jpg")) {
            safeName
        } else {
            "$safeName.jpg"
        }
    }

    private fun imageProxyToBase64(imageProxy: ImageProxy): String {
        val bitmap = runCatching { imageProxyToBitmap(imageProxy) }.getOrNull() ?: return ""
        return ByteArrayOutputStream().use { output ->
            bitmap.compress(Bitmap.CompressFormat.JPEG, PREVIEW_JPEG_QUALITY, output)
            bitmap.recycle()
            Base64.encodeToString(output.toByteArray(), Base64.NO_WRAP)
        }
    }

    private fun imageProxyToBitmap(imageProxy: ImageProxy): Bitmap {
        val bitmap = when (imageProxy.format) {
            ImageFormat.JPEG,
            ImageFormat.JPEG_R -> {
                val buffer = imageProxy.planes.firstOrNull()?.buffer?.duplicate()
                    ?: throw IllegalStateException("JPEG image buffer is missing.")
                val bytes = ByteArray(buffer.remaining())
                buffer.get(bytes)
                BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
                    ?: throw IllegalStateException("Unable to decode JPEG capture.")
            }

            ImageFormat.YUV_420_888 -> {
                val nv21 = yuv420888ToNv21(imageProxy)
                if (nv21.isEmpty()) {
                    throw IllegalStateException("Unable to decode YUV capture.")
                }
                val jpegBytes = ByteArrayOutputStream().use { output ->
                    YuvImage(
                        nv21,
                        ImageFormat.NV21,
                        imageProxy.width,
                        imageProxy.height,
                        null,
                    ).compressToJpeg(
                        Rect(0, 0, imageProxy.width, imageProxy.height),
                        95,
                        output,
                    )
                    output.toByteArray()
                }
                BitmapFactory.decodeByteArray(jpegBytes, 0, jpegBytes.size)
                    ?: throw IllegalStateException("Unable to decode YUV capture JPEG.")
            }

            else -> {
                throw IllegalStateException(
                    "Unsupported Android image format: ${imageProxy.format}"
                )
            }
        }

        return rotateBitmap(bitmap, imageProxy.imageInfo.rotationDegrees)
    }

    private fun rotateBitmap(bitmap: Bitmap, rotationDegrees: Int): Bitmap {
        if (rotationDegrees == 0) {
            return bitmap
        }

        val matrix = Matrix().apply {
            postRotate(rotationDegrees.toFloat())
        }
        val rotated = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        if (rotated !== bitmap) {
            bitmap.recycle()
        }
        return rotated
    }

    private fun yuv420888ToNv21(imageProxy: ImageProxy): ByteArray {
        val image = imageProxy.image ?: return ByteArray(0)
        val width = image.width
        val height = image.height
        val ySize = width * height
        val uvSize = width * height / 4
        val nv21 = ByteArray(ySize + uvSize * 2)

        val yBuffer = image.planes[0].buffer.duplicate()
        val uBuffer = image.planes[1].buffer.duplicate()
        val vBuffer = image.planes[2].buffer.duplicate()
        val yRowStride = image.planes[0].rowStride
        val uRowStride = image.planes[1].rowStride
        val vRowStride = image.planes[2].rowStride
        val uPixelStride = image.planes[1].pixelStride
        val vPixelStride = image.planes[2].pixelStride

        var outputOffset = 0
        for (row in 0 until height) {
            yBuffer.position(row * yRowStride)
            yBuffer.get(nv21, outputOffset, width)
            outputOffset += width
        }

        outputOffset = ySize
        for (row in 0 until height / 2) {
            for (col in 0 until width / 2) {
                val vIndex = row * vRowStride + col * vPixelStride
                val uIndex = row * uRowStride + col * uPixelStride
                nv21[outputOffset++] = vBuffer.get(vIndex)
                nv21[outputOffset++] = uBuffer.get(uIndex)
            }
        }

        return nv21
    }

    private fun <T> runOnMainBlocking(block: () -> T): T {
        if (Looper.myLooper() == Looper.getMainLooper()) {
            return block()
        }

        var result: Result<T>? = null
        val latch = CountDownLatch(1)
        mainHandler.post {
            result = runCatching(block)
            latch.countDown()
        }

        check(latch.await(15, TimeUnit.SECONDS)) {
            "Timed out waiting for Android camera operation on the main thread."
        }
        return result!!.getOrThrow()
    }
}

private fun formatFocusDistance(focusDistance: Float): String {
    return String.format(Locale.US, "%.2f", focusDistance)
}

private fun formatMetricValue(value: Float): String {
    return String.format(Locale.US, "%.1f", value)
}

private fun stabilizationModeKey(mode: StabilizationMode): String {
    return when (mode) {
        StabilizationMode.OFF -> "off"
        StabilizationMode.OPTICAL -> "optical"
        StabilizationMode.PREVIEW -> "preview"
        StabilizationMode.VIDEO -> "video"
    }
}

private fun stabilizationModeLabelZh(mode: StabilizationMode): String {
    return when (mode) {
        StabilizationMode.OFF -> "一般模式"
        StabilizationMode.OPTICAL -> "光學防手震"
        StabilizationMode.PREVIEW -> "預覽防手震"
        StabilizationMode.VIDEO -> "電子防手震"
    }
}

private fun stabilizationModeLabelEn(mode: StabilizationMode): String {
    return when (mode) {
        StabilizationMode.OFF -> "Standard mode"
        StabilizationMode.OPTICAL -> "Optical stabilization"
        StabilizationMode.PREVIEW -> "Preview stabilization"
        StabilizationMode.VIDEO -> "Electronic stabilization"
    }
}

data class NativeCaptureStackResult(
    val imageBase64: String,
    val processingMs: Long,
)

private class CaptureJobSnapshot(
    val jobId: String,
    val totalFrames: Int,
) {
    @Volatile
    var stage: String = "queued"

    @Volatile
    var currentFrame: Int = 0

    @Volatile
    var completedFrames: Int = 0

    @Volatile
    var progressPercent: Int = 0

    @Volatile
    var processingMs: Long? = null

    @Volatile
    var error: String? = null

    @Volatile
    var imageBase64: String? = null

    fun toStatusJson(): JSONObject {
        return JSONObject()
            .put("jobId", jobId)
            .put("stage", stage)
            .put("currentFrame", currentFrame)
            .put("completedFrames", completedFrames)
            .put("totalFrames", totalFrames)
            .put("progressPercent", progressPercent)
            .put("processingMs", processingMs ?: JSONObject.NULL)
            .put("error", error ?: JSONObject.NULL)
    }

    fun toResultJson(): JSONObject {
        if (stage == "failed") {
            throw IllegalStateException(
                error ?: "Android native capture failed."
            )
        }
        val payload = imageBase64 ?: throw IllegalStateException(
            "拍攝結果尚未完成。 / Capture result is not ready yet."
        )
        return JSONObject()
            .put("jobId", jobId)
            .put("imageBase64", payload)
            .put("progressPercent", progressPercent)
            .put("processingMs", processingMs ?: JSONObject.NULL)
    }
}

private data class SaveImageRequest(
    val imageBase64: String?,
    val fileName: String,
    val captureOutputMode: CaptureOutputMode,
) {
    companion object {
        fun fromJson(payloadJson: String): SaveImageRequest {
            val payload = JSONObject(payloadJson)
            val captureOutputMode =
                CaptureOutputMode.fromWireValue(payload.optString("captureOutputMode", "stack-only"))
            val imageBase64 = payload.optString("imageBase64", "").ifBlank { null }
            if (!captureOutputMode.includesRawFrames && imageBase64.isNullOrBlank()) {
                throw IllegalStateException(
                    "缺少要儲存的圖片資料。 / Missing image data to save."
                )
            }
            val fileName = payload.optString("fileName", "focus-stack-${System.currentTimeMillis()}.jpg")
            return SaveImageRequest(
                imageBase64 = imageBase64,
                fileName = fileName,
                captureOutputMode = captureOutputMode,
            )
        }
    }
}

private data class SavedImageInfo(
    val fileName: String,
    val locationZh: String,
    val locationEn: String,
    val uri: Uri,
    val folderName: String? = null,
    val savedRawFrameCount: Int = 0,
)

private data class NativeFocusSweepRequest(
    val captureCount: Int,
    val startFocusRatio: Float,
    val endFocusRatio: Float,
    val stackingMode: String,
    val captureOutputMode: CaptureOutputMode,
    val enableStabilization: Boolean,
) {
    companion object {
        fun fromJson(payloadJson: String): NativeFocusSweepRequest {
            val payload = JSONObject(payloadJson)
            val captureCount = payload.optInt("captureCount", 9).coerceAtLeast(1)
            val startFocusRatio = payload.optDouble("startFocusRatio", 0.15).toFloat()
                .coerceIn(0f, 1f)
            val endFocusRatio = payload.optDouble("endFocusRatio", 0.85).toFloat()
                .coerceIn(0f, 1f)
            val stackingMode = payload.optString("stackingMode", "A").uppercase(Locale.US)
            val captureOutputMode =
                CaptureOutputMode.fromWireValue(payload.optString("captureOutputMode", "stack-only"))
            val enableStabilization = payload.optBoolean("enableStabilization", false)
            return NativeFocusSweepRequest(
                captureCount = captureCount,
                startFocusRatio = startFocusRatio,
                endFocusRatio = endFocusRatio,
                stackingMode = stackingMode,
                captureOutputMode = captureOutputMode,
                enableStabilization = enableStabilization,
            )
        }
    }
}

private data class PreviewFocusRequest(
    val focusRatio: Float,
) {
    companion object {
        fun fromJson(payloadJson: String): PreviewFocusRequest {
            val payload = JSONObject(payloadJson)
            val focusRatio = payload.optDouble("focusRatio", 0.5).toFloat()
                .coerceIn(0f, 1f)
            return PreviewFocusRequest(focusRatio)
        }
    }
}

private fun buildFocusPositions(
    captureCount: Int,
    startFocus: Float,
    endFocus: Float,
): List<Float> {
    require(captureCount >= 2) { "At least two frames are required for focus stacking." }
    require(startFocus != endFocus) { "Start and end focus distances must be different." }

    if (captureCount == 2) {
        return listOf(startFocus, endFocus)
    }

    val step = (endFocus - startFocus) / (captureCount - 1).toFloat()
    return List(captureCount) { index -> startFocus + step * index }
}

private fun mapFocusRatio(
    focusMin: Float,
    focusMax: Float,
    ratio: Float,
): Float {
    val clippedRatio = ratio.coerceIn(0f, 1f)
    return focusMin + (focusMax - focusMin) * clippedRatio
}

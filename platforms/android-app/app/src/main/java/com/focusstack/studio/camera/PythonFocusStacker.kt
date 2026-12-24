package com.focusstack.studio.camera

import android.content.Context
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform
import org.json.JSONArray
import org.json.JSONObject
import java.io.File


data class CapturedFrameMetadata(
    val logicalCameraId: String,
    val physicalCameraId: String,
    val requestedFocusDiopters: Float,
    val actualFocusDiopters: Float,
    val focalLengthMm: Float,
    val zoomRatio: Float,
    val cropRegion: android.graphics.Rect,
    val intrinsicCalibration: FloatArray?,
    val distortion: FloatArray?,
    val poseRotation: FloatArray?,
    val poseTranslation: FloatArray?,
    val activeArray: android.graphics.Rect?,
    val preCorrectionActiveArray: android.graphics.Rect?,
    val distortionCorrectionMode: Int?,
    val focusDistanceCalibration: Int?,
    val lensState: Int,
    val exposureTimeNs: Long,
    val sensitivityIso: Int,
    val aeLocked: Boolean,
    val aeState: Int?,
    val awbMode: Int,
    val awbLocked: Boolean,
    val awbState: Int,
    val awbGains: FloatArray?,
    val sensorTimestampNs: Long,
    val jpegOrientationDegrees: Int,
) {
    private fun rectJson(value: android.graphics.Rect?): Any {
        return value?.let { rect ->
            JSONObject()
                .put("left", rect.left)
                .put("top", rect.top)
                .put("right", rect.right)
                .put("bottom", rect.bottom)
        } ?: JSONObject.NULL
    }

    private fun floatArrayJson(value: FloatArray?): Any {
        return value?.let { values -> JSONArray(values.map { it.toDouble() }) } ?: JSONObject.NULL
    }

    fun toManifestJson(
        captureOrder: Int,
        workingPath: String,
        jpegPath: String,
        dngPath: String?,
        adaptiveSupplement: Boolean,
    ): JSONObject {
        return JSONObject()
            .put("captureOrder", captureOrder)
            .put("requestedFocusDiopters", requestedFocusDiopters.toDouble())
            .put("actualFocusDiopters", actualFocusDiopters.toDouble())
            .put("workingPath", workingPath)
            .put("jpegPath", jpegPath)
            .put("dngPath", dngPath ?: JSONObject.NULL)
            .put("adaptiveSupplement", adaptiveSupplement)
            .put(
                "camera",
                JSONObject()
                    .put("logicalCameraId", logicalCameraId)
                    .put("physicalCameraId", physicalCameraId),
            )
            .put(
                "lens",
                JSONObject()
                    .put("focalLengthMm", focalLengthMm.toDouble())
                    .put("intrinsicCalibration", floatArrayJson(intrinsicCalibration))
                    .put("distortion", floatArrayJson(distortion))
                    .put("poseRotation", floatArrayJson(poseRotation))
                    .put("poseTranslation", floatArrayJson(poseTranslation))
                    .put("focusDistanceCalibration", focusDistanceCalibration ?: JSONObject.NULL)
                    .put("state", lensState),
            )
            .put(
                "geometry",
                JSONObject()
                    .put("zoomRatio", zoomRatio.toDouble())
                    .put("cropRegion", rectJson(cropRegion))
                    .put("distortionCorrectionMode", distortionCorrectionMode ?: JSONObject.NULL)
                    .put("jpegOrientationDegrees", jpegOrientationDegrees),
            )
            .put(
                "sensor",
                JSONObject()
                    .put("timestampNs", sensorTimestampNs)
                    .put("activeArray", rectJson(activeArray))
                    .put("preCorrectionActiveArray", rectJson(preCorrectionActiveArray)),
            )
            .put(
                "exposure",
                JSONObject()
                    .put("timeNs", exposureTimeNs)
                    .put("sensitivityIso", sensitivityIso)
                    .put("locked", aeLocked)
                    .put("aeState", aeState ?: JSONObject.NULL),
            )
            .put(
                "whiteBalance",
                JSONObject()
                    .put("mode", awbMode)
                    .put("locked", awbLocked)
                    .put("state", awbState)
                    .put("gains", floatArrayJson(awbGains)),
            )
    }
}


object PythonFocusStacker {
    private class PythonProgressReporter(
        private val onProgress: ((Int) -> Unit)?,
        private val onLog: ((String) -> Unit)?,
    ) {
        @Suppress("unused")
        fun update(percent: Int) {
            onProgress?.invoke(percent.coerceIn(0, 100))
        }

        @Suppress("unused")
        fun log(message: String) {
            onLog?.invoke(message)
        }
    }

    @Synchronized
    private fun ensurePythonStarted(context: Context) {
        if (!Python.isStarted()) {
            Python.start(AndroidPlatform(context.applicationContext))
        }
    }

    fun stackFilesToJpeg(
        context: Context,
        frameFiles: List<File>,
        fullResolutionFrameFiles: List<File>? = null,
        focusPositions: List<Float>? = null,
        frameMetadata: List<CapturedFrameMetadata>? = null,
        rawFrameFiles: List<File?>? = null,
        initialFrameCount: Int? = null,
        stackingMode: String = "A",
        diagnosticsOutputDir: File? = null,
        onProgress: ((Int) -> Unit)? = null,
        onLog: ((String) -> Unit)? = null,
    ): ByteArray {
        require(frameFiles.isNotEmpty()) {
            "At least one captured frame file is required for Python output."
        }
        val resolvedFullResolutionFiles = fullResolutionFrameFiles ?: frameFiles
        require(resolvedFullResolutionFiles.size == frameFiles.size) {
            "Full-resolution frame count must match working frame count."
        }
        val resolvedFocusPositions = focusPositions ?: frameFiles.indices.map { it.toFloat() }
        require(resolvedFocusPositions.size == frameFiles.size) {
            "Focus-position count must match working frame count."
        }
        if (frameMetadata != null) {
            require(frameMetadata.size == frameFiles.size) {
                "Measured frame-metadata count must match working frame count."
            }
        }
        val resolvedRawFrameFiles = rawFrameFiles ?: List(frameFiles.size) { null }
        require(resolvedRawFrameFiles.size == frameFiles.size) {
            "RAW frame count must match working frame count."
        }

        diagnosticsOutputDir?.mkdirs()
        ensurePythonStarted(context)
        onProgress?.invoke(0)
        onLog?.invoke(
            "Python backend starting with ${frameFiles.size} working and ${resolvedFullResolutionFiles.size} full-resolution frame file(s).",
        )

        val outputFile = File.createTempFile("focus-stack-python-", ".jpg", context.cacheDir)
        return try {
            val python = Python.getInstance()
            val module = python.getModule("focus_stacking_android")
            val reporter = PythonProgressReporter(onProgress, onLog)
            val originalFrameCount = (initialFrameCount ?: frameFiles.size).coerceIn(0, frameFiles.size)
            val manifestFrames = JSONArray()
            frameFiles.indices.forEach { index ->
                val manifestFrame = frameMetadata?.get(index)?.toManifestJson(
                    captureOrder = index,
                    workingPath = frameFiles[index].absolutePath,
                    jpegPath = resolvedFullResolutionFiles[index].absolutePath,
                    dngPath = resolvedRawFrameFiles[index]?.absolutePath,
                    adaptiveSupplement = index >= originalFrameCount,
                ) ?: JSONObject()
                        .put("captureOrder", index)
                        .put("requestedFocusDiopters", resolvedFocusPositions[index].toDouble())
                        .put("actualFocusDiopters", resolvedFocusPositions[index].toDouble())
                        .put("workingPath", frameFiles[index].absolutePath)
                        .put("jpegPath", resolvedFullResolutionFiles[index].absolutePath)
                        .put(
                            "dngPath",
                            resolvedRawFrameFiles[index]?.absolutePath ?: JSONObject.NULL,
                        )
                        .put("adaptiveSupplement", index >= originalFrameCount)
                manifestFrames.put(manifestFrame)
            }
            val manifest = JSONObject()
                .put("schemaVersion", if (frameMetadata == null) 2 else 3)
                .put("frames", manifestFrames)
                .put(
                    "adaptiveCapture",
                    JSONObject()
                        .put("initialFrameCount", originalFrameCount)
                        .put("supplementalFrameCount", frameFiles.size - originalFrameCount),
                )
            val payloadJson = module.callAttr(
                "stack_manifest_to_json",
                manifest.toString(),
                stackingMode,
                diagnosticsOutputDir?.absolutePath,
                outputFile.absolutePath,
                reporter,
            ).toString()
            val payload = JSONObject(payloadJson)
            val resolvedOutputFile = File(payload.getString("outputPath"))
            val result = resolvedOutputFile.readBytes()
            onProgress?.invoke(100)
            onLog?.invoke(
                "Python backend finished at ${payload.getInt("width")}x${payload.getInt("height")} from ${payload.getInt("frameCount")} frame(s).",
            )
            result
        } finally {
            outputFile.delete()
        }
    }

    fun suggestSupplementalFocusPositions(
        context: Context,
        frameFiles: List<File>,
        focusPositions: List<Float>,
        maxSupplemental: Int = 4,
    ): List<Float> {
        if (frameFiles.size < 2 || frameFiles.size != focusPositions.size || maxSupplemental <= 0) {
            return emptyList()
        }
        ensurePythonStarted(context)
        val payload = Python.getInstance()
            .getModule("focus_stacking_android")
            .callAttr(
                "suggest_supplemental_focus_positions_json",
                frameFiles.map { it.absolutePath },
                focusPositions,
                maxSupplemental,
            )
            .toString()
        val positions = JSONObject(payload).getJSONArray("focusPositions")
        return List(positions.length()) { index -> positions.getDouble(index).toFloat() }
    }
}

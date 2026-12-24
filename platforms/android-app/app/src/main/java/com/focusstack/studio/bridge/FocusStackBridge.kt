package com.focusstack.studio.bridge

import android.webkit.JavascriptInterface
import com.focusstack.studio.camera.AndroidCameraController
import org.json.JSONArray
import org.json.JSONObject


class FocusStackBridge(
    private val cameraController: AndroidCameraController,
) {
    @JavascriptInterface
    fun listCameras(): String = bridgeResult {
        parseJsonPayload(cameraController.listCamerasJson())
    }

    @JavascriptInterface
    fun selectCamera(cameraIndex: Int): String = bridgeResult {
        parseJsonPayload(cameraController.selectCameraJson(cameraIndex))
    }

    @JavascriptInterface
    fun getCameraStatus(): String = bridgeResult {
        parseJsonPayload(cameraController.getCameraStatusJson())
    }

    @JavascriptInterface
    fun getPreviewFrame(): String = bridgeResult {
        cameraController.getPreviewFrameDataUrl()
    }

    @JavascriptInterface
    fun setPreviewSuspended(suspended: Boolean): String = bridgeResult {
        cameraController.setPreviewSuspended(suspended)
        true
    }

    @JavascriptInterface
    fun previewFocus(payloadJson: String): String = bridgeResult {
        parseJsonPayload(cameraController.previewFocusJson(payloadJson))
    }

    @JavascriptInterface
    fun startCaptureStackJob(payloadJson: String): String = bridgeResult {
        parseJsonPayload(cameraController.startCaptureStackJobJson(payloadJson))
    }

    @JavascriptInterface
    fun getCaptureJob(jobId: String): String = bridgeResult {
        parseJsonPayload(cameraController.getCaptureJobJson(jobId))
    }

    @JavascriptInterface
    fun getCaptureResult(jobId: String): String = bridgeResult {
        parseJsonPayload(cameraController.getCaptureResultJson(jobId))
    }

    @JavascriptInterface
    fun saveImage(payloadJson: String): String = bridgeResult {
        parseJsonPayload(cameraController.saveImageJson(payloadJson))
    }

    @JavascriptInterface
    fun discardPendingCaptureOutput(): String = bridgeResult {
        parseJsonPayload(cameraController.discardPendingCaptureOutputJson())
    }

    @JavascriptInterface
    fun captureStack(payloadJson: String): String = bridgeResult {
        val result = cameraController.captureStack(payloadJson)
        JSONObject()
            .put("imageBase64", result.imageBase64)
            .put("processingMs", result.processingMs)
    }

    private fun bridgeResult(block: () -> Any): String {
        return try {
            JSONObject()
                .put("ok", true)
                .put("data", block())
                .toString()
        } catch (error: Throwable) {
            JSONObject()
                .put("ok", false)
                .put(
                    "error",
                    error.message ?: "Android bridge request failed.",
                )
                .toString()
        }
    }

    private fun parseJsonPayload(payloadJson: String): Any {
        val trimmedPayload = payloadJson.trim()
        return when {
            trimmedPayload.startsWith("[") -> JSONArray(trimmedPayload)
            trimmedPayload.startsWith("{") -> JSONObject(trimmedPayload)
            else -> payloadJson
        }
    }
}

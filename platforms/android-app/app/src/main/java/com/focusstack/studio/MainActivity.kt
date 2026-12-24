package com.focusstack.studio

import android.Manifest
import android.annotation.SuppressLint
import android.content.pm.ApplicationInfo
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.os.Bundle
import android.view.Surface
import android.webkit.WebChromeClient
import android.webkit.WebResourceRequest
import android.webkit.WebView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.webkit.WebViewAssetLoader
import androidx.webkit.WebViewClientCompat
import com.focusstack.studio.bridge.FocusStackBridge
import com.focusstack.studio.camera.AndroidCameraController
import com.focusstack.studio.databinding.ActivityMainBinding


class MainActivity : AppCompatActivity() {
    private lateinit var binding: ActivityMainBinding
    private lateinit var bridge: FocusStackBridge
    private lateinit var cameraController: AndroidCameraController
    private lateinit var assetLoader: WebViewAssetLoader

    private val cameraPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        cameraController.updatePermissionState(granted)
        if (granted) {
            cameraController.ensureDefaultCameraSelected()
        }
        binding.webView.reload()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        assetLoader = WebViewAssetLoader.Builder()
            .addPathHandler("/assets/", WebViewAssetLoader.AssetsPathHandler(this))
            .build()

        cameraController = AndroidCameraController(this, applicationContext)
        bridge = FocusStackBridge(cameraController)
        cameraController.updateDisplayRotation(currentDisplayRotation())

        configureWebView(binding.webView)
        requestCameraPermissionIfNeeded()
        binding.webView.loadUrl("https://appassets.androidplatform.net/assets/index.html")
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        cameraController.updateDisplayRotation(currentDisplayRotation())
        binding.webView.invalidate()
        binding.webView.post {
            binding.webView.evaluateJavascript(
                "window.dispatchEvent(new Event('focusstack:force-preview-refresh'));",
                null,
            )
        }
    }

    override fun onDestroy() {
        binding.webView.removeJavascriptInterface("FocusStackAndroid")
        cameraController.release()
        super.onDestroy()
    }

    @SuppressLint("SetJavaScriptEnabled")
    private fun configureWebView(webView: WebView) {
        val isDebuggable =
            (applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE) != 0
        WebView.setWebContentsDebuggingEnabled(isDebuggable)

        webView.settings.javaScriptEnabled = true
        webView.settings.domStorageEnabled = true
        webView.settings.mediaPlaybackRequiresUserGesture = false
        webView.settings.allowFileAccess = false
        webView.settings.allowContentAccess = false

        webView.webChromeClient = WebChromeClient()
        webView.webViewClient = object : WebViewClientCompat() {
            override fun shouldInterceptRequest(
                view: WebView,
                request: WebResourceRequest,
            ) = assetLoader.shouldInterceptRequest(request.url)
        }
        webView.addJavascriptInterface(bridge, "FocusStackAndroid")
    }

    private fun requestCameraPermissionIfNeeded() {
        val granted = ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        cameraController.updatePermissionState(granted)
        cameraController.updateDisplayRotation(currentDisplayRotation())

        if (granted) {
            cameraController.ensureDefaultCameraSelected()
            return
        }

        cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
    }

    private fun currentDisplayRotation(): Int {
        return binding.webView.display?.rotation ?: display?.rotation ?: Surface.ROTATION_0
    }
}

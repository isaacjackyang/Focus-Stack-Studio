(function bootstrapCameraProviders() {
  function base64ToBlob(base64Payload, mimeType = "image/jpeg") {
    const cleanPayload = base64Payload.includes(",")
      ? base64Payload.split(",", 2)[1]
      : base64Payload;
    const byteCharacters = atob(cleanPayload);
    const byteNumbers = new Array(byteCharacters.length);
    for (let index = 0; index < byteCharacters.length; index += 1) {
      byteNumbers[index] = byteCharacters.charCodeAt(index);
    }
    return new Blob([new Uint8Array(byteNumbers)], { type: mimeType });
  }

  function blobToDataUrl(blob) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(reader.error || new Error("Blob read failed."));
      reader.readAsDataURL(blob);
    });
  }

  async function safeJson(response) {
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(payload.error || "Camera request failed.");
    }
    return payload;
  }

  function maybeParseBridgePayload(rawPayload) {
    if (typeof rawPayload !== "string") {
      return rawPayload;
    }

    const trimmedPayload = rawPayload.trim();
    if (!trimmedPayload) {
      return rawPayload;
    }

    if (!trimmedPayload.startsWith("{") && !trimmedPayload.startsWith("[")) {
      return rawPayload;
    }

    try {
      return JSON.parse(trimmedPayload);
    } catch (error) {
      console.warn("Bridge payload JSON parsing failed", error);
      return rawPayload;
    }
  }

  function unwrapBridgeResult(rawPayload, fallbackError) {
    const parsedPayload = maybeParseBridgePayload(rawPayload);
    if (
      parsedPayload &&
      typeof parsedPayload === "object" &&
      !Array.isArray(parsedPayload) &&
      Object.prototype.hasOwnProperty.call(parsedPayload, "ok")
    ) {
      if (!parsedPayload.ok) {
        throw new Error(parsedPayload.error || fallbackError);
      }
      return parsedPayload.data;
    }
    return parsedPayload;
  }

  function sleep(ms) {
    return new Promise((resolve) => {
      window.setTimeout(resolve, ms);
    });
  }

  const desktopNativeProvider = {
    kind: "desktop-native",
    async getStatus() {
      const response = await fetch("/api/camera/status", {
        cache: "no-store",
      });
      return safeJson(response);
    },
    async getDevices() {
      const response = await fetch("/api/camera/devices", {
        cache: "no-store",
      });
      const payload = await safeJson(response);
      return payload.devices || [];
    },
    async selectCamera(cameraIndex) {
      const response = await fetch("/api/camera/select", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ cameraIndex }),
      });
      return safeJson(response);
    },
    attachPreview(element) {
      element.src = `/api/camera/stream?ts=${Date.now()}`;
    },
    detachPreview(element) {
      element.removeAttribute("src");
    },
    suspendPreview(element) {
      this.detachPreview(element);
    },
    resumePreview(element) {
      if (!element) {
        return;
      }
      this.attachPreview(element);
    },
    forcePreviewRefresh(element) {
      if (!element) {
        return;
      }
      this.attachPreview(element);
    },
    async setPreviewFocus(focusRatio) {
      const response = await fetch("/api/camera/preview-focus", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ focusRatio }),
      });
      return safeJson(response);
    },
    async captureStack(options) {
      const response = await fetch("/api/camera/capture-stack", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(options),
      });

      if (!response.ok) {
        const payload = await response.json().catch(() => ({}));
        throw new Error(payload.error || "Native capture failed.");
      }

      return {
        blob: await response.blob(),
        processingMs: response.headers.get("X-Processing-Time-Ms"),
      };
    },
    async captureStackWithProgress(options, onProgress) {
      const totalFrames = Math.max(1, Number(options.captureCount) || 1);
      let currentFrame = 1;
      let simulatedStage = "capturing";
      let stackingPercent = 6;
      onProgress?.({
        stage: simulatedStage,
        currentFrame,
        completedFrames: 0,
        totalFrames,
        captureProgressPercent: totalFrames === 1 ? 100 : Math.max(8, Math.round((1 / totalFrames) * 100)),
        stackingProgressPercent: 0,
      });

      const progressTimer = window.setInterval(() => {
        if (simulatedStage === "stacking") {
          stackingPercent = Math.min(94, stackingPercent + Math.max(2, Math.round(28 / totalFrames)));
          onProgress?.({
            stage: "stacking",
            currentFrame: totalFrames,
            completedFrames: totalFrames,
            totalFrames,
            captureProgressPercent: 100,
            stackingProgressPercent: stackingPercent,
          });
          return;
        }

        if (simulatedStage !== "capturing") {
          return;
        }

        if (currentFrame < totalFrames) {
          currentFrame += 1;
          onProgress?.({
            stage: "capturing",
            currentFrame,
            completedFrames: Math.max(0, currentFrame - 1),
            totalFrames,
            captureProgressPercent: Math.min(100, Math.round((currentFrame / totalFrames) * 100)),
            stackingProgressPercent: 0,
          });
          return;
        }

        simulatedStage = "stacking";
        onProgress?.({
          stage: "stacking",
          currentFrame: totalFrames,
          completedFrames: totalFrames,
          totalFrames,
          captureProgressPercent: 100,
          stackingProgressPercent: stackingPercent,
        });
      }, Math.max(240, Math.min(420, 150 + totalFrames * 10)));

      try {
        const result = await this.captureStack(options);
        onProgress?.({
          stage: "completed",
          currentFrame: totalFrames,
          completedFrames: totalFrames,
          totalFrames,
          processingMs: result.processingMs,
          captureProgressPercent: 100,
          stackingProgressPercent: 100,
        });
        return result;
      } finally {
        window.clearInterval(progressTimer);
      }
    },
    async saveResult(blob, fileName) {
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
        locationZh: "已交給瀏覽器下載。",
        locationEn: "The file was handed off to the browser download flow.",
        fileName,
      };
    },
  };

  const androidBridgeProvider = {
    kind: "android-bridge",
    _previewTimer: null,
    _previewElement: null,
    _previewRefreshInFlight: false,
    _previewSuspended: false,
    _previewPollIntervalMs: 80,
    async _refreshPreviewNow() {
      if (!this.isAvailable() || !this._previewElement || this._previewRefreshInFlight || this._previewSuspended) {
        return;
      }

      this._previewRefreshInFlight = true;
      try {
        const rawFrame = await Promise.resolve(window.FocusStackAndroid.getPreviewFrame());
        const frame = unwrapBridgeResult(rawFrame, "Android preview frame request failed.");
        if (frame && this._previewElement && !this._previewSuspended) {
          this._previewElement.src = frame.startsWith("data:")
            ? frame
            : `data:image/jpeg;base64,${frame}`;
        }
      } catch (error) {
        console.warn("Android preview refresh failed", error);
      } finally {
        this._previewRefreshInFlight = false;
      }
    },
    _scheduleNextPreviewTick() {
      if (!this._previewElement || this._previewSuspended) {
        return;
      }

      this._previewTimer = window.setTimeout(async () => {
        await this._refreshPreviewNow();
        this._scheduleNextPreviewTick();
      }, this._previewPollIntervalMs);
    },
    isAvailable() {
      return typeof window.FocusStackAndroid !== "undefined";
    },
    async getStatus() {
      if (!this.isAvailable()) {
        throw new Error("Android bridge unavailable.");
      }
      const rawStatus = await Promise.resolve(window.FocusStackAndroid.getCameraStatus());
      return unwrapBridgeResult(rawStatus, "Android camera status request failed.");
    },
    async getDevices() {
      if (!this.isAvailable()) {
        throw new Error("Android bridge unavailable.");
      }
      const rawDevices = await Promise.resolve(window.FocusStackAndroid.listCameras());
      return unwrapBridgeResult(rawDevices, "Android camera inventory request failed.");
    },
    async selectCamera(cameraIndex) {
      if (!this.isAvailable()) {
        throw new Error("Android bridge unavailable.");
      }
      const rawStatus = await Promise.resolve(window.FocusStackAndroid.selectCamera(cameraIndex));
      return unwrapBridgeResult(rawStatus, "Android camera switch failed.");
    },
    attachPreview(element) {
      if (!this.isAvailable()) {
        return;
      }
      const targetElement = element || this._previewElement;
      if (!targetElement) {
        return;
      }
      this.detachPreview(targetElement);
      this._previewElement = targetElement;
      if (this._previewSuspended) {
        return;
      }
      this._refreshPreviewNow();
      this._scheduleNextPreviewTick();
    },
    detachPreview(element) {
      if (this._previewTimer) {
        window.clearTimeout(this._previewTimer);
        this._previewTimer = null;
      }
      const targetElement = element || this._previewElement;
      if (targetElement) {
        targetElement.removeAttribute("src");
      }
      this._previewElement = null;
      this._previewRefreshInFlight = false;
    },
    async setPreviewSuspended(suspended) {
      if (!this.isAvailable() || typeof window.FocusStackAndroid.setPreviewSuspended !== "function") {
        return null;
      }
      const rawStatus = await Promise.resolve(window.FocusStackAndroid.setPreviewSuspended(Boolean(suspended)));
      return unwrapBridgeResult(
        rawStatus,
        suspended ? "Android preview suspension failed." : "Android preview resume failed.",
      );
    },
    async suspendPreview(element) {
      this._previewSuspended = true;
      this.detachPreview(element);
      await this.setPreviewSuspended(true);
    },
    async resumePreview(element) {
      this._previewSuspended = false;
      await this.setPreviewSuspended(false);
      if (element) {
        this.attachPreview(element);
      }
    },
    forcePreviewRefresh(element) {
      if (this._previewSuspended) {
        return;
      }
      if (element && element !== this._previewElement) {
        this.attachPreview(element);
        return;
      }
      this._refreshPreviewNow();
    },
    async setPreviewFocus(focusRatio) {
      if (!this.isAvailable()) {
        throw new Error("Android bridge unavailable.");
      }
      const rawStatus = await Promise.resolve(
        window.FocusStackAndroid.previewFocus(JSON.stringify({ focusRatio })),
      );
      return unwrapBridgeResult(rawStatus, "Android preview focus update failed.");
    },
    async startCaptureStackJob(options) {
      if (!this.isAvailable()) {
        throw new Error("Android bridge unavailable.");
      }
      const rawJob = await Promise.resolve(
        window.FocusStackAndroid.startCaptureStackJob(JSON.stringify(options)),
      );
      return unwrapBridgeResult(rawJob, "Android capture job could not be started.");
    },
    async getCaptureJob(jobId) {
      if (!this.isAvailable()) {
        throw new Error("Android bridge unavailable.");
      }
      const rawJob = await Promise.resolve(window.FocusStackAndroid.getCaptureJob(jobId));
      return unwrapBridgeResult(rawJob, "Android capture job status request failed.");
    },
    async getCaptureResult(jobId) {
      if (!this.isAvailable()) {
        throw new Error("Android bridge unavailable.");
      }
      const rawResult = await Promise.resolve(window.FocusStackAndroid.getCaptureResult(jobId));
      return unwrapBridgeResult(rawResult, "Android capture job result request failed.");
    },
    async captureStack(options) {
      if (!this.isAvailable()) {
        throw new Error("Android bridge unavailable.");
      }
      const rawResult = await Promise.resolve(
        window.FocusStackAndroid.captureStack(JSON.stringify(options)),
      );
      const parsedResult = unwrapBridgeResult(rawResult, "Android native capture failed.");
      const imageBase64 =
        typeof parsedResult === "string" ? parsedResult : parsedResult?.imageBase64;

      if (!imageBase64) {
        throw new Error("Android bridge returned no stacked image data.");
      }

      return {
        blob: base64ToBlob(imageBase64, "image/jpeg"),
        processingMs: parsedResult?.processingMs ?? null,
      };
    },
    async captureStackWithProgress(options, onProgress) {
      const job = await this.startCaptureStackJob(options);
      const totalFrames = Number(job.totalFrames || options.captureCount || 1);
      onProgress?.({
        stage: "queued",
        currentFrame: 0,
        completedFrames: 0,
        totalFrames,
        progressPercent: 0,
      });

      while (true) {
        await sleep(140);
        const progress = await this.getCaptureJob(job.jobId);
        onProgress?.(progress);

        if (progress.stage === "completed") {
          const result = await this.getCaptureResult(job.jobId);
          return {
            blob: base64ToBlob(result.imageBase64, "image/jpeg"),
            processingMs: result.processingMs ?? null,
          };
        }

        if (progress.stage === "failed") {
          throw new Error(progress.error || "Android native capture failed.");
        }
      }
    },
    async saveResult(blob, fileName, options = {}) {
      if (!this.isAvailable()) {
        throw new Error("Android bridge unavailable.");
      }
      const captureOutputMode =
        options.captureOutputMode === "stack-and-raw" ? "stack-and-raw" : "stack-only";
      const payload = {
        fileName,
        captureOutputMode,
      };
      if (captureOutputMode !== "stack-and-raw") {
        payload.imageBase64 = await blobToDataUrl(blob);
      }
      const rawResult = await Promise.resolve(
        window.FocusStackAndroid.saveImage(JSON.stringify(payload)),
      );
      return unwrapBridgeResult(rawResult, "Android image save failed.");
    },
    async discardPendingCaptureOutput() {
      if (!this.isAvailable() || typeof window.FocusStackAndroid.discardPendingCaptureOutput !== "function") {
        return { discarded: false };
      }
      const rawResult = await Promise.resolve(window.FocusStackAndroid.discardPendingCaptureOutput());
      return unwrapBridgeResult(rawResult, "Android pending capture discard failed.");
    },
  };

  window.FocusStackProviders = {
    select() {
      return androidBridgeProvider.isAvailable() ? androidBridgeProvider : desktopNativeProvider;
    },
    desktopNativeProvider,
    androidBridgeProvider,
  };
})();

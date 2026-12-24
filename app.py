from __future__ import annotations

import threading
import webbrowser
from pathlib import Path
from time import perf_counter, sleep
from typing import Any, Iterator

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory

from camera_adapters import CameraAdapterError
from camera_service import create_camera_adapter
from focus_stacking import FocusStackingError, StackingConfig, encode_jpeg_image, stack_uploaded_frames


BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
camera_adapter = create_camera_adapter()

app = Flask(__name__, static_folder=str(WEB_DIR), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0


@app.get("/")
def index() -> Response:
    return send_from_directory(WEB_DIR, "index.html")


@app.get("/manifest.webmanifest")
def manifest() -> Response:
    return send_from_directory(
        WEB_DIR,
        "manifest.webmanifest",
        mimetype="application/manifest+json",
    )


@app.get("/service-worker.js")
def service_worker() -> Response:
    response = send_from_directory(
        WEB_DIR,
        "service-worker.js",
        mimetype="application/javascript",
    )
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/api/camera/status")
def camera_status() -> Response:
    status = camera_adapter.get_status(preview_url="/api/camera/stream")
    return jsonify(desktop_camera_status_payload(status))


@app.get("/api/camera/devices")
def camera_devices() -> Response:
    devices = [device.to_dict() for device in camera_adapter.list_devices()]
    return jsonify({"devices": devices})


@app.post("/api/camera/select")
def camera_select() -> tuple[Response, int] | Response:
    payload = request.get_json(silent=True) or {}
    camera_index = payload.get("cameraIndex")
    if camera_index is None:
        return jsonify({"error": "缺少 cameraIndex。 / cameraIndex is required."}), 400

    try:
        status = camera_adapter.select_device(int(camera_index))
    except CameraAdapterError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(desktop_camera_status_payload(status))


@app.get("/api/camera/stream")
def camera_stream() -> Response:
    return Response(
        generate_preview_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/camera/preview-focus")
def preview_focus() -> tuple[Response, int] | Response:
    payload = request.get_json(silent=True) or {}
    focus_ratio = payload.get("focusRatio")
    if focus_ratio is None:
        return jsonify({"error": "缺少 focusRatio。 / focusRatio is required."}), 400

    try:
        status = camera_adapter.set_preview_focus_ratio(float(focus_ratio))
    except (CameraAdapterError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(desktop_camera_status_payload(status))


@app.post("/api/camera/capture-stack")
def native_capture_stack() -> tuple[Response, int] | Response:
    payload = request.get_json(silent=True) or {}
    capture_count = int(payload.get("captureCount", 7))
    start_focus_ratio = float(payload.get("startFocusRatio", 0.0))
    end_focus_ratio = float(payload.get("endFocusRatio", 1.0))
    stacking_mode = str(payload.get("stackingMode", "A"))
    capture_output_mode = str(payload.get("captureOutputMode", "stack-only"))
    enable_stabilization = payload.get("enableStabilization", False) is True
    if capture_count < 1:
        return jsonify({"error": "至少需要一張影像。 / At least one frame is required."}), 400
    if capture_output_mode != "stack-only":
        return jsonify({
            "error": "桌面相機目前只支援儲存合成結果，不能輸出 Raw 連拍。 / Desktop capture currently supports the stacked result only; raw burst output is unavailable."
        }), 400
    if enable_stabilization:
        return jsonify({
            "error": "桌面相機目前沒有可控的防手震拍攝路徑。 / Controllable stabilization is unavailable in the desktop capture path."
        }), 400

    started_at = perf_counter()
    try:
        stacked_bytes = camera_adapter.capture_stack_jpeg(
            capture_count,
            start_focus_ratio=start_focus_ratio,
            end_focus_ratio=end_focus_ratio,
            stacking_mode=stacking_mode,
        )
    except (CameraAdapterError, FocusStackingError) as exc:
        return jsonify({"error": str(exc)}), 400

    response = Response(stacked_bytes, mimetype="image/jpeg")
    response.headers["X-Processing-Time-Ms"] = f"{(perf_counter() - started_at) * 1000:.0f}"
    response.headers["Content-Disposition"] = 'inline; filename="focus-stack-result.jpg"'
    return response


@app.post("/api/stack")
def stack_api() -> tuple[Response, int] | Response:
    frames = request.files.getlist("frames")
    if len(frames) < 1:
        return jsonify({"error": "請至少上傳一張影像。"}), 400

    stacking_mode = request.form.get("stackingMode", "A")
    started_at = perf_counter()
    try:
        stacked_bytes = stack_uploaded_frames(frames, config=StackingConfig(stacking_mode=stacking_mode))
    except FocusStackingError as exc:
        return jsonify({"error": str(exc)}), 400

    response = Response(stacked_bytes, mimetype="image/jpeg")
    response.headers["X-Processing-Time-Ms"] = f"{(perf_counter() - started_at) * 1000:.0f}"
    response.headers["Content-Disposition"] = 'inline; filename="focus-stack-result.jpg"'
    return response


@app.get("/health")
def health() -> Response:
    return jsonify({"status": "ok"})


@app.after_request
def disable_cache_for_shell(response: Response) -> Response:
    if request.path in {"/", "/manifest.webmanifest"}:
        response.headers["Cache-Control"] = "no-store"
    return response


def generate_preview_stream() -> Iterator[bytes]:
    last_preview_sequence: int | None = None
    while True:
        try:
            if hasattr(camera_adapter, "wait_for_preview_jpeg"):
                frame_bytes, last_preview_sequence = camera_adapter.wait_for_preview_jpeg(
                    last_sequence=last_preview_sequence,
                    timeout_seconds=0.25,
                )
            else:
                frame_bytes = camera_adapter.get_preview_jpeg()
        except CameraAdapterError as exc:
            frame_bytes = build_status_frame(str(exc))
            sleep(0.08)
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )


def build_status_frame(message: str) -> bytes:
    canvas = np.full((720, 1280, 3), (16, 42, 67), dtype=np.uint8)
    cv2.putText(
        canvas,
        "Focus Stack Studio",
        (60, 180),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.0,
        (240, 244, 248),
        4,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "USB webcam preview unavailable",
        (60, 300),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (240, 180, 41),
        2,
        cv2.LINE_AA,
    )
    wrapped_lines = wrap_text(message, max_length=58)
    for index, line in enumerate(wrapped_lines[:5]):
        cv2.putText(
            canvas,
            line,
            (60, 380 + index * 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return encode_jpeg_image(canvas, jpeg_quality=88)


def wrap_text(message: str, max_length: int) -> list[str]:
    words = message.split()
    if not words:
        return [message]

    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        if len(candidate) <= max_length:
            current = candidate
            continue
        lines.append(current)
        current = word
    lines.append(current)
    return lines


def desktop_camera_status_payload(status: Any) -> dict[str, object]:
    payload = status.to_dict()
    payload["capabilities"] = {
        "rawBurst": False,
        "stabilization": False,
    }
    return payload


def open_browser(url: str) -> None:
    try:
        webbrowser.open(url, new=2)
    except Exception:
        pass


if __name__ == "__main__":
    local_url = "http://127.0.0.1:8000"
    threading.Timer(0.8, open_browser, args=(local_url,)).start()
    app.run(host="0.0.0.0", port=8000, debug=False)

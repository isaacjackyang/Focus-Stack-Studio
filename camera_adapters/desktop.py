from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, replace

import cv2
import numpy as np

from focus_stacking import StackingConfig, encode_jpeg_image, resize_if_needed, stack_frames

from .base import CameraAdapter, CameraAdapterError, CameraDevice, CameraStatus, FocusCapabilities


WINDOWS_BACKEND = cv2.CAP_DSHOW if os.name == "nt" and hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY
DEFAULT_SETTLE_MS = 180
DEFAULT_CAPTURE_SETTLE_MS = 320
DEFAULT_SETTLE_FRAME_DISCARD_COUNT = 4
DEFAULT_FRAME_WIDTH = 1280
DEFAULT_FRAME_HEIGHT = 960
DEFAULT_MAX_CAMERA_INDEX = 5
DEFAULT_PREVIEW_FPS = 24
DEFAULT_PREVIEW_JPEG_QUALITY = 78
DEFAULT_PREVIEW_MAX_EDGE = 960
DEFAULT_CAPTURE_PIXEL_FORMATS = ("MJPG", "YUY2")


def build_focus_positions(capture_count: int, start_focus: float, end_focus: float) -> list[float]:
    if capture_count < 2:
        raise CameraAdapterError("至少需要兩張影像才能做焦點堆疊 / At least two frames are required for stacking.")
    if start_focus == end_focus:
        raise CameraAdapterError("起始焦點與結束焦點不能相同。 / Start and end focus cannot be identical.")
    return np.linspace(start_focus, end_focus, capture_count, dtype=np.float32).astype(float).tolist()


def map_focus_ratio(focus_min: float, focus_max: float, ratio: float) -> float:
    clipped_ratio = min(1.0, max(0.0, ratio))
    return float(focus_min + (focus_max - focus_min) * clipped_ratio)


def resolve_auto_exposure_candidate_values(enable_auto: bool, current_value: float | None) -> list[float]:
    if enable_auto:
        candidates = [0.75, 1.0, 3.0]
    else:
        candidates = [0.25, 0.0, 1.0]

    if current_value is not None:
        if current_value >= 1.5:
            candidates = ([3.0] if enable_auto else [1.0]) + candidates
        elif 0.0 < current_value < 1.0:
            candidates = ([0.75] if enable_auto else [0.25]) + candidates

    unique_candidates: list[float] = []
    for candidate in candidates:
        if candidate not in unique_candidates:
            unique_candidates.append(candidate)
    return unique_candidates


def _read_float_env(name: str) -> float | None:
    raw_value = os.getenv(name)
    if raw_value in {None, ""}:
        return None
    try:
        return float(raw_value)
    except ValueError:
        return None


def normalize_pixel_format_token(value: str) -> str | None:
    normalized = value.strip().upper()
    if not normalized:
        return None
    aliases = {
        "MJPEG": "MJPG",
        "YUYV": "YUY2",
    }
    normalized = aliases.get(normalized, normalized)
    if len(normalized) != 4:
        return None
    return normalized


def read_capture_pixel_formats(name: str) -> tuple[str, ...]:
    raw_value = os.getenv(name, "")
    if not raw_value.strip():
        return DEFAULT_CAPTURE_PIXEL_FORMATS

    formats: list[str] = []
    for token in raw_value.replace(";", ",").split(","):
        normalized = normalize_pixel_format_token(token)
        if normalized and normalized not in formats:
            formats.append(normalized)
    return tuple(formats) if formats else DEFAULT_CAPTURE_PIXEL_FORMATS


def decode_fourcc_value(value: float | None) -> str | None:
    if value is None or not np.isfinite(value):
        return None
    try:
        integer_value = int(round(float(value)))
    except (TypeError, ValueError, OverflowError):
        return None
    raw_chars = "".join(chr((integer_value >> (8 * shift)) & 0xFF) for shift in range(4))
    if not raw_chars.strip("\x00"):
        return None
    if any(ord(char) < 32 or ord(char) > 126 for char in raw_chars.replace("\x00", "")):
        return None
    return normalize_pixel_format_token(raw_chars.replace("\x00", "")) or raw_chars.replace("\x00", "")


@dataclass(slots=True)
class DesktopCameraConfig:
    camera_index: int = int(os.getenv("FOCUS_STACK_CAMERA_INDEX", "0"))
    max_camera_index: int = int(os.getenv("FOCUS_STACK_MAX_CAMERA_INDEX", str(DEFAULT_MAX_CAMERA_INDEX)))
    preview_width: int = int(os.getenv("FOCUS_STACK_PREVIEW_WIDTH", str(DEFAULT_FRAME_WIDTH)))
    preview_height: int = int(os.getenv("FOCUS_STACK_PREVIEW_HEIGHT", str(DEFAULT_FRAME_HEIGHT)))
    settle_ms: int = int(os.getenv("FOCUS_STACK_SETTLE_MS", str(DEFAULT_SETTLE_MS)))
    capture_settle_ms: int = int(os.getenv("FOCUS_STACK_CAPTURE_SETTLE_MS", str(DEFAULT_CAPTURE_SETTLE_MS)))
    settle_frame_discard_count: int = int(
        os.getenv("FOCUS_STACK_SETTLE_FRAME_DISCARD_COUNT", str(DEFAULT_SETTLE_FRAME_DISCARD_COUNT))
    )
    preview_fps: int = int(os.getenv("FOCUS_STACK_PREVIEW_FPS", str(DEFAULT_PREVIEW_FPS)))
    preview_jpeg_quality: int = int(
        os.getenv("FOCUS_STACK_PREVIEW_JPEG_QUALITY", str(DEFAULT_PREVIEW_JPEG_QUALITY))
    )
    preview_max_edge: int = int(os.getenv("FOCUS_STACK_PREVIEW_MAX_EDGE", str(DEFAULT_PREVIEW_MAX_EDGE)))
    capture_pixel_formats: tuple[str, ...] = read_capture_pixel_formats("FOCUS_STACK_CAMERA_PIXEL_FORMATS")
    focus_min_override: float | None = _read_float_env("FOCUS_STACK_FOCUS_MIN")
    focus_max_override: float | None = _read_float_env("FOCUS_STACK_FOCUS_MAX")


@dataclass(slots=True)
class CameraControlSnapshot:
    autofocus: float | None
    focus: float | None
    auto_exposure: float | None
    exposure: float | None
    auto_white_balance: float | None
    white_balance_temperature: float | None
    gain: float | None
    gamma: float | None
    sharpness: float | None


class DesktopOpenCVCamera(CameraAdapter):
    backend_name = "desktop-opencv"
    platform_target = "desktop"

    def __init__(
        self,
        config: DesktopCameraConfig | None = None,
        stacking_config: StackingConfig | None = None,
    ) -> None:
        self.config = config or DesktopCameraConfig()
        self.stacking_config = stacking_config or StackingConfig()
        self._lock = threading.RLock()
        self._capture: cv2.VideoCapture | None = None
        self._preview_condition = threading.Condition()
        self._preview_stop_event = threading.Event()
        self._preview_thread: threading.Thread | None = None
        self._latest_preview_jpeg: bytes | None = None
        self._preview_sequence = 0
        self._focus_capabilities = FocusCapabilities(
            manual_focus_supported=False,
            autofocus_supported=False,
            current_focus=None,
            focus_min=self.config.focus_min_override,
            focus_max=self.config.focus_max_override,
            sweep_strategy="unsupported",
            message_zh="尚未連線到桌面相機。",
            message_en="Desktop camera has not been connected yet.",
        )
        self._last_error: str | None = None
        self._active_capture_pixel_format: str | None = None

    def get_status(self, preview_url: str | None = None) -> CameraStatus:
        try:
            self._ensure_open()
            ready = True
            message_zh, message_en = self._build_ready_message()
        except CameraAdapterError as exc:
            ready = False
            self._last_error = str(exc)
            message_zh = "無法開啟 USB webcam，請確認相機已連接並未被其他程式占用。"
            message_en = "Unable to open the USB webcam. Check that the camera is connected and not being used by another app."

        if self._last_error:
            message_zh = f"{message_zh} 錯誤：{self._last_error}"
            message_en = f"{message_en} Error: {self._last_error}"

        return CameraStatus(
            backend=self.backend_name,
            platform_target=self.platform_target,
            ready=ready,
            preview_kind="mjpeg",
            preview_url=preview_url if ready else None,
            camera_index=self.config.camera_index,
            message_zh=message_zh,
            message_en=message_en,
            focus=self._focus_capabilities,
        )

    def list_devices(self) -> list[CameraDevice]:
        devices: list[CameraDevice] = []
        with self._lock:
            current_index = self.config.camera_index
            for camera_index in range(self.config.max_camera_index + 1):
                if self._device_available_locked(camera_index):
                    devices.append(
                        CameraDevice(
                            camera_index=camera_index,
                            label_zh=f"鏡頭 {camera_index}",
                            label_en=f"Camera {camera_index}",
                            selected=camera_index == current_index,
                        )
                    )
        return devices

    def select_device(self, camera_index: int) -> CameraStatus:
        with self._lock:
            if camera_index == self.config.camera_index and self._capture is not None:
                return self.get_status(preview_url="/api/camera/stream")

            previous_index = self.config.camera_index
        self.close()

        with self._lock:
            self.config.camera_index = camera_index

        try:
            self._ensure_open()
        except CameraAdapterError:
            self.close()
            with self._lock:
                self.config.camera_index = previous_index
            if previous_index != camera_index:
                try:
                    self._ensure_open()
                except CameraAdapterError:
                    pass
            raise

        return self.get_status(preview_url="/api/camera/stream")

    def get_preview_jpeg(self) -> bytes:
        cached_preview = self._wait_for_cached_preview(timeout_seconds=1.0 / max(1, self.config.preview_fps))
        if cached_preview is not None:
            return cached_preview[0]

        with self._lock:
            self._ensure_open_locked()
            frame = self._read_frame_locked()
        return self._encode_preview_frame(frame)

    def wait_for_preview_jpeg(
        self,
        last_sequence: int | None = None,
        timeout_seconds: float | None = None,
    ) -> tuple[bytes, int]:
        cached_preview = self._wait_for_cached_preview(last_sequence=last_sequence, timeout_seconds=timeout_seconds)
        if cached_preview is not None:
            return cached_preview
        return self.get_preview_jpeg(), self._preview_sequence

    def set_preview_focus_ratio(self, focus_ratio: float) -> CameraStatus:
        with self._lock:
            self._ensure_open_locked()
            if not self._focus_capabilities.manual_focus_supported:
                raise CameraAdapterError(
                    "目前鏡頭不支援手動焦距預覽。 / The current camera does not support manual preview focus."
                )

            focus_min = self._focus_capabilities.focus_min
            focus_max = self._focus_capabilities.focus_max
            if focus_min is None or focus_max is None:
                raise CameraAdapterError(
                    "目前無法判定鏡頭可預覽的焦距範圍。 / The preview focus range is not available for this camera."
                )

            target_focus = map_focus_ratio(focus_min, focus_max, focus_ratio)
            if not self._hold_manual_focus_locked(target_focus):
                raise CameraAdapterError(
                    "無法更新預覽焦點，請確認鏡頭支援手動焦距。 / Unable to update the preview focus. Confirm that the lens supports manual focus."
                )

            time.sleep(min(self.config.settle_ms, 120) / 1000.0)
            reported_focus = self._safe_get_locked(cv2.CAP_PROP_FOCUS)
            self._focus_capabilities.current_focus = (
                reported_focus if reported_focus is not None else target_focus
            )

        return self.get_status(preview_url="/api/camera/stream")

    def capture_stack_jpeg(
        self,
        capture_count: int,
        start_focus_ratio: float = 0.0,
        end_focus_ratio: float = 1.0,
        stacking_mode: str = "A",
    ) -> bytes:
        with self._lock:
            self._ensure_open_locked()
            if not self._focus_capabilities.manual_focus_supported:
                raise CameraAdapterError(
                    "USB webcam 尚未提供 OpenCV 可用的手動焦距控制，無法做原生 focus sweep。 / "
                    "This USB webcam does not expose manual focus control through OpenCV, so a native focus sweep cannot run."
                )

            original_autofocus = self._safe_get_locked(cv2.CAP_PROP_AUTOFOCUS)
            original_focus = self._safe_get_locked(cv2.CAP_PROP_FOCUS)
            control_snapshot = self._snapshot_camera_controls_locked()

            focus_min = self._focus_capabilities.focus_min
            focus_max = self._focus_capabilities.focus_max
            if focus_min is None or focus_max is None:
                raise CameraAdapterError(
                    "目前無法判定鏡頭可掃描的焦距範圍，請用環境變數設定 FOCUS_STACK_FOCUS_MIN 與 FOCUS_STACK_FOCUS_MAX。 / "
                    "The lens focus range could not be determined. Set FOCUS_STACK_FOCUS_MIN and FOCUS_STACK_FOCUS_MAX."
                )

            start_focus = map_focus_ratio(focus_min, focus_max, start_focus_ratio)
            end_focus = map_focus_ratio(focus_min, focus_max, end_focus_ratio)
            frames: list[np.ndarray] = []

            try:
                self._prepare_capture_controls_locked(control_snapshot)

                if capture_count == 1:
                    midpoint_ratio = (start_focus_ratio + end_focus_ratio) / 2.0
                    single_focus = self._focus_capabilities.current_focus
                    if single_focus is None:
                        single_focus = map_focus_ratio(focus_min, focus_max, midpoint_ratio)
                        self._hold_manual_focus_locked(single_focus)
                        self._focus_capabilities.current_focus = single_focus
                    self._lock_capture_isp_controls_locked(control_snapshot)
                    frames.append(self._grab_stable_frame_locked(settle_ms=self.config.capture_settle_ms))
                else:
                    positions = build_focus_positions(capture_count, start_focus, end_focus)
                    for position in positions:
                        self._hold_manual_focus_locked(position)
                        self._focus_capabilities.current_focus = position
                        self._lock_capture_isp_controls_locked(control_snapshot)
                        frame = self._grab_stable_frame_locked(settle_ms=self.config.capture_settle_ms)
                        frames.append(frame)
            finally:
                self._restore_capture_controls_locked(
                    control_snapshot,
                    preferred_focus=original_focus,
                    restore_autofocus=not self._focus_capabilities.manual_focus_supported,
                )
                if original_autofocus is not None and not self._focus_capabilities.manual_focus_supported:
                    self._set_property_locked(cv2.CAP_PROP_AUTOFOCUS, original_autofocus)

        stack_config = replace(self.stacking_config, stacking_mode=stacking_mode)
        if capture_count == 1:
            return encode_jpeg_image(frames[0], jpeg_quality=stack_config.jpeg_quality)

        stacked = stack_frames(frames, config=stack_config)
        return encode_jpeg_image(stacked, jpeg_quality=stack_config.jpeg_quality)

    def close(self) -> None:
        preview_thread: threading.Thread | None = None
        capture: cv2.VideoCapture | None = None

        with self._lock:
            self._preview_stop_event.set()
            preview_thread = self._preview_thread
            self._preview_thread = None
            capture = self._capture
            self._capture = None

        with self._preview_condition:
            self._latest_preview_jpeg = None
            self._preview_sequence = 0
            self._preview_condition.notify_all()
        self._active_capture_pixel_format = None

        if capture is not None:
            capture.release()

        if preview_thread is not None and preview_thread is not threading.current_thread():
            preview_thread.join(timeout=1.0)

    def _ensure_open(self) -> None:
        with self._lock:
            self._ensure_open_locked()

    def _ensure_open_locked(self) -> None:
        if self._capture is not None and self._capture.isOpened():
            return

        capture = self._open_capture_locked(self.config.camera_index)
        if capture is None:
            raise CameraAdapterError("找不到可用的 USB webcam。")

        self._capture = capture
        self._last_error = None
        self._focus_capabilities = self._probe_focus_capabilities_locked()
        self._start_preview_thread_locked()

    def _open_capture_locked(self, camera_index: int) -> cv2.VideoCapture | None:
        capture = cv2.VideoCapture(camera_index, WINDOWS_BACKEND)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.config.preview_width))
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.config.preview_height))
        if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._try_lock_capture_pixel_format_locked(capture)

        if not capture.isOpened():
            capture.release()
            return None
        return capture

    def _device_available_locked(self, camera_index: int) -> bool:
        if (
            self._capture is not None
            and self._capture.isOpened()
            and camera_index == self.config.camera_index
        ):
            return True

        capture = self._open_capture_locked(camera_index)
        if capture is None:
            return False

        ok, frame = capture.read()
        capture.release()
        return bool(ok and frame is not None)

    def _probe_focus_capabilities_locked(self) -> FocusCapabilities:
        current_focus = self._safe_get_locked(cv2.CAP_PROP_FOCUS)
        autofocus_value = self._safe_get_locked(cv2.CAP_PROP_AUTOFOCUS)

        manual_focus_supported = False
        autofocus_supported = False

        manual_probe_value = current_focus
        if manual_probe_value is None:
            if self.config.focus_min_override is not None:
                manual_probe_value = self.config.focus_min_override
            elif self.config.focus_max_override is not None:
                manual_probe_value = self.config.focus_max_override

        if manual_probe_value is not None:
            manual_focus_supported = self._set_property_locked(cv2.CAP_PROP_FOCUS, manual_probe_value)

        if autofocus_value is not None:
            autofocus_supported = self._set_property_locked(cv2.CAP_PROP_AUTOFOCUS, autofocus_value)

        focus_min = self.config.focus_min_override if self.config.focus_min_override is not None else 0.0
        focus_max = self._guess_focus_max(current_focus)
        if self.config.focus_max_override is not None:
            focus_max = self.config.focus_max_override

        if manual_focus_supported:
            held_focus = current_focus if current_focus is not None else manual_probe_value
            self._hold_manual_focus_locked(held_focus)
            stabilized_focus = self._safe_get_locked(cv2.CAP_PROP_FOCUS)
            return FocusCapabilities(
                manual_focus_supported=True,
                autofocus_supported=autofocus_supported,
                current_focus=stabilized_focus if stabilized_focus is not None else held_focus,
                focus_min=focus_min,
                focus_max=focus_max,
                sweep_strategy="manual",
                message_zh="桌面原生相機已就緒，可直接由 Python 控制 USB webcam 焦距。",
                message_en="Desktop native camera is ready and Python can drive USB webcam focus directly.",
            )

        if autofocus_supported:
            return FocusCapabilities(
                manual_focus_supported=False,
                autofocus_supported=True,
                current_focus=current_focus,
                focus_min=None,
                focus_max=None,
                sweep_strategy="autofocus-only",
                message_zh="目前只能讀取到自動對焦狀態，無法可靠地做手動焦距掃描。",
                message_en="Only autofocus status is exposed right now, so reliable manual focus sweeping is unavailable.",
            )

        return FocusCapabilities(
            manual_focus_supported=False,
            autofocus_supported=False,
            current_focus=current_focus,
            focus_min=None,
            focus_max=None,
            sweep_strategy="unsupported",
            message_zh="這顆 USB webcam 沒有透過 OpenCV 暴露手動焦距控制。",
            message_en="This USB webcam does not expose manual focus control through OpenCV.",
        )

    def _guess_focus_max(self, current_focus: float | None) -> float:
        if self.config.focus_max_override is not None:
            return self.config.focus_max_override
        if current_focus is not None and 0.0 <= current_focus <= 2.0:
            return 1.0
        return 255.0

    def _build_ready_message(self) -> tuple[str, str]:
        if self._focus_capabilities.manual_focus_supported:
            return (
                "USB webcam 已連線，將使用 Python 原生焦距掃描拍攝。",
                "USB webcam connected. Python native focus sweeping is ready.",
            )
        if self._focus_capabilities.autofocus_supported:
            return (
                "USB webcam 已連線，但只偵測到自動對焦，原生焦距掃描可能無法運作。",
                "USB webcam connected, but only autofocus was detected so native focus sweeping may not work.",
            )
        return (
            "USB webcam 已連線，但目前無法從 OpenCV 取得手動焦距控制。",
            "USB webcam connected, but OpenCV did not expose manual focus control.",
        )

    def _grab_stable_frame_locked(self, settle_ms: int | None = None) -> np.ndarray:
        discard_frames = max(1, int(self.config.settle_frame_discard_count))
        latest_frame: np.ndarray | None = None
        for _ in range(discard_frames):
            latest_frame = self._read_frame_locked()
            time.sleep(0.012)

        deadline = time.perf_counter() + (max(0, settle_ms or self.config.settle_ms) / 1000.0)
        latest_frame: np.ndarray | None = None
        while time.perf_counter() < deadline:
            latest_frame = self._read_frame_locked()
            time.sleep(0.02)
        return latest_frame if latest_frame is not None else self._read_frame_locked()

    def _read_frame_locked(self) -> np.ndarray:
        if self._capture is None:
            raise CameraAdapterError("桌面相機尚未初始化。")
        ok, frame = self._capture.read()
        if not ok or frame is None:
            raise CameraAdapterError("無法從 USB webcam 讀取畫面。")
        return frame

    def _start_preview_thread_locked(self) -> None:
        if self._preview_thread is not None and self._preview_thread.is_alive():
            return

        self._preview_stop_event.clear()
        preview_thread = threading.Thread(
            target=self._preview_loop,
            name="focus-stack-preview",
            daemon=True,
        )
        self._preview_thread = preview_thread
        preview_thread.start()

    def _preview_loop(self) -> None:
        frame_interval = 1.0 / max(1, self.config.preview_fps)

        while not self._preview_stop_event.is_set():
            loop_started_at = time.perf_counter()
            try:
                with self._lock:
                    if self._capture is None or not self._capture.isOpened():
                        break
                    frame = self._read_frame_locked()
            except CameraAdapterError as exc:
                self._last_error = str(exc)
                time.sleep(0.08)
                continue

            preview_jpeg = self._encode_preview_frame(frame)
            with self._preview_condition:
                self._latest_preview_jpeg = preview_jpeg
                self._preview_sequence += 1
                self._preview_condition.notify_all()

            remaining_time = frame_interval - (time.perf_counter() - loop_started_at)
            if remaining_time > 0:
                self._preview_stop_event.wait(remaining_time)

    def _wait_for_cached_preview(
        self,
        last_sequence: int | None = None,
        timeout_seconds: float | None = None,
    ) -> tuple[bytes, int] | None:
        timeout = max(0.02, timeout_seconds or 0.12)
        deadline = time.perf_counter() + timeout

        with self._preview_condition:
            while True:
                if self._latest_preview_jpeg is not None:
                    if last_sequence is None or self._preview_sequence > last_sequence:
                        return self._latest_preview_jpeg, self._preview_sequence

                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    return None
                self._preview_condition.wait(remaining)

    def _encode_preview_frame(self, frame: np.ndarray) -> bytes:
        preview_frame = resize_if_needed(frame, self.config.preview_max_edge)
        return encode_jpeg_image(
            preview_frame,
            jpeg_quality=max(40, min(95, self.config.preview_jpeg_quality)),
        )

    def _safe_get_locked(self, prop_id: int) -> float | None:
        if self._capture is None:
            return None
        value = self._capture.get(prop_id)
        if not np.isfinite(value) or value < 0:
            return None
        return float(value)

    def _set_property_locked(self, prop_id: int, value: float) -> bool:
        if self._capture is None:
            return False
        try:
            success = self._capture.set(prop_id, float(value))
        except Exception:
            return False
        return bool(success)

    def _hold_manual_focus_locked(self, focus_value: float | None) -> bool:
        if self._capture is None:
            return False
        if self._safe_get_locked(cv2.CAP_PROP_AUTOFOCUS) is not None:
            self._set_property_locked(cv2.CAP_PROP_AUTOFOCUS, 0.0)
        if focus_value is None:
            return True
        success = self._set_property_locked(cv2.CAP_PROP_FOCUS, focus_value)
        if success:
            self._focus_capabilities.current_focus = focus_value
        return success

    def _snapshot_camera_controls_locked(self) -> CameraControlSnapshot:
        return CameraControlSnapshot(
            autofocus=self._safe_get_locked(cv2.CAP_PROP_AUTOFOCUS),
            focus=self._safe_get_locked(cv2.CAP_PROP_FOCUS),
            auto_exposure=self._safe_get_optional_property_locked("CAP_PROP_AUTO_EXPOSURE"),
            exposure=self._safe_get_optional_property_locked("CAP_PROP_EXPOSURE"),
            auto_white_balance=self._safe_get_optional_property_locked("CAP_PROP_AUTO_WB"),
            white_balance_temperature=self._safe_get_optional_property_locked("CAP_PROP_WB_TEMPERATURE"),
            gain=self._safe_get_optional_property_locked("CAP_PROP_GAIN"),
            gamma=self._safe_get_optional_property_locked("CAP_PROP_GAMMA"),
            sharpness=self._safe_get_optional_property_locked("CAP_PROP_SHARPNESS"),
        )

    def _prepare_capture_controls_locked(self, snapshot: CameraControlSnapshot) -> None:
        self._hold_manual_focus_locked(snapshot.focus)
        self._lock_capture_isp_controls_locked(snapshot)

    def _restore_capture_controls_locked(
        self,
        snapshot: CameraControlSnapshot,
        preferred_focus: float | None,
        restore_autofocus: bool,
    ) -> None:
        self._restore_optional_control_value_locked("CAP_PROP_EXPOSURE", snapshot.exposure)
        self._restore_optional_control_value_locked("CAP_PROP_GAIN", snapshot.gain)
        self._restore_optional_control_value_locked("CAP_PROP_GAMMA", snapshot.gamma)
        self._restore_optional_control_value_locked("CAP_PROP_SHARPNESS", snapshot.sharpness)
        self._restore_optional_control_value_locked(
            "CAP_PROP_WB_TEMPERATURE",
            snapshot.white_balance_temperature,
        )
        if snapshot.auto_white_balance is not None:
            self._set_optional_property_locked("CAP_PROP_AUTO_WB", snapshot.auto_white_balance)
        if snapshot.auto_exposure is not None:
            self._set_auto_exposure_enabled_locked(snapshot.auto_exposure >= 0.5, current_value=snapshot.auto_exposure)

        if preferred_focus is not None:
            self._hold_manual_focus_locked(preferred_focus)
        elif snapshot.focus is not None:
            self._hold_manual_focus_locked(snapshot.focus)

        if restore_autofocus and snapshot.autofocus is not None:
            self._set_property_locked(cv2.CAP_PROP_AUTOFOCUS, snapshot.autofocus)
        else:
            self._set_property_locked(cv2.CAP_PROP_AUTOFOCUS, 0.0)

    def _lock_capture_isp_controls_locked(self, snapshot: CameraControlSnapshot) -> None:
        self._set_auto_exposure_enabled_locked(False, current_value=snapshot.auto_exposure)
        self._set_optional_property_locked("CAP_PROP_AUTO_WB", 0.0)
        self._restore_optional_control_value_locked("CAP_PROP_EXPOSURE", snapshot.exposure)
        self._restore_optional_control_value_locked("CAP_PROP_GAIN", snapshot.gain)
        self._restore_optional_control_value_locked("CAP_PROP_GAMMA", snapshot.gamma)
        self._restore_optional_control_value_locked("CAP_PROP_SHARPNESS", snapshot.sharpness)
        self._restore_optional_control_value_locked(
            "CAP_PROP_WB_TEMPERATURE",
            snapshot.white_balance_temperature,
        )

    def _try_lock_capture_pixel_format_locked(self, capture: cv2.VideoCapture) -> None:
        fourcc_prop_id = getattr(cv2, "CAP_PROP_FOURCC", None)
        if fourcc_prop_id is None:
            self._active_capture_pixel_format = None
            return

        current_fourcc = decode_fourcc_value(capture.get(fourcc_prop_id))
        for pixel_format in self.config.capture_pixel_formats:
            try:
                requested_fourcc = cv2.VideoWriter_fourcc(*pixel_format)
            except Exception:
                continue
            try:
                set_success = bool(capture.set(fourcc_prop_id, float(requested_fourcc)))
            except Exception:
                continue
            applied_fourcc = decode_fourcc_value(capture.get(fourcc_prop_id))
            if applied_fourcc == pixel_format:
                self._active_capture_pixel_format = applied_fourcc
                return
            if applied_fourcc is None and (set_success or current_fourcc == pixel_format):
                self._active_capture_pixel_format = pixel_format
                return

        self._active_capture_pixel_format = decode_fourcc_value(capture.get(fourcc_prop_id)) or current_fourcc

    def _safe_get_optional_property_locked(self, property_name: str) -> float | None:
        prop_id = getattr(cv2, property_name, None)
        if prop_id is None:
            return None
        return self._safe_get_locked(prop_id)

    def _set_optional_property_locked(self, property_name: str, value: float) -> bool:
        prop_id = getattr(cv2, property_name, None)
        if prop_id is None:
            return False
        return self._set_property_locked(prop_id, value)

    def _restore_optional_control_value_locked(self, property_name: str, value: float | None) -> None:
        if value is None:
            return
        self._set_optional_property_locked(property_name, value)

    def _set_auto_exposure_enabled_locked(self, enable_auto: bool, current_value: float | None) -> bool:
        prop_id = getattr(cv2, "CAP_PROP_AUTO_EXPOSURE", None)
        if prop_id is None:
            return False
        for candidate_value in resolve_auto_exposure_candidate_values(enable_auto, current_value):
            if self._set_property_locked(prop_id, candidate_value):
                return True
        return False

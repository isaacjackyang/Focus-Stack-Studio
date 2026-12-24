from __future__ import annotations

from .base import CameraAdapter, CameraAdapterError, CameraDevice, CameraStatus, FocusCapabilities


class AndroidBridgeCamera(CameraAdapter):
    backend_name = "android-bridge"
    platform_target = "android"

    def list_devices(self) -> list[CameraDevice]:
        return []

    def select_device(self, camera_index: int) -> CameraStatus:
        raise CameraAdapterError("Android bridge 尚未實作鏡頭切換。")

    def get_status(self, preview_url: str | None = None) -> CameraStatus:
        return CameraStatus(
            backend=self.backend_name,
            platform_target=self.platform_target,
            ready=False,
            preview_kind="bridge",
            preview_url=None,
            camera_index=None,
            message_zh="Android 版目前是架構骨架，之後會由 WebView/原生 bridge 接手相機與焦距控制。",
            message_en="The Android target is currently a scaffold. Camera and focus control will be provided later through a WebView/native bridge.",
            focus=FocusCapabilities(
                manual_focus_supported=False,
                autofocus_supported=False,
                current_focus=None,
                focus_min=None,
                focus_max=None,
                sweep_strategy="bridge-pending",
                message_zh="等待 Android 原生 bridge 實作。",
                message_en="Waiting for the Android native bridge implementation.",
            ),
        )

    def get_preview_jpeg(self) -> bytes:
        raise CameraAdapterError("Android bridge 尚未實作預覽。")

    def set_preview_focus_ratio(self, focus_ratio: float) -> CameraStatus:
        raise CameraAdapterError("Android bridge 尚未實作即時預覽對焦。")

    def capture_stack_jpeg(
        self,
        capture_count: int,
        start_focus_ratio: float = 0.0,
        end_focus_ratio: float = 1.0,
        stacking_mode: str = "A",
    ) -> bytes:
        raise CameraAdapterError("Android bridge 尚未實作原生拍攝。")

    def close(self) -> None:
        return

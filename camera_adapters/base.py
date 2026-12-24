from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


class CameraAdapterError(Exception):
    """Raised when the active camera backend cannot complete an operation."""


@dataclass(slots=True)
class CameraDevice:
    camera_index: int
    label_zh: str
    label_en: str
    selected: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "cameraIndex": self.camera_index,
            "labelZh": self.label_zh,
            "labelEn": self.label_en,
            "selected": self.selected,
        }


@dataclass(slots=True)
class FocusCapabilities:
    manual_focus_supported: bool
    autofocus_supported: bool
    current_focus: float | None
    focus_min: float | None
    focus_max: float | None
    sweep_strategy: str
    message_zh: str
    message_en: str

    def to_dict(self) -> dict[str, object]:
        return {
            "manualFocusSupported": self.manual_focus_supported,
            "autofocusSupported": self.autofocus_supported,
            "currentFocus": self.current_focus,
            "focusMin": self.focus_min,
            "focusMax": self.focus_max,
            "sweepStrategy": self.sweep_strategy,
            "messageZh": self.message_zh,
            "messageEn": self.message_en,
        }


@dataclass(slots=True)
class CameraStatus:
    backend: str
    platform_target: str
    ready: bool
    preview_kind: str
    preview_url: str | None
    camera_index: int | None
    message_zh: str
    message_en: str
    focus: FocusCapabilities

    def to_dict(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "platformTarget": self.platform_target,
            "ready": self.ready,
            "previewKind": self.preview_kind,
            "previewUrl": self.preview_url,
            "cameraIndex": self.camera_index,
            "messageZh": self.message_zh,
            "messageEn": self.message_en,
            "focus": self.focus.to_dict(),
        }


class CameraAdapter(ABC):
    backend_name = "unknown"
    platform_target = "unknown"

    @abstractmethod
    def get_status(self, preview_url: str | None = None) -> CameraStatus:
        raise NotImplementedError

    @abstractmethod
    def list_devices(self) -> list[CameraDevice]:
        raise NotImplementedError

    @abstractmethod
    def select_device(self, camera_index: int) -> CameraStatus:
        raise NotImplementedError

    @abstractmethod
    def get_preview_jpeg(self) -> bytes:
        raise NotImplementedError

    @abstractmethod
    def set_preview_focus_ratio(self, focus_ratio: float) -> CameraStatus:
        raise NotImplementedError

    @abstractmethod
    def capture_stack_jpeg(
        self,
        capture_count: int,
        start_focus_ratio: float = 0.0,
        end_focus_ratio: float = 1.0,
        stacking_mode: str = "A",
    ) -> bytes:
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        raise NotImplementedError

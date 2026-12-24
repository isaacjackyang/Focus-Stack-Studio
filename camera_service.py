from __future__ import annotations

import os

from camera_adapters import AndroidBridgeCamera, CameraAdapter, DesktopOpenCVCamera


def create_camera_adapter() -> CameraAdapter:
    target = os.getenv("FOCUS_STACK_TARGET", "desktop").strip().lower()
    if target == "android":
        return AndroidBridgeCamera()
    return DesktopOpenCVCamera()

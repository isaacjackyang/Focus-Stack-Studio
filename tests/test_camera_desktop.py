from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import cv2

from camera_adapters.desktop import (
    build_focus_positions,
    decode_fourcc_value,
    map_focus_ratio,
    normalize_pixel_format_token,
    read_capture_pixel_formats,
    resolve_auto_exposure_candidate_values,
)


class DesktopCameraPlanningTests(unittest.TestCase):
    def test_focus_positions_follow_requested_start_and_end(self) -> None:
        positions = build_focus_positions(5, 10.0, 0.0)
        self.assertEqual(len(positions), 5)
        self.assertAlmostEqual(positions[0], 10.0)
        self.assertAlmostEqual(positions[-1], 0.0)
        self.assertGreater(positions[1], positions[2])

    def test_invalid_focus_range_raises(self) -> None:
        with self.assertRaises(Exception):
            build_focus_positions(5, 2.0, 2.0)

    def test_focus_ratio_maps_linearly_between_min_and_max(self) -> None:
        self.assertAlmostEqual(map_focus_ratio(0.0, 100.0, 0.0), 0.0)
        self.assertAlmostEqual(map_focus_ratio(0.0, 100.0, 0.5), 50.0)
        self.assertAlmostEqual(map_focus_ratio(0.0, 100.0, 1.0), 100.0)

    def test_manual_auto_exposure_candidates_include_common_manual_values(self) -> None:
        candidates = resolve_auto_exposure_candidate_values(enable_auto=False, current_value=0.75)
        self.assertIn(0.25, candidates)
        self.assertIn(0.0, candidates)

    def test_auto_auto_exposure_candidates_include_common_auto_values(self) -> None:
        candidates = resolve_auto_exposure_candidate_values(enable_auto=True, current_value=0.25)
        self.assertIn(0.75, candidates)
        self.assertIn(1.0, candidates)

    def test_pixel_format_aliases_normalize_to_stable_fourcc(self) -> None:
        self.assertEqual(normalize_pixel_format_token("mjpeg"), "MJPG")
        self.assertEqual(normalize_pixel_format_token("yuyv"), "YUY2")
        self.assertIsNone(normalize_pixel_format_token("abc"))

    def test_capture_pixel_formats_read_and_deduplicate(self) -> None:
        with patch.dict(os.environ, {"FOCUS_STACK_CAMERA_PIXEL_FORMATS": "mjpeg, yuy2, yuyv"}, clear=False):
            self.assertEqual(read_capture_pixel_formats("FOCUS_STACK_CAMERA_PIXEL_FORMATS"), ("MJPG", "YUY2"))

    def test_fourcc_value_decodes_back_to_pixel_format(self) -> None:
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        self.assertEqual(decode_fourcc_value(float(fourcc)), "MJPG")


if __name__ == "__main__":
    unittest.main()

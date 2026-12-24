from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

import focus_stacking as stacking


def metadata_for_lens(
    *,
    physical_id: str,
    focal_length_mm: float,
    focus_diopters: float,
    timestamp_ns: int,
    image_shape: tuple[int, int] = (120, 180),
) -> stacking.FrameCaptureMetadata:
    height, width = image_shape
    return stacking.FrameCaptureMetadata(
        logical_camera_id="0",
        physical_camera_id=physical_id,
        requested_focus_diopters=focus_diopters,
        actual_focus_diopters=focus_diopters,
        focal_length_mm=focal_length_mm,
        zoom_ratio=1.0,
        crop_region=(0, 0, width, height),
        intrinsic_calibration=(150.0, 150.0, width / 2.0, height / 2.0, 0.0),
        distortion=(0.0, 0.0, 0.0, 0.0, 0.0),
        pose_rotation=(0.0, 0.0, 0.0, 1.0),
        pose_translation=(0.0, 0.0, 0.0),
        active_array=(0, 0, width, height),
        pre_correction_active_array=(0, 0, width, height),
        distortion_correction_mode=0,
        focus_distance_calibration=2,
        lens_state=0,
        exposure_time_ns=8_000_000,
        sensitivity_iso=100,
        ae_locked=True,
        ae_state=3,
        awb_mode=1,
        awb_locked=True,
        awb_state=3,
        awb_gains=(2.0, 1.0, 1.0, 1.8),
        sensor_timestamp_ns=timestamp_ns,
    )


class LensAwarePipelineTests(unittest.TestCase):
    def test_locked_lens_matrix_accepts_each_lens_role(self) -> None:
        lens_matrix = {
            "ultrawide-0.5x": ("uw", 2.0, 1.4),
            "main-1x": ("wide", 4.0, 2.2),
            "tele-3x": ("tele", 12.0, 2.8),
            "macro": ("macro", 3.2, 8.0),
        }
        for physical_id, focal_length, near_focus in lens_matrix.values():
            frames = [
                metadata_for_lens(
                    physical_id=physical_id,
                    focal_length_mm=focal_length,
                    focus_diopters=near_focus + index * 0.2,
                    timestamp_ns=1_000_000 + index * 33_000_000,
                )
                for index in range(3)
            ]
            stacking.validate_locked_lens_metadata(frames, strict=True)

    def test_switch_or_nonstationary_frame_aborts_sweep(self) -> None:
        frames = [
            metadata_for_lens(
                physical_id="wide",
                focal_length_mm=4.0,
                focus_diopters=float(index),
                timestamp_ns=1_000_000 + index * 33_000_000,
            )
            for index in range(3)
        ]
        frames[1].physical_camera_id = "tele"
        with self.assertRaisesRegex(stacking.FocusStackingError, "鏡頭切換"):
            stacking.validate_locked_lens_metadata(frames, strict=True)

        frames[1].physical_camera_id = "wide"
        frames[2].lens_state = 1
        with self.assertRaisesRegex(stacking.FocusStackingError, "stationary"):
            stacking.validate_locked_lens_metadata(frames, strict=True)

        frames[2].lens_state = 0
        frames[0].ae_locked = False
        with self.assertRaisesRegex(stacking.FocusStackingError, "AE"):
            stacking.validate_locked_lens_metadata(frames, strict=True)

    def test_different_aspect_ratio_is_rejected_in_v3_sweep(self) -> None:
        frames = [
            np.zeros((120, 180, 3), dtype=np.uint8),
            np.zeros((120, 160, 3), dtype=np.uint8),
        ]
        with self.assertRaisesRegex(stacking.FocusStackingError, "長寬比"):
            stacking._validate_v3_frame_shapes(frames)

    def test_undistortion_generates_invalid_boundary_mask(self) -> None:
        frame = np.full((120, 180, 3), 180, dtype=np.uint8)
        source = metadata_for_lens(
            physical_id="uw",
            focal_length_mm=2.0,
            focus_diopters=1.0,
            timestamp_ns=1_000_000,
        )
        source.distortion = (0.34, 0.12, 0.0, 0.0, 0.0)
        normalized, validity = stacking.normalize_lens_geometry(
            frame,
            source,
            stacking.LensNormalizationContext(source, strict=True),
        )
        self.assertEqual(normalized.shape, frame.shape)
        self.assertEqual(validity.shape, frame.shape[:2])
        self.assertLess(float(np.min(validity)), 0.2)
        self.assertGreater(float(np.mean(validity)), 0.55)

    def test_focal_ratio_seed_and_feature_ransac_cover_large_scale(self) -> None:
        reference_metadata = metadata_for_lens(
            physical_id="wide",
            focal_length_mm=4.0,
            focus_diopters=1.0,
            timestamp_ns=1_000_000,
        )
        frame_metadata = metadata_for_lens(
            physical_id="tele",
            focal_length_mm=12.0,
            focus_diopters=1.0,
            timestamp_ns=2_000_000,
        )
        focal_seed = stacking.build_focal_length_initial_warp(
            reference_metadata,
            frame_metadata,
            (120, 180),
        )
        self.assertIsNotNone(focal_seed)
        self.assertAlmostEqual(stacking.estimate_uniform_scale_from_warp(focal_seed), 3.0, places=4)

        reference = np.zeros((180, 240), dtype=np.float32)
        rng = np.random.default_rng(7)
        for _ in range(70):
            x = int(rng.integers(12, 228))
            y = int(rng.integers(12, 168))
            cv2.circle(reference, (x, y), 2, float(rng.uniform(0.45, 1.0)), -1)
        warp = stacking.build_center_scale_warp(1.28, reference.shape)
        warp[:, 2] += np.asarray([5.0, -4.0], dtype=np.float32)
        frame = cv2.warpAffine(
            reference,
            warp,
            (reference.shape[1], reference.shape[0]),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
        )
        estimate = stacking.estimate_feature_ransac_warp(reference, frame, None, "AFFINE")
        self.assertIsNotNone(estimate)
        self.assertLess(abs(stacking.estimate_uniform_scale_from_warp(estimate[1]) - (1.0 / 1.28)), 0.08)

    def test_radial_flow_model_is_recovered_and_validity_excludes_border(self) -> None:
        coefficients = np.asarray([0.018, -0.006], dtype=np.float32)
        flow = stacking.build_focus_radial_flow((140, 200), coefficients)
        support = np.ones((140, 200), dtype=np.float32)
        estimated, _ = stacking.estimate_focus_radial_model(flow, support)
        self.assertIsNotNone(estimated)
        np.testing.assert_allclose(estimated, coefficients, atol=8e-4)

        validity = np.ones((140, 200), dtype=np.float32)
        transformed = stacking.apply_local_alignment_to_validity(
            validity,
            None,
            None,
            radial_coefficients=np.asarray([0.05, 0.0], dtype=np.float32),
        )
        crop = stacking.largest_valid_rectangle(
            stacking.build_common_validity_mask(transformed[None, ...])
        )
        self.assertIsNotNone(crop)
        self.assertLess(crop[2] - crop[0], validity.shape[1])

    def test_manifest_v3_streaming_uses_common_valid_view(self) -> None:
        base = np.full((120, 180, 3), (90, 104, 116), dtype=np.uint8)
        cv2.putText(base, "V3", (44, 76), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
        frames = [base, cv2.GaussianBlur(base, (0, 0), 1.0)]
        metadata = [
            metadata_for_lens(
                physical_id="uw",
                focal_length_mm=2.0,
                focus_diopters=1.0 + index,
                timestamp_ns=1_000_000 + index * 33_000_000,
            )
            for index in range(2)
        ]
        for item in metadata:
            item.distortion = (0.22, 0.06, 0.0, 0.0, 0.0)

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            paths: list[Path] = []
            for index, frame in enumerate(frames):
                path = root / f"frame-{index}.jpg"
                cv2.imwrite(str(path), frame)
                paths.append(path)
            output = root / "stack.jpg"
            result = stacking.stack_frame_files_to_jpeg(
                paths,
                paths,
                output,
                config=stacking.StackingConfig(
                    max_output_edge=180,
                    max_alignment_edge=180,
                    require_locked_lens_metadata=True,
                    enable_psf_deconvolution=False,
                ),
                frame_metadata=metadata,
            )
            rendered = cv2.imread(str(output), cv2.IMREAD_COLOR)
            self.assertIsNotNone(rendered)
            self.assertEqual(rendered.shape[1], result["width"])
            self.assertEqual(rendered.shape[0], result["height"])
            self.assertLess(rendered.shape[1], base.shape[1])
            self.assertLess(rendered.shape[0], base.shape[0])
            self.assertGreater(int(np.min(rendered[[0, -1], :, :])), 0)


if __name__ == "__main__":
    unittest.main()

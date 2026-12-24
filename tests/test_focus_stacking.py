from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import focus_stacking as focus_stacking_module
from focus_stacking import (
    AdaptiveStackingTuning,
    StackingConfig,
    align_to_reference,
    build_blend_weights,
    build_selection_score_maps,
    build_mode_b_selection_masks,
    compensate_local_alignment,
    focus_measure,
    resolve_adaptive_tuning,
    select_reference_frame,
    stack_frames,
)


class FocusStackingTests(unittest.TestCase):
    @staticmethod
    def _zoom_center(image: np.ndarray, zoom: float, shift_x: int = 0, shift_y: int = 0) -> np.ndarray:
        height, width = image.shape[:2]
        crop_width = max(24, min(width, int(round(width / zoom))))
        crop_height = max(24, min(height, int(round(height / zoom))))
        center_x = width // 2 + shift_x
        center_y = height // 2 + shift_y
        left = int(np.clip(center_x - crop_width // 2, 0, width - crop_width))
        top = int(np.clip(center_y - crop_height // 2, 0, height - crop_height))
        crop = image[top : top + crop_height, left : left + crop_width]
        return cv2.resize(crop, (width, height), interpolation=cv2.INTER_LINEAR)

    def test_single_frame_returns_resized_output(self) -> None:
        frame = np.full((90, 120, 3), 127, dtype=np.uint8)
        stacked = stack_frames([frame])

        self.assertEqual(stacked.shape, frame.shape)
        self.assertTrue(np.array_equal(stacked, frame))

    def test_multi_frame_output_restores_original_resolution(self) -> None:
        base = np.full((620, 940, 3), (108, 114, 122), dtype=np.uint8)
        cv2.putText(base, "FULL", (120, 300), cv2.FONT_HERSHEY_SIMPLEX, 3.6, (255, 255, 255), 6)
        cv2.circle(base, (700, 360), 80, (0, 200, 255), -1)

        blurred = cv2.GaussianBlur(base, (0, 0), 6.0)
        frame_a = blurred.copy()
        frame_b = blurred.copy()
        frame_a[:, :470] = base[:, :470]
        frame_b[:, 470:] = base[:, 470:]

        stacked = stack_frames([frame_a, frame_b], config=StackingConfig(max_output_edge=320))

        self.assertEqual(stacked.shape, base.shape)

    def test_streaming_file_stack_preserves_original_resolution_and_progress(self) -> None:
        base = np.full((240, 360, 3), (96, 108, 118), dtype=np.uint8)
        cv2.putText(base, "MOBILE", (24, 112), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (255, 255, 255), 3)
        cv2.circle(base, (286, 154), 38, (0, 205, 255), -1)
        cv2.rectangle(base, (238, 38), (334, 92), (120, 255, 150), -1)
        blurred = cv2.GaussianBlur(base, (0, 0), 5.2)
        frame_left = blurred.copy()
        frame_right = blurred.copy()
        frame_left[:, :190] = base[:, :190]
        frame_right[:, 170:] = base[:, 170:]

        with tempfile.TemporaryDirectory() as temp_directory:
            root = Path(temp_directory)
            full_paths: list[Path] = []
            working_paths: list[Path] = []
            for frame_index, frame in enumerate([frame_left, frame_right]):
                full_path = root / f"full-{frame_index}.jpg"
                working_path = root / f"working-{frame_index}.jpg"
                cv2.imwrite(str(full_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 98])
                cv2.imwrite(
                    str(working_path),
                    cv2.resize(frame, (180, 120), interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 96],
                )
                full_paths.append(full_path)
                working_paths.append(working_path)

            output_path = root / "streamed.jpg"
            progress: list[int] = []
            result = focus_stacking_module.stack_frame_files_to_jpeg(
                working_paths,
                full_paths,
                output_path,
                config=StackingConfig(max_output_edge=180, max_alignment_edge=180, jpeg_quality=96),
                progress_callback=lambda percent, _message: progress.append(percent),
            )
            streamed = cv2.imread(str(output_path), cv2.IMREAD_COLOR)

            self.assertIsNotNone(streamed)
            self.assertEqual(streamed.shape, base.shape)
            self.assertEqual(result["width"], base.shape[1])
            self.assertEqual(result["height"], base.shape[0])
            self.assertEqual(progress[-1], 100)
            self.assertGreater(len(set(progress)), 8)
            self.assertFalse(list(root.glob("*.f16")))
            self.assertFalse(list(root.glob("*.u8")))

            output_focus = focus_measure(streamed)
            blurred_focus = focus_measure(blurred)
            self.assertGreater(float(np.mean(output_focus[:, :150])), float(np.mean(blurred_focus[:, :150])) * 1.25)
            self.assertGreater(float(np.mean(output_focus[:, 220:])), float(np.mean(blurred_focus[:, 220:])) * 1.25)

    def test_streaming_tile_alignment_matches_full_frame_alignment(self) -> None:
        frame = np.full((260, 380, 3), (94, 102, 112), dtype=np.uint8)
        cv2.putText(frame, "TILE", (34, 136), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 4)
        cv2.circle(frame, (292, 170), 46, (0, 205, 255), -1)
        cv2.rectangle(frame, (236, 42), (346, 104), (120, 255, 150), -1)
        local_flow = np.zeros((130, 190, 2), dtype=np.float32)
        local_flow[..., 0] = 1.1
        local_flow[..., 1] = -0.65
        metadata = focus_stacking_module.FrameAlignmentMetadata(
            alignment_model="AFFINE",
            warp_matrix=np.array([[1.015, 0.008, -3.2], [-0.006, 1.015, 2.4]], dtype=np.float32),
            local_flow=local_flow,
            local_blend_mask=np.full((130, 190), 0.72, dtype=np.float32),
        )

        full = focus_stacking_module.align_full_resolution_frame(
            frame,
            frame.shape[:2],
            frame_index=1,
            reference_index=0,
            metadata=metadata,
            working_scale=0.5,
        )
        tiled = focus_stacking_module._align_full_resolution_frame_region(
            frame,
            frame.shape[:2],
            (0, frame.shape[0], 0, frame.shape[1]),
            frame_index=1,
            reference_index=0,
            metadata=metadata,
            working_scale=0.5,
        )
        difference = np.abs(full.astype(np.int16) - tiled.astype(np.int16))
        self.assertLess(float(np.mean(difference)), 1.25)
        self.assertLess(float(np.percentile(difference, 99)), 10.0)

    def test_focus_volume_keeps_depth_edge_and_returns_ranked_top_k(self) -> None:
        height, width = 72, 108
        guide = np.full((height, width, 3), 42, dtype=np.uint8)
        guide[:, width // 2 :] = 214
        scores = np.full((5, height, width), 0.08, dtype=np.float32)
        scores[1, :, : width // 2] = 1.0
        scores[2, :, : width // 2] = 0.72
        scores[3, :, width // 2 :] = 1.0
        scores[2, :, width // 2 :] = 0.68

        result = focus_stacking_module.build_focus_volume(
            scores,
            guide,
            focus_positions=[0.0, 0.2, 0.48, 0.78, 1.0],
            top_k=3,
        )

        self.assertEqual(result.top_k_indices.shape, (3, height, width))
        self.assertGreater(float(np.mean(result.continuous_depth[:, width // 2 + 8 :])), 0.62)
        self.assertLess(float(np.mean(result.continuous_depth[:, : width // 2 - 8])), 0.36)
        self.assertTrue(np.all(np.any(result.top_k_indices[:, :, : width // 2] == 1, axis=0)))
        self.assertTrue(np.all(np.any(result.top_k_indices[:, :, width // 2 :] == 3, axis=0)))

    def test_adaptive_focus_suggestion_targets_uncovered_large_gap(self) -> None:
        scores = np.full((3, 64, 96), 0.05, dtype=np.float32)
        scores[0, :, :32] = 1.0
        scores[1, :, 32:64] = 1.0
        scores[2, :, 64:] = 1.0
        scores[0, :, 28:36] = 0.42
        scores[1, :, 28:36] = 0.44
        scores[1, :, 60:68] = 0.45
        scores[2, :, 60:68] = 0.41

        suggestions = focus_stacking_module.suggest_adaptive_focus_positions_from_volume(
            scores,
            [0.0, 0.25, 1.0],
            max_supplemental=2,
        )

        self.assertIn(0.625, suggestions)
        self.assertLessEqual(len(suggestions), 2)

    def test_lens_calibration_regularizes_focus_breathing_outlier(self) -> None:
        metadata = []
        for index, focus_position in enumerate(np.linspace(0.0, 1.0, 7)):
            scale = 0.97 + focus_position * 0.06
            tx = -2.0 + focus_position * 4.0
            if index == 4:
                scale += 0.026
                tx += 3.8
            warp = np.array([[scale, 0.0, tx], [0.0, scale, 0.5]], dtype=np.float32)
            metadata.append(
                focus_stacking_module.FrameAlignmentMetadata(
                    alignment_model=focus_stacking_module.ALIGNMENT_MODEL_AFFINE,
                    warp_matrix=warp,
                )
            )

        focus_stacking_module.calibrate_focus_dependent_alignment(
            metadata,
            np.linspace(0.0, 1.0, 7),
            reference_index=3,
        )

        calibrated = metadata[4].calibrated_warp_matrix
        self.assertIsNotNone(calibrated)
        expected_scale = 0.97 + (4.0 / 6.0) * 0.06
        self.assertLess(
            abs(focus_stacking_module.estimate_uniform_scale_from_warp(calibrated) - expected_scale),
            abs(focus_stacking_module.estimate_uniform_scale_from_warp(metadata[4].warp_matrix) - expected_scale),
        )
        self.assertLess(abs(float(calibrated[0, 2]) - (-2.0 + 4.0 * 4.0 / 6.0)), 3.8)

    def test_psf_deconvolution_increases_blurred_detail_without_flat_noise(self) -> None:
        sharp = np.full((128, 192, 3), 112, dtype=np.uint8)
        for x in range(16, 176, 8):
            cv2.line(sharp, (x, 18), (x, 110), (232, 232, 232), 2)
        blurred = cv2.GaussianBlur(sharp, (0, 0), 1.15)
        restored = focus_stacking_module.psf_deconvolve_luminance(
            blurred,
            continuous_depth=np.full(blurred.shape[:2], 0.5, dtype=np.float32),
            uncertainty=np.full(blurred.shape[:2], 0.08, dtype=np.float32),
            iterations=2,
        )

        restored_detail = float(np.mean(focus_measure(restored)[20:108, 16:176]))
        blurred_detail = float(np.mean(focus_measure(blurred)[20:108, 16:176]))
        self.assertGreater(restored_detail, blurred_detail * 1.01)
        flat = np.full((64, 64, 3), 128, dtype=np.uint8)
        flat_restored = focus_stacking_module.psf_deconvolve_luminance(flat, iterations=2)
        self.assertLess(float(np.std(flat_restored.astype(np.float32))), 0.1)

    def test_stack_combines_sharp_regions_from_multiple_frames(self) -> None:
        base = np.zeros((180, 240, 3), dtype=np.uint8)
        cv2.putText(base, "STACK", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
        cv2.circle(base, (58, 135), 22, (0, 180, 255), -1)
        cv2.rectangle(base, (145, 30), (220, 130), (100, 255, 140), -1)
        cv2.line(base, (140, 145), (230, 170), (255, 255, 255), 6)

        blurred = cv2.GaussianBlur(base, (0, 0), 5.5)
        left_sharp = blurred.copy()
        left_sharp[:, :120] = base[:, :120]
        right_sharp = blurred.copy()
        right_sharp[:, 120:] = base[:, 120:]

        stacked = stack_frames([left_sharp, right_sharp])

        left_error = np.mean(np.abs(stacked[:, :120].astype(np.int16) - base[:, :120].astype(np.int16)))
        right_error = np.mean(np.abs(stacked[:, 120:].astype(np.int16) - base[:, 120:].astype(np.int16)))
        blurred_left_error = np.mean(np.abs(blurred[:, :120].astype(np.int16) - base[:, :120].astype(np.int16)))
        blurred_right_error = np.mean(np.abs(blurred[:, 120:].astype(np.int16) - base[:, 120:].astype(np.int16)))

        self.assertLess(left_error, blurred_left_error * 0.75)
        self.assertLess(right_error, blurred_right_error * 0.75)

    def test_auto_reference_prefers_sharp_frame_near_middle(self) -> None:
        base = np.zeros((120, 180, 3), dtype=np.uint8)
        cv2.putText(base, "REF", (24, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 3)
        cv2.circle(base, (132, 76), 18, (0, 205, 255), -1)

        frames = [
            cv2.GaussianBlur(base, (0, 0), 7.0),
            cv2.GaussianBlur(base, (0, 0), 4.5),
            base.copy(),
            cv2.GaussianBlur(base, (0, 0), 4.8),
            cv2.GaussianBlur(base, (0, 0), 6.5),
        ]

        reference_index = select_reference_frame(frames, "AUTO")
        self.assertEqual(reference_index, 2)

    def test_auto_reference_stays_near_focus_sweep_midpoint(self) -> None:
        frames = [np.zeros((24, 32, 3), dtype=np.uint8) for _ in range(14)]
        front_biased_scores = [1.0 - frame_index * 0.02 for frame_index in range(len(frames))]

        with patch.object(
            focus_stacking_module,
            "estimate_reference_focus_score",
            side_effect=front_biased_scores,
        ):
            reference_index = select_reference_frame(frames, "AUTO")

        self.assertLessEqual(abs(reference_index - len(frames) // 2), 1)

    def test_full_resolution_local_flow_reduces_residual_drift(self) -> None:
        reference = np.full((120, 168, 3), (94, 102, 110), dtype=np.uint8)
        cv2.putText(reference, "FLOW", (18, 68), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (255, 255, 255), 3)
        cv2.circle(reference, (126, 82), 24, (0, 205, 255), -1)
        cv2.rectangle(reference, (104, 24), (154, 54), (120, 255, 150), -1)

        drift_flow = np.zeros((120, 168, 2), dtype=np.float32)
        drift_flow[..., 0] = 4.0
        drifted = focus_stacking_module.remap_with_flow(reference, drift_flow)

        low_resolution_flow = np.zeros((60, 84, 2), dtype=np.float32)
        low_resolution_flow[..., 0] = -2.0
        metadata = focus_stacking_module.FrameAlignmentMetadata(
            local_flow=low_resolution_flow,
            local_blend_mask=np.ones((60, 84), dtype=np.float32),
        )
        corrected = focus_stacking_module.apply_full_resolution_local_alignment(
            drifted,
            metadata,
            reference.shape[:2],
        )

        evaluation_region = np.s_[8:-8, 8:-8]
        drifted_error = np.mean(
            np.abs(drifted[evaluation_region].astype(np.int16) - reference[evaluation_region].astype(np.int16))
        )
        corrected_error = np.mean(
            np.abs(corrected[evaluation_region].astype(np.int16) - reference[evaluation_region].astype(np.int16))
        )
        self.assertLess(corrected_error, drifted_error * 0.25)

    def test_mode_a_full_resolution_selection_keeps_winner_coverage(self) -> None:
        height = 72
        width = 104
        best_map = np.zeros((height, width), dtype=np.uint8)
        best_map[:, width // 2 :] = 1
        decision_maps = np.ones((2, height, width), dtype=np.float32)
        decision_maps[0, :, : width // 2 + 3] = 12.0
        decision_maps[1, :, width // 2 - 3 :] = 12.0
        tuning = AdaptiveStackingTuning(
            focus_confidence_margin=0.2,
            mask_blur_sigma=2.3,
            decision_kernel_size=9,
            blend_pyramid_levels=4,
            edge_guard_core_kernel_size=7,
            edge_guard_confidence_power=1.7,
            local_alignment_strength=0.68,
            local_alignment_max_shift=3.6,
        )
        focus_stats = focus_stacking_module.compute_focus_statistics(decision_maps)

        masks = focus_stacking_module.build_full_resolution_selection_masks(
            best_map,
            decision_maps,
            tuning,
            focus_stats,
            "A",
        )
        union = np.max(masks, axis=0)

        self.assertGreater(float(np.mean(union)), 0.78)
        self.assertGreater(float(np.mean(masks[0, :, : width // 2 - 6])), 0.86)
        self.assertGreater(float(np.mean(masks[1, :, width // 2 + 6 :])), 0.86)

    def test_adaptive_tuning_is_more_conservative_for_few_frames(self) -> None:
        config = StackingConfig()

        low_frame_tuning = resolve_adaptive_tuning(config, frame_count=4, image_shape=(720, 1280))
        high_frame_tuning = resolve_adaptive_tuning(config, frame_count=40, image_shape=(720, 1280))

        self.assertGreater(low_frame_tuning.focus_confidence_margin, high_frame_tuning.focus_confidence_margin)
        self.assertGreater(low_frame_tuning.mask_blur_sigma, high_frame_tuning.mask_blur_sigma)
        self.assertGreater(low_frame_tuning.decision_kernel_size, high_frame_tuning.decision_kernel_size)
        self.assertGreater(
            low_frame_tuning.edge_guard_core_kernel_size,
            high_frame_tuning.edge_guard_core_kernel_size,
        )
        self.assertGreater(
            low_frame_tuning.edge_guard_confidence_power,
            high_frame_tuning.edge_guard_confidence_power,
        )
        self.assertGreater(
            low_frame_tuning.local_alignment_strength,
            high_frame_tuning.local_alignment_strength,
        )
        self.assertGreater(
            low_frame_tuning.local_alignment_max_shift,
            high_frame_tuning.local_alignment_max_shift,
        )

    def test_confidence_ordered_takeover_rejects_weaker_candidate(self) -> None:
        previous = np.array([[0.0, 0.62, 0.42]], dtype=np.float32)
        candidate = np.array([[0.35, 0.48, 0.56]], dtype=np.float32)

        update, strength = focus_stacking_module.build_confidence_ordered_takeover_update(
            previous,
            candidate,
        )

        self.assertEqual(float(update[0, 0]), 1.0)
        self.assertEqual(float(update[0, 1]), 0.0)
        self.assertGreater(float(update[0, 2]), 0.8)
        np.testing.assert_allclose(strength, [[0.35, 0.62, 0.56]], atol=1e-6)

    def test_full_resolution_alternative_covers_ambiguous_blur_block(self) -> None:
        height = 64
        width = 80
        yy, xx = np.indices((height, width))
        texture = np.where((xx // 3 + yy // 3) % 2 == 0, 48, 208).astype(np.uint8)
        aligned_frame = np.repeat(texture[..., None], 3, axis=2)
        selection_mask = np.ones((height, width), dtype=np.float32)
        winner_mask = np.zeros((height, width), dtype=bool)
        margin = np.zeros((height, width), dtype=np.float32)
        priority = np.zeros((height, width), dtype=np.float32)
        boundary = np.zeros((height, width), dtype=np.float32)
        breathing = np.ones((height, width), dtype=np.float32)
        ambiguous_island = np.ones((height, width), dtype=np.float32)

        _, winner_take, _ = focus_stacking_module.build_high_resolution_detail_weight(
            aligned_frame,
            selection_mask,
            winner_mask,
            margin,
            priority,
            boundary,
            breathing,
            detail_range=(0.05, 0.25),
            full_resolution_shape=(3024, 4032),
            ambiguous_island_mask=ambiguous_island,
        )

        self.assertGreater(float(np.mean(winner_take[8:-8, 8:-8])), 0.45)

    def test_ambiguous_focus_island_mask_targets_only_small_low_margin_regions(self) -> None:
        height = 72
        width = 96
        label_map = np.zeros((height, width), dtype=np.uint8)
        label_map[14:17, 18:21] = 1
        label_map[34:37, 46:49] = 2
        label_map[48:60, 68:84] = 3
        margin = np.full((height, width), 0.08, dtype=np.float32)
        margin[34:37, 46:49] = 0.62
        tuning = resolve_adaptive_tuning(StackingConfig(), 4, (height, width))

        island_mask = focus_stacking_module.build_ambiguous_focus_island_mask(
            label_map,
            margin,
            tuning,
        )

        self.assertGreater(float(np.mean(island_mask[14:17, 18:21])), 0.55)
        self.assertLess(float(np.mean(island_mask[34:37, 46:49])), 0.05)
        self.assertLess(float(np.mean(island_mask[51:57, 72:80])), 0.05)

    def test_breathing_scale_and_drift_confidence_helpers(self) -> None:
        height = 180
        width = 260
        gradient = np.tile(np.linspace(34, 210, width, dtype=np.uint8), (height, 1))
        reference = cv2.merge([gradient, gradient, gradient])
        cv2.putText(reference, "BREATH", (28, 88), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        cv2.rectangle(reference, (148, 34), (232, 142), (90, 230, 255), -1)
        cv2.circle(reference, (198, 120), 24, (35, 35, 35), -1)

        scale_confidence = focus_stacking_module.build_breathing_scale_confidence((height, width), 0.11)
        center_scale_confidence = float(np.mean(scale_confidence[68:112, 92:148]))
        edge_scale_confidence = float(np.mean(scale_confidence[52:150, 176:238]))
        self.assertLess(edge_scale_confidence, center_scale_confidence * 0.82)

        grid_x, grid_y = np.meshgrid(
            np.arange(reference.shape[1], dtype=np.float32),
            np.arange(reference.shape[0], dtype=np.float32),
        )
        map_x = grid_x.copy()
        map_y = grid_y.copy()
        map_x[:, 150:] = np.clip(map_x[:, 150:] - 7.5, 0.0, reference.shape[1] - 1.0)
        drifted = cv2.remap(
            reference,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )

        reference_gray = focus_stacking_module.build_alignment_gray(reference)
        drifted_gray = focus_stacking_module.build_alignment_gray(drifted)
        drift_confidence = focus_stacking_module.build_breathing_drift_confidence(reference_gray, drifted_gray)
        stable_drift_confidence = float(np.mean(drift_confidence[:, 40:96]))
        shifted_drift_confidence = float(np.mean(drift_confidence[:, 176:236]))
        self.assertLess(shifted_drift_confidence, stable_drift_confidence * 0.78)

    def test_selection_scores_penalize_photometric_outlier_frames(self) -> None:
        base = np.full((132, 196, 3), (102, 110, 118), dtype=np.uint8)
        cv2.putText(base, "LIGHT", (18, 82), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (255, 255, 255), 3)
        cv2.rectangle(base, (126, 38), (178, 102), (120, 255, 145), -1)

        normal_a = base.copy()
        normal_b = np.clip(base.astype(np.int16) + np.array([4, -2, 2], dtype=np.int16), 0, 255).astype(np.uint8)
        tinted = np.clip(base.astype(np.int16) + np.array([36, 28, -32], dtype=np.int16), 0, 255).astype(np.uint8)
        images = np.stack([normal_a, normal_b, tinted], axis=0)
        focus_maps = np.stack([focus_measure(frame) for frame in images], axis=0)

        selection_scores = build_selection_score_maps(images, focus_maps)

        tinted_score = float(np.mean(selection_scores[2]))
        normal_score = float(np.mean(selection_scores[:2]))
        self.assertLess(tinted_score, normal_score * 0.88)

    def test_edge_conservative_mask_suppresses_spillover_across_focus_boundary(self) -> None:
        height = 72
        width = 96
        split = width // 2
        best_map = np.zeros((height, width), dtype=np.uint8)
        best_map[:, split:] = 1

        focus_maps = np.zeros((2, height, width), dtype=np.float32)
        focus_maps[0, :, :split] = 12.0
        focus_maps[0, :, split:] = 1.0
        focus_maps[1, :, :split] = 1.0
        focus_maps[1, :, split:] = 12.0

        tuning = AdaptiveStackingTuning(
            focus_confidence_margin=0.28,
            mask_blur_sigma=2.4,
            decision_kernel_size=13,
            blend_pyramid_levels=5,
            edge_guard_core_kernel_size=9,
            edge_guard_confidence_power=2.0,
            local_alignment_strength=0.82,
            local_alignment_max_shift=3.0,
        )

        weights = build_blend_weights(best_map, focus_maps, tuning)

        self.assertGreater(weights[0, height // 2, split - 1], 0.92)
        self.assertLess(weights[0, height // 2, split + 1], 0.08)
        self.assertGreater(weights[1, height // 2, split + 1], 0.92)
        self.assertLess(weights[1, height // 2, split - 1], 0.08)

    def test_local_alignment_compensation_reduces_piecewise_shift_error(self) -> None:
        reference = np.zeros((140, 200, 3), dtype=np.uint8)
        cv2.putText(reference, "MACRO", (24, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
        cv2.circle(reference, (148, 92), 26, (0, 210, 255), -1)
        cv2.rectangle(reference, (118, 22), (188, 56), (120, 255, 120), -1)

        grid_x, grid_y = np.meshgrid(
            np.arange(reference.shape[1], dtype=np.float32),
            np.arange(reference.shape[0], dtype=np.float32),
        )
        map_x = grid_x.copy()
        map_y = grid_y.copy()
        map_x[:, 108:] = np.clip(map_x[:, 108:] - 4.0, 0.0, reference.shape[1] - 1.0)
        locally_shifted = cv2.remap(
            reference,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )

        tuning = AdaptiveStackingTuning(
            focus_confidence_margin=0.28,
            mask_blur_sigma=2.4,
            decision_kernel_size=13,
            blend_pyramid_levels=5,
            edge_guard_core_kernel_size=9,
            edge_guard_confidence_power=2.0,
            local_alignment_strength=0.82,
            local_alignment_max_shift=4.0,
        )

        compensated = compensate_local_alignment(
            reference,
            locally_shifted,
            max_alignment_edge=900,
            tuning=tuning,
        )

        shifted_error = np.mean(
            np.abs(locally_shifted[:, 108:].astype(np.int16) - reference[:, 108:].astype(np.int16))
        )
        compensated_error = np.mean(
            np.abs(compensated[:, 108:].astype(np.int16) - reference[:, 108:].astype(np.int16))
        )
        stable_left_error = np.mean(
            np.abs(compensated[:, :90].astype(np.int16) - reference[:, :90].astype(np.int16))
        )

        self.assertLess(compensated_error, shifted_error * 0.72)
        self.assertLess(stable_left_error, 3.5)

    def test_local_alignment_compensation_handles_larger_piecewise_shift(self) -> None:
        reference = np.zeros((176, 248, 3), dtype=np.uint8)
        cv2.putText(reference, "SHIFT", (30, 92), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
        cv2.circle(reference, (188, 116), 30, (0, 205, 255), -1)
        cv2.rectangle(reference, (144, 36), (224, 74), (120, 255, 120), -1)
        cv2.line(reference, (34, 138), (214, 158), (255, 255, 255), 5)

        grid_x, grid_y = np.meshgrid(
            np.arange(reference.shape[1], dtype=np.float32),
            np.arange(reference.shape[0], dtype=np.float32),
        )
        map_x = grid_x.copy()
        map_y = grid_y.copy()
        map_x[:, 132:] = np.clip(map_x[:, 132:] - 7.0, 0.0, reference.shape[1] - 1.0)
        map_y[96:, 150:] = np.clip(map_y[96:, 150:] + 1.5, 0.0, reference.shape[0] - 1.0)
        locally_shifted = cv2.remap(
            reference,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )

        tuning = AdaptiveStackingTuning(
            focus_confidence_margin=0.34,
            mask_blur_sigma=2.6,
            decision_kernel_size=15,
            blend_pyramid_levels=5,
            edge_guard_core_kernel_size=11,
            edge_guard_confidence_power=2.2,
            local_alignment_strength=0.92,
            local_alignment_max_shift=7.0,
        )

        compensated = compensate_local_alignment(
            reference,
            locally_shifted,
            max_alignment_edge=900,
            tuning=tuning,
        )

        shifted_error = np.mean(
            np.abs(locally_shifted[:, 132:].astype(np.int16) - reference[:, 132:].astype(np.int16))
        )
        compensated_error = np.mean(
            np.abs(compensated[:, 132:].astype(np.int16) - reference[:, 132:].astype(np.int16))
        )
        stable_left_error = np.mean(
            np.abs(compensated[:, :108].astype(np.int16) - reference[:, :108].astype(np.int16))
        )

        self.assertLess(compensated_error, shifted_error * 0.72)
        self.assertLess(stable_left_error, 4.5)

    def test_alignment_handles_focus_breathing_scale_change(self) -> None:
        reference = np.full((196, 276, 3), (112, 118, 124), dtype=np.uint8)
        cv2.putText(reference, "BREATH", (24, 104), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
        cv2.circle(reference, (208, 122), 30, (0, 205, 255), -1)
        cv2.rectangle(reference, (150, 40), (240, 86), (120, 255, 150), -1)
        cv2.line(reference, (42, 146), (244, 166), (255, 255, 255), 4)
        for x in range(54, 234, 18):
            cv2.line(reference, (x, 28), (x, 170), (60, 60, 60), 1)

        breathed = self._zoom_center(reference, zoom=1.12, shift_x=6, shift_y=-4)
        breathed = cv2.GaussianBlur(breathed, (0, 0), 0.9)

        tuning = AdaptiveStackingTuning(
            focus_confidence_margin=0.22,
            mask_blur_sigma=2.3,
            decision_kernel_size=11,
            blend_pyramid_levels=4,
            edge_guard_core_kernel_size=7,
            edge_guard_confidence_power=1.8,
            local_alignment_strength=0.68,
            local_alignment_max_shift=4.2,
        )

        aligned = align_to_reference(
            reference,
            breathed,
            max_alignment_edge=900,
            tuning=tuning,
            alignment_model="AFFINE",
        )

        breathed_error = np.mean(np.abs(breathed.astype(np.int16) - reference.astype(np.int16)))
        aligned_error = np.mean(np.abs(aligned.astype(np.int16) - reference.astype(np.int16)))
        center_error = np.mean(
            np.abs(aligned[46:164, 52:232].astype(np.int16) - reference[46:164, 52:232].astype(np.int16))
        )

        self.assertLess(aligned_error, breathed_error * 0.62)
        self.assertLess(center_error, 16.0)

    def test_mode_a_repairs_low_detail_background_noise_and_black_dots(self) -> None:
        rng = np.random.default_rng(42)
        base = np.full((168, 228, 3), (108, 114, 122), dtype=np.uint8)
        cv2.putText(base, "STACK", (18, 114), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (255, 255, 255), 3)
        cv2.circle(base, (178, 120), 24, (0, 200, 255), -1)
        cv2.rectangle(base, (122, 70), (208, 152), (110, 255, 140), -1)
        cv2.line(base, (18, 142), (96, 156), (255, 255, 255), 5)

        blurred = cv2.GaussianBlur(base, (0, 0), 5.2)
        background_mask = np.zeros(base.shape[:2], dtype=bool)
        background_mask[:46, :] = True
        sharp_regions = [(0, 92), (58, 164), (132, 228)]

        frames = []
        input_errors = []
        input_dark_counts = []
        for left, right in sharp_regions:
            frame = blurred.copy()
            frame[52:, left:right] = base[52:, left:right]
            noisy = frame.astype(np.float32)
            noise = rng.normal(0, 5.0, size=noisy.shape).astype(np.float32)
            noisy[background_mask] += noise[background_mask]
            speck_y = rng.integers(0, 46, size=180)
            speck_x = rng.integers(0, 228, size=180)
            noisy[speck_y, speck_x] = rng.integers(0, 12, size=(180, 3))
            noisy_frame = np.clip(noisy, 0, 255).astype(np.uint8)
            frames.append(noisy_frame)
            input_errors.append(
                np.mean(
                    np.abs(
                        noisy_frame[background_mask].astype(np.int16)
                        - blurred[background_mask].astype(np.int16)
                    )
                )
            )
            input_dark_counts.append(
                np.count_nonzero(cv2.cvtColor(noisy_frame, cv2.COLOR_BGR2GRAY)[background_mask] < 12)
            )

        stacked = stack_frames(frames)
        stacked_error = np.mean(
            np.abs(stacked[background_mask].astype(np.int16) - blurred[background_mask].astype(np.int16))
        )
        stacked_dark_count = np.count_nonzero(cv2.cvtColor(stacked, cv2.COLOR_BGR2GRAY)[background_mask] < 12)

        self.assertLess(stacked_error, float(np.mean(input_errors)) * 0.9)
        self.assertLess(stacked_dark_count, float(np.mean(input_dark_counts)) * 0.35)

    def test_mode_b_keeps_single_fallback_frame_for_unselected_regions(self) -> None:
        base = np.full((176, 236, 3), (102, 108, 116), dtype=np.uint8)
        cv2.putText(base, "MODE", (24, 116), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
        cv2.circle(base, (178, 118), 26, (0, 205, 255), -1)
        cv2.rectangle(base, (132, 74), (214, 154), (120, 255, 150), -1)
        for x in range(150, 214, 8):
            cv2.line(base, (x, 74), (x, 154), (255, 255, 255), 2)

        blurred = cv2.GaussianBlur(base, (0, 0), 5.0)
        frame_a = blurred.copy()
        frame_b = blurred.copy()
        frame_c = blurred.copy()

        frame_a[58:, :126] = base[58:, :126]
        frame_b[58:, 72:166] = base[58:, 72:166]
        frame_c[58:, 146:] = base[58:, 146:]

        frame_a[:48, :] = np.clip(frame_a[:48, :].astype(np.int16) + np.array([12, -6, -18]), 0, 255).astype(np.uint8)
        frame_b[:48, :] = np.clip(frame_b[:48, :].astype(np.int16) + np.array([-10, 14, 18]), 0, 255).astype(np.uint8)
        frame_c[:48, :] = np.clip(frame_c[:48, :].astype(np.int16) + np.array([20, 18, -8]), 0, 255).astype(np.uint8)

        stacked = stack_frames([frame_a, frame_b, frame_c], config=StackingConfig(stacking_mode="B"))

        top_band = slice(0, 48)
        top_band_error_a = np.mean(np.abs(stacked[top_band].astype(np.int16) - frame_a[top_band].astype(np.int16)))
        top_band_error_b = np.mean(np.abs(stacked[top_band].astype(np.int16) - frame_b[top_band].astype(np.int16)))
        top_band_error_c = np.mean(np.abs(stacked[top_band].astype(np.int16) - frame_c[top_band].astype(np.int16)))
        right_region_error = np.mean(
            np.abs(stacked[70:154, 146:214].astype(np.int16) - base[70:154, 146:214].astype(np.int16))
        )
        fallback_only_error = np.mean(
            np.abs(frame_a[70:154, 146:214].astype(np.int16) - base[70:154, 146:214].astype(np.int16))
        )

        self.assertLess(top_band_error_a, 6.5)
        self.assertGreater(top_band_error_b, top_band_error_a * 1.8)
        self.assertGreater(top_band_error_c, top_band_error_a * 1.8)
        self.assertLess(right_region_error, fallback_only_error * 0.7)

    def test_mode_b_selection_masks_allow_overlap_near_boundary(self) -> None:
        height = 80
        width = 112
        split = width // 2
        best_map = np.zeros((height, width), dtype=np.uint8)
        best_map[:, split:] = 1

        focus_maps = np.zeros((2, height, width), dtype=np.float32)
        focus_maps[0, :, : split + 2] = 11.0
        focus_maps[0, :, split + 2 :] = 1.0
        focus_maps[1, :, split - 2 :] = 11.0
        focus_maps[1, :, : split - 2] = 1.0

        tuning = AdaptiveStackingTuning(
            focus_confidence_margin=0.22,
            mask_blur_sigma=2.3,
            decision_kernel_size=11,
            blend_pyramid_levels=4,
            edge_guard_core_kernel_size=7,
            edge_guard_confidence_power=1.8,
            local_alignment_strength=0.68,
            local_alignment_max_shift=3.6,
        )

        masks = build_mode_b_selection_masks(best_map, focus_maps, tuning)

        self.assertGreater(masks[0, height // 2, split + 1], 0.18)
        self.assertGreater(masks[1, height // 2, split - 1], 0.18)
        self.assertLess(masks[0, height // 2, split + 8], 0.08)
        self.assertLess(masks[1, height // 2, split - 8], 0.08)

    def test_mode_b_large_frame_count_uses_stable_fallback_and_keeps_detail(self) -> None:
        base = np.full((184, 264, 3), (102, 108, 116), dtype=np.uint8)
        cv2.putText(base, "DETAIL", (22, 112), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
        cv2.circle(base, (202, 122), 28, (0, 205, 255), -1)
        cv2.rectangle(base, (146, 72), (236, 160), (120, 255, 150), -1)
        for x in range(152, 236, 8):
            cv2.line(base, (x, 72), (x, 160), (255, 255, 255), 2)

        blurred = cv2.GaussianBlur(base, (0, 0), 5.0)
        strip_edges = np.linspace(0, base.shape[1], 51, dtype=int)
        frames = []
        for frame_index in range(50):
            frame = blurred.copy()
            left = max(0, int(strip_edges[frame_index]) - 3)
            right = min(base.shape[1], int(strip_edges[frame_index + 1]) + 3)
            frame[58:, left:right] = base[58:, left:right]

            if frame_index == 0:
                tint = np.array([36, -28, -42], dtype=np.int16)
            else:
                tint = np.array(
                    [
                        ((frame_index % 5) - 2) * 4,
                        ((frame_index % 7) - 3) * 3,
                        ((frame_index % 6) - 2) * 3,
                    ],
                    dtype=np.int16,
                )
            top_band = frame[:46].astype(np.int16) + tint
            frame[:46] = np.clip(top_band, 0, 255).astype(np.uint8)
            frames.append(frame)

        stacked = stack_frames(frames, config=StackingConfig(stacking_mode="B"))
        median_frame = np.median(np.stack(frames, axis=0).astype(np.float32), axis=0).astype(np.uint8)

        top_band_error_to_median = np.mean(
            np.abs(stacked[:46].astype(np.int16) - median_frame[:46].astype(np.int16))
        )
        top_band_error_to_extreme_first = np.mean(
            np.abs(stacked[:46].astype(np.int16) - frames[0][:46].astype(np.int16))
        )
        detail_error = np.mean(
            np.abs(stacked[62:164].astype(np.int16) - base[62:164].astype(np.int16))
        )
        blurred_error = np.mean(
            np.abs(blurred[62:164].astype(np.int16) - base[62:164].astype(np.int16))
        )

        self.assertLess(top_band_error_to_median, top_band_error_to_extreme_first * 0.45)
        self.assertLess(detail_error, blurred_error * 0.71)

    def test_mode_a_large_frame_count_still_recovers_detail(self) -> None:
        base = np.full((188, 268, 3), (106, 112, 120), dtype=np.uint8)
        cv2.putText(base, "STACK", (26, 116), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (255, 255, 255), 3)
        cv2.circle(base, (210, 126), 28, (0, 205, 255), -1)
        cv2.rectangle(base, (150, 74), (238, 164), (120, 255, 150), -1)
        cv2.line(base, (26, 150), (234, 164), (255, 255, 255), 4)

        blurred = cv2.GaussianBlur(base, (0, 0), 5.2)
        strip_edges = np.linspace(0, base.shape[1], 25, dtype=int)
        frames = []
        for frame_index in range(24):
            frame = blurred.copy()
            left = max(0, int(strip_edges[frame_index]) - 4)
            right = min(base.shape[1], int(strip_edges[frame_index + 1]) + 4)
            frame[54:, left:right] = base[54:, left:right]
            frames.append(frame)

        stacked = stack_frames(frames)
        detail_error = np.mean(
            np.abs(stacked[58:168].astype(np.int16) - base[58:168].astype(np.int16))
        )
        blurred_error = np.mean(
            np.abs(blurred[58:168].astype(np.int16) - base[58:168].astype(np.int16))
        )

        self.assertLess(detail_error, blurred_error * 0.74)

    def test_high_count_pipeline_falls_back_to_segmented_merge_after_memory_error(self) -> None:
        base = np.full((184, 260, 3), (106, 112, 120), dtype=np.uint8)
        cv2.putText(base, "MERGE", (28, 114), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (255, 255, 255), 3)
        cv2.circle(base, (204, 122), 26, (0, 205, 255), -1)
        cv2.rectangle(base, (148, 76), (232, 160), (120, 255, 150), -1)

        blurred = cv2.GaussianBlur(base, (0, 0), 5.0)
        strip_edges = np.linspace(0, base.shape[1], 25, dtype=int)
        frames = []
        for frame_index in range(24):
            frame = blurred.copy()
            left = max(0, int(strip_edges[frame_index]) - 4)
            right = min(base.shape[1], int(strip_edges[frame_index + 1]) + 4)
            frame[56:, left:right] = base[56:, left:right]
            frames.append(frame)

        original_render = focus_stacking_module.render_aligned_frame_stack
        raised_once = {"value": False}

        def flaky_render(
            aligned_frames: list[np.ndarray],
            stacking_mode: str,
            adaptive_tuning: AdaptiveStackingTuning,
        ) -> np.ndarray:
            if len(aligned_frames) >= 24 and not raised_once["value"]:
                raised_once["value"] = True
                raise MemoryError("synthetic oom")
            return original_render(aligned_frames, stacking_mode, adaptive_tuning)

        with patch.object(focus_stacking_module, "render_aligned_frame_stack", side_effect=flaky_render):
            stacked = stack_frames(frames)

        detail_error = np.mean(
            np.abs(stacked[60:166].astype(np.int16) - base[60:166].astype(np.int16))
        )
        blurred_error = np.mean(
            np.abs(blurred[60:166].astype(np.int16) - base[60:166].astype(np.int16))
        )

        self.assertTrue(raised_once["value"])
        self.assertLess(detail_error, blurred_error * 0.76)

    def test_alignment_handles_strong_breathing_from_mobile_lens(self) -> None:
        reference = np.full((196, 276, 3), (112, 118, 124), dtype=np.uint8)
        cv2.putText(reference, "MOBILE", (18, 104), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
        cv2.circle(reference, (208, 122), 30, (0, 205, 255), -1)
        cv2.rectangle(reference, (150, 40), (240, 86), (120, 255, 150), -1)
        cv2.line(reference, (42, 146), (244, 166), (255, 255, 255), 4)
        for x in range(46, 242, 14):
            cv2.line(reference, (x, 28), (x, 170), (60, 60, 60), 1)
        for y in range(34, 168, 14):
            cv2.line(reference, (46, y), (242, y), (60, 60, 60), 1)

        breathed = self._zoom_center(reference, zoom=1.22, shift_x=10, shift_y=-7)
        breathed = cv2.GaussianBlur(breathed, (0, 0), 0.9)

        tuning = AdaptiveStackingTuning(
            focus_confidence_margin=0.22,
            mask_blur_sigma=2.3,
            decision_kernel_size=11,
            blend_pyramid_levels=4,
            edge_guard_core_kernel_size=7,
            edge_guard_confidence_power=1.8,
            local_alignment_strength=0.76,
            local_alignment_max_shift=5.4,
        )

        aligned = align_to_reference(
            reference,
            breathed,
            max_alignment_edge=900,
            tuning=tuning,
            alignment_model="AFFINE",
        )

        breathed_error = np.mean(np.abs(breathed.astype(np.int16) - reference.astype(np.int16)))
        aligned_error = np.mean(np.abs(aligned.astype(np.int16) - reference.astype(np.int16)))
        center_error = np.mean(
            np.abs(aligned[46:164, 52:232].astype(np.int16) - reference[46:164, 52:232].astype(np.int16))
        )

        self.assertLess(aligned_error, breathed_error * 0.55)
        self.assertLess(center_error, 18.0)

    def test_alignment_handles_more_severe_mobile_breathing_crop_resize(self) -> None:
        reference = np.full((196, 276, 3), (112, 118, 124), dtype=np.uint8)
        cv2.putText(reference, "MACRO", (20, 104), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
        cv2.circle(reference, (208, 122), 30, (0, 205, 255), -1)
        cv2.rectangle(reference, (150, 40), (240, 86), (120, 255, 150), -1)
        cv2.line(reference, (42, 146), (244, 166), (255, 255, 255), 4)
        for x in range(46, 242, 14):
            cv2.line(reference, (x, 28), (x, 170), (60, 60, 60), 1)
        for y in range(34, 168, 14):
            cv2.line(reference, (46, y), (242, y), (60, 60, 60), 1)

        breathed = self._zoom_center(reference, zoom=1.30, shift_x=10, shift_y=-7)
        breathed = cv2.GaussianBlur(breathed, (0, 0), 0.9)

        tuning = AdaptiveStackingTuning(
            focus_confidence_margin=0.22,
            mask_blur_sigma=2.3,
            decision_kernel_size=11,
            blend_pyramid_levels=4,
            edge_guard_core_kernel_size=7,
            edge_guard_confidence_power=1.8,
            local_alignment_strength=0.76,
            local_alignment_max_shift=5.4,
        )

        aligned = align_to_reference(
            reference,
            breathed,
            max_alignment_edge=900,
            tuning=tuning,
            alignment_model="AFFINE",
        )

        breathed_error = np.mean(np.abs(breathed.astype(np.int16) - reference.astype(np.int16)))
        aligned_error = np.mean(np.abs(aligned.astype(np.int16) - reference.astype(np.int16)))
        center_error = np.mean(
            np.abs(aligned[46:164, 52:232].astype(np.int16) - reference[46:164, 52:232].astype(np.int16))
        )

        self.assertLess(aligned_error, breathed_error * 0.58)
        self.assertLess(center_error, 18.2)

    def test_stack_suppresses_double_edge_ghost_near_focus_boundary(self) -> None:
        base = np.full((176, 240, 3), (108, 114, 122), dtype=np.uint8)
        cv2.rectangle(base, (34, 38), (206, 138), (245, 245, 245), -1)
        cv2.line(base, (118, 26), (118, 152), (20, 20, 20), 8)
        cv2.putText(base, "EDGE", (48, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (30, 30, 30), 3)

        blurred = cv2.GaussianBlur(base, (0, 0), 6.0)
        grid_x, grid_y = np.meshgrid(
            np.arange(base.shape[1], dtype=np.float32),
            np.arange(base.shape[0], dtype=np.float32),
        )
        blur_shift_left = cv2.remap(
            blurred,
            np.clip(grid_x - 4.0, 0.0, base.shape[1] - 1.0),
            grid_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        blur_shift_right = cv2.remap(
            blurred,
            np.clip(grid_x + 4.0, 0.0, base.shape[1] - 1.0),
            grid_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )

        frame_left = blur_shift_right.copy()
        frame_right = blur_shift_left.copy()
        frame_left[:, :126] = base[:, :126]
        frame_right[:, 114:] = base[:, 114:]

        stacked = stack_frames([frame_left, frame_right])
        center_band = slice(108, 132)
        stacked_error = np.mean(
            np.abs(stacked[:, center_band].astype(np.int16) - base[:, center_band].astype(np.int16))
        )
        input_error = float(
            min(
                np.mean(np.abs(frame_left[:, center_band].astype(np.int16) - base[:, center_band].astype(np.int16))),
                np.mean(np.abs(frame_right[:, center_band].astype(np.int16) - base[:, center_band].astype(np.int16))),
            )
        )

        self.assertLess(stacked_error, input_error * 0.8)

    def test_stack_writes_diagnostics_artifacts_when_output_dir_configured(self) -> None:
        base = np.full((120, 168, 3), (106, 112, 120), dtype=np.uint8)
        cv2.putText(base, "DIAG", (18, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (255, 255, 255), 3)
        cv2.circle(base, (122, 82), 18, (0, 205, 255), -1)
        blurred = cv2.GaussianBlur(base, (0, 0), 4.6)

        frame_a = blurred.copy()
        frame_b = blurred.copy()
        frame_a[:, :84] = base[:, :84]
        frame_b[:, 84:] = base[:, 84:]

        with tempfile.TemporaryDirectory() as temp_directory:
            config = StackingConfig(diagnostics_output_dir=temp_directory)
            stacked = stack_frames([frame_a, frame_b], config=config)

            self.assertEqual(stacked.shape, base.shape)

            run_directories = [path for path in Path(temp_directory).iterdir() if path.is_dir()]
            self.assertEqual(len(run_directories), 1)
            run_directory = run_directories[0]

            metadata_path = run_directory / "metadata.json"
            self.assertTrue(metadata_path.exists())
            self.assertTrue((run_directory / "stacked_result.jpg").exists())
            self.assertTrue((run_directory / "margin.png").exists())
            self.assertTrue((run_directory / "raw_best_map.png").exists())
            self.assertTrue((run_directory / "final_best_map.png").exists())

            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(metadata["frameCount"], 2)
            self.assertEqual(metadata["stackingMode"], "A")


if __name__ == "__main__":
    unittest.main()

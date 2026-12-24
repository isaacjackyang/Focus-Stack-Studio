from __future__ import annotations

import gc
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np


MAX_OUTPUT_EDGE = 1280
MAX_ALIGNMENT_EDGE = 900
MAX_LOCAL_ALIGNMENT_EDGE = 820
MAX_BREATHING_ESTIMATION_EDGE = 480
STREAMING_TILE_SIZE = 896
STREAMING_TILE_HALO = 24
STREAMING_DETAIL_SAMPLE_STRIDE = 6
DEFAULT_ALIGNMENT_MODEL = "AFFINE"
DEFAULT_REFERENCE_STRATEGY = "AUTO"
SEGMENTED_PIPELINE_THRESHOLD = 60
SEGMENTED_PIPELINE_MAX_DEPTH = 3
SEGMENTED_PIPELINE_MEMORY_TRIGGER_MB = 700
DEFAULT_FOCUS_CONFIDENCE_MARGIN = 0.12
DEFAULT_MASK_BLUR_SIGMA = 2.4
DEFAULT_DECISION_KERNEL_SIZE = 7
DEFAULT_BLEND_PYRAMID_LEVELS = 4
DEFAULT_EDGE_GUARD_CORE_KERNEL_SIZE = 5
DEFAULT_EDGE_GUARD_CONFIDENCE_POWER = 1.35
DEFAULT_LOCAL_ALIGNMENT_STRENGTH = 0.45
DEFAULT_LOCAL_ALIGNMENT_MAX_SHIFT = 1.2
STACKING_MODE_A = "A"
STACKING_MODE_B = "B"
ALIGNMENT_MODEL_TRANSLATION = "TRANSLATION"
ALIGNMENT_MODEL_EUCLIDEAN = "EUCLIDEAN"
ALIGNMENT_MODEL_AFFINE = "AFFINE"
ALIGNMENT_MODEL_HOMOGRAPHY = "HOMOGRAPHY"
REFERENCE_STRATEGY_FIRST = "FIRST"
REFERENCE_STRATEGY_MIDDLE = "MIDDLE"
REFERENCE_STRATEGY_SHARPEST = "SHARPEST"
REFERENCE_STRATEGY_AUTO = "AUTO"


class FocusStackingError(Exception):
    """Raised when the uploaded frames cannot be stacked."""


@dataclass(slots=True)
class AdaptiveStackingTuning:
    focus_confidence_margin: float
    mask_blur_sigma: float
    decision_kernel_size: int
    blend_pyramid_levels: int
    edge_guard_core_kernel_size: int
    edge_guard_confidence_power: float
    local_alignment_strength: float
    local_alignment_max_shift: float


@dataclass(slots=True)
class StackingConfig:
    max_output_edge: int = MAX_OUTPUT_EDGE
    max_alignment_edge: int = MAX_ALIGNMENT_EDGE
    jpeg_quality: int = 95
    stacking_mode: str = STACKING_MODE_A
    alignment_model: str = DEFAULT_ALIGNMENT_MODEL
    reference_strategy: str = DEFAULT_REFERENCE_STRATEGY
    diagnostics_output_dir: str | None = os.getenv("FOCUS_STACK_DIAGNOSTICS_DIR") or None
    focus_confidence_margin: float = DEFAULT_FOCUS_CONFIDENCE_MARGIN
    mask_blur_sigma: float = DEFAULT_MASK_BLUR_SIGMA
    decision_kernel_size: int = DEFAULT_DECISION_KERNEL_SIZE
    blend_pyramid_levels: int = DEFAULT_BLEND_PYRAMID_LEVELS
    edge_guard_core_kernel_size: int = DEFAULT_EDGE_GUARD_CORE_KERNEL_SIZE
    edge_guard_confidence_power: float = DEFAULT_EDGE_GUARD_CONFIDENCE_POWER
    local_alignment_strength: float = DEFAULT_LOCAL_ALIGNMENT_STRENGTH
    local_alignment_max_shift: float = DEFAULT_LOCAL_ALIGNMENT_MAX_SHIFT
    enable_focus_volume: bool = True
    focus_volume_top_k: int = 3
    enable_lens_calibration: bool = True
    enable_depth_aware_mesh_warp: bool = True
    enable_psf_deconvolution: bool = True
    psf_iterations: int = 2
    require_locked_lens_metadata: bool = False
    enable_feature_alignment: bool = False
    enable_lens_undistortion: bool = True


@dataclass(slots=True)
class FrameAlignmentMetadata:
    alignment_model: str | None = None
    warp_matrix: np.ndarray | None = None
    local_flow: np.ndarray | None = None
    local_blend_mask: np.ndarray | None = None
    calibrated_warp_matrix: np.ndarray | None = None
    validity_mask: np.ndarray | None = None
    focus_radial_coefficients: np.ndarray | None = None
    calibrated_radial_coefficients: np.ndarray | None = None
    enforce_validity: bool = False


@dataclass(slots=True)
class FrameCaptureMetadata:
    """Measured camera state associated with one captured image."""

    capture_order: int = 0
    logical_camera_id: str | None = None
    physical_camera_id: str | None = None
    requested_focus_diopters: float | None = None
    actual_focus_diopters: float | None = None
    focal_length_mm: float | None = None
    zoom_ratio: float | None = None
    crop_region: tuple[int, int, int, int] | None = None
    intrinsic_calibration: tuple[float, float, float, float, float] | None = None
    distortion: tuple[float, float, float, float, float] | None = None
    pose_rotation: tuple[float, float, float, float] | None = None
    pose_translation: tuple[float, float, float] | None = None
    active_array: tuple[int, int, int, int] | None = None
    pre_correction_active_array: tuple[int, int, int, int] | None = None
    distortion_correction_mode: int | None = None
    focus_distance_calibration: int | None = None
    lens_state: int | None = None
    exposure_time_ns: int | None = None
    sensitivity_iso: int | None = None
    ae_locked: bool | None = None
    ae_state: int | None = None
    awb_mode: int | None = None
    awb_locked: bool | None = None
    awb_state: int | None = None
    awb_gains: tuple[float, float, float, float] | None = None
    sensor_timestamp_ns: int | None = None
    jpeg_orientation_degrees: int = 0


@dataclass(slots=True)
class LensNormalizationContext:
    reference_metadata: FrameCaptureMetadata
    strict: bool = False


@dataclass(slots=True)
class FocusVolumeResult:
    best_map: np.ndarray
    continuous_depth: np.ndarray
    uncertainty: np.ndarray
    top_k_indices: np.ndarray
    regularized_scores: np.ndarray


def stack_uploaded_frames(files: Iterable[object], config: StackingConfig | None = None) -> bytes:
    frames = []
    for file_storage in files:
        raw_bytes = file_storage.read()
        if not raw_bytes:
            continue
        frames.append(decode_image(raw_bytes))

    if len(frames) < 1:
        raise FocusStackingError("至少需要一張可讀取的影像。")

    return stack_frame_sequence(frames, config=config)


def stack_frame_sequence(frames: list[np.ndarray], config: StackingConfig | None = None) -> bytes:
    stacked = stack_frames(frames, config=config)
    return encode_jpeg_image(stacked, jpeg_quality=(config or StackingConfig()).jpeg_quality)


def stack_frames(
    frames: list[np.ndarray],
    config: StackingConfig | None = None,
) -> np.ndarray:
    try:
        return stack_frames_internal(frames, config or StackingConfig(), segmentation_depth=0)
    except MemoryError as exc:
        raise FocusStackingError(
            "合成時可用記憶體不足，已自動啟用分段流程；如果仍失敗，請縮小焦距範圍或稍微減少張數後重試。"
        ) from exc


def stack_frames_internal(
    frames: list[np.ndarray],
    config: StackingConfig,
    segmentation_depth: int,
) -> np.ndarray:
    current_config = config
    stacking_mode = normalize_stacking_mode(current_config.stacking_mode)
    original_output_shape = frames[0].shape[:2]
    if len(frames) < 1:
        raise FocusStackingError("至少需要一張影像才能輸出結果。")

    if len(frames) == 1:
        return resize_if_needed(frames[0], current_config.max_output_edge)

    effective_output_edge = resolve_effective_output_edge(current_config.max_output_edge, len(frames))
    normalized_frames = normalize_frames(frames, effective_output_edge)
    adaptive_tuning = resolve_adaptive_tuning(
        current_config,
        frame_count=len(normalized_frames),
        image_shape=normalized_frames[0].shape[:2],
    )
    if should_use_segmented_pipeline(
        frame_count=len(normalized_frames),
        image_shape=normalized_frames[0].shape[:2],
        tuning=adaptive_tuning,
        segmentation_depth=segmentation_depth,
    ):
        return stack_frames_segmented(normalized_frames, current_config, segmentation_depth)

    aligned_frames, alignment_metadata, reference_index = align_frames_with_metadata(
        normalized_frames,
        current_config.max_alignment_edge,
        adaptive_tuning,
        alignment_model=current_config.alignment_model,
        reference_strategy=current_config.reference_strategy,
        enable_feature_alignment=current_config.enable_feature_alignment,
    )
    if current_config.enable_lens_calibration and stacking_mode == STACKING_MODE_A:
        calibrate_focus_dependent_alignment(
            alignment_metadata,
            None,
            reference_index,
        )
    try:
        stacked = render_aligned_frame_stack(aligned_frames, stacking_mode, adaptive_tuning)
    except MemoryError:
        if segmentation_depth >= SEGMENTED_PIPELINE_MAX_DEPTH or len(normalized_frames) < 2:
            raise
        return stack_frames_segmented(normalized_frames, current_config, segmentation_depth)
    if segmentation_depth == 0 and current_config.diagnostics_output_dir:
        write_stack_diagnostics(
            input_frames=normalized_frames,
            aligned_frames=aligned_frames,
            stacked=stacked,
            config=current_config,
            tuning=adaptive_tuning,
            stacking_mode=stacking_mode,
        )
    if segmentation_depth == 0:
        if stacked.shape[:2] != original_output_shape:
            return refine_full_resolution_stack(
                original_frames=frames,
                aligned_frames=aligned_frames,
                low_resolution_stacked=stacked,
                alignment_metadata=alignment_metadata,
                reference_index=reference_index,
                tuning=adaptive_tuning,
                stacking_mode=stacking_mode,
                target_shape=original_output_shape,
            )
        return stacked
    return stacked


def stack_frame_files_to_jpeg(
    working_frame_files: Iterable[str | os.PathLike[str]],
    full_resolution_frame_files: Iterable[str | os.PathLike[str]],
    output_path: str | os.PathLike[str],
    config: StackingConfig | None = None,
    progress_callback: Callable[[int, str], None] | None = None,
    focus_positions: Iterable[float] | None = None,
    raw_frame_files: Iterable[str | os.PathLike[str] | None] | None = None,
    frame_metadata: Iterable[FrameCaptureMetadata | dict[str, object]] | None = None,
) -> dict[str, int]:
    """Stack mobile captures without keeping the full-resolution sweep in RAM."""
    working_paths = [Path(path) for path in working_frame_files]
    full_resolution_paths = [Path(path) for path in full_resolution_frame_files]
    if not working_paths:
        raise FocusStackingError("至少需要一張工作影像才能合成。")
    if len(working_paths) != len(full_resolution_paths):
        raise FocusStackingError("工作影像與原始影像張數不一致。")
    resolved_frame_metadata = normalize_frame_capture_metadata(frame_metadata, len(working_paths))
    validate_locked_lens_metadata(
        resolved_frame_metadata or [],
        strict=(config or StackingConfig()).require_locked_lens_metadata,
    )
    measured_focus_positions = (
        [item.actual_focus_diopters for item in resolved_frame_metadata]
        if resolved_frame_metadata is not None
        and all(item.actual_focus_diopters is not None for item in resolved_frame_metadata)
        else None
    )
    resolved_focus_positions = (
        [float(value) for value in measured_focus_positions]
        if measured_focus_positions is not None
        else
        list(focus_positions)
        if focus_positions is not None
        else list(np.arange(len(working_paths), dtype=np.float32))
    )
    normalize_focus_positions(resolved_focus_positions, len(working_paths))
    resolved_raw_paths = list(raw_frame_files) if raw_frame_files is not None else []
    if resolved_raw_paths and len(resolved_raw_paths) != len(working_paths):
        raise FocusStackingError("DNG 路徑數量必須與影像張數一致。")

    resolved_config = config or StackingConfig()
    resolved_output_path = Path(output_path)
    resolved_output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_paths: list[Path] = []
    active_memmaps: list[np.memmap] = []

    def report(percent: int, message: str) -> None:
        if progress_callback is not None:
            progress_callback(int(np.clip(percent, 0, 100)), message)

    try:
        report(2, "reading working-resolution captures")
        working_frames: list[np.ndarray] = []
        for frame_index, frame_path in enumerate(working_paths):
            frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if frame is None:
                raise FocusStackingError(f"無法讀取工作影像：{frame_path.name}")
            working_frames.append(frame)
            report(2 + int(10 * (frame_index + 1) / len(working_paths)), "reading working-resolution captures")

        if resolved_frame_metadata is not None:
            _validate_v3_frame_shapes(working_frames)
            lens_reference_index = select_reference_frame(
                working_frames,
                resolved_config.reference_strategy,
            )
            lens_context = LensNormalizationContext(
                reference_metadata=resolved_frame_metadata[lens_reference_index],
                strict=resolved_config.require_locked_lens_metadata,
            )
            working_validity_masks: list[np.ndarray] = []
            for frame_index, frame in enumerate(working_frames):
                normalized_frame, validity_mask = normalize_lens_geometry(
                    frame,
                    resolved_frame_metadata[frame_index],
                    lens_context,
                    enabled=resolved_config.enable_lens_undistortion,
                )
                working_frames[frame_index] = normalized_frame
                working_validity_masks.append(validity_mask)
        else:
            lens_context = None
            working_validity_masks = [
                np.ones(frame.shape[:2], dtype=np.float32) for frame in working_frames
            ]

        target_probe = cv2.imread(str(full_resolution_paths[0]), cv2.IMREAD_COLOR)
        if target_probe is None:
            raise FocusStackingError(f"無法讀取原始影像：{full_resolution_paths[0].name}")
        target_shape = target_probe.shape[:2]
        if resolved_frame_metadata is not None:
            working_ratio = working_frames[0].shape[1] / float(working_frames[0].shape[0])
            full_ratio = target_shape[1] / float(target_shape[0])
            if abs(working_ratio - full_ratio) > max(0.002, full_ratio * 0.002):
                raise FocusStackingError(
                    "工作影像與原始 JPEG 的旋轉或長寬比不一致，已拒絕套用跨解析度變形。"
                )
        del target_probe
        gc.collect()

        stacking_mode = normalize_stacking_mode(resolved_config.stacking_mode)
        effective_output_edge = resolve_effective_output_edge(
            resolved_config.max_output_edge,
            len(working_frames),
        )
        normalized_frames, normalized_validity_masks = normalize_frames_and_masks(
            working_frames,
            working_validity_masks,
            effective_output_edge,
        )
        working_frames.clear()
        del working_frames
        gc.collect()

        tuning = resolve_adaptive_tuning(
            resolved_config,
            frame_count=len(normalized_frames),
            image_shape=normalized_frames[0].shape[:2],
        )
        report(14, "estimating breathing, drift, and global alignment")
        aligned_frames, alignment_metadata, reference_index = align_frames_with_metadata(
            normalized_frames,
            resolved_config.max_alignment_edge,
            tuning,
            alignment_model=resolved_config.alignment_model,
            reference_strategy=resolved_config.reference_strategy,
            frame_capture_metadata=resolved_frame_metadata,
            frame_validity_masks=normalized_validity_masks,
            enable_feature_alignment=resolved_config.enable_feature_alignment,
        )
        if resolved_config.enable_lens_calibration and (
            stacking_mode == STACKING_MODE_A or resolved_frame_metadata is not None
        ):
            calibrate_focus_dependent_alignment(
                alignment_metadata,
                resolved_focus_positions,
                reference_index,
            )
            aligned_frames = rebuild_aligned_frames_from_metadata(
                normalized_frames,
                alignment_metadata,
                reference_index,
                normalized_validity_masks,
            )
        normalized_frames.clear()
        del normalized_frames
        gc.collect()
        report(30, "building focus confidence and selection masks")

        low_resolution_images = np.stack(aligned_frames, axis=0)
        aligned_validity_masks = np.stack(
            [
                metadata.validity_mask
                if metadata.validity_mask is not None
                else np.ones(aligned_frames[0].shape[:2], dtype=np.float32)
                for metadata in alignment_metadata
            ],
            axis=0,
        ).astype(np.float32)
        working_geometry_shape = aligned_frames[0].shape[:2]
        common_validity_mask = build_common_validity_mask(aligned_validity_masks)
        common_valid_crop = (
            largest_valid_rectangle(common_validity_mask)
            if resolved_frame_metadata is not None
            else None
        )
        if resolved_config.require_locked_lens_metadata and common_valid_crop is None:
            raise FocusStackingError("共同有效視野太小，無法在不引入反射邊界的情況下合成。")
        low_resolution_focus_maps = np.stack(
            [
                focus_measure(frame) * aligned_validity_masks[index]
                for index, frame in enumerate(aligned_frames)
            ],
            axis=0,
        ).astype(np.float32)
        decision_maps = build_selection_score_maps_memory_efficient(
            low_resolution_images,
            low_resolution_focus_maps,
        )
        decision_maps *= aligned_validity_masks
        decision_maps *= common_validity_mask[None, ...]
        focus_stats = compute_focus_statistics(decision_maps)
        legacy_best_map = build_focus_decision_map(
            decision_maps,
            tuning,
            focus_stats=focus_stats,
        )
        focus_volume: FocusVolumeResult | None = None
        if resolved_config.enable_focus_volume and stacking_mode == STACKING_MODE_A:
            focus_volume = build_focus_volume(
                decision_maps,
                aligned_frames[reference_index],
                resolved_focus_positions,
                top_k=resolved_config.focus_volume_top_k,
            )
        if stacking_mode == STACKING_MODE_B:
            best_map = build_mode_b_decision_map(decision_maps, tuning)
            low_resolution_stacked = render_mode_b_stack(
                low_resolution_images,
                decision_maps,
                focus_stats,
                tuning,
                best_map_override=best_map,
            )
        else:
            best_map = (
                merge_focus_volume_with_legacy_winners(
                    legacy_best_map,
                    focus_stats[2],
                    focus_volume,
                    tuning,
                )
                if focus_volume is not None
                else legacy_best_map
            )
            low_resolution_stacked = render_mode_a_stack(
                low_resolution_images,
                decision_maps,
                focus_stats,
                tuning,
                best_map_override=best_map,
            )

        if resolved_config.diagnostics_output_dir:
            write_stack_diagnostics(
                input_frames=aligned_frames,
                aligned_frames=aligned_frames,
                stacked=low_resolution_stacked,
                config=resolved_config,
                tuning=tuning,
                stacking_mode=stacking_mode,
            )

        selection_masks = build_full_resolution_selection_masks(
            best_map,
            decision_maps,
            tuning,
            focus_stats,
            stacking_mode,
        )
        selection_masks *= aligned_validity_masks
        selection_masks *= common_validity_mask[None, ...]
        selected_union = np.max(selection_masks, axis=0).astype(np.float32)
        margin_map = focus_stats[2].astype(np.float32)
        continuous_depth = focus_volume.continuous_depth if focus_volume is not None else None
        depth_uncertainty = focus_volume.uncertainty if focus_volume is not None else None
        top_k_indices = focus_volume.top_k_indices if focus_volume is not None else None
        normalized_focus_coordinates = normalize_focus_positions(
            resolved_focus_positions,
            len(full_resolution_paths),
        )
        boundary_map = build_label_boundary_mask(best_map)
        ambiguous_island_map = build_ambiguous_focus_island_mask(
            best_map,
            margin_map,
            tuning,
        )
        single_frame_priority = build_single_frame_takeover_priority_map(
            margin_map,
            selected_union,
            boundary_map,
            tuning,
        )
        del low_resolution_images, low_resolution_focus_maps, decision_maps, focus_stats
        gc.collect()
        report(44, "preparing full-resolution streaming composite")

        composite_path = resolved_output_path.with_suffix(resolved_output_path.suffix + ".composite.f16")
        weight_path = resolved_output_path.with_suffix(resolved_output_path.suffix + ".weights.f16")
        takeover_path = resolved_output_path.with_suffix(resolved_output_path.suffix + ".takeover.f16")
        takeover_strength_path = resolved_output_path.with_suffix(resolved_output_path.suffix + ".takeover-strength.f16")
        temporary_paths.extend([composite_path, weight_path, takeover_path, takeover_strength_path])
        _remove_file_if_present(composite_path)
        _remove_file_if_present(weight_path)
        _remove_file_if_present(takeover_path)
        _remove_file_if_present(takeover_strength_path)
        composite = np.memmap(
            composite_path,
            dtype=np.float16,
            mode="w+",
            shape=(target_shape[0], target_shape[1], 3),
        )
        total_weight = np.memmap(
            weight_path,
            dtype=np.float16,
            mode="w+",
            shape=target_shape,
        )
        takeover_composite = np.memmap(
            takeover_path,
            dtype=np.uint8,
            mode="w+",
            shape=(target_shape[0], target_shape[1], 3),
        )
        takeover_strength = np.memmap(
            takeover_strength_path,
            dtype=np.uint8,
            mode="w+",
            shape=target_shape,
        )
        active_memmaps.extend([composite, total_weight, takeover_composite, takeover_strength])
        _initialize_streaming_composite(
            composite,
            total_weight,
            low_resolution_stacked,
            selected_union,
            single_frame_priority,
            target_shape,
            tuning,
            takeover_composite=takeover_composite,
            takeover_strength=takeover_strength,
        )
        for memmap in active_memmaps:
            memmap.flush()
            memmap._mmap.close()
        active_memmaps.clear()
        composite = np.memmap(
            composite_path,
            dtype=np.float16,
            mode="r+",
            shape=(target_shape[0], target_shape[1], 3),
        )
        total_weight = np.memmap(
            weight_path,
            dtype=np.float16,
            mode="r+",
            shape=target_shape,
        )
        takeover_composite = np.memmap(
            takeover_path,
            dtype=np.uint8,
            mode="r+",
            shape=(target_shape[0], target_shape[1], 3),
        )
        takeover_strength = np.memmap(
            takeover_strength_path,
            dtype=np.uint8,
            mode="r+",
            shape=target_shape,
        )
        active_memmaps.extend([composite, total_weight, takeover_composite, takeover_strength])
        gc.collect()

        working_scale = aligned_frames[0].shape[0] / float(target_shape[0])
        reference_aligned = aligned_frames[reference_index]
        frame_count = len(full_resolution_paths)
        frame_detail_ranges: list[tuple[float, float]] = []
        for frame_index, frame_path in enumerate(full_resolution_paths):
            frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if frame is None:
                raise FocusStackingError(f"無法讀取原始影像：{frame_path.name}")
            if frame.shape[:2] != target_shape:
                raise FocusStackingError("原始影像解析度不一致，無法安全進行全解析度合成。")
            if resolved_frame_metadata is not None:
                frame, _ = normalize_lens_geometry(
                    frame,
                    resolved_frame_metadata[frame_index],
                    lens_context,
                    enabled=resolved_config.enable_lens_undistortion,
                )
            frame_detail_ranges.append(
                _estimate_streaming_detail_range(
                    frame,
                    target_shape,
                    frame_index,
                    reference_index,
                    alignment_metadata[frame_index],
                    working_scale,
                )
            )
            del frame
            gc.collect()
            report(
                44 + int(6 * (frame_index + 1) / frame_count),
                f"calibrating full-resolution detail {frame_index + 1}/{frame_count}",
            )
        shared_detail_range = combine_frame_detail_ranges(frame_detail_ranges)

        for frame_index, frame_path in enumerate(full_resolution_paths):
            frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if frame is None:
                raise FocusStackingError(f"無法讀取原始影像：{frame_path.name}")
            if frame.shape[:2] != target_shape:
                raise FocusStackingError("原始影像解析度不一致，無法安全進行全解析度合成。")
            if resolved_frame_metadata is not None:
                frame, _ = normalize_lens_geometry(
                    frame,
                    resolved_frame_metadata[frame_index],
                    lens_context,
                    enabled=resolved_config.enable_lens_undistortion,
                )

            breathing_confidence = build_breathing_consistency_confidence(
                reference_aligned,
                aligned_frames[frame_index],
                resolve_alignment_scale_delta(alignment_metadata[frame_index]),
            )
            _blend_streaming_full_resolution_frame(
                composite=composite,
                total_weight=total_weight,
                takeover_composite=takeover_composite,
                takeover_strength=takeover_strength,
                frame=frame,
                target_shape=target_shape,
                frame_index=frame_index,
                reference_index=reference_index,
                metadata=alignment_metadata[frame_index],
                working_scale=working_scale,
                selection_mask=selection_masks[frame_index],
                best_map=best_map,
                margin_map=margin_map,
                single_frame_priority=single_frame_priority,
                boundary_map=boundary_map,
                ambiguous_island_mask=ambiguous_island_map,
                breathing_confidence=breathing_confidence,
                detail_range=shared_detail_range,
                tuning=tuning,
                top_k_indices=top_k_indices,
                continuous_depth=(
                    continuous_depth if resolved_config.enable_depth_aware_mesh_warp else None
                ),
                depth_uncertainty=depth_uncertainty,
                frame_focus_coordinate=float(normalized_focus_coordinates[frame_index]),
            )
            composite.flush()
            total_weight.flush()
            takeover_composite.flush()
            takeover_strength.flush()
            del frame, breathing_confidence
            gc.collect()
            report(
                50 + int(40 * (frame_index + 1) / frame_count),
                f"compositing original frame {frame_index + 1}/{frame_count}",
            )

        for core, _, _ in _iter_streaming_regions(target_shape, halo=0):
            top, bottom, left, right = core
            current = composite[top:bottom, left:right].astype(np.float32)
            takeover = takeover_composite[top:bottom, left:right].astype(np.float32)
            strength = np.clip(
                takeover_strength[top:bottom, left:right].astype(np.float32) / 255.0,
                0.0,
                1.0,
            )
            current += (takeover - current) * strength[..., None]
            composite[top:bottom, left:right] = np.clip(current, 0, 255).astype(np.float16)
        composite.flush()
        report(93, "applying accumulated sharp-region takeover")

        del selection_masks, aligned_frames, alignment_metadata, ambiguous_island_map
        gc.collect()
        report(94, "enhancing full-resolution detail")
        enhanced, enhancement_paths = _enhance_streaming_composite(
            composite,
            target_shape,
            resolved_output_path,
            continuous_depth=continuous_depth,
            depth_uncertainty=depth_uncertainty,
            psf_iterations=(
                resolved_config.psf_iterations
                if resolved_config.enable_psf_deconvolution
                else 0
            ),
        )
        active_memmaps.append(enhanced)
        temporary_paths.extend(enhancement_paths)

        report(98, "encoding full-resolution JPEG")
        output_view: np.ndarray = enhanced
        output_height, output_width = target_shape
        if common_valid_crop is not None:
            crop_left, crop_top, crop_right, crop_bottom = scale_crop_rectangle(
                common_valid_crop,
                working_geometry_shape,
                target_shape,
            )
            output_view = enhanced[crop_top:crop_bottom, crop_left:crop_right]
            output_height, output_width = output_view.shape[:2]
        encoded = cv2.imwrite(
            str(resolved_output_path),
            output_view,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(resolved_config.jpeg_quality)],
        )
        if not encoded:
            raise FocusStackingError("無法輸出手機端全解析度合成結果。")
        report(100, "focus stack completed")
        return {
            "width": int(output_width),
            "height": int(output_height),
            "frameCount": int(frame_count),
        }
    except MemoryError as exc:
        raise FocusStackingError("手機可用記憶體不足，無法完成無損品質的全解析度合成。") from exc
    finally:
        for memmap in reversed(active_memmaps):
            try:
                memmap.flush()
            except Exception:
                pass
            try:
                memmap._mmap.close()
            except Exception:
                pass
        active_memmaps.clear()
        gc.collect()
        for temporary_path in temporary_paths:
            _remove_file_if_present(temporary_path)


def _remove_file_if_present(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _iter_streaming_regions(
    target_shape: tuple[int, int],
    tile_size: int = STREAMING_TILE_SIZE,
    halo: int = STREAMING_TILE_HALO,
) -> Iterable[tuple[tuple[int, int, int, int], tuple[int, int, int, int], tuple[slice, slice]]]:
    target_height, target_width = target_shape
    for top in range(0, target_height, tile_size):
        bottom = min(target_height, top + tile_size)
        for left in range(0, target_width, tile_size):
            right = min(target_width, left + tile_size)
            expanded_top = max(0, top - halo)
            expanded_bottom = min(target_height, bottom + halo)
            expanded_left = max(0, left - halo)
            expanded_right = min(target_width, right + halo)
            crop = (
                slice(top - expanded_top, bottom - expanded_top),
                slice(left - expanded_left, right - expanded_left),
            )
            yield (
                (top, bottom, left, right),
                (expanded_top, expanded_bottom, expanded_left, expanded_right),
                crop,
            )


def _sample_streaming_map_region(
    source: np.ndarray,
    target_shape: tuple[int, int],
    region: tuple[int, int, int, int],
    interpolation: int,
) -> np.ndarray:
    map_x, map_y = _build_streaming_resize_maps(source.shape[:2], target_shape, region)
    return _remap_streaming_source(source, map_x, map_y, interpolation)


def _build_streaming_resize_maps(
    source_shape: tuple[int, int],
    target_shape: tuple[int, int],
    region: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    top, bottom, left, right = region
    target_height, target_width = target_shape
    source_height, source_width = source_shape
    source_x = (np.arange(left, right, dtype=np.float32) + 0.5) * source_width / float(target_width) - 0.5
    source_y = (np.arange(top, bottom, dtype=np.float32) + 0.5) * source_height / float(target_height) - 0.5
    map_x = np.tile(source_x[None, :], (bottom - top, 1))
    map_y = np.tile(source_y[:, None], (1, right - left))
    return map_x, map_y


def _remap_streaming_source(
    source: np.ndarray,
    map_x: np.ndarray,
    map_y: np.ndarray,
    interpolation: int,
) -> np.ndarray:
    return cv2.remap(
        source,
        map_x,
        map_y,
        interpolation=interpolation,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _initialize_streaming_composite(
    composite: np.memmap,
    total_weight: np.memmap,
    low_resolution_stacked: np.ndarray,
    selected_union: np.ndarray,
    single_frame_priority: np.ndarray,
    target_shape: tuple[int, int],
    tuning: AdaptiveStackingTuning,
    takeover_composite: np.memmap | None = None,
    takeover_strength: np.memmap | None = None,
) -> None:
    for core, expanded, crop in _iter_streaming_regions(target_shape):
        top, bottom, left, right = core
        map_x, map_y = _build_streaming_resize_maps(
            low_resolution_stacked.shape[:2],
            target_shape,
            expanded,
        )
        base_tile = _remap_streaming_source(
            low_resolution_stacked,
            map_x,
            map_y,
            cv2.INTER_LANCZOS4,
        )
        union_tile = _remap_streaming_source(
            selected_union,
            map_x,
            map_y,
            cv2.INTER_LINEAR,
        ).astype(np.float32)
        priority_tile = _remap_streaming_source(
            single_frame_priority,
            map_x,
            map_y,
            cv2.INTER_LINEAR,
        ).astype(np.float32)
        base_weight = cv2.GaussianBlur(
            np.power(
                np.clip(1.0 - np.maximum(union_tile * 1.22, priority_tile * 1.36), 0.0, 1.0),
                1.8,
            ).astype(np.float32),
            (0, 0),
            max(0.55, tuning.mask_blur_sigma * 0.22),
        )
        base_weight = np.clip(base_weight, 0.00035, 1.0).astype(np.float32)
        base_core = base_tile[crop].astype(np.float16)
        composite[top:bottom, left:right] = base_core
        total_weight[top:bottom, left:right] = base_weight[crop].astype(np.float16)
        if takeover_composite is not None:
            takeover_composite[top:bottom, left:right] = np.clip(base_tile[crop], 0, 255).astype(np.uint8)
        if takeover_strength is not None:
            takeover_strength[top:bottom, left:right] = np.uint8(0)
    composite.flush()
    total_weight.flush()
    if takeover_composite is not None:
        takeover_composite.flush()
    if takeover_strength is not None:
        takeover_strength.flush()


def _build_streaming_destination_grid(
    region: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    top, bottom, left, right = region
    destination_x = np.tile(
        np.arange(left, right, dtype=np.float32)[None, :],
        (bottom - top, 1),
    )
    destination_y = np.tile(
        np.arange(top, bottom, dtype=np.float32)[:, None],
        (1, right - left),
    )
    return destination_x, destination_y


def _transform_streaming_coordinates(
    destination_x: np.ndarray,
    destination_y: np.ndarray,
    warp_matrix: np.ndarray | None,
    alignment_model: str | None,
) -> tuple[np.ndarray, np.ndarray]:
    if warp_matrix is None or alignment_model is None:
        return destination_x, destination_y
    if alignment_model == ALIGNMENT_MODEL_HOMOGRAPHY:
        denominator = (
            warp_matrix[2, 0] * destination_x
            + warp_matrix[2, 1] * destination_y
            + warp_matrix[2, 2]
        )
        denominator = np.where(np.abs(denominator) < 1e-6, 1e-6, denominator)
        source_x = (
            warp_matrix[0, 0] * destination_x
            + warp_matrix[0, 1] * destination_y
            + warp_matrix[0, 2]
        ) / denominator
        source_y = (
            warp_matrix[1, 0] * destination_x
            + warp_matrix[1, 1] * destination_y
            + warp_matrix[1, 2]
        ) / denominator
        return source_x.astype(np.float32), source_y.astype(np.float32)
    source_x = (
        warp_matrix[0, 0] * destination_x
        + warp_matrix[0, 1] * destination_y
        + warp_matrix[0, 2]
    )
    source_y = (
        warp_matrix[1, 0] * destination_x
        + warp_matrix[1, 1] * destination_y
        + warp_matrix[1, 2]
    )
    return source_x.astype(np.float32), source_y.astype(np.float32)


def _align_full_resolution_frame_region(
    frame: np.ndarray,
    target_shape: tuple[int, int],
    region: tuple[int, int, int, int],
    frame_index: int,
    reference_index: int,
    metadata: FrameAlignmentMetadata,
    working_scale: float,
    continuous_depth: np.ndarray | None = None,
    depth_uncertainty: np.ndarray | None = None,
    frame_focus_coordinate: float | None = None,
) -> np.ndarray:
    destination_x, destination_y = _build_streaming_destination_grid(region)
    warp_matrix: np.ndarray | None = None
    alignment_model: str | None = None
    resolved_warp = metadata.calibrated_warp_matrix
    if resolved_warp is None:
        resolved_warp = metadata.warp_matrix
    if frame_index != reference_index and resolved_warp is not None and metadata.alignment_model is not None:
        alignment_model = metadata.alignment_model
        warp_matrix = rescale_alignment_warp(
            resolved_warp,
            working_scale,
            alignment_model,
        )

    base_x, base_y = _transform_streaming_coordinates(
        destination_x,
        destination_y,
        warp_matrix,
        alignment_model,
    )
    if frame.shape[:2] != target_shape:
        base_x *= frame.shape[1] / float(target_shape[1])
        base_y *= frame.shape[0] / float(target_shape[0])
    base_tile = cv2.remap(
        frame,
        base_x,
        base_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=(cv2.BORDER_CONSTANT if metadata.enforce_validity else cv2.BORDER_REFLECT),
        borderValue=0,
    )
    radial_coefficients = (
        metadata.calibrated_radial_coefficients
        if metadata.calibrated_radial_coefficients is not None
        else metadata.focus_radial_coefficients
    )
    if (
        metadata.local_flow is None
        and radial_coefficients is None
    ):
        return base_tile

    flow_tile = np.zeros((*destination_x.shape, 2), dtype=np.float32)
    target_center_x = (target_shape[1] - 1) * 0.5
    target_center_y = (target_shape[0] - 1) * 0.5
    if radial_coefficients is not None:
        delta_x = destination_x - target_center_x
        delta_y = destination_y - target_center_y
        radius_squared = (
            np.square(delta_x / max(1.0, target_center_x))
            + np.square(delta_y / max(1.0, target_center_y))
        )
        radial_scale = (
            float(radial_coefficients[0]) * radius_squared
            + float(radial_coefficients[1]) * np.square(radius_squared)
        )
        flow_tile[..., 0] = delta_x * radial_scale
        flow_tile[..., 1] = delta_y * radial_scale
    flow_map_x = flow_map_y = None
    if metadata.local_flow is not None:
        flow_map_x, flow_map_y = _build_streaming_resize_maps(
            metadata.local_flow.shape[:2],
            target_shape,
            region,
        )
        local_flow_tile = _remap_streaming_source(
            metadata.local_flow,
            flow_map_x,
            flow_map_y,
            cv2.INTER_LINEAR,
        ).astype(np.float32)
        local_flow_tile[..., 0] *= target_shape[1] / float(metadata.local_flow.shape[1])
        local_flow_tile[..., 1] *= target_shape[0] / float(metadata.local_flow.shape[0])
    else:
        local_flow_tile = np.zeros_like(flow_tile)
    if continuous_depth is not None:
        mesh_width = max(3, int(np.ceil(flow_tile.shape[1] / 56.0)))
        mesh_height = max(3, int(np.ceil(flow_tile.shape[0] / 56.0)))
        mesh_flow = cv2.resize(
            cv2.resize(local_flow_tile, (mesh_width, mesh_height), interpolation=cv2.INTER_AREA),
            (local_flow_tile.shape[1], local_flow_tile.shape[0]),
            interpolation=cv2.INTER_CUBIC,
        ).astype(np.float32)
        local_flow_tile = local_flow_tile * 0.76 + mesh_flow * 0.24
    if metadata.local_blend_mask is not None and flow_map_x is not None and flow_map_y is not None:
        blend_mask = _remap_streaming_source(
            metadata.local_blend_mask,
            flow_map_x,
            flow_map_y,
            cv2.INTER_LINEAR,
        ).astype(np.float32)
        blend_mask = cv2.GaussianBlur(np.clip(blend_mask, 0.0, 1.0), (0, 0), 0.65)
    else:
        blend_mask = np.zeros(destination_x.shape, dtype=np.float32)
    if continuous_depth is not None and frame_focus_coordinate is not None:
        depth_tile = _sample_streaming_map_region(
            continuous_depth,
            target_shape,
            region,
            cv2.INTER_LINEAR,
        )
        depth_support = np.exp(
            -np.square(np.abs(depth_tile - float(frame_focus_coordinate)) / 0.16)
        ).astype(np.float32)
        if depth_uncertainty is not None:
            uncertainty_tile = _sample_streaming_map_region(
                depth_uncertainty,
                target_shape,
                region,
                cv2.INTER_LINEAR,
            )
            depth_support = np.maximum(
                depth_support,
                np.clip(uncertainty_tile * 0.28, 0.0, 0.28),
            )
        blend_mask *= cv2.GaussianBlur(depth_support, (0, 0), 0.8)
    radial_x, radial_y = _transform_streaming_coordinates(
        destination_x + flow_tile[..., 0],
        destination_y + flow_tile[..., 1],
        warp_matrix,
        alignment_model,
    )
    if frame.shape[:2] != target_shape:
        radial_x *= frame.shape[1] / float(target_shape[1])
        radial_y *= frame.shape[0] / float(target_shape[0])
    radial_tile = (
        cv2.remap(
            frame,
            radial_x,
            radial_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=(cv2.BORDER_CONSTANT if metadata.enforce_validity else cv2.BORDER_REFLECT),
            borderValue=0,
        )
        if radial_coefficients is not None
        else base_tile
    )
    if metadata.local_flow is None or float(np.mean(blend_mask)) < 0.005:
        return radial_tile

    local_x, local_y = _transform_streaming_coordinates(
        destination_x + flow_tile[..., 0] + local_flow_tile[..., 0],
        destination_y + flow_tile[..., 1] + local_flow_tile[..., 1],
        warp_matrix,
        alignment_model,
    )
    if frame.shape[:2] != target_shape:
        local_x *= frame.shape[1] / float(target_shape[1])
        local_y *= frame.shape[0] / float(target_shape[0])
    local_tile = cv2.remap(
        frame,
        local_x,
        local_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=(cv2.BORDER_CONSTANT if metadata.enforce_validity else cv2.BORDER_REFLECT),
        borderValue=0,
    )
    return blend_images(radial_tile, local_tile, blend_mask)


def _estimate_streaming_detail_range(
    frame: np.ndarray,
    target_shape: tuple[int, int],
    frame_index: int,
    reference_index: int,
    metadata: FrameAlignmentMetadata,
    working_scale: float,
) -> tuple[float, float]:
    samples: list[np.ndarray] = []
    regions = list(_iter_streaming_regions(target_shape))
    sample_count = min(12, len(regions))
    sampled_indices = np.linspace(0, max(0, len(regions) - 1), sample_count, dtype=np.int32)
    for region_index in np.unique(sampled_indices):
        _, expanded, crop = regions[int(region_index)]
        aligned_tile = _align_full_resolution_frame_region(
            frame,
            target_shape,
            expanded,
            frame_index,
            reference_index,
            metadata,
            working_scale,
        )
        detail_tile = compute_alignment_detail_map(build_alignment_gray(aligned_tile))[crop]
        samples.append(
            detail_tile[
                ::STREAMING_DETAIL_SAMPLE_STRIDE,
                ::STREAMING_DETAIL_SAMPLE_STRIDE,
            ].reshape(-1)
        )
    sample_values = np.concatenate(samples) if samples else np.zeros(1, dtype=np.float32)
    detail_low = float(np.percentile(sample_values, 50))
    detail_high = max(detail_low + 1e-6, float(np.percentile(sample_values, 95)))
    return detail_low, detail_high


def combine_frame_detail_ranges(
    detail_ranges: Iterable[tuple[float, float]],
) -> tuple[float, float]:
    ranges = list(detail_ranges)
    if not ranges:
        return 0.0, 1.0
    detail_low = float(np.median([value[0] for value in ranges]))
    detail_high = max(
        detail_low + 1e-6,
        float(np.median([value[1] for value in ranges])),
    )
    return detail_low, detail_high


def estimate_unaligned_frame_detail_range(frame: np.ndarray) -> tuple[float, float]:
    samples: list[np.ndarray] = []
    regions = list(_iter_streaming_regions(frame.shape[:2], halo=0))
    sample_count = min(12, len(regions))
    sampled_indices = np.linspace(0, max(0, len(regions) - 1), sample_count, dtype=np.int32)
    for region_index in np.unique(sampled_indices):
        core, _, _ = regions[int(region_index)]
        top, bottom, left, right = core
        detail_tile = compute_alignment_detail_map(
            build_alignment_gray(frame[top:bottom, left:right])
        )
        samples.append(
            detail_tile[
                ::STREAMING_DETAIL_SAMPLE_STRIDE,
                ::STREAMING_DETAIL_SAMPLE_STRIDE,
            ].reshape(-1)
        )
    sample_values = np.concatenate(samples) if samples else np.zeros(1, dtype=np.float32)
    detail_low = float(np.percentile(sample_values, 50))
    detail_high = max(detail_low + 1e-6, float(np.percentile(sample_values, 95)))
    return detail_low, detail_high


def _blend_streaming_full_resolution_frame(
    composite: np.memmap,
    total_weight: np.memmap,
    takeover_composite: np.memmap,
    takeover_strength: np.memmap,
    frame: np.ndarray,
    target_shape: tuple[int, int],
    frame_index: int,
    reference_index: int,
    metadata: FrameAlignmentMetadata,
    working_scale: float,
    selection_mask: np.ndarray,
    best_map: np.ndarray,
    margin_map: np.ndarray,
    single_frame_priority: np.ndarray,
    boundary_map: np.ndarray,
    ambiguous_island_mask: np.ndarray,
    breathing_confidence: np.ndarray,
    detail_range: tuple[float, float],
    tuning: AdaptiveStackingTuning,
    top_k_indices: np.ndarray | None = None,
    continuous_depth: np.ndarray | None = None,
    depth_uncertainty: np.ndarray | None = None,
    frame_focus_coordinate: float | None = None,
) -> None:
    for core, expanded, crop in _iter_streaming_regions(target_shape):
        top, bottom, left, right = core
        aligned_tile = _align_full_resolution_frame_region(
            frame,
            target_shape,
            expanded,
            frame_index,
            reference_index,
            metadata,
            working_scale,
            continuous_depth=continuous_depth,
            depth_uncertainty=depth_uncertainty,
            frame_focus_coordinate=frame_focus_coordinate,
        )
        low_map_x, low_map_y = _build_streaming_resize_maps(
            selection_mask.shape[:2],
            target_shape,
            expanded,
        )
        selection_tile = _remap_streaming_source(
            selection_mask,
            low_map_x,
            low_map_y,
            cv2.INTER_LINEAR,
        ).astype(np.float32)
        if metadata.validity_mask is not None:
            validity_tile = _sample_streaming_map_region(
                metadata.validity_mask,
                target_shape,
                expanded,
                cv2.INTER_LINEAR,
            ).astype(np.float32)
            validity_tile = np.clip(validity_tile, 0.0, 1.0)
            selection_tile *= validity_tile
        else:
            validity_tile = np.ones(selection_tile.shape, dtype=np.float32)
        winner_tile = _remap_streaming_source(
            best_map,
            low_map_x,
            low_map_y,
            cv2.INTER_NEAREST,
        ).astype(np.uint8) == frame_index
        margin_tile = _remap_streaming_source(
            margin_map,
            low_map_x,
            low_map_y,
            cv2.INTER_LINEAR,
        ).astype(np.float32)
        priority_tile = _remap_streaming_source(
            single_frame_priority,
            low_map_x,
            low_map_y,
            cv2.INTER_LINEAR,
        ).astype(np.float32)
        boundary_tile = _remap_streaming_source(
            boundary_map,
            low_map_x,
            low_map_y,
            cv2.INTER_LINEAR,
        ).astype(np.float32)
        boundary_tile = cv2.GaussianBlur(
            boundary_tile,
            (0, 0),
            max(0.9, tuning.mask_blur_sigma * 0.46),
        )
        ambiguous_island_tile = _remap_streaming_source(
            ambiguous_island_mask,
            low_map_x,
            low_map_y,
            cv2.INTER_LINEAR,
        ).astype(np.float32)
        breathing_tile = _remap_streaming_source(
            breathing_confidence,
            low_map_x,
            low_map_y,
            cv2.INTER_LINEAR,
        ).astype(np.float32)
        top_k_candidate_tile: np.ndarray | None = None
        if top_k_indices is not None:
            top_k_candidate_tile = np.zeros(winner_tile.shape, dtype=np.float32)
            for candidate_rank in range(top_k_indices.shape[0]):
                candidate_tile = _remap_streaming_source(
                    top_k_indices[candidate_rank],
                    low_map_x,
                    low_map_y,
                    cv2.INTER_NEAREST,
                ).astype(np.uint8)
                top_k_candidate_tile = np.maximum(
                    top_k_candidate_tile,
                    (candidate_tile == frame_index).astype(np.float32),
                )
        uncertainty_tile = None
        if depth_uncertainty is not None:
            uncertainty_tile = _remap_streaming_source(
                depth_uncertainty,
                low_map_x,
                low_map_y,
                cv2.INTER_LINEAR,
            ).astype(np.float32)
        detail_weight, winner_take_mask, hard_replace_mask = build_high_resolution_detail_weight(
            aligned_tile,
            selection_tile,
            winner_tile,
            margin_tile,
            priority_tile,
            boundary_tile,
            breathing_tile,
            detail_range=detail_range,
            full_resolution_shape=target_shape,
            ambiguous_island_mask=ambiguous_island_tile,
            top_k_candidate_mask=top_k_candidate_tile,
            depth_uncertainty=uncertainty_tile,
        )
        detail_weight *= validity_tile
        winner_take_mask *= validity_tile
        hard_replace_mask *= validity_tile

        aligned_core = aligned_tile[crop].astype(np.float32)
        current = composite[top:bottom, left:right].astype(np.float32)
        weighted_detail = np.clip(detail_weight[crop] * 1.68, 0.0, 2.45).astype(np.float32)
        previous_weight = total_weight[top:bottom, left:right].astype(np.float32)
        updated_weight = np.maximum(previous_weight + weighted_detail, 1e-6)
        alpha = weighted_detail / updated_weight
        current += (aligned_core - current) * alpha[..., None]
        total_weight[top:bottom, left:right] = updated_weight.astype(np.float16)
        composite[top:bottom, left:right] = np.clip(current, 0, 255).astype(np.float16)

        winner_core = np.clip(winner_take_mask[crop], 0.0, 1.0).astype(np.float32)
        hard_core = np.clip(hard_replace_mask[crop], 0.0, 1.0).astype(np.float32)
        takeover_blend = 1.0 - (1.0 - winner_core) * (1.0 - hard_core)
        takeover_apply = 1.0 - (1.0 - winner_core * 0.9) * (1.0 - hard_core)
        previous_takeover_strength = takeover_strength[top:bottom, left:right].astype(np.float32) / 255.0
        takeover_update, updated_takeover_strength = build_confidence_ordered_takeover_update(
            previous_takeover_strength,
            takeover_apply,
        )
        takeover_current = takeover_composite[top:bottom, left:right].astype(np.float32)
        takeover_current += (
            aligned_core - takeover_current
        ) * np.minimum(takeover_blend, takeover_update)[..., None]
        takeover_composite[top:bottom, left:right] = np.clip(takeover_current, 0, 255).astype(np.uint8)
        takeover_strength[top:bottom, left:right] = np.clip(
            updated_takeover_strength * 255.0,
            0.0,
            255.0,
        ).astype(np.uint8)


def build_confidence_ordered_takeover_update(
    previous_strength: np.ndarray,
    candidate_strength: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    previous = np.clip(previous_strength, 0.0, 1.0).astype(np.float32)
    candidate = np.clip(candidate_strength, 0.0, 1.0).astype(np.float32)
    advantage = candidate - previous
    update = np.clip((advantage - 0.006) / 0.065, 0.0, 1.0).astype(np.float32)
    first_source = (previous <= 1.0 / 255.0) & (candidate > previous + 1.0 / 255.0)
    update[first_source] = 1.0
    update[advantage <= 1.0 / 255.0] = 0.0
    return update, np.maximum(previous, candidate).astype(np.float32)


def _enhance_streaming_composite(
    composite: np.memmap,
    target_shape: tuple[int, int],
    output_path: Path,
    continuous_depth: np.ndarray | None = None,
    depth_uncertainty: np.ndarray | None = None,
    psf_iterations: int = 0,
) -> tuple[np.memmap, list[Path]]:
    uint8_path = output_path.with_suffix(output_path.suffix + ".contrast.u8")
    enhanced_path = output_path.with_suffix(output_path.suffix + ".enhanced.u8")
    _remove_file_if_present(uint8_path)
    _remove_file_if_present(enhanced_path)
    uint8_image = np.memmap(uint8_path, dtype=np.uint8, mode="w+", shape=(*target_shape, 3))
    for core, _, _ in _iter_streaming_regions(target_shape, halo=0):
        top, bottom, left, right = core
        uint8_image[top:bottom, left:right] = np.clip(
            composite[top:bottom, left:right],
            0,
            255,
        ).astype(np.uint8)
    uint8_image.flush()

    height, width = target_shape
    tile_extent = int(np.clip(round(max(height, width) / 420.0), 8, 16))
    lab_image = cv2.cvtColor(uint8_image, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(tile_extent, tile_extent))
    lab_image[..., 0] = clahe.apply(lab_image[..., 0])
    contrast_boosted = cv2.cvtColor(lab_image, cv2.COLOR_LAB2BGR)
    uint8_image[:] = contrast_boosted
    uint8_image.flush()
    del lab_image, contrast_boosted
    gc.collect()

    detail_samples: list[np.ndarray] = []
    for _, expanded, crop in _iter_streaming_regions(target_shape):
        tile = np.asarray(uint8_image[expanded[0]:expanded[1], expanded[2]:expanded[3]])
        detail = compute_alignment_detail_map(build_alignment_gray(tile))[crop]
        detail_samples.append(
            detail[
                ::STREAMING_DETAIL_SAMPLE_STRIDE,
                ::STREAMING_DETAIL_SAMPLE_STRIDE,
            ].reshape(-1)
        )
    sampled_detail = np.concatenate(detail_samples) if detail_samples else np.zeros(1, dtype=np.float32)
    detail_floor = float(np.percentile(sampled_detail, 48))
    detail_ceiling = max(detail_floor + 1e-6, float(np.percentile(sampled_detail, 94)))
    del detail_samples, sampled_detail

    enhanced = np.memmap(enhanced_path, dtype=np.uint8, mode="w+", shape=(*target_shape, 3))
    for core, expanded, crop in _iter_streaming_regions(target_shape):
        top, bottom, left, right = core
        tile = np.asarray(uint8_image[expanded[0]:expanded[1], expanded[2]:expanded[3]]).copy()
        if psf_iterations > 0:
            depth_tile = (
                _sample_streaming_map_region(
                    continuous_depth,
                    target_shape,
                    expanded,
                    cv2.INTER_LINEAR,
                )
                if continuous_depth is not None
                else None
            )
            uncertainty_tile = (
                _sample_streaming_map_region(
                    depth_uncertainty,
                    target_shape,
                    expanded,
                    cv2.INTER_LINEAR,
                )
                if depth_uncertainty is not None
                else None
            )
            tile = psf_deconvolve_luminance(
                tile,
                continuous_depth=depth_tile,
                uncertainty=uncertainty_tile,
                iterations=psf_iterations,
            )
        tile_float = tile.astype(np.float32)
        detail_map = compute_alignment_detail_map(build_alignment_gray(tile))
        detail_confidence = np.clip(
            (detail_map - detail_floor) / (detail_ceiling - detail_floor),
            0.0,
            1.0,
        )
        detail_confidence = cv2.GaussianBlur(detail_confidence.astype(np.float32), (0, 0), 1.1)
        fine_blur = cv2.GaussianBlur(tile_float, (0, 0), 0.85)
        medium_blur = cv2.GaussianBlur(tile_float, (0, 0), 1.85)
        sharpened = (
            tile_float
            + (tile_float - fine_blur) * (0.16 + detail_confidence * 0.08)[..., None]
            + (tile_float - medium_blur) * (0.07 + detail_confidence * 0.05)[..., None]
        )
        blend_strength = np.clip(0.42 + detail_confidence * 0.58, 0.0, 1.0).astype(np.float32)
        enhanced_tile = tile_float * (1.0 - blend_strength[..., None]) + sharpened * blend_strength[..., None]
        enhanced[top:bottom, left:right] = np.clip(enhanced_tile[crop], 0, 255).astype(np.uint8)
    enhanced.flush()
    del uint8_image
    gc.collect()
    return enhanced, [uint8_path, enhanced_path]


def _richardson_lucy_channel(
    observed: np.ndarray,
    sigma: float,
    iterations: int,
) -> np.ndarray:
    estimate = np.clip(observed.astype(np.float32), 0.0, 1.0).copy()
    observed_float = np.clip(observed.astype(np.float32), 0.0, 1.0)
    for _ in range(max(0, iterations)):
        reblurred = cv2.GaussianBlur(estimate, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
        relative_blur = observed_float / np.maximum(reblurred, 2.0 / 255.0)
        correction = cv2.GaussianBlur(relative_blur, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
        estimate = np.clip(estimate * correction, 0.0, 1.0)
    return estimate.astype(np.float32)


def psf_deconvolve_luminance(
    image: np.ndarray,
    continuous_depth: np.ndarray | None = None,
    uncertainty: np.ndarray | None = None,
    iterations: int = 2,
) -> np.ndarray:
    """Apply conservative spatially varying PSF inversion to luminance only."""
    if iterations <= 0 or min(image.shape[:2]) < 8:
        return image.copy()
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    observed = ycrcb[..., 0].astype(np.float32) / 255.0
    mild = _richardson_lucy_channel(observed, sigma=0.62, iterations=iterations)
    stronger = _richardson_lucy_channel(observed, sigma=0.88, iterations=iterations)

    if continuous_depth is None:
        psf_mix = np.zeros(observed.shape, dtype=np.float32)
    else:
        depth_float = np.clip(continuous_depth.astype(np.float32), 0.0, 1.0)
        gradient_x = cv2.Sobel(depth_float, cv2.CV_32F, 1, 0, ksize=3)
        gradient_y = cv2.Sobel(depth_float, cv2.CV_32F, 0, 1, ksize=3)
        depth_gradient = cv2.GaussianBlur(cv2.magnitude(gradient_x, gradient_y), (0, 0), 0.8)
        psf_mix = np.clip(depth_gradient / 0.18, 0.0, 1.0).astype(np.float32)
    restored = mild * (1.0 - psf_mix) + stronger * psf_mix

    detail = compute_alignment_detail_map(observed)
    detail_low = float(np.percentile(detail, 35))
    detail_high = max(detail_low + 1e-6, float(np.percentile(detail, 92)))
    detail_gate = np.clip((detail - detail_low) / (detail_high - detail_low), 0.0, 1.0)
    detail_gate = cv2.GaussianBlur(detail_gate.astype(np.float32), (0, 0), 0.75)
    if uncertainty is None:
        confidence_gate = np.ones(observed.shape, dtype=np.float32)
    else:
        confidence_gate = np.clip(1.0 - uncertainty.astype(np.float32) * 0.78, 0.12, 1.0)
    blend_strength = np.clip(
        (0.16 + detail_gate * 0.30) * confidence_gate * (1.0 - psf_mix * 0.22),
        0.0,
        0.46,
    ).astype(np.float32)
    output_y = observed + (restored - observed) * blend_strength
    ycrcb[..., 0] = np.clip(output_y * 255.0, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def render_aligned_frame_stack(
    aligned_frames: list[np.ndarray],
    stacking_mode: str,
    adaptive_tuning: AdaptiveStackingTuning,
) -> np.ndarray:
    images = np.stack(aligned_frames, axis=0)
    focus_maps = np.stack([focus_measure(frame) for frame in aligned_frames], axis=0).astype(np.float32)
    decision_maps = build_selection_score_maps(images, focus_maps)
    focus_stats = compute_focus_statistics(decision_maps)
    if stacking_mode == STACKING_MODE_B:
        return render_mode_b_stack(images, decision_maps, focus_stats, adaptive_tuning)
    legacy_best_map = build_focus_decision_map(
        decision_maps,
        adaptive_tuning,
        focus_stats=focus_stats,
    )
    focus_volume = build_focus_volume(
        decision_maps,
        aligned_frames[len(aligned_frames) // 2],
        top_k=min(3, len(aligned_frames)),
    )
    best_map = merge_focus_volume_with_legacy_winners(
        legacy_best_map,
        focus_stats[2],
        focus_volume,
        adaptive_tuning,
    )
    return render_mode_a_stack(
        images,
        decision_maps,
        focus_stats,
        adaptive_tuning,
        best_map_override=best_map,
    )


def should_use_segmented_pipeline(
    frame_count: int,
    image_shape: tuple[int, int],
    tuning: AdaptiveStackingTuning,
    segmentation_depth: int,
) -> bool:
    if segmentation_depth >= SEGMENTED_PIPELINE_MAX_DEPTH or frame_count < 2:
        return False
    estimated_working_set_mb = estimate_direct_stack_working_set_mb(image_shape, frame_count, tuning)
    return frame_count >= SEGMENTED_PIPELINE_THRESHOLD or estimated_working_set_mb >= SEGMENTED_PIPELINE_MEMORY_TRIGGER_MB


def estimate_direct_stack_working_set_mb(
    image_shape: tuple[int, int],
    frame_count: int,
    tuning: AdaptiveStackingTuning,
) -> float:
    height, width = image_shape
    pixel_count = float(height * width)
    frame_bytes = pixel_count * frame_count * 3.0
    focus_bytes = pixel_count * frame_count * 4.0
    decision_bytes = pixel_count * frame_count * 4.0
    weight_bytes = pixel_count * frame_count * 4.0
    pyramid_multiplier = 1.0 + max(1, tuning.blend_pyramid_levels) * 0.12
    estimated_total = (frame_bytes + focus_bytes + decision_bytes + weight_bytes) * pyramid_multiplier
    return estimated_total / (1024.0 * 1024.0)


def stack_frames_segmented(
    normalized_frames: list[np.ndarray],
    config: StackingConfig,
    segmentation_depth: int,
) -> np.ndarray:
    chunk_size, chunk_overlap = resolve_segment_chunk_plan(len(normalized_frames))
    chunk_ranges = build_segment_ranges(len(normalized_frames), chunk_size, chunk_overlap)
    if len(chunk_ranges) <= 1:
        raise FocusStackingError("高張數分段合成未能建立有效分段，請稍微減少張數後重試。")

    segment_results: list[np.ndarray] = []
    for start_index, end_index in chunk_ranges:
        chunk_frames = normalized_frames[start_index:end_index]
        if len(chunk_frames) < 2:
            continue
        segment_results.append(
            stack_frames_internal(
                chunk_frames,
                config,
                segmentation_depth=segmentation_depth + 1,
            )
        )

    if len(segment_results) < 2:
        raise FocusStackingError("高張數分段合成沒有取得足夠的中繼結果，請稍微縮小焦距範圍或減少張數。")

    return stack_frames_internal(
        segment_results,
        config,
        segmentation_depth=segmentation_depth + 1,
    )


def resolve_segment_chunk_plan(frame_count: int) -> tuple[int, int]:
    if frame_count >= 48:
        return 14, 4
    if frame_count >= 36:
        return 12, 3
    return 10, 2


def build_segment_ranges(frame_count: int, chunk_size: int, chunk_overlap: int) -> list[tuple[int, int]]:
    step = max(2, chunk_size - chunk_overlap)
    ranges: list[tuple[int, int]] = []
    start_index = 0
    while start_index < frame_count:
        end_index = min(frame_count, start_index + chunk_size)
        if ranges and end_index - start_index < max(2, chunk_size // 2):
            previous_start, _ = ranges[-1]
            ranges[-1] = (previous_start, frame_count)
            break
        ranges.append((start_index, end_index))
        if end_index >= frame_count:
            break
        start_index += step
    return ranges


def resolve_effective_output_edge(max_output_edge: int, frame_count: int) -> int:
    if frame_count >= 48:
        return min(max_output_edge, 1024)
    if frame_count >= 32:
        return min(max_output_edge, 1080)
    if frame_count >= 21:
        return min(max_output_edge, 1152)
    return max_output_edge


def decode_image(raw_bytes: bytes) -> np.ndarray:
    data = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise FocusStackingError("其中一張影像無法解碼，請重新拍攝。")
    return image


def _coerce_optional_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        resolved = float(value)
    except (TypeError, ValueError):
        return None
    return resolved if np.isfinite(resolved) else None


def _coerce_optional_int(value: object) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _coerce_float_tuple(value: object, length: int) -> tuple[float, ...] | None:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        return None
    resolved = tuple(float(item) for item in value)
    if not all(np.isfinite(item) for item in resolved):
        return None
    return resolved


def _coerce_rect(value: object) -> tuple[int, int, int, int] | None:
    if isinstance(value, dict):
        values = [value.get(key) for key in ("left", "top", "right", "bottom")]
    elif isinstance(value, (list, tuple)) and len(value) == 4:
        values = list(value)
    else:
        return None
    try:
        rect = tuple(int(item) for item in values)
    except (TypeError, ValueError):
        return None
    if rect[2] <= rect[0] or rect[3] <= rect[1]:
        return None
    return rect


def frame_capture_metadata_from_dict(
    payload: dict[str, object],
    capture_order: int = 0,
) -> FrameCaptureMetadata:
    camera = payload.get("camera") if isinstance(payload.get("camera"), dict) else {}
    lens = payload.get("lens") if isinstance(payload.get("lens"), dict) else {}
    sensor = payload.get("sensor") if isinstance(payload.get("sensor"), dict) else {}
    exposure = payload.get("exposure") if isinstance(payload.get("exposure"), dict) else {}
    white_balance = payload.get("whiteBalance") if isinstance(payload.get("whiteBalance"), dict) else {}
    geometry = payload.get("geometry") if isinstance(payload.get("geometry"), dict) else {}
    requested_focus = payload.get("requestedFocusDiopters")
    actual_focus = payload.get("actualFocusDiopters", requested_focus)
    return FrameCaptureMetadata(
        capture_order=int(payload.get("captureOrder", capture_order)),
        logical_camera_id=str(camera.get("logicalCameraId") or payload.get("logicalCameraId") or "") or None,
        physical_camera_id=str(camera.get("physicalCameraId") or payload.get("physicalCameraId") or "") or None,
        requested_focus_diopters=_coerce_optional_float(requested_focus),
        actual_focus_diopters=_coerce_optional_float(actual_focus),
        focal_length_mm=_coerce_optional_float(lens.get("focalLengthMm", payload.get("focalLengthMm"))),
        zoom_ratio=_coerce_optional_float(geometry.get("zoomRatio", payload.get("zoomRatio"))),
        crop_region=_coerce_rect(geometry.get("cropRegion", payload.get("cropRegion"))),
        intrinsic_calibration=_coerce_float_tuple(
            lens.get("intrinsicCalibration", payload.get("intrinsicCalibration")),
            5,
        ),
        distortion=_coerce_float_tuple(lens.get("distortion", payload.get("distortion")), 5),
        pose_rotation=_coerce_float_tuple(lens.get("poseRotation", payload.get("poseRotation")), 4),
        pose_translation=_coerce_float_tuple(lens.get("poseTranslation", payload.get("poseTranslation")), 3),
        active_array=_coerce_rect(sensor.get("activeArray", payload.get("activeArray"))),
        pre_correction_active_array=_coerce_rect(
            sensor.get("preCorrectionActiveArray", payload.get("preCorrectionActiveArray"))
        ),
        distortion_correction_mode=_coerce_optional_int(
            geometry.get("distortionCorrectionMode", payload.get("distortionCorrectionMode"))
        ),
        focus_distance_calibration=_coerce_optional_int(
            lens.get("focusDistanceCalibration", payload.get("focusDistanceCalibration"))
        ),
        lens_state=_coerce_optional_int(lens.get("state", payload.get("lensState"))),
        exposure_time_ns=_coerce_optional_int(exposure.get("timeNs", payload.get("exposureTimeNs"))),
        sensitivity_iso=_coerce_optional_int(exposure.get("sensitivityIso", payload.get("sensitivityIso"))),
        ae_locked=(
            bool(exposure.get("locked", payload.get("aeLocked")))
            if exposure.get("locked", payload.get("aeLocked")) is not None
            else None
        ),
        ae_state=_coerce_optional_int(exposure.get("aeState", payload.get("aeState"))),
        awb_mode=_coerce_optional_int(white_balance.get("mode", payload.get("awbMode"))),
        awb_locked=(
            bool(white_balance.get("locked", payload.get("awbLocked")))
            if white_balance.get("locked", payload.get("awbLocked")) is not None
            else None
        ),
        awb_state=_coerce_optional_int(white_balance.get("state", payload.get("awbState"))),
        awb_gains=_coerce_float_tuple(white_balance.get("gains", payload.get("awbGains")), 4),
        sensor_timestamp_ns=_coerce_optional_int(sensor.get("timestampNs", payload.get("sensorTimestampNs"))),
        jpeg_orientation_degrees=int(
            geometry.get("jpegOrientationDegrees", payload.get("jpegOrientationDegrees", 0)) or 0
        ) % 360,
    )


def normalize_frame_capture_metadata(
    values: Iterable[FrameCaptureMetadata | dict[str, object]] | None,
    frame_count: int,
) -> list[FrameCaptureMetadata] | None:
    if values is None:
        return None
    normalized: list[FrameCaptureMetadata] = []
    for index, value in enumerate(values):
        if isinstance(value, FrameCaptureMetadata):
            normalized.append(value)
        elif isinstance(value, dict):
            normalized.append(frame_capture_metadata_from_dict(value, capture_order=index))
        else:
            raise FocusStackingError("每幀鏡頭資料的格式無法辨識。")
    if len(normalized) != frame_count:
        raise FocusStackingError("每幀鏡頭資料數量必須與影像張數一致。")
    return normalized


def validate_locked_lens_metadata(
    metadata: list[FrameCaptureMetadata],
    strict: bool = False,
) -> None:
    if not metadata:
        return
    physical_ids = [item.physical_camera_id for item in metadata if item.physical_camera_id]
    if strict and len(physical_ids) != len(metadata):
        raise FocusStackingError("Manifest v3 缺少 physical camera ID，無法保證同一鏡頭。")
    if len(set(physical_ids)) > 1:
        raise FocusStackingError("拍攝期間偵測到實體鏡頭切換，已中止本次合成。")

    focal_lengths = [item.focal_length_mm for item in metadata if item.focal_length_mm is not None]
    if strict and len(focal_lengths) != len(metadata):
        raise FocusStackingError("Manifest v3 缺少逐幀實測焦段。")
    if focal_lengths:
        focal_median = float(np.median(np.asarray(focal_lengths, dtype=np.float32)))
        focal_tolerance = max(0.02, focal_median * 0.005)
        if max(abs(value - focal_median) for value in focal_lengths) > focal_tolerance:
            raise FocusStackingError("拍攝期間焦段發生變化，已中止本次合成。")

    zoom_ratios = [item.zoom_ratio for item in metadata if item.zoom_ratio is not None]
    if strict and len(zoom_ratios) != len(metadata):
        raise FocusStackingError("Manifest v3 缺少逐幀 zoom ratio。")
    if zoom_ratios and max(zoom_ratios) - min(zoom_ratios) > 0.002:
        raise FocusStackingError("拍攝期間 zoom ratio 發生變化，已中止本次合成。")

    crop_regions = [item.crop_region for item in metadata if item.crop_region is not None]
    if strict and len(crop_regions) != len(metadata):
        raise FocusStackingError("Manifest v3 缺少逐幀 sensor crop region。")
    if crop_regions:
        reference_crop = np.asarray(crop_regions[0], dtype=np.int32)
        if any(np.max(np.abs(np.asarray(value, dtype=np.int32) - reference_crop)) > 2 for value in crop_regions[1:]):
            raise FocusStackingError("拍攝期間 sensor crop region 發生變化，已中止本次合成。")

    if strict:
        timestamps = [item.sensor_timestamp_ns for item in metadata]
        if any(value is None for value in timestamps):
            raise FocusStackingError("Manifest v3 缺少逐幀 sensor timestamp。")
        resolved_timestamps = [int(value) for value in timestamps if value is not None]
        if any(current <= previous for previous, current in zip(resolved_timestamps, resolved_timestamps[1:])):
            raise FocusStackingError("逐幀 sensor timestamp 並非嚴格遞增。")
        if any(item.lens_state != 0 for item in metadata):
            raise FocusStackingError("其中一張照片拍攝時鏡頭尚未 stationary，已拒絕合成。")
        if any(item.actual_focus_diopters is None for item in metadata):
            raise FocusStackingError("Manifest v3 缺少實測 focus distance。")
        if any(item.exposure_time_ns is None or item.sensitivity_iso is None for item in metadata):
            raise FocusStackingError("Manifest v3 缺少曝光時間或 ISO。")
        if any(item.ae_state is None for item in metadata):
            raise FocusStackingError("Manifest v3 缺少 AE 狀態。")
        if any(item.ae_locked is not True for item in metadata):
            raise FocusStackingError("其中一張照片拍攝時 AE 尚未鎖定。")
        if any(item.ae_state != 3 for item in metadata):
            raise FocusStackingError("其中一張照片拍攝時 AE 實測狀態尚未進入 LOCKED。")
        if any(item.awb_mode is None or item.awb_state is None or item.awb_gains is None for item in metadata):
            raise FocusStackingError("Manifest v3 缺少 AWB 狀態。")
        if any(item.awb_locked is not True for item in metadata):
            raise FocusStackingError("其中一張照片拍攝時 AWB 尚未鎖定。")
        if any(item.awb_state != 3 for item in metadata):
            raise FocusStackingError("其中一張照片拍攝時 AWB 實測狀態尚未進入 LOCKED。")
        exposure_times = {item.exposure_time_ns for item in metadata}
        sensitivity_values = {item.sensitivity_iso for item in metadata}
        awb_modes = {item.awb_mode for item in metadata}
        if len(exposure_times) > 1 or len(sensitivity_values) > 1:
            raise FocusStackingError("AE lock 後曝光時間或 ISO 仍發生變化。")
        if len(awb_modes) > 1:
            raise FocusStackingError("AWB lock 後白平衡模式仍發生變化。")
        reference_gains = np.asarray(metadata[0].awb_gains, dtype=np.float32)
        if any(
            not np.allclose(np.asarray(item.awb_gains, dtype=np.float32), reference_gains, atol=1e-4)
            for item in metadata[1:]
        ):
            raise FocusStackingError("AWB lock 後白平衡 gains 仍發生變化。")
        if any(item.intrinsic_calibration is None for item in metadata):
            raise FocusStackingError("Manifest v3 缺少逐幀 intrinsics。")
        if any(item.distortion is None for item in metadata):
            raise FocusStackingError("Manifest v3 缺少逐幀 distortion。")
        if any(item.pose_rotation is None or item.pose_translation is None for item in metadata):
            raise FocusStackingError("Manifest v3 缺少逐幀 camera pose。")


def _build_image_camera_matrix(
    metadata: FrameCaptureMetadata,
    image_shape: tuple[int, int],
) -> np.ndarray | None:
    if metadata.intrinsic_calibration is None:
        return None
    crop = metadata.crop_region or metadata.pre_correction_active_array or metadata.active_array
    if crop is None:
        return None
    left, top, right, bottom = crop
    crop_width = max(1.0, float(right - left))
    crop_height = max(1.0, float(bottom - top))
    height, width = image_shape
    rotation = metadata.jpeg_orientation_degrees % 360
    unrotated_width, unrotated_height = (width, height) if rotation in {0, 180} else (height, width)
    scale_x = unrotated_width / crop_width
    scale_y = unrotated_height / crop_height
    focal_x, focal_y, center_x, center_y, skew = metadata.intrinsic_calibration
    focal_x *= scale_x
    focal_y *= scale_y
    center_x = (center_x - left) * scale_x
    center_y = (center_y - top) * scale_y
    skew *= scale_x
    if rotation == 90:
        return np.array(
            [[focal_y, 0.0, unrotated_height - 1.0 - center_y], [0.0, focal_x, center_x], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
    if rotation == 180:
        return np.array(
            [[focal_x, -skew, unrotated_width - 1.0 - center_x], [0.0, focal_y, unrotated_height - 1.0 - center_y], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
    if rotation == 270:
        return np.array(
            [[focal_y, 0.0, center_y], [0.0, focal_x, unrotated_width - 1.0 - center_x], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
    return np.array(
        [[focal_x, skew, center_x], [0.0, focal_y, center_y], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def _android_distortion_to_opencv(metadata: FrameCaptureMetadata) -> np.ndarray:
    if metadata.distortion is None or metadata.distortion_correction_mode not in {None, 0}:
        return np.zeros(5, dtype=np.float32)
    k1, k2, k3, p1, p2 = metadata.distortion
    return np.asarray([k1, k2, p1, p2, k3], dtype=np.float32)


def normalize_lens_geometry(
    frame: np.ndarray,
    metadata: FrameCaptureMetadata | None,
    context: LensNormalizationContext | None,
    enabled: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    validity = np.ones(frame.shape[:2], dtype=np.float32)
    if not enabled or metadata is None or context is None:
        return frame, validity
    source_camera = _build_image_camera_matrix(metadata, frame.shape[:2])
    virtual_camera = _build_image_camera_matrix(context.reference_metadata, frame.shape[:2])
    if source_camera is None or virtual_camera is None:
        if context.strict:
            raise FocusStackingError("Manifest v3 缺少可用的鏡頭內參，無法建立共同虛擬相機畫布。")
        return frame, validity
    distortion = _android_distortion_to_opencv(metadata)
    map_x, map_y = cv2.initUndistortRectifyMap(
        source_camera,
        distortion,
        np.eye(3, dtype=np.float32),
        virtual_camera,
        (frame.shape[1], frame.shape[0]),
        cv2.CV_32FC1,
    )
    normalized = cv2.remap(
        frame,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    validity = cv2.remap(
        validity,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    validity = np.clip(cv2.GaussianBlur(validity, (0, 0), 0.55), 0.0, 1.0).astype(np.float32)
    return normalized, validity


def _validate_v3_frame_shapes(frames: list[np.ndarray]) -> None:
    if not frames:
        return
    reference_ratio = frames[0].shape[1] / float(frames[0].shape[0])
    for frame in frames[1:]:
        ratio = frame.shape[1] / float(frame.shape[0])
        if abs(ratio - reference_ratio) > max(0.002, reference_ratio * 0.002):
            raise FocusStackingError(
                "同一 sweep 出現不同長寬比；為避免拉伸幾何與錯誤視野，已中止該組。"
            )


def normalize_frames_and_masks(
    frames: list[np.ndarray],
    validity_masks: list[np.ndarray],
    max_output_edge: int,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    if len(frames) != len(validity_masks):
        raise FocusStackingError("影像與 validity mask 張數不一致。")
    first_frame = resize_if_needed(frames[0], max_output_edge)
    target_height, target_width = first_frame.shape[:2]
    normalized_frames: list[np.ndarray] = []
    normalized_masks: list[np.ndarray] = []
    for frame, validity in zip(frames, validity_masks):
        if frame.shape[:2] != (target_height, target_width):
            interpolation = cv2.INTER_AREA if frame.shape[1] > target_width else cv2.INTER_LINEAR
            frame = cv2.resize(frame, (target_width, target_height), interpolation=interpolation)
        if validity.shape[:2] != (target_height, target_width):
            validity = cv2.resize(
                validity.astype(np.float32),
                (target_width, target_height),
                interpolation=cv2.INTER_LINEAR,
            )
        normalized_frames.append(frame)
        normalized_masks.append(np.clip(validity, 0.0, 1.0).astype(np.float32))
    return normalized_frames, normalized_masks


def build_common_validity_mask(validity_masks: np.ndarray) -> np.ndarray:
    if validity_masks.ndim != 3:
        raise FocusStackingError("validity mask 必須是 frame x height x width。")
    common = np.min(np.clip(validity_masks, 0.0, 1.0), axis=0).astype(np.float32)
    common = (common >= 0.985).astype(np.uint8)
    common = cv2.erode(common, np.ones((3, 3), dtype=np.uint8), iterations=1)
    return common.astype(np.float32)


def largest_valid_rectangle(validity_mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return the largest all-valid rectangle as left, top, right, bottom."""
    binary = np.asarray(validity_mask >= 0.5, dtype=np.uint8)
    height, width = binary.shape[:2]
    histogram = np.zeros(width, dtype=np.int32)
    best_area = 0
    best_rectangle: tuple[int, int, int, int] | None = None
    for row in range(height):
        histogram = np.where(binary[row] > 0, histogram + 1, 0)
        stack: list[int] = []
        for column in range(width + 1):
            current_height = int(histogram[column]) if column < width else 0
            while stack and current_height < int(histogram[stack[-1]]):
                bar_index = stack.pop()
                bar_height = int(histogram[bar_index])
                left = stack[-1] + 1 if stack else 0
                rectangle_width = column - left
                area = bar_height * rectangle_width
                if area > best_area:
                    best_area = area
                    best_rectangle = (
                        left,
                        row - bar_height + 1,
                        column,
                        row + 1,
                    )
            stack.append(column)
    if best_rectangle is None or best_area < max(64, int(height * width * 0.12)):
        return None
    return best_rectangle


def scale_crop_rectangle(
    crop: tuple[int, int, int, int],
    source_shape: tuple[int, int],
    target_shape: tuple[int, int],
) -> tuple[int, int, int, int]:
    left, top, right, bottom = crop
    source_height, source_width = source_shape
    target_height, target_width = target_shape
    scaled_left = int(np.ceil(left * target_width / float(source_width)))
    scaled_top = int(np.ceil(top * target_height / float(source_height)))
    scaled_right = int(np.floor(right * target_width / float(source_width)))
    scaled_bottom = int(np.floor(bottom * target_height / float(source_height)))
    if scaled_right <= scaled_left or scaled_bottom <= scaled_top:
        raise FocusStackingError("共同有效視野換算至全解析度後為空。")
    return scaled_left, scaled_top, scaled_right, scaled_bottom


def normalize_frames(frames: list[np.ndarray], max_output_edge: int) -> list[np.ndarray]:
    first_frame = resize_if_needed(frames[0], max_output_edge)
    target_height, target_width = first_frame.shape[:2]

    normalized = [first_frame]
    for frame in frames[1:]:
        resized = cv2.resize(
            frame,
            (target_width, target_height),
            interpolation=cv2.INTER_AREA if frame.shape[1] > target_width else cv2.INTER_LINEAR,
        )
        normalized.append(resized)
    return normalized


def resize_if_needed(image: np.ndarray, max_edge: int) -> np.ndarray:
    height, width = image.shape[:2]
    longest_edge = max(height, width)
    if longest_edge <= max_edge:
        return image

    scale = max_edge / float(longest_edge)
    resized = cv2.resize(
        image,
        (int(width * scale), int(height * scale)),
        interpolation=cv2.INTER_AREA,
    )
    return resized


def restore_output_resolution(image: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    target_height, target_width = target_shape
    if image.shape[:2] == target_shape:
        return image

    interpolation = cv2.INTER_LANCZOS4
    if image.shape[0] > target_height or image.shape[1] > target_width:
        interpolation = cv2.INTER_AREA

    restored = cv2.resize(
        image,
        (target_width, target_height),
        interpolation=interpolation,
    )
    return enhance_restored_output_detail(restored)


def refine_full_resolution_stack(
    original_frames: list[np.ndarray],
    aligned_frames: list[np.ndarray],
    low_resolution_stacked: np.ndarray,
    alignment_metadata: list[FrameAlignmentMetadata],
    reference_index: int,
    tuning: AdaptiveStackingTuning,
    stacking_mode: str,
    target_shape: tuple[int, int],
) -> np.ndarray:
    target_height, target_width = target_shape
    low_resolution_images = np.stack(aligned_frames, axis=0)
    low_resolution_focus_maps = np.stack(
        [focus_measure(frame) for frame in aligned_frames],
        axis=0,
    ).astype(np.float32)
    decision_maps = build_selection_score_maps(low_resolution_images, low_resolution_focus_maps)
    focus_stats = compute_focus_statistics(decision_maps)
    legacy_best_map = build_focus_decision_map(
        decision_maps,
        tuning,
        focus_stats=focus_stats,
    )
    focus_volume: FocusVolumeResult | None = None
    if stacking_mode == STACKING_MODE_A:
        focus_volume = build_focus_volume(
            decision_maps,
            aligned_frames[reference_index],
            top_k=min(3, len(aligned_frames)),
        )
    best_map = (
        merge_focus_volume_with_legacy_winners(
            legacy_best_map,
            focus_stats[2],
            focus_volume,
            tuning,
        )
        if focus_volume is not None
        else build_mode_b_decision_map(decision_maps, tuning)
    )

    selection_masks = build_full_resolution_selection_masks(
        best_map,
        decision_maps,
        tuning,
        focus_stats,
        stacking_mode,
    )
    selected_union = np.max(selection_masks, axis=0)
    union_full = resize_float_map(selected_union, target_shape)
    margin_full = resize_float_map(focus_stats[2], target_shape)
    best_map_full = resize_label_map(best_map, target_shape)
    uncertainty_full = (
        resize_float_map(focus_volume.uncertainty, target_shape)
        if focus_volume is not None
        else None
    )
    ambiguous_island_full = resize_float_map(
        build_ambiguous_focus_island_mask(best_map, focus_stats[2], tuning),
        target_shape,
    )
    boundary_full = cv2.GaussianBlur(
        resize_float_map(build_label_boundary_mask(best_map), target_shape),
        (0, 0),
        max(0.9, tuning.mask_blur_sigma * 0.46),
    )
    single_frame_priority = build_single_frame_takeover_priority_map(
        margin_full,
        union_full,
        boundary_full,
        tuning,
    )
    reference_full_resolution = resize_frame_to_target_shape(original_frames[reference_index], target_shape)

    base_image = cv2.resize(
        low_resolution_stacked,
        (target_width, target_height),
        interpolation=cv2.INTER_LANCZOS4,
    ).astype(np.float32)
    base_weight = cv2.GaussianBlur(
        np.power(
            np.clip(1.0 - np.maximum(union_full * 1.22, single_frame_priority * 1.36), 0.0, 1.0).astype(np.float32),
            1.8,
        ),
        (0, 0),
        max(0.55, tuning.mask_blur_sigma * 0.22),
    )
    base_weight = np.clip(base_weight, 0.00035, 1.0).astype(np.float32)

    composite_sum = base_image * base_weight[..., None]
    total_weight = base_weight.copy()
    working_scale = aligned_frames[0].shape[0] / float(target_height)
    winner_take_composite = base_image.copy()
    winner_take_union = np.zeros(target_shape, dtype=np.float32)
    shared_detail_range = combine_frame_detail_ranges(
        estimate_unaligned_frame_detail_range(frame) for frame in original_frames
    )

    for frame_index, frame in enumerate(original_frames):
        selection_mask = resize_float_map(selection_masks[frame_index], target_shape)
        if float(np.max(selection_mask)) <= 1e-4:
            continue

        aligned_full_resolution = align_full_resolution_frame(
            frame=frame,
            target_shape=target_shape,
            frame_index=frame_index,
            reference_index=reference_index,
            metadata=alignment_metadata[frame_index],
            working_scale=working_scale,
        )
        breathing_confidence = build_breathing_consistency_confidence(
            reference_full_resolution,
            aligned_full_resolution,
            resolve_alignment_scale_delta(alignment_metadata[frame_index]),
        )
        detail_weight, winner_take_mask, hard_replace_mask = build_high_resolution_detail_weight(
            aligned_full_resolution,
            selection_mask,
            best_map_full == frame_index,
            margin_full,
            single_frame_priority,
            boundary_full,
            breathing_confidence,
            detail_range=shared_detail_range,
            ambiguous_island_mask=ambiguous_island_full,
            top_k_candidate_mask=(
                resize_float_map(
                    np.max(
                        focus_volume.top_k_indices == frame_index,
                        axis=0,
                    ).astype(np.float32),
                    target_shape,
                )
                if focus_volume is not None
                else None
            ),
            depth_uncertainty=uncertainty_full,
        )
        if float(np.max(detail_weight)) <= 1e-4:
            continue

        weighted_detail = np.clip(detail_weight * 1.68, 0.0, 2.45).astype(np.float32)
        composite_sum += aligned_full_resolution.astype(np.float32) * weighted_detail[..., None]
        total_weight += weighted_detail
        takeover_blend = 1.0 - (1.0 - winner_take_mask) * (1.0 - hard_replace_mask)
        takeover_apply = 1.0 - (1.0 - winner_take_mask * 0.9) * (1.0 - hard_replace_mask)
        takeover_update, updated_takeover_strength = build_confidence_ordered_takeover_update(
            winner_take_union,
            takeover_apply,
        )
        ordered_takeover_mask = np.minimum(takeover_blend, takeover_update)
        if float(np.max(ordered_takeover_mask)) > 1e-4:
            winner_take_composite = blend_float_images(
                winner_take_composite,
                aligned_full_resolution.astype(np.float32),
                ordered_takeover_mask,
            )
        winner_take_union = updated_takeover_strength

    total_weight = np.maximum(total_weight, 1e-6)
    refined = composite_sum / total_weight[..., None]
    if float(np.max(winner_take_union)) > 1e-4:
        refined = blend_float_images(
            refined,
            winner_take_composite,
            np.clip(winner_take_union, 0.0, 1.0),
        )
    refined_uint8 = np.clip(refined, 0, 255).astype(np.uint8)
    if focus_volume is not None:
        refined_uint8 = psf_deconvolve_luminance(
            refined_uint8,
            continuous_depth=resize_float_map(focus_volume.continuous_depth, target_shape),
            uncertainty=uncertainty_full,
            iterations=2,
        )
    return enhance_restored_output_detail(refined_uint8)


def build_full_resolution_selection_masks(
    best_map: np.ndarray,
    decision_maps: np.ndarray,
    tuning: AdaptiveStackingTuning,
    focus_stats: tuple[np.ndarray, np.ndarray, np.ndarray],
    stacking_mode: str,
) -> np.ndarray:
    if stacking_mode == STACKING_MODE_B:
        return build_mode_b_selection_masks(
            best_map,
            decision_maps,
            tuning,
            focus_stats=focus_stats,
        )

    mode_a_weights = build_blend_weights(
        best_map,
        decision_maps,
        tuning,
        focus_stats=focus_stats,
    )
    return np.power(
        np.clip(mode_a_weights, 0.0, 1.0).astype(np.float32),
        1.18,
    ).astype(np.float32)


def resize_float_map(value_map: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    target_height, target_width = target_shape
    resized = cv2.resize(
        value_map.astype(np.float32),
        (target_width, target_height),
        interpolation=cv2.INTER_LINEAR,
    )
    return resized.astype(np.float32)


def resize_label_map(label_map: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    target_height, target_width = target_shape
    resized = cv2.resize(
        label_map.astype(np.uint8),
        (target_width, target_height),
        interpolation=cv2.INTER_NEAREST,
    )
    return resized.astype(np.uint8)


def build_single_frame_takeover_priority_map(
    margin_full: np.ndarray,
    union_full: np.ndarray,
    boundary_full: np.ndarray,
    tuning: AdaptiveStackingTuning,
) -> np.ndarray:
    margin_floor = max(0.05, tuning.focus_confidence_margin * 0.8)
    margin_priority = np.clip(
        (margin_full - margin_floor) / max(0.12, tuning.focus_confidence_margin * 1.7),
        0.0,
        1.0,
    )
    union_priority = np.clip((union_full - 0.08) / 0.24, 0.0, 1.0)
    boundary_relief = np.clip(1.0 - boundary_full * 0.94, 0.0, 1.0)
    priority = margin_priority * union_priority * boundary_relief
    priority = cv2.GaussianBlur(
        priority.astype(np.float32),
        (0, 0),
        max(0.7, tuning.mask_blur_sigma * 0.28),
    )
    return np.clip(priority, 0.0, 1.0).astype(np.float32)


def build_breathing_consistency_confidence(
    reference_frame: np.ndarray,
    aligned_frame: np.ndarray,
    global_scale_delta: float = 0.0,
) -> np.ndarray:
    reference_gray = build_alignment_gray(reference_frame)
    aligned_gray = build_alignment_gray(aligned_frame)
    reference_small, aligned_small, _, estimation_scale = resize_breathing_estimation_inputs(
        reference_gray,
        aligned_gray,
        None,
    )
    reference_low = cv2.GaussianBlur(reference_small, (0, 0), 2.4)
    aligned_low = cv2.GaussianBlur(aligned_small, (0, 0), 2.4)
    low_frequency_residual = cv2.GaussianBlur(
        np.abs(reference_low - aligned_low).astype(np.float32),
        (0, 0),
        1.05,
    )
    reference_coarse_detail = cv2.GaussianBlur(compute_alignment_detail_map(reference_low), (0, 0), 0.9)
    aligned_coarse_detail = cv2.GaussianBlur(compute_alignment_detail_map(aligned_low), (0, 0), 0.9)
    structure_residual = cv2.GaussianBlur(
        np.abs(reference_coarse_detail - aligned_coarse_detail).astype(np.float32),
        (0, 0),
        0.9,
    )
    combined_residual = low_frequency_residual * 0.84 + structure_residual * 0.16
    residual_low = float(np.percentile(combined_residual, 40))
    residual_high = max(residual_low + 1e-6, float(np.percentile(combined_residual, 90)))
    if residual_high <= residual_low + 1e-6:
        residual_confidence = np.ones(reference_small.shape, dtype=np.float32)
    else:
        residual_confidence = 1.0 - np.clip(
            (combined_residual - residual_low) / (residual_high - residual_low),
            0.0,
            1.0,
        )

    drift_confidence = build_breathing_drift_confidence(reference_small, aligned_small)
    scale_confidence = build_breathing_scale_confidence(reference_small.shape, global_scale_delta)
    confidence = residual_confidence * (0.34 + 0.66 * drift_confidence)
    confidence = np.minimum(confidence.astype(np.float32), scale_confidence.astype(np.float32))
    confidence = cv2.GaussianBlur(confidence.astype(np.float32), (0, 0), 1.0)
    if estimation_scale < 1.0:
        confidence = cv2.resize(
            confidence,
            (reference_gray.shape[1], reference_gray.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
    confidence = cv2.GaussianBlur(confidence.astype(np.float32), (0, 0), 1.1)
    return np.clip(confidence, 0.0, 1.0).astype(np.float32)


def build_breathing_drift_confidence(
    reference_gray: np.ndarray,
    aligned_gray: np.ndarray,
) -> np.ndarray:
    drift_limit = float(np.clip(min(reference_gray.shape[:2]) * 0.018, 1.6, 5.2))
    drift_flow, drift_support = estimate_local_alignment_flow(reference_gray, aligned_gray, drift_limit)
    drift_magnitude = np.linalg.norm(drift_flow, axis=2).astype(np.float32)
    drift_low = float(np.percentile(drift_magnitude, 42))
    drift_high = max(drift_low + 1e-6, float(np.percentile(drift_magnitude, 90)))
    if drift_high <= drift_low + 1e-6:
        drift_confidence = np.ones(reference_gray.shape, dtype=np.float32)
    else:
        drift_confidence = 1.0 - np.clip(
            (drift_magnitude - drift_low) / (drift_high - drift_low),
            0.0,
            1.0,
        )
    support_gate = np.clip((np.clip(drift_support, 0.0, 1.0) - 0.12) / 0.46, 0.0, 1.0).astype(np.float32)
    drift_confidence = 1.0 - (1.0 - drift_confidence.astype(np.float32)) * support_gate
    drift_confidence = cv2.GaussianBlur(drift_confidence.astype(np.float32), (0, 0), 0.9)
    return np.clip(drift_confidence, 0.0, 1.0).astype(np.float32)


def build_breathing_scale_confidence(
    image_shape: tuple[int, int],
    global_scale_delta: float,
) -> np.ndarray:
    if global_scale_delta <= 1e-4:
        return np.ones(image_shape, dtype=np.float32)

    height, width = image_shape
    grid_y, grid_x = np.indices((height, width), dtype=np.float32)
    center_x = max(1.0, (width - 1) * 0.5)
    center_y = max(1.0, (height - 1) * 0.5)
    normalized_radius = np.sqrt(
        np.square((grid_x - center_x) / center_x) + np.square((grid_y - center_y) / center_y)
    ) / np.sqrt(2.0)
    scale_penalty = np.power(np.clip(normalized_radius, 0.0, 1.0), 1.42) * np.clip(
        global_scale_delta / 0.08,
        0.0,
        1.0,
    )
    confidence = 1.0 - scale_penalty.astype(np.float32)
    confidence = cv2.GaussianBlur(confidence, (0, 0), 0.9)
    return np.clip(confidence, 0.0, 1.0).astype(np.float32)


def resolve_alignment_scale_delta(metadata: FrameAlignmentMetadata) -> float:
    warp_matrix = metadata.calibrated_warp_matrix
    if warp_matrix is None:
        warp_matrix = metadata.warp_matrix
    if warp_matrix is None or metadata.alignment_model is None:
        return 0.0
    if metadata.alignment_model not in {ALIGNMENT_MODEL_AFFINE, ALIGNMENT_MODEL_HOMOGRAPHY}:
        return 0.0
    return abs(estimate_uniform_scale_from_warp(warp_matrix) - 1.0)


def calibrate_focus_dependent_alignment(
    alignment_metadata: list[FrameAlignmentMetadata],
    focus_positions: Iterable[float] | None,
    reference_index: int,
) -> None:
    """Regularize breathing scale and drift against the measured focus sweep."""
    frame_count = len(alignment_metadata)
    if frame_count < 3:
        return
    coordinates = normalize_focus_positions(focus_positions, frame_count)
    valid_indices = [
        index
        for index, metadata in enumerate(alignment_metadata)
        if metadata.warp_matrix is not None
        and metadata.alignment_model in {ALIGNMENT_MODEL_AFFINE, ALIGNMENT_MODEL_HOMOGRAPHY}
    ]
    if reference_index not in valid_indices:
        valid_indices.append(reference_index)
        valid_indices.sort()
    if len(valid_indices) < 3:
        return
    x = coordinates[valid_indices].astype(np.float64)
    observed_scale = np.asarray(
        [
            1.0
            if index == reference_index or alignment_metadata[index].warp_matrix is None
            else estimate_uniform_scale_from_warp(alignment_metadata[index].warp_matrix)
            for index in valid_indices
        ],
        dtype=np.float64,
    )
    observed_tx = np.asarray(
        [
            0.0
            if index == reference_index or alignment_metadata[index].warp_matrix is None
            else float(alignment_metadata[index].warp_matrix[0, 2])
            for index in valid_indices
        ],
        dtype=np.float64,
    )
    observed_ty = np.asarray(
        [
            0.0
            if index == reference_index or alignment_metadata[index].warp_matrix is None
            else float(alignment_metadata[index].warp_matrix[1, 2])
            for index in valid_indices
        ],
        dtype=np.float64,
    )
    degree = min(2, len(valid_indices) - 1)
    predicted_scale = np.polyval(np.polyfit(x, observed_scale, degree), coordinates)
    predicted_tx = np.polyval(np.polyfit(x, observed_tx, degree), coordinates)
    predicted_ty = np.polyval(np.polyfit(x, observed_ty, degree), coordinates)
    scale_residual = np.abs(observed_scale - predicted_scale[valid_indices])
    translation_residual = np.hypot(
        observed_tx - predicted_tx[valid_indices],
        observed_ty - predicted_ty[valid_indices],
    )
    scale_limit = max(0.0025, float(np.median(scale_residual)) * 2.8)
    translation_limit = max(0.45, float(np.median(translation_residual)) * 2.8)

    for index, metadata in enumerate(alignment_metadata):
        if index == reference_index or metadata.warp_matrix is None:
            continue
        if metadata.alignment_model not in {ALIGNMENT_MODEL_AFFINE, ALIGNMENT_MODEL_HOMOGRAPHY}:
            continue
        observed = metadata.warp_matrix.astype(np.float32)
        observed_uniform_scale = max(1e-6, estimate_uniform_scale_from_warp(observed))
        scale_error = abs(observed_uniform_scale - float(predicted_scale[index]))
        translation_error = float(
            np.hypot(
                observed[0, 2] - predicted_tx[index],
                observed[1, 2] - predicted_ty[index],
            )
        )
        outlier_ratio = max(scale_error / scale_limit, translation_error / translation_limit)
        calibration_strength = float(np.clip((outlier_ratio - 0.82) * 0.34, 0.0, 0.58))
        if calibration_strength <= 1e-4:
            metadata.calibrated_warp_matrix = observed.copy()
            continue
        target_scale = float(
            np.clip(predicted_scale[index], observed_uniform_scale - 0.035, observed_uniform_scale + 0.035)
        )
        calibrated = observed.copy()
        calibrated[:2, :2] *= (
            observed_uniform_scale * (1.0 - calibration_strength) + target_scale * calibration_strength
        ) / observed_uniform_scale
        calibrated[0, 2] = (
            observed[0, 2] * (1.0 - calibration_strength)
            + float(predicted_tx[index]) * calibration_strength
        )
        calibrated[1, 2] = (
            observed[1, 2] * (1.0 - calibration_strength)
            + float(predicted_ty[index]) * calibration_strength
        )
        metadata.calibrated_warp_matrix = calibrated.astype(np.float32)

    radial_indices = [
        index
        for index, metadata in enumerate(alignment_metadata)
        if metadata.focus_radial_coefficients is not None
    ]
    radial_has_reference = reference_index in radial_indices
    if radial_indices and not radial_has_reference:
        radial_indices.append(reference_index)
        radial_indices.sort()
    if len(radial_indices) >= 3:
        radial_x = coordinates[radial_indices].astype(np.float64)
        observed_radial = np.stack(
            [
                np.zeros(2, dtype=np.float32)
                if index == reference_index
                else alignment_metadata[index].focus_radial_coefficients
                for index in radial_indices
            ],
            axis=0,
        ).astype(np.float64)
        radial_degree = min(2, len(radial_indices) - 1)
        predicted_radial = np.stack(
            [
                np.polyval(
                    np.polyfit(radial_x, observed_radial[:, coefficient_index], radial_degree),
                    coordinates,
                )
                for coefficient_index in range(observed_radial.shape[1])
            ],
            axis=1,
        )
        radial_residual = np.linalg.norm(
            observed_radial - predicted_radial[radial_indices],
            axis=1,
        )
        radial_limit = max(0.0004, float(np.median(radial_residual)) * 2.8)
        for index in radial_indices:
            if index == reference_index:
                continue
            observed = alignment_metadata[index].focus_radial_coefficients.astype(np.float32)
            error = float(np.linalg.norm(observed - predicted_radial[index]))
            strength = float(np.clip((error / radial_limit - 0.75) * 0.28, 0.0, 0.55))
            alignment_metadata[index].calibrated_radial_coefficients = np.clip(
                observed * (1.0 - strength) + predicted_radial[index] * strength,
                -0.08,
                0.08,
            ).astype(np.float32)


def align_full_resolution_frame(
    frame: np.ndarray,
    target_shape: tuple[int, int],
    frame_index: int,
    reference_index: int,
    metadata: FrameAlignmentMetadata,
    working_scale: float,
) -> np.ndarray:
    target_height, target_width = target_shape
    frame_for_output = resize_frame_to_target_shape(frame, target_shape)
    if frame_index == reference_index:
        return frame_for_output
    resolved_warp = metadata.calibrated_warp_matrix
    if resolved_warp is None:
        resolved_warp = metadata.warp_matrix
    if metadata.alignment_model is None or resolved_warp is None:
        return frame_for_output

    warp_matrix = rescale_alignment_warp(
        resolved_warp,
        working_scale,
        metadata.alignment_model,
    )
    globally_aligned = warp_frame_to_reference(
        frame_for_output,
        warp_matrix,
        (target_height, target_width),
        metadata.alignment_model,
        border_mode=(cv2.BORDER_CONSTANT if metadata.enforce_validity else cv2.BORDER_REFLECT),
    )
    return apply_full_resolution_local_alignment(globally_aligned, metadata, target_shape)


def apply_full_resolution_local_alignment(
    globally_aligned: np.ndarray,
    metadata: FrameAlignmentMetadata,
    target_shape: tuple[int, int],
) -> np.ndarray:
    target_height, target_width = target_shape
    radial_coefficients = (
        metadata.calibrated_radial_coefficients
        if metadata.calibrated_radial_coefficients is not None
        else metadata.focus_radial_coefficients
    )
    radial_flow = build_focus_radial_flow(target_shape, radial_coefficients)
    resolved = (
        remap_with_flow(
            globally_aligned,
            radial_flow,
            border_mode=(cv2.BORDER_CONSTANT if metadata.enforce_validity else cv2.BORDER_REFLECT),
        )
        if radial_coefficients is not None
        else globally_aligned
    )
    if metadata.local_flow is None or metadata.local_blend_mask is None:
        return resolved

    flow_height, flow_width = metadata.local_flow.shape[:2]
    if flow_height < 1 or flow_width < 1:
        return resolved

    flow_full = cv2.resize(
        metadata.local_flow.astype(np.float32),
        (target_width, target_height),
        interpolation=cv2.INTER_LINEAR,
    )
    flow_full[..., 0] *= target_width / float(flow_width)
    flow_full[..., 1] *= target_height / float(flow_height)
    blend_mask_full = cv2.resize(
        metadata.local_blend_mask.astype(np.float32),
        (target_width, target_height),
        interpolation=cv2.INTER_LINEAR,
    )
    blend_mask_full = cv2.GaussianBlur(
        np.clip(blend_mask_full, 0.0, 1.0).astype(np.float32),
        (0, 0),
        0.65,
    )
    if float(np.mean(blend_mask_full)) < 0.005:
        return globally_aligned

    locally_aligned = remap_with_flow(
        resolved,
        flow_full,
        border_mode=(cv2.BORDER_CONSTANT if metadata.enforce_validity else cv2.BORDER_REFLECT),
    )
    return blend_images(resolved, locally_aligned, blend_mask_full)


def resize_frame_to_target_shape(frame: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    target_height, target_width = target_shape
    if frame.shape[:2] == target_shape:
        return frame
    interpolation = cv2.INTER_AREA if frame.shape[0] > target_height or frame.shape[1] > target_width else cv2.INTER_LINEAR
    return cv2.resize(frame, (target_width, target_height), interpolation=interpolation)


def build_high_resolution_detail_weight(
    aligned_frame: np.ndarray,
    selection_mask: np.ndarray,
    winner_mask: np.ndarray,
    margin_full: np.ndarray,
    single_frame_priority: np.ndarray,
    boundary_full: np.ndarray,
    breathing_confidence: np.ndarray,
    detail_range: tuple[float, float] | None = None,
    full_resolution_shape: tuple[int, int] | None = None,
    ambiguous_island_mask: np.ndarray | None = None,
    top_k_candidate_mask: np.ndarray | None = None,
    depth_uncertainty: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    detail_map = compute_alignment_detail_map(build_alignment_gray(aligned_frame))
    if detail_range is None:
        detail_low = float(np.percentile(detail_map, 50))
        detail_high = max(detail_low + 1e-6, float(np.percentile(detail_map, 95)))
    else:
        detail_low, detail_high = detail_range
        detail_high = max(detail_low + 1e-6, detail_high)
    detail_confidence = np.clip((detail_map - detail_low) / (detail_high - detail_low), 0.0, 1.0).astype(np.float32)

    height, width = full_resolution_shape or aligned_frame.shape[:2]
    dilation_radius = max(1, int(round(max(height, width) / 1200.0)))
    dilation_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (dilation_radius * 2 + 1, dilation_radius * 2 + 1),
    )
    winner_mask_float = winner_mask.astype(np.float32)
    expanded_winner_mask = cv2.dilate(
        winner_mask.astype(np.uint8),
        dilation_kernel,
        iterations=1,
    ).astype(np.float32)
    margin_confidence = np.clip((margin_full - 0.035) / 0.16, 0.0, 1.0).astype(np.float32)
    selection_confidence = np.clip((selection_mask - 0.015) / 0.42, 0.0, 1.0).astype(np.float32)
    if top_k_candidate_mask is not None:
        candidate_gate = np.clip(top_k_candidate_mask, 0.0, 1.0).astype(np.float32)
        uncertainty_gate = (
            np.clip(depth_uncertainty, 0.0, 1.0).astype(np.float32)
            if depth_uncertainty is not None
            else np.clip((0.24 - margin_full) / 0.21, 0.0, 1.0).astype(np.float32)
        )
        candidate_gate = np.maximum(
            winner_mask_float,
            candidate_gate * np.clip((uncertainty_gate - 0.16) / 0.64, 0.0, 1.0),
        )
        selection_confidence *= candidate_gate
    single_frame_gate = np.clip(single_frame_priority, 0.0, 1.0).astype(np.float32)
    boundary_guard = np.clip(1.0 - boundary_full * 0.96, 0.0, 1.0).astype(np.float32)
    breathing_safe = np.clip((breathing_confidence - 0.18) / 0.72, 0.0, 1.0).astype(np.float32)
    winner_confidence = np.maximum(
        np.clip((selection_mask - 0.05) / 0.26, 0.0, 1.0).astype(np.float32) * winner_mask_float,
        np.clip((selection_mask - 0.025) / 0.36, 0.0, 1.0).astype(np.float32)
        * expanded_winner_mask
        * (0.55 + 0.45 * detail_confidence),
    )
    winner_confidence *= (0.36 + 0.64 * single_frame_gate) * (0.24 + 0.76 * breathing_safe)
    hard_detail_confidence = np.clip((detail_confidence - 0.16) / 0.52, 0.0, 1.0).astype(np.float32)
    overlap_relief = np.clip(
        1.0 - single_frame_gate * np.clip(0.82 - winner_mask_float * 0.54, 0.18, 0.82),
        0.08,
        1.0,
    ).astype(np.float32)

    detail_weight = np.clip(
        np.maximum(
            winner_confidence * (0.84 + 0.16 * hard_detail_confidence) * (0.48 + 0.52 * margin_confidence),
            selection_confidence
            * (0.28 + 0.72 * detail_confidence)
            * (0.26 + 0.74 * margin_confidence)
            * (0.20 + 0.80 * breathing_safe)
            * overlap_relief,
        ),
        0.0,
        1.0,
    )
    detail_weight *= (0.36 + 0.64 * boundary_guard)
    detail_weight = cv2.GaussianBlur(detail_weight.astype(np.float32), (0, 0), 0.42)

    winner_take_mask = np.clip(
        expanded_winner_mask
        * np.clip((selection_mask - 0.03) / 0.2, 0.0, 1.0)
        * np.clip((detail_confidence - 0.12) / 0.36, 0.0, 1.0)
        * (0.32 + 0.68 * margin_confidence)
        * single_frame_gate
        * breathing_safe
        * boundary_guard,
        0.0,
        1.0,
    )
    ambiguity = np.clip((0.24 - margin_full) / 0.21, 0.0, 1.0).astype(np.float32)
    island_gate = (
        np.zeros_like(selection_confidence, dtype=np.float32)
        if ambiguous_island_mask is None
        else np.clip(ambiguous_island_mask, 0.0, 1.0).astype(np.float32)
    )
    if depth_uncertainty is not None:
        island_gate = np.maximum(
            island_gate,
            np.clip((depth_uncertainty - 0.28) / 0.58, 0.0, 1.0).astype(np.float32),
        )
    if top_k_candidate_mask is not None:
        island_gate *= np.clip(top_k_candidate_mask, 0.0, 1.0).astype(np.float32)
    full_resolution_alternative = np.clip(
        selection_confidence
        * np.clip((detail_confidence - 0.28) / 0.48, 0.0, 1.0)
        * ambiguity
        * island_gate
        * breathing_safe
        * boundary_guard
        * 0.78,
        0.0,
        1.0,
    ).astype(np.float32)
    winner_take_mask = np.maximum(winner_take_mask, full_resolution_alternative)
    winner_take_mask = cv2.GaussianBlur(winner_take_mask.astype(np.float32), (0, 0), 0.44)

    hard_replace_mask = np.clip(
        winner_mask_float
        * np.clip((margin_full - 0.07) / 0.12, 0.0, 1.0)
        * np.clip((selection_mask - 0.07) / 0.15, 0.0, 1.0)
        * np.clip((detail_confidence - 0.24) / 0.26, 0.0, 1.0)
        * np.clip((breathing_confidence - 0.44) / 0.32, 0.0, 1.0)
        * single_frame_gate
        * np.clip(1.0 - boundary_full * 1.35, 0.0, 1.0),
        0.0,
        1.0,
    )
    hard_replace_mask = cv2.GaussianBlur(hard_replace_mask.astype(np.float32), (0, 0), 0.26)
    return (
        np.clip(detail_weight, 0.0, 1.0).astype(np.float32),
        np.clip(winner_take_mask, 0.0, 1.0).astype(np.float32),
        np.clip(hard_replace_mask, 0.0, 1.0).astype(np.float32),
    )


def enhance_restored_output_detail(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    tile_extent = int(np.clip(round(max(height, width) / 420.0), 8, 16))
    lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, channel_a, channel_b = cv2.split(lab_image)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(tile_extent, tile_extent))
    enhanced_lightness = clahe.apply(lightness)
    contrast_boosted = cv2.cvtColor(
        cv2.merge([enhanced_lightness, channel_a, channel_b]),
        cv2.COLOR_LAB2BGR,
    )

    image_float = contrast_boosted.astype(np.float32)
    gray = build_alignment_gray(contrast_boosted)
    detail_map = compute_alignment_detail_map(gray)
    detail_floor = float(np.percentile(detail_map, 48))
    detail_ceiling = max(detail_floor + 1e-6, float(np.percentile(detail_map, 94)))
    detail_confidence = np.clip((detail_map - detail_floor) / (detail_ceiling - detail_floor), 0.0, 1.0)
    detail_confidence = cv2.GaussianBlur(detail_confidence.astype(np.float32), (0, 0), 1.1)

    fine_blur = cv2.GaussianBlur(image_float, (0, 0), 0.85)
    medium_blur = cv2.GaussianBlur(image_float, (0, 0), 1.85)
    sharpened = (
        image_float
        + (image_float - fine_blur) * (0.16 + detail_confidence * 0.08)[..., None]
        + (image_float - medium_blur) * (0.07 + detail_confidence * 0.05)[..., None]
    )
    blend_strength = np.clip(0.42 + detail_confidence * 0.58, 0.0, 1.0).astype(np.float32)
    enhanced = image_float * (1.0 - blend_strength[..., None]) + sharpened * blend_strength[..., None]
    return np.clip(enhanced, 0, 255).astype(np.uint8)


def align_frames(
    frames: list[np.ndarray],
    max_alignment_edge: int,
    tuning: AdaptiveStackingTuning,
    alignment_model: str = DEFAULT_ALIGNMENT_MODEL,
    reference_strategy: str = DEFAULT_REFERENCE_STRATEGY,
) -> list[np.ndarray]:
    aligned_frames, _, _ = align_frames_with_metadata(
        frames,
        max_alignment_edge,
        tuning,
        alignment_model=alignment_model,
        reference_strategy=reference_strategy,
    )
    return aligned_frames


def align_frames_with_metadata(
    frames: list[np.ndarray],
    max_alignment_edge: int,
    tuning: AdaptiveStackingTuning,
    alignment_model: str = DEFAULT_ALIGNMENT_MODEL,
    reference_strategy: str = DEFAULT_REFERENCE_STRATEGY,
    frame_capture_metadata: list[FrameCaptureMetadata] | None = None,
    frame_validity_masks: list[np.ndarray] | None = None,
    enable_feature_alignment: bool = True,
) -> tuple[list[np.ndarray], list[FrameAlignmentMetadata], int]:
    if len(frames) <= 1:
        validity = (
            np.clip(frame_validity_masks[0], 0.0, 1.0).astype(np.float32)
            if frames and frame_validity_masks is not None and len(frame_validity_masks) == 1
            else np.ones(frames[0].shape[:2], dtype=np.float32)
            if frames
            else None
        )
        return frames, [
            FrameAlignmentMetadata(
                validity_mask=validity,
                enforce_validity=frame_capture_metadata is not None or frame_validity_masks is not None,
            )
        ], 0

    normalized_alignment_model = normalize_alignment_model(alignment_model)
    reference_index = select_reference_frame(frames, reference_strategy)
    reference = frames[reference_index]
    enforce_geometry_validity = frame_capture_metadata is not None or frame_validity_masks is not None
    if frame_capture_metadata is not None and len(frame_capture_metadata) != len(frames):
        raise FocusStackingError("鏡頭 metadata 張數與影像張數不一致。")
    if frame_validity_masks is None:
        frame_validity_masks = [np.ones(frame.shape[:2], dtype=np.float32) for frame in frames]
    if len(frame_validity_masks) != len(frames):
        raise FocusStackingError("validity mask 張數與影像張數不一致。")
    reference_validity = np.clip(frame_validity_masks[reference_index], 0.0, 1.0).astype(np.float32)
    aligned: list[np.ndarray] = []
    metadata: list[FrameAlignmentMetadata] = []
    for frame_index, frame in enumerate(frames):
        if frame_index == reference_index:
            aligned.append(reference)
            metadata.append(
                FrameAlignmentMetadata(
                    validity_mask=reference_validity.copy(),
                    enforce_validity=enforce_geometry_validity,
                )
            )
            continue
        globally_aligned, frame_metadata = resolve_global_alignment(
            reference,
            frame,
            max_alignment_edge,
            alignment_model=normalized_alignment_model,
            reference_metadata=(
                frame_capture_metadata[reference_index] if frame_capture_metadata is not None else None
            ),
            frame_metadata=(frame_capture_metadata[frame_index] if frame_capture_metadata is not None else None),
            reference_validity=reference_validity,
            frame_validity=frame_validity_masks[frame_index],
            enable_feature_alignment=enable_feature_alignment,
            enforce_validity=enforce_geometry_validity,
        )
        locally_aligned, local_flow, local_blend_mask = compensate_local_alignment_with_metadata(
            reference,
            globally_aligned,
            max_alignment_edge,
            tuning,
            reference_validity=reference_validity,
            frame_validity=frame_metadata.validity_mask,
            enforce_validity=enforce_geometry_validity,
        )
        frame_metadata.local_flow = local_flow
        frame_metadata.local_blend_mask = local_blend_mask
        if local_flow is not None and local_blend_mask is not None:
            radial_coefficients, radial_flow = estimate_focus_radial_model(
                local_flow,
                local_blend_mask,
            )
            if radial_coefficients is not None and radial_flow is not None:
                frame_metadata.focus_radial_coefficients = radial_coefficients
                frame_metadata.local_flow = (local_flow - radial_flow).astype(np.float32)
            frame_metadata.validity_mask = apply_local_alignment_to_validity(
                frame_metadata.validity_mask,
                frame_metadata.local_flow,
                local_blend_mask,
                radial_coefficients=frame_metadata.focus_radial_coefficients,
            )
        aligned.append(locally_aligned)
        metadata.append(frame_metadata)
    return aligned, metadata, reference_index


def align_to_reference(
    reference: np.ndarray,
    frame: np.ndarray,
    max_alignment_edge: int,
    tuning: AdaptiveStackingTuning,
    alignment_model: str = DEFAULT_ALIGNMENT_MODEL,
) -> np.ndarray:
    globally_aligned, _ = resolve_global_alignment(
        reference,
        frame,
        max_alignment_edge,
        alignment_model=alignment_model,
    )
    return compensate_local_alignment(reference, globally_aligned, max_alignment_edge, tuning)


def resolve_global_alignment(
    reference: np.ndarray,
    frame: np.ndarray,
    max_alignment_edge: int,
    alignment_model: str = DEFAULT_ALIGNMENT_MODEL,
    reference_metadata: FrameCaptureMetadata | None = None,
    frame_metadata: FrameCaptureMetadata | None = None,
    reference_validity: np.ndarray | None = None,
    frame_validity: np.ndarray | None = None,
    enable_feature_alignment: bool = True,
    enforce_validity: bool = False,
) -> tuple[np.ndarray, FrameAlignmentMetadata]:
    reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    scale = min(1.0, max_alignment_edge / float(max(reference_gray.shape[:2])))
    if scale < 1.0:
        reference_gray = cv2.resize(reference_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        frame_gray = cv2.resize(frame_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    resized_reference_validity = resize_validity_mask(reference_validity, reference_gray.shape[:2])
    resized_frame_validity = resize_validity_mask(frame_validity, frame_gray.shape[:2])

    reference_gray = reference_gray.astype(np.float32) / 255.0
    frame_gray = frame_gray.astype(np.float32) / 255.0

    alignment_mask = build_alignment_mask(reference_gray, frame_gray)
    if enforce_validity:
        alignment_mask = intersect_alignment_mask(
            alignment_mask,
            resized_reference_validity,
            resized_frame_validity,
        )
    focal_seed = build_focal_length_initial_warp(
        reference_metadata,
        frame_metadata,
        reference_gray.shape[:2],
    )
    feature_seed = (
        estimate_feature_ransac_warp(
            reference_gray,
            frame_gray,
            alignment_mask,
            alignment_model,
            initial_warp=focal_seed,
        )
        if enable_feature_alignment
        else None
    )
    breathing_initial_warp = estimate_breathing_initial_warp(
        reference_gray,
        frame_gray,
        alignment_mask,
        alignment_model=alignment_model,
    )
    global_warp_candidates: list[tuple[str, np.ndarray]] = []
    if focal_seed is not None:
        global_warp_candidates.append((ALIGNMENT_MODEL_AFFINE, focal_seed))
    if feature_seed is not None:
        global_warp_candidates.append(feature_seed)
    if breathing_initial_warp is not None:
        global_warp_candidates.append((ALIGNMENT_MODEL_AFFINE, breathing_initial_warp))
    ecc_initial_warp = (
        feature_seed[1]
        if feature_seed is not None
        else breathing_initial_warp
        if breathing_initial_warp is not None
        else focal_seed
    )
    try:
        resolved_alignment_model, warp_matrix = find_ecc_warp(
            reference_gray,
            frame_gray,
            alignment_model=alignment_model,
            alignment_mask=alignment_mask,
            initial_warp=ecc_initial_warp,
        )
        global_warp_candidates.append((resolved_alignment_model, warp_matrix.astype(np.float32)))
    except cv2.error:
        pass

    selected_global_alignment = select_best_global_alignment_candidate(
        reference_gray,
        frame_gray,
        alignment_mask,
        global_warp_candidates,
    )
    if selected_global_alignment is None:
        fallback_validity = np.minimum(
            resize_validity_mask(reference_validity, reference.shape[:2]),
            resize_validity_mask(frame_validity, reference.shape[:2]),
        )
        return frame, FrameAlignmentMetadata(
            validity_mask=fallback_validity,
            enforce_validity=enforce_validity,
        )
    selected_alignment_model, selected_warp_matrix = selected_global_alignment
    warp_matrix = rescale_alignment_warp(selected_warp_matrix, scale, selected_alignment_model)
    globally_aligned = warp_frame_to_reference(
        frame,
        warp_matrix,
        reference.shape[:2],
        selected_alignment_model,
        border_mode=(cv2.BORDER_CONSTANT if enforce_validity else cv2.BORDER_REFLECT),
    )
    aligned_validity = warp_validity_mask_to_reference(
        resize_validity_mask(frame_validity, frame.shape[:2]),
        warp_matrix,
        reference.shape[:2],
        selected_alignment_model,
    )
    aligned_validity *= resize_validity_mask(reference_validity, reference.shape[:2])
    return globally_aligned, FrameAlignmentMetadata(
        alignment_model=selected_alignment_model,
        warp_matrix=warp_matrix.astype(np.float32),
        validity_mask=np.clip(aligned_validity, 0.0, 1.0).astype(np.float32),
        enforce_validity=enforce_validity,
    )


def select_reference_frame(frames: list[np.ndarray], reference_strategy: str) -> int:
    if len(frames) <= 1:
        return 0

    normalized_strategy = normalize_reference_strategy(reference_strategy)
    if normalized_strategy == REFERENCE_STRATEGY_FIRST:
        return 0
    if normalized_strategy == REFERENCE_STRATEGY_MIDDLE:
        return len(frames) // 2

    sharpness_scores = [estimate_reference_focus_score(frame) for frame in frames]
    if normalized_strategy == REFERENCE_STRATEGY_SHARPEST or len(frames) <= 3:
        return int(np.argmax(np.asarray(sharpness_scores, dtype=np.float32)))

    middle_index = len(frames) // 2
    center_indices = list(
        range(
            max(0, middle_index - 1),
            min(len(frames), middle_index + 2),
        )
    )
    center_best = max(
        center_indices,
        key=lambda frame_index: (
            sharpness_scores[frame_index],
            -abs(frame_index - middle_index),
        ),
    )
    global_best = int(np.argmax(np.asarray(sharpness_scores, dtype=np.float32)))
    if sharpness_scores[center_best] >= sharpness_scores[global_best] * 0.58:
        return center_best

    margin = max(1, len(frames) // 4)
    candidate_indices = list(
        range(
            max(0, middle_index - margin),
            min(len(frames), middle_index + margin + 1),
        )
    )
    return max(
        candidate_indices,
        key=lambda frame_index: (
            sharpness_scores[frame_index],
            -abs(frame_index - middle_index),
        ),
    )


def estimate_reference_focus_score(frame: np.ndarray) -> float:
    preview = resize_if_needed(frame, 320)
    gray = build_alignment_gray(preview)
    detail = compute_alignment_detail_map(gray)
    return float(np.mean(detail))


def find_ecc_warp(
    reference_gray: np.ndarray,
    frame_gray: np.ndarray,
    alignment_model: str,
    alignment_mask: np.ndarray | None,
    initial_warp: np.ndarray | None = None,
) -> tuple[str, np.ndarray]:
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        90,
        1e-5,
    )

    requested_model = normalize_alignment_model(alignment_model)
    last_error: cv2.error | None = None
    for candidate_model in build_alignment_model_fallbacks(requested_model):
        for warp_matrix in build_ecc_seed_warps(candidate_model, initial_warp):
            try:
                cv2.findTransformECC(
                    reference_gray,
                    frame_gray,
                    warp_matrix,
                    resolve_ecc_motion_model(candidate_model),
                    criteria,
                    alignment_mask,
                    3,
                )
                return candidate_model, warp_matrix.astype(np.float32)
            except cv2.error as exc:
                last_error = exc
                continue

    if last_error is not None:
        raise last_error
    raise FocusStackingError("影像對齊失敗，請縮小焦距跨度後重試。")


def build_alignment_model_fallbacks(alignment_model: str) -> list[str]:
    if alignment_model == ALIGNMENT_MODEL_HOMOGRAPHY:
        return [
            ALIGNMENT_MODEL_HOMOGRAPHY,
            ALIGNMENT_MODEL_AFFINE,
            ALIGNMENT_MODEL_EUCLIDEAN,
            ALIGNMENT_MODEL_TRANSLATION,
        ]
    if alignment_model == ALIGNMENT_MODEL_AFFINE:
        return [
            ALIGNMENT_MODEL_AFFINE,
            ALIGNMENT_MODEL_EUCLIDEAN,
            ALIGNMENT_MODEL_TRANSLATION,
        ]
    if alignment_model == ALIGNMENT_MODEL_EUCLIDEAN:
        return [
            ALIGNMENT_MODEL_EUCLIDEAN,
            ALIGNMENT_MODEL_TRANSLATION,
        ]
    return [ALIGNMENT_MODEL_TRANSLATION]


def create_initial_warp_matrix(alignment_model: str) -> np.ndarray:
    if alignment_model == ALIGNMENT_MODEL_HOMOGRAPHY:
        return np.eye(3, 3, dtype=np.float32)
    return np.eye(2, 3, dtype=np.float32)


def build_ecc_seed_warps(alignment_model: str, initial_warp: np.ndarray | None) -> list[np.ndarray]:
    identity_warp = create_initial_warp_matrix(alignment_model)
    if initial_warp is None:
        return [identity_warp]

    seeded_warp = convert_initial_warp_for_alignment_model(initial_warp, alignment_model)
    if np.allclose(seeded_warp, identity_warp, atol=1e-4):
        return [identity_warp]
    return [seeded_warp.astype(np.float32), identity_warp]


def convert_initial_warp_for_alignment_model(initial_warp: np.ndarray, alignment_model: str) -> np.ndarray:
    if alignment_model == ALIGNMENT_MODEL_HOMOGRAPHY:
        if initial_warp.shape == (3, 3):
            return initial_warp.astype(np.float32).copy()
        converted = np.eye(3, 3, dtype=np.float32)
        converted[:2, :] = initial_warp.astype(np.float32)
        return converted

    if initial_warp.shape == (2, 3):
        converted = initial_warp.astype(np.float32).copy()
    else:
        converted = initial_warp[:2, :].astype(np.float32).copy()

    if alignment_model == ALIGNMENT_MODEL_TRANSLATION:
        translation_only = np.eye(2, 3, dtype=np.float32)
        translation_only[:, 2] = converted[:, 2]
        return translation_only

    if alignment_model == ALIGNMENT_MODEL_EUCLIDEAN:
        euclidean = converted.copy()
        a = float(converted[0, 0])
        b = float(converted[0, 1])
        scale = max(1e-6, float(np.hypot(a, b)))
        rotation_cos = a / scale
        rotation_sin = b / scale
        euclidean[0, 0] = rotation_cos
        euclidean[0, 1] = rotation_sin
        euclidean[1, 0] = -rotation_sin
        euclidean[1, 1] = rotation_cos
        return euclidean

    return converted


def resolve_ecc_motion_model(alignment_model: str) -> int:
    if alignment_model == ALIGNMENT_MODEL_TRANSLATION:
        return cv2.MOTION_TRANSLATION
    if alignment_model == ALIGNMENT_MODEL_EUCLIDEAN:
        return cv2.MOTION_EUCLIDEAN
    if alignment_model == ALIGNMENT_MODEL_AFFINE:
        return cv2.MOTION_AFFINE
    return cv2.MOTION_HOMOGRAPHY


def rescale_alignment_warp(warp_matrix: np.ndarray, scale: float, alignment_model: str) -> np.ndarray:
    if scale >= 1.0:
        return warp_matrix.astype(np.float32)

    if alignment_model == ALIGNMENT_MODEL_HOMOGRAPHY:
        scale_matrix = np.array(
            [
                [scale, 0.0, 0.0],
                [0.0, scale, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        inverse_scale_matrix = np.array(
            [
                [1.0 / scale, 0.0, 0.0],
                [0.0, 1.0 / scale, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        return (inverse_scale_matrix @ warp_matrix.astype(np.float32) @ scale_matrix).astype(np.float32)

    rescaled = warp_matrix.astype(np.float32).copy()
    rescaled[0, 2] /= scale
    rescaled[1, 2] /= scale
    return rescaled


def warp_frame_to_reference(
    frame: np.ndarray,
    warp_matrix: np.ndarray,
    reference_shape: tuple[int, int],
    alignment_model: str,
    border_mode: int = cv2.BORDER_REFLECT,
) -> np.ndarray:
    height, width = reference_shape
    if alignment_model == ALIGNMENT_MODEL_HOMOGRAPHY:
        return cv2.warpPerspective(
            frame,
            warp_matrix,
            (width, height),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=border_mode,
            borderValue=0,
        )
    return cv2.warpAffine(
        frame,
        warp_matrix,
        (width, height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=border_mode,
        borderValue=0,
    )


def resize_validity_mask(
    validity_mask: np.ndarray | None,
    target_shape: tuple[int, int],
) -> np.ndarray:
    if validity_mask is None:
        return np.ones(target_shape, dtype=np.float32)
    if validity_mask.shape[:2] == target_shape:
        return np.clip(validity_mask, 0.0, 1.0).astype(np.float32)
    target_height, target_width = target_shape
    return np.clip(
        cv2.resize(
            validity_mask.astype(np.float32),
            (target_width, target_height),
            interpolation=cv2.INTER_LINEAR,
        ),
        0.0,
        1.0,
    ).astype(np.float32)


def warp_validity_mask_to_reference(
    validity_mask: np.ndarray,
    warp_matrix: np.ndarray,
    reference_shape: tuple[int, int],
    alignment_model: str,
) -> np.ndarray:
    height, width = reference_shape
    if alignment_model == ALIGNMENT_MODEL_HOMOGRAPHY:
        warped = cv2.warpPerspective(
            validity_mask.astype(np.float32),
            warp_matrix,
            (width, height),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    else:
        warped = cv2.warpAffine(
            validity_mask.astype(np.float32),
            warp_matrix,
            (width, height),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    return np.clip(warped, 0.0, 1.0).astype(np.float32)


def build_focal_length_initial_warp(
    reference_metadata: FrameCaptureMetadata | None,
    frame_metadata: FrameCaptureMetadata | None,
    image_shape: tuple[int, int],
) -> np.ndarray | None:
    if reference_metadata is None or frame_metadata is None:
        return None
    reference_focal = reference_metadata.focal_length_mm
    frame_focal = frame_metadata.focal_length_mm
    if reference_focal is None or frame_focal is None or reference_focal <= 0.0 or frame_focal <= 0.0:
        return None
    focal_scale = float(np.clip(frame_focal / reference_focal, 0.35, 3.0))
    return build_center_scale_warp(focal_scale, image_shape)


def estimate_feature_ransac_warp(
    reference_gray: np.ndarray,
    frame_gray: np.ndarray,
    alignment_mask: np.ndarray | None,
    alignment_model: str,
    initial_warp: np.ndarray | None = None,
) -> tuple[str, np.ndarray] | None:
    reference_u8 = np.clip(reference_gray * 255.0, 0.0, 255.0).astype(np.uint8)
    feature_frame = frame_gray
    if initial_warp is not None:
        feature_frame = cv2.warpAffine(
            frame_gray,
            initial_warp[:2, :].astype(np.float32),
            (reference_gray.shape[1], reference_gray.shape[0]),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    frame_u8 = np.clip(feature_frame * 255.0, 0.0, 255.0).astype(np.uint8)
    if hasattr(cv2, "SIFT_create"):
        detector = cv2.SIFT_create(
            nfeatures=2500,
            contrastThreshold=0.012,
            edgeThreshold=14,
        )
        descriptor_norm = cv2.NORM_L2
    else:
        detector = cv2.AKAZE_create(threshold=0.0008)
        descriptor_norm = cv2.NORM_HAMMING
    reference_keypoints, reference_descriptors = detector.detectAndCompute(reference_u8, alignment_mask)
    frame_keypoints, frame_descriptors = detector.detectAndCompute(frame_u8, alignment_mask)
    if reference_descriptors is None or frame_descriptors is None:
        return None
    if len(reference_keypoints) < 8 or len(frame_keypoints) < 8:
        return None
    matcher = cv2.BFMatcher(descriptor_norm)
    pairs = matcher.knnMatch(reference_descriptors, frame_descriptors, k=2)
    matches = [first for first, second in pairs if first.distance < second.distance * 0.78]
    if len(matches) < 7:
        return None
    reference_points = np.float32([reference_keypoints[item.queryIdx].pt for item in matches])
    frame_points = np.float32([frame_keypoints[item.trainIdx].pt for item in matches])
    normalized_model = normalize_alignment_model(alignment_model)
    if normalized_model == ALIGNMENT_MODEL_HOMOGRAPHY and len(matches) >= 10:
        warp, inliers = cv2.findHomography(
            reference_points,
            frame_points,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0,
            maxIters=2500,
            confidence=0.995,
        )
        resolved_model = ALIGNMENT_MODEL_HOMOGRAPHY
    elif normalized_model in {ALIGNMENT_MODEL_AFFINE, ALIGNMENT_MODEL_HOMOGRAPHY}:
        warp, inliers = cv2.estimateAffine2D(
            reference_points,
            frame_points,
            method=cv2.RANSAC,
            ransacReprojThreshold=2.8,
            maxIters=2500,
            confidence=0.995,
            refineIters=12,
        )
        resolved_model = ALIGNMENT_MODEL_AFFINE
    else:
        warp, inliers = cv2.estimateAffinePartial2D(
            reference_points,
            frame_points,
            method=cv2.RANSAC,
            ransacReprojThreshold=2.8,
            maxIters=2500,
            confidence=0.995,
            refineIters=12,
        )
        resolved_model = ALIGNMENT_MODEL_EUCLIDEAN
    if warp is None or inliers is None or int(np.sum(inliers)) < max(6, int(len(matches) * 0.28)):
        return None
    resolved_warp = warp.astype(np.float32)
    if initial_warp is not None:
        initial_homography = np.eye(3, dtype=np.float32)
        initial_homography[:2, :] = initial_warp[:2, :].astype(np.float32)
        residual_homography = (
            resolved_warp
            if resolved_warp.shape == (3, 3)
            else np.vstack([resolved_warp, np.asarray([0.0, 0.0, 1.0], dtype=np.float32)])
        )
        composed = initial_homography @ residual_homography
        if resolved_model == ALIGNMENT_MODEL_HOMOGRAPHY:
            resolved_warp = composed.astype(np.float32)
        else:
            resolved_warp = composed[:2, :].astype(np.float32)
    return resolved_model, resolved_warp


def compute_alignment_detail_map(gray: np.ndarray) -> np.ndarray:
    laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient_magnitude = cv2.magnitude(sobel_x, sobel_y)
    detail = cv2.GaussianBlur(np.abs(laplacian), (0, 0), 0.9) * 0.62 + gradient_magnitude * 0.38
    return detail.astype(np.float32)


def build_alignment_mask(reference_gray: np.ndarray, frame_gray: np.ndarray) -> np.ndarray | None:
    reference_detail = compute_alignment_detail_map(reference_gray)
    frame_detail = compute_alignment_detail_map(frame_gray)
    shared_detail = np.minimum(reference_detail, frame_detail)
    detail_floor = max(0.008, float(np.percentile(shared_detail, 58)))

    mask = (
        (shared_detail >= detail_floor)
        & (reference_gray > 0.04)
        & (reference_gray < 0.97)
        & (frame_gray > 0.04)
        & (frame_gray < 0.97)
    )
    if float(np.mean(mask)) < 0.08:
        mask = (
            (reference_gray > 0.04)
            & (reference_gray < 0.97)
            & (frame_gray > 0.04)
            & (frame_gray < 0.97)
        )

    if float(np.mean(mask)) < 0.05:
        return None

    mask_uint8 = (mask.astype(np.uint8) * 255)
    mask_uint8 = cv2.morphologyEx(
        mask_uint8,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    return mask_uint8


def intersect_alignment_mask(
    alignment_mask: np.ndarray | None,
    reference_validity: np.ndarray,
    frame_validity: np.ndarray,
) -> np.ndarray | None:
    validity = (
        (np.clip(reference_validity, 0.0, 1.0) >= 0.98)
        & (np.clip(frame_validity, 0.0, 1.0) >= 0.98)
    ).astype(np.uint8) * 255
    if alignment_mask is not None:
        validity = cv2.bitwise_and(validity, alignment_mask.astype(np.uint8))
    validity = cv2.erode(validity, np.ones((3, 3), dtype=np.uint8), iterations=1)
    if float(np.mean(validity > 0)) < 0.04:
        return None
    return validity


def estimate_breathing_initial_warp(
    reference_gray: np.ndarray,
    frame_gray: np.ndarray,
    alignment_mask: np.ndarray | None,
    alignment_model: str,
) -> np.ndarray | None:
    normalized_alignment_model = normalize_alignment_model(alignment_model)
    if normalized_alignment_model not in {ALIGNMENT_MODEL_AFFINE, ALIGNMENT_MODEL_HOMOGRAPHY}:
        return None

    reference_small, frame_small, mask_small, breathing_estimation_scale = resize_breathing_estimation_inputs(
        reference_gray,
        frame_gray,
        alignment_mask,
    )
    breathing_mask = build_breathing_alignment_mask(reference_small, frame_small, mask_small)
    if breathing_mask is None:
        return None

    base_residual = compute_masked_residual(reference_small, frame_small, breathing_mask)
    if not np.isfinite(base_residual):
        return None

    best_warp_small, best_residual = search_breathing_similarity_warp(
        reference_small,
        frame_small,
        breathing_mask,
        base_residual,
    )

    improvement = base_residual - best_residual
    improvement_ratio = improvement / max(base_residual, 1e-6)
    best_scale = estimate_uniform_scale_from_warp(best_warp_small)
    if improvement <= 0.0004 or improvement_ratio <= 0.01 or abs(best_scale - 1.0) <= 0.002:
        return None

    return rescale_alignment_warp(best_warp_small, breathing_estimation_scale, ALIGNMENT_MODEL_AFFINE)


def resize_breathing_estimation_inputs(
    reference_gray: np.ndarray,
    frame_gray: np.ndarray,
    alignment_mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, float]:
    estimation_scale = min(1.0, MAX_BREATHING_ESTIMATION_EDGE / float(max(reference_gray.shape[:2])))
    if estimation_scale >= 1.0:
        return reference_gray, frame_gray, alignment_mask, 1.0

    target_size = (
        max(32, int(round(reference_gray.shape[1] * estimation_scale))),
        max(32, int(round(reference_gray.shape[0] * estimation_scale))),
    )
    reference_small = cv2.resize(reference_gray, target_size, interpolation=cv2.INTER_AREA)
    frame_small = cv2.resize(frame_gray, target_size, interpolation=cv2.INTER_AREA)
    if alignment_mask is None:
        return reference_small, frame_small, None, estimation_scale
    mask_small = cv2.resize(alignment_mask, target_size, interpolation=cv2.INTER_AREA)
    return reference_small, frame_small, mask_small, estimation_scale


def build_breathing_alignment_mask(
    reference_gray: np.ndarray,
    frame_gray: np.ndarray,
    alignment_mask: np.ndarray | None,
) -> np.ndarray | None:
    height, width = reference_gray.shape[:2]
    center_mask = np.zeros((height, width), dtype=np.float32)
    axes = (
        max(12, int(round(width * 0.34))),
        max(12, int(round(height * 0.34))),
    )
    cv2.ellipse(
        center_mask,
        (int(round(width * 0.5)), int(round(height * 0.5))),
        axes,
        0.0,
        0.0,
        360.0,
        1.0,
        thickness=-1,
    )

    shared_detail = np.minimum(
        compute_alignment_detail_map(reference_gray),
        compute_alignment_detail_map(frame_gray),
    )
    detail_floor = max(0.01, float(np.percentile(shared_detail, 62)))
    detail_mask = (shared_detail >= detail_floor).astype(np.float32)
    breathing_mask = detail_mask * center_mask
    if alignment_mask is not None:
        breathing_mask *= np.clip(alignment_mask.astype(np.float32) / 255.0, 0.0, 1.0)

    breathing_mask = cv2.GaussianBlur(breathing_mask.astype(np.float32), (0, 0), 1.2)
    if float(np.mean(breathing_mask > 0.08)) < 0.03:
        return None
    return np.clip(breathing_mask, 0.0, 1.0).astype(np.float32)


def resolve_breathing_scale_candidates(image_shape: tuple[int, int]) -> list[float]:
    min_edge = min(image_shape)
    if min_edge >= 300:
        coarse_candidates = np.linspace(0.66, 1.48, 42, dtype=np.float32)
    elif min_edge >= 180:
        coarse_candidates = np.linspace(0.72, 1.42, 36, dtype=np.float32)
    else:
        coarse_candidates = np.linspace(0.78, 1.36, 30, dtype=np.float32)
    return [float(candidate) for candidate in coarse_candidates]


def search_breathing_similarity_warp(
    reference_gray: np.ndarray,
    frame_gray: np.ndarray,
    breathing_mask: np.ndarray,
    base_residual: float,
) -> tuple[np.ndarray, float]:
    best_warp, best_residual = search_breathing_similarity_warp_phase_guided(
        reference_gray,
        frame_gray,
        breathing_mask,
        base_residual,
    )
    improvement = base_residual - best_residual
    improvement_ratio = improvement / max(base_residual, 1e-6)
    if improvement > 0.00025 and improvement_ratio > 0.003:
        return best_warp, best_residual
    return search_breathing_similarity_warp_exhaustive(
        reference_gray,
        frame_gray,
        breathing_mask,
        base_residual,
    )


def search_breathing_similarity_warp_phase_guided(
    reference_gray: np.ndarray,
    frame_gray: np.ndarray,
    breathing_mask: np.ndarray,
    base_residual: float,
) -> tuple[np.ndarray, float]:
    scale_candidates = resolve_breathing_scale_candidates(reference_gray.shape[:2])
    coarse_scale_step = scale_candidates[1] - scale_candidates[0] if len(scale_candidates) >= 2 else 0.02

    best_warp = build_center_scale_warp(1.0, reference_gray.shape[:2])
    best_residual = base_residual
    phase_search_context = build_breathing_phase_search_context(reference_gray, breathing_mask)
    coarse_results: list[tuple[float, float, float, np.ndarray, float, float]] = []

    for candidate_scale in scale_candidates:
        candidate_warp, candidate_residual, response, shift_x, shift_y = evaluate_phase_guided_breathing_candidate(
            reference_gray,
            frame_gray,
            breathing_mask,
            candidate_scale,
            phase_search_context,
        )
        coarse_results.append(
            (
                float(candidate_residual),
                -float(response),
                float(candidate_scale),
                candidate_warp.astype(np.float32),
                float(shift_x),
                float(shift_y),
            )
        )
        if candidate_residual < best_residual:
            best_residual = candidate_residual
            best_warp = candidate_warp

    if coarse_results:
        top_coarse_results = sorted(coarse_results, key=lambda item: (item[0], item[1]))[:3]
    else:
        top_coarse_results = []

    fine_scale_candidates: list[float] = []
    fine_scale_offsets = np.linspace(-coarse_scale_step * 0.72, coarse_scale_step * 0.72, 7, dtype=np.float32)
    for _, _, coarse_scale, _, _, _ in top_coarse_results:
        for scale_offset in fine_scale_offsets:
            fine_scale_candidates.append(max(0.58, float(coarse_scale) + float(scale_offset)))

    if not fine_scale_candidates:
        best_scale = estimate_uniform_scale_from_warp(best_warp)
        fine_scale_candidates.append(best_scale)

    unique_fine_scale_candidates: list[float] = []
    seen_scale_keys: set[int] = set()
    for candidate_scale in sorted(fine_scale_candidates):
        scale_key = int(round(float(candidate_scale) * 1000.0))
        if scale_key in seen_scale_keys:
            continue
        seen_scale_keys.add(scale_key)
        unique_fine_scale_candidates.append(float(candidate_scale))

    for candidate_scale in unique_fine_scale_candidates:
        coarse_translation_limit = resolve_breathing_translation_limit(candidate_scale, reference_gray.shape[:2])
        coarse_translation_step = resolve_breathing_translation_step(coarse_translation_limit)
        fine_translation_step = max(0.65, coarse_translation_step * 0.18)
        fine_translation_radius = max(1.25, fine_translation_step * 2.2)
        fine_translation_offsets = np.linspace(
            -fine_translation_radius,
            fine_translation_radius,
            5,
            dtype=np.float32,
        )
        candidate_warp, candidate_residual, _, shift_x, shift_y = evaluate_phase_guided_breathing_candidate(
            reference_gray,
            frame_gray,
            breathing_mask,
            candidate_scale,
            phase_search_context,
        )
        if candidate_residual < best_residual:
            best_residual = candidate_residual
            best_warp = candidate_warp

        base_warp = build_center_scale_warp(candidate_scale, reference_gray.shape[:2])
        for offset_x in fine_translation_offsets:
            for offset_y in fine_translation_offsets:
                refined_warp = offset_alignment_warp(
                    base_warp,
                    float(shift_x) + float(offset_x),
                    float(shift_y) + float(offset_y),
                )
                refined_residual = evaluate_breathing_warp_residual(
                    reference_gray,
                    frame_gray,
                    breathing_mask,
                    refined_warp,
                )
                if refined_residual < best_residual:
                    best_residual = refined_residual
                    best_warp = refined_warp

    return best_warp.astype(np.float32), float(best_residual)


def search_breathing_similarity_warp_exhaustive(
    reference_gray: np.ndarray,
    frame_gray: np.ndarray,
    breathing_mask: np.ndarray,
    base_residual: float,
) -> tuple[np.ndarray, float]:
    scale_candidates = resolve_breathing_scale_candidates(reference_gray.shape[:2])
    coarse_scale_step = scale_candidates[1] - scale_candidates[0] if len(scale_candidates) >= 2 else 0.02

    best_warp = build_center_scale_warp(1.0, reference_gray.shape[:2])
    best_residual = base_residual

    for candidate_scale in scale_candidates:
        translation_limit = resolve_breathing_translation_limit(candidate_scale, reference_gray.shape[:2])
        translation_step = resolve_breathing_translation_step(translation_limit)
        translation_candidates = build_breathing_translation_candidates(translation_limit, translation_step)
        base_warp = build_center_scale_warp(candidate_scale, reference_gray.shape[:2])

        for offset_x in translation_candidates:
            for offset_y in translation_candidates:
                candidate_warp = offset_alignment_warp(base_warp, offset_x, offset_y)
                candidate_residual = evaluate_breathing_warp_residual(
                    reference_gray,
                    frame_gray,
                    breathing_mask,
                    candidate_warp,
                )
                if candidate_residual < best_residual:
                    best_residual = candidate_residual
                    best_warp = candidate_warp

    best_scale = estimate_uniform_scale_from_warp(best_warp)
    best_offset_x = float(best_warp[0, 2] - build_center_scale_warp(best_scale, reference_gray.shape[:2])[0, 2])
    best_offset_y = float(best_warp[1, 2] - build_center_scale_warp(best_scale, reference_gray.shape[:2])[1, 2])
    fine_scale_offsets = np.linspace(-coarse_scale_step * 0.75, coarse_scale_step * 0.75, 11, dtype=np.float32)
    coarse_translation_limit = resolve_breathing_translation_limit(best_scale, reference_gray.shape[:2])
    coarse_translation_step = resolve_breathing_translation_step(coarse_translation_limit)
    fine_translation_step = max(0.75, coarse_translation_step * 0.32)
    fine_translation_radius = max(1.5, coarse_translation_step * 1.4)
    fine_translation_offsets = np.linspace(
        -fine_translation_radius,
        fine_translation_radius,
        9,
        dtype=np.float32,
    )

    for scale_offset in fine_scale_offsets:
        candidate_scale = max(0.58, best_scale + float(scale_offset))
        base_warp = build_center_scale_warp(candidate_scale, reference_gray.shape[:2])
        for offset_x in fine_translation_offsets:
            for offset_y in fine_translation_offsets:
                candidate_warp = offset_alignment_warp(
                    base_warp,
                    best_offset_x + float(offset_x),
                    best_offset_y + float(offset_y),
                )
                candidate_residual = evaluate_breathing_warp_residual(
                    reference_gray,
                    frame_gray,
                    breathing_mask,
                    candidate_warp,
                )
                if candidate_residual < best_residual:
                    best_residual = candidate_residual
                    best_warp = candidate_warp

    return best_warp.astype(np.float32), float(best_residual)


def build_breathing_phase_search_context(
    reference_gray: np.ndarray,
    breathing_mask: np.ndarray,
) -> tuple[slice, slice, np.ndarray, np.ndarray, float] | None:
    search_mask = np.clip(breathing_mask.astype(np.float32), 0.0, 1.0)
    active_pixels = cv2.findNonZero((search_mask >= 0.08).astype(np.uint8))
    if active_pixels is None:
        return None

    x, y, width, height = cv2.boundingRect(active_pixels)
    padding = max(8, int(round(max(width, height) * 0.12)))
    left = max(0, x - padding)
    top = max(0, y - padding)
    right = min(reference_gray.shape[1], x + width + padding)
    bottom = min(reference_gray.shape[0], y + height + padding)
    if right - left < 24 or bottom - top < 24:
        return None

    phase_weight = search_mask[top:bottom, left:right].astype(np.float32)
    phase_weight = cv2.GaussianBlur(phase_weight, (0, 0), 1.0)
    if float(np.mean(phase_weight > 0.05)) < 0.05:
        return None

    hanning_window = cv2.createHanningWindow((phase_weight.shape[1], phase_weight.shape[0]), cv2.CV_32F)
    phase_weight = np.clip(phase_weight * hanning_window, 0.0, 1.0).astype(np.float32)
    weight_sum = float(np.sum(phase_weight))
    if weight_sum <= 1e-4:
        return None

    reference_weighted = normalize_breathing_phase_input(
        reference_gray[top:bottom, left:right],
        phase_weight,
        weight_sum,
    )
    return slice(top, bottom), slice(left, right), phase_weight, reference_weighted, weight_sum


def normalize_breathing_phase_input(
    image_region: np.ndarray,
    phase_weight: np.ndarray,
    weight_sum: float,
) -> np.ndarray:
    image_float = image_region.astype(np.float32)
    weighted_mean = float(np.sum(image_float * phase_weight) / max(weight_sum, 1e-6))
    return ((image_float - weighted_mean) * phase_weight).astype(np.float32)


def estimate_breathing_phase_translation(
    scaled_frame: np.ndarray,
    phase_search_context: tuple[slice, slice, np.ndarray, np.ndarray, float] | None,
) -> tuple[float, float, float]:
    if phase_search_context is None:
        return 0.0, 0.0, 0.0

    slice_y, slice_x, phase_weight, reference_weighted, weight_sum = phase_search_context
    candidate_weighted = normalize_breathing_phase_input(
        scaled_frame[slice_y, slice_x],
        phase_weight,
        weight_sum,
    )
    if float(candidate_weighted.std()) < 1e-4 or float(reference_weighted.std()) < 1e-4:
        return 0.0, 0.0, 0.0

    try:
        (shift_x, shift_y), response = cv2.phaseCorrelate(reference_weighted, candidate_weighted)
    except cv2.error:
        return 0.0, 0.0, 0.0

    if not np.isfinite(shift_x) or not np.isfinite(shift_y) or not np.isfinite(response):
        return 0.0, 0.0, 0.0
    return float(shift_x), float(shift_y), float(max(0.0, response))


def evaluate_phase_guided_breathing_candidate(
    reference_gray: np.ndarray,
    frame_gray: np.ndarray,
    breathing_mask: np.ndarray,
    candidate_scale: float,
    phase_search_context: tuple[slice, slice, np.ndarray, np.ndarray, float] | None,
) -> tuple[np.ndarray, float, float, float, float]:
    image_shape = reference_gray.shape[:2]
    base_warp = build_center_scale_warp(candidate_scale, image_shape)
    scaled_frame = cv2.warpAffine(
        frame_gray,
        base_warp,
        (reference_gray.shape[1], reference_gray.shape[0]),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT,
    )
    shift_x, shift_y, response = estimate_breathing_phase_translation(scaled_frame, phase_search_context)
    translation_limit = resolve_breathing_translation_limit(candidate_scale, image_shape)
    shift_x = float(np.clip(shift_x, -translation_limit, translation_limit))
    shift_y = float(np.clip(shift_y, -translation_limit, translation_limit))
    candidate_warp = offset_alignment_warp(base_warp, shift_x, shift_y)
    candidate_residual = evaluate_breathing_warp_residual(
        reference_gray,
        frame_gray,
        breathing_mask,
        candidate_warp,
    )
    return candidate_warp.astype(np.float32), float(candidate_residual), float(response), shift_x, shift_y


def resolve_breathing_translation_limit(scale: float, image_shape: tuple[int, int]) -> float:
    max_edge = float(max(image_shape))
    scale_delta = abs(float(scale) - 1.0)
    dynamic_limit = max_edge * (0.02 + scale_delta * 0.18)
    return float(np.clip(dynamic_limit, 8.0, max_edge * 0.20))


def resolve_breathing_translation_step(translation_limit: float) -> float:
    return float(max(2.0, round(float(translation_limit) / 4.0)))


def build_breathing_translation_candidates(translation_limit: float, translation_step: float) -> list[float]:
    if translation_limit <= 0.0:
        return [0.0]
    candidates = np.arange(
        -translation_limit,
        translation_limit + translation_step * 0.5,
        translation_step,
        dtype=np.float32,
    )
    if candidates.size == 0:
        return [0.0]
    return [float(candidate) for candidate in candidates]


def offset_alignment_warp(warp_matrix: np.ndarray, offset_x: float, offset_y: float) -> np.ndarray:
    adjusted = warp_matrix.astype(np.float32).copy()
    adjusted[0, 2] += float(offset_x)
    adjusted[1, 2] += float(offset_y)
    return adjusted


def evaluate_breathing_warp_residual(
    reference_gray: np.ndarray,
    frame_gray: np.ndarray,
    breathing_mask: np.ndarray,
    warp_matrix: np.ndarray,
) -> float:
    aligned = cv2.warpAffine(
        frame_gray,
        warp_matrix,
        (reference_gray.shape[1], reference_gray.shape[0]),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT,
    )
    return compute_masked_residual(reference_gray, aligned, breathing_mask)


def estimate_uniform_scale_from_warp(warp_matrix: np.ndarray) -> float:
    scale_x = float(np.hypot(warp_matrix[0, 0], warp_matrix[1, 0]))
    scale_y = float(np.hypot(warp_matrix[0, 1], warp_matrix[1, 1]))
    if scale_x <= 1e-6 and scale_y <= 1e-6:
        return 1.0
    if scale_y <= 1e-6:
        return scale_x
    if scale_x <= 1e-6:
        return scale_y
    return float((scale_x + scale_y) * 0.5)


def build_center_scale_warp(scale: float, image_shape: tuple[int, int]) -> np.ndarray:
    height, width = image_shape
    center_x = (width - 1) * 0.5
    center_y = (height - 1) * 0.5
    return np.array(
        [
            [scale, 0.0, (1.0 - scale) * center_x],
            [0.0, scale, (1.0 - scale) * center_y],
        ],
        dtype=np.float32,
    )


def is_global_alignment_improved(
    reference: np.ndarray,
    original_frame: np.ndarray,
    aligned_frame: np.ndarray,
) -> bool:
    reference_gray = cv2.GaussianBlur(build_alignment_gray(reference), (0, 0), 2.2)
    original_gray = cv2.GaussianBlur(build_alignment_gray(original_frame), (0, 0), 2.2)
    aligned_gray = cv2.GaussianBlur(build_alignment_gray(aligned_frame), (0, 0), 2.2)
    evaluation_mask = build_alignment_mask(reference_gray, original_gray)
    if evaluation_mask is None:
        evaluation = np.ones(reference_gray.shape, dtype=np.float32)
    else:
        evaluation = cv2.GaussianBlur((evaluation_mask.astype(np.float32) / 255.0), (0, 0), 1.1)

    before_residual = compute_masked_residual(reference_gray, original_gray, evaluation)
    after_residual = compute_masked_residual(reference_gray, aligned_gray, evaluation)
    if not np.isfinite(before_residual) or not np.isfinite(after_residual):
        return False
    improvement = before_residual - after_residual
    if improvement <= 0.0008:
        return False
    return bool(after_residual <= before_residual * 0.992)


def select_best_global_alignment_candidate(
    reference_gray: np.ndarray,
    frame_gray: np.ndarray,
    alignment_mask: np.ndarray | None,
    candidates: list[tuple[str, np.ndarray]],
) -> tuple[str, np.ndarray] | None:
    if alignment_mask is None:
        evaluation_mask = np.ones(reference_gray.shape, dtype=np.float32)
    else:
        evaluation_mask = cv2.GaussianBlur(
            np.clip(alignment_mask.astype(np.float32) / 255.0, 0.0, 1.0),
            (0, 0),
            1.1,
        )

    original_residual = compute_masked_residual(reference_gray, frame_gray, evaluation_mask)
    best_candidate: tuple[str, np.ndarray] | None = None
    best_residual = original_residual

    for alignment_model, warp_matrix in candidates:
        aligned = warp_frame_to_reference(
            frame_gray,
            warp_matrix,
            reference_gray.shape[:2],
            alignment_model,
        )
        candidate_residual = compute_masked_residual(reference_gray, aligned, evaluation_mask)
        if candidate_residual < best_residual:
            best_residual = candidate_residual
            best_candidate = (alignment_model, warp_matrix.astype(np.float32))

    if best_candidate is None:
        return None

    improvement = original_residual - best_residual
    if improvement <= 0.0008:
        return None
    if best_residual > original_residual * 0.992:
        return None
    return best_candidate


def compensate_local_alignment(
    reference: np.ndarray,
    frame: np.ndarray,
    max_alignment_edge: int,
    tuning: AdaptiveStackingTuning,
) -> np.ndarray:
    aligned, _, _ = compensate_local_alignment_with_metadata(
        reference,
        frame,
        max_alignment_edge,
        tuning,
    )
    return aligned


def compensate_local_alignment_with_metadata(
    reference: np.ndarray,
    frame: np.ndarray,
    max_alignment_edge: int,
    tuning: AdaptiveStackingTuning,
    reference_validity: np.ndarray | None = None,
    frame_validity: np.ndarray | None = None,
    enforce_validity: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    if tuning.local_alignment_strength <= 0.0 or tuning.local_alignment_max_shift <= 0.0:
        return frame, None, None

    local_alignment_edge = min(max_alignment_edge, MAX_LOCAL_ALIGNMENT_EDGE)
    scale = min(1.0, local_alignment_edge / float(max(reference.shape[:2])))
    reference_small = reference
    frame_small = frame
    if scale < 1.0:
        reference_small = cv2.resize(reference, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        frame_small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    reference_gray = build_alignment_gray(reference_small)
    frame_gray = build_alignment_gray(frame_small)

    flow, support_mask = estimate_local_alignment_flow(
        reference_gray,
        frame_gray,
        tuning.local_alignment_max_shift * scale,
    )
    validity_support = np.minimum(
        resize_validity_mask(reference_validity, support_mask.shape[:2]),
        resize_validity_mask(frame_validity, support_mask.shape[:2]),
    )
    support_mask *= validity_support
    flow *= validity_support[..., None]
    if float(np.mean(support_mask)) < 0.02:
        return frame, None, None

    if scale < 1.0:
        flow = cv2.resize(flow, (reference.shape[1], reference.shape[0]), interpolation=cv2.INTER_LINEAR)
        flow /= scale
        support_mask = cv2.resize(
            support_mask,
            (reference.shape[1], reference.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    warped = remap_with_flow(
        frame,
        flow,
        border_mode=(cv2.BORDER_CONSTANT if enforce_validity else cv2.BORDER_REFLECT),
    )
    improvement_scale = measure_local_alignment_improvement(reference, frame, warped, support_mask)
    if improvement_scale <= 0.0:
        return frame, None, None

    blend_mask = np.clip(
        cv2.GaussianBlur(support_mask, (0, 0), max(1.2, tuning.mask_blur_sigma * 0.5))
        * tuning.local_alignment_strength
        * improvement_scale,
        0.0,
        1.0,
    )
    if float(np.mean(blend_mask)) < 0.01:
        return frame, None, None
    return (
        blend_images(frame, warped, blend_mask),
        flow.astype(np.float32),
        blend_mask.astype(np.float32),
    )


def build_alignment_gray(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (0, 0), 0.9)
    return gray.astype(np.float32) / 255.0


def measure_local_alignment_improvement(
    reference: np.ndarray,
    original_frame: np.ndarray,
    warped_frame: np.ndarray,
    support_mask: np.ndarray,
) -> float:
    if float(np.mean(support_mask)) < 0.02:
        return 0.0

    reference_gray = build_alignment_gray(reference)
    original_gray = build_alignment_gray(original_frame)
    warped_gray = build_alignment_gray(warped_frame)
    evaluation_mask = build_local_alignment_evaluation_mask(reference_gray, original_gray, support_mask)
    coverage = float(np.mean(evaluation_mask > 0.05))
    if coverage < 0.015:
        return 0.0

    before_residual = compute_masked_residual(reference_gray, original_gray, evaluation_mask)
    after_residual = compute_masked_residual(reference_gray, warped_gray, evaluation_mask)
    if not np.isfinite(before_residual) or not np.isfinite(after_residual):
        return 0.0

    improvement = before_residual - after_residual
    improvement_ratio = improvement / max(before_residual, 1e-6)
    if improvement <= 0.0015 or improvement_ratio <= 0.025:
        return 0.0

    return float(np.clip(0.35 + improvement_ratio * 3.4, 0.0, 1.0))


def build_local_alignment_evaluation_mask(
    reference_gray: np.ndarray,
    frame_gray: np.ndarray,
    support_mask: np.ndarray,
) -> np.ndarray:
    shared_detail = np.minimum(
        compute_alignment_detail_map(reference_gray),
        compute_alignment_detail_map(frame_gray),
    )
    detail_floor = max(0.01, float(np.percentile(shared_detail, 62)))
    detail_mask = (shared_detail >= detail_floor).astype(np.float32)
    evaluation_mask = cv2.GaussianBlur(
        np.clip(support_mask, 0.0, 1.0).astype(np.float32) * detail_mask,
        (0, 0),
        1.0,
    )
    return np.clip(evaluation_mask, 0.0, 1.0).astype(np.float32)


def compute_masked_residual(
    reference_gray: np.ndarray,
    frame_gray: np.ndarray,
    evaluation_mask: np.ndarray,
) -> float:
    weighted_difference = np.abs(reference_gray - frame_gray).astype(np.float32) * evaluation_mask
    normalization = float(np.sum(evaluation_mask))
    if normalization <= 1e-6:
        return float("inf")
    return float(np.sum(weighted_difference) / normalization)


def estimate_local_alignment_flow(
    reference_gray: np.ndarray,
    frame_gray: np.ndarray,
    max_shift: float,
) -> tuple[np.ndarray, np.ndarray]:
    if max_shift <= 0.0:
        height, width = reference_gray.shape[:2]
        return np.zeros((height, width, 2), dtype=np.float32), np.zeros((height, width), dtype=np.float32)

    height, width = reference_gray.shape[:2]
    accumulated_flow = np.zeros((height, width, 2), dtype=np.float32)
    accumulated_support = np.zeros((height, width), dtype=np.float32)

    for scale in determine_local_alignment_scales(max_shift, (height, width)):
        if scale < 1.0:
            scaled_width = max(32, int(round(width * scale)))
            scaled_height = max(32, int(round(height * scale)))
            reference_scaled = cv2.resize(
                reference_gray,
                (scaled_width, scaled_height),
                interpolation=cv2.INTER_AREA,
            )
            frame_scaled = cv2.resize(
                frame_gray,
                (scaled_width, scaled_height),
                interpolation=cv2.INTER_AREA,
            )
            flow_scaled = cv2.resize(
                accumulated_flow,
                (scaled_width, scaled_height),
                interpolation=cv2.INTER_LINEAR,
            ).astype(np.float32)
            flow_scaled *= scale
        else:
            reference_scaled = reference_gray
            frame_scaled = frame_gray
            flow_scaled = accumulated_flow.copy()

        prewarped_frame = remap_with_flow(frame_scaled, flow_scaled)
        delta_flow, scale_support = estimate_local_alignment_flow_single_scale(
            reference_scaled,
            prewarped_frame,
            max_shift * scale,
        )
        if float(np.max(scale_support)) <= 1e-4:
            continue

        flow_scaled = clip_flow_magnitude(flow_scaled + delta_flow, max_shift * scale)
        if scale < 1.0:
            accumulated_flow = cv2.resize(
                flow_scaled,
                (width, height),
                interpolation=cv2.INTER_LINEAR,
            ).astype(np.float32)
            accumulated_flow /= scale
            resized_support = cv2.resize(
                scale_support,
                (width, height),
                interpolation=cv2.INTER_LINEAR,
            ).astype(np.float32)
        else:
            accumulated_flow = flow_scaled.astype(np.float32)
            resized_support = scale_support.astype(np.float32)

        accumulated_flow = clip_flow_magnitude(accumulated_flow, max_shift)
        accumulated_support = np.maximum(accumulated_support, resized_support)

    accumulated_flow = cv2.GaussianBlur(accumulated_flow, (0, 0), 1.8)
    accumulated_flow = clip_flow_magnitude(accumulated_flow, max_shift)
    accumulated_support = cv2.GaussianBlur(accumulated_support, (0, 0), 1.6)
    accumulated_support = np.clip(accumulated_support, 0.0, 1.0).astype(np.float32)
    return accumulated_flow.astype(np.float32), accumulated_support


def determine_local_alignment_scales(
    max_shift: float,
    image_shape: tuple[int, int],
) -> list[float]:
    min_edge = min(image_shape)
    scales: list[float] = []
    if max_shift >= 8.0 and min_edge >= 280:
        scales.append(0.25)
    if max_shift >= 5.0 and min_edge >= 220:
        scales.append(0.35)
    if max_shift >= 2.6 and min_edge >= 150:
        scales.append(0.6)
    scales.append(1.0)
    return scales


def estimate_local_alignment_flow_single_scale(
    reference_gray: np.ndarray,
    frame_gray: np.ndarray,
    max_shift: float,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = reference_gray.shape[:2]
    patch_size = int(np.clip(min(height, width) // 3 + max_shift * 6.0, 44, 108))
    if patch_size % 2 == 1:
        patch_size += 1
    step = max(14, int(round(patch_size * 0.36)))
    if patch_size >= min(height, width):
        return np.zeros((height, width, 2), dtype=np.float32), np.zeros((height, width), dtype=np.float32)

    hanning_window = cv2.createHanningWindow((patch_size, patch_size), cv2.CV_32F)
    flow_x = np.zeros((height, width), dtype=np.float32)
    flow_y = np.zeros((height, width), dtype=np.float32)
    support = np.zeros((height, width), dtype=np.float32)

    for top in range(0, height - patch_size + 1, step):
        for left in range(0, width - patch_size + 1, step):
            reference_patch = reference_gray[top : top + patch_size, left : left + patch_size]
            frame_patch = frame_gray[top : top + patch_size, left : left + patch_size]
            detail = min(float(reference_patch.std()), float(frame_patch.std()))
            if detail < 0.010:
                continue

            try:
                (shift_x, shift_y), response = cv2.phaseCorrelate(
                    reference_patch * hanning_window,
                    frame_patch * hanning_window,
                )
            except cv2.error:
                continue

            shift_magnitude = float(np.hypot(shift_x, shift_y))
            if response < 0.009 or shift_magnitude > max_shift * 2.55:
                continue

            patch_weight = (
                hanning_window
                * float(np.clip(response, 0.0, 1.0))
                * min(1.0, detail / 0.12)
            ).astype(np.float32)
            flow_x[top : top + patch_size, left : left + patch_size] += patch_weight * float(shift_x)
            flow_y[top : top + patch_size, left : left + patch_size] += patch_weight * float(shift_y)
            support[top : top + patch_size, left : left + patch_size] += patch_weight

    valid = support > 1e-5
    if not np.any(valid):
        return np.zeros((height, width, 2), dtype=np.float32), np.zeros((height, width), dtype=np.float32)

    flow = np.zeros((height, width, 2), dtype=np.float32)
    flow[..., 0][valid] = flow_x[valid] / support[valid]
    flow[..., 1][valid] = flow_y[valid] / support[valid]
    flow = cv2.GaussianBlur(flow, (0, 0), 2.1)
    flow = clip_flow_magnitude(flow, max_shift)

    normalized_support = np.zeros_like(support, dtype=np.float32)
    support_floor = max(1e-6, float(np.percentile(support[valid], 80)))
    normalized_support[valid] = np.clip(support[valid] / support_floor, 0.0, 1.0)
    normalized_support = cv2.GaussianBlur(normalized_support, (0, 0), 1.5)
    return flow, normalized_support.astype(np.float32)


def clip_flow_magnitude(flow: np.ndarray, max_shift: float) -> np.ndarray:
    if max_shift <= 0.0:
        return np.zeros_like(flow, dtype=np.float32)
    magnitude = np.linalg.norm(flow, axis=2)
    scale = np.minimum(1.0, max_shift / np.maximum(magnitude, 1e-6))
    return (flow * scale[..., None]).astype(np.float32)


def remap_with_flow(
    image: np.ndarray,
    flow: np.ndarray,
    border_mode: int = cv2.BORDER_REFLECT,
) -> np.ndarray:
    grid_x, grid_y = np.meshgrid(
        np.arange(image.shape[1], dtype=np.float32),
        np.arange(image.shape[0], dtype=np.float32),
    )
    map_x = grid_x + flow[..., 0].astype(np.float32)
    map_y = grid_y + flow[..., 1].astype(np.float32)
    return cv2.remap(
        image,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=border_mode,
        borderValue=0,
    )


def build_focus_radial_flow(
    image_shape: tuple[int, int],
    coefficients: np.ndarray | None,
) -> np.ndarray:
    height, width = image_shape
    if coefficients is None or len(coefficients) < 2:
        return np.zeros((height, width, 2), dtype=np.float32)
    center_x = (width - 1) * 0.5
    center_y = (height - 1) * 0.5
    grid_y, grid_x = np.indices((height, width), dtype=np.float32)
    delta_x = grid_x - center_x
    delta_y = grid_y - center_y
    radius_squared = (
        np.square(delta_x / max(1.0, center_x))
        + np.square(delta_y / max(1.0, center_y))
    )
    radial_scale = (
        float(coefficients[0]) * radius_squared
        + float(coefficients[1]) * np.square(radius_squared)
    ).astype(np.float32)
    return np.stack([delta_x * radial_scale, delta_y * radial_scale], axis=2).astype(np.float32)


def estimate_focus_radial_model(
    flow: np.ndarray,
    support_mask: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    height, width = flow.shape[:2]
    center_x = (width - 1) * 0.5
    center_y = (height - 1) * 0.5
    grid_y, grid_x = np.indices((height, width), dtype=np.float32)
    delta_x = grid_x - center_x
    delta_y = grid_y - center_y
    radius_squared = (
        np.square(delta_x / max(1.0, center_x))
        + np.square(delta_y / max(1.0, center_y))
    )
    valid = (
        (support_mask >= 0.12)
        & (radius_squared >= 0.04)
        & np.isfinite(flow[..., 0])
        & np.isfinite(flow[..., 1])
    )
    if int(np.sum(valid)) < 80:
        return None, None
    weights = np.sqrt(np.clip(support_mask[valid], 0.0, 1.0)).astype(np.float64)
    design_x = np.stack(
        [delta_x[valid] * radius_squared[valid], delta_x[valid] * np.square(radius_squared[valid])],
        axis=1,
    )
    design_y = np.stack(
        [delta_y[valid] * radius_squared[valid], delta_y[valid] * np.square(radius_squared[valid])],
        axis=1,
    )
    design = np.concatenate([design_x, design_y], axis=0).astype(np.float64)
    observations = np.concatenate([flow[..., 0][valid], flow[..., 1][valid]]).astype(np.float64)
    combined_weights = np.concatenate([weights, weights])
    try:
        coefficients, _, _, _ = np.linalg.lstsq(
            design * combined_weights[:, None],
            observations * combined_weights,
            rcond=None,
        )
    except np.linalg.LinAlgError:
        return None, None
    coefficients = np.clip(coefficients, -0.08, 0.08).astype(np.float32)
    radial_flow = build_focus_radial_flow((height, width), coefficients)
    weighted_error = np.linalg.norm((flow - radial_flow)[valid], axis=1)
    original_magnitude = np.linalg.norm(flow[valid], axis=1)
    if float(np.median(weighted_error)) >= float(np.median(original_magnitude)) * 0.96:
        return None, None
    return coefficients, radial_flow


def apply_local_alignment_to_validity(
    validity_mask: np.ndarray | None,
    local_flow: np.ndarray | None,
    local_blend_mask: np.ndarray | None,
    radial_coefficients: np.ndarray | None = None,
) -> np.ndarray:
    if validity_mask is None:
        if local_flow is None:
            raise FocusStackingError("缺少 validity mask，無法驗證 local flow 邊界。")
        validity_mask = np.ones(local_flow.shape[:2], dtype=np.float32)
    resolved = np.clip(validity_mask, 0.0, 1.0).astype(np.float32)
    radial_flow = build_focus_radial_flow(resolved.shape[:2], radial_coefficients)
    if radial_coefficients is not None:
        resolved = remap_with_flow(
            resolved,
            radial_flow,
            border_mode=cv2.BORDER_CONSTANT,
        ).astype(np.float32)
    if local_flow is None or local_blend_mask is None:
        return np.clip(resolved, 0.0, 1.0).astype(np.float32)
    warped = remap_with_flow(
        resolved,
        local_flow,
        border_mode=cv2.BORDER_CONSTANT,
    ).astype(np.float32)
    blend_mask = np.clip(local_blend_mask, 0.0, 1.0).astype(np.float32)
    return np.clip(
        resolved * (1.0 - blend_mask) + np.minimum(resolved, warped) * blend_mask,
        0.0,
        1.0,
    ).astype(np.float32)


def rebuild_aligned_frames_from_metadata(
    frames: list[np.ndarray],
    alignment_metadata: list[FrameAlignmentMetadata],
    reference_index: int,
    source_validity_masks: list[np.ndarray] | None = None,
) -> list[np.ndarray]:
    reference_shape = frames[reference_index].shape[:2]
    rebuilt: list[np.ndarray] = []
    for frame_index, (frame, metadata) in enumerate(zip(frames, alignment_metadata)):
        source_validity = (
            source_validity_masks[frame_index]
            if source_validity_masks is not None
            else np.ones(frame.shape[:2], dtype=np.float32)
        )
        if frame_index == reference_index:
            rebuilt.append(frame)
            metadata.validity_mask = resize_validity_mask(source_validity, reference_shape)
            continue
        resolved_warp = metadata.calibrated_warp_matrix
        if resolved_warp is None:
            resolved_warp = metadata.warp_matrix
        if resolved_warp is None or metadata.alignment_model is None:
            globally_aligned = resize_frame_to_target_shape(frame, reference_shape)
            global_validity = resize_validity_mask(source_validity, reference_shape)
        else:
            globally_aligned = warp_frame_to_reference(
                frame,
                resolved_warp,
                reference_shape,
                metadata.alignment_model,
                border_mode=cv2.BORDER_CONSTANT,
            )
            global_validity = warp_validity_mask_to_reference(
                source_validity,
                resolved_warp,
                reference_shape,
                metadata.alignment_model,
            )
        radial_coefficients = (
            metadata.calibrated_radial_coefficients
            if metadata.calibrated_radial_coefficients is not None
            else metadata.focus_radial_coefficients
        )
        radial_flow = build_focus_radial_flow(reference_shape, radial_coefficients)
        if radial_coefficients is not None:
            globally_aligned = remap_with_flow(
                globally_aligned,
                radial_flow,
                border_mode=cv2.BORDER_CONSTANT,
            )
        if metadata.local_flow is not None and metadata.local_blend_mask is not None:
            locally_aligned = remap_with_flow(
                globally_aligned,
                metadata.local_flow,
                border_mode=cv2.BORDER_CONSTANT,
            )
            globally_aligned = blend_images(globally_aligned, locally_aligned, metadata.local_blend_mask)
        metadata.validity_mask = apply_local_alignment_to_validity(
            global_validity,
            metadata.local_flow,
            metadata.local_blend_mask,
            radial_coefficients=radial_coefficients,
        )
        rebuilt.append(globally_aligned)
    return rebuilt


def blend_images(base: np.ndarray, warped: np.ndarray, blend_mask: np.ndarray) -> np.ndarray:
    blended = (
        base.astype(np.float32) * (1.0 - blend_mask[..., None])
        + warped.astype(np.float32) * blend_mask[..., None]
    )
    return np.clip(blended, 0, 255).astype(np.uint8)


def focus_measure(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (0, 0), 0.9)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient_energy = cv2.magnitude(sobel_x, sobel_y)
    laplacian_energy = np.abs(laplacian)

    energy = (
        cv2.GaussianBlur(laplacian_energy, (0, 0), 1.2) * 0.72
        + cv2.GaussianBlur(gradient_energy, (0, 0), 1.8) * 0.28
    )
    return energy.astype(np.float32)


def smooth_focus_maps(focus_maps: np.ndarray) -> np.ndarray:
    return np.stack(
        [cv2.GaussianBlur(focus_map, (0, 0), 1.0) for focus_map in focus_maps],
        axis=0,
    ).astype(np.float32)


def build_selection_score_maps(images: np.ndarray, focus_maps: np.ndarray) -> np.ndarray:
    sharpness = smooth_focus_maps(focus_maps)
    consistency_score = compute_focus_consistency_score_maps(sharpness)
    photometric_stability = compute_photometric_stability_score_maps(images)
    alignment_reliability = compute_alignment_reliability_score_maps(images)
    reliability = np.clip(
        (0.34 + 0.66 * consistency_score)
        * (0.58 + 0.42 * photometric_stability)
        * np.maximum(0.58, alignment_reliability),
        0.28,
        1.0,
    )
    return np.stack(
        [cv2.GaussianBlur(sharpness[index] * reliability[index], (0, 0), 0.9) for index in range(images.shape[0])],
        axis=0,
    ).astype(np.float32)


def build_selection_score_maps_memory_efficient(
    images: np.ndarray,
    focus_maps: np.ndarray,
    reliability_preview_edge: int = 520,
) -> np.ndarray:
    """Preserve full-size focus scores while estimating broad reliability at preview scale."""
    frame_count = images.shape[0]
    for frame_index in range(frame_count):
        focus_maps[frame_index] = cv2.GaussianBlur(focus_maps[frame_index], (0, 0), 1.0)

    preview_scale = min(1.0, reliability_preview_edge / float(max(images.shape[1:3])))
    preview_width = max(32, int(round(images.shape[2] * preview_scale)))
    preview_height = max(32, int(round(images.shape[1] * preview_scale)))
    preview_images = np.stack(
        [
            cv2.resize(
                image,
                (preview_width, preview_height),
                interpolation=cv2.INTER_AREA if preview_scale < 1.0 else cv2.INTER_LINEAR,
            )
            for image in images
        ],
        axis=0,
    )

    blurred_preview = np.stack(
        [cv2.GaussianBlur(image.astype(np.float32), (0, 0), 5.0) for image in preview_images],
        axis=0,
    )
    temporal_preview_median = np.median(blurred_preview, axis=0).astype(np.float32)
    photometric_deviations = np.mean(
        np.abs(blurred_preview - temporal_preview_median[None, ...]),
        axis=(1, 2, 3),
    )
    photometric_scores = convert_deviation_values_to_scores(photometric_deviations, minimum_score=0.35)
    del blurred_preview, temporal_preview_median

    low_frequency_stack = []
    for image in preview_images:
        gray = build_alignment_gray(image)
        low_pass = cv2.GaussianBlur(gray, (0, 0), 4.2)
        local_mean = cv2.GaussianBlur(low_pass, (0, 0), 7.4)
        low_frequency_stack.append((low_pass - local_mean).astype(np.float32))
    normalized_stack = np.stack(low_frequency_stack, axis=0)
    temporal_median = np.median(normalized_stack, axis=0).astype(np.float32)
    difference_stack = np.abs(normalized_stack - temporal_median[None, ...]).astype(np.float32)
    alignment_preview = convert_difference_stack_to_score_maps(
        difference_stack,
        minimum_score=0.52,
        blur_sigma=1.2,
    )
    del preview_images, low_frequency_stack, normalized_stack, temporal_median, difference_stack

    decision_maps = np.empty_like(focus_maps, dtype=np.float32)
    target_size = (images.shape[2], images.shape[1])
    for frame_index in range(frame_count):
        neighbor_maps: list[np.ndarray] = []
        if frame_index > 0:
            neighbor_maps.append(focus_maps[frame_index - 1])
        if frame_index + 1 < frame_count:
            neighbor_maps.append(focus_maps[frame_index + 1])
        if neighbor_maps:
            strongest_neighbor = np.maximum.reduce(neighbor_maps)
            neighbor_ratio = strongest_neighbor / np.maximum(focus_maps[frame_index], 1e-6)
            consistency = np.clip((neighbor_ratio - 0.04) / 0.52, 0.0, 1.0)
            if frame_index > 0 and frame_index + 1 < frame_count:
                bracket_ratio = np.minimum(
                    focus_maps[frame_index - 1],
                    focus_maps[frame_index + 1],
                ) / np.maximum(focus_maps[frame_index], 1e-6)
                consistency = np.maximum(
                    consistency,
                    np.clip((bracket_ratio - 0.02) / 0.28, 0.0, 1.0),
                )
            consistency_score = cv2.GaussianBlur(
                np.clip(0.24 + 0.76 * consistency, 0.24, 1.0).astype(np.float32),
                (0, 0),
                0.9,
            )
        else:
            consistency_score = np.ones(focus_maps.shape[1:], dtype=np.float32)

        alignment_reliability = cv2.resize(
            alignment_preview[frame_index],
            target_size,
            interpolation=cv2.INTER_LINEAR,
        ).astype(np.float32)
        reliability = np.clip(
            (0.34 + 0.66 * consistency_score)
            * (0.58 + 0.42 * photometric_scores[frame_index])
            * np.maximum(0.58, alignment_reliability),
            0.28,
            1.0,
        )
        decision_maps[frame_index] = cv2.GaussianBlur(
            focus_maps[frame_index] * reliability,
            (0, 0),
            0.9,
        )
    return decision_maps


def compute_focus_consistency_score_maps(focus_maps: np.ndarray) -> np.ndarray:
    frame_count = focus_maps.shape[0]
    if frame_count <= 2:
        return np.ones_like(focus_maps, dtype=np.float32)

    scores: list[np.ndarray] = []
    for frame_index in range(frame_count):
        neighbor_maps: list[np.ndarray] = []
        if frame_index > 0:
            neighbor_maps.append(focus_maps[frame_index - 1])
        if frame_index + 1 < frame_count:
            neighbor_maps.append(focus_maps[frame_index + 1])
        if not neighbor_maps:
            scores.append(np.ones(focus_maps.shape[1:], dtype=np.float32))
            continue

        strongest_neighbor = np.maximum.reduce(neighbor_maps)
        neighbor_ratio = strongest_neighbor / np.maximum(focus_maps[frame_index], 1e-6)
        consistency = np.clip((neighbor_ratio - 0.04) / 0.52, 0.0, 1.0)
        if frame_index > 0 and frame_index + 1 < frame_count:
            bracket_ratio = np.minimum(focus_maps[frame_index - 1], focus_maps[frame_index + 1]) / np.maximum(
                focus_maps[frame_index],
                1e-6,
            )
            consistency = np.maximum(consistency, np.clip((bracket_ratio - 0.02) / 0.28, 0.0, 1.0))
        scores.append(cv2.GaussianBlur(np.clip(0.24 + 0.76 * consistency, 0.24, 1.0), (0, 0), 0.9))

    return np.stack(scores, axis=0).astype(np.float32)


def compute_photometric_stability_score_maps(images: np.ndarray) -> np.ndarray:
    blurred_stack = np.stack(
        [cv2.GaussianBlur(image.astype(np.float32), (0, 0), 5.0) for image in images],
        axis=0,
    )
    temporal_median = np.median(blurred_stack, axis=0).astype(np.float32)
    deviations = np.mean(np.abs(blurred_stack - temporal_median[None, ...]), axis=(1, 2, 3))
    scores = convert_deviation_values_to_scores(deviations, minimum_score=0.35)
    return np.broadcast_to(scores[:, None, None], images.shape[:3]).astype(np.float32)


def compute_alignment_reliability_score_maps(images: np.ndarray) -> np.ndarray:
    low_frequency_stack = []
    for image in images:
        gray = build_alignment_gray(image)
        low_pass = cv2.GaussianBlur(gray, (0, 0), 4.2)
        local_mean = cv2.GaussianBlur(low_pass, (0, 0), 7.4)
        low_frequency_stack.append((low_pass - local_mean).astype(np.float32))

    normalized_stack = np.stack(low_frequency_stack, axis=0)
    temporal_median = np.median(normalized_stack, axis=0).astype(np.float32)
    difference_stack = np.abs(normalized_stack - temporal_median[None, ...]).astype(np.float32)
    return convert_difference_stack_to_score_maps(difference_stack, minimum_score=0.52, blur_sigma=1.2)


def convert_deviation_values_to_scores(deviation_values: np.ndarray, minimum_score: float) -> np.ndarray:
    low = float(np.percentile(deviation_values, 25))
    high = max(low + 1e-6, float(np.percentile(deviation_values, 85)))
    normalized = 1.0 - np.clip((deviation_values - low) / (high - low), 0.0, 1.0)
    return np.clip(minimum_score + (1.0 - minimum_score) * normalized, minimum_score, 1.0).astype(np.float32)


def convert_difference_stack_to_score_maps(
    difference_stack: np.ndarray,
    minimum_score: float,
    blur_sigma: float,
) -> np.ndarray:
    low = float(np.percentile(difference_stack, 55))
    high = max(low + 1e-6, float(np.percentile(difference_stack, 94)))
    score_stack = 1.0 - np.clip((difference_stack - low) / (high - low), 0.0, 1.0)
    score_stack = np.clip(
        minimum_score + (1.0 - minimum_score) * score_stack,
        minimum_score,
        1.0,
    ).astype(np.float32)
    return np.stack(
        [cv2.GaussianBlur(score_stack[index], (0, 0), blur_sigma) for index in range(score_stack.shape[0])],
        axis=0,
    ).astype(np.float32)


def normalize_alignment_model(model: str | None) -> str:
    normalized = str(model or DEFAULT_ALIGNMENT_MODEL).strip().upper()
    if normalized in {
        ALIGNMENT_MODEL_TRANSLATION,
        ALIGNMENT_MODEL_EUCLIDEAN,
        ALIGNMENT_MODEL_AFFINE,
        ALIGNMENT_MODEL_HOMOGRAPHY,
    }:
        return normalized
    raise FocusStackingError(f"不支援的對齊模型：{model}")


def normalize_reference_strategy(strategy: str | None) -> str:
    normalized = str(strategy or DEFAULT_REFERENCE_STRATEGY).strip().upper()
    if normalized in {
        REFERENCE_STRATEGY_FIRST,
        REFERENCE_STRATEGY_MIDDLE,
        REFERENCE_STRATEGY_SHARPEST,
        REFERENCE_STRATEGY_AUTO,
    }:
        return normalized
    raise FocusStackingError(f"不支援的 reference 選法：{strategy}")


def normalize_stacking_mode(mode: str | None) -> str:
    normalized = str(mode or STACKING_MODE_A).strip().upper()
    if normalized in {"", STACKING_MODE_A}:
        return STACKING_MODE_A
    if normalized == STACKING_MODE_B:
        return STACKING_MODE_B
    raise FocusStackingError(f"不支援的合成模式：{mode}")


def normalize_focus_positions(
    focus_positions: Iterable[float] | None,
    frame_count: int,
) -> np.ndarray:
    if focus_positions is None:
        positions = np.arange(frame_count, dtype=np.float32)
    else:
        positions = np.asarray(list(focus_positions), dtype=np.float32)
    if positions.shape != (frame_count,) or not np.all(np.isfinite(positions)):
        raise FocusStackingError("焦距位置數量必須與影像張數一致。")
    position_min = float(np.min(positions))
    position_range = float(np.max(positions) - position_min)
    if position_range <= 1e-6:
        return np.linspace(0.0, 1.0, frame_count, dtype=np.float32)
    return ((positions - position_min) / position_range).astype(np.float32)


def guided_filter_gray(
    guide: np.ndarray,
    source: np.ndarray,
    radius: int = 7,
    epsilon: float = 2.5e-3,
) -> np.ndarray:
    guide_float = guide.astype(np.float32)
    if guide_float.ndim == 3:
        guide_float = build_alignment_gray(guide_float)
    guide_low = float(np.percentile(guide_float, 1))
    guide_high = max(guide_low + 1e-6, float(np.percentile(guide_float, 99)))
    guide_float = np.clip((guide_float - guide_low) / (guide_high - guide_low), 0.0, 1.0)
    source_float = source.astype(np.float32)
    kernel = (max(1, radius) * 2 + 1, max(1, radius) * 2 + 1)
    mean_guide = cv2.boxFilter(guide_float, cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT)
    mean_source = cv2.boxFilter(source_float, cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT)
    correlation_guide = cv2.boxFilter(
        guide_float * guide_float,
        cv2.CV_32F,
        kernel,
        borderType=cv2.BORDER_REFLECT,
    )
    correlation_cross = cv2.boxFilter(
        guide_float * source_float,
        cv2.CV_32F,
        kernel,
        borderType=cv2.BORDER_REFLECT,
    )
    variance_guide = correlation_guide - mean_guide * mean_guide
    covariance = correlation_cross - mean_guide * mean_source
    coefficient_a = covariance / (variance_guide + max(1e-6, epsilon))
    coefficient_b = mean_source - coefficient_a * mean_guide
    mean_a = cv2.boxFilter(coefficient_a, cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT)
    mean_b = cv2.boxFilter(coefficient_b, cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT)
    return (mean_a * guide_float + mean_b).astype(np.float32)


def build_focus_volume(
    decision_maps: np.ndarray,
    guide_image: np.ndarray,
    focus_positions: Iterable[float] | None = None,
    top_k: int = 3,
) -> FocusVolumeResult:
    """Build a continuous focus-axis volume while preserving confident fine labels."""
    if decision_maps.ndim != 3 or decision_maps.shape[0] < 1:
        raise FocusStackingError("Focus volume 至少需要一張有效的焦點分數圖。")
    frame_count = decision_maps.shape[0]
    coordinates = normalize_focus_positions(focus_positions, frame_count)
    order = np.argsort(coordinates, kind="stable")
    inverse_order = np.empty(frame_count, dtype=np.int32)
    inverse_order[order] = np.arange(frame_count, dtype=np.int32)
    sorted_coordinates = coordinates[order]
    sorted_scores = np.maximum(decision_maps[order].astype(np.float32), 0.0)

    focus_axis_scores = sorted_scores.copy()
    if frame_count >= 3:
        focus_axis_scores[1:-1] = (
            sorted_scores[1:-1] * 0.72
            + sorted_scores[:-2] * 0.14
            + sorted_scores[2:] * 0.14
        )
        focus_axis_scores[0] = sorted_scores[0] * 0.86 + sorted_scores[1] * 0.14
        focus_axis_scores[-1] = sorted_scores[-1] * 0.86 + sorted_scores[-2] * 0.14

    sorted_best = np.argmax(focus_axis_scores, axis=0).astype(np.int32)
    top_focus, second_focus, margin = compute_focus_statistics(focus_axis_scores)
    peak_depth = sorted_coordinates[sorted_best].astype(np.float32)
    curvature = np.zeros_like(peak_depth, dtype=np.float32)
    if frame_count >= 3:
        interior = (sorted_best > 0) & (sorted_best < frame_count - 1)
        previous_index = np.clip(sorted_best - 1, 0, frame_count - 1)
        next_index = np.clip(sorted_best + 1, 0, frame_count - 1)
        previous_score = np.take_along_axis(focus_axis_scores, previous_index[None, ...], axis=0)[0]
        peak_score = np.take_along_axis(focus_axis_scores, sorted_best[None, ...], axis=0)[0]
        next_score = np.take_along_axis(focus_axis_scores, next_index[None, ...], axis=0)[0]
        denominator = previous_score - 2.0 * peak_score + next_score
        offset = np.zeros_like(peak_depth, dtype=np.float32)
        valid_curve = interior & (denominator < -1e-6)
        offset[valid_curve] = np.clip(
            0.5 * (previous_score[valid_curve] - next_score[valid_curve]) / denominator[valid_curve],
            -0.5,
            0.5,
        )
        previous_coordinate = sorted_coordinates[previous_index]
        next_coordinate = sorted_coordinates[next_index]
        positive_offset = offset >= 0.0
        peak_depth[positive_offset] += offset[positive_offset] * (
            next_coordinate[positive_offset] - peak_depth[positive_offset]
        )
        peak_depth[~positive_offset] += (-offset[~positive_offset]) * (
            previous_coordinate[~positive_offset] - peak_depth[~positive_offset]
        )
        curvature = np.clip(-denominator / np.maximum(peak_score, 1e-6), 0.0, 1.0).astype(np.float32)

    focus_floor = max(1e-6, float(np.percentile(top_focus, 32)) * 0.42)
    signal_confidence = np.clip(top_focus / focus_floor - 0.35, 0.0, 1.0).astype(np.float32)
    confidence = np.clip(
        np.clip(margin / 0.22, 0.0, 1.0) * 0.72
        + np.clip(curvature / 0.28, 0.0, 1.0) * 0.28,
        0.0,
        1.0,
    ) * signal_confidence
    uncertainty = np.clip(1.0 - confidence, 0.0, 1.0).astype(np.float32)

    radius = int(np.clip(round(max(decision_maps.shape[1:]) / 180.0), 4, 10))
    regularized_depth = guided_filter_gray(guide_image, peak_depth, radius=radius)
    regularization = cv2.GaussianBlur(
        np.clip((uncertainty - 0.18) / 0.62, 0.0, 1.0).astype(np.float32),
        (0, 0),
        0.8,
    )
    continuous_depth = np.clip(
        peak_depth + (regularized_depth - peak_depth) * regularization * 0.88,
        0.0,
        1.0,
    ).astype(np.float32)

    coordinate_distance = np.abs(sorted_coordinates[:, None, None] - continuous_depth[None, ...])
    regularized_sorted_scores = focus_axis_scores * np.exp(-coordinate_distance * 1.35).astype(np.float32)
    regularized_best = np.argmin(coordinate_distance, axis=0).astype(np.int32)
    confident = uncertainty <= 0.34
    regularized_best[confident] = sorted_best[confident]
    best_map = order[regularized_best].astype(np.uint8)

    resolved_top_k = int(np.clip(top_k, 1, frame_count))
    top_sorted = np.argpartition(
        regularized_sorted_scores,
        frame_count - resolved_top_k,
        axis=0,
    )[frame_count - resolved_top_k :]
    top_values = np.take_along_axis(regularized_sorted_scores, top_sorted, axis=0)
    top_order = np.argsort(top_values, axis=0)[::-1]
    top_sorted = np.take_along_axis(top_sorted, top_order, axis=0)
    top_k_indices = order[top_sorted].astype(np.uint8)
    regularized_scores = np.empty_like(regularized_sorted_scores, dtype=np.float32)
    regularized_scores[order] = regularized_sorted_scores
    return FocusVolumeResult(
        best_map=best_map,
        continuous_depth=continuous_depth,
        uncertainty=uncertainty,
        top_k_indices=top_k_indices,
        regularized_scores=regularized_scores,
    )


def suggest_adaptive_focus_positions_from_volume(
    decision_maps: np.ndarray,
    focus_positions: Iterable[float],
    max_supplemental: int = 4,
) -> list[float]:
    positions = np.asarray(list(focus_positions), dtype=np.float32)
    if decision_maps.shape[0] != len(positions) or len(positions) < 2:
        return []
    order = np.argsort(positions, kind="stable")
    scores = np.maximum(decision_maps[order].astype(np.float32), 0.0)
    sorted_positions = positions[order]
    strongest = np.maximum(np.max(scores, axis=0), 1e-6)
    normalized = scores / strongest[None, ...]
    best = np.argmax(scores, axis=0)
    candidates: list[tuple[float, float]] = []
    for pair_index in range(len(sorted_positions) - 1):
        left_support = normalized[pair_index] >= 0.64
        right_support = normalized[pair_index + 1] >= 0.64
        pair_region = (best == pair_index) | (best == pair_index + 1)
        region_count = int(np.count_nonzero(pair_region))
        if region_count < max(16, int(pair_region.size * 0.0025)):
            continue
        overlap = float(np.count_nonzero(left_support & right_support & pair_region)) / region_count
        gap = abs(float(sorted_positions[pair_index + 1] - sorted_positions[pair_index]))
        total_range = max(1e-6, abs(float(sorted_positions[-1] - sorted_positions[0])))
        gap_ratio = gap / total_range
        need = max(0.0, 0.24 - overlap) * min(1.0, gap_ratio * max(2.0, len(positions) - 1.0))
        if need >= 0.035:
            midpoint = float((sorted_positions[pair_index] + sorted_positions[pair_index + 1]) * 0.5)
            candidates.append((need, midpoint))
    candidates.sort(key=lambda item: item[0], reverse=True)
    selected = sorted(midpoint for _, midpoint in candidates[: max(0, max_supplemental)])
    return selected


def suggest_adaptive_focus_positions(
    working_frame_files: Iterable[str | os.PathLike[str]],
    focus_positions: Iterable[float],
    max_supplemental: int = 4,
) -> list[float]:
    paths = [Path(path) for path in working_frame_files]
    positions = list(focus_positions)
    if len(paths) < 2 or len(paths) != len(positions):
        return []
    frames: list[np.ndarray] = []
    for path in paths:
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise FocusStackingError(f"無法讀取補拍分析影像：{path.name}")
        frames.append(resize_if_needed(frame, 640))
    tuning = resolve_adaptive_tuning(StackingConfig(), len(frames), frames[0].shape[:2])
    aligned, _, _ = align_frames_with_metadata(
        normalize_frames(frames, 640),
        640,
        tuning,
        alignment_model=ALIGNMENT_MODEL_AFFINE,
        reference_strategy=REFERENCE_STRATEGY_AUTO,
    )
    images = np.stack(aligned, axis=0)
    focus_maps = np.stack([focus_measure(frame) for frame in aligned], axis=0).astype(np.float32)
    decision_maps = build_selection_score_maps_memory_efficient(images, focus_maps)
    return suggest_adaptive_focus_positions_from_volume(
        decision_maps,
        positions,
        max_supplemental=max_supplemental,
    )


def compute_focus_statistics(focus_maps: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    top_focus = np.max(focus_maps, axis=0).astype(np.float32)
    if focus_maps.shape[0] > 1:
        second_focus = np.partition(focus_maps, focus_maps.shape[0] - 2, axis=0)[focus_maps.shape[0] - 2]
    else:
        second_focus = np.zeros_like(top_focus)
    margin = (top_focus - second_focus) / np.maximum(top_focus, 1e-6)
    return top_focus, second_focus.astype(np.float32), margin.astype(np.float32)


def build_focus_decision_map(
    focus_maps: np.ndarray,
    tuning: AdaptiveStackingTuning,
    focus_stats: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    raw_best_map = np.argmax(focus_maps, axis=0).astype(np.uint8)
    stable_best_map = smooth_label_map(raw_best_map, tuning.decision_kernel_size)
    top_focus, second_focus, margin = focus_stats or compute_focus_statistics(focus_maps)
    focus_floor = max(1e-6, float(np.percentile(top_focus, 35)) * 0.35)
    reliable = (top_focus >= focus_floor) & (margin >= tuning.focus_confidence_margin)

    refined_map = np.where(reliable, raw_best_map, stable_best_map).astype(np.uint8)
    return smooth_label_map(refined_map, max(3, tuning.decision_kernel_size - 2))


def merge_focus_volume_with_legacy_winners(
    legacy_best_map: np.ndarray,
    legacy_margin: np.ndarray,
    focus_volume: FocusVolumeResult,
    tuning: AdaptiveStackingTuning,
) -> np.ndarray:
    """Let the volume repair uncertainty without replacing proven sharp winners."""
    anchor_margin = max(0.075, tuning.focus_confidence_margin * 0.82)
    legacy_anchor = (legacy_margin >= anchor_margin) & (focus_volume.uncertainty <= 0.72)
    merged = np.where(legacy_anchor, legacy_best_map, focus_volume.best_map).astype(np.uint8)
    focus_volume.top_k_indices[0, legacy_anchor] = legacy_best_map[legacy_anchor]
    return merged


def smooth_label_map(label_map: np.ndarray, kernel_size: int) -> np.ndarray:
    kernel = sanitize_kernel_size(kernel_size, label_map.shape[:2])
    if kernel < 3:
        return label_map
    return cv2.medianBlur(label_map.astype(np.uint8), kernel)


def build_ambiguous_focus_island_mask(
    label_map: np.ndarray,
    margin: np.ndarray,
    tuning: AdaptiveStackingTuning,
) -> np.ndarray:
    """Locate tiny uncertain winner regions for full-resolution candidate re-evaluation."""
    image_area = int(label_map.shape[0] * label_map.shape[1])
    max_island_area = max(12, int(round(image_area / 26000.0)))
    ambiguity_margin = max(0.22, tuning.focus_confidence_margin * 1.45)
    island_mask = np.zeros(label_map.shape, dtype=np.float32)
    frame_count = int(np.max(label_map)) + 1

    for frame_index in range(frame_count):
        component_count, component_labels, stats, _ = cv2.connectedComponentsWithStats(
            (label_map == frame_index).astype(np.uint8),
            8,
        )
        for component_index in range(1, component_count):
            component_area = int(stats[component_index, cv2.CC_STAT_AREA])
            if component_area >= max_island_area:
                continue
            component = component_labels == component_index
            component_margin = margin[component]
            if float(np.mean(component_margin)) >= ambiguity_margin:
                continue
            island_mask[component] = 1.0

    return np.clip(
        cv2.GaussianBlur(island_mask, (0, 0), 0.55),
        0.0,
        1.0,
    ).astype(np.float32)


def build_blend_weights(
    best_map: np.ndarray,
    focus_maps: np.ndarray,
    tuning: AdaptiveStackingTuning,
    focus_stats: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    frame_count = focus_maps.shape[0]
    top_focus, second_focus, margin = focus_stats or compute_focus_statistics(focus_maps)
    confidence_range = np.maximum(top_focus - second_focus, 1e-6)
    morphology_kernel = build_morphology_kernel(tuning.decision_kernel_size, best_map.shape[:2])
    expansion_kernel = build_morphology_kernel(tuning.decision_kernel_size + 4, best_map.shape[:2])
    edge_guard_kernel = build_edge_guard_kernel(
        tuning.edge_guard_core_kernel_size,
        best_map.shape[:2],
    )
    dominance_floor = np.maximum(top_focus * tuning.focus_confidence_margin, 1e-6)
    ambiguity_limit = max(0.05, tuning.focus_confidence_margin * 1.18)
    ambiguity = np.clip((ambiguity_limit - margin) / ambiguity_limit, 0.0, 1.0)
    boundary = cv2.GaussianBlur(
        build_label_boundary_mask(best_map),
        (0, 0),
        max(0.7, tuning.mask_blur_sigma * 0.32),
    )
    soft_conflict = np.clip(np.maximum(ambiguity * 0.78, boundary * ambiguity * 0.96), 0.0, 1.0)

    weights: list[np.ndarray] = []
    for frame_index in range(frame_count):
        mask = (best_map == frame_index).astype(np.uint8) * 255
        if morphology_kernel is not None:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, morphology_kernel)

        base_mask = mask.astype(np.float32) / 255.0
        soft_mask = cv2.GaussianBlur(base_mask, (0, 0), max(0.8, tuning.mask_blur_sigma))
        expanded_mask = mask
        if expansion_kernel is not None:
            expanded_mask = cv2.dilate(mask, expansion_kernel)
        expanded_soft_mask = cv2.GaussianBlur(
            expanded_mask.astype(np.float32) / 255.0,
            (0, 0),
            max(1.0, tuning.mask_blur_sigma * 1.25),
        )
        dominance = np.clip(
            (focus_maps[frame_index] - second_focus) / np.maximum(confidence_range, dominance_floor),
            0.0,
            1.0,
        )
        dominance = np.power(dominance, tuning.edge_guard_confidence_power)
        wide_dominance = np.power(
            dominance,
            max(1.0, tuning.edge_guard_confidence_power - 0.4),
        )
        if edge_guard_kernel is not None:
            core_mask = cv2.erode(mask, edge_guard_kernel)
            core_weight = core_mask.astype(np.float32) / 255.0
        else:
            core_weight = base_mask

        guarded_weight = np.maximum.reduce(
            [
                core_weight,
                soft_mask * dominance * (1.0 - soft_conflict * 0.34),
                expanded_soft_mask * wide_dominance * 0.54 * (1.0 - soft_conflict * 0.92),
            ]
        )
        weights.append(guarded_weight.astype(np.float32))

    weight_stack = np.stack(weights, axis=0).astype(np.float32)
    weight_sum = np.sum(weight_stack, axis=0, keepdims=True)
    weight_sum[weight_sum == 0] = 1.0
    return weight_stack / weight_sum


def render_mode_a_stack(
    images: np.ndarray,
    decision_maps: np.ndarray,
    focus_stats: tuple[np.ndarray, np.ndarray, np.ndarray],
    tuning: AdaptiveStackingTuning,
    best_map_override: np.ndarray | None = None,
) -> np.ndarray:
    best_map = (
        best_map_override
        if best_map_override is not None
        else build_focus_decision_map(decision_maps, tuning, focus_stats=focus_stats)
    )
    weight_stack = build_blend_weights(best_map, decision_maps, tuning, focus_stats=focus_stats)

    blended = multi_band_blend(images, weight_stack, tuning.blend_pyramid_levels)
    low_detail_fallback = build_low_detail_fallback_image(images)
    repair_mask = build_low_detail_repair_mask(
        blended,
        low_detail_fallback,
        focus_stats,
        tuning,
    )
    if float(np.max(repair_mask)) > 1e-4:
        blended = blend_float_images(blended, low_detail_fallback, repair_mask)

    edge_conflict_mask = build_edge_conflict_repair_mask(images, best_map, focus_stats, tuning)
    if float(np.max(edge_conflict_mask)) > 1e-4:
        conflict_repair_mask = build_hard_conflict_transition_mask(edge_conflict_mask, best_map, tuning)
        hard_composite = build_label_composite(images, best_map)
        blended = blend_float_images(blended, hard_composite, conflict_repair_mask)
    else:
        conflict_repair_mask = edge_conflict_mask

    blended = np.clip(blended, 0, 255).astype(np.uint8)
    protect_mask = np.clip(np.maximum(repair_mask, conflict_repair_mask * 0.42), 0.0, 1.0).astype(np.float32)
    return unsharp_mask(blended, protect_mask=protect_mask)


def render_mode_b_stack(
    images: np.ndarray,
    decision_maps: np.ndarray,
    focus_stats: tuple[np.ndarray, np.ndarray, np.ndarray],
    tuning: AdaptiveStackingTuning,
    best_map_override: np.ndarray | None = None,
) -> np.ndarray:
    best_map = (
        best_map_override
        if best_map_override is not None
        else build_mode_b_decision_map(decision_maps, tuning)
    )
    selection_masks = build_mode_b_selection_masks(best_map, decision_maps, tuning, focus_stats=focus_stats)
    selected_union = np.max(selection_masks, axis=0)
    fallback_index = select_mode_b_fallback_frame_index(
        images,
        decision_maps,
        uncovered_mask=np.clip(1.0 - selected_union, 0.0, 1.0).astype(np.float32),
    )
    fallback_image = images[fallback_index].astype(np.float32)
    fallback_weight = cv2.GaussianBlur(
        np.clip(1.0 - selected_union, 0.0, 1.0).astype(np.float32),
        (0, 0),
        max(0.8, tuning.mask_blur_sigma * 0.58),
    )
    fallback_gate = np.clip((0.18 - selected_union) / 0.18, 0.0, 1.0)
    fallback_weight *= fallback_gate
    fallback_weight = np.clip(fallback_weight, 0.0, 1.0).astype(np.float32)

    composite_sum = fallback_image * fallback_weight[..., None]
    total_weight = fallback_weight.copy()
    for frame_index in range(images.shape[0]):
        mask = selection_masks[frame_index].astype(np.float32)
        if float(np.max(mask)) <= 1e-4:
            continue
        composite_sum += images[frame_index].astype(np.float32) * mask[..., None]
        total_weight += mask
    total_weight = np.maximum(total_weight, 1e-6)
    composite = composite_sum / total_weight[..., None]
    edge_conflict_mask = build_edge_conflict_repair_mask(images, best_map, focus_stats, tuning)
    if float(np.max(edge_conflict_mask)) > 1e-4:
        conflict_repair_mask = build_hard_conflict_transition_mask(edge_conflict_mask, best_map, tuning)
        if images.shape[0] >= 24:
            conflict_repair_mask = np.clip(conflict_repair_mask * 0.78, 0.0, 1.0)
        winner_composite = build_label_composite(images, best_map)
        winner_composite = blend_float_images(
            fallback_image,
            winner_composite,
            np.clip(selected_union, 0.0, 1.0),
        )
        composite = blend_float_images(
            composite,
            winner_composite,
            np.clip(conflict_repair_mask * np.clip(selected_union * 1.25, 0.0, 1.0), 0.0, 1.0),
        )
    else:
        conflict_repair_mask = edge_conflict_mask

    composite = np.clip(composite, 0, 255).astype(np.uint8)
    protect_mask = np.clip(np.maximum(fallback_weight, conflict_repair_mask * 0.32), 0.0, 1.0).astype(np.float32)
    return unsharp_mask(composite, protect_mask=protect_mask)


def write_stack_diagnostics(
    input_frames: list[np.ndarray],
    aligned_frames: list[np.ndarray],
    stacked: np.ndarray,
    config: StackingConfig,
    tuning: AdaptiveStackingTuning,
    stacking_mode: str,
) -> None:
    output_root = Path(str(config.diagnostics_output_dir)).expanduser()
    output_root.mkdir(parents=True, exist_ok=True)
    run_directory = prepare_diagnostics_run_directory(output_root, stacking_mode, len(aligned_frames))

    images = np.stack(aligned_frames, axis=0)
    raw_focus_maps = np.stack([focus_measure(frame) for frame in aligned_frames], axis=0).astype(np.float32)
    smoothed_focus_maps = smooth_focus_maps(raw_focus_maps)
    consistency_score = compute_focus_consistency_score_maps(smoothed_focus_maps)
    photometric_stability = compute_photometric_stability_score_maps(images)
    alignment_reliability = compute_alignment_reliability_score_maps(images)
    decision_maps = build_selection_score_maps(images, raw_focus_maps)
    focus_stats = compute_focus_statistics(decision_maps)
    top_focus, second_focus, margin = focus_stats
    raw_best_map = np.argmax(raw_focus_maps, axis=0).astype(np.uint8)
    stable_best_map = smooth_label_map(raw_best_map, max(3, tuning.decision_kernel_size))
    reference_index = select_reference_frame(input_frames, config.reference_strategy)
    reference_frame = aligned_frames[reference_index]

    for frame_index, frame in enumerate(input_frames):
        write_image_file(run_directory / f"input_{frame_index:02d}.jpg", frame, suffix=".jpg", jpeg_quality=92)

    for frame_index, frame in enumerate(aligned_frames):
        write_image_file(run_directory / f"aligned_{frame_index:02d}.jpg", frame, suffix=".jpg", jpeg_quality=92)
        residual_map = build_alignment_residual_map(reference_frame, frame)
        write_scalar_map_file(run_directory / f"alignment_residual_{frame_index:02d}.png", residual_map)
        write_scalar_map_file(run_directory / f"focus_raw_{frame_index:02d}.png", raw_focus_maps[frame_index])
        write_scalar_map_file(run_directory / f"focus_selection_{frame_index:02d}.png", decision_maps[frame_index])
        write_scalar_map_file(run_directory / f"focus_consistency_{frame_index:02d}.png", consistency_score[frame_index])
        write_scalar_map_file(
            run_directory / f"alignment_reliability_{frame_index:02d}.png",
            alignment_reliability[frame_index],
            value_range=(0.0, 1.0),
        )

    write_scalar_map_file(run_directory / "top_focus.png", top_focus)
    write_scalar_map_file(run_directory / "second_focus.png", second_focus)
    write_scalar_map_file(run_directory / "margin.png", margin, value_range=(0.0, 1.0))
    write_label_map_file(run_directory / "raw_best_map.png", raw_best_map, frame_count=images.shape[0])
    write_label_map_file(run_directory / "stable_best_map.png", stable_best_map, frame_count=images.shape[0])

    diagnostics_metadata: dict[str, object] = {
        "frameCount": len(aligned_frames),
        "stackingMode": stacking_mode,
        "referenceIndex": reference_index,
        "alignmentModel": normalize_alignment_model(config.alignment_model),
        "referenceStrategy": normalize_reference_strategy(config.reference_strategy),
        "tuning": {
            "focus_confidence_margin": tuning.focus_confidence_margin,
            "mask_blur_sigma": tuning.mask_blur_sigma,
            "decision_kernel_size": tuning.decision_kernel_size,
            "blend_pyramid_levels": tuning.blend_pyramid_levels,
            "edge_guard_core_kernel_size": tuning.edge_guard_core_kernel_size,
            "edge_guard_confidence_power": tuning.edge_guard_confidence_power,
            "local_alignment_strength": tuning.local_alignment_strength,
            "local_alignment_max_shift": tuning.local_alignment_max_shift,
        },
        "perFrame": [],
    }

    photometric_scores = [float(np.mean(photometric_stability[index])) for index in range(images.shape[0])]
    alignment_scores = [float(np.mean(alignment_reliability[index])) for index in range(images.shape[0])]
    selection_scores = [float(np.mean(decision_maps[index])) for index in range(images.shape[0])]
    raw_focus_scores = [float(np.mean(raw_focus_maps[index])) for index in range(images.shape[0])]

    for frame_index in range(images.shape[0]):
        diagnostics_metadata["perFrame"].append(
            {
                "frameIndex": frame_index,
                "meanRawFocus": raw_focus_scores[frame_index],
                "meanSelectionScore": selection_scores[frame_index],
                "meanPhotometricStability": photometric_scores[frame_index],
                "meanAlignmentReliability": alignment_scores[frame_index],
            }
        )

    if stacking_mode == STACKING_MODE_B:
        final_best_map = build_mode_b_decision_map(decision_maps, tuning)
        selection_masks = build_mode_b_selection_masks(final_best_map, decision_maps, tuning, focus_stats=focus_stats)
        selected_union = np.max(selection_masks, axis=0)
        uncovered_mask = np.clip(1.0 - selected_union, 0.0, 1.0).astype(np.float32)
        fallback_index = select_mode_b_fallback_frame_index(images, decision_maps, uncovered_mask=uncovered_mask)
        edge_conflict_mask = build_edge_conflict_repair_mask(images, final_best_map, focus_stats, tuning)
        write_label_map_file(run_directory / "final_best_map.png", final_best_map, frame_count=images.shape[0])
        write_scalar_map_file(run_directory / "edge_conflict_mask.png", edge_conflict_mask, value_range=(0.0, 1.0))
        write_scalar_map_file(run_directory / "uncovered_mask.png", uncovered_mask, value_range=(0.0, 1.0))
        for frame_index in range(images.shape[0]):
            write_scalar_map_file(
                run_directory / f"mode_b_selection_mask_{frame_index:02d}.png",
                selection_masks[frame_index],
                value_range=(0.0, 1.0),
            )
        write_image_file(
            run_directory / f"mode_b_fallback_frame_{fallback_index:02d}.jpg",
            aligned_frames[fallback_index],
            suffix=".jpg",
            jpeg_quality=92,
        )
        diagnostics_metadata["modeB"] = {
            "fallbackIndex": int(fallback_index),
            "meanUncoveredMask": float(np.mean(uncovered_mask)),
            "meanConflictMask": float(np.mean(edge_conflict_mask)),
        }
    else:
        final_best_map = build_focus_decision_map(decision_maps, tuning, focus_stats=focus_stats)
        weight_stack = build_blend_weights(final_best_map, decision_maps, tuning, focus_stats=focus_stats)
        low_detail_fallback = build_low_detail_fallback_image(images)
        repair_mask = build_low_detail_repair_mask(
            stacked.astype(np.float32),
            low_detail_fallback,
            focus_stats,
            tuning,
        )
        edge_conflict_mask = build_edge_conflict_repair_mask(images, final_best_map, focus_stats, tuning)
        write_label_map_file(run_directory / "final_best_map.png", final_best_map, frame_count=images.shape[0])
        write_scalar_map_file(run_directory / "edge_conflict_mask.png", edge_conflict_mask, value_range=(0.0, 1.0))
        write_scalar_map_file(run_directory / "repair_mask.png", repair_mask, value_range=(0.0, 1.0))
        write_image_file(run_directory / "low_detail_fallback.jpg", low_detail_fallback, suffix=".jpg", jpeg_quality=92)
        for frame_index in range(images.shape[0]):
            write_scalar_map_file(
                run_directory / f"mode_a_weight_{frame_index:02d}.png",
                weight_stack[frame_index],
                value_range=(0.0, 1.0),
            )
        diagnostics_metadata["modeA"] = {
            "meanRepairMask": float(np.mean(repair_mask)),
            "meanConflictMask": float(np.mean(edge_conflict_mask)),
        }

    write_image_file(run_directory / "stacked_result.jpg", stacked, suffix=".jpg", jpeg_quality=95)
    (run_directory / "metadata.json").write_text(
        json.dumps(diagnostics_metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[focus-stacking] diagnostics saved to {run_directory}")


def prepare_diagnostics_run_directory(output_root: Path, stacking_mode: str, frame_count: int) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_directory = output_root / f"stack-{timestamp}-{stacking_mode}-{frame_count:02d}f"
    run_directory.mkdir(parents=True, exist_ok=False)
    return run_directory


def write_image_file(path: Path, image: np.ndarray, suffix: str, jpeg_quality: int = 95) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if suffix.lower() == ".jpg":
        encoded = encode_jpeg_image(np.clip(image, 0, 255).astype(np.uint8), jpeg_quality=jpeg_quality)
        path.write_bytes(encoded)
        return

    ok, encoded = cv2.imencode(suffix, np.clip(image, 0, 255).astype(np.uint8))
    if not ok:
        raise FocusStackingError(f"無法輸出 diagnostics 檔案：{path.name}")
    path.write_bytes(encoded.tobytes())


def write_scalar_map_file(
    path: Path,
    map_data: np.ndarray,
    value_range: tuple[float, float] | None = None,
) -> None:
    normalized_map = normalize_scalar_map_for_visualization(map_data, value_range=value_range)
    colored = cv2.applyColorMap((normalized_map * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
    write_image_file(path, colored, suffix=".png")


def write_label_map_file(path: Path, label_map: np.ndarray, frame_count: int) -> None:
    colored = colorize_label_map(label_map.astype(np.uint8), frame_count)
    write_image_file(path, colored, suffix=".png")


def normalize_scalar_map_for_visualization(
    map_data: np.ndarray,
    value_range: tuple[float, float] | None = None,
) -> np.ndarray:
    normalized_map = np.nan_to_num(map_data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if value_range is None:
        lower = float(np.percentile(normalized_map, 2))
        upper = float(np.percentile(normalized_map, 98))
    else:
        lower, upper = value_range
    if upper <= lower + 1e-6:
        return np.zeros_like(normalized_map, dtype=np.float32)
    return np.clip((normalized_map - lower) / (upper - lower), 0.0, 1.0).astype(np.float32)


def colorize_label_map(label_map: np.ndarray, frame_count: int) -> np.ndarray:
    frame_count = max(1, int(frame_count))
    palette = np.zeros((frame_count, 3), dtype=np.uint8)
    for frame_index in range(frame_count):
        hue = int(round((180.0 * frame_index) / frame_count)) % 180
        hsv_color = np.array([[[hue, 200, 255]]], dtype=np.uint8)
        palette[frame_index] = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)[0, 0]
    return palette[np.clip(label_map.astype(np.int32), 0, frame_count - 1)]


def build_alignment_residual_map(reference_frame: np.ndarray, aligned_frame: np.ndarray) -> np.ndarray:
    reference_gray = build_alignment_gray(reference_frame)
    aligned_gray = build_alignment_gray(aligned_frame)
    return cv2.GaussianBlur(np.abs(reference_gray - aligned_gray).astype(np.float32), (0, 0), 1.0)


def select_mode_b_fallback_frame_index(
    images: np.ndarray,
    focus_maps: np.ndarray,
    uncovered_mask: np.ndarray | None = None,
) -> int:
    frame_scores = np.mean(focus_maps, axis=(1, 2))
    if uncovered_mask is None or float(np.mean(uncovered_mask)) < 0.015:
        return int(np.argmax(frame_scores))
    if images.shape[0] <= 3:
        return 0

    normalized_mask = cv2.GaussianBlur(
        np.clip(uncovered_mask, 0.0, 1.0).astype(np.float32),
        (0, 0),
        1.1,
    )
    mask_sum = float(np.sum(normalized_mask))
    if mask_sum <= 1e-4:
        return int(np.argmax(frame_scores))

    temporal_median = np.median(images, axis=0).astype(np.float32)
    best_index = 0
    best_score = float("inf")
    for frame_index in range(images.shape[0]):
        difference = np.mean(
            np.abs(images[frame_index].astype(np.float32) - temporal_median),
            axis=2,
        )
        regional_difference = float(np.sum(difference * normalized_mask) / mask_sum)
        tie_break = float(frame_scores[frame_index]) * 0.025
        candidate_score = regional_difference - tie_break
        if candidate_score < best_score:
            best_score = candidate_score
            best_index = frame_index
    return best_index


def build_mode_b_decision_map(focus_maps: np.ndarray, tuning: AdaptiveStackingTuning) -> np.ndarray:
    raw_best_map = np.argmax(focus_maps, axis=0).astype(np.uint8)
    frame_count = focus_maps.shape[0]
    stability_kernel = max(3, tuning.decision_kernel_size - 4)
    if frame_count >= 40:
        stability_kernel = max(stability_kernel, 9)
    elif frame_count >= 24:
        stability_kernel = max(stability_kernel, 7)
    elif frame_count >= 12:
        stability_kernel = max(stability_kernel, 5)
    stable_best_map = smooth_label_map(raw_best_map, stability_kernel)
    top_focus, second_focus, margin = compute_focus_statistics(focus_maps)
    focus_floor = max(1e-6, float(np.percentile(top_focus, 36)) * 0.42)
    if frame_count >= 40:
        focus_floor = max(focus_floor, float(np.percentile(top_focus, 52)) * 0.54)
    elif frame_count >= 24:
        focus_floor = max(focus_floor, float(np.percentile(top_focus, 46)) * 0.5)
    reliable_margin = max(
        tuning.focus_confidence_margin * 0.82,
        0.06 + min(0.08, frame_count * 0.0016),
    )
    reliable = (top_focus >= focus_floor) & (margin >= reliable_margin)
    return np.where(reliable, raw_best_map, stable_best_map).astype(np.uint8)


def build_mode_b_selection_masks(
    best_map: np.ndarray,
    focus_maps: np.ndarray,
    tuning: AdaptiveStackingTuning,
    focus_stats: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    frame_count = focus_maps.shape[0]
    top_focus, second_focus, margin = focus_stats or compute_focus_statistics(focus_maps)
    confidence_range = np.maximum(top_focus - second_focus, 1e-6)
    focus_floor = max(1e-6, float(np.percentile(top_focus, 36)) * 0.43)
    if frame_count >= 40:
        focus_floor = max(focus_floor, float(np.percentile(top_focus, 52)) * 0.56)
    elif frame_count >= 24:
        focus_floor = max(focus_floor, float(np.percentile(top_focus, 46)) * 0.5)

    hard_margin = min(
        0.56,
        max(
            tuning.focus_confidence_margin - 0.01,
            tuning.focus_confidence_margin * 0.9,
            0.08 + min(0.1, frame_count * 0.0018),
        ),
    )
    reliable = (top_focus >= focus_floor) & (margin >= hard_margin)
    stability_boost = 0
    if frame_count >= 40:
        stability_boost = 2
    elif frame_count >= 24:
        stability_boost = 2
    elif frame_count >= 12:
        stability_boost = 1

    selection_kernel = build_edge_guard_kernel(
        max(3, tuning.decision_kernel_size - 6 + stability_boost),
        best_map.shape[:2],
    )
    expansion_kernel = build_morphology_kernel(
        tuning.decision_kernel_size + 3 + stability_boost,
        best_map.shape[:2],
    )
    feather_sigma = max(0.8, tuning.mask_blur_sigma * 0.62)
    dominance_floor = np.maximum(top_focus * max(0.08, hard_margin * 0.8), 1e-6)
    min_component_area = resolve_mode_b_min_component_area(best_map.shape[:2], frame_count)
    ambiguity_limit = max(0.06, hard_margin * 1.15)
    ambiguity = np.clip((ambiguity_limit - margin) / ambiguity_limit, 0.0, 1.0)
    boundary = cv2.GaussianBlur(
        build_label_boundary_mask(best_map),
        (0, 0),
        max(0.7, tuning.mask_blur_sigma * 0.32),
    )
    soft_conflict = np.clip(np.maximum(ambiguity * 0.72, boundary * ambiguity * 0.9), 0.0, 1.0)

    weights: list[np.ndarray] = []
    for frame_index in range(focus_maps.shape[0]):
        mask = ((best_map == frame_index) & reliable).astype(np.uint8) * 255
        if selection_kernel is not None:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, selection_kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, selection_kernel)
        mask = suppress_small_mask_regions(mask, min_component_area)

        base_mask = mask.astype(np.float32) / 255.0
        if float(np.max(base_mask)) <= 1e-4:
            weights.append(base_mask.astype(np.float32))
            continue

        soft_mask = cv2.GaussianBlur(base_mask, (0, 0), feather_sigma)
        expanded_mask = mask
        if expansion_kernel is not None:
            expanded_mask = cv2.dilate(mask, expansion_kernel)
        expanded_soft_mask = cv2.GaussianBlur(
            expanded_mask.astype(np.float32) / 255.0,
            (0, 0),
            feather_sigma * 1.35,
        )
        dominance = np.clip(
            (focus_maps[frame_index] - second_focus) / np.maximum(confidence_range, dominance_floor),
            0.0,
            1.0,
        )
        dominance = np.power(
            dominance,
            max(1.0, tuning.edge_guard_confidence_power - 0.3),
        )
        relative_focus = np.clip(
            focus_maps[frame_index] / np.maximum(top_focus, 1e-6),
            0.0,
            1.0,
        )
        overlap_strength = np.clip((relative_focus - 0.74) / 0.26, 0.0, 1.0)
        if selection_kernel is not None:
            core_mask = cv2.erode(mask, selection_kernel).astype(np.float32) / 255.0
        else:
            core_mask = base_mask
        selection_mask = np.maximum.reduce(
            [
                core_mask,
                soft_mask * (0.72 + 0.28 * dominance) * (1.0 - soft_conflict * 0.16),
                expanded_soft_mask * overlap_strength * 0.62 * (1.0 - soft_conflict * 0.78),
            ]
        )
        weights.append(np.clip(selection_mask, 0.0, 1.0).astype(np.float32))

    return np.stack(weights, axis=0).astype(np.float32)


def resolve_mode_b_min_component_area(image_shape: tuple[int, int], frame_count: int) -> int:
    image_area = int(image_shape[0] * image_shape[1])
    base_area = max(12, int(image_area / 3400))
    if frame_count >= 40:
        return int(base_area * 2.6)
    if frame_count >= 24:
        return int(base_area * 1.9)
    if frame_count >= 12:
        return int(base_area * 1.35)
    return base_area


def suppress_small_mask_regions(mask: np.ndarray, min_component_area: int) -> np.ndarray:
    if min_component_area <= 1 or int(np.max(mask)) == 0:
        return mask

    component_count, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    if component_count <= 1:
        return mask

    filtered = np.zeros_like(mask, dtype=np.uint8)
    for component_index in range(1, component_count):
        if int(stats[component_index, cv2.CC_STAT_AREA]) < min_component_area:
            continue
        filtered[labels == component_index] = 255
    return filtered


def build_label_composite(images: np.ndarray, label_map: np.ndarray) -> np.ndarray:
    row_indices, column_indices = np.indices(label_map.shape)
    return images[label_map.astype(np.intp), row_indices, column_indices].astype(np.float32)


def build_edge_conflict_repair_mask(
    images: np.ndarray,
    label_map: np.ndarray,
    focus_stats: tuple[np.ndarray, np.ndarray, np.ndarray],
    tuning: AdaptiveStackingTuning,
) -> np.ndarray:
    frame_count = images.shape[0]
    if frame_count < 2:
        return np.zeros(label_map.shape, dtype=np.float32)

    top_focus, _, margin = focus_stats
    mean_image = np.mean(images, axis=0, dtype=np.float32)
    disagreement = np.zeros(label_map.shape, dtype=np.float32)
    for frame in images:
        disagreement += np.mean(np.abs(frame - mean_image), axis=2).astype(np.float32)
    disagreement /= float(frame_count)
    disagreement = cv2.GaussianBlur(disagreement, (0, 0), 0.9)

    disagreement_low = max(1.5, float(np.percentile(disagreement, 58)))
    disagreement_high = max(disagreement_low + 1e-6, float(np.percentile(disagreement, 91)))
    disagreement_confidence = np.clip(
        (disagreement - disagreement_low) / max(disagreement_high - disagreement_low, 1e-6),
        0.0,
        1.0,
    )

    focus_signal = cv2.GaussianBlur(top_focus.astype(np.float32), (0, 0), 1.0)
    detail_low = max(1e-6, float(np.percentile(focus_signal, 42)))
    detail_high = max(detail_low + 1e-6, float(np.percentile(focus_signal, 82)))
    detail_confidence = np.clip(
        (focus_signal - detail_low) / max(detail_high - detail_low, 1e-6),
        0.0,
        1.0,
    )

    ambiguity_limit = max(0.05, tuning.focus_confidence_margin * 1.25)
    ambiguity = np.clip((ambiguity_limit - margin) / ambiguity_limit, 0.0, 1.0)
    boundary = cv2.GaussianBlur(
        build_label_boundary_mask(label_map),
        (0, 0),
        max(0.8, tuning.mask_blur_sigma * 0.45),
    )
    conflict_mask = disagreement_confidence * detail_confidence * np.maximum(ambiguity, boundary * 0.9)
    if frame_count <= 5:
        conflict_mask *= 1.26
    elif frame_count <= 10:
        conflict_mask *= 1.12
    conflict_mask = cv2.GaussianBlur(
        conflict_mask,
        (0, 0),
        max(0.75, tuning.mask_blur_sigma * 0.5),
    )
    return np.clip(conflict_mask, 0.0, 1.0).astype(np.float32)


def build_hard_conflict_transition_mask(
    conflict_mask: np.ndarray,
    label_map: np.ndarray,
    tuning: AdaptiveStackingTuning,
) -> np.ndarray:
    hard_mask = np.clip((conflict_mask - 0.18) / 0.22, 0.0, 1.0).astype(np.float32)
    if float(np.max(hard_mask)) <= 1e-4:
        return hard_mask

    boundary = build_label_boundary_mask(label_map)
    hard_mask = np.maximum(hard_mask, boundary * hard_mask)
    dilation_kernel = build_edge_guard_kernel(
        max(3, tuning.edge_guard_core_kernel_size + 2),
        label_map.shape[:2],
    )
    if dilation_kernel is not None:
        hard_mask = cv2.dilate(hard_mask, dilation_kernel)
    hard_mask = cv2.GaussianBlur(
        hard_mask,
        (0, 0),
        max(0.6, tuning.mask_blur_sigma * 0.28),
    )
    return np.clip(hard_mask, 0.0, 1.0).astype(np.float32)


def build_label_boundary_mask(label_map: np.ndarray) -> np.ndarray:
    boundary = np.zeros(label_map.shape, dtype=np.float32)
    horizontal_diff = (label_map[:, 1:] != label_map[:, :-1]).astype(np.float32)
    vertical_diff = (label_map[1:, :] != label_map[:-1, :]).astype(np.float32)
    boundary[:, 1:] = np.maximum(boundary[:, 1:], horizontal_diff)
    boundary[:, :-1] = np.maximum(boundary[:, :-1], horizontal_diff)
    boundary[1:, :] = np.maximum(boundary[1:, :], vertical_diff)
    boundary[:-1, :] = np.maximum(boundary[:-1, :], vertical_diff)
    return boundary


def build_low_detail_fallback_image(images: np.ndarray) -> np.ndarray:
    temporal_median = np.median(images, axis=0).astype(np.uint8)
    cleaned = cv2.medianBlur(temporal_median, 3)
    return cleaned.astype(np.float32)


def build_low_detail_repair_mask(
    blended: np.ndarray,
    fallback_image: np.ndarray,
    focus_stats: tuple[np.ndarray, np.ndarray, np.ndarray],
    tuning: AdaptiveStackingTuning,
) -> np.ndarray:
    top_focus, _, margin = focus_stats
    focus_signal = cv2.GaussianBlur(top_focus.astype(np.float32), (0, 0), 1.4)
    margin_signal = cv2.GaussianBlur(margin.astype(np.float32), (0, 0), 1.1)
    blended_uint8 = np.clip(blended, 0, 255).astype(np.uint8)
    fallback_uint8 = np.clip(fallback_image, 0, 255).astype(np.uint8)

    margin_limit = max(0.04, tuning.focus_confidence_margin * 0.82)
    focus_low = float(np.percentile(focus_signal, 40))
    focus_high = max(focus_low + 1e-6, float(np.percentile(focus_signal, 70)))
    detail_confidence = np.clip(
        (focus_signal - focus_low) / max(focus_high - focus_low, 1e-6),
        0.0,
        1.0,
    )
    margin_confidence = np.clip(margin_signal / max(margin_limit * 1.35, 1e-6), 0.0, 1.0)
    fallback_detail = cv2.GaussianBlur(
        compute_alignment_detail_map(build_alignment_gray(fallback_uint8)),
        (0, 0),
        0.9,
    )
    fallback_detail_low = float(np.percentile(fallback_detail, 32))
    fallback_detail_high = max(
        fallback_detail_low + 1e-6,
        float(np.percentile(fallback_detail, 68)),
    )
    flatness_confidence = 1.0 - np.clip(
        (fallback_detail - fallback_detail_low) / (fallback_detail_high - fallback_detail_low),
        0.0,
        1.0,
    )
    flatness_confidence = np.power(flatness_confidence.astype(np.float32), 1.35)
    low_focus_confidence = np.clip(1.0 - detail_confidence, 0.0, 1.0)
    ambiguity_confidence = np.clip(1.0 - margin_confidence, 0.0, 1.0)
    candidate_mask = np.clip(
        flatness_confidence
        * (0.46 + low_focus_confidence * 0.34 + ambiguity_confidence * 0.20),
        0.0,
        1.0,
    )
    candidate_mask = cv2.GaussianBlur(
        candidate_mask.astype(np.float32),
        (0, 0),
        max(0.7, tuning.mask_blur_sigma * 0.5),
    )
    candidate_mask = np.clip(candidate_mask, 0.0, 1.0).astype(np.float32)
    if float(np.max(candidate_mask)) <= 1e-4:
        return candidate_mask

    blended_gray = cv2.cvtColor(blended_uint8, cv2.COLOR_BGR2GRAY).astype(np.float32)
    fallback_gray = cv2.cvtColor(fallback_uint8, cv2.COLOR_BGR2GRAY).astype(np.float32)
    difference = cv2.GaussianBlur(np.abs(blended_gray - fallback_gray), (0, 0), 0.9)
    difference_strength = np.clip((difference - 3.0) / 16.0, 0.0, 1.0)
    local_median = cv2.medianBlur(blended_uint8, 3).astype(np.float32)
    impulse_difference = np.mean(
        np.abs(blended_uint8.astype(np.float32) - local_median),
        axis=2,
    )
    impulse_strength = np.clip((impulse_difference - 1.5) / 9.0, 0.0, 1.0)
    repair_drive = np.maximum(difference_strength * 0.78, impulse_strength)

    repair_mask = np.clip(
        candidate_mask * (0.72 + 0.28 * repair_drive),
        0.0,
        1.0,
    )
    repair_mask = cv2.GaussianBlur(
        repair_mask.astype(np.float32),
        (0, 0),
        max(0.75, tuning.mask_blur_sigma * 0.58),
    )
    return np.clip(repair_mask, 0.0, 1.0).astype(np.float32)


def blend_float_images(base: np.ndarray, overlay: np.ndarray, blend_mask: np.ndarray) -> np.ndarray:
    return (
        base.astype(np.float32) * (1.0 - blend_mask[..., None])
        + overlay.astype(np.float32) * blend_mask[..., None]
    ).astype(np.float32)


def multi_band_blend(images: np.ndarray, weight_stack: np.ndarray, requested_levels: int) -> np.ndarray:
    levels = determine_pyramid_levels(images.shape[1:3], requested_levels)
    if levels <= 1:
        blended = np.zeros(images.shape[1:], dtype=np.float32)
        total_weight = np.zeros(images.shape[1:3], dtype=np.float32)
        for frame_index in range(images.shape[0]):
            level_weight = weight_stack[frame_index].astype(np.float32)
            blended += images[frame_index].astype(np.float32) * level_weight[..., None]
            total_weight += level_weight
        total_weight = np.maximum(total_weight, 1e-6)
        return blended / total_weight[..., None]

    blended_levels: list[np.ndarray] | None = None
    total_weight_levels: list[np.ndarray] | None = None
    for frame_index in range(images.shape[0]):
        image_pyramid = build_laplacian_pyramid(images[frame_index], levels)
        weight_pyramid = build_gaussian_pyramid(weight_stack[frame_index], levels)
        if blended_levels is None or total_weight_levels is None:
            blended_levels = [np.zeros_like(level, dtype=np.float32) for level in image_pyramid]
            total_weight_levels = [np.zeros(level.shape[:2], dtype=np.float32) for level in image_pyramid]

        for level_index in range(levels):
            level_weight = weight_pyramid[level_index]
            blended_levels[level_index] += image_pyramid[level_index] * level_weight[..., None]
            total_weight_levels[level_index] += level_weight

    assert blended_levels is not None and total_weight_levels is not None
    for level_index in range(levels):
        blended_levels[level_index] /= np.maximum(total_weight_levels[level_index], 1e-6)[..., None]
    return reconstruct_laplacian_pyramid(blended_levels)


def determine_pyramid_levels(image_shape: tuple[int, int], requested_levels: int) -> int:
    min_edge = min(image_shape)
    levels = 1
    while levels < max(1, requested_levels) and min_edge >= 96:
        levels += 1
        min_edge //= 2
    return levels


def build_gaussian_pyramid(image: np.ndarray, levels: int) -> list[np.ndarray]:
    pyramid = [image.astype(np.float32)]
    current = pyramid[0]
    for _ in range(1, levels):
        current = cv2.pyrDown(current)
        pyramid.append(current.astype(np.float32))
    return pyramid


def build_laplacian_pyramid(image: np.ndarray, levels: int) -> list[np.ndarray]:
    gaussian_pyramid = build_gaussian_pyramid(image.astype(np.float32), levels)
    laplacian_pyramid: list[np.ndarray] = []

    for level_index in range(levels - 1):
        next_level = gaussian_pyramid[level_index + 1]
        expanded = cv2.pyrUp(
            next_level,
            dstsize=(gaussian_pyramid[level_index].shape[1], gaussian_pyramid[level_index].shape[0]),
        )
        laplacian_pyramid.append(gaussian_pyramid[level_index] - expanded)

    laplacian_pyramid.append(gaussian_pyramid[-1])
    return laplacian_pyramid


def reconstruct_laplacian_pyramid(levels: list[np.ndarray]) -> np.ndarray:
    image = levels[-1]
    for level_index in range(len(levels) - 2, -1, -1):
        image = cv2.pyrUp(
            image,
            dstsize=(levels[level_index].shape[1], levels[level_index].shape[0]),
        )
        image = image + levels[level_index]
    return image


def sanitize_kernel_size(kernel_size: int, image_shape: tuple[int, int]) -> int:
    candidate = max(1, int(kernel_size))
    if candidate % 2 == 0:
        candidate -= 1

    max_kernel = min(image_shape)
    if max_kernel % 2 == 0:
        max_kernel -= 1

    if max_kernel < 1:
        return 1
    return max(1, min(candidate, max_kernel))


def build_morphology_kernel(kernel_size: int, image_shape: tuple[int, int]) -> np.ndarray | None:
    sanitized_size = sanitize_kernel_size(max(3, kernel_size - 2), image_shape)
    if sanitized_size < 3:
        return None
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sanitized_size, sanitized_size))


def build_edge_guard_kernel(kernel_size: int, image_shape: tuple[int, int]) -> np.ndarray | None:
    sanitized_size = sanitize_kernel_size(max(1, kernel_size), image_shape)
    if sanitized_size < 3:
        return None
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (sanitized_size, sanitized_size))


def resolve_adaptive_tuning(
    config: StackingConfig,
    frame_count: int,
    image_shape: tuple[int, int],
) -> AdaptiveStackingTuning:
    del image_shape

    if frame_count <= 3:
        return AdaptiveStackingTuning(
            focus_confidence_margin=max(config.focus_confidence_margin, 0.34),
            mask_blur_sigma=max(config.mask_blur_sigma, 2.6),
            decision_kernel_size=max(config.decision_kernel_size, 15),
            blend_pyramid_levels=max(config.blend_pyramid_levels, 5),
            edge_guard_core_kernel_size=max(config.edge_guard_core_kernel_size, 11),
            edge_guard_confidence_power=max(config.edge_guard_confidence_power, 2.2),
            local_alignment_strength=max(config.local_alignment_strength, 0.96),
            local_alignment_max_shift=max(config.local_alignment_max_shift, 8.4),
        )

    if frame_count <= 5:
        return AdaptiveStackingTuning(
            focus_confidence_margin=max(config.focus_confidence_margin, 0.28),
            mask_blur_sigma=max(config.mask_blur_sigma, 2.4),
            decision_kernel_size=max(config.decision_kernel_size, 13),
            blend_pyramid_levels=max(config.blend_pyramid_levels, 5),
            edge_guard_core_kernel_size=max(config.edge_guard_core_kernel_size, 9),
            edge_guard_confidence_power=max(config.edge_guard_confidence_power, 2.0),
            local_alignment_strength=max(config.local_alignment_strength, 0.88),
            local_alignment_max_shift=max(config.local_alignment_max_shift, 7.0),
        )

    if frame_count <= 8:
        return AdaptiveStackingTuning(
            focus_confidence_margin=max(config.focus_confidence_margin, 0.22),
            mask_blur_sigma=max(config.mask_blur_sigma, 2.3),
            decision_kernel_size=max(config.decision_kernel_size, 11),
            blend_pyramid_levels=max(config.blend_pyramid_levels, 4),
            edge_guard_core_kernel_size=max(config.edge_guard_core_kernel_size, 7),
            edge_guard_confidence_power=max(config.edge_guard_confidence_power, 1.8),
            local_alignment_strength=max(config.local_alignment_strength, 0.76),
            local_alignment_max_shift=max(config.local_alignment_max_shift, 5.4),
        )

    if frame_count <= 16:
        return AdaptiveStackingTuning(
            focus_confidence_margin=max(config.focus_confidence_margin, 0.16),
            mask_blur_sigma=max(config.mask_blur_sigma, 2.3),
            decision_kernel_size=max(config.decision_kernel_size, 9),
            blend_pyramid_levels=max(config.blend_pyramid_levels, 4),
            edge_guard_core_kernel_size=max(config.edge_guard_core_kernel_size, 7),
            edge_guard_confidence_power=max(config.edge_guard_confidence_power, 1.6),
            local_alignment_strength=max(config.local_alignment_strength, 0.60),
            local_alignment_max_shift=max(config.local_alignment_max_shift, 4.0),
        )

    if frame_count <= 24:
        return AdaptiveStackingTuning(
            focus_confidence_margin=max(0.18, config.focus_confidence_margin),
            mask_blur_sigma=max(2.05, config.mask_blur_sigma - 0.12),
            decision_kernel_size=max(9, config.decision_kernel_size),
            blend_pyramid_levels=3,
            edge_guard_core_kernel_size=max(7, config.edge_guard_core_kernel_size),
            edge_guard_confidence_power=max(1.45, config.edge_guard_confidence_power),
            local_alignment_strength=max(0.52, config.local_alignment_strength - 0.02),
            local_alignment_max_shift=max(3.0, config.local_alignment_max_shift),
        )

    if frame_count <= 32:
        return AdaptiveStackingTuning(
            focus_confidence_margin=max(0.17, config.focus_confidence_margin),
            mask_blur_sigma=max(2.0, config.mask_blur_sigma - 0.1),
            decision_kernel_size=max(9, config.decision_kernel_size),
            blend_pyramid_levels=3,
            edge_guard_core_kernel_size=max(7, config.edge_guard_core_kernel_size),
            edge_guard_confidence_power=max(1.42, config.edge_guard_confidence_power),
            local_alignment_strength=max(0.48, config.local_alignment_strength),
            local_alignment_max_shift=max(2.8, config.local_alignment_max_shift),
        )

    return AdaptiveStackingTuning(
        focus_confidence_margin=max(0.15, config.focus_confidence_margin + 0.02),
        mask_blur_sigma=max(1.9, config.mask_blur_sigma - 0.2),
        decision_kernel_size=max(7, config.decision_kernel_size),
        blend_pyramid_levels=3,
        edge_guard_core_kernel_size=max(5, config.edge_guard_core_kernel_size),
        edge_guard_confidence_power=max(1.3, config.edge_guard_confidence_power - 0.05),
        local_alignment_strength=max(0.40, config.local_alignment_strength - 0.03),
        local_alignment_max_shift=max(2.2, config.local_alignment_max_shift),
    )


def unsharp_mask(image: np.ndarray, protect_mask: np.ndarray | None = None) -> np.ndarray:
    blurred = cv2.GaussianBlur(image, (0, 0), 1.1)
    sharpened = cv2.addWeighted(image, 1.08, blurred, -0.08, 0)
    if protect_mask is None:
        return np.clip(sharpened, 0, 255).astype(np.uint8)

    protect = cv2.GaussianBlur(np.clip(protect_mask, 0.0, 1.0).astype(np.float32), (0, 0), 1.0)
    protected = (
        sharpened.astype(np.float32) * (1.0 - protect[..., None])
        + image.astype(np.float32) * protect[..., None]
    )
    return np.clip(protected, 0, 255).astype(np.uint8)


def encode_jpeg_image(image: np.ndarray, jpeg_quality: int = 95) -> bytes:
    ok, encoded = cv2.imencode(
        ".jpg",
        image,
        [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
    )
    if not ok:
        raise FocusStackingError("無法輸出合成結果。")
    return encoded.tobytes()

from __future__ import annotations

import json
from pathlib import Path

from focus_stacking import (
    StackingConfig,
    stack_frame_files_to_jpeg,
    suggest_adaptive_focus_positions,
)


def _coerce_frame_file_list(frame_files: object) -> list[str]:
    if frame_files is None:
        return []

    if isinstance(frame_files, (list, tuple)):
        return [str(file_path) for file_path in frame_files]

    to_array = getattr(frame_files, "toArray", None)
    if callable(to_array):
        return [str(file_path) for file_path in to_array()]

    size = getattr(frame_files, "size", None)
    get = getattr(frame_files, "get", None)
    if callable(size) and callable(get):
        return [str(get(index)) for index in range(int(size()))]

    try:
        return [str(file_path) for file_path in frame_files]
    except TypeError as exc:
        raise TypeError(f"Unsupported frame_files bridge type: {type(frame_files)!r}") from exc


def stack_files_to_json(
    working_frame_files: object,
    full_resolution_frame_files: object,
    stacking_mode: str = "A",
    diagnostics_output_dir: str | None = None,
    output_file: str | None = None,
    progress_reporter: object | None = None,
) -> str:
    working_files = _coerce_frame_file_list(working_frame_files)
    full_resolution_files = _coerce_frame_file_list(full_resolution_frame_files)
    if not working_files:
        raise ValueError("At least one working frame file is required.")
    if len(working_files) != len(full_resolution_files):
        raise ValueError("Working and full-resolution frame counts must match.")
    if not output_file:
        raise ValueError("An output JPEG file is required.")

    if diagnostics_output_dir:
        Path(diagnostics_output_dir).mkdir(parents=True, exist_ok=True)

    def report_progress(percent: int, message: str) -> None:
        if progress_reporter is None:
            return
        progress_reporter.update(int(percent))
        progress_reporter.log(str(message))

    result = stack_frame_files_to_jpeg(
        working_frame_files=working_files,
        full_resolution_frame_files=full_resolution_files,
        output_path=output_file,
        config=StackingConfig(
            stacking_mode=str(stacking_mode or "A"),
            diagnostics_output_dir=diagnostics_output_dir,
            jpeg_quality=96,
        ),
        progress_callback=report_progress,
    )

    return json.dumps(
        {
            "outputPath": str(Path(output_file)),
            "width": int(result["width"]),
            "height": int(result["height"]),
            "frameCount": int(result["frameCount"]),
        }
    )


def stack_manifest_to_json(
    manifest_json: str,
    stacking_mode: str = "A",
    diagnostics_output_dir: str | None = None,
    output_file: str | None = None,
    progress_reporter: object | None = None,
) -> str:
    manifest = json.loads(str(manifest_json))
    schema_version = int(manifest.get("schemaVersion", 0))
    if schema_version not in {2, 3}:
        raise ValueError("Unsupported focus stack manifest schema.")
    frames = list(manifest.get("frames") or [])
    if not frames:
        raise ValueError("The focus stack manifest contains no frames.")

    working_files = [str(frame["workingPath"]) for frame in frames]
    full_resolution_files = [str(frame["jpegPath"]) for frame in frames]
    focus_positions = [
        float(frame.get("actualFocusDiopters", frame["requestedFocusDiopters"]))
        for frame in frames
    ]
    raw_files = [frame.get("dngPath") for frame in frames]
    frame_metadata = frames if schema_version >= 3 else None
    if not output_file:
        raise ValueError("An output JPEG file is required.")

    def report_progress(percent: int, message: str) -> None:
        if progress_reporter is None:
            return
        progress_reporter.update(int(percent))
        progress_reporter.log(str(message))

    result = stack_frame_files_to_jpeg(
        working_frame_files=working_files,
        full_resolution_frame_files=full_resolution_files,
        output_path=output_file,
        config=StackingConfig(
            stacking_mode=str(stacking_mode or "A"),
            diagnostics_output_dir=diagnostics_output_dir,
            jpeg_quality=97,
            require_locked_lens_metadata=schema_version >= 3,
            enable_feature_alignment=schema_version >= 3,
        ),
        progress_callback=report_progress,
        focus_positions=focus_positions,
        raw_frame_files=raw_files,
        frame_metadata=frame_metadata,
    )
    return json.dumps(
        {
            "outputPath": str(Path(output_file)),
            "width": int(result["width"]),
            "height": int(result["height"]),
            "frameCount": int(result["frameCount"]),
            "schemaVersion": schema_version,
        }
    )


def suggest_supplemental_focus_positions_json(
    working_frame_files: object,
    focus_positions: object,
    max_supplemental: int = 4,
) -> str:
    files = _coerce_frame_file_list(working_frame_files)
    positions = [float(value) for value in _coerce_frame_file_list(focus_positions)]
    suggestions = suggest_adaptive_focus_positions(
        files,
        positions,
        max_supplemental=max(0, int(max_supplemental)),
    )
    return json.dumps({"focusPositions": suggestions})

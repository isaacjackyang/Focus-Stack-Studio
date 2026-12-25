"""Stacks a scene of bench_scenes.py with the Python version, for comparison.

    python bench_python.py BENCH_DIR SCENE MODE RESULT.png [plain]

`plain` leaves out the contrast enhancement and sharpening that the Python version adds after
restoring the full resolution. Writes the index of the reference frame next to the result.
"""

import sys
from pathlib import Path

import cv2

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import focus_stacking as fs  # noqa: E402

cv2.setNumThreads(4)
folder, mode, result = Path(sys.argv[1]) / sys.argv[2], sys.argv[3], Path(sys.argv[4])
frames = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in sorted(folder.glob("frame_*.png"))]
if "plain" in sys.argv[5:]:
    fs.enhance_restored_output_detail = lambda image: image
    fs.psf_deconvolve_luminance = lambda image, **_: image
small = fs.normalize_frames(frames, fs.resolve_effective_output_edge(fs.MAX_OUTPUT_EDGE, len(frames)))
cv2.imwrite(str(result), fs.stack_frames(frames, fs.StackingConfig(stacking_mode=mode)))
result.with_suffix(".ref").write_text(str(fs.select_reference_frame(small, "AUTO")))

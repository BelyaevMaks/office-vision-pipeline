from __future__ import annotations

import numpy as np

from src.detector import Detection
from src.line_crossing import Direction, LineCrossingDetector
from src.preprocess import apply_clahe, crop_roi, is_grayscale


def test_is_grayscale_distinguishes_ir_and_color_frames():
    ir_frame = np.full((64, 64, 3), 90, dtype=np.uint8)
    color_frame = np.zeros((64, 64, 3), dtype=np.uint8)
    color_frame[:, :, 0] = 20
    color_frame[:, :, 1] = 180
    color_frame[:, :, 2] = 60

    assert bool(is_grayscale(ir_frame)) is True
    assert bool(is_grayscale(color_frame)) is False


def test_apply_clahe_preserves_shape_and_increases_contrast():
    low_contrast = np.full((128, 128, 3), 60, dtype=np.uint8)
    low_contrast[32:96, 32:96, :] = 85

    enhanced = apply_clahe(low_contrast)
    assert enhanced.shape == low_contrast.shape
    assert enhanced.dtype == np.uint8
    assert float(enhanced.std()) > float(low_contrast.std())


def test_crop_roi_returns_subregion_and_offsets():
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    cropped, (x1, y1, x2, y2) = crop_roi(frame)
    assert cropped.shape == (y2 - y1, x2 - x1, 3)
    assert x1 < x2 <= 1920
    assert y1 < y2 <= 1080


def test_line_crossing_detects_entry_across_threshold():
    detector = LineCrossingDetector(p1=(400, 500), p2=(900, 500))
    events = []
    # Person enters through doorway (door top near y=20, threshold at y=500)
    # Moving downward in frame: cy goes from 240 (door side) -> 480 -> 660 (deep room)
    for frame_no, y2 in enumerate(range(420, 900, 40)):
        y1 = max(20.0, float(y2 - 420))
        det = Detection(
            track_id=7,
            x1=600.0,
            y1=y1,
            x2=700.0,
            y2=float(y2),
            conf=0.9,
        )
        events.extend(detector.update([det], frame_no))

    assert any(ev.direction == Direction.ENTRY for ev in events)

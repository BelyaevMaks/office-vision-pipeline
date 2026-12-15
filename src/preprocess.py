"""Grayscale detection and frame annotation utilities."""
from __future__ import annotations

import numpy as np
import cv2
import src.config as cfg


def is_grayscale(frame: np.ndarray) -> bool:
    """Detect if frame is B&W (IR night) by checking inter-channel color difference."""
    if frame.ndim != 3 or frame.shape[2] != 3:
        return False
    r = frame[:, :, 0].astype(np.int16)
    g = frame[:, :, 1].astype(np.int16)
    b = frame[:, :, 2].astype(np.int16)
    diff = np.mean(np.abs(r - g)) + np.mean(np.abs(g - b)) + np.mean(np.abs(r - b))
    return bool(diff < cfg.GRAY_CHANNEL_STD_THRESHOLD * 3)


def annotate_bboxes(frame: np.ndarray, bbox, label: str, is_gray: bool):
    """Draw bbox + label on frame copy."""
    out = frame.copy()
    if bbox is None:
        return out
    x1, y1, x2, y2 = [int(v) for v in bbox]
    color = (0, 255, 0) if not is_gray else (200, 200, 200)
    cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
    cv2.putText(out, label, (x1, max(y1 - 10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    # Draw bbox bottom edge (y2) highlight — this is what crosses the threshold
    cv2.line(out, (x1, y2), (x2, y2), (0, 255, 255), 2)
    return out


def apply_clahe(frame: np.ndarray) -> np.ndarray:
    """Apply CLAHE contrast enhancement for B&W/IR frames."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=cfg.CLAHE_CLIP_LIMIT,
                           tileGridSize=cfg.CLAHE_TILE_GRID)
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def crop_roi(frame: np.ndarray) -> tuple[np.ndarray, tuple]:
    """Crop frame to ROI. Returns (cropped_frame, (x1,y1,x2,y2))."""
    return frame[cfg.ROI_Y1:cfg.ROI_Y2, cfg.ROI_X1:cfg.ROI_X2], \
           (cfg.ROI_X1, cfg.ROI_Y1, cfg.ROI_X2, cfg.ROI_Y2)


def annotate_door(frame: np.ndarray):
    """Draw door frame, threshold line, ROI box, and door opening outline."""
    out = frame.copy()

    p1 = np.array(cfg.DOOR_P1, dtype=int)
    p2 = np.array(cfg.DOOR_P2, dtype=int)

    # Threshold line (P3→P4 = DOOR_P1→DOOR_P2)
    cv2.line(out, tuple(p1), tuple(p2), (0, 255, 255), 3)
    cv2.circle(out, tuple(p1), 7, (0, 255, 255), -1)
    cv2.circle(out, tuple(p2), 7, (0, 255, 255), -1)

    # Full door frame polygon if 4 points available
    if cfg.DOOR_FRAME is not None:
        pts = [
            tuple(int(round(v)) for v in cfg.DOOR_FRAME[key])
            for key in ("p1", "p2", "p4", "p3")
        ]
        overlay = out.copy()
        cv2.fillPoly(overlay, [np.array(pts, dtype=np.int32)], (40, 40, 180))
        out = cv2.addWeighted(overlay, 0.12, out, 0.88, 0)
        # Door edges
        for i, j in [(0, 1), (1, 2), (2, 3), (3, 0)]:
            cv2.line(out, pts[i], pts[j], (0, 0, 255), 2)

    return out
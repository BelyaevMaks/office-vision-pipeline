"""Geometry primitives and event dataclasses for door-crossing detection."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Direction(Enum):
    ENTRY = "ENTRY"
    EXIT = "EXIT"


_DIR_RU = {Direction.ENTRY: "ВХОД", Direction.EXIT: "ВЫХОД"}


@dataclass
class CrossingEvent:
    track_id: int
    direction: Direction
    timestamp: float
    cx: float
    cy: float
    frame_no: int
    bbox_area: float
    method: str = "line"


def bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Intersection over Union between (x1, y1, x2, y2) bounding boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    a_area = (a[2] - a[0]) * (a[3] - a[1])
    b_area = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (a_area + b_area - inter)


def bbox_center_dist(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    """Euclidean distance between centers of two (x1, y1, x2, y2) boxes."""
    acx = (a[0] + a[2]) / 2.0
    acy = (a[1] + a[3]) / 2.0
    bcx = (b[0] + b[2]) / 2.0
    bcy = (b[1] + b[3]) / 2.0
    return ((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5

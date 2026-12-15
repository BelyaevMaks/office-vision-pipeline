"""YOLOv11 + ByteTrack person detector/tracker with ROI crop."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

import src.config as cfg
from src.preprocess import crop_roi


@dataclass
class Detection:
    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cx: float = 0.0
    cy: float = 0.0
    # COCO keypoints: [17, 3] = (x, y, conf) — None if pose model not used
    # Indices: 5,6=shoulders 11,12=hips 15,16=ankles 0=nose
    keypoints: np.ndarray | None = None

    def __post_init__(self):
        self.cx = (self.x1 + self.x2) / 2
        self.cy = (self.y1 + self.y2) / 2


class PersonTracker:
    def __init__(self, use_roi: bool = False, model_name: str | None = None):
        from ultralytics import YOLO

        chosen = model_name or cfg.YOLO_MODEL
        model_path = Path(cfg.MODELS_DIR) / chosen
        target = str(model_path) if model_path.exists() else chosen
        print(f"[YOLO] Loading {target}")
        self.model = YOLO(target)
        self.use_roi = use_roi
        self.is_pose = (self.model.task == 'pose')
        if self.is_pose:
            print(f"[YOLO] Pose mode: keypoints enabled (direction via body orientation)")

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Detect persons. If use_roi, crops ROI and maps coords back."""
        if self.use_roi:
            crop, (rx1, ry1, rx2, ry2) = crop_roi(frame)
            dets = self._detect_in(crop)
            # Map detections back to full frame coordinates
            for d in dets:
                d.x1 += rx1
                d.y1 += ry1
                d.x2 += rx1
                d.y2 += ry1
                d.cx = (d.x1 + d.x2) / 2
                d.cy = (d.y1 + d.y2) / 2
                if d.keypoints is not None:
                    d.keypoints[:, 0] += rx1  # x offset
                    d.keypoints[:, 1] += ry1  # y offset
            return dets
        return self._detect_in(frame)

    def _detect_in(self, frame: np.ndarray) -> list[Detection]:
        results = self.model.track(
            frame,
            persist=True,
            verbose=False,
            classes=cfg.TRACK_CLASSES,
            conf=cfg.PERSON_CONF,
            tracker="bytetrack.yaml",
        )
        r = results[0]
        boxes = r.boxes
        kps = r.keypoints.data if (self.is_pose and r.keypoints is not None) else None
        dets = []
        if boxes.id is not None:
            for idx, (b, tid) in enumerate(zip(boxes, boxes.id)):
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                det_kp = kps[idx].cpu().numpy() if (kps is not None and idx < len(kps)) else None
                dets.append(Detection(
                    track_id=int(tid),
                    x1=x1, y1=y1, x2=x2, y2=y2,
                    conf=float(b.conf),
                    keypoints=det_kp,
                ))
        return dets
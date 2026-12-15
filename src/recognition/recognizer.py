"""Face recognizer: insightface wrapper for detection + ArcFace embeddings.

Uses insightface's built-in SCRFD detector + ArcFace (w600k_r50) model.
On CPU: ctx_id=-1, on GPU: ctx_id=0.
"""
from __future__ import annotations

import numpy as np
import cv2

import src.config as cfg
from src.recognition.face_db import FaceDB


class FaceRecognizer:
    def __init__(self, db: FaceDB | None = None, ctx_id: int = -1):
        self.ctx_id = ctx_id
        self.db = db or FaceDB()
        self.app = None  # lazy load

    def _ensure_model(self):
        """Lazy-load insightface model (slow first call, downloads model)."""
        if self.app is not None:
            return
        import insightface
        from insightface.app import FaceAnalysis
        self.app = FaceAnalysis(name=cfg.ARCFACE_MODEL, providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=self.ctx_id, det_size=(640, 640))
        print(f"[ArcFace] Model loaded: {cfg.ARCFACE_MODEL}, ctx={self.ctx_id}")

    def detect_face(self, frame: np.ndarray, person_bbox: tuple | None = None,
                     is_night: bool = False) -> dict | None:
        """Detect face in frame, optionally within person bbox crop.

        Returns dict with 'bbox', 'embedding', 'det_score' or None.
        """
        self._ensure_model()

        # Crop person region if bbox given
        if person_bbox is not None:
            x1, y1, x2, y2 = [int(v) for v in person_bbox]
            # Add 10% margin around person bbox
            h, w = frame.shape[:2]
            mx = int((x2 - x1) * 0.1)
            my = int((y2 - y1) * 0.1)
            cx1 = max(0, x1 - mx)
            cy1 = max(0, y1 - my)
            cx2 = min(w, x2 + mx)
            cy2 = min(h, y2 + my)
            crop = frame[cy1:cy2, cx1:cx2]
        else:
            crop = frame
            cx1, cy1 = 0, 0

        if crop.size == 0:
            return None

        faces = self.app.get(crop)
        if not faces:
            return None

        # Pick face with highest detection score
        conf_thresh = cfg.FACE_CONF_NIGHT if is_night else cfg.FACE_CONF_DAY
        valid = [f for f in faces if f.det_score >= conf_thresh]
        if not valid:
            return None

        best = max(valid, key=lambda f: f.det_score)

        # Skip tiny faces (unreliable for ArcFace)
        fb_shape = best.bbox.astype(int)
        face_w = fb_shape[2] - fb_shape[0]
        face_h = fb_shape[3] - fb_shape[1]
        if face_w < 20 or face_h < 20:
            return None

        # Map face bbox back to full frame coords
        fb = best.bbox.astype(int)
        face_bbox = (fb[0] + cx1, fb[1] + cy1, fb[2] + cx1, fb[3] + cy1)

        return {
            "bbox": face_bbox,
            "embedding": best.embedding,
            "det_score": float(best.det_score),
        }

    def recognize(self, frame: np.ndarray, person_bbox: tuple | None = None,
                  is_night: bool = False) -> tuple[str, float, dict | None]:
        """Recognize face in frame. Returns (name, distance, face_info).

        name = 'Неизвестный' if no match or no face detected.
        """
        face = self.detect_face(frame, person_bbox, is_night)
        if face is None:
            return "Неизвестный", float("inf"), None

        threshold = cfg.FACE_MATCH_THRESHOLD_NIGHT if is_night else cfg.FACE_MATCH_THRESHOLD
        name, dist = self.db.search(face["embedding"], threshold=threshold)

        if name is None:
            label = "Неизвестный (ночной режим)" if is_night else "Неизвестный"
            return label, dist, face

        return name, dist, face

    def register(self, name: str, photo_path: str) -> int:
        """Register a new face from photo file. Returns person_id."""
        img = cv2.imread(photo_path)
        if img is None:
            raise FileNotFoundError(f"Cannot read: {photo_path}")

        self._ensure_model()
        faces = self.app.get(img)
        if not faces:
            raise ValueError(f"No face detected in: {photo_path}")

        best = max(faces, key=lambda f: f.det_score)
        pid = self.db.add(name, best.embedding, photo_path)
        print(f"[FaceDB] Registered: {name} (id={pid}, det_score={best.det_score:.2f})")
        return pid
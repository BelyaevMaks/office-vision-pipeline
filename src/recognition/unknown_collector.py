"""Unknown face collector: saves embeddings of unrecognized faces for later clustering.

Stores:
- Face photo crop (JPEG) in data/face_db/unknown/<timestamp>_<track_id>.jpg
- Embedding + metadata in SQLite table unknown_faces
"""
from __future__ import annotations
import sqlite3
from pathlib import Path
from datetime import datetime, timezone, timedelta
import cv2
import numpy as np
import src.config as cfg


class UnknownCollector:
    def __init__(self, db_dir: Path | None = None):
        self.db_dir = Path(db_dir or cfg.FACE_DB_DIR)
        self.unknown_dir = self.db_dir / "unknown"
        self.unknown_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.db_dir / "unknown_faces.sqlite"
        self._init_db()

    def _init_db(self):
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS unknown_faces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                track_id INTEGER NOT NULL,
                is_night INTEGER NOT NULL DEFAULT 0,
                photo_path TEXT,
                embedding BLOB NOT NULL,
                det_score REAL,
                matched_person_id INTEGER
            )
        """)
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_unk_ts ON unknown_faces(timestamp)")
        self.conn.commit()

    def save(self, face_info: dict, frame: np.ndarray, track_id: int,
             is_night: bool, identity: str = "") -> int | None:
        """Save unknown face embedding + photo. Returns row ID or None if face_info is None."""
        if face_info is None:
            return None

        embedding = face_info.get("embedding")
        if embedding is None:
            return None

        # Don't save if identity was recognized (known person)
        if identity and identity not in ("Неизвестный", "Неизвестный (ночный режим)"):
            return None

        # Save photo crop
        tz_offset = timedelta(hours=cfg.TZ_OFFSET_HOURS)
        ts = datetime.now(timezone.utc) + tz_offset
        ts_str = ts.strftime('%Y%m%d_%H%M%S')
        photo_name = f"{ts_str}_trk{track_id}.jpg"
        photo_path = self.unknown_dir / photo_name

        # Crop face region with margin
        fb = face_info.get("bbox")
        if fb is not None:
            x1, y1, x2, y2 = [int(v) for v in fb]
            h, w = frame.shape[:2]
            margin = 20
            cx1 = max(0, x1 - margin)
            cy1 = max(0, y1 - margin)
            cx2 = min(w, x2 + margin)
            cy2 = min(h, y2 + margin)
            crop = frame[cy1:cy2, cx1:cx2]
            if crop.size > 0:
                cv2.imwrite(str(photo_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 85])

        # Save embedding as BLOB
        emb_blob = embedding.astype(np.float32).tobytes()
        det_score = face_info.get("det_score", 0.0)

        cur = self.conn.execute("""
            INSERT INTO unknown_faces (timestamp, track_id, is_night, photo_path,
                                         embedding, det_score, matched_person_id)
            VALUES (?, ?, ?, ?, ?, ?, NULL)
        """, (
            ts.strftime('%Y-%m-%d %H:%M:%S'),
            track_id,
            int(is_night),
            str(photo_path),
            emb_blob,
            det_score,
        ))
        self.conn.commit()
        return cur.lastrowid

    def get_all_embeddings(self) -> list[tuple[int, np.ndarray, dict]]:
        """Load all unknown embeddings for clustering. Returns [(id, embedding, metadata)]."""
        rows = self.conn.execute(
            "SELECT id, embedding, track_id, is_night, photo_path, det_score FROM unknown_faces"
        ).fetchall()
        result = []
        for r in rows:
            emb = np.frombuffer(r[1], dtype=np.float32)
            meta = {"track_id": r[2], "is_night": bool(r[3]), "photo_path": r[4], "det_score": r[5]}
            result.append((r[0], emb, meta))
        return result

    def delete(self, row_ids: list[int]):
        """Delete processed unknown faces."""
        if not row_ids:
            return
        placeholders = ",".join("?" * len(row_ids))
        self.conn.execute(f"DELETE FROM unknown_faces WHERE id IN ({placeholders})", row_ids)
        self.conn.commit()

    def close(self):
        self.conn.close()
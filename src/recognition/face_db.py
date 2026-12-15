"""Face database: FAISS IndexIDMap2 + SQLite metadata for known faces.

Each registered person has:
- Unique ID (auto-increment SQLite primary key)
- Name (string)
- Face embedding (512-dim normalized ArcFace vector stored under person_id in FAISS)
- Registration photo path (stored in SQLite)

Using `IndexIDMap2(IndexFlatL2)` binds every FAISS vector directly to its SQLite
`person_id`, preventing ID drift after deletions or re-registrations.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import faiss
import numpy as np

import src.config as cfg


def _norm(emb: np.ndarray) -> np.ndarray:
    """L2-normalize embedding as float32 vector."""
    arr = np.asarray(emb, dtype=np.float32)
    n = float(np.linalg.norm(arr))
    return (arr / n).astype(np.float32) if n > 0 else arr


class FaceDB:
    def __init__(self, db_dir: Path | None = None):
        self.db_dir = Path(db_dir or cfg.FACE_DB_DIR)
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.db_dir / "faces.sqlite"
        self.index_path = self.db_dir / "face_index.faiss"

        self._init_db()
        self._init_index()

    def __enter__(self) -> "FaceDB":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _init_db(self) -> None:
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS faces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                photo_path TEXT,
                registered_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self.conn.commit()

    @staticmethod
    def _new_index() -> faiss.IndexIDMap2:
        return faiss.IndexIDMap2(faiss.IndexFlatL2(cfg.FACE_EMBED_DIM))

    def _init_index(self) -> None:
        if self.index_path.exists():
            loaded = faiss.read_index(str(self.index_path))
            if isinstance(loaded, faiss.IndexIDMap2):
                self.index = loaded
            else:
                # Migrate legacy IndexFlatL2 (positional 0..N-1 -> SQLite ids) cleanly
                migrated = self._new_index()
                if loaded.ntotal > 0:
                    vectors = np.vstack([loaded.reconstruct(i) for i in range(loaded.ntotal)])
                    ids = np.arange(1, loaded.ntotal + 1, dtype=np.int64)
                    migrated.add_with_ids(vectors, ids)
                self.index = migrated
        else:
            self.index = self._new_index()

    @property
    def count(self) -> int:
        return self.index.ntotal

    def add(self, name: str, embedding: np.ndarray, photo_path: str = "") -> int:
        """Add face to database atomically across SQLite and FAISS. Returns person_id."""
        vec = _norm(embedding).reshape(1, -1)
        if vec.shape != (1, cfg.FACE_EMBED_DIM):
            raise ValueError(
                f"Expected embedding shape (1, {cfg.FACE_EMBED_DIM}), got {vec.shape}"
            )

        cur = self.conn.execute(
            "INSERT INTO faces (name, photo_path) VALUES (?, ?)",
            (name, photo_path),
        )
        person_id = int(cur.lastrowid)
        ids = np.array([person_id], dtype=np.int64)
        try:
            self.index.add_with_ids(vec, ids)
            self._save_index()
        except Exception:
            self.conn.rollback()
            self.index.remove_ids(ids)
            raise
        self.conn.commit()
        return person_id

    def search(
        self, embedding: np.ndarray, threshold: float = 0.6
    ) -> tuple[str | None, float]:
        """Search for matching face. Returns (name, L2_distance) or (None, dist)."""
        if self.index.ntotal == 0:
            return None, float("inf")

        q = _norm(embedding).reshape(1, -1)
        distances, indices = self.index.search(q, 1)
        dist = float(distances[0][0])
        person_id = int(indices[0][0])

        if person_id < 0 or dist > threshold:
            return None, dist

        row = self.conn.execute(
            "SELECT name FROM faces WHERE id = ?", (person_id,)
        ).fetchone()
        if row is None:
            return None, dist
        return row[0], dist

    def list_all(self) -> list[dict]:
        """List all registered faces."""
        rows = self.conn.execute(
            "SELECT id, name, photo_path, registered_at FROM faces ORDER BY id"
        ).fetchall()
        return [
            {"id": r[0], "name": r[1], "photo_path": r[2], "registered_at": r[3]}
            for r in rows
        ]

    def delete(self, person_id: int) -> bool:
        """Delete face by ID from both SQLite and FAISS index."""
        cur = self.conn.execute("DELETE FROM faces WHERE id = ?", (person_id,))
        self.conn.commit()
        deleted = cur.rowcount > 0
        if deleted and self.index.ntotal > 0:
            self.index.remove_ids(np.array([person_id], dtype=np.int64))
            self._save_index()
        return deleted

    def rebuild_index(self, embeddings: list[tuple[int, np.ndarray]]) -> None:
        """Rebuild FAISS index from scratch with given (person_id, embedding) pairs."""
        self.index = self._new_index()
        if embeddings:
            ordered = sorted(embeddings, key=lambda x: x[0])
            vectors = np.vstack([_norm(emb) for _, emb in ordered])
            ids = np.array([pid for pid, _ in ordered], dtype=np.int64)
            self.index.add_with_ids(vectors, ids)
        self._save_index()

    def _save_index(self) -> None:
        faiss.write_index(self.index, str(self.index_path))

    def close(self) -> None:
        self.conn.close()

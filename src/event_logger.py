"""Event logger: SQLite storage for door crossing events."""
from __future__ import annotations
import sqlite3
from pathlib import Path
from datetime import datetime, timezone, timedelta
from src.line_crossing import CrossingEvent, Direction
import src.config as cfg

_DIR_RU = {Direction.ENTRY: "ВХОД", Direction.EXIT: "ВЫХОД"}

class EventLogger:
    def __init__(self, db_path: Path | None = None):
        self.db_path = Path(db_path or cfg.DATA_DIR / "events.sqlite")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self._init_db()

    def _init_db(self):
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                direction TEXT NOT NULL,
                track_id INTEGER NOT NULL,
                identity TEXT NOT NULL,
                method TEXT NOT NULL,
                is_night INTEGER NOT NULL DEFAULT 0,
                frame_no INTEGER,
                cx REAL,
                cy REAL,
                bbox_area REAL,
                video_source TEXT
            )
        """)
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_events_ts ON events(timestamp)")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_events_dir ON events(direction)")
        self.conn.commit()

    def log_event(self, event: CrossingEvent, identity: str, is_night: bool,
                  video_source: str = ""):
        """Log a crossing event to the database."""
        ts = datetime.fromtimestamp(event.timestamp, tz=timezone.utc) + timedelta(hours=cfg.TZ_OFFSET_HOURS)
        self.conn.execute("""
            INSERT INTO events (timestamp, direction, track_id, identity, method,
                                is_night, frame_no, cx, cy, bbox_area, video_source)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            ts.strftime('%Y-%m-%d %H:%M:%S'),
            event.direction.value,  # ENTRY or EXIT
            event.track_id,
            identity,
            event.method,
            int(is_night),
            event.frame_no,
            event.cx, event.cy,
            event.bbox_area,
            video_source,
        ))
        self.conn.commit()

    def get_events(self, limit: int = 100, direction: str | None = None) -> list[dict]:
        """Query recent events."""
        query = "SELECT * FROM events"
        params = []
        if direction:
            query += " WHERE direction = ?"
            params.append(direction)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        rows = self.conn.execute(query, params).fetchall()
        cols = [d[0] for d in self.conn.execute("SELECT * FROM events LIMIT 0").description]
        return [dict(zip(cols, r)) for r in rows]

    def close(self):
        self.conn.close()
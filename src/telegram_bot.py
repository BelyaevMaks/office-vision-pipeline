"""Telegram bot for sending alerts with photos via curl."""
from __future__ import annotations

import warnings
import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import subprocess

warnings.filterwarnings('ignore', category=FutureWarning)

import src.config as cfg
from src.line_crossing import CrossingEvent, Direction

_DIR_RU = {Direction.ENTRY: "ВХОД", Direction.EXIT: "ВЫХОД"}
_DIR_VIS = {Direction.ENTRY: "ENTRY >>>", Direction.EXIT: "<<< EXIT"}


class TelegramBot:
    def __init__(self, token: str, chat_id: str):
        self.token = token
        self.chat_id = chat_id
        self.api = f"https://api.telegram.org/bot{token}"

    def send_event(self, event: CrossingEvent, frame: np.ndarray,
                   bbox: tuple, is_gray: bool,
                   vid_ts: datetime | None = None,
                   identity: str = "") -> bool:
        """Send photo + caption to Telegram via curl. Returns True on success."""
        if not self.token or not self.chat_id:
            ts = vid_ts or datetime.now()
            print(f"[TG-MOCK] {_DIR_RU[event.direction]} track={event.track_id} @ {ts.strftime('%H:%M:%S')}")
            return False

        x1, y1, x2, y2 = [int(v) for v in bbox]
        annotated = frame.copy()

        color = (200, 200, 200) if is_gray else (0, 255, 0)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
        p1 = tuple(int(v) for v in cfg.DOOR_P1)
        p2 = tuple(int(v) for v in cfg.DOOR_P2)
        cv2.line(annotated, p1, p2, (0, 0, 255), 2)
        if cfg.DOOR_FRAME is not None:
            pts = [cfg.DOOR_FRAME["p1"], cfg.DOOR_FRAME["p2"],
                   cfg.DOOR_FRAME["p4"], cfg.DOOR_FRAME["p3"]]
            for i, j in [(0,1),(1,2),(2,3),(3,0)]:
                cv2.line(annotated, pts[i], pts[j], (0, 0, 255), 1)
        cv2.putText(annotated, _DIR_VIS[event.direction], (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

        if not identity:
            identity = "Неизвестный (ночной режим)" if is_gray else "Неизвестный"
        mode = "Ночной (ИК)" if is_gray else "Дневной (RGB)"

        ts = vid_ts or datetime.fromtimestamp(event.timestamp)
        ts_str = ts.strftime('%Y-%m-%d %H:%M:%S')
        dir_ru = _DIR_RU[event.direction]

        caption = (
            f"🚪 Зафиксирован {dir_ru}\n"
            f"👤 {identity}\n"
            f"🕐 {ts_str}\n"
            f"📷 {mode}\n"
            f"🎯 Track #{event.track_id}"
        )

        ok, buf = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return False

        # Write to temp file, send via curl, delete
        try:
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
                f.write(buf.tobytes())
                tmp_path = f.name

            result = subprocess.run(
                ['curl', '-s', '-X', 'POST',
                 f'{self.api}/sendPhoto',
                 '-F', f'chat_id={self.chat_id}',
                 '-F', f'photo=@{tmp_path}',
                 '-F', f'caption={caption}',
                 '--connect-timeout', '10',
                 '--max-time', '30'],
                capture_output=True, text=True, timeout=35
            )

            Path(tmp_path).unlink(missing_ok=True)

            if result.returncode == 0 and '"ok":true' in result.stdout:
                print(f"[TG] ✅ Sent: {dir_ru} track=#{event.track_id}")
                return True
            else:
                err = result.stdout[:300] or result.stderr[:300] or f'curl retcode={result.returncode}'
                print(f"[TG] ❌ Error: {err}")
                return False
        except Exception as e:
            print(f"[TG] ❌ Error: {e}")
            return False

    def send_clip(self, clip_path: str, event: CrossingEvent,
                  is_gray: bool, vid_ts: datetime | None = None,
                  identity: str = "") -> bool:
        """Send video clip via curl. Returns True on success."""
        if not self.token or not self.chat_id:
            return False

        if not identity:
            identity = "Неизвестный (ночной режим)" if is_gray else "Неизвестный"
        mode = "Ночной (ИК)" if is_gray else "Дневной (RGB)"
        ts = vid_ts or datetime.now()
        ts_str = ts.strftime('%Y-%m-%d %H:%M:%S')
        dir_ru = _DIR_RU[event.direction]

        caption = (
            f"📹 Клип: {dir_ru}\n"
            f"👤 {identity}\n"
            f"🕐 {ts_str}\n"
            f"📷 {mode}\n"
            f"🎯 Track #{event.track_id}"
        )

        try:
            result = subprocess.run(
                ['curl', '-s', '-X', 'POST',
                 f'{self.api}/sendVideo',
                 '-F', f'chat_id={self.chat_id}',
                 '-F', f'video=@{clip_path}',
                 '-F', f'caption={caption}',
                 '--connect-timeout', '10',
                 '--max-time', '60'],
                capture_output=True, text=True, timeout=65
            )

            if result.returncode == 0 and '"ok":true' in result.stdout:
                print(f"[TG] ✅ Clip sent: {dir_ru}")
                return True
            else:
                err = result.stdout[:300] or result.stderr[:300] or f'curl retcode={result.returncode}'
                print(f"[TG] ❌ Clip error: {err}")
                return False
        except Exception as e:
            print(f"[TG] ❌ Clip error: {e}")
            return False
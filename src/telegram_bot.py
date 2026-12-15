"""Telegram bot for sending alerts with photos and video clips via httpx."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import httpx
import numpy as np

import src.config as cfg
from src.line_crossing import CrossingEvent, Direction

_DIR_RU = {Direction.ENTRY: "ВХОД", Direction.EXIT: "ВЫХОД"}
_DIR_VIS = {Direction.ENTRY: "ENTRY >>>", Direction.EXIT: "<<< EXIT"}


class TelegramBot:
    def __init__(
        self,
        token: str,
        chat_id: str,
        *,
        transport: Optional[httpx.BaseTransport] = None,
    ):
        self.token = token
        self.chat_id = chat_id
        self.api = f"https://api.telegram.org/bot{token}"
        self._transport = transport

    def _post_multipart(
        self,
        endpoint: str,
        *,
        field_name: str,
        filename: str,
        content: bytes,
        mime_type: str,
        caption: str,
        timeout_sec: float,
    ) -> bool:
        try:
            with httpx.Client(timeout=timeout_sec, transport=self._transport) as client:
                resp = client.post(
                    f"{self.api}/{endpoint}",
                    data={"chat_id": self.chat_id, "caption": caption},
                    files={field_name: (filename, content, mime_type)},
                )
            if resp.status_code == 200 and resp.json().get("ok") is True:
                return True
            print(f"[TG] Error {resp.status_code}: {resp.text[:300]}")
            return False
        except Exception as exc:
            print(f"[TG] Error: {exc}")
            return False

    def send_event(
        self,
        event: CrossingEvent,
        frame: np.ndarray,
        bbox: tuple,
        is_gray: bool,
        vid_ts: datetime | None = None,
        identity: str = "",
    ) -> bool:
        """Send annotated JPEG snapshot + caption to Telegram. Returns True on success."""
        if not self.token or not self.chat_id:
            ts = vid_ts or datetime.now()
            print(
                f"[TG-MOCK] {_DIR_RU[event.direction]} track={event.track_id} @ {ts.strftime('%H:%M:%S')}"
            )
            return False

        x1, y1, x2, y2 = [int(v) for v in bbox]
        annotated = frame.copy()
        color = (200, 200, 200) if is_gray else (0, 255, 0)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
        p1 = tuple(int(v) for v in cfg.DOOR_P1)
        p2 = tuple(int(v) for v in cfg.DOOR_P2)
        cv2.line(annotated, p1, p2, (0, 0, 255), 2)
        if cfg.DOOR_FRAME is not None:
            pts = [
                tuple(int(round(v)) for v in cfg.DOOR_FRAME[key])
                for key in ("p1", "p2", "p4", "p3")
            ]
            for i, j in [(0, 1), (1, 2), (2, 3), (3, 0)]:
                cv2.line(annotated, pts[i], pts[j], (0, 0, 255), 1)
        cv2.putText(
            annotated,
            _DIR_VIS[event.direction],
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            2,
        )

        if not identity:
            identity = "Неизвестный (ночной режим)" if is_gray else "Неизвестный"
        mode = "Ночной (ИК)" if is_gray else "Дневной (RGB)"
        ts = vid_ts or datetime.fromtimestamp(event.timestamp)
        ts_str = ts.strftime("%Y-%m-%d %H:%M:%S")
        dir_ru = _DIR_RU[event.direction]

        caption = (
            f"Зафиксирован {dir_ru}\n"
            f"Личность: {identity}\n"
            f"Время: {ts_str}\n"
            f"Режим: {mode}\n"
            f"Track #{event.track_id}"
        )

        ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return False

        sent = self._post_multipart(
            "sendPhoto",
            field_name="photo",
            filename="snapshot.jpg",
            content=buf.tobytes(),
            mime_type="image/jpeg",
            caption=caption,
            timeout_sec=30.0,
        )
        if sent:
            print(f"[TG] Sent: {dir_ru} track=#{event.track_id}")
        return sent

    def send_clip(
        self,
        clip_path: str,
        event: CrossingEvent,
        is_gray: bool,
        vid_ts: datetime | None = None,
        identity: str = "",
    ) -> bool:
        """Send MP4 video clip to Telegram. Returns True on success."""
        if not self.token or not self.chat_id:
            return False

        clip_file = Path(clip_path)
        if not clip_file.is_file():
            return False

        if not identity:
            identity = "Неизвестный (ночной режим)" if is_gray else "Неизвестный"
        mode = "Ночной (ИК)" if is_gray else "Дневной (RGB)"
        ts = vid_ts or datetime.now()
        ts_str = ts.strftime("%Y-%m-%d %H:%M:%S")
        dir_ru = _DIR_RU[event.direction]

        caption = (
            f"Клип: {dir_ru}\n"
            f"Личность: {identity}\n"
            f"Время: {ts_str}\n"
            f"Режим: {mode}\n"
            f"Track #{event.track_id}"
        )

        sent = self._post_multipart(
            "sendVideo",
            field_name="video",
            filename=clip_file.name,
            content=clip_file.read_bytes(),
            mime_type="video/mp4",
            caption=caption,
            timeout_sec=60.0,
        )
        if sent:
            print(f"[TG] Clip sent: {dir_ru}")
        return sent

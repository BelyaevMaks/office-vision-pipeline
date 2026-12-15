from __future__ import annotations

import httpx
import numpy as np

from src.crossing_geometry import CrossingEvent, Direction
from src.stream_reader import is_stream_url
from src.telegram_bot import TelegramBot


def test_is_stream_url_detects_rtsp_and_http():
    assert is_stream_url("rtsp://192.0.2.10:554/stream1") is True
    assert is_stream_url("https://example.local/feed") is True
    assert is_stream_url("data/sample.mp4") is False


def test_telegram_bot_send_event_uses_httpx_multipart():
    captured: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json={"ok": True})

    bot = TelegramBot("123:TEST", "-1001", transport=httpx.MockTransport(_handler))
    event = CrossingEvent(
        track_id=4,
        direction=Direction.ENTRY,
        timestamp=1700000000.0,
        cx=640.0,
        cy=520.0,
        frame_no=12,
        bbox_area=42000.0,
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    assert bot.send_event(event, frame, (50, 40, 120, 200), is_gray=False, identity="Person A") is True
    assert len(captured) == 1
    assert captured[0].url.path.endswith("/sendPhoto")

"""RTSP / video stream capture and reconnection utilities."""
from __future__ import annotations

import time
from typing import Callable, Optional

import cv2


def is_stream_url(source: str) -> bool:
    """Return True if source looks like a live network stream URL."""
    return source.startswith(("rtsp://", "http://", "https://"))


def open_capture_with_retry(
    source: str,
    *,
    is_rtsp: bool,
    should_stop: Optional[Callable[[], bool]] = None,
    max_attempts: int = 30,
) -> Optional[cv2.VideoCapture]:
    """Open VideoCapture with exponential-capped backoff for network streams."""
    attempts = max_attempts if is_rtsp else 1
    for attempt in range(1, attempts + 1):
        if is_rtsp:
            cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            cap = cv2.VideoCapture(source)

        if cap.isOpened():
            return cap

        cap.release()
        if is_rtsp and attempt < attempts:
            wait = min(60, 5 * attempt)
            print(f"[Stream] Cannot open {source} (attempt {attempt}/{attempts}); retry in {wait}s")
            for _ in range(wait):
                if should_stop and should_stop():
                    return None
                time.sleep(1)

    return None


def read_latest_frame(cap: cv2.VideoCapture, *, is_rtsp: bool):
    """Read frame, draining buffered RTSP frames to minimize latency."""
    if not is_rtsp:
        return cap.read()

    while True:
        if not cap.grab():
            break
        t_peek = time.time()
        if not cap.grab():
            break
        if time.time() - t_peek > 0.005:
            break
    return cap.retrieve()

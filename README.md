# Office Vision Pipeline

Real-time access-control CV pipeline for RTSP streams: **YOLOv11-pose + ByteTrack** person tracking, dual-mode door crossing detection, **CLAHE** night/IR adaptation, **ArcFace + FAISS** (`IndexIDMap2`) face identification, and asynchronous **Telegram** alerts.

---

## Architecture

```mermaid
flowchart LR
  RTSP["RTSP Camera\n(1920x1080 @ 5 FPS)"] --> PREP["Preprocess\n(is_grayscale + CLAHE + ROI)"]
  PREP --> YOLO["YOLOv11-pose + ByteTrack\n(PersonTracker)"]
  YOLO --> CROSS["LineCrossingDetector\n(at_door + trend-EXIT + reassoc)"]
  CROSS -->|ENTRY / EXIT| FACE["ArcFace (insightface)\n+ FAISS IndexIDMap2"]
  FACE --> ALERT["Telegram Alerts\n(photo + H.264 clip) & SQLite Log"]
```

### Engineering Highlights
- **Frozen-Stream Watchdog:** detects stale RTSP frames (when `cap.read()` returns identical frames despite live TCP) via lightweight `32x32` frame signatures and triggers automatic reconnect.
- **Night/IR Adaptation:** detects monochrome/IR frames (`is_grayscale`) and applies LAB-space **CLAHE** (`clipLimit=2.0`, `tileGridSize=8x8`) with night-adjusted recognition thresholds.
- **Dual-Mode Door Crossing + Reassociation:** combines 4-point calibrated door zone (`at_door`), shrinking-area `trend-EXIT` for narrow doorways, and IoU-gated track reassociation across short ID switches.
- **ID-Safe FAISS Storage (`IndexIDMap2`):** binds FAISS vector IDs directly to SQLite `faces.id` primary keys (`add_with_ids` / `remove_ids`), preventing index drift after deletions.

---

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env
```

Run synthetic CPU benchmark (no camera or model weights required):

```bash
python tools/benchmark_pipeline.py --frames 30 --gallery 1000 --queries 200
```

Run tests:

```bash
pip install pytest
pytest -v
```

Run on a video file or RTSP stream:

```bash
python -m src.main path/to/video.mp4 --show --debug
python -m src.main "rtsp://user:pass@192.0.2.10:554/stream1" --tg --fps 5
```

---

## Project Structure

```text
office-vision-pipeline/
├── src/
│   ├── main.py                      # Main pipeline, RTSP watchdog & CLI
│   ├── config.py                    # Configuration & 4-point door geometry
│   ├── crossing_geometry.py         # Crossing direction, event model & bbox IoU helpers
│   ├── detector.py                  # YOLOv11 + ByteTrack wrapper with ROI mapping
│   ├── line_crossing.py             # Door crossing state machine & reassociation
│   ├── preprocess.py                # Grayscale detection, CLAHE & frame annotations
│   ├── stream_reader.py             # RTSP/video capture, backoff retry & frame drain
│   ├── telegram_bot.py              # httpx Telegram photo & clip sender
│   ├── event_logger.py              # SQLite event logging
│   └── recognition/
│       ├── face_db.py               # FAISS IndexIDMap2 + SQLite metadata store
│       ├── recognizer.py            # insightface SCRFD + ArcFace wrapper
│       └── register.py              # Face registration CLI
├── tools/
│   ├── calibrate_door.py            # 4-point interactive door calibration
│   └── benchmark_pipeline.py        # Headless synthetic CPU benchmark
├── tests/                           # Pytest suite (preprocess, crossing, FAISS, Telegram/stream)
└── docs/                            # Detailed architecture & configuration docs
```

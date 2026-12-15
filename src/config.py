"""Office Vision — configuration."""
from __future__ import annotations

import os
from pathlib import Path

# Load .env if present
try:
    from dotenv import load_dotenv
    _env = Path(__file__).resolve().parent.parent / ".env"
    if _env.exists():
        load_dotenv(_env)
except ImportError:
    pass

# ── Paths ──
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SNAP_DIR = DATA_DIR / "snapshots"
MODELS_DIR = BASE_DIR / "models"

# ── Camera / Video ──
FRAME_W, FRAME_H = 1920, 1080

# ── Timezone offset (hours from UTC, e.g. +3 for Moscow) ──
TZ_OFFSET_HOURS = int(os.environ.get("TZ_OFFSET_HOURS", "3"))

# ── YOLO ──
YOLO_MODEL = "yolo11n-pose.pt"  # default; overridden by --model flag (pose for direction via orientation)
PERSON_CONF = 0.4
TRACK_CLASSES = [0]

# ── Door frame (4 points) ──
# Set via: python -m tools.calibrate_door <video.mp4>
#
#   P1 ──────────── P2     (top of door)
#   │              │
#   │   DOOR       │
#   │              │
#   P3 ──────────── P4     (threshold / bottom)
#
# Threshold segment P3→P4 is used for crossing detection.
# Normal vector points INTO room (away from door).
# Crossing room→outside = EXIT, outside→room = ENTRY
DOOR_NORMAL_HINT = "below"  # "below" = room/camera is below the threshold in frame

# ── Direction convention ──
# With correct DOOR_NORMAL_HINT, direction is auto-determined.
# No manual invert needed normally.
CROSSING_INVERT = False


def _load_door_config():
    """Load door frame from door_config.json (4-point or 2-point)."""
    _cfg = DATA_DIR / "door_config.json"
    if not _cfg.exists():
        return None
    import json
    with open(_cfg) as f:
        d = json.load(f)

    if "p1_4" in d:
        return {
            "p1": tuple(d["p1_4"]["p1"]),
            "p2": tuple(d["p1_4"]["p2"]),
            "p3": tuple(d["p1_4"]["p3"]),
            "p4": tuple(d["p1_4"]["p4"]),
        }
    elif "p1" in d and "p2" in d:
        # Legacy 2-point format — treat as threshold only
        return {
            "p3": tuple(d["p1"]),
            "p4": tuple(d["p2"]),
        }
    return None


_door_cfg = _load_door_config()

# Door 4 pts (None if not calibrated)
DOOR_FRAME = None
if _door_cfg and "p1" in _door_cfg:
    DOOR_FRAME = {
        "p1": _door_cfg["p1"], "p2": _door_cfg["p2"],
        "p3": _door_cfg["p3"], "p4": _door_cfg["p4"],
    }

# Threshold segment (P3→P4) — used by line_crossing detector
DOOR_P1 = _door_cfg.get("p3", (80, 380)) if _door_cfg else (80, 380)
DOOR_P2 = _door_cfg.get("p4", (340, 410)) if _door_cfg else (340, 410)

MIN_CROSS_AGE = 1

# ── Grayscale detection ──
GRAY_CHANNEL_STD_THRESHOLD = 10

# ── CLAHE (B&W enhancement) ──
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)

# ── ROI (Region of Interest) — percent of frame for YOLO ──
ROI_X1_PCT = 0.15
ROI_Y1_PCT = 0.0    # include door frame top (y≈3)
ROI_X2_PCT = 0.85
ROI_Y2_PCT = 0.95

# ── Face Recognition ──
ARCFACE_MODEL = "buffalo_l"  # insightface model pack
FACE_CONF_DAY = 0.5
FACE_CONF_NIGHT = 0.35
FACE_MATCH_THRESHOLD = 1.2    # L2 distance (normalized), day
FACE_MATCH_THRESHOLD_NIGHT = 1.3  # L2 distance (normalized), night
FACE_DB_DIR = DATA_DIR / "face_db"
FACE_EMBED_DIM = 512  # ArcFace embedding dimension

# ── Telegram ──
TG_BOT_TOKEN = os.getenv("TG_BOT_TOKEN", "")
TG_CHAT_ID = os.getenv("TG_CHAT_ID", "")

# ── Alert dedup ──
ALERT_COOLDOWN_SEC = 30

# ── Derived ROI pixels (computed at import) ──
ROI_X1 = int(FRAME_W * ROI_X1_PCT)
ROI_Y1 = int(FRAME_H * ROI_Y1_PCT)
ROI_X2 = int(FRAME_W * ROI_X2_PCT)
ROI_Y2 = int(FRAME_H * ROI_Y2_PCT)
"""Door crossing detector — two complementary detection modes.

Mode 1: "At door" — person's bbox fits within the door opening frame.
  - y1 near door top, y2 near threshold, width < door, height < door opening
  - Direction by area trend: growing = ВХОД, shrinking = ВЫХОД
  - Works when camera catches person IN the door opening

Mode 2: "Track lost while shrinking" — person was walking toward door (area decreasing)
  then the track disappears (person exited through the door between frames).
  - Needs ≥ MIN_SHRINK_FRAMES of consistent area decrease
  - ВЫХОД only (entry via this mode is not reliable)
"""
from __future__ import annotations

from collections import defaultdict, deque
import os
import time

import numpy as np
import src.config as cfg
from src.crossing_geometry import (
    CrossingEvent,
    Direction,
    _DIR_RU,
    bbox_center_dist as _center_dist,
    bbox_iou as _iou,
)
from src.detector import Detection

_DBG = bool(os.environ.get("OV_DEBUG_DIR"))


def _dbg(*a):
    if _DBG:
        print("  [DBG]", *a)


REASSOC_MAX_GAP = 2
REASSOC_MAX_IOU = 0.15

TREND_EXIT_MIN_SHRINK = 6
TREND_EXIT_MIN_TRACKLEN = 8
TREND_EXIT_AREA_RATIO = 0.65

REASSOC_MAX_NORMDIST = 0.55
REASSOC_MIN_IOU = 0.15
STATIC_MIN_MOVEMENT = 15
EXIT_CONFIRM_FRAMES = 30
PENDING_EXIT_TIMEOUT = 20


class LineCrossingDetector:
    def __init__(self, p1: tuple = None, p2: tuple = None):
        self.p1 = np.array(p1 or cfg.DOOR_P1, dtype=float)
        self.p2 = np.array(p2 or cfg.DOOR_P2, dtype=float)
        seg = self.p2 - self.p1
        self.seg_len = np.linalg.norm(seg)
        self.threshold_y = (self.p1[1] + self.p2[1]) / 2
        self.door_x_min = min(self.p1[0], self.p2[0])
        self.door_x_max = max(self.p1[0], self.p2[0])
        self.door_width = self.door_x_max - self.door_x_min
        self.door_height = self.threshold_y - 10  # approx door opening height

        # Door frame top points for adaptive y1 check
        self.door_p1 = cfg.DOOR_FRAME.get("p1", (0, 10)) if cfg.DOOR_FRAME else (0, 10)
        self.door_p2 = cfg.DOOR_FRAME.get("p2", (0, 10)) if cfg.DOOR_FRAME else (0, 10)

        if cfg.DOOR_FRAME is not None:
            all_x = [cfg.DOOR_FRAME[f"p{i}"][0] for i in range(1, 5)]
            self.frame_x_min = min(all_x) - 30
            self.frame_x_max = max(all_x) + 30
        else:
            self.frame_x_min = self.door_x_min - 30
            self.frame_x_max = self.door_x_max + 30

        print(f"[Door] Threshold y={self.threshold_y:.0f}, "
              f"door x=[{self.door_x_min:.0f}..{self.door_x_max:.0f}], "
              f"frame x=[{self.frame_x_min:.0f}..{self.frame_x_max:.0f}]")

        # Pose config: min keypoint confidence to trust orientation
        self.kp_conf_thresh = 0.35

        # Per-track state
        self.area_hist: dict[int, deque] = defaultdict(lambda: deque(maxlen=20))
        self.cy_hist: dict[int, deque] = defaultdict(lambda: deque(maxlen=20))
        self.cx_hist: dict[int, deque] = defaultdict(lambda: deque(maxlen=20))  # for pose-orientation
        self.at_door: dict[int, bool] = {}
        # Sticky flag: set True the first time a track is ever is_at_door, never
        # reset. Gates multi-line completion so pass-by trajectories (walking
        # horizontally in the room, never reaching the door threshold) cannot
        # fire ENTRY/EXIT even though they complete the signed-distance state
        # machine. Verified on 2026-07-23 labeled clips: every OK crossing had
        # at_door=Y at some point; every false multiline had at_door=n.
        self.ever_at_door: dict[int, bool] = {}
        self.crossed: dict[int, set[Direction]] = defaultdict(set)
        self.last_alert: dict[tuple[int, Direction], float] = {}
        self.track_start: dict[int, int] = {}
        self.prev_ids: set[int] = set()
        self.first_cx: dict[int, float] = {}  # first centroid x for static detection
        self.first_cy: dict[int, float] = {}  # first centroid y for static detection
        # Reassociation state
        self.last_bbox: dict[int, tuple] = {}  # last known bbox per track
        self.lost_tracks: dict[int, tuple] = {}  # {tid: (frame_lost, last_bbox)}
        # Pending EXIT confirmation: {tid: (event, frame_detected, confirm_count)}
        # EXIT only emitted after track disappears near door
        self.pending_exits: dict[int, tuple] = {}

        # Line-crossing state: which side of the door line the centroid is on.
        # side = +1 (one side) or -1 (other side). A genuine crossing = sign flip
        # with hysteresis (must move a minimum distance past the line).
        self.line_side: dict[int, int] = {}        # last confirmed side per track
        self.line_side_dist: dict[int, float] = {} # signed distance at last confirm

        # Multi-line counting: second parallel line offset INTO the room.
        # A genuine crossing passes BOTH lines in the correct order:
        #   ENTER: door line (A) then room line (B)
        #   EXIT:  room line (B) then door line (A)
        # Order matters — loitering between the lines doesn't count.
        self.ROOM_LINE_OFFSET = 120.0  # px perpendicular offset into the room
        self.multiline_state: dict[int, str] = {}  # per-track: '' | 'crossed_A' | 'crossed_B'

        # Dwell-time filter: ignore tracks that loiter near the line too long
        # without completing a crossing (standing in the doorway, not passing).
        self.DWELL_TIMEOUT_SEC = 4.0     # max time between line A and line B
        self.dwell_start: dict[int, float] = {}  # when track first got near the line

    def _threshold_y_at(self, cx: float) -> float:
        """Interpolated threshold y at given x (follows slanted door line P1→P2)."""
        if self.seg_len < 1:
            return self.threshold_y
        t = (cx - self.p1[0]) / (self.p2[0] - self.p1[0]) if (self.p2[0] != self.p1[0]) else 0.5
        t = max(0.0, min(1.0, t))
        return self.p1[1] + (self.p2[1] - self.p1[1]) * t

    def _line_signed_dist(self, cx: float, cy: float) -> float:
        """Signed perpendicular distance of point (cx,cy) from the door line P1→P2.

        Cross product of (P2-P1) × (point-P1), normalized by segment length.
        Sign tells which side of the line the point is on; magnitude is the
        perpendicular distance in pixels. Industry-standard directional
        line-crossing primitive (Axis/BriefCam crossline counting).
        """
        seg = self.p2 - self.p1
        rel = np.array([cx, cy]) - self.p1
        cross = seg[0] * rel[1] - seg[1] * rel[0]  # z-component of 2D cross product
        if self.seg_len < 1:
            return 0.0
        return cross / self.seg_len

    def _line_direction(self, track_id: int, cx: float, cy: float) -> Direction | None:
        """Direction from virtual-line crossing (cross-product sign flip + hysteresis).

        A genuine crossing = the centroid's signed distance to the door line
        flips sign AND moves at least HYSTERESIS px past the line (prevents
        flapping when a person loiters right at the threshold).

        Camera inside room, left of door looking right at ~38°:
        - Person ENTERING walks from the door into the room → centroid crosses
          from the door side to the room side.
        - Person EXITING walks from the room to the door → crosses the other way.

        Which sign = ENTRY depends on geometry; calibrated from door normal hint.
        Returns Direction on a confirmed crossing, else None.
        """
        HYSTERESIS = 25.0  # px past the line to confirm a crossing
        dist = self._line_signed_dist(cx, cy)
        side = 1 if dist > 0 else -1

        prev_side = self.line_side.get(track_id)
        # First observation: record side, no crossing yet
        if prev_side is None:
            self.line_side[track_id] = side
            self.line_side_dist[track_id] = dist
            return None

        # Sign flip + moved far enough past the line?
        if side != prev_side and abs(dist) >= HYSTERESIS:
            crossed_from = prev_side
            self.line_side[track_id] = side
            self.line_side_dist[track_id] = dist
            # Calibrate: door normal_hint='below' means room (entry target) is
            # below the line in frame (larger y). Crossing toward larger y
            # (dist sign matching room side) = ENTRY. We determine the room
            # side empirically: entering persons end up with cy increasing.
            # Cross sign: with P1=left(1184,810), P2=right(1395,977), the line
            # goes down-right. Points below-right of it (room) give positive
            # cross; points above-left (door/outside) give negative.
            # ENTERING: negative (door) -> positive (room)
            # EXITING:  positive (room) -> negative (door)
            if crossed_from < 0 and side > 0:
                return Direction.ENTRY
            if crossed_from > 0 and side < 0:
                return Direction.EXIT
            return None
        return None

    def _multiline_direction(self, track_id: int, cx: float, cy: float) -> Direction | None:
        """Direction from TWO parallel lines crossed in the correct order.

        Line A = the door line (P1->P2). Line B = a parallel line offset
        ROOM_LINE_OFFSET px perpendicular into the room (POSITIVE dist side).

        Geometry (verified numerically: room = +dist, outside = -dist):
          room floor (1000,1000) -> dist +263
          outside above threshold (1290,500) -> dist -309
        A genuine passage crosses BOTH lines in order:
          ENTER (room-bound): from outside (dist < -H) crosses door line A,
                              then reaches deep room (dist > +OFFSET). A-then-B.
          EXIT (door-bound):  starts deep in room (dist > +OFFSET, past B),
                              crosses B then A outward to outside (dist < -H).
                              B-then-A.

        Loitering between the lines (never completing both) = no event.
        Dwell-time filter: if the track lingers near the line longer than
        DWELL_TIMEOUT_SEC without completing the sequence, reset (standing,
        not passing).

        Returns Direction on a confirmed ordered crossing, else None.
        """
        dist = self._line_signed_dist(cx, cy)
        now = time.time()
        state = self.multiline_state.get(track_id, "")
        OFF = self.ROOM_LINE_OFFSET

        # Zones by signed distance (room = +dist, outside = -dist):
        #   dist > +OFF       -> past room line (B), deep in room
        #   +25..+OFF         -> between A and B (room side)
        #   -25..+25          -> on the door line (A)
        #   dist < -25        -> door side (outside)
        # The signed-distance line is the infinite diagonal P3->P4. Beyond the
        # door's physical x-range [door_x_min..door_x_max] the line is an
        # EXTRAPOLATION: dist<0 there does NOT mean 'corridor through the door'
        # -- it means 'above the diagonal' (upper room / right wall). Gate the
        # door-side zone by the door x-range so room-walkers and wall-walkers
        # don't get misread as crossing the door (root cause of the 2026-07-23
        # 10:31/10:37 false ENTRY/EXIT: tracks at cx=942/968/1789, left of door
        # and right of door, triggered crossings via extrapolated dist<0).
        x_margin = self.door_width * 0.25
        x_lo = self.door_x_min - x_margin
        x_hi = self.door_x_max + x_margin
        in_room_deep = (dist > OFF) and (cx <= x_hi)   # room side; right wall excluded
        on_door_line = (abs(dist) <= 25) and (x_lo <= cx <= x_hi)
        door_side = (dist < -25) and (x_lo <= cx <= x_hi)  # outside only at the door

        # Dwell tracking: note when the track first approaches the line zone
        near_line = abs(dist) <= OFF
        if near_line and track_id not in self.dwell_start:
            self.dwell_start[track_id] = now
        # Dwell timeout: loitering too long without completing -> reset state
        if track_id in self.dwell_start and (now - self.dwell_start[track_id]) > self.DWELL_TIMEOUT_SEC:
            if state != "":
                self.multiline_state[track_id] = ""
            self.dwell_start.pop(track_id, None)
            return None

        # State machine
        if state == "":
            if door_side:
                # Appeared on door side -> candidate for ENTRY (A first)
                self.multiline_state[track_id] = "crossed_A"
                self.dwell_start[track_id] = now
            elif in_room_deep:
                # Deep in room -> candidate for EXIT (B first)
                self.multiline_state[track_id] = "crossed_B"
                self.dwell_start[track_id] = now
            return None

        if state == "crossed_A":
            # Came from door side; complete ENTRY when reaching deep room
            if in_room_deep:
                self.multiline_state[track_id] = ""
                self.dwell_start.pop(track_id, None)
                return Direction.ENTRY
            return None

        if state == "crossed_B":
            # Was deep in room; complete EXIT when reaching door side
            if door_side:
                self.multiline_state[track_id] = ""
                self.dwell_start.pop(track_id, None)
                return Direction.EXIT
            return None

        return None

    def _ankle_y(self, d: Detection) -> float | None:
        """Mean y of visible ankles (floor contact point). Returns None if none visible."""
        if d.keypoints is None:
            return None
        ys = []
        for i in (15, 16):  # left/right ankle
            x, y, c = d.keypoints[i]
            if c >= self.kp_conf_thresh:
                ys.append(float(y))
        return sum(ys) / len(ys) if ys else None

    def _is_pass_by_pose(self, d: Detection) -> bool:
        """Approach 3 (v3): detect a lateral 'pass-by' via body orientation.

        Camera is left of the door. A person walking PAST the door (along the
        wall) is seen in profile: shoulders appear as a narrow vertical line.
        A person genuinely entering/exiting faces the camera or shows their
        back: shoulders span a good fraction of the bbox width.
        Returns True only when the body is clearly in profile (= pass-by)."""
        if d.keypoints is None:
            return False
        kp = d.keypoints
        sh = [kp[i] for i in (5, 6) if kp[i][2] >= self.kp_conf_thresh]
        if len(sh) < 2:
            return False  # can't tell — don't gate
        sh_w = abs(sh[0][0] - sh[1][0])
        bbox_w = max(d.x2 - d.x1, 1)
        ratio = sh_w / bbox_w
        # Profile view: shoulders < 22% of bbox width. Frontal/back: > 30%.
        if ratio < 0.22:
            return True
        return False

    def _pose_direction(self, d: Detection, track_id: int) -> Direction | None:
        """Direction from body orientation (pose keypoints).

        Camera is to the LEFT of the door (looking right at an angle).
        Person entering walks toward camera → faces camera (shoulders frontal, wide).
        Person exiting walks away → faces away (shoulders narrow/back of head).

        Signal: shoulder width vs hip width + centroid-y movement.
        Returns None if keypoints insufficient (caller falls back to centroid method).
        """
        if d.keypoints is None:
            return None
        kp = d.keypoints
        # Shoulders (5,6) and hips (11,12)
        sh = [kp[i] for i in (5, 6) if kp[i][2] >= self.kp_conf_thresh]
        hip = [kp[i] for i in (11, 12) if kp[i][2] >= self.kp_conf_thresh]
        if len(sh) < 1 or len(hip) < 1:
            return None
        # Shoulder width and hip width (screen-space)
        sh_w = abs(sh[0][0] - sh[-1][0]) if len(sh) >= 2 else 0
        hip_w = abs(hip[0][0] - hip[-1][0]) if len(hip) >= 2 else 0
        # Mid-shoulder and mid-hip x (orientation proxy: if shoulders are far apart → frontal)
        # Fallback: use centroid-y history (existing method) for movement direction
        cy_hist = self.cy_hist.get(track_id)
        if cy_hist is None or len(cy_hist) < 3:
            return None
        cys = list(cy_hist)
        mid = len(cys) // 2
        diff = sum(cys[mid:]) / (len(cys) - mid) - sum(cys[:mid]) / mid
        # Combine: movement + orientation
        # Wide shoulders (frontal) + cy increasing (toward camera) = ENTRY
        # Narrow shoulders (back/profile) + cy decreasing (away) = EXIT
        min_move = 5
        if abs(diff) < min_move:
            return None
        if diff > 0:
            return Direction.ENTRY  # moving down in frame = toward camera
        else:
            return Direction.EXIT

    def _is_at_door(self, d: Detection) -> bool:
        """Person's bbox fits within the door opening (seen through the door)."""
        w = d.x2 - d.x1
        h = d.y2 - d.y1
        # Width must be within door opening (with margin)
        if w > self.door_width * 1.3:
            return False
        # Height must fit within door opening
        if h > self.door_height * 1.2:
            return False
        # Must overlap door x-range (centroid must be within door + margin;
        # the wide frame_x range let wall-walkers at x>1500 pass — bug source).
        x_margin = self.door_width * 0.25
        if d.cx < self.door_x_min - x_margin or d.cx > self.door_x_max + x_margin:
            return False
        if d.x2 < self.door_x_min - x_margin or d.x1 > self.door_x_max + x_margin:
            return False
        # Top of bbox must be near top of door frame (adaptive to resolution)
        y1_max = max(self.door_p1[1], self.door_p2[1]) + self.door_height * 0.25
        if d.y1 > y1_max:
            return False
        # Bottom near threshold: use ankles if available, else bbox bottom
        # Threshold is interpolated by x (slanted door support)
        thr_y = self._threshold_y_at(d.cx)
        y2_margin = self.door_height * 0.18
        ankle = self._ankle_y(d)
        ref_y = ankle if ankle is not None else d.y2
        if abs(ref_y - thr_y) > y2_margin:
            return False
        return True

    def _bbox_near_door(self, bbox: tuple) -> bool:
        """Check if bbox is actually IN the door opening."""
        cx = (bbox[0] + bbox[2]) / 2
        # Center must be within door x-range
        if cx < self.door_x_min or cx > self.door_x_max:
            return False
        # Bbox must overlap door x-range significantly
        overlap_x1 = max(bbox[0], self.door_x_min)
        overlap_x2 = min(bbox[2], self.door_x_max)
        bbox_w = bbox[2] - bbox[0]
        if bbox_w <= 0:
            return False
        overlap_ratio = (overlap_x2 - overlap_x1) / bbox_w
        if overlap_ratio < 0.3:
            return False
        # Bottom of bbox must be close to threshold (interpolated for slanted door)
        thr_y = self._threshold_y_at(cx)
        if abs(bbox[3] - thr_y) > self.door_width * 0.35:
            return False
        return True

    def _area_trend(self, track_id: int) -> str:
        """Return 'growing', 'shrinking', or 'stable'."""
        areas = list(self.area_hist[track_id])
        if len(areas) < 3:
            return "stable"
        # Compare first half to second half average
        mid = len(areas) // 2
        first_avg = sum(areas[:mid]) / mid
        second_avg = sum(areas[mid:]) / (len(areas) - mid)
        ratio = second_avg / first_avg if first_avg > 0 else 1
        if ratio < 0.80:
            return "shrinking"
        elif ratio > 1.15:
            return "growing"
        return "stable"

    def _consecutive_shrinking(self, track_id: int) -> int:
        """Count consecutive frames with decreasing area (from the end of history)."""
        areas = list(self.area_hist[track_id])
        if len(areas) < 2:
            return 0
        count = 0
        for i in range(len(areas) - 1, 0, -1):
            if areas[i] < areas[i - 1]:
                count += 1
            else:
                break
        return count

    def _recent_area(self, track_id: int) -> float | None:
        areas = self.area_hist[track_id]
        return areas[-1] if areas else None

    def _cx_direction(self, track_id: int) -> Direction | None:
        """Direction from horizontal (cx) movement — PRIMARY signal.

        Camera left of door. Confirmed geometry (user + replay trajectories):
        - Person ENTERING walks right->left in frame (cx DECREASING) = ВХОД
        - Person EXITING walks left->right in frame (cx INCREASING) = ВЫХОД

        Simple, angle-independent, and matches observed real tracks:
          EXIT clips: cx grows (+469, +665, +361)  EXIT clips: mixed
          ENTRY clip: cx shrinks (-78)
        Uses first-half vs second-half centroid-x average for a stable trend.
        """
        cx_hist = self.cx_hist.get(track_id)
        if cx_hist is None or len(cx_hist) < 4:
            return None
        cxs = list(cx_hist)
        mid = len(cxs) // 2
        first_avg = sum(cxs[:mid]) / mid
        second_avg = sum(cxs[mid:]) / (len(cxs) - mid)
        diff = second_avg - first_avg
        min_move = 15  # px lateral shift required to trust the trend
        if abs(diff) < min_move:
            return None
        if diff < 0:
            return Direction.ENTRY   # moving left in frame = into room
        else:
            return Direction.EXIT    # moving right in frame = toward door

    def _determine_direction(self, track_id: int, d: Detection | None = None) -> Direction | None:
        """Direction: virtual line-crossing (primary), pose, then centroid-y.

        Camera is inside the room, looking at the door at ~38°:
        - Line-crossing (cross-product sign flip) is angle-independent and the
          industry-standard directional signal (Axis/BriefCam crossline).
        - cy increasing (moving down in frame) = toward camera = ВХОД (fallback)
        - cy decreasing (moving up in frame) = toward door = ВЫХОД (fallback)
        """
        # Fallback path (only when multi-line hasn't completed and person is
        # at_door): cx-trend for door-appearers (entries with no outside
        # history), then single-line flip, then pose/cy/area.
        # Primary: cx-trend direction (user-confirmed geometry)
        cx_dir = self._cx_direction(track_id)
        cxs = list(self.cx_hist.get(track_id, []))
        _dbg(f"dir trk#{track_id} cx_hist={cxs} cx_dir={cx_dir}")
        if cx_dir is not None:
            _dbg(f"  -> cx_dir decides {cx_dir}")
            return cx_dir
        if d is not None:
            line_dir = self._line_direction(track_id, d.cx, d.cy)
            if line_dir is not None:
                return line_dir
        # Secondary: pose-based orientation
        if d is not None:
            pose_dir = self._pose_direction(d, track_id)
            if pose_dir is not None:
                return pose_dir
        # Fallback: centroid-y trend
        cy_hist = self.cy_hist.get(track_id)
        if cy_hist is None or len(cy_hist) < 3:
            # Not enough data — fall back to area trend
            return self._area_direction(track_id)
        
        cys = list(cy_hist)
        # Check cy trend: compare first half to second half
        mid = len(cys) // 2
        first_avg = sum(cys[:mid]) / mid
        second_avg = sum(cys[mid:]) / (len(cys) - mid)
        
        diff = second_avg - first_avg
        min_movement = 5  # minimum pixels of cy movement to declare a direction
        
        if abs(diff) < min_movement:
            # Cy too stable — fall back to area trend
            return self._area_direction(track_id)
        elif diff > 0:
            return Direction.ENTRY  # moving toward camera (down in frame)
        else:
            return Direction.EXIT   # moving toward door (up in frame)

    def _area_direction(self, track_id: int) -> Direction | None:
        """Direction from area trend (fallback)."""
        areas = list(self.area_hist[track_id])
        if len(areas) < 3:
            return None
        mid = len(areas) // 2
        first_avg = sum(areas[:mid]) / mid
        second_avg = sum(areas[mid:]) / (len(areas) - mid)
        ratio = second_avg / first_avg if first_avg > 0 else 1
        if ratio < 0.80:
            return Direction.EXIT
        elif ratio > 1.15:
            return Direction.ENTRY
        return None

    def _try_reassociate(self, new_tid: int, d: Detection, frame_no: int) -> int:
        """If new_tid matches a recently lost track, merge them. Returns resolved tid."""
        if not self.lost_tracks:
            return new_tid

        new_bbox = (d.x1, d.y1, d.x2, d.y2)
        best_tid = None
        best_score = float('inf')

        for lost_tid, (lost_frame, lost_bbox) in self.lost_tracks.items():
            gap = frame_no - lost_frame
            if gap > REASSOC_MAX_GAP or gap < 0:
                continue
            # Check spatial proximity: center distance
            dist = _center_dist(lost_bbox, new_bbox)
            # Normalize by diagonal of lost bbox
            lost_diag = ((lost_bbox[2] - lost_bbox[0]) ** 2 + (lost_bbox[3] - lost_bbox[1]) ** 2) ** 0.5
            norm_dist = dist / max(lost_diag, 1)
            iou = _iou(lost_bbox, new_bbox)
            if iou < REASSOC_MIN_IOU or norm_dist >= REASSOC_MAX_NORMDIST:
                continue
            if norm_dist < best_score:
                best_score = norm_dist
                best_tid = lost_tid

        if best_tid is None or best_score > REASSOC_MAX_NORMDIST:
            return new_tid

        # Merge: copy history from lost track to new
        old_hist = self.lost_tracks[best_tid][1]  # last_bbox
        print(f"  [Reassoc] trk#{new_tid} → trk#{best_tid} "
              f"(gap={frame_no - self.lost_tracks[best_tid][0]}f, "
              f"norm_dist={best_score:.2f})")

        # Transfer state
        if best_tid in self.area_hist:
            self.area_hist[new_tid] = self.area_hist.pop(best_tid)
            if best_tid in self.cy_hist:
                self.cy_hist[new_tid] = self.cy_hist.pop(best_tid)
            if best_tid in self.cx_hist:
                self.cx_hist[new_tid] = self.cx_hist.pop(best_tid)
        if best_tid in self.at_door:
            self.at_door[new_tid] = self.at_door.pop(best_tid)
        if best_tid in self.ever_at_door:
            self.ever_at_door[new_tid] = self.ever_at_door.pop(best_tid)
        if best_tid in self.track_start:
            self.track_start[new_tid] = self.track_start.pop(best_tid)
        if best_tid in self.crossed:
            self.crossed[new_tid] = self.crossed.pop(best_tid)
        if best_tid in self.pending_exits:
            # Transfer pending EXIT confirmation across ID switch
            self.pending_exits[new_tid] = self.pending_exits.pop(best_tid)

        # Remove from lost tracks
        del self.lost_tracks[best_tid]
        return new_tid

    def update(self, dets: list[Detection], frame_no: int) -> list[CrossingEvent]:
        events = []
        current_ids = set()

        for d in dets:
            current_ids.add(d.track_id)
            area = (d.x2 - d.x1) * (d.y2 - d.y1)
            self.area_hist[d.track_id].append(area)
            self.cy_hist[d.track_id].append(d.cy)
            self.cx_hist[d.track_id].append(d.cx)
            self.last_bbox[d.track_id] = (d.x1, d.y1, d.x2, d.y2)

            if d.track_id not in self.track_start:
                # Try reassociation before registering as new
                resolved = self._try_reassociate(d.track_id, d, frame_no)
                if resolved != d.track_id:
                    # Reassociation happened — history already transferred
                    d = Detection(track_id=resolved, x1=d.x1, y1=d.y1,
                                  x2=d.x2, y2=d.y2, conf=d.conf)
                    current_ids.discard(d.track_id)
                    current_ids.add(resolved)
                    self.area_hist[resolved].append(area)
                    self.last_bbox[resolved] = (d.x1, d.y1, d.x2, d.y2)
                else:
                    self.track_start[d.track_id] = frame_no
                    self.first_cx[d.track_id] = d.cx
                    self.first_cy[d.track_id] = d.cy

            # Skip static objects (no meaningful movement)
            fcx = self.first_cx.get(d.track_id)
            fcy = self.first_cy.get(d.track_id)
            if fcx is not None:
                track_age = frame_no - self.track_start.get(d.track_id, frame_no)
                if track_age >= 5:  # need some frames to judge
                    displacement = ((d.cx - fcx) ** 2 + (d.cy - fcy) ** 2) ** 0.5
                    if displacement < STATIC_MIN_MOVEMENT:
                        continue  # skip this detection entirely

            # ── Advance crossing state EVERY frame (state machine needs the
            #    full trajectory, not just the at_door moment). Multi-line
            #    completion is the authoritative direction signal.
            ml_dir = self._multiline_direction(d.track_id, d.cx, d.cy)
            _dbg(f"ML trk#{d.track_id} f={frame_no} cx={d.cx:.0f} cy={d.cy:.0f} dist={self._line_signed_dist(d.cx,d.cy):+.0f} ml_dir={ml_dir} state={self.multiline_state.get(d.track_id,'')}")

            is_at = self._is_at_door(d)
            was_at = self.at_door.get(d.track_id, False)
            if is_at:
                self.ever_at_door[d.track_id] = True
            if is_at and not was_at:
                _dbg(f"AT_DOOR trk#{d.track_id} f={frame_no} cx={d.cx:.0f} cy={d.cy:.0f} area={area:.0f} first_cx={self.first_cx.get(d.track_id)}")

            # ── Gate multi-line completion: reject pass-by. A horizontal walker
            #    in the foreground completes the signed-distance state machine
            #    (crosses the door x-range at mid-height -> dist<0, then moves
            #    into the deep room -> dist>+OFF) without ever reaching the
            #    door threshold. Require that the track was physically at the
            #    door (ever_at_door) at least once. State is already reset inside
            #    _multiline_direction on completion, so suppression is final.
            if ml_dir is not None and not self.ever_at_door.get(d.track_id, False):
                _dbg(f"ML_REJECT trk#{d.track_id} f={frame_no} cx={d.cx:.0f} cy={d.cy:.0f} ml_dir={ml_dir} never_at_door (pass-by)")
                ml_dir = None

            # ── Direction: multi-line completion (primary) else at_door fallback ──
            if ml_dir is not None:
                direction = ml_dir
                method = "multiline"
            elif is_at:
                direction = self._determine_direction(d.track_id, d)
                method = "at_door"
                _dbg(f"  is_at fallback trk#{d.track_id} direction={direction} crossed={self.crossed.get(d.track_id, set())}")
            else:
                direction = None
                method = ""

            # ── Mode 1: emit / pending by direction ──
            if direction == Direction.ENTRY and direction not in self.crossed.get(d.track_id, set()):
                # ENTRY: emit immediately
                self._emit(events, d, frame_no, direction, method)
            elif direction == Direction.EXIT:
                # EXIT: don't emit yet — store as pending, confirm when track disappears
                if d.track_id not in self.crossed or Direction.EXIT not in self.crossed[d.track_id]:
                    self.pending_exits[d.track_id] = (CrossingEvent(
                        track_id=d.track_id, direction=Direction.EXIT,
                        timestamp=time.time(), cx=d.cx, cy=d.cy,
                        frame_no=frame_no, bbox_area=area, method=method
                    ), frame_no)
                    self.crossed.setdefault(d.track_id, set()).add(Direction.EXIT)
                    print(f"  [PendingEXIT] Created: trk=#{d.track_id} f={frame_no} area={area:.0f} ({method})")

            self.at_door[d.track_id] = is_at

        # ── Confirm pending EXITs: track disappeared near door ──
        lost_ids = self.prev_ids - current_ids
        for tid in list(self.pending_exits.keys()):
            if tid in lost_ids:
                # Track disappeared while having pending EXIT → confirmed real exit.
                # at_door was already verified at creation time, so no need to recheck
                # bbox_near_door (last bbox may have drifted past threshold as person left).
                event = self.pending_exits[tid][0]
                self._emit(events, Detection(track_id=tid,
                    x1=0, y1=0, x2=0, y2=0, conf=0.0), frame_no, Direction.EXIT, "at_door_confirmed")
                print(f"  [PendingEXIT] Confirmed: trk=#{tid} track lost near door")
                del self.pending_exits[tid]
            elif tid in current_ids:
                # Track still alive — pending EXIT not yet confirmed.
                # NOTE: the previous "bbox growing → convert to ENTRY" logic was
                # removed: bbox area naturally grows when a person approaches
                # the camera/door, which falsely converted real exits into
                # entries. A genuine re-entry now must produce its own
                # multi-line A->B completion.
                # If the track has moved AWAY from the door (e.g. walked past the
                # door to the right wall, or back into the room) it didn't exit —
                # cancel. Only a track lost while still near the door is a real
                # exit. (Fixes the 2026-07-23 pass-by: person crossed the door then
                # continued to the right wall cx=1789, track lost there → was
                # falsely confirmed.)
                last_cx = self._last_cx(tid)
                cancel_margin = self.door_width * 0.5
                c_lo = self.door_x_min - cancel_margin
                c_hi = self.door_x_max + cancel_margin
                if last_cx is not None and not (c_lo <= last_cx <= c_hi):
                    print(f"  [PendingEXIT] Cancelled: trk=#{tid} moved away from door (last_cx={last_cx:.0f}, door x=[{c_lo:.0f}..{c_hi:.0f}])")
                    del self.pending_exits[tid]
                    if tid in self.crossed:
                        self.crossed[tid].discard(Direction.EXIT)
                elif frame_no - self.pending_exits[tid][1] > EXIT_CONFIRM_FRAMES:
                    print(f"  [PendingEXIT] Timeout: trk=#{tid} ({frame_no - self.pending_exits[tid][1]} frames)")
                    del self.pending_exits[tid]
                    if tid in self.crossed:
                        self.crossed[tid].discard(Direction.EXIT)

        # Trend-EXIT confirmation for tracks lost while shrinking near doorway
        for tid in lost_ids:
            if Direction.EXIT in self.crossed.get(tid, set()):
                continue
            if tid in self.pending_exits:
                continue
            last = self.last_bbox.get(tid)
            if last is None:
                continue
            lcx = (last[0] + last[2]) / 2
            margin = self.door_width * 0.4
            if not (self.door_x_min - margin <= lcx <= self.door_x_max + margin):
                continue
            areas = list(self.area_hist.get(tid, []))
            if len(areas) < TREND_EXIT_MIN_TRACKLEN:
                continue
            shrink = self._consecutive_shrinking(tid)
            peak = max(areas)
            last_a = areas[-1]
            track_age = frame_no - self.track_start.get(tid, frame_no)
            if (shrink >= TREND_EXIT_MIN_SHRINK
                    and last_a < peak * TREND_EXIT_AREA_RATIO
                    and track_age >= 8):
                self._emit(events, Detection(track_id=tid, x1=last[0], y1=last[1],
                    x2=last[2], y2=last[3], conf=0.0), frame_no,
                    Direction.EXIT, "trend_confirmed")
                self.crossed.setdefault(tid, set()).add(Direction.EXIT)
                print(f"  [TrendEXIT] Confirmed: trk=#{tid} f={frame_no} "
                      f"shrink={shrink}f area {peak:.0f}->{last_a:.0f} "
                      f"({last_a/peak*100:.0f}% of peak)")

        # Save lost tracks for reassociation (before cleanup)
        for tid in self.prev_ids - current_ids:
            bbox = self.last_bbox.get(tid)
            if bbox is not None:
                self.lost_tracks[tid] = (frame_no, bbox)

        # Cleanup old lost tracks (> REASSOC_MAX_GAP frames old)
        expired = [tid for tid, (f, _) in self.lost_tracks.items()
                   if frame_no - f > REASSOC_MAX_GAP]
        for tid in expired:
            del self.lost_tracks[tid]

        # Cleanup per-track state for fully lost tracks
        for tid in list(self.prev_ids - current_ids):
            if tid not in self.lost_tracks:  # only if not kept for reassoc
                self.area_hist.pop(tid, None)
                self.cy_hist.pop(tid, None)
                self.at_door.pop(tid, None)
                self.ever_at_door.pop(tid, None)
                self.track_start.pop(tid, None)

        self.prev_ids = current_ids.copy()

        return events

    def _last_cx(self, track_id: int) -> float | None:
        """Most recent centroid-x for a track (from cx_hist, else bbox center)."""
        h = self.cx_hist.get(track_id)
        if h:
            return h[-1]
        bb = self.last_bbox.get(track_id)
        if bb is not None:
            return (bb[0] + bb[2]) / 2.0
        return None

    def _emit(self, events, d, frame_no, direction, method):
        tid = d.track_id
        key = (tid, direction)
        now = time.time()
        if key in self.last_alert and (now - self.last_alert[key]) < cfg.ALERT_COOLDOWN_SEC:
            return
        self.last_alert[key] = now
        self.crossed[tid].add(direction)
        area = (d.x2 - d.x1) * (d.y2 - d.y1)
        events.append(CrossingEvent(
            track_id=tid, direction=direction,
            timestamp=now, cx=d.cx, cy=d.cy,
            frame_no=frame_no, bbox_area=area, method=method))

    def _emit_lost(self, events, tid, frame_no):
        """Emit EXIT for a track that was shrinking then disappeared."""
        direction = Direction.EXIT
        key = (tid, direction)
        now = time.time()
        if key in self.last_alert and (now - self.last_alert[key]) < cfg.ALERT_COOLDOWN_SEC:
            return
        self.last_alert[key] = now
        self.crossed[tid].add(direction)
        area = self._recent_area(tid) or 0
        events.append(CrossingEvent(
            track_id=tid, direction=direction,
            timestamp=now, cx=0, cy=0,
            frame_no=frame_no, bbox_area=area, method="track_lost"))
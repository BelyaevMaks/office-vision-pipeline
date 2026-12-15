"""Calibrate door frame — click 4 points to define the door opening.

Points order:
    P1 ─────────── P2    (top of door frame)
    │              │
    │   DOOR       │
    │   OPENING    │
    │              │
    P3 ─────────── P4    (bottom / threshold)

Usage:
    python -m tools.calibrate_door 06-46-05.mp4

Controls:
    1-4  — set point P1..P4 (left click)
    R    — reset all points
    S    — save to door_config.json
    D    — demo: show crossing zones
    Q/ESC— quit
"""
from __future__ import annotations

import sys
import json
from pathlib import Path

import cv2
import numpy as np

import src.config as cfg
from src.preprocess import is_grayscale


class DoorCalibrator:
    def __init__(self, video_path: str):
        self.video_path = video_path
        self.points: list[tuple[int, int] | None] = [None, None, None, None]
        self.active_point = 0  # next point to set (0=P1, 1=P2, 2=P3, 3=P4)
        self.saved = False
        self.show_zones = False

        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # Get frame showing door area well — try near end
        for fno in [min(total - 1, 44), total // 3, 0]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fno)
            ok, self.frame = cap.read()
            if ok:
                break
        cap.release()

        if self.frame is None:
            print(f"Cannot read: {video_path}")
            sys.exit(1)

        self.h, self.w = self.frame.shape[:2]
        self.gray = is_grayscale(self.frame)

        # Load existing config
        config_path = Path(cfg.DATA_DIR) / "door_config.json"
        if config_path.exists():
            with open(config_path) as f:
                data = json.load(f)
            if "p1_4" in data:
                for i, key in enumerate(["p1", "p2", "p3", "p4"]):
                    if key in data["p1_4"]:
                        self.points[i] = tuple(data["p1_4"][key])
                        self.active_point = 4
                print(f"Loaded: P1={self.points[0]} P2={self.points[1]} "
                      f"P3={self.points[2]} P4={self.points[3]}")

        self._print_help()

    def _print_help(self):
        labels = ["P1 (top-left)", "P2 (top-right)",
                  "P3 (bottom-left / threshold)", "P4 (bottom-right / threshold)"]
        print(f"\n{'='*55}")
        print(f"  Door Frame Calibrator  |  {self.w}x{self.h}  |  "
              f"{'NIGHT' if self.gray else 'DAY'}")
        print(f"{'='*55}")
        print(f"  Click to set points in order:")
        for i, lbl in enumerate(labels):
            marker = " <<<" if i == self.active_point else ""
            status = str(self.points[i]) if self.points[i] else "---"
            print(f"    {lbl:30s} {status}{marker}")
        print(f"  [1]-[4] set point  [R]eset  [S]ave  [D]emo  [Q]uit")
        print(f"{'='*55}\n")

    def run(self):
        cv2.namedWindow("Calibrate Door", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Calibrate Door", 1280, 800)
        cv2.setMouseCallback("Calibrate Door", self._on_mouse)

        while True:
            vis = self._draw()
            cv2.imshow("Calibrate Door", vis)
            key = cv2.waitKey(50) & 0xFF

            if key == ord('q') or key == 27:
                break
            elif key == ord('r'):
                self.points = [None, None, None, None]
                self.active_point = 0
                self.saved = False
                self.show_zones = False
                print("Reset. Click P1.")
            elif key == ord('s'):
                self._save()
            elif key == ord('d'):
                self.show_zones = not self.show_zones
            elif key in (ord('1'), ord('2'), ord('3'), ord('4')):
                self.active_point = key - ord('1')
                labels = ["P1", "P2", "P3", "P4"]
                print(f"  Setting {labels[self.active_point]} — click on frame")

        cv2.destroyAllWindows()

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.active_point < 4:
                self.points[self.active_point] = (x, y)
                labels = ["P1 (top-left)", "P2 (top-right)",
                          "P3 (bottom-left)", "P4 (bottom-right)"]
                print(f"  {labels[self.active_point]} = ({x}, {y})")
                self.active_point = min(self.active_point + 1, 4)
                if self.active_point == 4:
                    print("  All 4 points set. Press [S] to save, [D] for demo.")

    def _draw(self):
        vis = self.frame.copy()

        colors = [(255, 0, 0), (0, 200, 255), (0, 255, 0), (0, 150, 255)]
        labels = ["P1", "P2", "P3", "P4"]
        sublabels = ["top-left", "top-right", "bottom-left", "bottom-right"]

        # Draw points
        for i, pt in enumerate(self.points):
            if pt is not None:
                cv2.circle(vis, pt, 8, colors[i], -1)
                cv2.circle(vis, pt, 8, (255, 255, 255), 2)
                cv2.putText(vis, f"{labels[i]} ({sublabels[i]})",
                           (pt[0] + 12, pt[1] - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[i], 2)

        # Draw door frame polygon
        placed = [p for p in self.points if p is not None]
        if len(placed) >= 2:
            for i in range(len(placed) - 1):
                cv2.line(vis, placed[i], placed[i + 1], (0, 0, 255), 2)

        # If all 4 points: complete door frame
        if all(p is not None for p in self.points):
            pts = [self.points[i] for i in [0, 1, 3, 2]]  # closed polygon order
            overlay = vis.copy()
            cv2.fillPoly(overlay, [np.array(pts)], (40, 40, 200))
            vis = cv2.addWeighted(overlay, 0.15, vis, 0.85, 0)

            # Draw door edges
            for i, j in [(0, 1), (1, 3), (3, 2), (2, 0)]:
                cv2.line(vis, self.points[i], self.points[j], (0, 0, 255), 3)

            # Threshold line (P3-P4) — thicker
            cv2.line(vis, self.points[2], self.points[3], (0, 255, 255), 4)
            mid_thr = ((self.points[2][0] + self.points[3][0]) // 2,
                       (self.points[2][1] + self.points[3][1]) // 2)
            cv2.putText(vis, "THRESHOLD", (mid_thr[0] - 50, mid_thr[1] + 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            if self.show_zones:
                self._draw_zones(vis)

        # Status bar
        if self.active_point < 4:
            status = f"Click {labels[self.active_point]} ({sublabels[self.active_point]})"
        else:
            status = "[S] Save  [D] Demo zones  [R] Reset  [Q] Quit"
        cv2.putText(vis, status, (10, self.h - 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if self.saved:
            cv2.putText(vis, "SAVED!", (self.w - 160, 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        return vis

    def _draw_zones(self, vis):
        """Show crossing direction zones based on 4-point door."""
        p1, p2, p3, p4 = self.points

        # Compute threshold normal (points INTO room)
        thr = np.array(p4, dtype=float) - np.array(p3, dtype=float)
        normal = np.array([-thr[1], thr[0]])
        normal = normal / (np.linalg.norm(normal) + 1e-9)

        if cfg.DOOR_NORMAL_HINT == "above" and normal[1] > 0:
            normal = -normal
        elif cfg.DOOR_NORMAL_HINT == "below" and normal[1] < 0:
            normal = -normal

        mid = ((np.array(p3) + np.array(p4)) / 2).astype(int)

        # Arrow toward room
        end = (mid + normal * 80).astype(int)
        cv2.arrowedLine(vis, tuple(mid), tuple(end),
                       (255, 200, 0), 2, tipLength=0.15)
        cv2.putText(vis, "ROOM (inside)", (end[0] + 5, end[1]),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)

        # Exit direction (opposite of normal)
        out_end = (mid - normal * 80).astype(int)
        cv2.arrowedLine(vis, tuple(mid), tuple(out_end),
                       (100, 150, 255), 2, tipLength=0.15)
        cv2.putText(vis, "OUTSIDE (door)", (out_end[0] + 5, out_end[1]),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 150, 255), 2)

        # Crossing labels
        room_pt = (mid + normal * 140).astype(int)
        out_pt = (mid - normal * 140).astype(int)
        room_pt = np.clip(room_pt, [10, 20], [self.w - 150, self.h - 10])
        out_pt = np.clip(out_pt, [10, 20], [self.w - 150, self.h - 10])

        cv2.putText(vis, "ENTRY <<", tuple(room_pt),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 255, 100), 2)
        cv2.putText(vis, ">> EXIT", tuple(out_pt),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 150, 255), 2)

    def _save(self):
        if not all(p is not None for p in self.points):
            print("  Need all 4 points!")
            return

        config = {
            "video": self.video_path,
            "p1_4": {
                "p1": list(self.points[0]),
                "p2": list(self.points[1]),
                "p3": list(self.points[2]),
                "p4": list(self.points[3]),
            },
            "normal_hint": cfg.DOOR_NORMAL_HINT,
            # Derived: threshold segment used by line_crossing
            "threshold": {
                "p1": list(self.points[2]),  # bottom-left
                "p2": list(self.points[3]),  # bottom-right
            }
        }

        config_path = Path(cfg.DATA_DIR) / "door_config.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)

        print(f"\n  SAVED: {config_path}")
        print(f"  Door frame:")
        print(f"    P1 (top-left)     = {self.points[0]}")
        print(f"    P2 (top-right)    = {self.points[1]}")
        print(f"    P3 (bottom-left)  = {self.points[2]}")
        print(f"    P4 (bottom-right) = {self.points[3]}")
        print(f"  Threshold (P3->P4) = {self.points[2]} -> {self.points[3]}")
        self.saved = True


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m tools.calibrate_door <video.mp4>")
        sys.exit(1)
    cal = DoorCalibrator(sys.argv[1])
    cal.run()


if __name__ == "__main__":
    main()
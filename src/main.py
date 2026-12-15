"""Main pipeline: video/stream → YOLO+ByteTrack → door crossing → face recognition → Telegram."""
from __future__ import annotations

import os
os.environ['OPENCV_FFMPEG_LOGLEVEL'] = '0'  # suppress h264 decode errors

import signal
import time
import argparse
from collections import deque
from pathlib import Path
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np

import src.config as cfg
from src.detector import PersonTracker
from src.line_crossing import LineCrossingDetector, CrossingEvent, _DIR_RU
from src.preprocess import is_grayscale, apply_clahe, annotate_bboxes, annotate_door
from src.telegram_bot import TelegramBot
from src.event_logger import EventLogger
from src.recognition.unknown_collector import UnknownCollector

# ── Constants ──
JPEG_QUALITY = 85  # good quality, ~200 KB/frame at 1920×1080
CLIP_DIR = "clips"  # Telegram 5s clips (separate from snapshots)

# Graceful shutdown
_shutdown = False


def _signal_handler(sig, frame):
    global _shutdown
    print(f"\n[SIGNAL] Shutting down...")
    _shutdown = True


signal.signal(signal.SIGINT, _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)


def _is_stream(source: str) -> bool:
    return source.startswith("rtsp://") or source.startswith("http://") or source.startswith("https://")


def _try_recognize(frame, person_bbox, is_gray) -> tuple[str, dict | None]:
    try:
        from src.recognition.recognizer import FaceRecognizer
        if not hasattr(_try_recognize, 'recognizer'):
            _try_recognize.recognizer = FaceRecognizer()
        name, dist, face = _try_recognize.recognizer.recognize(
            frame, person_bbox, is_night=is_gray)
        return name, face
    except Exception as e:
        print(f"  [Face] Recognition failed: {e}")
        return "Неизвестный", None


def process_video(source: str, save_snapshots: bool = True,
                  show_vis: bool = False, save_video: bool = False,
                  debug: bool = False, recognize: bool = True,
                  model_name: str | None = None,
                  bot: TelegramBot | None = None,
                  max_frames: int = 0,
                  target_fps: float = 5.0,
                  save_raw: bool = False,
                  clip_before_sec: float = 2.0,
                  clip_after_sec: float = 3.0,
                  review_dir: str | None = None,
                  review_before_sec: float = 60.0,
                  review_after_sec: float = 60.0,
                  events_db: str | None = None,
                  out_dir: str | None = None) -> list[CrossingEvent]:
    global _shutdown
    _shutdown = False

    is_rtsp = _is_stream(source)

    # Open with FFMPEG explicitly for RTSP — more reliable buffer control.
    # Retry with backoff on initial open failure (camera/network blip) so the
    # service survives transient RTSP outages instead of hitting systemd
    # start-limit-hit and dying forever.
    cap = None
    max_attempts = 30 if is_rtsp else 1
    for attempt in range(1, max_attempts + 1):
        if is_rtsp:
            cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            cap = cv2.VideoCapture(source)
        if cap.isOpened():
            break
        cap.release()
        if is_rtsp:
            wait = min(60, 5 * attempt)
            print(f"Cannot open: {source} (attempt {attempt}/{max_attempts}); retry in {wait}s")
            for _ in range(wait):
                if _shutdown:
                    return []
                time.sleep(1)
    if not cap or not cap.isOpened():
        print(f"Cannot open: {source} after {max_attempts} attempts; giving up")
        return []

    # FPS
    if is_rtsp:
        fps = target_fps
    else:
        fps = cap.get(cv2.CAP_PROP_FPS) or 2.0

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_rtsp else 0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Name / timestamp (apply timezone offset for display)
    tz_offset = timedelta(hours=cfg.TZ_OFFSET_HOURS)
    if is_rtsp:
        now = datetime.now(timezone.utc) + tz_offset
        vname = f"stream_{now.strftime('%Y%m%d_%H%M%S')}"
        base_time = now
    else:
        vname = Path(source).stem
        try:
            h, m, s = int(vname[:2]), int(vname[3:5]), int(vname[6:8])
            base_time = datetime.now().replace(hour=h, minute=m, second=s, microsecond=0)
        except (ValueError, IndexError):
            base_time = datetime.now()

    tracker = PersonTracker(use_roi=False, model_name=model_name)
    crossing = LineCrossingDetector()
    event_log = EventLogger(events_db) if events_db else EventLogger()
    unknown_collector = UnknownCollector() if recognize else None

    print(f"\n{'=' * 60}")
    if is_rtsp:
        print(f"Stream:  {source}")
        print(f"FPS:     {fps:.1f} (target)")
    else:
        print(f"Video:   {source}")
        print(f"FPS:     {fps:.2f}, frames: {total}, duration: {total / fps:.1f}s")
    print(f"Res:     {frame_w}x{frame_h}")
    print(f"Time:    {base_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Door:    ({cfg.DOOR_P1[0]},{cfg.DOOR_P1[1]}) → ({cfg.DOOR_P2[0]},{cfg.DOOR_P2[1]})")
    print(f"{'=' * 60}")

    # Dirs
    snap_dir = Path(out_dir) if out_dir else Path(cfg.SNAP_DIR)
    snap_dir.mkdir(parents=True, exist_ok=True)
    clip_dir = Path(cfg.DATA_DIR) / CLIP_DIR
    clip_dir.mkdir(parents=True, exist_ok=True)
    rec_dir = Path(cfg.DATA_DIR) / "recordings"
    rec_dir.mkdir(parents=True, exist_ok=True)
    rev_dir = Path(review_dir) if review_dir else None
    if rev_dir:
        rev_dir.mkdir(parents=True, exist_ok=True)

    # ── Ring buffer: stores JPEG-compressed frames ──
    # Buffer size = max(telegram before, review before) frames
    tg_before_frames = int(fps * clip_before_sec) + 2
    rv_before_frames = int(fps * review_before_sec) + 2 if review_dir else 0
    buffer_maxlen = max(tg_before_frames, rv_before_frames)
    # Hard cap: never exceed 1 GB worth of JPEGs (~5000 frames at 200 KB)
    buffer_maxlen = min(buffer_maxlen, 5000)
    clip_buffer: deque[tuple[int, bytes]] = deque(maxlen=buffer_maxlen)
    print(f"  💾 Clip buffer: {buffer_maxlen} frames (~{buffer_maxlen * 0.2:.0f} MB max)")

    # Pending clips: {key: {event_fno, after_needed, frames: [jpeg_bytes...], ...}}
    pending_clips: dict[str, dict] = {}
    pending_review: dict[str, dict] = {}

    # Continuous writers
    raw_writer = None
    ann_writer = None
    raw_path = None
    ann_path = None

    if save_raw:
        raw_path = str(rec_dir / f"{vname}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        raw_writer = cv2.VideoWriter(raw_path, fourcc, fps, (frame_w, frame_h))
        print(f"  🎥 Raw recording: {raw_path}")

    if save_video:
        ann_path = str(snap_dir / f"{vname}_annotated.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        ann_writer = cv2.VideoWriter(ann_path, fourcc, fps, (frame_w, frame_h))
        print(f"  🎬 Annotated video: {ann_path}")

    # Window
    if show_vis:
        cv2.namedWindow("Office Vision", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Office Vision", 960, 540)

    events: list[CrossingEvent] = []
    last_bbox: dict[int, tuple] = {}
    last_bbox_prev: dict[int, tuple] = {}
    prev_frame = None

    t_start = time.time()
    fno = 0
    frame_interval = 1.0 / fps
    last_read_time = time.time()
    try:
        while not _shutdown:
            # ── Read frame ──
            if is_rtsp:
                drained = 0
                while True:
                    ok_test = cap.grab()
                    if not ok_test:
                        break
                    drained += 1
                    t_peek = time.time()
                    ok_peek = cap.grab()
                    if not ok_peek:
                        break
                    if time.time() - t_peek > 0.005:
                        break
                ok, frame = cap.retrieve()
            else:
                ok, frame = cap.read()

            if not ok:
                if is_rtsp:
                    print(f"[Stream] Frame read failed, reconnecting...")
                    cap.release()
                    for _ in range(20):
                        if _shutdown:
                            break
                        time.sleep(0.1)
                    if _shutdown:
                        break
                    cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    if not cap.isOpened():
                        print(f"[Stream] Reconnect failed.")
                        break
                    print(f"[Stream] Reconnected.")
                    continue
                break

            fno += 1

            if max_frames > 0 and fno >= max_frames:
                print(f"  [Max frames reached: {max_frames}]")
                break

            # Throttle to target FPS
            if is_rtsp:
                elapsed_since = time.time() - last_read_time
                if elapsed_since < frame_interval:
                    time.sleep(frame_interval - elapsed_since)
            last_read_time = time.time()

            # ── Store JPEG in ring buffer ──
            ok_jpg, jpg_bytes = cv2.imencode('.jpg', frame,
                                             [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if ok_jpg:
                clip_buffer.append((fno, jpg_bytes.tobytes()))

            # ── Raw recording ──
            if raw_writer is not None:
                raw_writer.write(frame)

            # ── Grayscale + CLAHE ──
            frame_gray = is_grayscale(frame)
            if frame_gray:
                frame = apply_clahe(frame)

            # ── Detection + Tracking ──
            dets = tracker.detect(frame)
            last_bbox = {d.track_id: (d.x1, d.y1, d.x2, d.y2) for d in dets}
            evs = crossing.update(dets, fno)

            if debug and dets:
                for d in dets:
                    at = crossing.at_door.get(d.track_id, False)
                    area = (d.x2 - d.x1) * (d.y2 - d.y1)
                    w = d.x2 - d.x1
                    h = d.y2 - d.y1
                    trend = crossing._area_trend(d.track_id)
                    tag = "🚪 AT DOOR" if at else ""
                    print(f"  f={fno:3d} trk#{d.track_id} w={w:.0f} h={h:.0f} "
                          f"y1={d.y1:.0f} y2={d.y2:.0f} area={area:.0f} {trend} {tag}")

            # ── Process crossing events ──
            for ev in evs:
                bbox = last_bbox.get(ev.track_id) or last_bbox_prev.get(ev.track_id)
                snap_frame = prev_frame if ev.method == "track_lost" else frame
                vid_ts = datetime.now(timezone.utc) + tz_offset if is_rtsp else base_time + timedelta(seconds=ev.frame_no / fps)
                dir_ru = _DIR_RU[ev.direction]

                # Face recognition
                identity = "Неизвестный"
                face_info = None
                if recognize and snap_frame is not None:
                    identity, face_info = _try_recognize(snap_frame, bbox, frame_gray)

                print(f"  🚪 {dir_ru:6s} track=#{ev.track_id} "
                      f"@ {vid_ts.strftime('%H:%M:%S')} f={ev.frame_no} "
                      f"{'NIGHT' if frame_gray else 'DAY'} [{ev.method}] "
                      f"👤 {identity}")

                # Log event to SQLite
                event_log.log_event(ev, identity=identity, is_night=frame_gray,
                                     video_source=vname)
                # Save unknown face embedding
                if unknown_collector is not None:
                    unknown_collector.save(face_info, frame, ev.track_id, frame_gray, identity=identity)

                events.append(ev)

                # ── Save snapshot (annotated JPEG) ──
                snap_annotated = None
                if snap_frame is not None:
                    snap_annotated = annotate_bboxes(snap_frame, bbox,
                                           f"{ev.direction.value} #{ev.track_id}",
                                           frame_gray)
                    if face_info and face_info.get("bbox") is not None:
                        fb = face_info["bbox"]
                        cv2.rectangle(snap_annotated, (fb[0], fb[1]), (fb[2], fb[3]),
                                      (255, 200, 0), 2)
                        cv2.putText(snap_annotated, identity, (fb[0], fb[1] - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 200, 0), 2)
                    snap_annotated = annotate_door(snap_annotated)
                    if save_snapshots:
                        fname = f"{vname}_f{ev.frame_no:04d}_{ev.direction.value}.jpg"
                        cv2.imwrite(str(snap_dir / fname), snap_annotated)
                        print(f"    📸 {snap_dir / fname}")

                # ── Telegram 5s clip (from JPEG buffer) ──
                if save_snapshots:
                    _start_event_clip(clip_buffer, fno, fps, frame_w, frame_h,
                                      vname, ev, pending_clips,
                                      clip_before_sec, clip_after_sec,
                                      out_dir=clip_dir)
                    for key in pending_clips:
                        if pending_clips[key]['event_fno'] == ev.frame_no:
                            pending_clips[key]['is_gray'] = frame_gray
                            pending_clips[key]['vid_ts'] = vid_ts
                            pending_clips[key]['identity'] = identity
                            break

                # ── Review 5-min clip (from JPEG buffer, separate folder) ──
                if rev_dir:
                    _start_event_clip(clip_buffer, fno, fps, frame_w, frame_h,
                                      vname, ev, pending_review,
                                      review_before_sec, review_after_sec,
                                      out_dir=rev_dir)

                # ── Telegram (send annotated snapshot) ──
                if bot is not None and bbox is not None and snap_annotated is not None:
                    bot.send_event(ev, snap_annotated, bbox, frame_gray, vid_ts, identity=identity)

            last_bbox_prev = last_bbox.copy()
            prev_frame = frame.copy()

            # ── Feed frame to pending clips (JPEG) ──
            ok_jpg2, jpg_bytes2 = cv2.imencode('.jpg', frame,
                                               [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if ok_jpg2:
                jpg_data = jpg_bytes2.tobytes()
                _feed_pending_clips(pending_clips, jpg_data, fno, fps, frame_w, frame_h,
                                     clip_dir, bot=bot, frame_gray=frame_gray)
                if rev_dir:
                    _feed_pending_clips(pending_review, jpg_data, fno, fps, frame_w, frame_h,
                                         rev_dir, bot=None, transcode=False)

            # ── Annotated video ──
            if ann_writer is not None:
                vis_f = annotate_door(frame)
                for d in dets:
                    at = crossing.at_door.get(d.track_id, False)
                    label = f"#{d.track_id}" + (" 🚪" if at else "")
                    vis_f = annotate_bboxes(vis_f, (d.x1, d.y1, d.x2, d.y2),
                                            label, frame_gray)
                for ev in evs:
                    dr = _DIR_RU[ev.direction]
                    col = (0, 255, 0) if ev.direction.value == "ENTRY" else (0, 0, 255)
                    cv2.putText(vis_f, f"{dr} #{ev.track_id} [{ev.method}]",
                                (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2)
                ann_writer.write(vis_f)

            # ── Live visualization ──
            if show_vis:
                vis = frame.copy()
                vis = annotate_door(vis)
                for d in dets:
                    vis = annotate_bboxes(vis, (d.x1, d.y1, d.x2, d.y2),
                                          f"#{d.track_id}", frame_gray)
                for ev in evs:
                    dr = _DIR_RU[ev.direction]
                    col = (0, 255, 0) if ev.direction.value == "ENTRY" else (0, 0, 255)
                    cv2.putText(vis, f"{dr} #{ev.track_id} [{ev.method}]",
                                (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2)
                elapsed = time.time() - t_start
                current_fps = fno / max(elapsed, 0.01)
                cv2.setWindowTitle("Office Vision",
                                   f"Office Vision — {current_fps:.1f} fps — {fno} frames")
                cv2.imshow("Office Vision", vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    print("[UI] Stopped by user")
                    break

    except KeyboardInterrupt:
        print("\n[KeyboardInterrupt] Stopping...")

    # ── Cleanup ──
    event_log.close()
    if unknown_collector is not None:
        unknown_collector.close()
    cap.release()
    if raw_writer is not None:
        raw_writer.release()
        print(f"  🎥 Raw recording saved: {raw_path}")
    if ann_writer is not None:
        ann_writer.release()
        print(f"  🎬 Annotated video saved: {ann_path}")
    # Finalize any pending clips (partial)
    for key, info in list(pending_clips.items()):
        _finalize_clip(key, info, fps, frame_w, frame_h, clip_dir)
        print(f"  📹 Clip saved (partial, {len(info['frames'])} frames): {key}")
    for key, info in list(pending_review.items()):
        _finalize_clip(key, info, fps, frame_w, frame_h, rev_dir if rev_dir else clip_dir, transcode=False)
        print(f"  📹 Review saved (partial, {len(info['frames'])} frames): {key}")
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass

    elapsed = time.time() - t_start
    print(f"\n✓ {len(events)} crossings in {elapsed:.1f}s ({fno / max(elapsed, 0.01):.1f} fps)")
    return events


def _start_event_clip(clip_buffer: deque, event_fno: int, fps: float,
                       w: int, h: int, vname: str, ev: CrossingEvent,
                       pending: dict, clip_before_sec: float = 2.0,
                       clip_after_sec: float = 3.0, out_dir: Path | None = None):
    """Collect BEFORE + event JPEG frames from ring buffer, register for AFTER frames."""
    clip_before_frames = int(fps * clip_before_sec)
    clip_after_frames = int(fps * clip_after_sec)

    clip_name = f"{vname}_f{ev.frame_no:04d}_{ev.direction.value}_clip.mp4"

    # Collect before + event frame from ring buffer (JPEG bytes)
    frames: list[bytes] = []
    for buf_fno, buf_jpg in clip_buffer:
        if buf_fno >= event_fno - clip_before_frames and buf_fno <= event_fno:
            frames.append(buf_jpg)

    pending[clip_name] = {
        'event_fno': event_fno,
        'after_needed': clip_after_frames,
        'after_count': 0,
        'frames': frames,
        'event': ev,
        'is_gray': None,
        'vid_ts': None,
        'identity': '',
    }
    out_path = out_dir / clip_name if out_dir else Path(clip_name)
    print(f"    📹 Clip buffering: {out_path} ({len(frames)} before frames, collecting after...)")


def _feed_pending_clips(pending: dict, jpg_bytes: bytes, fno: int, fps, w, h,
                          out_dir: Path, bot=None, frame_gray=False, transcode: bool = True):
    """Add current frame (as JPEG) to pending clips. Finalize when enough AFTER frames collected."""
    done = []
    for key, info in pending.items():
        if fno > info['event_fno']:
            info['frames'].append(jpg_bytes)
            info['after_count'] += 1
            if info['after_count'] >= info['after_needed']:
                done.append(key)
    for key in done:
        info = pending.pop(key)
        _finalize_clip(key, info, fps, w, h, out_dir, transcode=transcode)
        clip_path = str(out_dir / key)
        total_frames = len(info['frames'])
        print(f"    📹 Clip saved: {key} ({total_frames} frames, ~{total_frames / fps:.1f}s)")
        # Send clip to Telegram
        if bot is not None:
            bot.send_clip(clip_path, info['event'], info.get('is_gray', False),
                         info.get('vid_ts'), info.get('identity', ''))


def _finalize_clip(key: str, info: dict, fps, w, h, out_dir: Path, transcode: bool = True):
    """Decode JPEG frames and write to MP4, then transcode to H.264 (iOS-friendly).

    transcode=False skips ffmpeg (used for local review clips — mp4v is fine,
    and transcoding a 5-min clip blocks the main loop ~60s → RTSP timeout).
    """
    clip_path = str(out_dir / key)
    if not transcode:
        # Direct mp4v write, no transcode (review clips — local, not iOS)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(clip_path, fourcc, fps, (w, h))
        for jpg_data in info['frames']:
            frame = cv2.imdecode(np.frombuffer(jpg_data, np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                writer.write(frame)
        writer.release()
        return
    tmp_path = clip_path + '.tmp.mp4'
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(tmp_path, fourcc, fps, (w, h))
    for jpg_data in info['frames']:
        frame = cv2.imdecode(np.frombuffer(jpg_data, np.uint8), cv2.IMREAD_COLOR)
        if frame is not None:
            writer.write(frame)
    writer.release()
    # Transcode mp4v -> H.264 + yuv420p (iOS-friendly, avoids Telegram re-encoding blur)
    _ffmpeg_to_h264(tmp_path, clip_path)


def _ffmpeg_to_h264(src: str, dst: str):
    """Transcode video to H.264 yuv420p via ffmpeg. Falls back to copy on failure."""
    import shutil, subprocess
    if not shutil.which('ffmpeg'):
        # No ffmpeg available — just use the mp4v file as-is
        import os
        if src != dst:
            os.replace(src, dst)
        return
    try:
        subprocess.run(
            ['ffmpeg', '-y', '-i', src,
             '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
             '-preset', 'fast', '-crf', '23',
             '-movflags', '+faststart',
             '-loglevel', 'error', dst],
            check=True, capture_output=True)
        import os
        os.remove(src)
    except (subprocess.CalledProcessError, FileNotFoundError):
        # ffmpeg failed — fallback to original mp4v
        import os
        if src != dst and os.path.exists(src):
            os.replace(src, dst)


def main():
    ap = argparse.ArgumentParser(description="Office Vision — door crossing detector")
    ap.add_argument("sources", nargs="+",
                    help="Video files or RTSP/HTTP stream URLs")
    ap.add_argument("--model", default=None,
                    help="YOLO model (yolo11n.pt, yolo11m.pt, yolo11l.pt)")
    ap.add_argument("--tg", action="store_true", help="Send alerts to Telegram")
    ap.add_argument("--show", action="store_true", help="Show live visualization window")
    ap.add_argument("--video", action="store_true", help="Save annotated video")
    ap.add_argument("--raw", action="store_true", help="Save raw (unprocessed) video")
    ap.add_argument("--debug", action="store_true", help="Per-frame diagnostics")
    ap.add_argument("--no-rec", action="store_true", help="Disable face recognition")
    ap.add_argument("--fps", type=float, default=5.0,
                    help="Target FPS for stream processing (default: 5)")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="Stop after N frames (0=unlimited)")
    ap.add_argument("--clip-before", type=float, default=2.0,
                    help="Seconds of video BEFORE event for Telegram clip (default: 2.0)")
    ap.add_argument("--clip-after", type=float, default=3.0,
                    help="Seconds of video AFTER event for Telegram clip (default: 3.0)")
    ap.add_argument("--review-dir", type=str, default=None,
                    help="Save 2-min review clips to this directory (e.g. data/review)")
    ap.add_argument("--review-before", type=float, default=60.0,
                    help="Seconds BEFORE event for review clips (default: 60)")
    ap.add_argument("--review-after", type=float, default=60.0,
                    help="Seconds AFTER event for review clips (default: 60)")
    ap.add_argument("--events-db", type=str, default=None,
                    help="Override events SQLite path (test runs: use a temp DB "
                         "to avoid polluting data/events.sqlite)")
    ap.add_argument("--out-dir", type=str, default=None,
                    help="Write annotated video (--video) and snapshots to this "
                         "dir instead of data/snapshots (test runs)")
    args = ap.parse_args()

    bot = None
    if args.tg and cfg.TG_BOT_TOKEN and cfg.TG_CHAT_ID:
        bot = TelegramBot(cfg.TG_BOT_TOKEN, cfg.TG_CHAT_ID)
        print(f"[TG] Bot initialized, chat_id={cfg.TG_CHAT_ID}")
    elif args.tg:
        print("[TG] Set TG_BOT_TOKEN and TG_CHAT_ID in .env")
    else:
        print("[TG] Disabled (use --tg to enable)")

    all_events: list[CrossingEvent] = []
    for src in args.sources:
        if not _is_stream(src) and not Path(src).exists():
            print(f"Not found: {src}")
            continue
        evs = process_video(src, show_vis=args.show, save_video=args.video,
                            debug=args.debug, recognize=not args.no_rec,
                            model_name=args.model,
                            bot=bot, max_frames=args.max_frames,
                            target_fps=args.fps,
                            save_raw=args.raw,
                            clip_before_sec=args.clip_before,
                            clip_after_sec=args.clip_after,
                            review_dir=args.review_dir,
                            review_before_sec=args.review_before,
                            review_after_sec=args.review_after,
                            events_db=args.events_db,
                            out_dir=args.out_dir)
        all_events.extend(evs)

    print(f"\n{'=' * 60}")
    print(f"TOTAL: {len(all_events)} crossings")
    for e in all_events:
        print(f"  • {_DIR_RU[e.direction]:6s} track=#{e.track_id}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()

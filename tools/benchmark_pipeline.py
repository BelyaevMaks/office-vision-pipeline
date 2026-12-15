"""Synthetic CPU benchmark for preprocessing, line-crossing, and FAISS search.

Runs without a physical RTSP camera, YOLO weights, or real faces.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detector import Detection
from src.line_crossing import LineCrossingDetector
from src.preprocess import apply_clahe, is_grayscale
from src.recognition.face_db import FaceDB


def _percentile_ms(samples_sec: list[float], q: float) -> float:
    return float(np.percentile(samples_sec, q) * 1000.0)


def bench_preprocess(frames: int) -> dict[str, float]:
    rng = np.random.default_rng(42)
    gray = rng.integers(20, 120, size=(1080, 1920), dtype=np.uint8)
    ir_frame = np.stack([gray, gray, gray], axis=-1)

    latencies: list[float] = []
    for _ in range(frames):
        t0 = time.perf_counter()
        if is_grayscale(ir_frame):
            _ = apply_clahe(ir_frame)
        latencies.append(time.perf_counter() - t0)

    return {
        "p50_ms": round(_percentile_ms(latencies, 50), 2),
        "p95_ms": round(_percentile_ms(latencies, 95), 2),
        "fps": round(frames / sum(latencies), 1),
    }


def bench_faiss(gallery_size: int, queries: int) -> dict[str, float]:
    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as tmp:
        with FaceDB(Path(tmp)) as db:
            embeddings = rng.normal(size=(gallery_size, 512)).astype(np.float32)
            pairs = []
            for i in range(gallery_size):
                cur = db.conn.execute(
                    "INSERT INTO faces (name, photo_path) VALUES (?, '')",
                    (f"person_{i}",),
                )
                pairs.append((int(cur.lastrowid), embeddings[i]))
            db.conn.commit()
            db.rebuild_index(pairs)

            query_vecs = rng.normal(size=(queries, 512)).astype(np.float32)
            latencies: list[float] = []
            for q in query_vecs:
                t0 = time.perf_counter()
                db.search(q, threshold=2.0)
                latencies.append(time.perf_counter() - t0)

    return {
        "gallery_size": gallery_size,
        "p50_ms": round(_percentile_ms(latencies, 50), 3),
        "p95_ms": round(_percentile_ms(latencies, 95), 3),
        "qps": round(queries / sum(latencies), 1),
    }


def bench_line_crossing(steps: int) -> dict[str, float]:
    detector = LineCrossingDetector(p1=(400, 500), p2=(900, 500))
    latencies: list[float] = []
    for frame_no in range(steps):
        y = 350.0 + (frame_no % 40) * 8.0
        dets = [Detection(track_id=1, x1=580, y1=y - 120, x2=680, y2=y, conf=0.9)]
        t0 = time.perf_counter()
        detector.update(dets, frame_no)
        latencies.append(time.perf_counter() - t0)

    return {
        "p50_ms": round(_percentile_ms(latencies, 50), 4),
        "p95_ms": round(_percentile_ms(latencies, 95), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Synthetic CPU benchmark for Office Vision")
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--gallery", type=int, default=1000)
    parser.add_argument("--queries", type=int, default=200)
    args = parser.parse_args()

    prep = bench_preprocess(args.frames)
    lc = bench_line_crossing(200)
    faiss_res = bench_faiss(args.gallery, args.queries)

    print("=== Office Vision Synthetic Benchmark ===")
    print(f"CLAHE (1080p IR):    p50={prep['p50_ms']} ms | p95={prep['p95_ms']} ms | {prep['fps']} FPS")
    print(f"LineCrossing update: p50={lc['p50_ms']} ms | p95={lc['p95_ms']} ms")
    print(
        f"FAISS L2 ({faiss_res['gallery_size']}x512d): "
        f"p50={faiss_res['p50_ms']} ms | p95={faiss_res['p95_ms']} ms | {faiss_res['qps']} QPS"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

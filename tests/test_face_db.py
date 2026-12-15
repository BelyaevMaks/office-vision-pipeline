from __future__ import annotations

from pathlib import Path

import numpy as np

from src.recognition.face_db import FaceDB


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def test_face_db_add_search_and_delete_preserves_id_alignment(tmp_path: Path):
    v1 = _unit_vec(1)
    v2 = _unit_vec(2)
    v3 = _unit_vec(3)

    with FaceDB(tmp_path) as db:
        id1 = db.add("Person A", v1)
        id2 = db.add("Person B", v2)
        assert db.count == 2

        # Deleting id1 must NOT corrupt search for id2 or newly added id3
        assert db.delete(id1) is True
        assert db.count == 1

        id3 = db.add("Person C", v3)
        assert id3 > id2
        assert db.count == 2

        name_a, _ = db.search(v1, threshold=0.3)
        name_b, dist_b = db.search(v2, threshold=0.3)
        name_c, dist_c = db.search(v3, threshold=0.3)

        assert name_a is None
        assert name_b == "Person B" and dist_b < 1e-4
        assert name_c == "Person C" and dist_c < 1e-4

        # Verify persistence across reopen
    with FaceDB(tmp_path) as reopened:
        assert reopened.count == 2
        name_c2, _ = reopened.search(v3, threshold=0.3)
        assert name_c2 == "Person C"


def test_face_db_rebuild_index_restores_exact_mapping(tmp_path: Path):
    v10 = _unit_vec(10)
    v20 = _unit_vec(20)

    with FaceDB(tmp_path) as db:
        pid1 = db.add("Alice", v10)
        pid2 = db.add("Bob", v20)
        db.rebuild_index([(pid2, v20), (pid1, v10)])

        name, dist = db.search(v20, threshold=0.2)
        assert name == "Bob"
        assert dist < 1e-4

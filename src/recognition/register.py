"""Register a new face: python -m src.recognition.register --name "Person A" --photo ./photo.jpg"""
from __future__ import annotations

import argparse
from src.recognition.recognizer import FaceRecognizer
from src.recognition.face_db import FaceDB


def main():
    ap = argparse.ArgumentParser(description="Register new face in Office Vision DB")
    ap.add_argument("--list", action="store_true", help="List registered faces")
    ap.add_argument("--name", default="", help="Person name")
    ap.add_argument("--photo", default="", help="Photo file path")
    args = ap.parse_args()

    if args.list:
        db = FaceDB()
        faces = db.list_all()
        if not faces:
            print("No faces registered.")
        for f in faces:
            print(f"  #{f['id']} {f['name']} (registered {f['registered_at']})")
        db.close()
        return

    recognizer = FaceRecognizer()
    pid = recognizer.register(args.name, args.photo)
    print(f"OK Registered: {args.name} (id={pid})")


if __name__ == "__main__":
    main()
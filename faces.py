"""Face detection (YuNet) + recognition (SFace) with OpenCV, and on-disk storage.

Enrolled people are stored as face *embeddings* (faces/<name>.npy), never as photos.
Entry snapshots go to snapshots/ and are capped at MAX_SNAPSHOTS (oldest deleted).
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
FACES_DIR = HERE / "faces"
SNAP_DIR = HERE / "snapshots"
ENTRIES_FILE = HERE / "entries.jsonl"
MAX_SNAPSHOTS = 40
MAX_ENTRIES = 2000
MAX_EMBEDDINGS_PER_PERSON = 60

FACES_DIR.mkdir(exist_ok=True)
SNAP_DIR.mkdir(exist_ok=True)


def safe_name(name: str) -> str:
    name = name.strip()
    if not re.fullmatch(r"[A-Za-z0-9 _.-]{1,40}", name):
        raise ValueError("name must be 1-40 letters, digits, spaces, '_', '.' or '-'")
    return name


class FaceID:
    def __init__(self, threshold: float = 0.40, min_face_px: int = 40) -> None:
        self.threshold = threshold
        self.min_face_px = min_face_px
        self.lock = threading.Lock()  # OpenCV DNN objects are not thread-safe
        self.detector = cv2.FaceDetectorYN.create(
            str(MODELS / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.8, 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(
            str(MODELS / "face_recognition_sface_2021dec.onnx"), "")
        self.people: dict[str, np.ndarray] = {}
        self.reload()

    # ------------------------------------------------------------ people store
    def reload(self) -> None:
        self.people = {p.stem: np.load(p) for p in sorted(FACES_DIR.glob("*.npy"))}

    def list_people(self) -> dict[str, int]:
        return {name: len(e) for name, e in self.people.items()}

    def add_embeddings(self, name: str, embs: list[np.ndarray]) -> int:
        name = safe_name(name)
        new = np.stack(embs).astype(np.float32)
        old = self.people.get(name)
        allv = new if old is None else np.concatenate([old, new])[-MAX_EMBEDDINGS_PER_PERSON:]
        np.save(FACES_DIR / f"{name}.npy", allv)
        self.people[name] = allv
        return len(allv)

    def forget(self, name: str) -> bool:
        name = safe_name(name)
        path = FACES_DIR / f"{name}.npy"
        existed = path.exists()
        path.unlink(missing_ok=True)
        self.people.pop(name, None)
        return existed

    # ------------------------------------------------------------ vision
    def detect(self, bgr: np.ndarray) -> np.ndarray:
        """Return YuNet face rows (x, y, w, h, 10 landmark coords, score), largest first."""
        h, w = bgr.shape[:2]
        with self.lock:
            self.detector.setInputSize((w, h))
            _, faces = self.detector.detect(bgr)
        if faces is None:
            return np.empty((0, 15), np.float32)
        faces = faces[(faces[:, 2] >= self.min_face_px) & (faces[:, 3] >= self.min_face_px)]
        return faces[np.argsort(-(faces[:, 2] * faces[:, 3]))]

    def embed(self, bgr: np.ndarray, face: np.ndarray) -> np.ndarray:
        with self.lock:
            crop = self.recognizer.alignCrop(bgr, face)
            f = self.recognizer.feature(crop).flatten().astype(np.float32)
        return f / (np.linalg.norm(f) + 1e-9)

    def match(self, emb: np.ndarray) -> tuple[str | None, float]:
        """Best (name, cosine score); name is None if below threshold."""
        best_name, best = None, -1.0
        for name, embs in self.people.items():
            s = float(np.max(embs @ emb))
            if s > best:
                best_name, best = name, s
        return (best_name if best >= self.threshold else None), round(best, 3)


def annotate(bgr: np.ndarray, labelled: list[tuple[np.ndarray, str]]) -> np.ndarray:
    out = bgr.copy()
    for face, label in labelled:
        x, y, w, h = face[:4].astype(int)
        color = (0, 200, 0) if not label.startswith("unknown") else (0, 0, 230)
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 3)
        cv2.putText(out, label, (x, max(25, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    return out


def to_jpeg(bgr: np.ndarray, quality: int = 85) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


# ---------------------------------------------------------------- persistence

def save_snapshot(jpeg: bytes, stamp: str) -> str:
    path = SNAP_DIR / f"{stamp}.jpg"
    path.write_bytes(jpeg)
    snaps = sorted(SNAP_DIR.glob("*.jpg"))
    for old in snaps[:-MAX_SNAPSHOTS]:
        old.unlink(missing_ok=True)
    return path.name


_entries_lock = threading.Lock()


def append_entry(entry: dict) -> None:
    with _entries_lock:
        with ENTRIES_FILE.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        lines = ENTRIES_FILE.read_text().splitlines()
        if len(lines) > MAX_ENTRIES * 1.1:
            ENTRIES_FILE.write_text("\n".join(lines[-MAX_ENTRIES:]) + "\n")


def update_entry(time_iso: str, fields: dict) -> bool:
    """Merge fields into the most recent entry with this time; returns False if not found."""
    with _entries_lock:
        if not ENTRIES_FILE.exists():
            return False
        lines = ENTRIES_FILE.read_text().splitlines()
        for i in range(len(lines) - 1, -1, -1):
            try:
                e = json.loads(lines[i])
            except ValueError:
                continue
            if e.get("time") == time_iso:
                e.update(fields)
                lines[i] = json.dumps(e)
                tmp = ENTRIES_FILE.with_suffix(".tmp")
                tmp.write_text("\n".join(lines) + "\n")
                tmp.replace(ENTRIES_FILE)
                return True
        return False


def read_entries(limit: int) -> list[dict]:
    if not ENTRIES_FILE.exists():
        return []
    lines = ENTRIES_FILE.read_text().splitlines()[-limit:]
    out = []
    for line in reversed(lines):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


# ---------------------------------------------------------------- recognition by appearance
# Fallback when no face matched: the local vision model's one-line description of the person
# is checked against a few features. A person matches only if ALL groups match (each group =
# any of its words), and nothing in the description is a negation such as "no beard".
APPEARANCE_RULES = {
    "Avinash": [
        (r"\b(man|male|gentleman|guy)\b",),
        (r"\bbeard(ed)?\b",),
        (r"\bbald(ing)?\b", r"\b(white|grey|gray|silver)[- ]?(haired|hair|beard)\b"),
    ],
}
_NEGATED = re.compile(r"\b(no|without|clean[- ]shaven)\b[^,.;]{0,15}\b(beard|bald)", re.I)


def appearance_match(description: str | None) -> str | None:
    """Name of the enrolled person a description fits, or None (also None if it fits several)."""
    if not description or description.startswith("("):
        return None
    text = description.lower()
    if _NEGATED.search(text) or "clean-shaven" in text or "clean shaven" in text:
        return None
    hits = [name for name, groups in APPEARANCE_RULES.items()
            if all(any(re.search(p, text) for p in g) for g in groups)]
    return hits[0] if len(hits) == 1 else None

"""Facial mood estimates, logged automatically through the day and queryable by day / time.

Models (OpenCV DNN, no extra packages):
  * EmotiEffLib enet_b0_8_va_mtl (AffectNet, Apache-2.0): 8 expression probabilities + valence
    (negative..positive) + arousal (calm/low-energy..animated), both roughly -1..1
  * OpenCV Zoo MobileFaceNet FER (RAF-DB): 7 expression labels, used as a second opinion

Every time a recognised face is seen (activity sampler, short high-res bursts it triggers, entry
scans, mood_check) one *observation* is logged: the frames of that moment averaged, with a
quality score (face size, how frontal, sharpness). Queries weight observations by quality, so a
close, frontal look at the camera counts far more than a small side view.

Storage (personal data, git-ignored):
  mood/readings/YYYY-MM-DD.jsonl   numbers only, kept READINGS_KEEP_DAYS
  mood/photos/YYYY-MM-DD/<name>-HH.jpg   best face crop per person per hour, kept PHOTOS_KEEP_DAYS

Facial expressions are weak evidence of how someone actually feels, so answers compare a person
with their own usual rather than reading any single expression as the truth.
"""

from __future__ import annotations

import json
import threading
import time
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
MOOD_DIR = HERE / "mood"
READ_DIR = MOOD_DIR / "readings"
PHOTO_DIR = MOOD_DIR / "photos"
READ_DIR.mkdir(parents=True, exist_ok=True)
PHOTO_DIR.mkdir(parents=True, exist_ok=True)

READINGS_KEEP_DAYS = 120
PHOTOS_KEEP_DAYS = 14
MIN_FACE_PX = 45          # smaller faces are ignored entirely
MIN_QUALITY = 0.15        # observations below this are logged but ignored by queries
BASELINE_DAYS = 30
BASELINE_MIN_DAYS = 5

EEL_LABELS = ["angry", "contempt", "disgusted", "fearful", "happy", "neutral", "sad", "surprised"]
FER_LABELS = ["angry", "disgusted", "fearful", "happy", "neutral", "sad", "surprised"]
# ArcFace 112x112 template for the 5 YuNet landmarks (right eye, left eye, nose, mouth corners).
TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                     [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def _now() -> datetime:
    return datetime.now().astimezone()


# ---------------------------------------------------------------- models

class MoodModel:
    def __init__(self) -> None:
        self.lock = threading.Lock()  # OpenCV DNN nets are not thread-safe
        self.eel = cv2.dnn.readNet(str(MODELS / "enet_b0_8_va_mtl.onnx"))
        self.fer = cv2.dnn.readNet(str(MODELS / "facial_expression_recognition_mobilefacenet_2022july.onnx"))

    def analyze(self, bgr: np.ndarray, face: np.ndarray) -> dict:
        """One YuNet face row -> per-frame result (probs, valence, arousal, fer, quality)."""
        h, w = bgr.shape[:2]
        x, y, fw, fh = face[:4]
        m = 0.1 * max(fw, fh)
        x0, y0 = int(max(0, x - m)), int(max(0, y - m))
        x1, y1 = int(min(w, x + fw + m)), int(min(h, y + fh + m))
        # EmotiEffLib was trained on loose face-box crops (RGB, 224x224, ImageNet normalisation).
        crop = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        z = (cv2.resize(crop, (224, 224)).astype(np.float32) / 255 - IMAGENET_MEAN) / IMAGENET_STD
        # The OpenCV FER model wants a landmark-aligned 112x112 crop scaled to [-1, 1].
        lm = face[4:14].reshape(5, 2).astype(np.float32)
        tfm, _ = cv2.estimateAffinePartial2D(lm, TEMPLATE, method=cv2.LMEDS)
        aligned = cv2.warpAffine(bgr, tfm, (112, 112))
        a = (cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - 0.5) / 0.5
        with self.lock:
            self.eel.setInput(z.transpose(2, 0, 1)[None].astype(np.float32))
            out = self.eel.forward()[0]
            self.fer.setInput(cv2.dnn.blobFromImage(a))
            fer = self.fer.forward()[0]
        return {
            "probs": _softmax(out[:8]),
            "valence": float(np.clip(out[8], -1, 1)),
            "arousal": float(np.clip(out[9], -1, 1)),
            "fer": FER_LABELS[int(np.argmax(fer))],
            "quality": quality(bgr, face),
            "face_px": int(fw),
        }


def quality(bgr: np.ndarray, face: np.ndarray) -> float:
    """0..1: how much to trust a reading from this face (size, frontal, sharp, detector score)."""
    x, y, fw, fh = face[:4]
    size = float(np.clip((fw - MIN_FACE_PX) / (160 - MIN_FACE_PX), 0, 1))
    re, le, nose = face[4:6], face[6:8], face[8:10]
    eye_dist = max(float(np.linalg.norm(le - re)), 1.0)
    yaw = abs(float(nose[0] - (re[0] + le[0]) / 2)) / eye_dist        # 0 when facing the camera
    roll = abs(float(np.degrees(np.arctan2(le[1] - re[1], le[0] - re[0]))))
    frontal = float(np.clip(1 - yaw / 0.45, 0, 1) * np.clip(1 - (roll - 10) / 30, 0, 1))
    h, w = bgr.shape[:2]
    roi = bgr[int(max(0, y)):int(min(h, y + fh)), int(max(0, x)):int(min(w, x + fw))]
    sharp = 0.0
    if roi.size:
        g = cv2.resize(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (112, 112))
        var = float(cv2.Laplacian(g, cv2.CV_64F).var())
        sharp = float(np.clip((np.log10(var + 1) - 1.0) / 1.3, 0, 1))
    det = float(np.clip((face[14] - 0.6) / 0.35, 0, 1)) if len(face) > 14 else 1.0
    return round((0.45 * size + 0.35 * frontal + 0.20 * sharp) * (0.5 + 0.5 * det), 3)


def mood_words(valence: float, arousal: float) -> str:
    """Plain-language label for a valence/arousal point (both roughly -1..1)."""
    if valence >= 0.25:
        return "cheerful and lively" if arousal >= 0.2 else "content / relaxed"
    if valence <= -0.25:
        return "tense or stressed" if arousal >= 0.2 else "a bit low / down"
    if arousal <= -0.2:
        return "flat / low energy"
    if arousal >= 0.3:
        return "alert / keyed up"
    return "neutral"


# ---------------------------------------------------------------- logging observations

class MoodLog:
    """Turns batches of per-frame results into logged observations and hourly best photos."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.last_cleanup = 0.0

    def observe(self, name: str, results: list[dict], best_frame, best_face,
                source: str) -> dict | None:
        """results: analyze() outputs for one person at one moment; best_frame/best_face: the
        highest-quality frame among them (used for the hourly photo)."""
        results = [r for r in results if r["face_px"] >= MIN_FACE_PX]
        if not results or not name or name == "unknown":
            return None
        qs = np.array([r["quality"] for r in results])
        wts = qs ** 2 + 1e-6
        probs = np.average([r["probs"] for r in results], axis=0, weights=wts)
        votes: dict[str, float] = defaultdict(float)
        for r, wt in zip(results, wts):
            votes[r["fer"]] += wt
        now = _now()
        obs = {
            "t": now.isoformat(timespec="seconds"),
            "who": name,
            "source": source,
            "frames": len(results),
            # trust grows with more good frames, but one great frame beats many poor ones
            "quality": round(float(np.max(qs)) * 0.7 + float(np.median(qs)) * 0.3, 3),
            "face_px": int(max(r["face_px"] for r in results)),
            "valence": round(float(np.average([r["valence"] for r in results], weights=wts)), 3),
            "arousal": round(float(np.average([r["arousal"] for r in results], weights=wts)), 3),
            "probs": [round(float(p), 3) for p in probs],
            "fer": max(votes, key=votes.get),
        }
        with self.lock:
            with (READ_DIR / f"{now.date().isoformat()}.jsonl").open("a") as f:
                f.write(json.dumps(obs, separators=(",", ":")) + "\n")
            if best_frame is not None:
                self._maybe_save_photo(name, now, best_frame, best_face, float(qs.max()))
            if time.time() - self.last_cleanup > 3600:
                self.last_cleanup = time.time()
                self._cleanup()
        return obs

    def _maybe_save_photo(self, name: str, now: datetime, bgr, face, q: float) -> None:
        day = PHOTO_DIR / now.date().isoformat()
        day.mkdir(exist_ok=True)
        index_path = day / "index.json"
        index = json.loads(index_path.read_text()) if index_path.exists() else {}
        key = f"{name}-{now.hour:02d}"
        if index.get(key, {}).get("quality", -1) >= q:
            return
        cv2.imwrite(str(day / f"{key}.jpg"), face_crop(bgr, face), [cv2.IMWRITE_JPEG_QUALITY, 85])
        index[key] = {"quality": round(q, 3), "t": now.isoformat(timespec="seconds")}
        tmp = index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(index))
        tmp.replace(index_path)

    def _cleanup(self) -> None:
        today = date.today()
        r_cut = (today - timedelta(days=READINGS_KEEP_DAYS)).isoformat()
        p_cut = (today - timedelta(days=PHOTOS_KEEP_DAYS)).isoformat()
        for p in READ_DIR.glob("*.jsonl"):
            if p.stem < r_cut:
                p.unlink(missing_ok=True)
        for d in PHOTO_DIR.iterdir():
            if d.is_dir() and d.name < p_cut:
                for f in d.iterdir():
                    f.unlink(missing_ok=True)
                d.rmdir()


def face_crop(bgr: np.ndarray, face: np.ndarray, max_w: int = 480) -> np.ndarray:
    """Head-and-shoulders crop around a face, at most max_w pixels wide."""
    H, W = bgr.shape[:2]
    x, y, w, h = (int(v) for v in face[:4])
    crop = bgr[max(0, y - h):min(H, y + 2 * h), max(0, x - w):min(W, x + 2 * w)]
    if crop.shape[1] > max_w:
        crop = cv2.resize(crop, (max_w, int(crop.shape[0] * max_w / crop.shape[1])),
                          interpolation=cv2.INTER_AREA)
    return crop


# ---------------------------------------------------------------- queries

def read_obs(day: date, name: str | None = None) -> list[dict]:
    p = READ_DIR / f"{day.isoformat()}.jsonl"
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            o = json.loads(line)
        except ValueError:
            continue
        if name is None or o.get("who") == name:
            o["_dt"] = datetime.fromisoformat(o["t"])
            out.append(o)
    return out


def default_name(day: date) -> str | None:
    """The person with most observations that day (or, failing that, in the last week)."""
    for d in [day] + [day - timedelta(days=i) for i in range(1, 8)]:
        counts: dict[str, int] = defaultdict(int)
        for o in read_obs(d):
            counts[o["who"]] += 1
        if counts:
            return max(counts, key=counts.get)
    return None


def combine(obs: list[dict], time_weights: list[float] | None = None) -> dict | None:
    """Quality-weighted summary of observations."""
    good = [(o, (time_weights[i] if time_weights else 1.0))
            for i, o in enumerate(obs) if o["quality"] >= MIN_QUALITY]
    if not good:
        return None
    w = np.array([o["quality"] ** 2 * np.sqrt(min(o["frames"], 10)) * tw for o, tw in good])
    if w.sum() <= 0:
        return None
    v = float(np.average([o["valence"] for o, _ in good], weights=w))
    a = float(np.average([o["arousal"] for o, _ in good], weights=w))
    probs = np.average([o["probs"] for o, _ in good], axis=0, weights=w)
    order = np.argsort(-probs)
    best_q = max(o["quality"] for o, _ in good)
    return {
        "mood": mood_words(v, a),
        "valence": round(v, 2),
        "arousal": round(a, 2),
        "expression": EEL_LABELS[order[0]],
        "expression_scores": {EEL_LABELS[i]: round(float(probs[i]), 2) for i in order[:3]},
        "observations": len(good),
        "best_quality": round(best_q, 2),
        "confidence": "good" if best_q >= 0.6 and len(good) >= 2 else
                      "fair" if best_q >= 0.35 else "low (only small or side-on views of the face)",
        "_weight": float(w.sum()),
    }


def _clean(d: dict | None) -> dict | None:
    return None if d is None else {k: v for k, v in d.items() if not k.startswith("_")}


def day_summary(day: date, name: str) -> dict:
    obs = read_obs(day, name)
    overall = combine(obs)
    hours: dict[int, list[dict]] = defaultdict(list)
    for o in obs:
        hours[o["_dt"].hour].append(o)
    timeline = []
    for h in sorted(hours):
        c = combine(hours[h])
        if c:
            timeline.append({"hour": f"{h:02d}:00", "mood": c["mood"], "valence": c["valence"],
                             "arousal": c["arousal"], "expression": c["expression"],
                             "observations": c["observations"], "confidence": c["confidence"],
                             "photo": photo_for(day, name, h) is not None})
    return {
        "date": day.isoformat(),
        "name": name,
        "overall": _clean(overall),
        "compared_to_usual": compare_to_usual(name, day, overall) if overall else None,
        "by_hour": timeline,
        "ignored_low_quality": sum(1 for o in obs if o["quality"] < MIN_QUALITY),
    }


def at_time(when: datetime, name: str, window_min: int = 45) -> dict:
    """Readings around a moment, weighted by quality and by closeness in time."""
    obs = [o for o in read_obs(when.date(), name)
           if abs((o["_dt"] - when).total_seconds()) <= window_min * 60]
    tw = [float(np.exp(-abs((o["_dt"] - when).total_seconds()) / (window_min * 30))) for o in obs]
    c = combine(obs, tw)
    nearest = min(obs, key=lambda o: abs((o["_dt"] - when).total_seconds()), default=None)
    return {
        "asked_for": when.isoformat(timespec="minutes"),
        "name": name,
        "window_minutes": window_min,
        "estimate": _clean(c),
        "nearest_observation": nearest["t"] if nearest else None,
        "observations_in_window": [
            {"t": o["t"], "source": o["source"], "quality": o["quality"],
             "mood": mood_words(o["valence"], o["arousal"]),
             "expression": EEL_LABELS[int(np.argmax(o["probs"]))]}
            for o in sorted(obs, key=lambda o: o["_dt"])][:20],
    }


def compare_to_usual(name: str, day: date, today: dict) -> dict:
    """Compare a day (or moment) with the person's daily averages over the previous month."""
    past = []
    for i in range(1, BASELINE_DAYS + 1):
        c = combine(read_obs(day - timedelta(days=i), name))
        if c and c["_weight"] > 0.05:
            past.append(c)
    if len(past) < BASELINE_MIN_DAYS:
        return {"status": f"building baseline: {len(past)}/{BASELINE_MIN_DAYS} past days with readings"}
    out: dict = {"days_in_baseline": len(past)}
    notes = []
    for key, up, down in (("valence", "more positive", "less positive"),
                          ("arousal", "more animated", "less animated / lower energy")):
        vals = np.array([p[key] for p in past], np.float32)
        mean, sd = float(vals.mean()), float(max(vals.std(), 0.12))
        z = (today[key] - mean) / sd
        out[key] = {"usual": round(mean, 2), "now": today[key], "z": round(z, 1)}
        if z >= 1.0:
            notes.append(f"{up} than usual")
        elif z <= -1.0:
            notes.append(f"{down} than usual")
    happy_usual = float(np.mean([p["expression_scores"].get("happy", 0) for p in past]))
    happy_now = today["expression_scores"].get("happy", 0)
    if happy_now - happy_usual >= 0.15:
        notes.append("smiling more than usual")
    elif happy_usual - happy_now >= 0.15:
        notes.append("smiling less than usual")
    out["summary"] = ", ".join(notes) if notes else "about your usual"
    return out


def trend(name: str, days: int) -> list[dict]:
    out = []
    today = date.today()
    for i in range(days):
        d = today - timedelta(days=i)
        c = combine(read_obs(d, name))
        if c:
            out.append({"date": d.isoformat(), "mood": c["mood"], "valence": c["valence"],
                        "arousal": c["arousal"], "expression": c["expression"],
                        "observations": c["observations"], "confidence": c["confidence"]})
    return out


def photo_for(day: date, name: str, hour: int) -> Path | None:
    p = PHOTO_DIR / day.isoformat() / f"{name}-{hour:02d}.jpg"
    return p if p.exists() else None


def best_photo(day: date, name: str, near_hour: int | None = None) -> Path | None:
    """Best photo of the day, or the one from the nearest hour to near_hour."""
    index_path = PHOTO_DIR / day.isoformat() / "index.json"
    if not index_path.exists():
        return None
    index = json.loads(index_path.read_text())
    keys = [k for k in index if k.rsplit("-", 1)[0] == name]
    if not keys:
        return None
    if near_hour is None:
        k = max(keys, key=lambda k: index[k]["quality"])
    else:
        k = min(keys, key=lambda k: (abs(int(k.rsplit("-", 1)[1]) - near_hour), -index[k]["quality"]))
    p = PHOTO_DIR / day.isoformat() / f"{k}.jpg"
    return p if p.exists() else None


class Collector:
    """Accumulates per-frame results per recognised person, keeping only each person's best frame."""

    def __init__(self) -> None:
        self.results: dict[str, list[dict]] = defaultdict(list)
        self.best: dict[str, tuple] = {}  # name -> (quality, frame, face)

    def add(self, name: str, result: dict, frame, face) -> None:
        self.results[name].append(result)
        if result["quality"] > self.best.get(name, (-1.0,))[0]:
            self.best[name] = (result["quality"], frame, face)

    def flush(self, log: MoodLog, source: str) -> dict[str, dict]:
        out = {}
        for name, rs in self.results.items():
            _, frame, face = self.best[name]
            obs = log.observe(name, rs, frame, face, source)
            if obs:
                out[name] = obs
        return out


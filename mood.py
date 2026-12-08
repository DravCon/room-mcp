"""Facial mood estimates, logged automatically through the day and queryable by day / time.

Models (OpenCV DNN, no extra packages):
  * EmotiEffLib enet_b0_8_va_mtl (AffectNet, Apache-2.0): 8 expression probabilities + valence
    (negative..positive) + arousal (calm/low-energy..animated), both roughly -1..1
  * OpenCV Zoo MobileFaceNet FER (RAF-DB): 7 expression labels, used as a second opinion

Every time a recognised face is seen (activity sampler, short high-res bursts it triggers, entry
scans, mood_check) one *observation* is logged: the frames of that moment averaged, with a
quality score (face size, how frontal, sharpness). Frames only count if the head faces the camera,
the person is not looking down (CLIP check), the main model is confident and both models agree on
positive / neutral / negative; other observations are logged but marked unusable. Answers give
three moods (not eight expressions) and describe valence / arousal against the person's own usual.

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
BASELINE_MIN_DAYS = 3     # days with usable readings needed before comparing with "usual"
BASELINE_MIN_HOURS = 12   # ... and hours with usable readings

# A frame only counts towards mood if all of these pass (added 2026-12-08: before, ~25% of the
# readings said "angry" and ~18% "sad", mostly from side views and looking down at a phone).
MIN_USABLE_QUALITY = 0.4  # observation quality
MAX_YAW = 0.3             # nose offset / eye distance; above this the head is turned away
MIN_CONF = 0.4            # main model's top expression probability
MAX_DOWN = 0.45           # CLIP "looking down" probability (see clipid.GAZE_PROMPTS)

# Three moods instead of eight expressions: single-frame "contempt" or "disgust" is noise.
MOOD3 = {"happy": "positive", "neutral": "neutral", "surprised": "neutral"}  # the rest: negative


def mood3(label: str) -> str:
    return MOOD3.get(label, "negative")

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
        # optional: head-and-shoulders crop -> {'camera','down','side': prob} (CLIP, set by server)
        self.gaze = None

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
        probs = _softmax(out[:8])
        fer_label = FER_LABELS[int(np.argmax(fer))]
        r = {
            "probs": probs,
            "valence": float(np.clip(out[8], -1, 1)),
            "arousal": float(np.clip(out[9], -1, 1)),
            "fer": fer_label,
            "quality": quality(bgr, face),
            "face_px": int(fw),
            "yaw": round(face_yaw(face), 2),
            "down": None,
            "mood3": mood3(EEL_LABELS[int(np.argmax(probs))]),
        }
        why = None
        if r["yaw"] > MAX_YAW:
            why = "turned away"
        elif float(probs.max()) < MIN_CONF:
            why = "unsure"
        elif r["mood3"] != mood3(fer_label):
            why = "models disagree"
        elif self.gaze is not None:  # slowest check (~100 ms) last
            try:
                r["down"] = float(self.gaze(face_crop(bgr, face))["down"])
                if r["down"] >= MAX_DOWN:
                    why = "looking down"
            except Exception as e:  # never lose a reading over the gaze check
                print(f"MOOD gaze error: {e!r}", flush=True)
        r["why_not"] = why
        return r


def face_yaw(face: np.ndarray) -> float:
    """How far the head is turned: nose offset from the eye midpoint / eye distance (0 = facing)."""
    re, le, nose = face[4:6], face[6:8], face[8:10]
    eye_dist = max(float(np.linalg.norm(le - re)), 1.0)
    return abs(float(nose[0] - (re[0] + le[0]) / 2)) / eye_dist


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
        # Only frames that passed every check count; if none did, the observation is still logged
        # (from all frames) but marked unusable, with the commonest reason.
        good = [r for r in results if r.get("why_not") is None]
        use = good or results
        qs = np.array([r["quality"] for r in use])
        wts = qs ** 2 + 1e-6
        probs = np.average([r["probs"] for r in use], axis=0, weights=wts)
        votes: dict[str, float] = defaultdict(float)
        m3: dict[str, float] = defaultdict(float)
        for r, wt in zip(use, wts):
            votes[r["fer"]] += wt
            m3[r["mood3"]] += wt
        now = _now()
        q_obs = round(float(np.max(qs)) * 0.7 + float(np.median(qs)) * 0.3, 3)
        why = None
        if not good:
            reasons: dict[str, int] = defaultdict(int)
            for r in results:
                reasons[r.get("why_not") or "?"] += 1
            why = max(reasons, key=reasons.get)
        elif q_obs < MIN_USABLE_QUALITY:
            why = "low quality"
        downs = [r["down"] for r in use if r.get("down") is not None]
        results = use
        obs = {
            "t": now.isoformat(timespec="seconds"),
            "who": name,
            "source": source,
            "frames": len(results),
            # trust grows with more good frames, but one great frame beats many poor ones
            "quality": q_obs,
            "face_px": int(max(r["face_px"] for r in results)),
            "valence": round(float(np.average([r["valence"] for r in results], weights=wts)), 3),
            "arousal": round(float(np.average([r["arousal"] for r in results], weights=wts)), 3),
            "probs": [round(float(p), 3) for p in probs],
            "fer": max(votes, key=votes.get),
            "mood3": max(m3, key=m3.get),
            "yaw": round(float(np.median([r.get("yaw", 0) for r in use])), 2),
            "down": round(max(downs), 3) if downs else None,
            "usable": why is None,
            "why_not": why,
        }
        with self.lock:
            with (READ_DIR / f"{now.date().isoformat()}.jsonl").open("a") as f:
                f.write(json.dumps(obs, separators=(",", ":")) + "\n")
            if best_frame is not None:
                self._maybe_save_photo(name, now, best_frame, best_face, float(qs.max()),
                                       obs["usable"])
            if time.time() - self.last_cleanup > 3600:
                self.last_cleanup = time.time()
                self._cleanup()
        return obs

    def _maybe_save_photo(self, name: str, now: datetime, bgr, face, q: float,
                          usable: bool = True) -> None:
        """Keeps the best photo per hour; one that counted for mood beats any that didn't."""
        day = PHOTO_DIR / now.date().isoformat()
        day.mkdir(exist_ok=True)
        index_path = day / "index.json"
        index = json.loads(index_path.read_text()) if index_path.exists() else {}
        key = f"{name}-{now.hour:02d}"
        old = index.get(key)
        if old is not None and (old.get("usable", False), old["quality"]) >= (usable, q):
            return
        cv2.imwrite(str(day / f"{key}.jpg"), face_crop(bgr, face), [cv2.IMWRITE_JPEG_QUALITY, 85])
        index[key] = {"quality": round(q, 3), "usable": usable, "t": now.isoformat(timespec="seconds")}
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


def is_usable(o: dict) -> bool:
    """Whether an observation counts for mood. Readings from before 2026-12-08 have no checks
    stored, so for them: decent quality, a confident main model and both models agreeing."""
    if "usable" in o:
        return bool(o["usable"])
    return (o["quality"] >= MIN_USABLE_QUALITY and max(o["probs"]) >= MIN_CONF
            and mood3(EEL_LABELS[int(np.argmax(o["probs"]))]) == mood3(o["fer"]))


def obs_mood3(o: dict) -> str:
    return o.get("mood3") or mood3(o["fer"])


def combine(obs: list[dict], time_weights: list[float] | None = None,
            base: dict | None = None) -> dict | None:
    """Quality-weighted summary of the usable observations, as three moods (positive / neutral /
    negative) plus valence and arousal, described against the person's usual when `base` is
    given (see baseline())."""
    good = [(o, (time_weights[i] if time_weights else 1.0))
            for i, o in enumerate(obs) if is_usable(o)]
    if not good:
        return None
    w = np.array([o["quality"] ** 2 * np.sqrt(min(o["frames"], 10)) * tw for o, tw in good])
    if w.sum() <= 0:
        return None
    v = float(np.average([o["valence"] for o, _ in good], weights=w))
    a = float(np.average([o["arousal"] for o, _ in good], weights=w))
    shares = {k: 0.0 for k in ("positive", "neutral", "negative")}
    for (o, _), wt in zip(good, w):
        shares[obs_mood3(o)] += float(wt)
    shares = {k: round(x / float(w.sum()), 2) for k, x in shares.items()}
    best_q = max(o["quality"] for o, _ in good)
    return {
        "mood": relative_words(v, a, base) if base else
                f"{mood_words(v, a)} (no personal baseline yet)",
        "moments": shares,
        "valence": round(v, 2),
        "arousal": round(a, 2),
        "observations": len(good),
        "best_quality": round(best_q, 2),
        "confidence": "good" if len(good) >= 3 else "fair" if len(good) == 2 else
                      "low (a single reading)",
        "_weight": float(w.sum()),
    }


def _clean(d: dict | None) -> dict | None:
    return None if d is None else {k: v for k, v in d.items() if not k.startswith("_")}


_baseline_cache: dict = {}


def baseline(name: str, day: date) -> dict | None:
    """The person's usual, from the BASELINE_DAYS days before `day`: mean and spread of their
    hourly valence / arousal, and their usual share of positive / neutral / negative moments.
    None until there are BASELINE_MIN_DAYS days and BASELINE_MIN_HOURS hours of usable readings."""
    key = (name, day.isoformat())
    if key in _baseline_cache:
        return _baseline_cache[key]
    hours, days = [], 0
    shares = {k: 0.0 for k in ("positive", "neutral", "negative")}
    for i in range(1, BASELINE_DAYS + 1):
        by_hour: dict[int, list[dict]] = defaultdict(list)
        for o in read_obs(day - timedelta(days=i), name):
            by_hour[o["_dt"].hour].append(o)
        n0 = len(hours)
        for obs in by_hour.values():
            c = combine(obs)
            if c:
                hours.append(c)
                for k in shares:
                    shares[k] += c["moments"][k]
        days += len(hours) > n0
    out = None
    if days >= BASELINE_MIN_DAYS and len(hours) >= BASELINE_MIN_HOURS:
        vs = np.array([h["valence"] for h in hours])
        ars = np.array([h["arousal"] for h in hours])
        out = {"days": days, "hours": len(hours),
               "valence": round(float(vs.mean()), 2), "valence_sd": round(float(vs.std()), 2),
               "arousal": round(float(ars.mean()), 2), "arousal_sd": round(float(ars.std()), 2),
               "moments": {k: round(x / len(hours), 2) for k, x in shares.items()}}
    if len(_baseline_cache) > 200:
        _baseline_cache.clear()
    _baseline_cache[key] = out
    return out


def relative_words(v: float, a: float, base: dict) -> str:
    """Valence / arousal described against the person's own usual (z-scores of hourly means)."""
    zv = (v - base["valence"]) / max(base["valence_sd"], 0.08)
    za = (a - base["arousal"]) / max(base["arousal_sd"], 0.08)
    parts = []
    if zv >= 1:
        parts.append("more positive than usual")
    elif zv <= -1:
        parts.append("less positive than usual")
    if za >= 1:
        parts.append("more animated than usual")
    elif za <= -1:
        parts.append("lower energy than usual")
    return ", ".join(parts) if parts else "about your usual"


def compare_to_usual(name: str, day: date, now: dict) -> dict:
    """A day, hour or moment (a combine() result) next to the person's usual."""
    base = baseline(name, day)
    if base is None:
        return {"status": f"building baseline: needs {BASELINE_MIN_DAYS} days and "
                          f"{BASELINE_MIN_HOURS} hours of usable readings"}
    notes = [relative_words(now["valence"], now["arousal"], base)]
    for k, word in (("positive", "positive"), ("negative", "negative")):
        diff = now["moments"][k] - base["moments"][k]
        if now["observations"] >= 3 and abs(diff) >= 0.15:
            notes.append(f"{'more' if diff > 0 else 'fewer'} {word} moments than usual")
    return {"usual": {k: base[k] for k in ("valence", "arousal", "moments")},
            "baseline_from": f"{base['hours']} hours over {base['days']} days",
            "summary": "; ".join(notes)}


def skipped(obs: list[dict]) -> dict:
    """Why readings were left out, e.g. {'looking down': 12, 'turned away': 3}."""
    out: dict[str, int] = defaultdict(int)
    for o in obs:
        if not is_usable(o):
            out[o.get("why_not") or "unsure or models disagree"] += 1
    return dict(out)


def day_summary(day: date, name: str) -> dict:
    obs = read_obs(day, name)
    base = baseline(name, day)
    overall = combine(obs, base=base)
    hours: dict[int, list[dict]] = defaultdict(list)
    for o in obs:
        hours[o["_dt"].hour].append(o)
    timeline = []
    for h in sorted(hours):
        c = combine(hours[h], base=base)
        if c:
            timeline.append({"hour": f"{h:02d}:00", "mood": c["mood"], "moments": c["moments"],
                             "valence": c["valence"], "arousal": c["arousal"],
                             "observations": c["observations"],
                             "photo": photo_for(day, name, h) is not None})
    return {
        "date": day.isoformat(),
        "name": name,
        "overall": _clean(overall),
        "compared_to_usual": compare_to_usual(name, day, overall) if overall else None,
        "by_hour": timeline,
        "readings_left_out": skipped(obs),
    }


def at_time(when: datetime, name: str, window_min: int = 45) -> dict:
    """Readings around a moment, weighted by quality and by closeness in time."""
    obs = [o for o in read_obs(when.date(), name)
           if abs((o["_dt"] - when).total_seconds()) <= window_min * 60]
    tw = [float(np.exp(-abs((o["_dt"] - when).total_seconds()) / (window_min * 30))) for o in obs]
    c = combine(obs, tw, base=baseline(name, when.date()))
    used = [o for o in obs if is_usable(o)]
    nearest = min(used, key=lambda o: abs((o["_dt"] - when).total_seconds()), default=None)
    return {
        "asked_for": when.isoformat(timespec="minutes"),
        "name": name,
        "window_minutes": window_min,
        "estimate": _clean(c),
        "nearest_usable_observation": nearest["t"] if nearest else None,
        "readings_left_out": skipped(obs),
        "observations_in_window": [
            {"t": o["t"], "source": o["source"], "quality": o["quality"],
             "mood": obs_mood3(o), "valence": o["valence"]}
            for o in sorted(used, key=lambda o: o["_dt"])][:20],
    }


def trend(name: str, days: int) -> list[dict]:
    out = []
    today = date.today()
    for i in range(days):
        d = today - timedelta(days=i)
        obs = read_obs(d, name)
        c = combine(obs, base=baseline(name, d))
        if c:
            out.append({"date": d.isoformat(), "mood": c["mood"], "moments": c["moments"],
                        "valence": c["valence"], "arousal": c["arousal"],
                        "observations": c["observations"], "left_out": len(obs) - c["observations"]})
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
        k = max(keys, key=lambda k: (index[k].get("usable", False), index[k]["quality"]))
    else:
        k = min(keys, key=lambda k: (abs(int(k.rsplit("-", 1)[1]) - near_hour),
                                     not index[k].get("usable", False), -index[k]["quality"]))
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


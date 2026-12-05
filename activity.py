"""Activity tracking: what is happening in the room over time.

A background sampler takes one camera reading every SAMPLE_SECONDS and stores only numbers
(no images) in samples/YYYY-MM-DD.jsonl:
  lux            camera's estimate of scene light (lights on / off)
  tv_*           brightness / detail / change inside the TV screen -> tv_on
  person_*       people found by the object detector; 'at_desk' = big person near the camera
  face           recognised name if a face was matched
  scene_change   how much the picture changed since the previous sample
  pir            PIR motion triggers since the previous sample

Activities are worked out at query time from the stored samples (so the rules can be re-tuned
and history re-interpreted): at_desk, watching_tv, in_room, sleeping, away.
Thresholds live in activity_config.json (created with defaults on first run).
"""

from __future__ import annotations

import json
import threading
import time
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SAMPLES_DIR = HERE / "samples"
CONFIG_FILE = HERE / "activity_config.json"
SAMPLES_DIR.mkdir(exist_ok=True)

DEFAULTS = {
    "sample_seconds": 30,
    "keep_days": 120,
    # TV screen box (normalised x0,y0,x1,y1); refreshed automatically when the detector sees the TV.
    "tv_box": [0.205, 0.329, 0.488, 0.688],
    # tv_on if screen changes between two frames 1.5 s apart, or is bright with detail.
    "tv_diff_on": 4.0,
    "tv_bright_ratio_on": 0.9,   # screen mean / whole-picture mean
    "tv_std_on": 30.0,
    # Lights: lux below this (and TV off) counts as dark.
    "lux_dark": 8.0,
    # Person counted as 'at desk' when its box reaches the bottom of the frame and is large.
    "desk_box_bottom": 0.9,
    "desk_box_area": 0.06,
    "scene_change_presence": 6.0,
    # Without any presence evidence for this long the room counts as empty.
    "away_after_minutes": 15,
    # Lights going off with someone present counts as sleep between these hours.
    "sleep_start_hour": 21,
    "sleep_end_hour": 11,
    # Smoothing / merging.
    "smooth_samples": 5,
    "min_segment_minutes": 3,
}

ACTIVITIES = ["at_desk", "watching_tv", "in_room", "sleeping", "away"]
ACTIVITY_INFO = {
    "at_desk": "person close to the camera at the desk",
    "watching_tv": "TV screen on and person not at the desk",
    "in_room": "someone present (PIR / camera movement / person seen) but not at desk or TV",
    "sleeping": "lights went off while someone was in the room, during sleep hours",
    "away": "no presence evidence for a while (lights may be on or off)",
}


def load_config() -> dict:
    cfg = dict(DEFAULTS)
    if CONFIG_FILE.exists():
        try:
            cfg.update(json.loads(CONFIG_FILE.read_text()))
        except Exception:
            pass
    else:
        CONFIG_FILE.write_text(json.dumps(DEFAULTS, indent=2))
    return cfg


def save_config(updates: dict) -> dict:
    cfg = load_config()
    unknown = [k for k in updates if k not in DEFAULTS]
    if unknown:
        raise ValueError(f"unknown settings: {unknown}; valid: {sorted(DEFAULTS)}")
    cfg.update(updates)
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2))
    return cfg


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


# ---------------------------------------------------------------- sampling

def _roi(img, box):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    # shrink 10% to stay inside the bezel
    dx, dy = (x1 - x0) * 0.1, (y1 - y0) * 0.1
    return img[int((y0 + dy) * h):int((y1 - dy) * h), int((x0 + dx) * w):int((x1 - dx) * w)]


class Sampler:
    def __init__(self, grab, motion, detector, faceid, on_face=None, on_people=None) -> None:
        """grab() -> (frame1_bgr, frame2_bgr, metadata) with frame2 ~1.5 s after frame1.
        on_face(frame, face_row, name) is called when a known face is recognised."""
        self.grab, self.motion, self.detector, self.faceid = grab, motion, detector, faceid
        self.on_face = on_face
        self.on_people = on_people  # on_people(frame, people_dets, face_label) when people are seen
        self.prev_small = None
        self.last_ts = time.time()
        self.last_ok = time.time()  # last successful sample, for the server watchdog
        self.last: dict | None = None
        self.last_clear_tv = False   # tv_on from the last reading where nobody blocked the TV
        self.errors = 0
        threading.Thread(target=self._loop, daemon=True, name="activity-sampler").start()

    def _loop(self) -> None:
        time.sleep(10)
        while True:
            cfg = load_config()
            t0 = time.time()
            try:
                s = self.sample(cfg)
                self._write(s)
                self.last = s
                self.last_ok = time.time()
            except Exception as e:
                self.errors += 1
                print(f"ACTIVITY sample error: {e!r}", flush=True)
            if int(t0) % 3600 < cfg["sample_seconds"]:
                self._cleanup(cfg)
            time.sleep(max(1.0, cfg["sample_seconds"] - (time.time() - t0)))

    def sample(self, cfg: dict) -> dict:
        f1, f2, meta = self.grab()
        ts = time.time()
        g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY)

        dets = self.detector.detect(f1)
        tvs = [d for d in dets if d["label"] == "tv" and d["score"] >= 0.5]
        if tvs:  # keep the TV box current in case the camera was nudged
            box = list(tvs[0]["box"])
            if any(abs(a - b) > 0.02 for a, b in zip(box, cfg["tv_box"])):
                save_config({"tv_box": box})
                cfg["tv_box"] = box
        r1, r2 = _roi(g1, cfg["tv_box"]), _roi(g2, cfg["tv_box"])
        frame_mean = float(g1.mean())
        tv_mean, tv_std = float(r1.mean()), float(r1.std())
        tv_diff = float(cv2.absdiff(r1, r2).mean())
        tv_ratio = tv_mean / max(frame_mean, 1.0)
        people = [d for d in dets if d["label"] == "person"]
        # someone moving in front of the TV makes the frame difference look like a lit screen,
        # so only trust the difference when no person covers part of the TV area
        tb = cfg["tv_box"]
        tv_area = max((tb[2] - tb[0]) * (tb[3] - tb[1]), 1e-6)
        occluded = max([max(0.0, min(tb[2], p["box"][2]) - max(tb[0], p["box"][0])) *
                        max(0.0, min(tb[3], p["box"][3]) - max(tb[1], p["box"][1])) / tv_area
                        for p in people] or [0.0])
        bright = tv_ratio >= cfg["tv_bright_ratio_on"] and tv_std >= cfg["tv_std_on"]
        if occluded < 0.1:
            tv_on = bright or tv_diff >= cfg["tv_diff_on"]
            self.last_clear_tv = tv_on
        else:
            # blocked (user sitting at the desk covers the TV corner): the box shows the
            # person, not the screen, so keep the last unblocked reading
            tv_on = self.last_clear_tv
        at_desk = any(p["box"][3] >= cfg["desk_box_bottom"] and
                      (p["box"][2] - p["box"][0]) * (p["box"][3] - p["box"][1]) >= cfg["desk_box_area"]
                      for p in people)

        face = None
        try:
            fdets = self.faceid.detect(f1)
            if len(fdets):
                name, _ = self.faceid.match(self.faceid.embed(f1, fdets[0]))
                face = name or "unknown"
                if name and self.on_face:
                    self.on_face(f1, fdets[0], name)
        except Exception as e:
            print(f"ACTIVITY face error: {e!r}", flush=True)

        if people and self.on_people:
            try:
                self.on_people(f1, people, face)
            except Exception as e:
                print(f"ACTIVITY on_people error: {e!r}", flush=True)

        small = cv2.resize(g1, (160, 90), interpolation=cv2.INTER_AREA)
        scene_change = None
        if self.prev_small is not None:
            # normalise brightness so auto-exposure changes don't count as movement
            a = small.astype(np.float32) * (self.prev_small.mean() / max(small.mean(), 1.0))
            scene_change = round(float(np.abs(a - self.prev_small).mean()), 2)
        self.prev_small = small.astype(np.float32)

        pir = sum(1 for ev in list(self.motion.events)
                  if ev["event"] == "motion_started"
                  and datetime.fromisoformat(ev["time"]).timestamp() > self.last_ts)
        pir_now = bool(self.motion.sensor.is_active)
        self.last_ts = ts

        lux = meta.get("Lux")
        return {
            "t": _iso(ts),
            "lux": round(float(lux), 1) if lux is not None else None,
            "exposure_us": meta.get("ExposureTime"),
            "gain": round(float(meta.get("AnalogueGain", 0)), 2),
            "frame_mean": round(frame_mean, 1),
            "tv_mean": round(tv_mean, 1), "tv_std": round(tv_std, 1),
            "tv_ratio": round(tv_ratio, 2), "tv_diff": round(tv_diff, 2), "tv_occluded": round(occluded, 2), "tv_on": bool(tv_on),
            "people": len(people),
            "person_boxes": [p["box"] for p in people[:4]],
            "at_desk": bool(at_desk),
            "face": face,
            "scene_change": scene_change,
            "pir": pir + (1 if pir_now and pir == 0 else 0),
        }

    def _write(self, s: dict) -> None:
        path = SAMPLES_DIR / f"{s['t'][:10]}.jsonl"
        with path.open("a") as f:
            f.write(json.dumps(s, separators=(",", ":")) + "\n")

    def _cleanup(self, cfg: dict) -> None:
        cutoff = (date.today() - timedelta(days=cfg["keep_days"])).isoformat()
        for p in SAMPLES_DIR.glob("*.jsonl"):
            if p.stem < cutoff:
                p.unlink(missing_ok=True)


# ---------------------------------------------------------------- interpretation

def read_samples(start: datetime, end: datetime) -> list[dict]:
    out = []
    d = start.date()
    while d <= end.date():
        p = SAMPLES_DIR / f"{d.isoformat()}.jsonl"
        if p.exists():
            for line in p.read_text().splitlines():
                try:
                    s = json.loads(line)
                except ValueError:
                    continue
                ts = datetime.fromisoformat(s["t"])
                if start <= ts <= end:
                    s["_ts"] = ts.timestamp()
                    out.append(s)
        d += timedelta(days=1)
    return out


def _in_sleep_hours(ts: float, cfg: dict) -> bool:
    h = datetime.fromtimestamp(ts).hour
    a, b = cfg["sleep_start_hour"], cfg["sleep_end_hour"]
    return (h >= a or h < b) if a > b else (a <= h < b)


def label_samples(samples: list[dict], cfg: dict) -> list[str]:
    """Raw per-sample activity using a little memory of the recent past."""
    labels: list[str] = []
    last_presence = None
    prev = "away"
    for s in samples:
        ts = s["_ts"]
        dark = (s.get("lux") is not None and s["lux"] < cfg["lux_dark"]) and not s["tv_on"]
        presence = (s["people"] > 0 or s.get("pir", 0) > 0 or s.get("face") or
                    (s.get("scene_change") or 0) >= cfg["scene_change_presence"])
        if presence:
            last_presence = ts
        recent = last_presence is not None and ts - last_presence <= cfg["away_after_minutes"] * 60

        if s["at_desk"]:
            lab = "at_desk"
        elif s["tv_on"]:
            lab = "watching_tv"
        elif dark:
            if prev == "sleeping":
                lab = "sleeping"  # stays asleep (movement in bed included) until lights come on
            elif prev != "away" and _in_sleep_hours(ts, cfg):
                lab = "sleeping"  # lights went off while someone was here
            elif recent:
                lab = "in_room"
            else:
                lab = "away"
        elif recent:
            lab = "in_room"
        else:
            lab = "away"
        labels.append(lab)
        prev = lab
    return labels


def smooth(labels: list[str], k: int) -> list[str]:
    if k <= 1 or len(labels) < 3:
        return labels
    half = k // 2
    out = []
    for i in range(len(labels)):
        win = labels[max(0, i - half): i + half + 1]
        c = Counter(win).most_common()
        top = c[0][1]
        # ties keep the current label
        out.append(labels[i] if Counter(win)[labels[i]] == top else c[0][0])
    return out


def segments(samples: list[dict], cfg: dict | None = None) -> list[dict]:
    cfg = cfg or load_config()
    if not samples:
        return []
    labels = smooth(label_samples(samples, cfg), cfg["smooth_samples"])
    gap = cfg["sample_seconds"] * 6  # missing data (server down) splits segments
    segs: list[dict] = []
    for s, lab in zip(samples, labels):
        ts = s["_ts"]
        if segs and segs[-1]["activity"] == lab and ts - segs[-1]["_end"] <= gap:
            seg = segs[-1]
        else:
            if segs and ts - segs[-1]["_end"] > gap:
                segs.append({"activity": "no_data", "_start": segs[-1]["_end"], "_end": ts,
                             "_n": 0, "_faces": Counter(), "_tv": 0, "_dark": 0})
            seg = {"activity": lab, "_start": ts, "_end": ts, "_n": 0, "_faces": Counter(),
                   "_tv": 0, "_dark": 0}
            segs.append(seg)
        seg["_end"] = ts
        seg["_n"] += 1
        if s.get("face") and s["face"] != "unknown":
            seg["_faces"][s["face"]] += 1
        seg["_tv"] += s["tv_on"]
        seg["_dark"] += bool(s.get("lux") is not None and s["lux"] < cfg["lux_dark"])

    # extend each segment to the start of the next so durations add up
    for a, b in zip(segs, segs[1:]):
        if a["activity"] != "no_data" and b["activity"] != "no_data":
            a["_end"] = b["_start"]

    # fold very short segments into the previous one
    merged: list[dict] = []
    for seg in segs:
        short = seg["_end"] - seg["_start"] < cfg["min_segment_minutes"] * 60
        if merged and (seg["activity"] == merged[-1]["activity"] or
                       (short and seg["activity"] != "no_data" and merged[-1]["activity"] != "no_data")):
            m = merged[-1]
            m["_end"] = seg["_end"]
            m["_n"] += seg["_n"]
            m["_faces"].update(seg["_faces"])
            m["_tv"] += seg["_tv"]
            m["_dark"] += seg["_dark"]
        else:
            merged.append(seg)

    out = []
    for seg in merged:
        n = max(seg["_n"], 1)
        d = {"activity": seg["activity"], "from": _iso(seg["_start"]), "to": _iso(seg["_end"]),
             "minutes": round((seg["_end"] - seg["_start"]) / 60, 1)}
        if seg["_faces"]:
            d["recognised"] = [f for f, _ in seg["_faces"].most_common(3)]
        if seg["activity"] != "no_data":
            d["tv_on_pct"] = round(100 * seg["_tv"] / n)
            d["lights_off_pct"] = round(100 * seg["_dark"] / n)
        out.append(d)
    return out


def summarize(segs: list[dict]) -> dict:
    by_day: dict[str, Counter] = {}
    for seg in segs:
        # split segments across midnight
        a = datetime.fromisoformat(seg["from"])
        b = datetime.fromisoformat(seg["to"])
        while a < b:
            nxt = min(b, datetime.combine(a.date() + timedelta(days=1), datetime.min.time(), a.tzinfo))
            by_day.setdefault(a.date().isoformat(), Counter())[seg["activity"]] += (nxt - a).total_seconds() / 3600
            a = nxt
    days = {d: {k: round(v, 2) for k, v in sorted(c.items(), key=lambda kv: -kv[1])}
            for d, c in sorted(by_day.items())}
    total = Counter()
    for c in by_day.values():
        total.update(c)
    return {"hours_by_day": days, "hours_total": {k: round(v, 2) for k, v in total.most_common()}}

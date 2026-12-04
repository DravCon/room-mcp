"""Hand-gesture control (OpenCV Zoo MediaPipe palm detector + 21-point hand landmarks, via cv2.dnn).

Static gestures only, held still for HOLD_SECONDS:
  open_palm   -> pause / resume
  thumbs_up   -> volume up
  thumbs_down -> volume down
  victory     -> next track
'fist' and 'pointing' are recognised but do nothing (logged, so the rules can be checked).

The models and mp_palmdet.py / mp_handpose.py are from opencv_zoo (Apache-2.0,
LICENSE-opencv-zoo-mediapipe.txt).
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

try:
    import onnxruntime as ort
except Exception:  # fall back to cv2.dnn
    ort = None

from mp_handpose import MPHandPose
from mp_palmdet import MPPalmDet

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "models" / "hand"

# held thumbs up / down keep stepping the volume, one step per REPEAT_SECONDS
REPEAT = {"thumbs_up", "thumbs_down"}
REPEAT_SECONDS = 1.0

ACTIONS = {"open_palm": "pause_resume", "thumbs_up": "volume_up",
           "thumbs_down": "volume_down", "victory": "next"}

# open palm / victory only count with the fingers pointing up (hand raised), not hanging down
UPRIGHT_MAX_DEG = 60

# landmark ids
WRIST = 0
FINGERS = {  # name: (mcp, pip, dip, tip)
    "index": (5, 6, 7, 8), "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16), "pinky": (17, 18, 19, 20)}
THUMB = (1, 2, 3, 4)  # cmc, mcp, ip, tip


def _angle(v1, v2) -> float:
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n == 0:
        return 180.0
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / n, -1, 1))))


def finger_states(lm: np.ndarray) -> dict:
    """'ext' / 'curl' / '?' per finger from 2-D landmarks (21x2)."""
    out = {}
    w = lm[WRIST]
    for name, (mcp, pip, dip, tip) in FINGERS.items():
        bend = _angle(lm[pip] - lm[mcp], lm[tip] - lm[pip])  # 0 = straight
        reach = np.linalg.norm(lm[tip] - w) / max(np.linalg.norm(lm[pip] - w), 1e-6)
        if bend < 35 and reach > 1.15:
            out[name] = "ext"
        elif bend > 75 or reach < 0.95:
            out[name] = "curl"
        else:
            out[name] = "?"
    cmc, mcp, ip, tip = THUMB
    tbend = _angle(lm[mcp] - lm[cmc], lm[tip] - lm[mcp])
    # thumb is out if straight-ish and its tip is away from the index knuckle
    hand = np.linalg.norm(lm[9] - w)
    away = np.linalg.norm(lm[tip] - lm[5]) / max(hand, 1e-6)
    out["thumb"] = "ext" if tbend < 40 and away > 0.55 else ("curl" if away < 0.4 else "?")
    return out


def classify(lm: np.ndarray) -> tuple[str | None, dict]:
    s = finger_states(lm)
    four = [s[f] for f in ("index", "middle", "ring", "pinky")]
    info = {"fingers": s}
    # wrist -> middle knuckle vs straight up; a relaxed hand hanging at your side points down
    tilt = _angle(lm[9] - lm[WRIST], np.array([0.0, -1.0]))
    info["hand_angle_from_up"] = round(tilt)
    raised = tilt < UPRIGHT_MAX_DEG
    if all(x == "ext" for x in four) and s["thumb"] == "ext":
        return ("open_palm" if raised else None), info
    if s["index"] == "ext" and s["middle"] == "ext" and s["ring"] == "curl" and s["pinky"] == "curl":
        return ("victory" if raised else None), info
    if s["thumb"] == "ext" and all(x == "curl" for x in four):
        # direction of the thumb in the image (y grows downwards)
        v = lm[THUMB[3]] - lm[THUMB[1]]
        up = _angle(v, np.array([0.0, -1.0]))
        info["thumb_angle_from_up"] = round(up)
        if up < 55:
            return "thumbs_up", info
        if up > 125:
            return "thumbs_down", info
        return None, info
    if all(x == "curl" for x in four) and s["thumb"] != "ext":
        return "fist", info
    if s["index"] == "ext" and all(s[f] == "curl" for f in ("middle", "ring", "pinky")):
        return "pointing", info
    return None, info


class OrtNet:
    """Stands in for a cv2.dnn net (setInput / forward / getUnconnectedOutLayersNames) using
    onnxruntime, which is ~1.7x faster here with 2 threads."""

    def __init__(self, path: str, threads: int = 2) -> None:
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.inp = self.s.get_inputs()[0].name
        self.names = [o.name for o in self.s.get_outputs()]
        self.x = None

    def setInput(self, x):
        self.x = x

    def getUnconnectedOutLayersNames(self):
        return tuple(self.names)

    def forward(self, names=None):
        out = dict(zip(self.names, self.s.run(None, {self.inp: self.x})))
        return [out[n] for n in (names or self.names)]


PALM_IDS = [0, 5, 9, 13, 17, 1, 2]  # hand landmarks that match the palm detector's 7 keypoints


class HandGestures:
    def __init__(self, palm_score: float = 0.6, hand_conf: float = 0.8, threads: int = 2) -> None:
        palm_path = str(MODEL_DIR / "palm_detection_mediapipe_2023feb.onnx")
        pose_path = str(MODEL_DIR / "handpose_estimation_mediapipe_2023feb.onnx")
        self.palm = MPPalmDet(palm_path, nmsThreshold=0.3, scoreThreshold=palm_score)
        self.pose = MPHandPose(pose_path, confThreshold=hand_conf)
        if ort is not None:
            self.palm.model = OrtNet(palm_path, threads)
            self.pose.model = OrtNet(pose_path, threads)
        self.tracked: list = []  # pseudo-palms from the last frame's hands (MediaPipe-style tracking)

    def detect(self, bgr: np.ndarray, max_hands: int = 2, tiles: bool = False) -> list[dict]:
        """Hands in a BGR frame. Hands found last frame are followed from their landmarks; the
        palm detector (192x192 input) runs only when nothing is being followed. tiles=True also
        searches two square halves of a wide frame, for small (distant) hands."""
        palms = self.tracked
        if not palms:
            h, w = bgr.shape[:2]
            parts = [(0, bgr)]
            if tiles and w > h * 1.2:
                parts += [(0, bgr[:, :h]), (w - h, bgr[:, w - h:])]
            palms = []
            for x0, part in parts:
                for p in self.palm.infer(part):
                    p = p.copy()
                    p[0:18:2] += x0  # box x1,x2 and 7 landmark x's
                    palms.append(p)
            palms = self._dedupe(palms)[:max_hands]
        hands, self.tracked = [], []
        for p in palms:
            r = self.pose.infer(bgr, p)
            if r is None:
                continue
            pts = r[4:67].reshape(21, 3)[PALM_IDS, :2]
            self.tracked.append(np.r_[pts.min(0), pts.max(0), pts.reshape(-1), 1.0])
            lm = r[4:67].reshape(21, 3)[:, :2]
            g, info = classify(lm)
            box = r[0:4]
            hands.append({"gesture": g, "conf": round(float(r[131]), 3),
                          "palm_score": round(float(p[18]), 3),
                          "handedness": "right" if r[130] > 0.5 else "left",
                          "box": [round(float(v), 1) for v in box],
                          "size_px": round(float(np.linalg.norm(lm[9] - lm[0])), 1),
                          "landmarks": lm, "tracked": len(p) == 19 and p[18] == 1.0, **info})
        return hands

    @staticmethod
    def _dedupe(palms: list) -> list:
        """Drop palms found in both tiles (centre within half a palm of a stronger one)."""
        palms = sorted(palms, key=lambda p: -p[18])
        keep = []
        for p in palms:
            c = np.array([(p[0] + p[2]) / 2, (p[1] + p[3]) / 2])
            size = max(p[2] - p[0], p[3] - p[1])
            if all(np.linalg.norm(c - np.array([(k[0] + k[2]) / 2, (k[1] + k[3]) / 2])) > size / 2
                   for k in keep):
                keep.append(p)
        return keep


class HoldTracker:
    """Turns per-frame gestures into one event when the same gesture is held for HOLD_SECONDS,
    then stays quiet for COOLDOWN seconds (and until the hand changes or leaves).
    REPEAT gestures (volume) fire again every REPEAT_SECONDS while still held."""

    def __init__(self, hold_seconds: float = 0.6, min_frames: int = 4, max_gap: float = 0.6,
                 cooldown: float = 3.0, agree: float = 0.75) -> None:
        self.hold, self.min_frames, self.max_gap, self.cooldown, self.agree = (
            hold_seconds, min_frames, max_gap, cooldown, agree)
        self.hist: list[tuple[float, str]] = []  # recent (time, gesture) of readable frames
        self.cur, self.since, self.last_seen = None, 0.0, 0.0
        self.fired_at, self.fired_gesture, self.last_fired = 0.0, None, None

    def update(self, gesture: str | None, now: float | None = None) -> str | None:
        """Majority vote over the last ~hold seconds, so one misread frame (a thumb dipping
        into 'fist') doesn't restart the count. Unreadable frames (None) are skipped."""
        now = now or time.time()
        if self.hist and now - self.hist[-1][0] > self.max_gap:
            self.hist.clear()  # hand left or went unreadable for a while
            self.fired_gesture = None
        if gesture is None:
            return None
        self.last_seen = now
        self.hist.append((now, gesture))
        self.hist = [(t, g) for t, g in self.hist if now - t <= self.hold + 0.4]
        votes = [g for _, g in self.hist]
        top = max(set(votes), key=votes.count)
        if top != self.cur:
            self.cur, self.since = top, now
        if self.fired_gesture and top != self.fired_gesture:
            self.fired_gesture = None  # hand changed: re-arm
        mine = [t for t, g in self.hist if g == top]
        steady = (top in ACTIONS and len(mine) >= self.min_frames and len(mine) / len(votes) >= self.agree
                  and mine[-1] - mine[0] >= self.hold * 0.85)
        # up <-> down switches only need REPEAT_SECONDS, so an overshoot is quick to correct
        gap = REPEAT_SECONDS if (top in REPEAT and self.last_fired in REPEAT) else self.cooldown
        if steady and self.fired_gesture != top and now - self.fired_at >= gap:
            self.last_fired = top
            self.fired_at, self.fired_gesture = now, top
            return top
        if steady and self.fired_gesture == top and top in REPEAT and now - self.fired_at >= REPEAT_SECONDS:
            self.fired_at = now  # still held: step again
            return top
        return None

    def held(self, now: float | None = None) -> float:
        now = now or time.time()
        return now - self.since if self.cur else 0.0


def draw(bgr: np.ndarray, hands: list[dict]) -> np.ndarray:
    out = bgr.copy()
    for hnd in hands:
        lm = hnd["landmarks"].astype(int)
        for a, b in [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
                     (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
                     (17, 18), (18, 19), (19, 20)]:
            cv2.line(out, tuple(lm[a]), tuple(lm[b]), (0, 255, 0), 2)
        x1, y1 = int(hnd["box"][0]), int(hnd["box"][1])
        cv2.putText(out, str(hnd["gesture"]), (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 255), 2)
    return out

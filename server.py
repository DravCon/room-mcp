"""Room MCP server: exposes the Pi camera and PIR motion sensor over MCP (streamable HTTP).

Served at /<ROOM_MCP_SECRET>/mcp on 127.0.0.1; a Cloudflare tunnel publishes it.

Entry log: when the PIR fires after the room has been quiet for ENTRY_QUIET_SECONDS, the
camera scans for faces for up to ENTRY_SCAN_SECONDS and logs who entered (entries.jsonl),
with one snapshot per entry (snapshots/, capped at 40).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import threading
import time
from collections import Counter, deque
from datetime import datetime, timedelta
from pathlib import Path

import anyio
from gpiozero import DigitalInputDevice
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from picamera2 import Picamera2
from starlette.requests import Request
from starlette.responses import PlainTextResponse

import activity as A
import detect as D
import faces as F
import mood as M
import music as MU
import spotify_ctl as SP

HERE = Path(__file__).resolve().parent


def load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


load_env(HERE / ".env")
SECRET = os.environ["ROOM_MCP_SECRET"]
PORT = int(os.environ.get("ROOM_MCP_PORT", "8765"))
PUBLIC_HOST = os.environ.get("ROOM_MCP_HOSTNAME", "room.evision9.com")
PIR_GPIO = int(os.environ.get("ROOM_MCP_PIR_GPIO", "17"))
# Motion after this many seconds of no motion counts as someone entering.
ENTRY_QUIET_SECONDS = int(os.environ.get("ROOM_MCP_ENTRY_QUIET_SECONDS", "600"))
# camera arrivals: a person on camera after this long with nobody on camera counts as walking in
# (shorter than the PIR rule because the PIR false-fires; user chose 5 min on 2026-12-04)
CAMERA_VISIT_GAP_SECONDS = int(os.environ.get("ROOM_MCP_CAMERA_VISIT_GAP_SECONDS", "300"))
ENTRY_SCAN_SECONDS = int(os.environ.get("ROOM_MCP_ENTRY_SCAN_SECONDS", "20"))
MATCH_THRESHOLD = float(os.environ.get("ROOM_MCP_MATCH_THRESHOLD", "0.40"))
# Local vision model (Ollama) used to describe people who are not recognised.
OLLAMA_URL = os.environ.get("ROOM_MCP_OLLAMA_URL", "http://127.0.0.1:11434")
DESCRIBE_MODEL = os.environ.get("ROOM_MCP_DESCRIBE_MODEL", "qwen2.5vl:3b")
# On the Pi CPU qwen2.5vl takes ~3-5 min per image, so entries get the description later.
DESCRIBE_TIMEOUT = int(os.environ.get("ROOM_MCP_DESCRIBE_TIMEOUT", "600"))
DESCRIBE_MAX_SIDE = int(os.environ.get("ROOM_MCP_DESCRIBE_MAX_SIDE", "512"))


def now_iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(ts if ts is not None else time.time()).astimezone().isoformat(timespec="seconds")


# ---------------------------------------------------------------- motion (PIR)

# IMX708: the 1536x864 sensor mode (picked by default for 720p video) is a centre crop;
# 2304x1296 is 2x2-binned full field of view, so force it for scans/samples.
FULL_FOV_RAW = {"size": (2304, 1296)}

class Motion:
    def __init__(self, gpio: int) -> None:
        self.events: deque[dict] = deque(maxlen=500)
        self.cond = threading.Condition()
        self.last_start: float | None = None
        self.last_end: float | None = None
        self.listeners: list = []  # called with (start_ts, quiet_seconds_before or None)
        self.sensor = DigitalInputDevice(gpio, pull_up=False)
        self.sensor.when_activated = self._on_start
        self.sensor.when_deactivated = self._on_end
        if self.sensor.is_active:
            self._on_start()

    def _on_start(self) -> None:
        with self.cond:
            t = time.time()
            quiet = (t - self.last_end) if self.last_end else None
            self.last_start = t
            self.events.append({"event": "motion_started", "time": now_iso(t)})
            self.cond.notify_all()
        for fn in self.listeners:
            fn(t, quiet)

    def _on_end(self) -> None:
        with self.cond:
            self.last_end = time.time()
            ev = {"event": "motion_ended", "time": now_iso(self.last_end)}
            if self.last_start:
                ev["duration_seconds"] = round(self.last_end - self.last_start, 1)
            self.events.append(ev)

    def status(self) -> dict:
        t = time.time()
        return {
            "motion_detected_now": bool(self.sensor.is_active),
            "last_motion_started": now_iso(self.last_start) if self.last_start else None,
            "last_motion_ended": now_iso(self.last_end) if self.last_end else None,
            "seconds_since_last_motion": round(t - self.last_start) if self.last_start else None,
            "events_recorded_since_server_start": len(self.events),
            "checked_at": now_iso(t),
        }

    def periods(self, merge_gap: float) -> list[dict]:
        """Merge raw start/end pulses into activity periods separated by > merge_gap seconds."""
        out: list[dict] = []
        start = end = None
        pulses = 0
        for ev in list(self.events):
            ts = datetime.fromisoformat(ev["time"]).timestamp()
            if ev["event"] == "motion_started":
                if start is not None and end is not None and ts - end > merge_gap:
                    out.append((start, end, pulses))
                    start, pulses = None, 0
                if start is None:
                    start = ts
                pulses += 1
                end = ts
            else:
                end = ts
        if start is not None:
            out.append((start, end, pulses))
        return [{"from": now_iso(s), "to": now_iso(e), "duration_seconds": round(e - s),
                 "pir_triggers": n} for s, e, n in reversed(out)]

    def wait(self, timeout: float) -> bool:
        with self.cond:
            if self.sensor.is_active:
                return True
            start = self.last_start
            return self.cond.wait_for(lambda: self.last_start != start, timeout=timeout)


# ---------------------------------------------------------------- camera

CAPTURE_TIMEOUT = 10  # seconds to wait for one frame before treating the camera as hung
RESOLUTIONS = {"low": (1280, 720), "medium": (2304, 1296), "high": (4608, 2592)}


class Camera:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.cam: Picamera2 | None = None
        self.waiters = 0  # threads waiting for the camera; background streams give way to them

    @contextlib.contextmanager
    def _claim(self):
        self.waiters += 1
        try:
            self.lock.acquire()
        finally:
            self.waiters -= 1
        try:
            yield
        finally:
            self.lock.release()

    def _open(self) -> Picamera2:
        if self.cam is None:
            self.cam = Picamera2()
        return self.cam

    def _reset(self, why: str) -> None:
        """Drop a camera that stopped delivering frames (seen 2026-12-05 during an undervoltage dip:
        capture_array waited forever holding the lock, freezing samples, entries and gestures).
        stop/close can hang too, so they run in a helper thread; the process watchdog covers the rest."""
        print(f"CAMERA reset: {why}", flush=True)
        cam, self.cam = self.cam, None
        if cam is not None:
            def _close():
                try:
                    cam.stop()
                except Exception:
                    pass
                try:
                    cam.close()
                except Exception:
                    pass
            t = threading.Thread(target=_close, daemon=True, name="camera-close")
            t.start()
            t.join(15)

    def _stop(self, cam: Picamera2) -> None:
        """For `finally:` after streaming: stop normally, or reset if a capture timed out."""
        if isinstance(sys.exc_info()[1], TimeoutError):
            self._reset(f"no frame within {CAPTURE_TIMEOUT} s")
        else:
            cam.stop()

    def info(self) -> dict:
        with self._claim():
            cams = Picamera2.global_camera_info()
            cam = self._open()
            props = cam.camera_properties
            return {
                "cameras": cams,
                "model": props.get("Model"),
                "pixel_array_size": props.get("PixelArraySize"),
                "sensor_modes": [
                    {"size": m["size"], "fps": round(m["fps"], 1), "bit_depth": m["bit_depth"]}
                    for m in cam.sensor_modes
                ],
                "resolutions_available": {k: f"{w}x{h}" for k, (w, h) in RESOLUTIONS.items()},
            }

    def capture_jpeg(self, resolution: str, autofocus: bool) -> bytes:
        size = RESOLUTIONS[resolution]
        with self._claim():
            cam = self._open()
            cam.configure(cam.create_still_configuration(main={"size": size}))
            cam.options["quality"] = 85
            cam.start()
            try:
                time.sleep(1.0)  # let auto-exposure / white balance settle
                if autofocus and "AfMode" in cam.camera_controls:
                    cam.autofocus_cycle(wait=CAPTURE_TIMEOUT)
                buf = io.BytesIO()
                cam.capture_file(buf, format="jpeg", wait=CAPTURE_TIMEOUT)
                return buf.getvalue()
            finally:
                self._stop(cam)

    def scan(self, seconds: float, fps: float, on_frame, size: tuple[int, int] = (1280, 720),
             background: bool = False) -> None:
        """Stream BGR frames to on_frame(frame) until it returns True or time runs out.
        background=True: stop as soon as another user is waiting for the camera."""
        with (self.lock if background else self._claim()):
            cam = self._open()
            cam.configure(cam.create_video_configuration(main={"size": size, "format": "RGB888"}, raw=FULL_FOV_RAW))
            cam.start()
            try:
                if "AfMode" in cam.camera_controls:
                    cam.set_controls({"AfMode": 2})  # continuous autofocus
                time.sleep(0.4)
                end = time.time() + seconds
                while time.time() < end:
                    if background and self.waiters:
                        break
                    t0 = time.time()
                    if on_frame(cam.capture_array("main", wait=CAPTURE_TIMEOUT)):
                        break
                    time.sleep(max(0.0, 1 / fps - (time.time() - t0)))
            finally:
                self._stop(cam)


    def grab_pair(self, gap: float = 1.5):
        """Two 1280x720 BGR frames `gap` seconds apart plus the first frame's metadata (Lux etc.)."""
        with self._claim():
            cam = self._open()
            cam.configure(cam.create_video_configuration(main={"size": (1280, 720), "format": "RGB888"}, raw=FULL_FOV_RAW))
            cam.start()
            try:
                time.sleep(1.2)  # let auto-exposure settle
                req = cam.capture_request(wait=CAPTURE_TIMEOUT)
                try:
                    f1 = req.make_array("main")
                    meta = req.get_metadata()
                finally:
                    req.release()
                time.sleep(gap)
                f2 = cam.capture_array("main", wait=CAPTURE_TIMEOUT)
                return f1, f2, meta
            finally:
                self._stop(cam)


motion = Motion(PIR_GPIO)
camera = Camera()
faceid = F.FaceID(threshold=MATCH_THRESHOLD)
moodmodel = M.MoodModel()
moodlog = M.MoodLog()


# ---------------------------------------------------------------- who is there

def identify(seconds: float, stop_early: bool = True, describe: bool = True,
             mood_source: str = "entry"):
    """Scan the camera for faces; return (summary, best annotated frame or last frame, describe_img).

    describe_img is set when nobody was recognised (stranger, or a person whose face wasn't seen):
    a crop of the clearest stranger, or the last frame. If describe is set, the local vision model
    is run on it right away (slow: minutes) and the result put in summary["description"]."""
    hits: Counter[str] = Counter()
    best_scores: dict[str, float] = {}
    unknown_frames = 0
    frames = 0
    face_frames = 0
    state: dict = {"best": None, "best_rank": (-1, -1.0), "last": None,
                   "unknown_raw": None, "unknown_box": None, "unknown_area": 0.0}
    moods = M.Collector()

    def on_frame(frame) -> bool:
        nonlocal unknown_frames, frames, face_frames
        frames += 1
        state["last"] = frame
        dets = faceid.detect(frame)
        if len(dets) == 0:
            return False
        face_frames += 1
        labelled = []
        known_here = 0
        for face in dets[:5]:
            name, score = faceid.match(faceid.embed(frame, face))
            if name:
                hits[name] += 1
                if face[2] >= M.MIN_FACE_PX:
                    try:
                        moods.add(name, moodmodel.analyze(frame, face), frame, face)
                    except Exception as e:
                        print(f"MOOD analyze error: {e!r}", flush=True)
                best_scores[name] = max(score, best_scores.get(name, -1))
                known_here += 1
                labelled.append((face, f"{name} {score:.2f}"))
            else:
                unknown_frames += 1
                labelled.append((face, f"unknown {score:.2f}"))
                area = float(face[2] * face[3])
                if area > state["unknown_area"]:  # keep the clearest stranger for describing
                    state.update(unknown_raw=frame, unknown_box=face[:4].copy(), unknown_area=area)
        rank = (known_here, float(dets[0][2] * dets[0][3]))
        if rank > state["best_rank"]:
            state["best_rank"] = rank
            state["best"] = F.annotate(frame, labelled)
        # Done once someone is recognised in 2 frames and no strangers are in view.
        return stop_early and any(c >= 2 for c in hits.values()) and unknown_frames == 0

    camera.scan(seconds, 4, on_frame)
    try:
        moods.flush(moodlog, mood_source)
    except Exception as e:
        print(f"MOOD log error: {e!r}", flush=True)
    people = sorted(hits, key=lambda n: -hits[n])
    if people:
        verdict = ", ".join(people) + (" + unknown person" if unknown_frames >= 2 else "")
    elif unknown_frames:
        verdict = "unknown person"
    else:
        verdict = "nobody seen by camera"
    summary = {
        "who": verdict,
        "recognised": {n: {"frames": hits[n], "best_score": best_scores[n]} for n in people},
        "unknown_face_detections": unknown_frames,
        "frames_scanned": frames,
        "frames_with_faces": face_frames,
    }
    img = None
    if (unknown_frames or not people) and state["last"] is not None:
        if state["unknown_raw"] is not None:
            img = person_crop(state["unknown_raw"], state["unknown_box"])
        else:
            img = state["last"]
        if describe:
            summary["description"] = describe_person(img)
    return summary, state["best"] if state["best"] is not None else state["last"], img


def person_crop(frame, box):
    """Crop around a face, extended to include hair, shoulders and upper clothing."""
    h, w = frame.shape[:2]
    x, y, fw, fh = (int(v) for v in box)
    x0, x1 = max(0, x - fw * 2), min(w, x + fw * 3)
    y0, y1 = max(0, y - fh), min(h, y + fh * 5)
    return frame[y0:y1, x0:x1]


DESCRIBE_PROMPT = (
    "Describe the main person in this photo in one short phrase: approximate age group, "
    "gender, hair, and clothing. Example: 'young girl with short black hair in a red t-shirt'. "
    "If there is no person in the photo, answer exactly: no person visible."
)


def describe_person(bgr) -> str:
    """One-line description from the local Ollama vision model; never raises."""
    import base64, json, urllib.request
    try:
        h, w = bgr.shape[:2]
        if max(h, w) > DESCRIBE_MAX_SIDE:  # smaller image = faster on the Pi CPU
            k = DESCRIBE_MAX_SIDE / max(h, w)
            bgr = F.cv2.resize(bgr, (max(1, int(w * k)), max(1, int(h * k))), interpolation=F.cv2.INTER_AREA)
        body = json.dumps({
            "model": DESCRIBE_MODEL, "prompt": DESCRIBE_PROMPT, "stream": False,
            "images": [base64.b64encode(F.to_jpeg(bgr, 90)).decode()],
            "options": {"temperature": 0.1, "num_predict": 60},
        }).encode()
        req = urllib.request.Request(f"{OLLAMA_URL}/api/generate", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=DESCRIBE_TIMEOUT) as r:
            text = json.load(r).get("response", "").strip()
        return " ".join(text.split())[:200] or "(no description)"
    except Exception as e:
        return f"(description unavailable: {type(e).__name__})"


class EntryWatcher:
    def __init__(self) -> None:
        self.busy = threading.Lock()
        self.describing = threading.Lock()  # one slow description at a time
        motion.listeners.append(self._on_motion)

    def _on_motion(self, ts: float, quiet: float | None) -> None:
        if quiet is not None and quiet < ENTRY_QUIET_SECONDS:
            return  # someone is already in the room; just continued motion
        if not self.busy.acquire(blocking=False):
            return
        threading.Thread(target=self._run, args=(ts, quiet), daemon=True).start()

    def _run(self, ts: float, quiet: float | None) -> None:
        try:
            summary, frame, img = identify(ENTRY_SCAN_SECONDS, describe=False)
            if img is not None:
                summary["description"] = "(pending: describing, takes a few minutes)"
            entry = {"time": now_iso(ts), **summary,
                     "room_quiet_before_minutes": round(quiet / 60, 1) if quiet is not None else None}
            if frame is not None:
                entry["snapshot"] = F.save_snapshot(
                    F.to_jpeg(frame), datetime.fromtimestamp(ts).strftime("%Y%m%d-%H%M%S"))
            F.append_entry(entry)
            if music is not None:
                music.on_entry(entry)
            print(f"ENTRY {entry['time']}: {entry['who']}", flush=True)
            if img is not None:
                threading.Thread(target=self._describe, args=(entry["time"], img), daemon=True).start()
        except Exception as e:  # never kill the watcher
            F.append_entry({"time": now_iso(ts), "who": "error", "error": repr(e)})
            print(f"ENTRY error: {e!r}", flush=True)
        finally:
            self.busy.release()


    # --- fallback: arrival seen by the camera -------------------------------------------------
    # The PIR entry needs 10 quiet minutes first, which false or out-of-view PIR triggers can
    # prevent. So also count an arrival when the camera sees a person after >= ENTRY_QUIET_SECONDS
    # with nobody on camera, and recognises them within FACE_ENTRY_WINDOW of that.
    FACE_ENTRY_WINDOW = 15 * 60
    # Someone arriving while others are already in the room (no fresh visit): a recognised person
    # not seen for PERSON_GAP_SECONDS counts as arriving, but only if someone ELSE was recognised in
    # that time (otherwise it is likely the same occupant, just not recognised for a while).
    PERSON_GAP_SECONDS = 15 * 60

    def on_sampler_face(self, frame, face, name: str) -> None:
        self.camera_entry(frame, name, F.annotate(frame, [(face, name)]))

    def on_clip_match(self, frame, name: str, score: float) -> None:
        """CLIP recognised someone by appearance (head/beard), e.g. looking down or turned away."""
        self.camera_entry(frame, name, frame, matched_by="appearance (CLIP)",
                          extra={"clip_score": round(score, 3)})

    def camera_entry(self, frame, name: str, annotated, matched_by: str | None = None,
                     extra: dict | None = None) -> None:
        try:
            now = time.time()
            visit = self._visit_start(now)
            person_arrival = False
            if visit is None or now - visit > self.FACE_ENTRY_WINDOW:
                if not self._person_arrival(name, now):
                    return
                person_arrival, visit = True, now - self.PERSON_GAP_SECONDS + 180
            # already logged for this visit (PIR entry or an earlier fallback)?
            unnamed = None
            for e in F.read_entries(20):
                try:
                    ets = datetime.fromisoformat(e["time"]).timestamp()
                except Exception:
                    continue
                if ets < visit - 180:
                    continue
                if name in (e.get("recognised") or {}) or e.get("recognised_by_appearance") == name:
                    return
                if not e.get("recognised") and e.get("who") != "error":
                    unnamed = e  # a PIR entry for this visit where no face matched
            label = f"{name} (by {matched_by})" if matched_by else name
            rec = {name: {"frames": 1, **({"matched_by": matched_by} if matched_by else {}),
                          **(extra or {})}}
            if unnamed is not None:
                # name the PIR entry instead of logging a second one
                upd = {"who": label, "recognised_by_appearance": name, "named_at": now_iso(now),
                       **({"matched_by": matched_by} if matched_by else {"recognised": rec})}
                F.update_entry(unnamed["time"], upd)
                entry = {**unnamed, **upd}
                print(f"ENTRY {unnamed['time']}: named {label}", flush=True)
            else:
                if person_arrival:
                    entry = {"time": now_iso(now), "who": label,
                             "source": f"camera (not seen for {self.PERSON_GAP_SECONDS // 60}+ min, "
                                       "arrived while others were in the room)"}
                else:
                    entry = {"time": now_iso(now), "who": label,
                             "source": "camera (first person on camera after "
                                       f"{CAMERA_VISIT_GAP_SECONDS // 60}+ min with nobody seen)",
                             "visit_started": now_iso(visit)}
                if matched_by:
                    entry.update({"recognised_by_appearance": name, "matched_by": matched_by,
                                  **(extra or {})})
                else:
                    entry["recognised"] = rec
                entry["snapshot"] = F.save_snapshot(
                    F.to_jpeg(annotated), datetime.fromtimestamp(now).strftime("%Y%m%d-%H%M%S"))
                F.append_entry(entry)
                print(f"ENTRY {entry['time']}: {label} (camera fallback)", flush=True)
            if music is not None:
                music.on_entry({**entry, "recognised": rec, "matched_by": matched_by})
        except Exception as e:
            print(f"ENTRY fallback error: {e!r}", flush=True)

    def _person_arrival(self, name: str, now: float) -> bool:
        """True if `name` wasn't recognised (face or confident CLIP) in the last PERSON_GAP_SECONDS
        while someone else was."""
        since = now - self.PERSON_GAP_SECONDS
        named: set[str] = set()
        end = datetime.fromtimestamp(now).astimezone()
        for smp in A.read_samples(datetime.fromtimestamp(since).astimezone(), end):
            f = smp.get("face")
            if f and f != "unknown" and smp["_ts"] < now - 5:
                named.add(f)
        try:
            with CLIP_SHADOW_LOG.open() as fh:
                lines = fh.readlines()[-200:]
        except OSError:
            lines = []
        for line in lines:
            try:
                r = json.loads(line)
                if datetime.fromisoformat(r["time"]).timestamp() < since:
                    continue
            except Exception:
                continue
            for p in r.get("people", []):
                v = p.get("verdict")
                if v not in CLIP_GENERIC and p.get("scores", {}).get(v, 0) >= CLIP_MIN_SCORE:
                    named.add(v)
        return name not in named and bool(named - {name})

    @staticmethod
    def _visit_start(now: float) -> float | None:
        """Start of the current stretch of people on camera, if it began after at least
        CAMERA_VISIT_GAP_SECONDS of camera readings with nobody in them; else None."""
        end = datetime.fromtimestamp(now).astimezone()
        samples = A.read_samples(end - timedelta(seconds=CAMERA_VISIT_GAP_SECONDS + 1800), end)
        if not samples:
            return None
        seen = [s["_ts"] for s in samples if s.get("people", 0) > 0 or s.get("face")]
        seen.append(now)  # the reading being taken right now has a face
        start, prev = None, None
        for t in seen:
            if prev is None:
                if t - samples[0]["_ts"] >= CAMERA_VISIT_GAP_SECONDS - 60:
                    start = t  # nobody for the whole earlier part of the window
            elif t - prev >= CAMERA_VISIT_GAP_SECONDS:
                start = t
            prev = t
        # start must belong to the current stretch: no later gap reset it, which the loop ensures
        return start

    def _describe(self, time_iso: str, img) -> None:
        with self.describing:
            t = time.time()
            text = describe_person(img)
        F.update_entry(time_iso, {"description": text, "description_seconds": round(time.time() - t)})
        print(f"ENTRY {time_iso} described: {text}", flush=True)
        # no face matched; does the description fit someone (e.g. bald + beard)?
        name = F.appearance_match(text)
        if name:
            F.update_entry(time_iso, {"who": f"{name} (by appearance)", "recognised_by_appearance": name})
            print(f"ENTRY {time_iso}: {name} by appearance", flush=True)
            if music is not None:
                music.on_appearance(name)


class MoodWatcher:
    """Logs a mood observation whenever the activity sampler recognises someone, and then grabs a
    short high-resolution burst (at most every BURST_COOLDOWN s) for a better reading."""

    BURST_COOLDOWN = 120
    BURST_SECONDS = 3

    def __init__(self) -> None:
        self.busy = threading.Lock()
        self.last_burst = 0.0

    def on_sampler_face(self, frame, face, name: str) -> None:
        if face[2] < M.MIN_FACE_PX:
            return
        r = moodmodel.analyze(frame, face)
        moodlog.observe(name, [r], frame, face, "passive")
        if time.time() - self.last_burst >= self.BURST_COOLDOWN and self.busy.acquire(blocking=False):
            self.last_burst = time.time()
            threading.Thread(target=self._burst, daemon=True, name="mood-burst").start()

    def _burst(self) -> None:
        try:
            col = collect_moods(self.BURST_SECONDS, fps=5)
            for name, obs in col.flush(moodlog, "burst").items():
                print(f"MOOD burst {name}: q={obs['quality']} "
                      f"{obs['mood3'] if obs['usable'] else 'not used: ' + obs['why_not']}", flush=True)
        except Exception as e:
            print(f"MOOD burst error: {e!r}", flush=True)
        finally:
            self.busy.release()


def collect_moods(seconds: float, fps: float = 5, max_frames: int = 40) -> M.Collector:
    """High-res scan; mood results for every recognised face of usable size."""
    col = M.Collector()
    count = {"n": 0}

    def on_frame(frame) -> bool:
        for face in faceid.detect(frame)[:3]:
            if face[2] < M.MIN_FACE_PX:
                continue
            name, _ = faceid.match(faceid.embed(frame, face))
            if name:
                col.add(name, moodmodel.analyze(frame, face), frame, face)
                count["n"] += 1
        return count["n"] >= max_frames

    camera.scan(seconds, fps, on_frame, size=(2304, 1296))
    return col


entries = EntryWatcher()
moodwatch = MoodWatcher()
def _on_sampler_face(frame, face, name: str) -> None:
    moodwatch.on_sampler_face(frame, face, name)
    entries.on_sampler_face(frame, face, name)
    if music is not None:
        music.on_seen(name)


# --- CLIP appearance check, TEST-ONLY ("shadow") mode: logs what CLIP thinks of each person the
# camera sees next to the face match, to measure accuracy before it is allowed to drive music.
CLIP_SHADOW_LOG = HERE / "clip_shadow.jsonl"
CLIP_SHADOW_DIR = HERE / "clip_test"
CLIP_SHADOW_MAX_CROPS = 300
CLIP_MIN_SCORE = float(os.environ.get("ROOM_MCP_CLIP_MIN_SCORE", "0.9"))
CLIP_GENERIC = {"woman", "girl", "other man", "nobody"}
_clip = None
_clip_last_crop: dict = {}
try:
    import clipid as CL
    _clip = CL.ClipID()
    CLIP_SHADOW_DIR.mkdir(exist_ok=True)
    moodmodel.gaze = _clip.gaze  # mood readings skip faces looking down
except Exception as e:  # never stop the sensors
    print(f"CLIP disabled: {e!r}", flush=True)


def _on_sampler_people(frame, people, face) -> None:
    if _clip is None:
        return
    now = time.time()
    out = []
    for i, p in enumerate(people[:2]):
        crop = CL.head_crop(frame, p["box"])
        if crop.size == 0 or min(crop.shape[:2]) < 24:
            continue
        s = _clip.score(crop)
        verdict = max(_clip.labels, key=s.get)
        rec = {"box": [round(x, 3) for x in p["box"]], "scores": s, "verdict": verdict}
        # keep a few crops so the test can be checked by eye (at most one per verdict per 5 min)
        if (now - _clip_last_crop.get(verdict, 0) >= 300
                and len(list(CLIP_SHADOW_DIR.glob("*.jpg"))) < CLIP_SHADOW_MAX_CROPS):
            name = f"{datetime.fromtimestamp(now).strftime('%Y%m%d-%H%M%S')}-{i}-{verdict.replace(' ', '_')}.jpg"
            (CLIP_SHADOW_DIR / name).write_bytes(F.to_jpeg(crop, 85))
            rec["crop"] = name
            _clip_last_crop[verdict] = now
        out.append(rec)
        # LIVE: a confident match for a named person counts as recognising them, unless the face
        # matcher just recognised someone else in the frame
        if (verdict not in CLIP_GENERIC and s[verdict] >= CLIP_MIN_SCORE
                and face in (None, "unknown", verdict)):
            rec["entry_check"] = True
            entries.on_clip_match(frame, verdict, s[verdict])
            if music is not None:
                music.on_seen(verdict)
    if out:
        with CLIP_SHADOW_LOG.open("a") as f:
            f.write(json.dumps({"time": now_iso(now), "face": face, "people": out}) + "\n")


sampler = A.Sampler(camera.grab_pair, motion, D.Detector(), faceid, on_face=_on_sampler_face,
                    on_people=_on_sampler_people)


WATCHDOG_SECONDS = 300


def _watchdog() -> None:
    """Exit (systemd restarts us) if the sampler has not managed a reading for 5 min, e.g. the
    camera hung. On 2026-12-05 it hung at 01:34 and nothing noticed, so no music that morning."""
    while True:
        time.sleep(30)
        stale = time.time() - sampler.last_ok
        if stale > WATCHDOG_SECONDS:
            print(f"WATCHDOG: no activity sample for {stale:.0f} s, restarting the service", flush=True)
            os._exit(1)


threading.Thread(target=_watchdog, daemon=True, name="watchdog").start()


def _music_activity() -> dict | None:
    now = datetime.now().astimezone()
    segs = A.segments(A.read_samples(now - timedelta(hours=3), now))
    segs = [s for s in segs if s["activity"] != "no_data"]
    if not segs:
        return None
    return {"activity": segs[-1]["activity"], "since": segs[-1]["from"],
            "since_ts": datetime.fromisoformat(segs[-1]["from"]).timestamp()}


def _music_recent(n: int, minutes: float = 5) -> list[dict]:
    now = datetime.now().astimezone()
    return A.read_samples(now - timedelta(minutes=minutes), now)[-n:]


def _music_presence() -> float | None:
    """Last time anyone was detected: PIR motion, or a person/face in the camera readings.
    (scene_change is left out: the Bluetooth display's screen changes while music plays.)"""
    t = []
    if motion.sensor.is_active:
        t.append(time.time())
    if motion.last_end or motion.last_start:
        t.append(max(motion.last_end or 0, motion.last_start or 0))
    now = datetime.now().astimezone()
    for s in reversed(A.read_samples(now - timedelta(minutes=60), now)):
        if s.get("people", 0) > 0 or s.get("face") or s.get("pir", 0) > 0:
            t.append(s["_ts"])
            break
    return max(t) if t else None


music = None
try:
    music = MU.MusicDirector(_music_activity, _music_recent, _music_presence)
except Exception as e:  # music must never stop the sensors
    print(f"MUSIC disabled: {e!r}", flush=True)

class GestureWatcher:
    """Streams the camera at ~6 fps while someone is around and turns held hand gestures into
    music commands (gestures.ACTIONS). TEST mode (default) only logs what it would do, to
    gestures.jsonl, with an annotated picture per trigger in gesture_test/.
    ROOM_MCP_GESTURES=live makes it act; =off disables it."""

    LOG = HERE / "gestures.jsonl"
    PIC_DIR = HERE / "gesture_test"
    MAX_PICS = 200
    FPS = 10
    CHUNK_SECONDS = 20
    PRESENCE_SECONDS = 120

    def __init__(self) -> None:
        import gestures as G
        self.G = G
        self.hg = G.HandGestures()
        self.tracker = G.HoldTracker()
        self.mode = os.environ.get("ROOM_MCP_GESTURES", "test")
        self.hold = None  # current hold being summarised
        self.frames = 0
        self.busy_ms = 0.0
        self.stats_at = time.time()
        self._presence = (0.0, None)
        self.PIC_DIR.mkdir(exist_ok=True)
        threading.Thread(target=self._run, daemon=True, name="gestures").start()

    def _log(self, rec: dict) -> None:
        with self.LOG.open("a") as f:
            f.write(json.dumps({"time": now_iso(time.time()), **rec}) + "\n")

    def _someone_here(self) -> bool:
        now = time.time()
        if now - self._presence[0] > 10:  # reading the samples file: at most every 10 s
            self._presence = (now, _music_presence())
        seen = self._presence[1]
        return bool(seen) and now - seen < self.PRESENCE_SECONDS

    def _run(self) -> None:
        time.sleep(60)  # let the sampler and the rest start first
        while True:
            try:
                if camera.waiters or not self._someone_here():
                    time.sleep(2 if not camera.waiters else 0.3)
                    continue
                camera.scan(self.CHUNK_SECONDS, self.FPS, self._on_frame, background=True)
                self._end_hold()
                self.hg.tracked = []
                time.sleep(0.3)  # let anyone waiting take the camera
            except Exception as e:
                print(f"GESTURE error: {e!r}", flush=True)
                time.sleep(10)
            if time.time() - self.stats_at > 600 and self.frames:
                print(f"GESTURE {self.frames} frames, {self.busy_ms / self.frames:.0f} ms each", flush=True)
                self.frames, self.busy_ms, self.stats_at = 0, 0.0, time.time()

    # Hands resting at the desk / chest / cheek look like gestures (seen in a meeting 2026-12-04).
    # Deliberate gestures are raised: the hand's top must be in the upper part of the frame, and the
    # hand must be big (close to the camera). The resting ones were all below or smaller.
    MAX_HAND_TOP = 0.55  # fraction of frame height (0 = top)
    MIN_PALM_PX = 120

    def _ignore_reason(self, frame, hand, g) -> str | None:
        if g not in self.G.ACTIONS:
            return None
        if hand["top"] > self.MAX_HAND_TOP:
            return "hand too low"
        if hand["size_px"] < self.MIN_PALM_PX:  # all acting gestures (a 68 px thumbs_down fired 2026-12-09)
            return "hand too small"
        return None

    def _on_frame(self, frame) -> bool:
        t0 = time.time()
        hands = self.hg.detect(frame)
        hand = max(hands, key=lambda h: h["size_px"]) if hands else None
        g = hand["gesture"] if hand else None
        ignored = None
        if hand:
            hand["top"] = round(float(hand["landmarks"][:, 1].min()) / frame.shape[0], 2)
            ignored = self._ignore_reason(frame, hand, g)
        if g and self.hold and g == self.hold["gesture"] and t0 - self.hold["last"] <= 0.5:
            self.hold["frames"] += 1
            self.hold["last"] = t0
            self.hold["max_size_px"] = max(self.hold["max_size_px"], hand["size_px"])
            self.hold["top"] = min(self.hold["top"], hand["top"])
            if ignored:
                self.hold["ignored"] = ignored
        elif g or (self.hold and t0 - self.hold["last"] > 0.5):
            # a brief unreadable frame doesn't end a hold (same as HoldTracker)
            self._end_hold()
            if g:
                self.hold = {"gesture": g, "start": t0, "last": t0, "frames": 1, "max_size_px": hand["size_px"],
                             "conf": hand["conf"], "fingers": hand["fingers"], "fired": False,
                             "thumb_angle_from_up": hand.get("thumb_angle_from_up"),
                             "hand_angle_from_up": hand.get("hand_angle_from_up"),
                             "top": hand["top"], "ignored": ignored}
        fired = self.tracker.update(None if ignored else g, t0)
        if fired:
            self._fire(fired, frame, hands, hand)
        self.frames += 1
        self.busy_ms += (time.time() - t0) * 1000
        return False

    def _end_hold(self) -> None:
        h, self.hold = self.hold, None
        if h and h["frames"] >= 2:
            self._log({"event": "hold", "gesture": h["gesture"], "seconds": round(time.time() - h["start"], 1),
                       "frames": h["frames"], "fired": h["fired"], "size_px": h["max_size_px"],
                       "conf": h["conf"], "fingers": h["fingers"],
                       "thumb_angle_from_up": h.get("thumb_angle_from_up"),
                       "hand_angle_from_up": h.get("hand_angle_from_up"),
                       "top": h.get("top"), **({"ignored": h["ignored"]} if h.get("ignored") else {})})

    def _fire(self, gesture: str, frame, hands, hand) -> None:
        action = self.G.ACTIONS[gesture]
        if self.hold:
            self.hold["fired"] = True
        if self.mode == "live" and music is not None:
            # act first (in its own thread, once); the face check and picture come after
            def act():
                try:
                    r = music.gesture(action)
                    self._log({"event": "acted", "gesture": gesture,
                               **{k: v for k, v in r.items() if k not in ("event", "time")}})
                except Exception as e:
                    self._log({"event": "act_error", "gesture": gesture, "error": str(e)})
            threading.Thread(target=act, daemon=True, name="gesture-act").start()
        try:
            face_visible = len(faceid.detect(frame)) > 0
        except Exception:
            face_visible = None
        rec = {"event": "trigger", "gesture": gesture, "action": action, "mode": self.mode,
               "face_visible": face_visible, "size_px": hand["size_px"], "conf": hand["conf"]}
        if len(list(self.PIC_DIR.glob("*.jpg"))) < self.MAX_PICS:
            name = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{gesture}.jpg"
            (self.PIC_DIR / name).write_bytes(F.to_jpeg(self.G.draw(frame, hands), 80))
            rec["picture"] = name
        self._log(rec)
        print(f"GESTURE {gesture} -> {action} ({self.mode})", flush=True)


gesturewatch = None
if os.environ.get("ROOM_MCP_GESTURES", "test") != "off":
    try:
        gesturewatch = GestureWatcher()
    except Exception as e:  # never stop the sensors
        print(f"GESTURES disabled: {e!r}", flush=True)

# ---------------------------------------------------------------- MCP server

mcp = MCPServer(
    name="My Room",
    instructions=(
        "Sensors in the user's room on a Raspberry Pi 5: a Camera Module 3 (IMX708, autofocus) "
        "and a PIR motion sensor. room_entries is the log of who entered the room and when "
        "(face recognition runs automatically when motion starts after the room was quiet). "
        "Use capture_photo to see the room, identify_now to check who is visible, motion_status / "
        "motion_events for presence, and wait_for_motion to block until someone moves. "
        "enroll_face / list_people / forget_person manage the people it recognises. "
        "Activity tracking: every 30 s the camera records light level, whether the TV is on, and "
        "whether someone is at the desk (numbers only, no images). activity_timeline gives the "
        "sequence of activities (at_desk, watching_tv, in_room, sleeping, away) and "
        "activity_summary gives hours per activity per day; current_activity says what is "
        "happening now. These are heuristic estimates, not exact measurements. The camera is at "
        "the desk facing the TV and the door; the bed is not in view. "
        "Mood: whenever the camera recognises an enrolled face it logs a facial-expression mood "
        "estimate (with a quality score) and keeps the best face photo per hour for 14 days. "
        "Use mood_day for 'how was my mood today', mood_at for a time ('how was I at noon'), "
        "mood_trend for recent days and mood_check for right now. "
        "Music: Spotify plays on the Pi's web player through the Bluetooth display, started "
        "automatically by rules (who enters, at the desk, TV on, room empty for 10 min -> pause and "
        "resume when someone is back, away/sleeping). music_status shows "
        "what is playing and recent automatic actions; music_play / music_pause / music_volume "
        "(low / medium / high) control it; "
        "music_rules shows or changes the rules."
    ),
)


@mcp.tool(description="Take a photo with the room camera and return it as a JPEG. "
          "resolution: 'low' (1280x720), 'medium' (2304x1296, default) or 'high' (4608x2592).")
async def capture_photo(resolution: str = "medium", autofocus: bool = True) -> Image:
    if resolution not in RESOLUTIONS:
        raise ToolError(f"resolution must be one of {list(RESOLUTIONS)}")
    data = await anyio.to_thread.run_sync(camera.capture_jpeg, resolution, autofocus)
    return Image(data=data, format="jpeg")


@mcp.tool(description="Describe the room camera: model, sensor modes and available resolutions.")
async def camera_info() -> dict:
    return await anyio.to_thread.run_sync(camera.info)


@mcp.tool(description="Current PIR motion sensor state and when motion was last seen.")
def motion_status() -> dict:
    return motion.status()


@mcp.tool(description="Recent motion since the server started, newest first. With merge_gap_seconds=0 "
          "(default) returns raw PIR start/end events; with e.g. 120 it merges pulses into activity "
          "periods, which is easier to read (the PIR re-fires every ~14 s while someone moves).")
def motion_events(limit: int = 20, merge_gap_seconds: int = 0) -> list[dict]:
    limit = max(1, min(limit, 500))
    if merge_gap_seconds > 0:
        return motion.periods(merge_gap_seconds)[:limit]
    return list(reversed(motion.events))[:limit]


@mcp.tool(description="Wait up to timeout_seconds (max 120) for motion. Returns whether motion occurred; "
          "if take_photo is true and motion occurred, also returns a photo taken right after.")
async def wait_for_motion(timeout_seconds: int = 30, take_photo: bool = False) -> list:
    timeout = max(1, min(timeout_seconds, 120))
    detected = await anyio.to_thread.run_sync(motion.wait, timeout)
    result: list = [{"motion_detected": detected, **motion.status()}]
    if detected and take_photo:
        data = await anyio.to_thread.run_sync(camera.capture_jpeg, "medium", False)
        result.append(Image(data=data, format="jpeg"))
    return result


@mcp.tool(description="Log of who entered the room and when, newest first. Each entry has 'who' "
          "(recognised names, 'unknown person', or 'nobody seen by camera'), for unrecognised people a "
          "'description' (e.g. 'young girl with short hair'), and a snapshot filename "
          "(only the latest 40 snapshots are kept). Set include_latest_photo to see the newest one.")
async def room_entries(limit: int = 20, include_latest_photo: bool = False) -> list:
    rows = F.read_entries(max(1, min(limit, 500)))
    result: list = [{"entries": rows, "settings": {
        "entry_after_quiet_minutes": ENTRY_QUIET_SECONDS / 60, "scan_seconds": ENTRY_SCAN_SECONDS,
        "people_enrolled": faceid.list_people()}}]
    if include_latest_photo:
        for row in rows:
            snap = row.get("snapshot")
            if snap and (F.SNAP_DIR / snap).exists():
                result.append(Image(data=(F.SNAP_DIR / snap).read_bytes(), format="jpeg"))
                break
    return result


@mcp.tool(description="Return a stored entry snapshot by filename (from room_entries).")
def entry_snapshot(snapshot: str) -> Image:
    path = (F.SNAP_DIR / Path(snapshot).name)
    if not path.exists():
        raise ToolError("no such snapshot (only the latest 40 are kept)")
    return Image(data=path.read_bytes(), format="jpeg")


@mcp.tool(description="Look through the camera for up to `seconds` (max 30) and say who is visible, "
          "with an annotated photo. describe=true adds a short description of unrecognised people "
          "from the local vision model, but that takes 3-5 minutes on the Pi.")
async def identify_now(seconds: int = 6, describe: bool = False) -> list:
    summary, frame, _ = await anyio.to_thread.run_sync(
        identify, max(1, min(seconds, 30)), True, describe, "identify")
    out: list = [summary]
    if frame is not None:
        out.append(Image(data=F.to_jpeg(frame), format="jpeg"))
    return out


@mcp.tool(description="Teach the camera a person's face. The person should face the camera from about "
          "0.5-2 m, alone in view, and slowly turn their head a little during the capture. Run it a "
          "few times (different lighting / distance) to improve recognition. Only face embeddings "
          "are stored, not photos.")
async def enroll_face(name: str, seconds: int = 15) -> list:
    name = F.safe_name(name)
    embs: list = []
    state: dict = {"frame": None, "multi": 0}

    def on_frame(frame) -> bool:
        dets = faceid.detect(frame)
        if len(dets) > 1:
            state["multi"] += 1
            return False
        if len(dets) == 1:
            embs.append(faceid.embed(frame, dets[0]))
            state["frame"] = F.annotate(frame, [(dets[0], name)])
        return len(embs) >= 20

    await anyio.to_thread.run_sync(camera.scan, max(3, min(seconds, 60)), 3, on_frame)
    if len(embs) < 3:
        raise ToolError(f"only {len(embs)} usable frames (need 3); frames with several faces: "
                         f"{state['multi']}. Face the camera, alone, in good light, and retry.")
    total = faceid.add_embeddings(name, embs)
    out: list = [{"enrolled": name, "new_samples": len(embs), "total_samples": total}]
    if state["frame"] is not None:
        out.append(Image(data=F.to_jpeg(state["frame"]), format="jpeg"))
    return out


@mcp.tool(description="People the camera can recognise, with number of stored face samples each.")
def list_people() -> dict:
    return faceid.list_people()


@mcp.tool(description="Delete a person's stored face data.")
def forget_person(name: str) -> dict:
    return {"name": name, "deleted": faceid.forget(name)}


# ---------------------------------------------------------------- mood

def _who(name: str | None, day) -> str:
    if name:
        return F.safe_name(name)
    who = M.default_name(day)
    if who is None:
        raise ToolError("no mood readings yet - they are logged automatically whenever the camera "
                        "recognises an enrolled face; or run mood_check while facing the camera")
    return who


def _parse_day(day: str | None):
    if not day or day.lower() == "today":
        return datetime.now().date()
    if day.lower() == "yesterday":
        return datetime.now().date() - timedelta(days=1)
    try:
        return datetime.fromisoformat(day).date()
    except ValueError:
        raise ToolError("date must be YYYY-MM-DD, 'today' or 'yesterday'")


def _parse_time(t: str, day) -> datetime:
    t = t.strip().lower().replace(".", "")
    if t in ("noon", "midday"):
        t = "12:00"
    if t == "midnight":
        t = "00:00"
    try:
        dt = datetime.fromisoformat(t)
        return dt if dt.tzinfo else dt.astimezone()
    except ValueError:
        pass
    for fmt in ("%H:%M", "%H", "%I%p", "%I:%M%p", "%I %p", "%I:%M %p"):
        try:
            tt = datetime.strptime(t, fmt).time()
            return datetime.combine(day, tt).astimezone()
        except ValueError:
            continue
    raise ToolError("time must look like '12:00', '15:30', '3pm' or an ISO datetime")


def _photo(path) -> Image | None:
    return Image(data=path.read_bytes(), format="jpeg") if path else None


MOOD_NOTE = ("Estimates from facial expression only: rough hints, not a diagnosis. Only readings "
             "where the face looks at the camera (not down or sideways) and both models agree count; "
             "'moments' are the shares of positive / neutral / negative readings and 'mood' compares "
             "valence / arousal with the person's own usual.")


@mcp.tool(description="Check mood right now: watches the person in front of the camera for `seconds` "
          "(default 8, max 30) - they should face it from about 0.5-1.5 m. Logs the reading like "
          "the automatic ones and returns it with today's overall mood so far and a photo.")
async def mood_check(seconds: int = 8, include_photo: bool = True) -> list:
    col = await anyio.to_thread.run_sync(collect_moods, max(3, min(seconds, 30)))
    if not col.results:
        raise ToolError("no recognised face of usable size seen - face the camera from 0.5-1.5 m "
                        "in good light (and make sure the person is enrolled with enroll_face)")
    who = max(col.results, key=lambda n: len(col.results[n]))
    obs = col.flush(moodlog, "check").get(who)
    if obs is None:
        raise ToolError("face too small - come closer to the camera")
    today = datetime.now().date()
    base = M.baseline(who, today)
    now_c = M.combine([obs], base=base)
    out: list = [{
        "name": who,
        "now": M._clean(now_c) if now_c else
               f"reading not usable ({obs['why_not']}) - look straight at the camera and try again",
        "compared_to_usual": M.compare_to_usual(who, today, now_c) if now_c else None,
        "today_so_far": M._clean(M.combine(M.read_obs(today, who), base=base)),
        "note": MOOD_NOTE,
    }]
    if include_photo:
        _, frame, face = col.best[who]
        out.append(Image(data=F.to_jpeg(M.face_crop(frame, face, 800)), format="jpeg"))
    return out


@mcp.tool(description="How someone seemed on a day (default today; also 'yesterday' or YYYY-MM-DD): "
          "overall mood (positive / neutral / negative moments, compared with their own usual), an "
          "hour-by-hour timeline, and how many readings were left out and why (looking down, "
          "turned away, unsure). Readings are logged automatically whenever the camera recognises "
          "an enrolled face; only ones facing the camera count. name defaults to the "
          "person most seen. include_photo adds the day's best face photo (photos kept 14 days).")
def mood_day(date: str | None = None, name: str | None = None, include_photo: bool = True) -> list:
    day = _parse_day(date)
    who = _who(name, day)
    out: list = [{**M.day_summary(day, who), "note": MOOD_NOTE}]
    if include_photo and (img := _photo(M.best_photo(day, who))):
        out.append(img)
    return out


@mcp.tool(description="How someone seemed around a particular time, e.g. time='12:00', '3pm', "
          "'noon' (on `date`, default today) or an ISO datetime. Combines readings within "
          "+/- window_minutes (default 45), weighted by quality and closeness in time, and adds the "
          "face photo from the nearest hour.")
def mood_at(time: str, date: str | None = None, name: str | None = None,
            window_minutes: int = 45, include_photo: bool = True) -> list:
    day = _parse_day(date)
    when = _parse_time(time, day)
    who = _who(name, when.date())
    res = M.at_time(when, who, max(5, min(window_minutes, 240)))
    out: list = [{**res, "note": MOOD_NOTE}]
    if include_photo and res["observations_in_window"]:
        if img := _photo(M.best_photo(when.date(), who, near_hour=when.hour)):
            out.append(img)
    return out


@mcp.tool(description="Daily mood over the last `days` days (default 14, max 120), newest first: "
          "mood compared with their usual, share of positive / neutral / negative moments, valence "
          "(negative..positive), arousal (low-energy..animated).")
def mood_trend(days: int = 14, name: str | None = None) -> dict:
    who = _who(name, datetime.now().date())
    return {"name": who, "days": M.trend(who, max(1, min(days, 120))), "note": MOOD_NOTE}


@mcp.tool(description="Raspberry Pi health: CPU temperature (the processor, not the room) and uptime.")
def pi_status() -> dict:
    cpu_c = int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    uptime = float(Path("/proc/uptime").read_text().split()[0])
    return {"cpu_temperature_c": round(cpu_c, 1), "uptime_hours": round(uptime / 3600, 2), "time": now_iso()}


# ---------------------------------------------------------------- activity tools

def _range(date_str: str | None, hours: float | None) -> tuple[datetime, datetime]:
    now = datetime.now().astimezone()
    if date_str:
        d = datetime.fromisoformat(date_str).date() if date_str not in ("today", "yesterday") else (
            now.date() if date_str == "today" else now.date() - timedelta(days=1))
        start = datetime.combine(d, datetime.min.time()).astimezone()
        return start, min(now, start + timedelta(days=1))
    return now - timedelta(hours=hours or 24), now


@mcp.tool(description="Timeline of what happened in the room: a list of segments "
          "{activity, from, to, minutes, tv_on_pct, lights_off_pct, recognised}. activity is one of "
          "at_desk, watching_tv, in_room (present, not at desk/TV, e.g. bed or moving around), "
          "sleeping, away, or no_data (tracker was off). Give date='YYYY-MM-DD'/'today'/'yesterday' "
          "for one calendar day, otherwise the last `hours` hours (default 24, max 336). "
          "Heuristic estimates from the camera and PIR.")
def activity_timeline(date: str | None = None, hours: float = 24) -> dict:
    start, end = _range(date, max(0.1, min(hours, 336)))
    segs = A.segments(A.read_samples(start, end))
    return {"from": A._iso(start.timestamp()), "to": A._iso(end.timestamp()),
            "segments": segs, "activity_meanings": A.ACTIVITY_INFO}


@mcp.tool(description="Hours spent per activity (at_desk, watching_tv, in_room, sleeping, away) for "
          "each day over the last `days` days (default 7, max 90), plus totals and the room-entry "
          "log for the period. Heuristic estimates.")
def activity_summary(days: int = 7) -> dict:
    days = max(1, min(days, 90))
    now = datetime.now().astimezone()
    start = datetime.combine(now.date() - timedelta(days=days - 1), datetime.min.time()).astimezone()
    samples = A.read_samples(start, now)
    out = A.summarize(A.segments(samples))
    out["period"] = {"from": A._iso(start.timestamp()), "to": A._iso(now.timestamp())}
    out["samples"] = len(samples)
    out["first_sample"] = samples[0]["t"] if samples else None
    out["entries"] = [{"time": e.get("time"), "who": e.get("who")} for e in F.read_entries(500)
                      if e.get("time") and e["time"] >= out["period"]["from"]]
    out["activity_meanings"] = A.ACTIVITY_INFO
    return out


@mcp.tool(description="Sleep per night for the last `days` nights (default 7, max 60): when the lights "
          "went off, minutes the TV stayed on in the dark (not counted as sleep), sleep start (room fully "
          "dark), wake (lights or TV back on), hours, wake-ups in the night, and the average. "
          "From light/TV readings: the bed is out of view, so it is time in the dark, not measured sleep.")
def sleep_report(days: int = 7) -> dict:
    return A.sleep_report(max(1, min(days, 60)))


@mcp.tool(description="What is happening in the room right now (current activity and since when), "
          "with the latest sensor reading (light level, TV on, people seen, at desk, motion).")
def current_activity() -> dict:
    now = datetime.now().astimezone()
    segs = A.segments(A.read_samples(now - timedelta(hours=12), now))
    last = dict(sampler.last) if sampler.last else None
    return {"now": A._iso(now.timestamp()),
            "current": segs[-1] if segs else None,
            "previous": segs[-2] if len(segs) > 1 else None,
            "latest_reading": last, "sampler_errors": sampler.errors}


@mcp.tool(description="Raw activity sensor readings for the last `minutes` minutes (default 15, "
          "max 240), newest first, with the per-reading activity label. For checking or tuning "
          "the activity rules.")
def activity_samples(minutes: int = 15) -> list[dict]:
    now = datetime.now().astimezone()
    cfg = A.load_config()
    # include extra history so labels that depend on the recent past are right
    ss = A.read_samples(now - timedelta(minutes=max(1, min(minutes, 240)) + 60), now)
    labels = A.label_samples(ss, cfg)
    cut = (now - timedelta(minutes=minutes)).timestamp()
    rows = [{**{k: v for k, v in s.items() if k != "_ts"}, "label": lab}
            for s, lab in zip(ss, labels) if s["_ts"] >= cut]
    return list(reversed(rows))


@mcp.tool(description="Show the activity-tracking thresholds, or change some by passing "
          "updates as a JSON object, e.g. {\"lux_dark\": 5, \"sleep_start_hour\": 22}. Changes "
          "re-interpret all stored history.")
def activity_settings(updates: dict | None = None) -> dict:
    return A.save_config(updates) if updates else A.load_config()


# ---------------------------------------------------------------- music tools

def _music() -> MU.MusicDirector:
    if music is None:
        raise ToolError("music is not available (see server log)")
    return music


@mcp.tool(description="What music is playing on the room player, whether automatic starts are "
          "allowed right now (quiet hours, recent manual pause), the current room activity and the "
          "latest automatic music actions with their reasons.")
def music_status() -> dict:
    m = _music()
    try:
        m._status()
    except SP.SpotifyError as e:
        raise ToolError(str(e))
    return m.summary()


@mcp.tool(description="Play music in the room. Give a Spotify URI (spotify:playlist:..., "
          "spotify:track:..., spotify:album:...) or a free-text `query` such as 'Arijit Singh "
          "unplugged' or 'lofi focus' (plays the best match). volume: 'low', 'medium' (default) "
          "or 'high' (calibrated levels, see music_rules volume_levels) or a number 0-100. With "
          "neither uri nor query, resumes what was playing. Manual plays ignore quiet hours.")
def music_play(uri: str | None = None, query: str | None = None, volume: str = "medium") -> dict:
    m = _music()
    try:
        name = None
        if query and not uri:
            hits = SP.search(query)
            if not hits:
                raise ToolError(f"nothing found on Spotify for {query!r}")
            uri, name = hits[0]["uri"], f"{hits[0]['name']} ({hits[0]['type']})"
        ev = m.start(uri, volume, "asked via MCP", name=name, fade=False) if uri else \
            m.start(None, volume, "resume via MCP", fade=False)
        return {"started": ev, "now": SP.status()}
    except SP.SpotifyError as e:
        raise ToolError(str(e))


@mcp.tool(description="Change the room music volume: 'low', 'medium', 'high' (calibrated levels) "
          "or a number 0-100.")
def music_volume(volume: str) -> dict:
    _music()
    try:
        v = MU.resolve_volume(volume)
        SP.set_volume(v)
        return MU.log_event("volume", volume=v, asked=volume)
    except SP.SpotifyError as e:
        raise ToolError(str(e))


@mcp.tool(description="Pause the room music. Automatic starts then wait for the manual-pause "
          "cooldown (default 30 min).")
def music_pause() -> dict:
    m = _music()
    try:
        ev = m.pause("asked via MCP")
        m.manual_pause_at = time.time()
        return ev
    except SP.SpotifyError as e:
        raise ToolError(str(e))


@mcp.tool(description="Show the automatic music rules, or change them by passing `updates`, e.g. "
          "{'enabled': false} to turn automation off, {'quiet_hours': [22, 8]}, "
          "{'manual_pause_cooldown_minutes': 60}, {'desk': {'after_minutes': 15, 'volume': 'low'}}, "
          "{'volume_levels': {'low': 30, 'medium': 55, 'high': 70}}, "
          "{'enter': {'Avinash': {'uri': 'spotify:playlist:...', 'name': '...', 'volume': 'medium'}}} "
          "(enter maps an enrolled person's name to their music; set a person to null to remove), "
          "{'desk': {'playlists': [{'uri': 'spotify:playlist:...', 'name': '...'}, ...]}} or the same "
          "'playlists' list inside an enter person: each automatic start picks one at random (not the "
          "same as last time) and plays it shuffled from a random track; a list replaces the old one. "
          "{'tv_on_pause': false}, {'stop_on': ['sleeping']}, "
          "{'empty_room': {'after_minutes': 5, 'resume_within_minutes': 15, 'enabled': true}}. "
          "Nested dicts are merged.")
def music_rules(updates: dict | None = None) -> dict:
    rules = MU.load_rules()
    if updates:
        unknown = set(updates) - set(MU.DEFAULT_RULES)
        if unknown:
            raise ToolError(f"unknown rule keys: {sorted(unknown)}")
        for k, v in updates.items():
            if isinstance(v, dict) and isinstance(rules.get(k), dict):
                for kk, vv in v.items():
                    if vv is None:
                        rules[k].pop(kk, None)
                    elif isinstance(vv, dict) and isinstance(rules[k].get(kk), dict):
                        rules[k][kk].update(vv)
                    else:
                        rules[k][kk] = vv
            else:
                rules[k] = v
        MU.save_rules(rules)
        MU.log_event("rules_changed", updates=updates)
    return rules


@mcp.custom_route("/healthz", methods=["GET"])
async def healthz(_: Request) -> PlainTextResponse:
    return PlainTextResponse("ok")


if __name__ == "__main__":
    mcp.run(
        "streamable-http",
        host="127.0.0.1",
        port=PORT,
        streamable_http_path=f"/{SECRET}/mcp",
        transport_security=TransportSecuritySettings(
            allowed_hosts=[PUBLIC_HOST, "127.0.0.1:*", "localhost:*"],
            allowed_origins=[f"https://{PUBLIC_HOST}", "https://claude.ai", "http://127.0.0.1:*", "http://localhost:*"],
        ),
    )

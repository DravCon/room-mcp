"""Room music: plays Spotify on the Pi's web player based on who enters and what is happening.

Rules live in music_rules.json (created with defaults on first run). Every action is logged to
music_log.jsonl. Spotify control is in spotify_ctl.py (official Web API); the web player itself is
Chromium (spotify-web.service) whose sound goes to the Bluetooth display.

Rules:
  enter      - a recognised person enters after the room was quiet -> play their music,
               if nothing is playing anywhere on the account
  desk       - at_desk for >= after_minutes and nothing playing -> play focus music
  tv_on      - TV on (2 readings in a row) while music plays on the Pi -> pause
  stop       - activity 'away' or 'sleeping' while music plays on the Pi -> pause
Variety: a rule may list several "playlists" ([{uri, name}, ...]); each automatic start picks
one at random (never the same one twice in a row) and plays it shuffled from a random track.
A rule with only "uri"/"name" still works as a one-playlist list.
Guards: quiet hours (no automatic start), cooldown after the user pauses by hand,
fade-in to the target volume, Bluetooth reconnect before playing.
"""
import json
import os
import random
import subprocess
import threading
import time
from datetime import datetime, timedelta

import spotify_ctl as S
import webplayer as WP

HERE = os.path.dirname(os.path.abspath(__file__))
RULES_PATH = os.path.join(HERE, "music_rules.json")
LOG_PATH = os.path.join(HERE, "music_log.jsonl")
STATE_PATH = os.path.join(HERE, "music_state.json")
LOG_KEEP = 2000

DEFAULT_RULES = {
    "enabled": True,
    "quiet_hours": [23, 7],              # no automatic starts from 23:00 to 07:00
    "manual_pause_cooldown_minutes": 30,  # after you pause by hand, nothing auto-starts for this long
    "fade_seconds": 12,
    # Google display's own volume (0-1, sent over Bluetooth as absolute volume): 0.6 shows as ~6/10,
    # so Assistant replies, alarms and casts aren't stuck at max. Auto plays reset it to this.
    "display_volume": 0.6,
    # Spotify volume %. 2026-12-02 by ear at display 100%: 35/55/70; entry music at 55 was turned
    # down to 30-40 by gesture most days. Rescaled 2026-12-08 for display 0.6 (estimate, not by ear):
    # thumbs up at Spotify 100 raises the display, so check gesture logs for 'display' steps.
    "volume_levels": {"low": 40, "medium": 60, "high": 80},
    "bluetooth_mac": "22:22:5F:04:D7:12",  # Office Display
    # each automatic start picks one of "playlists" at random (not the same as last time);
    # "uri"/"name" is only the fallback when a rule has no list
    "enter": {
        "Avinash": {"uri": "spotify:playlist:37i9dQZF1EppfAdXd4BKpT", "name": "On Repeat", "volume": "medium",
                    "playlists": [
                        {"uri": "spotify:playlist:37i9dQZF1EppfAdXd4BKpT", "name": "On Repeat"},
                        {"uri": "spotify:playlist:11vGrptiuB7tmiHEfkpE2O", "name": "New Songs Based On Liked Songs"},
                        {"uri": "spotify:playlist:0bprpLWh8y10hVv7s39BUT", "name": "Arijit Singh Unplugged"},
                        {"uri": "spotify:playlist:4qrERJNdObaRCxQygUyui0", "name": "Hindi Semi-Classical Movie Songs"},
                        {"uri": "spotify:playlist:5kFJ6wY0IFkV3N1oLi0Rqs", "name": "ask hindi"},
                        {"uri": "spotify:playlist:4KAGibGen0mZKjPN327tCK", "name": "fall and winter feels"},
                    ]},
        # Aria is 12: only playlists checked to have no explicit tracks
        "Aria": {"uri": "spotify:playlist:6wMBi7qdDbOKRQr14V1SmG", "name": "Upbeat Pop Hits For Her", "volume": "medium",
                 "playlists": [
                     {"uri": "spotify:playlist:6wMBi7qdDbOKRQr14V1SmG", "name": "Upbeat Pop Hits For Her"},
                     {"uri": "spotify:playlist:4Z48SL8kEjSKQA77zvKDRg", "name": "Disney Family Musical Hits"},
                 ]},
    },
    "desk": {"enabled": True, "after_minutes": 10,
             "uri": "spotify:playlist:5i8SD3GYSDOvQ0rVL7du9I", "name": "Instrumental Focus Work",
             "volume": "low",
             "playlists": [
                 {"uri": "spotify:playlist:5i8SD3GYSDOvQ0rVL7du9I", "name": "Instrumental Focus Work"},
                 {"uri": "spotify:playlist:0CFuMybe6s77w6QQrJjW7d", "name": "Chillhop Radio (jazz/lofi beats)"},
                 {"uri": "spotify:playlist:6IjDl5eRczFdgZkKYXhuHZ", "name": "Chillstep 2026"},
             ]},
    # lights switched on in the morning (room dark for dark_minutes, now >= lights_on_lux for a
    # minute, someone detected): soft music once a day. Runs in quiet hours: that's when you wake.
    # Replayed on 2026-12-02..09 readings: fired at every wake-up (04:42-07:50), no false starts.
    "morning": {"enabled": True, "hours": [4, 10], "lights_on_lux": 12, "dark_lux": 8,
                "dark_minutes": 30, "volume": "low",
                "uri": "spotify:playlist:1rEDzYV9Ie3DWjiqmw2eTT", "name": "Early Morning Hindustani Classical",
                "playlists": [
                    {"uri": "spotify:playlist:1rEDzYV9Ie3DWjiqmw2eTT", "name": "Early Morning Hindustani Classical"},
                    {"uri": "spotify:playlist:4UqJRUnfGvvYgxlxtWpgH0", "name": "Morning Ragas Instrumental Calm"},
                ]},
    "tv_on_pause": False,  # off 2026-12-04: TV detection misfires (sunlight, person in front)
    # pause when nobody has been detected (PIR motion or a person/face on camera) for a while;
    # if someone is back within resume_within_minutes of last being seen, the same music
    # continues; after a longer absence their entry music plays instead
    "empty_room": {"enabled": True, "after_minutes": 3, "resume_within_minutes": 15},
    "stop_on": ["away", "sleeping"],
    "check_seconds": 30,
}


GESTURE_VOLUME_STEP = 10  # volume points per thumbs up / down


def load_rules() -> dict:
    try:
        with open(RULES_PATH) as f:
            rules = json.load(f)
    except FileNotFoundError:
        rules = {}
    merged = json.loads(json.dumps(DEFAULT_RULES))
    for k, v in rules.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict) and k != "enter":
            merged[k].update(v)
        else:
            merged[k] = v
    if not os.path.exists(RULES_PATH):
        save_rules(merged)
    return merged


def save_rules(rules: dict) -> None:
    tmp = RULES_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rules, f, indent=2)
    os.replace(tmp, RULES_PATH)


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def log_event(kind: str, **kw) -> dict:
    ev = {"time": _now(), "event": kind, **kw}
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(ev) + "\n")
    print(f"MUSIC {kind} {kw}", flush=True)
    return ev


def read_log(limit: int = 30) -> list[dict]:
    try:
        with open(LOG_PATH) as f:
            lines = f.readlines()
    except FileNotFoundError:
        return []
    if len(lines) > LOG_KEEP * 1.5:
        with open(LOG_PATH, "w") as f:
            f.writelines(lines[-LOG_KEEP:])
    out = []
    for line in reversed(lines[-limit:]):
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def get_display_volume() -> float | None:
    """The Bluetooth display's volume as PipeWire holds it (0-1), or None."""
    out = subprocess.run(["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"], capture_output=True, text=True).stdout
    try:
        return float(out.split()[1])
    except (IndexError, ValueError):
        return None


def set_display_volume(v: float) -> None:
    """Set the display's own volume (PipeWire sink -> Bluetooth absolute volume)."""
    v = max(0.1, min(1.0, float(v)))
    subprocess.run(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{v:.2f}"], capture_output=True)


def resolve_volume(v, rules: dict | None = None) -> int:
    """'low' / 'medium' / 'high' (from volume_levels) or a number 0-100."""
    levels = (rules or load_rules())["volume_levels"]
    if isinstance(v, str) and not v.strip().isdigit():
        key = v.strip().lower()
        if key not in levels:
            raise S.SpotifyError(f"volume must be 0-100 or one of {list(levels)}")
        return int(levels[key])
    return max(0, min(100, int(v)))


def _read_state() -> dict:
    try:
        with open(STATE_PATH) as f:
            return json.load(f)
    except (FileNotFoundError, ValueError):
        return {}


def _write_state(**kw) -> None:
    st = _read_state()
    st.update(kw)
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(st, f)
    os.replace(tmp, STATE_PATH)


def rule_options(rule: dict) -> list[dict]:
    """The playlists a rule can choose from."""
    opts = [o for o in (rule.get("playlists") or []) if isinstance(o, dict) and o.get("uri")]
    if not opts and rule.get("uri"):
        opts = [{"uri": rule["uri"], "name": rule.get("name")}]
    return opts


def pick_music(key: str, rule: dict) -> dict:
    """Pick a playlist for a rule at random, avoiding the one this rule played last time."""
    opts = rule_options(rule)
    if not opts:
        raise S.SpotifyError(f"music rule {key!r} has no playlists")
    picks = _read_state().get("last_pick", {})
    choice = random.choice([o for o in opts if o["uri"] != picks.get(key)] or opts)
    picks[key] = choice["uri"]
    _write_state(last_pick=picks)
    return choice


def _in_hours(h: int, span) -> bool:
    a, b = span
    return (h >= a or h < b) if a > b else (a <= h < b)


class MusicDirector:
    def __init__(self, current_activity, recent_samples, last_presence) -> None:
        self._gesture_volume, self._gesture_volume_at = None, 0.0
        self._volume_lock = threading.Lock()
        """current_activity() -> {'activity': str, 'since_ts': float} or None.
        recent_samples(n) -> the last n raw activity readings (dicts with 'tv_on').
        last_presence() -> unix time someone was last detected (PIR or camera), or None."""
        self.current_activity = current_activity
        self.recent_samples = recent_samples
        self.last_presence = last_presence
        self.empty_paused_at = 0.0  # music paused because the room was empty (resumable)
        self.empty_last_seen = 0.0  # when someone was last seen before that pause
        self.pending_enter: dict[str, float] = {}  # person -> when their entry was skipped (music playing)
        self.lock = threading.RLock()
        self.pi_playing = False        # last seen: music playing on the Pi's player
        self.expect_pause_until = 0.0  # a pause we caused ourselves (don't count as manual)
        try:
            self._manual_pause_at = float(_read_state().get("manual_pause_at", 0))
        except (TypeError, ValueError):
            self._manual_pause_at = 0.0
        self.last_error = None
        self.last_status = None
        threading.Thread(target=self._loop, daemon=True, name="music-director").start()

    @property
    def manual_pause_at(self) -> float:
        return self._manual_pause_at

    @manual_pause_at.setter
    def manual_pause_at(self, v: float) -> None:
        self._manual_pause_at = v
        _write_state(manual_pause_at=v)  # survives server restarts

    # ---------------------------------------------------------------- helpers

    def _status(self) -> dict:
        st = S.status()
        dev = (st.get("device") or "").lower()
        st["on_pi"] = bool(st.get("active") and S.config()["device_hint"] in dev)
        self.last_status = st
        return st

    def _ensure_output(self, rules: dict) -> None:
        mac = rules.get("bluetooth_mac")
        if mac:
            info = subprocess.run(["bluetoothctl", "info", mac], capture_output=True, text=True).stdout
            if "Connected: yes" not in info:
                subprocess.run(["bluetoothctl", "connect", mac], capture_output=True, text=True, timeout=30)
                time.sleep(3)
                info = subprocess.run(["bluetoothctl", "info", mac], capture_output=True, text=True).stdout
                log_event("bluetooth_reconnect", ok="Connected: yes" in info)
                if "Connected: yes" not in info:
                    raise S.SpotifyError("Bluetooth display not connected (is a phone using it?)")
            sink = "bluez_output." + mac.replace(":", "_") + ".1"
            subprocess.run(["wpctl", "set-default", sink], capture_output=True)
            # the display's own volume goes back to its home level; loudness is set with the Spotify volume
            set_display_volume(rules.get("display_volume", DEFAULT_RULES["display_volume"]))
        if not S.find_device():
            subprocess.run(["systemctl", "--user", "restart", "spotify-web"], capture_output=True)
            for _ in range(20):
                time.sleep(3)
                if S.find_device():
                    break
            else:
                raise S.SpotifyError("Pi web player did not appear in Spotify")
            log_event("player_restarted")

    def _blocked_reason(self, rules: dict, quiet_hours: bool = True) -> str | None:
        if not rules.get("enabled", True):
            return "automation disabled"
        if quiet_hours and _in_hours(datetime.now().hour, rules["quiet_hours"]):
            return "quiet hours"
        if rules.get("tv_on_pause") and any(s.get("tv_on") for s in self.recent_samples(2)):
            return "TV is on"
        cd = rules["manual_pause_cooldown_minutes"] * 60
        if self.manual_pause_at and time.time() - self.manual_pause_at < cd:
            return "you paused recently"
        return None

    def start(self, uri: str, volume: int, reason: str, name: str | None = None,
              fade: bool = True, shuffle: bool = False) -> dict:
        """shuffle=True: shuffle on and begin at a random track (used by the automatic rules)."""
        with self.lock:
            rules = load_rules()
            self._ensure_output(rules)
            target = resolve_volume(volume, rules)
            first = min(target, 8) if fade else target
            is_context = bool(uri) and not uri.startswith("spotify:track:")
            offset = skip = None
            if shuffle and is_context:
                total = S.context_size(uri)
                if total:
                    offset = random.randrange(total)
                else:
                    skip = True  # size unknown: let shuffle choose by skipping the first track
            dev = S.play(uri, volume=first, shuffle=True if shuffle and is_context else None,
                         offset=offset)
            if skip:
                time.sleep(1.5)
                try:
                    S.next_track()
                except S.SpotifyError as e:
                    log_event("error", where="shuffle skip", error=str(e))
            self._gesture_volume = None  # volume is changing: re-read it on the next thumbs up/down
            log_event("starting", reason=reason, uri=uri, name=name, first_volume=first, target=target)
            if fade and target > first:
                _write_state(fade_target=target)  # finished on restart if the fade gets cut off
                steps = 6
                for i in range(1, steps + 1):
                    time.sleep(rules["fade_seconds"] / steps)
                    S.set_volume(first + (target - first) * i // steps)
            _write_state(fade_target=None)
            self.pi_playing = True
            self.empty_paused_at = 0.0
            if self.manual_pause_at:
                self.manual_pause_at = 0.0
            return log_event("play", reason=reason, uri=uri, name=name, volume=target, device=dev,
                             **({"shuffle": True, "start": offset if offset is not None else "skip"}
                                if shuffle and is_context else {}))

    def pause(self, reason: str) -> dict:
        with self.lock:
            self.expect_pause_until = time.time() + 90
            S.pause()
            self.pi_playing = False
            return log_event("pause", reason=reason)

    def _try_resume(self, rules: dict, why: str) -> bool:
        """Continue music paused because the room was empty. Returns True if handled."""
        if not self.empty_paused_at:
            return False
        er = rules["empty_room"]
        away_since = self.empty_last_seen or self.empty_paused_at
        if time.time() - away_since > er["resume_within_minutes"] * 60:
            self.empty_paused_at = 0.0
            log_event("no_resume", reason=why,
                      why=f"away {round((time.time() - away_since) / 60)} min "
                          f"(resume only within {er['resume_within_minutes']} min)")
            return False
        self.empty_paused_at = 0.0
        blocked = self._blocked_reason(rules)
        if blocked:
            log_event("skip", reason=f"resume: {why}", why=blocked)
            return True
        self._ensure_output(rules)
        S.play()
        self.pi_playing = True
        log_event("resume", reason=why)
        return True

    def gesture(self, action: str) -> dict:
        """A hand gesture seen by the camera. Counts as the user's own control: a gesture
        pause starts the manual-pause cooldown, a gesture resume clears it.
        Fast path: click the Pi web player's own buttons (~0.1 s, see webplayer.py) and don't
        wait for self.lock (a tick or a fade can hold it for seconds). Falls back to the Web API."""
        t0 = time.time()

        def done(**kw):
            return log_event("gesture", ms=round((time.time() - t0) * 1000), **kw)

        if action in ("volume_up", "volume_down", "next"):
            # nothing playing: don't change volume / skip (the next start would come in loud)
            try:
                playing = WP.state()["playing"]
            except Exception:
                playing = bool(self._status().get("playing"))
            if not playing:
                return done(action="skipped", wanted=action, why="not playing")

        if action == "pause_resume":
            try:
                playing = WP.state()["playing"]
                via = "player"
            except Exception:
                playing, via = bool(self._status().get("playing")), "api"
            if playing:
                self.expect_pause_until = time.time() + 90
                if via == "player":
                    try:
                        WP.click("playpause")
                    except Exception:
                        via = "api"
                if via == "api":
                    S.pause()
                self.pi_playing = False
                self.empty_paused_at = 0.0
                self.manual_pause_at = time.time()
                return done(action="pause", via=via)
            # every start of music begins with the display at its home level (the API path below
            # does this in _ensure_output); a thumbs-up past Spotify 100 may have left it higher
            set_display_volume(load_rules().get("display_volume", DEFAULT_RULES["display_volume"]))
            if via == "player":
                try:
                    WP.click("playpause")
                except Exception:
                    via = "api"
            if via == "api":
                self._ensure_output(load_rules())
                S.play()
            self.pi_playing = True
            self.empty_paused_at = 0.0
            self.manual_pause_at = 0.0
            return done(action="resume", via=via)
        if action == "next":
            try:
                WP.click("next")
                return done(action="next", via="player")
            except Exception:
                S.next_track()
                return done(action="next", via="api")
        if action in ("volume_up", "volume_down"):
            with self._volume_lock:  # held thumbs step once a second; keep steps in order
                step = GESTURE_VOLUME_STEP if action == "volume_up" else -GESTURE_VOLUME_STEP
                # past Spotify 100 the display's own volume takes over: up raises it in 0.1 steps
                # once Spotify is at 100; down brings it back to its home level before lowering Spotify
                home = float(load_rules().get("display_volume", DEFAULT_RULES["display_volume"]))
                disp = get_display_volume()
                if disp is not None:
                    try:
                        sp = WP.get_volume()
                    except Exception:
                        sp = self._gesture_volume
                    if step > 0 and sp is not None and sp >= 100 and disp < 1.0:
                        set_display_volume(round(disp + 0.1, 2))
                        return done(action=action, display=round(min(1.0, disp + 0.1), 2), was_display=disp)
                    if step < 0 and disp > home + 0.01:
                        new_disp = max(home, round(disp - 0.1, 2))
                        set_display_volume(new_disp)
                        return done(action=action, display=new_disp, was_display=disp)
                try:  # fast path: the Pi player's own volume slider (~10-40 ms)
                    cur = WP.get_volume()
                    new = max(10, min(100, cur + step))
                    WP.set_volume(new)
                    via = "player"
                except Exception:
                    cur = self._gesture_volume
                    if cur is None or time.time() - self._gesture_volume_at > 120:
                        cur = self._status().get("volume") or 0  # only when the remembered value is old
                    new = max(10, min(100, cur + step))
                    S.set_volume(new)
                    via = "api"
                self._gesture_volume, self._gesture_volume_at = new, time.time()
                return done(action=action, volume=new, was=cur, via=via)
        return done(action=action, skipped="unknown action")

    # ---------------------------------------------------------------- triggers

    def on_entry(self, entry: dict) -> None:
        """Called by the entry watcher for every logged entry."""
        threading.Thread(target=self._on_entry, args=(entry,), daemon=True, name="music-entry").start()

    def on_appearance(self, person: str, within_minutes: float = 3) -> None:
        """A person identified from the description of an unrecognised face (minutes after
        they came in). Treat it as their entry, but only if someone is still in the room."""
        seen = self.last_presence()
        if not seen or time.time() - seen > within_minutes * 60:
            log_event("skip", reason=f"{person} entered (by appearance)", why="nobody in the room any more")
            return
        self.on_entry({"recognised": {person: {"by_appearance": True}}, "by_appearance": True})

    PENDING_ENTER_SECONDS = 600

    def on_seen(self, person: str) -> None:
        """The camera recognised `person`. If their entry music was skipped in the last 10 min
        because something was playing, and nothing plays now, start it."""
        ts = self.pending_enter.get(person)
        if not ts:
            return
        if time.time() - ts > self.PENDING_ENTER_SECONDS:
            self.pending_enter.pop(person, None)
            return
        if self.pi_playing:
            return
        try:
            if self._status().get("playing"):
                return
        except Exception:
            return
        self.pending_enter.pop(person, None)
        log_event("enter_retry", reason=f"{person} still here, music stopped since their entry")
        self.on_entry({"recognised": {person: {}}, "retry": True})

    def _on_entry(self, entry: dict) -> None:
        try:
            rules = load_rules()
            people = [p for p in (entry.get("recognised") or {}) if p in rules["enter"]]
            if not people:
                return
            person = people[0]
            if entry.get("matched_by"):
                person_label = f"{person} (by {entry['matched_by']})"
            elif entry.get("by_appearance"):
                person_label = f"{person} (by appearance)"
            else:
                person_label = person
            with self.lock:
                if self.manual_pause_at:
                    # they left and came back: a pause made before leaving no longer blocks music
                    self.manual_pause_at = 0.0
                    log_event("pause_block_cleared", reason=f"{person_label} entered")
                if self._try_resume(rules, f"{person_label} came back"):
                    return
            why = self._blocked_reason(rules)
            if why:
                log_event("skip", reason=f"{person_label} entered", why=why)
                return
            if self._status().get("playing"):
                log_event("skip", reason=f"{person_label} entered", why="something is already playing")
                self.pending_enter[person] = time.time()  # retried by on_seen once it stops
                return
            self.pending_enter.pop(person, None)
            r = rules["enter"][person]
            m = pick_music(f"enter:{person}", r)
            self.start(m["uri"], r.get("volume", "medium"), f"{person_label} entered", m.get("name"),
                       shuffle=True)
        except Exception as e:
            self.last_error = f"{_now()} enter: {e}"
            log_event("error", where="enter", error=str(e))

    def _tick(self) -> None:
        rules = load_rules()
        st = self._status()
        now = time.time()

        # detect a pause the user made (from phone, display, etc.)
        if self.pi_playing and not st.get("playing") and now > self.expect_pause_until:
            self.manual_pause_at = now
            log_event("manual_pause_seen", cooldown_minutes=rules["manual_pause_cooldown_minutes"])
        self.pi_playing = bool(st.get("playing") and st["on_pi"])

        if not rules.get("enabled", True):
            return
        act = self.current_activity() or {}
        activity = act.get("activity")

        if self.pi_playing:
            if rules.get("tv_on_pause"):
                recent = self.recent_samples(2)
                if len(recent) == 2 and all(s.get("tv_on") for s in recent):
                    self.pause("TV turned on")
                    return
            er = rules["empty_room"]
            seen = self.last_presence()
            if er.get("enabled") and seen and now - seen >= er["after_minutes"] * 60:
                self.pause(f"nobody detected for {round((now - seen) / 60)} min")
                self.empty_paused_at, self.empty_last_seen = now, seen
                return
            # The activity label lags: a return shorter than min_segment_minutes stays
            # folded into 'away'. Fresh presence wins over a stale 'away', otherwise
            # this pause and the "someone is back" resume below alternate every tick.
            fresh = seen and now - seen < er["after_minutes"] * 60
            # 'sleeping' also lags a few readings after the lights come on: don't stop morning music
            lit = activity == "sleeping" and self._lights_on(rules)
            if activity in rules.get("stop_on", []) and not (activity == "away" and fresh) and not lit:
                self.pause(f"activity is {activity}")
                if activity == "away":
                    self.empty_paused_at, self.empty_last_seen = now, seen or now
                return
        elif self.empty_paused_at and not st.get("playing"):
            seen = self.last_presence()
            if seen and seen > self.empty_paused_at:
                self._try_resume(rules, "someone is back in the room")
                return

        if self._morning(rules, st, now):
            return

        desk = rules["desk"]
        if (desk.get("enabled") and activity == "at_desk" and not st.get("playing")
                and act.get("since_ts") and now - act["since_ts"] >= desk["after_minutes"] * 60):
            why = self._blocked_reason(rules)
            if why:
                return  # checked every 30 s; don't flood the log
            m = pick_music("desk", desk)
            self.start(m["uri"], desk.get("volume", "low"),
                       f"at desk {round((now - act['since_ts']) / 60)} min", m.get("name"),
                       shuffle=True)

    def _lights_on(self, rules: dict) -> bool:
        last = self.recent_samples(1)
        on = (rules.get("morning") or {}).get("lights_on_lux", DEFAULT_RULES["morning"]["lights_on_lux"])
        return bool(last) and (last[-1].get("lux") or 0) >= on

    def _morning(self, rules: dict, st: dict, now: float) -> bool:
        """Lights just switched on in the morning: play the morning music, once a day.
        Returns True when it acted (started or logged a skip)."""
        mr = rules.get("morning") or {}
        if not mr.get("enabled") or st.get("playing"):
            return False
        if not _in_hours(datetime.now().hour, mr.get("hours", [4, 10])):
            return False
        today = datetime.now().strftime("%Y-%m-%d")
        if _read_state().get("morning_date") == today:
            return False
        dark_min = mr.get("dark_minutes", 30)
        samples = self.recent_samples(dark_min * 2 + 10, dark_min + 5)
        if len(samples) < 3:
            return False
        last2 = samples[-2:]
        # lit for two readings in a row (a quick flick on and off doesn't count), and just now
        if not all((s.get("lux") or 0) >= mr.get("lights_on_lux", 12) for s in last2):
            return False
        if now - last2[0]["_ts"] > 120:
            return False
        # ...after a dark night: 80% of the readings in the half hour before were dark
        prior = [s for s in samples[:-2] if s["_ts"] >= now - dark_min * 60]
        if len(prior) < dark_min:  # at least half of the readings (one every 30 s) are there
            return False
        if sum((s.get("lux") or 0) < mr.get("dark_lux", 8) for s in prior) / len(prior) < 0.8:
            return False
        # someone switched them on (daylight creeping in has nobody detected)
        seen = self.last_presence()
        if not seen or now - seen > 300:
            return False
        _write_state(morning_date=today)
        reason = "lights on in the morning"
        why = self._blocked_reason(rules, quiet_hours=False)
        if why:
            log_event("skip", reason=reason, why=why)
            return True
        m = pick_music("morning", mr)
        self.start(m["uri"], mr.get("volume", "low"), reason, m.get("name"), shuffle=True)
        return True

    def _finish_cut_fade(self) -> None:
        """A restart during a fade-in leaves the music nearly silent: finish it."""
        target = _read_state().get("fade_target")
        if not target:
            return
        _write_state(fade_target=None)
        st = self._status()
        if st.get("playing") and (st.get("volume") or 0) < target:
            S.set_volume(target)
            log_event("fade_finished_after_restart", volume=target, was=st.get("volume"))

    def _loop(self) -> None:
        time.sleep(20)
        try:
            self._finish_cut_fade()
        except Exception as e:
            log_event("error", where="finish fade", error=str(e))
        while True:
            try:
                with self.lock:
                    self._tick()
                self.last_error = None
            except Exception as e:
                msg = f"{_now()} tick: {e}"
                if self.last_error is None or str(e) not in self.last_error:
                    log_event("error", where="tick", error=str(e))
                self.last_error = msg
            time.sleep(load_rules().get("check_seconds", 30))

    def summary(self) -> dict:
        rules = load_rules()
        cd_left = 0
        if self.manual_pause_at:
            cd_left = max(0, rules["manual_pause_cooldown_minutes"] * 60 - (time.time() - self.manual_pause_at))
        return {
            "spotify": self.last_status,
            "automation": "on" if rules.get("enabled") else "off",
            "auto_start_blocked": self._blocked_reason(rules),
            "manual_pause_cooldown_minutes_left": round(cd_left / 60, 1),
            "activity": self.current_activity(),
            "last_error": self.last_error,
            "recent_events": read_log(10),
        }

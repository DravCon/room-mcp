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
    # calibrated by ear 2026-12-02 with the display at full volume (Spotify volume %)
    "volume_levels": {"low": 35, "medium": 55, "high": 70},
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
    "tv_on_pause": True,
    # pause when nobody has been detected (PIR motion or a person/face on camera) for a while;
    # if someone shows up again within resume_within_minutes, the same music continues
    "empty_room": {"enabled": True, "after_minutes": 10, "resume_within_minutes": 30},
    "stop_on": ["away", "sleeping"],
    "check_seconds": 30,
}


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
        """current_activity() -> {'activity': str, 'since_ts': float} or None.
        recent_samples(n) -> the last n raw activity readings (dicts with 'tv_on').
        last_presence() -> unix time someone was last detected (PIR or camera), or None."""
        self.current_activity = current_activity
        self.recent_samples = recent_samples
        self.last_presence = last_presence
        self.empty_paused_at = 0.0  # music paused because the room was empty (resumable)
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
            # the display's own volume stays at 100%; loudness is set with the Spotify volume
            subprocess.run(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", "1.0"], capture_output=True)
        if not S.find_device():
            subprocess.run(["systemctl", "--user", "restart", "spotify-web"], capture_output=True)
            for _ in range(20):
                time.sleep(3)
                if S.find_device():
                    break
            else:
                raise S.SpotifyError("Pi web player did not appear in Spotify")
            log_event("player_restarted")

    def _blocked_reason(self, rules: dict) -> str | None:
        if not rules.get("enabled", True):
            return "automation disabled"
        if _in_hours(datetime.now().hour, rules["quiet_hours"]):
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
            if fade and target > first:
                steps = 6
                for i in range(1, steps + 1):
                    time.sleep(rules["fade_seconds"] / steps)
                    S.set_volume(first + (target - first) * i // steps)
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
        if time.time() - self.empty_paused_at > er["resume_within_minutes"] * 60:
            self.empty_paused_at = 0.0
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

    # ---------------------------------------------------------------- triggers

    def on_entry(self, entry: dict) -> None:
        """Called by the entry watcher for every logged entry."""
        threading.Thread(target=self._on_entry, args=(entry,), daemon=True, name="music-entry").start()

    def _on_entry(self, entry: dict) -> None:
        try:
            rules = load_rules()
            people = [p for p in (entry.get("recognised") or {}) if p in rules["enter"]]
            if not people:
                return
            person = people[0]
            with self.lock:
                if self._try_resume(rules, f"{person} came back"):
                    return
            why = self._blocked_reason(rules)
            if why:
                log_event("skip", reason=f"{person} entered", why=why)
                return
            if self._status().get("playing"):
                log_event("skip", reason=f"{person} entered", why="something is already playing")
                return
            r = rules["enter"][person]
            m = pick_music(f"enter:{person}", r)
            self.start(m["uri"], r.get("volume", "medium"), f"{person} entered", m.get("name"),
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
                self.empty_paused_at = now
                return
            if activity in rules.get("stop_on", []):
                self.pause(f"activity is {activity}")
                if activity == "away":
                    self.empty_paused_at = now
                return
        elif self.empty_paused_at and not st.get("playing"):
            seen = self.last_presence()
            if seen and seen > self.empty_paused_at:
                self._try_resume(rules, "someone is back in the room")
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

    def _loop(self) -> None:
        time.sleep(20)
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

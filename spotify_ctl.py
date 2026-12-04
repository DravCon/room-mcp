"""Control Spotify playback on the Pi's web player via the official Spotify Web API.

Auth: Authorization Code with PKCE (no client secret). Tokens are kept in
spotify_token.json (chmod 600) and refreshed automatically.

CLI:
  python spotify_ctl.py auth-url            # print sign-in link
  python spotify_ctl.py auth-finish URL     # finish sign-in with the 127.0.0.1 callback URL
  python spotify_ctl.py devices | status | pause | resume
  python spotify_ctl.py play spotify:playlist:... [volume]
  python spotify_ctl.py volume 40
"""
import base64
import hashlib
import json
import os
import secrets
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "spotify_config.json")
TOKEN_PATH = os.path.join(HERE, "spotify_token.json")
PKCE_PATH = os.path.join(HERE, ".spotify_pkce.json")

REDIRECT_URI = "http://127.0.0.1:8888/callback"
SCOPES = ("user-read-playback-state user-modify-playback-state "
          "user-read-currently-playing playlist-read-private user-library-read")
API = "https://api.spotify.com/v1"
DEFAULT_DEVICE_HINT = "web player"  # matches "Web Player (Chrome)" etc.


class SpotifyError(Exception):
    pass


def _load(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return default


def _save_private(path, data):
    tmp = path + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, path)


def config():
    cfg = _load(CONFIG_PATH, {})
    if not cfg.get("client_id"):
        raise SpotifyError(f"client_id missing in {CONFIG_PATH}")
    cfg.setdefault("device_hint", DEFAULT_DEVICE_HINT)
    return cfg


# ---------- auth ----------

def auth_url():
    verifier = secrets.token_urlsafe(64)[:100]
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    state = secrets.token_urlsafe(16)
    _save_private(PKCE_PATH, {"verifier": verifier, "state": state})
    q = urllib.parse.urlencode({
        "client_id": config()["client_id"], "response_type": "code",
        "redirect_uri": REDIRECT_URI, "scope": SCOPES,
        "code_challenge_method": "S256", "code_challenge": challenge, "state": state,
    })
    return "https://accounts.spotify.com/authorize?" + q


def _token_request(fields):
    data = urllib.parse.urlencode(fields).encode()
    req = urllib.request.Request("https://accounts.spotify.com/api/token", data=data,
                                 headers={"Content-Type": "application/x-www-form-urlencoded"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            tok = json.load(r)
    except urllib.error.HTTPError as e:
        raise SpotifyError(f"token request failed: {e.code} {e.read().decode()[:300]}")
    tok["expires_at"] = time.time() + tok.get("expires_in", 3600) - 60
    return tok


def auth_finish(callback_url):
    pk = _load(PKCE_PATH)
    if not pk:
        raise SpotifyError("run auth-url first")
    q = urllib.parse.parse_qs(urllib.parse.urlparse(callback_url.strip()).query)
    if "error" in q:
        raise SpotifyError("Spotify returned error: " + q["error"][0])
    if q.get("state", [None])[0] != pk["state"]:
        raise SpotifyError("state mismatch; generate a new link with auth-url")
    tok = _token_request({
        "grant_type": "authorization_code", "code": q["code"][0],
        "redirect_uri": REDIRECT_URI, "client_id": config()["client_id"],
        "code_verifier": pk["verifier"],
    })
    _save_private(TOKEN_PATH, tok)
    os.remove(PKCE_PATH)
    return tok.get("scope")


def access_token():
    tok = _load(TOKEN_PATH)
    if not tok:
        raise SpotifyError("not signed in; run auth-url / auth-finish")
    if time.time() >= tok.get("expires_at", 0):
        new = _token_request({"grant_type": "refresh_token", "refresh_token": tok["refresh_token"],
                              "client_id": config()["client_id"]})
        new.setdefault("refresh_token", tok["refresh_token"])
        _save_private(TOKEN_PATH, new)
        tok = new
    return tok["access_token"]


# ---------- API ----------

def api(method, path, body=None, params=None):
    url = API + path + ("?" + urllib.parse.urlencode(params) if params else "")
    data = json.dumps(body).encode() if body is not None else (b"" if method in ("PUT", "POST") else None)
    for attempt in range(4):
        req = urllib.request.Request(url, data=data, method=method, headers={
            "Authorization": "Bearer " + access_token(), "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                raw = r.read()
                try:
                    return json.loads(raw) if raw.strip() else None
                except ValueError:
                    return None
        except urllib.error.HTTPError as e:
            msg = e.read().decode()[:300]
            if attempt < 3 and (e.code >= 500 or e.code == 429):
                wait = int(e.headers.get("Retry-After") or 0) or 2 * (attempt + 1)
                time.sleep(min(wait, 30))
                continue
            raise SpotifyError(f"{method} {path}: {e.code} {msg}")
        except urllib.error.URLError as e:
            if attempt < 3:
                time.sleep(2 * (attempt + 1))
                continue
            raise SpotifyError(f"{method} {path}: {e.reason}")


def devices():
    return (api("GET", "/me/player/devices") or {}).get("devices", [])


def find_device(hint=None):
    hint = (hint or config()["device_hint"]).lower()
    for d in devices():
        if hint in d["name"].lower():
            return d
    return None


def status():
    s = api("GET", "/me/player")
    if not s:
        return {"active": False}
    item = s.get("item") or {}
    return {
        "active": True, "playing": s.get("is_playing"),
        "device": (s.get("device") or {}).get("name"),
        "volume": (s.get("device") or {}).get("volume_percent"),
        "track": item.get("name"),
        "artists": ", ".join(a["name"] for a in item.get("artists", [])),
        "context": (s.get("context") or {}).get("uri"),
    }


def play(uri=None, volume=None, shuffle=None, device_hint=None, offset=None):
    dev = find_device(device_hint)
    if not dev:
        raise SpotifyError("Pi web player not found in Spotify devices (is spotify-web running?)")
    did = dev["id"]
    if volume is not None:
        api("PUT", "/me/player/volume", params={"volume_percent": int(volume), "device_id": did})
    if shuffle is not None:
        api("PUT", "/me/player/shuffle", params={"state": str(bool(shuffle)).lower(), "device_id": did})
    body = None
    if uri:
        body = {"uris": [uri]} if uri.startswith("spotify:track:") else {"context_uri": uri}
        if offset is not None and "context_uri" in body:
            body["offset"] = {"position": int(offset)}
    api("PUT", "/me/player/play", body=body, params={"device_id": did})
    return dev["name"]


def search(query, kind="playlist,track,album,artist", limit=5):
    """Return a short list of {type, name, by, uri} for a free-text query."""
    r = api("GET", "/search", params={"q": query, "type": kind, "limit": limit})
    out = []
    for key in ("playlists", "tracks", "albums", "artists"):
        for it in ((r or {}).get(key) or {}).get("items") or []:
            if not it:
                continue
            by = it.get("owner", {}).get("display_name") if key == "playlists" else \
                ", ".join(a["name"] for a in it.get("artists", []))
            out.append({"type": key[:-1], "name": it["name"], "by": by, "uri": it["uri"]})
    return out


def pause():
    api("PUT", "/me/player/pause")


def next_track():
    api("POST", "/me/player/next")


def context_size(uri):
    """Number of tracks in a playlist/album, or None if Spotify won't say (e.g. Spotify-made
    playlists such as On Repeat return 404 to third-party apps)."""
    kind, _, cid = uri.partition(":")[2].partition(":")
    try:
        if kind == "playlist":
            r = api("GET", f"/playlists/{cid}", params={"fields": "items(total),tracks(total)"})
            return ((r or {}).get("items") or (r or {}).get("tracks") or {}).get("total") or None
        if kind == "album":
            return ((api("GET", f"/albums/{cid}") or {}).get("tracks") or {}).get("total") or None
    except SpotifyError:
        return None
    return None


def set_volume(v):
    api("PUT", "/me/player/volume", params={"volume_percent": int(v)})


if __name__ == "__main__":
    a = sys.argv[1:]
    try:
        if not a:
            print(__doc__)
        elif a[0] == "auth-url":
            print(auth_url())
        elif a[0] == "auth-finish":
            print("signed in, scopes:", auth_finish(a[1]))
        elif a[0] == "devices":
            print(json.dumps(devices(), indent=1))
        elif a[0] == "status":
            print(json.dumps(status(), indent=1))
        elif a[0] == "play":
            print("playing on", play(a[1] if len(a) > 1 else None, a[2] if len(a) > 2 else None))
        elif a[0] == "pause":
            pause()
        elif a[0] == "resume":
            print("playing on", play())
        elif a[0] == "volume":
            set_volume(a[1])
        else:
            print(__doc__)
    except SpotifyError as e:
        sys.exit(f"error: {e}")

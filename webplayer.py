"""Fast local control of the Pi's Spotify web player (Chromium, DevTools port 127.0.0.1:9222).

Clicking the player's own buttons takes ~50 ms and the sound changes at once, while the
Spotify Web API goes through Spotify's servers (1-3 s). Used for gestures; music.py falls
back to the Web API if this fails. Stdlib only (tiny websocket client).
"""
from __future__ import annotations

import base64
import json
import os
import socket
import struct
import urllib.request

CDP = "http://127.0.0.1:9222"

BUTTONS = {
    "playpause": '[data-testid="control-button-playpause"]',
    "next": '[data-testid="control-button-skip-forward"]',
}


class WebPlayerError(Exception):
    pass


def _page_ws() -> str:
    with urllib.request.urlopen(CDP + "/json", timeout=2) as r:
        for t in json.load(r):
            if t.get("type") == "page" and "open.spotify.com" in t.get("url", ""):
                return t["webSocketDebuggerUrl"]
    raise WebPlayerError("Spotify page not found on the DevTools port")


def _ws_send(sock: socket.socket, text: str) -> None:
    data = text.encode()
    head = bytearray([0x81])
    n = len(data)
    if n < 126:
        head.append(0x80 | n)
    elif n < 65536:
        head.append(0x80 | 126)
        head += struct.pack(">H", n)
    else:
        head.append(0x80 | 127)
        head += struct.pack(">Q", n)
    mask = os.urandom(4)
    head += mask
    sock.sendall(bytes(head) + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise WebPlayerError("DevTools connection closed")
        buf += chunk
    return buf


def _ws_recv(sock: socket.socket) -> str:
    parts = []
    while True:
        b1, b2 = _recv_exact(sock, 2)
        n = b2 & 0x7F
        if n == 126:
            n = struct.unpack(">H", _recv_exact(sock, 2))[0]
        elif n == 127:
            n = struct.unpack(">Q", _recv_exact(sock, 8))[0]
        parts.append(_recv_exact(sock, n))
        if b1 & 0x80:
            return b"".join(parts).decode(errors="replace")


def evaluate(js: str, timeout: float = 2.0):
    url = _page_ws()
    host, port_path = url[len("ws://"):].split(":", 1)
    port, path = port_path.split("/", 1)
    sock = socket.create_connection((host, int(port)), timeout=timeout)
    try:
        key = base64.b64encode(os.urandom(16)).decode()
        sock.sendall((f"GET /{path} HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\n"
                      f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
                      "Sec-WebSocket-Version: 13\r\n\r\n").encode())
        resp = b""
        while b"\r\n\r\n" not in resp:
            chunk = sock.recv(1024)
            if not chunk:
                raise WebPlayerError("DevTools handshake failed")
            resp += chunk
        if b" 101 " not in resp.split(b"\r\n", 1)[0]:
            raise WebPlayerError("DevTools handshake refused")
        _ws_send(sock, json.dumps({"id": 1, "method": "Runtime.evaluate",
                                   "params": {"expression": js, "returnByValue": True}}))
        while True:
            msg = json.loads(_ws_recv(sock))
            if msg.get("id") == 1:
                if "error" in msg:
                    raise WebPlayerError(str(msg["error"]))
                res = msg["result"]
                if res.get("exceptionDetails"):
                    raise WebPlayerError(res["exceptionDetails"].get("text", "JS error"))
                return res["result"].get("value")
    finally:
        sock.close()


def state() -> dict:
    """{'playing': bool, 'buttons': {...found?}} read from the page."""
    js = ("(() => { const b = document.querySelector('%s');"
          " return {label: b ? b.getAttribute('aria-label') : null,"
          " next: !!document.querySelector('%s')}; })()"
          % (BUTTONS["playpause"], BUTTONS["next"]))
    v = evaluate(js) or {}
    label = (v.get("label") or "").lower()
    return {"playing": label == "pause", "label": v.get("label"), "has_next": v.get("next")}


def click(button: str) -> None:
    sel = BUTTONS[button]
    ok = evaluate("(() => { const b = document.querySelector('%s'); if (!b) return false;"
                  " b.click(); return true; })()" % sel)
    if not ok:
        raise WebPlayerError(f"{button} button not found in the web player")


VOLUME_INPUT = '[data-testid="volume-bar"] input[type=range]'


def get_volume() -> int:
    """Player volume 0-100, read from the volume slider (range 0-1)."""
    v = evaluate("(() => { const i = document.querySelector('%s'); return i ? i.value : null; })()"
                 % VOLUME_INPUT)
    if v is None:
        raise WebPlayerError("volume slider not found in the web player")
    return round(float(v) * 100)


def set_volume(pct: int) -> None:
    """Set the player volume (0-100) by driving the slider the way React expects."""
    frac = max(0, min(100, int(pct))) / 100
    ok = evaluate("(v => { const i = document.querySelector('%s'); if (!i) return false;"
                  " Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(i, String(v));"
                  " i.dispatchEvent(new Event('input', {bubbles: true}));"
                  " i.dispatchEvent(new Event('change', {bubbles: true})); return true; })(%s)"
                  % (VOLUME_INPUT, frac))
    if not ok:
        raise WebPlayerError("volume slider not found in the web player")


if __name__ == "__main__":
    import sys
    import time
    t = time.time()
    if len(sys.argv) > 2 and sys.argv[1] == "volume":
        set_volume(int(sys.argv[2]))
    elif len(sys.argv) > 1:
        click(sys.argv[1])
    print(state(), "volume", get_volume(), f"{(time.time() - t) * 1000:.0f} ms")

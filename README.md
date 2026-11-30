# room-mcp

MCP server for the sensors in my room, on a Raspberry Pi 5 (`merapi`):
Camera Module 3 (IMX708) on CSI and a PIR motion sensor on GPIO17.
Served over streamable HTTP on `127.0.0.1:8765` at `/<ROOM_MCP_SECRET>/mcp`, published by a
Cloudflare tunnel at `https://room.evision9.com/<secret>/mcp`.

## Files

| File | What |
|---|---|
| `server.py` | MCP server: camera, PIR, entry log, activity tools |
| `faces.py` | Face detection (YuNet) + recognition (SFace); entry log storage |
| `detect.py` | COCO object detection (YOLOX-S) for person / tv |
| `activity.py` | 30 s activity sampler (numbers only) + timeline/summary logic |
| `deploy/systemd/` | `systemd --user` units (room-mcp, room-tunnel, ollama) |
| `deploy/cloudflared/config.yml` | Tunnel config (credentials JSON is NOT in the repo) |

Not in the repo (see `.gitignore`): `.env` secret, tunnel credentials, models,
face embeddings (`faces/`), snapshots, entry log and activity samples.

## Restore on a fresh Pi OS

```sh
sudo apt install -y python3-picamera2 python3-gpiozero git
git clone <this repo> ~/room-mcp && cd ~/room-mcp
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
scripts/fetch_models.sh
cp .env.example .env && chmod 600 .env   # put the real ROOM_MCP_SECRET in it

# Cloudflare tunnel (binary in ~/.local/bin)
mkdir -p ~/.cloudflared && cp deploy/cloudflared/config.yml ~/.cloudflared/
cloudflared tunnel login                  # then restore credentials:
cloudflared tunnel token --cred-file ~/.cloudflared/4cf626ea-6e98-4d37-ace3-9be57be8fabf.json room

# services
mkdir -p ~/.config/systemd/user && cp deploy/systemd/*.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now room-mcp room-tunnel   # + ollama if installed in ~/.local/ollama
sudo loginctl enable-linger $USER
```

Ollama (optional, describes strangers): install sudo-free into `~/.local/ollama`, then
`ollama pull qwen2.5vl:3b`. Re-enrol faces with the `enroll_face` tool.

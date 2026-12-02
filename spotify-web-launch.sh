#!/bin/sh
# Launch the Spotify web player for room music. It identifies as Opera so Spotify lists it as
# "Web Player (Opera)", distinct from any Chrome web player the user opens on other computers.
V=$(/usr/bin/chromium --version | grep -oE '[0-9]+\.[0-9.]+' | head -1)
UA="Mozilla/5.0 (X11; Linux aarch64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/${V%%.*}.0.0.0 Safari/537.36 OPR/$((${V%%.*} - 15)).0.0.0"
exec /usr/bin/chromium --user-data-dir="$HOME/.local/share/spotify-web" --ozone-platform=wayland \
  --remote-debugging-address=127.0.0.1 --remote-debugging-port=9222 \
  --autoplay-policy=no-user-gesture-required --no-first-run --no-default-browser-check \
  --disable-session-crashed-bubble --hide-crash-restore-bubble --password-store=basic \
  --user-agent="$UA" --app=https://open.spotify.com/

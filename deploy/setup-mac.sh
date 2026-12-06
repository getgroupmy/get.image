#!/bin/bash
# One-time setup of GET.IMAGE on an Apple Silicon Mac, run from the repo root.
# Installs dependencies, creates app keys and installs a launchd agent that
# keeps the API running on 127.0.0.1:$GET_IMAGE_PORT (default 8700). Safe to re-run.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
LABEL="link.getcdn.image"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
ENV_DIR="$HOME/.config/get-image"
LOG_DIR="$HOME/Library/Logs/get-image"
PORT="${GET_IMAGE_PORT:-8700}"

[ "$(uname -sm)" = "Darwin arm64" ] || { echo "Needs an Apple Silicon Mac." >&2; exit 1; }
command -v uv >/dev/null || { echo "Install uv first: brew install uv" >&2; exit 1; }

cd "$REPO"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements.txt
export PATH="$HOME/.local/bin:$PATH"
# 0.24 or later: FLUX 3 Klein and FLUX.2 face training. Re-running setup upgrades an older copy.
uv tool install --upgrade "mflux>=0.24"

mkdir -p "$ENV_DIR" "$LOG_DIR"; chmod 700 "$ENV_DIR"
if [ ! -f "$ENV_DIR/env" ]; then
  umask 077
  KEY="$(openssl rand -hex 32)"
  printf "GET_IMAGE_APP_KEYS='{\"get.ride\":\"%s\"}'\nGET_IMAGE_DATA='%s/.get-image'\n" "$KEY" "$HOME" > "$ENV_DIR/env"
  echo "Created $ENV_DIR/env with a new get.ride key. Copy it to the GET.RIDE backend's secrets:"
  echo "  grep APP_KEYS $ENV_DIR/env"
fi
grep -q '^GET_IMAGE_PORT=' "$ENV_DIR/env" || echo "GET_IMAGE_PORT=$PORT" >> "$ENV_DIR/env"
PORT="$(sed -n 's/^GET_IMAGE_PORT=//p' "$ENV_DIR/env" | tr -d "'\"")"

cat > "$PLIST" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key><array><string>/bin/bash</string><string>$REPO/deploy/run.sh</string></array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>10</integer>
  <key>StandardOutPath</key><string>$LOG_DIR/api.log</string>
  <key>StandardErrorPath</key><string>$LOG_DIR/api.log</string>
</dict></plist>
PL
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
sleep 1
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Port $PORT is already used by another program:" >&2
  lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >&2
  echo "Set GET_IMAGE_PORT in $ENV_DIR/env to a free port and re-run." >&2
  exit 1
fi
launchctl bootstrap "gui/$(id -u)" "$PLIST"
for _ in $(seq 1 20); do
  if curl -fsS "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q flux2-klein-4b; then
    echo "GET.IMAGE is running on 127.0.0.1:$PORT. Logs: $LOG_DIR/api.log"
    DATA="$(sed -n 's/^GET_IMAGE_DATA=//p' "$ENV_DIR/env" | tr -d "'\"")"
    if ! sqlite3 "${DATA:-$HOME/.get-image}/jobs.sqlite" "SELECT 1 FROM admin_users LIMIT 1" 2>/dev/null | grep -q 1; then
      echo "No console users yet. Create yours (an owner) with: ./deploy/add-console-user.sh YOUR_NAME"
    fi
    exit 0
  fi
  sleep 1
done
echo "GET.IMAGE did not start; last log lines:" >&2
tail -20 "$LOG_DIR/api.log" >&2
exit 1

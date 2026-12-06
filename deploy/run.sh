#!/bin/bash
# Start GET.IMAGE with secrets from a private env file. Used by launchd.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="${GET_IMAGE_ENV_FILE:-$HOME/.config/get-image/env}"
[ -f "$ENV_FILE" ] || { echo "Missing $ENV_FILE (run deploy/setup-mac.sh)" >&2; exit 1; }
set -a; source "$ENV_FILE"; set +a
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
cd "$REPO"
exec "$REPO/.venv/bin/uvicorn" service:app --host 127.0.0.1 --port "${GET_IMAGE_PORT:-8700}" --workers 1

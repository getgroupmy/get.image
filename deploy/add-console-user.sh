#!/bin/bash
# Create a console user, or set a new password for one: ./deploy/add-console-user.sh NAME [owner|admin|operator|auditor]
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="${GET_IMAGE_ENV_FILE:-$HOME/.config/get-image/env}"
[ -f "$ENV_FILE" ] && { set -a; source "$ENV_FILE"; set +a; }
cd "$REPO"
exec "$REPO/.venv/bin/python" service.py add-user "$@"

#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
APP="$SCRIPT_DIR/music_ai_dashboard.py"
VENV="$ROOT_DIR/.venv/bin/activate"
PORT="${MUSIC_AI_PORT:-7865}"
URL="http://127.0.0.1:$PORT/"

export MUSIC_AI_ROOT="${MUSIC_AI_ROOT:-$ROOT_DIR}"
export MUSIC_AI_PORT="$PORT"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-$ROOT_DIR/tmp/pycache}"

if [[ ! -f "$APP" ]]; then
  echo "FATAL: dashboard introuvable: $APP" >&2
  exit 1
fi

if [[ -f "$VENV" ]]; then
  # shellcheck disable=SC1090
  source "$VENV"
  PYBIN="python"
else
  PYBIN="python3"
fi

open_browser() {
  if command -v xdg-open >/dev/null 2>&1; then
    nohup xdg-open "$URL" >/dev/null 2>&1 &
  elif command -v sensible-browser >/dev/null 2>&1; then
    nohup sensible-browser "$URL" >/dev/null 2>&1 &
  else
    echo "INFO: navigateur automatique indisponible. Ouvre: $URL"
  fi
}

http_ready() {
  "$PYBIN" - "$URL" <<'PY' >/dev/null 2>&1
import sys, urllib.request
url = sys.argv[1]
try:
    r = urllib.request.urlopen(url, timeout=1.5)
    raise SystemExit(0 if 200 <= r.status < 500 else 1)
except Exception:
    raise SystemExit(1)
PY
}

open_when_ready() {
  for _ in $(seq 1 40); do
    if http_ready; then
      open_browser
      return 0
    fi
    sleep 0.25
  done
  open_browser
}

mkdir -p "$PYTHONPYCACHEPREFIX"
"$PYBIN" -m py_compile "$APP"

echo "MUSIC AI Local Studio"
echo "URL: $URL"
echo "ROOT: $MUSIC_AI_ROOT"
echo "APP: $APP"

if http_ready; then
  echo "MUSIC AI déjà actif : ouverture du navigateur."
  open_browser
  exit 0
fi

open_when_ready &
exec "$PYBIN" "$APP"

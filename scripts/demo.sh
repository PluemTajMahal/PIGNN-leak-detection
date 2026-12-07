#!/usr/bin/env bash
# One command to launch the Flunex demo (addendum v3.2 section 2).
# Starts the FastAPI backend and the built frontend, both local/offline,
# and opens the browser. Ctrl-C stops everything.
set -euo pipefail
cd "$(dirname "$0")/.." || exit 1
ROOT="$(pwd)"
VENV="$ROOT/.venv/bin"

echo "== Flunex demo =="

# 1. backend
if ! curl -s http://localhost:8000/health >/dev/null 2>&1; then
  echo "starting backend on :8000 ..."
  "$VENV/python" -m uvicorn app.server:app --port 8000 --log-level warning &
  BACK=$!
  for _ in $(seq 1 40); do
    curl -s http://localhost:8000/health >/dev/null 2>&1 && break; sleep 1
  done
  if ! curl -s http://localhost:8000/health >/dev/null 2>&1; then
    echo "backend failed to start on :8000"
    kill "$BACK" 2>/dev/null || true
    exit 1
  fi
else
  echo "backend already running on :8000"
fi

# 2. frontend (build the current sources, then preview)
if [ ! -x web/node_modules/.bin/vite ]; then
  echo "installing frontend dependencies ..."
  (cd web && npm install)
fi
echo "building frontend ..."
(cd web && npm run build)
echo "serving frontend on :4174 ..."
(cd web && npm run preview) &
FRONT=$!
sleep 2

URL="http://localhost:4174"
echo "opening $URL"
command -v open >/dev/null && open "$URL" || true

trap 'echo; echo "stopping ..."; [ -z "${BACK:-}" ] || kill "$BACK" 2>/dev/null || true; [ -z "${FRONT:-}" ] || kill "$FRONT" 2>/dev/null || true; exit 0' INT TERM
echo "running. press Ctrl-C to stop."
wait

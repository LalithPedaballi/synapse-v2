#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
backend_port=${SYNAPSE_API_PORT:-8000}
frontend_port=${SYNAPSE_WEB_PORT:-5173}
backend_pid=''
frontend_pid=''
cleanup() {
  for pid in "$frontend_pid" "$backend_pid"; do
    if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; fi
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
[[ -x backend/.venv/bin/python && -x frontend/node_modules/.bin/vite ]] ||
  { echo 'Run ./scripts/setup.sh first.'; exit 1; }
(cd backend && exec env HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1} .venv/bin/python -m uvicorn app.main:app \
  --host 127.0.0.1 --port "$backend_port" --ws-max-size 262144 --ws-max-queue 4) &
backend_pid=$!
for ((attempt=0; attempt<120; attempt++)); do
  kill -0 "$backend_pid" 2>/dev/null || exit 1
  if curl -fs "http://127.0.0.1:$backend_port/health" >/dev/null; then break; fi
  sleep 0.25
done
curl -fs "http://127.0.0.1:$backend_port/health" >/dev/null || { echo 'Backend startup timed out.'; exit 1; }
(cd frontend && exec env SYNAPSE_BACKEND="http://127.0.0.1:$backend_port" node_modules/.bin/vite \
  --host 127.0.0.1 --port "$frontend_port" --strictPort) &
frontend_pid=$!
echo "SYNAPSE V2 · http://127.0.0.1:$frontend_port"
while kill -0 "$frontend_pid" "$backend_pid" 2>/dev/null; do sleep 1; done
exit 1

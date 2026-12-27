#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
(cd backend && uv run --locked python -m pytest)
(cd frontend && npm test && npm run build)
if [[ "${1:-}" == "--browser" ]]; then
  (cd frontend && npm run e2e)
fi

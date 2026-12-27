#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || { echo 'Install uv from https://docs.astral.sh/uv/getting-started/installation/'; exit 1; }
command -v node >/dev/null && node -e 'if (+process.versions.node.split(".")[0] < 22) process.exit(1)' ||
  { echo 'Install Node.js 22 or newer.'; exit 1; }
(cd backend && uv sync --locked --python 3.12)
(cd frontend && npm ci)
(cd backend && HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1} uv run --locked python -m app.download)

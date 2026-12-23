#!/usr/bin/env bash
set -euo pipefail

# EcoVision Single-Port Production Launcher (Linux)
# Serves the compiled React frontend (frontend/dist) and FastAPI REST API (/api/v1)
# together at http://127.0.0.1:8000 without needing a Node.js dev server.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

HOST="${ECOVISION_HOST:-127.0.0.1}"
PORT="${ECOVISION_PORT:-8000}"

if [ ! -x ".venv/bin/python" ]; then
  echo "[ERROR] Virtual environment missing (.venv/bin/python). Run ./scripts/setup_web.sh first." >&2
  exit 1
fi

if [ ! -f "frontend/dist/index.html" ]; then
  echo "[ERROR] Production frontend build missing (frontend/dist/index.html). Run ./scripts/setup_web.sh first." >&2
  exit 1
fi

for artifact in \
  "models/regression/best_model.joblib" \
  "models/classification/best_model.joblib" \
  "models/images/best_model.joblib"; do
  if [ ! -f "${artifact}" ]; then
    echo "[ERROR] Required approved model artifact missing: ${artifact}" >&2
    exit 1
  fi
done

echo ""
echo "=== Starting EcoVision Production Web Application ==="
echo "Web App:  http://${HOST}:${PORT}/"
echo "API Docs: http://${HOST}:${PORT}/docs"
echo "Press Ctrl+C to stop."
echo ""

exec .venv/bin/python -m uvicorn backend.main:app --host "${HOST}" --port "${PORT}"

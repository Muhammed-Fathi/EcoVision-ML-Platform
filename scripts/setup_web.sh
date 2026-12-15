#!/usr/bin/env bash
set -euo pipefail

# EcoVision Full-Stack Web Setup (Linux)
# Creates/reuses .venv, installs pinned Python and Node dependencies,
# builds frontend/dist, and verifies all three accepted model artifacts.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

echo "=== EcoVision Web Setup (Linux) ==="
echo "Repo root: ${REPO_ROOT}"

# 1. Locate Python 3.11.x
if command -v python3.11 >/dev/null 2>&1; then
  PY_BIN="python3.11"
elif command -v python3 >/dev/null 2>&1; then
  PY_BIN="python3"
else
  echo "[ERROR] Python 3.11.x not found on PATH." >&2
  exit 1
fi

PY_VER="$("${PY_BIN}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")')"
echo "Python detected: ${PY_VER}"
case "${PY_VER}" in
  3.11.*) ;;
  *)
    echo "[ERROR] Python 3.11.x is required, found ${PY_VER}." >&2
    exit 1
    ;;
esac

# 2. Verify Node.js (>=20) and npm (>=10)
if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1; then
  echo "[ERROR] Node.js (>=20) and npm (>=10) are required on PATH." >&2
  exit 1
fi
NODE_VER="$(node -v)"
NPM_VER="$(npm -v)"
echo "Node detected: ${NODE_VER}  npm: ${NPM_VER}"
node -e 'if (parseInt(process.versions.node.split(".")[0], 10) < 20) process.exit(1);' || {
  echo "[ERROR] Node.js >= 20 is required, found ${NODE_VER}." >&2
  exit 1
}

# 3. Create or reuse .venv
if [ ! -x ".venv/bin/python" ]; then
  echo "Creating virtual environment at .venv ..."
  "${PY_BIN}" -m venv .venv
else
  echo "Reusing existing virtual environment at .venv"
fi

# 4. Install Python dependencies (pinned with constraints.txt)
echo "Installing Python dependencies ..."
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt -c constraints.txt
echo "Running pip check ..."
.venv/bin/python -m pip check

# 5. Install frontend dependencies reproducibly and build frontend/dist
echo "Installing frontend dependencies via npm ci ..."
(
  cd frontend
  PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD=1 npm ci --no-audit --no-fund
  echo "Building production frontend (frontend/dist) ..."
  npm run build
)

# 6. Verify accepted model artifacts
echo "Verifying accepted model artifacts ..."
.venv/bin/python - <<'PY'
import sys
from backend.services.artifacts import ArtifactRegistry
reg = ArtifactRegistry(verify_hashes=True)
reg.initialize()
statuses = reg.get_all_statuses()
bad = {pid: st.errors for pid, st in statuses.items() if not st.ready}
if bad:
    print("[ERROR] Artifact integrity check failed:", bad, file=sys.stderr)
    sys.exit(1)
print("Artifacts OK:", list(statuses.keys()))
PY

echo ""
echo "=== EcoVision Setup Complete ==="
echo "Next step: run ./scripts/run_web.sh to launch http://127.0.0.1:8000"
echo "Optional (image tests): .venv/bin/python scripts/fetch_verified_image_samples.py"

#!/usr/bin/env bash
# =============================================================================
# scripts/setup_environment.sh
# =============================================================================
# One-shot setup for UGVF-SEM:
#   1. create the Python 3.11 virtual environment (.venv311)
#   2. install the pinned dependencies (requirements.txt)
#   3. download the Rodare #4124 dataset
#   4. download YOLOv8n-seg + SAM2.1 ViT-H base weights
#   5. verify the installation
#
# Usage:
#   chmod +x scripts/setup_environment.sh
#   ./scripts/setup_environment.sh
#   ./scripts/setup_environment.sh --skip-dataset
#   ./scripts/setup_environment.sh --skip-models
#   ./scripts/setup_environment.sh --verify-only
#
# Works from Git Bash / WSL / Linux. On Windows the interpreter is
# .venv311/Scripts/python.exe; on Linux/macOS .venv311/bin/python.
# =============================================================================

set -euo pipefail

SKIP_DATASET=false
SKIP_MODELS=false
VERIFY_ONLY=false

for arg in "$@"; do
  case $arg in
    --skip-dataset) SKIP_DATASET=true ;;
    --skip-models)  SKIP_MODELS=true  ;;
    --verify-only)  VERIFY_ONLY=true  ;;
    --help|-h)
      echo "Usage: $0 [--skip-dataset] [--skip-models] [--verify-only]"
      exit 0 ;;
    *) echo "Unknown argument: $arg"; exit 1 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

VENV="${VENV:-.venv311}"
mkdir -p experiments/logs

venv_python() {
  if [[ -x "$VENV/Scripts/python.exe" ]]; then
    echo "$VENV/Scripts/python.exe"
  elif [[ -x "$VENV/bin/python" ]]; then
    echo "$VENV/bin/python"
  else
    echo ""
  fi
}

# ── 1. Python 3.11 environment ────────────────────────────────────────────────
PY="$(venv_python)"
if [[ -z "$PY" ]]; then
  if [[ "$VERIFY_ONLY" == true ]]; then
    echo "[ERROR] $VENV not found; run without --verify-only first." >&2
    exit 1
  fi
  BASE_PY="$(command -v python3 || command -v python || true)"
  if [[ -z "$BASE_PY" ]]; then
    echo "[ERROR] Python not found. Install Python 3.11 and retry." >&2
    exit 1
  fi
  if ! "$BASE_PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
    echo "[ERROR] Python >= 3.11 required (found $("$BASE_PY" -V 2>&1))." >&2
    exit 1
  fi
  echo "[INFO] Creating $VENV with $("$BASE_PY" -V 2>&1)"
  "$BASE_PY" -m venv "$VENV"
  PY="$(venv_python)"
fi
echo "[OK]   Interpreter: $PY"

# ── 2. Dependencies ──────────────────────────────────────────────────────────
# The extra index carries the +cu124 PyTorch wheels, which are not on PyPI.
if [[ "$VERIFY_ONLY" == false ]]; then
  echo "[INFO] Installing dependencies from requirements.txt"
  "$PY" -m pip install --upgrade pip
  "$PY" -m pip install \
    --extra-index-url https://download.pytorch.org/whl/cu124 \
    -r requirements.txt
fi

# ── 3. Dataset ───────────────────────────────────────────────────────────────
if [[ "$SKIP_DATASET" == false && "$VERIFY_ONLY" == false ]]; then
  echo "[INFO] Downloading Rodare #4124 dataset into data/"
  "$PY" download_dataset.py
fi

# ── 4. Base weights ──────────────────────────────────────────────────────────
if [[ "$SKIP_MODELS" == false && "$VERIFY_ONLY" == false ]]; then
  echo "[INFO] Downloading YOLOv8n-seg and SAM2.1 ViT-H into models/"
  "$PY" download_models.py --models-dir models
fi

# ── 5. Verification ──────────────────────────────────────────────────────────
echo "[INFO] Verifying installation"
"$PY" - <<'PYCHECK'
import sys
import torch, torchvision, ultralytics, sam2, cv2, numpy, scipy, sklearn, tifffile
from importlib.metadata import version
print(f"  python        {sys.version.split()[0]}")
print(f"  torch         {torch.__version__}  cuda_available={torch.cuda.is_available()}")
print(f"  torchvision   {torchvision.__version__}")
print(f"  ultralytics   {ultralytics.__version__}")
print(f"  numpy/scipy   {numpy.__version__} / {scipy.__version__}")
print(f"  sklearn       {sklearn.__version__}")
print(f"  tifffile      {tifffile.__version__}")
print(f"  opencv        {cv2.__version__}")
print(f"  SAM-2         {version('SAM-2')}")
PYCHECK

"$PY" download_models.py --models-dir models --verify-only || true

echo ""
echo "[OK] Setup complete."
echo "     Next: see REPRODUCING.md section 6 for the command behind every table."

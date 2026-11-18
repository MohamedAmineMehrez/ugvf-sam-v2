#!/usr/bin/env bash
# =============================================================================
# scripts/setup_environment.sh
# =============================================================================
# One-shot setup script for UGVF-SEM:
#   1. Create project directories
#   2. Install Python dependencies
#   3. Download Rodare #4124 dataset
#   4. Download YOLOv8n-seg + SAM2.1 ViT-H model weights
#   5. Verify everything is in place
#
# Usage:
#   chmod +x scripts/setup_environment.sh
#   ./scripts/setup_environment.sh
#   ./scripts/setup_environment.sh --skip-dataset    # skip dataset download
#   ./scripts/setup_environment.sh --skip-models     # skip model download
#   ./scripts/setup_environment.sh --verify-only     # only verify existing setup
# =============================================================================

set -euo pipefail   # exit on error, undefined var, pipe failure

# ── Parse flags ───────────────────────────────────────────────────────────────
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

# ── Paths (all relative to project root) ──────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

DATA_DIR="data"
MODELS_DIR="models"
LOG_FILE="experiments/logs/setup_$(date +%Y%m%d_%H%M%S).log"

# ── Colors ────────────────────────────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'  # no color

info()    { echo -e "${BLUE}[INFO]${NC}  $*" | tee -a "$LOG_FILE"; }
success() { echo -e "${GREEN}[OK]${NC}    $*" | tee -a "$LOG_FILE"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}  $*" | tee -a "$LOG_FILE"; }
error()   { echo -e "${RED}[ERROR]${NC} $*" | tee -a "$LOG_FILE"; }

# ── Header ────────────────────────────────────────────────────────────────────
mkdir -p experiments/logs
echo "============================================================" | tee "$LOG_FILE"
echo "  UGVF-SEM Environment Setup                               " | tee -a "$LOG_FILE"
echo "  $(date)                                                   " | tee -a "$LOG_FILE"
echo "============================================================" | tee -a "$LOG_FILE"

# ── 1. Check Python ───────────────────────────────────────────────────────────
info "Checking Python version …"
PYTHON=$(command -v python3 || command -v python || echo "")
if [[ -z "$PYTHON" ]]; then
  error "Python not found. Install Python 3.9+ and retry."
  exit 1
fi

PY_VERSION=$($PYTHON -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
PY_MAJOR=$($PYTHON -c "import sys; print(sys.version_info.major)")
PY_MINOR=$($PYTHON -c "import sys; print(sys.version_info.minor)")

if [[ "$PY_MAJOR" -lt 3 ]] || [[ "$PY_MAJOR" -eq 3 && "$PY_MINOR" -lt 9 ]]; then
  error "Python 3.9+ required. Found: $PY_VERSION"
  exit 1
fi
success "Python $PY_VERSION found at $PYTHON"

# ── 2. Create directory structure ────────────────────────────────────────────
info "Creating project directories …"
dirs=(
  "data/raw/images/JFL"
  "data/raw/images/ANP-10"
  "data/raw/masks/JFL"
  "data/raw/masks/ANP-10"
  "data/synthetic"
  "data/processed"
  "models/yolo"
  "models/sam2"
  "experiments/logs"
  "experiments/checkpoints"
  "experiments/results/ablation"
  "experiments/results/figures"
)
for d in "${dirs[@]}"; do
  mkdir -p "$d"
done
success "Directories created."

# ── 3. Install Python dependencies ───────────────────────────────────────────
if [[ "$VERIFY_ONLY" == false ]]; then
  info "Installing Python dependencies from requirements.txt …"
  if [[ -f "requirements.txt" ]]; then
    $PYTHON -m pip install -r requirements.txt --quiet \
      2>&1 | tee -a "$LOG_FILE" || {
      warn "Some packages failed to install. Check requirements.txt."
    }
    success "Dependencies installed."
  else
    warn "requirements.txt not found — skipping pip install."
  fi
fi

# ── 4. Download dataset ───────────────────────────────────────────────────────
if [[ "$SKIP_DATASET" == false && "$VERIFY_ONLY" == false ]]; then
  info "Downloading Rodare #4124 dataset …"
  $PYTHON data/download_rodare.py \
    --dest "$DATA_DIR/raw" \
    --zip-dir "$DATA_DIR" \
    2>&1 | tee -a "$LOG_FILE"
  success "Dataset download complete."
elif [[ "$VERIFY_ONLY" == false ]]; then
  warn "--skip-dataset: skipping dataset download."
fi

# ── 5. Download models ────────────────────────────────────────────────────────
if [[ "$SKIP_MODELS" == false && "$VERIFY_ONLY" == false ]]; then
  info "Downloading model weights …"
  $PYTHON data/download_models.py \
    --models-dir "$MODELS_DIR" \
    2>&1 | tee -a "$LOG_FILE"
  success "Model downloads complete."
elif [[ "$VERIFY_ONLY" == false ]]; then
  warn "--skip-models: skipping model downloads."
fi

# ── 6. Verify everything ─────────────────────────────────────────────────────
info "Verifying dataset …"
$PYTHON data/download_rodare.py \
  --dest "$DATA_DIR/raw" \
  --verify-only \
  2>&1 | tee -a "$LOG_FILE" || warn "Dataset verification warnings (see above)."

info "Verifying models …"
$PYTHON data/download_models.py \
  --models-dir "$MODELS_DIR" \
  --verify-only \
  2>&1 | tee -a "$LOG_FILE" || warn "Model verification warnings (see above)."

# ── 7. Final summary ─────────────────────────────────────────────────────────
echo ""
echo "============================================================"
success "Setup complete!"
echo "  Dataset   : $DATA_DIR/raw/"
echo "  Models    : $MODELS_DIR/"
echo "  Log file  : $LOG_FILE"
echo ""
echo "  Next steps:"
echo "    1. Open notebooks/01_data_exploration.ipynb"
echo "    2. Run: python train.py --config config/training_config.yaml"
echo "============================================================"

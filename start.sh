#!/usr/bin/env bash
# ============================================================
# AutoScale ML - Start all services
# Usage: ./start.sh [--with-training] [--fallback]
# ============================================================

set -e

ROOT="$(cd "$(dirname "$0")" && pwd)"
ML_DIR="$ROOT/ml"
LOG_DIR="$ROOT/log"
mkdir -p "$LOG_DIR" "$ROOT/tmp/pids"

WITH_TRAINING=0
FALLBACK=0

for arg in "$@"; do
  case $arg in
    --with-training) WITH_TRAINING=1 ;;
    --fallback)      FALLBACK=1 ;;
  esac
done



echo "============================================================"
echo "  AutoScale ML Dashboard - Startup"
echo "============================================================"

# -- Python venv ----------------------------------------------
if [ ! -d "$ML_DIR/venv" ]; then
  echo "[1/4] Creating Python virtual environment..."
  python3 -m venv "$ML_DIR/venv"
fi

echo "[1/4] Installing Python dependencies..."
source "$ML_DIR/venv/bin/activate"
pip install -q -r "$ML_DIR/requirements.txt"

# -- Training (optional) --------------------------------------
if [ "$WITH_TRAINING" = "1" ]; then
  echo "[2/4] Downloading dataset..."
  python3 "$ML_DIR/download_data.py"
  echo "[2/4] Training models..."
  python3 "$ML_DIR/train_model.py" 2>&1 | tee "$LOG_DIR/training.log"

  # Check performance - fallback if MAE > threshold
  MAE=$(python3 -c "
import json, sys
from pathlib import Path
p = Path('$ML_DIR/models/metrics.json')
if not p.exists(): sys.exit(1)
m = json.load(open(p))
best = min(m.values(), key=lambda x: x.get('mae', 1))
print(best.get('mae', 1))
" 2>/dev/null || echo "1.0")

  if python3 -c "exit(0 if float('$MAE') < 0.10 else 1)" 2>/dev/null; then
    echo "  Model performance OK (MAE=$MAE)"
  else
    echo "  WARNING: MAE=$MAE exceeds threshold (0.10). Activating fallback model..."
    python3 "$ML_DIR/fallback_model.py" 2>&1 | tee "$LOG_DIR/fallback.log"
  fi

elif [ "$FALLBACK" = "1" ]; then
  echo "[2/4] Using fallback pre-trained model..."
  python3 "$ML_DIR/fallback_model.py" 2>&1 | tee "$LOG_DIR/fallback.log"

else
  echo "[2/4] Skipping training (use --with-training to train, --fallback for pre-trained)"
  # Auto-generate fallback if no model exists
  if [ ! -f "$ML_DIR/models/best_model.joblib" ] && [ ! -f "$ML_DIR/models/lstm_model.keras" ]; then
    echo "  No model found - generating fallback model automatically..."
    python3 "$ML_DIR/fallback_model.py" 2>&1 | tee "$LOG_DIR/fallback.log"
  fi
fi

# -- Sync metrics to Rails DB ---------------------------------
echo "[3/4] Syncing model metrics to database..."
cd "$ROOT"
source ~/.rvm/scripts/rvm 2>/dev/null || true
rvm use 3.3.4 2>/dev/null || true
bundle exec rails db:seed

# -- Start Flask ML API ----------------------------------------
ML_PID_FILE="$ROOT/tmp/pids/ml_api.pid"
if [ -f "$ML_PID_FILE" ]; then
  kill "$(cat "$ML_PID_FILE")" 2>/dev/null || true
  rm -f "$ML_PID_FILE"
fi

echo "[4/4] Starting ML API server on port 5001..."
source "$ML_DIR/venv/bin/activate"
nohup python3 "$ML_DIR/serve_api.py" >> "$LOG_DIR/ml_api.log" 2>&1 &
ML_PID=$!
echo "$ML_PID" > "$ML_PID_FILE"
echo "  ML API PID: $ML_PID  (log: $LOG_DIR/ml_api.log)"

# Wait for API to be ready
echo -n "  Waiting for API..."
for i in $(seq 1 15); do
  if curl -s http://localhost:5001/health > /dev/null 2>&1; then
    echo " ready!"
    break
  fi
  echo -n "."
  sleep 1
done

# -- Start Rails server ----------------------------------------
echo ""
echo "============================================================"
echo "  Starting Rails server on http://localhost:3000"
echo "============================================================"
bundle exec rails server -p 3000

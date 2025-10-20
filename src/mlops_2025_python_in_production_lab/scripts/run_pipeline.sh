#!/usr/bin/env bash
# run_pipeline.sh

set -euo pipefail

RAW_TRAIN="../../data/titanic/train.csv"
RAW_TEST="../../data/titanic/test.csv"

PROC_DIR="../../data/processed"
PROC_TRAIN="$PROC_DIR/train_preprocessed.csv"
PROC_TEST="$PROC_DIR/test_preprocessed.csv"

FEAT_TRAIN="$PROC_DIR/train_features.csv"
FEAT_TEST="$PROC_DIR/test_features.csv"

MODEL_DIR="../../models"
MODEL_PATH="$MODEL_DIR/model.pkl"

REPORT_DIR="../../reports"
METRICS_PATH="$REPORT_DIR/metrics.json"
PRED_PATH="$REPORT_DIR/predictions.csv"

# -------- Helpers --------
ensure_dir() {
  mkdir -p "$1"
}

require_file() {
  if [[ ! -f "$1" ]]; then
    echo "[ERROR] Missing file: $1" >&2
    exit 1
  fi
}

# -------- Prep --------
ensure_dir "$PROC_DIR"
ensure_dir "$MODEL_DIR"
ensure_dir "$REPORT_DIR"

require_file "$RAW_TRAIN"

if [[ -f "$RAW_TEST" ]]; then
  HAS_TEST=1
else
  HAS_TEST=0
fi

echo "== Titanic Pipeline =="

echo "[1/5] Preprocess (train)"
python src/mlops_2025_python_in_production_lab/scripts/preprocess.py \
  --input "$RAW_TRAIN" \
  --output "$PROC_TRAIN"

if [[ $HAS_TEST -eq 1 ]]; then
  echo "[1/5] Preprocess (test)"
  python src/mlops_2025_python_in_production_lab/scripts/preprocess.py \
    --input "$RAW_TEST" \
    --output "$PROC_TEST"
fi

echo "[2/5] Featurize (train)"
python src/mlops_2025_python_in_production_lab/scripts/featurize.py \
  --input "$PROC_TRAIN" \
  --output "$FEAT_TRAIN" \
  --keep-id

if [[ $HAS_TEST -eq 1 ]]; then
  echo "[2/5] Featurize (test)"
  python src/mlops_2025_python_in_production_lab/scripts/featurize.py \
    --input "$PROC_TEST" \
    --output "$FEAT_TEST" \
    --keep-id
fi

echo "[3/5] Train"
python src/mlops_2025_python_in_production_lab/scripts/train.py \
  --input "$FEAT_TRAIN" \
  --output "$MODEL_PATH"

echo "[4/5] Evaluate"
python src/mlops_2025_python_in_production_lab/scripts/evaluate.py \
  --input "$FEAT_TRAIN" \
  --model "$MODEL_PATH" \
  --report "$METRICS_PATH"

if [[ $HAS_TEST -eq 1 ]]; then
  echo "[5/5] Predict"
  python src/mlops_2025_python_in_production_lab/scripts/predict.py \
    --input "$FEAT_TEST" \
    --model "$MODEL_PATH" \
    --output "$PRED_PATH"
  echo "Predictions → $PRED_PATH"
else
  echo "[5/5] Predict skipped (no $RAW_TEST)"
fi

echo "== Done =="
echo "Model   → $MODEL_PATH"
echo "Metrics → $METRICS_PATH"
[[ $HAS_TEST -eq 1 ]] && echo "Preds   → $PRED_PATH" || true

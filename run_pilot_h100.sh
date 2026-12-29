#!/usr/bin/env bash
# One-command RunPod H100 (80 GB) runner for the 4-Arm Factorized BPE Scaling Study.
#
# Usage on a fresh RunPod H100 SXM pod (PyTorch 2.5+ image):
#   bash run_pilot_h100.sh pilot      # Phase 1: 50M non-emb, ~4.0 GB bytes/arm (~1 hr, ~$3-4)
#   bash run_pilot_h100.sh datawall   # Phase 1B: 50M non-emb, 500 MB repeated ~8x (~1 hr, ~$3-4)
#   bash run_pilot_h100.sh scale150m  # Phase 2A: 150M non-emb, ~12 GB bytes/arm (~3-4 hrs)
#   bash run_pilot_h100.sh scale350m  # Phase 2B: 350M non-emb, ~24 GB bytes/arm (~8-10 hrs)
set -euo pipefail
cd "$(dirname "$0")"

MODE="${1:-pilot}"

# Prefer local uv venv if present, else system python3 (standard on RunPod PyTorch images)
if [ -x ".venv/bin/python" ]; then
  PY=".venv/bin/python"
else
  PY="python3"
  echo ">>> Installing lightweight dependencies into active Python environment..."
  pip install -q "tokenizers>=0.20,<1.0" datasets huggingface-hub regex matplotlib numpy
fi

case "$MODE" in
  pilot)
    DATA_DIR="data/pilot"
    RUN_DIR="runs/pilot_50m"
    if [ ! -f "$DATA_DIR/dataset_meta.json" ]; then
      echo ">>> Preparing pilot dataset (4.2 GB, V=65536 / 16384)..."
      "$PY" prepare_data.py --preset pilot --out-dir "$DATA_DIR"
    fi
    echo ">>> Running Phase 1 Pilot: 50M non-emb, 4.0 GB unique bytes/arm (1x H100 bf16 + compile)..."
    for ARM in std_65k std_16k fac_65k fac_pruned_16k; do
      "$PY" train.py \
        --data-dir "$DATA_DIR" \
        --arm "$ARM" \
        --out-dir "$RUN_DIR/$ARM" \
        --model 50m \
        --micro-batch-size 32 \
        --grad-accum 4 \
        --lr 8e-4 \
        --lr-schedule wsd \
        --warmup-steps 200 \
        --target-bytes 4000000000 \
        --eval-every 400 \
        --compile
    done
    "$PY" analyze.py --run-dir "$RUN_DIR"
    ;;

  datawall)
    DATA_DIR="data/pilot"
    RUN_DIR="runs/datawall_50m_500mb"
    if [ ! -f "$DATA_DIR/dataset_meta.json" ]; then
      echo ">>> Preparing pilot dataset first..."
      "$PY" prepare_data.py --preset pilot --out-dir "$DATA_DIR"
    fi
    echo ">>> Running Phase 1B Data-Wall: 50M non-emb, 500 MB unique docs repeated ~8 epochs..."
    for ARM in std_65k std_16k fac_65k fac_pruned_16k; do
      "$PY" train.py \
        --data-dir "$DATA_DIR" \
        --arm "$ARM" \
        --out-dir "$RUN_DIR/$ARM" \
        --model 50m \
        --micro-batch-size 32 \
        --grad-accum 4 \
        --lr 8e-4 \
        --lr-schedule wsd \
        --warmup-steps 200 \
        --max-train-bytes 500000000 \
        --target-bytes 4000000000 \
        --eval-every 400 \
        --compile
    done
    "$PY" analyze.py --run-dir "$RUN_DIR"
    ;;

  scale150m)
    DATA_DIR="data/scale"
    RUN_DIR="runs/scale_150m"
    if [ ! -f "$DATA_DIR/dataset_meta.json" ]; then
      echo ">>> Preparing scale dataset (24 GB, V=65536 / 16384)..."
      "$PY" prepare_data.py --preset scale --out-dir "$DATA_DIR"
    fi
    echo ">>> Running Phase 2A Scale Check: 150M non-emb, 12.0 GB bytes/arm..."
    for ARM in std_65k std_16k fac_65k fac_pruned_16k; do
      "$PY" train.py \
        --data-dir "$DATA_DIR" \
        --arm "$ARM" \
        --out-dir "$RUN_DIR/$ARM" \
        --model 150m \
        --micro-batch-size 32 \
        --grad-accum 8 \
        --lr 6e-4 \
        --lr-schedule wsd \
        --warmup-steps 300 \
        --target-bytes 12000000000 \
        --eval-every 600 \
        --compile
    done
    "$PY" analyze.py --run-dir "$RUN_DIR"
    ;;

  scale350m)
    DATA_DIR="data/scale"
    RUN_DIR="runs/scale_350m"
    if [ ! -f "$DATA_DIR/dataset_meta.json" ]; then
      echo ">>> Preparing scale dataset (24 GB, V=65536 / 16384)..."
      "$PY" prepare_data.py --preset scale --out-dir "$DATA_DIR"
    fi
    echo ">>> Running Phase 2B Scale Check: 350M non-emb, 24.0 GB bytes/arm..."
    for ARM in std_65k std_16k fac_65k fac_pruned_16k; do
      "$PY" train.py \
        --data-dir "$DATA_DIR" \
        --arm "$ARM" \
        --out-dir "$RUN_DIR/$ARM" \
        --model 350m \
        --micro-batch-size 16 \
        --grad-accum 16 \
        --lr 4e-4 \
        --lr-schedule wsd \
        --warmup-steps 400 \
        --target-bytes 24000000000 \
        --eval-every 800 \
        --compile
    done
    "$PY" analyze.py --run-dir "$RUN_DIR"
    ;;

  *)
    echo "Unknown mode: $MODE (choose: pilot | datawall | scale150m | scale350m)"
    exit 1
    ;;
esac

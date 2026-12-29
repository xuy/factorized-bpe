#!/usr/bin/env bash
# End-to-end local verification on Mac (Apple Silicon MPS) or CPU (~2-3 minutes).
# Verifies: 4-arm tokenizer training, Arm D leaf-closed pruning, 100% UTF-8 lossless
# roundtrip on real HF validation windows, matched N_non_emb training, exact BPB,
# diagnostic probes, and comparative analysis/plots.
set -euo pipefail
cd "$(dirname "$0")"

PY=".venv/bin/python"
DATA_DIR="data/smoke"
RUN_DIR="runs/smoke"

if [ ! -f "$DATA_DIR/dataset_meta.json" ]; then
  echo ">>> [1/3] Preparing smoke dataset & 4-arm tokenizers..."
  "$PY" prepare_data.py --preset smoke --out-dir "$DATA_DIR"
else
  echo ">>> [1/3] Reusing existing $DATA_DIR (delete it to rebuild)."
fi

echo ">>> [2/3] Running 4-arm smoke training (3.2M non-emb, 6 MB target bytes/arm)..."
for ARM in std_65k std_16k fac_65k fac_pruned_16k; do
  "$PY" train.py \
    --data-dir "$DATA_DIR" \
    --arm "$ARM" \
    --out-dir "$RUN_DIR/$ARM" \
    --model smoke \
    --micro-batch-size 8 \
    --grad-accum 2 \
    --lr 1e-3 \
    --lr-schedule wsd \
    --warmup-steps 20 \
    --target-bytes 6000000 \
    --eval-every 50 \
    --max-val-windows 40
done

echo ">>> [3/3] Analyzing results & generating curves..."
"$PY" analyze.py --run-dir "$RUN_DIR"

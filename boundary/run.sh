#!/bin/bash
set -eu
export OMP_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=3
while [ ! -s out/manifest.json ]; do sleep 3; done
i=0
for a in std_gpt4 std_o200k std_clean fac_w_only; do
    CUDA_VISIBLE_DEVICES=$i python -u "${FIT_SCRIPT:-boundary/fit.py}" "$a" >"$a.log" 2>&1 &
    i=$((i+1))
done
wait

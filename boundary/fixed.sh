#!/bin/bash
set -eu
export OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=2
worker(){
    export CUDA_VISIBLE_DEVICES=$1
    for seed in 1337 2026 4242; do
        until [ -f "out/spans-$2-rich-$seed.json" ]; do sleep 4; done
    done
    shift 2
    for run in "$@";do
        python -u "${FIT_SCRIPT:-boundary/fit.py}" "${run%-*}" "${run#*-}" >"$run.fixed" 2>&1
    done
}
worker 0 std_gpt4 std_clean-1337 fac_w_only-4242 &
worker 1 std_o200k fac_w_only-1337 std_clean-4242 &
worker 2 std_clean std_clean-2026 &
worker 3 fac_w_only fac_w_only-2026 &
wait

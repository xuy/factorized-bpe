# Reproducing the boundary study

## Analyze the saved predictions offline

From `scaling_exp`, use its Python environment with NumPy and Matplotlib.

```bash
.venv/bin/python boundary/analyze.py
.venv/bin/python boundary/plot.py
```

These regenerate [summary.json](summary.json) and [comparison.png](comparison.png). The input files in [results](results/) contain per-repository, per-window or per-table measurements. The Qwen recall and collision arrays in the summary are ordered by candidate accuracy, candidate bits, unrestricted top-1 and unrestricted bits. The natural continuation arrays are ordered by mean bits per token, token accuracy, first-token bits and first-token accuracy. Each interval is estimate, lower, upper. Directions use 0 for space, 1 for dot and 2 for underscore, table first. The span order is first, same, changed, other. Each span count pair is occurrences and bytes.

## Repeat the runs

Run in a clean scratch directory with Python 3.11. Copy the following files from `scaling_exp` into that directory, preserving the `boundary` subdirectory. No account files are needed.

```text
train.py  tokenizer_suite.py  scale_trend_tokenizers.py  prepare_trend_data.py
boundary/*.py  boundary/*.sh  boundary/vocab/  boundary/results/
```

We used the RunPod PyTorch 2.8 CUDA 12.8.1 Ubuntu 22.04 image, which reported torch 2.8.0.dev20250319+cu128. Use GPU PyTorch with BF16, tokenizers 0.22.2 and a separate environment for each block. The scratch runs used NumPy 2.1.2, pyarrow 18.1.0, huggingface_hub 0.36.0 and regex. The Qwen runs used transformers 5.5.4 and accelerate 1.12.0. A separate test installation of Torch 2.10 was never used for scoring. Pinning the original weight revisions is handled by fetch.py. No remote model code is executed.

### Scratch training

The following commands assume four GPUs, one per arm, and about 45 GB of free disk. Keep outputs on fast local disk. `restore.py` unpacks the four original BPEs and recreates the English test windows from FineWeb-Edu if absent. `prepare.py` uses the fixed revisions and shards in its source, then saves the corpus hashes in `out/manifest.json`. Compare to the supplied manifest before training. These jobs use millions of public text tokens. Only the fitted tokenizers and scores are included here.

```bash
export PYTHONPATH="$PWD:$PWD/boundary" OMP_NUM_THREADS=1
python boundary/restore.py
python boundary/prepare.py
cmp out/manifest.json boundary/results/manifest.json
bash boundary/run.sh
python boundary/spans.py
i=0
for arm in std_gpt4 std_o200k std_clean fac_w_only; do
    CUDA_VISIBLE_DEVICES=$i python boundary/spans.py "$arm" &
    i=$((i+1))
done
wait
bash boundary/fixed.sh
```

The fixed-token launcher waits for each GPU's span files and can overlap the initial run. It assumes successful earlier stages. Expect 24 base, 24 span and six fixed-token score files. Scoring the spans reloads each checkpoint in eager mode, verifies the byte partition, and requires the BPB difference from the main evaluation to stay below 0.0005 per language group. A stricter initial check on individual files exposed minor numerical differences after reloading. We kept the original aggregate scores for the headline analysis.

### Qwen and natural inputs

Use the exact 35B tokenizer JSON as `qwen.json` in the scratch directory. Both checkpoints have the same tokenizer file. It is available from `35B-A3B/tokenizer.json` after fetch.py. Then run the following commands in the scratch environment.

```bash
python boundary/coverage.py
python boundary/natural.py
```

Transfer only `natural-input.json` to the Qwen working directory. It is generated from the held-out files and omitted from the results. The 35B BF16 run used one H200. The complete procedure in the Qwen environment is below, with the transfer between fetching and scoring.

```bash
export OMP_NUM_THREADS=1
python boundary/fetch.py
# Generate and copy natural-input.json as above.
for model in 0.8B 35B-A3B; do
    python boundary/recall.py "$model" --bs 192
    python boundary/recall.py "$model" --bs 192 --collision
    python boundary/continuation.py "$model"
done
```

For a new analysis, place the 56 scratch JSON files from `out/` and six Qwen score files from the working directory into a **new copy** of `boundary/results/`. The scripts verify counts, target alignment, common bytes, tokenizer hashes or exact decoded prompts where relevant. Seeds fix sampling, not all BF16 kernel behavior. Neither model weights nor API keys are in the result files.

### Follow-up with full parameter updates on Qwen3.5-0.8B

This block needs transformers, accelerate, pyarrow and the scratch data dependencies together. Use a separate working directory with the same source layout, the `0.8B` model folder and the original result files. The original evaluation set can also be recreated by copying `natural-input.json` to `test.json` instead of running restore_test.py.

```bash
export PYTHONPATH="$PWD:$PWD/boundary" OMP_NUM_THREADS=1
python boundary/restore_test.py
mkdir -p fresh
(
    cd fresh
    ln -s ../0.8B 0.8B
    python ../boundary/adapt_data.py 0.8B/tokenizer.json
    python ../boundary/adapt.py native
    python ../boundary/adapt.py clean
)
python boundary/audit.py
```

Copy `fresh/adapt-native.json`, `fresh/adapt-clean.json` and `audit.json` to the analysis copy of results. The adaptation summary keys are train format followed by test format, with clean meaning the two prefix splits. Arrays give bits per token then token accuracy. “Matched difference” compares split training and testing against native training and testing. “Interaction” compares the split penalty between checkpoints. The secondary original-cohort analysis masks exact overlaps using the audit. The main fresh cohort is disjoint by construction.

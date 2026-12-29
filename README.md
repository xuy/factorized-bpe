# Decomposing Factorized BPE: Single-Marker `<W>` Tokenization Across Scale and Code

**Eric Xu** (ai.codes) — **[Read the Paper (PDF)](paper/main.pdf)** · **[LaTeX Source](paper/main.tex)** · **[Results Index](results/README.md)** · **[Exposure & Qwen Follow-Up](boundary/REPORT.md)**

> Clean-room, 100% open-data code, tokenizer definitions, training logs, and per-example evaluation artifacts for **85+ controlled experiments** spanning `25M → 85M → 200M` from-scratch scaling (`30.7×` compute), a paired `1.25%` vs.\ `25%` code-exposure and equal-token study, and pretrained Qwen2.5-1.5B / Qwen3.5-0.8B / Qwen3.5-35B-A3B interventions.

![Multi-Scale Tokenizer Decomposition](results/trend_clean/trend_curves.png)

---

## Key Findings

1. **Component attribution is domain-orthogonal (`50M` ablation, 12 runs):** Static punctuation isolation (**Clean Static**, `std_clean`) delivers the coding gain, free-space unification delivers English and Multilingual gains, and `<CAP>` folding adds zero BPB benefit at `V = 65,536`.
2. **Dual-marker `<S>…<E>` suffers a widening `camelCase` penalty across `30.7×` compute:** Wrapping whole words splits `camelCase` subwords into four surface forms (`38.3%` of the 65k vocabulary consumed by half-wrapped boundary fragments). Relative to **Clean Static**, its `camelCase` penalty grows monotonically (`+0.045 → +0.063 → +0.075` Iso-FLOP BPB across `25M → 85M → 200M`), pushing it behind a static tokenizer overall by `200M`.
3. **Single-Marker `<W>` (`fac_w_only`) solves suffix fragmentation with a 1-line lossless decoder:** Tracking only whether the previous decoded Unicode character belongs to the wrapped letter class (`emit ' ' iff prev_char ∈ W`) eliminates `<E>` completely while keeping 100% UTF-8 losslessness and full space unification. It ranks **first overall at every scale (`25M`, `85M`, `200M`)**, cuts `<S>…<E>`'s `camelCase` tax by ~68%, wins 200M LAMBADA BPB (`1.0371` vs. `1.1213` GPT-4 BPE), and strictly Pareto-dominates both Clean Static and Dual-Marker `<S>…<E>` in UTF-8 bytes/token (`4.347` vs. `4.322` and `4.276`).
4. **Code exposure and equal-token stress test (`boundary/`, 30 scratch runs):** Raising realized code exposure from `1.25%` (the `1.16%` regime of our 3-scale shard) to `25%` cuts Clean Static's code win by **69%**, yet at `25%` code and **equal training tokens** (`70.64M`), **Single-Marker `<W>`** still lowers code BPB by **`4.3%` (`-0.0483` BPB)** with neutral English—at a `+26.2%` code token cost.
5. **Pretrained checkpoints (`Qwen2.5-1.5B`, `Qwen3.5-0.8B / 35B-A3B`):** Outer-shell vocabulary transplantation onto frozen trunks recovers a surprising fraction of performance yet leaves a persistent gap, and direct prefix splitting on untouched Qwen3.5 weights helps synthetic lookup (`73.4% → 92.9%` on 0.8B) while hurting natural code continuation (`+0.0848` / `+0.0242` bits/token).

![Exposure and Pretrained Model Summary](boundary/comparison.png)

---

## Repository Structure

| Path | Contents |
| :--- | :--- |
| [`paper/`](paper/) | Paper PDF ([`main.pdf`](paper/main.pdf)), LaTeX source ([`main.tex`](paper/main.tex), [`references.bib`](paper/references.bib)), vector figures, and clean arXiv source bundle ([`arxiv_submission.tar.gz`](paper/arxiv_submission.tar.gz)). |
| [`runs/`](runs/) | Full per-run `config.json`, `metrics.jsonl`, `iso_flop_result.json`, `iso_byte_result.json`, and `downstream_result.json` across all 6 studies (including all 25 runs in [`runs/trend_3scale/`](runs/trend_3scale/)). |
| [`results/`](results/) | Aggregated JSON summaries, publication figures, and [`results/README.md`](results/README.md) master index. |
| [`boundary/`](boundary/) | Complete `1.25%` vs. `25%` code exposure, equal-token, aligned byte-span, and Qwen3.5-0.8B / 35B-A3B code, report ([`REPORT.md`](boundary/REPORT.md)), reproduction guide ([`REPRODUCE.md`](boundary/REPRODUCE.md)), trained vocabularies, and per-example JSON results. |
| `scale_trend_tokenizers.py`, `prepare_trend_data.py`, `train_trend.py`, `eval_downstream.py`, `analyze_trend.py` | 5-arm (`std_gpt4`, `std_o200k`, `std_clean`, `fac_nocap`, `fac_w_only`), 3-scale (`25M → 85M → 200M`) Branch-and-Cooldown training and downstream evaluation suite. |
| `ablation_tokenizers.py`, `train_ablation.py`, `analyze_ablation.py` | `50M` 4-arm incremental component ablation (`CleanRegex`, `<S>…<E>`, `<CAP>`, 2 seeds + 3 LRs). |
| `shell_transplant.py`, `prepare_transplant_data.py`, `analyze_transplant.py` | Qwen2.5-1.5B frozen-trunk shell transplantation study. |
| `tokenizer_suite.py`, `prepare_data.py`, `train.py`, `analyze.py` | `50M` Fresh, `50M` Data-Wall, and `156M` surgical `16k` vocabulary pruning suite. |

---

## Reproducing Figures & Tables Locally

All public datasets are fetched automatically from HuggingFace (`HuggingFaceFW/fineweb-edu`, `nick007x/github-code-2025`, `wikimedia/wikipedia`). To re-generate the 3-scale summary tables and publication plots from the archived runs in seconds:

```bash
uv sync
uv run python analyze_trend.py --run-dir runs/trend_3scale --meta-path results/trend_clean/dataset_meta.json
```

See [`boundary/REPRODUCE.md`](boundary/REPRODUCE.md) for reproducing the exposure, equal-token, span, and Qwen3.5 experiments.

## Citation

```bibtex
@article{xu2026factorizedbpe,
  title   = {Decomposing Factorized BPE: Single-Marker <W> Tokenization Across Scale and Code},
  author  = {Xu, Eric},
  year    = {2026},
  url     = {https://github.com/xuy/factorized-bpe}
}
```

## License

MIT License — see [`LICENSE`](LICENSE).

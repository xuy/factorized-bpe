# Clean Multi-Scale Tokenizer Trend & Single-Marker `<W>` Study (`25M → 85M → 200M`, `30.7×` Compute)

> **Important corpus-exposure qualifier:** The packed 5.45 GB training shard ([`dataset_meta.json`](results/trend_clean/dataset_meta.json)) exhausted its single GitHub Parquet shard and contained **1.16% code by bytes** (`81.92%` English, `16.92%` Multilingual), while the weighted summary score uses the original `70 / 25 / 5` target weights. Our follow-up study ([`boundary/REPORT.md`](boundary/REPORT.md)) directly tests **`1.25%` vs. `25%` code exposure** and **equal-token budgets**, showing that `std_clean`'s code gain shrinks by ~69% at `25%` code (`-0.055` fixed-byte, `-0.028` fixed-token) while **`fac_w_only` still wins by `-0.0483` BPB (`-4.3%`) on code at equal training tokens** with neutral English.

## Executive Summary

Across **25 complete runs** spanning **5 tokenizers** (`V = 65,536`, identical architecture, exact post-cooldown Branch-and-Cooldown) and a **`30.7×` training-compute span** (`25M / 1.0 GB` × 2 seeds → `85M / 2.5 GB` × 2 seeds → `200M / 4.5 GB` + downstream benchmarks):

1. **Modern `o200k` regex (`std_o200k`) is nearly identical to `cl100k` (`std_gpt4`):** At 200M, `std_o200k` improves weighted BPB by only `-0.0023` Iso-FLOP / `-0.0019` Iso-Byte (`-0.017` on `camelCase`, `+0.002` on `snake_case`, `0.000` on English/Multilingual). Both GPT-family baselines suffer from the same punctuation-gluing and leading-space duplication artifacts.
2. **Trick 1 — Clean Non-Gluing Regex (`std_clean`, 100% static `tiktoken`-compatible):**
   - Delivers a large, scale-persistent coding gain across all 3 scales in this low-code mixture (`-0.133 → -0.122 → -0.113` `snake_case`; `-0.123 → -0.119 → -0.108` `camelCase` Iso-FLOP), with a small English/Multilingual tax (`+0.005` / `+0.010` Iso-FLOP at 200M) and `+26%` code token length.
3. **Trick 2 — Dual-Marker `<S>…<E>` Free-Space BPE (`fac_nocap`):**
   - Improves English (`-0.016 → -0.010 → -0.006` vs. `std_clean`) and Multilingual (`-0.028 → -0.014 → -0.013` vs. `std_clean`), and matches `std_clean` on `snake_case` code.
   - **Structural `camelCase` tax widens monotonically across `30.7×` compute:** Relative to `std_clean`, `<S>…<E>`'s `camelCase` penalty grew from **`+0.0450` (`25M`) → `+0.0626` (`85M`) → `+0.0749` (`200M` Iso-FLOP; `+0.0661` Iso-Byte)**, causing `fac_nocap` to fall *behind* static `std_clean` on overall weighted BPB at 200M (`1.0316` vs. `1.0265` Iso-FLOP; `1.0273` vs. `1.0239` Iso-Byte).
4. **Our Clean-Room Improvement — Single-Marker `<W>` Free-Space BPE (`fac_w_only`):**
   - Drops `<E>` completely using a 1-line deterministic Unicode letter-boundary decoder (`100%` UTF-8 lossless) and **ranks `#1` overall at ALL 3 scales (`25M`, `85M`, `200M`) on BOTH Iso-FLOP and Iso-Byte**:
     - **200M Overall:** **`1.0198` Iso-FLOP** (`-0.0306` vs. `std_gpt4`, `-0.0284` vs. `std_o200k`, `-0.0066` vs. `std_clean`, `-0.0117` vs. `fac_nocap`) and **`1.0171` Iso-Byte** (`-0.0329` vs. `std_gpt4`, `-0.0311` vs. `std_o200k`).
     - **200M English:** `#1` of all 5 arms (`1.0305` Iso-FLOP / `1.0284` Iso-Byte; `-0.0099` vs. `std_clean`, `-0.0052` vs. `std_gpt4`).
     - **200M `snake_case` Code:** `#1` of all 5 arms at ALL 3 scales (`1.0356` Iso-FLOP / `1.0290` Iso-Byte; `-0.130` vs. `std_gpt4`, `-0.016` vs. `std_clean`).
     - **200M `camelCase` Code:** Cuts `<S>…<E>`'s penalty vs. `std_clean` by **~68%** (`+0.0749 → +0.0238` Iso-FLOP; `+0.0661 → +0.0229` Iso-Byte).
     - **200M Downstream:** **`#1` on LAMBADA final-word BPB (`1.0371` vs. `1.1213` GPT-4 / `1.0680` o200k / `1.0690` clean)** and **`#1` on HellaSwag (`37.8%`)**, while strictly Pareto-dominating both `std_clean` and `fac_nocap` in UTF-8 bytes/token (`4.347` overall vs. `4.322` and `4.276`).

---

## 1. Corpus & Held-Out Fertility (`V = 65,536`, 100% Lossless)

| Arm (`V = 65,536`) | Eng tok/B | `snake_case` tok/B | `camelCase` tok/B | Multi tok/B | Train B/tok | Rel. Tokens Overall |
|---|---:|---:|---:|---:|---:|---:|
| `0: std_gpt4` (`cl100k`) | 0.2146 | 0.2698 | 0.2527 | 0.2537 | 4.4591 | `1.000×` |
| `1: std_o200k` (`o200k`) | **0.2141** | 0.2698 | 0.2551 | **0.2530** | **4.5004** | **`0.991×`** |
| `2: std_clean` (static) | 0.2215 | 0.3411 | **0.3186** | 0.2589 | 4.3220 | `1.032×` |
| `3: fac_nocap` (`<S>…<E>`) | 0.2228 | 0.3459 | 0.3263 | 0.2670 | 4.2758 | `1.043×` |
| **`4: fac_w_only` (`<W>`)** | 0.2206 | **0.3400** | 0.3189 | 0.2569 | 4.3468 | `1.026×` |

---

## 2. Exact Post-Cooldown Results (`25M → 85M → 200M`, `30.7×` Compute)

All numbers are exact post-cooldown BPB (lower is better) via Branch-and-Cooldown (`zero` WSD cooldown asymmetry on both axes).

### A. Exact Post-Cooldown **Iso-FLOP**

| Scale (`Non-Emb FLOPs`) | Arm | `n` | Weighted | English | `snake_case` Code | `camelCase` Code | Multilingual |
|---|---|---:|---:|---:|---:|---:|---:|
| **`25M / 1.0 GB`** | `std_gpt4` | 2 | `1.2843 ± 0.0003` | `1.2236 ± 0.0002` | `1.5252 ± 0.0002` | `1.3544 ± 0.0037` | `1.3573 ± 0.0003` |
| *`4.59e16` FLOPs* | `std_o200k` | 2 | `1.2815 ± 0.0018` | `1.2219 ± 0.0000` | `1.5285 ± 0.0147` | `1.3400 ± 0.0012` | `1.3525 ± 0.0025` |
| | `std_clean` | 2 | `1.2568 ± 0.0042` | `1.2295 ± 0.0035` | `1.3924 ± 0.0018` | **`1.2314 ± 0.0117`** | `1.3637 ± 0.0018` |
| | `fac_nocap` | 2 | `1.2493 ± 0.0020` | `1.2131 ± 0.0006` | `1.3902 ± 0.0072` | `1.2764 ± 0.0071` | **`1.3360 ± 0.0036`** |
| | **`fac_w_only`** | 2 | **`1.2427 ± 0.0021`** | **`1.2116 ± 0.0012`** | **`1.3724 ± 0.0053`** | `1.2460 ± 0.0140` | `1.3450 ± 0.0038` |
| **`85M / 2.5 GB`** | `std_gpt4` | 2 | `1.1329 ± 0.0002` | `1.1037 ± 0.0011` | `1.2842 ± 0.0015` | `1.1261 ± 0.0038` | `1.1811 ± 0.0012` |
| *`3.49e17` FLOPs (`7.6×`)* | `std_o200k` | 2 | `1.1299 ± 0.0007` | `1.1022 ± 0.0006` | `1.2919 ± 0.0015` | `1.1032 ± 0.0038` | `1.1797 ± 0.0008` |
| | `std_clean` | 2 | `1.1041 ± 0.0008` | `1.1054 ± 0.0008` | `1.1626 ± 0.0012` | **`1.0069 ± 0.0031`** | `1.1832 ± 0.0009` |
| | `fac_nocap` | 2 | `1.1045 ± 0.0015` | `1.0953 ± 0.0016` | `1.1646 ± 0.0011` | `1.0695 ± 0.0034` | **`1.1691 ± 0.0010`** |
| | **`fac_w_only`** | 2 | **`1.0968 ± 0.0013`** | **`1.0944 ± 0.0001`** | **`1.1509 ± 0.0066`** | `1.0262 ± 0.0041` | `1.1726 ± 0.0016` |
| **`200M / 4.5 GB`** | `std_gpt4` | 1 | `1.0504` | `1.0357` | `1.1652` | `1.0067` | `1.0792` |
| *`1.41e18` FLOPs (`30.7×`)* | `std_o200k` | 1 | `1.0482` | `1.0352` | `1.1673` | `0.9896` | `1.0786` |
| | `std_clean` | 1 | `1.0265` | `1.0403` | `1.0519` | **`0.8983`** | `1.0895` |
| | `fac_nocap` | 1 | `1.0316` | `1.0340` | `1.0583` | `0.9732` | `1.0766` |
| | **`fac_w_only`** | 1 | **`1.0198`** | **`1.0305`** | **`1.0356`** | `0.9221` | **`1.0763`** |

### B. Exact Post-Cooldown **Iso-Byte**

| Scale | Arm | `n` | Weighted | English | `snake_case` Code | `camelCase` Code | Multilingual |
|---|---|---:|---:|---:|---:|---:|---:|
| **`25M / 1.0 GB`** | `std_gpt4` | 2 | `1.2843 ± 0.0003` | `1.2236 ± 0.0002` | `1.5252 ± 0.0002` | `1.3544 ± 0.0037` | `1.3573 ± 0.0003` |
| | `std_o200k` | 2 | `1.2815 ± 0.0018` | `1.2219 ± 0.0000` | `1.5285 ± 0.0147` | `1.3400 ± 0.0012` | `1.3525 ± 0.0025` |
| | `std_clean` | 2 | `1.2528 ± 0.0038` | `1.2259 ± 0.0030` | `1.3879 ± 0.0009` | **`1.2259 ± 0.0108`** | `1.3596 ± 0.0041` |
| | `fac_nocap` | 2 | `1.2437 ± 0.0027` | **`1.2089 ± 0.0015`** | `1.3821 ± 0.0060` | `1.2654 ± 0.0086` | **`1.3306 ± 0.0036`** |
| | **`fac_w_only`** | 2 | **`1.2394 ± 0.0023`** | `1.2090 ± 0.0005` | **`1.3655 ± 0.0001`** | `1.2428 ± 0.0148` | `1.3403 ± 0.0024` |
| **`85M / 2.5 GB`** | `std_gpt4` | 2 | `1.1329 ± 0.0002` | `1.1037 ± 0.0011` | `1.2842 ± 0.0015` | `1.1261 ± 0.0038` | `1.1811 ± 0.0012` |
| | `std_o200k` | 2 | `1.1299 ± 0.0007` | `1.1022 ± 0.0006` | `1.2919 ± 0.0015` | `1.1032 ± 0.0038` | `1.1797 ± 0.0008` |
| | `std_clean` | 2 | `1.1012 ± 0.0013` | `1.1027 ± 0.0006` | `1.1590 ± 0.0013` | **`1.0034 ± 0.0071`** | `1.1797 ± 0.0019` |
| | `fac_nocap` | 2 | `1.1013 ± 0.0013` | `1.0937 ± 0.0018` | `1.1575 ± 0.0009` | `1.0618 ± 0.0013` | **`1.1662 ± 0.0000`** |
| | **`fac_w_only`** | 2 | **`1.0940 ± 0.0009`** | **`1.0925 ± 0.0002`** | **`1.1432 ± 0.0068`** | `1.0231 ± 0.0015` | `1.1696 ± 0.0003` |
| **`200M / 4.5 GB`** | `std_gpt4` | 1 | `1.0500` | `1.0352` | `1.1653` | `1.0065` | `1.0785` |
| | `std_o200k` | 1 | `1.0482` | `1.0352` | `1.1673` | `0.9896` | `1.0786` |
| | `std_clean` | 1 | `1.0239` | `1.0381` | `1.0472` | **`0.8970`** | `1.0842` |
| | `fac_nocap` | 1 | `1.0273` | `1.0308` | `1.0552` | `0.9632` | **`1.0693`** |
| | **`fac_w_only`** | 1 | **`1.0171`** | **`1.0284`** | **`1.0290`** | `0.9200` | `1.0722` |

![Clean 3-Scale Tokenizer Decomposition](results/trend_clean/trend_curves.png)

---

## 3. Tokenizer-Invariant Downstream Benchmarks (`200M / 4.5 GB`)

All multiple-choice tasks use byte-normalized log-likelihood (`n=500` each); LAMBADA reports exact final-word BPB (`n=400`); CUTE (`n=80`), Code-ID (`n=40` each), and 3-digit arithmetic (`n=60`) are diagnostic probes.

| 200M Arm | ARC-Easy ↑ | HellaSwag ↑ | OpenBookQA ↑ | LAMBADA BPB ↓ | CUTE Char ↑ | ID-Snake ↑ | ID-Camel ↑ | Arith-3d ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0: std_gpt4` | 45.0% | 37.4% | 28.8% | 1.1213 | **50.0%** | 100.0% | 97.5% | 26.7% |
| `1: std_o200k` | 47.0% | 37.2% | 27.6% | 1.0680 | 45.0% | 97.5% | 100.0% | 26.7% |
| `2: std_clean` | 48.0% | 36.8% | 28.6% | 1.0690 | 42.5% | 100.0% | 100.0% | **30.0%** |
| `3: fac_nocap` | **48.4%** | 37.4% | **30.0%** | 1.0411 | 42.5% | 100.0% | 100.0% | 23.3% |
| **`4: fac_w_only`** | 47.2% | **37.8%** | 29.4% | **1.0371** | 41.2% | 100.0% | 100.0% | 20.0% |

![Quality vs Decode Efficiency Pareto](results/trend_clean/pareto_latency.png)

*(Note on throughput: `std_gpt4`/`std_o200k`/`std_clean` ran on H100 NVL at `263k tok/s` bs=16; `fac_nocap`/`fac_w_only` ran on H100 SXM5 at `377k tok/s` bs=16. Because all 5 models share identical `200M / V=65,536` architecture and FLOPs/token, the Pareto plot uses exact architecture-invariant UTF-8 Bytes/Token.)*

---

## 4. Scaling-Slope Summary (`25M → 85M → 200M`, `30.7×` Compute, Iso-FLOP ΔBPB)

| Comparison | Domain | `25M` (n=2) | `85M` (n=2) | `200M` (n=1) | Scaling Verdict |
|---|---|---:|---:|---:|---|
| **`CleanRegex` vs. `GPT-4`** | `snake_case` Code | `-0.1328` | `-0.1216` | **`-0.1133`** | Large, slow attenuation (note 1.16% code mix) |
| **`CleanRegex` vs. `GPT-4`** | `camelCase` Code | `-0.1231` | `-0.1192` | **`-0.1084`** | Large, slow attenuation (note 1.16% code mix) |
| **`<S>…<E>` vs. `CleanRegex`** | English Prose | `-0.0164` | `-0.0100` | **`-0.0063`** | Positive, narrows gradually with scale |
| **`<S>…<E>` vs. `CleanRegex`** | `camelCase` Code | `+0.0450` | `+0.0626` | **`+0.0749`** | **Structural tax WIDENS monotonically** |
| **`Single-Marker <W>` vs. `CleanRegex`** | English Prose | `-0.0179` | `-0.0110` | **`-0.0099`** | Beats `<S>…<E>` & persists to 200M |
| **`Single-Marker <W>` vs. `CleanRegex`** | `snake_case` Code | `-0.0200` | `-0.0117` | **`-0.0163`** | Persistent win over even `std_clean` |
| **`Single-Marker <W>` vs. `CleanRegex`** | `camelCase` Code | `+0.0147` | `+0.0193` | **`+0.0238`** | Cuts `<S>…<E>` tax by ~68% across all 3 scales |
| **`Single-Marker <W>` vs. `GPT-4`** | English Prose | `-0.0120` | `-0.0093` | **`-0.0052`** | Positive, narrows with scale |
| **`Single-Marker <W>` vs. `GPT-4`** | Multilingual | `-0.0123` | `-0.0085` | **`-0.0029`** | Positive, narrows toward parity by 200M |
| **`Single-Marker <W>` vs. `GPT-4`** | **Overall Weighted** | **`-0.0416`** | **`-0.0361`** | **`-0.0306`** | **#1 overall at ALL 3 scales** |

### Archived Artifacts
- Code: [`scale_trend_tokenizers.py`](scale_trend_tokenizers.py), [`prepare_trend_data.py`](prepare_trend_data.py), [`train_trend.py`](train_trend.py), [`eval_downstream.py`](eval_downstream.py), [`analyze_trend.py`](analyze_trend.py)
- Canonical merged runs (`25` runs): [`runs/trend_3scale/`](runs/trend_3scale/)
- Durable summaries & figures: [`results/trend_clean/summary.json`](results/trend_clean/summary.json), [`results/trend_clean/trend_curves.png`](results/trend_clean/trend_curves.png), [`results/trend_clean/trend_curves.pdf`](results/trend_clean/trend_curves.pdf), [`results/trend_clean/pareto_latency.png`](results/trend_clean/pareto_latency.png), [`results/trend_clean/pareto_latency.pdf`](results/trend_clean/pareto_latency.pdf), [`results/trend_clean/dataset_meta.json`](results/trend_clean/dataset_meta.json)

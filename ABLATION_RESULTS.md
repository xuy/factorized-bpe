# Bulletproof 4-Arm Incremental Component Ablation (`V = 65,536`, Multi-Seed)

## Executive Summary

Following our initial scaling study ([SCALING_RESULTS.md](SCALING_RESULTS.md)) and Qwen2.5-1.5B shell-transplantation study ([SHELL_TRANSPLANT_RESULTS.md](SHELL_TRANSPLANT_RESULTS.md)), we ran a **12-run, multi-seed, zero-confounder incremental component ablation** to test *which exact design choice* actually causes Factorized BPE's from-scratch advantage over GPT-4/`tiktoken` BPE.

**The headline discovery surprised us and directly corrects any blanket claim that full Factorized BPE is uniformly best:**

1. **The two mechanisms inside Factorized BPE have *completely orthogonal* domain effects:**
   - **Step 1 — `CleanRegex` (`std_clean` vs. `std_gpt4`, 100% static `tiktoken`/vLLM/`xgrammar`-compatible BPE):** Simply changing the pre-tokenization regex so punctuation and newlines (`_`, `(`, `.`, `\n`) never glue onto letters delivers a **massive `-0.0522` Iso-FLOP / `-0.0610` Iso-Byte BPB win on multi-language code** (`1.3514 ± 0.0007` vs. `1.4037 ± 0.0092` Iso-FLOP), while leaving English (`+0.0008`) and Multilingual (`-0.0002`) completely flat.
   - **Step 2 — `FreeSpace / <S><E>` (`fac_nocap` vs. `std_clean`):** Adding explicit word-boundary wrappers (`<S>…<E>`) and implicit inter-word spaces delivers a **rock-solid `-0.0118` Iso-FLOP / `-0.0128` Iso-Byte win on English prose** (`±0.0002` seed std!) and **`-0.0175` / `-0.0178` on 8-script Multilingual** (`±0.0002` seed std!) — **at the direct expense of giving back ~62% of `std_clean`'s multi-language code gain (`+0.0323` Iso-FLOP / `+0.0385` Iso-Byte)** and introducing higher seed variance on code.
   - **Step 3 — `<CAP>` TitleCase folding (`fac_full` vs. `fac_nocap`):** At `V = 65,536`, folding TitleCase words into `<CAP> + lowercase` provides **zero BPB improvement on English (`+0.0009`), Multilingual (`+0.0025`), or Code (`+0.0100` Iso-FLOP / `+0.0061` Iso-Byte)** — slightly hurting every domain in raw BPB, though it improves our synthetic `snake_case` identifier probe (`1.0176` vs. `1.0670`).
2. **Practical bottom line for model builders:**
   - On **overall weighted BPB** (70% English / 25% Multi-Lang Code / 5% Multilingual), **pure static `std_clean`** (`1.1965 ± 0.0017` Iso-FLOP, `1.1924 ± 0.0051` Iso-Byte) and **`fac_nocap`** (`1.1954 ± 0.0076` Iso-FLOP, `1.1921 ± 0.0095` Iso-Byte) **tie for 1st place**, both beating GPT-4 BPE (`1.2091 ± 0.0044`) by **`-0.013` to `-0.017` BPB** — and **`std_clean` achieves this with zero special tokens, zero stateful detokenizer, and 100% compatibility with standard inference engines** (at a `+21.6%` code / `+3.3%` English fertility trade-off).
   - **Full Factorized BPE (`fac_full`) still beats `std_gpt4` at all three tested learning rates (`6e-4`, `8e-4`, `1.2e-3`)**, confirming the natural-language prose/multilingual advantage is real and not an LR or cooldown artifact — *but* at `V = 65,536` it is dominated on Code by `std_clean` and on Prose+Multilingual by `fac_nocap`.

---

## 1. Experimental Controls ("Bulletproofing")

Every methodological hole from our earlier pilot was explicitly closed:

| Control | Implementation |
|---|---|
| **Zero vocabulary/parameter confounder** | All 4 arms trained to **exact `V = 65,536`** on the exact same `80 MB` reference slice. Every model has identical `N_non_emb = 47.79M`, `N_emb = 37.75M` (tied), `N_total = 85.54M` (`12L`, `d=576`, `9H`, `seq_len=1024`). |
| **Multi-language Code (not Python-only)** | `2.25 GB` fresh corpus: 70% `HuggingFaceFW/fineweb-edu`, 25% `nick007x/github-code-2025` balanced across 6 language families (`js_ts: 3,591`, `python: 3,376`, `c_cpp: 1,602`, `java: 784`, `rust: 672`, `go: 639` docs, capped at 3 files/repo), 5% 8-script `wikimedia/wikipedia` (`ar, de, es, fr, hi, ja, ru, zh`). |
| **Zero train/val leakage & 100% losslessness** | Strictly disjoint `2,048`-byte validation windows (`946` English, `562` Multi-Lang Code, `208` Multilingual — strictly `< 1,024` tokens, zero RoPE OOD); `100.0%` UTF-8 roundtrip verified on all `1,716` windows for all 4 arms. |
| **Zero WSD cooldown asymmetry** | **Exact Branch-and-Cooldown** in [`train_ablation.py`](../train_ablation.py): at exact plateau step `S_flop = 3,068` (identical tokens, `non_emb_flops`, and `total_flops`), weights/optimizer/loader snapshot to CPU RAM, execute an identical `350`-step linear LR cooldown to step `3,418` (`448.0M` tokens, `1.67e17` non-emb FLOPs) for **Exact Post-Cooldown Iso-FLOP**, then restore step `3,068` and finish to `2.000 GB` + `350`-step cooldown for **Exact Post-Cooldown Iso-Byte**. |
| **Multi-seed rigor + LR sweep** | **8 main runs** (`4 arms × 2 seeds: 1337, 2026` at `lr = 8e-4`, `131,072` tok/step) + **4 LR sensitivity runs** (`std_gpt4` & `fac_full` at `lr = 6e-4` and `1.2e-3`, `seed = 1337`). Total: **12 runs (~6.0B tokens)** on 3 parallel RunPod GPUs (`~$9.2` net compute). |
| **Boundary-clean probes** | Full-sentence UTF-8 BPB scoring across 40 matched words in lowercase, TitleCase, parenthesized, and `snake_case` Python contexts (no trailing-space prefix subtraction). |

---

## 2. The 4-Arm Ladder & Held-Out Fertility

| Arm | Pre-tokenization / Representation | Vocab | Eng tok/B | Code tok/B | Multi tok/B | Rel. Code Tokens | Train B/tok |
|---|---|---:|---:|---:|---:|---:|---:|
| `0: std_gpt4` | Standard GPT-4 (`cl100k`) regex (glues leading punct onto words & `punct+\n`) | 65,536 | 0.2147 | 0.3003 | 0.2545 | `1.00×` | 4.4649 |
| `1: std_clean` | **Clean non-gluing regex ONLY** (`' word'` preserved; `_`, `(`, `.`, `\n` never glue; 100% static BPE) | 65,536 | 0.2217 | 0.3652 | 0.2594 | `1.22×` | 4.3062 |
| `2: fac_nocap` | Same chunks as Arm 1 + `<S>word<E>` wrappers + implicit inter-word space (NO `<CAP>`) | 65,536 | 0.2229 | 0.3745 | 0.2674 | `1.25×` | 4.2587 |
| `3: fac_full` | Same as Arm 2 + `<CAP>` TitleCase folding | 65,536 | 0.2231 | 0.3752 | 0.2679 | `1.25×` | 4.2547 |

> **Critical fertility finding:** Nearly all of the code sequence-length expansion (`1.00× → 1.22×`) happens at **Step 1 (`std_clean`)** simply from refusing to glue punctuation and newlines across syntax boundaries. Adding `<S>/<E>` adds only `+2.5%` code tokens (`1.22× → 1.25×`), and `<CAP>` adds `+0.2%`. English prose stays within `3.9%` across all 4 arms.

---

## 3. Main Results: Exact Post-Cooldown Iso-FLOP & Iso-Byte (`lr = 8e-4`, `n = 2` seeds)

Lower BPB is better. Bold marks the best arm in each column.

### A. Exact Post-Cooldown **Iso-FLOP** (`3,068 + 350 = 3,418` steps, `448.0M` tokens, `1.67e17` Non-Emb FLOPs)

| Arm | Seeds | Weighted BPB | English BPB | Multi-Lang Code BPB | Multilingual BPB | Prose Spread | SnakeCode Probe |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0: std_gpt4` | 2 | `1.2091 ± 0.0044` | `1.1375 ± 0.0029` | `1.4037 ± 0.0092` | `1.2384 ± 0.0005` | `0.4396 ± 0.0318` | `1.1317 ± 0.0109` |
| `1: std_clean` | 2 | `1.1965 ± 0.0017` | `1.1382 ± 0.0020` | **`1.3514 ± 0.0007`** | `1.2382 ± 0.0008` | `0.4795 ± 0.0104` | `1.0870 ± 0.0424` |
| `2: fac_nocap` | 2 | **`1.1954 ± 0.0076`** | **`1.1264 ± 0.0006`** | `1.3837 ± 0.0321` | **`1.2208 ± 0.0002`** | **`0.3692 ± 0.0013`** | `1.0732 ± 0.0368` |
| `3: fac_full` | 2 | `1.1987 ± 0.0051` | `1.1273 ± 0.0012` | `1.3937 ± 0.0248` | `1.2232 ± 0.0051` | `0.4079 ± 0.0521` | **`1.0172 ± 0.0358`** |

### B. Exact Post-Cooldown **Iso-Byte** (`2.000 GB` exact fresh UTF-8 bytes)

| Arm | Seeds | Weighted BPB | English BPB | Multi-Lang Code BPB | Multilingual BPB | Prose Spread | SnakeCode Probe |
|---|---:|---:|---:|---:|---:|---:|---:|
| `0: std_gpt4` | 2 | `1.2091 ± 0.0044` | `1.1375 ± 0.0029` | `1.4037 ± 0.0092` | `1.2384 ± 0.0005` | `0.4396 ± 0.0318` | `1.1317 ± 0.0109` |
| `1: std_clean` | 2 | `1.1924 ± 0.0051` | `1.1357 ± 0.0022` | **`1.3427 ± 0.0136`** | `1.2339 ± 0.0021` | `0.4589 ± 0.0031` | `1.0505 ± 0.0430` |
| `2: fac_nocap` | 2 | **`1.1921 ± 0.0095`** | **`1.1229 ± 0.0002`** | `1.3812 ± 0.0388` | **`1.2161 ± 0.0005`** | **`0.3978 ± 0.0104`** | `1.0670 ± 0.0964` |
| `3: fac_full` | 2 | `1.1942 ± 0.0018` | `1.1235 ± 0.0011` | `1.3873 ± 0.0108` | `1.2176 ± 0.0030` | `0.3985 ± 0.0353` | **`1.0176 ± 0.0166`** |

### C. Incremental Causal Attribution (`Δ BPB`; negative = improvement)

| Incremental Step | Iso-FLOP All | Iso-FLOP Eng | Iso-FLOP Code | Iso-FLOP Multi | Iso-Byte All | Iso-Byte Eng | Iso-Byte Code | Iso-Byte Multi |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. `CleanRegex`** (`std_clean − std_gpt4`) | **`-0.0125`** | `+0.0008` | **`-0.0522`** | `-0.0002` | **`-0.0167`** | `-0.0017` | **`-0.0610`** | `-0.0044` |
| **2. `FreeSpace <S>/<E>`** (`fac_nocap − std_clean`) | `-0.0011` | **`-0.0118`** | `+0.0323` | **`-0.0175`** | `-0.0002` | **`-0.0128`** | `+0.0385` | **`-0.0178`** |
| **3. `<CAP>` TitleCase** (`fac_full − fac_nocap`) | `+0.0033` | `+0.0009` | `+0.0100` | `+0.0025` | `+0.0020` | `+0.0007` | `+0.0061` | `+0.0015` |
| **Total (`fac_full − std_gpt4`)** | **`-0.0104`** | **`-0.0102`** | `-0.0099` | **`-0.0152`** | **`-0.0149`** | **`-0.0139`** | `-0.0164` | **`-0.0208`** |

![Bulletproof 4-Arm Component Ablation Curves](results/ablation_50m/ablation_curves.png)

---

## 4. Learning-Rate Sensitivity Check (`seed = 1337`, `6e-4` vs. `8e-4` vs. `1.2e-3`)

To verify that `fac_full`'s advantage over `std_gpt4` was not an artifact of picking an LR favoring one tokenizer:

| LR | Arm | Iso-FLOP All | Iso-FLOP Eng | Iso-FLOP Code | Iso-FLOP Multi | Iso-Byte All | Iso-Byte Eng | Iso-Byte Code |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `6.0e-4` | `std_gpt4` | 1.2188 | 1.1432 | 1.4241 | 1.2513 | 1.2188 | 1.1432 | 1.4241 |
| `6.0e-4` | `fac_full` | **1.2113** (`-0.0075`) | **1.1331** (`-0.0101`) | 1.4264 (`+0.0023`) | **1.2307** (`-0.0206`) | **1.2049** (`-0.0139`) | **1.1297** (`-0.0135`) | **1.4111** (`-0.0130`) |
| `8.0e-4` | `std_gpt4` *(2-seed)* | 1.2091 | 1.1375 | 1.4037 | 1.2384 | 1.2091 | 1.1375 | 1.4037 |
| `8.0e-4` | `fac_full` *(2-seed)* | **1.1987** (`-0.0104`) | **1.1273** (`-0.0102`) | **1.3937** (`-0.0099`) | **1.2232** (`-0.0152`) | **1.1942** (`-0.0149`) | **1.1235** (`-0.0139`) | **1.3873** (`-0.0164`) |
| `1.2e-3` | `std_gpt4` | 1.1971 | 1.1275 | **1.3856** | 1.2289 | 1.1971 | 1.1275 | **1.3856** |
| `1.2e-3` | `fac_full` | **1.1918** (`-0.0053`) | **1.1195** (`-0.0080`) | 1.3903 (`+0.0047`) | **1.2117** (`-0.0172`) | **1.1881** (`-0.0090`) | **1.1157** (`-0.0118`) | 1.3872 (`+0.0016`) |

- **Verdict on LR sensitivity:** Both arms benefit similarly from higher LR (`1.2e-3` is best for both at `50M`). Across **every single LR**, `fac_full` beats `std_gpt4` by **`-0.008` to `-0.010` on English** and **`-0.015` to `-0.021` on Multilingual** at Iso-FLOP (and `-0.012` to `-0.014` English at Iso-Byte). Meanwhile, on multi-language Code, `fac_full` is roughly tied with `std_gpt4` at `6e-4` and `1.2e-3` (`+0.002` to `+0.005` Iso-FLOP) — confirming that **`fac_full` has given away the giant `-0.052` Code win that `std_clean` unlocked.**

---

## 5. Mechanistic Interpretation & Why This Happened

Why did the 3 components split so cleanly across Code vs. Natural Language?

1. **Why `CleanRegex` (`std_clean`) dominates Multi-Language Code (`-0.052` Iso-FLOP / `-0.061` Iso-Byte):**
   In `cl100k`/GPT-4 BPE, `[^\r\n\p{L}\p{N}]?\p{L}+` allows a single punctuation character (`_`, `(`, `.`, `/`, `"`, `:`, `<`) to merge directly onto the following letters, and glues trailing punctuation onto `\n`. Thus `user` splits into completely unrelated token IDs in `user`, `_user`, `(user`, `.user`, `"user"`, `user\n`. Refusing to glue punctuation onto letters (`std_clean`) gives the transformer one shared representation for every identifier across Python, JS/TS, C/C++, Java, Rust, and Go — **without** introducing any special boundary tokens.
2. **Why `FreeSpace <S>/<E>` (`fac_nocap`) dominates Natural Language (`-0.012` Eng, `-0.018` Multi) — and why it hurts Code (`+0.032` vs. `std_clean`):**
   - In natural language prose (English & Multilingual), ~80% of words are space-delimited, so unifying `"word"` and `" word"` via `<S>word<E>` eliminates the space-prefix embedding duplication (the exact `"the"` vs. `" the"` split) and improves cross-position sharing (`ProseSpread` drops from `0.4795` in `std_clean` to `0.3692` in `fac_nocap`).
   - In multi-language code, however, **most identifiers are NOT separated by single spaces** — they are tightly packed between punctuation (`foo.bar(baz[0])`, `std::vector<T>`, `w.WriteHeader(...)`). Under `fac_nocap`, every identifier still gets wrapped in `<S>/<E>` semantics while adjacent single spaces get fused onto punctuation (`" = "`, `", "`), creating extra syntactic state transitions (and higher seed variance: `s1337=1.3610` vs. `s2026=1.4064`) compared to `std_clean`'s clean, stateless chunks.
3. **Why `<CAP>` (`fac_full`) is net-neutral/slightly negative at `V = 65,536`:**
   - At `V = 65,536`, common capitalized English words (`The`, `In`, `However`) already fit comfortably in the vocabulary without needing `<CAP>` to save slots. Meanwhile, in strongly-typed languages (Java, TypeScript, Rust, Go, C++), PascalCase types (`String`, `Option`, `Result`, `HashMap`, `Response`) trigger `<CAP>` folding without corresponding lowercase prose frequency, paying an extra token/branching tax (`+0.010` Code).
   - **Important caveat:** `<CAP>` was *not* tested here under **vocab pruning** (`V = 16k`). It remains plausible that `<CAP>` pays for itself when vocabulary budget is aggressively constrained (`16k–32k`), where deduplicating TitleCase vs. lowercase frees thousands of vocabulary slots.

---

## 6. Per-Run Complete Ledger & Reproducibility

| Run Directory | Iso-FLOP All | Iso-FLOP Eng | Iso-FLOP Code | Iso-FLOP Multi | Iso-Byte All | Iso-Byte Eng | Iso-Byte Code | Iso-Byte Multi |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `std_gpt4__s1337__lr8e-4` | 1.2060 | 1.1354 | 1.3972 | 1.2381 | 1.2060 | 1.1354 | 1.3972 | 1.2381 |
| `std_gpt4__s2026__lr8e-4` | 1.2122 | 1.1395 | 1.4102 | 1.2387 | 1.2122 | 1.1395 | 1.4102 | 1.2387 |
| `std_clean__s1337__lr8e-4` | 1.1977 | 1.1397 | 1.3519 | 1.2388 | 1.1960 | 1.1373 | 1.3523 | 1.2354 |
| `std_clean__s2026__lr8e-4` | 1.1953 | 1.1368 | 1.3509 | 1.2377 | 1.1888 | 1.1341 | 1.3330 | 1.2325 |
| `fac_nocap__s1337__lr8e-4` | 1.1901 | 1.1268 | 1.3610 | 1.2206 | 1.1854 | 1.1231 | 1.3538 | 1.2165 |
| `fac_nocap__s2026__lr8e-4` | 1.2008 | 1.1259 | 1.4064 | 1.2209 | 1.1988 | 1.1227 | 1.4086 | 1.2157 |
| `fac_full__s1337__lr8e-4` | 1.2023 | 1.1265 | 1.4113 | 1.2196 | 1.1954 | 1.1228 | 1.3949 | 1.2155 |
| `fac_full__s2026__lr8e-4` | 1.1951 | 1.1281 | 1.3762 | 1.2268 | 1.1929 | 1.1243 | 1.3797 | 1.2198 |
| `std_gpt4__s1337__lr6e-4` | 1.2188 | 1.1432 | 1.4241 | 1.2513 | 1.2188 | 1.1432 | 1.4241 | 1.2513 |
| `fac_full__s1337__lr6e-4` | 1.2113 | 1.1331 | 1.4264 | 1.2307 | 1.2049 | 1.1297 | 1.4111 | 1.2264 |
| `std_gpt4__s1337__lr1.2e-3` | 1.1971 | 1.1275 | 1.3856 | 1.2289 | 1.1971 | 1.1275 | 1.3856 | 1.2289 |
| `fac_full__s1337__lr1.2e-3` | 1.1918 | 1.1195 | 1.3903 | 1.2117 | 1.1881 | 1.1157 | 1.3872 | 1.2068 |

### Limitations (Explicitly Scoped)
- **Scale:** All 12 runs are at `50M` non-emb (`85.5M` total) / `2.0 GB` fresh bytes. While our earlier `3.26×` scaling jump (`50M → 156M`) preserved the overall `fac_65k` vs. `std_65k` ordering, confirming whether `std_clean` keeps its `-0.05` code lead over `fac_nocap` at `1B+` scale / `100B+` tokens remains open future work.
- **Inference cost trade-off:** `std_clean` expands multi-language code by `+21.6%` tokens (`1.22×`), and `fac_nocap`/`fac_full` by `+25%` (`1.25×`). In long-context code serving, that `1.22×–1.25×` decode-step overhead must be weighed against the `-0.05` BPB quality gain.
- **Vocab-size regime:** Tested at `V = 65,536`. `<CAP>` and `<S>/<E>` could behave differently at smaller vocabularies (`16k–32k`), where deduplicating case/space variants reclaims a much larger fraction of the vocabulary.

### Archived Artifacts
- Code: [`ablation_tokenizers.py`](ablation_tokenizers.py), [`prepare_ablation_data.py`](prepare_ablation_data.py), [`train_ablation.py`](train_ablation.py), [`analyze_ablation.py`](analyze_ablation.py)
- Compact durable data: [`results/ablation_50m/summary.json`](results/ablation_50m/summary.json), [`results/ablation_50m/ablation_curves.png`](results/ablation_50m/ablation_curves.png), [`results/ablation_50m/dataset_meta.json`](results/ablation_50m/dataset_meta.json)

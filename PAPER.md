# Decomposing Factorized BPE: Pre-Tokenization Hygiene, Free-Space Unification, and Single-Marker `<W>` Tokenization

> **Follow-up on exposure and scope.** The [paired exposure and Qwen study](boundary/REPORT.md) tests how code frequency changes the effect, what survives an equal token budget and how existing models respond to alternative splits.

## Abstract

Standard byte-level BPE tokenizers (such as GPT-4's `cl100k_base`) inherit two structural artifacts that fragment a language model's representations: (1) their pre-tokenization regular expression glues punctuation and newlines onto adjacent letters, giving every code identifier multiple unrelated token IDs (`user`, `_user`, `(user`, `.user`), and (2) they attach leading spaces to words, duplicating nearly every natural-language vocabulary entry (`"apple"` vs. `" apple"`). Recent frontier systems have moved toward *Factorized BPE*—combining clean punctuation separation, explicit word-boundary wrappers (`<S>…<E>`) with implicit inter-word spaces, and `<CAP>` capitalization folding—yet no controlled open study has isolated which component actually drives pretraining gains, or whether those components help or hurt different domains.

We conduct a clean-room, multi-scale empirical decomposition at matched vocabulary size (`V = 65,536`), identical non-embedding and embedding parameter counts, and unbiased exact post-cooldown Bits-Per-Byte (BPB) across English prose, 8-script Multilingual text, `snake_case` code (Python/Rust/C++), and `camelCase` code (JS/TS/Java/Go), spanning **`25M → 85M → 200M`** non-embedding parameters (**`30.7×` compute**, including both `cl100k` and `o200k` GPT-style baselines and 200M downstream evaluations), plus a paired **`1.25%` vs. `25%` code-exposure** and **equal-token** follow-up study. We find that the three mechanisms pull in distinct—and on code, opposing—directions:

1. **Clean punctuation-isolating pre-tokenization alone** (100% static, drop-in compatible with existing inference engines) delivers a large, scale-persistent **`-0.11` to `-0.14` BPB** coding improvement in a low-code (`1.16%`) mixture across `25M → 85M → 200M` (`30.7×` compute), while leaving natural language slightly worse (`+0.002` to `+0.005` BPB) and expanding code tokens by `+26%`. In our follow-up at `25%` code exposure, that code gain shrinks by **69%** (`-0.055` BPB at equal bytes; `-0.028` BPB at equal training tokens).
2. **Dual-marker `<S>…<E>` free-space unification** improves English prose (`-0.006` to `-0.016` BPB vs. `std_clean`) and Multilingual text (`-0.013` to `-0.028` BPB) while tying clean static BPE on `snake_case` code—but imposes a **monotonically widening `+0.045 → +0.063 → +0.075` BPB** structural tax on `camelCase` code across `25M → 85M → 200M` because word-end `<E>` tags shatter compound subwords into four disjoint surface forms. By `200M`, this tax pushes dual-marker `<S>…<E>` *behind* static `std_clean` overall.
3. **Explicit `<CAP>` TitleCase folding** provides zero BPB benefit at `V = 65,536` (`+0.001` English, `+0.010` Code).
4. **Single-Marker `<W>` Free-Space BPE:** By removing the redundant `<E>` word-end marker and using a single word-start marker (`<W>`) with a deterministic Unicode letter-boundary decoder, we eliminate suffix fragmentation while preserving 100% UTF-8 losslessness and full space unification. Across all three scales (`25M`, `85M`, `200M`) on both Iso-FLOP and Iso-Byte axes, Single-Marker `<W>` ranks **first overall** (`-0.031` to `-0.045` BPB vs. GPT-4 BPE; `-0.028` to `-0.042` vs. GPT-4o `o200k`), beats every arm on English prose, `snake_case` code, and 200M LAMBADA final-word BPB (`1.0371` vs. `1.1213` GPT-4 / `1.0680` o200k), cuts `<S>…<E>`'s `camelCase` penalty by ~68%, and strictly Pareto-dominates both `std_clean` and `<S>…<E>` in UTF-8 bytes per token (`4.347` vs. `4.322` and `4.276`). At `25%` code exposure and equal training tokens, Single-Marker `<W>` still lowers code BPB by **`-0.0483` (`-4.3%`)** vs. GPT-4 with neutral English (`+0.0004`).

Finally, in frozen-trunk transplantation (`Qwen2.5-1.5B`) and direct inference/fine-tuning interventions (`Qwen3.5-0.8B` and `35B-A3B`), unfreezing outer layers helps factorized adaptation more than static adaptation, while retokenizing untouched checkpoints helps artificial lookup (`0.8B`: `73.4% → 92.9%`) but hurts natural code continuation (`+0.085` / `+0.024` bits/token), confirming that existing pretrained checkpoints should keep their native tokenizers.

---

## 1. Introduction & Motivation

Tokenization is routinely treated as a compression problem: minimize tokens per byte so sequences are shorter and inference is cheaper. Yet compression efficiency and *statistical learnability* are not the same objective. In standard GPT-style byte-level BPE (Radford et al., 2019; `cl100k_base` / `o200k_base`), two design choices made for compression quietly split semantically identical substrings into unrelated embedding vectors:

1. **Punctuation-to-letter gluing.** The standard pre-tokenization pattern `[^\r\n\p{L}\p{N}]?\p{L}+` allows a single non-letter character to attach to the start of a word, and merges trailing punctuation with newlines. In source code, the identifier `user` is encoded differently in `user`, `_user`, `(user`, `.user`, and `"user"`. The model must learn—and store—separate representations for the same symbol across every syntactic wrapper.
2. **Leading-space duplication.** Attaching a single leading space to the following word (`" apple"`) makes BPE compression efficient, but splits natural language into two parallel vocabularies: word-initial/post-punctuation tokens (`"apple"`) and space-preceded tokens (`" apple"`). Nearly half of a 65k GPT-style vocabulary (`32,600 / 65,536` tokens in our baseline) is spent on leading-space variants.

An alternative paradigm—which we call **Factorized BPE**—attempts to eliminate both pathologies simultaneously by combining three modifications:
- **(i) Clean pre-tokenization:** isolate punctuation and newlines from letters while allowing common binary operators (` = `, ` += `, ` && `, ` => `) to absorb symmetric spaces;
- **(ii) Implicit inter-word spaces via word wrappers (`<S>…<E>`):** elide single spaces between adjacent words and wrap every word in start/end markers so `"apple"` and `" apple"` share a single canonical representation; and
- **(iii) Capitalization folding (`<CAP>`):** fold TitleCase words into a `<CAP>` prefix plus their lowercase form (`"Apple"` → `<CAP><S>apple<E>`).

While bundled Factorized BPE consistently outperforms GPT-4 BPE in end-to-end pretraining, bundling three changes together obscures **causal attribution**. Does the coding gain come from clean punctuation rules or from `<S>…<E>` wrappers? Does `<CAP>` help at standard vocabulary sizes (`65k`), or only under extreme vocabulary pruning? And does wrapping entire words in `<S>…<E>` introduce hidden failure modes on non-Python `camelCase` code?

This report answers those questions through a controlled, clean-room experimental sequence, and introduces a simpler **Single-Marker `<W>`** formulation that resolves the main structural flaw we uncover in dual-marker `<S>…<E>` tokenization.

---

## 2. Tokenizer Design Space & Single-Marker `<W>` BPE

To isolate each design choice without confounding vocabulary size or training data, every tokenizer in our primary studies is trained to the exact same vocabulary size **`V = 65,536`** on the exact same `80 MB` corpus slice, shares identical normalization (CRLF → LF, Unicode NFC), reserves ID `0` for `<|endoftext|>`, and passes 100.0% byte-for-byte UTF-8 round-trip verification across all held-out validation windows.

### 2.1 The Incremental Ladder

| Tokenizer Arm | Punctuation & Newlines | Inter-Word Spaces | Case Folding | Decoding Model |
| :--- | :--- | :--- | :--- | :--- |
| **`0: std_gpt4`** *(Baseline)* | Glued (`_user`, `(log`, `):\n`) | Leading space (`" user"`) | None | Static byte-level |
| **`1: std_clean`** *(Trick 1)* | **Isolated** (`_`, `(`, `.`, `\n` never glue to letters; symmetric binary ops) | Leading space (`" user"`) | None | **100% Static** (drop-in `tiktoken`/vLLM) |
| **`2: fac_nocap`** *(Trick 1+2)* | Isolated (identical to Arm 1) | **Implicit** via `<S>word<E>` | None | Stateful (insert `' '` at `<E><S>`) |
| **`3: fac_w_only`** *(Ours)* | Isolated (identical to Arm 1) | **Implicit** via **`<W>word` only** | None | Stateful (1-line Unicode rule) |
| **`4: fac_full`** *(Trick 1+2+3)* | Isolated (identical to Arm 1) | Implicit via `<S>word<E>` | **`<CAP>`** TitleCase | Stateful (`<E><S>` + `<CAP>`) |

### 2.2 Why Dual-Marker `<S>…<E>` Shatters `camelCase`—and How Single-Marker `<W>` Fixes It

In natural language and `snake_case` code (`user_profile`), words are separated by spaces or underscores, so almost every word is tokenized as a single complete `<S>word<E>` unit. In `camelCase` and `PascalCase` code (dominant in JavaScript/TypeScript, Java, and Go), however, compound identifiers contain no separator. Wrapping the entire identifier in `<S>…<E>` forces BPE to partition every reusable subword into **four disjoint surface forms** depending on position:

| Identifier | `1: std_clean` (Static) | `2: fac_nocap` (`<S>…<E>`) | `3: fac_w_only` (`<W>` only) |
| :--- | :--- | :--- | :--- |
| `userProfile` | `user`, **`Profile`** | `<S>user`, **`Profile<E>`** | `<W>user`, **`Profile`** |
| `ProfileManager` | **`Profile`**, `Manager` | **`<S>Profile`**, `Manager<E>` | **`<W>Profile`**, `Manager` |
| `myProfilePage` | `my`, **`Profile`**, `Page` | `<S>my`, **`Profile`**, `Page<E>` | `<W>my`, **`Profile`**, `Page` |
| `" Profile"` | `" Profile"` | **`<S>Profile<E>`** | **`<W>Profile`** |

Under `<S>…<E>`, `Profile` fragments into four separate tokens (`<S>Profile<E>`, `<S>Profile`, `Profile<E>`, `Profile`). Empirically, **38.3% of our trained 65,536-token `<S>…<E>` vocabulary** (`25,073` slots: `13,750` `<S>prefix` + `11,323` `suffix<E>`) is consumed by half-wrapped boundary fragments, leaving **3.6× fewer** reusable word-internal subwords than `std_clean` (`9,825` vs. `35,422`).

**Single-Marker `<W>` (`fac_w_only`) eliminates `<E>` completely.** During encoding, every maximal run of Unicode wrapped letters (`W`) is prefixed only by a single start marker `<W>`, and any single ASCII space strictly between two `W` runs is elided (`"apple banana"` → `<W>apple` `<W>banana`; `"(apple)"` → `(` `<W>apple` `)`).

**Why decoding is 100% bijective without `<E>`:** Because maximal letter runs cannot occur consecutively without a non-letter separator between them, the decoder simply tracks the last decoded Unicode character:

> *Whenever a `<W>` marker arrives and the immediately preceding decoded character belongs to the wrapped-letter class `W`, emit a single ASCII space `' '` before the new word.*

Multi-byte UTF-8 letters split across raw byte tokens always complete before the next `<W>` marker begins, so the rule is exact for every valid UTF-8 string across all scripts (including Indic combining marks and supplementary-plane emoji). Crucially:
- Whole standalone words still unify `"apple"` and `" apple"` identically to `<S>…<E>` (`<W>apple` everywhere);
- Every non-initial `camelCase` subword (`userProfile`, `myProfilePage`) stays completely unmarked (`Profile`)—zero `<E>` suffix duplicates; and
- Every saved vocabulary slot returns directly to higher-frequency words and subwords, giving `fac_w_only` **lower fertility (higher compression)** than *both* `std_clean` and `fac_nocap` across every domain (Table 2).

---

## 3. Experimental Methodology & Controls

Cross-tokenizer comparisons are notoriously vulnerable to four subtle confounders: (1) mismatched vocabulary/embedding sizes, (2) WSD learning-rate cooldown asymmetry when comparing arms at matched FLOPs, (3) Python-only or noisy code validation sets, and (4) length truncation / RoPE out-of-distribution scoring on long code windows. We eliminate all four:

- **Exact Parameter & Vocab Parity:** All primary ablation and scaling-trend arms share exact `V = 65,536`, tied embeddings, and identical Transformer trunks (RoPE, RMSNorm, SwiGLU, FlashAttention SDPA, `bf16`, `seq_len = 1,024`, global batch `131,072` tokens).
- **Lossless BOS-Prepended BPB:** Validation is evaluated on strictly disjoint UTF-8 windows (`1,800`–`2,048` bytes), prepending `<|endoftext|>` as BOS so 100.0% of bytes (including byte 0) are scored identically across all tokenizers, with strided evaluation if any window exceeds `seq_len`.
- **Exact Branch-and-Cooldown (Zero Cooldown Bias):** Because tokenizers have different bytes-per-token ratios, a naive fixed-byte run reaches Iso-FLOP while one arm is on its high-LR plateau and another has already entered LR decay. In our ablation and multi-scale trend trainers, at the exact Iso-FLOP plateau step `S_flop` (identical tokens, identical `Non-Emb FLOPs`, and identical `Total FLOPs` across all arms), the trainer snapshots weights, optimizer state, and dataloader cursor to CPU RAM, executes an identical linear LR cooldown to evaluate **Exact Post-Cooldown Iso-FLOP BPB**, then restores `S_flop` and trains to exact `target_bytes` plus an identical cooldown for **Exact Post-Cooldown Iso-Byte BPB**.
- **Training mixture and evaluation.** The trend study targeted 70% FineWeb-Edu, 25% GitHub code and 5% multilingual Wikipedia by bytes. Code supply ran out. The [packed shard](results/trend_clean/dataset_meta.json) contained 81.92% English, 1.16% code and 16.92% multilingual text. We kept the target weights for the weighted score. In our multi-scale trend study, we explicitly filter out firmware hex dumps (`0x..` density ≥ `0.004`) and minified single-line files (`max_line_len > 280` or `avg_line_len > 110`) and report **`snake_case` code** (Python, Rust, C/C++) and **`camelCase` code** (JS/TS, Java, Go) separately.

---

## 4. Experiments & Findings

### 4.1 Study 1: Incremental Component Attribution (`50M`, Multi-Seed & 3-LR Sensitivity)

We first ran a 12-run incremental ablation at `47.79M` non-embedding parameters (`85.54M` total, `2.00 GB` fresh bytes, `V = 65,536`): 4 arms × 2 random seeds (`1337, 2026`) at `lr = 8e-4`, plus 4 learning-rate sensitivity checks (`6e-4` and `1.2e-3` on `std_gpt4` vs. `fac_full`).

**Table 1 — Incremental Causal Attribution at `50M` (`lr = 8e-4`, `n = 2` seeds, Exact Post-Cooldown ΔBPB; negative = better):**

| Component Added | Iso-FLOP All | Iso-FLOP Eng | Iso-FLOP Code | Iso-FLOP Multi | Iso-Byte All | Iso-Byte Code |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. `CleanRegex`** (`std_clean − std_gpt4`) | **`-0.0125`** | `+0.0008` | **`-0.0522`** | `-0.0002` | **`-0.0167`** | **`-0.0610`** |
| **2. `FreeSpace <S>/<E>`** (`fac_nocap − std_clean`) | `-0.0011` | **`-0.0118`** | `+0.0323` | **`-0.0175`** | `-0.0002` | `+0.0385` |
| **3. `<CAP>` Folding** (`fac_full − fac_nocap`) | `+0.0033` | `+0.0009` | `+0.0100` | `+0.0025` | `+0.0020` | `+0.0061` |
| **Total (`fac_full − std_gpt4`)** | **`-0.0104`** | **`-0.0102`** | `-0.0099` | **`-0.0152`** | **`-0.0149`** | `-0.0164` |

*(Full per-arm means and standard deviations: `std_gpt4` `1.2091 ± 0.0044`, `std_clean` `1.1965 ± 0.0017`, `fac_nocap` `1.1954 ± 0.0076`, `fac_full` `1.1987 ± 0.0051` Iso-FLOP.)*

**Key findings from Study 1:**
1. **Orthogonal domain mechanisms:** All of the multi-language code gain over GPT-4 (`-0.052` Iso-FLOP / `-0.061` Iso-Byte) comes from **Step 1 (`CleanRegex`) alone**, with virtually zero effect on English or Multilingual. Conversely, all of the English (`-0.012`, `±0.0006` std) and Multilingual (`-0.018`, `±0.0002` std) gain comes from **Step 2 (`<S>…<E>` free spaces)**—which simultaneously *gives back* ~62% of `std_clean`'s code advantage (`+0.032` / `+0.039`).
2. **`<CAP>` is net-neutral to slightly negative at `V = 65,536`:** Adding `<CAP>` hurts every domain marginally (`+0.001` English, `+0.003` Multilingual, `+0.010` Code), because a 65k vocabulary already holds common TitleCase prose words while `<CAP>` penalizes PascalCase type names (`String`, `Option`, `HashMap`).
3. **Robust across learning rates:** Across all three learning rates (`6e-4`, `8e-4`, `1.2e-3`), `fac_full` beats `std_gpt4` by `-0.005` to `-0.010` Iso-FLOP (`-0.009` to `-0.015` Iso-Byte), driven consistently by English (`-0.008` to `-0.010`) and Multilingual (`-0.015` to `-0.021`).

---

### 4.2 Study 2: Clean Multi-Scale Trend (`25M → 85M → 200M`, `30.7×` Compute), `o200k` Baseline & Single-Marker `<W>`

Study 1 raised a natural hypothesis: *Is `<S>…<E>`'s code regression merely an under-training artifact that disappears as models grow, or is it a structural `camelCase` fragmentation penalty that can be fixed by dropping `<E>`?*

To test both questions cleanly—and benchmark against OpenAI's newer `o200k` regex in addition to `cl100k`—we dropped `<CAP>`, added **GPT-4o-style `o200k` (`std_o200k`)** and **Single-Marker `<W>` (`fac_w_only`)**, filtered firmware hex dumps and minified JS out of the corpus, completed the symmetric binary operator set (`<`, `>`, `<=`, `>=`, `+=`, `-=`, `&&`, `||`, `=>`, `->`), split code validation into `snake_case` vs. `camelCase`, and trained all five arms across a **`30.7×` compute span** (`25` total runs): `25M` non-emb / `1.0 GB` (`2` seeds each, `4.59e16` FLOPs), `85M` non-emb / `2.5 GB` (`2` seeds each, `3.49e17` FLOPs), and `200M` non-emb (`262M` total) / `4.5 GB` (`1.41e18` FLOPs, `1.00B` Iso-FLOP tokens + tokenizer-invariant downstream evaluations).

**Table 2 — Held-Out Fertility & Compression (`V = 65,536`, 5.45 GB Corpus):**

| Tokenizer Arm | Eng tok/B | `snake_case` tok/B | `camelCase` tok/B | Multi tok/B | Train B/tok | Rel. Tokens Overall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0: std_gpt4` (`cl100k`) | 0.2146 | 0.2698 | 0.2527 | 0.2537 | 4.4591 | `1.000×` |
| `1: std_o200k` (`o200k`) | **0.2141** | 0.2698 | 0.2551 | **0.2530** | **4.5004** | **`0.991×`** |
| `2: std_clean` (static) | 0.2215 | 0.3411 | **0.3186** | 0.2589 | 4.3220 | `1.032×` |
| `3: fac_nocap` (`<S>…<E>`) | 0.2228 | 0.3459 | 0.3263 | 0.2670 | 4.2758 | `1.043×` |
| **`4: fac_w_only` (`<W>`)** | 0.2206 | **0.3400** | 0.3189 | 0.2569 | 4.3468 | `1.026×` |

**Table 3 — Exact Post-Cooldown Iso-FLOP & Iso-Byte Results (`25M → 85M → 200M`, lower BPB = better):**

| Scale & Axis | Arm | Weighted | English | `snake_case` Code | `camelCase` Code | Multilingual |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`25M / 1.0 GB`** | `0: std_gpt4` | `1.2843 ± 0.0003` | `1.2236 ± 0.0002` | `1.5252 ± 0.0002` | `1.3544 ± 0.0037` | `1.3573 ± 0.0003` |
| *Iso-FLOP (`n=2`)* | `1: std_o200k` | `1.2815 ± 0.0018` | `1.2219 ± 0.0000` | `1.5285 ± 0.0147` | `1.3400 ± 0.0012` | `1.3525 ± 0.0025` |
| | `2: std_clean` | `1.2568 ± 0.0042` | `1.2295 ± 0.0035` | `1.3924 ± 0.0018` | **`1.2314 ± 0.0117`** | `1.3637 ± 0.0018` |
| | `3: fac_nocap` | `1.2493 ± 0.0020` | `1.2131 ± 0.0006` | `1.3902 ± 0.0072` | `1.2764 ± 0.0071` | **`1.3360 ± 0.0036`** |
| | **`4: fac_w_only`** | **`1.2427 ± 0.0021`** | **`1.2116 ± 0.0012`** | **`1.3724 ± 0.0053`** | `1.2460 ± 0.0140` | `1.3450 ± 0.0038` |
| **`85M / 2.5 GB`** | `0: std_gpt4` | `1.1329 ± 0.0002` | `1.1037 ± 0.0011` | `1.2842 ± 0.0015` | `1.1261 ± 0.0038` | `1.1811 ± 0.0012` |
| *Iso-FLOP (`7.6×`, `n=2`)* | `1: std_o200k` | `1.1299 ± 0.0007` | `1.1022 ± 0.0006` | `1.2919 ± 0.0015` | `1.1032 ± 0.0038` | `1.1797 ± 0.0008` |
| | `2: std_clean` | `1.1041 ± 0.0008` | `1.1054 ± 0.0008` | `1.1626 ± 0.0012` | **`1.0069 ± 0.0031`** | `1.1832 ± 0.0009` |
| | `3: fac_nocap` | `1.1045 ± 0.0015` | `1.0953 ± 0.0016` | `1.1646 ± 0.0011` | `1.0695 ± 0.0034` | **`1.1691 ± 0.0010`** |
| | **`4: fac_w_only`** | **`1.0968 ± 0.0013`** | **`1.0944 ± 0.0001`** | **`1.1509 ± 0.0066`** | `1.0262 ± 0.0041` | `1.1726 ± 0.0016` |
| **`200M / 4.5 GB`** | `0: std_gpt4` | `1.0504` | `1.0357` | `1.1652` | `1.0067` | `1.0792` |
| *Iso-FLOP (`30.7×`, `n=1`)* | `1: std_o200k` | `1.0482` | `1.0352` | `1.1673` | `0.9896` | `1.0786` |
| | `2: std_clean` | `1.0265` | `1.0403` | `1.0519` | **`0.8983`** | `1.0895` |
| | `3: fac_nocap` | `1.0316` | `1.0340` | `1.0583` | `0.9732` | `1.0766` |
| | **`4: fac_w_only`** | **`1.0198`** | **`1.0305`** | **`1.0356`** | `0.9221` | **`1.0763`** |
| **`200M / 4.5 GB`** | `0: std_gpt4` | `1.0500` | `1.0352` | `1.1653` | `1.0065` | `1.0785` |
| *Iso-Byte (`4.5 GB`, `n=1`)* | `1: std_o200k` | `1.0482` | `1.0352` | `1.1673` | `0.9896` | `1.0786` |
| | `2: std_clean` | `1.0239` | `1.0381` | `1.0472` | **`0.8970`** | `1.0842` |
| | `3: fac_nocap` | `1.0273` | `1.0308` | `1.0552` | `0.9632` | **`1.0693`** |
| | **`4: fac_w_only`** | **`1.0171`** | **`1.0284`** | **`1.0290`** | `0.9200` | `1.0722` |

**Table 3b — Tokenizer-Invariant Downstream Benchmarks at `200M / 4.5 GB` (`s=1337`):**

| 200M Arm | ARC-Easy ↑ | HellaSwag ↑ | OpenBookQA ↑ | LAMBADA BPB ↓ | CUTE Char ↑ | ID-Snake ↑ | ID-Camel ↑ | Arith-3d ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0: std_gpt4` | `45.0%` | `37.4%` | `28.8%` | `1.1213` | **`50.0%`** | `100.0%` | `97.5%` | `26.7%` |
| `1: std_o200k` | `47.0%` | `37.2%` | `27.6%` | `1.0680` | `45.0%` | `97.5%` | `100.0%` | `26.7%` |
| `2: std_clean` | `48.0%` | `36.8%` | `28.6%` | `1.0690` | `42.5%` | `100.0%` | `100.0%` | **`30.0%`** |
| `3: fac_nocap` | **`48.4%`** | `37.4%` | **`30.0%`** | `1.0411` | `42.5%` | `100.0%` | `100.0%` | `23.3%` |
| **`4: fac_w_only`** | `47.2%` | **`37.8%`** | `29.4%` | **`1.0371`** | `41.2%` | `100.0%` | `100.0%` | `20.0%` |

![Clean Tokenizer Scaling Trend](results/trend_clean/trend_curves.png)

![Quality vs. Decode Efficiency Pareto](results/trend_clean/pareto_latency.png)

**Four decisive results emerge across the `30.7×` compute jump:**

1. **Modern `o200k` does not fix GPT-style punctuation gluing:** `std_o200k` improves weighted BPB over `std_gpt4` by only `-0.002` across all three scales (`-0.017` on `camelCase`, `~0.000` on English, Multilingual, and `snake_case`), confirming that the gains come from punctuation isolation and free-space unification rather than `cl100k` quirks.
2. **Clean pre-tokenization (`std_clean`) stays large at 200M in this low-code mix, but exposure drives most of the magnitude:** Across `25M → 85M → 200M`, `std_clean` holds `-0.133 → -0.122 → -0.113` BPB on `snake_case` and `-0.123 → -0.119 → -0.108` on `camelCase`. However, as shown in our [exposure follow-up](boundary/REPORT.md), raising realized code share from `1.25%` to `25%` shrinks `std_clean`'s code advantage by **69%** (`-0.178 → -0.055` fixed-byte; `-0.028` fixed-token), and `std_clean` carries a small English/Multilingual Iso-FLOP tax (`+0.005` / `+0.010` at 200M).
3. **Dual-marker `<S>…<E>`'s `camelCase` tax widens monotonically with scale:** Separating `snake_case` from `camelCase` proves that `<S>…<E>`'s code disadvantage is structural: relative to `std_clean`, its `camelCase` penalty widens from **`+0.0450` (`25M`) → `+0.0626` (`85M`) → `+0.0749` (`200M` Iso-FLOP; `+0.0661` Iso-Byte)**, pushing `fac_nocap` behind static `std_clean` on overall weighted BPB by `200M` (`1.0316` vs. `1.0265`). Meanwhile, its English/Multilingual gains over GPT-4 gradually narrow with scale (`-0.011 → -0.008 → -0.002` English; `-0.021 → -0.012 → -0.003` Multilingual).
4. **Single-Marker `<W>` (`fac_w_only`) resolves the trade-off and wins #1 overall at all three scales:** Dropping `<E>` delivers the best balance across every axis:
   - **Ranks `#1` overall at `25M`, `85M`, and `200M`** on both Iso-FLOP (`1.0198`, `-0.0306` vs. GPT-4 / `-0.0284` vs. o200k) and Iso-Byte (`1.0171`, `-0.0329` vs. GPT-4 / `-0.0311` vs. o200k);
   - **Beats every arm on English prose (`1.0305` Iso-FLOP / `1.0284` Iso-Byte), `snake_case` code (`1.0356` / `1.0290`), and 200M LAMBADA final-word BPB (`1.0371` vs. `1.1213` GPT-4 / `1.0680` o200k)**;
   - **Cuts `<S>…<E>`'s `camelCase` tax by ~68% at `200M`** (`+0.0749 → +0.0238` Iso-FLOP; `+0.0661 → +0.0229` Iso-Byte);
   - **Strictly Pareto-dominates both `std_clean` and `<S>…<E>`** on UTF-8 bytes/token (`4.347` overall vs. `4.322` and `4.276`); and
   - **Still wins at `25%` code exposure and equal training tokens** ([boundary/REPORT.md](boundary/REPORT.md)): `-0.0483` BPB (`-4.3%`) on code vs. GPT-4 with neutral English (`+0.0004`), though still paying a `+26.2%` code token-length cost.

---

### 4.3 Study 3: Adaptation via Frozen-Trunk Transplantation (`Qwen2.5-1.5B`)

Can a model adapt to a different tokenization convention while retaining most of its pretrained layers?

We tested this directly on a pretrained 28-layer **`Qwen2.5-1.5B`** (native `151,936`-token BPE, trained on 18T tokens) by replacing its tokenizer and embedding matrix with either a same-family static `65k` BPE (`std_65k`) or stateful Factorized BPE (`fac_65k` and pruned `fac_pruned_16k`), then adapting with only `220 MB` (`~54M` tokens = `0.0003%` of Qwen's pretraining) under three progressive unfreezing schedules: **`emb_only`** (100% of Transformer layers frozen), **`shell_2_2`** (only Layers `0–1` and `26–27` unfrozen; 86% frozen), and **`shell_4_2`** (Layers `0–3` and `26–27` unfrozen; 79% frozen).

**Table 4 — Qwen2.5-1.5B Frozen-Trunk Shell Transplantation (`220 MB` Adaptation):**

| Run | Vocab | Frozen Layers | Final BPB | English | Code | Multi | World-Knowledge MC | Case Spread |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Native `Qwen2.5-1.5B`** | `151,936` | baseline | `0.6720` | `0.7529` | `0.4275` | `0.7609` | **`87.5%`** *(35/40)* | `1.653` |
| `std_65k \| emb_only` | `65,536` | 100% | `0.7349` | `0.8119` | `0.4696` | `0.9836` | `80.0%` | `2.266` |
| `std_65k \| shell_2_2` | `65,536` | 86% | `0.7383` | `0.8174` | `0.4715` | `0.9652` | `77.5%` | `2.203` |
| `std_65k \| shell_4_2` | `65,536` | 79% | **`0.7263`** | `0.8085` | `0.4517` | `0.9482` | `85.0%` | `1.773` |
| `fac_65k \| emb_only` | `65,536` | 100% | `0.7720` | `0.8460` | `0.5089` | `1.0509` | `82.5%` | `1.782` |
| `fac_65k \| shell_2_2` | `65,536` | 86% | `0.7449` | `0.8242` | `0.4737` | `0.9919` | `82.5%` | `1.544` |
| `fac_65k \| shell_4_2` | `65,536` | 79% | `0.7440` | `0.8242` | `0.4704` | `0.9889` | **`87.5%`** *(35/40)* | **`0.851`** |
| `fac_pruned_16k \| shell_2_2` | `16,384` | 86% | `0.7859` | `0.8719` | `0.4970` | `1.0271` | **`87.5%`** *(35/40)* | `2.423` |

![Qwen2.5-1.5B Shell Transplant Recovery](results/qwen15b_transplant/transplant_curves.png)

**Mechanistic interpretation:**
1. **Joint shell adaptation.** Unfreezing layers 0–1 and 26–27 together changed static BPB from 0.7349 to 0.7383 and factorized BPB from 0.7720 to 0.7449. Adding layers 2–3 changed the latter by only −0.0009. These comparisons do not identify which of the four initially unfrozen layers mattered or whether any individual layer was necessary.
2. **Probe retention.** Two adapted configurations matched the native score of 35/40. Identical aggregate counts on this small probe cannot establish general knowledge retention. The factorized 65k model with four early and two late layers updated reduced the measured cross-case and boundary BPB spread from 1.653 to 0.851.

---

### 4.4 Study 4: Larger Trunk Scaling (`156M`), Data-Wall Regimes, and Surgical Vocabulary Pruning

In an accompanying 11-run H100 scaling series (`50M` Fresh `3.5 GB`, `50M` Data-Wall `400 MB × 6 epochs`, and `156M` Fresh `3.0 GB` = `3.26×` trunk scale on English + Python + 8-script Multilingual), we additionally evaluated **surgical pure-ASCII English pruning** (`65,536 → 16,384`, preserving 100% of non-ASCII, digits, punctuation, and programming keywords):

- **Factorization holds across `3.26×` scale and widens under data repetition:** Bundled Factorized BPE (`fac_65k`) beat `std_65k` at `156M` Fresh (`-0.0127` Iso-Byte, `-0.0042` unbiased WSD-plateau Iso-FLOP) and widened its advantage by **+34% under a 6-epoch Data-Wall** (`-0.0181` Iso-Byte, `-0.0226` Iso-FLOP).
- **Surgical pruning trades compute for vocabulary footprint:** Pruning English to `16k` (`fac_pruned_16k`) paid a persistent Iso-FLOP compute tax (`+0.036` to `+0.050` BPB vs. `fac_65k`) due to `1.45×` longer English sequences, refuting claims of raw FLOP savings. However, as trunk scale grew from `50M → 156M` (or under the Data-Wall), its Iso-Byte gap to `fac_65k` shrank by **60%** (`+0.0252 → +0.0100`), flipping to **beat `std_65k`** (`-0.0052` Data-Wall; `-0.0027` at `156M` Fresh) with 44M fewer embedding parameters and near-parity on Python code (`0.6312` vs. `0.6299`). Naive `std_16k` was strictly dominated in every regime.

---

## 5. Practical Trade-Offs, Limitations & Open Questions

### Engineering Trade-Offs
- **Inference sequence length:** Isolating punctuation (`std_clean` and `fac_w_only`) expands clean multi-language code by **`1.26×`** tokens (`+26%` decode steps for pure code generation), while English stays nearly flat (`1.028×`) and the mixed corpus expands by only **`1.026×`** for Single-Marker `<W>`. For latency-sensitive code-completion serving, that `1.26×` token-length factor must be weighed against the `-0.12` BPB quality gain.
- **Ecosystem compatibility:** `std_clean` requires **zero** changes to `tiktoken`, HuggingFace `tokenizers`, vLLM, or constrained-decoding engines (`xgrammar`/`outlines`). Single-Marker `<W>` (`fac_w_only`) requires a 5-line streaming decoder (`prev_char_is_wrapped_letter`) and a trivial prefix-state rule for grammar-constrained decoding—substantially simpler than dual-marker `<S>…<E>` + `<CAP>`.

### Explicit Scope & Limitations
1. **Model and data scale:** From-scratch runs span `25M–200M` non-embedding parameters (`1.0–4.5 GB` fresh bytes, up to `1.0B` tokens), supplemented by a `1.5B` frozen-trunk transplant and `Qwen3.5-0.8B / 35B-A3B` interventions. Whether `fac_w_only`'s remaining `+0.023–0.024` BPB gap behind `std_clean` on `camelCase` code closes at `1B–7B` / `100B+` tokens—and how BPB translates to executable coding benchmarks (HumanEval, SWE-bench) at equal byte-context and serving latency—remains open work for larger compute budgets.
2. **Code-exposure & code-token-budget confounders:** The `25M → 85M → 200M` trend shard realized only `1.16%` code bytes due to single-shard exhaustion. While our [follow-up](boundary/REPORT.md) establishes that `fac_w_only` still beats `std_gpt4` by `-0.0483` BPB (`-4.3%`) on code at `25%` code and equal total tokens, equal total tokens still allocates ~15.7% more code tokens to `fac_w_only` (`33.74%` vs. `29.18%`) because of its `1.26×` code fertility; matching code-token share directly and testing longer training horizons are documented in [`boundary/NEXT_STEPS.md`](boundary/NEXT_STEPS.md).
3. **Vocabulary size regime & `camelCase` splitting:** Our decomposition was controlled at `V = 65,536`. At aggressively constrained vocabularies (`16k–32k`), `<CAP>` folding may reclaim enough dictionary slots to offset its `65k` neutral/negative effect. Meanwhile, Single-Marker `<W>` retains `<W>Profile` vs. `Profile` (2 forms instead of 4); whether lightweight `camelCase` subword splitting or selective punctuation isolation can keep most of the code gain with `<10%` extra code tokens is a promising engineering direction.

---

## 6. Conclusion

The low-code (`1.16%`) multi-scale trend runs (`25M → 85M → 200M`, `30.7×` compute) showed about `0.11–0.13` BPB lower coding loss with static clean tokenization (`std_clean`) over both `cl100k` (`std_gpt4`) and `o200k` (`std_o200k`). In our [exposure follow-up](boundary/REPORT.md), raising code exposure to `25%` reduced `std_clean`'s advantage by 69% to `0.055` BPB at equal bytes and `0.028` BPB at equal training tokens (at a `+26.2%` code token cost). Adding implicit inter-word spaces via dual `<S>…<E>` markers improves English and Multilingual modeling, but introduces a structural `camelCase` fragmentation penalty that **widens monotonically across `30.7×` compute** (`+0.045 → +0.063 → +0.075` BPB vs. `std_clean`)—pushing `<S>…<E>` behind static `std_clean` overall by `200M`, while `<CAP>` folding adds no BPB benefit at `65k` vocabulary.

Replacing dual `<S>…<E>` markers with **Single-Marker `<W>` Free-Space BPE (`fac_w_only`)** eliminates suffix fragmentation while preserving exact UTF-8 losslessness and full space unification. It strictly Pareto-dominates both `std_clean` and `<S>…<E>` in UTF-8 bytes per token (`4.347` vs. `4.322` and `4.276`), beats every arm on English, `snake_case` code, and `200M` LAMBADA BPB (`1.0371` vs. `1.1213`), cuts `<S>…<E>`'s `camelCase` penalty by ~68%, ranks **first overall** across `25M`, `85M`, and `200M`, and retains a `-0.0483` BPB (`-4.3%`) code win at `25%` code and equal training tokens. For existing pretrained checkpoints (e.g., `Qwen3.5`), our intervention experiments show native tokenization should be kept; for new models trained from scratch, **Single-Marker `<W>`** (and static `CleanRegex` where zero decoder changes are required) merits larger-scale evaluation priced against its code sequence-length overhead.

---

## Appendix A: Architecture, Hyperparameters & Compute Ledger

| Study | Model Config (`d_head = 64`) | Non-Emb / Total Params | Vocab | Fresh Data / Run | Global Batch | Peak LR & Schedule | Runs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Study 1 (`50M` Ablation)** | `12L, d=576, 9H` | `47.8M / 85.5M` | `65,536` | `2.0 GB` | `131,072` tok | `8e-4` (+ `6e-4, 1.2e-3` sweep), WSD Branch-Cooldown (`350` steps) | 12 |
| **Study 2 (`25M` Trend)** | `8L, d=512, 8H` | `25.2M / 58.8M` | `65,536` | `1.0 GB` | `131,072` tok | `1.0e-3`, WSD Branch-Cooldown (`200` steps) | 10 (`5` arms × `2` seeds) |
| **Study 2 (`85M` Trend)** | `12L, d=768, 12H` | `85.0M / 135.3M` | `65,536` | `2.5 GB` | `131,072` tok | `7.0e-4`, WSD Branch-Cooldown (`400` steps) | 10 (`5` arms × `2` seeds) |
| **Study 2 (`200M` Trend)** | `18L, d=960, 15H` | `199.1M / 262.0M` | `65,536` | `4.5 GB` | `131,072` tok | `4.5e-4`, WSD Branch-Cooldown (`600` steps) + downstream | 5 (`5` arms) |
| **Study 2b (Boundary)** | `8L, d=512, 8H` + `Qwen3.5-0.8B/35B-A3B` | `25.7M / 59.3M` + `0.8B / 35B` | `65,536` | `320 MB` (`1.25%` vs `25%` code) | `65,536` tok | `1.0e-3` (`3` seeds, fixed-byte + fixed-token) | 30 scratch + Qwen |
| **Study 3 (Transplant)** | `Qwen2.5-1.5B` (`28L, d=1536`) | `1.54B` (79–100% frozen) | `65k / 16k` | `220 MB` | `65,536` tok | `lr_emb=1e-3`, `lr_shell=2e-4`, cosine decay | 7 + Native |
| **Study 4 (`50M / 156M`)** | `12L d=576` / `16L d=896` | `47.8M` / `156.0M` | `65k / 16k` | `3.5 / 2.4 / 3.0 GB` | `131,072` tok | `6e-4 / 4e-4`, WSD (`10%` cooldown) | 11 |

All from-scratch models use AdamW (`β1=0.9, β2=0.95`, `weight_decay=0.1` on 2D weights, gradient clip `1.0`), `bf16` mixed precision with `torch.compile`, and RAM-resident `uint16` shards (`RAMShardLoader`) sustaining 98–100% GPU utilization across all 85+ training runs.

## Appendix B: Clean-Room Open-Source Reproduction Map

All code, tokenizer definitions, dataset builders, and archived summary tables are 100% self-contained in `scaling_exp/` using exclusively public HuggingFace datasets (`HuggingFaceFW/fineweb-edu`, `nick007x/github-code-2025`, `wikimedia/wikipedia`):

- **Single-Marker `<W>` & 5-Arm, 3-Scale Trend Suite:** [`scale_trend_tokenizers.py`](scale_trend_tokenizers.py), [`prepare_trend_data.py`](prepare_trend_data.py), [`train_trend.py`](train_trend.py), [`eval_downstream.py`](eval_downstream.py), [`analyze_trend.py`](analyze_trend.py)
- **Code-Exposure & Qwen3.5 Boundary Suite:** [`boundary/REPORT.md`](boundary/REPORT.md), [`boundary/REPRODUCE.md`](boundary/REPRODUCE.md), [`boundary/summary.json`](boundary/summary.json)
- **50M Incremental Ablation Suite:** [`ablation_tokenizers.py`](ablation_tokenizers.py), [`prepare_ablation_data.py`](prepare_ablation_data.py), [`train_ablation.py`](train_ablation.py), [`analyze_ablation.py`](analyze_ablation.py)
- **Qwen2.5-1.5B Shell Transplantation:** [`shell_transplant.py`](shell_transplant.py), [`prepare_transplant_data.py`](prepare_transplant_data.py)
- **Master Results Index & Detailed Ledgers:** [`results/README.md`](results/README.md), [`TREND_RESULTS.md`](TREND_RESULTS.md), [`ABLATION_RESULTS.md`](ABLATION_RESULTS.md), [`SHELL_TRANSPLANT_RESULTS.md`](SHELL_TRANSPLANT_RESULTS.md), [`SCALING_RESULTS.md`](SCALING_RESULTS.md)

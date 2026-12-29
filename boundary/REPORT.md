# When does a shared token actually help?

**Estimated incremental GPU rental was $7.25.** All three research pods were terminated.

**Decision.** Keep the native tokenizer on an existing Qwen checkpoint. For a new small model, put the single-marker tokenizer on the shortlist if code quality per training token is the priority. Price the longer inputs separately. Neither a favorable small-model loss nor a synthetic retrieval improvement establishes the value of retraining 35B.

![Three comparisons of tokenizer quality and cost](comparison.png)

## What the original study missed

The original [trend manifest](../results/trend_clean/dataset_meta.json) records 63,097,021 code bytes in 5,452,599,007 training bytes, **1.16%**. The preparation script [reads one GitHub shard](../prepare_trend_data.py) and removes exhausted sources. The 25% code target for the tokenizer slice and the 25% score weight are different from realized LM exposure. The trend trainer shuffles the packed contexts. The full-shard fraction is an exposure estimate for a partial pass, not an exact per-run counter. The original low-code result remains useful. Its magnitude needs this qualifier.

**Hypothesis.** A rare identifier provides few opportunities to learn that ` user`, `.user` and `_user` refer to the same string. Giving them a common representation should matter most with little code, particularly on changed-prefix repeats. An alternative explanation is that more tokens give the network more computation per byte. Another is that any distinctive common suffix supplies a useful retrieval cue. We tested all three. See the [initial plan](PLAN.md). The fixed-token, span, collision and natural continuation analyses are follow-ups, not independent preregistered confirmations.

## 1. Exposure explains much of the apparent effect

Each cell is the mean of three runs. Lower bits per UTF-8 byte (BPB) is better. Code is the equal-weight mean of two language groups. GPT-style and o200k-style refer to the regex families with locally fitted 65,536-token vocabularies. They are not production OpenAI tokenizers.

| Code share | Tokenizer | Train tokens, M | Python/Rust/C-family | JS/TS/Java/Go | Code | English |
|---|---|---:|---:|---:|---:|---:|
| 1.25% | GPT-style | 67.14 | 1.9488 | 1.8033 | 1.8760 | 1.3367 |
| | o200k-style | 67.03 | 1.9370 | 1.8046 | 1.8708 | 1.3360 |
| | Static clean | 69.63 | 1.7726 | 1.6228 | 1.6977 | 1.3402 |
| | Single marker W | 69.23 | 1.7410 | 1.6139 | **1.6775** | **1.3196** |
| 25% | GPT-style | 70.64 | 1.1954 | 1.0451 | 1.1202 | 1.3660 |
| | o200k-style | 70.65 | 1.1997 | 1.0520 | 1.1258 | 1.3693 |
| | Static clean | 77.95 | 1.1398 | 0.9905 | 1.0651 | 1.3687 |
| | Single marker W | 77.63 | 1.1222 | 0.9785 | **1.0503** | **1.3515** |

The static clean gain over GPT-style shrank **69%**, from 0.1784 to 0.0551 BPB. The paired change was +0.1233 [0.1180, 0.1286]. All three seeds showed attenuation. Relative to o200k-style the gains were 0.1731 and 0.0607. W added 0.0202 and 0.0148 versus clean. The scarce-code W advantage over clean reversed slightly in one seed. With 25% code it held in all three. This is a difference between two mixtures that replace English with code, not a law of model size.

**At equal training cost the ranking survives, but the margin shrinks.** We reused the rich GPT-style runs and trained six more models at exactly 70,644,924 targets per run, including document delimiters. This is the most decision-relevant scratch comparison.

| 25% source mix | Code BPB by seed | Mean | English | Code change vs GPT-style |
|---|---|---:|---:|---:|
| GPT-style | 1.1197, 1.1215, 1.1194 | 1.1202 | 1.3660 | — |
| Static clean | 1.0835, 1.0944, 1.0991 | 1.0923 | 1.3878 | −0.0279 [−0.0307, −0.0251] |
| W | 1.0765, 1.0708, 1.0685 | **1.0719** | 1.3664 | **−0.0483 [−0.0514, −0.0453]** |

W cuts code BPB by **4.3%** with nearly identical mean English loss. Static clean alone captures 58% of that absolute gain and costs 0.0218 English BPB. W beats static clean by 0.0204 [0.0181, 0.0226] on code. In contrast to the earlier fixed-byte comparison, this comparison lets a more compact tokenizer see more text. No fixed-token o200k run was needed for the primary contrast.

**Does this pay for mixed traffic?** With a hypothetical score weighting of 75% English and 25% code by bytes, the equal-token mean is 1.3046 for GPT-style, 1.3139 for clean and 1.2927 for W. W wins in each seed, though its average advantage over GPT-style is only **0.9%** on that mix. Static clean needs roughly 44% weight on code to offset its English loss at these point estimates. This calculation assumes linear utility in BPB and ignores serving cost.

**Serving cost.** Across the exact same 1,646,639 held-out code bytes, GPT-style used 429,412 tokens, o200k-style 430,511, clean 542,944 and W 541,902. W costs **26.2% more tokens than GPT-style** on this sample. A fixed token window fits about 21% fewer code bytes. W is slightly shorter than static clean. The native Qwen tokenizer used 453,023 tokens here, with a different vocabulary and training corpus. These are counts, not measured latency or dollars.

## 2. Changed prefixes matter, but explain a minority of the savings

We aligned identical byte spans at joint token boundaries without cutting ASCII letter runs. We tracked exact case-sensitive runs of three or more letters within a file window, including keywords and comments. A repeat is “changed” if its immediately preceding byte has never been seen with that run in the window. “Same” means it has. Spans with zero or multiple qualifying runs go to “other”. Surrounding punctuation can be included. This is a descriptive partition, not a parser or a randomized test of symbol semantics.

| Span class | Share of bytes | Clean minus GPT, scarce | Clean minus GPT, rich | W minus clean, rich |
|---|---:|---:|---:|---:|
| First | 39.8% | −0.111 | −0.033 | −0.013 |
| Same | 28.4% | −0.103 | −0.014 | −0.013 |
| Changed | 6.6% | −0.286 | −0.158 | −0.077 |
| Other | 25.1% | −0.343 | −0.110 | −0.004 |

The changed-minus-same clean advantage was 0.183 BPB [0.169, 0.196] at low exposure and 0.144 [0.134, 0.153] at high exposure. Yet the 15,413 changed runs accounted for only **11% and 19%** of the pooled clean savings. Other spans contributed about half in both mixtures. Attributing everything to identifier reuse would be wrong. Static clean also changes whitespace, operator grouping, number splitting and newline handling.

In those changed runs, the token containing the final letter matched a previous occurrence's final token 27.5% of the time for Qwen, 32.6% for GPT-style, 33.0% for o200k-style, 72.4% for clean and 100% for W. A matching ID may represent just a suffix. It need not identify the word uniquely.

## 3. A direct intervention on released Qwen models

We ran the released [0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) and [35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) checkpoints in BF16. No fine-tuning, generation sampling or chat template. Both used the same tokenizer hash. We fed alternate sequences of **existing IDs** that decode to identical text. “Prefix split” here means a separate space, dot or underscore followed by a bare word. It does not implement W, elide spaces or change weights.

**Lookup.** Each of 192 disjoint eight-key tables maps randomly selected keys to a permutation of A through H. For example, a row could be `key.user = D` and the query `key_user =`. We varied the prefix of all eight rows and the query over three choices. The same target, values and row order were reused for all conditions. Every key is one native token with each prefix. Native prompts cost 43 tokens. Splitting every key after its prefix or inside its word costs 52. The internal cut is near the midpoint, chosen to keep two tokens under every prefix.

| Model | Encoding | Same accuracy | Changed accuracy | Changed candidate bits ↓ | Changed unrestricted top-1 |
|---|---|---:|---:|---:|---:|
| 0.8B | Native | 96.5% | 73.4% | 1.728 | 68.8% |
| | Prefix split | 99.3% | 92.9% | 1.346 | 90.4% |
| | Internal split | 99.5% | 97.9% | 0.975 | 96.9% |
| 35B-A3B | Native | 99.7% | 95.1% | 0.878 | 74.0% |
| | Prefix split | 99.8% | 98.3% | 0.821 | 81.9% |
| | Internal split | 99.8% | 98.4% | 0.783 | 79.3% |

The primary outcome was negative log₂ probability of the correct answer after normalizing over the eight allowed tokens. The extra prefix-split effect on changed versus same queries was **−0.212 bits [−0.266, −0.160] at 0.8B and −0.020 [−0.060, +0.022] at 35B**. The 35B interaction is inconclusive even though the changed-only accuracy improved 3.1 points [1.7, 4.7]. Native accuracy was already near ceiling. Accuracy and probability tell different stories.

Splitting only the query or only the table gave 72.4% and 77.3% changed accuracy at 0.8B, and 95.3% and 95.3% at 35B. The biggest 0.8B native failures were directional, from space or dot to underscore (49.5% and 50.5%). These are unusual inputs, and the two checkpoints also differ in architecture and training. Their gap is not a pure scale effect.

**Why did internal splitting beat the whole word?** We had expected the opposite. In an exploratory test, all eight keys ended in the same letter. We kept the target and query split before that letter. Changing only the seven distractors to distinct, longer suffixes raised 0.8B accuracy from 83.3% to 94.3% at identical length. With a distinctive longer target suffix, the same change gave only +1.6 points. The interaction was +9.4 points [6.4, 12.5]. On 35B the accuracy interaction was −0.1 points [−2.2, 2.0]. This supports a cue from a distinctive suffix on the smaller model. Changing the cut also changes the preceding subtoken, so the result cannot isolate a specific neural circuit. This follow-up uses 192 tables, repeated vocabulary and four directed prefix changes involving underscore.

## 4. The result reverses on real continuations

Of 1,200 code files, 911 contained an eligible pair of repeated words within 96 native tokens. We selected one pair per file and sampled 512 files deterministically. Each mention was originally a single token including its prefix. We changed just those two mentions, adding two input tokens, and scored the same next eight **native** tokens with the true preceding text supplied at each step. This is a direct test of off-the-shelf retokenization. It cannot tell us how well an adapted model would do.

| Model | Native bits/token ↓ | Prefix split | Internal split | Prefix minus native, paired 95% interval |
|---|---:|---:|---:|---:|
| Qwen3.5-0.8B | 1.9190 | 2.0038 | 2.1688 | +0.0848 [0.0609, 0.1117] |
| Qwen3.5-35B-A3B | 1.2388 | 1.2629 | 1.3196 | +0.0242 [0.0138, 0.0351] |

On 35B the correct token ranked first 79.3% of the time natively and 79.0% with prefix splitting. The change was −0.29 percentage points [−0.76, +0.15]. The probability penalty is clearer than the accuracy difference. A token representation can make an artificial lookup easier while disrupting familiar syntax. These windows include comments and keywords. Neither test measures executable correctness, and we cannot rule out Qwen pretraining overlap.

## 5. Can the checkpoint learn the new input pattern?

A pretrained model has practiced the original segmentation. An inference-only comparison cannot separate that familiarity from a lasting disadvantage. We therefore updated all 752,393,024 language-model parameters of two copies of Qwen3.5-0.8B, once with native prompts and once with the same two prefix splits as in section 4. Both predicted the same eight original tokens, so this tests adapting the input convention, **not** transplanting W or replacing the output vocabulary.

Each copy saw 4,096 identical examples from 2,053 repositories in the same order. We used a single seed, FP32 parameters, BF16 autocast, AdamW at peak 0.00001 with five warmup and ten taper steps, 64 updates of 64 examples and 32,768 supervised targets. Evaluate both formats on 512 fresh, repository-disjoint examples. The secondary test reuses the original cohort after removing two exact context-plus-target overlaps with the adaptation stream identified by the [audit](results/audit.json). Its 510 remaining examples come from different repositories than either adaptation set. The two cohorts have different difficulty. Compare treatments within each cohort.

| Evaluation set | Model training | Native input | Split input | Split penalty, bits/token |
|---|---|---:|---:|---:|
| Fresh 512 | Untouched | **2.0652** | 2.1245 | +0.0593 |
| Fresh 512 | Native, 64 updates | 2.2237 | 2.2869 | +0.0632 |
| Fresh 512 | Split, 64 updates | 2.2168 | 2.2473 | +0.0305 |
| Original 510 | Native, 64 updates | 2.1219 | 2.1985 | +0.0766 |
| Original 510 | Split, 64 updates | 2.1105 | 2.1581 | +0.0476 |

**The familiarity penalty is partly trainable.** Relative to native fine-tuning, split fine-tuning reduced the input penalty by 0.0255 bits after 16 updates and by **0.0327 [0.0217, 0.0446]** after 64. The second set gave 0.0290 [0.0165, 0.0428]. This is evidence that prior exposure matters, and a reason to avoid treating the frozen comparison as evidence against pretraining with a new tokenizer.

**Learning the format did not establish an advantage.** When each model used its own format, split minus native loss was +0.0236 [−0.0009, +0.0492] on the fresh set and +0.0361 [+0.0143, +0.0607] on the second. Both matched runs performed worse than the untouched checkpoint on the fresh set, by 0.1585 bits for native and 0.1821 for split. This particular short, targeted fine-tune was unsuccessful as a quality upgrade. A single seed and learning rate cannot establish the best attainable result.

## What is worth funding?

For a new model, the strongest result is the equal-token W win, paired with a substantial code context cost. For an existing checkpoint, retain native segmentation. A useful next investment would test whether the fixed-token advantage survives longer pretraining and improves executable completion at equal context in bytes. The present evidence does not price a 35B retrain.

## Design and uncertainty

- Four existing vocabularies, same tied 8-layer, width-512 GPT with 25.7M trunk and 59.3M total parameters. One pass over about 320 million normalized bytes per mixture. Disjoint new shards from [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) and [GitHub Code 2025](https://huggingface.co/datasets/nick007x/github-code-2025) relative to the original tokenizer-training shards. Training code was hash-split by repository, capped at three files per repo, exact document deduplicated and filtered using the existing code rules. The held-out set has one opening window per repository, 600 per language group. Three repeated window hashes remain across repositories. English uses the first 500 original validation windows.
- Seeds 1337, 2026 and 4242. Randomized 1,024-token blocks, batches of up to 64 blocks, BF16, AdamW, peak LR 0.001, 100-step warmup and 150-step cooldown. Each tokenizer sees the same document stream per mixture, but block boundaries differ. The fixed-token comparison samples blocks without replacement from each longer stream. Compute matching here means equal trained token count, architecture, context, updates and padded batch shapes.
- Intervals use 5,000 paired bootstrap draws over tables or repositories. For scratch training, average seeds first and stratify by language group. These intervals condition on the observed seeds and fitted vocabularies. They exclude uncertainty from retraining, corpus choice and multiple comparisons. See [summary](summary.json) for seed values and direction-specific scores. The original shell transplant unfroze early and late layers together. It cannot locate the effect uniquely in the first two layers.
- Related research separates [explicit boundary markers](https://arxiv.org/abs/2608.08847) from [merging across word boundaries for compression](https://arxiv.org/abs/2503.13423). Our new evidence concerns exposure, retrieval and transfer. No inference about a proprietary tokenizer's exact implementation is required.

[Reproduction guide](REPRODUCE.md) · [Decision log](PLAN.md) · [Per-example measurements](results/)

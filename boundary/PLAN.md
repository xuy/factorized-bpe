# Boundary transfer study — decisions before results

This study is complete. See the [results](REPORT.md) and the [next experiment plan and handoff](NEXT_STEPS.md).

Research question: does removing glued prefixes help models reuse an identifier across syntactic contexts, and how much does that depend on scarcity of code during training?

The trend manifest has 63,097,021 code bytes out of 5,452,599,007. The packing loop exhausts a single shard then renormalizes implicitly by removing sources. The 25% evaluation weight and tokenizer-training target are not the LM exposure. The transplant study changes top and bottom layers together and lacks a single-marker arm. It cannot identify a necessary early circuit or predict 35B performance.

1. Compare the existing 65,536-entry GPT4-style, o200k-style, static clean and W tokenizers on identical normalized documents within each mix. Use 320 MB, 1.25% vs 25% code (equal snake and camel language-group byte targets), remainder English. Nested training sources. Use 25M trunk, three paired seeds, one pass, same token batch except residuals. Primary metric is the mean of the two code BPBs on new files, one per held-out repo. Report English separately. Primary contrast is clean minus GPT4, interaction rich minus scarce. Also compare W minus clean, W minus o200k and token costs. Expect attenuation with more code. This tests exposure with a fixed tokenizer, not vocabulary retraining or fixed FLOPs. No extrapolation of a scaling law.
2. Test released Qwen3.5-35B-A3B and a small sibling on randomized key/value recall. Compare same vs changed prefix, native vs deliberately separated prefix and shared bare word, plus equal-length internal split control. Require identical decoded text. Primary metric is correct-value log probability within the candidate set, also report accuracy. Test whether separation helps disproportionately on changed prefixes. Include both directions. This probes inference-time segmentation, not training a new vocabulary. Avoid claiming downstream coding gains. Use paired intervals over independent key sets.
3. Budget ceiling $100 incremental, including startup. Use separate named ephemeral pods, reserve headroom with local timeout termination. No access to other jobs. Prefer repeated controlled contrasts to a single bigger scratch run. Record deviations and negative results.

## Decisions during execution

- Used the original four fitted vocabularies. Kept the exact files compressed for repeatability. Held out new code by repository hash. Used English as the replacement source to avoid simultaneously changing a multilingual mixture.
- Added aligned span scoring on existing checkpoints to test whether name reuse accounts for the clean advantage. It explains only a minority. Common byte boundaries avoid a token-count denominator artifact.
- Added six fixed-token runs after seeing the code token premium. Reused the three rich GPT-style baselines. No extra scale point would resolve this confound.
- After internal splitting beat prefix splitting on 0.8B, added suffix collisions. After seeing high synthetic recall, checked the same interventions against unchanged real continuations. These are exploratory. Treat input perturbations as tests of an already-trained model only.
- The 0.8B pilot batch of 32 was restarted at 192 with one CPU thread. Both final checkpoints use the same batch size for recall. For natural continuations we used 96 and a smaller final batch.
- RunPod incremental rental estimate from local request through termination, rounded up to the nearest cent per pod. Four H100s at a combined $17.56/h for 1,098 s cost about $5.36. One H200 at $5.29/h for 904 s cost about $1.33. Both terminations verified. Total about $6.69 before any separate fees. No unrelated rentals included.

## Follow-up after questioning frozen-model inference

The inference comparison has an obvious familiarity confound. To estimate adaptation separately, fully fine-tune two copies of the same 0.8B language model, each on 4,096 examples with identical native continuation labels. Restrict the input change to two mentions so no new output head, vocabulary or initialization is needed. Cross-evaluate both copies on both formats. Use 64 updates and inspect step 16 for learning speed. If the model can accommodate the change, the split penalty should shrink relative to the native-trained copy. To justify switching it would also need to beat the native-trained copy on matched formats. Those are separate tests.

Used a fresh hash-split cohort from the cached shard 000 to avoid fitting to the prior 512-file results while the original windows were regenerated remotely. The separate original set serves as a replication. A check of prompt and target IDs found two exact duplicates across repository boundaries in the original set. Remove them from that replication. No such overlap in the fresh set. A data-generation smoke path also constructed unused examples from shards 002 and 003. Only shard 000 was used in these updates.

The adaptation H100 ran at $4.39/h for about 463 seconds, roughly $0.56. Its termination was verified separately. Across all three rentals the estimate is $7.25, excluding unrelated usage and any separate fees. No further runs were launched because the matched comparison showed partial adaptation but neither tuning treatment improved the untouched checkpoint.

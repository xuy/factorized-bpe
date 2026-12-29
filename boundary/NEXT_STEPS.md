# Next experiments and handoff

**Status as of December 28, 2026.** Proposed work only. No new jobs launched for this plan. The [original plan](PLAN.md), [results](REPORT.md) and [reproduction instructions](REPRODUCE.md) cover the completed study. Keep those results separate from new runs.

## The question

Does giving a word like `user` a consistent representation in ` user`, `.user` and `_user` help a small model write unfamiliar code after extensive training? Is the improvement worth fitting less code into the same context window?

The most informative test is whether the model can reuse a name it has never seen in training. A model may eventually learn common names in every spelling. It will still encounter new names in private repositories. This matters for open models such as Qwen 35B, but a small training run cannot estimate a 35B gain directly.

## What we know

- The original training corpus contained only 1.16% code by bytes. In the follow-up, moving from 1.25% to 25% code reduced the advantage of separating punctuation by 69%. That result concerns the simpler tokenizer called `std_clean`.
- At 25% code by bytes and 70,644,924 training tokens, our best tokenizer (`fac_w_only`, one marker at the start of a word) lowered code prediction loss by 4.3% relative to the conventional tokenizer (`std_gpt4`). English loss was nearly unchanged. Both use locally fitted vocabularies of 65,536 entries. This comparison used three seeds and models with 59.3 million parameters each.
- The same held-out code required 26.2% more tokens. That means about 21% less code fits in a fixed window. We have yet to measure the effect on working programs, latency or dollars per correct answer.
- Changing how two words were split helped artificial lookup but hurt real code prediction on released Qwen3.5 0.8B and 35B-A3B. Two short 0.8B fine-tunes reduced part of that disadvantage. Both performed worse than the untouched model. Neither used the full new tokenizer. Keep Qwen's original tokenizer for existing checkpoints for now.

## First check before spending money

The prior comparison equalized total tokens. It left different shares of the training budget for code. These counts were reconstructed from the [training manifest](results/manifest.json) and [sampling code](fit.py), including document delimiters. Verify them against the new data loader.

| Seed | Conventional code tokens | Single-marker code tokens |
|---|---:|---:|
| 1337 | 20,613,547 | 23,803,472 |
| 2026 | 20,613,547 | 23,874,128 |
| 4242 | 20,613,547 | 23,833,168 |
| Mean share of all tokens | 29.18% | 33.74% |

The single-marker model spent about 15.7% more token predictions on code. It saw fewer bytes of source text. Can the conventional model close the gap simply by spending more of its training budget on code?

**Start here.** Reproduce the original 70.64M-token setup using the saved vocabularies and seeds. Add a conventional model with exactly the same number of code and English targets as the single-marker model for each seed. Match the two code language groups separately. Obtain additional distinct training files for the conventional model, since the old pool has only 20.61M conventional code tokens. Apply the same filters and repository exclusions. Log actual bytes, tokens, distinct files and repeated documents by source. Keep the original 25%-by-bytes comparison alongside it. The two comparisons answer different questions because we cannot hold both source text and token counts fixed at once.

## Order of experiments

### 1. Does the conventional model catch up? Estimated $10–20 including the first check

**Hypothesis.** Consistent word representations let the model learn faster. If that is the main benefit, the gap should narrow as both models see more fresh code.

- Extend [prepare.py](prepare.py) and [fit.py](fit.py) in a new experiment directory. The old trainer saves only final weights. Prepare additional fresh data, preserve repository separation, remove duplicates, and save intermediate results. Do not assume old weights are available.
- Compare both tokenizers from scratch at the same total tokens and the same code token share, approximately 33.74%. Keep architecture, vocabulary size, context length, batch size, optimizer and learning schedule identical. Use the same shuffled source order within each group. Record exact counts and GPU time.
- Measure near 70M, 150M, 300M, 600M and, if affordable, 1B tokens. Use one continuous schedule for both models. The earlier 70M run cooled down at the end, so compare its result separately from a checkpoint still in training. Keep repeated-data experiments separate and lower priority than fresh data.
- Pilot one pair to measure throughput and cost. Repeat promising or uncertain comparisons with the other two seeds before drawing conclusions. Save model and optimizer state, training position and random state for resumption.
- Score identical unseen files using bits per UTF-8 byte, a measure of how surprised the model is by the same text. Lower is better. Average the two code language groups equally and show English separately. Report each seed and paired 95% intervals over repositories. Track the gap at every checkpoint.

### 2. Does it help with unfamiliar code? Estimated $3–8

**Hypothesis.** Even if average loss converges, the new tokenizer helps the model reproduce unfamiliar names when the preceding punctuation changes.

Design the tests before looking at new model outputs. Reuse the checkpoints from experiment 1. Hold out entire repositories and reserve a final untouched test set for the winning design.

- Take real examples where a name is defined and later used. Stop the prompt before the name. Ask the model to complete it without supplying any part of the answer. Score the exact decoded name, including case, up to the next identifier boundary.
- Create paired versions with consistent, valid invented names absent from training. Keep program meaning intact. Compare cases where the preceding character stays the same with cases where it changes, such as a parameter becoming an attribute. Vary distance, number of previous mentions, similar distractors and naming style. Ensure the definition remains visible in the equal-text test.
- **Primary outcome** is the percentage of unfamiliar names completed exactly when the preceding character changes. Compare the same examples for both models. Report the difference in percentage points and paired intervals by repository. Show results for unchanged prefixes and familiar names too.
- Test identical source text first. Then give each model the same token window ending at the same position in the file. Record how often the earlier definition falls outside the window. This measures the practical cost of longer inputs.
- Where models can generate short functions, measure how often the first completion passes all unit tests in an isolated environment. If both models score near zero, report the test as inconclusive. Record generation time and tokens per answer.

**Review after experiments 1 and 2.** Cap this first phase at $30 additional spend. If matching code allocation or training longer removes the average gain, check the unfamiliar-name result before stopping. If neither result survives, stop scaling and document the limits. If only unfamiliar names improve, focus on that narrower claim. Do not treat lower prediction loss alone as evidence of better programming.

### 3. Can we keep the gain while using fewer tokens? Estimated $5–15

Compare the conventional tokenizer, separating only dots and underscores from names, separating punctuation more broadly, the current single-marker tokenizer, and a version that keeps common punctuation sequences together. Train new vocabularies on the same training text with the same vocabulary size. Check exact text reconstruction and measure token counts locally before renting GPUs. Train only the most promising alternatives against both baselines.

The target is less than 10% extra code tokens while retaining most of the practical improvement. This is a proposed engineering target. Report the full quality and length trade-off even if no design meets it.

### 4. Does a larger model still benefit? Estimated $25–50, conditional

Proceed only if the advantage persists with longer training, repeats across seeds and helps practical completion at a fixed token window without a material English regression. Compare the conventional tokenizer with the strongest alternative at roughly 300–500M total parameters. Price a short pilot first. Use the same held-out tasks and several checkpoints. If the budget allows only a very short run, defer it because early learning speed is already being tested.

### 5. Return to Qwen only after the earlier tests

Defer spending on a vocabulary replacement. A future test would continue training a 0.8B or 1.5B Qwen model with a genuinely replaced vocabulary, alongside an equally trained copy using its original vocabulary and an untouched checkpoint. No 35B training is planned. Keep claims about training a new model separate from claims about modifying an existing one.

## Budget and operating notes

- The original research ceiling is **$100 total**. Prior incremental rentals were estimated at **$7.25**, leaving at most **$92.75** before other project fees. The high ends of all estimates combined exceed that remainder. The ceiling takes precedence. The user's interest in investing more did not specify an increased limit.
- Before renting, reconcile project spend, check current rates and pod ownership, and project the full cost including startup, data preparation, evaluation and shutdown. Set a time limit with headroom and verify termination. The earlier `arxiv-h100-p1` and `arxiv-h100-p2` jobs belonged to separate work. Leave unrelated jobs and files alone.
- Save code, configurations, dataset revisions, counts, per-example scores, costs and decisions in a new directory. For each change, record why it was made and whether results were already visible. Keep a running spend total. Never copy credentials into the experiment directory.

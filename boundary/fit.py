"""Single-GPU worker. One tokenizer per process. Run after prepare.py."""

import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from train import GPT, GPTConfig

OUT = Path("out")
T = 1024
MICRO = 16
BATCH = 64


@torch.no_grad()
def evaluate(model, arm):
    model.eval()
    result = {}
    for group in ("snake", "camel", "english"):
        if group == "english":
            data = json.loads(
                Path(f"data/trend_full/val/{arm}_english.json").read_text()
            )[:500]
            ids = [w["ids"] for w in data]
            sizes = [w["utf8_bytes"] for w in data]
        else:
            ids = json.loads(Path(f"{arm}_{group}.json").read_text())
            sizes = [w[2] for w in meta[group]]
        bits = []
        for j in range(0, len(ids), MICRO):
            batch = ids[j : j + MICRO]
            seq = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor([0] + w) for w in batch],
                batch_first=True,
                padding_value=-100,
            ).cuda()
            assert seq.size(1) <= T + 1
            with torch.autocast("cuda", torch.bfloat16):
                logits, _ = model(seq[:, :-1].clamp_min(0))
                nll = F.cross_entropy(
                    logits.flatten(0, 1), seq[:, 1:].flatten(), reduction="none"
                )
            bits.extend((nll.view(len(batch), -1).sum(1) / math.log(2)).tolist())
            del logits
        result[group] = {"bits": bits, "bytes": sizes, "bpb": sum(bits) / sum(sizes)}
    return result


def fit(arm, mix, seed):
    t0 = time.time()
    torch.manual_seed(seed)
    fixed = mix == "fixed"
    source = "rich" if fixed else mix
    parts = [
        np.fromfile(f"{arm}_{g}.bin", dtype=np.uint16, count=d["tokens"][arm])
        for g, d in meta[source].items()
    ]
    tokens = np.concatenate(parts)
    assert len(tokens) == sum(x["tokens"][arm] for x in meta[source].values())
    if fixed:
        budget = sum(x["tokens"]["std_gpt4"] for x in meta[source].values())
        # Uniform sample of complete context blocks, preserving the preceding input.
        # Select independently of training order. The final block is truncated.
        count = math.ceil(budget / T)
        chosen = np.random.default_rng(seed + 50000).choice(
            len(tokens) // T, count, replace=False
        )
        prev = np.zeros(count, dtype=np.int32)
        prev[chosen > 0] = tokens[chosen[chosen > 0] * T - 1]
        tokens = (
            tokens[: len(tokens) // T * T].reshape(-1, T)[chosen].reshape(-1)[:budget]
        )
    # Each token, including each document delimiter, is a target exactly once.
    n = math.ceil(len(tokens) / T)
    stream = torch.full((n * T + 1,), -100, dtype=torch.long, device="cuda")
    stream[0] = 0
    stream[1 : 1 + len(tokens)] = torch.from_numpy(tokens.astype(np.int32)).cuda()
    chunks = stream.unfold(0, T + 1, T)
    if fixed:
        chunks = chunks.clone()
        chunks[:, 0] = torch.from_numpy(prev).cuda()
    order = np.random.default_rng(seed).permutation(n)
    batches = np.array_split(order, math.ceil(n / BATCH))
    model = GPT(GPTConfig(65536, 8, 8, 512, T)).cuda()
    opt = torch.optim.AdamW(
        [
            {
                "params": [x for x in model.parameters() if x.ndim >= 2],
                "weight_decay": 0.1,
            },
            {
                "params": [x for x in model.parameters() if x.ndim < 2],
                "weight_decay": 0.0,
            },
        ],
        lr=0.001,
        betas=(0.9, 0.95),
        fused=True,
    )
    fwd = torch.compile(model)
    print(arm, mix, seed, len(tokens), len(batches), flush=True)
    losses = []
    for i, idx in enumerate(batches):
        opt.zero_grad(set_to_none=True)
        lr = 0.001 * min(1.0, (i + 1) / 100, 0.1 + 0.9 * (len(batches) - 1 - i) / 150)
        for pg in opt.param_groups:
            pg["lr"] = lr
        batch = chunks[torch.as_tensor(idx, device="cuda")]
        denom = len(idx) * T - ((n * T - len(tokens)) if n - 1 in idx else 0)
        total = 0.0
        # Fixed shape even for the few short batches.
        if len(idx) < BATCH:
            batch = F.pad(batch, (0, 0, 0, BATCH - len(idx)), value=-100)
        for part in batch.split(MICRO):
            with torch.autocast("cuda", torch.bfloat16):
                loss = (
                    fwd(
                        part[:, :-1].clamp_min(0),
                        part[:, 1:].contiguous(),
                        reduction="sum",
                    )[1]
                    / denom
                )
            loss.backward()
            total += loss.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if i % 100 == 0 or i + 1 == len(batches):
            losses.append([i + 1, total.item(), time.time() - t0])
            print(i + 1, round(total.item(), 4), round(time.time() - t0, 1), flush=True)
    result = evaluate(model, arm)
    print({k: round(v["bpb"], 5) for k, v in result.items()}, flush=True)
    path = OUT / f"{arm}-{mix}-{seed}.json"
    torch.save(model.state_dict(), path.stem + ".pt")
    path.write_text(
        json.dumps(
            dict(
                arm=arm,
                mix=mix,
                seed=seed,
                tokens=len(tokens),
                losses=losses,
                eval=result,
            )
        )
    )


if __name__ == "__main__":
    meta = json.loads((OUT / "manifest.json").read_text())
    arm = sys.argv[1]
    if len(sys.argv) > 2:
        fit(arm, "fixed", int(sys.argv[2]))
        sys.exit()
    for seed in (1337, 2026, 4242):
        for mix in ("scarce", "rich"):
            if not (OUT / f"{arm}-{mix}-{seed}.json").exists():
                fit(arm, mix, seed)

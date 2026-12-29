"""Paired full fine-tuning on 4,096 matched continuations. Original output token IDs."""

import sys
import json
import math
import time
from pathlib import Path
import torch
from transformers import Qwen3_5ForCausalLM


def calc(model, batch, mode):
    inputs = [r[mode] + r["y"][:-1] for r in batch]
    x = torch.tensor([a + [0] * (105 - len(a)) for a in inputs], device="cuda")
    idx = torch.tensor([len(a) - 8 for a in inputs], device="cuda")[
        :, None
    ] + torch.arange(8, device="cuda")
    with torch.autocast("cuda", torch.bfloat16):
        h = model.model(input_ids=x, use_cache=False).last_hidden_state
        logits = model.lm_head(
            h[torch.arange(len(batch), device="cuda")[:, None], idx]
        ).float()
        y = torch.tensor([r["y"] for r in batch], device="cuda")
        nll = torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), y.flatten(), reduction="none"
        ).view_as(y)
    return nll, logits.detach().argmax(-1) == y


@torch.no_grad()
def evaluate(model, test):
    model.eval()
    out = {}
    for mode in ("native", "clean"):
        parts = [calc(model, test[i : i + 64], mode) for i in range(0, len(test), 64)]
        bits = torch.cat([r[0] for r in parts]) / math.log(2)
        ok = torch.cat([r[1] for r in parts])
        assert torch.isfinite(bits).all()
        out[mode] = dict(bits=bits.tolist(), ok=ok.tolist())
        print("eval", mode, bits.mean().item(), ok.float().mean().item(), flush=True)
    return out


def main(mode):
    assert mode in ("native", "clean", "smoke")
    torch.manual_seed(166)
    model = Qwen3_5ForCausalLM.from_pretrained(
        "0.8B", dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    ).float()
    opt = torch.optim.AdamW(
        model.parameters(), lr=1e-5, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )
    if mode == "smoke":
        train = [{"native": list(range(96)), "y": list(range(8))}] * 64
        test = []
        mode = "native"
    else:
        test = json.loads(Path("test.json").read_text())
        train = json.loads(Path("adapt-input.json").read_text())
        assert len(test) == 512 and len(train) == 4096
        assert len({r["repo"] for r in test}) == 512
        assert {r["repo"] for r in test}.isdisjoint(r["repo"] for r in train)
        assert {tuple(r["native"] + r["y"]) for r in test}.isdisjoint(
            tuple(r["native"] + r["y"]) for r in train
        )
    out = {
        "train": mode,
        "params": sum(x.numel() for x in model.parameters()),
        "loss": [],
    }
    if mode == "native" and test:
        out["0"] = evaluate(model, test)
    start = time.time()
    for j in range(0, len(train), 64):
        model.train()
        step = j // 64 + 1
        opt.param_groups[0]["lr"] = 1e-5 * min(step / 5, 1.0, (65 - step) / 10)
        opt.zero_grad(set_to_none=True)
        loss = calc(model, train[j : j + 64], mode)[0].mean()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        out["loss"].append(loss.item())
        if step == 1 or step % 8 == 0:
            print(
                step,
                loss.item(),
                norm.item(),
                round(time.time() - start, 2),
                flush=True,
            )
        if step in (16, 64) and test:
            out[str(step)] = evaluate(model, test)
            Path("adapt-" + mode + ".json").write_text(json.dumps(out))
    if test:
        out["original"] = evaluate(model, json.loads(Path("../test.json").read_text()))
        Path("adapt-" + mode + ".json").write_text(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1])

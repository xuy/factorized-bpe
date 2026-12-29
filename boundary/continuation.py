"""Matched 8-token continuation, native output space, no retokenization of target."""

import math
import sys
import json
from pathlib import Path
import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM


@torch.inference_mode()
def main(size):
    cls = Qwen3_5MoeForCausalLM if "35B" in size else Qwen3_5ForCausalLM
    model = cls.from_pretrained(
        size, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    ).eval()
    data = json.loads(Path("natural-input.json").read_text())
    assert len(data) == 512 and len({(r["group"], r["j"]) for r in data}) == len(data)
    out = [{k: r[k] for k in ["group", "j", "p", "q"]} for r in data]
    for mode in ["native", "clean", "internal"]:
        for start in range(0, len(data), 96):
            batch = data[start : start + 96]
            # Padding occurs strictly after scored positions. Causal states ignore it.
            inputs = [r[mode] + r["y"][:-1] for r in batch]
            x = torch.tensor([a + [0] * (105 - len(a)) for a in inputs], device="cuda")
            idx = torch.tensor([len(a) - 8 for a in inputs], device="cuda")[
                :, None
            ] + torch.arange(8, device="cuda")
            h = model.model(input_ids=x, use_cache=False).last_hidden_state
            logits = model.lm_head(
                h[torch.arange(len(batch), device="cuda")[:, None], idx]
            ).float()
            y = torch.tensor([r["y"] for r in batch], device="cuda")
            bits = torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), y.flatten(), reduction="none"
            ).view_as(y) / math.log(2)
            assert torch.isfinite(bits).all()
            ok = logits.argmax(-1) == y
            for j, (b, o) in enumerate(zip(bits.tolist(), ok.tolist())):
                out[start + j][mode] = dict(bits=b, ok=o)
            del h, logits
            print(mode, start, flush=True)
        Path("natural-" + size + ".json").write_text(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1])

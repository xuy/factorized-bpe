"""Paired byte-identical Qwen recall intervention. Save one record per table/condition."""

import argparse
import random
import re
import time
import json
from tokenizers import Tokenizer

PREFIX = [" ", ".", "_"]


def tables(tok):
    def e(s):
        return tok.encode(s, add_special_tokens=False).ids

    pool = []
    cuts = {}
    for w in sorted(tok.get_vocab()):
        if not re.fullmatch("[a-z]{3,10}", w):
            continue
        if any(len(e(p + w)) != 1 or len(e("key" + p + w + " =")) != 3 for p in PREFIX):
            continue
        possible = [
            i
            for i in range(1, len(w))
            if len(e(w[i:])) == 1 and all(len(e(p + w[:i])) == 1 for p in PREFIX)
        ]
        if possible:
            cuts[w] = min(possible, key=lambda i: abs(i - len(w) / 2))
            pool.append(w)
    rng = random.Random(5881)
    rng.shuffle(pool)
    print("pool", len(pool), flush=True)
    assert len(pool) >= 192 * 8
    for j in range(192):
        keys = pool[8 * j : 8 * j + 8]
        values = rng.sample(range(8), 8)
        target = rng.randrange(8)
        yield keys, values, target, [cuts[w] for w in keys]


def prompts(tok):
    def e(s):
        return tok.encode(s, add_special_tokens=False).ids

    labels = [e(" " + chr(65 + i)) for i in range(8)]
    assert all(len(x) == 1 for x in labels)
    labels = [x[0] for x in labels]
    items = list(tables(tok))
    for mode in ("native", "clean", "internal", "query", "table"):
        for a, p in enumerate(PREFIX):
            for b, q in enumerate(PREFIX):
                rows = []
                for j, (keys, values, target, cuts) in enumerate(items):
                    text = ""
                    ids = []
                    for k in range(9):
                        query = k == 8
                        i = target if query else k
                        pre = q if query else p
                        w = keys[i]
                        end = " =" if query else " = " + chr(65 + values[i]) + "\n"
                        text += "key" + pre + w + end
                        if mode == "internal":
                            split = cuts[i]
                        elif mode == "clean" or mode == ("query" if query else "table"):
                            split = 0
                        else:
                            split = len(w)
                        ids += e("key") + e(pre + w[:split]) + e(w[split:]) + e(end)
                    assert tok.decode(ids) == text
                    if mode == "native":
                        assert ids == e(text)
                    rows.append((ids, values[target], target))
                yield mode, a, b, rows, labels


def main():
    import torch
    from transformers import Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM

    parser = argparse.ArgumentParser()
    parser.add_argument("size")
    parser.add_argument("--bs", type=int, default=32)
    parser.add_argument("--collision", action="store_true")
    args = parser.parse_args()
    size = args.size
    tok = Tokenizer.from_file(size + "/tokenizer.json")
    cls = Qwen3_5MoeForCausalLM if "35B" in size else Qwen3_5ForCausalLM
    model = cls.from_pretrained(
        size, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    ).eval()
    print(
        "loaded",
        size,
        getattr(model.config, "_experts_implementation", None),
        flush=True,
    )
    start = time.time()
    generator = prompts
    prefix = "recall-"
    if args.collision:
        from collision import prompts as generator

        prefix = "collision-"
    with torch.inference_mode(), open(prefix + size + ".jsonl", "w") as f:
        for mode, a, b, rows, labels in generator(tok):
            x = torch.tensor([r[0] for r in rows], device="cuda")
            logits = torch.cat(
                [
                    model(z, use_cache=False, logits_to_keep=1).logits[:, 0].float()
                    for z in x.split(args.bs)
                ]
            )
            y = torch.tensor([r[1] for r in rows], device="cuda")
            order = torch.arange(len(rows), device="cuda")
            scores = logits[:, labels]
            ok = (scores.argmax(-1) == y).int().tolist()
            bits = (-scores.log_softmax(-1)[order, y] / 0.6931471805599453).tolist()
            exact = (
                (logits.argmax(-1) == torch.tensor(labels, device="cuda")[y])
                .int()
                .tolist()
            )
            absolute = (
                -logits.log_softmax(-1)[order, torch.tensor(labels, device="cuda")[y]]
                / 0.6931471805599453
            ).tolist()
            assert torch.isfinite(logits).all()
            f.write(
                json.dumps(
                    dict(
                        mode=mode,
                        a=a,
                        b=b,
                        tokens=x.size(1),
                        ok=ok,
                        bits=bits,
                        exact=exact,
                        absolute=absolute,
                    )
                )
                + "\n"
            )
            f.flush()
            print(
                mode,
                a,
                b,
                x.size(1),
                sum(ok),
                round(time.time() - start, 2),
                flush=True,
            )


if __name__ == "__main__":
    main()

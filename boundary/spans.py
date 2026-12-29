"""Exploratory decomposition of natural code NLL on common byte spans."""

import json
import re
import sys
from pathlib import Path
import numpy as np
from scale_trend_tokenizers import TrendTokenizer, SYM_W
from tokenizer_suite import UNICODE_TO_BYTES
from prepare import ARMS, ROOT


def boundaries(tok, ids, raw):
    # Standalone W without an implicit space belongs to the following span.
    cuts = {0: 0}
    pos = 0
    for j, i in enumerate(ids):
        sym = tok.backend.id_to_token(i)
        if sym.startswith(SYM_W) and raw[pos : pos + 1] == b" ":
            pos += 1
        payload = bytes(UNICODE_TO_BYTES[c] for c in sym if c != SYM_W)
        assert raw[pos : pos + len(payload)] == payload
        pos += len(payload)
        cuts.setdefault(pos, j + 1)
    assert pos == len(raw) and cuts[pos] == len(ids)
    return cuts


def partition(raw, cuts):
    # Smallest joint blocks that also never cut through an ASCII letter run.
    shared = sorted(set.intersection(*(set(x) for x in cuts.values())))
    seen = {}
    matches = list(re.finditer(rb"[a-zA-Z]+", raw))
    flags = {}
    for m in matches:
        w = m.group()
        pre = raw[m.start() - 1 : m.start()] if m.start() else b""
        past = seen.setdefault(w, set())
        if len(w) >= 3:
            flags[m.start()] = (
                "first" if not past else "same" if pre in past else "changed"
            )
        past.add(pre)
    ok = [
        x for x in shared if not (raw[x - 1 : x].isalpha() and raw[x : x + 1].isalpha())
    ]
    for left, r in zip(ok, ok[1:]):
        tags = [flags[i] for i in range(left, r) if i in flags]
        yield left, r, tags[0] if len(tags) == 1 else "other"


GROUPS = ["first", "same", "changed", "other"]


def make():
    toks = {a: TrendTokenizer.load(ROOT / "tokenizers", a) for a in ARMS}
    for g in ("snake", "camel"):
        rows = {a: json.loads(Path(f"{a}_{g}.json").read_text()) for a in ARMS}
        data = {a: [] for a in ARMS}
        for j, row in enumerate(rows[ARMS[0]]):
            raw = toks[ARMS[0]].decode(row).encode()
            cuts = {a: boundaries(t, rows[a][j], raw) for a, t in toks.items()}
            counts = np.zeros((4, 2), dtype=int)
            labels = {a: [] for a in ARMS}
            for left, r, tag in partition(raw, cuts):
                i = GROUPS.index(tag)
                counts[i] += [1, r - left]
                for a, c in cuts.items():
                    labels[a].extend([i] * (c[r] - c[left]))
            for a in ARMS:
                assert len(labels[a]) == len(rows[a][j])
                data[a].append((counts.tolist(), labels[a]))
        for a in ARMS:
            Path(f"spans_{a}_{g}.json").write_text(json.dumps(data[a]))
        print(g, "done", flush=True)


def score(arm):
    import torch
    from train import GPT, GPTConfig
    from torch.nn import functional as F
    import time

    model = GPT(GPTConfig(65536, 8, 8, 512, 1024)).cuda().eval()
    batches = {}
    for g in ("snake", "camel"):
        spans = json.loads(Path(f"spans_{arm}_{g}.json").read_text())
        rows = json.loads(Path(f"{arm}_{g}.json").read_text())
        batches[g] = rows, spans
    for seed in (1337, 2026, 4242):
        for mix in ("scarce", "rich"):
            name = f"{arm}-{mix}-{seed}"
            dest = Path(f"out/spans-{name}.json")
            if dest.exists():
                continue
            while not Path(f"out/{name}.json").exists():
                time.sleep(5)
            ref = json.loads(Path(f"out/{name}.json").read_text())
            model.load_state_dict(
                torch.load(name + ".pt", map_location="cpu", weights_only=True)
            )
            results = {}
            with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
                for g, (rows, spans) in batches.items():
                    out = []
                    for j in range(0, len(rows), 16):
                        seq = torch.nn.utils.rnn.pad_sequence(
                            [torch.tensor([0] + w) for w in rows[j : j + 16]],
                            batch_first=True,
                            padding_value=-100,
                        ).cuda()
                        logits = model(seq[:, :-1].clamp_min(0))[0]
                        bits = F.cross_entropy(
                            logits.flatten(0, 1), seq[:, 1:].flatten(), reduction="none"
                        ).reshape(len(seq), -1).cpu().numpy() / np.log(2)
                        del logits
                        for k, v in enumerate(bits):
                            counts, labels = spans[j + k]
                            assert np.isfinite(v).all()
                            out.append(
                                [
                                    counts,
                                    np.bincount(
                                        labels, weights=v[: len(labels)], minlength=4
                                    ).tolist(),
                                ]
                            )
                    # A fresh eager RoPE cache can differ slightly from the compiled training cache.
                    diff = np.array([sum(x[1]) for x in out]) - ref["eval"][g]["bits"]
                    delta = diff.sum() / sum(ref["eval"][g]["bytes"])
                    print(
                        g, "max file bits", abs(diff).max(), "aggregate BPB diff", delta
                    )
                    assert abs(delta) < 0.0005 and abs(diff).max() < 15
                    results[g] = out
            dest.write_text(json.dumps(results))
            print(name, "done", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        make()
    else:
        score(sys.argv[1])

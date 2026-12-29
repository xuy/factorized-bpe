"""Sample deterministic natural continuation tests, one changed-prefix case per repository."""

from pathlib import Path
from tokenizers import Tokenizer
import re
import json
import random
import collections
from prepare import ROOT
from scale_trend_tokenizers import TrendTokenizer


def get_pairs(q, s, g, j):
    def enc(s):
        return q.encode(s).ids

    z = q.encode(s)
    byspan = {pair: i for i, pair in enumerate(z.offsets)}
    hits = collections.defaultdict(list)
    pairs = []
    for m in re.finditer(r"[a-zA-Z]{3,}", s):
        w = m.group()
        start = m.start() - 1
        i = byspan.get((start, m.end()))
        if start < 0 or i is None or s[start] not in " ._(/[" or len(enc(w)) != 1:
            continue
        pre = s[start]
        for k, p in hits[w]:
            if p == pre or i - k >= 96 or i + 8 >= len(z.ids):
                continue
            splits = [
                cut
                for cut in range(1, len(w))
                if all(
                    len(enc(piece)) == 1
                    for piece in (p + w[:cut], pre + w[:cut], w[cut:])
                )
            ]
            if not splits:
                continue
            split = min(splits, key=lambda x: abs(x - len(w) / 2))
            a = max(0, i - 95)
            if any(k < h < i for h, _ in hits[w]):
                continue
            x = z.ids[a : i + 1]

            def alt(cut):
                return (
                    z.ids[a:k]
                    + enc(p + w[:cut])
                    + enc(w[cut:])
                    + z.ids[k + 1 : i]
                    + enc(pre + w[:cut])
                    + enc(w[cut:])
                )

            c = alt(0)
            u = alt(split)
            if not (
                len(c) == len(u) == len(x) + 2
                and q.decode(c) == q.decode(u) == q.decode(x)
            ):
                continue
            pairs.append(
                dict(
                    group=g,
                    j=j,
                    native=x,
                    clean=c,
                    internal=u,
                    y=z.ids[i + 1 : i + 9],
                    p=p,
                    q=pre,
                )
            )
        hits[w].append((i, pre))
    return pairs


def main():
    q = Tokenizer.from_file("qwen.json")
    t = TrendTokenizer.load(ROOT / "tokenizers", "std_gpt4")
    rng = random.Random(4099)
    samples = []
    for g in ("snake", "camel"):
        for j, ids in enumerate(
            json.loads(Path("std_gpt4_" + g + ".json").read_text())
        ):
            s = t.decode(ids)
            pairs = get_pairs(q, s, g, j)
            if pairs:
                samples.append(rng.choice(pairs))
    rng.shuffle(samples)
    print("eligible", len(samples), collections.Counter(r["group"] for r in samples))
    Path("natural-input.json").write_text(json.dumps(samples[:512]))


if __name__ == "__main__":
    main()

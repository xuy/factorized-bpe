"""Exploratory, motivated by the internal split outperforming prefix separation."""

import random
import re
from collections import defaultdict
from recall import PREFIX


def trials(tok):
    def e(s):
        return tok.encode(s, add_special_tokens=False).ids

    pool = defaultdict(list)
    cuts = {}
    for w in sorted(tok.get_vocab()):
        if not re.fullmatch("[a-z]{3,10}", w):
            continue
        if any(
            len(e(p + w)) != 1
            or len(e("key" + p + w + " =")) != 3
            or len(e(p + w[:-1])) != 1
            for p in PREFIX
        ):
            continue
        options = [
            i
            for i in range(1, len(w) - 1)
            if len(e(w[i:])) == 1 and all(len(e(p + w[:i])) == 1 for p in PREFIX)
        ]
        if options:
            cuts[w] = min(options, key=lambda i: abs(i - len(w) / 2))
            pool[w[-1]].append(w)
    rng = random.Random(71289)
    endings = sorted(
        c for c, ws in pool.items() if len({w[cuts[w] :] for w in ws}) >= 8
    )
    print("eligible endings", endings, flush=True)
    for j in range(192):
        candidates = pool[endings[j % len(endings)]][:]
        rng.shuffle(candidates)
        choices = {w[cuts[w] :]: w for w in candidates}
        keys = rng.sample(list(choices.values()), 8)
        yield keys, rng.sample(range(8), 8), rng.randrange(8), [cuts[w] for w in keys]


def prompts(tok):
    def e(s):
        return tok.encode(s, add_special_tokens=False).ids

    labels = [e(" " + chr(65 + i))[0] for i in range(8)]
    items = list(trials(tok))
    for a, b in ((0, 2), (2, 0), (1, 2), (2, 1)):
        for mode in (
            "native",
            "clean",
            "short_short",
            "short_long",
            "long_short",
            "long_long",
        ):
            rows = []
            for keys, values, target, cuts in items:
                text = ""
                ids = []
                for j in range(9):
                    i = j if j < 8 else target
                    pre = PREFIX[a if j < 8 else b]
                    w = keys[i]
                    end = " = " + chr(65 + values[i]) + "\n" if j < 8 else " ="
                    text += "key" + pre + w + end
                    if mode == "native":
                        cut = len(w)
                    elif mode == "clean":
                        cut = 0
                    elif mode.split("_")[int(i != target)] == "short":
                        cut = len(w) - 1
                    else:
                        cut = cuts[i]
                    ids += e("key") + e(pre + w[:cut]) + e(w[cut:]) + e(end)
                assert tok.decode(ids) == text and len(ids) == (
                    43 if mode == "native" else 52
                )
                if mode == "native":
                    assert ids == e(text)
                rows.append((ids, values[target], target))
            yield mode, a, b, rows, labels

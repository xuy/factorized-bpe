"""Regenerate identical natural windows for the second adaptation evaluation."""

import random
import json
from pathlib import Path
from tokenizers import Tokenizer
from natural import get_pairs
from prepare import data, sha


def main():
    _, val = data()
    ref = json.loads(Path("boundary/results/manifest.json").read_text())
    q = Tokenizer.from_file("0.8B/tokenizer.json")
    rng = random.Random(4099)
    test = []
    for g, items in val.items():
        for j, (rh, ext, w) in enumerate(items):
            assert [rh, ext, len(w.encode()), sha(w.encode())] == ref[g][j]
            pairs = get_pairs(q, w, g, j)
            if pairs:
                test.append(rng.choice(pairs))
    rng.shuffle(test)
    test = test[:512]
    rows = json.loads(Path("boundary/results/natural-0.8B.json").read_text())
    assert all(
        all(r[k] == s[k] for k in ("j", "group", "p", "q"))
        for r, s in zip(rows, test, strict=True)
    )
    Path("test.json").write_text(json.dumps(test))
    print("verified test", len(test), flush=True)


if __name__ == "__main__":
    main()

"""Verify the two independent adaptation evaluation sets, without saving text."""

import json
import hashlib
from pathlib import Path
from collections import Counter
from tokenizers import Tokenizer


def load(path):
    return json.loads(Path(path).read_text())


def audit(train, test, original, qfile):
    q = Tokenizer.from_file(qfile)
    assert (len(train), len(test), len(original)) == (4096, 512, 512)
    assert len({r["repo"] for r in test}) == 512
    manifest = load(Path(__file__).parent / "results/manifest.json")
    repos = {r[0] for g in ("snake", "camel") for r in manifest[g]}
    assert not repos.intersection(x["repo"] for x in train + test)
    assert not {x["repo"] for x in test}.intersection(x["repo"] for x in train)

    def key(r):
        return tuple(r["native"] + r["y"])

    assert len({key(x) for x in train + test}) == 4608
    trained = {key(x) for x in train}
    overlaps = [i for i, r in enumerate(original) if key(r) in trained]
    result = {"original_train_exact_overlaps": overlaps}
    for label, rows in [("train", train), ("fresh", test), ("original", original)]:
        for r in rows:
            assert len(r["y"]) == 8 and len(r["native"]) <= 96
            assert len(r["clean"]) == len(r["native"]) + 2
            assert q.decode(r["native"]) == q.decode(r["clean"])
        result[label] = {
            "groups": dict(Counter(x["group"] for x in rows)),
            "native_input_tokens": sum(len(x["native"]) for x in rows),
            "sha256": hashlib.sha256(
                json.dumps([key(x) for x in rows]).encode()
            ).hexdigest(),
        }
        if label != "original":
            result[label]["repositories"] = len({x["repo"] for x in rows})
    return result


if __name__ == "__main__":
    result = audit(
        load("fresh/adapt-input.json"),
        load("fresh/test.json"),
        load("test.json"),
        "0.8B/tokenizer.json",
    )
    Path("audit.json").write_text(json.dumps(result, indent=2))

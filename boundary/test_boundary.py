"""CPU regression checks. Run from scaling_exp with PYTHONPATH=. python -m unittest discover -s boundary."""

import gzip
import hashlib
import json
import unittest
from pathlib import Path
from tokenizers import Tokenizer

from analyze import ROOT, ARMS, read
from scale_trend_tokenizers import TrendTokenizer
from spans import boundaries, partition


class Alignment(unittest.TestCase):
    def test_roundtrip_partition(self):
        manifest = read("manifest.json")
        toks = {}
        for a in ARMS:
            src = Path(__file__).parent / "vocab" / (a + ".json.gz")
            raw = gzip.decompress(src.read_bytes())
            self.assertEqual(
                hashlib.sha256(raw).hexdigest(), manifest["tokenizer_sha256"][a]
            )
            toks[a] = TrendTokenizer(a, Tokenizer.from_str(raw.decode()))
        for s in (
            "alpha beta.alpha.beta alpha",
            "μ变量 = café\n_foo.foo 💡 foo",
            "a  b\r\n\t./-4",
            "abc abc_abc.abc.abc",
            "Hello World!",
        ):
            raw = s.encode()
            ids = {a: t.encode(s, already_normalized=True) for a, t in toks.items()}
            for a, t in toks.items():
                self.assertEqual(s, t.decode(ids[a]))
            cuts = {a: boundaries(t, ids[a], raw) for a, t in toks.items()}
            groups = list(partition(raw, cuts))
            self.assertEqual(sum(r - left for left, r, _ in groups), len(raw))
            for a, c in cuts.items():
                self.assertEqual(
                    sum(c[r] - c[left] for left, r, _ in groups), len(ids[a])
                )

    def test_repeat(self):
        s = b"abc abc_abc.abc.abc"
        cuts = {"x": dict(enumerate(range(len(s) + 1)))}
        tags = [t for _, _, t in partition(s, cuts) if t != "other"]
        self.assertEqual(tags, ["first", "changed", "changed", "changed", "same"])

    def test_saved_bytes(self):
        ref = read("manifest.json")
        for f in ROOT.glob("std*.json"):
            row = json.loads(f.read_text())
            for g in ("snake", "camel"):
                self.assertEqual([a[2] for a in ref[g]], row["eval"][g]["bytes"])
        self.assertEqual(len(list(ROOT.glob("spans*.json"))), 24)


if __name__ == "__main__":
    unittest.main()

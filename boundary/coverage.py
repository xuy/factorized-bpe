"""How often can a shared suffix be useful? Descriptive only. No model calls."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from bisect import bisect_left
from pathlib import Path
from tokenizers import Tokenizer
from spans import boundaries, ARMS, ROOT, TrendTokenizer


def main():
    path = Path("qwen.json")
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
    )
    toks = {a: TrendTokenizer.load(ROOT / "tokenizers", a) for a in ARMS}
    toks["qwen"] = TrendTokenizer("qwen", Tokenizer.from_file(str(path)))
    out = {}
    for g in ("snake", "camel"):
        data = {a: json.loads(Path(f"{a}_{g}.json").read_text()) for a in ARMS}
        results = {a: Counter() for a in toks}
        for j, row in enumerate(data[ARMS[0]]):
            raw = toks[ARMS[0]].decode(row).encode()
            for a, tok in toks.items():
                ids = (
                    data[a][j] if a != "qwen" else tok.backend.encode(raw.decode()).ids
                )
                cuts = boundaries(tok, ids, raw)
                positions = sorted(cuts)
                seen = defaultdict(set)
                last = defaultdict(set)
                c = results[a]
                c["tokens"] += len(ids)
                c["bytes"] += len(raw)
                for m in re.finditer(rb"[A-Za-z]{3,}", raw):
                    w = m.group()
                    pre = raw[m.start() - 1 : m.start()] if m.start() else b""
                    end = positions[bisect_left(positions, m.end())]
                    tail = ids[cuts[end] - 1]
                    tag = (
                        "first"
                        if not seen[w]
                        else "same"
                        if pre in seen[w]
                        else "changed"
                    )
                    c[tag] += 1
                    if tail in last[w]:
                        c[tag + "_shared"] += 1
                    seen[w].add(pre)
                    last[w].add(tail)
        out[g] = results
    Path("out/coverage.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

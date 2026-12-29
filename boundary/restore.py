"""Recover the exact fitted tokenizers and the original study's English evaluation."""

import gzip
import hashlib
import json
from pathlib import Path
import prepare_trend_data as p
from prepare import ARMS, ROOT, download
from scale_trend_tokenizers import TrendTokenizer


def main():
    base = Path(__file__).resolve().parent
    ref = json.loads((base / "results/manifest.json").read_text())
    (ROOT / "tokenizers").mkdir(parents=True, exist_ok=True)
    (ROOT / "val").mkdir(exist_ok=True)
    for a in ARMS:
        payload = gzip.decompress((base / "vocab" / f"{a}.json.gz").read_bytes())
        assert hashlib.sha256(payload).hexdigest() == ref["tokenizer_sha256"][a]
        dest = ROOT / "tokenizers" / f"{a}.json"
        if dest.exists():
            assert dest.read_bytes() == payload, f"Existing tokenizer differs: {dest}"
        else:
            dest.write_bytes(payload)
    missing = [a for a in ARMS if not (ROOT / "val" / f"{a}_english.json").exists()]
    if not missing:
        return
    path = download(
        "HuggingFaceFW/fineweb-edu",
        "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
        "sample/10BT/000_00000.parquet",
    )
    val = p.collect_val(p._iter_parquet_col([path], "text"), 1.6)
    for a in missing:
        tok = TrendTokenizer.load(ROOT / "tokenizers", a)
        rows = [
            dict(ids=tok.encode(w["text"]), utf8_bytes=w["utf8_bytes"]) for w in val
        ]
        assert [r["utf8_bytes"] for r in rows[:500]] == json.loads(
            (base / f"results/{a}-rich-1337.json").read_text()
        )["eval"]["english"]["bytes"]
        (ROOT / "val" / f"{a}_english.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()

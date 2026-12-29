"""Fresh cohort for adaptation, independently of the original 512-window measurement."""

from pathlib import Path
import json
import random
from collections import Counter
from tokenizers import Tokenizer
from prepare import sha, download, p, pq, normalize_text
from natural import get_pairs


def main(qfile):
    q = Tokenizer.from_file(qfile)
    path = download(
        "nick007x/github-code-2025",
        "b07bd780fa04ca93a91d6ba6f8d85496835bda6b",
        "above-2-stars/train_000.parquet",
    )
    used = Counter()
    seen = set()
    rng = random.Random(2089)
    pools = {k: [] for k in ("test", "train")}
    meta = json.loads((Path(__file__).parent / "results/manifest.json").read_text())
    blocked = {r[0] for g in ("snake", "camel") for r in meta[g]}
    for idx, batch in enumerate(
        pq.ParquetFile(path).iter_batches(
            4096, columns=["repo_id", "file_path", "content"]
        )
    ):
        for j, (rid, fp, ct) in enumerate(zip(*(x.to_pylist() for x in batch.columns))):
            if not rid or not fp or not ct:
                continue
            ext = Path(fp).suffix.lower()
            g = (
                "snake"
                if ext in p.SNAKE_EXTS
                else "camel"
                if ext in p.CAMEL_EXTS
                else None
            )
            if not g:
                continue
            rh = sha(str(rid).encode())
            split = "test" if int(rh[:8], 16) % 5 == 0 else "train"
            if rh in blocked or used[rh] >= (1 if split == "test" else 5):
                continue
            if not p.is_clean_human_code(ct):
                continue
            w = p.slice_utf8_windows(normalize_text(ct)[:1400], 1400)[0]
            if len(w.encode()) < 900 or sha(w.encode()) in seen:
                continue
            seen.add(sha(w.encode()))
            pairs = get_pairs(q, w, g, idx * 4096 + j)
            if not pairs:
                continue
            item = rng.choice(pairs)
            key = tuple(item["native"] + item["y"])
            if key in seen:
                continue
            seen.add(key)
            item["repo"] = rh
            pools[split].append(item)
            used[rh] += 1
        if len(pools["train"]) >= 5200 and len(pools["test"]) >= 650:
            break
    print({k: len(v) for k, v in pools.items()})
    for k, items in pools.items():
        rng.shuffle(items)
        n = 512 if k == "test" else 4096
        assert len(items) >= n
        dest = "test.json" if k == "test" else "adapt-input.json"
        Path(dest).write_text(json.dumps(items[:n]))


if __name__ == "__main__":
    import sys

    main(sys.argv[1])

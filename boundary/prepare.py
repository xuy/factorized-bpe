"""Run in scaling_exp with PYTHONPATH=. Existing trend tokenizers and English validation required."""

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
import json
import hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pyarrow.parquet as pq
import prepare_trend_data as p
from tokenizer_suite import normalize_text
from scale_trend_tokenizers import TrendTokenizer

ROOT = Path("data/trend_full")
ARMS = ("std_gpt4", "std_o200k", "std_clean", "fac_w_only")


def sha(x):
    return hashlib.sha256(x).hexdigest()


def download(repo, rev, file):
    print("fetch", file, flush=True)
    return p.hf_hub_download(repo, file, revision=rev, repo_type="dataset")


def data():
    eng = download(
        "HuggingFaceFW/fineweb-edu",
        "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9",
        "sample/10BT/004_00000.parquet",
    )
    docs = {"english": [], "snake": [], "camel": []}
    val = {"snake": [], "camel": []}
    totals = Counter()
    seen = set()

    def add(group, s):
        docs[group].append(s)
        totals[group] += len(s.encode())

    for s in p._iter_parquet_col([eng], "text"):
        if sha(s.encode()) in seen:
            continue
        seen.add(sha(s.encode()))
        add("english", s)
        if totals["english"] >= 316000000:
            break
    assert totals["english"] >= 316000000
    repos = Counter()
    for i in range(2, 12):
        path = download(
            "nick007x/github-code-2025",
            "b07bd780fa04ca93a91d6ba6f8d85496835bda6b",
            f"above-2-stars/train_{i:03}.parquet",
        )
        for batch in pq.ParquetFile(path).iter_batches(
            4096, columns=["repo_id", "file_path", "content"]
        ):
            for rid, fp, ct in zip(*(x.to_pylist() for x in batch.columns)):
                if not rid or not fp or not ct or repos[rid] >= 3:
                    continue
                ext = Path(fp).suffix.lower()
                g = (
                    "snake"
                    if ext in p.SNAKE_EXTS
                    else "camel"
                    if ext in p.CAMEL_EXTS
                    else None
                )
                if not g or not p.is_clean_human_code(ct):
                    continue
                s = normalize_text(ct)
                key = sha(s.encode())
                if key in seen:
                    continue
                seen.add(key)
                rh = sha(str(rid).encode())
                if int(rh[:8], 16) % 5 == 0:
                    if len(val[g]) >= 600 or repos[rid] or len(s.encode()) < 900:
                        continue
                    w = p.slice_utf8_windows(s, 1400)[0]
                    val[g].append((rh, ext, w))
                    repos[rid] += 1
                elif totals[g] < 40000000:
                    add(g, s)
                    repos[rid] += 1
            if min(totals.values()) >= 40000000 and min(map(len, val.values())) >= 600:
                return docs, val
        print(totals, list(map(len, val.values())), flush=True)
    raise RuntimeError("Insufficient data")


def main():
    out = Path("out")
    out.mkdir(exist_ok=True)
    docs, val = data()
    toks = {a: TrendTokenizer.load(ROOT / "tokenizers", a) for a in ARMS}
    meta = {
        "tokenizer_sha256": {
            a: sha((ROOT / "tokenizers" / f"{a}.json").read_bytes()) for a in ARMS
        }
    }
    for g, items in val.items():
        sizes = []
        rows = {a: [] for a in ARMS}
        for rh, ext, w in items:
            enc = {a: t.encode(w) for a, t in toks.items()}
            if max(map(len, enc.values())) > 1024:
                continue
            for a, ids in enc.items():
                assert toks[a].decode(ids) == w
                rows[a].append(ids)
            sizes.append([rh, ext, len(w.encode()), sha(w.encode())])
        meta[g] = sizes
        for a, v in rows.items():
            Path(f"{a}_{g}.json").write_text(json.dumps(v))
    print("validation ready", flush=True)
    with ProcessPoolExecutor(
        20, initializer=p._init_pack_worker, initargs=(str(ROOT / "tokenizers"), ARMS)
    ) as pool:
        for group, li in docs.items():
            # Pack once per source. Both mixtures use nested prefixes.
            targets = {
                "scarce": 316 if group == "english" else 2,
                "rich": 240 if group == "english" else 40,
            }
            sizes = [len(s.encode()) for s in li]
            ends = {
                k: int(p.np.searchsorted(p.np.cumsum(sizes), v * 10**6)) + 1
                for k, v in targets.items()
            }
            bounds = sorted(set([0, *range(0, len(li), 32), *ends.values()]))
            jobs = [li[left:r] for left, r in zip(bounds, bounds[1:])]
            files = {a: open(f"{a}_{group}.bin", "wb") for a in ARMS}
            for j, (data_by_arm, _) in enumerate(pool.map(p._pack_batch_worker, jobs)):
                for a, buf in data_by_arm.items():
                    files[a].write(buf)
                for k, n in ends.items():
                    if bounds[j + 1] == n:
                        meta.setdefault(k, {})[group] = dict(
                            bytes=sum(sizes[:n]),
                            docs=n,
                            sha256=sha("\0".join(li[:n]).encode()),
                            tokens={a: f.tell() // 2 for a, f in files.items()},
                        )
            for f in files.values():
                f.close()
            print("packed", group, flush=True)
    (out / "manifest.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    main()

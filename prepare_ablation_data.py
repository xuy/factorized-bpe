"""
Fast Parquet-Backed Multi-Language Dataset Builder for the 4-Arm Component Ablation.

Downloads raw Parquet files directly via huggingface_hub (10-50x faster than sequential streaming!),
interleaves:
  - 70% English prose  : HuggingFaceFW/fineweb-edu (sample/10BT/000_00000.parquet)
  - 25% Multi-lang code: nick007x/github-code-2025 (filtered cleanly to .py, .js, .ts, .tsx,
                         .c, .cpp, .h, .hpp, .rs, .go, .java, .sql — balanced across languages!)
  -  5% Multilingual   : wikimedia/wikipedia (8 scripts: ar, de, es, fr, hi, ja, ru, zh)

Trains all 4 ablation arms (std_gpt4, std_clean, fac_nocap, fac_full) at identical V = 65,536
on the EXACT same 80 MB reference slice, asserts 100% UTF-8 lossless roundtrip on every single
2,048-byte validation window, and packs uint16 binary shards using parallel CPU workers.

Usage:
  python prepare_ablation_data.py --preset smoke --out-dir data/ablation_smoke
  python prepare_ablation_data.py --preset full  --out-dir data/ablation_full
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
import time
from pathlib import Path
from typing import Iterator

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from ablation_tokenizers import (
    ABLATION_ARMS,
    AblationTokenizer,
    train_ablation_arm,
    transform_all_three_fast,
)
from tokenizer_suite import normalize_text

PRESETS = {
    "smoke": {
        "train_mb": 12.0,
        "tok_train_mb": 6.0,
        "val_eng_mb": 0.3,
        "val_code_mb": 0.3,
        "val_multi_mb": 0.1,
        "vocab_size": 4096,
    },
    "full": {
        "train_mb": 2150.0,  # >2.0 GB target_bytes + safety margin
        "tok_train_mb": 80.0,
        "val_eng_mb": 1.6,
        "val_code_mb": 1.0,
        "val_multi_mb": 0.4,
        "vocab_size": 65536,
    },
}

CODE_EXT_GROUPS = {
    ".py": "python",
    ".js": "js_ts",
    ".jsx": "js_ts",
    ".ts": "js_ts",
    ".tsx": "js_ts",
    ".c": "c_cpp",
    ".h": "c_cpp",
    ".cpp": "c_cpp",
    ".cc": "c_cpp",
    ".hpp": "c_cpp",
    ".rs": "rust",
    ".go": "go",
    ".java": "java",
    ".sql": "sql",
}

WIKI_LANGS = ("fr", "de", "es", "ru", "ja", "zh", "ar", "hi")


def _resolve_wiki_shards() -> list[str]:
    files = HfApi().list_repo_files("wikimedia/wikipedia", repo_type="dataset")
    out = []
    for lang in WIKI_LANGS:
        prefix = f"20231101.{lang}/train-00000-of-"
        matches = [f for f in files if f.startswith(prefix) and f.endswith(".parquet")]
        if matches:
            out.append(sorted(matches)[0])
    return out


def _iter_parquet_col(paths: list[str], col: str, min_len: int = 120, max_len: int = 80_000) -> Iterator[str]:
    for p in paths:
        pf = pq.ParquetFile(p)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=[col])
            for val in tbl.column(col).to_pylist():
                if isinstance(val, str) and min_len <= len(val) <= max_len:
                    yield normalize_text(val)


def _iter_multilang_code(paths: list[str], lang_counts: dict[str, int]) -> Iterator[str]:
    """Yield diverse multi-language code, capping at 3 files per repo_id and balancing languages."""
    repo_seen: dict[str, int] = {}
    buffers: dict[str, list[str]] = {}
    groups = ("python", "js_ts", "c_cpp", "rust", "go", "java", "sql")

    for p in paths:
        pf = pq.ParquetFile(p)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["repo_id", "file_path", "content"])
            rids = tbl.column("repo_id").to_pylist()
            fps = tbl.column("file_path").to_pylist()
            cts = tbl.column("content").to_pylist()
            for rid, fp, ct in zip(rids, fps, cts):
                if not isinstance(fp, str) or not isinstance(ct, str):
                    continue
                if not (150 <= len(ct) <= 45_000):
                    continue
                dot = fp.rfind(".")
                if dot == -1:
                    continue
                grp = CODE_EXT_GROUPS.get(fp[dot:].lower())
                if grp is None:
                    continue
                if repo_seen.get(rid, 0) >= 3:
                    continue
                repo_seen[rid] = repo_seen.get(rid, 0) + 1
                buffers.setdefault(grp, []).append(normalize_text(ct))
                # Round-robin drain across available language groups so every prefix & val is balanced!
                if sum(len(v) for v in buffers.values()) >= 400:
                    while any(buffers.get(g) for g in groups):
                        progressed = False
                        for g in groups:
                            if buffers.get(g):
                                lang_counts[g] = lang_counts.get(g, 0) + 1
                                yield buffers[g].pop(0)
                                progressed = True
                        if not progressed:
                            break
    # Drain remaining
    while any(buffers.get(g) for g in groups):
        for g in groups:
            if buffers.get(g):
                lang_counts[g] = lang_counts.get(g, 0) + 1
                yield buffers[g].pop(0)


def _iter_multilingual_wiki(paths: list[str]) -> Iterator[str]:
    iters = [_iter_parquet_col([p], "text") for p in paths]
    alive = list(range(len(iters)))
    while alive:
        nxt = []
        for idx in alive:
            try:
                yield next(iters[idx])
                nxt.append(idx)
            except StopIteration:
                pass
        alive = nxt


def slice_utf8_windows(text: str, target_bytes: int = 2048, min_bytes: int = 512) -> list[str]:
    windows: list[str] = []
    buf: list[str] = []
    cur_b = 0
    for ch in text:
        cb = len(ch.encode("utf-8"))
        if cur_b + cb > target_bytes and cur_b > 0:
            windows.append("".join(buf))
            buf = [ch]
            cur_b = cb
        else:
            buf.append(ch)
            cur_b += cb
    if cur_b >= min_bytes or (not windows and cur_b > 0):
        windows.append("".join(buf))
    return windows


def collect_val(stream: Iterator[str], target_mb: float) -> list[dict]:
    target_b = int(target_mb * 1024 * 1024)
    out: list[dict] = []
    tot = 0
    for doc in stream:
        for w in slice_utf8_windows(doc, target_bytes=2048):
            wb = len(w.encode("utf-8"))
            out.append({"text": w, "utf8_bytes": wb})
            tot += wb
            if tot >= target_b:
                return out
    return out


def interleaved_stream(eng_it, code_it, multi_it, target_bytes: int):
    by_dom = {"english": 0, "code": 0, "multilingual": 0}
    tot = 0
    targets = {"english": 0.70, "code": 0.25, "multilingual": 0.05}
    iters = {"english": eng_it, "code": code_it, "multilingual": multi_it}
    while tot < target_bytes and iters:
        denom = max(tot, 1)
        dom = max(targets.keys(), key=lambda d: targets[d] - (by_dom[d] / denom))
        try:
            txt = next(iters[dom])
        except StopIteration:
            del iters[dom]
            del targets[dom]
            continue
        nb = len(txt.encode("utf-8"))
        by_dom[dom] += nb
        tot += nb
        yield dom, txt, nb


_WORKER_ARMS: dict[str, AblationTokenizer] = {}


def _init_pack_worker(tok_dir_str: str) -> None:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    tok_dir = Path(tok_dir_str)
    for name in ABLATION_ARMS:
        _WORKER_ARMS[name] = AblationTokenizer.load(tok_dir, name)


def _pack_batch_worker(docs: list[str]) -> tuple[dict[str, bytes], dict[str, int]]:
    c1: list[str] = []
    c2: list[str] = []
    c3: list[str] = []
    for d in docs:
        s1, s2, s3 = transform_all_three_fast(d)
        c1.append(s1)
        c2.append(s2)
        c3.append(s3)

    pre_map = {
        "std_gpt4": None,
        "std_clean": c1,
        "fac_nocap": c2,
        "fac_full": c3,
    }
    out_bytes: dict[str, bytes] = {}
    out_counts: dict[str, int] = {}
    for name in ABLATION_ARMS:
        arm = _WORKER_ARMS[name]
        eot = arm.eot_id
        enc_list = arm.encode_batch(docs, already_normalized=True, pre_transformed=pre_map[name])
        flat: list[int] = []
        for ids in enc_list:
            flat.extend(ids)
            flat.append(eot)
        arr = np.asarray(flat, dtype=np.uint16)
        out_bytes[name] = arr.tobytes()
        out_counts[name] = int(arr.size)
    return out_bytes, out_counts


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=list(PRESETS.keys()), default="smoke")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--reuse-tokenizers", action="store_true", help="Reuse existing tokenizers/ and val/ in out-dir")
    p.add_argument("--workers", type=int, default=min(os.cpu_count() or 4, 12))
    args = p.parse_args()

    t0 = time.time()
    cfg = PRESETS[args.preset]
    out_dir = Path(args.out_dir)
    tok_dir = out_dir / "tokenizers"
    val_dir = out_dir / "val"
    tr_dir = out_dir / "train"
    for d in (out_dir, tok_dir, val_dir, tr_dir):
        d.mkdir(parents=True, exist_ok=True)

    print(f"=== Fast Parquet Multi-Lang Ablation Prep ({args.preset}) ===")
    print("[0/4] Loading Parquet shards via huggingface_hub...")
    t_dl = time.time()
    eng_shards = ["sample/10BT/000_00000.parquet"]
    code_shards = ["above-2-stars/train_000.parquet"]
    wiki_shards = _resolve_wiki_shards()

    eng_paths = [hf_hub_download("HuggingFaceFW/fineweb-edu", f, repo_type="dataset") for f in eng_shards]
    code_paths = [hf_hub_download("nick007x/github-code-2025", f, repo_type="dataset") for f in code_shards]
    wiki_paths = [hf_hub_download("wikimedia/wikipedia", f, repo_type="dataset") for f in wiki_shards]
    print(f"  All Parquet files ready in {time.time() - t_dl:.1f}s")

    code_lang_counts: dict[str, int] = {}
    eng_it = _iter_parquet_col(eng_paths, "text")
    code_it = _iter_multilang_code(code_paths, code_lang_counts)
    multi_it = _iter_multilingual_wiki(wiki_paths)

    print("\n[1/4] Collecting strictly disjoint 2,048-byte validation windows...")
    val_sets = {
        "english": collect_val(eng_it, cfg["val_eng_mb"]),
        "code": collect_val(code_it, cfg["val_code_mb"]),
        "multilingual": collect_val(multi_it, cfg["val_multi_mb"]),
    }
    for dom, items in val_sets.items():
        tot_b = sum(x["utf8_bytes"] for x in items)
        if not args.reuse_tokenizers:
            with (val_dir / f"raw_{dom}.jsonl").open("w", encoding="utf-8") as f:
                for x in items:
                    f.write(json.dumps(x, ensure_ascii=False) + "\n")
        print(f"  val/{dom:12s}: {len(items):4d} windows, {tot_b / 1e6:.3f} MB")
    print(f"  val code lang mix: {dict(sorted(code_lang_counts.items(), key=lambda x: -x[1]))}")

    arms: dict[str, AblationTokenizer] = {}
    tok_docs: list[tuple[str, str, int]] = []
    if args.reuse_tokenizers and all((tok_dir / f"{n}.json").exists() for n in ABLATION_ARMS):
        print("\n[2-3/4] Reusing existing trained tokenizers & reading val fertility...")
        for name in ABLATION_ARMS:
            arms[name] = AblationTokenizer.load(tok_dir, name)
            print(f"  Loaded [{name:10s}] V={arms[name].vocab_size:,} eot={arms[name].eot_id}")
        fertility: dict[str, dict] = {name: {} for name in ABLATION_ARMS}
        for name in ABLATION_ARMS:
            for dom in ("english", "code", "multilingual"):
                payload = json.loads((val_dir / f"{name}_{dom}.json").read_text())
                tot_tok = sum(len(x["ids"]) for x in payload)
                tot_b = sum(x["utf8_bytes"] for x in payload)
                fertility[name][dom] = {
                    "tokens": tot_tok,
                    "bytes": tot_b,
                    "tokens_per_byte": tot_tok / tot_b,
                    "bytes_per_token": tot_b / tot_tok,
                }
    else:
        print(f"\n[2/4] Collecting {cfg['tok_train_mb']:.1f} MB reference slice for 4-arm tokenizer training...")
        tok_docs = list(interleaved_stream(eng_it, code_it, multi_it, int(cfg["tok_train_mb"] * 1024 * 1024)))
        tok_texts = [d[1] for d in tok_docs]
        print(f"  Collected {len(tok_docs):,} docs ({sum(d[2] for d in tok_docs)/1e6:.1f} MB)")

        print(f"\n[3/4] Training 4-arm incremental ladder at IDENTICAL V = {cfg['vocab_size']:,}...")
        for name in ABLATION_ARMS:
            t_a = time.time()
            arm = train_ablation_arm(name, tok_texts, vocab_size=cfg["vocab_size"])
            arm.save(tok_dir)
            arms[name] = arm
            print(f"  Trained [{name:10s}] V={arm.vocab_size:,} ({time.time() - t_a:.1f}s)")

        print("\n  Verifying 100% lossless roundtrip & measuring fertility on held-out validation:")
        fertility = {name: {} for name in ABLATION_ARMS}
        for name in ABLATION_ARMS:
            arm = arms[name]
            for dom, items in val_sets.items():
                texts = [x["text"] for x in items]
                enc = arm.encode_batch(texts, already_normalized=True)
                for idx, (orig, ids) in enumerate(zip(texts, enc)):
                    assert arm.decode(ids) == orig, f"Lossless mismatch {name} {dom}[{idx}]"
                tot_tok = sum(len(ids) for ids in enc)
                tot_b = sum(x["utf8_bytes"] for x in items)
                fertility[name][dom] = {
                    "tokens": tot_tok,
                    "bytes": tot_b,
                    "tokens_per_byte": tot_tok / tot_b,
                    "bytes_per_token": tot_b / tot_tok,
                }
                payload = [{"utf8_bytes": x["utf8_bytes"], "ids": ids} for x, ids in zip(items, enc)]
                (val_dir / f"{name}_{dom}.json").write_text(json.dumps(payload))

    hdr = f"  {'Arm':10s} | {'Vocab':>6s} | {'Eng tok/B':>9s} | {'Code tok/B':>10s} | {'Multi tok/B':>11s} | {'Rel Code':>8s}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    base_code = fertility["std_gpt4"]["code"]["tokens_per_byte"]
    for name in ABLATION_ARMS:
        e = fertility[name]["english"]["tokens_per_byte"]
        c = fertility[name]["code"]["tokens_per_byte"]
        m = fertility[name]["multilingual"]["tokens_per_byte"]
        print(f"  {name:10s} | {arms[name].vocab_size:6d} | {e:9.4f} | {c:10.4f} | {m:11.4f} | {c/base_code:7.2f}x")

    print(f"\n[4/4] Packing {cfg['train_mb']:.1f} MB training corpus for all 4 arms ({args.workers} parallel workers)...")
    target_bytes = int(cfg["train_mb"] * 1024 * 1024)
    files = {name: (tr_dir / f"{name}.bin").open("wb") for name in ABLATION_ARMS}
    tok_counts = {name: 0 for name in ABLATION_ARMS}
    dom_bytes = {"english": 0, "code": 0, "multilingual": 0}
    cum_bytes = 0
    doc_count = 0

    CHUNK_DOCS = 256
    MAX_INFLIGHT = args.workers * 2

    def _doc_source():
        nonlocal cum_bytes, doc_count
        for dom, txt, nb in tok_docs:
            if cum_bytes >= target_bytes:
                return
            cum_bytes += nb
            dom_bytes[dom] += nb
            doc_count += 1
            yield txt
        rem = max(0, target_bytes - cum_bytes)
        if rem > 0:
            for dom, txt, nb in interleaved_stream(eng_it, code_it, multi_it, rem):
                cum_bytes += nb
                dom_bytes[dom] += nb
                doc_count += 1
                yield txt

    t_pack = time.time()
    last_log_mb = 0.0
    from collections import deque

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_pack_worker,
        initargs=(str(tok_dir),),
    ) as pool:
        inflight = deque()
        buf: list[str] = []

        def _drain_one():
            nonlocal last_log_mb
            fut, snap_bytes, snap_docs = inflight.popleft()
            out_bytes, out_counts = fut.result()
            for name in ABLATION_ARMS:
                files[name].write(out_bytes[name])
                tok_counts[name] += out_counts[name]
            cur_mb = snap_bytes / 1e6
            if cur_mb - last_log_mb >= 200.0:
                dt = max(time.time() - t_pack, 1e-3)
                print(f"  Packed {cur_mb:7.1f} / {cfg['train_mb']:.1f} MB ({snap_docs:,} docs, {cur_mb/dt:.1f} MB/s)")
                last_log_mb = cur_mb

        for txt in _doc_source():
            buf.append(txt)
            if len(buf) >= CHUNK_DOCS:
                inflight.append((pool.submit(_pack_batch_worker, buf), cum_bytes, doc_count))
                buf = []
                if len(inflight) >= MAX_INFLIGHT:
                    _drain_one()
        if buf:
            inflight.append((pool.submit(_pack_batch_worker, buf), cum_bytes, doc_count))
        while inflight:
            _drain_one()

    for f in files.values():
        f.close()

    meta = {
        "preset": args.preset,
        "train_docs": doc_count,
        "train_utf8_bytes": cum_bytes,
        "train_domain_bytes": dom_bytes,
        "code_lang_doc_counts": dict(sorted(code_lang_counts.items(), key=lambda x: -x[1])),
        "val_fertility": fertility,
        "train_arms": {
            name: {
                "vocab_size": arms[name].vocab_size,
                "eot_id": arms[name].eot_id,
                "train_tokens": tok_counts[name],
                "train_bytes": cum_bytes,
                "bytes_per_token": cum_bytes / max(tok_counts[name], 1),
                "tokens_per_byte": tok_counts[name] / max(cum_bytes, 1),
            }
            for name in ABLATION_ARMS
        },
    }
    (out_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\n=== Ablation Data Ready in {time.time() - t0:.1f}s ===")
    print(f"Code language mix (docs): {meta['code_lang_doc_counts']}")
    for name in ABLATION_ARMS:
        info = meta["train_arms"][name]
        print(f"  {name:10s}: {info['train_tokens']:>11,} tok ({info['bytes_per_token']:.4f} B/tok)")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)

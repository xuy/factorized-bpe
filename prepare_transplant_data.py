"""
Local ($0 GPU) Data Packer for the Qwen2.5-1.5B Shell Transplant Experiment.

Reuses the already-trained full-scale 65k/16k tokenizers from `data/pilot/tokenizers/`
(std_65k, fac_65k, fac_pruned_16k) and builds a compact, strictly disjoint dataset:
  - Validation: 1.0 MB English + 0.5 MB Code + 0.25 MB Multilingual (2,048-byte windows)
    saved as raw UTF-8 + pre-encoded for std_65k, fac_65k, fac_pruned_16k (and scored
    live with Qwen2.5-1.5B's native tokenizer on the exact same raw windows!).
  - Training: 260 MB mixed corpus (70% FineWeb-Edu, 25% CodeParrot-Clean, 5% Wikipedia)
    packed into uint16 shards (~58M–87M tokens/arm) using parallel CPU factorization.

Usage:
  python prepare_transplant_data.py --out-dir data/transplant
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
from datasets import load_dataset

from tokenizer_suite import (
    ArmTokenizer,
    factorize_text_joined,
    normalize_text,
)

TRANSPLANT_ARMS = ("std_65k", "fac_65k", "fac_pruned_16k")
MULTILINGUAL_LANGS = ("fr", "de", "es", "ru", "ja", "zh", "ar", "hi")


def _stream_english() -> Iterator[str]:
    ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    for row in ds:
        txt = row.get("text", "")
        if txt and len(txt) >= 120:
            yield normalize_text(txt)


def _stream_code() -> Iterator[str]:
    ds = load_dataset("codeparrot/codeparrot-clean", split="train", streaming=True)
    try:
        for row in ds:
            txt = row.get("content", "")
            if txt and 120 <= len(txt) <= 80_000:
                yield normalize_text(txt)
    except Exception as e:
        print(f"  [code stream warning: {type(e).__name__}: {e}; stopping code stream gracefully]")


def _stream_multilingual() -> Iterator[str]:
    iters = [
        iter(load_dataset("wikimedia/wikipedia", f"20231101.{lang}", split="train", streaming=True))
        for lang in MULTILINGUAL_LANGS
    ]
    alive = list(range(len(iters)))
    while alive:
        next_alive = []
        for idx in alive:
            try:
                row = next(iters[idx])
                txt = row.get("text", "")
                if txt and len(txt) >= 120:
                    yield normalize_text(txt)
                next_alive.append(idx)
            except StopIteration:
                pass
        alive = next_alive


def slice_utf8_windows(text: str, target_bytes: int = 2048, min_bytes: int = 512) -> list[str]:
    windows: list[str] = []
    buf: list[str] = []
    cur_bytes = 0
    for ch in text:
        cb = len(ch.encode("utf-8"))
        if cur_bytes + cb > target_bytes and cur_bytes > 0:
            windows.append("".join(buf))
            buf = [ch]
            cur_bytes = cb
        else:
            buf.append(ch)
            cur_bytes += cb
    if cur_bytes >= min_bytes or (not windows and cur_bytes > 0):
        windows.append("".join(buf))
    return windows


def collect_val_windows(stream: Iterator[str], target_mb: float, window_bytes: int = 2048) -> list[dict]:
    target_bytes = int(target_mb * 1024 * 1024)
    out: list[dict] = []
    total_b = 0
    for doc in stream:
        for w in slice_utf8_windows(doc, target_bytes=window_bytes):
            wb = len(w.encode("utf-8"))
            out.append({"text": w, "utf8_bytes": wb})
            total_b += wb
            if total_b >= target_bytes:
                return out
    return out


def interleaved_stream(
    eng_iter: Iterator[str],
    code_iter: Iterator[str],
    multi_iter: Iterator[str],
    target_bytes: int,
) -> Iterator[tuple[str, str, int]]:
    by_dom = {"english": 0, "code": 0, "multilingual": 0}
    total = 0
    targets = {"english": 0.70, "code": 0.25, "multilingual": 0.05}
    iters = {"english": eng_iter, "code": code_iter, "multilingual": multi_iter}
    while total < target_bytes and iters:
        denom = max(total, 1)
        dom = max(targets.keys(), key=lambda d: targets[d] - (by_dom[d] / denom))
        try:
            txt = next(iters[dom])
        except StopIteration:
            del iters[dom]
            del targets[dom]
            continue
        nb = len(txt.encode("utf-8"))
        by_dom[dom] += nb
        total += nb
        yield dom, txt, nb


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tok-dir", type=str, default="data/pilot/tokenizers")
    p.add_argument("--out-dir", type=str, default="data/transplant")
    p.add_argument("--train-mb", type=float, default=260.0)
    p.add_argument("--val-eng-mb", type=float, default=0.8)
    p.add_argument("--val-code-mb", type=float, default=0.4)
    p.add_argument("--val-multi-mb", type=float, default=0.2)
    args = p.parse_args()

    t0 = time.time()
    tok_src = Path(args.tok_dir)
    out_dir = Path(args.out_dir)
    val_dir = out_dir / "val"
    tr_dir = out_dir / "train"
    tok_dst = out_dir / "tokenizers"
    for d in (out_dir, val_dir, tr_dir, tok_dst):
        d.mkdir(parents=True, exist_ok=True)

    # Load and copy the 3 target tokenizers into out_dir/tokenizers so bundle is self-contained
    arms: dict[str, ArmTokenizer] = {}
    for name in TRANSPLANT_ARMS:
        arm = ArmTokenizer.load(tok_src, name)
        arm.save(tok_dst)
        arms[name] = arm
        print(f"Loaded tokenizer [{name:15s}] V={arm.vocab_size:,}")

    eng_iter = _stream_english()
    code_iter = _stream_code()
    multi_iter = _stream_multilingual()

    print("\n[1/2] Collecting strictly disjoint 2,048-byte validation windows...")
    val_sets = {
        "english": collect_val_windows(eng_iter, args.val_eng_mb, window_bytes=2048),
        "code": collect_val_windows(code_iter, args.val_code_mb, window_bytes=2048),
        "multilingual": collect_val_windows(multi_iter, args.val_multi_mb, window_bytes=2048),
    }
    for dom, items in val_sets.items():
        tot_b = sum(x["utf8_bytes"] for x in items)
        with (val_dir / f"raw_{dom}.jsonl").open("w", encoding="utf-8") as f:
            for x in items:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        print(f"  val/{dom:12s}: {len(items):4d} windows, {tot_b / 1e6:.3f} MB")

    # Encode & verify 100% lossless on every validation window
    val_fertility: dict[str, dict] = {name: {} for name in TRANSPLANT_ARMS}
    for name in TRANSPLANT_ARMS:
        arm = arms[name]
        for dom, items in val_sets.items():
            texts = [x["text"] for x in items]
            enc = arm.encode_batch(texts, already_normalized=True)
            for idx, (orig, ids) in enumerate(zip(texts, enc)):
                assert arm.decode(ids) == orig, f"Lossless mismatch {name} {dom}[{idx}]"
            tot_tok = sum(len(ids) for ids in enc)
            tot_b = sum(x["utf8_bytes"] for x in items)
            val_fertility[name][dom] = {
                "tokens": tot_tok,
                "bytes": tot_b,
                "tokens_per_byte": tot_tok / tot_b,
                "bytes_per_token": tot_b / tot_tok,
            }
            payload = [{"utf8_bytes": x["utf8_bytes"], "ids": ids} for x, ids in zip(items, enc)]
            (val_dir / f"{name}_{dom}.json").write_text(json.dumps(payload))

    print(f"\n[2/2] Packing {args.train_mb:.1f} MB mixed training corpus locally (parallel CPU)...")
    target_bytes = int(args.train_mb * 1024 * 1024)
    files = {name: (tr_dir / f"{name}.bin").open("wb") for name in TRANSPLANT_ARMS}
    tok_counts = {name: 0 for name in TRANSPLANT_ARMS}
    dom_bytes = {"english": 0, "code": 0, "multilingual": 0}
    cum_bytes = 0
    doc_count = 0
    batch_texts: list[str] = []
    BATCH_DOCS = 512

    n_workers = min(os.cpu_count() or 4, 12)
    pool = ProcessPoolExecutor(max_workers=n_workers)

    def flush() -> None:
        nonlocal batch_texts
        if not batch_texts:
            return
        pre_fac = list(pool.map(factorize_text_joined, batch_texts, chunksize=32))
        for name in TRANSPLANT_ARMS:
            arm = arms[name]
            eot = arm.eot_id
            enc_list = arm.encode_batch(
                batch_texts,
                already_normalized=True,
                pre_factorized=pre_fac if arm.kind == "factorized" else None,
            )
            flat: list[int] = []
            for ids in enc_list:
                flat.extend(ids)
                flat.append(eot)
            files[name].write(np.asarray(flat, dtype=np.uint16).tobytes())
            tok_counts[name] += len(flat)
        batch_texts = []

    t_pack = time.time()
    last_log = 0.0
    for dom, txt, nb in interleaved_stream(eng_iter, code_iter, multi_iter, target_bytes):
        batch_texts.append(txt)
        cum_bytes += nb
        dom_bytes[dom] += nb
        doc_count += 1
        if len(batch_texts) >= BATCH_DOCS:
            flush()
            cur_mb = cum_bytes / 1e6
            if cur_mb - last_log >= 40.0:
                dt = max(time.time() - t_pack, 1e-3)
                print(f"  Packed {cur_mb:6.1f} / {args.train_mb:.1f} MB ({doc_count:,} docs, {cur_mb / dt:.1f} MB/s)")
                last_log = cur_mb
    flush()
    pool.shutdown(wait=True)
    for f in files.values():
        f.close()

    meta = {
        "train_docs": doc_count,
        "train_utf8_bytes": cum_bytes,
        "train_domain_bytes": dom_bytes,
        "val_fertility": val_fertility,
        "train_arms": {
            name: {
                "vocab_size": arms[name].vocab_size,
                "eot_id": arms[name].eot_id,
                "train_tokens": tok_counts[name],
                "train_bytes": cum_bytes,
                "bytes_per_token": cum_bytes / max(tok_counts[name], 1),
                "tokens_per_byte": tok_counts[name] / max(cum_bytes, 1),
            }
            for name in TRANSPLANT_ARMS
        },
    }
    (out_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\n=== Local Transplant Data Ready in {time.time() - t0:.1f}s ===")
    for name in TRANSPLANT_ARMS:
        info = meta["train_arms"][name]
        print(f"  {name:15s}: {info['train_tokens']:>11,} tok ({info['bytes_per_token']:.3f} B/tok)")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)

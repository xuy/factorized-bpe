"""
Data Preparation & 4-Arm Corpus-Matched Tokenizer Builder.

Streams ungated public HuggingFace datasets (70% English FineWeb-Edu, 25% Python
CodeParrot-Clean, 5% Multilingual Wikipedia), trains all 4 tokenizer arms on the
EXACT same reference slice, verifies 100% UTF-8 lossless roundtrip on every
validation chunk, and packs uint16 binary training shards with exact document-aligned
byte/token index tables (so multi-epoch data-wall runs see the exact same documents
across all 4 arms).

Usage:
  python prepare_data.py --preset smoke --out-dir data/smoke
  python prepare_data.py --preset pilot --out-dir data/pilot
  python prepare_data.py --preset scale --out-dir data/scale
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
    ARM_NAMES,
    EOT_ID,
    ArmTokenizer,
    factorize_text_joined,
    normalize_text,
    prune_factorized_bpe,
    summarize_vocab_breakdown,
    train_factorized_bpe,
    train_standard_bpe,
)

PRESETS = {
    "smoke": {
        "train_mb": 12.0,
        "tok_train_mb": 6.0,
        "val_eng_mb": 0.4,
        "val_code_mb": 0.2,
        "val_multi_mb": 0.1,
        "vocab_large": 4096,
        "vocab_small": 1536,
    },
    "pilot": {
        "train_mb": 4200.0,   # ~1.0B std_65k tokens (~1.35B fac_pruned_16k tokens)
        "tok_train_mb": 80.0,
        "val_eng_mb": 2.5,
        "val_code_mb": 1.0,
        "val_multi_mb": 0.5,
        "vocab_large": 65536,
        "vocab_small": 16384,
    },
    "scale": {
        "train_mb": 24000.0,  # ~6.0B std_65k tokens (supports 150M & 350M Chinchilla runs)
        "tok_train_mb": 120.0,
        "val_eng_mb": 4.0,
        "val_code_mb": 1.5,
        "val_multi_mb": 0.8,
        "vocab_large": 65536,
        "vocab_small": 16384,
    },
}

MULTILINGUAL_LANGS = ("fr", "de", "es", "ru", "ja", "zh", "ar", "hi")


def _stream_english() -> Iterator[str]:
    ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    for row in ds:
        txt = row.get("text", "")
        if txt and len(txt) >= 120:
            yield normalize_text(txt)


def _stream_code() -> Iterator[str]:
    ds = load_dataset("codeparrot/codeparrot-clean", split="train", streaming=True)
    for row in ds:
        txt = row.get("content", "")
        if txt and 120 <= len(txt) <= 100_000:
            yield normalize_text(txt)


def _stream_multilingual() -> Iterator[str]:
    # Round-robin across 8 diverse scripts/languages so every prefix is balanced.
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


def slice_utf8_windows(text: str, target_bytes: int = 4096, min_bytes: int = 512) -> list[str]:
    """
    Slice a normalized document into non-overlapping UTF-8 windows of ~target_bytes
    strictly on Unicode character boundaries. Every arm sees the exact same byte windows.
    """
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


def collect_val_windows(
    stream: Iterator[str],
    target_mb: float,
    window_bytes: int = 4096,
) -> list[dict]:
    """Pull validation documents FIRST from stream (strictly disjoint from training)."""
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


def interleaved_train_stream(
    eng_iter: Iterator[str],
    code_iter: Iterator[str],
    multi_iter: Iterator[str],
    target_bytes: int,
    eng_ratio: float = 0.70,
    code_ratio: float = 0.25,
) -> Iterator[tuple[str, str, int]]:
    """
    Yield (domain, text, utf8_bytes) keeping exact cumulative byte proportions:
      70% English, 25% Code, 5% Multilingual across every prefix of the file.
    """
    by_dom = {"english": 0, "code": 0, "multilingual": 0}
    total = 0
    multi_ratio = 1.0 - eng_ratio - code_ratio
    targets = {"english": eng_ratio, "code": code_ratio, "multilingual": multi_ratio}
    iters = {"english": eng_iter, "code": code_iter, "multilingual": multi_iter}

    while total < target_bytes:
        # Pick domain furthest below its target cumulative byte fraction
        denom = max(total, 1)
        dom = max(targets.keys(), key=lambda d: targets[d] - (by_dom[d] / denom))
        try:
            txt = next(iters[dom])
        except StopIteration:
            # Fallback to remaining live streams if one exhausts
            del iters[dom]
            del targets[dom]
            if not iters:
                break
            continue
        nb = len(txt.encode("utf-8"))
        by_dom[dom] += nb
        total += nb
        yield dom, txt, nb


def build_all(args: argparse.Namespace) -> None:
    t0 = time.time()
    out_dir = Path(args.out_dir)
    tok_dir = out_dir / "tokenizers"
    val_dir = out_dir / "val"
    train_dir = out_dir / "train"
    for d in (out_dir, tok_dir, val_dir, train_dir):
        d.mkdir(parents=True, exist_ok=True)

    preset = PRESETS[args.preset]
    train_mb = args.train_mb if args.train_mb is not None else preset["train_mb"]
    tok_train_mb = args.tok_train_mb if args.tok_train_mb is not None else preset["tok_train_mb"]
    val_eng_mb = args.val_eng_mb if args.val_eng_mb is not None else preset["val_eng_mb"]
    val_code_mb = args.val_code_mb if args.val_code_mb is not None else preset["val_code_mb"]
    val_multi_mb = args.val_multi_mb if args.val_multi_mb is not None else preset["val_multi_mb"]
    vocab_large = args.vocab_large if args.vocab_large is not None else preset["vocab_large"]
    vocab_small = args.vocab_small if args.vocab_small is not None else preset["vocab_small"]

    print(f"=== Preparing Scaling Experiment Data ({args.preset}) ===")
    print(f"Output dir     : {out_dir}")
    print(f"Train target   : {train_mb:.1f} MB  (tok-train slice: {tok_train_mb:.1f} MB)")
    print(f"Val targets    : eng={val_eng_mb:.2f} MB, code={val_code_mb:.2f} MB, multi={val_multi_mb:.2f} MB")
    print(f"Vocab sizes    : large={vocab_large}, small={vocab_small}")

    # 1. Open streams and carve out STRICTLY DISJOINT validation sets first.
    eng_iter = _stream_english()
    code_iter = _stream_code()
    multi_iter = _stream_multilingual()

    print("\n[1/4] Collecting strictly disjoint byte-aligned validation windows (2048 B)...")
    val_sets = {
        "english": collect_val_windows(eng_iter, val_eng_mb, window_bytes=2048),
        "code": collect_val_windows(code_iter, val_code_mb, window_bytes=2048),
        "multilingual": collect_val_windows(multi_iter, val_multi_mb, window_bytes=2048),
    }
    for dom, items in val_sets.items():
        tot_b = sum(x["utf8_bytes"] for x in items)
        p = val_dir / f"raw_{dom}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for x in items:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        print(f"  val/{dom:12s}: {len(items):5d} windows, {tot_b / 1e6:.3f} MB")

    # 2. Collect tokenizer-training reference slice (reused as the start of LM training).
    tok_target_bytes = int(tok_train_mb * 1024 * 1024)
    print(f"\n[2/4] Collecting {tok_train_mb:.1f} MB reference slice for 4-arm tokenizer training...")
    tok_docs: list[tuple[str, str, int]] = list(
        interleaved_train_stream(eng_iter, code_iter, multi_iter, target_bytes=tok_target_bytes)
    )
    tok_texts = [d[1] for d in tok_docs]
    tok_bytes_actual = sum(d[2] for d in tok_docs)
    print(f"  Collected {len(tok_docs):,} docs ({tok_bytes_actual / 1e6:.2f} MB) in {time.time() - t0:.1f}s")

    # Train all 4 arms on the EXACT same reference slice
    print("\n[3/4] Training 4-arm corpus-matched tokenizer suite...")
    t_tok = time.time()
    arm_a = train_standard_bpe(tok_texts, vocab_size=vocab_large, name="std_65k")
    print(f"  Trained Arm A (std_65k)        V={arm_a.vocab_size:,} ({time.time() - t_tok:.1f}s)")

    t_b = time.time()
    arm_b = train_standard_bpe(tok_texts, vocab_size=vocab_small, name="std_16k")
    print(f"  Trained Arm B (std_16k)        V={arm_b.vocab_size:,} ({time.time() - t_b:.1f}s)")

    t_c = time.time()
    arm_c = train_factorized_bpe(tok_texts, vocab_size=vocab_large, name="fac_65k")
    print(f"  Trained Arm C (fac_65k)        V={arm_c.vocab_size:,} ({time.time() - t_c:.1f}s)")

    t_d = time.time()
    arm_d, prune_stats = prune_factorized_bpe(arm_c, target_vocab_size=vocab_small, name="fac_pruned_16k")
    print(f"  Pruned  Arm D (fac_pruned_16k) V={arm_d.vocab_size:,} ({time.time() - t_d:.1f}s)")
    print(f"  Arm D prune stats: {prune_stats}")

    arms: dict[str, ArmTokenizer] = {
        "std_65k": arm_a,
        "std_16k": arm_b,
        "fac_65k": arm_c,
        "fac_pruned_16k": arm_d,
    }
    vocab_breakdowns = {}
    for name, arm in arms.items():
        arm.save(tok_dir)
        vocab_breakdowns[name] = summarize_vocab_breakdown(arm)

    # Encode & strictly verify 100% lossless roundtrip on EVERY validation window!
    print("\n  Verifying 100% lossless roundtrip & measuring fertility on held-out validation:")
    fertility: dict[str, dict[str, dict[str, float]]] = {name: {} for name in ARM_NAMES}
    header = f"  {'Arm':15s} | {'Vocab':>6s} | {'Eng tok/B':>9s} | {'Code tok/B':>10s} | {'Multi tok/B':>11s} | {'Rel Eng':>7s}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    base_eng_tpb = None
    for name in ARM_NAMES:
        arm = arms[name]
        for dom, items in val_sets.items():
            texts = [x["text"] for x in items]
            encoded = arm.encode_batch(texts, already_normalized=True)
            # Strict 100% lossless verification on EVERY validation window
            for idx, (orig, ids) in enumerate(zip(texts, encoded)):
                rt = arm.decode(ids)
                if rt != orig:
                    raise AssertionError(
                        f"Lossless check failed for {name} on {dom}[{idx}]!\n"
                        f"  orig[:120]={orig[:120]!r}\n  rt[:120]  ={rt[:120]!r}"
                    )
            tot_tok = sum(len(ids) for ids in encoded)
            tot_b = sum(x["utf8_bytes"] for x in items)
            fertility[name][dom] = {
                "tokens": tot_tok,
                "bytes": tot_b,
                "tokens_per_byte": tot_tok / tot_b,
                "bytes_per_token": tot_b / tot_tok,
            }
            # Save encoded validation windows for fast GPU eval
            val_payload = [
                {"utf8_bytes": x["utf8_bytes"], "ids": ids}
                for x, ids in zip(items, encoded)
            ]
            (val_dir / f"{name}_{dom}.json").write_text(json.dumps(val_payload))

        eng_tpb = fertility[name]["english"]["tokens_per_byte"]
        code_tpb = fertility[name]["code"]["tokens_per_byte"]
        multi_tpb = fertility[name]["multilingual"]["tokens_per_byte"]
        if base_eng_tpb is None:
            base_eng_tpb = eng_tpb
        print(
            f"  {name:15s} | {arm.vocab_size:6d} | {eng_tpb:9.4f} | {code_tpb:10.4f} | "
            f"{multi_tpb:11.4f} | {eng_tpb / base_eng_tpb:6.2f}x"
        )

    # 4. Pack uint16 binary training shards for all 4 arms in a single streaming pass!
    train_target_bytes = int(train_mb * 1024 * 1024)
    print(f"\n[4/4] Encoding & packing {train_mb:.1f} MB training corpus for all 4 arms...")
    t_pack = time.time()

    files = {name: (train_dir / f"{name}.bin").open("wb") for name in ARM_NAMES}
    tok_counts = {name: 0 for name in ARM_NAMES}
    # Checkpoints every 100 docs: list of [cum_bytes, cum_tokens] so --max-train-bytes is exact
    checkpoints: dict[str, list[list[int]]] = {name: [] for name in ARM_NAMES}

    doc_count = 0
    cum_bytes = 0
    dom_bytes = {"english": 0, "code": 0, "multilingual": 0}
    batch_texts: list[str] = []
    BATCH_DOCS = 1024
    n_workers = min(os.cpu_count() or 4, 16)
    pool = ProcessPoolExecutor(max_workers=n_workers) if n_workers > 1 else None

    def flush_batch() -> None:
        nonlocal batch_texts
        if not batch_texts:
            return
        # Factorize once in parallel across CPU cores, reused by both Arm C & Arm D!
        if pool is not None and len(batch_texts) >= 64:
            pre_fac = list(pool.map(factorize_text_joined, batch_texts, chunksize=32))
        else:
            pre_fac = [factorize_text_joined(t) for t in batch_texts]

        for name in ARM_NAMES:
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
            arr = np.asarray(flat, dtype=np.uint16)
            files[name].write(arr.tobytes())
            tok_counts[name] += len(flat)
            checkpoints[name].append([cum_bytes, tok_counts[name]])
        batch_texts = []

    # First emit the tok_docs slice (already in memory, strictly disjoint from val)
    for dom, txt, nb in tok_docs:
        if cum_bytes >= train_target_bytes:
            break
        batch_texts.append(txt)
        cum_bytes += nb
        dom_bytes[dom] += nb
        doc_count += 1
        if len(batch_texts) >= BATCH_DOCS:
            flush_batch()

    # Continue streaming remaining bytes if train_target_bytes > tok_target_bytes
    remaining_bytes = max(0, train_target_bytes - cum_bytes)
    if remaining_bytes > 0:
        last_log_mb = cum_bytes / 1e6
        for dom, txt, nb in interleaved_train_stream(
            eng_iter, code_iter, multi_iter, target_bytes=remaining_bytes
        ):
            batch_texts.append(txt)
            cum_bytes += nb
            dom_bytes[dom] += nb
            doc_count += 1
            if len(batch_texts) >= BATCH_DOCS:
                flush_batch()
                cur_mb = cum_bytes / 1e6
                if cur_mb - last_log_mb >= 200.0:
                    elapsed = time.time() - t_pack
                    print(
                        f"  Packed {cur_mb:7.1f} / {train_mb:.1f} MB "
                        f"({doc_count:,} docs, {cur_mb / max(elapsed, 1e-3):.1f} MB/s)"
                    )
                    last_log_mb = cur_mb
    flush_batch()
    if pool is not None:
        pool.shutdown(wait=True)

    for f in files.values():
        f.close()

    # Save checkpoints and metadata
    for name in ARM_NAMES:
        np.save(train_dir / f"{name}_byte_index.npy", np.asarray(checkpoints[name], dtype=np.int64))

    meta = {
        "preset": args.preset,
        "train_docs": doc_count,
        "train_utf8_bytes": cum_bytes,
        "train_domain_bytes": dom_bytes,
        "vocab_breakdowns": vocab_breakdowns,
        "arm_d_prune_stats": prune_stats,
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
            for name in ARM_NAMES
        },
    }
    (out_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2))

    print(f"\n=== Data Preparation Complete in {time.time() - t0:.1f}s ===")
    print(f"Total train bytes: {cum_bytes / 1e6:.2f} MB across {doc_count:,} docs")
    for name in ARM_NAMES:
        info = meta["train_arms"][name]
        print(
            f"  {name:15s}: {info['train_tokens']:>12,} tokens "
            f"({info['bytes_per_token']:.3f} B/tok, {info['tokens_per_byte']:.4f} tok/B)"
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare 4-arm corpus-matched dataset for scaling study.")
    p.add_argument("--preset", choices=list(PRESETS.keys()), default="smoke")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--train-mb", type=float, default=None)
    p.add_argument("--tok-train-mb", type=float, default=None)
    p.add_argument("--val-eng-mb", type=float, default=None)
    p.add_argument("--val-code-mb", type=float, default=None)
    p.add_argument("--val-multi-mb", type=float, default=None)
    p.add_argument("--vocab-large", type=int, default=None)
    p.add_argument("--vocab-small", type=int, default=None)
    return p.parse_args()


if __name__ == "__main__":
    build_all(parse_args())
    # Avoid HuggingFace streaming httpx/fsspec destructor stalls after all files are safely closed.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)

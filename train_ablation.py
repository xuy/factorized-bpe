"""
Bulletproof 4-Arm Component Ablation Trainer (Zero Cooldown Bias, Exact Iso-FLOP & Iso-Byte).

All 4 arms share identical V = 65,536, identical N_non_emb (47.79M), identical N_emb (37.75M),
and identical N_total (85.54M).

Key methodological guarantees:
  1. Exact Branch-and-Cooldown at --iso-flop-step:
     At exact step S_flop (identical tokens, Non-Emb FLOPs, and Total FLOPs across all 4 arms),
     snapshots weights/optimizer/loader to CPU RAM, runs exact --cooldown-steps linear LR decay,
     evaluates exact POST-COOLDOWN Iso-FLOP BPB + boundary-clean probes, then restores plateau
     weights and continues to --target-bytes for exact POST-COOLDOWN Iso-Byte BPB.
  2. Boundary-clean Case/Boundary probe (no trailing-space prefix bug: scores full matched
     sentences so every tokenizer encodes the exact same complete UTF-8 strings).
  3. 100% lossless BOS-prepended validation BPB on identical 2,048-byte windows (zero RoPE OOD).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ablation_tokenizers import ABLATION_ARMS, AblationTokenizer
from tokenizer_suite import normalize_text
from train import GPT, GPTConfig, MODEL_PRESETS, evaluate_validation, select_device

# Boundary-clean matched full sentences (zero prefix-boundary BPE artifact!)
CASE_WORDS = [
    "algorithm", "mountain", "language", "database", "molecule", "velocity", "calendar",
    "spectrum", "protocol", "membrane", "fraction", "electron", "triangle", "horizon",
    "momentum", "compiler", "gradient", "currency", "symmetry", "bacteria", "theorem",
    "cylinder", "sequence", "catalyst", "artifact", "equation", "diameter", "interval",
    "software", "hardware", "network", "particle", "function", "variable", "solution",
    "material", "electric", "chemical", "physical", "magnetic",
]


@torch.no_grad()
def _sentence_bpb(model: GPT, arm: AblationTokenizer, text: str, device: torch.device, amp_dtype) -> float:
    norm = normalize_text(text)
    ids = arm.encode(norm, already_normalized=True)
    seq = [arm.eot_id] + ids
    x = torch.tensor(seq[:-1], dtype=torch.long, device=device).unsqueeze(0)
    y = torch.tensor(seq[1:], dtype=torch.long, device=device).unsqueeze(0)
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
        _, loss_sum = model(x, y, reduction="sum")
    return float(loss_sum.item()) / (len(norm.encode("utf-8")) * math.log(2.0))


@torch.no_grad()
def run_clean_probes(model: GPT, arm: AblationTokenizer, device: torch.device, amp_dtype) -> dict[str, float]:
    """
    Boundary-clean probes (scores complete UTF-8 sentences with zero prefix subtraction):
      - Case consistency: compares full-sentence BPB when the same word appears lowercase vs TitleCase
        vs inside parentheses vs snake_case identifier.
    """
    model.eval()
    by_form: dict[str, list[float]] = {"lower": [], "title": [], "parens": [], "snake": []}
    spreads: list[float] = []
    for w in CASE_WORDS:
        W = w[0].upper() + w[1:]
        s_low = f"In modern systems, the {w} plays a critical role in performance."
        s_tit = f"{W} plays a critical role in the performance of modern systems."
        s_par = f"In modern systems, this concept ({w}) plays a critical role."
        s_snk = f"def compute_{w}(input_{w}):\n    return process_{w}(input_{w})\n"
        vals = {
            "lower": _sentence_bpb(model, arm, s_low, device, amp_dtype),
            "title": _sentence_bpb(model, arm, s_tit, device, amp_dtype),
            "parens": _sentence_bpb(model, arm, s_par, device, amp_dtype),
            "snake": _sentence_bpb(model, arm, s_snk, device, amp_dtype),
        }
        for k, v in vals.items():
            by_form[k].append(v)
        # Spread across the 3 prose surface forms (lower, title, parens)
        prose_vals = [vals["lower"], vals["title"], vals["parens"]]
        spreads.append(max(prose_vals) - min(prose_vals))

    model.train()
    return {
        "probe_sent_lower_bpb": round(float(np.mean(by_form["lower"])), 5),
        "probe_sent_title_bpb": round(float(np.mean(by_form["title"])), 5),
        "probe_sent_parens_bpb": round(float(np.mean(by_form["parens"])), 5),
        "probe_sent_snake_code_bpb": round(float(np.mean(by_form["snake"])), 5),
        "probe_prose_spread_bpb": round(float(np.mean(spreads)), 5),
    }


class RAMShardLoader:
    """Loads entire uint16 shard into RAM once for zero disk/network I/O stalls."""
    def __init__(self, bin_path: Path, seq_len: int, batch_size: int, seed: int):
        self.data = np.fromfile(bin_path, dtype=np.uint16)
        self.n_tokens = len(self.data)
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.n_chunks = (self.n_tokens - 1) // seq_len
        self.rng = np.random.default_rng(seed)
        self.order = np.arange(self.n_chunks, dtype=np.int64)
        self.rng.shuffle(self.order)
        self.cursor = 0

    def get_state(self) -> dict:
        return {
            "cursor": self.cursor,
            "order": self.order.copy(),
            "rng_state": copy.deepcopy(self.rng.bit_generator.state),
        }

    def set_state(self, st: dict) -> None:
        self.cursor = st["cursor"]
        self.order = st["order"].copy()
        self.rng.bit_generator.state = copy.deepcopy(st["rng_state"])

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        xs = np.empty((self.batch_size, self.seq_len), dtype=np.int64)
        ys = np.empty((self.batch_size, self.seq_len), dtype=np.int64)
        for b in range(self.batch_size):
            if self.cursor >= self.n_chunks:
                self.rng.shuffle(self.order)
                self.cursor = 0
            s = int(self.order[self.cursor]) * self.seq_len
            self.cursor += 1
            ch = self.data[s : s + self.seq_len + 1].astype(np.int64)
            xs[b] = ch[:-1]
            ys[b] = ch[1:]
        return (
            torch.from_numpy(xs).to(device, non_blocking=True),
            torch.from_numpy(ys).to(device, non_blocking=True),
        )


def _cpu_state_dict(model: GPT) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _cpu_opt_state(opt: torch.optim.Optimizer) -> dict:
    st = opt.state_dict()
    out_state = {}
    for k, v in st["state"].items():
        out_state[k] = {
            sk: (("__TENSOR__", str(sv.device), sv.detach().cpu().clone()) if torch.is_tensor(sv) else copy.deepcopy(sv))
            for sk, sv in v.items()
        }
    return {"state": out_state, "param_groups": copy.deepcopy(st["param_groups"])}


def _restore_opt_state(opt: torch.optim.Optimizer, saved: dict, device: torch.device) -> None:
    restored = {"state": {}, "param_groups": copy.deepcopy(saved["param_groups"])}
    for k, v in saved["state"].items():
        restored["state"][k] = {
            sk: (
                sv[2].to(torch.device(sv[1]))
                if (isinstance(sv, tuple) and len(sv) == 3 and sv[0] == "__TENSOR__")
                else copy.deepcopy(sv)
            )
            for sk, sv in v.items()
        }
    opt.load_state_dict(restored)


def train_one_step(model_fwd, model_raw, optimizer, loader, grad_accum, device, amp_dtype, lr) -> float:
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    sl = 0.0
    for _ in range(grad_accum):
        x, y = loader.next_batch(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            _, loss = model_fwd(x, y)
            loss = loss / grad_accum
        loss.backward()
        sl += float(loss.item())
    torch.nn.utils.clip_grad_norm_(model_raw.parameters(), 1.0)
    optimizer.step()
    return sl


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--arm", choices=list(ABLATION_ARMS), required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--model", choices=list(MODEL_PRESETS.keys()), default="50m")
    p.add_argument("--micro-batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--iso-flop-step", type=int, required=True, help="Plateau step at which to branch & run cooldown for exact Iso-FLOP.")
    p.add_argument("--cooldown-steps", type=int, default=350)
    p.add_argument("--target-bytes", type=int, required=True)
    p.add_argument("--eval-every", type=int, default=400)
    p.add_argument("--max-val-windows", type=int, default=250)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device, amp_dtype = select_device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((data_dir / "dataset_meta.json").read_text())
    arm_info = meta["train_arms"][args.arm]
    arm_tok = AblationTokenizer.load(data_dir / "tokenizers", args.arm)

    preset = MODEL_PRESETS[args.model]
    seq_len = preset["seq_len"]
    cfg = GPTConfig(
        vocab_size=arm_tok.vocab_size,
        n_layer=preset["n_layer"],
        n_head=preset["n_head"],
        d_model=preset["d_model"],
        seq_len=seq_len,
        tie_embeddings=True,
    )
    model = GPT(cfg).to(device)
    pcounts = model.param_counts()
    flops_per_tok_non_emb = 6 * pcounts["n_non_emb_params"] + 12 * cfg.n_layer * cfg.d_model * seq_len
    flops_per_tok_total = flops_per_tok_non_emb + 6 * cfg.vocab_size * cfg.d_model

    loader = RAMShardLoader(data_dir / "train" / f"{args.arm}.bin", seq_len, args.micro_batch_size, seed=args.seed)
    bpt = float(arm_info["bytes_per_token"])
    tps = args.micro_batch_size * args.grad_accum * seq_len
    bps = tps * bpt

    total_byte_steps = max(args.iso_flop_step + args.cooldown_steps, int(math.ceil(args.target_bytes / bps)))
    byte_plateau_end = total_byte_steps - args.cooldown_steps
    warmup = min(args.warmup_steps, max(1, args.iso_flop_step // 8))

    decay_p = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_p = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": args.weight_decay}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), fused=(device.type == "cuda"),
    )
    model_fwd = torch.compile(model) if (args.compile and device.type == "cuda") else model

    run_cfg = {
        "arm": args.arm, "model": args.model, "seed": args.seed, "lr": args.lr,
        "gpt_config": asdict(cfg), "param_counts": pcounts,
        "tokens_per_step": tps, "bytes_per_token": bpt,
        "iso_flop_step": args.iso_flop_step, "cooldown_steps": args.cooldown_steps,
        "iso_flop_final_step": args.iso_flop_step + args.cooldown_steps,
        "iso_byte_final_step": total_byte_steps,
        "flops_per_tok_non_emb": flops_per_tok_non_emb, "flops_per_tok_total": flops_per_tok_total,
    }
    (out_dir / "config.json").write_text(json.dumps(run_cfg, indent=2))

    print(f"=== Ablation [{args.arm} | seed={args.seed} | lr={args.lr}] V={cfg.vocab_size:,} non_emb={pcounts['n_non_emb_params']/1e6:.2f}M total={pcounts['n_total_params']/1e6:.2f}M ===")
    print(f"  Iso-FLOP branch: plateau {args.iso_flop_step} + {args.cooldown_steps} cooldown = {args.iso_flop_step + args.cooldown_steps} steps")
    print(f"  Iso-Byte finish: plateau {byte_plateau_end} + {args.cooldown_steps} cooldown = {total_byte_steps} steps ({total_byte_steps*bps/1e6:.1f} MB)")

    log_f = (out_dir / "metrics.jsonl").open("w", encoding="utf-8")
    t0 = time.time()

    def eval_and_log(step: int, phase: str, loss_val: float | None, with_probes: bool = False) -> dict:
        ev = evaluate_validation(
            model, data_dir / "val", args.arm, arm_tok.eot_id, device, amp_dtype,
            max_eval_ctx=seq_len, max_windows_per_dom=args.max_val_windows,
        )
        pr = run_clean_probes(model, arm_tok, device, amp_dtype) if with_probes else {}
        toks = step * tps
        rec = {
            "phase": phase, "step": step, "tokens_seen": toks,
            "bytes_seen": int(round(toks * bpt)),
            "non_emb_flops": float(toks * flops_per_tok_non_emb),
            "total_flops": float(toks * flops_per_tok_total),
            "wall_sec": round(time.time() - t0, 2),
            "train_loss_tok": round(loss_val, 5) if loss_val is not None else None,
            **ev, **pr,
        }
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        print(
            f"  [{phase:16s} step {step:4d}] bytes={rec['bytes_seen']/1e6:6.1f}MB neFLOP={rec['non_emb_flops']:.2e} | "
            f"BPB(all={ev['bpb_weighted']:.4f}, eng={ev['bpb_english']:.4f}, code={ev['bpb_code']:.4f}, multi={ev['bpb_multilingual']:.4f}) | {rec['wall_sec']:5.1f}s"
        )
        return rec

    eval_and_log(0, "init", None)

    # Phase 1: Warmup + flat plateau up to iso_flop_step
    rl, rc = 0.0, 0
    for step in range(1, args.iso_flop_step + 1):
        lr = args.lr * (step / warmup) if step <= warmup else args.lr
        rl += train_one_step(model_fwd, model, optimizer, loader, args.grad_accum, device, amp_dtype, lr)
        rc += 1
        if step % args.eval_every == 0 or step == args.iso_flop_step:
            eval_and_log(step, "plateau", rl / max(rc, 1))
            rl, rc = 0.0, 0

    # Phase 2: Exact Iso-FLOP Branch-and-Cooldown!
    need_continue = byte_plateau_end > args.iso_flop_step
    if need_continue:
        snap_model = _cpu_state_dict(model)
        snap_opt = _cpu_opt_state(optimizer)
        snap_loader = loader.get_state()

    rl, rc = 0.0, 0
    for c_i in range(1, args.cooldown_steps + 1):
        prog = c_i / args.cooldown_steps
        lr = args.lr + (0.1 * args.lr - args.lr) * prog
        rl += train_one_step(model_fwd, model, optimizer, loader, args.grad_accum, device, amp_dtype, lr)
        rc += 1
    iso_flop_res = eval_and_log(args.iso_flop_step + args.cooldown_steps, "iso_flop_final", rl / max(rc, 1), with_probes=True)
    (out_dir / "iso_flop_result.json").write_text(json.dumps(iso_flop_res, indent=2))

    # Phase 3: If target_bytes requires more steps, restore step=iso_flop_step plateau & finish to target_bytes!
    if need_continue:
        model.load_state_dict({k: v.to(device) for k, v in snap_model.items()})
        _restore_opt_state(optimizer, snap_opt, device)
        loader.set_state(snap_loader)
        del snap_model, snap_opt, snap_loader

        rl, rc = 0.0, 0
        for step in range(args.iso_flop_step + 1, byte_plateau_end + 1):
            rl += train_one_step(model_fwd, model, optimizer, loader, args.grad_accum, device, amp_dtype, args.lr)
            rc += 1
            if step % args.eval_every == 0 or step == byte_plateau_end:
                eval_and_log(step, "plateau", rl / max(rc, 1))
                rl, rc = 0.0, 0

        rl, rc = 0.0, 0
        for c_i in range(1, args.cooldown_steps + 1):
            prog = c_i / args.cooldown_steps
            lr = args.lr + (0.1 * args.lr - args.lr) * prog
            rl += train_one_step(model_fwd, model, optimizer, loader, args.grad_accum, device, amp_dtype, lr)
            rc += 1
        iso_byte_res = eval_and_log(total_byte_steps, "iso_byte_final", rl / max(rc, 1), with_probes=True)
    else:
        iso_byte_res = iso_flop_res

    (out_dir / "iso_byte_result.json").write_text(json.dumps(iso_byte_res, indent=2))
    log_f.close()
    print(f"=== Finished [{args.arm} | seed={args.seed} | lr={args.lr}] in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()

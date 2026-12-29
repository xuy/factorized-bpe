"""
Clean 3-Scale Trend Trainer (25M -> 85M -> 155M, 31x Compute Span, Exact Branch-and-Cooldown).

Evaluates 4 clean validation domains separately:
  - english
  - code_snake  (Python, Rust, C/C++ — clean human code)
  - code_camel  (JS/TS, Java, Go — clean human code)
  - multilingual (8-script Wikipedia)
plus combined `code` (50/50 snake+camel) and `weighted` (70% eng, 25% code, 5% multi).

Supports exact post-cooldown Branch-and-Cooldown at --iso-flop-step AND exact post-cooldown
finish at --target-bytes (zero cooldown asymmetry on both Iso-FLOP and Iso-Byte axes!).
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

from scale_trend_tokenizers import TREND_ARMS, TrendTokenizer
from tokenizer_suite import normalize_text
from train import GPT, GPTConfig, select_device

TREND_MODELS = {
    "25m":  {"n_layer": 8,  "n_head": 8,  "d_model": 512, "seq_len": 1024},  # 25.2M non-emb
    "85m":  {"n_layer": 12, "n_head": 12, "d_model": 768, "seq_len": 1024},  # 85.0M non-emb
    "155m": {"n_layer": 16, "n_head": 14, "d_model": 896, "seq_len": 1024},  # 154.2M non-emb
    "200m": {"n_layer": 18, "n_head": 15, "d_model": 960, "seq_len": 1024},  # 199.1M non-emb
}

VAL_DOMAINS = ("english", "code_snake", "code_camel", "multilingual")

PROBE_WORDS = [
    "algorithm", "mountain", "language", "database", "molecule", "velocity", "calendar",
    "spectrum", "protocol", "membrane", "fraction", "electron", "triangle", "horizon",
    "momentum", "compiler", "gradient", "currency", "symmetry", "bacteria", "theorem",
    "cylinder", "sequence", "catalyst", "artifact", "equation", "diameter", "interval",
    "software", "hardware", "network", "particle", "function", "variable", "solution",
    "material", "electric", "chemical", "physical", "magnetic",
]


@torch.no_grad()
def evaluate_trend_val(
    model: GPT,
    val_dir: Path,
    arm_name: str,
    eot_id: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    max_eval_ctx: int = 1024,
    max_windows: int = 250,
) -> dict[str, float]:
    model.eval()
    results: dict[str, float] = {}
    for dom in VAL_DOMAINS:
        windows = json.loads((val_dir / f"{arm_name}_{dom}.json").read_text())[:max_windows]
        dom_nll = 0.0
        dom_bytes = 0
        for w in windows:
            seq = [eot_id] + w["ids"]
            L = len(seq)
            if L <= 1:
                continue
            if L <= max_eval_ctx:
                x = torch.tensor(seq[:-1], dtype=torch.long, device=device).unsqueeze(0)
                y = torch.tensor(seq[1:], dtype=torch.long, device=device).unsqueeze(0)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    _, loss_sum = model(x, y, reduction="sum")
                dom_nll += float(loss_sum.item())
            else:
                stride = max_eval_ctx // 2
                prev_end = 0
                for start in range(0, L - 1, stride):
                    end = min(start + max_eval_ctx, L)
                    x = torch.tensor(seq[start : end - 1], dtype=torch.long, device=device).unsqueeze(0)
                    y = torch.tensor(seq[start + 1 : end], dtype=torch.long, device=device).unsqueeze(0)
                    skip = max(0, prev_end - start)
                    if skip > 0:
                        y = y.clone()
                        y[:, :skip] = -100
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                        _, loss_sum = model(x, y, reduction="sum")
                    dom_nll += float(loss_sum.item())
                    prev_end = end - 1
                    if end == L:
                        break
            dom_bytes += int(w["utf8_bytes"])
        results[f"bpb_{dom}"] = round(dom_nll / (dom_bytes * math.log(2.0)), 6)

    code_bpb = 0.5 * (results["bpb_code_snake"] + results["bpb_code_camel"])
    results["bpb_code"] = round(code_bpb, 6)
    results["bpb_weighted"] = round(
        0.70 * results["bpb_english"] + 0.25 * code_bpb + 0.05 * results["bpb_multilingual"],
        6,
    )
    model.train()
    return results


@torch.no_grad()
def _sent_bpb(model: GPT, arm: TrendTokenizer, text: str, device: torch.device, amp_dtype) -> float:
    norm = normalize_text(text)
    ids = arm.encode(norm, already_normalized=True)
    seq = [arm.eot_id] + ids
    x = torch.tensor(seq[:-1], dtype=torch.long, device=device).unsqueeze(0)
    y = torch.tensor(seq[1:], dtype=torch.long, device=device).unsqueeze(0)
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
        _, loss_sum = model(x, y, reduction="sum")
    return float(loss_sum.item()) / (len(norm.encode("utf-8")) * math.log(2.0))


@torch.no_grad()
def run_probes(model: GPT, arm: TrendTokenizer, device: torch.device, amp_dtype) -> dict[str, float]:
    model.eval()
    by_form: dict[str, list[float]] = {"lower": [], "title": [], "parens": [], "snake": [], "camel": []}
    spreads: list[float] = []
    for w in PROBE_WORDS:
        W = w[0].upper() + w[1:]
        vals = {
            "lower": _sent_bpb(model, arm, f"In modern systems, the {w} plays a critical role in performance.", device, amp_dtype),
            "title": _sent_bpb(model, arm, f"{W} plays a critical role in the performance of modern systems.", device, amp_dtype),
            "parens": _sent_bpb(model, arm, f"In modern systems, this concept ({w}) plays a critical role.", device, amp_dtype),
            "snake": _sent_bpb(model, arm, f"def compute_{w}(input_{w}):\n    return process_{w}(input_{w})\n", device, amp_dtype),
            "camel": _sent_bpb(model, arm, f"function compute{W}(input{W}) {{\n  return process{W}(input{W});\n}}\n", device, amp_dtype),
        }
        for k, v in vals.items():
            by_form[k].append(v)
        prose = [vals["lower"], vals["title"], vals["parens"]]
        spreads.append(max(prose) - min(prose))
    model.train()
    return {
        "probe_prose_spread_bpb": round(float(np.mean(spreads)), 5),
        "probe_snake_bpb": round(float(np.mean(by_form["snake"])), 5),
        "probe_camel_bpb": round(float(np.mean(by_form["camel"])), 5),
    }


class RAMShardLoader:
    def __init__(self, bin_path: Path, seq_len: int, batch_size: int, seed: int):
        self.data = np.fromfile(bin_path, dtype=np.uint16)
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.n_chunks = (len(self.data) - 1) // seq_len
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


def _restore_opt_state(opt: torch.optim.Optimizer, saved: dict) -> None:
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
    p.add_argument("--arm", choices=list(TREND_ARMS), required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--model", choices=list(TREND_MODELS.keys()), required=True)
    p.add_argument("--micro-batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=150)
    p.add_argument("--iso-flop-step", type=int, required=True)
    p.add_argument("--cooldown-steps", type=int, default=300)
    p.add_argument("--target-bytes", type=int, required=True)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--max-val-windows", type=int, default=250)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--save-ckpt", action="store_true", help="Save final iso_byte weights to model_final.pt")
    p.add_argument("--run-downstream", action="store_true", help="Run eval_downstream.py right after iso_byte_final")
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
    arm_tok = TrendTokenizer.load(data_dir / "tokenizers", args.arm)

    preset = TREND_MODELS[args.model]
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
        "target_bytes": args.target_bytes,
        "iso_flop_step": args.iso_flop_step, "cooldown_steps": args.cooldown_steps,
        "iso_flop_final_step": args.iso_flop_step + args.cooldown_steps,
        "iso_byte_final_step": total_byte_steps,
        "flops_per_tok_non_emb": flops_per_tok_non_emb, "flops_per_tok_total": flops_per_tok_total,
    }
    (out_dir / "config.json").write_text(json.dumps(run_cfg, indent=2))

    print(f"=== Trend [{args.model} | {args.arm} | s={args.seed} | lr={args.lr}] non_emb={pcounts['n_non_emb_params']/1e6:.2f}M total={pcounts['n_total_params']/1e6:.2f}M ===")
    print(f"  Iso-FLOP: {args.iso_flop_step}+{args.cooldown_steps}={args.iso_flop_step+args.cooldown_steps} | Iso-Byte: {byte_plateau_end}+{args.cooldown_steps}={total_byte_steps} ({total_byte_steps*bps/1e6:.1f} MB)")

    log_f = (out_dir / "metrics.jsonl").open("w", encoding="utf-8")
    t0 = time.time()

    def eval_and_log(step: int, phase: str, loss_val: float | None, with_probes: bool = False) -> dict:
        ev = evaluate_trend_val(
            model, data_dir / "val", args.arm, arm_tok.eot_id, device, amp_dtype,
            max_eval_ctx=seq_len, max_windows=args.max_val_windows,
        )
        pr = run_probes(model, arm_tok, device, amp_dtype) if with_probes else {}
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
            f"  [{phase:14s} {step:5d}] {rec['bytes_seen']/1e6:6.1f}MB {rec['non_emb_flops']:.2e} | "
            f"all={ev['bpb_weighted']:.4f} eng={ev['bpb_english']:.4f} snk={ev['bpb_code_snake']:.4f} "
            f"cam={ev['bpb_code_camel']:.4f} mul={ev['bpb_multilingual']:.4f} | {rec['wall_sec']:5.1f}s"
        )
        return rec

    eval_and_log(0, "init", None)

    rl, rc = 0.0, 0
    for step in range(1, args.iso_flop_step + 1):
        lr = args.lr * (step / warmup) if step <= warmup else args.lr
        rl += train_one_step(model_fwd, model, optimizer, loader, args.grad_accum, device, amp_dtype, lr)
        rc += 1
        if step % args.eval_every == 0 or step == args.iso_flop_step:
            eval_and_log(step, "plateau", rl / max(rc, 1))
            rl, rc = 0.0, 0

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

    if need_continue:
        model.load_state_dict({k: v.to(device) for k, v in snap_model.items()})
        _restore_opt_state(optimizer, snap_opt)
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
    if args.save_ckpt:
        torch.save({"model": model.state_dict(), "gpt_config": asdict(cfg), "arm": args.arm}, out_dir / "model_final.pt")
    if args.run_downstream:
        from eval_downstream import evaluate_model_downstream
        ds = evaluate_model_downstream(model, arm_tok, device, amp_dtype)
        (out_dir / "downstream_result.json").write_text(json.dumps(ds, indent=2))
        print(f"  [downstream] {json.dumps({k: v for k, v in ds.items() if not isinstance(v, dict)})}")
    log_f.close()
    print(f"=== Finished [{args.model} | {args.arm} | s={args.seed}] in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()

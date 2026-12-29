"""
Multi-Seed & Incremental Causal Attribution Analyzer for the Bulletproof 4-Arm Ablation.

Reads all runs in `--run-dir` (naming convention: `{arm}__s{seed}__lr{lr}`), computes:
  1. Mean ± Std across seeds for Exact Post-Cooldown Iso-FLOP BPB (zero cooldown bias)
  2. Mean ± Std across seeds for Exact Post-Cooldown Iso-Byte BPB
  3. Exact Incremental Causal Attribution:
       - Clean Regex Effect   = Arm 1 (std_clean) - Arm 0 (std_gpt4)
       - Free-Space/<S><E>    = Arm 2 (fac_nocap) - Arm 1 (std_clean)
       - <CAP> Folding Effect = Arm 3 (fac_full)  - Arm 2 (fac_nocap)
       - Total Effect         = Arm 3 (fac_full)  - Arm 0 (std_gpt4)
  4. LR Sensitivity Check (6e-4 vs 8e-4 vs 1.2e-3 on std_gpt4 vs fac_full)
  5. 2x2 publication-ready PNG plot (ablation_curves.png) with multi-seed bands.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ablation_tokenizers import ABLATION_ARMS

ARM_LABELS = {
    "std_gpt4": "0: std_gpt4 (GPT-4 / tiktoken)",
    "std_clean": "1: std_clean (clean regex only, static)",
    "fac_nocap": "2: fac_nocap (+ <S>/<E> free spaces)",
    "fac_full": "3: fac_full (+ <CAP> TitleCase)",
}

ARM_COLORS = {
    "std_gpt4": "#1f77b4",
    "std_clean": "#ff7f0e",
    "fac_nocap": "#9467bd",
    "fac_full": "#2ca02c",
}


def fmt_ms(vals: list[float]) -> str:
    if not vals:
        return "   n/a   "
    if len(vals) == 1:
        return f"{vals[0]:.4f}   "
    return f"{np.mean(vals):.4f}±{np.std(vals, ddof=1):.4f}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=str, required=True)
    p.add_argument("--main-lr", type=float, default=8e-4)
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    main_runs: dict[str, list[dict]] = defaultdict(list)
    lr_runs: dict[tuple[str, float], list[dict]] = defaultdict(list)

    for sub in sorted(run_dir.iterdir()):
        if not sub.is_dir() or not (sub / "config.json").exists():
            continue
        if not (sub / "iso_flop_result.json").exists():
            continue
        cfg = json.loads((sub / "config.json").read_text())
        arm = cfg["arm"]
        lr = float(cfg["lr"])
        flop_r = json.loads((sub / "iso_flop_result.json").read_text())
        byte_r = json.loads((sub / "iso_byte_result.json").read_text())
        rows = [json.loads(l) for l in (sub / "metrics.jsonl").read_text().splitlines() if l.strip()]
        rec = {"dir": sub.name, "cfg": cfg, "flop": flop_r, "byte": byte_r, "rows": rows}
        lr_runs[(arm, lr)].append(rec)
        if abs(lr - args.main_lr) < 1e-9:
            main_runs[arm].append(rec)

    def summarize_axis(axis_key: str, title: str) -> dict:
        print(f"\n=== {title} (lr={args.main_lr}, post-cooldown, lower BPB is better) ===")
        hdr = f"{'Arm':10s} | {'n':>2s} | {'Weighted':>13s} | {'English':>13s} | {'Code (Multi)':>13s} | {'Multilingual':>13s} | {'ProseSpread':>11s} | {'SnakeCode':>11s}"
        print(hdr)
        print("-" * len(hdr))
        means: dict[str, dict[str, float]] = {}
        stds: dict[str, dict[str, float]] = {}
        for arm in ABLATION_ARMS:
            runs = main_runs.get(arm, [])
            if not runs:
                continue
            metrics = ("bpb_weighted", "bpb_english", "bpb_code", "bpb_multilingual", "probe_prose_spread_bpb", "probe_sent_snake_code_bpb")
            vals = {m: [r[axis_key][m] for r in runs if m in r[axis_key]] for m in metrics}
            means[arm] = {m: float(np.mean(v)) for m, v in vals.items() if v}
            stds[arm] = {m: (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0) for m, v in vals.items() if v}
            print(
                f"{arm:10s} | {len(runs):2d} | {fmt_ms(vals['bpb_weighted']):>13s} | {fmt_ms(vals['bpb_english']):>13s} | "
                f"{fmt_ms(vals['bpb_code']):>13s} | {fmt_ms(vals['bpb_multilingual']):>13s} | "
                f"{fmt_ms(vals['probe_prose_spread_bpb']):>11s} | {fmt_ms(vals['probe_sent_snake_code_bpb']):>11s}"
            )

        if all(a in means for a in ABLATION_ARMS):
            print(f"\n  Incremental Causal Attribution [{title}] (negative = improvement):")
            for m, lbl in (("bpb_weighted", "Weighted"), ("bpb_english", "English"), ("bpb_code", "Code"), ("bpb_multilingual", "Multi")):
                m0, m1, m2, m3 = (means[a][m] for a in ABLATION_ARMS)
                tot = m3 - m0
                print(
                    f"    {lbl:8s}: CleanRegex(1-0)={m1-m0:+.4f} | FreeSpace(2-1)={m2-m1:+.4f} | "
                    f"CAP(3-2)={m3-m2:+.4f} | TOTAL(3-0)={tot:+.4f}"
                )
        return {"means": means, "stds": stds}

    s_flop = summarize_axis("flop", "Exact Post-Cooldown Iso-FLOP Comparison")
    s_byte = summarize_axis("byte", "Exact Post-Cooldown Iso-Byte Comparison")

    # LR sensitivity table
    extra_lrs = sorted({lr for (_arm, lr) in lr_runs})
    if len(extra_lrs) > 1:
        print("\n=== LR Sensitivity Check (std_gpt4 vs fac_full) ===")
        hdr = f"{'Arm':10s} | {'LR':>8s} | {'Iso-FLOP All':>12s} | {'Iso-FLOP Code':>13s} | {'Iso-Byte All':>12s} | {'Iso-Byte Code':>13s}"
        print(hdr)
        print("-" * len(hdr))
        for lr in extra_lrs:
            for arm in ("std_gpt4", "fac_full"):
                rs = lr_runs.get((arm, lr), [])
                if not rs:
                    continue
                fa = np.mean([r["flop"]["bpb_weighted"] for r in rs])
                fc = np.mean([r["flop"]["bpb_code"] for r in rs])
                ba = np.mean([r["byte"]["bpb_weighted"] for r in rs])
                bc = np.mean([r["byte"]["bpb_code"] for r in rs])
                print(f"{arm:10s} | {lr:8.1e} | {fa:12.4f} | {fc:13.4f} | {ba:12.4f} | {bc:13.4f}")

    # Plot 2x2 curves (plateau trajectories + post-cooldown star markers!)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=150)
    panels = [
        (axes[0, 0], "bytes_seen", "bpb_weighted", "Weighted BPB vs. Bytes Seen", "Bytes Seen (MB)", 1e6),
        (axes[0, 1], "non_emb_flops", "bpb_weighted", "Weighted BPB vs. Non-Emb FLOPs", "Non-Emb FLOPs", 1.0),
        (axes[1, 0], "bytes_seen", "bpb_english", "English Prose BPB vs. Bytes Seen", "Bytes Seen (MB)", 1e6),
        (axes[1, 1], "bytes_seen", "bpb_code", "Multi-Language Code BPB vs. Bytes Seen", "Bytes Seen (MB)", 1e6),
    ]
    for ax, xk, yk, title, xlabel, scale in panels:
        for arm in ABLATION_ARMS:
            runs = main_runs.get(arm, [])
            if not runs:
                continue
            col = ARM_COLORS[arm]
            # Plot plateau curves (average across seeds)
            plat_curves = []
            for r in runs:
                prows = [x for x in r["rows"] if x["phase"] == "plateau"]
                if prows:
                    plat_curves.append(([x[xk] / scale for x in prows], [x[yk] for x in prows]))
            if plat_curves:
                min_len = min(len(c[0]) for c in plat_curves)
                xs = np.mean([c[0][:min_len] for c in plat_curves], axis=0)
                ys_arr = np.array([c[1][:min_len] for c in plat_curves])
                ym = ys_arr.mean(axis=0)
                ax.plot(xs, ym, linewidth=2.0, marker="o", markersize=3.0, color=col, label=ARM_LABELS[arm])
                if len(plat_curves) > 1:
                    ys_sd = ys_arr.std(axis=0, ddof=1)
                    ax.fill_between(xs, ym - ys_sd, ym + ys_sd, color=col, alpha=0.18)
            # Mark post-cooldown Iso-FLOP / Iso-Byte endpoints with stars
            end_key = "flop" if xk == "non_emb_flops" else "byte"
            ex = np.mean([r[end_key][xk] / scale for r in runs])
            ey = np.mean([r[end_key][yk] for r in runs])
            ax.scatter([ex], [ey], marker="*", s=130, color=col, edgecolor="black", linewidth=0.6, zorder=6)

        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel("Validation BPB (lower is better)", fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.8)

    fig.suptitle("Bulletproof 4-Arm Component Ablation (V=65,536, Multi-Seed, Stars = Exact Post-Cooldown)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    plot_path = run_dir / "ablation_curves.png"
    fig.savefig(plot_path)
    plt.close(fig)

    summary = {"iso_flop_post_cooldown": s_flop, "iso_byte_post_cooldown": s_byte}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {plot_path} and {run_dir / 'summary.json'}")


if __name__ == "__main__":
    main()

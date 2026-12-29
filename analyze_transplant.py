"""
Analyzer & Plotter for the Qwen2.5-1.5B Shell Transplant Experiment.

Compares Native Qwen2.5-1.5B baseline vs. std_65k / fac_65k / fac_pruned_16k across
freeze levels (emb_only, shell_2_2, shell_4_2) on:
  1. Exact lossless BPB recovery vs. Native Qwen (Weighted, English, Code, Multilingual)
  2. 40-question World Knowledge Multiple-Choice retention (proves frozen core still works!)
  3. Case/Boundary Consistency Spread
  4. 2x2 publication-ready PNG plot (transplant_curves.png)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SHELL_ORDER = ("emb_only", "shell_2_2", "shell_4_2", "full")
ARM_ORDER = ("std_65k", "fac_65k", "fac_pruned_16k")

STYLE = {
    ("std_65k", "emb_only"): ("#1f77b4", ":", "std_65k | emb_only (100% frozen)"),
    ("std_65k", "shell_2_2"): ("#1f77b4", "--", "std_65k | shell_2_2 (86% frozen)"),
    ("std_65k", "shell_4_2"): ("#1f77b4", "-", "std_65k | shell_4_2 (79% frozen)"),
    ("fac_65k", "emb_only"): ("#2ca02c", ":", "fac_65k | emb_only (100% frozen)"),
    ("fac_65k", "shell_2_2"): ("#2ca02c", "--", "fac_65k | shell_2_2 (86% frozen)"),
    ("fac_65k", "shell_4_2"): ("#2ca02c", "-", "fac_65k | shell_4_2 (79% frozen)"),
    ("fac_pruned_16k", "shell_2_2"): ("#d62728", "-", "fac_pruned_16k | shell_2_2 (86% frozen)"),
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=str, required=True)
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    nat_path = run_dir / "native" / "native_baseline.json"
    native = json.loads(nat_path.read_text()) if nat_path.exists() else None

    entries: dict[tuple[str, str], dict] = {}
    for arm in ARM_ORDER:
        for shell in SHELL_ORDER:
            d = run_dir / f"{arm}__{shell}"
            if (d / "metrics.jsonl").exists():
                cfg = json.loads((d / "config.json").read_text())
                rows = [json.loads(l) for l in (d / "metrics.jsonl").read_text().splitlines() if l.strip()]
                entries[(arm, shell)] = {"config": cfg, "rows": rows}

    print("=== Qwen2.5-1.5B Shell Transplant Scoreboard ===")
    hdr = f"{'Run':26s} | {'Frozen':>6s} | {'BPB All':>7s} | {'Δ Native':>8s} | {'Eng':>6s} | {'Code':>6s} | {'Multi':>6s} | {'WK Acc':>6s} | {'Spread':>6s}"
    print(hdr)
    print("-" * len(hdr))
    nat_bpb = native["bpb_weighted"] if native else None
    if native:
        print(
            f"{'NATIVE Qwen2.5-1.5B':26s} | {'base':>6s} | {native['bpb_weighted']:7.4f} | {'+0.0000':>8s} | "
            f"{native['bpb_english']:6.4f} | {native['bpb_code']:6.4f} | {native['bpb_multilingual']:6.4f} | "
            f"{native['wk_mc_acc']:5.1f}% | {native['case_spread_bpb']:6.3f}"
        )
        print("-" * len(hdr))

    summary_rows = {}
    for (arm, shell), data in entries.items():
        r0 = data["rows"][0]
        rf = data["rows"][-1]
        frz = f"{data['config']['freeze_stats']['frozen_layer_pct']:.0f}%"
        delta = (rf["bpb_weighted"] - nat_bpb) if nat_bpb is not None else 0.0
        wk = rf.get("wk_mc_acc", float("nan"))
        sp = rf.get("case_spread_bpb", float("nan"))
        lbl = f"{arm} | {shell}"
        print(
            f"{lbl:26s} | {frz:>6s} | {rf['bpb_weighted']:7.4f} | {delta:+8.4f} | "
            f"{rf['bpb_english']:6.4f} | {rf['bpb_code']:6.4f} | {rf['bpb_multilingual']:6.4f} | "
            f"{wk:5.1f}% | {sp:6.3f}"
        )
        summary_rows[f"{arm}__{shell}"] = {
            "frozen_layer_pct": data["config"]["freeze_stats"]["frozen_layer_pct"],
            "trainable_params_m": round(data["config"]["freeze_stats"]["trainable_params"] / 1e6, 2),
            "step0_bpb_weighted": r0["bpb_weighted"],
            "step0_wk_mc_acc": r0.get("wk_mc_acc"),
            "final_bpb_weighted": rf["bpb_weighted"],
            "delta_vs_native_bpb": round(delta, 5) if nat_bpb is not None else None,
            "final_bpb_english": rf["bpb_english"],
            "final_bpb_code": rf["bpb_code"],
            "final_bpb_multilingual": rf["bpb_multilingual"],
            "final_wk_mc_acc": wk,
            "final_wk_margin_bpb": rf.get("wk_margin_bpb"),
            "final_case_spread_bpb": sp,
            "bytes_seen_mb": round(rf["bytes_seen"] / 1e6, 2),
            "tokens_seen_m": round(rf["tokens_seen"] / 1e6, 2),
            "wall_sec": rf["wall_sec"],
        }

    # Plot 2x2 recovery curves
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=150)
    panels = [
        (axes[0, 0], "bpb_weighted", "Weighted BPB Recovery vs. Bytes Seen"),
        (axes[0, 1], "bpb_english", "English Prose BPB Recovery"),
        (axes[1, 0], "bpb_code", "Python Code BPB Recovery"),
        (axes[1, 1], "bpb_multilingual", "Multilingual BPB Recovery"),
    ]
    for ax, key, title in panels:
        if native:
            ax.axhline(native[key], color="black", linestyle="-.", linewidth=1.6, label=f"Native Qwen2.5-1.5B ({native[key]:.4f})")
        for (arm, shell), data in entries.items():
            rows = [r for r in data["rows"] if r["step"] > 0]
            if not rows:
                continue
            xs = [r["bytes_seen"] / 1e6 for r in rows]
            ys = [r[key] for r in rows]
            col, ls, lbl = STYLE.get((arm, shell), ("#555555", "-", f"{arm} | {shell}"))
            ax.plot(xs, ys, color=col, linestyle=ls, marker="o", markersize=3.5, linewidth=2.0, label=lbl)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Adaptation Bytes Seen (MB)", fontsize=9)
        ax.set_ylabel("Validation BPB (lower is better)", fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5)

    fig.suptitle("Qwen2.5-1.5B Shell Transplantation: Standard BPE vs. Factorized BPE", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    plot_path = run_dir / "transplant_curves.png"
    fig.savefig(plot_path)
    plt.close(fig)

    out_summary = {"native": native, "runs": summary_rows}
    (run_dir / "summary.json").write_text(json.dumps(out_summary, indent=2))
    print(f"\nSaved {plot_path} and {run_dir / 'summary.json'}")


if __name__ == "__main__":
    main()

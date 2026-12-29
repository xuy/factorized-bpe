"""
Comparative Analyzer & Plotter for the 4-Arm Factorized BPE Scaling Study.

Reads metrics.jsonl, config.json, and probes.json across all 4 arms in a run directory,
interpolates exact Iso-Byte, Iso-NonEmb-FLOP, and Iso-Total-FLOP scoreboards, prints
the 2x2 factorial effect decomposition, and writes summary_curves.png + summary.json.

Usage:
  python analyze.py --run-dir runs/smoke
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tokenizer_suite import ARM_NAMES

ARM_BASE_LABELS = {
    "std_65k": "A: Standard BPE",
    "std_16k": "B: Standard BPE (small)",
    "fac_65k": "C: Factorized BPE",
    "fac_pruned_16k": "D: Factorized + Pruned",
}

ARM_COLORS = {
    "std_65k": "#1f77b4",
    "std_16k": "#ff7f0e",
    "fac_65k": "#2ca02c",
    "fac_pruned_16k": "#d62728",
}


def load_run(run_dir: Path) -> dict[str, dict]:
    runs = {}
    for arm in ARM_NAMES:
        arm_dir = run_dir / arm
        if not (arm_dir / "metrics.jsonl").exists():
            continue
        cfg = json.loads((arm_dir / "config.json").read_text())
        rows = [json.loads(line) for line in (arm_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
        probes = json.loads((arm_dir / "probes.json").read_text()) if (arm_dir / "probes.json").exists() else {}
        runs[arm] = {"config": cfg, "rows": rows, "probes": probes}
    return runs


def interp_at_x(rows: list[dict], x_key: str, y_key: str, target_x: float) -> float:
    xs = np.array([r[x_key] for r in rows], dtype=np.float64)
    ys = np.array([r[y_key] for r in rows], dtype=np.float64)
    # Filter strictly positive x if needed, keeping step 0
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]
    return float(np.interp(target_x, xs, ys))


def print_table(title: str, runs: dict[str, dict], x_key: str, target_x: float, x_fmt: str) -> dict[str, dict[str, float]]:
    print(f"\n=== {title} (at {x_key} = {x_fmt}) ===")
    hdr = f"{'Arm':15s} | {'Weighted':>8s} | {'English':>8s} | {'Code':>8s} | {'Multi':>8s} | {'Δ vs A':>8s}"
    print(hdr)
    print("-" * len(hdr))
    out: dict[str, dict[str, float]] = {}
    base_w = None
    for arm in ARM_NAMES:
        if arm not in runs:
            continue
        rows = runs[arm]["rows"]
        vals = {
            m: interp_at_x(rows, x_key, f"bpb_{m}", target_x)
            for m in ("weighted", "english", "code", "multilingual")
        }
        if base_w is None:
            base_w = vals["weighted"]
        delta = vals["weighted"] - base_w
        out[arm] = vals
        print(
            f"{arm:15s} | {vals['weighted']:8.4f} | {vals['english']:8.4f} | "
            f"{vals['code']:8.4f} | {vals['multilingual']:8.4f} | {delta:+8.4f}"
        )
    return out


def print_factorial_decomposition(label: str, tbl: dict[str, dict[str, float]]) -> None:
    if not all(k in tbl for k in ARM_NAMES):
        return
    print(f"\n  2x2 Factorial Decomposition [{label}] (negative = better / lower BPB):")
    for metric in ("weighted", "english", "code", "multilingual"):
        a, b, c, d = (tbl[k][metric] for k in ARM_NAMES)
        print(
            f"    {metric:12s}: "
            f"Factorization(C-A)={c - a:+.4f} | "
            f"SmallVocab(B-A)={b - a:+.4f} | "
            f"Pruning(D-C)={d - c:+.4f} | "
            f"Claude16k vs Std16k(D-B)={d - b:+.4f}"
        )


def plot_curves(runs: dict[str, dict], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), dpi=150)

    panels = [
        (axes[0, 0], "bytes_seen", "bpb_weighted", "Weighted BPB vs. Bytes Seen (Data Efficiency)", "Bytes Seen (MB)", 1e6),
        (axes[0, 1], "non_emb_flops", "bpb_weighted", "Weighted BPB vs. Non-Emb FLOPs (Frontier Compute)", "Non-Emb FLOPs", 1.0),
        (axes[1, 0], "bytes_seen", "bpb_english", "English Prose BPB vs. Bytes Seen", "Bytes Seen (MB)", 1e6),
        (axes[1, 1], "bytes_seen", "bpb_code", "Code BPB vs. Bytes Seen", "Bytes Seen (MB)", 1e6),
    ]

    for ax, xk, yk, title, xlabel, scale in panels:
        for arm in ARM_NAMES:
            if arm not in runs:
                continue
            # Skip step 0 (untrained random init makes y-axis huge)
            rows = [r for r in runs[arm]["rows"] if r["step"] > 0]
            if not rows:
                continue
            xs = [r[xk] / scale for r in rows]
            ys = [r[yk] for r in rows]
            v = runs[arm]["config"]["gpt_config"]["vocab_size"]
            lbl = f"{ARM_BASE_LABELS[arm]} (V={v:,})"
            ax.plot(xs, ys, marker="o", markersize=3.5, linewidth=2.0, label=lbl, color=ARM_COLORS[arm])
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel("Validation BPB (lower is better)", fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("4-Arm Factorized BPE Scaling Study", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Analyze 4-arm Factorized BPE runs.")
    p.add_argument("--run-dir", type=str, required=True)
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    runs = load_run(run_dir)
    if not runs:
        raise SystemExit(f"No completed arm logs found in {run_dir}")

    print(f"Loaded {len(runs)} arms from {run_dir}: {list(runs.keys())}")
    for arm in ARM_NAMES:
        if arm not in runs:
            continue
        cfg = runs[arm]["config"]
        pc = cfg["param_counts"]
        last = runs[arm]["rows"][-1]
        print(
            f"  {arm:15s}: V={cfg['gpt_config']['vocab_size']:6d} | "
            f"non_emb={pc['n_non_emb_params']/1e6:5.2f}M | total={pc['n_total_params']/1e6:5.2f}M | "
            f"B/tok={cfg['bytes_per_token']:.3f} | final_bytes={last['bytes_seen']/1e6:.1f}MB | "
            f"neFLOP={last['non_emb_flops']:.2e} | wall={last['wall_sec']:.1f}s"
        )

    # Common maximum X across all available arms
    common_bytes = min(runs[a]["rows"][-1]["bytes_seen"] for a in runs)
    common_ne_flops = min(runs[a]["rows"][-1]["non_emb_flops"] for a in runs)
    common_tot_flops = min(runs[a]["rows"][-1]["total_flops"] for a in runs)

    tbl_bytes = print_table("Iso-Byte Comparison (Data / Parameter Efficiency, post-cooldown)", runs, "bytes_seen", common_bytes, f"{common_bytes/1e6:.1f} MB")
    print_factorial_decomposition("Iso-Byte", tbl_bytes)

    # Unbiased WSD-plateau Iso-NonEmb-FLOP comparison (strictly before ANY arm enters 10% cooldown!)
    plateau_runs = {}
    for arm, data in runs.items():
        tot_steps = data["config"]["total_steps"]
        sched = data["config"].get("lr_schedule", "wsd")
        cutoff = int(0.90 * tot_steps) if sched == "wsd" else tot_steps
        plat_rows = [r for r in data["rows"] if r["step"] <= cutoff]
        if len(plat_rows) >= 2:
            plateau_runs[arm] = {**data, "rows": plat_rows}
    tbl_ne_plat = None
    if len(plateau_runs) == len(runs):
        common_plat_ne = min(plateau_runs[a]["rows"][-1]["non_emb_flops"] for a in plateau_runs)
        tbl_ne_plat = print_table(
            "Iso-NonEmb-FLOP Comparison (UNBIASED WSD Flat Plateau — identical LR across all arms)",
            plateau_runs,
            "non_emb_flops",
            common_plat_ne,
            f"{common_plat_ne:.2e}",
        )
        print_factorial_decomposition("Iso-NonEmb-FLOP WSD-Plateau", tbl_ne_plat)

    tbl_ne = print_table("Iso-NonEmb-FLOP Comparison (Final Common FLOPs — note WSD cooldown asymmetry)", runs, "non_emb_flops", common_ne_flops, f"{common_ne_flops:.2e}")
    print_factorial_decomposition("Iso-NonEmb-FLOP", tbl_ne)

    tbl_tot = print_table("Iso-Total-FLOP Comparison (Small-Scale Compute incl. lm_head)", runs, "total_flops", common_tot_flops, f"{common_tot_flops:.2e}")

    # Diagnostic probes table
    if any(runs[a]["probes"] for a in runs):
        print("\n=== Diagnostic Probes (End of Run, lower BPB / spread is better) ===")
        hdr = f"{'Arm':15s} | {'CaseSpread':>10s} | {'TitleStart':>10s} | {'LowerMid':>8s} | {'Spell/Char':>10s} | {'CodeEdit':>8s}"
        print(hdr)
        print("-" * len(hdr))
        for arm in ARM_NAMES:
            if arm not in runs or not runs[arm]["probes"]:
                continue
            pr = runs[arm]["probes"]
            print(
                f"{arm:15s} | {pr['probe_case_mean_spread_bpb']:10.4f} | "
                f"{pr['probe_case_title_start_bpb']:10.4f} | {pr['probe_case_lower_mid_bpb']:8.4f} | "
                f"{pr['probe_spelling_char_bpb']:10.4f} | {pr['probe_code_edit_bpb']:8.4f}"
            )

    plot_path = run_dir / "summary_curves.png"
    plot_curves(runs, plot_path)

    summary = {
        "common_bytes": common_bytes,
        "common_non_emb_flops": common_ne_flops,
        "common_total_flops": common_tot_flops,
        "iso_byte": tbl_bytes,
        "iso_non_emb_flop_wsd_plateau": tbl_ne_plat,
        "iso_non_emb_flop": tbl_ne,
        "iso_total_flop": tbl_tot,
        "probes": {a: runs[a]["probes"] for a in runs},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved plots -> {plot_path}")
    print(f"Saved summary -> {run_dir / 'summary.json'}")


if __name__ == "__main__":
    main()

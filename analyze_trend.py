"""
5-Arm, 3-Scale Tokenizer Trend & Pareto Latency Analyzer (25M -> 85M -> 200M).

Generates:
  - Exact post-cooldown Iso-FLOP & Iso-Byte tables (mean ± std across seeds) for all 5 arms:
      0: std_gpt4   (cl100k regex)
      1: std_o200k  (modern GPT-4o o200k regex)
      2: std_clean  (Trick 1: un-glued punct, 100% static)
      3: fac_nocap  (Trick 1 + Claude-style <S>...<E> free spaces)
      4: fac_w_only (Trick 1 + Single-Marker <W> free spaces)
  - Downstream benchmark table (ARC-Easy, HellaSwag, OpenBookQA, LAMBADA BPB, CUTE, Code-ID, Arith)
  - Vector PDF & PNG publication figures:
      - trend_curves.{png,pdf} (2x2 ΔBPB vs Compute across 3 scales)
      - pareto_latency.{png,pdf} (Quality vs UTF-8 Inference Speed Pareto)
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

from scale_trend_tokenizers import TREND_ARMS

SCALE_ORDER = ("25m", "85m", "155m", "200m")
SCALE_LABELS = {
    "25m": "25M / 1.0 GB",
    "85m": "85M / 2.5 GB",
    "155m": "155M / 5.0 GB",
    "200m": "200M / 4.5 GB",
}
ARM_COLORS = {
    "std_gpt4": "#1f77b4",
    "std_o200k": "#d62728",
    "std_clean": "#ff7f0e",
    "fac_nocap": "#9467bd",
    "fac_w_only": "#2ca02c",
}
ARM_MARKERS = {
    "std_gpt4": "s",
    "std_o200k": "^",
    "std_clean": "D",
    "fac_nocap": "v",
    "fac_w_only": "o",
}
ARM_LABELS = {
    "std_gpt4": "0: GPT-4 (cl100k)",
    "std_o200k": "1: GPT-4o (o200k)",
    "std_clean": "2: Clean Regex (static)",
    "fac_nocap": "3: Dual-Marker <S>/<E>",
    "fac_w_only": "4: Single-Marker <W> (ours)",
}


def fmt_ms(vals: list[float]) -> str:
    if not vals:
        return "    n/a    "
    if len(vals) == 1:
        return f"  {vals[0]:.4f}   "
    return f"{np.mean(vals):.4f}±{np.std(vals, ddof=1):.4f}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=str, required=True)
    p.add_argument("--meta-path", type=str, default=None)
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    by_scale_arm: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for sub in sorted(run_dir.iterdir()):
        if not sub.is_dir() or not (sub / "iso_flop_result.json").exists():
            continue
        if not (sub / "iso_byte_result.json").exists():
            continue
        cfg = json.loads((sub / "config.json").read_text())
        ds_p = sub / "downstream_result.json"
        rec = {
            "name": sub.name,
            "cfg": cfg,
            "iso_flop": json.loads((sub / "iso_flop_result.json").read_text()),
            "iso_byte": json.loads((sub / "iso_byte_result.json").read_text()),
            "downstream": json.loads(ds_p.read_text()) if ds_p.exists() else None,
        }
        by_scale_arm[(cfg["model"], cfg["arm"])].append(rec)

    summary: dict = {"scales": {}, "downstream": {}}

    for axis in ("iso_flop", "iso_byte"):
        print(f"\n================ {axis.upper()} (Exact Post-Cooldown, lower BPB = better) ================")
        for sc in SCALE_ORDER:
            present = [a for a in TREND_ARMS if by_scale_arm[(sc, a)]]
            if not present:
                continue
            print(f"\n--- Scale: {SCALE_LABELS[sc]} ---")
            hdr = f"{'Arm':11s} | {'n':>2s} | {'Weighted':>13s} | {'English':>13s} | {'Code(Snake)':>13s} | {'Code(Camel)':>13s} | {'Multilingual':>13s}"
            print(hdr)
            print("-" * len(hdr))
            sc_dict = summary["scales"].setdefault(sc, {}).setdefault(axis, {})
            for arm in present:
                recs = by_scale_arm[(sc, arm)]
                vals = {
                    k: [r[axis][k] for r in recs]
                    for k in ("bpb_weighted", "bpb_english", "bpb_code_snake", "bpb_code_camel", "bpb_code", "bpb_multilingual")
                }
                flops = float(np.mean([r[axis]["non_emb_flops"] for r in recs]))
                sc_dict[arm] = {
                    "n": len(recs),
                    "non_emb_flops": flops,
                    **{k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0} for k, v in vals.items()},
                }
                print(
                    f"{arm:11s} | {len(recs):2d} | {fmt_ms(vals['bpb_weighted'])} | {fmt_ms(vals['bpb_english'])} | "
                    f"{fmt_ms(vals['bpb_code_snake'])} | {fmt_ms(vals['bpb_code_camel'])} | {fmt_ms(vals['bpb_multilingual'])}"
                )
            if "std_gpt4" in sc_dict and "std_clean" in sc_dict:
                print("  Deltas (negative = better):")
                for dom_lbl, dk in [("Weighted", "bpb_weighted"), ("English", "bpb_english"), ("Snake", "bpb_code_snake"), ("Camel", "bpb_code_camel"), ("Multi", "bpb_multilingual")]:
                    parts = []
                    if "std_o200k" in sc_dict:
                        parts.append(f"o200k-GPT4={sc_dict['std_o200k'][dk]['mean'] - sc_dict['std_gpt4'][dk]['mean']:+.4f}")
                    parts.append(f"Clean-GPT4={sc_dict['std_clean'][dk]['mean'] - sc_dict['std_gpt4'][dk]['mean']:+.4f}")
                    if "fac_nocap" in sc_dict:
                        parts.append(f"FacSE-Clean={sc_dict['fac_nocap'][dk]['mean'] - sc_dict['std_clean'][dk]['mean']:+.4f}")
                    if "fac_w_only" in sc_dict:
                        parts.append(f"FacW-Clean={sc_dict['fac_w_only'][dk]['mean'] - sc_dict['std_clean'][dk]['mean']:+.4f}")
                        parts.append(f"FacW-GPT4={sc_dict['fac_w_only'][dk]['mean'] - sc_dict['std_gpt4'][dk]['mean']:+.4f}")
                    print(f"    {dom_lbl:8s}: " + " | ".join(parts))

    # Downstream table (for any scale with downstream_result.json)
    ds_rows = []
    for sc in SCALE_ORDER:
        for arm in TREND_ARMS:
            for r in by_scale_arm[(sc, arm)]:
                if r["downstream"]:
                    ds_rows.append((sc, arm, r["downstream"], r["iso_byte"]))
                    summary["downstream"].setdefault(sc, {})[arm] = r["downstream"]
    if ds_rows:
        print("\n================ DOWNSTREAM BENCHMARKS & GPU THROUGHPUT ================")
        hdr = f"{'Scale':5s} {'Arm':11s} | {'ARC-E':>6s} {'HSwag':>6s} {'OBQA':>6s} {'LAMB(bpb)':>9s} | {'CUTE':>6s} {'ID-Snk':>6s} {'ID-Cam':>6s} {'Arith':>6s} | {'bs16 tok/s':>10s}"
        print(hdr)
        print("-" * len(hdr))
        for sc, arm, d, _ in ds_rows:
            print(
                f"{sc:5s} {arm:11s} | {100*d['arc_easy_acc']:5.1f}% {100*d['hellaswag_acc']:5.1f}% {100*d['openbookqa_acc']:5.1f}% {d['lambada_bpb']:9.4f} | "
                f"{100*d['cute_char_access_acc']:5.1f}% {100*d['code_id_snake_acc']:5.1f}% {100*d['code_id_camel_acc']:5.1f}% {100*d['arith_3digit_acc']:5.1f}% | "
                f"{d['throughput']['bs16_tok_per_sec']:10.0f}"
            )

    # Plot 1: 2x2 ΔBPB vs Non-Emb FLOPs (Iso-FLOP relative to GPT-4 baseline, negative = better!)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=160)
    panels = [
        ("bpb_english", "English Prose: ΔBPB vs. GPT-4 Baseline (Iso-FLOP)"),
        ("bpb_multilingual", "8-Script Multilingual: ΔBPB vs. GPT-4 Baseline (Iso-FLOP)"),
        ("bpb_code_snake", "snake_case Code (Py/Rust/C++): ΔBPB vs. GPT-4 (Iso-FLOP)"),
        ("bpb_code_camel", "camelCase Code (JS/TS/Java/Go): ΔBPB vs. GPT-4 (Iso-FLOP)"),
    ]
    for ax, (dk, title) in zip(axes.flat, panels):
        ax.axhline(0.0, color=ARM_COLORS["std_gpt4"], linestyle="--", linewidth=1.4, label=ARM_LABELS["std_gpt4"] + " = 0")
        for arm in ("std_o200k", "std_clean", "fac_nocap", "fac_w_only"):
            xs, ys, errs = [], [], []
            for sc in SCALE_ORDER:
                d = summary["scales"].get(sc, {}).get("iso_flop", {})
                if arm in d and "std_gpt4" in d:
                    xs.append(d[arm]["non_emb_flops"])
                    ys.append(d[arm][dk]["mean"] - d["std_gpt4"][dk]["mean"])
                    errs.append(d[arm][dk]["std"])
            if xs:
                ax.errorbar(
                    xs, ys, yerr=errs if any(e > 0 for e in errs) else None,
                    marker=ARM_MARKERS[arm], markersize=8, linewidth=2.3, capsize=4,
                    color=ARM_COLORS[arm], label=ARM_LABELS[arm],
                )
        ax.set_xscale("log")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Training Compute (Non-Emb FLOPs, log scale)")
        ax.set_ylabel("ΔBPB vs. GPT-4 (negative = better)")
        ax.grid(True, alpha=0.28)
        ax.legend(fontsize=8.2, loc="best")

    present_scales = [sc for sc in SCALE_ORDER if sc in summary["scales"]]
    scale_tag = " → ".join(s.upper() for s in present_scales)
    fig.suptitle(f"Multi-Scale Tokenizer Decomposition ({scale_tag}, V=65,536, Exact Post-Cooldown Iso-FLOP)", fontsize=13.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(run_dir / "trend_curves.png")
    fig.savefig(run_dir / "trend_curves.pdf")
    plt.close(fig)

    # Plot 2: Quality vs Architecture-Invariant UTF-8 Decode Efficiency (Bytes/Token) Pareto
    # All 5 arms share identical 200M transformer architecture & V=65,536, so tok/s on identical
    # hardware is invariant; plotting exact UTF-8 bytes/token avoids cross-GPU (NVL vs SXM5) skew.
    meta_path = Path(args.meta_path) if args.meta_path else (run_dir.parent.parent / "data" / "trend_full" / "dataset_meta.json")
    if ds_rows and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        fert = meta.get("val_fertility", {})
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=160)
        for sc, arm, d, ib in ds_rows:
            if arm not in fert:
                continue
            eng_bpt = fert[arm]["english"]["bytes_per_token"]
            code_bpt = 0.5 * (fert[arm]["code_snake"]["bytes_per_token"] + fert[arm]["code_camel"]["bytes_per_token"])
            ax1.scatter([eng_bpt], [ib["bpb_english"]], s=130, color=ARM_COLORS[arm], marker=ARM_MARKERS[arm], label=ARM_LABELS[arm], zorder=4)
            ax2.scatter([code_bpt], [ib["bpb_code"]], s=130, color=ARM_COLORS[arm], marker=ARM_MARKERS[arm], label=ARM_LABELS[arm], zorder=4)
        for ax, ttl in [(ax1, "English Prose: Quality vs. Decode Efficiency (200M)"), (ax2, "Multi-Lang Code: Quality vs. Decode Efficiency (200M)")]:
            ax.set_title(ttl, fontsize=11, fontweight="bold")
            ax.set_xlabel("UTF-8 Bytes / Token (higher = faster decode & more context)")
            ax.set_ylabel("Iso-Byte Validation BPB (lower = better)")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8.2, loc="best")
        fig.tight_layout()
        fig.savefig(run_dir / "pareto_latency.png")
        fig.savefig(run_dir / "pareto_latency.pdf")
        plt.close(fig)

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {run_dir / 'trend_curves.{png,pdf}'} and {run_dir / 'summary.json'}")


if __name__ == "__main__":
    main()

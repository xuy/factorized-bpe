"""Render the core comparisons from summary.json."""

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

BASE = Path(__file__).resolve().parent
d = json.loads((BASE / "summary.json").read_text())
navy = "#172e45"
teal = "#007568"
orange = "#bf521c"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": navy,
        "axes.labelcolor": navy,
        "xtick.color": navy,
        "ytick.color": navy,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#bbcad1",
    }
)
fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.65), gridspec_kw={"wspace": 0.39})
fig.subplots_adjust(left=0.064, right=0.98, bottom=0.23, top=0.72)
fig.text(
    0.026,
    0.913,
    "Token boundaries help retrieval. Does that transfer to code?",
    size=18,
    weight="bold",
)
fig.text(
    0.026,
    0.842,
    "Scratch training changes the vocabulary. The two Qwen tests change only the input token IDs for identical text.",
    size=11,
)
for i, (ax, title, subtitle) in enumerate(
    zip(
        axes,
        [
            "A   Scratch training",
            "B   Changed-prefix recall",
            "C   Natural code continuation",
        ],
        [
            "Code BPB saved vs glued BPE ↑",
            "Eight-way accuracy ↑",
            "Extra bits per native token ↓",
        ],
    )
):
    ax.set_title(title, loc="left", weight="bold", fontsize=12, pad=19)
    ax.text(0, 1.025, subtitle, transform=ax.transAxes, fontsize=9)
    ax.grid(axis="y", color="#e4ebee")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)
    ax.axhline(0, color="#99aab3", lw=0.7)
    if i == 0:
        for offset, arm, c, label in [
            (-0.17, "std_clean", teal, "Static clean"),
            (0.17, "fac_w_only", orange, "Single marker"),
        ]:
            arr = -np.array(
                [
                    d["scratch"][m][arm + "-std_gpt4"]
                    for m in ("scarce", "rich", "fixed")
                ]
            )
            ax.bar(
                np.arange(3) + offset,
                arr[:, 0],
                0.32,
                label=label,
                color=c,
                yerr=np.abs(arr[:, 1:] - arr[:, 0:1]).T[::-1],
                capsize=3,
                error_kw={"lw": 1},
            )
        ax.set_xticks(
            range(3),
            ["1.25% code\nSame bytes", "25% code\nSame bytes", "25% mix\nSame tokens"],
        )
        ax.set_ylim(0, 0.25)
    else:
        for mode, c, label in [
            ("native", navy, "Native"),
            ("clean", teal, "Prefix split"),
            ("internal", orange, "Internal split"),
        ]:
            if i == 2 and mode == "native":
                continue
            arr = np.array(
                [
                    d[s]["cross"][mode][0]
                    if i == 1
                    else d["natural-" + s][mode + "-native"][0]
                    for s in ("0.8B", "35B-A3B")
                ]
            )
            offset = (
                {"native": -0.19, "clean": 0, "internal": 0.19}
                if i == 1
                else {"clean": -0.10, "internal": 0.10}
            )[mode]
            ax.errorbar(
                np.arange(2) + offset,
                arr[:, 0],
                yerr=np.abs(arr[:, 1:] - arr[:, 0:1]).T,
                color=c,
                fmt="o",
                capsize=4,
                label=label,
                ms=7,
            )
        ax.set_xticks([0, 1], ["0.8B", "35B-A3B"])
        ax.set_xlim(-0.45, 1.45)
        if i == 1:
            ax.set_ylim(0.6, 1.03)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        frameon=False,
        ncol=3,
        fontsize=9,
        handlelength=1,
        columnspacing=1,
    )
fig.text(
    0.026,
    0.02,
    "95% paired bootstrap intervals over repositories or lookup tables. Panel A averages three seeds. Panel C scores the next eight tokens on 512 files.",
    size=9,
)
fig.savefig(BASE / "comparison.png", dpi=160)

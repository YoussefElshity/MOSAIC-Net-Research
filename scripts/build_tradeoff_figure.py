"""Average-versus-worst-case figure for the five-setting benchmark (fig_benchmark_tradeoff.pdf).

For each setting and method: x is the change in test CE relative to the anchor under random allocation,
y the change under the label-aware oracle (both x 1e-2, seed means, same numbers as Table 1). Points on
the dashed line y = x would have no allocation gap; the height above it is the gap.

    python -m scripts.build_tradeoff_figure --setting MosiG=<run> ... --overleaf paper
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.build_benchmark_tex import LABELS, SHORT  # noqa: E402

INK, MUTED, GREY = "#1f1f1f", "#6b6b6b", "#8c8c8c"
# Three hues at most in a scatter (validated slots 1-2 plus black for the reference); the four
# baselines share grey and differ by marker shape.
STYLE = [
    ("text_anchor", "Anchor", "o", INK),
    ("random_control", "Matched random", "s", "#257de0"),
    ("v2_robust", "Robust training", "D", "#f47230"),
    ("modality_dropout", "Modality dropout", "^", GREY),
    ("missmodal_tuned", "MissModal", "v", GREY),
    ("groupdro_tuned", "Group DRO", "P", GREY),
    ("impute_tuned", "Imputation", "X", GREY),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", action="append", required=True, help="CODE=run folder")
    parser.add_argument("--overleaf", required=True)
    args = parser.parse_args()
    settings = dict(item.split("=", 1) for item in args.setting)
    codes = [c for c in LABELS if c in settings]
    plt.rcParams.update({"font.size": 7, "font.family": "serif", "mathtext.fontset": "dejavuserif", "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    fig, axes = plt.subplots(1, len(codes), figsize=(6.9, 1.95))
    for ax, code in zip(axes, codes):
        means = pd.read_csv(Path(settings[code]) / "policy_per_seed.csv").groupby("model")[["random", "oracle"]].mean()
        anchor = means.loc["text_anchor", "random"]
        points = {m: (100 * (means.loc[m, "random"] - anchor), 100 * (means.loc[m, "oracle"] - anchor))
                  for m, *_ in STYLE}
        xs = [p[0] for p in points.values()]
        ys = [p[1] for p in points.values()]
        lo, hi = min(xs + ys), max(xs + ys)
        pad = 0.08 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], ls=(0, (3, 2)), color=GREY, lw=0.7, zorder=1)
        ax.axvline(0, color="#d9d9d9", lw=0.6, zorder=0)
        ax.axhline(0, color="#d9d9d9", lw=0.6, zorder=0)
        for model, label, marker, color in STYLE:
            x, y = points[model]
            ax.scatter(x, y, marker=marker, s=26 if marker != "X" else 30, color=color, edgecolor="white",
                       linewidth=0.6, label=label, zorder=3)
        ax.set_xlim(min(xs) - pad, max(xs) + pad)
        ax.set_ylim(min(0, min(ys)) - pad, max(ys) + pad)
        ax.set_title(SHORT[code].replace("--", "–"), color=INK, fontsize=7.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Oracle CE change\nvs anchor ($\\times10^{-2}$)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(STYLE), frameon=False, bbox_to_anchor=(0.5, 1.07),
               fontsize=6.8, handletextpad=0.3, columnspacing=1.1)
    fig.supxlabel("Random-allocation CE change vs anchor ($\\times10^{-2}$; left is better)", fontsize=7,
                  color=INK, y=0.02)
    fig.tight_layout(w_pad=0.8)
    out = Path(args.overleaf)
    fig.savefig(out / "fig_benchmark_tradeoff.pdf", bbox_inches="tight")
    fig.savefig(out / "fig_benchmark_tradeoff.png", dpi=220, bbox_inches="tight")
    print("wrote fig_benchmark_tradeoff")


if __name__ == "__main__":
    main()

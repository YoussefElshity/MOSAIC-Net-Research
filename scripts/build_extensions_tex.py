"""Paper assets for the exploratory allocation analyses (held-out-log adversaries, proxies, sweep, accuracy).

Reads heldout_adversaries.json, heldout_per_seed.csv, heldout_sweep.json and analysis.json per setting
and writes generated_extension_macros.tex, generated_accuracy_table.tex and fig_exploitability.pdf.

    python -m scripts.build_extensions_tex --setting MosiG=<run> ... --overleaf paper
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.build_benchmark_tex import LABELS, METHODS, SHORT, fmt  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"  # validated categorical slots 1 and 2 (light surface)
INK, MUTED = "#1f1f1f", "#6b6b6b"
FUSION = ["random_control", "v2_robust", "modality_dropout", "missmodal_tuned", "groupdro_tuned", "impute_tuned"]
TAGS = "ABCDEFGH"
HEURISTICS = ["length_forward", "length_reverse", "uncertainty_forward", "uncertainty_reverse"]
PROXY_SHORT = {"RoBERTa LR": "Rob", "GloVe LR": "Glove", "GloVe+RoBERTa LR": "GloveRob", "BERT LR": "Bert",
               "BERT+RoBERTa LR": "BertRob", "zero-shot RoBERTa": "Zs", "chest": "Chest",
               "chest+ankle": "ChestAnkle", "chest+arm": "ChestArm", "all sensors": "All"}


def pct(x):
    text = f"{100 * x:.0f}"
    return "0" if text == "-0" else text.replace("-", "$-$")


def cluster_p(stat):
    floor = 1 / stat["resamples"]
    return f"$<${floor:.3f}".lstrip("0") if stat["p_two_sided"] < floor else f"{stat['p_two_sided']:.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", action="append", required=True, help="CODE=run folder")
    parser.add_argument("--overleaf", required=True)
    args = parser.parse_args()
    settings = dict(item.split("=", 1) for item in args.setting)
    codes = [c for c in LABELS if c in settings]
    shorts = {m: sh for m, sh, _ in METHODS}
    macros, panels, table_rows, share_rows = {}, [], [], []
    heuristic_shares, curve_fit, curve_fit_pa = [], [], []  # best heuristic share per (setting, model); (real, curve)
    for code in codes:
        folder = Path(settings[code])
        held = json.loads((folder / "heldout_adversaries.json").read_text())
        sweep = json.loads((folder / "heldout_sweep.json").read_text())["strengths"]
        per_seed = pd.read_csv(folder / "heldout_per_seed.csv")
        main_rows = per_seed[per_seed.proxy.isna()]
        models = held["models"]
        macros[f"paAvg{code}"] = pct(np.mean([models[m]["PA"]["share"] for m in FUSION]))
        macros[f"paSelfAvg{code}"] = pct(np.mean([models[m]["PA-"]["share"] for m in FUSION]))
        macros[f"heldCert{code}"] = f"{100 * held['certified_share']:.1f}"
        macros[f"heldN{code}"] = str(held["heldout_clips"])
        for model in FUSION:
            sh = shorts[model]
            entry = models[model]
            macros[f"pa{code}{sh}"] = pct(entry["PA"]["share"])
            macros[f"paSelf{code}{sh}"] = pct(entry["PA-"]["share"])
            for pol, tag in (("PA", "Gap"), ("PA-", "SelfGap"), ("PA_err", "ErrGap"), ("oracle_err", "WorstGap")):
                stat = held["cluster"][f"{model}|{pol}"]
                scale = 1.0 if stat["metric"] == "ce" else 100.0
                macros[f"pa{code}{sh}{tag}"] = fmt(stat["point"]) if scale == 1 else f"{scale * stat['point']:.1f}"
                macros[f"pa{code}{sh}{tag}P"] = cluster_p(stat)
            macros[f"pa{code}{sh}Seeds"] = str(entry["PA"]["seed"]["positive"])
            for pol, tag in (("random", "Rand"), ("PA", "Pa"), ("PA_err", "PaErr"), ("WB_err", "WbErr"),
                             ("oracle_err", "Worst"), ("oracle", "Orc")):
                macros[f"acc{code}{sh}{tag}"] = f"{100 * entry[pol]['acc']:.1f}"
                macros[f"fone{code}{sh}{tag}"] = f"{100 * entry[pol]['f1']:.1f}"
        for p in held["proxies"]:
            tag = PROXY_SHORT[p["name"]]
            macros[f"proxyInfo{code}{tag}"] = f"{max(0.0, p['info_nats']):.3f}"
            macros[f"proxyWb{code}{tag}"] = pct(p["proxy_WB"])
            macros[f"proxyPa{code}{tag}"] = pct(p["proxy_PA"])
        for i, point in enumerate(sweep):
            macros[f"sweepK{code}{TAGS[i]}"] = f"{point['k']:g}"
            macros[f"sweepInfo{code}{TAGS[i]}"] = f"{max(0.0, point['info_nats']):.2f}"
            macros[f"sweepWb{code}{TAGS[i]}"] = pct(point["wb_share"])
            macros[f"sweepPa{code}{TAGS[i]}"] = pct(point["pa_share"])
        panels.append((code, sweep, held["proxies"]))
        policy = pd.read_csv(folder / "policy_per_seed.csv").groupby("model").mean(numeric_only=True).loc[FUSION]
        gap_ce = policy["oracle"] - policy["random"]
        heuristic_shares += list(pd.concat([(policy[h] - policy["random"]) / gap_ce for h in HEURISTICS], axis=1)
                                 .max(axis=1))
        order = np.argsort([point["info_nats"] for point in sweep])
        curve_x = np.array([sweep[i]["info_nats"] for i in order])
        curve_y = np.array([sweep[i]["wb_share"] for i in order])
        curve_pa = np.array([sweep[i]["pa_share"] for i in order])
        curve_fit += [(p["proxy_WB"], float(np.interp(p["info_nats"], curve_x, curve_y))) for p in held["proxies"]]
        curve_fit_pa += [(p["proxy_PA"], float(np.interp(p["info_nats"], curve_x, curve_pa)))
                         for p in held["proxies"] if p["pre_allocation"]]
        analysis = json.loads((folder / "analysis.json").read_text())
        for i, (model, sh, label) in enumerate(m for m in METHODS if m[0] in FUSION):
            e = models[model]
            gap = e["oracle"]["ce"] - e["random"]["ce"]
            first = SHORT[code] if i == 0 else ""
            share_rows.append(f"{first} & {label} & {gap:.4f} & {pct(analysis['exploitable_fraction_A2'][model])} & "
                              f"{pct(e['PA']['share'])} & {pct(e['PA-']['share'])} & {cluster_p(held['cluster'][f'{model}|PA'])}\\\\")
        if code != codes[-1]:
            share_rows.append(r"\addlinespace[2pt]")
        for model, label in (("random_control", "Matched"), ("v2_robust", "Robust")):
            e = models[model]
            cells = [f"{100 * e[pol]['acc']:.1f}" for pol in ("random", "PA", "PA_err", "WB_err", "oracle_err")]
            cells += [f"{100 * e[pol]['f1']:.1f}" for pol in ("random", "oracle_err")]
            first = SHORT[code] if model == "random_control" else ""
            table_rows.append(f"{first} & {label} & " + " & ".join(cells) + r"\\")
        if code != codes[-1]:
            table_rows.append(r"\addlinespace[2pt]")
    macros["sweepWbMaxA"] = pct(max(p[1][0]["wb_share"] for p in panels))
    macros["sweepPaMaxA"] = pct(max(p[1][0]["pa_share"] for p in panels))
    macros["heurMax"] = pct(max(heuristic_shares))
    for prefix, pairs in (("curve", curve_fit), ("curvePa", curve_fit_pa)):
        real, predicted = np.array(pairs).T
        macros[f"{prefix}N"] = str(len(real))
        macros[f"{prefix}Mae"] = pct(np.mean(np.abs(real - predicted)))
        macros[f"{prefix}MaxErr"] = pct(np.max(np.abs(real - predicted)))
        macros[f"{prefix}Rtwo"] = f"{1 - np.sum((real - predicted) ** 2) / np.sum((real - real.mean()) ** 2):.2f}"

    out = Path(args.overleaf)
    header = ["% Generated by scripts/build_extensions_tex.py. Do not edit by hand."]
    header += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
    (out / "generated_extension_macros.tex").write_text("\n".join(header) + "\n", encoding="utf-8")

    table = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{llrrrrrrr}", r"\toprule",
             r" & & \multicolumn{5}{c}{Accuracy (\%)} & \multicolumn{2}{c}{Macro-F1 (\%)}\\",
             r"\cmidrule(lr){3-7}\cmidrule(lr){8-9}",
             r"Setting & Model & Rand & PA & PA$_{\mathrm{err}}$ & WB$_{\mathrm{err}}$ & Worst & Rand & Worst\\",
             r"\midrule", *table_rows, r"\bottomrule", r"\end{tabular}",
             r"\caption{What allocation costs in decisions (means over 10 test seeds). PA maximises predicted "
             r"cross-entropy; PA$_{\mathrm{err}}$ and WB$_{\mathrm{err}}$ maximise predicted and expected "
             r"misclassifications; Worst is the label-aware allocation with the most errors.}",
             r"\label{tab:accuracy}", r"\end{table}"]
    (out / "generated_accuracy_table.tex").write_text("\n".join(table) + "\n", encoding="utf-8")
    shares = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
              r"\begin{tabular}{llrrrrr}", r"\toprule",
              r"Setting & Method & Oracle gap & WB & PA & PA-self & PA $p$\\", r"\midrule", *share_rows,
              r"\bottomrule", r"\end{tabular}",
              r"\caption{Share of each method's oracle gap (oracle minus random CE, seed means) realised by the "
              r"preregistered white-box adversary (WB) and by the pre-allocation adversary learned from held-out "
              r"logs with (PA) and without (PA-self) the allocator's own proxy. PA $p$: two-sided cluster "
              r"bootstrap of PA minus random CE (2000 resamples, assignments fixed).}",
              r"\label{tab:shares}", r"\end{table}"]
    (out / "generated_shares_table.tex").write_text("\n".join(shares) + "\n", encoding="utf-8")

    plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    fig, axes = plt.subplots(1, len(panels), figsize=(6.9, 2.0), sharey=True)
    for ax, (code, sweep, proxies) in zip(np.atleast_1d(axes), panels):
        x = [max(0.0, p["info_nats"]) for p in sweep]
        ax.plot(x, [p["wb_share"] for p in sweep], color=BLUE, lw=1.4, label="White-box, synthetic proxy")
        ax.plot(x, [p["pa_share"] for p in sweep], color=ORANGE, lw=1.4, label="Pre-allocation, synthetic proxy")
        px = [max(0.0, p["info_nats"]) for p in proxies]
        ax.plot(px, [p["proxy_WB"] for p in proxies], ls="none", marker="D", ms=4.6, color=BLUE, mec="white",
                mew=0.7, label="White-box, real proxy")
        legal = [p for p in proxies if p["pre_allocation"]]
        ax.plot([max(0.0, p["info_nats"]) for p in legal], [p["proxy_PA"] for p in legal], ls="none",
                marker="s", ms=4.6, color=ORANGE, mec="white", mew=0.7, label="Pre-allocation, real proxy")
        ax.set_title(SHORT[code].replace("--", "–"), color=INK, fontsize=7.5)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlim(-0.02, max(x) * 1.06)
        ax.grid(axis="y", color="#e6e6e6", lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    first = np.atleast_1d(axes)[0]
    first.set_ylabel("Share of oracle gap")
    first.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    handles, labels = first.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.06),
               fontsize=6.8, handlelength=1.8)
    fig.supxlabel("Proxy information beyond the anchor (nats)", fontsize=7, color=INK, y=0.02)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(out / "fig_exploitability.pdf", bbox_inches="tight")
    fig.savefig(out / "fig_exploitability.png", dpi=220, bbox_inches="tight")
    print(f"{len(macros)} macros, figure with {len(panels)} panels")


if __name__ == "__main__":
    main()

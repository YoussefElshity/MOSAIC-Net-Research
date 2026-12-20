"""LaTeX macros and tables for the allocation-robustness benchmark (paper v3).

Reads analysis.json / policy_per_seed.csv from scripts/analyze_benchmark.py for each setting and
writes generated_benchmark.tex (macros, main table, exploitability table, confirmatory tests) and
generated_benchmark_appendix.tex (per-setting selections and baseline choices) to the Overleaf
folder.

    python -m scripts.build_benchmark_tex --setting MosiG=output/benchmark_v3/<run> ... \
        --overleaf ../MOSAIC-Net-Overleaf
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = [
    ("text_anchor", "Anchor", "Text anchor"),
    ("modality_dropout", "Dropout", "Modality dropout"),
    ("random_control", "Matched", "Matched random"),
    ("v2_robust", "Robust", "Robust training"),
    ("missmodal_tuned", "Missmodal", "MissModal"),
    ("groupdro_tuned", "Groupdro", "Group DRO"),
    ("impute_tuned", "Impute", "Imputation"),
]
POLICIES = [("random", "Rand"), ("A2", "Adv"), ("oracle", "Orc")]
SHORT = {"MosiG": "MOSI--GloVe", "MosiR": "MOSI--RoBERTa", "MoseiB": "MOSEI--BERT",
         "MoseiR": "MOSEI--RoBERTa", "Mhealth": "MHEALTH"}
LABELS = {"MosiG": ("CMU-MOSI", "GloVe"), "MosiR": ("CMU-MOSI", "RoBERTa"),
          "MoseiB": ("CMU-MOSEI", "BERT"), "MoseiR": ("CMU-MOSEI", "RoBERTa"),
          "Mhealth": ("MHEALTH", "chest")}
PRIMARY = ("MoseiB", "MoseiR")


def fmt(x, digits=4):
    return f"{x:.{digits}f}"


def signed(x, digits=1):
    return f"{x:+.{digits}f}".replace("-", "$-$")


def pval(p):
    return r"$<$0.002" if p < 0.002 else f"{p:.3f}"


def floor_p(stat):
    """Bootstrap p-value floored at the resolution 2/R of its resamples."""
    return max(stat["p_two_sided"], 2 / stat["resamples"])


def pstat(stat):
    """Display a bootstrap p-value; below the resolution it reads as an upper bound."""
    floor = 2 / stat["resamples"]
    return rf"$<${floor:.3f}" if stat["p_two_sided"] < floor else f"{stat['p_two_sided']:.3f}"


def holm(pvalues, family=None):
    """Holm step-down; a family larger than the tests run counts the missing tests (conservative)."""
    family = family or len(pvalues)
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (family - rank) * pvalues[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", action="append", required=True, help="CODE=run folder")
    parser.add_argument("--overleaf", required=True)
    args = parser.parse_args()
    settings = dict(item.split("=", 1) for item in args.setting)
    macros, data = {}, {}
    for code, folder in settings.items():
        folder = Path(folder)
        analysis = json.loads((folder / "analysis.json").read_text())
        per_seed = pd.read_csv(folder / "policy_per_seed.csv")
        data[code] = (analysis, per_seed)
        means = per_seed.groupby("model")[[p for p, _ in POLICIES]].mean()
        anchor = means.loc["text_anchor", "random"]
        macros[f"ce{code}AnchorRand"] = fmt(anchor)
        macros[f"clusters{code}"] = str(analysis["clusters"])
        boot = analysis.get("bootstrap") or {}
        share = boot.get("certified_share")
        macros[f"bootCert{code}"] = f"{100 * share:.1f}" if share is not None else "--"
        for model, short, _ in METHODS:
            for policy, tag in POLICIES:
                macros[f"ce{code}{short}{tag}"] = fmt(means.loc[model, policy])
                macros[f"d{code}{short}{tag}"] = signed(100 * (means.loc[model, policy] - anchor), 2)
            if model == "text_anchor":
                continue
            frac = analysis["exploitable_fraction_A2"][model]
            macros[f"frac{code}{short}"] = f"{100 * frac:.0f}" if frac is not None else "--"
            gap = means.loc[model, "oracle"] - means.loc[model, "random"]
            macros[f"gap{code}{short}"] = fmt(gap)
            exploit = analysis["cluster"][f"{model}|A2_minus_random"]
            macros[f"exp{code}{short}"] = fmt(exploit["point"])
            macros[f"exp{code}{short}Low"], macros[f"exp{code}{short}High"] = (fmt(v) for v in exploit["ci95"])
            macros[f"exp{code}{short}P"] = pstat(exploit)
            seed = analysis["seed"][f"{model}|A2_minus_random"]
            macros[f"exp{code}{short}Seeds"] = str(seed["positive"])
        for tag, key in (("Orc", "E2|oracle"), ("Adv", "E2|A2")):
            c = analysis["cluster"][key]
            macros[f"etwo{code}{tag}"] = fmt(c["point"])
            macros[f"etwo{code}{tag}Low"], macros[f"etwo{code}{tag}High"] = (fmt(v) for v in c["ci95"])
            macros[f"etwo{code}{tag}P"] = pstat(c)
        seed_e2 = analysis["seed"]["E2_conservative|oracle"]
        macros[f"etwo{code}OrcSeeds"] = str(seed_e2["positive"])
        macros[f"etwo{code}OrcSignP"] = pval(seed_e2["signflip_p_two_sided"])
        share = lambda model, col: (per_seed.groupby("model")[col].mean()[model] - means.loc[model, "random"]) / (
            means.loc[model, "oracle"] - means.loc[model, "random"])
        macros[f"fracAone{code}Matched"] = f"{100 * share('random_control', 'A1'):.0f}"
        heuristics = ["length_forward", "length_reverse", "uncertainty_forward", "uncertainty_reverse"]
        macros[f"heur{code}Matched"] = f"{100 * max(share('random_control', h) for h in heuristics):.0f}"
        fusion = [m for m, _, _ in METHODS[1:]]
        macros[f"fracAvg{code}"] = f"{100 * np.mean([analysis['exploitable_fraction_A2'][m] for m in fusion]):.0f}"
        runs = [Path(r) for r in analysis["setting"].get("runs", [folder])]
        correct, total = 0.0, 0
        for r in runs:
            npz = np.load(r / "test_logits.npz")
            y = npz["labels"].astype(int)
            seeds = analysis["setting"]["seeds"]
            correct += sum((npz[f"text_anchor__{s}"][:, 0].argmax(-1) == y).mean() for s in seeds) / len(seeds) * len(y)
            total += len(y)
        macros[f"acc{code}Anchor"] = f"{100 * correct / total:.1f}"
        macros[f"n{code}"] = str(total)
        gap_m = means.loc["random_control", "oracle"] - means.loc["random_control", "random"]
        gap_r = means.loc["v2_robust", "oracle"] - means.loc["v2_robust", "random"]
        macros[f"closed{code}"] = f"{100 * (1 - gap_r / gap_m):.0f}"

    # Main table: change in CE versus the text anchor (x 100) under random, A2 and oracle allocation.
    codes = [c for c in LABELS if c in settings]
    head = " & ".join(rf"\multicolumn{{3}}{{c}}{{{SHORT[c]}}}" for c in codes)
    rules = "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(codes)))
    lines = [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.2pt}",
             r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l" + "rrr" * len(codes) + "}", r"\toprule",
             rf" & {head}\\", rules,
             "Method & " + " & ".join(["Rand", "A2", "Orac"] * len(codes)) + r"\\", r"\midrule"]
    lines.append("Anchor CE & " + " & ".join(
        rf"\multicolumn{{3}}{{c}}{{{fmt(data[c][1].groupby('model')['random'].mean()['text_anchor'])}}}" for c in codes) + r"\\")
    lines.append(r"\midrule")
    for model, short, label in METHODS[1:]:
        cells = []
        for c in codes:
            analysis = data[c][0]
            for policy, tag in POLICIES:
                value = macros[f"d{c}{short}{tag}"]
                stat = analysis["cluster"][f"{model}|{policy}_minus_anchor"]
                mark = r"^{\ast}" if stat["p_two_sided"] < 0.05 else ""
                cells.append(f"${value.replace('$', '')}{mark}$")
        lines.append(f"{label} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}}",
              r"\caption{Change in test cross-entropy relative to each setting's anchor ($\times10^{-2}$; negative is "
              r"better) at 50\% audio and video availability, under random allocation (Rand), the label-free "
              r"independent-proxy adversary (A2) and the label-aware oracle (Orac). Means over 10 paired "
              r"seeds; $^{\ast}$: video- or participant-cluster bootstrap $p<0.05$. MOSI test folds were examined "
              r"during development (exploratory); MOSEI is confirmatory; MHEALTH pools five participant folds.}",
              r"\label{tab:bench}", r"\end{table*}"]
    main_table = "\n".join(lines)

    # Exploitability table.
    rows = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular}{llrrrr}", r"\toprule",
            r"Setting & Model & Oracle gap & A2 gap & A2 share & cluster $p$\\", r"\midrule"]
    for c in codes:
        analysis, per_seed = data[c]
        for model, short, label in ((METHODS[2]), (METHODS[3])):
            name = "Matched random" if model == "random_control" else "Robust"
            first = SHORT[c] if model == "random_control" else ""
            rows.append(f"{first} & {name} & {macros[f'gap{c}{short}']} & {macros[f'exp{c}{short}']} & "
                        f"{macros[f'frac{c}{short}']}\\% & {macros[f'exp{c}{short}P']}\\\\")
    rows += [r"\bottomrule", r"\end{tabular}",
             r"\caption{How much of the label-aware allocation gap a label-free adversary realises. Oracle gap: "
             r"oracle minus random CE (seed means). A2 gap: A2 minus random CE on seed-averaged losses, with its "
             r"two-sided cluster-bootstrap $p$ (1000 resamples, assignments re-solved). A2 share: A2 gap as a "
             r"percentage of the oracle gap.}", r"\label{tab:exploit}", r"\end{table}"]
    exploit_table = "\n".join(rows)

    # Confirmatory tests (Holm over six).
    tests = []
    for c in PRIMARY:
        if c not in data:
            continue
        analysis = data[c][0]
        for model, label in (("random_control", "E1: A2 $>$ random, matched"), ("v2_robust", "E1: A2 $>$ random, robust")):
            tests.append((c, label, analysis["cluster"][f"{model}|A2_minus_random"]))
        tests.append((c, "E2: robust $<$ matched, oracle", analysis["cluster"]["E2|oracle"]))
    confirm = ""
    if tests:
        adjusted = holm(np.array([floor_p(t[2]) for t in tests]), family=3 * len(PRIMARY))
        missing = [SHORT[c] for c in PRIMARY if c not in data]
        note = (f" {', '.join(missing)} was stopped before all test seeds finished and is not analysed; "
                r"its three tests still count in the Holm family." if missing else "")
        resamples = tests[0][2]["resamples"]
        body = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
                r"\begin{tabular}{llrcrr}", r"\toprule",
                r"Setting & Endpoint & Estimate & 95\% CI & $p$ & Holm $p$\\", r"\midrule"]
        for (c, label, stat), adj in zip(tests, adjusted):
            body.append(f"{SHORT[c]} & {label} & {fmt(stat['point'])} & "
                        f"[{fmt(stat['ci95'][0])}, {fmt(stat['ci95'][1])}] & {pstat(stat)} & {pval(adj)}\\\\")
            macros[f"holm{c}{'Etwo' if 'E2' in label else ('EoneMatched' if 'matched' in label else 'EoneRobust')}"] = pval(adj)
        body += [r"\bottomrule", r"\end{tabular}",
                 r"\caption{Preregistered confirmatory endpoints on the never-examined CMU-MOSEI test fold. "
                 r"Estimates are CE differences on seed-averaged losses; intervals and $p$-values come from a "
                 f"source-video cluster bootstrap ({resamples} resamples) that re-solves every assignment. "
                 r"Holm correction over the six preregistered tests." + note + "}", r"\label{tab:confirm}", r"\end{table}"]
        confirm = "\n".join(body)

    out = Path(args.overleaf)
    header = ["% Generated by scripts/build_benchmark_tex.py. Do not edit by hand."]
    header += [rf"\newcommand{{\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
    (out / "generated_benchmark_macros.tex").write_text("\n".join(header) + "\n", encoding="utf-8")
    (out / "generated_benchmark_table.tex").write_text(main_table + "\n", encoding="utf-8")
    (out / "generated_exploit_table.tex").write_text(exploit_table + "\n", encoding="utf-8")
    (out / "generated_confirm_table.tex").write_text(confirm + "\n", encoding="utf-8")
    print(f"{len(macros)} macros for {', '.join(codes)}")


if __name__ == "__main__":
    main()

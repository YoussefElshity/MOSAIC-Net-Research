"""Generate report tables and paired comparisons from completed run artifacts."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from mosaic_v2.evaluation import paired_stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def values(run, label, field, family):
    with (run / "per_seed_results.csv").open(encoding="utf-8", newline="") as handle:
        return {int(row["seed"]): float(row[field]) for row in csv.DictReader(handle)
                if row["model"] == label and row.get("family", row.get("condition")) == family}


def pair(run, chosen, control):
    gains = values(run, chosen, "fusion_benefit", "random_0.5_0.5")
    lower = values(run, control, "worst_lower", "worst_0.5_0.5")
    upper = values(run, chosen, "worst_upper", "worst_0.5_0.5")
    return {"nominal": paired_stats(list(gains.values())),
            "robust": paired_stats([lower[seed] - upper[seed] for seed in sorted(gains)])}


def interval(bounds):
    return "$[" + ", ".join(f"{value:.4f}" for value in bounds) + "]$"


def table(run, rows, family):
    result = [r"\begin{center}\small", r"\begin{tabular}{lrrrr}",
              r"\toprule", r"Method & Ordinary CE & Worst CE & Ordinary acc. & Worst acc. \\",
              r"\midrule"]
    for title, label in rows:
        ordinary, worst = f"random_{family}", f"worst_{family}"
        scores = [mean(values(run, label, "cross_entropy", ordinary).values()),
                  mean(values(run, label, "cross_entropy", worst).values()),
                  mean(values(run, label, "accuracy", ordinary).values()) * 100,
                  mean(values(run, label, "accuracy", worst).values()) * 100]
        result.append(f"{title} & {scores[0]:.4f} & {scores[1]:.4f} & {scores[2]:.2f}\\% & {scores[3]:.2f}\\% \\\\")
    result.extend((r"\bottomrule", r"\end{tabular}", r"\end{center}"))
    return "\n".join(result)


def result_figure(run, caption, filename="fusion_tradeoff.png"):
    figure = (run / filename).as_posix()
    return ("\n\\begin{center}\n\\begin{minipage}{0.83\\linewidth}\\centering\n"
            f"\\includegraphics[width=\\linewidth]{{../{figure}}}\n"
            f"\\par\\medskip\\refstepcounter{{figure}}\\small Figure \\thefigure. {caption}\n"
            "\\end{minipage}\n\\end{center}\n")


def sensor_figure(run):
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for key, name in (("text_anchor", "Chest anchor"), ("modality_dropout", "Modality dropout"),
                      ("random_control", "Matched random"), ("v2_robust", "Selected robust")):
        x = mean(values(run, key, "fusion_benefit", "random_0.5_0.5").values())
        y = mean(values(run, key, "cross_entropy", "worst_0.5_0.5").values())
        ax.scatter(x, y, label=name)
    ax.axvline(0, color="gray", linewidth=1)
    ax.grid(alpha=.2)
    ax.set(xlabel="Nominal loss reduction versus the chest anchor", ylabel="Worst feasible cross-entropy",
           title="MHEALTH at 50% ankle and lower-arm availability")
    ax.legend()
    fig.savefig(run / "sensor_tradeoff.png", dpi=150)
    plt.close(fig)


def generate(v1, pilot, mhealth):
    v1_stats = load(v1.parent / "paired_statistics.json")
    selected = load(pilot / "goal_check.json")["statistics"]
    full = pair(pilot, "full_benefit_aware_robust", "full_benefit_aware_random")
    (pilot / "additional_paired_comparisons.json").write_text(
        json.dumps({"full_benefit_aware": full}, indent=2) + "\n", encoding="utf-8")
    rows = [
        ("Text anchor", "text_anchor"), ("Early fusion", "early_fusion"), ("Late fusion", "late_fusion"),
        ("Modality dropout", "modality_dropout"), ("V1-style random", "v1_style_random"),
        ("V1-style robust", "v1_style_robust"), ("Confidence gating", "confidence_gating"),
        ("CVaR", "cvar_fusion"), ("Independent adversarial", "independent_adversarial"),
        ("Marginal constrained", "marginal_constrained_fixed"),
        ("MissModal binary adaptation", "missmodal_binary_adaptation"),
        ("Selected matched random", "random_control"), ("Selected robust", "v2_robust"),
        ("Full benefit-aware random", "full_benefit_aware_random"),
        ("Full benefit-aware robust", "full_benefit_aware_robust"),
    ]
    first = v1_stats["conservative_worst_reduction_vs_mosaic_random"]
    gain, robust = selected["nominal"], selected["robust"]
    pieces = [
        r"\section{Measured outcomes}", r"\subsection{V1 reproduction}",
        "The preserved Kaggle notebook contains the original Tesla T4 results. "
        "The CPU replay completed 132 search fits and 40 final fits. "
        "Mean ordinary and worst cross-entropy agree with the Kaggle report to four decimals.",
        table(v1, [("Text anchor", "text_only"), ("Modality dropout", "modality_dropout"),
                   ("V1 random", "mosaic_random"), ("V1 robust", "mosaic_robust")], "50"),
        f"The mean paired worst-loss reduction was {first['mean']:.5f} "
        f"with a seed bootstrap interval {interval(first['ci95'])} and paired two-sided "
        f"sign-flip $p={first['signflip_p_two_sided']:.4f}$. The pilot's V1-style rows share the V2 data roles "
        "and training budget.", r"\subsection{MOSI five-seed V2 development pilot}",
        table(pilot, rows, "0.5_0.5"),
        "Validation selected mean features with text-conditioned cross-modal attention, shared residual gating "
        "and the ordinary uncontrolled interface. Its validation loss gain over text was 0.00184. "
        "The robust selection used a linear curriculum with fixed joint mask counts.",
        f"At 50\\% availability, the selected model's mean nominal gain was $ {gain['mean']:.5f} $ "
        f"with paired seed interval {interval(gain['ci95'])} and video-cluster interval "
        f"{interval(selected['nominal_cluster_ci95'])}. The conservative worst-loss reduction averaged "
        f"{robust['mean']:.5f} with a seed interval {interval(robust['ci95'])}, "
        f"with {robust['positive']} of {robust['n']} positive seed contrasts and "
        f"two-sided $p={robust['signflip_p_two_sided']:.4f}$. "
        "Nominal gain was negative throughout the tested availability sweep.",
        result_figure(pilot, "MOSI pilot. Lower worst loss and larger nominal benefit are preferable."),
        r"\subsection{Hypotheses and ablations}",
        r"""
\begin{description}
\item[A0--A1.] \textbf{Temporal encoders.}
The mean baseline gained 0.00083 CE on validation. BiGRU gained 0.00081, temporal attention lost
0.00112, and the Transformer gained 0.00003. The Transformer gained 0.00028 on the inspected
test split while increasing worst loss to 0.56547. The screen selected the mean encoder.
Temporal audio and visual encoders are also used in UCMR-Net.
\item[A2.] \textbf{Text adapter.}
The validation gain fell to -0.00008. The adapter preserves the frozen predictor.
The adapter variant ranked below the mean baseline on validation.
\item[A3.] \textbf{Cross-modal interaction.}
Cross-modal attention raised validation gain from 0.00083 to 0.00184.
On the same test benchmark the selected robust model with attention had worst CE 0.55718 and
the removal control had 0.55643. The test comparison favored the removal control.
\item[A4.] \textbf{Separate residual gates.}
The validation gain for the separate audio, video and joint residual variant was -0.00085.
The measured result favored the simpler shared gate. Architectural overlap with UCMR-Net is material.
\item[A5--A6.] \textbf{Benefit estimation and selective fusion.}
Validation AUROC was 0.499 for benefit regression and 0.626 for sign classification. Entropy alone
ranked signs at 0.739. The full held-out robust variant's benefit-head AUROC was approximately 0.515,
with nominal optional acceptance 96.8\%. Its confidence comparator reached benefit AUROC 0.666.
\item[A7--A8.] \textbf{Curriculum and joint constraints.}
The joint-linear variant passed both directional validation comparisons with its joint-random control.
In the pilot its worst CE was 0.55718, compared with 0.55298 under the marginal fixed schedule and
0.55490 under marginal linear. Marginal and joint training use their own nominal mask families.
Holding the trained model fixed and comparing high and low joint-histogram stress tests isolates
an evaluation-time constraint change.
\item[A9.] \textbf{Full model.}
The all-component model retains substantial optional-input acceptance, while ordinary loss
remains slightly above the anchor. Removing hard rejection reduced worst CE from 0.55137 to
0.55065 in this pilot. GUARD is the relevant utility-based selective-correction comparator.
\end{description}
""",
        f"The full benefit-aware model gained $ {full['nominal']['mean']:.5f} $ in ordinary CE "
        f"versus the text anchor and reduced worst CE by $ {full['robust']['mean']:.5f} $ "
        f"versus its exact matched random control. The worst-loss interval is {interval(full['robust']['ci95'])}.",
        "The simple validation probes yielded AUROC 0.838 for text, 0.601 for acoustic features and "
        "0.493 for visual features. Permuting optional sequences increased all-optional validation CE by "
        "about 0.0016 on average. A label-aware oracle applied to the same predictions exposed about "
        "0.0164 CE of possible benefit on validation. This measures headroom of the fitted candidates.",
        r"\subsection{Independent benchmark}",
    ]
    if mhealth is not None:
        sensor_figure(mhealth)
        sensor = load(mhealth / "goal_check.json")
        s_nom, s_rob = sensor["statistics"]["nominal"], sensor["statistics"]["robust"]
        pieces.extend((
            "We froze the MOSI validation selection and refit it on UCI MHEALTH for binary activity recognition. "
            "The chest accelerometer is the reference and the left ankle and right lower arm are optional. "
            "Nonoverlapping two-second windows are taken within activity intervals. Participants 1--6 supply "
            "training, 7--8 validation and 9--10 testing. This cross-task check has two held-out subject clusters.",
            table(mhealth, [("Chest anchor", "text_anchor"), ("Modality dropout", "modality_dropout"),
                            ("Matched random", "random_control"), ("Selected robust", "v2_robust")], "0.5_0.5"),
            f"Mean nominal gain was $ {s_nom['mean']:.5f} $ with a paired seed interval {interval(s_nom['ci95'])}. "
            f"The participant-cluster interval was {interval(sensor['statistics']['nominal_cluster_ci95'])}. "
            f"The conservative worst-loss reduction was $ {s_rob['mean']:.5f} $ with interval "
            f"{interval(s_rob['ci95'])} and two-sided $p={s_rob['signflip_p_two_sided']:.4f}$. "
            "Both directions were positive at "
            f"{sensor['interior_rates_meeting_both_directionally']} interior rates. "
            r"\href{https://doi.org/10.24432/C5TW22}{UCI MHEALTH source and license}.",
            result_figure(mhealth, "Independent sensor task after freezing the MOSI architecture selection.",
                          "sensor_tradeoff.png"),
        ))
    pieces.append("The MultiBench CMU-MOSEI archive is about 9.94 GB. The standard download client reported "
                  "a quota error. The locked MOSEI configuration is included for a future same-task result.")
    return "\n\n".join(pieces) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--mhealth", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports/mosaic_v2_results.tex"))
    args = parser.parse_args()
    args.output.write_text(generate(args.v1, args.pilot, args.mhealth), encoding="utf-8")

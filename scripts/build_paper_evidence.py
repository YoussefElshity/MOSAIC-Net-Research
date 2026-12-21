"""Build manuscript tables and the number audit from saved MOSAIC evidence."""

import argparse
import csv
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "output/mosaic_v2/mosi_five_seed_pilot_5fcf494532d0"
AUDIO = ROOT / "output/mosaic_v2/mosi_audio_probe_a1ef561ee793"
MHEALTH = ROOT / "output/mosaic_v2/mhealth_cross_task_42d67bbe793b"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def esc(value):
    return str(value).replace("&", r"\&").replace("_", r"\_").replace("%", r"\%")


def fmt(value, digits=4):
    out = f"{float(value):.{digits}f}"
    return out[1:] if out.startswith("-") and float(out) == 0 else out


class Evidence:
    def __init__(self):
        self.trace = []

    def record(self, location, value, file, column):
        self.trace.append((location, str(value), str(file.relative_to(ROOT)), column))
        return value

    def macro(self, name, value, location, file, column, digits=None):
        self.record(location, value, file, column)
        text = fmt(value, digits) if digits is not None else str(value)
        return rf"\newcommand{{\{name}}}{{{text}}}"

    def table_summary(self, run, rows, filename, title, placement="t"):
        out = [rf"\begin{{table}}[{placement}]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
               r"\begin{tabular}{lrr}", r"\toprule", r"Method & Ordinary CE & Worst-case CE \\",
               r"\midrule"]
        for label, model in rows:
            random = self.summary(run, model, "random_0.5_0.5")
            worst = self.summary(run, model, "worst_0.5_0.5")
            ce = rf"{fmt(random['cross_entropy_mean'])} $\pm$ {fmt(random['cross_entropy_std'])}"
            if model == "text_anchor":
                worst_ce = rf"{fmt(worst['worst_lower_mean'])} $\pm$ {fmt(worst['worst_lower_std'])}"
            else:
                worst_ce = rf"{fmt(worst['worst_lower_mean'])} $\pm$ {fmt(worst['worst_lower_std'])}"
            out.append(f"{label} & {ce} & {worst_ce} " + r"\\")
        out.extend((r"\bottomrule", r"\end{tabular}",
                    rf"\caption{{{title} at matched \RobustRatePct\% audio and video availability. Ordinary CE averages random quota-preserving assignments; worst-case CE is the certified maximum-loss assignment. Cells show mean $\pm$ sample standard deviation across \NumSeeds\ paired seeds.}}",
                    rf"\label{{{filename}}}", r"\end{table}"))
        return "\n".join(out)

    def summary(self, run, model, family):
        path = run / "summary.csv"
        rows = read_csv(path)
        row = next(x for x in rows if x["model"] == model and x["family"] == family)
        for column in ("cross_entropy_mean", "cross_entropy_std", "worst_lower_mean", "worst_lower_std"):
            if row.get(column):
                self.record(f"summary:{model}:{family}:{column}", row[column], path, column)
        return row

    def exploratory_variant_table(self):
        path = PILOT / "summary.csv"
        rows = read_csv(path)
        labels = [
            ("Text anchor", "text_anchor"),
            ("Early fusion", "early_fusion"),
            ("Late fusion", "late_fusion"),
            ("Modality dropout", "modality_dropout"),
            ("V1-style robust", "v1_style_robust"),
            ("MissModal binary adaptation", "missmodal_binary_adaptation"),
            ("Matched random", "random_control"),
            ("Selected robust", "v2_robust"),
            ("Confidence gating", "confidence_gating"),
            ("Independent adversarial", "independent_adversarial"),
            ("Marginal constrained", "marginal_constrained_fixed"),
            ("Full ablate rejection", "full_ablate_rejection"),
            ("CVaR fusion", "cvar_fusion"),
            ("Full benefit-aware random", "full_benefit_aware_random"),
            ("Full benefit-aware robust", "full_benefit_aware_robust"),
        ]
        out = [r"\begin{table}[H]", r"\centering", r"\small",
               r"\setlength{\tabcolsep}{4pt}", r"\renewcommand{\arraystretch}{1.0}",
               r"\begin{tabular}{lrr}",
               r"\toprule", r"Variant & Ordinary CE & Worst-case CE \\", r"\midrule"]
        for label, model in labels:
            ordinary = next(r for r in rows if r["model"] == model and r["family"] == "random_0.5_0.5")
            worst = next(r for r in rows if r["model"] == model and r["family"] == "worst_0.5_0.5")
            for column, source in (("cross_entropy_mean", ordinary), ("cross_entropy_std", ordinary),
                                   ("worst_lower_mean", worst), ("worst_lower_std", worst)):
                self.record(f"Results Table 3 exploratory variants:{model}:{column}", source[column], path, column)
            ce = rf"{fmt(ordinary['cross_entropy_mean'])} $\pm$ {fmt(ordinary['cross_entropy_std'])}"
            wc = rf"{fmt(worst['worst_lower_mean'])} $\pm$ {fmt(worst['worst_lower_std'])}"
            out.append(f"{label} & {ce} & {wc} " + r"\\")
        out.extend((r"\bottomrule", r"\end{tabular}",
                    r"\caption{Exploratory CMU-MOSI test results at \RobustRatePct\% audio/video availability (mean $\pm$ sample standard deviation across \NumSeeds{} seeds).}",
                    r"\label{tab:exploratory-variants}", r"\end{table}"))
        return "\n".join(out)

    def tradeoff_figure(self):
        rows = read_csv(PILOT / "summary.csv")
        by_key = {(r["model"], r["family"]): r for r in rows}
        labels = [
            ("Text anchor", "text_anchor"), ("Early fusion", "early_fusion"),
            ("Late fusion", "late_fusion"), ("Modality dropout", "modality_dropout"),
            ("V1-style robust", "v1_style_robust"),
            ("MissModal binary adaptation", "missmodal_binary_adaptation"),
            ("Matched random", "random_control"), ("Selected robust", "v2_robust"),
            ("Confidence gating", "confidence_gating"),
            ("Independent adversarial", "independent_adversarial"),
            ("Marginal constrained", "marginal_constrained_fixed"),
            ("Full ablate rejection", "full_ablate_rejection"),
            ("CVaR fusion", "cvar_fusion"),
            ("Full benefit-aware random", "full_benefit_aware_random"),
            ("Full benefit-aware robust", "full_benefit_aware_robust"),
        ]
        anchor = float(by_key[("text_anchor", "random_0.5_0.5")]["cross_entropy_mean"])
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained",
                                 gridspec_kw={"width_ratios": [1, 1.15]})
        handles, names = [], []
        colors = list(plt.get_cmap("tab20").colors[:15])
        markers = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "*", "h", "8", "p", "H", "d"]
        for index, (label, model) in enumerate(labels):
            ordinary = by_key[(model, "random_0.5_0.5")]
            worst = by_key[(model, "worst_0.5_0.5")]
            x = anchor - float(ordinary["cross_entropy_mean"])
            y = float(worst["worst_lower_mean"])
            point = axes[0].scatter(x, y, s=42, label=label, color=colors[index], marker=markers[index], edgecolors="black", linewidths=0.35)
            axes[1].scatter(x, y, s=48, color=colors[index], marker=markers[index], edgecolors="black", linewidths=0.45)
            handles.append(point)
            names.append(label)
            self.record(f"Figure 1 {label} nominal gain", x, PILOT / "summary.csv",
                        "text_anchor random CE - model random CE")
            self.record(f"Figure 1 {label} worst CE", y, PILOT / "summary.csv", "worst_lower_mean")
        for ax in axes:
            ax.axvline(0, color="gray", linewidth=0.8)
            ax.grid(alpha=.2)
            ax.set_xlabel("Ordinary CE reduction versus text anchor")
            ax.set_ylabel("Worst-case CE")
        axes[0].set_title("All audited variants")
        axes[1].set_title("Close view of clustered models")
        axes[1].set_xlim(-0.006, 0.002)
        axes[1].set_ylim(0.54, 0.565)
        fig.legend(handles, names, loc="outside lower center", ncol=4, fontsize=7, frameon=False, title="Unique marker/color key for both panels")
        target = ROOT / "paper/fusion_tradeoff.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=180)
        plt.close(fig)

    def build(self, only="all"):
        self.trace = []
        pilot_config_path = PILOT / "run_config.json"
        pilot_cfg_doc = read_json(pilot_config_path)
        cfg = pilot_cfg_doc["config"]
        context = pilot_cfg_doc["context"]
        audit_path = PILOT / "data_audit.json"
        audit = read_json(audit_path)
        goal_path = PILOT / "goal_check.json"
        goal = read_json(goal_path)
        audio_path = AUDIO / "audio_probe_summary.json"
        audio = read_json(audio_path)
        mhealth_config_path = MHEALTH / "run_config.json"
        mhealth_config = read_json(mhealth_config_path)
        mhealth_audit_path = MHEALTH / "data_audit.json"
        mhealth_audit = read_json(mhealth_audit_path)
        mhealth_goal_path = MHEALTH / "goal_check.json"
        mhealth_goal = read_json(mhealth_goal_path)

        macros = []
        macro_specs = [
            ("NumSeeds", len(cfg["final_seeds"]), "run_config.final_seeds", pilot_config_path, "config.final_seeds", None),
            ("RobustRatePct", int(100 * read_json(PILOT / "selection.json")["train_protocol"]["settings"]["rates"][0]), "selection.train_protocol.settings.rates[0]", PILOT / "selection.json", "train_protocol.settings.rates[0]", None),
            ("MOSIFitN", audit["fit"], "data_audit.fit", audit_path, "fit", None),
            ("MOSICalN", audit["calibration"], "data_audit.calibration", audit_path, "calibration", None),
            ("MOSIValidN", audit["evaluated_valid"], "data_audit.evaluated_valid", audit_path, "evaluated_valid", None),
            ("MOSITestN", audit["evaluated_test"], "data_audit.evaluated_test", audit_path, "evaluated_test", None),
            ("MOSITrainVideos", audit["train"]["videos"], "data_audit.train.videos", audit_path, "train.videos", None),
            ("MOSIValidVideos", audit["valid"]["videos"], "data_audit.valid.videos", audit_path, "valid.videos", None),
            ("MOSITestVideos", audit["test"]["videos"], "data_audit.test.videos", audit_path, "test.videos", None),
            ("MHealthTrainN", mhealth_audit["train"]["retained"], "mhealth data_audit.train.retained", mhealth_audit_path, "train.retained", None),
            ("MHealthValidN", mhealth_audit["valid"]["retained"], "mhealth data_audit.valid.retained", mhealth_audit_path, "valid.retained", None),
            ("MHealthTestN", mhealth_audit["test"]["retained"], "mhealth data_audit.test.retained", mhealth_audit_path, "test.retained", None),
            ("MHealthTrainPeople", mhealth_audit["train"]["videos"], "mhealth data_audit.train.videos", mhealth_audit_path, "train.videos", None),
            ("MHealthValidPeople", mhealth_audit["valid"]["videos"], "mhealth data_audit.valid.videos", mhealth_audit_path, "valid.videos", None),
            ("MHealthTestPeople", mhealth_audit["test"]["videos"], "mhealth data_audit.test.videos", mhealth_audit_path, "test.videos", None),
            ("AnchorWidth", cfg["anchor_width"], "run_config.config.anchor_width", pilot_config_path, "config.anchor_width", None),
            ("FeatureWidth", cfg["width"], "run_config.config.width", pilot_config_path, "config.width", None),
            ("AnchorEpochs", cfg["anchor_epochs"], "run_config.config.anchor_epochs", pilot_config_path, "config.anchor_epochs", None),
            ("BenefitEpochs", cfg["benefit_epochs"], "run_config.config.benefit_epochs", pilot_config_path, "config.benefit_epochs", None),
            ("FinetuneEpochs", cfg["finetune_epochs"], "run_config.config.finetune_epochs", pilot_config_path, "config.finetune_epochs", None),
            ("TrainEpochs", cfg["train"]["epochs"], "run_config.config.train.epochs", pilot_config_path, "config.train.epochs", None),
            ("BatchSize", cfg["train"]["batch"], "run_config.config.train.batch", pilot_config_path, "config.train.batch", None),
            ("LearningRate", cfg["train"]["learning_rate"], "run_config.config.train.learning_rate", pilot_config_path, "config.train.learning_rate", 6),
            ("WeightDecay", cfg["train"]["decay"], "run_config.config.train.decay", pilot_config_path, "config.train.decay", 3),
            ("RobustWeight", cfg["train"].get("robust_weight", 0.5), "selection.train_protocol.settings.robust_weight", PILOT / "selection.json", "train_protocol.settings.robust_weight", 1),
            ("EvalSolverLimit", cfg["eval_solver_limit"], "run_config.config.eval_solver_limit", pilot_config_path, "config.eval_solver_limit", None),
            ("FitSolverLimit", cfg["train"]["solver_limit"], "run_config.config.train.solver_limit", pilot_config_path, "config.train.solver_limit", None),
            ("AudioValidN", audio["validation_clips"], "audio_probe_summary.validation_clips", audio_path, "validation_clips", None),
            ("AudioVideoN", audio["validation_source_videos"], "audio_probe_summary.validation_source_videos", audio_path, "validation_source_videos", None),
        ]
        for name, value, loc, file, col, digits in macro_specs:
            macros.append(self.macro(name, value, loc, file, col, digits))

        main_rows = [("Text anchor", "text_anchor"), ("Modality dropout", "modality_dropout"),
                     ("Matched random", "random_control"), ("Selected robust", "v2_robust")]
        table1 = self.table_summary(PILOT, main_rows, "tab:main", "Main CMU-MOSI comparison")

        rate_path = PILOT / "rate_goal_checks.csv"
        rates = read_csv(rate_path)
        rate_tex = [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{rrr}",
                    r"\toprule", r"Availability per optional modality & Average gain & Worst-case reduction \\", r"\midrule"]
        for row in rates:
            self.record("Appendix D rate sweep requested_rate", row["requested_rate"], rate_path, "requested_rate")
            self.record("Appendix D rate sweep nominal_gain", row["nominal_gain"], rate_path, "nominal_gain")
            self.record("Appendix D rate sweep robust_gain", row["robust_gain"], rate_path, "robust_gain")
            rate_tex.append(f"{float(row['requested_rate']):.2f} & {fmt(row['nominal_gain'])} & {fmt(row['robust_gain'])} " + r"\\")
        rate_tex.extend((r"\bottomrule", r"\end{tabular}",
                         r"\caption{Development study on CMU-MOSI--GloVe: CE gains of the robust model by availability rate (means over \NumSeeds\ test seeds; positive is better). Average gain: text-anchor CE minus the robust model's CE under random allocation. Worst-case reduction: the matched control's worst-case CE minus the robust model's, taking a lower bound for the control and an upper bound for the robust model, so it is conservative.}",
                         r"\label{tab:rates}", r"\end{table}"))

        audio_tex = [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{lrrr}",
                     r"\toprule", r"Availability & Text & Matched audio & Shuffled audio \\", r"\midrule"]
        audio_macro_specs = []
        for label, key, rate in (("Full", "full_availability", 1.0), ("About half", "half_availability", 0.5)):
            means = audio[key]["mean_cross_entropy"]
            for col in ("text_only", "matched_audio", "shuffled_audio"):
                audio_macro_specs.append((f"Audio{key.title().replace('_','')}{col.title().replace('_','')}", means[col], f"{key}.mean_cross_entropy.{col}", audio_path, f"{key}.mean_cross_entropy.{col}", 4))
            self.record(f"Table audio {label} availability", rate, audio_path, "availability_design")
            audio_tex.append(f"{label} & {fmt(means['text_only'])} & {fmt(means['matched_audio'])} & {fmt(means['shuffled_audio'])} " + r"\\")
        for name, value, loc, file, col, digits in audio_macro_specs:
            macros.append(self.macro(name, value, loc, file, col, digits))
        audio_tex.extend((r"\bottomrule", r"\end{tabular}",
                          r"\caption{Validation-only audio probe. Entries are mean CE across the \NumDevSeeds\ development seeds; source-video bootstrap intervals for paired gains are reported in the text.}",
                          r"\label{tab:audio}", r"\end{table}"))

        audio_stats = audio["full_availability"]["comparisons"]
        for key in ("gain_over_shuffled", "gain_over_text"):
            comp = audio_stats[key]
            for name, val, column in (("mean", comp["mean"], "mean"), ("low", comp["ci95_source_video"][0], "ci95_source_video[0]"),
                                      ("high", comp["ci95_source_video"][1], "ci95_source_video[1]")):
                macros.append(self.macro("AudioFull" + key.title().replace("_", "") + name.title(), val,
                                         f"audio full {key} {column}", audio_path, f"full_availability.comparisons.{key}.{column}", 4))
        half_stats = audio["half_availability"]["comparisons"]
        for key in ("gain_over_shuffled", "gain_over_text"):
            comp = half_stats[key]
            for name, val, column in (("mean", comp["mean"], "mean"), ("low", comp["ci95_source_video"][0], "ci95_source_video[0]"),
                                      ("high", comp["ci95_source_video"][1], "ci95_source_video[1]")):
                macros.append(self.macro("AudioHalf" + key.title().replace("_", "") + name.title(), val,
                                         f"audio half {key} {column}", audio_path, f"half_availability.comparisons.{key}.{column}", 4))

        pair = goal["statistics"]
        for name, value, col in (("WorstReductionMean", pair["robust"]["mean"], "robust.mean"),
                                 ("WorstReductionSD", pair["robust"]["std"], "robust.std"),
                                 ("WorstReductionLow", pair["robust"]["ci95"][0], "robust.ci95[0]"),
                                 ("WorstReductionHigh", pair["robust"]["ci95"][1], "robust.ci95[1]"),
                                 ("NominalGainMean", pair["nominal"]["mean"], "nominal.mean"),
                                 ("NominalGainLow", pair["nominal"]["ci95"][0], "nominal.ci95[0]"),
                                 ("NominalGainHigh", pair["nominal"]["ci95"][1], "nominal.ci95[1]")):
            macros.append(self.macro(name, value, f"Results: {name}", goal_path, f"statistics.{col}", 6))
        macros.append(self.macro("WorstSignFlipP", pair["robust"]["signflip_p_two_sided"],
                                 "Results: main robust two-sided sign-flip p", goal_path,
                                 "statistics.robust.signflip_p_two_sided", 4))
        for name, value, col in (("NominalClusterLow", pair["nominal_cluster_ci95"][0], "nominal_cluster_ci95[0]"),
                                 ("NominalClusterHigh", pair["nominal_cluster_ci95"][1], "nominal_cluster_ci95[1]")):
            macros.append(self.macro(name, value, f"Results: {name}", goal_path, f"statistics.{col}", 6))

        for name, model, family, column in (
            ("TextAnchorOrdCE", "text_anchor", "random_0.5_0.5", "cross_entropy_mean"),
            ("MatchedOrdCE", "random_control", "random_0.5_0.5", "cross_entropy_mean"),
            ("RobustOrdCE", "v2_robust", "random_0.5_0.5", "cross_entropy_mean"),
            ("MatchedWorstCE", "random_control", "worst_0.5_0.5", "worst_lower_mean"),
            ("RobustWorstCE", "v2_robust", "worst_0.5_0.5", "worst_lower_mean"),
        ):
            row = self.summary(PILOT, model, family)
            macros.append(self.macro(name, row[column], f"Results: {name}", PILOT / "summary.csv", f"{model}:{family}:{column}", 4))
        best_exploratory = self.summary(PILOT, "confidence_gating", "worst_0.5_0.5")
        macros.append(self.macro("BestExploratoryWorstCE", best_exploratory["worst_lower_mean"],
                                 "Results: lowest audited robust-variant worst-case CE",
                                 PILOT / "summary.csv", "confidence_gating:worst_0.5_0.5:worst_lower_mean", 4))
        macros.append(self.macro("PositiveWorstSeeds", pair["robust"]["positive"], "Results: positive paired worst-loss contrasts", goal_path, "statistics.robust.positive", None))
        macros.append(self.macro("ConfLevel", 95, "Reported percentile confidence interval", goal_path, "statistics.robust.ci95 (percentile interval)", None))

        mhealth_summary_path = MHEALTH / "summary.csv"
        mhealth_rows = [("Chest anchor", "text_anchor"), ("Modality dropout", "modality_dropout"),
                        ("Matched random", "random_control"), ("Selected robust", "v2_robust")]
        mhealth_table = self.table_summary(MHEALTH, mhealth_rows, "tab:mhealth", "MHEALTH cross-task check")
        # The table helper reads its source from output/mosaic_v2 and enforces the same layout.
        mhealth_pair = mhealth_goal["statistics"]
        for name, model, family, column in (
            ("MHealthAnchorOrdCE", "text_anchor", "random_0.5_0.5", "cross_entropy_mean"),
            ("MHealthRobustOrdCE", "v2_robust", "random_0.5_0.5", "cross_entropy_mean"),
        ):
            row = self.summary(MHEALTH, model, family)
            macros.append(self.macro(name, row[column], f"Results: {name}", mhealth_summary_path, f"{model}:{family}:{column}", 4))
        for name, value, col in (("MHealthWorstReduction", mhealth_pair["robust"]["mean"], "robust.mean"),
                                 ("MHealthNominalMean", mhealth_pair["nominal"]["mean"], "nominal.mean"),
                                 ("MHealthWorstLow", mhealth_pair["robust"]["ci95"][0], "robust.ci95[0]"),
                                 ("MHealthWorstHigh", mhealth_pair["robust"]["ci95"][1], "robust.ci95[1]"),
                                 ("MHealthWorstP", mhealth_pair["robust"]["signflip_p_two_sided"], "robust.signflip_p_two_sided"),
                                 ("MHealthNominalSeedLow", mhealth_pair["nominal"]["ci95"][0], "nominal.ci95[0]"),
                                 ("MHealthNominalSeedHigh", mhealth_pair["nominal"]["ci95"][1], "nominal.ci95[1]"),
                                 ("MHealthNominalP", mhealth_pair["nominal"]["signflip_p_two_sided"], "nominal.signflip_p_two_sided"),
                                 ("MHealthParticipantLow", mhealth_pair["nominal_cluster_ci95"][0], "nominal_cluster_ci95[0]"),
                                 ("MHealthParticipantHigh", mhealth_pair["nominal_cluster_ci95"][1], "nominal_cluster_ci95[1]")):
            digits = 4 if name.endswith("P") else 6
            macros.append(self.macro(name, value, f"Results: {name}", mhealth_goal_path, f"statistics.{col}", digits))

        select_path = PILOT / "selection.json"
        selection = read_json(select_path)
        # Hyperparameter table values are emitted directly from the saved config and selection.
        hp = [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{p{.24\linewidth}p{.42\linewidth}p{.25\linewidth}}",
              r"\toprule", r"Item & Validation candidates / training setting & Selected/final setting \\", r"\midrule"]
        def add_hp(label, candidates, selected, source, column):
            hp.append(f"{label} & {esc(candidates)} & {esc(selected)} " + r"\\")
            self.record(f"Appendix B {label}", selected, source, column)
        add_hp("Optional encoder", ", ".join(cfg["encoders"]), selection["selected_architecture"]["encoder"], pilot_config_path, "config.encoders / selection.selected_architecture.encoder")
        add_hp("Cross-modal interaction", ", ".join(cfg["interactions"]), selection["selected_architecture"]["interaction"], pilot_config_path, "config.interactions / selection.selected_architecture.interaction")
        add_hp("Text adapter", "enabled / disabled in architecture screen", "disabled", select_path, "selected_architecture.adapter")
        add_hp("Residual fusion", "scalar shared gate / separate audio-video-joint heads", selection["selected_architecture"]["fusion"], select_path, "selected_architecture.fusion")
        add_hp("Benefit controller", ", ".join(cfg["benefit_heads"]) + "; confidence, entropy, margin, none", selection["selected_controller"]["rule"], select_path, "selected_controller.rule")
        add_hp("Controller threshold", ", ".join(str(x) for x in cfg["thresholds"]), str(selection["selected_controller"]["threshold"]), select_path, "selected_controller.threshold")
        add_hp("Robust objective / schedule", ", ".join(cfg["schedules"]) + "; marginal or joint quotas", selection["selected_robust"]["objective"] + " / " + selection["selected_robust"]["schedule"], select_path, "selected_robust.objective / schedule")
        add_hp("Hidden widths", f"anchor {cfg['anchor_width']}; optional {cfg['width']}", f"{cfg['anchor_width']}; {cfg['width']}", pilot_config_path, "config.anchor_width / config.width")
        add_hp("Epochs", f"anchor {cfg['anchor_epochs']}; benefit {cfg['benefit_epochs']}; fine-tune {cfg['finetune_epochs']}; per fit {cfg['train']['epochs']}", "as listed", pilot_config_path, "config anchor_epochs, benefit_epochs, finetune_epochs, train.epochs")
        add_hp("Optimizer", f"AdamW, LR {cfg['train']['learning_rate']}, decay {cfg['train']['decay']}", "fixed", pilot_config_path, "config.train.learning_rate / decay")
        add_hp("Batch / early stop", f"{cfg['train']['batch']} / patience {cfg['train']['patience']}", "fixed", pilot_config_path, "config.train.batch / patience")
        add_hp("Availability", ", ".join(str(x) for x in cfg["rates"]), "50% for selected robust training", pilot_config_path, "config.rates / selection.train_protocol.settings.rates")
        hp.extend((r"\bottomrule", r"\end{tabular}",
                   r"\caption{MOSAIC-Net search choices and fixed settings, read from the run configuration and validation selection. The tuned baselines' 27-configuration grids are described in Section~\ref{sec:methods}.}",
                   r"\label{tab:hyperparameters}", r"\end{table}"))

        benefit_rows = [("Benefit-aware matched random", "full_benefit_aware_random"),
                        ("Benefit-aware robust", "full_benefit_aware_robust")]
        benefit_table = self.table_summary(PILOT, benefit_rows, "tab:benefitaware", "Separately reported full benefit-aware architecture", placement="H")
        benefit_path = PILOT / "additional_paired_comparisons.json"
        benefit_stats = read_json(benefit_path)["full_benefit_aware"]
        for name, value, column in (("BenefitAwareWorstMean", benefit_stats["robust"]["mean"], "robust.mean"),
                                     ("BenefitAwareWorstLow", benefit_stats["robust"]["ci95"][0], "robust.ci95[0]"),
                                     ("BenefitAwareWorstHigh", benefit_stats["robust"]["ci95"][1], "robust.ci95[1]"),
                                     ("BenefitAwareNominalMean", benefit_stats["nominal"]["mean"], "nominal.mean"),
                                     ("BenefitAwareNominalLow", benefit_stats["nominal"]["ci95"][0], "nominal.ci95[0]"),
                                     ("BenefitAwareNominalHigh", benefit_stats["nominal"]["ci95"][1], "nominal.ci95[1]")):
            macros.append(self.macro(name, value, f"Results: {name}", benefit_path, column, 6))

        hashes_tex = [r"\begin{table}[H]", r"\centering", r"\small", r"\begin{tabular}{p{.36\linewidth}p{.58\linewidth}}",
                      r"\toprule", r"Input & SHA-256 \\", r"\midrule"]
        for label, doc in (("Processed CMU-MOSI MultiBench features", pilot_cfg_doc), ("Prepared MHEALTH derivative", mhealth_config)):
            digest = doc["context"]["dataset_sha256"]
            source = pilot_config_path if label.startswith("Processed") else mhealth_config_path
            self.record(f"Appendix D hash:{label}", digest, source, "context.dataset_sha256")
            wrapped_digest = r"\hspace{0pt}".join(digest[i:i + 8] for i in range(0, len(digest), 8))
            hashes_tex.append(f"{label} & \\texttt{{{wrapped_digest}}} " + r"\\")
        hashes_tex.extend((r"\bottomrule", r"\end{tabular}",
                           r"\caption{SHA-256 digests recorded with the saved run configurations.}",
                           r"\label{tab:hashes}", r"\end{table}"))

        train_runs_path = PILOT / "training_runs.csv"
        train_runs = read_csv(train_runs_path)
        main_training_seconds = sum(float(row["training_seconds"]) for row in train_runs)
        self.record("Experimental Setup logged MOSI fitting time total seconds", main_training_seconds,
                    train_runs_path, "training_seconds (sum)")
        mhealth_runs_path = MHEALTH / "training_runs.csv"
        mhealth_runs = read_csv(mhealth_runs_path)
        mhealth_training_seconds = sum(float(row["training_seconds"]) for row in mhealth_runs)
        self.record("Experimental Setup logged MHEALTH fitting time total seconds", mhealth_training_seconds,
                    mhealth_runs_path, "training_seconds (sum)")
        macros.append(self.macro("MOSITrainSeconds", main_training_seconds, "Experimental Setup: logged MOSI fit time",
                                 train_runs_path, "training_seconds (sum)", 2))
        macros.append(self.macro("MHealthTrainSeconds", mhealth_training_seconds, "Experimental Setup: logged MHEALTH fit time",
                                 mhealth_runs_path, "training_seconds (sum)", 2))
        macros.append(self.macro("MOSITrainHours", main_training_seconds / 3600, "Experimental Setup: logged MOSI fit CPU-hours",
                                 train_runs_path, "training_seconds (sum) / 3600", 5))
        macros.append(self.macro("MHealthTrainHours", mhealth_training_seconds / 3600, "Experimental Setup: logged MHEALTH fit CPU-hours",
                                 mhealth_runs_path, "training_seconds (sum) / 3600", 5))
        macros.append(self.macro("MOSITrainFits", len(train_runs), "Experimental Setup: MOSI fit rows",
                                 train_runs_path, "row count", None))
        macros.append(self.macro("MHealthTrainFits", len(mhealth_runs), "Experimental Setup: MHEALTH fit rows",
                                 mhealth_runs_path, "row count", None))
        macros.append(self.macro("MOSISecondsPerFit", main_training_seconds / len(train_runs), "Experimental Setup: MOSI mean seconds per logged fit",
                                 train_runs_path, "training_seconds (mean)", 3))
        macros.append(self.macro("MHealthSecondsPerFit", mhealth_training_seconds / len(mhealth_runs), "Experimental Setup: MHEALTH mean seconds per logged fit",
                                 mhealth_runs_path, "training_seconds (mean)", 3))

        validation_path = PILOT / "validation_search.csv"
        validation = read_csv(validation_path)
        grouped = {}
        for row in validation:
            if row.get("nominal_gain"):
                grouped.setdefault((row["block"], row["model"]), []).append(float(row["nominal_gain"]))
        validation_macros = [
            ("ValidationMeanEncoderGain", "A1_temporal_encoders", "a0_mean_scalar"),
            ("ValidationBigruGain", "A1_temporal_encoders", "a1_bigru"),
            ("ValidationTransformerGain", "A1_temporal_encoders", "a1_transformer"),
            ("ValidationAttentionGain", "A3_cross_modal", "a3_attention"),
            ("ValidationAdapterGain", "A2_text_adapter", "a2_adapter"),
            ("ValidationSeparateGateGain", "A4_modality_specific_residuals", "a4_separate"),
            ("ValidationNoneControllerGain", "A5_A6_benefit_and_selection", "none/reject/0"),
            ("ValidationConfidenceGain", "A5_A6_benefit_and_selection", "confidence/reject/0"),
        ]
        for name, block, model in validation_macros:
            value = sum(grouped[(block, model)]) / len(grouped[(block, model)])
            macros.append(self.macro(name, value, f"Results and Analysis: validation {model}", validation_path,
                                     "nominal_gain (mean across seeds)", 6))
        mean_gain = sum(grouped[("A1_temporal_encoders", "a0_mean_scalar")]) / len(grouped[("A1_temporal_encoders", "a0_mean_scalar")])
        bigru_gain = sum(grouped[("A1_temporal_encoders", "a1_bigru")]) / len(grouped[("A1_temporal_encoders", "a1_bigru")])
        macros.append(self.macro("ValidationMeanBigruMargin", mean_gain - bigru_gain,
                                 "Results: validation mean-vs-BiGRU selection margin", validation_path,
                                 "mean(a0_mean_scalar nominal_gain) - mean(a1_bigru nominal_gain)", 8))
        main_summary = read_csv(PILOT / "summary.csv")
        def row_for(model, family):
            return next(r for r in main_summary if r["model"] == model and r["family"] == family)
        robust_gap = float(row_for("v2_robust", "worst_0.5_0.5")["worst_lower_mean"]) - float(row_for("v2_robust", "random_0.5_0.5")["cross_entropy_mean"])
        matched_gap = float(row_for("random_control", "worst_0.5_0.5")["worst_lower_mean"]) - float(row_for("random_control", "random_0.5_0.5")["cross_entropy_mean"])
        gap_closed = matched_gap - robust_gap
        macros.append(self.macro("RobustGapClosed", gap_closed, "Results: ordinary-to-worst-case gap closure",
                                 PILOT / "summary.csv", "(matched worst CE - matched ordinary CE) - (robust worst CE - robust ordinary CE)", 6))
        macros.append(self.macro("RobustGapClosedPct", gap_closed / matched_gap * 100,
                                 "Results: percent of matched ordinary-to-worst-case gap closed",
                                 PILOT / "summary.csv", "gap closure / matched gap * 100", 1))

        # Record export-defined seed and source-video uncertainty protocols.
        paired_path = PILOT / "paired_differences.csv"
        paired_rows = read_csv(paired_path)
        for row in paired_rows:
            self.record("paired seed contrasts", row["conservative_worst_gain"], paired_path, "conservative_worst_gain")
            self.record("paired seed contrasts", row["nominal_gain"], paired_path, "nominal_gain")
        audio_seed_path = AUDIO / "per_seed_results.csv"
        for row in read_csv(audio_seed_path):
            self.record("audio probe per-seed scores", row["matched_audio"], audio_seed_path, "matched_audio")

        if only in ("all", "figure1"):
            self.tradeoff_figure()
        asset_tex = {
            "table1": table1,
            "rates": "\n".join(rate_tex),
            "audio": "\n".join(audio_tex),
            "mhealth": mhealth_table,
            "hyperparameters": "\n".join(hp),
            "benefitaware": benefit_table,
            "hashes": "\n".join(hashes_tex),
            "variants": self.exploratory_variant_table(),
        }
        paper_dir = ROOT / "paper"
        paper_dir.mkdir(parents=True, exist_ok=True)
        evidence_path = paper_dir / "generated_evidence.tex"
        evidence_path.write_text("% Generated from saved output/mosaic_v2 exports; do not edit.\n" + "\n".join(macros) + "\n", encoding="utf-8")
        targets = list(asset_tex) if only == "all" else ([only] if only in asset_tex else [])
        for key in targets:
            target = paper_dir / f"generated_{key}.tex"
            target.write_text("% Generated from saved output/mosaic_v2 exports; do not edit.\n" + asset_tex[key] + "\n", encoding="utf-8")
        trace_path = ROOT / "number_trace.csv"
        with trace_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("paper_location", "value", "source_file", "source_column"))
            writer.writerows(self.trace)
        return paper_dir / (f"generated_{only}.tex" if only in asset_tex else "generated_evidence.tex")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("all", "table1", "rates", "audio", "mhealth", "hyperparameters", "benefitaware", "hashes", "variants", "figure1"), default="all")
    args = parser.parse_args()
    print(Evidence().build(args.only))


if __name__ == "__main__":
    main()

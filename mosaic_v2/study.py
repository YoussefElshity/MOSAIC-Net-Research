"""Phased validation, matched experiments, and benchmark confirmation."""

from dataclasses import asdict, dataclass, replace
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import os
import platform

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from . import VERSION
from .data import digest, load_prepared
from .evaluation import benefit_quality, cluster_interval, evaluate, export_tables, paired_stats, policy_suite
from .models import Anchor, Architecture, BenefitHead, Controller, FusionModel, losses
from .training import Training, collect, cpu_state, fit, seed_everything, train_benefit, validation


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def identity(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def source_identity():
    source = Path(__file__).parent
    return {p.name: digest(p) for p in sorted(source.glob("*.py"))}


@dataclass(frozen=True)
class Control:
    rule: str = "none"
    threshold: float = 0.0
    reject: bool = True


@dataclass
class Fitted:
    key: str
    model: object
    checkpoint: dict
    controller: object = None


@dataclass(frozen=True)
class Experiment:
    name: str
    arch: Architecture
    objective: str = "nominal"
    schedule: str = "fixed"
    control: Control = Control()
    staged: bool = False
    wider_window: bool = False


class Study:
    def __init__(self, config, data, output, folds=None, resume=None, device="auto"):
        self.config = config
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                                   else "cpu" if device == "auto" else device)
        torch.set_num_threads(config.get("cpu_threads", 1))
        self.cfg = Training(**{**config["train"], "rates": tuple(config["train"].get("rates", [0.5, 0.5]))})
        self.splits, audit = load_prepared(data, folds, config.get("limit"))
        self.dimensions = [x.shape[-1] for x in self.splits["fit"].features]
        self.context = {
            "version": VERSION, "source": source_identity(), "dataset_sha256": digest(data),
            "official_folds_sha256": digest(folds) if folds else None, "limits": config.get("limit"),
            "runtime": {"python": platform.python_version(), "torch": str(torch.__version__),
                        "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
                        "cpu_threads": config.get("cpu_threads", 1), "device": str(self.device),
                        "gpu": torch.cuda.get_device_name() if self.device.type == "cuda" else None},
        }
        self.run = Path(output) / f"{config['name']}_{identity({'context': self.context, 'config': config})[:12]}"
        self.run.mkdir(parents=True, exist_ok=True)
        self.checkpoints = self.run / "checkpoints"
        self.checkpoints.mkdir(exist_ok=True)
        self.resume = Path(resume) if resume else None
        write_json(self.run / "run_config.json", {"context": self.context, "config": config})
        write_json(self.run / "data_audit.json", audit)
        self.fit_rows, self.validation_rows, self.mask_rows, self.history = [], [], [], []
        self.clip_deltas = defaultdict(list)

    def load_or_fit(self, key, factory):
        fn = self.checkpoints / f"{key}.pt"
        prior = [fn]
        if self.resume:
            prior.append(self.resume / "checkpoints" / fn.name)
        saved = next((path for path in prior if path.exists()), None)
        if saved is not None:
            payload = torch.load(saved, map_location="cpu", weights_only=True)
            if payload["key"] != key:
                raise ValueError(f"Checkpoint identity mismatch in {saved}.")
        else:
            payload = {**factory(), "key": key}
        if not fn.exists():
            temp = fn.with_suffix(".tmp")
            torch.save(payload, temp)
            os.replace(temp, fn)
        return payload

    def anchor(self, seed):
        seed_everything(seed)
        model = Anchor(self.dimensions[0], self.config["anchor_width"]).to(self.device)
        plan = replace(self.cfg, epochs=self.config["anchor_epochs"])
        key = identity([self.context, seed, "anchor", asdict(plan), self.config["anchor_width"]])
        saved = self.load_or_fit(key, lambda: fit(
            model, self.splits["fit"], self.splits["valid"], self.device, plan, seed, objective="anchor",
        ))
        model.load_state_dict(saved["state"])
        model.eval().requires_grad_(False)
        return Fitted(key, model, saved)

    def control(self, model_key, model, seed, control):
        if control.rule == "none":
            return None
        head = None
        if control.rule in ("regression", "classification"):
            epochs = self.config["benefit_epochs"]
            key = identity([self.context, model_key, seed, control.rule, epochs, asdict(self.cfg)])
            def train():
                learned, steps = train_benefit(
                    model, self.splits["calibration"], self.device, self.cfg, seed, control.rule, epochs,
                )
                return {"state": cpu_state(learned), "history": steps}
            saved = self.load_or_fit(key, train)
            head = BenefitHead(model.spec.width * 3 + 2, control.rule).to(self.device)
            head.load_state_dict(saved["state"])
            head.eval().requires_grad_(False)
        temperature = 0.02 if control.rule == "regression" else 0.10
        return Controller(control.rule, head, control.threshold, temperature, reject=control.reject).to(self.device).eval()

    def model(self, experiment, seed, anchor, nominal=None):
        seed_everything(seed)
        frozen = Anchor(self.dimensions[0], self.config["anchor_width"])
        frozen.load_state_dict(anchor.checkpoint["state"])
        model = FusionModel(self.dimensions, frozen, experiment.arch).to(self.device)
        cfg = self.cfg
        ctrl = None
        if experiment.staged:
            if nominal is None:
                nominal = self.model(Experiment("nominal_start", experiment.arch), seed, anchor)
            model.load_state_dict(nominal.checkpoint["state"])
            ctrl = self.control(nominal.key, model, seed, experiment.control)
            cfg = replace(cfg, epochs=self.config["finetune_epochs"])
        if experiment.wider_window:
            cfg = replace(cfg, batch=2 * cfg.batch)
        # Display names are intentionally absent so matched aliases reuse fitted weights.
        key = identity([self.context, seed, asdict(experiment.arch), experiment.objective,
                        experiment.schedule, asdict(cfg), anchor.key,
                        nominal.key if nominal else None, asdict(experiment.control) if experiment.staged else None])
        saved = self.load_or_fit(key, lambda: fit(
            model, self.splits["fit"], self.splits["valid"], self.device, cfg, seed,
            experiment.objective, experiment.schedule, ctrl, checkpoint_under_both=experiment.staged,
        ))
        model.load_state_dict(saved["state"])
        c = self.control(key, model, seed, experiment.control)
        return Fitted(key, model.eval(), saved, c)

    def score(self, candidate, seed, block, exp, anchor_loss, robust=False):
        found = validation(candidate.model, self.splits["valid"], self.device, self.cfg,
                           candidate.controller, robust=robust)
        row = {"block": block, "model": exp, "seed": seed, "nominal_gain": anchor_loss - found["nominal_loss"],
               **found, "training_seconds": candidate.checkpoint["training_seconds"]}
        self.validation_rows.append(row)
        return row

    def architectural_screen(self, seeds, anchors, anchor_losses):
        start = Architecture(width=self.config["width"])
        sequence = [{"stage": "A0", "record": "a0_mean_scalar", "architecture": asdict(start)}]
        entries = {"a0_mean_scalar": Experiment("a0_mean_scalar", start)}
        scored = {}

        def search(stage, options):
            for label, exp in options.items():
                if label in scored:
                    continue
                rows = []
                for seed in seeds:
                    candidate = self.model(exp, seed, anchors[seed])
                    rows.append(self.score(candidate, seed, stage, label, anchor_losses[seed]))
                scored[label] = (float(np.mean([r["nominal_loss"] for r in rows])),
                                 float(np.mean([r["training_seconds"] for r in rows])))
                entries[label] = exp
            return min(options, key=lambda name: (round(scored[name][0], 5), scored[name][1]))

        opts = {**entries, **{f"a1_{name}": Experiment(f"a1_{name}", replace(start, encoder=name))
                             for name in self.config["encoders"] if name != "mean"}}
        winner = search("A1_temporal_encoders", opts)
        sequence.append({"stage": "A1", "record": winner, "architecture": asdict(entries[winner].arch)})
        for stage, changes in (
            ("A2_text_adapter", {"a2_adapter": {"adapter": True}}),
            ("A3_cross_modal", {f"a3_{x}": {"interaction": x} for x in self.config["interactions"] if x != "concat"}),
            ("A4_modality_specific_residuals", {"a4_separate": {"fusion": "separate"}}),
        ):
            base = entries[winner].arch
            opts = {winner: entries[winner], **{key: Experiment(key, replace(base, **delta))
                                               for key, delta in changes.items()}}
            winner = search(stage, opts)
            sequence.append({"stage": stage[:2], "record": winner, "architecture": asdict(entries[winner].arch)})
        return entries[winner].arch, entries, sequence

    def controller_screen(self, arch, seeds, anchors, anchor_losses):
        options = [Control(), Control("confidence"), Control("entropy"), Control("margin")]
        for kind in self.config["benefit_heads"]:
            options.extend(Control(kind, threshold) for threshold in self.config["thresholds"])
            options.append(Control(kind, reject=False))
        scores = {ctrl: [] for ctrl in options}
        for seed in seeds:
            nominal = self.model(Experiment("a4_selected", arch), seed, anchors[seed])
            for ctrl in options:
                current = self.control(nominal.key, nominal.model, seed, ctrl)
                item = Fitted(nominal.key, nominal.model, nominal.checkpoint, current)
                row = self.score(item, seed, "A5_A6_benefit_and_selection", control_name(ctrl), anchor_losses[seed])
                # A controller must exercise its optional routes on a measurable share.
                observed = collect(item.model, self.splits["valid"], self.device, self.cfg.batch, current)
                row["acceptance"] = float((observed["accepted"][:, 1:] != 0).float().mean())
                labels = torch.from_numpy(self.splits["valid"].labels)
                table = losses(observed["logits"], labels).numpy()
                row["harmful_given_optional"] = float((table[:, 1:] > table[:, :1] + 1e-6).mean())
                row.update(benefit_quality(observed, self.splits["valid"].labels))
                scores[ctrl].append(row)
        eligible = [ctrl for ctrl in options if min(r["acceptance"] for r in scores[ctrl]) >=
                    self.config["minimum_acceptance"]]
        winner = min(eligible, key=lambda ctrl: np.mean([row["nominal_loss"] for row in scores[ctrl]]))
        gain = float(np.mean([row["nominal_gain"] for row in scores[winner]]))
        return winner, gain

    def diagnose_nominal_signal(self, arch, seeds, anchors):
        fit_split, valid = self.splits["fit"], self.splits["valid"]
        probes = []
        for index, modality in enumerate(("text", "audio", "vision")):
            def features(split):
                x, mask = split.features[index], split.steps[index]
                count = mask.sum(1, keepdims=True).clip(min=1)
                avg = x.sum(1) / count
                stdev = np.sqrt(np.maximum(0, (x * x).sum(1) / count - avg * avg))
                return np.concatenate((avg, stdev), 1)
            probe = LogisticRegression(C=0.1, max_iter=250).fit(features(fit_split), fit_split.labels)
            predictions = probe.predict_proba(features(valid))
            probes.append({"modality": modality, "validation_ce": log_loss(valid.labels, predictions),
                           "validation_auroc": roc_auc_score(valid.labels, predictions[:, 1])})
        pd.DataFrame(probes).to_csv(self.run / "unimodal_signal_probes.csv", index=False)
        rng = np.random.default_rng(8109)
        order = [rng.permutation(len(valid)), rng.permutation(len(valid))]
        shuffled = replace(valid, features=(valid.features[0], valid.features[1][order[0]],
                                            valid.features[2][order[1]]),
                           steps=(valid.steps[0], valid.steps[1][order[0]], valid.steps[2][order[1]]))
        labels = torch.from_numpy(valid.labels)
        diagnostics = []
        for seed in seeds:
            model = self.model(Experiment("a4_selected", arch), seed, anchors[seed]).model
            real = losses(collect(model, valid, self.device, self.cfg.batch)["raw"], labels).numpy()
            permuted = losses(collect(model, shuffled, self.device, self.cfg.batch)["raw"], labels).numpy()
            diagnostics.append({
                "seed": seed, "anchor_ce": real[:, 0].mean(), "audio_ce": real[:, 1].mean(),
                "video_ce": real[:, 2].mean(), "both_ce": real[:, 3].mean(),
                "shuffled_both_ce": permuted[:, 3].mean(),
                "permutation_ce_increase": (permuted[:, 3] - real[:, 3]).mean(),
                "oracle_all_optional_gain": (real[:, 0] - real.min(1)).mean(),
            })
        pd.DataFrame(diagnostics).to_csv(self.run / "nominal_signal_diagnostics.csv", index=False)

    def robust_screen(self, arch, control, seeds, anchors, anchor_losses):
        variants = [Experiment("v2_random", arch, control=control, staged=True),
                    Experiment("v2_random_joint", arch, "nominal_joint", control=control, staged=True)]
        variants.extend(Experiment(f"v2_marginal_{schedule}", arch, "marginal", schedule, control, staged=True)
                        for schedule in self.config["schedules"])
        variants.extend((
            Experiment("v2_joint_linear", arch, "joint", "linear", control, staged=True),
            Experiment("v2_marginal_wider_window", arch, "marginal", "linear", control, staged=True,
                       wider_window=True),
        ))
        values = defaultdict(list)
        for seed in seeds:
            start = self.model(Experiment("nominal_start", arch), seed, anchors[seed])
            for exp in variants:
                fitted = self.model(exp, seed, anchors[seed], start)
                row = self.score(fitted, seed, "A7_A8_robustness", exp.name, anchor_losses[seed], robust=True)
                values[exp.name].append(row)
        def rank(exp):
            rows = values[exp.name]
            baseline = values["v2_random_joint" if exp.objective == "joint" else "v2_random"]
            gain = float(np.mean([a["nominal_gain"] for a in rows]))
            risk = float(np.mean([b["worst_lower"] - a["worst_upper"] for a, b in zip(rows, baseline)]))
            return (int(gain <= 0) + int(risk <= 0), max(0, -gain) + max(0, -risk),
                    float(np.mean([a["score"] for a in rows])))

        comparable = [exp for exp in variants[2:] if not exp.wider_window]
        return min(comparable, key=rank), variants

    def start(self, locked=None):
        if locked is not None:
            # The independent benchmark refits the frozen architecture and policy schedule.
            selection = locked
            write_json(self.run / "selection.json", selection)
            return self.final(selection, {}, [], confirm=True)
        seeds = self.config["development_seeds"]
        anchors = {seed: self.anchor(seed) for seed in seeds}
        anchor_losses = {
            seed: self.score(anchor, seed, "anchor", "text_anchor", 0)["nominal_loss"]
            for seed, anchor in anchors.items()
        }
        arch, additions, sequence = self.architectural_screen(seeds, anchors, anchor_losses)
        ctrl, gain = self.controller_screen(arch, seeds, anchors, anchor_losses)
        self.diagnose_nominal_signal(arch, seeds, anchors)
        print(f"Nominal validation screen: mean anchor-relative gain {gain:.5f}, controller {ctrl.rule}", flush=True)
        # Advancing a failing screen is available only in the explicit integration smoke mode.
        advance = (gain > 0 or self.config.get("smoke_exercise_all_stages", False)) and not self.config.get(
            "nominal_diagnostic_only", False)
        winner, risk_study = self.robust_screen(arch, ctrl, seeds, anchors, anchor_losses) if advance else (None, [])
        print(f"Policy validation selection: {winner.name if winner else 'deferred'}", flush=True)
        selection = {
            "source_dataset_sha256": self.context["dataset_sha256"], "source_identity": self.context["source"],
            "selected_architecture": asdict(arch), "selected_controller": asdict(ctrl),
            "selected_robust": asdict(winner) if winner else None,
            "validation_nominal_gain": gain, "passed_nominal_screen": gain > 0,
            "smoke": bool(self.config.get("smoke_exercise_all_stages", False)),
            "sequential": sequence, "train_protocol": {
                "settings": asdict(self.cfg), "benefit_epochs": self.config["benefit_epochs"],
                "finetune_epochs": self.config["finetune_epochs"], "anchor_epochs": self.config["anchor_epochs"],
                "anchor_width": self.config["anchor_width"],
                "minimum_acceptance": self.config["minimum_acceptance"],
            },
        }
        write_json(self.run / "selection.json", selection)
        pd.DataFrame(self.validation_rows).to_csv(self.run / "validation_search.csv", index=False)
        return self.final(selection, additions, risk_study)

    def final(self, selection, additions, risk_study, confirm=False):
        arch = Architecture(**selection["selected_architecture"])
        control = Control(**selection["selected_controller"])
        model_spec = selection["selected_robust"]
        robust = from_record(model_spec, "v2_robust") if model_spec else None
        experiments = self.experiments(arch, control, robust, additions, risk_study, confirm)
        if self.config.get("only_screen"):
            print(f"Validation screening finished. mean ordinary gain {selection['validation_nominal_gain']:.5f}")
            return self.run
        test = self.splits["test"]
        seeds = self.config["final_seeds"]
        for seed in seeds:
            anchor = self.anchor(seed)
            reference = collect(anchor.model, test, self.device, self.cfg.batch)["logits"][:, 0]
            cases = policy_suite(test, reference, self.config["rates"], self.config["policy_draws"], 77101,
                                 self.config["structured_policies"])
            self.record(seed, "text_anchor", anchor, reference, cases)
            for exp in experiments:
                model = self.model(exp, seed, anchor)
                self.record(seed, exp.name, model, reference, cases)
            self.export(selection, confirm)
        print(f"Finished {self.config['name']} in {self.run}")
        return self.run

    def experiments(self, arch, control, robust, additions, risk_study, confirm):
        base = Architecture(width=self.config["width"])
        nominal_mode = "nominal_joint" if robust is not None and robust.objective == "joint" else "nominal"
        matched = Experiment("random_control", arch, nominal_mode, control=control, staged=robust is not None)
        if confirm:
            return [matched, robust, Experiment("modality_dropout", replace(base, fusion="early"))]
        chosen = [
            Experiment("early_fusion", replace(base, fusion="early"), "complete"),
            Experiment("late_fusion", replace(base, fusion="late")),
            Experiment("modality_dropout", replace(base, fusion="early")),
            Experiment("v1_style_random", base),
            Experiment("v1_style_robust", base, "marginal"),
            Experiment("confidence_gating", arch, control=Control("confidence")),
            Experiment("cvar_fusion", arch, "cvar"),
            Experiment("independent_adversarial", arch, "independent"),
            Experiment("marginal_constrained_fixed", arch, "marginal"),
            Experiment("missmodal_binary_adaptation", replace(base, fusion="early"), "missmodal"),
            Experiment("v2_nominal_uncontrolled", arch),
            matched,
        ]
        if self.config["run_ablation_results"]:
            selection_names = {name for name in additions}
            chosen.extend(additions[key] for key in sorted(selection_names))
        if robust:
            chosen.append(robust)
            if self.config["run_ablation_results"]:
                chosen.extend(replace(x, name=f"ablate_{x.name}") for x in risk_study[1:])
                changes = {
                    "no_temporal": {"arch": replace(arch, encoder="mean")},
                    "no_adapter": {"arch": replace(arch, adapter=False)},
                    "no_cross_interaction": {"arch": replace(arch, interaction="concat")},
                    "no_independent_gates": {"arch": replace(arch, fusion="scalar")},
                    "confidence_instead_of_benefit": {"control": Control("confidence")},
                    "no_selective_controller": {"control": Control()},
                }
                chosen.extend(replace(robust, name=f"remove_{name}", **delta) for name, delta in changes.items()
                              if any(getattr(robust, field) != value for field, value in delta.items()))
                if control.rule in ("regression", "classification") and control.reject:
                    chosen.append(replace(robust, name="remove_hard_rejection",
                                          control=replace(control, reject=False)))
                full = Architecture("attention", True, "attention", "separate", arch.width)
                learned = Control("regression")
                chosen.extend((
                    Experiment("full_benefit_aware_random", full, "nominal_joint", control=learned, staged=True),
                    Experiment("full_benefit_aware_robust", full, "joint", "linear", learned, staged=True),
                    Experiment("full_ablate_benefit", full, "joint", "linear", Control("confidence"), staged=True),
                    Experiment("full_ablate_rejection", full, "joint", "linear", replace(learned, reject=False), staged=True),
                ))
        if self.config.get("smoke_exercise_all_stages"):
            keep = {"modality_dropout", "random_control", "v2_robust", "v2_nominal_uncontrolled"}
            chosen = [exp for exp in chosen if exp.name in keep]
        return chosen

    def record(self, seed, name, fitted, reference, cases):
        eval_cfg = replace(self.cfg, solver_limit=self.config["eval_solver_limit"])
        rows, gain = evaluate(fitted.model, fitted.controller, reference, self.splits["test"], cases,
                              eval_cfg, self.device)
        self.mask_rows.extend(dict(row, model=name, seed=seed) for row in rows)
        self.clip_deltas[name].append(gain)
        report = {key: fitted.checkpoint[key] for key in (
            "selected_epoch", "training_seconds", "solver_seconds", "uncertified_training_assignments",
            "peak_gpu_mib", "trainable_parameters",
        )}
        self.fit_rows.append({"model": name, "seed": seed, "checkpoint": fitted.key, **report})
        self.history.extend(dict(row, model=name, seed=seed) for row in fitted.checkpoint["history"])
        primary = next(row for row in rows if row["family"] == "worst_0.5_0.5")
        print(f"{seed:>4} {name:<36} worst loss {primary['cross_entropy']:.4f}", flush=True)

    def export(self, selection, confirm):
        per_seed = export_tables(self.run, self.mask_rows, self.fit_rows, self.validation_rows)
        pd.DataFrame(self.history).to_csv(self.run / "training_history.csv", index=False)
        compare = {}
        paired = pd.DataFrame()
        valid = per_seed[per_seed["family"] == "random_0.5_0.5"].set_index(["seed", "model"])
        worst = per_seed[per_seed["family"] == "worst_0.5_0.5"].set_index(["seed", "model"])
        target = "v2_robust" if "v2_robust" in set(per_seed.model) else "random_control"
        gain = valid.xs(target, level="model")
        paired["nominal_gain"] = gain["fusion_benefit"]
        compare["nominal"] = paired_stats(paired["nominal_gain"])
        compare["nominal_cluster_ci95"] = cluster_interval(self.clip_deltas[target], self.splits["test"].groups)
        if target == "v2_robust":
            paired["conservative_worst_gain"] = (
                worst.xs("random_control", level="model")["worst_lower"] -
                worst.xs(target, level="model")["worst_upper"])
            compare["robust"] = paired_stats(paired["conservative_worst_gain"])
        paired.to_csv(self.run / "paired_differences.csv")
        rates = []
        for rate in self.config["rates"]:
            key = f"{rate:g}_{rate:g}"
            by_model = per_seed[per_seed["family"] == f"random_{key}"].pivot(
                index="seed", columns="model", values="fusion_benefit")
            nominal_rate_gain = float(by_model[target].mean())
            robust_rate_gain = None
            if target == "v2_robust":
                table = per_seed[per_seed["family"] == f"worst_{key}"]
                lb = table[table["model"] == "random_control"].set_index("seed")["worst_lower"]
                ub = table[table["model"] == target].set_index("seed")["worst_upper"]
                robust_rate_gain = float((lb - ub).mean())
            rates.append({"requested_rate": rate, "nominal_gain": nominal_rate_gain, "robust_gain": robust_rate_gain})
        pd.DataFrame(rates).to_csv(self.run / "rate_goal_checks.csv", index=False)
        # At full availability the adversarial assignment is unique.
        passed_rates = sum(row["nominal_gain"] > 0 and row["robust_gain"] is not None and row["robust_gain"] > 0
                           for row in rates if 0 < row["requested_rate"] < 1)
        accept = float(gain["acceptance_given_optional"].mean())
        a_used = float(gain["audio_acceptance_given_available"].mean())
        v_used = float(gain["video_acceptance_given_available"].mean())
        lower = compare["nominal"]["ci95"]
        robust_ci = compare.get("robust", {}).get("ci95")
        certified_nominal = bool(lower and lower[0] > 0 and compare["nominal_cluster_ci95"][0] > 0)
        certified_robust = bool(robust_ci and robust_ci[0] > 0)
        utilized = bool(min(accept, a_used, v_used) >= self.config["minimum_acceptance"] and
                        gain[["audio_contribution", "video_contribution"]].mean().max() > 0)
        directional = bool((gain["fusion_benefit"].mean() > 0) and
                           ("conservative_worst_gain" in paired and paired["conservative_worst_gain"].mean() > 0))
        goals = {
            "benchmark": "independent_confirmation" if confirm else "development_previously_examined",
            "smoke": selection["smoke"], "target": target, "seed_count": len(gain),
            "validation_nominal_gain": selection["validation_nominal_gain"],
            "robust_stage_available": selection["selected_robust"] is not None,
            "acceptance_given_optional": accept, "audio_acceptance": a_used, "video_acceptance": v_used,
            "statistics": compare, "both_directional_gains_positive": directional,
            "nominal_statistical_goal_met": certified_nominal, "robust_statistical_goal_met": certified_robust,
            "utilization_goal_met": utilized,
            "interior_rates_meeting_both_directionally": passed_rates,
            "research_goals_confirmed": bool(confirm and not selection["smoke"] and len(gain) >= 5 and
                                             certified_nominal and certified_robust and utilized and passed_rates >= 3),
        }
        write_json(self.run / "goal_check.json", goals)
        plot(self.run, valid.reset_index(), worst.reset_index())


def control_name(spec):
    return f"{spec.rule}/{'reject' if spec.reject else 'soft'}/{spec.threshold:g}"


def from_record(record, name):
    return Experiment(**{**record, "name": name, "arch": Architecture(**record["arch"]),
                         "control": Control(**record["control"])})


def plot(run, ordinary, worst):
    nominal = ordinary.groupby("model")["fusion_benefit"].mean()
    risk = worst.groupby("model")["cross_entropy"].mean()
    favorites = ("text_anchor", "modality_dropout", "v1_style_robust", "random_control", "v2_robust")
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for name in favorites:
        if name in nominal.index:
            ax.scatter(nominal.loc[name], risk.loc[name], label=name.replace("_", " "))
    ax.axvline(0, color="gray", linewidth=1)
    ax.grid(alpha=.2)
    ax.set(xlabel="Nominal loss reduction versus the text anchor",
           ylabel="Worst feasible cross-entropy",
           title="Utility and robustness at 50% audio and video availability")
    ax.legend()
    fig.savefig(run / "fusion_tradeoff.png", dpi=150)
    plt.close(fig)

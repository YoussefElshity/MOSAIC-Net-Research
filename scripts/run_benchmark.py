"""Run one setting of the allocation-robustness benchmark (prereg/analysis_plan.md).

For a dataset (and optionally a RoBERTa anchor input) this script
1. selects the MOSAIC-Net architecture, controller and robust objective on validation (or loads a
   locked selection),
2. tunes MissModal, Group DRO and MMIN-style imputation with the same 27-configuration validation
   budget,
3. evaluates the anchor, modality dropout, matched random, robust and the three tuned baselines on
   the test fold with the shared policy suite, and saves every model's test logits for all four
   availability codes so that adversaries and cluster bootstraps can be computed afterwards
   (scripts/analyze_benchmark.py).

    python -m scripts.run_benchmark --config mosaic_v2/configs/bench_mosi_glove.json \
        --data data/mosi_raw.pkl --folds mosaic_v2/configs/mosi_folds.json \
        --proxy data/derived/mosi_roberta.npz --lock <selection.json> --resume <run> --resume <run>
"""

import argparse
import itertools
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from mosaic_v2.evaluation import export_tables, policy_suite
from mosaic_v2.models import Anchor, Architecture, FusionModel
from mosaic_v2.study import Control, Fitted, from_record, identity, source_identity, write_json
from mosaic_v2.training import collect, seed_everything
from scripts import benchlib as B
from scripts.run_tuned_missmodal import TunedStudy, backbones


class BenchStudy(TunedStudy):
    def __init__(self, config, data, output, folds, resumes, device, reference=None):
        if reference is not None:
            config = {**config, "text_reference_sha256": reference["sha256"]}
        super().__init__(config, data, output, folds, None, device)
        self.resumes = [Path(r) for r in resumes or []]
        if reference is not None:
            self.dimensions[0] = B.swap_reference(self.splits, reference)
            self.context["text_reference_sha256"] = reference["sha256"]
            write_json(self.run / "run_config.json", {"context": self.context, "config": config})

    def load_or_fit(self, key, factory):
        name = f"{key}.pt"
        if not (self.checkpoints / name).exists():
            self.resume = next((r for r in self.resumes if (r / "checkpoints" / name).exists()), None)
        try:
            return super().load_or_fit(key, factory)
        finally:
            self.resume = None

    def extra(self, method, arch, seed, anchor, learning_rate, weight):
        if method == "missmodal":
            return self.missmodal(arch, seed, anchor, learning_rate, weight)
        seed_everything(seed)
        frozen = Anchor(self.dimensions[0], self.config["anchor_width"])
        frozen.load_state_dict(anchor.checkpoint["state"])
        model = (B.ImputeFusion if method == "impute" else FusionModel)(self.dimensions, frozen, arch).to(self.device)
        cfg = replace(self.cfg, learning_rate=learning_rate)
        key = identity([self.context, seed, asdict(arch), method, weight, asdict(cfg), anchor.key])
        saved = self.load_or_fit(key, lambda: B.fit_extra(
            model, self.splits["fit"], self.splits["valid"], self.device, cfg, seed, method, weight))
        model.load_state_dict(saved["state"])
        return Fitted(key, model.eval(), saved, None)


def select(study, dev):
    anchors = {seed: study.anchor(seed) for seed in dev}
    anchor_losses = {seed: study.score(a, seed, "anchor", "text_anchor", 0)["nominal_loss"] for seed, a in anchors.items()}
    arch, _, sequence = study.architectural_screen(dev, anchors, anchor_losses)
    ctrl, gain = study.controller_screen(arch, dev, anchors, anchor_losses)
    study.diagnose_nominal_signal(arch, dev, anchors)
    print(f"Nominal validation screen: gain {gain:.5f}, controller {ctrl.rule}", flush=True)
    # The plan runs the robust stage in every setting, whatever the nominal screen says.
    winner, _ = study.robust_screen(arch, ctrl, dev, anchors, anchor_losses)
    print(f"Robust validation selection: {winner.name}", flush=True)
    return {
        "source_dataset_sha256": study.context["dataset_sha256"], "source_identity": study.context["source"],
        "selected_architecture": asdict(arch), "selected_controller": asdict(ctrl),
        "selected_robust": asdict(winner), "validation_nominal_gain": gain, "passed_nominal_screen": gain > 0,
        "robust_stage_forced": gain <= 0, "smoke": False, "sequential": sequence,
    }


def tune(study, selection, dev, out):
    arch = Architecture(**selection["selected_architecture"])
    anchors = {seed: study.anchor(seed) for seed in dev}
    anchor_losses = {seed: study.score(a, seed, "anchor", "text_anchor", 0)["nominal_loss"] for seed, a in anchors.items()}
    choices = {}
    for method, weights in B.METHOD_WEIGHTS.items():
        grid = list(itertools.product(backbones(arch, study.config["width"]).items(), B.LEARNING_RATES, weights))
        assert len(grid) == 27
        rows = []
        for (name, spec), lr, weight in grid:
            label = f"{method}/{name}/lr{lr:g}/w{weight:g}"
            for seed in dev:
                fitted = study.extra(method, spec, seed, anchors[seed], lr, weight)
                row = study.score(fitted, seed, f"{method}_tuning", label, anchor_losses[seed], robust=True)
                rows.append({**row, "method": method, "backbone": name, "learning_rate": lr, "weight": weight})
            print(f"{label:<40} score {np.mean([r['score'] for r in rows[-len(dev):]]):.5f}", flush=True)
        search = pd.DataFrame(rows)
        search.to_csv(out / f"{method}_tuning.csv", index=False)
        ranked = (search.groupby(["model", "backbone", "learning_rate", "weight"], sort=False)
                  [["score", "nominal_loss", "worst_upper", "nominal_gain"]].mean().reset_index().sort_values("score"))
        best = ranked.iloc[0]
        choices[method] = {"backbone": best.backbone, "learning_rate": float(best.learning_rate),
                           "weight": float(best.weight), "validation_score": float(best.score),
                           "architecture": asdict(backbones(arch, study.config["width"])[best.backbone]),
                           "configurations": len(grid), "development_seeds": dev}
        print("Selected", method, choices[method], flush=True)
    write_json(out / "baseline_selection.json", choices)
    return choices


def independent_proxy(study, proxy):
    test = study.splits["test"]
    if proxy == "logistic":
        def features(split):
            parts = []
            for x, mask in zip(split.features, split.steps):
                count = mask.sum(1, keepdims=True).clip(min=1)
                avg = x.sum(1) / count
                parts += [avg, np.sqrt(np.maximum(0, (x * x).sum(1) / count - avg * avg))]
            return np.concatenate(parts, 1)
        fit = study.splits["fit"]
        model = LogisticRegression(C=0.1, max_iter=1000).fit(features(fit), fit.labels)
        return model.predict_proba(features(test))[:, 1], "logistic regression on all sensors (fit split)"
    return B.proxy_for(test, B.load_reference(proxy)), f"zero-shot RoBERTa sentiment ({Path(proxy).name})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--folds")
    parser.add_argument("--reference", help="RoBERTa .npz whose embeddings replace the anchor input")
    parser.add_argument("--proxy", required=True, help="RoBERTa .npz (zero-shot proxy) or 'logistic'")
    parser.add_argument("--lock", help="Existing selection.json to reuse for the MOSAIC-Net choices")
    parser.add_argument("--resume", action="append", default=[])
    parser.add_argument("--output", default="output/benchmark_v3")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    reference = B.load_reference(args.reference) if args.reference else None
    study = BenchStudy(config, args.data, args.output, args.folds, args.resume, "cpu", reference)
    write_json(study.run / "prereg.json", {"analysis_plan_sha256": B.plan_digest()})
    dev = config["development_seeds"]
    if args.lock:
        selection = json.loads(Path(args.lock).read_text(encoding="utf-8"))
        if selection["source_identity"] != source_identity():
            raise ValueError("The package changed after the locked selection.")
        selection = {**selection, "locked_from": str(args.lock)}
    else:
        selection = select(study, dev)
    write_json(study.run / "selection.json", selection)
    choices = tune(study, selection, dev, study.run)
    pd.DataFrame(study.validation_rows).to_csv(study.run / "validation_search.csv", index=False)

    # Test evaluation happens only now, after every selection file of this setting exists.
    arch = Architecture(**selection["selected_architecture"])
    control = Control(**selection["selected_controller"])
    robust = from_record(selection["selected_robust"], "v2_robust")
    base = study.experiments(arch, control, robust, {}, [], confirm=True)
    test = study.splits["test"]
    proxy, proxy_name = independent_proxy(study, args.proxy)
    stored = {}
    for seed in config["final_seeds"]:
        anchor = study.anchor(seed)
        reference_logits = collect(anchor.model, test, study.device, study.cfg.batch)["logits"][:, 0]
        cases = policy_suite(test, reference_logits, config["rates"], config["policy_draws"], 77101,
                             config["structured_policies"])
        fitted = [("text_anchor", anchor)] + [(exp.name, study.model(exp, seed, anchor)) for exp in base]
        fitted += [(f"{m}_tuned", study.extra(m, Architecture(**c["architecture"]), seed, anchor,
                                              c["learning_rate"], c["weight"])) for m, c in choices.items()]
        for name, model in fitted:
            study.record(seed, name, model, reference_logits, cases)
            logits = collect(model.model, test, study.device, study.cfg.batch, model.controller)["logits"]
            stored[f"{name}__{seed}"] = logits.numpy().astype(np.float32)
        export_tables(study.run, study.mask_rows, study.fit_rows, study.validation_rows)
    np.savez_compressed(study.run / "test_logits.npz", labels=test.labels, groups=test.groups, ids=test.ids,
                        anchor_steps=test.steps[0].sum(1), proxy=proxy, **stored)
    write_json(study.run / "test_manifest.json", {
        "models": sorted({k.split("__")[0] for k in stored}), "seeds": config["final_seeds"],
        "proxy": proxy_name, "eval_solver_limit": config["eval_solver_limit"], "test_clips": len(test),
        "analysis_plan_sha256": B.plan_digest()})
    print(f"Finished {config['name']} in {study.run}", flush=True)


if __name__ == "__main__":
    main()

"""Tune the MissModal-style missing-modality baseline with the selected model's validation budget.

The selected MOSAIC-Net model was chosen from 27 validation configurations, each fitted with the five
development seeds. This script gives the MissModal binary adaptation the same budget: a 3 x 3 x 3 grid over
backbone, learning rate and alignment weight, scored on validation only with the robust model's
checkpoint criterion (0.75 ordinary CE + 0.25 worst-case CE upper bound). The winner is refitted with the
five final seeds and evaluated with the unchanged test protocol next to the anchor, the matched random
control and the robust model, which are reloaded from the pilot checkpoints when --resume is given.

The package modules are not modified, so the source digests, anchor checkpoints and test cases match
the pilot run exactly.
"""

import argparse
import itertools
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from mosaic_v2 import training
from mosaic_v2.evaluation import cluster_interval, export_tables, paired_stats, policy_suite
from mosaic_v2.models import Anchor, Architecture, FusionModel
from mosaic_v2.study import Control, Experiment, Fitted, Study, from_record, identity, write_json
from mosaic_v2.training import collect, fit, seed_everything

PILOT = "mosi_five_seed_pilot_5fcf494532d0"
LEARNING_RATES = (0.00025, 0.0005, 0.001)
ALIGNMENT_WEIGHTS = (0.03, 0.1, 0.3)


def backbones(selected, width):
    return {
        "early_w32": Architecture(width=width, fusion="early"),
        "early_w64": Architecture(width=2 * width, fusion="early"),
        "anchored": selected,
    }


def weighted_alignment(weight):
    """MissModal's three terms with the geometric and distribution weights set to `weight` (0.1 in the pilot)."""
    def loss(candidates, labels, masks):
        rows = torch.arange(len(labels), device=labels.device)
        complete = candidates.features[:, 3]
        incomplete = candidates.features[rows, masks]
        normalized = F.normalize(complete, dim=1) @ F.normalize(incomplete, dim=1).T / 0.1
        geometric = (F.cross_entropy(normalized, rows) + F.cross_entropy(normalized.T, rows)) * 0.5

        def kernel(x, y):
            return torch.exp(-torch.cdist(x, y).square() / x.shape[1]).mean()

        distribution = kernel(complete, complete) + kernel(incomplete, incomplete) - 2 * kernel(complete, incomplete)
        semantics = F.cross_entropy(candidates.logits[rows, masks], labels)
        return weight * geometric + weight * distribution + semantics
    return loss


class TunedStudy(Study):
    def missmodal(self, arch, seed, anchor, learning_rate, weight):
        seed_everything(seed)
        frozen = Anchor(self.dimensions[0], self.config["anchor_width"])
        frozen.load_state_dict(anchor.checkpoint["state"])
        model = FusionModel(self.dimensions, frozen, arch).to(self.device)
        cfg = replace(self.cfg, learning_rate=learning_rate)
        key = identity([self.context, seed, asdict(arch), "missmodal_tuned", weight, asdict(cfg), anchor.key])
        original = training.alignment_loss
        training.alignment_loss = weighted_alignment(weight)
        try:
            # Checkpoint epochs by the same combined validation score as the robust model.
            saved = self.load_or_fit(key, lambda: fit(
                model, self.splits["fit"], self.splits["valid"], self.device, cfg, seed,
                "missmodal", checkpoint_under_both=True,
            ))
        finally:
            training.alignment_loss = original
        model.load_state_dict(saved["state"])
        return Fitted(key, model.eval(), saved, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--config", default="mosaic_v2/configs/pilot.json")
    parser.add_argument("--selection", default=f"output/mosaic_v2/{PILOT}/selection.json")
    parser.add_argument("--resume", help="Pilot run folder with checkpoints/ to reuse the anchor and models.")
    parser.add_argument("--output", default="output/mosaic_v2_tuned_missmodal")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    selection = json.loads(Path(args.selection).read_text(encoding="utf-8"))
    folds = Path("mosaic_v2/configs/mosi_folds.json")
    study = TunedStudy(config, args.data, args.output, folds, args.resume, args.device)
    if study.context["dataset_sha256"] != selection["source_dataset_sha256"]:
        raise ValueError("The feature file differs from the one used for the pilot selection.")
    if study.context["source"] != selection["source_identity"]:
        raise ValueError("The package source differs from the pilot revision.")
    tuned_dir = study.run / "tuned_missmodal"
    tuned_dir.mkdir(exist_ok=True)

    selected = Architecture(**selection["selected_architecture"])
    grid = list(itertools.product(backbones(selected, config["width"]).items(), LEARNING_RATES, ALIGNMENT_WEIGHTS))
    assert len(grid) == 27, "The budget must match the selected model's 27 validation configurations."

    # Validation-only tuning on the development seeds.
    rows = []
    dev = config["development_seeds"]
    anchors = {seed: study.anchor(seed) for seed in dev}
    anchor_losses = {seed: study.score(anchors[seed], seed, "anchor", "text_anchor", 0)["nominal_loss"] for seed in dev}
    for (name, arch), lr, weight in grid:
        label = f"{name}/lr{lr:g}/align{weight:g}"
        for seed in dev:
            fitted = study.missmodal(arch, seed, anchors[seed], lr, weight)
            row = study.score(fitted, seed, "missmodal_tuning", label, anchor_losses[seed], robust=True)
            rows.append({**row, "backbone": name, "learning_rate": lr, "alignment_weight": weight})
        print(f"{label:<32} score {np.mean([r['score'] for r in rows[-len(dev):]]):.5f}", flush=True)
    search = pd.DataFrame(rows)
    search.to_csv(tuned_dir / "tuning_search.csv", index=False)
    ranked = (search.groupby(["model", "backbone", "learning_rate", "alignment_weight"], sort=False)
              [["score", "nominal_loss", "worst_upper", "nominal_gain"]].mean().reset_index().sort_values("score"))
    ranked.to_csv(tuned_dir / "validation_ranking.csv", index=False)
    best = ranked.iloc[0]
    choice = {"backbone": best.backbone, "learning_rate": float(best.learning_rate),
              "alignment_weight": float(best.alignment_weight),
              "architecture": asdict(backbones(selected, config["width"])[best.backbone]),
              "validation_score": float(best.score), "configurations": len(grid), "development_seeds": dev}
    write_json(tuned_dir / "selection.json", choice)
    print("Selected", choice, flush=True)

    # Test evaluation with the pilot protocol and final seeds.
    arch = Architecture(**choice["architecture"])
    robust = from_record(selection["selected_robust"], "v2_robust")
    base = study.experiments(selected, Control(**selection["selected_controller"]), robust, {}, [], confirm=True)
    named = {exp.name: exp for exp in base}
    untuned = Experiment("missmodal_binary_adaptation", Architecture(width=config["width"], fusion="early"), "missmodal")
    test = study.splits["test"]
    for seed in config["final_seeds"]:
        anchor = study.anchor(seed)
        reference = collect(anchor.model, test, study.device, study.cfg.batch)["logits"][:, 0]
        cases = policy_suite(test, reference, config["rates"], config["policy_draws"], 77101,
                             config["structured_policies"])
        study.record(seed, "text_anchor", anchor, reference, cases)
        for name in ("random_control", "v2_robust", "modality_dropout"):
            study.record(seed, name, study.model(named[name], seed, anchor), reference, cases)
        study.record(seed, "missmodal_binary_adaptation", study.model(untuned, seed, anchor), reference, cases)
        tuned = study.missmodal(arch, seed, anchor, choice["learning_rate"], choice["alignment_weight"])
        study.record(seed, "missmodal_tuned", tuned, reference, cases)

    per_seed = export_tables(tuned_dir, study.mask_rows, study.fit_rows, study.validation_rows)
    ordinary = per_seed[per_seed.family == "random_0.5_0.5"].pivot(index="seed", columns="model", values="cross_entropy")
    worst = per_seed[per_seed.family == "worst_0.5_0.5"]
    upper = worst.pivot(index="seed", columns="model", values="worst_upper")
    lower = worst.pivot(index="seed", columns="model", values="worst_lower")
    stats = {
        # Positive values favour the second-named model.
        "worst_tuned_minus_robust_conservative": paired_stats(lower["missmodal_tuned"] - upper["v2_robust"]),
        "worst_tuned_minus_anchor": paired_stats(lower["missmodal_tuned"] - upper["text_anchor"]),
        "ordinary_tuned_minus_robust": paired_stats(ordinary["missmodal_tuned"] - ordinary["v2_robust"]),
        "nominal_gain_tuned_over_anchor": paired_stats(ordinary["text_anchor"] - ordinary["missmodal_tuned"]),
        "nominal_gain_tuned_cluster_ci95": cluster_interval(study.clip_deltas["missmodal_tuned"], test.groups),
        "tuning_gain_worst_untuned_minus_tuned": paired_stats(
            worst.pivot(index="seed", columns="model", values="cross_entropy")["missmodal_binary_adaptation"]
            - worst.pivot(index="seed", columns="model", values="cross_entropy")["missmodal_tuned"]),
        "all_worst_certified": bool(all(row["certified"] for row in study.mask_rows if row["family"] == "worst_0.5_0.5")),
    }
    write_json(tuned_dir / "comparison.json", stats)
    print(json.dumps(stats, indent=1), flush=True)


if __name__ == "__main__":
    main()

"""Test whether matched audio improves the frozen V2 MOSI text anchor."""

import argparse
import json
from pathlib import Path

from mosaic_v2 import study as v2_study
from mosaic_v2.data import digest
from mosaic_v2.evaluation import cluster_interval
from mosaic_v2.models import TemporalEncoder
from mosaic_v2.training import batches, cpu_state, seed_everything

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F


SHUFFLE_SEED = 4101
AVAILABILITY_SEED = 5401
DRAWS = 10
CONDITIONS = ("text_only", "matched_audio", "shuffled_audio")
COMPARISONS = ("gain_over_text", "gain_over_shuffled")


def cross_video_shuffles(groups, draws=DRAWS, seed=SHUFFLE_SEED):
    """Assign every validation audio track once per draw, across source videos."""
    n = len(groups)
    _, counts = np.unique(groups, return_counts=True)
    if n < 2 or counts.max() * 2 > n:
        raise ValueError("Cross-video shuffling requires at least half the clips outside each source video.")
    allowed = groups[:, None] != groups[None, :]
    rng = np.random.default_rng(seed)
    permutations = []
    for _ in range(draws):
        _, donors = linear_sum_assignment(np.where(allowed, rng.random((n, n)), np.inf))
        permutations.append(donors)
    return np.stack(permutations)


def half_availability(n):
    rng = np.random.default_rng(AVAILABILITY_SEED)
    masks = np.zeros((DRAWS, n), dtype=bool)
    for mask in masks:
        mask[rng.permutation(n)[:n // 2]] = True
    return masks


class AudioCorrection(nn.Module):
    def __init__(self, audio_size, text_width, width):
        super().__init__()
        self.audio = TemporalEncoder(audio_size, width, "mean")
        self.head = nn.Sequential(nn.Linear(text_width + width, width), nn.GELU(), nn.Linear(width, 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, text, anchor_logits, audio, steps, available):
        steps = steps & available[:, None]
        _, summary = self.audio(audio, steps)
        delta = self.head(torch.cat((text, summary), dim=1))
        return torch.where(steps.any(1, keepdim=True), anchor_logits + delta, anchor_logits)


def audio_inputs(split, donors, device):
    return (torch.from_numpy(split.features[1][donors]).to(device),
            torch.from_numpy(split.steps[1][donors]).to(device))


@torch.no_grad()
def anchor_inputs(anchor, split, indices, device):
    text = anchor.encoder(torch.from_numpy(split.reference[indices]).to(device))
    labels = torch.from_numpy(split.labels[indices]).to(device)
    return text, anchor.head(text), labels


def fit_correction(correction, anchor, fit, cfg, seed, device):
    optimizer = torch.optim.AdamW(correction.parameters(), lr=cfg.learning_rate,
                                 weight_decay=cfg.decay, foreach=False)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
    correction.train()
    for epoch in range(1, cfg.epochs + 1):
        for indices in batches(rng.permutation(len(fit)), cfg.batch):
            text, anchor_logits, labels = anchor_inputs(anchor, fit, indices, device)
            audio, steps = audio_inputs(fit, indices, device)
            available = torch.ones(len(indices), dtype=torch.bool, device=device)
            optimizer.zero_grad(set_to_none=True)
            prediction = correction(text, anchor_logits, audio, steps, available)
            loss = F.cross_entropy(prediction, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite audio training loss in epoch {epoch}.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(correction.parameters(), 5.0)
            optimizer.step()
    return {"state": cpu_state(correction), "epochs": cfg.epochs}


@torch.no_grad()
def score_validation(correction, anchor, valid, shuffles, masks, batch_size, device):
    correction.eval()
    n = len(valid)
    text_losses = np.empty(n, dtype=np.float64)
    donors = np.vstack((np.arange(n), shuffles))
    audio_losses = np.empty(donors.shape, dtype=np.float64)
    for indices in batches(np.arange(n), batch_size):
        text, anchor_logits, labels = anchor_inputs(anchor, valid, indices, device)
        text_losses[indices] = F.cross_entropy(anchor_logits, labels, reduction="none").cpu().numpy()
        available = torch.ones(len(indices), dtype=torch.bool, device=device)
        for order, tracks in enumerate(donors):
            audio, steps = audio_inputs(valid, tracks[indices], device)
            logits = correction(text, anchor_logits, audio, steps, available)
            audio_losses[order, indices] = F.cross_entropy(logits, labels, reduction="none").cpu().numpy()
    full = np.stack((text_losses, audio_losses[0], audio_losses[1:].mean(axis=0)))
    # Missing audio returns the anchor exactly. Average each condition over the same masks.
    half = np.where(masks[:, None, :], full[None, :, :], text_losses).mean(axis=0)
    return np.stack((full, half))


def summarize_condition(clip_losses, groups):
    text, matched, shuffled = clip_losses.transpose(1, 0, 2)
    return {
        "mean_cross_entropy": dict(zip(CONDITIONS, clip_losses.mean(axis=(0, 2)).tolist())),
        "comparisons": {
            name: {"mean": float(gains.mean()), "ci95_source_video": cluster_interval(gains, groups)}
            for name, gains in zip(COMPARISONS, (text - matched, shuffled - matched))
        },
    }


def decision(comparisons):
    results = [comparisons[name] for name in COMPARISONS]
    if any(result["mean"] <= 0 for result in results):
        return "do_not_advance"
    if all(result["ci95_source_video"][0] > 0 for result in results):
        return "advance_to_locked_mosei"
    return "inconclusive"


def run(data, output="output/mosaic_v2", device="auto", resume=None):
    configs = Path(v2_study.__file__).with_name("configs")
    settings = json.loads((configs / "pilot.json").read_text(encoding="utf-8"))
    script_digest = digest(__file__)
    settings.update(name="mosi_audio_probe", audio_probe_sha256=script_digest)
    study = v2_study.Study(settings, data, output, configs / "mosi_folds.json", resume, device)
    fit, valid = study.splits["fit"], study.splits["valid"]
    audit_path = study.run / "data_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    audit["eligible_test"] = audit.pop("evaluated_test")
    audit["evaluated_test"] = 0
    v2_study.write_json(audit_path, audit)

    shuffles = cross_video_shuffles(valid.groups)
    masks = half_availability(len(valid))
    seeds = settings["development_seeds"]
    rows, losses = [], []
    for seed in seeds:
        anchor = study.anchor(seed)
        seed_everything(seed)
        correction = AudioCorrection(study.dimensions[1], settings["anchor_width"], settings["width"]).to(study.device)
        key = v2_study.identity([anchor.key, script_digest, study.config["train"], settings["width"]])
        fitted = study.load_or_fit(key, lambda: fit_correction(
            correction, anchor.model, fit, study.cfg, seed, study.device,
        ))
        correction.load_state_dict(fitted["state"])
        scores = score_validation(correction, anchor.model, valid, shuffles, masks, study.cfg.batch, study.device)
        losses.append(scores)
        for rate, values in zip((1.0, 0.5), scores):
            text, matched, shuffled = values.mean(axis=1).tolist()
            rows.append({"seed": seed, "audio_availability": rate,
                         **dict(zip(CONDITIONS, (text, matched, shuffled))),
                         "gain_over_text": text - matched, "gain_over_shuffled": shuffled - matched})
        print(f"Audio probe seed {seed} | validation CE {scores[0, 1].mean():.5f}", flush=True)

    full, half = np.asarray(losses).transpose(1, 0, 2, 3)
    primary = summarize_condition(full, valid.groups)
    secondary = summarize_condition(half, valid.groups)
    pd.DataFrame(rows).to_csv(study.run / "per_seed_results.csv", index=False)
    np.savez_compressed(study.run / "validation_design.npz", clip_ids=valid.ids, source_videos=valid.groups,
                        audio_donor_index=shuffles, half_audio_available=masks)
    v2_study.write_json(study.run / "audio_probe_summary.json", {
        "dataset": "CMU-MOSI", "scored_split": "validation", "scored_test_clips": 0,
        "fit_clips": len(fit), "validation_clips": len(valid), "validation_source_videos": len(set(valid.groups)),
        "development_seeds": seeds, "audio_correction_epochs": study.cfg.epochs,
        "shuffle_seed": SHUFFLE_SEED, "shuffle_draws": len(shuffles),
        "half_availability_seed": AVAILABILITY_SEED, "half_availability_draws": len(masks),
        "half_availability_clips_per_draw": len(valid) // 2,
        "interval_method": "Average seed and fixed-shuffle losses, then bootstrap recipient source videos.",
        "full_availability": primary, "half_availability": secondary,
        "decision": decision(primary["comparisons"]),
    })
    return study.run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Trusted MultiBench CMU-MOSI feature file.")
    parser.add_argument("--output", default="output/mosaic_v2")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--resume", help="Previous pilot or audio-probe directory with checkpoints.")
    args = parser.parse_args()
    print("Saved outputs", run(args.data, args.output, args.device, args.resume))


if __name__ == "__main__":
    main()

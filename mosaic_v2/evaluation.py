"""Shared policy suite, paired results, and empirical optimization bounds."""

from dataclasses import dataclass
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from .models import losses
from .policy import BITS, SUBSETS, budgets, random_mask, structured_mask, worst_assignment
from .training import batches, collect, mask_tensor


@dataclass
class Case:
    family: str
    policy: str
    budget: object
    mask: np.ndarray
    optimize: bool = False


def policy_suite(split, anchor_logits, rates, draws, seed, structured=True):
    n = len(split)
    rng = np.random.default_rng(seed)
    cases = []
    rate_pairs = [(value, value) for value in rates]
    if structured:
        rate_pairs.extend(((0.25, 0.75), (0.75, 0.25)))
    for a, v in dict.fromkeys(rate_pairs):
        quota = budgets(n, (a, v))
        group = f"{a:g}_{v:g}"
        for repetition in range(draws if a == v == 0.5 else min(draws, 2)):
            mask = random_mask(n, quota, rng)
            cases.append(Case(f"random_{group}", f"random_{group}_{repetition + 1}", quota, mask))
        cases.append(Case(f"worst_{group}", f"worst_{group}", quota, random_mask(n, quota, rng), True))
    if structured:
        quota = budgets(n, (0.5, 0.5))
        length = split.steps[0].sum(1)
        uncertainty = -anchor_logits.softmax(-1).max(-1).values.numpy()
        for name, priority in (("length", length), ("anchor_uncertainty", uncertainty)):
            for swap in (False, True):
                tag = f"{name}_{'reverse' if swap else 'forward'}"
                cases.append(Case(tag, tag, quota, structured_mask(priority, quota, swap)))
        for overlap in ("low", "high"):
            joint = budgets(n, (0.5, 0.5), overlap)
            mask = random_mask(n, joint, rng)
            cases.append(Case(f"joint_random_{overlap}", f"joint_random_{overlap}", joint, mask))
            cases.append(Case(f"joint_worst_{overlap}", f"joint_worst_{overlap}", joint, mask, True))
    return cases


def optional_rate(boolean, available):
    return float(boolean[available].mean()) if np.any(available) else None


def benefit_quality(info, labels):
    probability = info["probability"]
    if probability is None:
        return {}
    raw_losses = losses(info["raw"], torch.from_numpy(labels)).numpy()
    sign = (raw_losses[:, :1] - raw_losses)[:, 1:].ravel() > 0
    p = probability[:, 1:].numpy().ravel()
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(float(np.sum(bins == i)) / len(p) * abs(p[bins == i].mean() - sign[bins == i].mean())
              for i in np.unique(bins))
    return {
        "benefit_auroc": float(roc_auc_score(sign, p)) if np.unique(sign).size > 1 else None,
        "benefit_brier": float(np.mean((p - sign) ** 2)),
        "benefit_ece_10": float(ece),
    }


@torch.no_grad()
def latency_ms(model, controller, split, device, batch_size):
    ids = np.arange(min(batch_size, len(split)))
    batch = split.batch(ids, device)
    assignment = mask_tensor(np.full(len(ids), 3, dtype=np.int64), device)
    fused = hasattr(model, "candidates")
    times = []
    for repeat in range(4):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = perf_counter()
        if fused:
            model(batch, assignment, controller)
        else:
            model(batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if repeat:
            times.append(perf_counter() - started)
    return float(np.median(times)) * 1000 / len(ids)


def evaluate(model, controller, anchor_logits, split, cases, config, device):
    info = collect(model, split, device, config.batch, controller)
    table = losses(info["logits"], torch.from_numpy(split.labels)).numpy().astype(np.float64)
    raw = losses(info["raw"], torch.from_numpy(split.labels)).numpy().astype(np.float64)
    anchor_loss = torch.nn.functional.cross_entropy(
        anchor_logits, torch.from_numpy(split.labels), reduction="none").numpy().astype(np.float64)
    row_ids = np.arange(len(split))
    winners = info["accepted"].numpy()
    scores = info["logits"].softmax(-1)[..., 1].numpy()
    pred = info["logits"].argmax(-1).numpy()
    diagnostics = benefit_quality(info, split.labels)
    diagnostics.update({"predict_all_masks_ms": info["inference_ms_per_clip"],
                        "deployed_inference_ms": latency_ms(model, controller, split, device, config.batch),
                        "parameters": sum(x.numel() for x in model.parameters()) +
                                      (sum(x.numel() for x in controller.parameters()) if controller else 0)})
    oracle = np.column_stack([raw[:, [0, *choices]].min(1) for choices in SUBSETS])
    results, nominal_per_clip = [], []
    feasible = {}
    for case in cases:
        feasible.setdefault(case.budget, []).append(case.mask)
    for case in cases:
        mask = case.mask
        row = {"family": case.family, "policy": case.policy, "offline_worst_stress": case.optimize}
        if case.optimize:
            result = worst_assignment(table, case.budget, feasible[case.budget], config.solver_limit)
            mask = result.mask
            row.update({"worst_lower": result.lower, "worst_upper": result.upper,
                        "worst_excess_lower": result.lower - anchor_loss.mean(),
                        "worst_excess_upper": result.upper - anchor_loss.mean(),
                        "certified": result.certified, "solver_seconds": result.seconds,
                        "solver_gap": result.upper - result.lower, "solver_status": result.status})
        sample_loss = table[row_ids, mask]
        if case.family == "random_0.5_0.5":
            nominal_per_clip.append(sample_loss)
        used = winners[row_ids, mask]
        harmful = sample_loss > anchor_loss + 1e-6
        prediction = pred[row_ids, mask]
        row.update({
            "audio_rate": case.budget.audio / len(split), "video_rate": case.budget.video / len(split),
            **{f"mask_{k:02b}_count": int((mask == k).sum()) for k in range(4)},
            "cross_entropy": sample_loss.mean(), "accuracy": accuracy_score(split.labels, prediction),
            "macro_f1": f1_score(split.labels, prediction, average="macro", labels=[0, 1], zero_division=0),
            "class_auroc": roc_auc_score(split.labels, scores[row_ids, mask]),
            "fusion_benefit": (anchor_loss - sample_loss).mean(),
            "harmful_fusion": harmful.mean(), "harmful_given_optional": optional_rate(harmful, mask > 0),
            "acceptance_given_optional": optional_rate(used > 0, mask > 0),
            "audio_acceptance_given_available": optional_rate(used & 1 != 0, mask & 1 != 0),
            "video_acceptance_given_available": optional_rate(used & 2 != 0, mask & 2 != 0),
            "audio_contribution": (table[:, 0] - table[:, 1]).mean(),
            "video_contribution": (table[:, 0] - table[:, 2]).mean(),
            "joint_contribution": (table[:, 0] - table[:, 3]).mean(),
            "joint_interaction": (table[:, 1] + table[:, 2] - table[:, 3] - table[:, 0]).mean(),
            "offline_oracle_benefit": (anchor_loss - oracle[row_ids, mask]).mean(),
            **diagnostics,
        })
        if case.family == "worst_0.5_0.5":
            partitions = range(0, len(split), config.batch)
            blocks = []
            for start in partitions:
                block = table[start:start + config.batch]
                quota = budgets(len(block), (0.5, 0.5))
                fallback = random_mask(len(block), quota, np.random.default_rng(9301 + start))
                blocks.append((len(block), worst_assignment(block, quota, [fallback], config.solver_limit)))
            # An odd final batch naturally gives the global floor. If a custom batch
            # size changes totals, report both realized values for interpretation.
            row["partitioned_worst_lower"] = sum(n * result.lower for n, result in blocks) / len(split)
            row["partitioned_worst_upper"] = sum(n * result.upper for n, result in blocks) / len(split)
            row["partitioned_stress_budget"] = sum(n // 2 for n, _ in blocks) / len(split)
        results.append(row)
    clip_deltas = anchor_loss - np.mean(nominal_per_clip, axis=0) if nominal_per_clip else None
    return results, clip_deltas


def paired_stats(values, seed=4307):
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    out = {"n": n, "mean": float(values.mean()), "std": None, "ci95": None, "signflip_p_two_sided": None,
           "positive": int((values > 0).sum())}
    if n > 1:
        rng = np.random.default_rng(seed)
        sampled = values[rng.integers(n, size=(5000, n))].mean(1)
        out["std"] = float(values.std(ddof=1))
        out["ci95"] = np.quantile(sampled, (0.025, 0.975)).tolist()
        signs = (np.array(list(product((-1, 1), repeat=n))) if n <= 15 else
                 rng.choice((-1, 1), size=(10000, n)))
        extreme = int(np.sum(np.abs(signs @ values / n) >= abs(values.mean()) - 1e-12))
        out["signflip_p_two_sided"] = (extreme / len(signs) if n <= 15 else (extreme + 1) / (len(signs) + 1))
    return out


def cluster_interval(clip_deltas, groups):
    # Average the matched seed contrasts first, then resample source videos.
    gains = np.mean(clip_deltas, axis=0)
    _, index = np.unique(groups, return_inverse=True)
    sums = np.bincount(index, weights=gains)
    counts = np.bincount(index)
    rng = np.random.default_rng(6109)
    draw = rng.integers(len(counts), size=(5000, len(counts)))
    sampled = sums[draw].sum(1) / counts[draw].sum(1)
    return np.quantile(sampled, (0.025, 0.975)).tolist()


def export_tables(run_dir, rows, fit_rows, validation_rows):
    masks = pd.DataFrame(rows)
    masks.to_csv(run_dir / "mask_results.csv", index=False)
    keys = ["model", "seed", "family"]
    if len(masks):
        metrics = [name for name in masks.select_dtypes(include=["number"]).columns if name not in keys]
        per_seed = masks.groupby(keys, sort=False)[metrics].mean().reset_index()
        per_seed.to_csv(run_dir / "per_seed_results.csv", index=False)
        summary = per_seed.groupby(["model", "family"], sort=False)[metrics].agg(["mean", "std"])
        summary.columns = ["_".join(item) for item in summary.columns]
        summary.reset_index().to_csv(run_dir / "summary.csv", index=False)
    else:
        per_seed = pd.DataFrame()
    pd.DataFrame(fit_rows).to_csv(run_dir / "training_runs.csv", index=False)
    pd.DataFrame(validation_rows).to_csv(run_dir / "validation_search.csv", index=False)
    return per_seed

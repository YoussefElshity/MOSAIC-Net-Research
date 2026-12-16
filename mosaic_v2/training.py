"""Training uses fit labels. Controller supervision uses separate calibration clips."""

from dataclasses import asdict, dataclass
from time import perf_counter
import copy
import math
import os
import random

import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.nn import functional as F

from .models import BenefitHead, Candidates, losses
from .policy import budgets, random_mask, worst_assignment


@dataclass(frozen=True)
class Training:
    epochs: int
    batch: int = 64
    learning_rate: float = 0.001
    decay: float = 0.001
    patience: int = 5
    solver_limit: float = 2.0
    robust_weight: float = 0.5
    tail_fraction: float = 0.2
    rates: tuple[float, float] = (0.5, 0.5)


def seed_everything(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def cpu_state(model):
    return {key: x.detach().cpu().clone() for key, x in model.state_dict().items()}


def batches(order, size):
    for start in range(0, len(order), size):
        yield order[start:start + size]


def mask_tensor(values, device):
    return torch.as_tensor(values, dtype=torch.long, device=device)


@torch.no_grad()
def collect(model, split, device, batch_size, controller=None):
    model.eval()
    items, descriptors, chosen, probabilities = [], [], [], []
    elapsed = 0.0
    for ids in batches(np.arange(len(split)), batch_size):
        batch = split.batch(ids, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        if hasattr(model, "candidates"):
            raw = model.candidates(batch)
            if controller is None:
                scores = raw.logits
                accepted = torch.arange(4, device=device).expand(len(ids), -1)
            else:
                scores, accepted, score_probability = controller(raw)
                probabilities.append(score_probability.cpu())
            descriptors.append(raw.features.cpu())
            items.append((scores.cpu(), raw.logits.cpu()))
            chosen.append(accepted.cpu())
        else:
            scores = model(batch)[:, None].expand(-1, 4, -1)
            items.append((scores.cpu(), scores.cpu()))
            chosen.append(torch.zeros_like(scores[..., 0], dtype=torch.long).cpu())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed += perf_counter() - start
    logits, candidates = (torch.cat(values) for values in zip(*items))
    return {
        "logits": logits, "raw": candidates, "features": torch.cat(descriptors) if descriptors else None,
        "accepted": torch.cat(chosen), "probability": torch.cat(probabilities) if probabilities else None,
        "inference_ms_per_clip": elapsed * 1000 / len(split),
    }


def validation(model, split, device, cfg, controller=None, robust=False):
    info = collect(model, split, device, cfg.batch, controller)
    table = losses(info["logits"], torch.from_numpy(split.labels)).numpy()
    rng = np.random.default_rng(3107)
    quota = budgets(len(split), cfg.rates)
    masks = [random_mask(len(split), quota, rng) for _ in range(5)]
    ordinary = float(np.mean([table[np.arange(len(split)), mask].mean() for mask in masks]))
    if not robust:
        return {"nominal_loss": ordinary, "score": ordinary}
    worst = worst_assignment(table, quota, masks, cfg.solver_limit)
    return {"nominal_loss": ordinary, "worst_lower": worst.lower, "worst_upper": worst.upper,
            "worst_certified": worst.certified, "score": 0.75 * ordinary + 0.25 * worst.upper}


def weight_at(schedule, epoch, epochs, maximum, previous):
    if schedule == "fixed":
        return maximum
    if schedule == "linear":
        return maximum * min(1.0, epoch / max(1, math.ceil(epochs * 0.65)))
    if schedule == "adaptive":
        # Adjust future epochs using validation harm from the previous epoch only.
        if previous is None:
            return maximum * 0.25
        gap = max(0.0, previous["worst_upper"] - previous["nominal_loss"])
        return maximum * min(1.0, max(0.15, gap / (gap + 0.04)))
    raise ValueError(f"Unknown robustness schedule {schedule}")


def alignment_loss(candidates, labels, masks):
    """A binary-sentiment adaptation of MissModal's three alignment terms."""
    rows = torch.arange(len(labels), device=labels.device)
    complete = candidates.features[:, 3]
    incomplete = candidates.features[rows, masks]
    normalized = F.normalize(complete, dim=1) @ F.normalize(incomplete, dim=1).T / 0.1
    geometric = (F.cross_entropy(normalized, rows) + F.cross_entropy(normalized.T, rows)) * 0.5

    def kernel(x, y):
        return torch.exp(-torch.cdist(x, y).square() / x.shape[1]).mean()

    distribution = kernel(complete, complete) + kernel(incomplete, incomplete) - 2 * kernel(complete, incomplete)
    semantics = F.cross_entropy(candidates.logits[rows, masks], labels)
    return 0.1 * geometric + 0.1 * distribution + semantics


def fit(model, fit_split, valid, device, cfg, seed, objective="nominal", schedule="fixed", controller=None,
        checkpoint_under_both=False):
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=cfg.learning_rate, weight_decay=cfg.decay, foreach=False)
    order_rng, first_rng, second_rng = (
        np.random.default_rng(np.random.SeedSequence([seed, stream])) for stream in range(3)
    )
    robust = objective in ("marginal", "joint", "independent", "cvar")
    best, history, incumbent, previous = float("inf"), [], None, None
    solver_seconds = uncertified = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        mix = weight_at(schedule, epoch, cfg.epochs, cfg.robust_weight, previous) if robust else 0.0
        total = 0.0
        for ids in batches(order_rng.permutation(len(fit_split)), cfg.batch):
            batch = fit_split.batch(ids, device)
            opt.zero_grad(set_to_none=True)
            if objective == "anchor":
                loss = F.cross_entropy(model(batch), batch.labels)
            else:
                candidates = model.candidates(batch)
                prediction = candidates.logits if controller is None else controller(candidates)[0]
                table = losses(prediction, batch.labels)
                quota = budgets(len(ids), cfg.rates, "low" if objective in ("joint", "nominal_joint") else None)
                first = random_mask(len(ids), quota, first_rng)
                second = random_mask(len(ids), quota, second_rng)
                rows = torch.arange(len(ids), device=device)
                nominal = table[rows, mask_tensor(first, device)].mean()
                if objective == "complete":
                    loss = table[:, 3].mean()
                elif objective == "missmodal":
                    loss = table[:, 3].mean() + alignment_loss(candidates, batch.labels, mask_tensor(first, device))
                elif objective in ("marginal", "joint"):
                    solved = worst_assignment(table.detach().cpu().numpy(), quota, [first, second], cfg.solver_limit)
                    solver_seconds += solved.seconds
                    uncertified += int(not solved.certified)
                    risk = table[rows, mask_tensor(solved.mask, device)].mean()
                    loss = (1 - mix) * nominal + mix * risk
                elif objective == "independent":
                    loss = (1 - mix) * nominal + mix * table.max(1).values.mean()
                elif objective == "cvar":
                    observed = table[rows, mask_tensor(second, device)]
                    k = max(1, math.ceil(cfg.tail_fraction * len(ids)))
                    loss = (1 - mix) * nominal + mix * observed.topk(k).values.mean()
                else:
                    loss = 0.5 * (nominal + table[rows, mask_tensor(second, device)].mean())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite {objective} objective at epoch {epoch}.")
            if loss.requires_grad:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 5.0)
                opt.step()
            total += float(loss.detach()) * len(ids)
        previous = validation(model, valid, device, cfg, controller, robust=robust or checkpoint_under_both)
        history.append({"epoch": epoch, "risk_weight": mix, "fit_loss": total / len(fit_split), **previous})
        if previous["score"] < best:
            best, selected = previous["score"], epoch
            incumbent = cpu_state(model)
        if epoch - selected >= cfg.patience:
            break
    model.load_state_dict(incumbent)
    return {
        "state": incumbent, "history": history, "selected_epoch": selected, "training_seconds": perf_counter() - started,
        "solver_seconds": solver_seconds, "uncertified_training_assignments": uncertified,
        "peak_gpu_mib": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
        "trainable_parameters": sum(x.numel() for x in trainable),
        "settings": asdict(cfg),
    }


def train_benefit(model, calibration, device, cfg, seed, kind, epochs):
    # Cache predictions and feature descriptors once, before fitting the estimate head.
    info = collect(model, calibration, device, cfg.batch)
    candidates = Candidates(info["raw"].to(device).detach(), info["features"].to(device).detach())
    target = losses(candidates.logits, torch.from_numpy(calibration.labels).to(device))
    signed_gain = (target[:, :1] - target).detach()
    seed_everything(seed + 407)
    head = BenefitHead(candidates.features.shape[-1], kind).to(device)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + 409)
    train_ids, calibrate_ids = next(splitter.split(calibration.labels, groups=calibration.groups))
    head.scale.copy_(signed_gain[train_ids, 1:].std(unbiased=False).clamp_min(1e-4))
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    rng = np.random.default_rng(seed + 408)
    history = []
    for _ in range(epochs):
        mini = []
        for ids in batches(rng.permutation(train_ids), cfg.batch):
            sub = Candidates(candidates.logits[ids], candidates.features[ids])
            predicted, gain = head(sub)[:, 1:], signed_gain[ids, 1:]
            if kind == "regression":
                loss = F.smooth_l1_loss(predicted, gain / head.scale)
            elif kind == "classification":
                loss = F.binary_cross_entropy_with_logits(predicted, (gain > 0).float())
            else:
                raise ValueError(f"Unknown benefit target {kind}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            mini.append(float(loss.detach()))
        history.append(float(np.mean(mini)))
    # Fit a monotone probability calibration map on separate source videos.
    with torch.no_grad():
        raw_scores = head(Candidates(candidates.logits[calibrate_ids], candidates.features[calibrate_ids]))[:, 1:]
        observed = (signed_gain[calibrate_ids, 1:] > 0).float()
    affine = torch.zeros(2, device=device, requires_grad=True)
    calibration_opt = torch.optim.Adam([affine], lr=0.04)
    for _ in range(80):
        calibration_opt.zero_grad(set_to_none=True)
        logit = affine[0].exp() * raw_scores + affine[1]
        calibration_loss = F.binary_cross_entropy_with_logits(logit, observed) + 0.002 * affine.square().sum()
        calibration_loss.backward()
        calibration_opt.step()
    with torch.no_grad():
        head.probability_slope.copy_(affine[0].exp())
        head.probability_bias.copy_(affine[1])
    return head.eval().requires_grad_(False), history


def cloned(model):
    return copy.deepcopy(model)

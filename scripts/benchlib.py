"""Shared pieces of the allocation-robustness benchmark (prereg/analysis_plan.md).

The package in mosaic_v2/ is not modified, so source digests and checkpoint identities of the
existing MOSI runs are unchanged. New methods are implemented here:

* Group DRO over the eight (availability code x class) groups.
* MMIN-style imputation of missing optional summaries.
* A text-reference swap that replaces the mean-pooled GloVe anchor input by frozen RoBERTa
  embeddings, keyed by clip identifier.
"""

from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
import hashlib
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mosaic_v2.data import digest
from mosaic_v2.models import Anchor, FusionModel, losses
from mosaic_v2.policy import budgets, random_mask
from mosaic_v2.study import Fitted, identity, write_json
from mosaic_v2.training import batches, cpu_state, mask_tensor, seed_everything, validation

PLAN = Path("prereg/analysis_plan.md")
LEARNING_RATES = (0.00025, 0.0005, 0.001)
METHOD_WEIGHTS = {
    "missmodal": (0.03, 0.1, 0.3),
    "groupdro": (0.01, 0.1, 1.0),
    "impute": (0.1, 0.3, 1.0),
}


def plan_digest():
    return digest(PLAN)


class ImputeFusion(FusionModel):
    """MMIN-style: missing audio/video summaries are imputed from text and the other modality."""

    def __init__(self, dimensions, anchor, spec):
        if spec.fusion not in ("scalar", "early"):
            raise ValueError("Imputation is implemented for scalar-gated and early fusion only.")
        super().__init__(dimensions, anchor, spec)
        w = spec.width
        self.impute_a = nn.Sequential(nn.Linear(2 * w + 1, w), nn.GELU(), nn.Linear(w, w))
        self.impute_v = nn.Sequential(nn.Linear(2 * w + 1, w), nn.GELU(), nn.Linear(w, w))
        self.reconstruction = None

    def fill(self, net, text, other, has_other):
        return net(torch.cat((text, other * has_other[:, None], has_other[:, None].float()), 1))

    def candidates(self, batch):
        from mosaic_v2.models import Candidates
        with torch.no_grad():
            reference = self.anchor.encoder(batch.reference)
            anchor = self.anchor.head(reference)
        text = self.adapter(reference)
        a, v = (net(batch.features[i], batch.steps[i]) for i, net in ((1, self.audio), (2, self.video)))
        a = self.context(text, *a, batch.steps[1])
        v = self.context(text, *v, batch.steps[2])
        observed_a, observed_v = batch.steps[1].any(1), batch.steps[2].any(1)
        none = torch.zeros_like(observed_a)
        # Reconstruction targets use the observed summaries, imputed from the other modality or text alone.
        self.reconstruction = 0.25 * (
            F.mse_loss(self.fill(self.impute_a, text, v, observed_v), a.detach()) +
            F.mse_loss(self.fill(self.impute_a, text, v, none), a.detach()) +
            F.mse_loss(self.fill(self.impute_v, text, a, observed_a), v.detach()) +
            F.mse_loss(self.fill(self.impute_v, text, a, none), v.detach()))
        logits, descriptors = [], []
        for mask in range(4):
            has_a, has_v = observed_a & bool(mask & 1), observed_v & bool(mask & 2)
            a_fill = torch.where(has_a[:, None], a, self.fill(self.impute_a, text, v, has_v))
            v_fill = torch.where(has_v[:, None], v, self.fill(self.impute_v, text, a, has_a))
            descriptor = torch.cat((text, a_fill, v_fill, has_a[:, None], has_v[:, None]), 1)
            h = self.fuse(descriptor)
            candidate = self.head(h)
            if self.spec.fusion == "scalar":
                candidate = anchor + self.gate(h).sigmoid() * candidate
                candidate = torch.where((has_a | has_v)[:, None], candidate, anchor)
            logits.append(candidate)
            descriptors.append(descriptor)
        return Candidates(torch.stack(logits, dim=1), torch.stack(descriptors, dim=1))


def fit_extra(model, fit_split, valid, device, cfg, seed, objective, weight):
    """Mirror of mosaic_v2.training.fit for the Group DRO and imputation objectives.

    Checkpoint epochs are chosen by the robust validation score, as for the tuned MissModal run.
    """
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=cfg.learning_rate, weight_decay=cfg.decay, foreach=False)
    order_rng, first_rng = (np.random.default_rng(np.random.SeedSequence([seed, stream])) for stream in range(2))
    group_weights = torch.full((4, 2), 1 / 8, device=device)
    best, history, incumbent, selected = float("inf"), [], None, 0
    started = perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total = 0.0
        for ids in batches(order_rng.permutation(len(fit_split)), cfg.batch):
            batch = fit_split.batch(ids, device)
            opt.zero_grad(set_to_none=True)
            candidates = model.candidates(batch)
            table = losses(candidates.logits, batch.labels)
            rows = torch.arange(len(ids), device=device)
            if objective == "groupdro":
                present = torch.stack([(batch.labels == y) for y in (0, 1)], 1).float()  # [B, 2]
                counts = present.sum(0)
                group = (table.T @ present) / counts.clamp_min(1)  # [4 codes, 2 classes]
                valid_groups = (counts > 0)[None, :].expand(4, 2)
                with torch.no_grad():
                    group_weights = group_weights * torch.exp(weight * group.detach() * valid_groups)
                    group_weights = group_weights / group_weights.sum()
                loss = (group_weights * group * valid_groups).sum()
            elif objective == "impute":
                quota = budgets(len(ids), cfg.rates)
                first = random_mask(len(ids), quota, first_rng)
                loss = table[rows, mask_tensor(first, device)].mean() + weight * model.reconstruction
            else:
                raise ValueError(objective)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite {objective} objective at epoch {epoch}.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 5.0)
            opt.step()
            total += float(loss.detach()) * len(ids)
        found = validation(model, valid, device, cfg, None, robust=True)
        history.append({"epoch": epoch, "risk_weight": 0.0, "fit_loss": total / len(fit_split), **found})
        if found["score"] < best:
            best, selected = found["score"], epoch
            incumbent = cpu_state(model)
        if epoch - selected >= cfg.patience:
            break
    model.load_state_dict(incumbent)
    return {"state": incumbent, "history": history, "selected_epoch": selected,
            "training_seconds": perf_counter() - started, "solver_seconds": 0.0,
            "uncertified_training_assignments": 0, "peak_gpu_mib": None,
            "trainable_parameters": sum(x.numel() for x in trainable), "settings": asdict(cfg)}


def load_reference(path):
    data = np.load(path, allow_pickle=False)
    return {"ids": data["ids"].astype(str), "embedding": data["embedding"].astype(np.float32),
            "p_positive": data["p_positive"].astype(np.float64), "sha256": digest(path)}


def swap_reference(splits, reference):
    """Replace each split's anchor input by fit-normalised RoBERTa embeddings, matched by clip id."""
    index = {clip: i for i, clip in enumerate(reference["ids"])}
    rows = {name: np.array([index[clip] for clip in split.ids]) for name, split in splits.items()}
    fit = reference["embedding"][rows["fit"]]
    center, scale = fit.mean(0), fit.std(0)
    scale = np.where(scale > 1e-6, scale, 1.0)
    for name, split in splits.items():
        split.reference = ((reference["embedding"][rows[name]] - center) / scale).astype(np.float32)
    return reference["embedding"].shape[1]


def proxy_for(split, reference):
    index = {clip: i for i, clip in enumerate(reference["ids"])}
    return reference["p_positive"][np.array([index[clip] for clip in split.ids])]

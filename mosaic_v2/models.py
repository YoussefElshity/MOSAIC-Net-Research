"""Reference, temporal fusion models, and deployment-time subset selection."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .data import Batch
from .policy import SUBSETS


def mean_tokens(tokens, valid):
    return (tokens * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)


class Anchor(nn.Module):
    def __init__(self, text_size, width):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(text_size, width), nn.ReLU())
        self.head = nn.Linear(width, 2)

    def forward(self, batch):
        return self.head(self.encoder(batch.reference))


class TemporalEncoder(nn.Module):
    def __init__(self, size, width, kind):
        super().__init__()
        self.kind = kind
        self.project = nn.Linear(size, width)
        if kind == "bigru":
            if width % 2:
                raise ValueError("BiGRU requires an even hidden width.")
            self.temporal = nn.GRU(width, width // 2, batch_first=True, bidirectional=True)
        elif kind == "attention":
            self.temporal = nn.Conv1d(width, width, kernel_size=3, padding=1)
            self.importance = nn.Linear(width, 1)
        elif kind == "transformer":
            self.temporal = nn.TransformerEncoderLayer(width, 2, 2 * width, batch_first=True, dropout=0.0)
        elif kind != "mean":
            raise ValueError(f"Unknown sequence encoder {kind}")

    def forward(self, x, valid):
        x = F.gelu(self.project(torch.where(valid[..., None], x, 0.0))) * valid[..., None]
        safe = valid | ((~valid.any(1, keepdim=True)) &
                        (torch.arange(x.shape[1], device=x.device) == 0))
        if self.kind == "bigru":
            order = (~valid).to(torch.int8).argsort(dim=1, stable=True)
            packed = pack_padded_sequence(
                x.gather(1, order[..., None].expand_as(x)), valid.sum(1).clamp_min(1).cpu(),
                batch_first=True, enforce_sorted=False,
            )
            output, _ = self.temporal(packed)
            ordered, _ = pad_packed_sequence(output, batch_first=True, total_length=x.shape[1])
            x = ordered.gather(1, order.argsort(1)[..., None].expand_as(x))
        elif self.kind == "attention":
            x = F.gelu(self.temporal(x.transpose(1, 2)).transpose(1, 2))
        elif self.kind == "transformer":
            position = torch.arange(x.shape[1], device=x.device, dtype=x.dtype)[:, None]
            frequency = torch.arange(x.shape[2], device=x.device, dtype=x.dtype)
            position = torch.sin(position / torch.pow(10000.0, frequency / x.shape[2]))
            x = self.temporal(x + position * valid[..., None], src_key_padding_mask=~safe)
        x = x * valid[..., None]
        if self.kind == "attention":
            weights = self.importance(x).squeeze(-1).masked_fill(~safe, -torch.inf).softmax(1)
            summary = (weights[..., None] * x).sum(1)
        else:
            summary = mean_tokens(x, valid)
        return x, summary


@dataclass(frozen=True)
class Architecture:
    encoder: str = "mean"
    adapter: bool = False
    interaction: str = "concat"
    fusion: str = "scalar"
    width: int = 64


@dataclass
class Candidates:
    logits: torch.Tensor
    features: torch.Tensor


class FusionModel(nn.Module):
    def __init__(self, dimensions, anchor, spec):
        super().__init__()
        self.anchor = anchor.requires_grad_(False)
        self.spec = spec
        width, ref_width = spec.width, anchor.head.in_features
        self.audio = TemporalEncoder(dimensions[1], width, spec.encoder)
        self.video = TemporalEncoder(dimensions[2], width, spec.encoder)
        self.adapter = (nn.Sequential(nn.Linear(ref_width, width), nn.GELU()) if spec.adapter else
                        (nn.Identity() if ref_width == width else nn.Linear(ref_width, width, bias=False)))
        if spec.interaction == "attention":
            self.query = nn.Linear(width, width)
        elif spec.interaction not in ("concat", "product"):
            raise ValueError(f"Unknown interaction {spec.interaction}")
        if spec.fusion in ("scalar", "early"):
            self.fuse = nn.Sequential(nn.Linear(width * 3 + 2, width), nn.GELU())
            self.head = nn.Linear(width, 2)
            if spec.fusion == "scalar":
                self.gate = nn.Linear(width, 1)
        elif spec.fusion == "late":
            self.audio_head = nn.Linear(width, 2)
            self.video_head = nn.Linear(width, 2)
        elif spec.fusion == "separate":
            self.audio_head = self.residual_head(width * 2, width)
            self.video_head = self.residual_head(width * 2, width)
            self.joint_head = self.residual_head(width * 3, width)
        else:
            raise ValueError(f"Unknown fusion architecture {spec.fusion}")

    @staticmethod
    def residual_head(input_size, width):
        return nn.Sequential(nn.Linear(input_size, width), nn.GELU(), nn.Linear(width, 3))

    @staticmethod
    def correction(raw, present):
        delta = raw[:, :2]
        return (delta - delta.mean(1, keepdim=True)) * raw[:, 2:].sigmoid() * present[:, None]

    def context(self, text, tokens, summary, steps):
        if self.spec.interaction == "concat":
            return summary
        if self.spec.interaction == "product":
            return summary * (1 + torch.tanh(text))
        scores = (tokens * self.query(text)[:, None]).sum(-1) / math.sqrt(text.shape[1])
        soft = scores.masked_fill(~steps, -1e4).softmax(1) * steps
        normalized = soft / soft.sum(1, keepdim=True).clamp_min(1e-8)
        return (normalized[..., None] * tokens).sum(1)

    def candidates(self, batch):
        with torch.no_grad():
            reference = self.anchor.encoder(batch.reference)
            anchor = self.anchor.head(reference)
        text = self.adapter(reference)
        a, v = (net(batch.features[i], batch.steps[i])
                for i, net in ((1, self.audio), (2, self.video)))
        a = self.context(text, *a, batch.steps[1])
        v = self.context(text, *v, batch.steps[2])
        observed_a = batch.steps[1].any(1)
        observed_v = batch.steps[2].any(1)
        logits, descriptors = [], []
        delta = {}
        kind = self.spec.fusion
        if kind == "separate":
            delta["audio"] = self.correction(self.audio_head(torch.cat((text, a), 1)), observed_a)
            delta["video"] = self.correction(self.video_head(torch.cat((text, v), 1)), observed_v)
            delta["joint"] = self.correction(self.joint_head(torch.cat((text, a, v), 1)), observed_a & observed_v)
        elif kind == "late":
            audio, video = self.audio_head(a), self.video_head(v)

        for mask in range(4):
            has_a, has_v = observed_a & bool(mask & 1), observed_v & bool(mask & 2)
            descriptor = torch.cat((text, a * has_a[:, None], v * has_v[:, None],
                                    has_a[:, None], has_v[:, None]), 1)
            if kind == "separate":
                candidate = (anchor + has_a[:, None] * delta["audio"] + has_v[:, None] * delta["video"]
                             + (has_a & has_v)[:, None] * delta["joint"])
            elif kind == "late":
                candidate = (anchor + audio * has_a[:, None] + video * has_v[:, None]) / (
                    1 + has_a[:, None].int() + has_v[:, None].int())
            else:
                h = self.fuse(descriptor)
                candidate = self.head(h)
                if kind == "scalar":
                    candidate = anchor + self.gate(h).sigmoid() * candidate
            if kind != "early":
                candidate = torch.where((has_a | has_v)[:, None], candidate, anchor)
            logits.append(candidate)
            descriptors.append(descriptor)
        return Candidates(torch.stack(logits, dim=1), torch.stack(descriptors, dim=1))

    def forward(self, batch, masks, controller=None):
        """Inference API. Optional inputs suppressed even before temporal processing."""
        valid = (batch.steps[0], batch.steps[1] & (masks[:, None] & 1 != 0),
                 batch.steps[2] & (masks[:, None] & 2 != 0))
        masked = Batch(batch.features, valid, batch.reference, batch.labels)
        candidates = self.candidates(masked)
        table = candidates.logits if controller is None else controller(candidates)[0]
        effective = valid[1].any(1).long() + 2 * valid[2].any(1).long()
        return table[torch.arange(len(masks), device=masks.device), effective]


def logit_statistics(logits):
    probs = logits.softmax(-1)
    confidence = probs.max(-1).values
    entropy = -(probs * logits.log_softmax(-1)).sum(-1)
    margin = (probs[..., 0] - probs[..., 1]).abs()
    return torch.stack((confidence, entropy, margin), dim=-1)


class BenefitHead(nn.Module):
    """Frozen candidate descriptors predict the signed utility of each subset."""
    def __init__(self, feature_count, kind):
        super().__init__()
        self.kind = kind
        self.network = nn.Sequential(nn.Linear(feature_count + 6, 32), nn.GELU(), nn.Linear(32, 1))
        self.register_buffer("scale", torch.ones(()))
        self.register_buffer("probability_slope", torch.ones(()))
        self.register_buffer("probability_bias", torch.zeros(()))

    def forward(self, candidates):
        observed = logit_statistics(candidates.logits)
        relative = observed - observed[:, :1]
        inputs = torch.cat((candidates.features, observed, relative), dim=-1)
        return self.network(inputs).squeeze(-1)

    def probability(self, scores):
        return (scores * self.probability_slope + self.probability_bias).sigmoid()

    def utility(self, scores):
        return scores * self.scale if self.kind == "regression" else self.probability(scores) - 0.5


def losses(logits, labels):
    return F.cross_entropy(logits.flatten(0, 1), labels.repeat_interleave(logits.shape[1]),
                           reduction="none").reshape(len(labels), logits.shape[1])


class Controller(nn.Module):
    def __init__(self, rule, head=None, threshold=0.0, temperature=0.02, partial=True, reject=True):
        super().__init__()
        self.rule, self.head = rule, head
        self.threshold, self.temperature, self.partial, self.reject = threshold, temperature, partial, reject

    def predicted_utility(self, candidates):
        if self.head is not None:
            scores = self.head(candidates)
            return self.head.utility(scores), self.head.probability(scores)
        metrics = logit_statistics(candidates.logits)
        index, sign = {"confidence": (0, 1), "entropy": (1, -1), "margin": (2, 1)}[self.rule]
        utility = sign * (metrics[..., index] - metrics[:, :1, index])
        return utility, (utility / self.temperature).sigmoid()

    def forward(self, candidates):
        utility, probability = self.predicted_utility(candidates)
        anchor = candidates.logits[:, 0]
        rows = torch.arange(len(anchor), device=anchor.device)
        result, accepted = [anchor], [torch.zeros_like(rows)]
        for subsets in SUBSETS[1:]:
            options = torch.as_tensor(subsets, device=anchor.device)
            gain, where = utility[:, options].max(1)
            chosen = options[where]
            use = (gain > self.threshold) if self.reject else torch.ones_like(gain, dtype=torch.bool)
            if self.partial:
                weight = ((gain - self.threshold) / self.temperature).sigmoid()
            else:
                weight = torch.ones_like(gain)
            corrected = anchor + weight[:, None] * (candidates.logits[rows, chosen] - anchor)
            result.append(torch.where(use[:, None], corrected, anchor))
            accepted.append(torch.where(use, chosen, 0))
        return torch.stack(result, 1), torch.stack(accepted, 1), probability

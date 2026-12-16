"""Exact marginal and joint availability constraints for two optional inputs."""

from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


# Bit 0 is audio, bit 1 is video. Printed bit strings are (video, audio).
BITS = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.int64)
SUBSETS = tuple(tuple(s for s in range(1, 4) if s & mask == s) for mask in range(4))


@dataclass(frozen=True)
class Budgets:
    audio: int
    video: int
    joint: tuple[int, int, int, int] | None = None

    def validate(self, n):
        if not (0 <= self.audio <= n and 0 <= self.video <= n):
            raise ValueError("Modality counts must lie between zero and the split size.")
        if self.joint is not None:
            if any(count < 0 for count in self.joint) or sum(self.joint) != n:
                raise ValueError("Joint mask counts must be nonnegative and sum to the split size.")
            if self.joint[1] + self.joint[3] != self.audio or self.joint[2] + self.joint[3] != self.video:
                raise ValueError("Joint frequencies must agree with the marginal modality counts.")


def budgets(n, rates, overlap=None):
    a, v = (int(np.floor(n * rate + 1e-9)) for rate in rates)
    both = min(a, v) if overlap == "high" else max(0, a + v - n)
    joint = None if overlap is None else (n - a - v + both, a - both, v - both, both)
    result = Budgets(a, v, joint)
    result.validate(n)
    return result


def check(mask, n, budget):
    mask = np.asarray(mask)
    if mask.shape != (n,) or mask.dtype.kind not in "iu" or np.any((mask < 0) | (mask > 3)):
        raise ValueError("Expected exactly one mask ID in 0–3 per clip.")
    if tuple(BITS[mask].sum(axis=0)) != (budget.audio, budget.video):
        raise ValueError("Assignment violates marginal budgets.")
    if budget.joint is not None and tuple(np.bincount(mask, minlength=4)) != budget.joint:
        raise ValueError("Assignment violates the joint mask frequencies.")
    return mask


def random_mask(n, budget, rng):
    budget.validate(n)
    if budget.joint is not None:
        return rng.permutation(np.repeat(np.arange(4), budget.joint))
    mask = np.zeros(n, dtype=np.int64)
    mask[rng.choice(n, budget.audio, replace=False)] |= 1
    mask[rng.choice(n, budget.video, replace=False)] |= 2
    return mask


def structured_mask(priority, budget, swap=False):
    n = len(priority)
    budget.validate(n)
    if budget.joint is not None:
        raise ValueError("Use a histogram-preserving permutation for joint constraints.")
    order = np.argsort(priority, kind="stable")
    if swap:
        order = order[::-1]
    result = np.zeros(n, dtype=np.int64)
    result[order[:budget.audio]] |= 1
    result[order[n - budget.video:]] |= 2
    return result


@lru_cache(maxsize=16)
def constraints(n, budget):
    variables = np.arange(4 * n)
    groups = ([np.arange(k, 4 * n, 4) for k in range(4)] if budget.joint is not None else
              [variables[np.tile(BITS[:, j].astype(bool), n)] for j in range(2)])
    row = np.concatenate([variables // 4, *[np.full(len(group), n + k) for k, group in enumerate(groups)]])
    col = np.concatenate([variables, *groups])
    limits = np.r_[np.ones(n), budget.joint if budget.joint is not None else (budget.audio, budget.video)]
    matrix = coo_matrix((np.ones(len(row)), (row, col)), shape=(len(limits), 4 * n)).tocsc()
    return LinearConstraint(matrix, limits, limits)


@dataclass
class Solution:
    mask: np.ndarray
    lower: float
    upper: float
    certified: bool
    seconds: float
    status: str


def worst_assignment(losses, budget, candidates, seconds):
    losses = np.asarray(losses, dtype=np.float64)
    if losses.ndim != 2 or losses.shape[1] != 4 or len(losses) == 0 or not np.isfinite(losses).all():
        raise ValueError("Expected finite [clip, four masks] losses.")
    n = len(losses)
    budget.validate(n)
    pool = [check(mask, n, budget) for mask in candidates]
    if not pool:
        raise ValueError("Supply a feasible starting assignment.")
    rows = np.arange(n)

    def score(mask):
        return float(losses[rows, mask].mean())

    # The same row loss for all masks makes the objective invariant.
    if np.array_equal(losses, np.broadcast_to(losses[:, :1], losses.shape)):
        value = score(pool[0])
        return Solution(pool[0], value, value, True, 0.0, "mask_invariant")
    if ((budget.audio in (0, n) and budget.video in (0, n)) or
            (budget.joint is not None and max(budget.joint) == n)):
        value = score(pool[0])
        return Solution(pool[0], value, value, True, 0.0, "unique_assignment")
    started = perf_counter()
    result = milp(-losses.ravel() / n, integrality=np.ones(n * 4, dtype=np.uint8),
                  bounds=Bounds(0, 1), constraints=constraints(n, budget),
                  options={"time_limit": seconds, "mip_rel_gap": 0.0})
    found = False
    if result.x is not None:
        values = result.x.reshape(n, 4)
        rounded = np.rint(values)
        if np.allclose(values, rounded, atol=1e-6, rtol=0) and np.all(rounded.sum(1) == 1):
            try:
                pool.append(check(rounded.argmax(1), n, budget))
                found = True
            except ValueError:
                pass
    best = max(pool, key=score)
    lower = score(best)
    certified = result.status == 0 and found and lower <= score(pool[-1]) + 1e-8
    dual = getattr(result, "mip_dual_bound", None)
    upper = float(losses.max(1).mean())
    if dual is not None and np.isfinite(dual) and -dual >= lower - 1e-8:
        upper = min(upper, -float(dual))
    return Solution(best, lower, lower if certified else max(upper, lower), certified,
                    perf_counter() - started, "optimal" if certified else f"solver_{result.status}")

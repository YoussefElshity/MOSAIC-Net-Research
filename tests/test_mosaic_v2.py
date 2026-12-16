import itertools

import numpy as np
import pytest
import torch

from mosaic_v2.data import Batch
from mosaic_v2.models import Anchor, Architecture, BenefitHead, Controller, FusionModel
from mosaic_v2.policy import BITS, Budgets, budgets, check, random_mask, worst_assignment
from mosaic_v2.training import weight_at


torch.set_num_threads(1)


@pytest.mark.parametrize("constraint", [Budgets(2, 2), Budgets(2, 2, (1, 1, 1, 1)),
                                        Budgets(1, 3, (0, 1, 3, 0)), Budgets(0, 4)])
def test_optimality_against_enumeration(constraint):
    losses = np.array([[.65, .20, .60, .15], [.55, .25, .50, .20],
                       [.20, .85, .25, .70], [.25, .75, .30, .65]])
    choices = []
    for assignment in itertools.product(range(4), repeat=4):
        try:
            check(assignment, 4, constraint)
        except ValueError:
            continue
        choices.append(losses[np.arange(4), assignment].mean())
    initial = random_mask(4, constraint, np.random.default_rng(24))
    result = worst_assignment(losses, constraint, [initial], 5)
    assert result.certified and result.lower == pytest.approx(max(choices))
    assert result.upper == pytest.approx(result.lower)
    if constraint == Budgets(2, 2):
        assert result.lower == pytest.approx(.675)


def test_budget_histogram_and_anchor_subtraction():
    rng = np.random.default_rng(26)
    rates = budgets(7, (0.75, 0.25), "high")
    initial = random_mask(7, rates, rng)
    assert tuple(np.bincount(initial, minlength=4)) == rates.joint
    table = rng.uniform(0, 1, (7, 4))
    frozen = rng.uniform(0, 1, (7, 1))
    base = worst_assignment(table, rates, [initial], 5)
    difference = worst_assignment(table - frozen, rates, [initial], 5)
    assert np.array_equal(base.mask, difference.mask)
    assert base.lower - difference.lower == pytest.approx(frozen.mean())
    with pytest.raises(ValueError, match="joint mask frequencies"):
        check(np.array([1, 1, 1, 1, 1, 2, 0]), 7, rates)


@pytest.mark.parametrize("encoder", ["mean", "bigru", "attention", "transformer"])
def test_mask_invariance_and_anchor_fallback(encoder):
    torch.manual_seed(7)
    x = tuple(torch.randn(6, 7, width) for width in (8, 4, 6))
    keep = tuple(torch.tensor([False, True, True, False, True, True, False]).expand(6, -1) for _ in x)
    anchor = Anchor(8, 8).eval()
    batch = Batch(x, keep, torch.randn(6, 8), torch.tensor([0, 1, 1, 1, 0, 1]))
    architecture = Architecture(encoder=encoder, adapter=True, interaction="attention", fusion="separate", width=8)
    model = FusionModel((8, 4, 6), anchor, architecture).eval()
    mask = torch.tensor([0, 1, 2, 3, 1, 0])
    with torch.no_grad():
        table = model.candidates(batch).logits
        prediction = model(batch, mask)
        torch.testing.assert_close(prediction, table[torch.arange(6), mask], atol=2e-7, rtol=0)
        torch.testing.assert_close(prediction[mask == 0], anchor(batch)[mask == 0], atol=0, rtol=0)
        changed = Batch((x[0], torch.where(keep[1][..., None] & ((mask & 1) != 0)[:, None, None], x[1], 100.),
                         torch.where(keep[2][..., None] & ((mask & 2) != 0)[:, None, None], x[2], -90.)),
                        keep, batch.reference, 1 - batch.labels)
        torch.testing.assert_close(prediction, model(changed, mask), atol=0, rtol=0)
        controlled = Controller("regression", BenefitHead(26, "regression"))
        torch.testing.assert_close(model(batch, mask, controlled), model(changed, mask, controlled),
                                   atol=0, rtol=0)
        assert not any(p.requires_grad for p in model.anchor.parameters())


def test_controller_subset_and_partial_fallback():
    from mosaic_v2.models import Candidates
    logits = torch.tensor([[[1., 0.], [3., 0.], [0., 0.], [2., 0.]]])
    candidates = Candidates(logits, torch.zeros(1, 4, 1))
    chosen, accepted, _ = Controller("confidence")(candidates)
    assert accepted.tolist() == [[0, 1, 0, 1]]
    torch.testing.assert_close(chosen[:, 2], logits[:, 0], rtol=0, atol=0)
    assert logits[0, 0, 0] < chosen[0, 3, 0] < logits[0, 1, 0]
    head = BenefitHead(1, "classification")
    control = Controller("classification", head, threshold=0.5)
    output, rejected, _ = control(candidates)
    assert (rejected == 0).all()
    torch.testing.assert_close(output, logits[:, :1].expand_as(logits))


def test_curriculum_schedule():
    assert weight_at("fixed", 1, 10, 0.5, None) == 0.5
    assert weight_at("linear", 1, 10, 0.5, None) < weight_at("linear", 8, 10, 0.5, None)
    low = {"worst_upper": 0.51, "nominal_loss": 0.5}
    high = {"worst_upper": 0.8, "nominal_loss": 0.5}
    assert weight_at("adaptive", 3, 10, 0.5, high) > weight_at("adaptive", 3, 10, 0.5, low)

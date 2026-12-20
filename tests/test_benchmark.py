import numpy as np
import pytest
import torch

from mosaic_v2.data import Batch, Split
from mosaic_v2.models import Anchor, Architecture
from mosaic_v2.policy import budgets, random_mask
from mosaic_v2.training import Training
from scripts import benchlib as B
from scripts.analyze_benchmark import ce_table, expected_table, random_expectation

torch.set_num_threads(1)


def toy_batch(n=6, steps=5):
    torch.manual_seed(3)
    x = tuple(torch.randn(n, steps, w) for w in (8, 4, 6))
    keep = tuple(torch.ones(n, steps, dtype=torch.bool) for _ in x)
    return Batch(x, keep, torch.randn(n, 8), torch.tensor([0, 1, 1, 0, 1, 0]))


@pytest.mark.parametrize("fusion", ["scalar", "early"])
def test_imputation_shapes_and_anchor_fallback(fusion):
    model = B.ImputeFusion((8, 4, 6), Anchor(8, 8), Architecture(interaction="attention", fusion=fusion, width=8)).eval()
    candidates = model.candidates(toy_batch())
    assert candidates.logits.shape == (6, 4, 2)
    assert torch.isfinite(model.reconstruction)
    if fusion == "scalar":
        anchor = model.anchor.head(model.anchor.encoder(toy_batch().reference))
        assert torch.allclose(candidates.logits[:, 0], anchor)


@pytest.mark.parametrize("objective", ["groupdro", "impute"])
def test_extra_objectives_train(objective):
    rng = np.random.default_rng(0)
    n = 40
    features = tuple(rng.normal(size=(n, 5, w)).astype(np.float32) for w in (8, 4, 6))
    steps = tuple(np.ones((n, 5), dtype=bool) for _ in features)
    split = Split(features, steps, rng.integers(0, 2, n), np.arange(n).astype(str), np.arange(n).astype(str),
                  rng.normal(size=(n, 8)).astype(np.float32))
    cls = B.ImputeFusion if objective == "impute" else B.FusionModel
    model = cls((8, 4, 6), Anchor(8, 8), Architecture(interaction="attention", width=8))
    cfg = Training(epochs=2, batch=16, learning_rate=1e-3, patience=2)
    out = B.fit_extra(model, split, split, torch.device("cpu"), cfg, 1, objective, 0.1)
    assert out["selected_epoch"] in (1, 2) and len(out["history"]) == 2


def test_random_expectation_matches_sampling():
    rng = np.random.default_rng(1)
    table = rng.uniform(size=(30, 4))
    quota = budgets(30, (0.5, 0.5))
    rows = np.arange(30)
    sampled = np.mean([table[rows, random_mask(30, quota, rng)].mean() for _ in range(20000)])
    assert random_expectation(table, quota) == pytest.approx(sampled, abs=2e-3)


def test_expected_loss_with_certain_belief_is_true_loss():
    rng = np.random.default_rng(2)
    logits = rng.normal(size=(10, 4, 2))
    labels = rng.integers(0, 2, 10)
    belief = np.eye(2)[labels]
    assert np.allclose(expected_table(logits, belief), ce_table(logits, labels))


def test_allocation_extensions_helpers():
    from scripts import allocation_extensions as E

    rng = np.random.default_rng(0)
    n = 200
    labels = rng.integers(0, 2, n)
    groups = np.repeat(np.arange(20), 10).astype(str)
    anchor = np.clip(0.5 + 0.3 * (2 * labels - 1) + 0.2 * rng.standard_normal(n), 0.05, 0.95)
    # A proxy identical to the anchor adds no information; one that knows the label adds a lot.
    assert abs(E.information_beyond_anchor(anchor, anchor, labels, groups)) < 0.01
    informed = 1 / (1 + np.exp(-(E.logit(anchor) + 3 * (2 * labels - 1))))
    assert E.information_beyond_anchor(anchor, informed, labels, groups) > 0.1
    table = rng.random((n, 4))
    features = rng.random((n, 3))
    predicted = E.cross_fit_tables(features, table, groups)
    assert predicted.shape == table.shape and np.all(predicted[:, 0] == 0)


def test_heldout_adversary_helpers():
    from scripts import heldout_adversaries as H
    from scripts import heldout_sweep as S

    rng = np.random.default_rng(1)
    n_test, n_held = 300, 300
    y, y_held = rng.integers(0, 2, n_test), rng.integers(0, 2, n_held)
    fold, fold_held = np.zeros(n_test, int), np.zeros(n_held, int)

    def anchor(labels):
        return np.clip(0.5 + 0.2 * (2 * labels - 1) + 0.2 * rng.standard_normal(len(labels)), 0.05, 0.95)

    a_test, a_held = anchor(y), anchor(y_held)
    # The anchor itself carries no information beyond the anchor; a noisy label signal carries more
    # as its strength grows, and the noise keeps weak signals from revealing the label exactly.
    assert abs(H.info_beyond_anchor(a_held, a_test, a_held, a_test, y_held, y, fold, fold_held)) < 0.01
    e_test, e_held = rng.standard_normal(n_test), rng.standard_normal(n_held)
    info = [H.info_beyond_anchor(a_held, a_test, S.synthetic(a_held, y_held, k, e_held),
                                 S.synthetic(a_test, y, k, e_test), y_held, y, fold, fold_held)
            for k in (0.25, 1.0, 4.0)]
    assert info[0] < 0.1 < info[1] < info[2]
    predicted = H.fit_predict(rng.random((n_held, 3)), rng.random((n_held, 4)), rng.random((n_test, 3)))
    assert predicted.shape == (n_test, 4) and np.all(predicted[:, 0] == 0)

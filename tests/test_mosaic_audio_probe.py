import numpy as np
import pytest
import torch
from torch.nn import functional as F

from mosaic_v2.data import Split
from mosaic_v2.models import Anchor
from scripts.run_mosaic_audio_probe import (
    AudioCorrection, cross_video_shuffles, decision, half_availability, score_validation,
)


def test_cross_video_shuffles_are_reproducible_bijections():
    groups = np.repeat(["one", "two", "three", "four"], [4, 3, 2, 2])
    donors = cross_video_shuffles(groups)
    assert donors.shape == (10, len(groups))
    assert len({tuple(row) for row in donors}) == 10
    for row in donors:
        np.testing.assert_array_equal(np.sort(row), np.arange(len(groups)))
        assert (groups[row] != groups).all()
    np.testing.assert_array_equal(donors, cross_video_shuffles(groups))
    with pytest.raises(ValueError, match="at least half"):
        cross_video_shuffles(np.array(["one", "one", "two"]))


def test_half_availability_is_fixed_and_has_exact_quota():
    masks = half_availability(201)
    np.testing.assert_array_equal(masks, half_availability(201))
    assert masks.shape == (10, 201)
    assert (masks.sum(axis=1) == 100).all()


def test_exact_anchor_fallback_with_missing_or_empty_audio():
    correction = AudioCorrection(2, 3, 4)
    with torch.no_grad():
        correction.head[-1].bias.copy_(torch.tensor([5., -3.]))
    text = torch.zeros(3, 3)
    logits = torch.tensor([[1., -1.], [2., -2.], [3., -3.]])
    steps = torch.tensor([[True, True], [False, False], [True, False]])
    audio = torch.tensor([[[float("nan"), float("nan")]] * 2] * 2 + [[[0., 0.], [0., 0.]]])
    available = torch.tensor([False, True, True])
    output = correction(text, logits, audio, steps, available)
    assert torch.equal(output[:2], logits[:2])
    assert torch.equal(output[2], logits[2] + torch.tensor([5., -3.]))


def test_scores_match_donor_audio_to_recipient_text_and_labels():
    anchor = Anchor(2, 2)
    with torch.no_grad():
        for layer in (anchor.encoder[0], anchor.head):
            layer.weight.copy_(torch.eye(2))
            layer.bias.zero_()

    class KnownCorrection(torch.nn.Module):
        def forward(self, text, anchor_logits, audio, steps, available):
            return anchor_logits + torch.where(steps & available[:, None], audio[:, :, 0], 0.)

    reference = np.array([[1., 0.], [0., 2.], [3., 0.], [0., 4.]], dtype=np.float32)
    audio = np.arange(8, dtype=np.float32).reshape(4, 2, 1)
    steps = np.array([[True, False], [False, True], [True, True], [True, False]])
    labels = np.array([0, 1, 0, 1])
    ids = np.arange(4)
    groups = np.array(["a", "a", "b", "b"])
    valid = Split((None, audio, None), (None, steps, None), labels, ids, groups, reference)
    shuffles = np.array([[2, 3, 0, 1], [3, 2, 1, 0]])
    masks = np.array([[True, True, False, False], [True, False, True, False]])
    scores = score_validation(KnownCorrection(), anchor, valid, shuffles, masks, 3, "cpu")

    shift = np.where(steps, audio[:, :, 0], 0.)
    def ce(logits):
        return F.cross_entropy(torch.from_numpy(logits), torch.from_numpy(labels), reduction="none").numpy()

    text = ce(reference)
    matched = ce(reference + shift)
    shuffled = np.mean([ce(reference + shift[donors]) for donors in shuffles], axis=0, dtype=np.float64)
    expected = np.stack((text, matched, shuffled))
    np.testing.assert_array_equal(scores[0], expected)
    np.testing.assert_array_equal(scores[1], np.where(masks[:, None, :], expected, text).mean(axis=0))


@pytest.mark.parametrize(("mean", "lower", "expected"), [
    (0.02, 0.01, "advance_to_locked_mosei"),
    (0.02, 0.00, "inconclusive"),
    (0.02, -0.01, "inconclusive"),
    (-0.01, -0.03, "do_not_advance"),
])
def test_decision_requires_both_positive_intervals(mean, lower, expected):
    report = {"gain_over_text": {"mean": 0.03, "ci95_source_video": [0.01, 0.04]},
              "gain_over_shuffled": {"mean": mean, "ci95_source_video": [lower, 0.03]}}
    assert decision(report) == expected

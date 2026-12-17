"""Tests for src/img_seg/ensemble.py and lightly_finetune.lightly_class_scores.

    python tests/test_ensemble.py        (from dinov3_stack/; CPU is enough)
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.img_seg.ensemble import (average_weights, best_class_weights, cached_scores,
                                  ensemble_predictor, ties_merge)
from src.img_seg.lightly_finetune import lightly_class_scores
from src.img_seg.street_scene import ImageMaskPair


def raises(function, error=ValueError):
    try:
        function()
    except error:
        return
    raise AssertionError(f'{function} did not raise {error.__name__}')


def constant_scores(winner, strength=0.6, shape=(2, 3)):
    """A fake model that gives class `winner` probability `strength` at every pixel."""
    def scores(_path):
        result = torch.full((5, *shape), (1 - strength) / 4)
        result[winner] = strength
        return result
    return scores


# --------------------------------------------------------------------------- output ensemble

def test_ensemble_equal_weights():
    confident_pole = constant_scores(1, 0.9)
    assert (ensemble_predictor([constant_scores(0, 0.6), confident_pole])(Path('x')) == 1).all()


def test_ensemble_weight_checks():
    a, b = constant_scores(0), constant_scores(1)
    # All weight for class 0 on model b, which gives class 0 only 0.025: model a's 0.6 no longer counts.
    out = ensemble_predictor([a, b], [[0, 1, 1, 1, 1], [1, 1, 1, 1, 1]])(Path('x'))
    assert (out == 1).all()
    raises(lambda: ensemble_predictor([a, b], [[0, 1, 1, 1, 1], [0, 1, 1, 1, 1]]))  # class 0 has no weight
    raises(lambda: ensemble_predictor([a, b], [1, 2, 3]))                            # wrong shape


# --------------------------------------------------------------------------- merging

class Tiny(nn.Module):
    def __init__(self, seed, outputs=3):
        super().__init__()
        torch.manual_seed(seed)
        self.body = nn.Linear(4, 4)
        self.head = nn.Linear(4, outputs)
        self.register_buffer('steps', torch.tensor(seed))
        self.classes = {0: 'road', 1: 'pole'}


def test_average_weights():
    a, b = Tiny(1), Tiny(2)
    assert torch.equal(average_weights(a, b, 1.0).body.weight, a.body.weight)
    assert torch.equal(average_weights(a, b, 0.0).body.weight, b.body.weight)
    half = average_weights(a, b, 0.5)
    assert torch.allclose(half.body.weight, (a.body.weight + b.body.weight) / 2)
    assert half.steps.item() == 1                                   # integer buffer copied from a
    assert torch.equal(a.body.weight, Tiny(1).body.weight)          # inputs untouched
    other_classes = Tiny(3)
    other_classes.classes = {0: 'road', 1: 'sign'}
    raises(lambda: average_weights(a, other_classes, 0.5))
    raises(lambda: average_weights(a, b, 1.5))
    raises(lambda: average_weights(a, nn.Linear(4, 3), 0.5))


def with_body(model, weight):
    model.body.weight.data = torch.tensor(weight, dtype=torch.float32).view(4, 4)
    model.body.bias.data.zero_()
    return model


def test_ties_merge_steps():
    base = with_body(Tiny(0, outputs=7), [0.0] * 16)                # other head shape, like Cityscapes
    # Task vectors (base is zero, so they equal the weights). Biases are zero everywhere.
    a = with_body(Tiny(1), [4, -3, 1, 0.1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    b = with_body(Tiny(2), [2, 3, -1, 0.1, 0, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    merged = ties_merge(base, [a, b], scale=1.0, keep=1.0).body.weight.flatten()[:6]
    # Position 0 agrees: mean(4, 2) = 3. Positions 1 and 2 cancel exactly (-3 vs 3, 1 vs -1), so the
    # elected sign is 0 and nothing is added. Position 3: both 0.1. Positions 4, 5: one model each.
    assert torch.allclose(merged, torch.tensor([3.0, 0.0, 0.0, 0.1, 2.0, 5.0]))
    # Trimming to the top 20% of 20 values (16 weights + 4 biases) keeps 4 per model:
    # a keeps 4, -3, 1, 2 and b keeps 2, 3, -1, 5, so both 0.1 entries are dropped.
    trimmed = ties_merge(base, [a, b], scale=1.0, keep=0.2).body.weight.flatten()[:6]
    assert torch.allclose(trimmed, torch.tensor([3.0, 0.0, 0.0, 0.0, 2.0, 5.0]))
    # scale multiplies the merged task vector.
    assert torch.allclose(ties_merge(base, [a, b], scale=0.5, keep=1.0).body.weight.flatten()[0], torch.tensor(1.5))
    # The head has no counterpart in base (7 vs 3 outputs): plain average.
    assert torch.allclose(ties_merge(base, [a, b]).head.weight, (a.head.weight + b.head.weight) / 2)
    raises(lambda: ties_merge(base, [a, b], keep=0))


def test_ties_merge_single_model_is_identity():
    base, a = Tiny(0), Tiny(1)
    merged = ties_merge(base, [a], scale=1.0, keep=1.0)
    assert torch.allclose(merged.body.weight, a.body.weight) and torch.allclose(merged.head.weight, a.head.weight)


# --------------------------------------------------------------------------- weight search

def write_pair(folder, name, mask):
    Image.fromarray(np.zeros((*mask.shape, 3), np.uint8)).save(folder / f'{name}.jpg')
    Image.fromarray(mask.astype(np.uint8)).save(folder / f'{name}.png')
    return ImageMaskPair(folder / f'{name}.jpg', folder / f'{name}.png')


def test_cached_scores_and_best_weights():
    with tempfile.TemporaryDirectory() as tmp:
        mask = np.array([[0, 1, 255, 2], [0, 1, 4, 3]], dtype=np.int64)
        pair = write_pair(Path(tmp), 'a', mask)

        def right_about_0_and_1(_path):   # model A: correct for road and pole, says 'other' elsewhere
            truth = np.where(mask == 255, 4, mask)
            guess = np.where(np.isin(truth, [0, 1]), truth, 4)
            return torch.nn.functional.one_hot(torch.from_numpy(guess), 5).permute(2, 0, 1).float() * 0.9 + 0.02

        def right_everywhere(_path):      # model B: always correct, but less confident
            truth = torch.from_numpy(np.where(mask == 255, 4, mask))
            return torch.nn.functional.one_hot(truth, 5).permute(2, 0, 1).float() * 0.5 + 0.1

        scores_a, targets = cached_scores(right_about_0_and_1, [pair], stride=1)
        scores_b, _ = cached_scores(right_everywhere, [pair], stride=1)
        assert scores_a.shape == (5, 7) and targets.tolist() == [0, 1, 2, 0, 1, 4, 3]   # the 255 pixel dropped
        weights, miou = best_class_weights([[(scores_a, targets), (scores_b, targets)]], device='cpu')
        assert miou == 1.0 and weights.shape == (2, 5) and np.allclose(weights.sum(0), 1)
        # Equal weights are not enough: A's confident 'other' outvotes B on sign and light.
        assert ensemble_score(scores_a, scores_b, targets, [0.5] * 5) < 1.0


def ensemble_score(first, second, targets, w):
    w = torch.tensor(w)[:, None]
    return float(((w * first.float() + (1 - w) * second.float()).argmax(0) == targets).float().mean())


# --------------------------------------------------------------------------- EoMT class scores

class FakeEoMT(nn.Module):
    """Has the EoMT inference methods lightly_class_scores calls, with fixed outputs."""
    classes = {7: 'road', 17: 'pole', 19: 'traffic light', 20: 'traffic sign', 23: 'sky', 26: 'car'}

    def __init__(self, per_pixel):
        super().__init__()
        self.per_pixel = per_pixel
        self.dummy = nn.Parameter(torch.zeros(1))

    def preprocess_image(self, path):
        h, w = self.per_pixel.shape[1:]
        return torch.zeros(3, h, w), {'origins': [(0, 0, w, False)], 'num_crops': 1,
                                      'resized_h': h, 'resized_w': w, 'orig_h': 2 * h, 'orig_w': 2 * w}

    def preprocess_batch(self, batch):
        return torch.stack(batch)

    def forward_backend(self, x):
        return 'masks', 'classes'

    def to_per_pixel_logits_semantic(self, mask_logits, class_logits):
        assert (mask_logits, class_logits) == ('masks', 'classes')
        return self.per_pixel[None]

    def untile(self, crop_logits, origins, image_sizes):
        return [crop_logits[0]]


def test_lightly_class_scores():
    per_pixel = torch.tensor([        # channels: road, pole, light, sign, sky, car, "no object"
        [0.50, 0.10], [0.00, 0.10], [0.00, 0.00], [0.00, 0.30], [0.30, 0.10], [0.30, 0.20], [9.00, 9.00],
    ])[:, None, :]
    scores = lightly_class_scores(FakeEoMT(per_pixel))(Path('x'))
    assert scores.shape == (5, 2, 4)                                 # resized to the original size
    assert torch.allclose(scores.sum(0), torch.ones(2, 4))           # probabilities
    # Road (0.5) is the single best Cityscapes class, but sky + car = 0.6 make 'other' win.
    assert scores[:, 0, 0].argmax() == 4 and torch.isclose(scores[4, 0, 0], torch.tensor(0.6 / 1.1))
    assert torch.isclose(scores[2, 0, 3], torch.tensor(0.3 / 0.8))  # index 2 = traffic sign
    assert scores[3].max() == 0                                      # no traffic-light score anywhere


if __name__ == '__main__':
    for name, test in list(globals().items()):
        if name.startswith('test_'):
            test()
            print('ok ', name)
    print('ALL ENSEMBLE TESTS PASSED')

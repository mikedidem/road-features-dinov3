"""Combine segmentation models: output ensembles and merged weights.

Three ways to get one predictor from specialists fine-tuned from the same checkpoint:

* :func:`ensemble_predictor` (output ensemble; deep ensembles, Lakshminarayanan et al.,
  NeurIPS 2017): run every model and average their per-pixel class probabilities, with a
  weight per model and class (:func:`best_class_weights` picks them on validation data).
  Costs one forward pass per model.
* :func:`average_weights` (linear merge; model soups, Wortsman et al., ICML 2022; WiSE-FT,
  Wortsman et al., CVPR 2022): one model with parameters ``alpha * a + (1 - alpha) * b``.
* :func:`ties_merge` (TIES-Merging, Yadav et al., NeurIPS 2023): adds to the shared
  starting point only the larger, sign-consistent parts of what each fine-tune changed.

A merged model costs one forward pass, like a single model. Merging tends to work only for
models that share a starting point: fine-tuning from the same pretrained weights keeps them
in one basin of the loss landscape (Neyshabur et al., NeurIPS 2020).
"""
from __future__ import annotations

import copy
import itertools
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from src.img_seg.street_scene import CLASS_NAMES, IGNORE_INDEX, ImageMaskPair

# image path -> (num classes, H, W) probabilities over our classes, summing to 1 per pixel.
ScoreFunction = Callable[[Path], torch.Tensor]


def ensemble_predictor(score_functions: Sequence[ScoreFunction],
                       weights: Sequence[float] | Sequence[Sequence[float]] | None = None,
                       ) -> Callable[[Path], np.ndarray]:
    """A ``predict(image_path) -> class ids`` that averages several models' probabilities.

    ``weights`` gives one weight per model, or one weight per model *and class*
    (shape: models x classes). For every class the weights are normalised to sum to 1
    across models. Default: equal weights.
    """
    num_models, num_classes = len(score_functions), len(CLASS_NAMES)
    if weights is None:
        weights = np.ones((num_models, num_classes))
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim == 1:
        weights = np.repeat(weights[:, None], num_classes, axis=1)
    if weights.shape != (num_models, num_classes) or (weights < 0).any():
        raise ValueError(f'Expected non-negative weights of shape ({num_models},) or '
                         f'({num_models}, {num_classes}); got {weights.shape}.')
    if (weights.sum(axis=0) == 0).any():
        raise ValueError('Every class needs a non-zero weight for at least one model.')
    weights = torch.as_tensor(weights / weights.sum(axis=0), dtype=torch.float32)

    def predict(image_path: Path) -> np.ndarray:
        total = None
        for weight, scores_of in zip(weights, score_functions):
            scores = scores_of(image_path)
            weighted = weight.to(scores.device)[:, None, None] * scores
            total = weighted if total is None else total + weighted
        return total.argmax(dim=0).cpu().numpy()

    return predict


def average_weights(model_a: nn.Module, model_b: nn.Module, alpha: float) -> nn.Module:
    """A new model with parameters ``alpha * a + (1 - alpha) * b``.

    Both models must have the same architecture, and the same classes in the same order
    (checked when the models have a ``classes`` attribute, as LightlyTrain models do).
    Integer buffers (e.g. counters) are copied from ``model_a``.
    """
    if not 0 <= alpha <= 1:
        raise ValueError(f'alpha must be in [0, 1], got {alpha}.')
    if getattr(model_a, 'classes', None) != getattr(model_b, 'classes', None):
        raise ValueError('The models predict different classes, so their heads cannot be averaged.')
    state_a, state_b = model_a.state_dict(), model_b.state_dict()
    if state_a.keys() != state_b.keys():
        raise ValueError('The models have different parameters: they are not the same architecture.')

    merged_state = {}
    for name, value_a in state_a.items():
        value_b = state_b[name]
        if value_a.shape != value_b.shape:
            raise ValueError(f'{name}: shape {tuple(value_a.shape)} vs {tuple(value_b.shape)}.')
        if value_a.is_floating_point():
            # lerp(b, a, alpha) = b + alpha * (a - b), computed in float32 for precision.
            merged_state[name] = torch.lerp(value_b.float(), value_a.float(), alpha).to(value_a.dtype)
        else:
            merged_state[name] = value_a.clone()

    merged = copy.deepcopy(model_a)
    merged.load_state_dict(merged_state)
    return merged


def ties_merge(base: nn.Module, finetuned: Sequence[nn.Module], scale: float = 1.0,
               keep: float = 0.2) -> nn.Module:
    """TIES-Merging: ``base + scale * merged task vector``.

    A task vector is what fine-tuning changed: ``finetuned - base``. Following the paper,
    for each task vector (1) *trim*: keep only its ``keep`` fraction of largest-magnitude
    changes, set the rest to zero; (2) *elect a sign* for every parameter: the sign of the
    summed trimmed changes; (3) *disjoint mean*: average only the changes that agree with
    that sign. ``scale`` is the paper's lambda.

    Parameters that ``base`` lacks or has in another shape (here: the class head, which has
    19 Cityscapes classes in ``base`` and our 5 in the specialists) have no task vector;
    they are averaged plainly. Integer buffers are copied from the first fine-tuned model.
    """
    if not 0 < keep <= 1:
        raise ValueError(f'keep must be in (0, 1], got {keep}.')
    states = [model.state_dict() for model in finetuned]
    if any(state.keys() != states[0].keys() for state in states):
        raise ValueError('The fine-tuned models have different parameters.')
    base_state = base.state_dict()

    def has_task_vector(name: str) -> bool:
        return (states[0][name].is_floating_point() and name in base_state
                and base_state[name].shape == states[0][name].shape)

    shared = [name for name in states[0] if has_task_vector(name)]
    # One flat task vector per model, over all shared parameters, so trimming is global.
    base_flat = torch.cat([base_state[name].float().flatten() for name in shared])
    task_vectors = torch.stack([torch.cat([state[name].float().flatten() for name in shared]) - base_flat
                                for state in states])

    trimmed = torch.zeros_like(task_vectors)
    for row, vector in enumerate(task_vectors):
        kept = max(1, round(keep * vector.numel()))
        threshold = vector.abs().kthvalue(vector.numel() - kept + 1).values
        trimmed[row] = torch.where(vector.abs() >= threshold, vector, torch.zeros_like(vector))
    elected = torch.sign(trimmed.sum(dim=0))
    agrees = (torch.sign(trimmed) == elected) & (trimmed != 0)
    merged_vector = (trimmed * agrees).sum(dim=0) / agrees.sum(dim=0).clamp_min(1)
    merged_flat = base_flat + scale * merged_vector

    merged_state, offset = {}, 0
    for name in shared:
        size = states[0][name].numel()
        merged_state[name] = merged_flat[offset:offset + size].view_as(states[0][name]).to(states[0][name].dtype)
        offset += size
    for name, value in states[0].items():
        if name in merged_state:
            continue
        if value.is_floating_point():
            merged_state[name] = torch.stack([state[name].float() for state in states]).mean(0).to(value.dtype)
        else:
            merged_state[name] = value.clone()

    merged = copy.deepcopy(finetuned[0])
    merged.load_state_dict(merged_state)
    return merged


def cached_scores(scores_of: ScoreFunction, pairs: Sequence[ImageMaskPair],
                  stride: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """One model's probabilities on ``pairs``, every ``stride``-th pixel, for weight tuning.

    Returns ``(scores, targets)``: (num classes, N) float16 probabilities and (N,) labels for
    the N labelled pixels (ignore pixels dropped), concatenated over the images. Pixels of
    a regular grid, so every image counts in proportion to its area, as in the full metric.
    """
    all_scores, all_targets = [], []
    for pair in pairs:
        target = torch.from_numpy(np.array(Image.open(pair.mask), dtype=np.int64))[::stride, ::stride]
        probabilities = scores_of(pair.image)[:, ::stride, ::stride]
        labelled = target != IGNORE_INDEX
        all_scores.append(probabilities[:, labelled.to(probabilities.device)].half().cpu())
        all_targets.append(target[labelled])
    return torch.cat(all_scores, dim=1), torch.cat(all_targets)


def best_class_weights(cached: Sequence[Sequence[tuple[torch.Tensor, torch.Tensor]]],
                       levels: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
                       device: str = 'cuda') -> tuple[np.ndarray, float]:
    """Per-class weights for a two-model ensemble that maximise mean mIoU over datasets.

    ``cached[d][m]`` is :func:`cached_scores` of model ``m`` (0 or 1) on dataset ``d``.
    Tries every combination of ``levels`` for model 0's weight on each class (model 1 gets
    1 minus it): 5 levels and 5 classes are 3,125 combinations, each scored on every
    dataset. Returns the weights, shape (2, num classes), and the best mean mIoU.
    """
    num_classes = len(CLASS_NAMES)
    data = [(first.to(device).float(), second.to(device).float(), targets.to(device))
            for (first, targets), (second, _) in cached]
    best_weights, best_miou = None, -1.0
    for combination in itertools.product(levels, repeat=num_classes):
        w = torch.tensor(combination, device=device)[:, None]
        mious = []
        for first, second, targets in data:
            predictions = (w * first + (1 - w) * second).argmax(dim=0)
            confusion = torch.bincount(targets * num_classes + predictions,
                                       minlength=num_classes ** 2).view(num_classes, num_classes).double()
            hits = confusion.diag()
            mious.append((hits / (confusion.sum(0) + confusion.sum(1) - hits).clamp_min(1)).mean().item())
        if np.mean(mious) > best_miou:
            best_weights, best_miou = np.array([combination, [1 - c for c in combination]]), float(np.mean(mious))
    return best_weights, best_miou

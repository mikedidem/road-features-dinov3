"""Fully fine-tune LightlyTrain's published DINOv3 EoMT model on our five classes.

The starting point is ``dinov3/vits16-eomt-cityscapes``: a DINOv3 ViT-S/16 with an EoMT
head (Kerssies et al., CVPR 2025), fully fine-tuned on Cityscapes by LightlyTrain. Its
class head is re-initialised for our classes; everything else continues training with
LightlyTrain's default EoMT recipe (1024 x 1024 crops, layer-wise lr decay, warm-up).

From a notebook, call :func:`fine_tune`. Training runs in a subprocess (this module run
as a script) so that a failure such as CUDA out of memory releases the GPU.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.img_seg.ensemble import ScoreFunction
from src.img_seg.evaluation import Predictor, class_lookup
from src.img_seg.runs import RunResult, run_streaming
from src.img_seg.street_scene import CLASS_NAMES, IGNORE_INDEX

BASE_MODEL = 'dinov3/vits16-eomt-cityscapes'
EFFECTIVE_BATCH = 8  # images per optimizer step


def data_config(train_dir: Path, val_dir: Path) -> dict:
    """LightlyTrain's dataset description for one of our image/mask splits."""
    return {
        'train': {'images': str(Path(train_dir) / 'images'), 'masks': str(Path(train_dir) / 'masks')},
        'val': {'images': str(Path(val_dir) / 'images'), 'masks': str(Path(val_dir) / 'masks')},
        # Every mask value must be listed, so 255 is named, then ignored.
        'classes': {**dict(enumerate(CLASS_NAMES)), IGNORE_INDEX: 'void'},
        'ignore_classes': [IGNORE_INDEX],
    }


def fine_tune(out_dir: Path, data: dict, steps: int, micro_batch: int,
              effective_batch: int = EFFECTIVE_BATCH, val_every: int = 500, **options) -> RunResult:
    """Train for ``steps`` optimizer steps of ``effective_batch`` images.

    The GPU processes ``micro_batch`` images at a time and accumulates gradients over
    ``effective_batch // micro_batch`` passes, so the result does not depend on the
    micro-batch. Checkpoints are saved every ``val_every`` steps; if ``out_dir`` holds an
    interrupted run, it resumes from its last checkpoint.
    """
    if effective_batch % micro_batch:
        raise ValueError(f'micro_batch {micro_batch} must divide effective_batch {effective_batch}.')
    resume = (Path(out_dir) / 'checkpoints' / 'last.ckpt').is_file()
    print(f'{"Resuming" if resume else "Starting"} {out_dir}: micro-batch {micro_batch} x '
          f'{effective_batch // micro_batch} accumulation = {effective_batch} images per step.', flush=True)
    settings = {
        'out': str(out_dir), 'data': data, 'model': BASE_MODEL, 'steps': steps,
        'batch_size': micro_batch, 'gradient_accumulation_steps': effective_batch // micro_batch,
        'resume_interrupted': resume, 'overwrite': not resume,
        'logger_args': {'val_every_num_steps': val_every},
        'save_checkpoint_args': {'save_every_num_steps': val_every},
        'metric_args': {'classwise': True},
        **options,
    }
    return run_streaming(['-m', 'src.img_seg.lightly_finetune', json.dumps(settings)],
                         env={'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'})


def exported_model(out_dir: Path, which: str = 'last') -> Path:
    """The exported model of a run: ``'last'`` (reported) or ``'best'`` (chosen on val)."""
    return Path(out_dir) / 'exported_models' / f'exported_{which}.pt'


def lightly_predictor(model) -> tuple[Predictor, np.ndarray]:
    """A loaded LightlyTrain model as ``predict(image_path)``, and its map to our classes."""
    def predict(image_path: Path) -> np.ndarray:
        with torch.inference_mode():
            return model.predict(str(image_path)).cpu().numpy()

    return predict, class_lookup(model.classes)


def lightly_class_scores(model) -> ScoreFunction:
    """A loaded LightlyTrain EoMT model as ``scores(image_path)``: per-pixel probabilities
    over our classes, shape (num classes, H, W) at the image's resolution.

    Follows ``model.predict`` step by step (same resize, tiling and untiling) but stops
    before its argmax. EoMT's per-pixel score for class k is the sum over queries of
    mask probability x class probability. Model classes that map to the same class of
    ours are added up (for a Cityscapes model, everything except road, pole, sign and
    light becomes 'other'), then the scores are normalised to sum to 1 at each pixel.
    """
    model.eval()
    lookup = class_lookup(model.classes)
    # Internal class k is the k-th key of model.classes; its target channel in our classes:
    internal_to_ours = torch.as_tensor(lookup[list(model.classes.keys())], dtype=torch.long)

    def scores(image_path: Path) -> torch.Tensor:
        with torch.inference_mode():
            image, info = model.preprocess_image(str(image_path))
            mask_logits, class_logits = model.forward_backend(model.preprocess_batch([image]))
            crops = model.to_per_pixel_logits_semantic(mask_logits, class_logits)
            per_class = model.untile(crop_logits=crops, origins=info['origins'],
                                     image_sizes=[(info['resized_h'], info['resized_w'])])[0]
            per_class = per_class[:-1]  # drop EoMT's extra "no object" channel, as predict() does
            per_class = F.interpolate(per_class[None], size=(info['orig_h'], info['orig_w']),
                                      mode='bilinear')[0]
            ours = torch.zeros((len(CLASS_NAMES), *per_class.shape[1:]), device=per_class.device)
            ours.index_add_(0, internal_to_ours.to(per_class.device), per_class.float())
            return ours / ours.sum(dim=0, keepdim=True).clamp_min(1e-12)

    return scores


def _train_from_command_line() -> None:
    import lightly_train

    settings = json.loads(sys.argv[1])
    # JSON object keys are strings; LightlyTrain needs integer class ids.
    settings['data']['classes'] = {int(k): v for k, v in settings['data']['classes'].items()}
    lightly_train.train_semantic_segmentation(**settings)


if __name__ == '__main__':
    _train_from_command_line()

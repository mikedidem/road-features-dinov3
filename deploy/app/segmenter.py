"""Model wrapper for serving: road-feature segmentation with the fine-tuned DINOv3 EoMT model.

Loads a LightlyTrain export from a local path or s3://bucket/key, predicts batches of images,
and returns per image: the class map (our 5 classes), the class shares, a confidence summary
(the label-free signals used for drift monitoring) and a timing breakdown.
"""
from __future__ import annotations

import os
import tempfile
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

CLASS_NAMES = ('road', 'pole', 'traffic sign', 'traffic light', 'other')
OTHER = 4
LOW_CONFIDENCE = 0.5  # a pixel whose top class probability is below this counts as uncertain


def fetch(uri: str) -> str:
    """Local path for ``uri``; s3:// objects are downloaded once to a temporary folder."""
    if not uri.startswith('s3://'):
        return uri
    import boto3
    bucket, key = uri[5:].split('/', 1)
    local = os.path.join(tempfile.gettempdir(), os.path.basename(key))
    if not os.path.exists(local):
        boto3.client('s3').download_file(bucket, key, local)
    return local


def class_lookup(model_classes) -> np.ndarray:
    names = {int(k): (v['name'] if isinstance(v, dict) else str(v)) for k, v in model_classes.items()}
    lookup = np.full(max(names) + 1, OTHER, dtype=np.uint8)
    for k, name in names.items():
        if name in CLASS_NAMES:
            lookup[k] = CLASS_NAMES.index(name)
    return lookup


@dataclass
class Prediction:
    classes: np.ndarray                      # (H, W) uint8, index into CLASS_NAMES
    shares: dict                             # class name -> share of the image's pixels
    mean_confidence: float                   # mean top-class probability over pixels
    low_confidence_share: float              # share of pixels with top probability < LOW_CONFIDENCE
    foreground_confidence: float             # mean top probability over pole / sign / light pixels
    timing_ms: dict = field(default_factory=dict)


class Segmenter:
    def __init__(self, model_uri: str, device: str | None = None, half: bool = False,
                 fast: bool = os.environ.get('FAST', '1') == '1'):
        import lightly_train
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = lightly_train.load_model(fetch(model_uri), device=self.device)
        self.model.eval()
        self.half = half and self.device == 'cuda'
        self.lookup = torch.as_tensor(class_lookup(self.model.classes), device=self.device)
        self.model_uri = model_uri
        # fast: combine the query masks with the class scores at the model's mask resolution and
        # upsample only the class maps (tools/latency_study.py: -17% time, -82% GPU memory, -0.3 mIoU)
        self.fast = fast

    def _sync(self):
        if self.device == 'cuda':
            torch.cuda.synchronize()

    @torch.inference_mode()
    def predict(self, images) -> list[Prediction]:
        """``images``: list of PIL images or (C, H, W) uint8 tensors."""
        m = self.model
        t0 = time.perf_counter()
        tensors, metas = zip(*(m.preprocess_image(im) for im in images))
        batch = m.preprocess_batch(list(tensors))
        self._sync()
        t1 = time.perf_counter()
        with torch.autocast('cuda', dtype=torch.float16, enabled=self.half):
            if self.fast:
                masks, classes = m.forward_train(batch, return_logits_per_layer=False)
                mask_logits, class_logits = masks[-1], classes[-1]
            else:
                mask_logits, class_logits = m.forward_backend(batch)
        self._sync()
        t2 = time.perf_counter()
        # As the model's own postprocess, but keeping class probabilities for confidence.
        crop_logits = m.to_per_pixel_logits_semantic(mask_logits.float(), class_logits.float())
        if self.fast:
            crop_logits = F.interpolate(crop_logits, batch.shape[-2:], mode='bilinear')
        per_image = torch.split(crop_logits, [meta['num_crops'] for meta in metas], dim=0)
        out = []
        for crops, meta in zip(per_image, metas):
            logits = m.untile(crop_logits=crops, origins=meta['origins'],
                              image_sizes=[(meta['resized_h'], meta['resized_w'])])[0][:-1]
            # EoMT scores are sum over queries of sigmoid(mask) x softmax(class): positive but not
            # normalized. Normalizing over the known classes gives a per-pixel class distribution.
            prob = logits.clamp_min(0)
            prob = prob / prob.sum(0, keepdim=True).clamp_min(1e-6)  # at model resolution
            top, idx = prob.max(dim=0)
            ours = self.lookup[m.internal_class_to_class[idx]]
            fg = (ours >= 1) & (ours <= 3)
            full = F.interpolate(logits[None], size=(meta['orig_h'], meta['orig_w']), mode='bilinear')[0]
            classes = self.lookup[m.internal_class_to_class[full.argmax(0)]].cpu().numpy()
            counts = np.bincount(classes.ravel(), minlength=len(CLASS_NAMES)) / classes.size
            out.append(Prediction(
                classes=classes,
                shares={n: round(float(c), 5) for n, c in zip(CLASS_NAMES, counts)},
                mean_confidence=round(float(top.mean()), 4),
                low_confidence_share=round(float((top < LOW_CONFIDENCE).float().mean()), 4),
                foreground_confidence=round(float(top[fg].mean()), 4) if fg.any() else float('nan')))
        self._sync()
        t3 = time.perf_counter()
        timing = {'preprocess': (t1 - t0) * 1e3, 'model': (t2 - t1) * 1e3, 'postprocess': (t3 - t2) * 1e3}
        for p in out:
            p.timing_ms = {k: round(v / len(out), 2) for k, v in timing.items()}
        return out

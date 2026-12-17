"""Training losses: plain cross-entropy, OHEM cross-entropy, and Dice.

- ce:   nn.CrossEntropyLoss, the tutorial default.
- ohem: online hard example mining cross-entropy, as in MMSegmentation's
        OHEMPixelSampler (thresh=0.7) used by many Cityscapes models. Only pixels
        whose ground-truth class probability is below the threshold are kept,
        but never fewer than `min_kept_ratio` of the valid pixels. MMSegmentation's
        Cityscapes configs keep at least 100k of ~1M pixels per batch (10%).
- dice: Meta's DINOv3 Dice loss (dinov3/eval/segmentation/loss.py, binary_dice_loss),
        applied per class to softmax probabilities. Meta's DiceLoss wrapper counts
        ignored pixels in the denominator and maps them to the last class, so here
        ignored pixels are zeroed in both prediction and target before the call.
"""
import importlib.util
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class OHEMCrossEntropy(nn.Module):
    def __init__(self, ignore_index=255, thresh=0.7, min_kept_ratio=0.1):
        super().__init__()
        self.ignore_index = ignore_index
        self.thresh = thresh
        self.min_kept_ratio = min_kept_ratio

    def forward(self, logits, target):
        num_classes = logits.shape[1]
        valid = target != self.ignore_index
        pixel_loss = F.cross_entropy(logits, target, ignore_index=self.ignore_index, reduction='none')
        with torch.no_grad():
            prob = logits.softmax(dim=1)
            gt_prob = prob.gather(1, target.clamp(0, num_classes - 1).unsqueeze(1)).squeeze(1)
            valid_prob = gt_prob[valid]
            if valid_prob.numel() == 0:
                return pixel_loss.sum() * 0.0
            # Raise the threshold if needed so at least min_kept pixels are used (MMSegmentation rule).
            min_kept = max(1, int(self.min_kept_ratio * valid_prob.numel()))
            kth = valid_prob.kthvalue(min(min_kept, valid_prob.numel())).values
            threshold = max(float(kth), self.thresh)
            keep = valid & (gt_prob <= threshold)
        return pixel_loss[keep].mean()


_META_BINARY_DICE = None


def _meta_binary_dice():
    # Loaded on first use and cached at module level, not stored on the loss object:
    # train_segmentation.py pickles the criterion into final_model.pth, and a function
    # from a file-loaded module cannot be pickled.
    global _META_BINARY_DICE
    if _META_BINARY_DICE is None:
        repo = Path(os.environ.get('DINOv3_REPO', Path(__file__).resolve().parents[2] / 'dinov3'))
        path = repo / 'dinov3' / 'eval' / 'segmentation' / 'loss.py'
        spec = importlib.util.spec_from_file_location('dinov3_segmentation_loss', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _META_BINARY_DICE = module.binary_dice_loss
    return _META_BINARY_DICE


class MaskedDiceLoss(nn.Module):
    def __init__(self, ignore_index=255, smooth=1, exponent=2):
        super().__init__()
        self.ignore_index = ignore_index
        self.smooth = smooth
        self.exponent = exponent
        _meta_binary_dice()  # fail early if Meta's loss file is missing

    def forward(self, logits, target):
        binary_dice_loss = _meta_binary_dice()
        num_classes = logits.shape[1]
        valid = target != self.ignore_index
        prob = logits.softmax(dim=1) * valid.unsqueeze(1)
        one_hot = F.one_hot(target.clamp(0, num_classes - 1), num_classes).permute(0, 3, 1, 2)
        one_hot = one_hot * valid.unsqueeze(1)
        total = 0.0
        for c in range(num_classes):
            total = total + binary_dice_loss(
                prob[:, c], one_hot[:, c], valid_mask=valid.long(),
                smooth=self.smooth, exponent=self.exponent,
            )
        return total / num_classes


def build_criterion(name, ignore_index=255):
    if name == 'ce':
        return nn.CrossEntropyLoss(ignore_index=ignore_index)
    if name == 'ohem':
        return OHEMCrossEntropy(ignore_index=ignore_index)
    if name == 'dice':
        return MaskedDiceLoss(ignore_index=ignore_index)
    raise ValueError(f'Unknown loss {name!r}; choose ce, ohem or dice')


if __name__ == '__main__':
    torch.manual_seed(0)
    target = torch.randint(0, 5, (2, 8, 8))
    target[:, :2] = 255
    perfect = F.one_hot(target.clamp(0, 4), 5).permute(0, 3, 1, 2).float() * 20
    random_logits = torch.randn(2, 5, 8, 8)

    # Dice: near 0 for perfect predictions, and ignored pixels must not matter.
    dice = MaskedDiceLoss()
    assert dice(perfect, target) < 0.01, dice(perfect, target)
    changed = perfect.clone()
    changed[:, :, :2] = torch.randn(2, 5, 2, 8) * 50
    assert torch.isclose(dice(changed, target), dice(perfect, target), atol=1e-6)

    # OHEM: equals plain CE when every pixel is hard; keeps at least 10% of valid pixels.
    ohem, ce = OHEMCrossEntropy(), nn.CrossEntropyLoss(ignore_index=255)
    flat = torch.zeros(2, 5, 8, 8)  # every class prob 0.2 < 0.7, so all pixels kept
    assert torch.isclose(ohem(flat, target), ce(flat, target))
    assert ohem(perfect, target) < 1e-3  # all easy: falls back to the 10% hardest, still ~0
    loss = ohem(random_logits.requires_grad_(), target)
    loss.backward()
    assert torch.isfinite(loss) and random_logits.grad is not None
    # Every criterion must survive torch.save, which pickles it into final_model.pth.
    import io
    for name in ('ce', 'ohem', 'dice'):
        torch.save({'loss': build_criterion(name)}, io.BytesIO())
    print('Loss self-check passed: dice(perfect) =', float(dice(perfect, target)),
          '| ohem(random) =', float(loss), '| ce(random) =', float(ce(random_logits, target)))

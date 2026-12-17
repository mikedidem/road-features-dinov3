"""Semantic segmentation metrics computed from one dataset-wide confusion matrix.

The tutorial version (copied from ESPNet's IOUEval) computed IoU per batch and
averaged the batch scores. That scored classes absent from a batch as IoU 0,
depended on batch size, and divided by one batch too many. This version adds
pixel counts over every batch first and computes each metric once, the way the
Cityscapes, Mapillary Vistas and BDD100K benchmarks do.
"""
import numpy as np
import torch


class IOUEval:
    def __init__(self, nClasses, ignore_index=255):
        self.nClasses = nClasses
        self.ignore_index = ignore_index
        self.reset()

    def reset(self):
        # confusion[t, p] = number of pixels with ground truth t predicted as p.
        self.confusion = np.zeros((self.nClasses, self.nClasses), dtype=np.int64)

    def addBatch(self, predict, gth):
        """Add one batch. `predict` and `gth` are class-ID tensors of equal shape."""
        predict = predict.reshape(-1)
        gth = gth.reshape(-1)
        # Drop ignored pixels (even when ignore_index is a valid class ID) and out-of-range ones.
        valid = (gth >= 0) & (gth < self.nClasses)
        if self.ignore_index is not None:
            valid &= gth != self.ignore_index
        index = gth[valid].long() * self.nClasses + predict[valid].long()
        counts = torch.bincount(index, minlength=self.nClasses ** 2)
        self.confusion += counts.reshape(self.nClasses, self.nClasses).cpu().numpy()

    def getMetric(self):
        """Return overall pixel accuracy, per-class accuracy, per-class IoU and mIoU.

        A class with no ground-truth and no predicted pixels has an undefined IoU.
        It is NaN and is left out of the mean, instead of counting as 0.
        """
        hist = self.confusion.astype(np.float64)
        true_positive = np.diag(hist)
        gt_pixels = hist.sum(axis=1)      # TP + FN
        pred_pixels = hist.sum(axis=0)    # TP + FP
        union = gt_pixels + pred_pixels - true_positive

        with np.errstate(divide='ignore', invalid='ignore'):
            overall_acc = true_positive.sum() / hist.sum() if hist.sum() else float('nan')
            per_class_acc = np.where(gt_pixels > 0, true_positive / gt_pixels, np.nan)
            per_class_iu = np.where(union > 0, true_positive / union, np.nan)

        mIOU = float(np.nanmean(per_class_iu)) if np.any(union > 0) else float('nan')
        return float(overall_acc), per_class_acc, per_class_iu, mIOU


if __name__ == '__main__':
    # Self-check: perfect predictions must score 1.0 even when some classes never appear.
    def image(classes):
        mask = torch.full((10, 10), 4)
        for row, value in enumerate(classes):
            mask[row * 2:row * 2 + 2] = value
        return mask

    with_pole = torch.stack([image([0, 1]), image([0, 1])])
    road_only = torch.stack([image([0]), image([0])])
    metric = IOUEval(5)
    for batch in (with_pole, road_only, road_only, road_only):
        metric.addBatch(batch, batch)
    acc, _, per_class, miou = metric.getMetric()
    assert acc == 1.0 and miou == 1.0, (acc, per_class, miou)
    assert np.isnan(per_class[2]) and np.isnan(per_class[3]), per_class

    # Ignored pixels must not count, whatever the model predicts there.
    target = torch.tensor([[0, 255], [4, 255]])
    metric = IOUEval(5)
    metric.addBatch(torch.tensor([[0, 3], [4, 1]]), target)
    assert metric.getMetric()[3] == 1.0

    # An in-range ignore_index must also be excluded: class-1 ground truth is not scored.
    metric = IOUEval(5, ignore_index=1)
    metric.addBatch(torch.tensor([0, 4, 0, 0]), torch.tensor([0, 4, 1, 1]))
    assert metric.confusion[1].sum() == 0 and metric.confusion.sum() == 2, metric.confusion
    assert metric.getMetric()[3] == 1.0

    # Known case: road IoU = 1 / (2 + 1 - 1) = 0.5, other IoU = 1 / (1 + 2 - 1) = 0.5.
    metric = IOUEval(5)
    metric.addBatch(torch.tensor([0, 4, 4]), torch.tensor([0, 0, 4]))
    _, _, per_class, miou = metric.getMetric()
    assert np.isclose(per_class[0], 0.5) and np.isclose(per_class[4], 0.5) and np.isclose(miou, 0.5)
    print('Metric self-check passed:', np.round(per_class, 3), 'mIoU', miou)

"""Latency / throughput optimization study for the joint model, with the accuracy cost of each step.

    python tools/latency_study.py --data <dir with bdd100k/ and mapillary_vistas_v2/ val subsets> --out outputs/latency_study.json

Variants (same model, same images; accuracy = five-class mIoU on validation subsets):
  A  fp32, LightlyTrain predict(), batch 1                         (reference)
  B  fp16 autocast, batch 1
  C  fp16 + low-resolution fusion: combine the 200 query masks with the class scores at the
     model's 1/4 mask resolution, then upsample the 5 class maps (instead of upsampling 200 masks)
  D  C, batch 4                                                     (throughput)
  E  C at input short side 768 instead of 1024
  F  C at input short side 512
Timing = preprocessing + model + postprocessing on the GPU, CUDA-synchronized; images already decoded.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

CLASSES = ('road', 'pole', 'traffic sign', 'traffic light', 'other')


def lookup_for(model):
    names = {int(k): (v['name'] if isinstance(v, dict) else str(v)) for k, v in model.classes.items()}
    lut = np.full(max(names) + 1, 4, np.int64)
    for k, n in names.items():
        if n in CLASSES:
            lut[k] = CLASSES.index(n)
    return torch.as_tensor(lut)


def predict_fast(m, images, half=True):
    """Variant C: fuse queries at low resolution. Returns class-id maps at the original size."""
    tensors, metas = zip(*(m.preprocess_image(im) for im in images))
    crops = m.preprocess_batch(list(tensors))
    H, W = crops.shape[-2:]
    with torch.autocast('cuda', dtype=torch.float16, enabled=half):
        mask_per_layer, class_per_layer = m.forward_train(crops, return_logits_per_layer=False)
    ml, cl = mask_per_layer[-1].float(), class_per_layer[-1].float()          # (B, Q, h, w), (B, Q, K+1)
    scores = torch.einsum('bqhw,bqc->bchw', ml.sigmoid(), cl.softmax(-1))     # (B, K+1, h, w), small
    scores = F.interpolate(scores, (H, W), mode='bilinear')
    out = []
    for crops_i, meta in zip(torch.split(scores, [mt['num_crops'] for mt in metas]), metas):
        logits = m.untile(crop_logits=crops_i, origins=meta['origins'],
                          image_sizes=[(meta['resized_h'], meta['resized_w'])])[0][:-1]
        logits = F.interpolate(logits[None], (meta['orig_h'], meta['orig_w']), mode='bilinear')[0]
        out.append(m.internal_class_to_class[logits.argmax(0)])
    return out


def confusion(pred, gt, n=5):
    valid = gt != 255
    return np.bincount(n * gt[valid].astype(np.int64) + pred[valid], minlength=n * n).reshape(n, n)


def miou(cm):
    iou = np.diag(cm) / (cm.sum(0) + cm.sum(1) - np.diag(cm) + 1e-9)
    return float(iou.mean()), [round(float(v), 4) for v in iou]


def main():
    import lightly_train
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, type=Path)
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True, type=Path)
    args = ap.parse_args()
    m = lightly_train.load_model(args.model, device='cuda').eval()
    lut = lookup_for(m).cuda()
    sets = {}
    for name in ('bdd100k', 'mapillary_vistas_v2'):
        imgs = sorted((args.data / name / 'images').glob('*.jpg'))
        sets[name] = [(Image.open(p).convert('RGB'), np.array(Image.open(args.data / name / 'masks' / f'{p.stem}.png')))
                      for p in imgs]
    full_size = tuple(m.image_size)

    def run(fn, batch, short_side=None):
        if short_side:
            m.image_size = (short_side, short_side)
        res, times, n_img = {}, [], 0
        try:
            with torch.inference_mode():
                warm = [im for im, _ in sets['bdd100k'][:batch]]
                for _ in range(2):
                    fn(warm)
                for name, pairs in sets.items():
                    cm = np.zeros((5, 5), np.int64)
                    for i in range(0, len(pairs), batch):
                        chunk = pairs[i:i + batch]
                        torch.cuda.synchronize()
                        t = time.perf_counter()
                        preds = fn([im for im, _ in chunk])
                        preds = [lut[p].cpu().numpy() for p in preds]
                        torch.cuda.synchronize()
                        times.append((time.perf_counter() - t) * 1e3 / len(chunk))
                        n_img += len(chunk)
                        for p, (_, gt) in zip(preds, chunk):
                            cm += confusion(p, gt)
                    res[name] = miou(cm)
        finally:
            m.image_size = full_size
        t = np.array(times)
        return {'ms_per_image_p50': round(float(np.percentile(t, 50)), 1),
                'ms_per_image_p95': round(float(np.percentile(t, 95)), 1),
                'images_per_s': round(1000 / float(t.mean()), 2),
                'miou': {k: round(v[0], 4) for k, v in res.items()},
                'iou': {k: dict(zip(CLASSES, v[1])) for k, v in res.items()},
                'peak_gpu_mem_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2)}

    def ref_fp32(images):
        return [m.predict(im) for im in images]

    def fp16(images):
        with torch.autocast('cuda', dtype=torch.float16):
            return [m.predict(im) for im in images]

    variants = {'A fp32, predict(), batch 1': (ref_fp32, 1, None),
                'B fp16, batch 1': (fp16, 1, None),
                'C fp16 + low-res fusion, batch 1': (lambda ims: predict_fast(m, ims), 1, None),
                'D fp16 + low-res fusion, batch 4': (lambda ims: predict_fast(m, ims), 4, None),
                'E C at short side 768': (lambda ims: predict_fast(m, ims), 1, 768),
                'F C at short side 512': (lambda ims: predict_fast(m, ims), 1, 512)}
    results = {'gpu': torch.cuda.get_device_name(0), 'images': {k: len(v) for k, v in sets.items()}, 'variants': {}}
    for name, (fn, batch, side) in variants.items():
        torch.cuda.reset_peak_memory_stats()
        r = run(fn, batch, side)
        results['variants'][name] = r
        print(f'{name:36s} {r["ms_per_image_p50"]:7.1f} ms  {r["images_per_s"]:5.2f} img/s  '
              f'mIoU BDD {r["miou"]["bdd100k"]:.4f}  Mapillary {r["miou"]["mapillary_vistas_v2"]:.4f}  '
              f'mem {r["peak_gpu_mem_gb"]} GB', flush=True)
    args.out.write_text(json.dumps(results, indent=1))


if __name__ == '__main__':
    main()

"""CPU quantization study: does int8 make the CPU deployment usable, and what does it cost in accuracy?

    python tools/quantization_study.py --data <dir with bdd100k/ and mapillary_vistas_v2/ val subsets> \
        --model <exported_last.pt> --out outputs/quantization_study.json [--per-set 25] [--threads 8]

The cloud demo runs on CPU (no GPU quota), where one 1024-px image takes about 3 s. Variants, all on
CPU with the low-resolution fusion path from latency_study.py:
  fp32       reference
  int8-dyn   PyTorch dynamic quantization of every nn.Linear (weights stored as int8, activations
             quantized on the fly per batch). In a ViT almost all compute is in Linear layers
             (qkv, attention projection, MLP), so this covers most of the model without calibration.
  each at input short side 1024 and 768.
Measured: ms/image (p50), five-class mIoU on the same images, serialized model size, and agreement of
the int8 class maps with fp32 (share of identical pixels).
"""
import argparse
import io
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from latency_study import confusion, lookup_for, miou, predict_fast


def size_mb(module):
    buf = io.BytesIO()
    torch.save(module.state_dict(), buf)
    return round(buf.tell() / 1e6, 1)


def main():
    import lightly_train
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, type=Path)
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--per-set', type=int, default=25)
    ap.add_argument('--threads', type=int, default=os.cpu_count())
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    fp32 = lightly_train.load_model(args.model, device='cpu').eval()
    int8 = torch.ao.quantization.quantize_dynamic(
        lightly_train.load_model(args.model, device='cpu').eval(), {torch.nn.Linear}, dtype=torch.qint8)
    n_linear = sum(isinstance(m, torch.nn.Linear) for m in fp32.modules())
    lut = lookup_for(fp32)
    sets = {}
    for name in ('bdd100k', 'mapillary_vistas_v2'):
        imgs = sorted((args.data / name / 'images').glob('*.jpg'))
        imgs = imgs[:: max(1, len(imgs) // args.per_set)][:args.per_set]
        sets[name] = [(Image.open(p).convert('RGB'), np.array(Image.open(args.data / name / 'masks' / f'{p.stem}.png')))
                      for p in imgs]

    results = {'cpu': platform.processor() or platform.machine(), 'threads': args.threads,
               'torch': torch.__version__, 'images': {k: len(v) for k, v in sets.items()},
               'linear_layers_quantized': n_linear,
               'model_size_mb': {'fp32': size_mb(fp32), 'int8-dyn': size_mb(int8)}, 'variants': {}}
    ref_preds = {}
    for side in (1024, 768):
        for label, m in (('fp32', fp32), ('int8-dyn', int8)):
            full = tuple(m.image_size)
            m.image_size = (side, side)
            times, res, agree = [], {}, []
            with torch.inference_mode():
                predict_fast(m, [sets['bdd100k'][0][0]], half=False)  # warm-up
                for name, pairs in sets.items():
                    cm = np.zeros((5, 5), np.int64)
                    for i, (im, gt) in enumerate(pairs):
                        t = time.perf_counter()
                        p = lut[predict_fast(m, [im], half=False)[0]].numpy()
                        times.append((time.perf_counter() - t) * 1e3)
                        cm += confusion(p, gt)
                        key = (side, name, i)
                        if label == 'fp32':
                            ref_preds[key] = p
                        else:
                            agree.append(float((p == ref_preds[key]).mean()))
                    res[name] = miou(cm)
            m.image_size = full
            t = np.array(times)
            r = {'ms_per_image_p50': round(float(np.percentile(t, 50)), 0),
                 'ms_per_image_p95': round(float(np.percentile(t, 95)), 0),
                 'miou': {k: round(v[0], 4) for k, v in res.items()},
                 'iou': {k: dict(zip(('road', 'pole', 'traffic sign', 'traffic light', 'other'), v[1])) for k, v in res.items()}}
            if agree:
                r['pixel_agreement_with_fp32'] = round(float(np.mean(agree)), 4)
            results['variants'][f'{label} @ {side}'] = r
            print(f'{label:9s} @ {side}: {r["ms_per_image_p50"]:6.0f} ms  mIoU BDD {r["miou"]["bdd100k"]:.4f}  '
                  f'Mapillary {r["miou"]["mapillary_vistas_v2"]:.4f}' + (f'  agree {r["pixel_agreement_with_fp32"]:.4f}' if agree else ''),
                  flush=True)
    print('model size MB:', results['model_size_mb'])
    args.out.write_text(json.dumps(results, indent=1))


if __name__ == '__main__':
    main()

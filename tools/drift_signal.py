"""Is model confidence a usable label-free drift signal?

    python tools/drift_signal.py --model <exported_last.pt> --out outputs/drift_signal.json

On the BDD100K val set (998) and 300 Mapillary val images, per image: mean top-class confidence
(as the deployed service computes it), five-class foreground IoU against the labels, and brightness.
Reports: (1) the in-distribution confidence range -> alarm threshold; (2) day vs night (a real shift);
(3) how well confidence ranks images by accuracy (Spearman correlation) -> can it stand in for labels?
Also scores the Loop video frames (no labels): good street views vs the phone-tilted end.
"""
import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'deploy'))
from app.segmenter import Segmenter  # noqa: E402

ZIPS = Path(__file__).resolve().parents[2] / 'street_scene_5k'


def fg_iou(pred, gt):
    valid = gt != 255
    p, g = np.isin(pred, (1, 2, 3)) & valid, np.isin(gt, (1, 2, 3)) & valid
    same = (pred == gt) & g
    union = (p | g).sum()
    return float(same.sum() / union) if union > 500 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--loop-frames', default='')
    ap.add_argument('--out', required=True, type=Path)
    args = ap.parse_args()
    seg = Segmenter(args.model, half=True)
    rows = []
    for name, limit in (('bdd100k', None), ('mapillary_vistas_v2', 300)):
        z = zipfile.ZipFile(ZIPS / f'{name}_5k.zip')
        imgs = sorted(i for i in z.namelist() if i.startswith('val/images/'))
        if limit:
            imgs = imgs[:: len(imgs) // limit][:limit]
        for k, member in enumerate(imgs):
            stem = Path(member).stem
            im = Image.open(io.BytesIO(z.read(member))).convert('RGB')
            gt = np.array(Image.open(io.BytesIO(z.read(f'val/masks/{stem}.png'))))
            p = seg.predict([im])[0]
            rows.append({'dataset': name, 'id': stem, 'confidence': p.mean_confidence,
                         'low_conf_share': p.low_confidence_share, 'fg_iou': fg_iou(p.classes, gt),
                         'luma': float(np.asarray(im.convert('L')).mean())})
            if k % 200 == 0:
                print(name, k, flush=True)
    conf = np.array([r['confidence'] for r in rows])
    iou = np.array([r['fg_iou'] for r in rows])
    luma = np.array([r['luma'] for r in rows])
    bdd = np.array([r['dataset'] == 'bdd100k' for r in rows])
    night, day = bdd & (luma < 40), bdd & (luma >= 55)
    ok = ~np.isnan(iou)
    rho, _ = spearmanr(conf[ok], iou[ok])
    # Bottom 10% by confidence: how much worse is their accuracy?
    lowc = ok & (conf <= np.quantile(conf[ok], 0.10))
    out = {
        'images': int(len(rows)),
        'in_distribution_confidence': {'mean': round(float(conf[day].mean()), 4),
                                       'p05': round(float(np.quantile(conf[day], 0.05)), 4),
                                       'p01': round(float(np.quantile(conf[day], 0.01)), 4)},
        'day_vs_night_bdd': {'day_images': int(day.sum()), 'night_images': int(night.sum()),
                             'confidence_day': round(float(conf[day].mean()), 4),
                             'confidence_night': round(float(conf[night].mean()), 4),
                             'fg_iou_day': round(float(np.nanmean(iou[day])), 4),
                             'fg_iou_night': round(float(np.nanmean(iou[night])), 4)},
        'confidence_vs_accuracy': {'spearman_rho': round(float(rho), 3), 'images_with_foreground': int(ok.sum()),
                                   'fg_iou_lowest_10pct_confidence': round(float(np.nanmean(iou[lowc])), 4),
                                   'fg_iou_rest': round(float(np.nanmean(iou[ok & ~lowc])), 4)},
        'per_dataset_confidence': {d: round(float(conf[[r['dataset'] == d for r in rows]].mean()), 4)
                                   for d in ('bdd100k', 'mapillary_vistas_v2')},
    }
    if args.loop_frames:
        frames = sorted(Path(args.loop_frames).glob('*.jpg'))
        lc = []
        for f in frames:
            lc.append(seg.predict([Image.open(f).convert('RGB')])[0].mean_confidence)
        lc = np.array(lc)
        n = len(lc)
        out['loop_video'] = {'frames': n, 'confidence_reconstructed_stretches': round(float(np.mean(np.r_[lc[22:91], lc[140:193]])), 4),
                             'confidence_phone_tilted_end': round(float(lc[196:].mean()), 4),
                             'per_frame': [round(float(v), 4) for v in lc]}
    print(json.dumps({k: v for k, v in out.items() if k != 'loop_video'}, indent=1))
    if 'loop_video' in out:
        print('loop:', {k: v for k, v in out['loop_video'].items() if k != 'per_frame'})
    out['rows'] = rows
    args.out.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()

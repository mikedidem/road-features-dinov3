"""Error analysis of the test-set predictions cached by raw_rescore.py.

Per test image and model it records:
  * the 5x5 confusion matrix (ours x predicted), ignore pixels dropped;
  * every ground-truth object (8-connected region of pole / sign / light): its area and the
    share of its pixels each model labels with the right class;
  * every predicted pole / sign / light region: its area and the share of it that lies on the same
    class in the ground truth, and on ignore pixels (for false-alarm counts);
  * mean image brightness (luma 0-255), a stand-in for day / night.

    python error_analysis.py <cache dir> <out dir> [--limit N]
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

AUDIT = Path(__file__).resolve().parent
sys.path.insert(0, str(AUDIT))

MODELS = ('zeroshot', 'bdd', 'mapillary2', 'joint')
DATASETS = ('bdd_test', 'map_test')
POLE, SIGN, LIGHT, IGNORE = 1, 2, 3, 255
EIGHT = np.ones((3, 3), bool)


def luts():
    from analyze import BDD
    from rebuild_mapillary import NEW
    return {'bdd_test': BDD.astype(np.uint8), 'map_test': NEW.astype(np.uint8)}


def one_image(args):
    cache, dataset, image_id, lut, models = args
    truth = lut[np.array(Image.open(cache / 'data' / dataset / 'masks' / f'{image_id}.png'))]
    luma = float(np.asarray(Image.open(cache / 'data' / dataset / 'images' / f'{image_id}.jpg').convert('L')).mean())
    valid = truth != IGNORE
    out = {'id': image_id, 'luma': luma, 'conf': {}, 'objects': [], 'predicted': []}
    preds = {m: np.array(Image.open(cache / 'pred' / m / dataset / f'{image_id}.png')) for m in models}
    for m, p in preds.items():
        out['conf'][m] = np.bincount(truth[valid] * 5 + p[valid], minlength=25).reshape(5, 5)
    for cls in (POLE, SIGN, LIGHT):
        regions, n = ndimage.label(truth == cls, EIGHT)
        if n:
            area = np.bincount(regions.ravel(), minlength=n + 1)[1:]
            hits = [np.bincount(regions.ravel(), weights=(preds[m] == cls).ravel(), minlength=n + 1)[1:] / area
                    for m in models]
            out['objects'] += [(cls, int(a), *map(float, h)) for a, *h in zip(area, *hits)]
        for k, m in enumerate(models):
            regions, n = ndimage.label(preds[m] == cls, EIGHT)
            if not n:
                continue
            area = np.bincount(regions.ravel(), minlength=n + 1)[1:]
            right = np.bincount(regions.ravel(), weights=(truth == cls).ravel(), minlength=n + 1)[1:] / area
            ignored = np.bincount(regions.ravel(), weights=(~valid).ravel(), minlength=n + 1)[1:] / area
            out['predicted'] += [(k, cls, int(a), float(r), float(g)) for a, r, g in zip(area, right, ignored)]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('cache', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--models', default=','.join(MODELS))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    lut = luts()
    models = tuple(args.models.split(','))
    for dataset in DATASETS:
        ids = sorted(p.stem for p in (args.cache / 'pred' / models[-1] / dataset).glob('*.png'))[:args.limit]
        for m in models:
            missing = [i for i in ids if not (args.cache / 'pred' / m / dataset / f'{i}.png').is_file()]
            assert not missing, f'{m} {dataset}: {len(missing)} predictions missing'
        with ProcessPoolExecutor(12) as pool:
            rows = list(pool.map(one_image, [(args.cache, dataset, i, lut[dataset], models) for i in ids], chunksize=16))
        np.savez_compressed(
            args.out / f'{dataset}.npz',
            models=np.array(models),
            ids=np.array([r['id'] for r in rows]),
            luma=np.array([r['luma'] for r in rows]),
            conf=np.array([[r['conf'][m] for m in models] for r in rows]),  # N x model x 5 x 5
            objects=np.array([(k, *o) for k, r in enumerate(rows) for o in r['objects']]).reshape(-1, 3 + len(models)),
            predicted=np.array([(k, *o) for k, r in enumerate(rows) for o in r['predicted']]).reshape(-1, 6),
        )
        print(f'{dataset}: {len(rows)} images, {sum(len(r["objects"]) for r in rows)} objects', flush=True)


if __name__ == '__main__':
    main()

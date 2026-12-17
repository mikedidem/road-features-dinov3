"""Offline analysis of raw_rescore.py outputs: per-image (raw label x our prediction) tables.

    python analyze.py <cache dir> [--suffix _smoke]
"""
from pathlib import Path as _P
import os as _os
ROOT = str(_P(__file__).resolve().parents[2])  # the repository root
DATA = _os.environ.get('DATA_ROOT', str(_P(ROOT).parent))  # where the dataset zips live
RAW = _os.environ.get('RAW_DATA_ROOT', DATA + '/raw')  # the original BDD100K and Mapillary downloads

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np

CLASSES = ('road', 'pole', 'sign', 'light', 'other')
RESULTS = Path(ROOT + '/outputs/test_results.json')
AUDIT = Path(__file__).resolve().parent
MODEL_NAMES = {'zeroshot': 'Zero-shot (Cityscapes)', 'bdd': 'Fine-tuned on BDD100K',
               'mapillary': 'Fine-tuned on Mapillary'}
ROAD, POLE, SIGN, LIGHT, OTHER, IGNORE = 0, 1, 2, 3, 4, 255

# ------------------------------------------------------------------ label mappings (raw -> ours)
cfg = json.loads(zipfile.ZipFile(RAW + '/mappilary v2.0.zip').read('config_v2.0.json'))
labels = cfg['labels']
ID = {l['name']: i for i, l in enumerate(labels)}


def mapillary_old():
    """The project's current mapping (prepare_street_scene_dataset.ipynb)."""
    lut = np.full(256, IGNORE)
    for i, l in enumerate(labels):
        n = l['name']
        if not l['evaluate'] or n.startswith('void--'):
            continue
        lut[i] = SIGN if n.startswith('object--traffic-sign--') else LIGHT if n.startswith('object--traffic-light--') else OTHER
    lut[ID['construction--flat--road']] = ROAD
    lut[[ID['object--support--pole'], ID['object--support--utility-pole']]] = POLE
    return lut


ON_ROAD = [n for n in ID if (n.startswith(('marking--', 'marking-only--')) and labels[ID[n]]['evaluate'])] + [
    'construction--flat--crosswalk-plain', 'object--manhole', 'object--catch-basin', 'object--pothole']
UNCLEAR = ['construction--flat--bike-lane', 'construction--flat--service-lane', 'construction--flat--road-shoulder',
           'construction--flat--parking', 'construction--flat--parking-aisle', 'construction--flat--driveway']


def mapillary_new(unclear=()):
    """Old mapping + road-surface classes as road; ``unclear`` classes: name -> ROAD/OTHER/IGNORE."""
    lut = mapillary_old()
    lut[[ID[n] for n in ON_ROAD]] = ROAD
    for n, target in dict(unclear).items():
        lut[ID[n]] = target
    return lut


BDD = np.full(256, IGNORE)
BDD[:19] = OTHER
BDD[[0, 5, 7, 6]] = [ROAD, POLE, SIGN, LIGHT]


# ------------------------------------------------------------------ scoring
def fold(tables, lut):
    """(N, 256, 5) raw x pred -> (N, 5, 5) ours x pred, ignore dropped."""
    out = np.zeros((tables.shape[0], 5, 5), np.int64)
    for c in range(5):
        out[:, c] = tables[:, lut == c].sum(1)
    return out


def iou(conf):
    tp = np.diag(conf).astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        return tp / (conf.sum(0) + conf.sum(1) - tp)


def summary(conf):
    v = iou(conf)
    return {'miou': np.nanmean(v), 'miou4': np.nanmean(v[:4]), **dict(zip(CLASSES, v))}


def row(name, s):
    return f'{name:<44}' + ''.join(f'{s[c]:>7.3f}' for c in CLASSES) + f'{s["miou"]:>8.4f}{s["miou4"]:>8.4f}'


HEADER = f'{"":<44}' + ''.join(f'{c:>7}' for c in CLASSES) + f'{"mIoU5":>8}{"mIoU4":>8}'


def bootstrap(per_image_a, per_image_b, n=2000, seed=0, key='miou'):
    """Paired bootstrap over images of summary(a)[key] - summary(b)[key]; returns (diff, lo, hi)."""
    rng = np.random.default_rng(seed)
    N = len(per_image_a)
    diffs = []
    for _ in range(n):
        k = rng.integers(0, N, N)
        diffs.append(summary(per_image_a[k].sum(0))[key] - summary(per_image_b[k].sum(0))[key])
    d = summary(per_image_a.sum(0))[key] - summary(per_image_b.sum(0))[key]
    return d, *np.percentile(diffs, [2.5, 97.5])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cache', type=Path)
    p.add_argument('--suffix', default='')
    args = p.parse_args()
    data = {}
    for f in sorted((args.cache / 'scores').glob(f'*__*{args.suffix}.npz')):
        if not args.suffix and f.stem.endswith('_smoke'):
            continue
        model, name = f.stem.replace(args.suffix, '').split('__') if args.suffix else f.stem.split('__')
        d = np.load(f)
        data[model, name] = (list(d['ids']), d['tables'].astype(np.int64))
    models = [m for m in MODEL_NAMES if any(k[0] == m for k in data)]

    # 1. reproduction of the saved Colab test scores (old mapping)
    saved = json.loads(RESULTS.read_text())
    print('1. Reproduction of saved Colab test mIoU (old Mapillary mapping)')
    for (model, name), (ids, t) in sorted(data.items()):
        if name not in ('bdd_test', 'map_test'):
            continue
        s = summary(fold(t, BDD if name == 'bdd_test' else mapillary_old()).sum(0))
        ref = saved.get(f'{MODEL_NAMES[model]} | {"bdd100k" if name == "bdd_test" else "mapillary_vistas_v2"}')
        print(f'  {model:<10} {name:<9} n={len(ids):>5}  local {s["miou"]:.4f}  colab {ref["miou"]:.4f} (n={ref["images"]})'
              f'  diff {s["miou"] - ref["miou"]:+.4f}')

    # 2. what each model predicts on Mapillary road-surface classes (val)
    print('\n2. Mapillary val: share of each raw class predicted as road / other (per model)')
    names = ['construction--flat--road'] + ON_ROAD + UNCLEAR + ['construction--flat--sidewalk',
             'construction--flat--pedestrian-area', 'construction--flat--traffic-island', 'construction--flat--curb-cut']
    print(f'  {"raw class":<46}{"px %":>7}' + ''.join(f'{m[:8]:>18}' for m in models))
    total = sum(data[models[0], 'map_val'][1][:, :, :].sum() for _ in [0]) if (models and (models[0], 'map_val') in data) else 0
    for n in names:
        if not models or (models[0], 'map_val') not in data:
            break
        px = data[models[0], 'map_val'][1][:, ID[n]].sum()
        if px == 0:
            continue
        cells = []
        for m in models:
            t = data[m, 'map_val'][1][:, ID[n]].sum(0)
            cells.append(f'{t[ROAD] / t.sum():>8.2f} / {t[OTHER] / t.sum():<6.2f}')
        print(f'  {n:<46}{100 * px / total:>7.3f}' + ''.join(f'{c:>18}' for c in cells))

    # 3. Mapillary scores: old vs new mapping
    variants = {
        'old (road = construction--flat--road only)': mapillary_old(),
        'new: + markings, crosswalk, manhole, ...': mapillary_new(),
        'new + unclear surfaces ignored': mapillary_new({n: IGNORE for n in UNCLEAR}),
        'new + unclear surfaces as road': mapillary_new({n: ROAD for n in UNCLEAR}),
    }
    for name in ('map_val', 'map_test'):
        print(f'\n3. {name}: five-class IoU under each mapping')
        print('  ' + HEADER)
        for m in models:
            if (m, name) not in data:
                continue
            for v, l in variants.items():
                print('  ' + row(f'{m}: {v}'[:44], summary(fold(data[m, name][1], l).sum(0))))
            print()

    # 4. BDD gap: val vs test, with and without implausible masks; per-image concentration of losses
    print('4. BDD val vs test (zero-shot and specialists)')
    flagged = {n: set((AUDIT / f'flagged_{n.split("_")[1]}.txt').read_text().split()) for n in ('bdd_val', 'bdd_test')
               if (AUDIT / f'flagged_{n.split("_")[1]}.txt').is_file()}
    print('  ' + HEADER)
    for m in models:
        for name in ('bdd_val', 'bdd_test'):
            if (m, name) not in data:
                continue
            ids, t = data[m, name]
            per = fold(t, BDD)
            print('  ' + row(f'{m} {name} all ({len(ids)})', summary(per.sum(0))))
            keep = np.array([i not in flagged.get(name, ()) for i in ids])
            print('  ' + row(f'{m} {name} without flagged ({keep.sum()})', summary(per[keep].sum(0))))
            # light: share of total light errors (FN + FP) in the worst 5% of images
            err = per[:, LIGHT].sum(1) - per[:, LIGHT, LIGHT] + per[:, :, LIGHT].sum(1) - per[:, LIGHT, LIGHT]
            top = np.sort(err)[::-1]
            print(f'    light errors: worst 5% of images hold {top[:max(1, len(top) // 20)].sum() / max(1, top.sum()):.0%}; '
                  f'GT light px per image (median of present) {np.median(per[:, LIGHT].sum(1)[per[:, LIGHT].sum(1) > 0]):.0f}')
        print()

    # 5. paired bootstrap: specialists vs zero-shot / each other on test (new Mapillary mapping)
    print('5. Paired bootstrap (2,000 resamples of test images), mIoU difference [95% CI]')
    for name, l in (('bdd_test', BDD), ('map_test', mapillary_new())):
        for a, b in (('bdd', 'zeroshot'), ('mapillary', 'zeroshot'), ('mapillary', 'bdd')):
            if (a, name) in data and (b, name) in data and data[a, name][0] == data[b, name][0]:
                d, lo, hi = bootstrap(fold(data[a, name][1], l), fold(data[b, name][1], l), n=500 if args.suffix else 2000)
                print(f'  {name:<9} {a} - {b}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]')


if __name__ == '__main__':
    main()

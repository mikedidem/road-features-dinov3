"""Summarise error_analysis.py output: object size, false alarms, error types, lighting, examples.

    python error_report.py <analysis dir>
"""
import json
import sys
from pathlib import Path

import numpy as np

AUDIT = Path(__file__).resolve().parent
NAMES = {'zeroshot': 'Zero-shot', 'bdd': 'BDD-only', 'mapillary2': 'Mapillary-only', 'joint': 'Joint'}
CLASSES = ('road', 'pole', 'sign', 'light', 'other')
SIZE_EDGES = (0, 64, 256, 1024, 4096, np.inf)  # pixels at <=1024 px long side (BDD 1024x576)
SIZE_NAMES = ('<8x8', '8-16', '16-32', '32-64', '>64x64')
MIN_FALSE_ALARM = 64  # predicted regions smaller than 8x8 px are not counted
NIGHT, DAY = 40, 55  # mean luma; between the two is dusk / deep shade, left out
FLAGGED = set(json.load(open(AUDIT / 'bdd_bigthings.json')))
rng = np.random.default_rng(0)


def iou(conf):
    conf = conf.astype(float)
    tp = np.diagonal(conf, axis1=-2, axis2=-1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return tp / (conf.sum(-1) + conf.sum(-2) - tp)


def ci(per_image, a, b, keep, fn, n=2000):
    """Point estimate and 95% bootstrap interval of fn(sum conf[a]) - fn(sum conf[b]) over kept images."""
    c = per_image[keep]
    idx = rng.integers(0, len(c), (n, len(c)))
    boot = fn(c[idx, a].sum(1)) - fn(c[idx, b].sum(1))
    return fn(c[:, a].sum(0)) - fn(c[:, b].sum(0)), *np.percentile(boot, [2.5, 97.5])


def fmt_ci(t):
    d, lo, hi = t
    return f'{d:+.3f} [{lo:+.3f}, {hi:+.3f}]' + ('' if lo > 0 or hi < 0 else ' n.s.')


def main():
    root = Path(sys.argv[1])
    lines, examples = [], {}
    say = lines.append
    for dataset, title in (('bdd_test', 'BDD test'), ('map_test', 'Mapillary test')):
        z = np.load(root / f'{dataset}.npz')
        models = list(z['models'])
        names = [NAMES[m] for m in models]
        ids, luma, conf = z['ids'], z['luma'], z['conf']
        keep = np.array([i not in FLAGGED for i in ids]) if dataset == 'bdd_test' else np.ones(len(ids), bool)
        objects, predicted = z['objects'], z['predicted']
        objects = objects[keep[objects[:, 0].astype(int)]]
        predicted = predicted[keep[predicted[:, 0].astype(int)]]
        n_images = int(keep.sum())
        say(f'\n{"=" * 100}\n{title}: {n_images} images' +
            (f' ({(~keep).sum()} with corrupted masks left out)' if (~keep).any() else ''))

        # ---------------------------------------------------------------- objects found, by size
        say('\nObjects found (>=50% of the object\'s pixels given the right class), by object size in pixels')
        for cls in (1, 2, 3):
            o = objects[objects[:, 1] == cls]
            bucket = np.digitize(o[:, 2], SIZE_EDGES[1:-1])
            say(f'  {CLASSES[cls]:<16}' + ''.join(f'{s:>9}' for s in SIZE_NAMES) + f'{"all":>9}')
            say(f'  {"  objects":<16}' + ''.join(f'{(bucket == b).sum():>9}' for b in range(5)) + f'{len(o):>9}')
            for k, name in enumerate(names):
                found = o[:, 3 + k] >= 0.5
                say(f'    {name:<14}' + ''.join(f'{found[bucket == b].mean():>9.0%}' for b in range(5))
                    + f'{found.mean():>9.0%}')
        # ---------------------------------------------------------------- false alarms
        say(f'\nFalse alarms per 100 images: predicted regions >= {MIN_FALSE_ALARM} px of which <10% is the '
            'class in the ground truth and <50% is ignore')
        say(f'  {"":<16}' + ''.join(f'{CLASSES[c]:>10}' for c in (1, 2, 3)))
        for k, name in enumerate(names):
            p = predicted[(predicted[:, 1] == k) & (predicted[:, 3] >= MIN_FALSE_ALARM)]
            fa = (p[:, 4] < 0.1) & (p[:, 5] < 0.5)
            say(f'  {name:<16}' + ''.join(f'{100 * (fa & (p[:, 2] == c)).sum() / n_images:>10.1f}' for c in (1, 2, 3)))
        # ---------------------------------------------------------------- where errors go
        total = conf[keep].sum(0)  # model x 5 x 5
        say('\nWhere each class\'s pixels go (row = ground truth, share of its pixels predicted as each class)')
        for k, name in enumerate(names):
            if models[k] not in ('zeroshot', 'joint'):
                continue
            say(f'  {name}' + ''.join(f'{c:>8}' for c in CLASSES))
            for c in (1, 2, 3):
                row = total[k, c] / total[k, c].sum()
                say(f'    {CLASSES[c]:<8}' + ''.join(f'{v:>8.1%}' for v in row))
        say('  Precision side: of pixels predicted as each class, share that is really "other" (joint model)')
        j = models.index('joint')
        say('    ' + '  '.join(f'{CLASSES[c]} {total[j, 4, c] / total[j, :, c].sum():.1%}' for c in (1, 2, 3)))

        # ---------------------------------------------------------------- lighting
        if dataset == 'bdd_test':
            say(f'\nLighting (mean image brightness: night < {NIGHT}, day >= {DAY}; {DAY - NIGHT} between left out)')
            groups = {'night': keep & (luma < NIGHT), 'day': keep & (luma >= DAY)}
            say(f'  {"":<16}{"images":>8}' + ''.join(f'{c:>8}' for c in CLASSES) + f'{"mIoU5":>8}{"mIoU4":>8}')
            for g, sel in groups.items():
                for k, name in enumerate(names):
                    v = iou(conf[sel, k].sum(0))
                    say(f'  {g + " " + name:<22}{sel.sum():>2}' + ''.join(f'{x:>8.3f}' for x in v)
                        + f'{np.nanmean(v):>8.3f}{np.nanmean(v[:4]):>8.3f}')
            m5 = lambda c: np.nanmean(iou(c), -1)
            for g, sel in groups.items():
                for a, b in (('joint', 'bdd'), ('mapillary2', 'bdd'), ('bdd', 'zeroshot')):
                    say(f'  {g}: {NAMES[a]} - {NAMES[b]} mIoU5 '
                        + fmt_ci(ci(conf, models.index(a), models.index(b), sel, m5)))
            day = np.nanmean(iou(conf[groups['day']].sum(0)), -1)
            night = np.nanmean(iou(conf[groups['night']].sum(0)), -1)
            say('  night - day mIoU5: ' + ', '.join(f'{n}: {d:+.3f}' for n, d in zip(names, night - day)))

        # ---------------------------------------------------------------- examples
        tp = np.diagonal(conf, axis1=-2, axis2=-1)[..., 1:4]  # N x model x 3
        fg = tp.sum(-1) / np.maximum(1, conf[..., 1:4, :].sum((-2, -1)) + conf[..., :, 1:4].sum((-2, -1))
                                     - np.diagonal(conf, axis1=-2, axis2=-1)[..., 1:4].sum(-1))
        fg_pixels = conf[:, 0, 1:4, :].sum((-2, -1))
        enough = keep & (fg_pixels > 2000)
        pick = {}
        j = models.index('joint')
        for other in ('zeroshot', 'bdd' if dataset == 'bdd_test' else 'mapillary2'):
            d = fg[:, j] - fg[:, models.index(other)]
            d = np.where(enough, d, np.nan)
            order = np.argsort(-np.nan_to_num(d, nan=-9))
            pick[f'joint_better_than_{other}'] = [str(ids[i]) for i in order[:6]]
            order = np.argsort(np.nan_to_num(d, nan=9))
            pick[f'{other}_better_than_joint'] = [str(ids[i]) for i in order[:3]]
        worst = np.argsort(np.where(enough, fg[:, j], 9))
        pick['joint_worst'] = [str(ids[i]) for i in worst[:6]]
        if dataset == 'bdd_test':
            night = np.flatnonzero(keep & (luma < NIGHT) & (fg_pixels > 1000))
            pick['night'] = [str(ids[i]) for i in rng.choice(night, min(6, len(night)), replace=False)]
        examples[dataset] = pick
        say('\nForeground score (pole+sign+light pooled IoU) per image, joint model: '
            f'median {np.nanmedian(fg[enough, j]):.3f}, images with >2000 foreground pixels: {enough.sum()}')

    report = '\n'.join(lines)
    (root / 'report.txt').write_text(report, encoding='utf-8')
    (root / 'examples.json').write_text(json.dumps(examples, indent=1))
    print(report)


if __name__ == '__main__':
    main()

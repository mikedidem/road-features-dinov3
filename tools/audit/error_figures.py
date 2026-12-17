"""Figures for the error analysis: objects found by size (chart) and example-image panels.

    python error_figures.py <cache dir> <analysis dir>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

AUDIT = Path(__file__).resolve().parent
sys.path.insert(0, str(AUDIT))
from error_report import FLAGGED, NAMES, SIZE_EDGES, SIZE_NAMES  # noqa: E402

MODEL_COLORS = {'zeroshot': '#257de0', 'bdd': '#f47230', 'mapillary2': '#00b894', 'joint': '#f2a600'}
MODEL_MARKERS = {'zeroshot': 'o', 'bdd': 's', 'mapillary2': 'D', 'joint': '^'}
# class overlay colours (validated all-pairs): road violet, pole aqua, sign yellow, light red; ignore grey
CLASS_RGB = {0: (106, 76, 226), 1: (0, 184, 148), 2: (242, 166, 0), 3: (236, 70, 71)}
CLASS_ALPHA = {0: 0.35, 1: 0.85, 2: 0.85, 3: 0.85}
TEXT, MUTED, GRID = '#191919', '#666666', '#e5e5e5'
FONT = ImageFont.truetype('arial.ttf', 22)
SMALL = ImageFont.truetype('arial.ttf', 18)


def size_chart(root):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), sharey=True)
    for r, (dataset, title) in enumerate((('bdd_test', 'BDD test'), ('map_test', 'Mapillary test'))):
        z = np.load(root / f'{dataset}.npz')
        models = list(z['models'])
        keep = np.array([i not in FLAGGED for i in z['ids']])
        o = z['objects'][keep[z['objects'][:, 0].astype(int)]]
        for c, (cls, cname) in enumerate(((1, 'Poles'), (2, 'Traffic signs'), (3, 'Traffic lights'))):
            ax = axes[r, c]
            oc = o[o[:, 1] == cls]
            bucket = np.digitize(oc[:, 2], SIZE_EDGES[1:-1])
            counts = [(bucket == b).sum() for b in range(5)]
            x = np.arange(5)
            for k, m in enumerate(models):
                found = oc[:, 3 + k] >= 0.5
                y = [found[bucket == b].mean() * 100 for b in range(5)]
                ax.plot(x, y, color=MODEL_COLORS[m], lw=2, marker=MODEL_MARKERS[m], ms=8,
                        mec='white', mew=1.5, label=NAMES[m], zorder=3)
            ax.set_xticks(x, [f'{s}\n(n={n})' for s, n in zip(SIZE_NAMES, counts)], fontsize=8.5, color=MUTED)
            ax.set_title(f'{cname} — {title}', fontsize=11, color=TEXT, loc='left')
            ax.set_ylim(0, 100)
            ax.grid(axis='y', color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for s in ('top', 'right'):
                ax.spines[s].set_visible(False)
            for s in ('left', 'bottom'):
                ax.spines[s].set_color('#bbbbbb')
            ax.tick_params(colors=MUTED, labelsize=9)
            if c == 0:
                ax.set_ylabel('% of objects found', color=MUTED, fontsize=10)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False, fontsize=10.5,
               bbox_to_anchor=(0.5, 0.995))
    fig.text(0.5, 0.005, 'Object size = side of a square of the same area, in pixels, with images scaled to 1024 px wide. Found = at '
             'least half of its pixels get the right class. BDD: 36 images with corrupted masks left out.',
             ha='center', fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(root / 'objects_by_size.png', dpi=150, facecolor='white')
    plt.close(fig)


def overlay(image, labels):
    out = image.astype(float).copy()
    for cls, rgb in CLASS_RGB.items():
        m = labels == cls
        out[m] = (1 - CLASS_ALPHA[cls]) * out[m] + CLASS_ALPHA[cls] * np.array(rgb)
    out[labels == 255] = 0.4 * out[labels == 255] + 0.6 * 128
    return Image.fromarray(out.astype(np.uint8))


def legend_strip(width):
    strip = Image.new('RGB', (width, 40), 'white')
    d = ImageDraw.Draw(strip)
    x = 10
    for cls, name in ((0, 'road'), (1, 'pole'), (2, 'traffic sign'), (3, 'traffic light'), (255, 'ignored')):
        d.rectangle((x, 10, x + 22, 30), fill=CLASS_RGB.get(cls, (128, 128, 128)))
        d.text((x + 30, 9), name, fill=TEXT, font=SMALL)
        x += 60 + d.textlength(name, font=SMALL)
    d.text((x + 20, 9), 'other: no colour', fill=MUTED, font=SMALL)
    return strip


def panels(cache, root):
    from error_analysis import luts
    lut = luts()
    examples = json.loads((root / 'examples.json').read_text())
    for dataset, groups in examples.items():
        z = np.load(root / f'{dataset}.npz')
        models = list(z['models'])
        index = {i: k for k, i in enumerate(z['ids'])}
        for group, ids in groups.items():
            compare = [m for m in models if m != 'joint' and m in group] or (
                ['bdd'] if dataset == 'bdd_test' else ['zeroshot'])
            cols = ['image', 'truth', 'joint', compare[0]]
            w = 480
            rows = []
            for i in ids:
                image = Image.open(cache / 'data' / dataset / 'images' / f'{i}.jpg').convert('RGB')
                h = round(image.height * w / image.width)
                img = np.asarray(image.resize((w, h), Image.BILINEAR))
                truth = lut[dataset][np.array(Image.open(cache / 'data' / dataset / 'masks' / f'{i}.png'))]
                tiles = [Image.fromarray(img), overlay(img, np.array(Image.fromarray(truth).resize((w, h), Image.NEAREST)))]
                conf = z['conf'][index[i]]
                for m in cols[2:]:
                    p = np.array(Image.open(cache / 'pred' / m / dataset / f'{i}.png').resize((w, h), Image.NEAREST))
                    tiles.append(overlay(img, p))
                row = Image.new('RGB', (w * 4 + 6 * 3, h + 30), 'white')
                d = ImageDraw.Draw(row)
                for k, t in enumerate(tiles):
                    row.paste(t, (k * (w + 6), 30))
                    if k >= 2:
                        c = conf[models.index(cols[k])]
                        tp = np.diag(c)[1:4].sum()
                        fg = tp / max(1, c[1:4].sum() + c[:, 1:4].sum() - tp)
                        label = f'{NAMES[cols[k]]} — foreground IoU {fg:.2f}'
                    else:
                        label = f'{i}' if k == 0 else 'Ground truth'
                    d.text((k * (w + 6) + 4, 4), label, fill=TEXT, font=SMALL)
                rows.append(row)
            sheet = Image.new('RGB', (rows[0].width, 40 + sum(r.height + 8 for r in rows)), 'white')
            sheet.paste(legend_strip(sheet.width), (0, 0))
            y = 40
            for r in rows:
                sheet.paste(r, (0, y))
                y += r.height + 8
            sheet.save(root / f'examples_{dataset}_{group}.jpg', quality=88)


if __name__ == '__main__':
    cache, root = Path(sys.argv[1]), Path(sys.argv[2])
    size_chart(root)
    panels(cache, root)

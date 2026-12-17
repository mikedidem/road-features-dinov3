"""Make the README figures from the logged results.

    python tools/report_figures.py --outputs <outputs folder> --out docs/images

Reads the three EoMT training logs, and draws the test-set comparison, the latency trade-off
and the project's progression from the numbers recorded in docs/METHODS.md
(test numbers: outputs/final_results_with_ci.txt; latency: outputs/latency_study.json).
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Validated categorical slots (blue, orange, aqua), plus text and grid inks.
C1, C2, C3, C4 = '#257de0', '#f47230', '#00b894', '#6a4ce2'
INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({
    'font.size': 10.5, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED,
    'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
    'figure.dpi': 160, 'savefig.bbox': 'tight', 'legend.frameon': False,
})
RUNS = {
    'BDD-only (3,000 steps)': ('lightly_eomt_vits16_cityscapes_ft_bdd100k_3000steps_bs8', C1),
    'Mapillary-only (3,000 steps)': ('lightly_eomt_vits16_cityscapes_ft_mapillary_vistas_v2_3000steps_bs8', C2),
    'Joint (6,000 steps)': ('lightly_eomt_vits16_cityscapes_ft_joint_6000steps_bs8', C3),
}


def parse_log(path):
    text = Path(path).read_text(encoding='utf-8', errors='ignore')
    steps, loss = [], []
    for m in re.finditer(r'Train Step\s+(\d+)/\d+ .*?train_loss: ([\d.]+)', text):
        steps.append(int(m.group(1))); loss.append(float(m.group(2)))
    val = {}
    for m in re.finditer(r'\|\s*step\s*\|\s*\d+\s*\|\s*(\d+)\s*\|(.*?)val_metric/miou\s*\|\s*[\d.]+\s*\|\s*([\d.]+)', text, re.S):
        val[int(m.group(1)) + 1] = float(m.group(3))
    return np.array(steps), np.array(loss), sorted(val.items())


def training_curves(outputs, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    for name, (run, c) in RUNS.items():
        s, l, v = parse_log(Path(outputs) / run / 'train.log')
        a.plot(s, l, color=c, lw=2, label=name)
        if v:
            vs, vm = zip(*v)
            b.plot(vs, vm, color=c, lw=2, marker='o', ms=4)
            b.annotate(f'{vm[-1]:.3f}', (vs[-1], vm[-1]), xytext=(6, 0), textcoords='offset points',
                       va='center', color=INK, fontsize=9)
    a.axvspan(0, 500, color='#f2f2f2', zorder=0); a.text(520, 22, 'first 500 steps:\nclass head only', ha='left', va='center', color=MUTED, fontsize=8.5)
    a.set(xlabel='step (8 images per step)', ylabel='training loss', title='Training loss')
    b.set(xlabel='step', ylabel='mIoU (LightlyTrain validation metric)', title='Validation during training')
    a.legend(loc='upper right', fontsize=9)
    for ax in (a, b):
        ax.title.set_fontweight('semibold'); ax.title.set_color(INK)
    fig.savefig(out / 'training_curves.png'); plt.close(fig)


def test_results(out):
    models = ['Zero-shot\n(Cityscapes)', 'BDD-only', 'Mapillary-only', 'Joint', 'Linear merge\n(α = 0.3)', 'TIES merge', 'Ensemble\n(per-class)']
    mapi = [0.713, 0.731, 0.791, 0.791, 0.785, 0.769, 0.786]
    bdd = [0.663, 0.717, 0.702, 0.727, 0.712, 0.706, 0.714]
    y = np.arange(len(models))[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (m, b_) in enumerate(zip(mapi, bdd)):
        ax.plot([b_, m], [y[i], y[i]], color=GRID, lw=3, zorder=1)
    ax.scatter(mapi, y, s=70, color=C1, zorder=3, label='Mapillary Vistas test (2,000)', edgecolor='white', lw=1.5)
    ax.scatter(bdd, y, s=70, color=C2, zorder=3, label='BDD100K test, clean (1,877)', edgecolor='white', lw=1.5)
    for i, (m, b_) in enumerate(zip(mapi, bdd)):
        ax.text(m + 0.004, y[i], f'{m:.3f}', va='center', fontsize=9, color=INK)
        ax.text(b_ - 0.004, y[i], f'{b_:.3f}', va='center', ha='right', fontsize=9, color=INK)
    ax.axhspan(y[3] - 0.45, y[3] + 0.45, color='#eaf3fd', zorder=0)
    ax.set_yticks(y, models); ax.set_xlim(0.63, 0.82); ax.set_xlabel('five-class mIoU (higher is better)')
    ax.grid(axis='y', visible=False)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=9.5)
    fig.savefig(out / 'test_results.png'); plt.close(fig)


def latency(out):
    v = [('A fp32 reference', 349, 0.782), ('B fp16', 138, 0.782), ('C fp16 + low-res fusion', 115, 0.7795),
         ('D C, batch 4', 108, 0.7795), ('E short side 768', 57, 0.7635), ('F short side 512', 27, 0.7225)]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    xs, ys = [p[1] for p in v], [p[2] for p in v]
    ax.plot(xs, ys, color=GRID, lw=2, zorder=1)
    ax.scatter(xs, ys, s=70, color=C1, edgecolor='white', lw=1.5, zorder=3)
    offs = {'A': (-4, 10), 'B': (-4, 10), 'C': (4, -15), 'D': (-6, -15), 'E': (8, 4), 'F': (8, 4)}
    for (n, x, y_) in v:
        dx, dy = offs[n[0]]
        ax.annotate(n, (x, y_), xytext=(dx, dy), textcoords='offset points', fontsize=9,
                    ha={'A': 'right', 'B': 'left', 'D': 'right'}.get(n[0], 'left'), color=INK)
    ax.set_xscale('log'); ax.set_xticks([25, 50, 100, 200, 400], ['25', '50', '100', '200', '400'])
    ax.set(xlabel='ms per image (RTX 2060 SUPER, log scale)', ylabel='mean mIoU (BDD + Mapillary val)')
    fig.savefig(out / 'latency_tradeoff.png'); plt.close(fig)


def progression(out):
    steps = ['Starting code, buggy metric (320 px)', 'Same model, fixed metric', 'Frozen backbone + simple head, 640 px',
             'Frozen backbone + own detail head, 1024 px', 'LoRA r = 32 + detail head (dropped)',
             'Published EoMT, zero-shot (no training)', 'EoMT fine-tuned on BDD', 'EoMT fine-tuned jointly (BDD + Mapillary)']
    vals = [0.418, 0.478, 0.565, 0.675, 0.651, 0.701, 0.748, 0.764]
    cols = ['#b9c3cf', C1, C1, C1, '#b9c3cf', C4, C3, C3]
    y = np.arange(len(vals))[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 3.9))
    ax.barh(y, vals, color=cols, height=0.62)
    for yi, v_ in zip(y, vals):
        ax.text(v_ + 0.008, yi, f'{v_:.3f}', va='center', fontsize=9.5, color=INK)
    ax.set_yticks(y, steps, fontsize=9.5); ax.set_xlim(0, 0.85)
    ax.set_xlabel('BDD100K validation mIoU (five classes)'); ax.grid(axis='y', visible=False)
    fig.savefig(out / 'progression.png'); plt.close(fig)


def drift(outputs, out, threshold=0.87):
    import json
    d = json.loads((Path(outputs) / 'drift_signal.json').read_text())
    rows = d['rows']
    conf = np.array([r['confidence'] for r in rows]); luma = np.array([r['luma'] for r in rows])
    bdd = np.array([r['dataset'] == 'bdd100k' for r in rows])
    groups = [('BDD day', conf[bdd & (luma >= 55)], C1), ('BDD night', conf[bdd & (luma < 40)], C2),
              ('Mapillary', conf[~bdd], C3)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={'width_ratios': [1, 1.5]})
    bins = np.linspace(0.6, 1.0, 41)
    for name, v, c in groups:
        h, e = np.histogram(v, bins=bins, density=True)
        a.step(e[:-1], h, where='post', color=c, lw=2, label=f'{name} (n={len(v)}, mean {v.mean():.3f})')
    a.axvline(threshold, color=INK, lw=1, ls='--'); a.text(threshold - 0.004, a.get_ylim()[1] * 0.45, f'alarm\n{threshold}', ha='right', va='center', fontsize=8.5, color=INK)
    a.set(xlabel='mean pixel confidence per image', ylabel='density', title='Validation images')
    a.legend(fontsize=8.5, loc='lower center', bbox_to_anchor=(0.5, 1.08), ncol=1)
    a.set_title('Validation images', pad=62)
    lc = np.array(d['loop_video']['per_frame']); t = np.arange(len(lc)) / 3.0
    for lo, hi, lab in ((22, 91, 'reconstructed\nstretch'), (140, 193, 'reconstructed\nstretch')):
        b.axvspan(t[lo], t[hi - 1], color='#eaf3fd', zorder=0); b.text((t[lo] + t[hi - 1]) / 2, 0.995, lab, va='top', ha='center', fontsize=8.5, color=MUTED)
    b.axvspan(t[196], t[-1], color='#fdeee6', zorder=0); b.text((t[196] + t[-1]) / 2, 0.995, va='top', s='phone tilted\n(mirror, sky)', ha='center', fontsize=8.5, color=MUTED)
    b.plot(t, lc, color=C1, lw=1.8)
    roll = np.convolve(lc, np.ones(9) / 9, mode='same')
    b.plot(t[4:-4], roll[4:-4], color=INK, lw=1.2, alpha=0.7, label='9-frame rolling mean')
    b.axhline(threshold, color=INK, lw=1, ls='--')
    b.set(xlabel='video time (s), 3 frames/s', ylabel='mean pixel confidence', title='Own Chicago drive (9 July 2025), no labels', ylim=(0.65, 1.0))
    b.text(t[-1], threshold + 0.004, f'alarm {threshold}', ha='right', va='bottom', fontsize=8.5, color=INK)
    b.legend(fontsize=8.5, loc='lower left')
    for ax in (a, b):
        ax.title.set_fontweight('semibold')
    fig.savefig(out / 'drift_signal.png'); plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--outputs', required=True)
    ap.add_argument('--out', default='docs/images')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    training_curves(a.outputs, out); test_results(out); latency(out); progression(out); drift(a.outputs, out)
    print('written to', out)

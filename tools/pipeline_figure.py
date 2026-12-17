"""Draw the end-to-end pipeline figure shown at the top of the README.

    python tools/pipeline_figure.py docs/images/pipeline.png
"""
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

INK, MUTED, LINE = '#1f2328', '#57606a', '#8c959f'
LANES = [
    ('1  Model development', '#257de0', [
        ('Data', 'BDD100K + Mapillary\nVistas, 5k images each'),
        ('Label audit', 'mapping fix,\n36 corrupt masks found'),
        ('Fine-tuning', 'DINOv3 ViT-S/16 + EoMT,\njoint on both datasets'),
        ('Evaluation', 'held-out test sets,\npaired bootstrap 95% CIs'),
    ]),
    ('2  Video to map', '#f47230', [
        ('Video', 'phone or dashcam\ndrive'),
        ('Segmentation', 'road, pole, sign, light\nper frame'),
        ('3D + georeference', 'VGGT poses and depth,\nanchored at intersections'),
        ('Map objects', 'lat/lon, compared with\nOpenStreetMap'),
    ]),
    ('3  Production', '#00a884', [
        ('Service', 'Docker + FastAPI,\nbatch video job'),
        ('AWS', 'API Gateway, EC2, S3'),
        ('Monitoring', 'CloudWatch: latency,\nthroughput, confidence'),
        ('Drift alarm', 'label-free\nretraining trigger'),
    ]),
]

W, H = 2.55, 1.05           # box size (inches in data units)
X0, DX = 2.35, 3.05         # first box x, spacing
Y = [6.3, 3.9, 1.5]         # lane centres


def box(ax, x, y, title, body, color):
    ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle='round,pad=0,rounding_size=0.12',
                                fc='white', ec=color, lw=1.6, zorder=3))
    ax.text(x, y + 0.2, title, ha='center', va='center', fontsize=10.5, weight='bold', color=INK, zorder=4)
    ax.text(x, y - 0.2, body, ha='center', va='center', fontsize=8.6, color=MUTED, zorder=4, linespacing=1.25)


def arrow(ax, p, q, color=LINE, style='-', rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=13, lw=1.4, color=color,
                                 linestyle=style, connectionstyle=f'arc3,rad={rad}', zorder=2,
                                 shrinkA=2, shrinkB=2))


def route(ax, pts, color, style='-'):
    """Right-angled connector through the gaps between boxes; arrowhead on the last segment."""
    xs, ys = zip(*pts[:-1])
    ax.plot(xs, ys, color=color, lw=1.4, linestyle=style, zorder=2, solid_capstyle='round')
    arrow(ax, pts[-2], pts[-1], color=color, style=style)


def main(out):
    fig, ax = plt.subplots(figsize=(13.2, 7.8))
    ax.set_xlim(0, 13.2); ax.set_ylim(0, 7.8); ax.axis('off')
    for (name, color, boxes), y in zip(LANES, Y):
        ax.add_patch(FancyBboxPatch((0.15, y - 0.95), 12.7, 1.9, boxstyle='round,pad=0,rounding_size=0.15',
                                    fc=color, alpha=0.07, ec='none', zorder=1))
        ax.text(0.5, y + 0.78, name, ha='left', va='center', fontsize=11.5, weight='bold', color=color)
        xs = [X0 + i * DX for i in range(len(boxes))]
        for x, (t, b) in zip(xs, boxes):
            box(ax, x, y - 0.1, t, b, color)
        for a, b in zip(xs, xs[1:]):
            arrow(ax, (a + W / 2, y - 0.1), (b - W / 2, y - 0.1))
    route(ax, [(X0 + 3 * DX, Y[0] - 0.1 - H / 2), (X0 + 3 * DX, 5.1), (X0 + DX, 5.1),
               (X0 + DX, Y[1] - 0.1 + H / 2)], INK)
    route(ax, [(X0 + DX, 5.1), (0.3, 5.1), (0.3, Y[2] - 0.1), (X0 - W / 2, Y[2] - 0.1)], INK)
    ax.text(X0 + 2 * DX, 5.18, 'trained model', fontsize=9, color=INK, style='italic', ha='center', va='bottom')
    # the drift alarm closes the loop back to fine-tuning
    red = '#cf222e'
    route(ax, [(X0 + 3 * DX + W / 2, Y[2] - 0.1), (13.05, Y[2] - 0.1), (13.05, 7.45),
               (X0 + 2 * DX, 7.45), (X0 + 2 * DX, Y[0] - 0.1 + H / 2)], red, style='--')
    ax.text(X0 + 2.5 * DX, 7.52, 'drift alarm → new labels → retrain', fontsize=9, color=red,
            ha='center', va='bottom')
    fig.savefig(out, dpi=170, bbox_inches='tight', facecolor='white')
    print('wrote', out)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'docs/images/pipeline.png')

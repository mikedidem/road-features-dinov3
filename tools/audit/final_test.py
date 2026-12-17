from pathlib import Path as _P
import os as _os
ROOT = str(_P(__file__).resolve().parents[2])  # the dinov3_stack folder
DATA = _os.environ.get('DATA_ROOT', str(_P(ROOT).parent))  # where the dataset zips live

import json, numpy as np
R = json.load(open(ROOT + '/outputs/test_results.json'))
flag = set(json.load(open(ROOT + '/tools/audit/bdd_bigthings.json')))
M = ['Zero-shot (Cityscapes)', 'Fine-tuned on BDD100K', 'Fine-tuned on Mapillary', 'Fine-tuned on both (joint)']
M += [k.split(' | ')[0] for k in R if k.endswith(' | bdd100k') and k.split(' | ')[0] not in M and k.split(' | ')[0] + ' | mapillary_vistas_v2' in R]
J = M.index('Fine-tuned on both (joint)')
S = {'mapillary_vistas_v2': 'Mapillary', 'bdd100k': 'BDD'}
def miou(c):
    c = c.astype(float); tp = np.diagonal(c, axis1=-2, axis2=-1)
    iou = tp / (c.sum(-1) + c.sum(-2) - tp)
    return iou.mean(-1), iou[..., :4].mean(-1), iou
data = {}
for s in S:
    ids = R[f'{M[0]} | {s}']['image_ids']
    for m in M:
        r = R[f'{m} | {s}']; assert r['image_ids'] == ids
        data[m, s] = np.array(r['per_image_confusion'], dtype=np.int64)
        assert np.array_equal(data[m, s].sum(0), np.array(r['confusion_matrix']))
    data['keep', s] = np.array([i not in flag for i in ids])
rng = np.random.default_rng(0); B = 2000
print('n flagged in BDD test:', (~data['keep', 'bdd100k']).sum())
for s, name in S.items():
  for sub in (['all', 'clean'] if s == 'bdd100k' else ['all']):
    keep = data['keep', s] if sub == 'clean' else np.ones(len(data['keep', s]), bool)
    n = keep.sum()
    print(f'\n=== {name} test ({sub}, n={n}) ===')
    print(f"{'model':28s} road  pole  sign  light other | mIoU5  mIoU4  ms/img")
    for m in M:
        a, f, iou = miou(data[m, s][keep].sum(0))
        ms = R[f'{m} | {s}']['ms_per_image']
        print(f"{m[:30]:30s} " + ' '.join(f'{x:.3f}' for x in iou) + f" | {a:.3f}  {f:.3f}  {ms:.0f}")
    idx = rng.integers(0, n, (B, n))
    boot = {m: data[m, s][keep][idx].sum(1) for m in M}  # B x 5 x 5
    bm = {m: miou(boot[m]) for m in M}
    for x, y in [(k, J) for k in range(4, len(M))] + [(k, 1) for k in range(4, len(M))] + [(k, 2) for k in range(4, len(M))]:
        for j, lab in ((0, 'mIoU5'), (1, 'mIoU4')):
            d = bm[M[x]][j] - bm[M[y]][j]
            pt = miou(data[M[x], s][keep].sum(0))[j] - miou(data[M[y], s][keep].sum(0))[j]
            lo, hi = np.percentile(d, [2.5, 97.5])
            print(f"  {M[x][:22]:22s} - {M[y][:22]:22s} {lab}: {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]{'' if lo > 0 or hi < 0 else '  (n.s.)'}")

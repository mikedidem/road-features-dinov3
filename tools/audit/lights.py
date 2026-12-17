import sys, numpy as np
from pathlib import Path
from PIL import Image
cache = Path(sys.argv[1])
BDD = np.full(256, 255); BDD[:19] = 4; BDD[[0, 5, 7, 6]] = [0, 1, 2, 3]
def per(model, name):
    d = np.load(cache / 'scores' / f'{model}__{name}.npz'); t = d['tables'].astype(np.int64)
    f = np.zeros((len(t), 5, 5), np.int64)
    for c in range(5): f[:, c] = t[:, BDD == c].sum(1)
    return list(d['ids']), f
for name in ('bdd_val', 'bdd_test'):
    ids, f = per('bdd', name)
    fn = f[:, 3].sum(1) - f[:, 3, 3]; fp = f[:, :, 3].sum(1) - f[:, 3, 3]; gt = f[:, 3].sum(1)
    err = fn + fp; order = np.argsort(err)[::-1]
    print(f'{name}: total light FN {fn.sum()/1e3:.0f}k FP {fp.sum()/1e3:.0f}k GT {gt.sum()/1e3:.0f}k')
    for k in order[:8]:
        print(f'   {ids[k]}  GT {gt[k]:>6}  FN {fn[k]:>6}  FP {fp[k]:>6}  FN share of GT {fn[k]/max(gt[k],1):.2f}')
    if name == 'bdd_test':
        top = [ids[k] for k in order[:4]]
pal = np.array([[128,64,128],[0,200,255],[255,224,0],[255,40,40],[60,60,60]] + [[0,0,0]]*251, np.uint8)
rows = []
for i in top:
    img = np.asarray(Image.open(cache / 'data/bdd_test/images' / f'{i}.jpg'))
    gt = BDD[np.array(Image.open(cache / 'data/bdd_test/masks' / f'{i}.png'))]
    pr = np.array(Image.open(cache / 'pred/bdd/bdd_test' / f'{i}.png'))
    gtv = pal[np.where(gt == 255, 5, gt)]; gtv[gt == 255] = [255, 255, 255]
    rows.append(np.concatenate([img, gtv, pal[pr]], 1))
Image.fromarray(np.concatenate(rows, 0)).resize((1536, 1152)).save('light_worst.jpg', quality=85)

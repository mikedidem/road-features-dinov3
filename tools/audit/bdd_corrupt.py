"""Count physically implausible BDD masks: road in the top third of the image (sky region),
sky in the bottom third, or mostly-ignore masks. Original 19-class train-id labels."""
import io, sys, zipfile
import numpy as np
from PIL import Image
SEG, TEST = sys.argv[1:3]
seg, test = zipfile.ZipFile(SEG), zipfile.ZipFile(TEST)
test_ids = sorted(n.split('/')[-1][:-4] for n in test.namelist() if n.startswith('test/masks/') and n.endswith('.png'))
val_ids = sorted(n.split('/')[-1][:-len('_train_id.png')] for n in seg.namelist() if n.startswith('labels/val/') and n.endswith('.png'))
ROAD, SKY = 0, 10
def flags(i, split):
    m = np.array(Image.open(io.BytesIO(seg.read(f'labels/{split}/{i}_train_id.png'))))
    h = m.shape[0]; top, bottom = m[: h // 3], m[2 * h // 3:]
    return ((top == ROAD).mean() > .2, (bottom == SKY).mean() > .2, (m == 255).mean() > .5)
for name, ids, split in (('val', val_ids, 'val'), ('test', test_ids, 'train')):
    f = np.array([flags(i, split) for i in ids])
    anyf = f.any(1)
    print(f'{name:<5} n={len(ids):>5}  road>20% of top third: {f[:,0].sum():>3} ({100*f[:,0].mean():.1f}%)  '
          f'sky>20% of bottom third: {f[:,1].sum():>3}  ignore>50%: {f[:,2].sum():>3}  any: {anyf.sum()} ({100*anyf.mean():.1f}%)')
    with open(f'flagged_{name}.txt', 'w') as out: out.write('\n'.join(i for i, a in zip(ids, anyf) if a))

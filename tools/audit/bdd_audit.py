"""Audit the BDD100K test ZIP against the original archives, and compare test vs official val."""
import io, json, sys, zipfile, random
import numpy as np
from PIL import Image

SEG, IMG, TEST = sys.argv[1:4]
lookup = np.full(256, 255, np.uint8); lookup[:19] = 4; lookup[[0, 5, 7, 6]] = [0, 1, 2, 3]
seg, img, test = zipfile.ZipFile(SEG), zipfile.ZipFile(IMG), zipfile.ZipFile(TEST)
seg_names, img_names = set(seg.namelist()), set(img.namelist())
test_ids = sorted(n.split('/')[-1][:-4] for n in test.namelist() if n.startswith('test/masks/') and n.endswith('.png'))
val_ids = sorted(n.split('/')[-1][:-len('_train_id.png')] for n in seg_names if n.startswith('labels/val/') and n.endswith('.png'))
print('label file example:', next(n for n in seg_names if n.startswith('labels/val/')))

# 1. provenance
in_train = sum(f'labels/train/{i}_train_id.png' in seg_names for i in test_ids)
img_train = sum(f'10k/train/{i}.jpg' in img_names for i in test_ids)
print(f'test ids: {len(test_ids)}; with label in labels/train: {in_train}; with image in 10k/train: {img_train}')

# 2. test masks == lookup(original), on a sample
random.seed(0); bad = 0; sample = random.sample(test_ids, 150)
for i in sample:
    t = np.array(Image.open(io.BytesIO(test.read(f'test/masks/{i}.png'))))
    o = np.array(Image.open(io.BytesIO(seg.read(f'labels/train/{i}_train_id.png'))))
    o = lookup[o]
    if t.shape != o.shape:
        o = np.array(Image.fromarray(o).resize((t.shape[1], t.shape[0]), Image.NEAREST))
    bad += not np.array_equal(t, o)
print(f'mask check: {len(sample) - bad}/{len(sample)} test masks identical to lookup(original); shape {t.shape}')

# 3. class content and lighting, val vs test (original masks and images)
def stats(ids, split):
    counts = np.zeros(256, np.int64); present = np.zeros(5); lum = []; light_px = []
    for i in ids:
        m = lookup[np.array(Image.open(io.BytesIO(seg.read(f'labels/{split}/{i}_train_id.png'))))]
        counts += np.bincount(m.ravel(), minlength=256)
        present += [np.any(m == c) for c in range(5)]
        light_px.append((m == 3).sum())
        im = Image.open(io.BytesIO(img.read(f'10k/{split}/{i}.jpg'))).convert('L').resize((160, 90))
        lum.append(np.asarray(im).mean())
    valid = counts[:5].sum(); lum = np.array(lum)
    return {'n': len(ids), 'share %': np.round(100 * counts[:5] / valid, 3).tolist(),
            'ignore %': round(100 * counts[255] / counts.sum(), 2),
            'images with class %': np.round(100 * present / len(ids), 1).tolist(),
            'dark images % (mean lum<50)': round(100 * (lum < 50).mean(), 1),
            'median lum': round(float(np.median(lum)), 1),
            'median light px | present': int(np.median([p for p in light_px if p])) }
print('classes: road, pole, sign, light, other')
print('VAL ', json.dumps(stats(val_ids, 'val')))
print('TEST', json.dumps(stats(test_ids, 'train')))

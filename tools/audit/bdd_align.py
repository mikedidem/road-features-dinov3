"""How well does each BDD mask describe its own image? Share of the image's colour variance
explained by the 19-class label (between-class / total). A mask from another image scores near 0.
Also saves overlays of BDD road labels on a few val images (are lane markings road?)."""
import io, sys, zipfile
import numpy as np
from PIL import Image

SEG, IMG, TEST, OUT = sys.argv[1:5]
seg, img, test = zipfile.ZipFile(SEG), zipfile.ZipFile(IMG), zipfile.ZipFile(TEST)
test_ids = sorted(n.split('/')[-1][:-4] for n in test.namelist() if n.startswith('test/masks/') and n.endswith('.png'))
val_ids = sorted(n.split('/')[-1][:-len('_train_id.png')] for n in seg.namelist() if n.startswith('labels/val/') and n.endswith('.png'))

def explained(i, split):
    m = np.array(Image.open(io.BytesIO(seg.read(f'labels/{split}/{i}_train_id.png'))).resize((320, 180), Image.NEAREST)).ravel()
    x = np.asarray(Image.open(io.BytesIO(img.read(f'10k/{split}/{i}.jpg'))).convert('RGB').resize((320, 180)), np.float64).reshape(-1, 3)
    keep = m != 255; m, x = m[keep], x[keep]
    total = ((x - x.mean(0)) ** 2).sum()
    between = sum(((x[m == c].mean(0) - x.mean(0)) ** 2).sum() * (m == c).sum() for c in np.unique(m))
    return between / total

for name, ids, split in (('val', val_ids, 'val'), ('test', test_ids, 'train')):
    r = np.array([explained(i, split) for i in ids])
    order = np.argsort(r)
    print(f'{name}: n={len(r)} median {np.median(r):.3f}; below 0.10: {(r < .10).sum()}, below 0.05: {(r < .05).sum()}; lowest:',
          [(ids[k], round(r[k], 3)) for k in order[:6]])
    np.save(f'{OUT}/align_{name}.npy', r)
    with open(f'{OUT}/align_{name}_ids.txt', 'w') as f: f.write('\n'.join(ids))

# overlays: val images with the most road
road_share = []
for i in val_ids[:300]:
    m = np.array(Image.open(io.BytesIO(seg.read(f'labels/val/{i}_train_id.png'))))
    road_share.append((m == 0).mean())
tiles = []
for k in np.argsort(road_share)[-3:]:
    i = val_ids[k]
    m = np.array(Image.open(io.BytesIO(seg.read(f'labels/val/{i}_train_id.png'))))
    x = np.asarray(Image.open(io.BytesIO(img.read(f'10k/val/{i}.jpg'))).convert('RGB')).astype(float)
    o = x.copy(); o[m == 0] = 0.55 * x[m == 0] + 0.45 * np.array([255, 0, 255]); o[m == 255] = [0, 255, 255]
    tiles.append(np.concatenate([x, o], 1).astype(np.uint8))
Image.fromarray(np.concatenate(tiles, 0)).resize((1280, 1080)).save(f'{OUT}/bdd_road_overlay.jpg', quality=88)
print('saved overlay')

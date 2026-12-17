import io, sys, zipfile
import numpy as np
from PIL import Image
SEG, IMG, OUT = sys.argv[1:4]
seg, img = zipfile.ZipFile(SEG), zipfile.ZipFile(IMG)
rng = np.random.default_rng(0); pal = rng.integers(0, 255, (256, 3)).astype(np.uint8); pal[255] = 0
def pair(i, split):
    m = np.array(Image.open(io.BytesIO(seg.read(f'labels/{split}/{i}_train_id.png'))))
    x = Image.open(io.BytesIO(img.read(f'10k/{split}/{i}.jpg'))).convert('RGB')
    return x.size, m.shape, np.concatenate([np.asarray(x.resize((480, 270))), np.asarray(Image.fromarray(pal[m]).resize((480, 270), Image.NEAREST))], 1)
def sheet(items, name):
    rows = []
    for i, split in items:
        xs, ms, t = pair(i, split); print(name, i, 'image', xs, 'mask', ms[::-1]); rows.append(t)
    Image.fromarray(np.concatenate(rows, 0)).save(f'{OUT}/{name}.jpg', quality=85)
test = ['1bf6d50e-48ea2889', '398f275d-10c33c29', 'b4eb79bd-288f1507', '263294dd-0fc41d3e', '357506e4-3a64f522', '1e6b7328-22180001']
val = ['8c51607c-e71801fd', '8b4c6631-b27e8388', '9c7940d0-70d74ab0']
sheet([(i, 'train') for i in test], 'lowest_test'); sheet([(i, 'val') for i in val], 'lowest_val')
# road overlays on val images with much road (same-size pairs only)
ids = sorted(n.split('/')[-1][:-len('_train_id.png')] for n in seg.namelist() if n.startswith('labels/val/') and n.endswith('.png'))[:400]
tiles = []
for i in ids:
    m = np.array(Image.open(io.BytesIO(seg.read(f'labels/val/{i}_train_id.png'))))
    x = np.asarray(Image.open(io.BytesIO(img.read(f'10k/val/{i}.jpg'))).convert('RGB')).astype(float)
    if m.shape != x.shape[:2] or (m == 0).mean() < .35: continue
    o = x.copy(); o[m == 0] = .5 * x[m == 0] + .5 * np.array([255, 0, 255]); o[m == 255] = [0, 255, 255]
    tiles.append(np.concatenate([x, o], 1).astype(np.uint8))
    if len(tiles) == 3: break
Image.fromarray(np.concatenate(tiles, 0)).resize((1280, 1080)).save(f'{OUT}/bdd_road_overlay.jpg', quality=88)

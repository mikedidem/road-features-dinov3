import os as _os
from pathlib import Path as _P
ROOT = str(_P(__file__).resolve().parents[2])  # the repository root
DATA = _os.environ.get('DATA_ROOT', str(_P(ROOT).parent))  # where the prepared dataset zips live
RAW = _os.environ.get('RAW_DATA_ROOT', DATA + '/raw')  # the original BDD100K and Mapillary downloads
import io, json, sys, zipfile
import numpy as np
from pathlib import Path
from PIL import Image
sys.path.insert(0, '.')
from analyze import BDD, fold, summary, row, HEADER
cache = Path(sys.argv[1]); flagged = json.load(open('bdd_bigthings.json'))
print(HEADER)
for name in ('bdd_val', 'bdd_test'):
    for m in ('zeroshot', 'bdd', 'mapillary'):
        d = np.load(cache / 'scores' / f'{m}__{name}.npz'); ids = list(d['ids']); per = fold(d['tables'].astype(np.int64), BDD)
        keep = np.array([i not in flagged for i in ids])
        print(row(f'{m} {name} all ({len(ids)})', summary(per.sum(0))))
        print(row(f'{m} {name} clean ({keep.sum()})', summary(per[keep].sum(0))))
    print()
# visual sample: flagged masks with the smallest offending share (closest to the threshold)
seg, img = zipfile.ZipFile(RAW + '/bdd100k_seg_maps.zip'), zipfile.ZipFile(RAW + '/bdd100k_images_10k.zip')
items = sorted(flagged.items(), key=lambda kv: max(kv[1]['share'].values()))[:6]
pal = np.zeros((256, 3), np.uint8); pal[:19] = 70; pal[0] = [128, 64, 128]; pal[5] = [0, 200, 255]; pal[7] = [255, 224, 0]; pal[6] = [255, 40, 40]; pal[255] = 255
rows = []
for i, v in items:
    print('near threshold:', i, v)
    m = np.array(Image.open(io.BytesIO(seg.read(f'labels/{v["split"]}/{i}_train_id.png'))))
    x = Image.open(io.BytesIO(img.read(f'10k/{v["split"]}/{i}.jpg'))).convert('RGB')
    rows.append(np.concatenate([np.asarray(x.resize((640, 360))), np.asarray(Image.fromarray(pal[m]).resize((640, 360), Image.NEAREST))], 1))
Image.fromarray(np.concatenate(rows, 0)).save('flag_threshold.jpg', quality=85)

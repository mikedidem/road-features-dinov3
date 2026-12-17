"""Figure: BDD100K test masks flagged as corrupted (whole regions under the wrong class).

    python tools/audit/corrupt_examples.py <bdd100k_test.zip> <out.jpg> [n]

Ranks the test masks by the largest area given to a thin-object class (pole, sign, light);
a real pole, sign or light almost never covers more than a few percent of a dashcam frame.
Each row: the image, and its ground-truth mask over the image in our five classes.
"""
import io
import sys
import zipfile

import numpy as np
from PIL import Image, ImageDraw

COLOURS = {0: (106, 76, 226), 1: (0, 184, 148), 2: (242, 166, 0), 3: (236, 70, 71), 4: (0, 0, 0), 255: (255, 255, 255)}
NAMES = ['road', 'pole', 'traffic sign', 'traffic light']


def main(zip_path, out, n=3):
    z = zipfile.ZipFile(zip_path)
    ids = [x.split('/')[-1][:-4] for x in z.namelist() if x.startswith('test/masks/')]
    share = {}
    for i in ids:
        m = np.array(Image.open(io.BytesIO(z.read(f'test/masks/{i}.png'))))
        share[i] = max((m == c).mean() for c in (1, 2, 3))
    rows, picked = [], 0
    for i in sorted(share, key=share.get, reverse=True):
        img = Image.open(io.BytesIO(z.read(f'test/images/{i}.jpg'))).convert('RGB')
        m = np.array(Image.open(io.BytesIO(z.read(f'test/masks/{i}.png'))))
        print(i, round(share[i], 3))
        w = 640; img = img.resize((w, round(img.height * w / img.width)))
        m = np.array(Image.fromarray(m).resize(img.size, Image.NEAREST))
        col = np.zeros((*m.shape, 3), np.uint8)
        for k, c in COLOURS.items():
            col[m == k] = c
        over = (0.35 * np.array(img) + 0.65 * col).astype(np.uint8)
        over[m == 4] = (np.array(img)[m == 4] * 0.55).astype(np.uint8)  # "other": dimmed image
        rows.append(np.concatenate([np.array(img), np.full((img.height, 8, 3), 255, np.uint8), over], 1))
        picked += 1
        if picked == n:
            break
    sheet = Image.fromarray(np.concatenate([np.pad(r, ((0, 8), (0, 0), (0, 0)), constant_values=255) for r in rows], 0))
    legend = Image.new('RGB', (sheet.width, 34), 'white'); d = ImageDraw.Draw(legend); x = 10
    for k, name in enumerate(NAMES):
        d.rectangle([x, 11, x + 14, 25], fill=COLOURS[k]); d.text((x + 20, 12), name, fill=(25, 25, 25)); x += 130
    d.text((x + 10, 12), 'left: image   right: official mask', fill=(100, 100, 100))
    full = Image.new('RGB', (sheet.width, sheet.height + 34), 'white'); full.paste(legend, (0, 0)); full.paste(sheet, (0, 34))
    full.save(out, quality=88)
    print(out, picked, 'examples')


if __name__ == '__main__':
    main(*sys.argv[1:3], *(int(x) for x in sys.argv[3:4]))

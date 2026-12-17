"""Widths of pole, sign and light objects in a training archive (report section 1).

An object is an 8-connected region of one class; its width is the width of its bounding box.

    python tools/audit/object_widths.py <dataset_5k.zip> [--split train] [--out widths.json]
"""
import argparse
import io
import json
import zipfile

import numpy as np
from PIL import Image
from scipy import ndimage

CLASSES = {1: 'pole', 2: 'traffic sign', 3: 'traffic light'}
PATCH = 16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('archive')
    ap.add_argument('--split', default='train')
    ap.add_argument('--out')
    args = ap.parse_args()
    widths = {c: [] for c in CLASSES}
    with zipfile.ZipFile(args.archive) as z:
        names = sorted(n for n in z.namelist() if n.startswith(f'{args.split}/masks/') and n.endswith('.png'))
        for n in names:
            mask = np.array(Image.open(io.BytesIO(z.read(n))))
            scale = 1024 / mask.shape[1]  # widths are reported at 1024 px image width
            for c in CLASSES:
                labels, count = ndimage.label(mask == c, structure=np.ones((3, 3)))
                for sl in ndimage.find_objects(labels):
                    widths[c].append((sl[1].stop - sl[1].start) * scale)
    out = {'archive': args.archive.replace('\\', '/').split('/')[-1], 'split': args.split, 'masks': len(names)}
    for c, name in CLASSES.items():
        w = np.array(widths[c])
        out[name] = {'objects': len(w), 'median_width_px_at_1024': round(float(np.median(w)), 1),
                     'share_narrower_than_patch_at_640': round(float((w * 640 / 1024 < PATCH).mean()), 3)}
        print(name, out[name], flush=True)
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(out, f, indent=2)


if __name__ == '__main__':
    main()

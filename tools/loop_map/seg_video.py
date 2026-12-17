"""Segment every frame of the Loop video with the joint model and write overlay frames for a video.

    python seg_video.py <loop dir>

Reads v30/f*.jpg (1440 px wide crop at 30 fps); segments at 1024 px; writes v30_overlay/f*.jpg with class
colours, a legend and a timestamp, and v30_seg/f*.png class maps (1024 px) for later use.
"""
from pathlib import Path as _P
import os as _os
ROOT = str(_P(__file__).resolve().parents[2])  # the dinov3_stack folder
DATA = _os.environ.get('DATA_ROOT', str(_P(ROOT).parent))  # where the dataset zips live

import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, ROOT)
from src.img_seg.evaluation import class_lookup  # noqa: E402

RGB = {0: (106, 76, 226), 1: (0, 184, 148), 2: (242, 166, 0), 3: (236, 70, 71)}
ALPHA = {0: 0.30, 1: 0.70, 2: 0.70, 3: 0.75}
NAMES = {0: 'road', 1: 'pole', 2: 'traffic sign', 3: 'traffic light'}
FONT = ImageFont.truetype('arialbd.ttf', 30)
SMALL = ImageFont.truetype('arial.ttf', 26)


def overlay(img, seg):
    out = img.astype(np.float32)
    for c, rgb in RGB.items():
        m = seg == c
        out[m] = (1 - ALPHA[c]) * out[m] + ALPHA[c] * np.array(rgb, np.float32)
    return out.astype(np.uint8)


def legend(width, t):
    bar = Image.new('RGB', (width, 64), (25, 25, 25))
    d = ImageDraw.Draw(bar)
    x = 20
    for c, name in NAMES.items():
        d.rectangle((x, 18, x + 28, 46), fill=RGB[c])
        d.text((x + 38, 16), name, fill='white', font=SMALL)
        x += 70 + d.textlength(name, font=SMALL)
    d.text((width - 120, 16), f'{t:5.1f} s', fill=(200, 200, 200), font=SMALL)
    return bar


def main():
    import torch
    import lightly_train
    root = Path(sys.argv[1])
    model = lightly_train.load_model(ROOT + '/outputs/lightly_eomt_vits16_cityscapes_ft_joint_6000steps_bs8/'
                                     'exported_models/exported_last.pt', device='cuda')
    model.eval()
    lookup = class_lookup(model.classes)
    src = sorted((root / 'v30').glob('f*.jpg'))
    (root / 'v30_overlay').mkdir(exist_ok=True)
    (root / 'v30_seg').mkdir(exist_ok=True)
    t0 = time.time()
    for k, f in enumerate(src):
        out = root / 'v30_overlay' / f.name
        if out.exists():
            continue
        image = Image.open(f).convert('RGB')
        small = image.resize((1024, round(image.height * 1024 / image.width)), Image.BILINEAR)
        with torch.inference_mode():
            seg = lookup[model.predict(small).cpu().numpy()].astype(np.uint8)
        Image.fromarray(seg).save(root / 'v30_seg' / f'{f.stem}.png')
        big = np.array(Image.fromarray(seg).resize(image.size, Image.NEAREST))
        frame = Image.fromarray(overlay(np.asarray(image), big))
        canvas = Image.new('RGB', (image.width, image.height + 64))
        canvas.paste(frame, (0, 0))
        canvas.paste(legend(image.width, k / 30), (0, image.height))
        canvas.save(out, quality=93)
        if k % 200 == 0:
            print(f'{k}/{len(src)} ({time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    main()

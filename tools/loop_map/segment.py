"""Segment the Loop video frames with the joint model; saves class maps (0-4) as PNG."""
from pathlib import Path as _P
import os as _os
ROOT = str(_P(__file__).resolve().parents[2])  # the dinov3_stack folder
DATA = _os.environ.get('DATA_ROOT', str(_P(ROOT).parent))  # where the dataset zips live

import sys, time
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, ROOT)
from src.img_seg.evaluation import class_lookup

def main():
    import torch, lightly_train
    root = Path(sys.argv[1])
    model = lightly_train.load_model(ROOT + '/outputs/lightly_eomt_vits16_cityscapes_ft_joint_6000steps_bs8/exported_models/exported_last.pt', device='cuda')
    model.eval(); lookup = class_lookup(model.classes)
    out = root / 'seg'; out.mkdir(exist_ok=True)
    frames = sorted((root / 'frames').glob('*.jpg')); t = time.time()
    for f in frames:
        with torch.inference_mode():
            p = lookup[model.predict(str(f)).cpu().numpy()]
        Image.fromarray(p.astype(np.uint8)).save(out / f'{f.stem}.png')
    print(f'{len(frames)} frames in {time.time() - t:.0f} s')

if __name__ == '__main__':
    main()

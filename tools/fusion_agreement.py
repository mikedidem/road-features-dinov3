"""How often does low-resolution fusion (variant C of latency_study.py) give the same class as the
reference LightlyTrain predict()? Both in fp32, so the comparison isolates the fusion change.

    python tools/fusion_agreement.py --data <val subsets dir> --model <exported .pt> --out outputs/fusion_agreement.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from latency_study import lookup_for, predict_fast


def main():
    import lightly_train
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, type=Path)
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--per-set', type=int, default=50)
    args = ap.parse_args()
    m = lightly_train.load_model(args.model, device='cuda').eval()
    lut = lookup_for(m).cuda()
    result = {'gpu': torch.cuda.get_device_name(0), 'per_set': args.per_set, 'sets': {}}
    for name in ('bdd100k', 'mapillary_vistas_v2'):
        agree = []
        for path in sorted((args.data / name / 'images').glob('*.jpg'))[:args.per_set]:
            image = Image.open(path).convert('RGB')
            with torch.no_grad():
                ref = lut[m.predict(image).to(lut.device)]
                fast = lut[predict_fast(m, [image], half=False)[0].to(lut.device)]
            agree.append(float((ref == fast).float().mean()))
        a = np.array(agree)
        result['sets'][name] = {'images': len(a), 'mean': round(float(a.mean()), 4),
                                'min': round(float(a.min()), 4), 'max': round(float(a.max()), 4)}
        print(name, result['sets'][name], flush=True)
    args.out.write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

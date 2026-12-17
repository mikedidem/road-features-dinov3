"""Run VGGT-1B over all frames in overlapping chunks; save cameras, depth and confidence per chunk.

    python vggt_run.py <vggt repo> <loop dir> [--chunk 16] [--stride 10]

Output: <loop dir>/vggt/chunk_XXX.npz with frame indices, extrinsic (N,3,4, camera-from-world, OpenCV),
intrinsic (N,3,3) for the 518x518 crop, depth (N,518,518) float16 and depth_conf (N,518,518) float16.
The backbone runs in float16 (fits an 8 GB GPU at 16 frames); the heads in float32.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('repo')
    parser.add_argument('root', type=Path)
    parser.add_argument('--chunk', type=int, default=16)
    parser.add_argument('--stride', type=int, default=10)
    args = parser.parse_args()
    sys.path.insert(0, args.repo)
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    model = VGGT.from_pretrained('facebook/VGGT-1B').eval()
    model.aggregator.half()
    forward = model.aggregator.forward
    model.aggregator.forward = lambda *a, **k: (lambda t, i: ([None if x is None else x.float() for x in t], i))(
        *forward(*a, **k))
    model = model.to('cuda')

    frames = sorted((args.root / 'frames').glob('*.jpg'))
    out = args.root / 'vggt'
    out.mkdir(exist_ok=True)
    starts = list(range(0, max(1, len(frames) - args.chunk + args.stride), args.stride))
    starts = [min(s, len(frames) - args.chunk) for s in starts]
    starts = sorted(set(starts))
    t0 = time.time()
    for c, s in enumerate(starts):
        path = out / f'chunk_{c:03d}.npz'
        if path.exists():
            continue
        idx = np.arange(s, s + args.chunk)
        images = load_and_preprocess_images([str(frames[i]) for i in idx]).to('cuda')
        with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.float16):
            pred = model(images)
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pred['pose_enc'], images.shape[-2:])
        np.savez_compressed(
            path, frames=idx, extrinsic=extrinsic[0].float().cpu().numpy(), intrinsic=intrinsic[0].float().cpu().numpy(),
            depth=pred['depth'][0, ..., 0].cpu().numpy().astype(np.float16),
            depth_conf=pred['depth_conf'][0].cpu().numpy().astype(np.float16))
        print(f'chunk {c + 1}/{len(starts)} frames {idx[0]}-{idx[-1]} ({time.time() - t0:.0f} s)', flush=True)
        del pred, images
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
